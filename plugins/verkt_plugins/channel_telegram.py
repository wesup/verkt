"""Out-of-process Telegram Bot channel for Verkt (long-polling, strict allowlist, SQLite WAL)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import sqlite3
import sys
import time
import urllib.parse
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx

from verkt.aci.stop_gate import AstStopGate
from verkt.domain import models as dm
from verkt.domain.security import norm_path
from verkt.kernel.recovery import recover_all_orphaned_runs
from verkt.memory.dream import DreamConsolidator
from verkt.memory.store import BitemporalMemoryStore
from verkt.security.pep import is_secret_path
from verkt.security.sanitizer import clean_cut_redact
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import (
    SqliteLaneLeaseStore,
    SqliteRunStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)
from verkt_plugins.backend_acp import VALID_EFFORTS, AcpPersistentBackend, EffortLevel, validate_effort
from verkt_plugins.external_tools import (
    ExternalToolSpec,
    build_external_tools_plugin,
    load_external_tools_config,
)
from verkt_plugins.host_ops import is_denied_host_path
from verkt_plugins.profile_topics import (
    TopicProfile,
    TopicsRegistry,
    WorkspaceLockManager,
    build_topic_context_sections,
    default_topic_state_path,
    load_topics_config,
    read_context_file_safe,
    write_topic_state_safe,
)
from verkt_plugins.review_loop import validate_max_review_rounds
from verkt_plugins.runner import VALID_BACKENDS, BackendName, run_agent_task
from verkt_plugins.tg_approvals import ApprovalTaskManager

_NAMESPACE = "telegram"
_CONTROL_CMDS = frozenset({"/approve", "/deny", "/cancel", "/start", "/help", "/status", "/topic"})
_FORBIDDEN_CD = frozenset(Path(p) for p in ("/", "/etc", "/proc", "/sys", "/dev", "/boot", "/usr", "/var"))
_MAX_CHUNK_LEN, _MAX_HISTORY, _PROMPT_HISTORY, _TURN_CLIP, _MAX_SESSIONS = 3900, 20, 4, 800, 256
SessionKey = tuple[int, int | None]


def _now_ms() -> int:
    return max(1, int(time.time() * 1000))


def _lru_get[T](store: OrderedDict[SessionKey, T], key: SessionKey, default: T) -> T:
    if key in store:
        store.move_to_end(key)
        return store[key]
    return default


def _lru_set[T](store: OrderedDict[SessionKey, T], key: SessionKey, val: T) -> None:
    store[key] = val
    store.move_to_end(key)
    while len(store) > _MAX_SESSIONS:
        store.popitem(last=False)


def _redact_token(text: str, token: str) -> str:
    if not token:
        return text
    out = text.replace(token, "[REDACTED]")
    quoted = urllib.parse.quote(token, safe="")
    return out.replace(quoted, "[REDACTED]") if quoted and quoted != token else out


def _split_chunks(text: str, max_len: int = _MAX_CHUNK_LEN) -> list[str]:
    dm.require_pos_int("max_len", max_len)
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    rem = text
    while len(rem) > max_len:
        cut = rem.rfind("\n", 0, max_len + 1)
        cut = cut if cut > 0 else max_len
        chunks.append(rem[:cut])
        rem = rem[cut:].lstrip("\n") if cut < len(rem) and rem[cut] == "\n" else rem[cut:]
    return [*chunks, rem] if rem else chunks


def _parse_allowed_user_ids(raw: str) -> frozenset[int]:
    if not raw or not raw.strip():
        raise ValueError("VERKT_TG_ALLOWED_USER_IDS must be a non-empty comma-separated list of positive ints")
    ids: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok or not tok.isascii() or not tok.isdigit() or int(tok) <= 0:
            raise ValueError(f"Invalid positive user ID in VERKT_TG_ALLOWED_USER_IDS: {part!r}")
        ids.add(int(tok))
    return frozenset(ids)


@dataclass(frozen=True, slots=True)
class TelegramConfig:
    bot_token: str = field(repr=False)
    allowed_user_ids: frozenset[int]
    workspace: Path
    state_dir: Path
    backend: BackendName = "cli-gemini"
    model: str | None = None
    cli_bin: str | None = None
    effort: EffortLevel = "low"
    acp_oauth_file: str | None = None
    readonly: bool = False
    stop_gate: bool = True
    timeout_sec: float = 90.0
    api_base: str = "https://api.telegram.org"
    poll_timeout_sec: int = 25
    enable_host_ops: bool = False
    allow_network: bool = False
    deny_paths: tuple[str, ...] = ()
    protected_units: tuple[str, ...] = ()
    approval_timeout_sec: float = 120.0
    topics_config: Path | None = None
    external_tools_config: Path | None = None
    max_review_rounds: int = 0

    def __post_init__(self) -> None:
        tok, base = cast(object, self.bot_token), cast(object, self.api_base)
        if not isinstance(tok, str) or not tok or any(c.isspace() for c in tok) or "\x00" in tok:
            raise ValueError("bot_token must be a non-empty string without whitespace or NUL")
        if not isinstance(cast(object, self.allowed_user_ids), frozenset) or not self.allowed_user_ids:
            raise ValueError("allowed_user_ids must be a non-empty frozenset of positive ints")
        if any(type(uid) is not int or uid <= 0 for uid in self.allowed_user_ids):
            raise ValueError("allowed_user_ids must contain only positive ints")
        for pn, rp in (("workspace", cast(object, self.workspace)), ("state_dir", cast(object, self.state_dir))):
            if not isinstance(rp, (Path, str)) or (isinstance(rp, str) and (not rp.strip() or "\x00" in rp)):
                raise ValueError(f"{pn} must be a non-empty Path")
        ws, st = norm_path(str(self.workspace)), norm_path(str(self.state_dir))
        if not ws.is_dir() or st.is_relative_to(ws):
            raise ValueError(f"Invalid workspace/state_dir: ws={ws}, state_dir={st} (must exist & stay outside ws)")
        if not isinstance(cast(object, self.backend), str) or self.backend not in VALID_BACKENDS:
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        validate_effort(self.effort)
        ao = cast(object, self.acp_oauth_file)
        if ao is not None and (not isinstance(ao, str) or not ao.strip() or "\x00" in ao):
            raise ValueError("acp_oauth_file must be a non-empty string without NUL")
        for bn, bv in (("readonly", self.readonly), ("stop_gate", self.stop_gate),
                       ("enable_host_ops", self.enable_host_ops), ("allow_network", self.allow_network)):
            if type(bv) is not bool:
                raise ValueError(f"{bn} must be a boolean")
        dm.require_pos_finite_float("timeout_sec", self.timeout_sec)
        dm.require_pos_int("poll_timeout_sec", self.poll_timeout_sec)
        dm.require_pos_finite_float("approval_timeout_sec", self.approval_timeout_sec)
        validate_max_review_rounds(self.max_review_rounds)
        for opt_n, opt_v in (
            ("topics_config", cast(object, self.topics_config)),
            ("external_tools_config", cast(object, self.external_tools_config)),
        ):
            if opt_v is not None:
                bad_str = isinstance(opt_v, str) and (not opt_v.strip() or "\x00" in opt_v)
                if not isinstance(opt_v, (Path, str)) or bad_str:
                    raise ValueError(f"{opt_n} must be a non-empty Path or None")
                object.__setattr__(self, opt_n, Path(opt_v))
        for sn, sv in (("deny_paths", self.deny_paths), ("protected_units", self.protected_units)):
            if not isinstance(cast(object, sv), tuple) or any(
                not isinstance(cast(object, x), str) or not x.strip() or "\x00" in x for x in sv
            ):
                raise ValueError(f"{sn} must be a tuple of non-empty strings without NUL")
        if not isinstance(base, str) or not base.strip().startswith(("http://", "https://")):
            raise ValueError(f"api_base must be an http(s) URL, got {self.api_base!r}")
        for k, v in (("workspace", ws), ("state_dir", st), ("api_base", base.strip().rstrip("/"))):
            object.__setattr__(self, k, v)


class TelegramChannelBot:
    """Out-of-process Telegram Bot driving Verkt KernelEngine, Memory, Dream, and Stop-Gate."""

    def __init__(self, cfg: TelegramConfig) -> None:
        self._cfg = cfg
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(cfg.state_dir, 0o700)
        self._db = SqliteEngine(cfg.state_dir / "verkt.db")
        self._memory, self._dream = BitemporalMemoryStore(self._db), DreamConsolidator(self._db)
        self._audit, self._gate = SqliteSecurityAuditStore(self._db), AstStopGate()
        self._approvals = ApprovalTaskManager()
        self._ws_locks = WorkspaceLockManager()
        self._topics: TopicsRegistry | None = (
            load_topics_config(cfg.topics_config, state_dir=cfg.state_dir, deny_paths=cfg.deny_paths)
            if cfg.topics_config is not None
            else None
        )
        self._external_tools: tuple[ExternalToolSpec, ...] = ()
        if cfg.external_tools_config is not None:
            eff_deny = (*cfg.deny_paths, str(cfg.state_dir))
            self._external_tools = load_external_tools_config(cfg.external_tools_config, deny_paths=eff_deny)
            build_external_tools_plugin(self._external_tools, deny_paths=eff_deny)
        self._client: httpx.AsyncClient | None = None
        self._shared_backends: dict[EffortLevel, AcpPersistentBackend] = {}
        self._locks: OrderedDict[SessionKey, asyncio.Lock] = OrderedDict()
        self._history: OrderedDict[SessionKey, list[tuple[str, str]]] = OrderedDict()
        self._session_ids: OrderedDict[SessionKey, str] = OrderedDict()
        self._ro_override: OrderedDict[SessionKey, bool] = OrderedDict()
        self._ws_override: OrderedDict[SessionKey, Path] = OrderedDict()
        self._net_override: OrderedDict[SessionKey, bool] = OrderedDict()
        self._offset: int | None = None
        self._started, self._closed = False, False

    async def _init_tg_tables(self) -> None:
        def _ddl(conn: sqlite3.Connection) -> None:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS tg_kv ("
                "k TEXT PRIMARY KEY, v TEXT NOT NULL, updated_at_ms INTEGER NOT NULL"
                ") STRICT",
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS tg_channel_state ("
                "chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL DEFAULT 0, "
                "session_id TEXT NOT NULL, ro_override INTEGER, ws_override TEXT, "
                "net_override INTEGER, updated_at_ms INTEGER NOT NULL, "
                "PRIMARY KEY(chat_id, thread_id)"
                ") STRICT",
            )

        await self._db.run_write(_ddl)

    async def _save_offset(self, offset: int) -> None:
        now = _now_ms()
        q = (
            "INSERT INTO tg_kv(k, v, updated_at_ms) VALUES ('poll_offset', ?, ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v, updated_at_ms=excluded.updated_at_ms"
        )
        await self._db.run_write(lambda c: c.execute(q, (str(offset), now)))

    async def _save_channel_state(self, skey: SessionKey) -> None:
        sid = _lru_get(self._session_ids, skey, "")
        if not sid:
            sid = f"tg-{uuid.uuid4().hex}"
            _lru_set(self._session_ids, skey, sid)
        tid = 0 if skey[1] is None else skey[1]
        ro_val = (1 if self._ro_override[skey] else 0) if skey in self._ro_override else None
        ws_val = str(self._ws_override[skey]) if skey in self._ws_override else None
        net_val = (1 if self._net_override[skey] else 0) if skey in self._net_override else None
        now = _now_ms()
        q = (
            "INSERT INTO tg_channel_state("
            "chat_id, thread_id, session_id, ro_override, ws_override, net_override, updated_at_ms"
            ") VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(chat_id, thread_id) DO UPDATE SET "
            "session_id=excluded.session_id, ro_override=excluded.ro_override, "
            "ws_override=excluded.ws_override, net_override=excluded.net_override, "
            "updated_at_ms=excluded.updated_at_ms"
        )
        await self._db.run_write(lambda c: c.execute(q, (skey[0], tid, sid, ro_val, ws_val, net_val, now)))

    async def _ensure_session_id(self, skey: SessionKey) -> str:
        if skey in self._session_ids:
            self._session_ids.move_to_end(skey)
            return self._session_ids[skey]
        sid = f"tg-{uuid.uuid4().hex}"
        _lru_set(self._session_ids, skey, sid)
        await self._save_channel_state(skey)
        return sid

    async def _reload_persisted_state(self) -> None:
        off_row = await self._db.run_read(
            lambda c: c.execute("SELECT v FROM tg_kv WHERE k='poll_offset'").fetchone(),
        )
        if off_row is not None:
            raw_off = str(off_row["v"]).strip()
            if raw_off.isascii() and raw_off.isdigit():
                self._offset = int(raw_off)
        rows = await self._db.run_read(
            lambda c: [
                dict(r)
                for r in c.execute(
                    "SELECT chat_id, thread_id, session_id, ro_override, ws_override, net_override "
                    "FROM tg_channel_state ORDER BY updated_at_ms ASC",
                ).fetchall()
            ],
        )
        for row in rows:
            cid = int(row["chat_id"])
            tid_raw = int(row["thread_id"])
            skey: SessionKey = (cid, None if tid_raw == 0 else tid_raw)
            sid = str(row["session_id"]).strip()
            if sid and "\x00" not in sid:
                _lru_set(self._session_ids, skey, sid)
            if row["ro_override"] is not None:
                _lru_set(self._ro_override, skey, bool(int(row["ro_override"])))
            if row["net_override"] is not None:
                _lru_set(self._net_override, skey, bool(int(row["net_override"])))
            if row["ws_override"] is not None:
                raw_ws = str(row["ws_override"])
                valid_ws, reason = self._validate_ws_override(raw_ws, skey, allow_relative=False)
                if valid_ws is not None:
                    _lru_set(self._ws_override, skey, valid_ws)
                else:
                    await self._db.run_write(
                        lambda c, _cid=cid, _tid=tid_raw: c.execute(
                            "UPDATE tg_channel_state SET ws_override=NULL, updated_at_ms=? "
                            "WHERE chat_id=? AND thread_id=?",
                            (_now_ms(), _cid, _tid),
                        ),
                    )
                    await self._audit.log_event(
                        "PLUGIN_REJECTED",
                        {
                            "source": "channel_telegram",
                            "reason": "invalid_persisted_ws_override",
                            "detail": reason,
                            "chat_id": cid,
                            "thread_id": tid_raw,
                        },
                        now_ms=_now_ms(),
                    )

    async def start(self) -> None:
        if not self._started:
            await self._db.migrate()
            await self._init_tg_tables()
            await recover_all_orphaned_runs(
                SqliteRunStore(self._db), SqliteToolIntentStore(self._db), SqliteLaneLeaseStore(self._db),
            )
            await self._reload_persisted_state()
            t = httpx.Timeout(float(self._cfg.poll_timeout_sec) + 15.0, connect=10.0)
            self._client, self._started, self._closed = httpx.AsyncClient(timeout=t), True, False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed, self._started, client, self._client = True, False, self._client, None
        backends = list(self._shared_backends.values())
        self._shared_backends.clear()
        async with contextlib.AsyncExitStack() as stack:
            stack.push_async_callback(self._db.close)
            if client is not None:
                stack.push_async_callback(client.aclose)
            for backend in backends:
                stack.push_async_callback(backend.close)
            await self._approvals.close()

    def _get_shared_backend(self, effort: EffortLevel | None = None) -> AcpPersistentBackend | None:
        if self._cfg.backend != "acp-agy":
            return None
        eff = effort if effort is not None else self._cfg.effort
        if eff not in self._shared_backends:
            acp_bin = (self._cfg.cli_bin or os.environ.get("VERKT_ACP_BIN", "")).strip()
            if not acp_bin:
                raise dm.VerktError("cli_bin or VERKT_ACP_BIN is required for backend 'acp-agy'")
            oauth = self._cfg.acp_oauth_file or (os.environ.get("VERKT_ACP_OAUTH_FILE", "").strip() or None)
            self._shared_backends[eff] = AcpPersistentBackend(
                acp_bin, model=self._cfg.model, effort=eff,
                oauth_token_file=oauth, timeout_sec=self._cfg.timeout_sec,
            )
        return self._shared_backends[eff]

    async def __aenter__(self) -> TelegramChannelBot:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _topic_for(self, skey: SessionKey) -> TopicProfile | None:
        return self._topics.resolve(skey) if self._topics is not None else None

    def _ro_ceiling(self, skey: SessionKey) -> bool:
        topic = self._topic_for(skey)
        return self._cfg.readonly or bool(topic is not None and topic.readonly)

    def _is_readonly(self, skey: SessionKey) -> bool:
        return True if self._ro_ceiling(skey) else _lru_get(self._ro_override, skey, self._cfg.readonly)

    def _active_ws(self, skey: SessionKey) -> Path:
        topic = self._topic_for(skey)
        default_ws = topic.workspace if topic is not None else self._cfg.workspace
        return _lru_get(self._ws_override, skey, default_ws)

    def _net_ceiling(self, skey: SessionKey) -> bool:
        topic = self._topic_for(skey)
        topic_ok = True if (topic is None or topic.allow_network is None) else topic.allow_network
        return self._cfg.allow_network and topic_ok

    def _net_on(self, skey: SessionKey) -> bool:
        return self._net_ceiling(skey) and _lru_get(self._net_override, skey, True)

    def _host_ops_on(self, skey: SessionKey) -> bool:
        topic = self._topic_for(skey)
        topic_ok = True if (topic is None or topic.enable_host_ops is None) else topic.enable_host_ops
        return self._cfg.enable_host_ops and topic_ok

    def _memory_namespace(self, skey: SessionKey) -> str:
        if (topic := self._topic_for(skey)) is not None:
            return topic.memory_namespace
        if self._topics is not None and skey[1] is not None:
            return f"telegram:{skey[0]}:{skey[1]}"
        return _NAMESPACE

    def _active_ext_count(self, topic: TopicProfile | None) -> int:
        if not self._external_tools:
            return 0
        if topic is None or topic.allowed_external_tools is None:
            return len(self._external_tools)
        allowed = set(topic.allowed_external_tools)
        return sum(1 for s in self._external_tools if s.name in allowed or f"ext.{s.name}" in allowed)

    def _get_lock(self, skey: SessionKey) -> asyncio.Lock:
        lock = self._locks.setdefault(skey, asyncio.Lock())
        self._locks.move_to_end(skey)
        while len(self._locks) > _MAX_SESSIONS:
            evict_k = next((k for k, lk in self._locks.items() if k != skey and not lk.locked()), None)
            if evict_k is None:
                break
            del self._locks[evict_k]
        return lock

    def _record_history(self, skey: SessionKey, user_text: str, reply_text: str) -> None:
        hist = self._history.setdefault(skey, [])
        self._history.move_to_end(skey)
        hist.append((user_text[:_TURN_CLIP], reply_text[:_TURN_CLIP]))
        del hist[:-_MAX_HISTORY]
        while len(self._history) > _MAX_SESSIONS:
            self._history.popitem(last=False)

    def _log_err(self, label: str, exc: BaseException) -> None:
        sys.stderr.write(f"[verkt-telegram] {label}: {_redact_token(str(exc), self._cfg.bot_token)}\n")

    async def _api(self, method: str, payload: dict[str, Any], *, timeout: float | None = None) -> Any:
        if not self._started or self._client is None:
            await self.start()
        assert self._client is not None
        url = f"{self._cfg.api_base}/bot{self._cfg.bot_token}/{method}"
        try:
            resp = await self._client.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            body = cast(dict[str, Any], resp.json())
        except Exception as exc:
            raise RuntimeError(_redact_token(f"Telegram API {method} error: {exc}", self._cfg.bot_token)) from None
        if not isinstance(cast(object, body), dict) or not body.get("ok"):
            desc = _redact_token(str(body.get("description", "unknown error")), self._cfg.bot_token)
            raise RuntimeError(f"Telegram API {method} rejected: {desc}")
        return body.get("result")

    async def _send_message(self, chat_id: int, text: str, *, thread_id: int | None = None) -> None:
        safe = _redact_token(text, self._cfg.bot_token) or "(empty response)"
        base: dict[str, Any] = {"chat_id": chat_id, **({"message_thread_id": thread_id} if thread_id else {})}
        for chunk in _split_chunks(safe, _MAX_CHUNK_LEN):
            await self._api("sendMessage", {**base, "text": chunk}, timeout=30.0)

    async def _send_typing(self, chat_id: int, *, thread_id: int | None = None) -> None:
        extra: dict[str, Any] = {"message_thread_id": thread_id} if thread_id else {}
        try:
            await self._api("sendChatAction", {"chat_id": chat_id, "action": "typing", **extra}, timeout=10.0)
        except Exception as exc:
            self._log_err("typing failed", exc)

    def _validate_ws_override(
        self, raw: str, skey: SessionKey, *, allow_relative: bool = False,
    ) -> tuple[Path | None, str]:
        if not raw or "\x00" in raw:
            return None, "Rejected /cd: invalid path."
        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            if not allow_relative:
                return None, "Rejected /cd: path must be absolute."
            cand = self._active_ws(skey) / cand
        try:
            p = norm_path(str(cand))
        except ValueError:
            return None, "Rejected /cd: invalid path."
        st = self._cfg.state_dir
        if not p.is_dir():
            return None, f"Rejected /cd: not an existing directory: {p}"
        if st.is_relative_to(p) or p.is_relative_to(st):
            return None, "Rejected /cd: workspace cannot overlap state_dir."
        if p in _FORBIDDEN_CD or is_secret_path(str(p), "/") or is_denied_host_path(str(p), self._cfg.deny_paths):
            return None, f"Rejected /cd: forbidden path: {p}"
        topic = self._topic_for(skey)
        if topic is not None and topic.lock_workspace and not p.is_relative_to(topic.workspace):
            return None, f"Rejected /cd: workspace is locked to {topic.workspace}"
        return p, ""

    def _handle_cd(self, arg: str, skey: SessionKey) -> str:
        raw = arg.strip()
        if not raw:
            return f"workspace: {self._active_ws(skey)}"
        valid_p, err = self._validate_ws_override(raw, skey, allow_relative=True)
        if valid_p is None:
            return err
        _lru_set(self._ws_override, skey, valid_p)
        return f"Workspace changed to: {valid_p}"

    def _handle_net(self, arg: str, skey: SessionKey) -> str:
        mode = arg.strip().lower()
        ceil_on = self._net_ceiling(skey)
        if not mode:
            return f"network: {'ON' if self._net_on(skey) else 'OFF'} (ceiling: {'ON' if ceil_on else 'OFF'})"
        if mode == "off":
            _lru_set(self._net_override, skey, False)
            return "Session network set to OFF."
        if mode == "on":
            if not ceil_on:
                return "Rejected /net on: network ceiling is OFF for this bot/topic."
            _lru_set(self._net_override, skey, True)
            return "Session network set to ON."
        return "Usage: /net [on|off]"

    def _handle_topic_cmd(self, skey: SessionKey) -> str:
        if self._topics is None:
            return "No topics configured."
        if (topic := self._topic_for(skey)) is not None:
            eff = topic.effort or self._cfg.effort
            rr = topic.max_review_rounds if topic.max_review_rounds is not None else self._cfg.max_review_rounds
            return (
                f"topic: {topic.topic_id}\nworkspace: {topic.workspace}\nnamespace: {topic.memory_namespace}\n"
                f"lock_workspace: {topic.lock_workspace}\neffort: {eff}\nreview_rounds: {rr}"
            )
        names = ", ".join(p.topic_id for p in self._topics.list_profiles()) or "(none)"
        return f"No active topic for this session. Configured topics: {names}"

    def _handle_state_cmd(self, arg: str, skey: SessionKey) -> str:
        topic = self._topic_for(skey)
        if topic is None:
            return "No active topic profile for /state."
        state_path = default_topic_state_path(topic, state_dir=self._cfg.state_dir)
        raw = arg.strip()
        if not raw:
            try:
                allowed_root = (self._cfg.state_dir / "topics") if topic.state_md is None else None
                content = read_context_file_safe(state_path, allowed_root=allowed_root, deny_paths=self._cfg.deny_paths)
            except (PermissionError, ValueError, OSError) as exc:
                return f"Rejected /state read: {exc}"
            return content if (content and content.strip()) else "(empty topic state)"
        try:
            write_topic_state_safe(state_path, raw, state_dir=self._cfg.state_dir)
        except (PermissionError, ValueError, OSError) as exc:
            return f"Rejected /state write: {exc}"
        return f"Updated topic state ({topic.topic_id})."

    async def _handle_command(self, cmd: str, arg: str, *, uid: int, chat_id: int, skey: SessionKey) -> str:
        ro, ws = self._is_readonly(skey), self._active_ws(skey)
        topic, ns = self._topic_for(skey), self._memory_namespace(skey)
        if cmd in ("/start", "/help"):
            return (
                f"Verkt Telegram Channel ({'RO' if ro else 'RW'} · {self._cfg.backend})\nCommands:\n"
                "/status · /topic · /state [text] · /cd [path] · /net [on|off]\n/ro · /rw · /cancel · /reset\n"
                "/approve <id> · /deny <id>\n/remember <key> = <value> · /memory [query]\n"
                "/dream · /rollback <dream_id> · /gate"
            )
        if cmd == "/topic":
            return self._handle_topic_cmd(skey)
        if cmd == "/state":
            return self._handle_state_cmd(arg, skey)
        if cmd == "/status":
            facts = await self._memory.recall(dm.MemoryQuery(namespace=ns, query_text="", limit=1000))
            eff = topic.effort if (topic is not None and topic.effort is not None) else self._cfg.effort
            rr = (
                topic.max_review_rounds
                if (topic is not None and topic.max_review_rounds is not None)
                else self._cfg.max_review_rounds
            )
            lines = [
                f"workspace: {ws}", f"backend: {self._cfg.backend}", f"mode: {'RO' if ro else 'RW'}",
                f"network: {'ON' if self._net_on(skey) else 'OFF'}",
                f"host_ops: {'ON' if self._host_ops_on(skey) else 'OFF'}",
                f"trusted_facts: {len(facts)}", f"history_pairs: {len(self._history.get(skey, []))}",
                f"namespace: {ns}", f"effort: {eff}", f"review_rounds: {rr}",
            ]
            if topic is not None:
                lines.append(f"topic: {topic.topic_id}")
            if (ext_cnt := self._active_ext_count(topic)) > 0:
                lines.append(f"ext_tools: {ext_cnt}")
            return "\n".join(lines)
        if cmd in ("/approve", "/deny"):
            return self._approvals.resolve(skey, arg, approve=(cmd == "/approve"), uid=uid)
        if cmd == "/cancel":
            return "Cancelled active run." if self._approvals.cancel_chat(skey) else "No active run in this chat."
        if cmd == "/cd":
            reply = self._handle_cd(arg, skey)
            if reply.startswith("Workspace changed to:"):
                await self._save_channel_state(skey)
            return reply
        if cmd == "/net":
            reply = self._handle_net(arg, skey)
            if reply.startswith("Session network set to"):
                await self._save_channel_state(skey)
            return reply
        if cmd == "/remember":
            key, sep, val = arg.partition("=")
            key, val = key.strip(), val.strip()
            if not sep or not key or not val:
                return "Usage: /remember <key> = <value>"
            now = _now_ms()
            await self._memory.upsert(dm.MemoryFact(
                fact_id=uuid.uuid4().hex, namespace=ns, entity_key=key, value_text=val,
                source_kind="user_explicit", provenance_ref=f"tg:{uid}:{chat_id}",
                trust_level=dm.TrustLevel.TRUSTED, valid_from_ms=now, tx_from_ms=now,
            ))
            return f"Remembered (TRUSTED): {key} = {val}"
        if cmd == "/memory":
            q = dm.MemoryQuery(ns, arg.strip(), include_quarantined=False, limit=8)
            facts = await self._memory.recall(q)
            return "\n".join(f"- {f.entity_key} = {f.value_text}" for f in facts) if facts else "No TRUSTED memories."
        if cmd == "/dream":
            res = await self._dream.consolidate(namespace=ns, now_ms=_now_ms())
            h = f"{res.state_hash_before[:12]} -> {res.state_hash_after[:12]}"
            return f"Dream consolidated: {res.consolidated_count} duplicate(s)\ndream_id: {res.dream_id}\nhash: {h}"
        if cmd == "/rollback":
            if not (dream_id := arg.strip()):
                return "Usage: /rollback <dream_id>"
            try:
                await self._dream.rollback(dream_id, now_ms=_now_ms())
            except (dm.VerktError, ValueError) as exc:
                return f"Rollback failed: {exc}"
            return f"Rolled back dream_id: {dream_id}"
        if cmd == "/gate":
            ok, violations = await asyncio.to_thread(self._gate.verify_worktree, str(ws))
            if ok:
                return "Stop-Gate: PASS (0 violations)"
            return f"Stop-Gate: FAIL ({len(violations)} violation(s))\n" + "\n".join(f"- {v}" for v in violations[:20])
        if cmd in ("/ro", "/rw"):
            if cmd == "/rw" and self._ro_ceiling(skey):
                return "Rejected /rw: readonly ceiling is enforced for this bot/topic."
            _lru_set(self._ro_override, skey, cmd == "/ro")
            await self._save_channel_state(skey)
            return f"Session mode set to {'RO (read-only)' if cmd == '/ro' else 'RW (read-write)'}."
        if cmd == "/reset":
            self._history.pop(skey, None)
            _lru_set(self._session_ids, skey, f"tg-{uuid.uuid4().hex}")
            await self._save_channel_state(skey)
            return "Session dialogue history cleared (SQLite memory preserved)."
        return f"Unknown command: {cmd}. Send /help for available commands."

    async def _handle_text(
        self, text: str, *, chat_id: int, thread_id: int | None, skey: SessionKey,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        await self._send_typing(chat_id, thread_id=thread_id)
        topic, ns = self._topic_for(skey), self._memory_namespace(skey)
        sections: list[str] = []
        if topic is not None:
            try:
                sections.extend(
                    build_topic_context_sections(topic, state_dir=self._cfg.state_dir, deny_paths=self._cfg.deny_paths),
                )
            except PermissionError as exc:
                return f"Topic context rejected (PermissionError): {_redact_token(str(exc), self._cfg.bot_token)}"
        facts = await self._memory.recall(dm.MemoryQuery(ns, text, include_quarantined=False, limit=5))
        if facts:
            sections.append("[Trusted Memory]\n" + "\n".join(f"- {f.entity_key}: {f.value_text}" for f in facts))
        if skey in self._history:
            self._history.move_to_end(skey)
        if recent := self._history.get(skey, [])[-_PROMPT_HISTORY:]:
            hist_s = "\n\n".join(f"User: {u[:_TURN_CLIP]}\nAssistant: {a[:_TURN_CLIP]}" for u, a in recent)
            sections.append(f"[Recent Dialogue]\n{hist_s}")
        sections.append(f"[User Message]\n{text}")
        ws, ro, net = self._active_ws(skey), self._is_readonly(skey), self._net_on(skey)
        host_ops = self._host_ops_on(skey)
        eff = topic.effort if (topic is not None and topic.effort is not None) else self._cfg.effort
        rr = (
            topic.max_review_rounds
            if (topic is not None and topic.max_review_rounds is not None)
            else self._cfg.max_review_rounds
        )
        use_gate, t0 = (self._cfg.stop_gate and (ws / ".git").exists()), time.monotonic()

        async def _approve(intent: dm.ToolIntent, decision: dm.PolicyDecision) -> str | None:
            r_args = _redact_token(clean_cut_redact(intent.args_canonical_json)[0], self._cfg.bot_token)[:1500]
            msg = (
                f"Approval required\ntool: {intent.tool_name}\nreason: {decision.reason}\n"
                f"taint: {intent.taint_at_call.value}\nargs: {r_args}\n/approve {{req_id}}\n/deny {{req_id}}"
            )
            return await self._approvals.request_approval(
                skey, lambda m: self._send_message(chat_id, m, thread_id=thread_id),
                msg, timeout_sec=self._cfg.approval_timeout_sec,
            )

        try:
            session_id = await self._ensure_session_id(skey)
            async with self._ws_locks.acquire(ws, readonly=ro):
                res = await run_agent_task(
                    prompt="\n\n".join(sections), workspace=ws, state_dir=self._cfg.state_dir,
                    backend=self._cfg.backend, model=self._cfg.model, cli_bin=self._cfg.cli_bin,
                    effort=eff, acp_oauth_file=self._cfg.acp_oauth_file,
                    model_backend=self._get_shared_backend(eff),
                    readonly=ro, stop_gate=use_gate, timeout_sec=self._cfg.timeout_sec,
                    allow_network=net, enable_host_ops=host_ops,
                    host_deny_paths=self._cfg.deny_paths, protected_units=self._cfg.protected_units,
                    external_tools=self._external_tools,
                    allowed_external_tools=topic.allowed_external_tools if topic is not None else None,
                    max_review_rounds=rr,
                    mandate_approver=_approve, cancel_event=cancel_event,
                    db=self._db, session_id=session_id, lane_key=f"tg:{chat_id}:{thread_id or 0}",
                )
        except Exception as exc:
            return f"Agent run failed ({type(exc).__name__}): {_redact_token(str(exc), self._cfg.bot_token)}"
        elapsed = max(0.0, time.monotonic() - t0)
        body = str(res.get("final_text") or "").strip()
        if not body and res.get("error_detail"):
            body = f"Error ({res.get('error_code', 'FAILED')}): {res['error_detail']}"
        body = _redact_token(body or "(empty response)", self._cfg.bot_token)
        self._record_history(skey, text, body)
        tok = raw_tok if type(raw_tok := res.get("total_tokens", 0)) is int else 0
        gate_ch = "✓" if bool(res.get("stop_gate_passed", False)) else "✗"
        return f"{body}\n\n⚡ Verkt · {elapsed:.1f}s · {tok} tok · bwrap {'RO' if ro else 'RW'} · gate {gate_ch}"

    async def handle_update(self, update: dict[str, Any], *, background_text: bool = False) -> None:
        if not self._started:
            await self.start()
        if not isinstance(cast(object, update), dict) or not isinstance(msg_obj := update.get("message"), dict):
            return
        msg = cast(dict[str, Any], msg_obj)
        chat_id = cast(dict[str, Any], c).get("id") if isinstance(c := msg.get("chat"), dict) else None
        if type(chat_id) is not int:
            return
        uid: object = cast(dict[str, Any], s).get("id") if isinstance(s := msg.get("from"), dict) else None
        if type(uid) is not int or uid not in self._cfg.allowed_user_ids:
            safe_uid: Any = uid if (uid is None or isinstance(uid, (int, str, bool))) else str(uid)
            await self._audit.log_event(
                "PLUGIN_REJECTED", {"source": "channel_telegram", "rejected_user_id": safe_uid}, now_ms=_now_ms(),
            )
            return
        if not isinstance(raw_text := msg.get("text"), str) or not (text := raw_text.strip()):
            return
        raw_tid = msg.get("message_thread_id")
        thread_id = raw_tid if (type(raw_tid) is int and raw_tid > 0) else None
        skey: SessionKey = (chat_id, thread_id)
        if text.startswith("/"):
            head, _, tail = text.partition(" ")
            cmd = head.split("@", 1)[0].lower()
            if cmd in _CONTROL_CMDS:
                reply = await self._handle_command(cmd, tail, uid=uid, chat_id=chat_id, skey=skey)
                await self._send_message(chat_id, reply, thread_id=thread_id)
                return
            if background_text and self._approvals.has_active_task(skey):
                busy = "A task is already running in this chat. Send /cancel to stop it."
                await self._send_message(chat_id, busy, thread_id=thread_id)
                return
            async with self._get_lock(skey):
                reply = await self._handle_command(cmd, tail, uid=uid, chat_id=chat_id, skey=skey)
                await self._send_message(chat_id, reply, thread_id=thread_id)
            return
        async def _run_text(cancel_ev: asyncio.Event | None = None) -> None:
            async with self._get_lock(skey):
                reply = await self._handle_text(
                    text, chat_id=chat_id, thread_id=thread_id, skey=skey, cancel_event=cancel_ev,
                )
                await self._send_message(chat_id, reply, thread_id=thread_id)

        if background_text:
            if self._approvals.start_chat_task(skey, _run_text) is None:
                busy = "A task is already running in this chat. Send /cancel to stop it."
                await self._send_message(chat_id, busy, thread_id=thread_id)
            return
        await _run_text()

    async def poll_once(self, *, background_text: bool = False) -> int:
        payload: dict[str, Any] = {"timeout": self._cfg.poll_timeout_sec, "allowed_updates": ["message"]}
        if self._offset is not None:
            payload["offset"] = self._offset
        result = await self._api("getUpdates", payload)
        if not isinstance(result, list):
            return 0
        count = 0
        for item in cast(list[object], result):
            if isinstance(item, dict):
                upd = cast(dict[str, Any], item)
                if type(upd_id := upd.get("update_id")) is int:
                    new_offset = upd_id + 1 if self._offset is None else max(self._offset, upd_id + 1)
                    if new_offset != self._offset:
                        self._offset = new_offset
                        await self._save_offset(new_offset)
                await self.handle_update(upd, background_text=background_text)
                count += 1
        return count

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        await self.start()
        try:
            while stop_event is None or not stop_event.is_set():
                tasks: set[asyncio.Task[Any]] = {poll_task := asyncio.create_task(self.poll_once(background_text=True))}
                if stop_event is not None:
                    tasks.add(asyncio.create_task(stop_event.wait()))
                try:
                    done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    if poll_task in done and (exc := poll_task.exception()) is not None:
                        raise exc
                except Exception as exc:
                    self._log_err("poll error", exc)
                    with contextlib.suppress(TimeoutError):
                        await (asyncio.sleep(2.0) if stop_event is None else asyncio.wait_for(stop_event.wait(), 2.0))
                finally:
                    for t in tasks:
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await t
        finally:
            await self.close()


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="verkt-telegram", description="Run Verkt out-of-process Telegram channel.")
    for flag in ("--workspace", "--state-dir"):
        p.add_argument(flag, required=True)
    p.add_argument("--backend", default="cli-gemini", choices=tuple(sorted(VALID_BACKENDS)))
    for flag in ("--model", "--cli-bin", "--acp-oauth-file", "--topics-config", "--external-tools-config"):
        p.add_argument(flag, default=None)
    p.add_argument("--effort", default=None, choices=tuple(sorted(VALID_EFFORTS)))
    p.add_argument("--max-review-rounds", type=int, default=0)
    for flag in ("--readonly", "--no-stop-gate", "--enable-host-ops", "--allow-network"):
        p.add_argument(flag, action="store_true")
    p.add_argument("--deny-path", action="append", default=[])
    p.add_argument("--protected-unit", action="append", default=[])
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--approval-timeout", type=float, default=120.0)
    return p.parse_args(argv)


def _require_cli_path(flag: str, raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"{flag} must be a non-empty path")
    return Path(raw)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    token, raw_ids = os.environ.get("VERKT_TG_BOT_TOKEN", ""), os.environ.get("VERKT_TG_ALLOWED_USER_IDS", "")
    try:
        cfg = TelegramConfig(
            bot_token=token, allowed_user_ids=_parse_allowed_user_ids(raw_ids),
            workspace=_require_cli_path("--workspace", args.workspace),
            state_dir=_require_cli_path("--state-dir", args.state_dir),
            backend=cast(BackendName, args.backend), model=args.model, cli_bin=args.cli_bin,
            effort=validate_effort(args.effort or os.environ.get("VERKT_EFFORT", "").strip() or "low"),
            acp_oauth_file=args.acp_oauth_file or (os.environ.get("VERKT_ACP_OAUTH_FILE", "").strip() or None),
            readonly=bool(args.readonly), stop_gate=not bool(args.no_stop_gate), timeout_sec=float(args.timeout),
            enable_host_ops=bool(args.enable_host_ops), allow_network=bool(args.allow_network),
            deny_paths=tuple(args.deny_path), protected_units=tuple(args.protected_unit),
            approval_timeout_sec=float(args.approval_timeout),
            topics_config=_require_cli_path("--topics-config", args.topics_config) if args.topics_config else None,
            external_tools_config=(
                _require_cli_path("--external-tools-config", args.external_tools_config)
                if args.external_tools_config
                else None
            ),
            max_review_rounds=int(args.max_review_rounds),
        )

        async def _run() -> None:
            stop_ev, loop = asyncio.Event(), asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError):
                    loop.add_signal_handler(sig, stop_ev.set)
            await TelegramChannelBot(cfg).run_forever(stop_event=stop_ev)

        asyncio.run(_run())
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        sys.stderr.write(f"verkt-telegram error: {_redact_token(str(exc), token)}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

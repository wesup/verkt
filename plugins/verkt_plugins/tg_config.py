"""Configuration, LRU helpers, SQLite persistence, and CLI parser for Verkt Telegram channel."""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
import urllib.parse
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from verkt.domain import models as dm
from verkt.domain.security import norm_path
from verkt.security.sanitizer import clean_cut_redact
from verkt.storage.engine import SqliteEngine
from verkt_plugins.backend_acp import VALID_EFFORTS, AcpPersistentBackend, EffortLevel, validate_effort
from verkt_plugins.external_tools import ExternalToolSpec
from verkt_plugins.profile_topics import TopicProfile, build_topic_context_sections
from verkt_plugins.review_loop import validate_max_review_rounds
from verkt_plugins.runner import VALID_BACKENDS, BackendName

NAMESPACE = "telegram"
CONTROL_CMDS = frozenset({
    "/approve", "/deny", "/cancel", "/steer", "/bg", "/jobs", "/schedule",
    "/start", "/help", "/status", "/topic", "/cost", "/metrics",
})
VALID_STT_BACKENDS = frozenset({"auto", "faster_whisper", "openai_api", "none"})
SttBackendName = Literal["auto", "faster_whisper", "openai_api", "none"]
FORBIDDEN_CD = frozenset(Path(p) for p in ("/", "/etc", "/proc", "/sys", "/dev", "/boot", "/usr", "/var"))
MAX_CHUNK_LEN, MAX_HISTORY, PROMPT_HISTORY, TURN_CLIP, MAX_SESSIONS = 3900, 20, 4, 800, 256
SessionKey = tuple[int, int | None]


def now_ms() -> int:
    return max(1, int(time.time() * 1000))


def lru_get[T](store: OrderedDict[SessionKey, T], key: SessionKey, default: T) -> T:
    if key in store:
        store.move_to_end(key)
        return store[key]
    return default


def lru_set[T](store: OrderedDict[SessionKey, T], key: SessionKey, val: T) -> None:
    store[key] = val
    store.move_to_end(key)
    while len(store) > MAX_SESSIONS:
        store.popitem(last=False)


def redact_token(text: str, token: str) -> str:
    if not token:
        return text
    out = text.replace(token, "[REDACTED]")
    quoted = urllib.parse.quote(token, safe="")
    return out.replace(quoted, "[REDACTED]") if quoted and quoted != token else out


def split_chunks(text: str, max_len: int = MAX_CHUNK_LEN) -> list[str]:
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


def parse_allowed_user_ids(raw: str) -> frozenset[int]:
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
    enable_win_ops: bool = False
    allow_network: bool = False
    deny_paths: tuple[str, ...] = ()
    protected_units: tuple[str, ...] = ()
    approval_timeout_sec: float = 120.0
    topics_config: Path | None = None
    external_tools_config: Path | None = None
    max_review_rounds: int = 0
    stt_backend: SttBackendName = "auto"
    stt_model: str = "base"
    stt_api_base: str = ""
    stt_api_key: str = field(default="", repr=False)
    max_media_bytes: int = 20 * 1024 * 1024
    first_event_timeout_sec: float = 45.0
    abort_grace_sec: float = 10.0
    enable_bg_jobs: bool = True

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
        for bn, bv in (
            ("readonly", self.readonly),
            ("stop_gate", self.stop_gate),
            ("enable_host_ops", self.enable_host_ops),
            ("enable_win_ops", self.enable_win_ops),
            ("allow_network", self.allow_network),
            ("enable_bg_jobs", self.enable_bg_jobs),
        ):
            if type(bv) is not bool:
                raise ValueError(f"{bn} must be a boolean")
        dm.require_pos_finite_float("timeout_sec", self.timeout_sec)
        dm.require_pos_int("poll_timeout_sec", self.poll_timeout_sec)
        dm.require_pos_finite_float("approval_timeout_sec", self.approval_timeout_sec)
        dm.require_pos_int("max_media_bytes", self.max_media_bytes)
        dm.require_pos_finite_float("first_event_timeout_sec", self.first_event_timeout_sec)
        dm.require_pos_finite_float("abort_grace_sec", self.abort_grace_sec)
        if not isinstance(cast(object, self.stt_backend), str) or self.stt_backend not in VALID_STT_BACKENDS:
            raise ValueError(f"Unsupported stt_backend: {self.stt_backend!r}")
        if not isinstance(cast(object, self.stt_model), str) or not self.stt_model.strip() or "\x00" in self.stt_model:
            raise ValueError("stt_model must be a non-empty string without NUL")
        for sn_s, sv_s in (("stt_api_base", self.stt_api_base), ("stt_api_key", self.stt_api_key)):
            if not isinstance(cast(object, sv_s), str) or "\x00" in sv_s:
                raise ValueError(f"{sn_s} must be a string without NUL")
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


async def init_tg_tables(db: SqliteEngine) -> None:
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

    await db.run_write(_ddl)


async def save_poll_offset(db: SqliteEngine, offset: int) -> None:
    now = now_ms()
    q = (
        "INSERT INTO tg_kv(k, v, updated_at_ms) VALUES ('poll_offset', ?, ?) "
        "ON CONFLICT(k) DO UPDATE SET v=excluded.v, updated_at_ms=excluded.updated_at_ms"
    )
    await db.run_write(lambda c: c.execute(q, (str(offset), now)))


async def load_poll_offset(db: SqliteEngine) -> int | None:
    off_row = await db.run_read(
        lambda c: c.execute("SELECT v FROM tg_kv WHERE k='poll_offset'").fetchone(),
    )
    if off_row is not None:
        raw_off = str(off_row["v"]).strip()
        if raw_off.isascii() and raw_off.isdigit():
            return int(raw_off)
    return None


async def save_channel_state(
    db: SqliteEngine,
    skey: SessionKey,
    *,
    session_id: str,
    ro_override: bool | None,
    ws_override: Path | None,
    net_override: bool | None,
) -> None:
    tid = 0 if skey[1] is None else skey[1]
    ro_val = (1 if ro_override else 0) if ro_override is not None else None
    ws_val = str(ws_override) if ws_override is not None else None
    net_val = (1 if net_override else 0) if net_override is not None else None
    now = now_ms()
    q = (
        "INSERT INTO tg_channel_state("
        "chat_id, thread_id, session_id, ro_override, ws_override, net_override, updated_at_ms"
        ") VALUES (?,?,?,?,?,?,?) "
        "ON CONFLICT(chat_id, thread_id) DO UPDATE SET "
        "session_id=excluded.session_id, ro_override=excluded.ro_override, "
        "ws_override=excluded.ws_override, net_override=excluded.net_override, "
        "updated_at_ms=excluded.updated_at_ms"
    )
    await db.run_write(lambda c: c.execute(q, (skey[0], tid, session_id, ro_val, ws_val, net_val, now)))


async def load_channel_states(db: SqliteEngine) -> list[dict[str, Any]]:
    return await db.run_read(
        lambda c: [
            dict(r)
            for r in c.execute(
                "SELECT chat_id, thread_id, session_id, ro_override, ws_override, net_override "
                "FROM tg_channel_state ORDER BY updated_at_ms ASC",
            ).fetchall()
        ],
    )


async def clear_ws_override(db: SqliteEngine, *, chat_id: int, thread_id: int) -> None:
    await db.run_write(
        lambda c: c.execute(
            "UPDATE tg_channel_state SET ws_override=NULL, updated_at_ms=? WHERE chat_id=? AND thread_id=?",
            (now_ms(), chat_id, thread_id),
        ),
    )


def format_agent_reply(
    res: dict[str, Any], *, bot_token: str, elapsed: float, readonly: bool,
) -> tuple[str, str]:
    body = str(res.get("final_text") or "").strip()
    if not body and res.get("error_detail"):
        body = f"Error ({res.get('error_code', 'FAILED')}): {res['error_detail']}"
    body = redact_token(body or "(empty response)", bot_token)
    tok = raw_tok if type(raw_tok := res.get("total_tokens", 0)) is int else 0
    gate_ch = "✓" if bool(res.get("stop_gate_passed", False)) else "✗"
    footer = f"⚡ Verkt · {elapsed:.1f}s · {tok} tok · bwrap {'RO' if readonly else 'RW'} · gate {gate_ch}"
    return body, f"{body}\n\n{footer}"


def format_approval_prompt(
    intent: dm.ToolIntent, decision: dm.PolicyDecision, *, bot_token: str,
) -> str:
    r_args = redact_token(clean_cut_redact(intent.args_canonical_json)[0], bot_token)[:1500]
    return (
        f"Approval required\ntool: {intent.tool_name}\nreason: {decision.reason}\n"
        f"taint: {intent.taint_at_call.value}\nargs: {r_args}\n/approve {{req_id}}\n/deny {{req_id}}"
    )


def build_prompt_sections(
    text: str,
    *,
    topic: TopicProfile | None,
    state_dir: Path,
    deny_paths: tuple[str, ...],
    facts: Sequence[dm.MemoryFact],
    recent_history: Sequence[tuple[str, str]],
) -> list[str]:
    sections: list[str] = []
    if topic is not None:
        sections.extend(build_topic_context_sections(topic, state_dir=state_dir, deny_paths=deny_paths))
    if facts:
        sections.append("[Trusted Memory]\n" + "\n".join(f"- {f.entity_key}: {f.value_text}" for f in facts))
    if recent_history:
        hist_s = "\n\n".join(f"User: {u[:TURN_CLIP]}\nAssistant: {a[:TURN_CLIP]}" for u, a in recent_history)
        sections.append(f"[Recent Dialogue]\n{hist_s}")
    sections.append(f"[User Message]\n{text}")
    return sections


def parse_incoming_message(update: dict[str, Any]) -> tuple[int, object, str | None, int | None] | None:
    if not isinstance(cast(object, update), dict) or not isinstance(msg_obj := update.get("message"), dict):
        return None
    msg = cast(dict[str, Any], msg_obj)
    chat_id = cast(dict[str, Any], c).get("id") if isinstance(c := msg.get("chat"), dict) else None
    if type(chat_id) is not int:
        return None
    uid: object = cast(dict[str, Any], s).get("id") if isinstance(s := msg.get("from"), dict) else None
    raw_text = msg.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) else None
    raw_tid = msg.get("message_thread_id")
    thread_id = raw_tid if (type(raw_tid) is int and raw_tid > 0) else None
    return chat_id, uid, text or None, thread_id


def count_active_ext_tools(external_tools: Sequence[ExternalToolSpec], topic: TopicProfile | None) -> int:
    if not external_tools:
        return 0
    if topic is None or topic.allowed_external_tools is None:
        return len(external_tools)
    allowed = set(topic.allowed_external_tools)
    return sum(1 for s in external_tools if s.name in allowed or f"ext.{s.name}" in allowed)


def build_shared_acp_backend(cfg: TelegramConfig, eff: EffortLevel) -> AcpPersistentBackend:
    acp_bin = (cfg.cli_bin or os.environ.get("VERKT_ACP_BIN", "")).strip()
    if not acp_bin:
        raise dm.VerktError("cli_bin or VERKT_ACP_BIN is required for backend 'acp-agy'")
    oauth = cfg.acp_oauth_file or (os.environ.get("VERKT_ACP_OAUTH_FILE", "").strip() or None)
    return AcpPersistentBackend(
        acp_bin, model=cfg.model, effort=eff, oauth_token_file=oauth, timeout_sec=cfg.timeout_sec,
    )


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="verkt-telegram", description="Run Verkt out-of-process Telegram channel.")
    for flag in ("--workspace", "--state-dir"):
        p.add_argument(flag, required=True)
    p.add_argument("--backend", default="cli-gemini", choices=tuple(sorted(VALID_BACKENDS)))
    for flag in ("--model", "--cli-bin", "--acp-oauth-file", "--topics-config", "--external-tools-config"):
        p.add_argument(flag, default=None)
    p.add_argument("--effort", default=None, choices=tuple(sorted(VALID_EFFORTS)))
    p.add_argument("--max-review-rounds", type=int, default=0)
    for flag in ("--readonly", "--no-stop-gate", "--enable-host-ops", "--enable-win-ops", "--allow-network"):
        p.add_argument(flag, action="store_true")
    p.add_argument("--deny-path", action="append", default=[])
    p.add_argument("--protected-unit", action="append", default=[])
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--approval-timeout", type=float, default=120.0)
    p.add_argument("--stt-backend", default="auto", choices=tuple(sorted(VALID_STT_BACKENDS)))
    p.add_argument("--stt-model", default="base")
    p.add_argument("--stt-api-base", default="")
    p.add_argument("--stt-api-key", default="")
    p.add_argument("--max-media-bytes", type=int, default=20 * 1024 * 1024)
    p.add_argument("--first-event-timeout", type=float, default=45.0)
    p.add_argument("--abort-grace", type=float, default=10.0)
    p.add_argument("--no-bg-jobs", action="store_true")
    return p.parse_args(argv)


def require_cli_path(flag: str, raw: object) -> Path:
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise ValueError(f"{flag} must be a non-empty path")
    return Path(raw)


def build_config_from_cli(argv: Sequence[str] | None) -> tuple[TelegramConfig, str]:
    args = parse_args(argv)
    token = os.environ.get("VERKT_TG_BOT_TOKEN", "")
    raw_ids = os.environ.get("VERKT_TG_ALLOWED_USER_IDS", "")
    cfg = TelegramConfig(
        bot_token=token,
        allowed_user_ids=parse_allowed_user_ids(raw_ids),
        workspace=require_cli_path("--workspace", args.workspace),
        state_dir=require_cli_path("--state-dir", args.state_dir),
        backend=cast(BackendName, args.backend),
        model=args.model,
        cli_bin=args.cli_bin,
        effort=validate_effort(args.effort or os.environ.get("VERKT_EFFORT", "").strip() or "low"),
        acp_oauth_file=args.acp_oauth_file or (os.environ.get("VERKT_ACP_OAUTH_FILE", "").strip() or None),
        readonly=bool(args.readonly),
        stop_gate=not bool(args.no_stop_gate),
        timeout_sec=float(args.timeout),
        enable_host_ops=bool(args.enable_host_ops),
        enable_win_ops=bool(args.enable_win_ops),
        allow_network=bool(args.allow_network),
        deny_paths=tuple(args.deny_path),
        protected_units=tuple(args.protected_unit),
        approval_timeout_sec=float(args.approval_timeout),
        topics_config=require_cli_path("--topics-config", args.topics_config) if args.topics_config else None,
        external_tools_config=(
            require_cli_path("--external-tools-config", args.external_tools_config)
            if args.external_tools_config
            else None
        ),
        max_review_rounds=int(args.max_review_rounds),
        stt_backend=cast(SttBackendName, args.stt_backend),
        stt_model=str(args.stt_model),
        stt_api_base=str(args.stt_api_base),
        stt_api_key=str(args.stt_api_key or os.environ.get("VERKT_STT_API_KEY", "")),
        max_media_bytes=int(args.max_media_bytes),
        first_event_timeout_sec=float(args.first_event_timeout),
        abort_grace_sec=float(args.abort_grace),
        enable_bg_jobs=not bool(args.no_bg_jobs),
    )
    return cfg, token

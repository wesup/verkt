"""Out-of-process Telegram Bot channel for Verkt (long-polling, strict allowlist, SQLite WAL)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, cast

import httpx

from verkt.aci.stop_gate import AstStopGate
from verkt.kernel.recovery import recover_all_orphaned_runs
from verkt.memory.dream import DreamConsolidator
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import (
    SqliteArtifactStore,
    SqliteLaneLeaseStore,
    SqliteRunStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)
from verkt_plugins import tg_config as _tgc
from verkt_plugins.backend_acp import AcpPersistentBackend, EffortLevel
from verkt_plugins.bg_jobs import BackgroundJobWorker, BgJobRecord, BgJobStore
from verkt_plugins.external_tools import ExternalToolSpec, build_external_tools_plugin, load_external_tools_config
from verkt_plugins.profile_topics import TopicProfile, TopicsHotReloader, TopicsRegistry, WorkspaceLockManager
from verkt_plugins.scheduler import ScheduleStore
from verkt_plugins.tg_approvals import ApprovalTaskManager
from verkt_plugins.tg_commands import CommandContext, handle_command, reload_persisted_state
from verkt_plugins.tg_config import SessionKey as SessionKey
from verkt_plugins.tg_config import TelegramConfig as TelegramConfig
from verkt_plugins.tg_media import ExtractedTgInput, extract_telegram_message_input
from verkt_plugins.tg_turn_exec import (
    TurnExecDeps,
    execute_bg_job_turn,
    execute_foreground_turn,
    handle_callback_query,
    send_formatted_reply,
)

# Legacy private re-exports for tests
_MAX_SESSIONS = _tgc.MAX_SESSIONS
_TURN_CLIP = _tgc.TURN_CLIP
_parse_allowed_user_ids = _tgc.parse_allowed_user_ids
_redact_token = _tgc.redact_token
_split_chunks = _tgc.split_chunks
_BUSY_MSG = "A task is already running in this chat. Send /cancel to stop it."


class TelegramChannelBot:
    """Out-of-process Telegram Bot driving Verkt KernelEngine, Memory, Dream, Stop-Gate, and Wave B."""

    def __init__(self, cfg: TelegramConfig, *, http_client: httpx.AsyncClient | None = None) -> None:
        self._cfg = cfg
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(cfg.state_dir, 0o700)
        self._db = SqliteEngine(cfg.state_dir / "verkt.db")
        self._memory, self._dream = BitemporalMemoryStore(self._db), DreamConsolidator(self._db)
        self._audit, self._gate = SqliteSecurityAuditStore(self._db), AstStopGate()
        self._artifacts = SqliteArtifactStore(self._db, cfg.state_dir / "blobs")
        self._bg_jobs, self._schedules = BgJobStore(self._db), ScheduleStore(self._db)
        self._approvals, self._ws_locks = ApprovalTaskManager(), WorkspaceLockManager()
        self._topics_reloader: TopicsHotReloader | None = (
            TopicsHotReloader(cfg.topics_config, state_dir=cfg.state_dir, deny_paths=cfg.deny_paths)
            if cfg.topics_config is not None
            else None
        )
        self._topics: TopicsRegistry | None = self._topics_reloader.current if self._topics_reloader else None
        self._external_tools: tuple[ExternalToolSpec, ...] = ()
        self._plugin_closers: list[Callable[[], Awaitable[None]]] = []
        if cfg.external_tools_config is not None:
            eff_deny = (*cfg.deny_paths, str(cfg.state_dir))
            self._external_tools = load_external_tools_config(cfg.external_tools_config, deny_paths=eff_deny)
            _, ext_inv = build_external_tools_plugin(self._external_tools, deny_paths=eff_deny)
            self._plugin_closers.append(ext_inv.aclose)
        self._client: httpx.AsyncClient | None = http_client
        self._owns_client = http_client is None
        self._shared_backends: dict[EffortLevel, AcpPersistentBackend] = {}
        self._locks: OrderedDict[SessionKey, asyncio.Lock] = OrderedDict()
        self._history: OrderedDict[SessionKey, list[tuple[str, str]]] = OrderedDict()
        self._session_ids: OrderedDict[SessionKey, str] = OrderedDict()
        self._ro_override: OrderedDict[SessionKey, bool] = OrderedDict()
        self._ws_override: OrderedDict[SessionKey, Path] = OrderedDict()
        self._net_override: OrderedDict[SessionKey, bool] = OrderedDict()
        self._offset: int | None = None
        self._started, self._closed = False, False
        self._bg_worker: BackgroundJobWorker | None = (
            BackgroundJobWorker(
                self._bg_jobs, self._schedules, execute_job=self._execute_bg_job,
                wake_callback=self._wake_bg_job, is_foreground_busy=self._is_foreground_busy,
            )
            if cfg.enable_bg_jobs
            else None
        )

    async def _save_channel_state(self, skey: SessionKey) -> None:
        sid = _tgc.lru_get(self._session_ids, skey, "")
        if not sid:
            sid = f"tg-{uuid.uuid4().hex}"
            _tgc.lru_set(self._session_ids, skey, sid)
        await _tgc.save_channel_state(
            self._db, skey, session_id=sid,
            ro_override=self._ro_override.get(skey),
            ws_override=self._ws_override.get(skey),
            net_override=self._net_override.get(skey),
        )

    async def _ensure_session_id(self, skey: SessionKey) -> str:
        if skey in self._session_ids:
            self._session_ids.move_to_end(skey)
            return self._session_ids[skey]
        sid = f"tg-{uuid.uuid4().hex}"
        _tgc.lru_set(self._session_ids, skey, sid)
        await self._save_channel_state(skey)
        return sid

    async def start(self) -> None:
        if not self._started:
            await self._db.migrate()
            await _tgc.init_tg_tables(self._db)
            await self._bg_jobs.ensure_schema()
            await self._schedules.ensure_schema()
            await self._bg_jobs.recover_stale_running()
            await recover_all_orphaned_runs(
                SqliteRunStore(self._db), SqliteToolIntentStore(self._db), SqliteLaneLeaseStore(self._db),
            )
            self._offset = await reload_persisted_state(
                db=self._db, audit=self._audit, cfg=self._cfg,
                session_ids=self._session_ids, ro_override=self._ro_override,
                net_override=self._net_override, ws_override=self._ws_override,
                active_ws_fn=self._active_ws, topic_fn=self._topic_for,
            )
            if self._client is None:
                t = httpx.Timeout(float(self._cfg.poll_timeout_sec) + 15.0, connect=10.0)
                self._client, self._owns_client = httpx.AsyncClient(timeout=t), True
            self._started, self._closed = True, False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed, self._started = True, False
        client = self._client
        if self._owns_client:
            self._client = None
        backends = list(self._shared_backends.values())
        self._shared_backends.clear()
        closers = list(self._plugin_closers)
        self._plugin_closers.clear()
        async with contextlib.AsyncExitStack() as stack:
            stack.push_async_callback(self._db.close)
            if self._owns_client and client is not None:
                stack.push_async_callback(client.aclose)
            for backend in backends:
                stack.push_async_callback(backend.close)
            for close_cb in closers:
                stack.push_async_callback(close_cb)
            if self._bg_worker is not None:
                await self._bg_worker.stop()
            await self._approvals.close()

    def _get_shared_backend(self, effort: EffortLevel | None = None) -> AcpPersistentBackend | None:
        if self._cfg.backend != "acp-agy":
            return None
        eff = effort if effort is not None else self._cfg.effort
        if eff not in self._shared_backends:
            self._shared_backends[eff] = _tgc.build_shared_acp_backend(self._cfg, eff)
        return self._shared_backends[eff]

    async def __aenter__(self) -> TelegramChannelBot:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _refresh_topics(self) -> TopicsRegistry | None:
        if self._topics_reloader is None:
            return self._topics
        prev_err = self._topics_reloader.last_error
        self._topics, _ = self._topics_reloader.maybe_reload()
        err = self._topics_reloader.last_error
        if err and err != prev_err:
            self._log_err("topics reload failed", RuntimeError(err))
        return self._topics

    def _topic_for(self, skey: SessionKey) -> TopicProfile | None:
        topics = self._refresh_topics()
        return topics.resolve(skey) if topics is not None else None

    def _ro_ceiling(self, skey: SessionKey) -> bool:
        topic = self._topic_for(skey)
        return self._cfg.readonly or bool(topic is not None and topic.readonly)

    def _is_readonly(self, skey: SessionKey) -> bool:
        return True if self._ro_ceiling(skey) else _tgc.lru_get(self._ro_override, skey, self._cfg.readonly)

    def _active_ws(self, skey: SessionKey) -> Path:
        topic = self._topic_for(skey)
        return _tgc.lru_get(self._ws_override, skey, topic.workspace if topic is not None else self._cfg.workspace)

    def _net_ceiling(self, skey: SessionKey) -> bool:
        topic = self._topic_for(skey)
        topic_ok = True if (topic is None or topic.allow_network is None) else topic.allow_network
        return self._cfg.allow_network and topic_ok

    def _net_on(self, skey: SessionKey) -> bool:
        return self._net_ceiling(skey) and _tgc.lru_get(self._net_override, skey, True)

    def _host_ops_on(self, skey: SessionKey) -> bool:
        topic = self._topic_for(skey)
        topic_ok = True if (topic is None or topic.enable_host_ops is None) else topic.enable_host_ops
        return self._cfg.enable_host_ops and topic_ok

    def _memory_namespace(self, skey: SessionKey) -> str:
        if (topic := self._topic_for(skey)) is not None:
            return topic.memory_namespace
        return f"telegram:{skey[0]}:{skey[1]}" if (self._topics is not None and skey[1] is not None) else _tgc.NAMESPACE

    def _active_ext_count(self, topic: TopicProfile | None) -> int:
        return _tgc.count_active_ext_tools(self._external_tools, topic)

    def _get_lock(self, skey: SessionKey) -> asyncio.Lock:
        lock = self._locks.setdefault(skey, asyncio.Lock())
        self._locks.move_to_end(skey)
        while len(self._locks) > _MAX_SESSIONS:
            evict_k = next((k for k, lk in self._locks.items() if k != skey and not lk.locked()), None)
            if evict_k is None:
                break
            del self._locks[evict_k]
        return lock

    def _is_foreground_busy(self, chat_id: int, thread_id: int, workspace: str) -> bool:
        skey: SessionKey = (chat_id, thread_id if thread_id > 0 else None)
        if self._approvals.has_active_run(skey):
            return True
        lk = self._locks.get(skey)
        if lk is not None and lk.locked():
            return True
        return any(lock.locked() and str(self._active_ws(k)) == workspace for k, lock in self._locks.items())

    def _record_history(self, skey: SessionKey, user_text: str, reply_text: str) -> None:
        hist = self._history.setdefault(skey, [])
        self._history.move_to_end(skey)
        hist.append((user_text[:_TURN_CLIP], reply_text[:_TURN_CLIP]))
        del hist[:-_tgc.MAX_HISTORY]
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
        for chunk in _split_chunks(safe, _tgc.MAX_CHUNK_LEN):
            await self._api("sendMessage", {**base, "text": chunk}, timeout=30.0)

    async def _send_typing(self, chat_id: int, *, thread_id: int | None = None) -> None:
        extra: dict[str, Any] = {"message_thread_id": thread_id} if thread_id else {}
        try:
            await self._api("sendChatAction", {"chat_id": chat_id, "action": "typing", **extra}, timeout=10.0)
        except Exception as exc:
            self._log_err("typing failed", exc)

    def _turn_deps(self) -> TurnExecDeps:
        assert self._client is not None
        return TurnExecDeps(
            cfg=self._cfg, db=self._db, memory=self._memory, artifacts=self._artifacts,
            approvals=self._approvals, ws_locks=self._ws_locks, external_tools=self._external_tools,
            client=self._client, api_fn=self._api, get_shared_backend=self._get_shared_backend,
            ensure_session_id=self._ensure_session_id,
        )

    async def _execute_bg_job(self, job: BgJobRecord, cancel_event: asyncio.Event) -> tuple[bool, str]:
        if not self._started or self._client is None:
            await self.start()
        skey: SessionKey = (job.chat_id, job.thread_id if job.thread_id > 0 else None)
        topic = self._topic_for(skey)
        return await execute_bg_job_turn(
            self._turn_deps(), job, cancel_event, topic=topic, ro=self._is_readonly(skey),
            net=self._net_on(skey), host_ops=self._host_ops_on(skey),
            allowed_external_tools=(topic.allowed_external_tools if topic is not None else None),
            active_ws=self._active_ws(skey),
        )

    async def _wake_bg_job(self, job: BgJobRecord, ok: bool, summary: str) -> None:
        if not self._started or self._client is None:
            await self.start()
        assert self._client is not None
        status_label = "COMPLETED" if ok else job.status
        msg = f"[Background job {job.job_id} · {status_label}]\n\n{summary}"
        tid = job.thread_id if job.thread_id > 0 else None
        await send_formatted_reply(self._api, self._client, self._cfg, job.chat_id, msg, thread_id=tid)

    async def _handle_command(self, cmd: str, arg: str, *, uid: int, chat_id: int, skey: SessionKey) -> str:
        topic = self._topic_for(skey)
        ctx = CommandContext(
            cfg=self._cfg, memory=self._memory, dream=self._dream, gate=self._gate,
            approvals=self._approvals, topics=self._topics, history=self._history,
            session_ids=self._session_ids, ro_override=self._ro_override,
            ws_override=self._ws_override, net_override=self._net_override,
            save_channel_state=self._save_channel_state, topic=topic,
            ns=self._memory_namespace(skey), ro=self._is_readonly(skey),
            ro_ceiling=self._ro_ceiling(skey), ws=self._active_ws(skey),
            net_on=self._net_on(skey), net_ceiling=self._net_ceiling(skey),
            host_ops_on=self._host_ops_on(skey), ext_count=self._active_ext_count(topic),
            bg_jobs=self._bg_jobs if self._cfg.enable_bg_jobs else None,
            schedules=self._schedules if self._cfg.enable_bg_jobs else None,
            bg_worker=self._bg_worker,
            ensure_session_id=self._ensure_session_id,
            db=self._db,
        )
        return await handle_command(ctx, cmd, arg, uid=uid, chat_id=chat_id, skey=skey)

    async def _handle_turn(
        self, extracted: ExtractedTgInput, *, chat_id: int, thread_id: int | None,
        skey: SessionKey, cancel_event: asyncio.Event | None = None,
    ) -> str:
        await self._send_typing(chat_id, thread_id=thread_id)
        if skey in self._history:
            self._history.move_to_end(skey)
        recent = list(self._history.get(skey, [])[-_tgc.PROMPT_HISTORY:])
        prompt_text, body, reply = await execute_foreground_turn(
            self._turn_deps(), extracted, chat_id=chat_id, thread_id=thread_id, skey=skey,
            topic=self._topic_for(skey), ns=self._memory_namespace(skey), ws=self._active_ws(skey),
            ro=self._is_readonly(skey), net=self._net_on(skey), host_ops=self._host_ops_on(skey),
            recent_history=recent, cancel_event=cancel_event,
        )
        if prompt_text:
            self._record_history(skey, prompt_text, body)
        return reply

    async def handle_update(self, update: dict[str, Any], *, background_text: bool = False) -> None:
        if not self._started:
            await self.start()
        self._refresh_topics()
        if not isinstance(cast(object, update), dict):
            return
        if isinstance(cb_obj := update.get("callback_query"), dict):
            await handle_callback_query(
                cast(dict[str, Any], cb_obj),
                cfg=self._cfg, audit=self._audit, approvals=self._approvals, api_fn=self._api,
            )
            return
        if not isinstance(msg_obj := update.get("message"), dict):
            return
        msg = cast(dict[str, Any], msg_obj)
        chat_id = cast(dict[str, Any], c).get("id") if isinstance(c := msg.get("chat"), dict) else None
        if type(chat_id) is not int:
            return
        uid: object = cast(dict[str, Any], s).get("id") if isinstance(s := msg.get("from"), dict) else None
        if type(uid) is not int or uid not in self._cfg.allowed_user_ids:
            safe_uid: Any = uid if (uid is None or isinstance(uid, (int, str, bool))) else str(uid)
            await self._audit.log_event(
                "PLUGIN_REJECTED", {"source": "channel_telegram", "rejected_user_id": safe_uid}, now_ms=_tgc.now_ms(),
            )
            return
        raw_tid = msg.get("message_thread_id")
        thread_id = raw_tid if (type(raw_tid) is int and raw_tid > 0) else None
        extracted = extract_telegram_message_input(msg)
        if not extracted.text and not extracted.media_refs:
            return
        skey: SessionKey = (chat_id, thread_id)
        if extracted.text.startswith("/") and not extracted.media_refs:
            head, _, tail = extracted.text.partition(" ")
            cmd = head.split("@", 1)[0].lower()
            if cmd in _tgc.CONTROL_CMDS:
                reply = await self._handle_command(cmd, tail, uid=uid, chat_id=chat_id, skey=skey)
                await self._send_message(chat_id, reply, thread_id=thread_id)
                return
            if background_text and self._approvals.has_active_task(skey):
                await self._send_message(chat_id, _BUSY_MSG, thread_id=thread_id)
                return
            async with self._get_lock(skey):
                reply = await self._handle_command(cmd, tail, uid=uid, chat_id=chat_id, skey=skey)
                await self._send_message(chat_id, reply, thread_id=thread_id)
            return

        async def _run_turn(cancel_ev: asyncio.Event | None = None) -> None:
            async with self._get_lock(skey):
                reply = await self._handle_turn(
                    extracted, chat_id=chat_id, thread_id=thread_id, skey=skey, cancel_event=cancel_ev,
                )
                assert self._client is not None
                await send_formatted_reply(self._api, self._client, self._cfg, chat_id, reply, thread_id=thread_id)

        if background_text:
            if self._approvals.start_chat_task(skey, _run_turn) is None:
                await self._send_message(chat_id, _BUSY_MSG, thread_id=thread_id)
            return
        await _run_turn()

    async def poll_once(self, *, background_text: bool = False) -> int:
        allowed = ["message", "callback_query"]
        payload: dict[str, Any] = {"timeout": self._cfg.poll_timeout_sec, "allowed_updates": allowed}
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
                        await _tgc.save_poll_offset(self._db, new_offset)
                await self.handle_update(upd, background_text=background_text)
                count += 1
        return count

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        await self.start()
        if self._bg_worker is not None:
            await self._bg_worker.start()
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


def main(argv: Sequence[str] | None = None) -> int:
    token = os.environ.get("VERKT_TG_BOT_TOKEN", "")
    try:
        cfg, token = _tgc.build_config_from_cli(argv)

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

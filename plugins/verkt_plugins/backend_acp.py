"""Persistent isolated ACP stdio JSON-RPC ModelBackend with worker pool, effort routing, and KV-cache reuse."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from verkt.context.prefix import estimate_tokens
from verkt.domain.models import (
    CapabilityMatrix,
    LlmCallPurpose,
    LlmUsage,
    VerktError,
    require_pos_finite_float,
    require_pos_int,
)
from verkt_plugins.acp_transport import _ENV_ALLOWLIST as _ENV_ALLOWLIST
from verkt_plugins.acp_transport import _FORMAT_REPAIR_NUDGE as _FORMAT_REPAIR_NUDGE
from verkt_plugins.acp_transport import _MODEL_ID_RE as _MODEL_ID_RE
from verkt_plugins.acp_transport import _STDERR_MAX_BYTES as _STDERR_MAX_BYTES
from verkt_plugins.acp_transport import _STDERR_TAIL_CHARS as _STDERR_TAIL_CHARS
from verkt_plugins.acp_transport import _STRICT_SETTINGS as _STRICT_SETTINGS
from verkt_plugins.acp_transport import _AcpSession as _AcpSession
from verkt_plugins.acp_transport import _AcpWorker as _AcpWorker
from verkt_plugins.acp_transport import _build_env as _build_env
from verkt_plugins.acp_transport import _canonical_json as _canonical_json
from verkt_plugins.acp_transport import _drain_stderr as _drain_stderr
from verkt_plugins.acp_transport import _ensure_started_locked as _ensure_started_locked
from verkt_plugins.acp_transport import _extract_usage as _extract_usage
from verkt_plugins.acp_transport import _prepare_home as _prepare_home
from verkt_plugins.acp_transport import _remaining_timeout as _remaining_timeout
from verkt_plugins.acp_transport import _resolve_acp_bin as _resolve_acp_bin
from verkt_plugins.acp_transport import _resolve_oauth_file as _resolve_oauth_file
from verkt_plugins.acp_transport import _rpc_call_locked as _rpc_call_locked
from verkt_plugins.acp_transport import _SessionKey as _SessionKey
from verkt_plugins.acp_transport import _sha256_json as _sha256_json
from verkt_plugins.acp_transport import _teardown_worker_locked as _teardown_worker_locked
from verkt_plugins.acp_transport import _TransportClosedError as _TransportClosedError
from verkt_plugins.backend_cli import JSON_CONTRACT_PROMPT, parse_cli_response

__all__ = [
    "VALID_EFFORTS",
    "AcpPersistentBackend",
    "EffortLevel",
    "_AcpSession",
    "_AcpWorker",
    "_TransportClosedError",
    "_extract_usage",
    "validate_effort",
]

EffortLevel = Literal["low", "medium", "high"]
VALID_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})


def validate_effort(val: object) -> EffortLevel:
    if not isinstance(val, str) or val not in VALID_EFFORTS:
        raise ValueError(f"effort must be one of {sorted(VALID_EFFORTS)}, got {val!r}")
    return cast(EffortLevel, val)


def _default_effort_map(effort: EffortLevel) -> dict[LlmCallPurpose, EffortLevel]:
    return {
        LlmCallPurpose.MAIN_LOOP: effort,
        LlmCallPurpose.SUBAGENT_RO: "high" if effort == "high" else "medium",
        LlmCallPurpose.SUBAGENT_WORKTREE: effort,
        LlmCallPurpose.COMPACTION: "low",
    }


def _serialize_content_block(block: object) -> str:
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return str(block)
    b = cast(dict[str, Any], block)
    btype = b.get("type")
    if btype == "text":
        txt = b.get("text")
        return txt if isinstance(txt, str) else ""
    if btype in ("image", "document"):
        fn_v, mime_v, aid_v, sz_v = b.get("filename"), b.get("mime_type"), b.get("artifact_id"), b.get("byte_size")
        fn = fn_v if isinstance(fn_v, str) and fn_v else "unnamed"
        mime = mime_v if isinstance(mime_v, str) and mime_v else "application/octet-stream"
        aid = aid_v if isinstance(aid_v, str) and aid_v else "inline"
        sz = str(sz_v) if (type(sz_v) is int and sz_v >= 0) else "unknown"
        return f"[ATTACHED {btype} filename={fn} mime={mime} artifact_id={aid} bytes={sz}]"
    safe = {str(k): v for k, v in b.items() if k != "data_b64"}
    return json.dumps(safe, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _serialize_acp_message(msg: dict[str, Any]) -> dict[str, Any]:
    content: object = msg.get("content")
    if not isinstance(content, list):
        return msg
    parts = [_serialize_content_block(b) for b in cast(list[object], content)]
    return {**msg, "content": "\n".join(parts)}


class AcpPersistentBackend:
    """Implements verkt.domain.protocols.ModelBackend over a bounded pool of isolated ACP stdio workers."""

    def __init__(
        self,
        acp_bin: str,
        *,
        model: str | None = None,
        effort: EffortLevel = "low",
        effort_by_purpose: Mapping[LlmCallPurpose, EffortLevel] | None = None,
        oauth_token_file: str | Path | None = None,
        acp_args: Sequence[str] = ("acp", "--stdio", "--sandbox", "--log-file", "/dev/null"),
        timeout_sec: float = 90.0,
        max_context_tokens: int = 128_000,
        max_sessions: int = 6,
        max_workers: int = 4,
    ) -> None:
        self._acp_bin = _resolve_acp_bin(acp_bin)
        if model is not None and (not isinstance(cast(object, model), str) or _MODEL_ID_RE.fullmatch(model) is None):
            raise VerktError(f"Invalid model: {model!r}")
        self._model = model
        self._effort: EffortLevel = validate_effort(effort)
        eff_map: dict[LlmCallPurpose, EffortLevel] = _default_effort_map(self._effort)
        if effort_by_purpose is not None:
            for k, v in effort_by_purpose.items():
                if not isinstance(cast(object, k), LlmCallPurpose):
                    raise ValueError(f"effort_by_purpose key must be LlmCallPurpose, got {k!r}")
                eff_map[k] = validate_effort(v)
        self._effort_by_purpose: dict[LlmCallPurpose, EffortLevel] = eff_map
        self._oauth_file = _resolve_oauth_file(oauth_token_file)
        if isinstance(acp_args, (str, bytes)):
            raise ValueError("acp_args must be a sequence of argument strings")
        args_tuple = tuple(acp_args)
        if any(not isinstance(cast(object, a), str) or "\x00" in a for a in args_tuple):
            raise ValueError("acp_args must contain strings without NUL")
        self._acp_args = args_tuple
        require_pos_finite_float("timeout_sec", timeout_sec)
        require_pos_int("max_context_tokens", max_context_tokens)
        require_pos_int("max_sessions", max_sessions)
        require_pos_int("max_workers", max_workers)
        self._timeout_sec, self._max_sessions, self._max_workers = float(timeout_sec), max_sessions, max_workers
        self._cap = CapabilityMatrix(
            provider_id="acp-agy", model_id=self._model or "acp-agy",
            max_context_tokens=max_context_tokens, supports_tools=True,
            supports_prompt_cache=True, supports_strict_json=True,
            input_usd_per_1m=0.0, cached_input_usd_per_1m=0.0, output_usd_per_1m=0.0,
        )
        self._pool_cond = asyncio.Condition()
        self._workers: list[_AcpWorker] = []

    def capabilities(self) -> CapabilityMatrix:
        return self._cap

    def resolve_effort(self, purpose: LlmCallPurpose) -> EffortLevel:
        if not isinstance(cast(object, purpose), LlmCallPurpose):
            raise ValueError(f"purpose must be LlmCallPurpose, got {purpose!r}")
        return self._effort_by_purpose.get(purpose, self._effort)

    async def __aenter__(self) -> AcpPersistentBackend:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        async with self._pool_cond:
            workers = list(self._workers)
            self._workers.clear()
            self._pool_cond.notify_all()
        for w in workers:
            async with w.lock:
                await _teardown_worker_locked(w)

    async def aclose(self) -> None:
        await self.close()

    async def _create_session_locked(self, worker: _AcpWorker, resolved_effort: EffortLevel, deadline: float) -> str:
        assert worker.work_dir is not None
        res, _ = await _rpc_call_locked(
            worker, "session/new", {"cwd": str(worker.work_dir), "mcpServers": []}, deadline=deadline,
        )
        sid: object = cast(dict[str, Any], res).get("sessionId") if isinstance(res, dict) else None
        if not isinstance(sid, str) or not sid.strip():
            raise VerktError(f"ACP session/new returned invalid sessionId: {res!r}")
        if self._model is not None:
            await _rpc_call_locked(
                worker, "session/set_model", {"sessionId": sid, "modelId": self._model}, deadline=deadline,
            )
        await _rpc_call_locked(
            worker,
            "session/set_config_option",
            {"sessionId": sid, "configId": "thought_level", "value": resolved_effort},
            deadline=deadline,
        )
        return sid

    async def _acquire_worker(
        self,
        key: _SessionKey,
        deadline: float,
        cancel_event: asyncio.Event | None,
    ) -> _AcpWorker:
        cancel_notifier: asyncio.Task[None] | None = None
        if cancel_event is not None:
            async def _notify_on_cancel() -> None:
                await cancel_event.wait()
                async with self._pool_cond:
                    self._pool_cond.notify_all()

            cancel_notifier = asyncio.create_task(_notify_on_cancel())
        try:
            async with self._pool_cond:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("ACP backend call cancelled while waiting for worker")
                    affinity = next((w for w in self._workers if not w.busy and key in w.sessions), None)
                    if affinity is not None:
                        affinity.busy = True
                        return affinity
                    idle = next(
                        (w for w in self._workers if not w.busy and w.proc is not None and w.proc.returncode is None),
                        None,
                    )
                    if idle is None:
                        idle = next((w for w in self._workers if not w.busy), None)
                    if idle is not None:
                        idle.busy = True
                        return idle
                    if len(self._workers) < self._max_workers:
                        worker = _AcpWorker(busy=True)
                        self._workers.append(worker)
                        return worker
                    rem = _remaining_timeout(deadline)
                    await asyncio.wait_for(self._pool_cond.wait(), timeout=rem)
        finally:
            if cancel_notifier is not None and not cancel_notifier.done():
                cancel_notifier.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await cancel_notifier

    async def _release_worker(self, worker: _AcpWorker) -> None:
        async with self._pool_cond:
            worker.busy = False
            self._pool_cond.notify_all()

    async def _execute_rpc_turn_locked(
        self,
        worker: _AcpWorker,
        *,
        key: _SessionKey,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        resolved_effort: EffortLevel,
        deadline: float,
        on_delta: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> tuple[str, object, _AcpSession, bool, str, int, list[str], list[int]]:
        reused_proc = await _ensure_started_locked(
            worker,
            acp_bin=self._acp_bin,
            acp_args=self._acp_args,
            oauth_file=self._oauth_file,
            deadline=deadline,
        )
        ser_prefix = [_serialize_acp_message(m) for m in frozen_prefix]
        ser_timeline = [_serialize_acp_message(m) for m in timeline]
        ser_tail = [_serialize_acp_message(m) for m in ephemeral_tail]
        tl_hashes = [_sha256_json(m) for m in ser_timeline]
        tl_tokens = [estimate_tokens(_canonical_json(m)) for m in ser_timeline]
        prefix_tokens = estimate_tokens(_canonical_json({
            "instruction": JSON_CONTRACT_PROMPT, "tools": list(tools), "prefix": ser_prefix,
        }))

        for attempt in range(2):
            sess = worker.sessions.get(key)
            can_reuse = (
                sess is not None
                and len(tl_hashes) >= len(sess.sent_timeline_hashes)
                and tl_hashes[: len(sess.sent_timeline_hashes)] == sess.sent_timeline_hashes
            )
            try:
                if can_reuse and sess is not None:
                    worker.sessions.move_to_end(key)
                    delta = ser_timeline[len(sess.sent_timeline_hashes) :]
                    prompt_obj: dict[str, Any] = {
                        "instruction": JSON_CONTRACT_PROMPT, "delta_messages": [*delta, *ser_tail],
                    }
                    cached_tok = sess.sent_prefix_tokens + sum(sess.sent_timeline_tokens)
                    sid, is_delta = sess.session_id, True
                else:
                    sid = await self._create_session_locked(worker, resolved_effort, deadline)
                    prompt_obj = {
                        "instruction": JSON_CONTRACT_PROMPT, "tools": list(tools),
                        "messages": [*ser_prefix, *ser_timeline, *ser_tail],
                    }
                    cached_tok, is_delta = 0, False
                    sess = _AcpSession(sid, [], prefix_tokens, [])
                    worker.sessions[key] = sess
                    worker.sessions.move_to_end(key)
                    while len(worker.sessions) > self._max_sessions:
                        worker.sessions.popitem(last=False)
                prompt_text = json.dumps(prompt_obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                result, streamed = await _rpc_call_locked(
                    worker,
                    "session/prompt",
                    {"sessionId": sid, "prompt": [{"type": "text", "text": prompt_text}]},
                    deadline=deadline, collect_chunks=True, session_id=sid, on_delta=on_delta,
                )
            except _TransportClosedError:
                if attempt == 0 and reused_proc:
                    await _teardown_worker_locked(worker)
                    reused_proc = await _ensure_started_locked(
                        worker,
                        acp_bin=self._acp_bin,
                        acp_args=self._acp_args,
                        oauth_file=self._oauth_file,
                        deadline=deadline,
                    )
                    continue
                raise

            res_text: object = cast(dict[str, Any], result).get("text") if isinstance(result, dict) else None
            out_text = streamed or (res_text if isinstance(res_text, str) else "")
            return out_text, cast(object, result), sess, is_delta, prompt_text, cached_tok, tl_hashes, tl_tokens
        raise VerktError("ACP transport retry exhausted")

    async def _run_cancellable_rpc_locked[T](
        self,
        worker: _AcpWorker,
        coro: Coroutine[Any, Any, T],
        cancel_event: asyncio.Event | None,
    ) -> T:
        rpc_task: asyncio.Task[T] = asyncio.create_task(coro)
        cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
        try:
            if cancel_task is None:
                return await rpc_task
            done, _ = await asyncio.wait({rpc_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
            if cancel_task in done and cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("ACP backend call cancelled via cancel_event")
            return await rpc_task
        except asyncio.CancelledError:
            rpc_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await rpc_task
            await _teardown_worker_locked(worker)
            raise
        except TimeoutError as exc:
            rpc_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await rpc_task
            await _teardown_worker_locked(worker)
            raise VerktError(f"ACP backend timed out after {self._timeout_sec}s") from exc
        except Exception:
            if not rpc_task.done():
                rpc_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await rpc_task
            await _teardown_worker_locked(worker)
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await cancel_task

    async def complete(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (),
        tools: Sequence[dict[str, Any]] = (),
        purpose: LlmCallPurpose = LlmCallPurpose.MAIN_LOOP,
        cancel_event: asyncio.Event | None = None,
        on_delta: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> tuple[dict[str, Any], LlmUsage]:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("ACP backend call cancelled before start")
        resolved_effort = self.resolve_effort(purpose)
        key: _SessionKey = (
            _sha256_json(list(frozen_prefix)), _sha256_json(list(tools)), resolved_effort, purpose.value,
        )
        t0 = time.monotonic()
        deadline = t0 + self._timeout_sec
        try:
            worker = await self._acquire_worker(key, deadline, cancel_event)
        except TimeoutError as exc:
            raise VerktError(f"ACP backend timed out after {self._timeout_sec}s") from exc

        retry_result: object | None = None
        retry_out_text: str | None = None
        try:
            async with worker.lock:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("ACP backend call cancelled while waiting for worker lock")
                out_text, result, sess, is_delta, prompt_text, cached_tok, tl_hashes, tl_tokens = (
                    await self._run_cancellable_rpc_locked(
                        worker,
                        self._execute_rpc_turn_locked(
                            worker, key=key, frozen_prefix=frozen_prefix, timeline=timeline,
                            ephemeral_tail=ephemeral_tail, tools=tools, resolved_effort=resolved_effort,
                            deadline=deadline, on_delta=on_delta,
                        ),
                        cancel_event,
                    )
                )

                # Parse model output OUTSIDE transport teardown so malformed JSON/tool args keep worker alive.
                try:
                    parsed = parse_cli_response(out_text)
                except VerktError:
                    if cancel_event is not None and cancel_event.is_set():
                        await _teardown_worker_locked(worker)
                        raise asyncio.CancelledError("ACP backend call cancelled before format-repair nudge") from None
                    retry_result, retry_streamed = await self._run_cancellable_rpc_locked(
                        worker,
                        _rpc_call_locked(
                            worker,
                            "session/prompt",
                            {
                                "sessionId": sess.session_id,
                                "prompt": [{"type": "text", "text": _FORMAT_REPAIR_NUDGE}],
                            },
                            deadline=deadline,
                            collect_chunks=True,
                            session_id=sess.session_id,
                            on_delta=on_delta,
                        ),
                        cancel_event,
                    )
                    retry_res_text: object = (
                        cast(dict[str, Any], retry_result).get("text") if isinstance(retry_result, dict) else None
                    )
                    retry_out_text = retry_streamed or (retry_res_text if isinstance(retry_res_text, str) else "")
                    try:
                        parsed = parse_cli_response(retry_out_text)
                    except Exception:
                        worker.sessions.pop(key, None)
                        raise
                except Exception:
                    worker.sessions.pop(key, None)
                    raise

                if is_delta:
                    sess.sent_timeline_hashes.extend(tl_hashes[len(sess.sent_timeline_hashes) :])
                    sess.sent_timeline_tokens.extend(tl_tokens[len(sess.sent_timeline_tokens) :])
                else:
                    sess.sent_timeline_hashes, sess.sent_timeline_tokens = list(tl_hashes), list(tl_tokens)
        finally:
            await self._release_worker(worker)

        in_tok, real_cached, write_tok, out_tok = _extract_usage(
            result,
            est_in=cached_tok + estimate_tokens(prompt_text),
            est_cached=cached_tok,
            est_out=estimate_tokens(out_text),
        )
        if retry_out_text is not None:
            retry_cached_est = in_tok + out_tok
            r_in, r_cached, r_write, r_out = _extract_usage(
                cast(object, retry_result),
                est_in=retry_cached_est + estimate_tokens(_FORMAT_REPAIR_NUDGE),
                est_cached=retry_cached_est,
                est_out=estimate_tokens(retry_out_text),
            )
            in_tok += r_in
            real_cached += r_cached
            write_tok += r_write
            out_tok += r_out
        lat_ms = max(0, int((time.monotonic() - t0) * 1000))
        return parsed, LlmUsage(
            input_tokens=in_tok, cached_input_tokens=real_cached,
            cache_write_tokens=write_tok, output_tokens=out_tok, cost_usd=0.0, latency_ms=lat_ms,
        )

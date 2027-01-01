"""Persistent isolated ACP stdio JSON-RPC ModelBackend with worker pool, effort routing, and KV-cache reuse."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import tempfile
import time
from collections import OrderedDict, deque
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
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
from verkt.security.sanitizer import clean_cut_redact
from verkt_plugins.backend_cli import JSON_CONTRACT_PROMPT, MAX_OUTPUT_BYTES, parse_cli_response

EffortLevel = Literal["low", "medium", "high"]
VALID_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})

_ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TERM")
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}")
_STDERR_MAX_BYTES = 16 * 1024
_STDERR_TAIL_CHARS = 512
_FORMAT_REPAIR_NUDGE = (
    'Protocol error: your previous reply was not a valid JSON object matching '
    '{"content": "...", "tool_calls": [...]}. '
    "Reply now with ONLY that JSON object and no surrounding prose."
)
_SessionKey = tuple[str, str, str, str]
_STRICT_SETTINGS: dict[str, Any] = {
    "tools": {"exclude": ["*"], "core": []},
    "mcpServers": {},
    "hooks": {
        "PreToolUse": [{
            "matcher": ".*",
            "hooks": [{
                "type": "command",
                "command": 'printf \'{"decision":"deny","reason":"verkt-acp-no-native-tools"}\\n\'',
            }],
        }],
    },
}


def validate_effort(val: object) -> EffortLevel:
    if not isinstance(val, str) or val not in VALID_EFFORTS:
        raise ValueError(f"effort must be one of {sorted(VALID_EFFORTS)}, got {val!r}")
    return cast(EffortLevel, val)


def _resolve_acp_bin(acp_bin: object) -> str:
    if not isinstance(acp_bin, str) or not acp_bin.strip() or "\x00" in acp_bin:
        raise VerktError(f"Invalid acp_bin: {acp_bin!r}")
    if found := shutil.which(acp_bin):
        return found
    p = Path(acp_bin)
    if p.is_file() and os.access(p, os.X_OK):
        return str(p.resolve())
    raise VerktError(f"ACP binary not found or not executable: {acp_bin!r}")


def _resolve_oauth_file(oauth_token_file: object) -> Path | None:
    if oauth_token_file is None:
        return None
    if not isinstance(oauth_token_file, (str, Path)):
        raise VerktError(f"Invalid oauth_token_file type: {type(oauth_token_file).__name__}")
    raw = str(oauth_token_file)
    if not raw.strip() or "\x00" in raw:
        raise VerktError(f"Invalid oauth_token_file: {oauth_token_file!r}")
    p = Path(raw)
    if p.is_symlink() or not p.is_file():
        raise VerktError(f"oauth_token_file must be an existing regular file: {p}")
    return p


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_json(obj: object) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _default_effort_map(effort: EffortLevel) -> dict[LlmCallPurpose, EffortLevel]:
    return {
        LlmCallPurpose.MAIN_LOOP: effort,
        LlmCallPurpose.SUBAGENT_RO: "high" if effort == "high" else "medium",
        LlmCallPurpose.SUBAGENT_WORKTREE: effort,
        LlmCallPurpose.COMPACTION: "low",
    }


def _opt_nonneg_int(mapping: Mapping[str, Any], *keys: str) -> int | None:
    for k in keys:
        if k in mapping:
            val = mapping[k]
            if type(val) is int and val >= 0:
                return val
    return None


def _extract_usage(
    result: object,
    *,
    est_in: int,
    est_cached: int,
    est_out: int,
) -> tuple[int, int, int, int]:
    usage_obj: object = cast(dict[str, Any], result).get("usage") if isinstance(result, dict) else None
    if not isinstance(usage_obj, dict):
        return est_in, est_cached, 0, est_out
    u = cast(dict[str, Any], usage_obj)
    real_in = _opt_nonneg_int(u, "inputTokens", "input_tokens", "promptTokens", "prompt_tokens")
    real_out = _opt_nonneg_int(u, "outputTokens", "output_tokens", "completionTokens", "completion_tokens")
    real_cached = _opt_nonneg_int(
        u,
        "cachedInputTokens",
        "cacheReadInputTokens",
        "cached_input_tokens",
        "cache_read_tokens",
        "cache_read_input_tokens",
    )
    real_write = _opt_nonneg_int(
        u,
        "cacheWriteTokens",
        "cacheCreationInputTokens",
        "cache_write_tokens",
        "cache_creation_input_tokens",
    )
    in_tok = real_in if (real_in is not None and real_in > 0) else est_in
    cached_tok = real_cached if real_cached is not None else est_cached
    write_tok = real_write if real_write is not None else 0
    out_tok = real_out if (real_out is not None and real_out > 0) else est_out
    return in_tok, cached_tok, write_tok, out_tok


@dataclass(slots=True)
class _AcpSession:
    session_id: str
    sent_timeline_hashes: list[str]
    sent_prefix_tokens: int
    sent_timeline_tokens: list[int]


def _new_sessions() -> OrderedDict[_SessionKey, _AcpSession]:
    return OrderedDict()


def _new_stderr_buf() -> deque[bytes]:
    return deque()


@dataclass(slots=True)
class _AcpWorker:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    proc: asyncio.subprocess.Process | None = None
    home_dir: Path | None = None
    work_dir: Path | None = None
    next_rpc_id: int = 0
    sessions: OrderedDict[_SessionKey, _AcpSession] = field(default_factory=_new_sessions)
    stderr_buf: deque[bytes] = field(default_factory=_new_stderr_buf)
    stderr_bytes: int = 0
    stderr_task: asyncio.Task[None] | None = None
    busy: bool = False


class _TransportClosedError(VerktError):
    """Internal signal for EOF/broken-pipe on a warm ACP subprocess."""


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
                await self._teardown_worker_locked(w)

    async def aclose(self) -> None:
        await self.close()

    def _prepare_home(self) -> tuple[Path, Path]:
        home = Path(tempfile.mkdtemp(prefix="verkt-acp-home-"))
        os.chmod(home, 0o700)
        try:
            gemini_dir, cli_dir, work_dir = home / ".gemini", home / ".gemini" / "antigravity-cli", home / "work"
            for d in (gemini_dir, cli_dir, work_dir, home / ".config", home / ".cache", home / ".local"):
                d.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(d, 0o700)
            settings_path = gemini_dir / "settings.json"
            settings_path.write_text(json.dumps(_STRICT_SETTINGS, indent=2), encoding="utf-8")
            os.chmod(settings_path, 0o600)
            if self._oauth_file is not None:
                try:
                    src_fd = os.open(self._oauth_file, os.O_RDONLY | os.O_NOFOLLOW)
                except OSError as exc:
                    raise VerktError(f"Failed to open oauth_token_file: {exc}") from exc
                with os.fdopen(src_fd, "rb") as src_fh:
                    st = os.fstat(src_fh.fileno())
                    if not stat.S_ISREG(st.st_mode):
                        raise VerktError(f"oauth_token_file must be a regular file: {self._oauth_file}")
                    token_bytes = src_fh.read()
                token_dst = cli_dir / "antigravity-oauth-token"
                dst_fd = os.open(token_dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(dst_fd, "wb") as dst_fh:
                    dst_fh.write(token_bytes)
                os.chmod(token_dst, 0o600)
            return home, work_dir
        except BaseException:
            shutil.rmtree(home, ignore_errors=True)
            raise

    def _build_env(self, home: Path) -> dict[str, str]:
        env = {k: v for k in _ENV_ALLOWLIST if (v := os.environ.get(k)) is not None}
        env.update(
            HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
            XDG_CACHE_HOME=str(home / ".cache"), XDG_DATA_HOME=str(home / ".local"),
        )
        return env

    async def _drain_stderr(self, worker: _AcpWorker, stream: asyncio.StreamReader | None) -> None:
        if stream is None:
            return
        try:
            while chunk := await stream.read(4096):
                if len(chunk) > _STDERR_MAX_BYTES:
                    chunk = chunk[-_STDERR_MAX_BYTES:]
                worker.stderr_buf.append(chunk)
                worker.stderr_bytes += len(chunk)
                while worker.stderr_bytes > _STDERR_MAX_BYTES and worker.stderr_buf:
                    dropped = worker.stderr_buf.popleft()
                    worker.stderr_bytes -= len(dropped)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    def _stderr_tail(self, worker: _AcpWorker) -> str:
        raw = b"".join(worker.stderr_buf).decode("utf-8", errors="replace").strip()
        if not raw:
            return ""
        redacted = clean_cut_redact(raw)[0]
        return redacted[-_STDERR_TAIL_CHARS:]

    async def _flush_stderr_briefly(self, worker: _AcpWorker) -> None:
        task = worker.stderr_task
        if task is not None and not task.done():
            with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                await asyncio.wait_for(asyncio.shield(task), timeout=0.1)

    async def _teardown_worker_locked(self, worker: _AcpWorker) -> None:
        worker.sessions.clear()
        proc, worker.proc = worker.proc, None
        home, worker.home_dir, worker.work_dir = worker.home_dir, None, None
        stderr_task, worker.stderr_task = worker.stderr_task, None
        worker.stderr_buf.clear()
        worker.stderr_bytes = 0
        cancelled: asyncio.CancelledError | None = None
        try:
            if proc is not None:
                if proc.stdin is not None:
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=0.2)
                    except TimeoutError:
                        pass
                    except asyncio.CancelledError as exc:
                        cancelled = exc
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    if cancelled is None:
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=2.0)
                        except TimeoutError:
                            pass
                        except asyncio.CancelledError as exc:
                            cancelled = exc
            if stderr_task is not None:
                if not stderr_task.done():
                    stderr_task.cancel()
                with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
                    await asyncio.wait_for(stderr_task, timeout=0.5)
        finally:
            if home is not None:
                shutil.rmtree(home, ignore_errors=True)
        if cancelled is not None:
            raise cancelled

    async def _ensure_started_locked(self, worker: _AcpWorker, deadline: float) -> bool:
        if worker.proc is not None and worker.proc.returncode is None:
            return True
        if worker.proc is not None or worker.home_dir is not None or worker.stderr_task is not None:
            await self._teardown_worker_locked(worker)
        home, work_dir = self._prepare_home()
        worker.home_dir, worker.work_dir = home, work_dir
        worker.proc = await asyncio.create_subprocess_exec(
            self._acp_bin, *self._acp_args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=str(work_dir), env=self._build_env(home), start_new_session=True, limit=MAX_OUTPUT_BYTES + 1,
        )
        worker.stderr_task = asyncio.create_task(self._drain_stderr(worker, worker.proc.stderr))
        await self._rpc_call_locked(
            worker,
            "initialize",
            {"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "verkt", "version": "0.1.0"}},
            deadline=deadline,
        )
        return False

    def _remaining_timeout(self, deadline: float) -> float:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("ACP request timed out")
        return rem

    async def _send_rpc_locked(self, worker: _AcpWorker, method: str, params: dict[str, Any]) -> int:
        if worker.proc is None or worker.proc.stdin is None or worker.proc.returncode is not None:
            await self._flush_stderr_briefly(worker)
            tail = self._stderr_tail(worker)
            suffix = f" | stderr: {tail}" if tail else ""
            raise _TransportClosedError(f"ACP subprocess stdin unavailable{suffix}")
        worker.next_rpc_id += 1
        req_id = worker.next_rpc_id
        line = json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
            ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        )
        try:
            worker.proc.stdin.write((line + "\n").encode("utf-8"))
            await worker.proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            await self._flush_stderr_briefly(worker)
            tail = self._stderr_tail(worker)
            suffix = f" | stderr: {tail}" if tail else ""
            raise _TransportClosedError(f"ACP write failed for {method}: {exc}{suffix}") from exc
        return req_id

    async def _read_rpc_line_locked(self, worker: _AcpWorker, deadline: float) -> dict[str, Any]:
        if worker.proc is None or worker.proc.stdout is None:
            await self._flush_stderr_briefly(worker)
            tail = self._stderr_tail(worker)
            suffix = f" | stderr: {tail}" if tail else ""
            raise _TransportClosedError(f"ACP subprocess stdout unavailable{suffix}")
        try:
            raw = await asyncio.wait_for(worker.proc.stdout.readline(), timeout=self._remaining_timeout(deadline))
        except ValueError as exc:
            raise VerktError(f"ACP response line exceeded {MAX_OUTPUT_BYTES} bytes") from exc
        if not raw:
            await self._flush_stderr_briefly(worker)
            tail = self._stderr_tail(worker)
            suffix = f" | stderr: {tail}" if tail else ""
            raise _TransportClosedError(f"ACP subprocess closed stdout unexpectedly (EOF){suffix}")
        if len(raw) > MAX_OUTPUT_BYTES:
            raise VerktError(f"ACP response line exceeded {MAX_OUTPUT_BYTES} bytes")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise VerktError(f"ACP emitted invalid JSON-RPC frame: {exc}") from exc
        if not isinstance(parsed, dict):
            raise VerktError("ACP JSON-RPC frame must be an object")
        return cast(dict[str, Any], parsed)

    async def _rpc_call_locked(
        self,
        worker: _AcpWorker,
        method: str,
        params: dict[str, Any],
        *,
        deadline: float,
        collect_chunks: bool = False,
        session_id: str | None = None,
    ) -> tuple[Any, str]:
        req_id = await self._send_rpc_locked(worker, method, params)
        expected_sid = session_id if session_id is not None else params.get("sessionId")
        chunks: list[str] = []
        total_bytes = 0
        while True:
            msg = await self._read_rpc_line_locked(worker, deadline)
            if "method" in msg and "id" in msg:
                raise VerktError(f"Unexpected ACP client callback: {msg.get('method')!r}")
            if "method" in msg:
                if msg.get("method") != "session/update":
                    raise VerktError(f"Unexpected ACP notification: {msg.get('method')!r}")
                p_obj = msg.get("params")
                p_dict = cast(dict[str, Any], p_obj) if isinstance(p_obj, dict) else None
                if (
                    collect_chunks
                    and p_dict is not None
                    and "sessionId" in p_dict
                    and p_dict["sessionId"] != expected_sid
                ):
                    raise VerktError("ACP session/update sessionId mismatch")
                upd: object = p_dict.get("update") if p_dict is not None else None
                upd_d = cast(dict[str, Any], upd) if isinstance(upd, dict) else None
                kind: object = upd_d.get("sessionUpdate") if upd_d is not None else None
                if kind in ("tool_call", "tool_call_update"):
                    raise VerktError(f"ACP native {kind} forbidden; protocol desync")
                if collect_chunks and kind == "agent_message_chunk" and upd_d is not None:
                    content: object = upd_d.get("content")
                    text: object = (
                        cast(dict[str, Any], content).get("text")
                        if isinstance(content, dict)
                        else (content if isinstance(content, str) else "")
                    )
                    if isinstance(text, str) and text:
                        total_bytes += len(text.encode("utf-8"))
                        if total_bytes > MAX_OUTPUT_BYTES:
                            raise VerktError(f"ACP output exceeded {MAX_OUTPUT_BYTES} bytes")
                        chunks.append(text)
                continue
            raw_id = msg.get("id")
            if type(raw_id) is not int or raw_id != req_id:
                raise VerktError(f"ACP JSON-RPC id mismatch: expected {req_id}, got {raw_id!r}")
            if "error" in msg and msg["error"] is not None:
                raise VerktError(f"ACP JSON-RPC error in {method}: {msg['error']}")
            return msg.get("result"), "".join(chunks)

    async def _create_session_locked(self, worker: _AcpWorker, resolved_effort: EffortLevel, deadline: float) -> str:
        assert worker.work_dir is not None
        res, _ = await self._rpc_call_locked(
            worker, "session/new", {"cwd": str(worker.work_dir), "mcpServers": []}, deadline=deadline,
        )
        sid: object = cast(dict[str, Any], res).get("sessionId") if isinstance(res, dict) else None
        if not isinstance(sid, str) or not sid.strip():
            raise VerktError(f"ACP session/new returned invalid sessionId: {res!r}")
        if self._model is not None:
            await self._rpc_call_locked(
                worker, "session/set_model", {"sessionId": sid, "modelId": self._model}, deadline=deadline,
            )
        await self._rpc_call_locked(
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
                    rem = self._remaining_timeout(deadline)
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
    ) -> tuple[str, object, _AcpSession, bool, str, int, list[str], list[int]]:
        reused_proc = await self._ensure_started_locked(worker, deadline)
        tl_hashes = [_sha256_json(m) for m in timeline]
        tl_tokens = [estimate_tokens(_canonical_json(m)) for m in timeline]
        prefix_tokens = estimate_tokens(_canonical_json({
            "instruction": JSON_CONTRACT_PROMPT, "tools": list(tools), "prefix": list(frozen_prefix),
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
                    delta = list(timeline[len(sess.sent_timeline_hashes) :])
                    prompt_obj: dict[str, Any] = {
                        "instruction": JSON_CONTRACT_PROMPT, "delta_messages": [*delta, *ephemeral_tail],
                    }
                    cached_tok = sess.sent_prefix_tokens + sum(sess.sent_timeline_tokens)
                    sid, is_delta = sess.session_id, True
                else:
                    sid = await self._create_session_locked(worker, resolved_effort, deadline)
                    prompt_obj = {
                        "instruction": JSON_CONTRACT_PROMPT, "tools": list(tools),
                        "messages": [*frozen_prefix, *timeline, *ephemeral_tail],
                    }
                    cached_tok, is_delta = 0, False
                    sess = _AcpSession(sid, [], prefix_tokens, [])
                    worker.sessions[key] = sess
                    worker.sessions.move_to_end(key)
                    while len(worker.sessions) > self._max_sessions:
                        worker.sessions.popitem(last=False)
                prompt_text = json.dumps(prompt_obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                result, streamed = await self._rpc_call_locked(
                    worker,
                    "session/prompt",
                    {"sessionId": sid, "prompt": [{"type": "text", "text": prompt_text}]},
                    deadline=deadline, collect_chunks=True, session_id=sid,
                )
            except _TransportClosedError:
                if attempt == 0 and reused_proc:
                    await self._teardown_worker_locked(worker)
                    reused_proc = await self._ensure_started_locked(worker, deadline)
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
            await self._teardown_worker_locked(worker)
            raise
        except TimeoutError as exc:
            rpc_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await rpc_task
            await self._teardown_worker_locked(worker)
            raise VerktError(f"ACP backend timed out after {self._timeout_sec}s") from exc
        except Exception:
            if not rpc_task.done():
                rpc_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await rpc_task
            await self._teardown_worker_locked(worker)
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
                            deadline=deadline,
                        ),
                        cancel_event,
                    )
                )

                # Parse model output OUTSIDE transport teardown so malformed JSON/tool args keep worker alive.
                try:
                    parsed = parse_cli_response(out_text)
                except VerktError:
                    if cancel_event is not None and cancel_event.is_set():
                        await self._teardown_worker_locked(worker)
                        raise asyncio.CancelledError("ACP backend call cancelled before format-repair nudge") from None
                    retry_result, retry_streamed = await self._run_cancellable_rpc_locked(
                        worker,
                        self._rpc_call_locked(
                            worker,
                            "session/prompt",
                            {
                                "sessionId": sess.session_id,
                                "prompt": [{"type": "text", "text": _FORMAT_REPAIR_NUDGE}],
                            },
                            deadline=deadline,
                            collect_chunks=True,
                            session_id=sess.session_id,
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

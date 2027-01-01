"""Low-level ACP stdio JSON-RPC worker lifecycle, framing, and transport helpers."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import signal
import stat
import tempfile
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from verkt import __version__
from verkt.domain.models import VerktError
from verkt.security.sanitizer import clean_cut_redact
from verkt_plugins.backend_cli import MAX_OUTPUT_BYTES

__all__ = [
    "_ENV_ALLOWLIST",
    "_FORMAT_REPAIR_NUDGE",
    "_MODEL_ID_RE",
    "_STDERR_MAX_BYTES",
    "_STDERR_TAIL_CHARS",
    "_STRICT_SETTINGS",
    "_AcpSession",
    "_AcpWorker",
    "_SessionKey",
    "_TransportClosedError",
    "_build_env",
    "_canonical_json",
    "_drain_stderr",
    "_ensure_started_locked",
    "_extract_usage",
    "_flush_stderr_briefly",
    "_opt_nonneg_int",
    "_prepare_home",
    "_read_rpc_line_locked",
    "_remaining_timeout",
    "_resolve_acp_bin",
    "_resolve_oauth_file",
    "_rpc_call_locked",
    "_send_rpc_locked",
    "_sha256_json",
    "_stderr_tail",
    "_teardown_worker_locked",
]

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


def _prepare_home(oauth_file: Path | None) -> tuple[Path, Path]:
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
        if oauth_file is not None:
            try:
                src_fd = os.open(oauth_file, os.O_RDONLY | os.O_NOFOLLOW)
            except OSError as exc:
                raise VerktError(f"Failed to open oauth_token_file: {exc}") from exc
            with os.fdopen(src_fd, "rb") as src_fh:
                st = os.fstat(src_fh.fileno())
                if not stat.S_ISREG(st.st_mode):
                    raise VerktError(f"oauth_token_file must be a regular file: {oauth_file}")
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


def _build_env(home: Path) -> dict[str, str]:
    env = {k: v for k in _ENV_ALLOWLIST if (v := os.environ.get(k)) is not None}
    env.update(
        HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
        XDG_CACHE_HOME=str(home / ".cache"), XDG_DATA_HOME=str(home / ".local"),
    )
    return env


async def _drain_stderr(worker: _AcpWorker, stream: asyncio.StreamReader | None) -> None:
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


def _stderr_tail(worker: _AcpWorker) -> str:
    raw = b"".join(worker.stderr_buf).decode("utf-8", errors="replace").strip()
    if not raw:
        return ""
    redacted = clean_cut_redact(raw)[0]
    return redacted[-_STDERR_TAIL_CHARS:]


async def _flush_stderr_briefly(worker: _AcpWorker) -> None:
    task = worker.stderr_task
    if task is not None and not task.done():
        with contextlib.suppress(TimeoutError, asyncio.CancelledError, Exception):
            await asyncio.wait_for(asyncio.shield(task), timeout=0.1)


async def _teardown_worker_locked(worker: _AcpWorker) -> None:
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


def _remaining_timeout(deadline: float) -> float:
    rem = deadline - time.monotonic()
    if rem <= 0.0:
        raise TimeoutError("ACP request timed out")
    return rem


async def _send_rpc_locked(worker: _AcpWorker, method: str, params: dict[str, Any]) -> int:
    if worker.proc is None or worker.proc.stdin is None or worker.proc.returncode is not None:
        await _flush_stderr_briefly(worker)
        tail = _stderr_tail(worker)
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
        await _flush_stderr_briefly(worker)
        tail = _stderr_tail(worker)
        suffix = f" | stderr: {tail}" if tail else ""
        raise _TransportClosedError(f"ACP write failed for {method}: {exc}{suffix}") from exc
    return req_id


async def _read_rpc_line_locked(worker: _AcpWorker, deadline: float) -> dict[str, Any]:
    if worker.proc is None or worker.proc.stdout is None:
        await _flush_stderr_briefly(worker)
        tail = _stderr_tail(worker)
        suffix = f" | stderr: {tail}" if tail else ""
        raise _TransportClosedError(f"ACP subprocess stdout unavailable{suffix}")
    try:
        raw = await asyncio.wait_for(worker.proc.stdout.readline(), timeout=_remaining_timeout(deadline))
    except ValueError as exc:
        raise VerktError(f"ACP response line exceeded {MAX_OUTPUT_BYTES} bytes") from exc
    if not raw:
        await _flush_stderr_briefly(worker)
        tail = _stderr_tail(worker)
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
    worker: _AcpWorker,
    method: str,
    params: dict[str, Any],
    *,
    deadline: float,
    collect_chunks: bool = False,
    session_id: str | None = None,
    on_delta: Callable[[str], Awaitable[None] | None] | None = None,
) -> tuple[Any, str]:
    req_id = await _send_rpc_locked(worker, method, params)
    expected_sid = session_id if session_id is not None else params.get("sessionId")
    chunks: list[str] = []
    total_bytes = 0
    while True:
        msg = await _read_rpc_line_locked(worker, deadline)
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
                    if on_delta is not None:
                        try:
                            cb_res = on_delta(text)
                            if inspect.isawaitable(cb_res):
                                await cb_res
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logging.getLogger(__name__).debug("ACP on_delta error: %s", exc)
            continue
        raw_id = msg.get("id")
        if type(raw_id) is not int or raw_id != req_id:
            raise VerktError(f"ACP JSON-RPC id mismatch: expected {req_id}, got {raw_id!r}")
        if "error" in msg and msg["error"] is not None:
            raise VerktError(f"ACP JSON-RPC error in {method}: {msg['error']}")
        return msg.get("result"), "".join(chunks)


async def _ensure_started_locked(
    worker: _AcpWorker,
    *,
    acp_bin: str,
    acp_args: tuple[str, ...],
    oauth_file: Path | None,
    deadline: float,
) -> bool:
    if worker.proc is not None and worker.proc.returncode is None:
        return True
    if worker.proc is not None or worker.home_dir is not None or worker.stderr_task is not None:
        await _teardown_worker_locked(worker)
    home, work_dir = _prepare_home(oauth_file)
    worker.home_dir, worker.work_dir = home, work_dir
    worker.proc = await asyncio.create_subprocess_exec(
        acp_bin, *acp_args,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        cwd=str(work_dir), env=_build_env(home), start_new_session=True, limit=MAX_OUTPUT_BYTES + 1,
    )
    worker.stderr_task = asyncio.create_task(_drain_stderr(worker, worker.proc.stderr))
    await _rpc_call_locked(
        worker,
        "initialize",
        {"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "verkt", "version": __version__}},
        deadline=deadline,
    )
    return False

"""Persistent isolated ACP stdio JSON-RPC ModelBackend with effort routing and KV-cache reuse."""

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
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from verkt_plugins.backend_cli import JSON_CONTRACT_PROMPT, MAX_OUTPUT_BYTES, parse_cli_response

EffortLevel = Literal["low", "medium", "high"]
VALID_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})

_ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TERM")
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}")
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


@dataclass(slots=True)
class _AcpSession:
    session_id: str
    sent_timeline_hashes: list[str]
    sent_prefix_tokens: int
    sent_timeline_tokens: list[int]


class _TransportClosedError(VerktError):
    """Internal signal for EOF/broken-pipe on a warm ACP subprocess."""


class AcpPersistentBackend:
    """Implements verkt.domain.protocols.ModelBackend over a persistent isolated ACP stdio process."""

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
        self._timeout_sec, self._max_sessions = float(timeout_sec), max_sessions
        self._cap = CapabilityMatrix(
            provider_id="acp-agy", model_id=self._model or "acp-agy",
            max_context_tokens=max_context_tokens, supports_tools=True,
            supports_prompt_cache=True, supports_strict_json=True,
            input_usd_per_1m=0.0, cached_input_usd_per_1m=0.0, output_usd_per_1m=0.0,
        )
        self._lock = asyncio.Lock()
        self._proc: asyncio.subprocess.Process | None = None
        self._home_dir: Path | None = None
        self._work_dir: Path | None = None
        self._next_rpc_id = 0
        self._sessions: OrderedDict[_SessionKey, _AcpSession] = OrderedDict()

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
        async with self._lock:
            await self._teardown_locked()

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

    async def _teardown_locked(self) -> None:
        self._sessions.clear()
        proc, self._proc = self._proc, None
        home, self._home_dir, self._work_dir = self._home_dir, None, None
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
        finally:
            if home is not None:
                shutil.rmtree(home, ignore_errors=True)
        if cancelled is not None:
            raise cancelled

    async def _ensure_started_locked(self, deadline: float) -> bool:
        if self._proc is not None and self._proc.returncode is None:
            return True
        if self._proc is not None or self._home_dir is not None:
            await self._teardown_locked()
        home, work_dir = self._prepare_home()
        self._home_dir, self._work_dir = home, work_dir
        self._proc = await asyncio.create_subprocess_exec(
            self._acp_bin, *self._acp_args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            cwd=str(work_dir), env=self._build_env(home), start_new_session=True, limit=MAX_OUTPUT_BYTES + 1,
        )
        await self._rpc_call_locked(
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

    async def _send_rpc_locked(self, method: str, params: dict[str, Any]) -> int:
        if self._proc is None or self._proc.stdin is None or self._proc.returncode is not None:
            raise _TransportClosedError("ACP subprocess stdin unavailable")
        self._next_rpc_id += 1
        req_id = self._next_rpc_id
        line = json.dumps(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params},
            ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        )
        try:
            self._proc.stdin.write((line + "\n").encode("utf-8"))
            await self._proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            raise _TransportClosedError(f"ACP write failed for {method}: {exc}") from exc
        return req_id

    async def _read_rpc_line_locked(self, deadline: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise _TransportClosedError("ACP subprocess stdout unavailable")
        try:
            raw = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self._remaining_timeout(deadline))
        except ValueError as exc:
            raise VerktError(f"ACP response line exceeded {MAX_OUTPUT_BYTES} bytes") from exc
        if not raw:
            raise _TransportClosedError("ACP subprocess closed stdout unexpectedly (EOF)")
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
        method: str,
        params: dict[str, Any],
        *,
        deadline: float,
        collect_chunks: bool = False,
        session_id: str | None = None,
    ) -> tuple[Any, str]:
        req_id = await self._send_rpc_locked(method, params)
        expected_sid = session_id if session_id is not None else params.get("sessionId")
        chunks: list[str] = []
        total_bytes = 0
        while True:
            msg = await self._read_rpc_line_locked(deadline)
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

    async def _create_session_locked(self, resolved_effort: EffortLevel, deadline: float) -> str:
        assert self._work_dir is not None
        res, _ = await self._rpc_call_locked(
            "session/new", {"cwd": str(self._work_dir), "mcpServers": []}, deadline=deadline,
        )
        sid: object = cast(dict[str, Any], res).get("sessionId") if isinstance(res, dict) else None
        if not isinstance(sid, str) or not sid.strip():
            raise VerktError(f"ACP session/new returned invalid sessionId: {res!r}")
        if self._model is not None:
            await self._rpc_call_locked(
                "session/set_model", {"sessionId": sid, "modelId": self._model}, deadline=deadline,
            )
        await self._rpc_call_locked(
            "session/set_config_option",
            {"sessionId": sid, "configId": "thought_level", "value": resolved_effort},
            deadline=deadline,
        )
        return sid

    async def _execute_turn_locked(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
        purpose: LlmCallPurpose,
        resolved_effort: EffortLevel,
        deadline: float,
    ) -> tuple[dict[str, Any], int, int, int]:
        reused_proc = await self._ensure_started_locked(deadline)
        key: _SessionKey = (
            _sha256_json(list(frozen_prefix)), _sha256_json(list(tools)), resolved_effort, purpose.value,
        )
        tl_hashes = [_sha256_json(m) for m in timeline]
        tl_tokens = [estimate_tokens(_canonical_json(m)) for m in timeline]
        prefix_tokens = estimate_tokens(_canonical_json({
            "instruction": JSON_CONTRACT_PROMPT, "tools": list(tools), "prefix": list(frozen_prefix),
        }))

        for attempt in range(2):
            sess = self._sessions.get(key)
            can_reuse = (
                sess is not None
                and len(tl_hashes) >= len(sess.sent_timeline_hashes)
                and tl_hashes[: len(sess.sent_timeline_hashes)] == sess.sent_timeline_hashes
            )
            try:
                if can_reuse and sess is not None:
                    self._sessions.move_to_end(key)
                    delta = list(timeline[len(sess.sent_timeline_hashes) :])
                    prompt_obj: dict[str, Any] = {
                        "instruction": JSON_CONTRACT_PROMPT, "delta_messages": [*delta, *ephemeral_tail],
                    }
                    cached_tok = sess.sent_prefix_tokens + sum(sess.sent_timeline_tokens)
                    sid, is_delta = sess.session_id, True
                else:
                    sid = await self._create_session_locked(resolved_effort, deadline)
                    prompt_obj = {
                        "instruction": JSON_CONTRACT_PROMPT, "tools": list(tools),
                        "messages": [*frozen_prefix, *timeline, *ephemeral_tail],
                    }
                    cached_tok, is_delta = 0, False
                    sess = _AcpSession(sid, [], prefix_tokens, [])
                    self._sessions[key] = sess
                    self._sessions.move_to_end(key)
                    while len(self._sessions) > self._max_sessions:
                        self._sessions.popitem(last=False)
                prompt_text = json.dumps(prompt_obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                result, streamed = await self._rpc_call_locked(
                    "session/prompt",
                    {"sessionId": sid, "prompt": [{"type": "text", "text": prompt_text}]},
                    deadline=deadline, collect_chunks=True, session_id=sid,
                )
            except _TransportClosedError:
                if attempt == 0 and reused_proc:
                    await self._teardown_locked()
                    reused_proc = await self._ensure_started_locked(deadline)
                    continue
                raise

            res_text: object = cast(dict[str, Any], result).get("text") if isinstance(result, dict) else None
            out_text = streamed or (res_text if isinstance(res_text, str) else "")
            parsed = parse_cli_response(out_text)
            if is_delta:
                sess.sent_timeline_hashes.extend(tl_hashes[len(sess.sent_timeline_hashes) :])
                sess.sent_timeline_tokens.extend(tl_tokens[len(sess.sent_timeline_tokens) :])
            else:
                sess.sent_timeline_hashes, sess.sent_timeline_tokens = list(tl_hashes), list(tl_tokens)
            return parsed, cached_tok + estimate_tokens(prompt_text), cached_tok, estimate_tokens(out_text)
        raise VerktError("ACP transport retry exhausted")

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
        t0 = time.monotonic()
        deadline = t0 + self._timeout_sec
        async with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("ACP backend call cancelled while waiting for lock")
            turn_task = asyncio.create_task(self._execute_turn_locked(
                frozen_prefix=frozen_prefix, timeline=timeline, ephemeral_tail=ephemeral_tail,
                tools=tools, purpose=purpose, resolved_effort=resolved_effort, deadline=deadline,
            ))
            cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
            try:
                if cancel_task is None:
                    parsed, in_tok, cached_tok, out_tok = await turn_task
                else:
                    done, _ = await asyncio.wait({turn_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
                    if cancel_task in done and cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("ACP backend call cancelled via cancel_event")
                    parsed, in_tok, cached_tok, out_tok = await turn_task
            except asyncio.CancelledError:
                turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await turn_task
                await self._teardown_locked()
                raise
            except TimeoutError as exc:
                turn_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await turn_task
                await self._teardown_locked()
                raise VerktError(f"ACP backend timed out after {self._timeout_sec}s") from exc
            except Exception:
                if not turn_task.done():
                    turn_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await turn_task
                await self._teardown_locked()
                raise
            finally:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await cancel_task

        lat_ms = max(0, int((time.monotonic() - t0) * 1000))
        return parsed, LlmUsage(
            input_tokens=in_tok, cached_input_tokens=cached_tok,
            cache_write_tokens=0, output_tokens=out_tok, cost_usd=0.0, latency_ms=lat_ms,
        )

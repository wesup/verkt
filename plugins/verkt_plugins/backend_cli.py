"""Subprocess CLI subscription ModelBackend (gemini/claude/codex/custom)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Sequence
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
from verkt.llm.repair import ToolArgsRepairError, repair_tool_args

CliKind = Literal["gemini", "claude", "codex", "custom"]
_VALID_KINDS: frozenset[str] = frozenset({"gemini", "claude", "codex", "custom"})
_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH", "HOME", "LANG", "LC_ALL", "TERM",
    "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
    "GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
)
MAX_OUTPUT_BYTES = 2 * 1024 * 1024
_MAX_SCAN_OFFSETS = 32
_MAX_SCAN_CHARS = 65_536
_BARE_TOOL_CALL_KEYS: frozenset[str] = frozenset({"id", "name", "arguments", "type"})
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}")

JSON_CONTRACT_PROMPT = (
    "Return ONLY a single JSON object (no markdown prose outside JSON) with shape:\n"
    '{"content": "<assistant text>", "tool_calls": [{"id": "call_1", "name": "<tool_name>", "arguments": {...}}]}\n'
    "Use an empty list [] for tool_calls when giving your final answer."
)
_JSON_CONTRACT_PROMPT = JSON_CONTRACT_PROMPT


def _resolve_cli_bin(cli_kind: CliKind, cli_bin: str | None) -> str:
    if cli_bin is None:
        if cli_kind == "custom":
            raise VerktError("cli_bin is required when cli_kind='custom'")
        found = shutil.which(cli_kind)
        if not found:
            raise VerktError(f"CLI binary not found on PATH for {cli_kind!r}")
        return found
    if not isinstance(cast(object, cli_bin), str) or not cli_bin.strip() or "\x00" in cli_bin:
        raise VerktError(f"Invalid cli_bin: {cli_bin!r}")
    found = shutil.which(cli_bin)
    if found:
        return found
    p = Path(cli_bin)
    if p.is_file() and os.access(p, os.X_OK):
        return str(p.resolve())
    raise VerktError(f"CLI binary not found or not executable: {cli_bin!r}")


def _build_env() -> dict[str, str]:
    return {k: v for k in _ENV_ALLOWLIST if (v := os.environ.get(k)) is not None}


async def _read_capped(stream: asyncio.StreamReader | None, limit: int) -> bytes:
    if stream is None:
        return b""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > limit:
            raise VerktError(f"CLI subprocess output exceeded {limit} bytes")
        chunks.append(chunk)


def _normalize_tool_calls(raw_calls: object) -> list[dict[str, Any]]:
    if raw_calls is None:
        return []
    if not isinstance(raw_calls, list):
        raise VerktError(f"CLI JSON 'tool_calls' must be a list, got {type(raw_calls).__name__}")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(cast(list[object], raw_calls)):
        if not isinstance(item, dict):
            raise VerktError(f"CLI tool_calls[{idx}] must be an object")
        d = cast(dict[str, Any], item)
        fn_obj = d.get("function")
        fn_dict = cast(dict[str, Any], fn_obj) if isinstance(fn_obj, dict) else None
        raw_name = fn_dict.get("name") if fn_dict is not None and "name" in fn_dict else d.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise VerktError(f"CLI tool_calls[{idx}] missing valid 'name'")
        raw_id = d.get("id")
        tc_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else f"cli_call_{idx + 1}"
        raw_args = (
            fn_dict.get("arguments") if fn_dict is not None and "arguments" in fn_dict else d.get("arguments", {})
        )
        if isinstance(raw_args, dict):
            try:
                args_json = json.dumps(raw_args, sort_keys=True, separators=(",", ":"), allow_nan=False)
            except ValueError as exc:
                raise VerktError(f"CLI tool_calls[{idx}] arguments contain non-finite value") from exc
        elif isinstance(raw_args, str):
            repaired = repair_tool_args(raw_args)
            args_json = json.dumps(repaired, sort_keys=True, separators=(",", ":"), allow_nan=False)
        else:
            raise VerktError(f"CLI tool_calls[{idx}] arguments must be object or JSON string")
        out.append({
            "id": tc_id,
            "name": raw_name.strip(),
            "arguments": args_json,
            "type": "function",
            "function": {"name": raw_name.strip(), "arguments": args_json},
        })
    return out


class _FatalJsonScanError(ValueError):
    """Unrecoverable JSON error (duplicate keys or non-finite constants) during contract scan."""


def _reject_nonfinite(token: str) -> Any:
    raise _FatalJsonScanError(f"Non-finite JSON constant rejected: {token!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _FatalJsonScanError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def _is_bare_tool_call(obj: dict[str, Any]) -> bool:
    if "arguments" not in obj:
        return False
    raw_name = obj.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return False
    if not set(obj.keys()).issubset(_BARE_TOOL_CALL_KEYS):
        return False
    return not ("type" in obj and obj["type"] != "function")


def _scan_contract_json(raw_text: str) -> dict[str, Any] | None:
    scan_text = raw_text[:_MAX_SCAN_CHARS]
    found: list[tuple[int, dict[str, Any]]] = []

    pos = 0
    fences = 0
    while fences < _MAX_SCAN_OFFSETS:
        fence_start = scan_text.find("```", pos)
        if fence_start == -1:
            break
        nl = scan_text.find("\n", fence_start + 3)
        if nl == -1:
            break
        fence_end = scan_text.find("```", nl + 1)
        if fence_end == -1:
            break
        fences += 1
        block = scan_text[nl + 1 : fence_end].strip()
        if block:
            try:
                obj = json.loads(block, parse_constant=_reject_nonfinite, object_pairs_hook=_reject_dup_keys)
                if isinstance(obj, dict):
                    found.append((fence_start, cast(dict[str, Any], obj)))
            except _FatalJsonScanError as exc:
                raise VerktError(f"CLI JSON response rejected: {exc}") from exc
            except (ValueError, RecursionError):
                pass
        pos = fence_end + 3

    decoder = json.JSONDecoder(parse_constant=_reject_nonfinite, object_pairs_hook=_reject_dup_keys)
    brace = scan_text.find("{")
    attempts = 0
    while brace != -1 and attempts < _MAX_SCAN_OFFSETS:
        attempts += 1
        try:
            obj, end_pos = decoder.raw_decode(scan_text, brace)
            if isinstance(obj, dict):
                found.append((brace, cast(dict[str, Any], obj)))
            brace = scan_text.find("{", end_pos)
            continue
        except _FatalJsonScanError as exc:
            raise VerktError(f"CLI JSON response rejected: {exc}") from exc
        except (ValueError, RecursionError):
            pass
        brace = scan_text.find("{", brace + 1)

    found.sort(key=lambda item: item[0])
    for _, candidate in reversed(found):
        if "content" in candidate or "tool_calls" in candidate:
            return candidate
    return None


def parse_cli_response(stdout_text: str) -> dict[str, Any]:
    obj: dict[str, Any] | None = None
    repair_err: ToolArgsRepairError | None = None
    try:
        obj = repair_tool_args(stdout_text)
    except ToolArgsRepairError as exc:
        repair_err = exc

    if obj is None:
        if isinstance(cast(object, stdout_text), str) and "{" in stdout_text:
            obj = _scan_contract_json(stdout_text)
        if obj is None:
            assert repair_err is not None
            raise repair_err

    if "content" not in obj and "tool_calls" not in obj:
        if _is_bare_tool_call(obj):
            return {"role": "assistant", "content": "", "tool_calls": _normalize_tool_calls([obj])}
        scanned = _scan_contract_json(stdout_text) if isinstance(cast(object, stdout_text), str) else None
        if scanned is None:
            raise VerktError("CLI JSON response must contain 'content' and/or 'tool_calls'")
        obj = scanned

    raw_content = obj.get("content", "")
    if raw_content is None:
        content = ""
    elif isinstance(raw_content, str):
        content = raw_content
    else:
        raise VerktError(f"CLI JSON 'content' must be string or null, got {type(raw_content).__name__}")
    tool_calls = _normalize_tool_calls(obj.get("tool_calls"))
    return {"role": "assistant", "content": content, "tool_calls": tool_calls}


_parse_cli_response = parse_cli_response


class CliSubscriptionBackend:
    """Implements verkt.domain.ModelBackend over local subscription CLIs via stdin/stdout.

    Per-CLI isolation:
    - claude: tools & MCP disabled via flags (plus slash commands & session persistence disabled).
    - gemini: MCP disabled, non-yolo, isolated empty cwd outside workspace.
    - codex: ``--sandbox read-only --ephemeral`` in isolated empty cwd outside workspace.
    All workspace tool actions execute solely through Verkt's bwrap sandbox, PEP, and AstStopGate.
    """

    def __init__(
        self,
        cli_kind: CliKind,
        *,
        cli_bin: str | None = None,
        model_id: str | None = None,
        timeout_sec: float = 120.0,
        max_context_tokens: int = 128_000,
    ) -> None:
        if cli_kind not in _VALID_KINDS:
            raise VerktError(f"Unsupported cli_kind: {cli_kind!r}")
        require_pos_finite_float("timeout_sec", timeout_sec)
        require_pos_int("max_context_tokens", max_context_tokens)
        if model_id is not None and (
            not isinstance(cast(object, model_id), str) or _MODEL_ID_RE.fullmatch(model_id) is None
        ):
            raise VerktError(f"Invalid model_id: {model_id!r}")
        self._cli_kind: CliKind = cli_kind
        self._cli_bin = _resolve_cli_bin(cli_kind, cli_bin)
        self._model_id = model_id
        self._timeout_sec = float(timeout_sec)
        self._cap = CapabilityMatrix(
            provider_id=f"cli-{cli_kind}",
            model_id=self._model_id or f"cli-{cli_kind}",
            max_context_tokens=max_context_tokens,
            supports_tools=True,
            supports_prompt_cache=False,
            supports_strict_json=True,
            input_usd_per_1m=0.0,
            cached_input_usd_per_1m=0.0,
            output_usd_per_1m=0.0,
        )

    def capabilities(self) -> CapabilityMatrix:
        return self._cap

    def build_argv(self) -> list[str]:
        """Build strict argv without shell=True using per-CLI isolation flags.

        - claude: tools & MCP disabled via flags (plus slash commands & session persistence disabled).
        - gemini: MCP disabled, non-yolo, executed in an isolated empty cwd outside workspace.
        - codex: ``--sandbox read-only --ephemeral`` in an isolated empty cwd outside workspace.
        All workspace tool actions execute solely through Verkt's bwrap sandbox, PEP, and AstStopGate.
        """
        if self._cli_kind == "claude":
            argv = [
                self._cli_bin,
                "-p",
                "--output-format",
                "text",
                "--tools",
                "",
                "--disable-slash-commands",
                "--no-session-persistence",
                "--strict-mcp-config",
                "--mcp-config",
                '{"mcpServers":{}}',
            ]
            if self._model_id:
                argv.extend(["--model", self._model_id])
            return argv
        if self._cli_kind == "gemini":
            argv = [self._cli_bin, "-p", "", "--output-format", "text", "--allowed-mcp-server-names", ""]
            if self._model_id:
                argv.extend(["-m", self._model_id])
            return argv
        if self._cli_kind == "codex":
            argv = [self._cli_bin, "exec", "--sandbox", "read-only", "--ephemeral"]
            if self._model_id:
                argv.extend(["-m", self._model_id])
            argv.append("-")
            return argv
        return [self._cli_bin]

    def _serialize_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]],
    ) -> str:
        payload = {
            "instruction": _JSON_CONTRACT_PROMPT,
            "tools": list(tools),
            "messages": list(messages),
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    async def _run_proc(
        self,
        argv: Sequence[str],
        prompt_bytes: bytes,
        cancel_event: asyncio.Event | None,
    ) -> tuple[int, bytes, bytes]:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("CLI backend call cancelled before start")
        with tempfile.TemporaryDirectory(prefix="verkt-cli-") as tmpdir:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=tmpdir,
                env=_build_env(),
            )
            cancel_task: asyncio.Task[bool] | None = None
            io_task: asyncio.Task[tuple[bytes, bytes, int]] | None = None
            try:
                async def _communicate() -> tuple[bytes, bytes, int]:
                    async def _write_stdin() -> None:
                        if proc.stdin is None:
                            return
                        try:
                            proc.stdin.write(prompt_bytes)
                            await proc.stdin.drain()
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                        finally:
                            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                                proc.stdin.close()

                    _, out_b, err_b = await asyncio.gather(
                        _write_stdin(),
                        _read_capped(proc.stdout, MAX_OUTPUT_BYTES),
                        _read_capped(proc.stderr, MAX_OUTPUT_BYTES),
                    )
                    rc = await proc.wait()
                    return out_b, err_b, rc

                io_task = asyncio.create_task(_communicate())
                if cancel_event is None:
                    out_b, err_b, rc = await asyncio.wait_for(io_task, timeout=self._timeout_sec)
                    return rc, out_b, err_b

                cancel_task = asyncio.create_task(cancel_event.wait())
                done, _ = await asyncio.wait(
                    {io_task, cancel_task},
                    timeout=self._timeout_sec,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    raise TimeoutError
                if cancel_task in done and cancel_event.is_set():
                    raise asyncio.CancelledError("CLI backend call cancelled via cancel_event")
                out_b, err_b, rc = await io_task
                return rc, out_b, err_b
            except TimeoutError as exc:
                raise VerktError(f"CLI backend {self._cli_kind!r} timed out after {self._timeout_sec}s") from exc
            finally:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await cancel_task
                if io_task is not None and not io_task.done():
                    io_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await io_task
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()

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
        del purpose
        t0 = time.monotonic()
        messages = [*frozen_prefix, *timeline, *ephemeral_tail]
        prompt_text = self._serialize_prompt(messages, tools)
        rc, out_b, err_b = await self._run_proc(self.build_argv(), prompt_text.encode("utf-8"), cancel_event)
        if rc != 0:
            err_preview = err_b.decode("utf-8", errors="replace").strip()[:500]
            raise VerktError(f"CLI backend {self._cli_kind!r} exited with rc={rc}: {err_preview}")
        stdout_text = out_b.decode("utf-8", errors="replace")
        msg = _parse_cli_response(stdout_text)
        lat_ms = max(0, int((time.monotonic() - t0) * 1000))
        usage = LlmUsage(
            input_tokens=estimate_tokens(prompt_text),
            cached_input_tokens=0,
            cache_write_tokens=0,
            output_tokens=estimate_tokens(stdout_text),
            cost_usd=0.0,
            latency_ms=lat_ms,
        )
        return msg, usage

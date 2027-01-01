"""SkillGuard-guarded external MCP/CLI tool adapter and plugin composition."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import time
from collections.abc import Collection, Sequence
from typing import Any, cast

from verkt.aci.primitives import PluginInvoker
from verkt.domain.models import VerktError
from verkt.rpc.skills_guard import SkillGuard
from verkt.security.sanitizer import clean_cut_redact
from verkt_plugins.external_tools_config import (
    _PLUGIN_ID as _PLUGIN_ID,
)
from verkt_plugins.external_tools_config import (
    ExternalArgSpec as ExternalArgSpec,
)
from verkt_plugins.external_tools_config import (
    ExternalToolSpec as ExternalToolSpec,
)
from verkt_plugins.external_tools_config import (
    _build_sanitized_env as _build_sanitized_env,
)
from verkt_plugins.external_tools_config import (
    _check_control_tokens as _check_control_tokens,
)
from verkt_plugins.external_tools_config import (
    _validate_call_args as _validate_call_args,
)
from verkt_plugins.external_tools_config import (
    _validate_command_binary as _validate_command_binary,
)
from verkt_plugins.external_tools_config import (
    load_external_tools_config as load_external_tools_config,
)

__all__ = [
    "ExternalArgSpec",
    "ExternalToolSpec",
    "build_external_tools_plugin",
    "compose_plugins",
    "load_external_tools_config",
]


async def _kill_proc_group(proc: asyncio.subprocess.Process) -> None:
    pgid = proc.pid
    if proc.stdin is not None and not proc.stdin.is_closing():
        with contextlib.suppress(OSError):
            proc.stdin.close()
    try:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGTERM)
        if proc.returncode is None:
            with contextlib.suppress(TimeoutError, OSError):
                await asyncio.wait_for(proc.wait(), timeout=1.5)
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGKILL)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
    if proc.returncode is None:
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=2.0)


def _format_output(raw: bytes, max_bytes: int) -> str:
    text = raw[:max_bytes].decode("utf-8", errors="replace").replace("\x00", "")
    return clean_cut_redact(text)[0]


async def _read_cli_bounded(proc: asyncio.subprocess.Process, max_bytes: int) -> tuple[bytes, bytes, bool]:
    assert proc.stdout is not None and proc.stderr is not None
    cap = max_bytes + 1
    out_buf, err_buf, overflow = bytearray(), bytearray(), False

    async def _pump(stream: asyncio.StreamReader, dest: bytearray) -> None:
        nonlocal overflow
        while True:
            rem = cap - (len(out_buf) + len(err_buf))
            if rem <= 0:
                overflow = True
                return
            chunk = await stream.read(min(16_384, rem))
            if not chunk:
                return
            dest.extend(chunk)
            if len(out_buf) + len(err_buf) >= cap:
                overflow = True
                return

    t_out = asyncio.create_task(_pump(proc.stdout, out_buf))
    t_err = asyncio.create_task(_pump(proc.stderr, err_buf))
    try:
        done, pending = await asyncio.wait({t_out, t_err}, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            t.result()
        if overflow:
            for p in pending:
                p.cancel()
            for p in pending:
                with contextlib.suppress(asyncio.CancelledError):
                    await p
        elif pending:
            await asyncio.gather(*pending)
        if not overflow:
            await proc.wait()
    except BaseException:
        for t in (t_out, t_err):
            if not t.done():
                t.cancel()
        for t in (t_out, t_err):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        raise
    return bytes(out_buf), bytes(err_buf), overflow


async def _invoke_cli(spec: ExternalToolSpec, validated_args: dict[str, Any]) -> tuple[int, str]:
    argv = list(spec.command)
    positionals: list[str] = []
    for arg_spec in spec.args_schema:
        if arg_spec.name not in validated_args:
            continue
        val = validated_args[arg_spec.name]
        if arg_spec.positional:
            positionals.append(str(val))
        else:
            flag = arg_spec.flag if arg_spec.flag is not None else f"--{arg_spec.name}"
            if arg_spec.arg_type == "bool":
                if val:
                    argv.append(flag)
            else:
                argv.extend((flag, str(val)))
    if positionals:
        argv.append("--")
        argv.extend(positionals)
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_build_sanitized_env(spec),
        start_new_session=True,
    )
    try:
        out_b, err_b, overflow = await asyncio.wait_for(
            _read_cli_bounded(proc, spec.max_output_bytes),
            timeout=spec.timeout_sec,
        )
    except TimeoutError:
        await _kill_proc_group(proc)
        return 124, f"External tool ext.{spec.name} timed out after {spec.timeout_sec:.1f}s"
    except asyncio.CancelledError:
        await _kill_proc_group(proc)
        raise
    buf = out_b if not err_b else (out_b + b"\n[stderr]\n" + err_b if out_b else err_b)
    if overflow:
        await _kill_proc_group(proc)
        clipped = _format_output(buf, spec.max_output_bytes)
        return 1, f"{clipped}\n...[truncated: exceeded {spec.max_output_bytes} bytes]"
    rc = proc.returncode if proc.returncode is not None else 1
    return rc, _format_output(buf, spec.max_output_bytes)


async def _read_jsonrpc_response(
    stdout: asyncio.StreamReader,
    expected_id: int,
    deadline: float,
) -> dict[str, Any]:
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("MCP stdio response timed out")
        line = await asyncio.wait_for(stdout.readline(), timeout=rem)
        if not line:
            raise RuntimeError("MCP stdio server closed stdout before responding")
        raw = line.decode("utf-8", errors="replace").strip()
        if not raw:
            continue
        parsed: object = json.loads(raw)
        if isinstance(parsed, dict):
            msg_id = cast(dict[str, Any], parsed).get("id")
            if type(msg_id) is int and msg_id == expected_id:
                return cast(dict[str, Any], parsed)


async def _invoke_mcp_stdio(spec: ExternalToolSpec, validated_args: dict[str, Any]) -> tuple[int, str]:
    assert spec.mcp_tool_name is not None
    proc = await asyncio.create_subprocess_exec(
        *spec.command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=max(65_536, spec.max_output_bytes * 2),
        env=_build_sanitized_env(spec),
        start_new_session=True,
    )
    deadline = time.monotonic() + spec.timeout_sec
    try:
        assert proc.stdin is not None and proc.stdout is not None
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "verkt", "version": "0.1.0"},
            },
        }
        proc.stdin.write((json.dumps(init_req, separators=(",", ":")) + "\n").encode("utf-8"))
        await asyncio.wait_for(proc.stdin.drain(), timeout=max(0.05, deadline - time.monotonic()))
        init_resp = await _read_jsonrpc_response(proc.stdout, 1, deadline)
        if "error" in init_resp:
            err_s = json.dumps(init_resp["error"], ensure_ascii=False)
            return 1, _format_output(f"MCP initialize error: {err_s}".encode(), spec.max_output_bytes)

        notif: dict[str, Any] = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
        proc.stdin.write((json.dumps(notif, separators=(",", ":")) + "\n").encode("utf-8"))
        call_req = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": spec.mcp_tool_name, "arguments": validated_args},
        }
        proc.stdin.write((json.dumps(call_req, separators=(",", ":")) + "\n").encode("utf-8"))
        await asyncio.wait_for(proc.stdin.drain(), timeout=max(0.05, deadline - time.monotonic()))
        call_resp = await _read_jsonrpc_response(proc.stdout, 2, deadline)
        if "error" in call_resp:
            err_s = json.dumps(call_resp["error"], ensure_ascii=False)
            return 1, _format_output(f"MCP tools/call error: {err_s}".encode(), spec.max_output_bytes)
        result = call_resp.get("result")
        if not isinstance(result, dict):
            return 0, _format_output(json.dumps(result, ensure_ascii=False).encode("utf-8"), spec.max_output_bytes)
        res_d = cast(dict[str, Any], result)
        is_err = bool(res_d.get("isError", False))
        content = res_d.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for block in cast(list[object], content):
                if isinstance(block, dict) and isinstance(txt := cast(dict[str, Any], block).get("text"), str):
                    parts.append(txt)
                else:
                    parts.append(json.dumps(block, ensure_ascii=False))
            out_text = "\n".join(parts)
        else:
            out_text = json.dumps(res_d, ensure_ascii=False)
        return (1 if is_err else 0), _format_output(out_text.encode("utf-8"), spec.max_output_bytes)
    except TimeoutError:
        return 124, f"External MCP tool ext.{spec.name} timed out after {spec.timeout_sec:.1f}s"
    except asyncio.CancelledError:
        raise
    except json.JSONDecodeError as exc:
        return 1, _format_output(f"MCP stdio error: {exc}".encode(), spec.max_output_bytes)
    except (ValueError, asyncio.LimitOverrunError):
        return 1, "MCP response exceeded maximum line size"
    except Exception as exc:
        return 1, _format_output(f"MCP stdio error: {exc}".encode(), spec.max_output_bytes)
    finally:
        await _kill_proc_group(proc)


def build_external_tools_plugin(
    specs: Sequence[ExternalToolSpec],
    *,
    deny_paths: Sequence[str] = (),
    allowed_names: Collection[str] | None = None,
    guard: SkillGuard | None = None,
) -> tuple[list[dict[str, Any]], PluginInvoker]:
    """Validate all specs via SkillGuard fail-closed and build unconditional TIER3_EXTERNAL plugin."""
    active_guard = guard if guard is not None else SkillGuard()
    seen: set[str] = set()
    validated: list[ExternalToolSpec] = []
    for spec in specs:
        if not isinstance(cast(object, spec), ExternalToolSpec):
            raise VerktError(f"Expected ExternalToolSpec, got {type(spec).__name__}")
        if spec.name in seen:
            raise VerktError(f"Duplicate external tool name: {spec.name!r}")
        seen.add(spec.name)
        _check_control_tokens(f"tool:{spec.name}:name", spec.name)
        _check_control_tokens(f"tool:{spec.name}:description", spec.description)
        if spec.mcp_tool_name is not None:
            _check_control_tokens(f"tool:{spec.name}:mcp_tool_name", spec.mcp_tool_name)
        for arg in spec.args_schema:
            _check_control_tokens(f"tool:{spec.name}:arg:{arg.name}", arg.name)
            _check_control_tokens(f"tool:{spec.name}:arg:{arg.name}:description", arg.description)
            if arg.flag is not None:
                _check_control_tokens(f"tool:{spec.name}:arg:{arg.name}:flag", arg.flag)
        scan = active_guard.scan_directory(spec.skill_dir)
        if not scan.ok:
            raise VerktError(f"SkillGuard rejected {spec.name}: {'; '.join(scan.violations)}")
        _validate_command_binary(spec.command[0], deny_paths)
        validated.append(spec)

    allowed_set = set(allowed_names) if allowed_names is not None else None
    selected = [
        s for s in validated
        if allowed_set is None or s.name in allowed_set or f"{_PLUGIN_ID}.{s.name}" in allowed_set
    ]
    catalog: list[dict[str, Any]] = [
        {
            "plugin_id": _PLUGIN_ID,
            "tool_name": f"{_PLUGIN_ID}.{s.name}",
            "description": s.description,
            "risk_tier": "TIER3_EXTERNAL",
            "args": {a.name: a.arg_type for a in s.args_schema},
        }
        for s in selected
    ]
    spec_map: dict[str, ExternalToolSpec] = {f"{_PLUGIN_ID}.{s.name}": s for s in selected}

    async def _invoke(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        if plugin_id != _PLUGIN_ID or (spec := spec_map.get(tool_name)) is None:
            return 1, f"Unknown external tool: {plugin_id}:{tool_name}"
        try:
            clean_args = _validate_call_args(spec, args)
        except ValueError as exc:
            return 1, f"Invalid arguments for {tool_name}: {exc}"
        if spec.kind == "cli":
            return await _invoke_cli(spec, clean_args)
        return await _invoke_mcp_stdio(spec, clean_args)

    return catalog, _invoke


def compose_plugins(
    plugins: Sequence[tuple[str, list[dict[str, Any]], PluginInvoker]],
) -> tuple[list[dict[str, Any]], PluginInvoker]:
    """Merge multiple (plugin_id, catalog, invoker) plugins fail-closed without duplicates."""
    combined_catalog: list[dict[str, Any]] = []
    dispatch_map: dict[tuple[str, str], PluginInvoker] = {}
    seen_tool_names: set[str] = set()
    for plugin_id, catalog, invoker in plugins:
        if not isinstance(cast(object, plugin_id), str) or not plugin_id.strip() or "\x00" in plugin_id:
            raise ValueError(f"Invalid plugin_id: {plugin_id!r}")
        for entry in catalog:
            if not isinstance(cast(object, entry), dict):
                raise ValueError(f"Catalog entry for {plugin_id!r} must be a dict")
            if entry.get("plugin_id") != plugin_id:
                raise ValueError(
                    f"Catalog entry plugin_id mismatch: expected {plugin_id!r}, got {entry.get('plugin_id')!r}",
                )
            tool_name = entry.get("tool_name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError(f"Catalog entry for {plugin_id!r} missing valid tool_name")
            if not tool_name.startswith(f"{plugin_id}."):
                raise ValueError(
                    f"Catalog entry tool_name {tool_name!r} must be prefixed with '{plugin_id}.'",
                )
            key = (plugin_id, tool_name)
            if key in dispatch_map or tool_name in seen_tool_names:
                raise ValueError(f"Duplicate plugin tool registration: {plugin_id}:{tool_name}")
            seen_tool_names.add(tool_name)
            dispatch_map[key] = invoker
            combined_catalog.append(dict(entry))

    async def _dispatched(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        invoker = dispatch_map.get((plugin_id, tool_name))
        if invoker is None:
            return 1, f"Unknown plugin tool: {plugin_id}:{tool_name}"
        return await invoker(plugin_id, tool_name, args)

    return combined_catalog, _dispatched

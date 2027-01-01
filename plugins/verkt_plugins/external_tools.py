"""SkillGuard-guarded external MCP (persistent stdio / Streamable HTTP) & CLI tool adapter."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
from collections.abc import Collection, Mapping, Sequence
from typing import Any, cast

import httpx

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
    ExternalMcpServerSpec as ExternalMcpServerSpec,
)
from verkt_plugins.external_tools_config import (
    ExternalToolSpec as ExternalToolSpec,
)
from verkt_plugins.external_tools_config import (
    _build_sanitized_env,
    _check_control_tokens,
    _validate_call_args,
    _validate_command_binary,
)
from verkt_plugins.external_tools_config import (
    load_external_tools_and_servers_config as load_external_tools_and_servers_config,
)
from verkt_plugins.external_tools_config import (
    load_external_tools_config as load_external_tools_config,
)
from verkt_plugins.external_tools_config import (
    playwright_mcp_server_spec as playwright_mcp_server_spec,
)
from verkt_plugins.mcp_http import HostResolver, McpHttpClient, McpHttpConfig
from verkt_plugins.mcp_pool import McpServerConfig, McpStdioPool
from verkt_plugins.owner_keystore import OwnerKeyStore

__all__ = [
    "ComposedPluginInvoker", "ExternalArgSpec", "ExternalMcpServerSpec", "ExternalToolSpec",
    "ExternalToolsInvoker", "build_external_tools_plugin", "compose_plugins",
    "discover_mcp_tools", "load_external_tools_and_servers_config",
    "load_external_tools_config", "playwright_mcp_server_spec",
]

_SAFE_NAME_RE = re.compile(r"[^a-z0-9_.-]+")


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


def _redact_text(text: str, keystore: OwnerKeyStore | None) -> str:
    clean = text.replace("\x00", "")
    return keystore.redact(clean) if keystore is not None else clean_cut_redact(clean)[0]


def _format_output(raw: bytes, max_bytes: int, keystore: OwnerKeyStore | None = None) -> str:
    return _redact_text(raw[:max_bytes].decode("utf-8", errors="replace"), keystore)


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

    t_out, t_err = asyncio.create_task(_pump(proc.stdout, out_buf)), asyncio.create_task(_pump(proc.stderr, err_buf))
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


async def _invoke_cli(
    spec: ExternalToolSpec, validated_args: dict[str, Any], keystore: OwnerKeyStore | None,
) -> tuple[int, str]:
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
        argv.extend(("--", *positionals))
    proc = await asyncio.create_subprocess_exec(
        *argv, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        env=_build_sanitized_env(spec, keystore=keystore), start_new_session=True,
    )
    try:
        out_b, err_b, overflow = await asyncio.wait_for(
            _read_cli_bounded(proc, spec.max_output_bytes), timeout=spec.timeout_sec,
        )
    except TimeoutError:
        await _kill_proc_group(proc)
        return 124, _redact_text(f"External tool ext.{spec.name} timed out after {spec.timeout_sec:.1f}s", keystore)
    except asyncio.CancelledError:
        await _kill_proc_group(proc)
        raise
    buf = out_b if not err_b else (out_b + b"\n[stderr]\n" + err_b if out_b else err_b)
    if overflow:
        await _kill_proc_group(proc)
        clipped = _format_output(buf, spec.max_output_bytes, keystore)
        return 1, f"{clipped}\n...[truncated: exceeded {spec.max_output_bytes} bytes]"
    rc = proc.returncode if proc.returncode is not None else 1
    return rc, _format_output(buf, spec.max_output_bytes, keystore)


def _spec_server_id(spec: ExternalToolSpec) -> str:
    return spec.server_id if spec.server_id is not None else spec.name


def _extra_passthrough_env(env_passthrough: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((k, os.environ[k]) for k in env_passthrough if k in os.environ)


def _normalize_discovered_name(server_id: str, raw_tool_name: str) -> str:
    cand = _SAFE_NAME_RE.sub("_", f"{server_id}.{raw_tool_name}".lower()).strip("._-")
    return (cand if (cand and cand[0].isalpha()) else f"t_{cand}")[:64]


def _validate_spec_security(spec: ExternalToolSpec, *, guard: SkillGuard, deny_paths: Sequence[str]) -> None:
    _check_control_tokens(f"tool:{spec.name}:name", spec.name)
    _check_control_tokens(f"tool:{spec.name}:description", spec.description)
    if spec.mcp_tool_name is not None:
        _check_control_tokens(f"tool:{spec.name}:mcp_tool_name", spec.mcp_tool_name)
    for arg in spec.args_schema:
        _check_control_tokens(f"tool:{spec.name}:arg:{arg.name}", arg.name)
        _check_control_tokens(f"tool:{spec.name}:arg:{arg.name}:description", arg.description)
        if arg.flag is not None:
            _check_control_tokens(f"tool:{spec.name}:arg:{arg.name}:flag", arg.flag)
    if spec.skill_dir is not None:
        scan = guard.scan_directory(spec.skill_dir)
        if not scan.ok:
            raise VerktError(f"SkillGuard rejected {spec.name}: {'; '.join(scan.violations)}")
    if spec.kind in ("cli", "mcp_stdio"):
        _validate_command_binary(spec.command[0], deny_paths)


class ExternalToolsInvoker:
    """Async PluginInvoker with persistent MCP stdio pool, HTTP/SSE clients, and graceful aclose()."""

    def __init__(
        self, spec_map: dict[str, ExternalToolSpec], *, pool: McpStdioPool,
        http_clients: dict[str, McpHttpClient], keystore: OwnerKeyStore | None,
        owns_pool: bool, owns_http: set[str],
    ) -> None:
        self._spec_map, self.pool, self.http_clients = spec_map, pool, http_clients
        self._keystore, self._owns_pool, self._owns_http = keystore, owns_pool, owns_http
        self._http_initialized: set[str] = set()

    async def __call__(self, plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        if plugin_id != _PLUGIN_ID or (spec := self._spec_map.get(tool_name)) is None:
            return 1, f"Unknown external tool: {plugin_id}:{tool_name}"
        try:
            clean_args = _validate_call_args(spec, args)
        except ValueError as exc:
            return 1, _redact_text(f"Invalid arguments for {tool_name}: {exc}", self._keystore)
        if spec.kind == "cli":
            return await _invoke_cli(spec, clean_args, self._keystore)
        sid = _spec_server_id(spec)
        assert spec.mcp_tool_name is not None
        if spec.kind == "mcp_stdio":
            rc, out = await self.pool.call_tool(sid, spec.mcp_tool_name, clean_args, timeout_sec=spec.timeout_sec)
            if rc != 0 and ("exceed the limit" in out or "Separator is not found" in out):
                return 1, "MCP response exceeded maximum line size"
            return rc, _format_output(out.encode("utf-8", "replace"), spec.max_output_bytes, self._keystore)
        client = self.http_clients[sid]
        try:
            if sid not in self._http_initialized:
                await client.initialize()
                self._http_initialized.add(sid)
            rc, out = await client.call_tool(spec.mcp_tool_name, clean_args)
            return rc, _format_output(out.encode("utf-8", "replace"), spec.max_output_bytes, self._keystore)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return 1, _redact_text(f"MCP HTTP error: {exc}", self._keystore)

    async def aclose(self) -> None:
        if self._owns_pool:
            await self.pool.aclose()
        for sid in list(self._owns_http):
            if (cli := self.http_clients.get(sid)) is not None:
                await cli.aclose()


async def discover_mcp_tools(
    servers: Sequence[ExternalMcpServerSpec], *, pool: McpStdioPool | None = None,
    http_clients: Mapping[str, McpHttpClient] | None = None, keystore: OwnerKeyStore | None = None,
    deny_paths: Sequence[str] = (), guard: SkillGuard | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None, http_resolver: HostResolver | None = None,
) -> tuple[list[ExternalToolSpec], McpStdioPool, dict[str, McpHttpClient]]:
    """Auto-discover tools via tools/list from stdio and HTTP/SSE MCP servers preserving schemas & RO tier."""
    active_guard = guard if guard is not None else SkillGuard()
    active_ks = keystore if keystore is not None else OwnerKeyStore()
    active_pool = pool if pool is not None else McpStdioPool(keystore=active_ks)
    active_http: dict[str, McpHttpClient] = dict(http_clients) if http_clients is not None else {}
    discovered: list[ExternalToolSpec] = []

    for srv in servers:
        if srv.skill_dir is not None:
            scan = active_guard.scan_directory(srv.skill_dir)
            if not scan.ok:
                raise VerktError(f"SkillGuard rejected MCP server {srv.server_id}: {'; '.join(scan.violations)}")
        if srv.transport == "stdio":
            _validate_command_binary(srv.command[0], deny_paths)
            active_pool.register(
                McpServerConfig(
                    server_id=srv.server_id, command=srv.command, cwd=srv.cwd,
                    env_allowlist=srv.secret_keys, extra_env=_extra_passthrough_env(srv.env_passthrough),
                    startup_timeout_sec=min(15.0, srv.timeout_sec), call_timeout_sec=srv.timeout_sec,
                    ro_tools=srv.ro_tools,
                )
            )
            raw_tools = await active_pool.list_tools(srv.server_id, timeout_sec=srv.timeout_sec)
        else:
            assert srv.url is not None
            if (cli := active_http.get(srv.server_id)) is None:
                cli = McpHttpClient(
                    McpHttpConfig(
                        server_id=srv.server_id, url=srv.url, header_secrets=srv.header_secrets,
                        timeout_sec=srv.timeout_sec, max_response_bytes=srv.max_output_bytes,
                        allow_loopback=srv.allow_loopback, ro_tools=srv.ro_tools,
                    ),
                    keystore=active_ks, transport=http_transport, resolver=http_resolver,
                )
                active_http[srv.server_id] = cli
            await cli.initialize()
            raw_tools = await cli.list_tools()

        for td in raw_tools:
            raw_name = str(td.get("name", "")).strip()
            if not raw_name:
                continue
            desc = str(td.get("description") or f"MCP tool {raw_name}").strip()
            _check_control_tokens(f"mcp:{srv.server_id}:{raw_name}:name", raw_name)
            _check_control_tokens(f"mcp:{srv.server_id}:{raw_name}:description", desc)
            schema_o: object = td.get("inputSchema")
            in_schema = cast(dict[str, Any], schema_o) if isinstance(schema_o, dict) else {"type": "object"}
            discovered.append(
                ExternalToolSpec(
                    name=_normalize_discovered_name(srv.server_id, raw_name), description=desc,
                    kind="mcp_stdio" if srv.transport == "stdio" else "mcp_http",
                    skill_dir=srv.skill_dir, command=srv.command if srv.transport == "stdio" else (),
                    url=srv.url if srv.transport == "http" else None, allow_loopback=srv.allow_loopback,
                    server_id=srv.server_id, mcp_tool_name=raw_name, timeout_sec=srv.timeout_sec,
                    max_output_bytes=srv.max_output_bytes, env_passthrough=srv.env_passthrough,
                    secret_keys=srv.secret_keys, header_secrets=srv.header_secrets,
                    input_schema=in_schema, risk_tier="RO" if raw_name in srv.ro_tools else "TIER3_EXTERNAL",
                )
            )
    return discovered, active_pool, active_http


def build_external_tools_plugin(
    specs: Sequence[ExternalToolSpec], *, deny_paths: Sequence[str] = (),
    allowed_names: Collection[str] | None = None, guard: SkillGuard | None = None,
    keystore: OwnerKeyStore | None = None, mcp_pool: McpStdioPool | None = None,
    http_clients: Mapping[str, McpHttpClient] | None = None,
    http_transport: httpx.AsyncBaseTransport | None = None, http_resolver: HostResolver | None = None,
) -> tuple[list[dict[str, Any]], ExternalToolsInvoker]:
    """Validate all specs via SkillGuard fail-closed and build persistent MCP/CLI plugin."""
    active_guard = guard if guard is not None else SkillGuard()
    seen, validated = set[str](), list[ExternalToolSpec]()
    for spec in specs:
        if not isinstance(cast(object, spec), ExternalToolSpec):
            raise VerktError(f"Expected ExternalToolSpec, got {type(spec).__name__}")
        if spec.name in seen:
            raise VerktError(f"Duplicate external tool name: {spec.name!r}")
        seen.add(spec.name)
        _validate_spec_security(spec, guard=active_guard, deny_paths=deny_paths)
        validated.append(spec)

    allowed_set = set(allowed_names) if allowed_names is not None else None
    selected = [
        s for s in validated
        if allowed_set is None or s.name in allowed_set or f"{_PLUGIN_ID}.{s.name}" in allowed_set
    ]
    stdio_specs = [s for s in selected if s.kind == "mcp_stdio"]
    max_line = max((max(65_536, s.max_output_bytes * 2) for s in stdio_specs), default=1_048_576)
    owns_pool = mcp_pool is None
    active_pool = mcp_pool if mcp_pool is not None else McpStdioPool(keystore=keystore, max_line_bytes=max_line)
    reg_stdio: set[str] = set()
    for s in stdio_specs:
        sid = _spec_server_id(s)
        if sid not in reg_stdio:
            ro_s = frozenset(
                t.mcp_tool_name for t in stdio_specs
                if _spec_server_id(t) == sid and t.risk_tier == "RO" and t.mcp_tool_name
            )
            active_pool.register(
                McpServerConfig(
                    server_id=sid, command=s.command, env_allowlist=s.secret_keys,
                    extra_env=_extra_passthrough_env(s.env_passthrough),
                    startup_timeout_sec=min(15.0, s.timeout_sec), call_timeout_sec=s.timeout_sec, ro_tools=ro_s,
                )
            )
            reg_stdio.add(sid)

    active_http: dict[str, McpHttpClient] = dict(http_clients) if http_clients is not None else {}
    owns_http: set[str] = set()
    for s in selected:
        if s.kind == "mcp_http" and (sid := _spec_server_id(s)) not in active_http:
            assert s.url is not None
            ro_h = frozenset(
                t.mcp_tool_name for t in selected
                if t.kind == "mcp_http" and _spec_server_id(t) == sid and t.risk_tier == "RO" and t.mcp_tool_name
            )
            active_http[sid] = McpHttpClient(
                McpHttpConfig(
                    server_id=sid, url=s.url, header_secrets=s.header_secrets, timeout_sec=s.timeout_sec,
                    max_response_bytes=max(65_536, s.max_output_bytes), allow_loopback=s.allow_loopback, ro_tools=ro_h,
                ),
                keystore=keystore, transport=http_transport, resolver=http_resolver,
            )
            owns_http.add(sid)

    catalog: list[dict[str, Any]] = []
    for s in selected:
        entry: dict[str, Any] = {
            "plugin_id": _PLUGIN_ID, "tool_name": f"{_PLUGIN_ID}.{s.name}",
            "description": s.description, "risk_tier": s.risk_tier,
            "args": {a.name: a.arg_type for a in s.args_schema},
        }
        if s.input_schema is not None:
            entry["input_schema"] = s.input_schema
        catalog.append(entry)

    invoker = ExternalToolsInvoker(
        {f"{_PLUGIN_ID}.{s.name}": s for s in selected},
        pool=active_pool, http_clients=active_http, keystore=keystore,
        owns_pool=owns_pool, owns_http=owns_http,
    )
    return catalog, invoker


class ComposedPluginInvoker:
    """Dispatches across composed plugins and forwards aclose() to any closeable plugin invokers."""

    def __init__(self, dispatch_map: dict[tuple[str, str], PluginInvoker]) -> None:
        self._dispatch_map = dispatch_map

    async def __call__(self, plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        invoker = self._dispatch_map.get((plugin_id, tool_name))
        if invoker is None:
            return 1, f"Unknown plugin tool: {plugin_id}:{tool_name}"
        return await invoker(plugin_id, tool_name, args)

    async def aclose(self) -> None:
        seen_ids: set[int] = set()
        for inv in self._dispatch_map.values():
            if id(inv) in seen_ids:
                continue
            seen_ids.add(id(inv))
            close_fn = getattr(inv, "aclose", None)
            if callable(close_fn) and asyncio.iscoroutine(res := close_fn()):
                await res


def compose_plugins(
    plugins: Sequence[tuple[str, list[dict[str, Any]], PluginInvoker]],
) -> tuple[list[dict[str, Any]], ComposedPluginInvoker]:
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
                raise ValueError(f"Catalog entry tool_name {tool_name!r} must be prefixed with '{plugin_id}.'")
            key = (plugin_id, tool_name)
            if key in dispatch_map or tool_name in seen_tool_names:
                raise ValueError(f"Duplicate plugin tool registration: {plugin_id}:{tool_name}")
            seen_tool_names.add(tool_name)
            dispatch_map[key] = invoker
            combined_catalog.append(dict(entry))
    return combined_catalog, ComposedPluginInvoker(dispatch_map)

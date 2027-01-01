"""Persistent stdio MCP process pool, framing auto-detector, and pure-Python JSON Schema validator."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import math
import os
import signal
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn, cast

from verkt.domain.models import require_pos_finite_float, require_pos_int
from verkt_plugins.owner_keystore import OwnerKeyStore

__all__ = ["McpServerConfig", "McpStdioPool", "validate_json_schema"]

_PROTOCOL_VERSION = "2024-11-05"
_SAFE_BASE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR")
_MAX_SCHEMA_DEPTH = 16


def _reject_nan_inf(tok: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _json_equal(a: object, b: object) -> bool:
    return (type(a) is type(b) and a == b) if (isinstance(a, bool) or isinstance(b, bool)) else (a == b)


def _check_type(t_name: str, value: Any) -> bool:
    if t_name == "null":
        return value is None
    if t_name == "boolean":
        return type(value) is bool
    if t_name == "integer":
        return type(value) is int
    if t_name == "number":
        return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    return (
        (t_name == "string" and isinstance(value, str))
        or (t_name == "array" and isinstance(value, list))
        or (t_name == "object" and isinstance(value, dict))
    )


def _validate_node(schema: Mapping[str, Any], value: Any, depth: int, max_depth: int, path: str) -> tuple[bool, str]:
    if depth > max_depth:
        return False, f"{path}: max nesting depth ({max_depth}) exceeded"
    if not isinstance(cast(object, schema), Mapping):
        return False, f"{path}: invalid schema object"
    for comb, exact_one in (("anyOf", False), ("oneOf", True)):
        if comb in schema:
            raw_subs: object = schema[comb]
            if not isinstance(raw_subs, list) or not raw_subs:
                return False, f"{path}: invalid {comb}"
            hits = sum(
                1
                for s in cast(list[object], raw_subs)
                if _validate_node(cast(Mapping[str, Any], s), value, depth + 1, max_depth, path)[0]
            )
            if (hits != 1) if exact_one else (hits == 0):
                return False, f"{path}: failed {comb} (matched {hits})"
    if "enum" in schema:
        raw_opts: object = schema["enum"]
        if not isinstance(raw_opts, list) or not any(_json_equal(value, o) for o in cast(list[object], raw_opts)):
            return False, f"{path}: value not in enum"
    if "type" in schema:
        raw_t: object = schema["type"]
        types: list[object] = (
            [raw_t] if isinstance(raw_t, str) else (list(cast(list[object], raw_t)) if isinstance(raw_t, list) else [])
        )
        if not types or not all(isinstance(t, str) for t in types):
            return False, f"{path}: invalid type declaration"
        if not any(_check_type(cast(str, t), value) for t in types):
            return False, f"{path}: expected {raw_t!r}, got {type(value).__name__}"
    if isinstance(value, str):
        lo_s, hi_s = schema.get("minLength"), schema.get("maxLength")
        if (lo_s is not None and (type(lo_s) is not int or len(value) < lo_s)) or (
            hi_s is not None and (type(hi_s) is not int or len(value) > hi_s)
        ):
            return False, f"{path}: string length out of bounds"
    if not isinstance(value, bool) and isinstance(value, (int, float)):
        if not math.isfinite(value):
            return False, f"{path}: non-finite number rejected"
        lo, hi = schema.get("minimum"), schema.get("maximum")
        if (lo is not None and not isinstance(lo, bool) and isinstance(lo, (int, float)) and value < lo) or (
            hi is not None and not isinstance(hi, bool) and isinstance(hi, (int, float)) and value > hi
        ):
            return False, f"{path}: number out of bounds"
    if isinstance(value, list):
        items_list = cast(list[Any], value)
        lo_i, hi_i = schema.get("minItems"), schema.get("maxItems")
        if (lo_i is not None and (type(lo_i) is not int or len(items_list) < lo_i)) or (
            hi_i is not None and (type(hi_i) is not int or len(items_list) > hi_i)
        ):
            return False, f"{path}: array length out of bounds"
        if isinstance(item_s := schema.get("items"), Mapping):
            for idx, elem in enumerate(items_list):
                ok, err = _validate_node(cast(Mapping[str, Any], item_s), elem, depth + 1, max_depth, f"{path}[{idx}]")
                if not ok:
                    return False, err
    if isinstance(value, dict):
        obj = cast(dict[str, Any], value)
        raw_req: object = schema.get("required")
        if isinstance(raw_req, list):
            for rk in cast(list[object], raw_req):
                if not isinstance(rk, str) or rk not in obj:
                    return False, f"{path}: missing required {rk!r}"
        props = schema.get("properties")
        pmap: Mapping[str, Any] = cast(Mapping[str, Any], props) if isinstance(props, Mapping) else {}
        addl: object = schema.get("additionalProperties", True)
        addl_map = cast(Mapping[str, Any], addl) if isinstance(addl, Mapping) else None
        for k, v in obj.items():
            if not isinstance(cast(object, k), str):
                return False, f"{path}: keys must be strings"
            sub: object = pmap.get(k) if k in pmap else addl_map
            if isinstance(sub, Mapping):
                ok, err = _validate_node(cast(Mapping[str, Any], sub), v, depth + 1, max_depth, f"{path}.{k}")
                if not ok:
                    return False, err
            elif k not in pmap and addl is False:
                return False, f"{path}: unexpected property {k!r}"
    return True, ""


def validate_json_schema(schema: Mapping[str, Any], value: Any, *, max_depth: int = 8) -> tuple[bool, str]:
    """Pure-Python fail-closed recursive JSON Schema validator with depth cap."""
    if type(max_depth) is not int or not (1 <= max_depth <= _MAX_SCHEMA_DEPTH):
        return False, f"Invalid max_depth: {max_depth!r}"
    if not isinstance(cast(object, schema), Mapping):
        return False, "Schema must be a mapping"
    return _validate_node(schema, value, 0, max_depth, "$")


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """Configuration for a persistent stdio MCP server managed by McpStdioPool."""

    server_id: str
    command: tuple[str, ...]
    cwd: str | None = None
    env_allowlist: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
    startup_timeout_sec: float = 15.0
    call_timeout_sec: float = 30.0
    ro_tools: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        sid, cwd_o = cast(object, self.server_id), cast(object, self.cwd)
        if not isinstance(sid, str) or not sid.strip() or "\x00" in sid:
            raise ValueError(f"Invalid server_id: {self.server_id!r}")
        if not isinstance(cast(object, self.command), tuple) or not self.command or any(
            not isinstance(cast(object, c), str) or not c or "\x00" in c for c in self.command
        ):
            raise ValueError("command must be a non-empty tuple of non-empty strings without NUL")
        if cwd_o is not None and (not isinstance(cwd_o, str) or not cwd_o.strip() or "\x00" in cwd_o):
            raise ValueError(f"Invalid cwd: {self.cwd!r}")
        require_pos_finite_float("startup_timeout_sec", self.startup_timeout_sec)
        require_pos_finite_float("call_timeout_sec", self.call_timeout_sec)
        if any(not isinstance(cast(object, k), str) or not k or "\x00" in k for k in self.env_allowlist):
            raise ValueError("env_allowlist entries must be non-empty strings without NUL")
        bad_env = any(
            len(p) != 2 or any(not isinstance(cast(object, x), str) or "\x00" in x for x in p)
            for p in self.extra_env
        )
        if bad_env:
            raise ValueError("extra_env must contain (str, str) pairs without NUL")


@dataclass(slots=True)
class _ServerConn:
    pool_key: tuple[str, tuple[str, ...], str]
    proc: asyncio.subprocess.Process
    stderr_task: asyncio.Task[None]
    stderr_ring: deque[str]
    next_id: int = 1


async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.stdin is not None and not proc.stdin.is_closing():
        with contextlib.suppress(OSError):
            proc.stdin.close()
    try:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGTERM)
            with contextlib.suppress(TimeoutError, OSError):
                await asyncio.wait_for(proc.wait(), timeout=1.0)
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
    if proc.returncode is None:
        with contextlib.suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=2.0)


async def _read_rpc_message(
    stdout: asyncio.StreamReader, expected_id: int, deadline: float, max_bytes: int
) -> dict[str, Any]:
    while True:
        if (rem := deadline - time.monotonic()) <= 0:
            raise TimeoutError("MCP stdio response timed out")
        line = await asyncio.wait_for(stdout.readline(), timeout=rem)
        if not line:
            raise EOFError("MCP stdio server closed stdout")
        if line.lower().startswith(b"content-length:"):
            try:
                length = int(line.split(b":", 1)[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid Content-Length: {exc}") from None
            if not (0 < length <= max_bytes):
                raise ValueError(f"Content-Length out of bounds: {length}")
            while True:
                if (rem := deadline - time.monotonic()) <= 0:
                    raise TimeoutError("MCP stdio header timed out")
                hdr = await asyncio.wait_for(stdout.readline(), timeout=rem)
                if not hdr:
                    raise EOFError("MCP stdio closed during headers")
                if hdr in (b"\r\n", b"\n"):
                    break
            if (rem := deadline - time.monotonic()) <= 0:
                raise TimeoutError("MCP stdio body timed out")
            raw_text = (await asyncio.wait_for(stdout.readexactly(length), timeout=rem)).decode("utf-8", "replace")
        else:
            raw_text = line.decode("utf-8", "replace").strip()
            if not raw_text:
                continue
        parsed: object = json.loads(raw_text, parse_constant=_reject_nan_inf)
        if isinstance(parsed, dict):
            msg = cast(dict[str, Any], parsed)
            if type(msg.get("id")) is int and msg.get("id") == expected_id:
                return msg


def _format_tool_result(result: object) -> tuple[int, str]:
    if not isinstance(result, dict):
        return 0, json.dumps(result, ensure_ascii=False)
    res_d = cast(dict[str, Any], result)
    rc = 1 if bool(res_d.get("isError", False)) else 0
    content = res_d.get("content")
    if isinstance(content, list):
        parts = [
            cast(str, cast(dict[str, Any], b)["text"])
            if isinstance(b, dict) and isinstance(cast(dict[str, Any], b).get("text"), str)
            else json.dumps(b, ensure_ascii=False)
            for b in cast(list[object], content)
        ]
        return rc, "\n".join(parts)
    return rc, json.dumps(res_d, ensure_ascii=False)


class McpStdioPool:
    """Persistent 1-PID-per-server stdio MCP pool with auto-reconnect and secret redaction."""

    def __init__(
        self, servers: Sequence[McpServerConfig] = (), *, keystore: OwnerKeyStore | None = None,
        max_line_bytes: int = 1_048_576, stderr_ring_lines: int = 64,
    ) -> None:
        require_pos_int("max_line_bytes", max_line_bytes)
        require_pos_int("stderr_ring_lines", stderr_ring_lines)
        self._keystore = keystore if keystore is not None else OwnerKeyStore()
        self._max_line_bytes, self._stderr_ring_lines = max_line_bytes, stderr_ring_lines
        self._configs: dict[str, McpServerConfig] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._conns: dict[str, _ServerConn] = {}
        for cfg in servers:
            self.register(cfg)

    def register(self, config: McpServerConfig) -> None:
        self._configs[config.server_id] = config
        self._locks.setdefault(config.server_id, asyncio.Lock())

    def server_pid(self, server_id: str) -> int | None:
        conn = self._conns.get(server_id)
        return conn.proc.pid if (conn is not None and conn.proc.returncode is None) else None

    def stderr_tail(self, server_id: str) -> tuple[str, ...]:
        return tuple(conn.stderr_ring) if (conn := self._conns.get(server_id)) is not None else ()

    def _build_env(self, cfg: McpServerConfig) -> tuple[dict[str, str], str]:
        env: dict[str, str] = {k: os.environ[k] for k in _SAFE_BASE_ENV if k in os.environ}
        env.update(cfg.extra_env)
        env.update(self._keystore.resolve_env(cfg.server_id, cfg.env_allowlist or None))
        return env, hashlib.sha256(json.dumps(sorted(env.items()), separators=(",", ":")).encode()).hexdigest()[:16]

    async def _drain_stderr(self, stream: asyncio.StreamReader, ring: deque[str]) -> None:
        try:
            while line := await stream.readline():
                ring.append(self._keystore.redact(line.decode("utf-8", "replace").replace("\x00", "").rstrip("\r\n")))
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _reap_server(self, server_id: str) -> None:
        if (conn := self._conns.pop(server_id, None)) is None:
            return
        if not conn.stderr_task.done():
            conn.stderr_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await conn.stderr_task
        await _kill_and_reap(conn.proc)

    async def _send_rpc(
        self, conn: _ServerConn, method: str, params: dict[str, Any], timeout_sec: float
    ) -> dict[str, Any]:
        assert conn.proc.stdin is not None and conn.proc.stdout is not None
        req_id = conn.next_id
        conn.next_id += 1
        req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        wire = (json.dumps(req, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        deadline = time.monotonic() + timeout_sec
        conn.proc.stdin.write(wire)
        await asyncio.wait_for(conn.proc.stdin.drain(), timeout=max(0.05, deadline - time.monotonic()))
        return await _read_rpc_message(conn.proc.stdout, req_id, deadline, self._max_line_bytes)

    async def _ensure_conn(self, cfg: McpServerConfig) -> _ServerConn:
        env, env_hash = self._build_env(cfg)
        pool_key = (cfg.server_id, cfg.command, env_hash)
        if (ex := self._conns.get(cfg.server_id)) is not None:
            if ex.pool_key == pool_key and ex.proc.returncode is None:
                return ex
            await self._reap_server(cfg.server_id)
        proc = await asyncio.create_subprocess_exec(
            *cfg.command, cwd=cfg.cwd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, limit=max(65_536, self._max_line_bytes), env=env, start_new_session=True,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        ring: deque[str] = deque(maxlen=self._stderr_ring_lines)
        conn = _ServerConn(pool_key, proc, asyncio.create_task(self._drain_stderr(proc.stderr, ring)), ring)
        self._conns[cfg.server_id] = conn
        try:
            init_p = {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "verkt", "version": "0.4.0"},
            }
            if "error" in (init_resp := await self._send_rpc(conn, "initialize", init_p, cfg.startup_timeout_sec)):
                raise RuntimeError(self._keystore.redact(f"MCP initialize failed: {init_resp['error']}"))
            proc.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized","params":{}}\n')
            await asyncio.wait_for(proc.stdin.drain(), timeout=min(5.0, cfg.startup_timeout_sec))
        except BaseException:
            await self._reap_server(cfg.server_id)
            raise
        return conn

    def _get_config(self, server_id: str) -> McpServerConfig:
        if (cfg := self._configs.get(server_id)) is None:
            raise KeyError(f"Unknown MCP server_id: {server_id!r}")
        return cfg

    async def list_tools(self, server_id: str, *, timeout_sec: float | None = None) -> list[dict[str, Any]]:
        cfg = self._get_config(server_id)
        t_sec = cfg.call_timeout_sec if timeout_sec is None else timeout_sec
        require_pos_finite_float("timeout_sec", t_sec)
        async with self._locks[server_id]:
            for attempt in range(2):
                try:
                    resp = await self._send_rpc(await self._ensure_conn(cfg), "tools/list", {}, t_sec)
                    if "error" in resp:
                        raise RuntimeError(self._keystore.redact(f"MCP tools/list error: {resp['error']}"))
                    res_o: object = resp.get("result")
                    res_d = cast(dict[str, Any], res_o) if isinstance(res_o, dict) else {}
                    raw_tools: object = res_d.get("tools", [])
                    if not isinstance(raw_tools, list):
                        return []
                    out: list[dict[str, Any]] = []
                    for item in cast(list[object], raw_tools):
                        if not isinstance(item, dict):
                            continue
                        td = dict(cast(dict[str, Any], item))
                        ro = str(td.get("name", "")) in cfg.ro_tools
                        td["risk_tier"] = "RO" if ro else "TIER3_EXTERNAL"
                        if isinstance(td.get("description"), str):
                            td["description"] = self._keystore.redact(td["description"])
                        out.append(td)
                    return out
                except (EOFError, BrokenPipeError, ConnectionResetError):
                    await self._reap_server(server_id)
                    if attempt == 1:
                        raise
                except asyncio.CancelledError:
                    await self._reap_server(server_id)
                    raise
            return []

    async def call_tool(
        self, server_id: str, tool_name: str, arguments: Mapping[str, Any] | None = None,
        *, timeout_sec: float | None = None,
    ) -> tuple[int, str]:
        cfg = self._get_config(server_id)
        if not isinstance(cast(object, tool_name), str) or not tool_name.strip() or "\x00" in tool_name:
            return 1, "Invalid MCP tool_name"
        t_sec = cfg.call_timeout_sec if timeout_sec is None else timeout_sec
        require_pos_finite_float("timeout_sec", t_sec)
        args_dict = dict(arguments) if arguments is not None else {}
        async with self._locks[server_id]:
            for attempt in range(2):
                try:
                    resp = await self._send_rpc(
                        await self._ensure_conn(cfg), "tools/call", {"name": tool_name, "arguments": args_dict}, t_sec
                    )
                    if "error" in resp:
                        return 1, self._keystore.redact(f"MCP tools/call error: {resp['error']}")
                    rc, text = _format_tool_result(resp.get("result"))
                    return rc, self._keystore.redact(text)
                except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
                    await self._reap_server(server_id)
                    if attempt == 1:
                        return 1, self._keystore.redact(f"MCP stdio disconnected: {exc}")
                except TimeoutError:
                    await self._reap_server(server_id)
                    return 124, self._keystore.redact(f"MCP tool {tool_name} timed out after {t_sec:.1f}s")
                except asyncio.CancelledError:
                    await self._reap_server(server_id)
                    raise
                except Exception as exc:
                    await self._reap_server(server_id)
                    return 1, self._keystore.redact(f"MCP stdio error: {exc}")
            return 1, "MCP stdio reconnect failed"

    async def healthcheck(self, server_id: str, *, timeout_sec: float = 5.0) -> bool:
        if server_id not in self._configs:
            return False
        require_pos_finite_float("timeout_sec", timeout_sec)
        async with self._locks[server_id]:
            conn = self._conns.get(server_id)
            if conn is None or conn.proc.returncode is not None:
                return False
            try:
                resp = await self._send_rpc(conn, "ping", {}, timeout_sec)
                err = resp.get("error")
                return "result" in resp or (isinstance(err, dict) and cast(dict[str, Any], err).get("code") == -32601)
            except asyncio.CancelledError:
                await self._reap_server(server_id)
                raise
            except Exception:
                await self._reap_server(server_id)
                return False

    async def aclose(self) -> None:
        for sid in list(self._conns.keys()):
            await self._reap_server(sid)

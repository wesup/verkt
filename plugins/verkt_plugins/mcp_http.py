"""Streamable HTTP + SSE MCP client with DNS-pinning SSRF guard and OwnerKeyStore redaction."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, NoReturn, cast

import httpx

from verkt.domain.models import require_pos_finite_float, require_pos_int
from verkt_plugins.owner_keystore import OwnerKeyStore

__all__ = ["McpHttpClient", "McpHttpConfig", "resolve_and_pin_ip"]

_PROTOCOL_VERSION = "2024-11-05"
_MAX_REDIRECTS = 3
_LOOPBACK_STRS = frozenset({"127.0.0.1", "::1"})

HostResolver = Callable[[str, int], Awaitable[list[str]]]


def _reject_nan_inf(tok: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _validate_ip(raw_ip: str, host: str, *, allow_loopback: bool) -> str:
    ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    ip_s = str(ip)
    if ip.is_global:
        return ip_s
    if allow_loopback and ip_s in _LOOPBACK_STRS:
        return ip_s
    raise PermissionError(f"Blocked non-global IP {ip_s} for host {host!r}")


async def resolve_and_pin_ip(
    host: str,
    port: int,
    *,
    allow_loopback: bool = False,
    resolver: HostResolver | None = None,
) -> str:
    """Resolve host and verify every IP is global (or exact loopback when allow_loopback=True)."""
    if not isinstance(cast(object, host), str) or not host.strip() or "\x00" in host:
        raise ValueError(f"Invalid host: {host!r}")
    try:
        ipaddress.ip_address(host.strip("[]"))
        raw_ips = [host.strip("[]")]
    except ValueError:
        if resolver is not None:
            raw_ips = await resolver(host, port)
        else:
            infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
            raw_ips = [str(info[4][0]) for info in infos]
    if not raw_ips:
        raise ValueError(f"DNS resolution returned no addresses for {host!r}")
    pinned: str | None = None
    for raw_ip in raw_ips:
        checked = _validate_ip(raw_ip, host, allow_loopback=allow_loopback)
        if pinned is None:
            pinned = checked
    assert pinned is not None
    return pinned


@dataclass(frozen=True, slots=True)
class McpHttpConfig:
    """Configuration for a Streamable HTTP / SSE MCP server."""

    server_id: str
    url: str
    header_secrets: tuple[tuple[str, str], ...] = ()
    timeout_sec: float = 30.0
    max_response_bytes: int = 262_144
    allow_loopback: bool = False
    ro_tools: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.server_id), str) or not self.server_id.strip() or "\x00" in self.server_id:
            raise ValueError(f"Invalid server_id: {self.server_id!r}")
        if (
            not isinstance(cast(object, self.url), str)
            or not self.url.strip()
            or any(c.isspace() for c in self.url)
            or "\x00" in self.url
        ):
            raise ValueError(f"Invalid MCP HTTP url: {self.url!r}")
        parsed = urllib.parse.urlsplit(self.url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Unsupported MCP HTTP url: {self.url!r}")
        require_pos_finite_float("timeout_sec", self.timeout_sec)
        require_pos_int("max_response_bytes", self.max_response_bytes)
        if type(self.allow_loopback) is not bool:
            raise ValueError("allow_loopback must be a boolean")
        for pair in self.header_secrets:
            if len(pair) != 2 or any(
                not isinstance(cast(object, x), str) or not x.strip() or any(c in x for c in "\x00\r\n")
                for x in pair
            ):
                raise ValueError("header_secrets must be (header_name, secret_key) pairs")


def _parse_sse_response(raw_bytes: bytes, expected_id: int | None) -> dict[str, Any]:
    text = raw_bytes.decode("utf-8", errors="replace")
    data_lines: list[str] = []
    last_msg: dict[str, Any] | None = None

    def _flush() -> dict[str, Any] | None:
        nonlocal last_msg
        if not data_lines:
            return None
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return None
        parsed: object = json.loads(payload, parse_constant=_reject_nan_inf)
        if isinstance(parsed, dict):
            msg = cast(dict[str, Any], parsed)
            last_msg = msg
            if expected_id is not None and type(msg.get("id")) is int and msg.get("id") == expected_id:
                return msg
        return None

    for line in text.splitlines():
        if not line.strip():
            hit = _flush()
            if hit is not None:
                return hit
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    hit = _flush()
    if hit is not None:
        return hit
    if last_msg is not None:
        return last_msg
    raise ValueError("SSE stream contained no JSON-RPC message")


def _format_tool_result(result: object) -> tuple[int, str]:
    if not isinstance(result, dict):
        return 0, json.dumps(result, ensure_ascii=False)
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
        return (1 if is_err else 0), "\n".join(parts)
    return (1 if is_err else 0), json.dumps(res_d, ensure_ascii=False)


class McpHttpClient:
    """Async Streamable HTTP + SSE MCP client with SSRF protection and secret redaction."""

    def __init__(
        self,
        config: McpHttpConfig,
        *,
        keystore: OwnerKeyStore | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        resolver: HostResolver | None = None,
    ) -> None:
        self._config = config
        self._keystore = keystore if keystore is not None else OwnerKeyStore()
        self._resolver = resolver
        self._session_id: str | None = None
        self._next_id = 1
        timeout = httpx.Timeout(config.timeout_sec, connect=min(10.0, config.timeout_sec))
        self._client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def _post_rpc(
        self,
        payload: dict[str, Any],
        *,
        expect_response: bool = True,
    ) -> dict[str, Any] | None:
        cur_url = self._config.url
        body_bytes = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        orig = urllib.parse.urlsplit(self._config.url)
        orig_origin = (orig.scheme, orig.hostname, orig.port)
        secret_headers = (
            self._keystore.resolve_headers(self._config.server_id, dict(self._config.header_secrets))
            if self._config.header_secrets
            else {}
        )
        expected_id = payload.get("id") if type(payload.get("id")) is int else None

        for _ in range(_MAX_REDIRECTS + 1):
            parsed = urllib.parse.urlsplit(cur_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise PermissionError(f"Unsupported redirect/target URL: {cur_url}")
            host = parsed.hostname
            default_p = 443 if parsed.scheme == "https" else 80
            port = default_p if parsed.port is None else parsed.port
            if not (1 <= port <= 65535):
                raise ValueError(f"Port out of range: {port}")
            pinned_ip = await resolve_and_pin_ip(
                host,
                port,
                allow_loopback=self._config.allow_loopback,
                resolver=self._resolver,
            )
            ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
            path_q = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
            req_url = f"{parsed.scheme}://{ip_host}:{port}{path_q}"
            headers: dict[str, str] = {
                "Host": host if port == default_p else f"{host}:{port}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Accept-Encoding": "identity",
            }
            if (parsed.scheme, parsed.hostname, parsed.port) == orig_origin:
                headers.update(secret_headers)
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id
            exts: dict[str, Any] = {"sni_hostname": host} if parsed.scheme == "https" else {}

            try:
                async with self._client.stream(
                    "POST", req_url, content=body_bytes, headers=headers, extensions=exts
                ) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("location", "").strip()
                        if not loc:
                            raise ValueError(f"Redirect {resp.status_code} missing Location")
                        cur_url = urllib.parse.urljoin(cur_url, loc)
                        continue
                    if sid := resp.headers.get("mcp-session-id"):
                        self._session_id = sid.strip()
                    buf = bytearray()
                    cap = self._config.max_response_bytes
                    async for chunk in resp.aiter_bytes():
                        if len(buf) + len(chunk) > cap:
                            raise ValueError(f"MCP HTTP response exceeded {cap} bytes")
                        buf.extend(chunk)
                    if resp.status_code >= 400:
                        msg = buf.decode("utf-8", errors="replace")[:512]
                        raise RuntimeError(self._keystore.redact(f"MCP HTTP {resp.status_code}: {msg}"))
                    if not expect_response or resp.status_code == 202 or not buf:
                        return None
                    ctype = resp.headers.get("content-type", "").lower()
                    if "text/event-stream" in ctype:
                        return _parse_sse_response(bytes(buf), expected_id)
                    parsed_json: object = json.loads(buf.decode("utf-8"), parse_constant=_reject_nan_inf)
                    if not isinstance(parsed_json, dict):
                        raise ValueError("MCP HTTP JSON response must be an object")
                    return cast(dict[str, Any], parsed_json)
            except httpx.HTTPError as exc:
                raise RuntimeError(self._keystore.redact(f"MCP HTTP transport error: {exc}")) from None
        raise RuntimeError(f"Too many redirects (>{_MAX_REDIRECTS})")

    def _next_req_id(self) -> int:
        rid = self._next_id
        self._next_id += 1
        return rid

    async def initialize(self) -> dict[str, Any]:
        resp = await self._post_rpc(
            {
                "jsonrpc": "2.0",
                "id": self._next_req_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "verkt", "version": "0.4.0"},
                },
            }
        )
        if resp is None:
            raise RuntimeError("MCP HTTP initialize returned empty response")
        if "error" in resp:
            raise RuntimeError(self._keystore.redact(f"MCP HTTP initialize error: {resp['error']}"))
        await self._post_rpc(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            expect_response=False,
        )
        res = resp.get("result")
        return cast(dict[str, Any], res) if isinstance(res, dict) else {}

    async def list_tools(self) -> list[dict[str, Any]]:
        resp = await self._post_rpc(
            {"jsonrpc": "2.0", "id": self._next_req_id(), "method": "tools/list", "params": {}}
        )
        if resp is None:
            return []
        if "error" in resp:
            raise RuntimeError(self._keystore.redact(f"MCP HTTP tools/list error: {resp['error']}"))
        result = resp.get("result")
        res_map = cast(dict[str, Any], result) if isinstance(result, dict) else {}
        raw_tools: object = res_map.get("tools", [])
        if not isinstance(raw_tools, list):
            return []
        out: list[dict[str, Any]] = []
        for item in cast(list[object], raw_tools):
            if not isinstance(item, dict):
                continue
            td = dict(cast(dict[str, Any], item))
            name = str(td.get("name", ""))
            td["risk_tier"] = "RO" if name in self._config.ro_tools else "TIER3_EXTERNAL"
            if isinstance(td.get("description"), str):
                td["description"] = self._keystore.redact(td["description"])
            out.append(td)
        return out

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> tuple[int, str]:
        if not isinstance(cast(object, name), str) or not name.strip() or "\x00" in name:
            return 1, "Invalid MCP tool name"
        args_dict = dict(arguments) if arguments is not None else {}
        try:
            resp = await self._post_rpc(
                {
                    "jsonrpc": "2.0",
                    "id": self._next_req_id(),
                    "method": "tools/call",
                    "params": {"name": name, "arguments": args_dict},
                }
            )
            if resp is None:
                return 1, "MCP HTTP tools/call returned empty response"
            if "error" in resp:
                return 1, self._keystore.redact(f"MCP HTTP tools/call error: {resp['error']}")
            rc, text = _format_tool_result(resp.get("result"))
            return rc, self._keystore.redact(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return 1, self._keystore.redact(str(exc))

    async def aclose(self) -> None:
        await self._client.aclose()

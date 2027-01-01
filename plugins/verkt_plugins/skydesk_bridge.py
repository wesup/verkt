"""Optional local Skydesk daemon connector with strict host allowlist and secret redaction."""

from __future__ import annotations

import base64
import ipaddress
import json
import math
import os
import re
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import httpx

from verkt.security.sanitizer import clean_cut_redact

_ALLOWED_BUTTONS = frozenset({"left", "right", "middle"})
_KEY_RE = re.compile(r"^[A-Za-z0-9_+-]{1,32}$")
_MAX_SCREENSHOT_CAP = 4_194_304
_MAX_UI_TREE_CAP = 262_144
_MAX_TYPE_LEN = 4_096
_DEFAULT_MAX_RESP_BYTES = 2_097_152

_RFC1918_NETS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)


class SkydeskError(RuntimeError):
    """Fail-closed error raised on disallowed host, unreachable daemon, or protocol violation."""


def _is_rfc1918(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return isinstance(ip, ipaddress.IPv4Address) and any(ip in net for net in _RFC1918_NETS)


def _is_wsl2() -> bool:
    try:
        ver = Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return False
    return "microsoft" in ver or "wsl" in ver


def discover_wsl_host_ips() -> tuple[str, ...]:
    """Return validated RFC1918 Windows host IPs from VERKT_WIN_HOST_IP and WSL2 resolv.conf."""
    ips: list[str] = []
    env_ip = os.environ.get("VERKT_WIN_HOST_IP", "").strip()
    if env_ip and _is_rfc1918(env_ip):
        ips.append(env_ip)
    if _is_wsl2():
        try:
            for line in Path("/etc/resolv.conf").read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0] == "nameserver" and _is_rfc1918(parts[1]) and parts[1] not in ips:
                    ips.append(parts[1])
        except OSError:
            pass
    return tuple(ips)


def validate_local_win_url(
    url: str,
    *,
    allowed_ports: Sequence[int] | None = None,
    extra_win_host_ips: Sequence[str] = (),
) -> str:
    """Validate that URL targets only loopback or a verified RFC1918 WSL2 Windows host IP."""
    if not isinstance(cast(object, url), str) or not url.strip() or any(c.isspace() for c in url) or "\x00" in url:
        raise SkydeskError("Invalid URL")
    cleaned = url.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise SkydeskError(f"Unsupported URL scheme or missing host: {cleaned}")
    if parsed.username or parsed.password:
        raise SkydeskError("Credentials in URL are not allowed")
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise SkydeskError(f"Port out of range: {port}")
    if allowed_ports is not None and port not in allowed_ports:
        raise SkydeskError(f"Port {port} is not in allowlist")

    host = parsed.hostname.lower()
    if host in ("127.0.0.1", "::1", "localhost"):
        return cleaned

    allowed_wsl = set(discover_wsl_host_ips())
    for raw_ip in extra_win_host_ips:
        if isinstance(cast(object, raw_ip), str) and _is_rfc1918(raw_ip.strip()):
            allowed_wsl.add(raw_ip.strip())
    if host in allowed_wsl and _is_rfc1918(host):
        return cleaned
    raise SkydeskError(f"Disallowed host (only loopback or validated WSL2 host IP permitted): {host!r}")


def _redact_obj(obj: Any, redact_fn: Any) -> Any:
    if isinstance(obj, str):
        return redact_fn(obj)
    if isinstance(obj, list):
        return [_redact_obj(x, redact_fn) for x in cast(list[Any], obj)]
    if isinstance(obj, dict):
        return {str(k): _redact_obj(v, redact_fn) for k, v in cast(dict[Any, Any], obj).items()}
    return obj


class SkydeskClient:
    """Async HTTP client for local Skydesk Windows GUI automation daemon."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout_sec: float = 10.0,
        extra_secrets: Sequence[str] = (),
        allowed_win_host_ips: Sequence[str] = (),
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = validate_local_win_url(base_url, extra_win_host_ips=allowed_win_host_ips)
        raw_t = cast(object, timeout_sec)
        if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
            raise SkydeskError("timeout_sec must be a finite positive number")
        t_val = float(raw_t)
        if not math.isfinite(t_val) or not (0.5 <= t_val <= 120.0):
            raise SkydeskError("timeout_sec must be within 0.5..120.0")
        if token is not None:
            raw_tok = cast(object, token)
            if not isinstance(raw_tok, str) or any(ch in raw_tok for ch in ("\x00", "\r", "\n")):
                raise SkydeskError("Invalid bearer token")
        self._token = token.strip() if token else None
        secrets: list[str] = [s for s in extra_secrets if isinstance(cast(object, s), str) and s]
        if self._token:
            secrets.append(self._token)
        self._secrets: tuple[str, ...] = tuple(secrets)
        self._timeout = httpx.Timeout(t_val, connect=min(5.0, t_val))
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    def __repr__(self) -> str:
        return f"SkydeskClient(base_url={self._base_url!r}, auth={'set' if self._token else 'none'})"

    __str__ = __repr__

    def _redact(self, text: str) -> str:
        out = text.replace(self._token, "[REDACTED]") if self._token else text
        return clean_cut_redact(out, extra_secrets=self._secrets)[0]

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self._timeout, follow_redirects=False, trust_env=False, transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> SkydeskClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def _request_json(
        self, method: str, path: str, *, json_body: dict[str, Any] | None = None,
        max_bytes: int = _DEFAULT_MAX_RESP_BYTES,
    ) -> dict[str, Any]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        url = f"{self._base_url}{path}"
        cli = self._get_client()
        try:
            async with cli.stream(method, url, headers=headers, json=json_body) as resp:
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    if len(buf) + len(chunk) > max_bytes:
                        raise SkydeskError(f"skydesk response exceeded max_bytes={max_bytes}")
                    buf.extend(chunk)
                raw_text = buf.decode("utf-8", "replace")
                if not (200 <= resp.status_code < 300):
                    raise SkydeskError(self._redact(f"skydesk HTTP {resp.status_code}: {raw_text[:512]}"))
        except SkydeskError:
            raise
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            raise SkydeskError(self._redact(f"skydesk unreachable: {exc}")) from None

        try:
            data: object = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise SkydeskError(self._redact(f"skydesk invalid JSON: {exc}")) from None
        if not isinstance(data, dict):
            raise SkydeskError("skydesk response must be a JSON object")
        return cast(dict[str, Any], _redact_obj(data, self._redact))

    async def screenshot(self, *, max_bytes: int = 524_288) -> dict[str, Any]:
        """Capture a size-capped screenshot via RO Skydesk endpoint."""
        if type(max_bytes) is not int or not (1024 <= max_bytes <= _MAX_SCREENSHOT_CAP):
            raise SkydeskError(f"max_bytes must be int in 1024..{_MAX_SCREENSHOT_CAP}")
        resp_cap = int(max_bytes * 4 / 3) + 65_536
        data = await self._request_json("GET", "/v1/screenshot", max_bytes=resp_cap)
        for key in ("data_b64", "image_b64"):
            val = data.get(key)
            if isinstance(val, str):
                try:
                    raw = base64.b64decode(val, validate=True)
                except ValueError as exc:
                    raise SkydeskError(f"Invalid base64 screenshot payload: {exc}") from None
                if len(raw) > max_bytes:
                    raise SkydeskError(f"Screenshot payload {len(raw)}B exceeds max_bytes={max_bytes}")
                data["byte_size"] = len(raw)
        return data

    async def ui_tree(self, *, max_chars: int = 32_768) -> dict[str, Any]:
        """Fetch redacted and size-capped Windows UI automation tree."""
        if type(max_chars) is not int or not (256 <= max_chars <= _MAX_UI_TREE_CAP):
            raise SkydeskError(f"max_chars must be int in 256..{_MAX_UI_TREE_CAP}")
        data = await self._request_json("GET", "/v1/ui_tree", max_bytes=max_chars * 4 + 4096)
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(encoded) > max_chars:
            return {"truncated": True, "max_chars": max_chars, "ui_tree_preview": encoded[:max_chars]}
        return data

    async def click(self, x: int, y: int, *, button: str = "left") -> dict[str, Any]:
        """Click at screen coordinates (Tier-3 action)."""
        if type(x) is not int or type(y) is not int or not (0 <= x <= 32_768 and 0 <= y <= 32_768):
            raise SkydeskError("x and y must be ints in 0..32768")
        if button not in _ALLOWED_BUTTONS:
            raise SkydeskError(f"Invalid mouse button: {button!r}")
        return await self._request_json("POST", "/v1/click", json_body={"x": x, "y": y, "button": button})

    async def type_text(self, text: str) -> dict[str, Any]:
        """Type text into focused Windows control (Tier-3 action)."""
        if not isinstance(cast(object, text), str) or not text or "\x00" in text or len(text) > _MAX_TYPE_LEN:
            raise SkydeskError(f"text must be a non-empty str without NUL (<= {_MAX_TYPE_LEN} chars)")
        return await self._request_json("POST", "/v1/type", json_body={"text": text})

    async def hotkey(self, keys: Sequence[str]) -> dict[str, Any]:
        """Send a key chord (Tier-3 action)."""
        if isinstance(keys, (str, bytes)) or not keys or len(keys) > 6:
            raise SkydeskError("keys must be a sequence of 1..6 key names")
        norm_keys: list[str] = []
        for k in keys:
            if not isinstance(cast(object, k), str) or not _KEY_RE.fullmatch(k):
                raise SkydeskError(f"Invalid hotkey token: {k!r}")
            norm_keys.append(k)
        return await self._request_json("POST", "/v1/hotkey", json_body={"keys": norm_keys})

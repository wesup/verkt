"""Windows + WSL2 bridge plugin for Verkt (RO inspection, Tier-3 PS/app/toast/CDP/skydesk)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import re
import signal
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, cast

import httpx

from verkt.aci.primitives import PluginInvoker
from verkt.security.sanitizer import clean_cut_redact
from verkt_plugins.skydesk_bridge import SkydeskClient, SkydeskError, validate_local_win_url
from verkt_plugins.win_paths import is_denied_win_path, scan_text_for_denied_win_paths

WinExecFn = Callable[[list[str], dict[str, str] | None, float, int], Awaitable[tuple[int, str]]]

_PLUGIN_ID = "win"
_MAX_OUTPUT_BYTES = 65_536
_MAX_CLIPBOARD_BYTES = 16_384
_MAX_SCRIPT_LEN = 8_192
_MAX_TOAST_TITLE = 200
_MAX_TOAST_BODY = 1_000
_SENSITIVE_ENV_SFX = ("_TOKEN", "_KEY", "_SECRET", "_PASSWORD")
_PS_FLAG_RE = re.compile(r"(?i)(?:^|[\s;|&])-([a-z]{1,20})(?:$|[\s:=])")
_CDP_TARGET_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

_PS_BASE_ARGV: tuple[str, ...] = ("powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass")
_PS_DISKS_CMD = "Get-PSDrive -PSProvider FileSystem | Select-Object Name,Root,Used,Free | ConvertTo-Json -Compress"
_PS_WINDOWS_CMD = (
    "Get-Process | Where-Object { $_.MainWindowTitle } "
    "| Select-Object Id,ProcessName,MainWindowTitle | ConvertTo-Json -Compress"
)
_PS_SYSINFO_CMD = (
    "Get-CimInstance Win32_OperatingSystem "
    "| Select-Object CSName,Caption,Version,OSArchitecture,TotalVisibleMemorySize,FreePhysicalMemory "
    "| ConvertTo-Json -Compress"
)
_PS_CLIPBOARD_CMD = "Get-Clipboard -Raw"
_PS_TOAST_CMD = (
    "$t=[System.Security.SecurityElement]::Escape($env:VERKT_TOAST_TITLE);"
    "$b=[System.Security.SecurityElement]::Escape($env:VERKT_TOAST_BODY);"
    "[Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,ContentType=WindowsRuntime]|Out-Null;"
    "$xml=New-Object Windows.Data.Xml.Dom.XmlDocument;"
    "$xml.LoadXml(\"<toast><visual><binding template='ToastGeneric'><text>$t</text><text>$b</text>"
    "</binding></visual></toast>\");"
    "$toast=[Windows.UI.Notifications.ToastNotification]::new($xml);"
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Verkt').Show($toast)"
)


def _sanitized_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not (ku := k.upper()).startswith("VERKT_") and not any(ku.endswith(s) for s in _SENSITIVE_ENV_SFX)
    }
    if extra_env:
        env.update(extra_env)
    return env


def _redact(text: str, extra_secrets: tuple[str, ...]) -> str:
    out = text
    for sec in extra_secrets:
        if sec:
            out = out.replace(sec, "[REDACTED]")
    return clean_cut_redact(out, extra_secrets=extra_secrets)[0]


def _has_encoded_command_flag(script: str) -> bool:
    for m in _PS_FLAG_RE.finditer(script):
        flag = m.group(1).lower()
        if flag in ("e", "ec", "en") or (len(flag) >= 2 and "encodedcommand".startswith(flag)):
            return True
    return False


async def _killpg_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
    with contextlib.suppress(TimeoutError, asyncio.CancelledError, OSError):
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=2.0)


async def _default_win_exec(
    argv: list[str], extra_env: dict[str, str] | None, timeout_sec: float, max_bytes: int,
) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            env=_sanitized_env(extra_env),
            start_new_session=True,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        return 127, f"command not found: {argv[0]}"
    except OSError as exc:
        return 1, f"exec error: {exc}"
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except TimeoutError:
        await _killpg_and_reap(proc)
        return 124, f"command timed out after {timeout_sec:.1f}s"
    except asyncio.CancelledError:
        await _killpg_and_reap(proc)
        raise
    buf = out_b if not err_b else (out_b + b"\n[stderr]\n" + err_b if out_b else err_b)
    return (proc.returncode if proc.returncode is not None else 1), buf[:max_bytes].decode("utf-8", "replace")


def _cat(tool_name: str, desc: str, risk_tier: str, args: dict[str, str]) -> dict[str, Any]:
    return {"plugin_id": _PLUGIN_ID, "tool_name": tool_name, "description": desc, "risk_tier": risk_tier, "args": args}


def _parse_timeout(raw: object, default: float = 30.0) -> float | None:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    try:
        val = float(raw)
    except OverflowError:
        return None
    return val if math.isfinite(val) and 1.0 <= val <= 120.0 else None


async def _cdp_http_request(
    method: str,
    host: str,
    port: int,
    path: str,
    *,
    allowed_ports: tuple[int, ...],
    secrets: tuple[str, ...],
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[int, str]:
    if not isinstance(cast(object, host), str) or not host.strip() or type(port) is not int:
        return 1, "Invalid CDP host or port"
    try:
        base = validate_local_win_url(f"http://{host.strip()}:{port}", allowed_ports=allowed_ports)
    except SkydeskError as exc:
        return 1, str(exc)
    timeout = httpx.Timeout(10.0, connect=5.0)
    try:
        async with (
            httpx.AsyncClient(
                timeout=timeout, follow_redirects=False, trust_env=False, transport=transport,
            ) as cli,
            cli.stream(method, f"{base}{path}") as resp,
        ):
            buf = bytearray()
            async for chunk in resp.aiter_bytes():
                if (rem := _MAX_OUTPUT_BYTES - len(buf)) <= 0:
                    break
                buf.extend(chunk[:rem])
            text = _redact(buf.decode("utf-8", "replace"), secrets)
            if not (200 <= resp.status_code < 300):
                return 1, f"CDP HTTP {resp.status_code}: {text[:512]}"
            return 0, text
    except (httpx.HTTPError, TimeoutError, OSError) as exc:
        return 1, _redact(f"CDP request failed: {exc}", secrets)


async def _handle_cdp_action(
    args: dict[str, Any],
    *,
    allowed_ports: tuple[int, ...],
    secrets: tuple[str, ...],
    transport: httpx.AsyncBaseTransport | None,
) -> tuple[int, str]:
    host = args.get("host", "127.0.0.1")
    port = args.get("port", allowed_ports[0] if allowed_ports else 9222)
    action = args.get("action")
    if not isinstance(host, str) or type(port) is not int:
        return 1, "Invalid host or port"
    if action == "new":
        raw_url = args.get("url", "about:blank")
        if (
            not isinstance(raw_url, str) or not raw_url.strip()
            or any(c.isspace() for c in raw_url) or "\x00" in raw_url
        ):
            return 1, "Invalid URL for CDP new tab"
        if raw_url != "about:blank" and not raw_url.lower().startswith(("http://", "https://")):
            return 1, "CDP new tab URL must be http(s) or about:blank"
        q = urllib.parse.quote(raw_url, safe="")
        return await _cdp_http_request(
            "PUT", host, port, f"/json/new?{q}",
            allowed_ports=allowed_ports, secrets=secrets, transport=transport,
        )
    if action in ("activate", "close"):
        tid = args.get("target_id")
        if not isinstance(tid, str) or not _CDP_TARGET_RE.fullmatch(tid):
            return 1, "Invalid target_id"
        return await _cdp_http_request(
            "GET", host, port, f"/json/{action}/{tid}",
            allowed_ports=allowed_ports, secrets=secrets, transport=transport,
        )
    return 1, f"Unsupported CDP action: {action!r}"


def _build_catalog(
    *, readonly: bool, allow_cdp: bool, has_skydesk: bool,
) -> list[dict[str, Any]]:
    cat: list[dict[str, Any]] = [
        _cat("win.processes", "List top running Windows processes (RO).", "RO", {"limit": "int"}),
        _cat("win.disks", "List Windows logical drives and space (RO).", "RO", {}),
        _cat("win.windows", "List visible Windows top-level window titles (RO).", "RO", {}),
        _cat("win.sysinfo", "Read Windows OS, hostname, and RAM summary (RO).", "RO", {}),
        _cat("win.clipboard_read", "Read redacted Windows clipboard text <=16KiB (RO).", "RO", {}),
    ]
    if has_skydesk:
        cat.extend([
            _cat("win.skydesk_screenshot", "Capture size-capped Windows screenshot (RO).", "RO", {"max_bytes": "int"}),
            _cat("win.skydesk_ui_tree", "Read redacted Windows UI tree (RO).", "RO", {"max_chars": "int"}),
        ])
    if allow_cdp:
        cat.append(_cat("win.chrome_cdp_list", "List local Chrome CDP targets (RO).", "RO", {"port": "int"}))
    if not readonly:
        cat.extend([
            _cat("win.powershell", "Run PowerShell script (shell=False, Tier-3).", "TIER3_EXTERNAL", {"script": "str"}),
            _cat("win.launch_app", "Launch allowlisted Windows app (Tier-3).", "TIER3_EXTERNAL", {"app_id": "str"}),
            _cat("win.toast", "Show Windows Toast via env.", "TIER3_EXTERNAL", {"title": "str", "body": "str"}),
        ])
        if allow_cdp:
            cat.append(_cat("win.chrome_cdp", "Dispatch Chrome CDP action.", "TIER3_EXTERNAL", {"action": "str"}))
        if has_skydesk:
            cat.extend([
                _cat("win.skydesk_click", "Click Windows coordinates.", "TIER3_EXTERNAL", {"x": "int", "y": "int"}),
                _cat("win.skydesk_type", "Type into Windows control.", "TIER3_EXTERNAL", {"text": "str"}),
                _cat("win.skydesk_hotkey", "Send Skydesk key chord.", "TIER3_EXTERNAL", {"keys": "list[str]"}),
            ])
    return cat


async def _handle_skydesk(client: SkydeskClient, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
    try:
        if tool_name == "win.skydesk_screenshot":
            mb = args.get("max_bytes", 524_288)
            res = await client.screenshot(max_bytes=mb)
        elif tool_name == "win.skydesk_ui_tree":
            mc = args.get("max_chars", 32_768)
            res = await client.ui_tree(max_chars=mc)
        elif tool_name == "win.skydesk_click":
            res = await client.click(args.get("x"), args.get("y"), button=str(args.get("button", "left")))  # type: ignore[arg-type]
        elif tool_name == "win.skydesk_type":
            res = await client.type_text(args.get("text"))  # type: ignore[arg-type]
        elif tool_name == "win.skydesk_hotkey":
            res = await client.hotkey(args.get("keys"))  # type: ignore[arg-type]
        else:
            return 1, f"Unsupported skydesk tool: {tool_name}"
    except SkydeskError as exc:
        return 1, str(exc)
    return 0, json.dumps(res, ensure_ascii=False, separators=(",", ":"))


class WinBridgeInvoker:
    """Callable PluginInvoker wrapper for win_bridge with async aclose() for SkydeskClient."""

    def __init__(self, fn: PluginInvoker, skydesk_client: SkydeskClient | None = None) -> None:
        self._fn = fn
        self._skydesk_client = skydesk_client

    async def __call__(self, plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        return await self._fn(plugin_id, tool_name, args)

    async def aclose(self) -> None:
        if self._skydesk_client is not None:
            await self._skydesk_client.aclose()


def build_win_bridge_plugin(
    *,
    enabled: bool = True,
    readonly: bool = False,
    allowed_apps: Mapping[str, str] | None = None,
    deny_paths: Sequence[str] = (),
    allow_cdp: bool = False,
    cdp_ports: Sequence[int] = (9222,),
    skydesk_url: str | None = None,
    skydesk_token: str | None = None,
    extra_secrets: Sequence[str] = (),
    exec_fn: WinExecFn | None = None,
    skydesk_transport: httpx.AsyncBaseTransport | None = None,
    cdp_transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[list[dict[str, Any]], WinBridgeInvoker]:
    """Build Windows/WSL2 bridge plugin catalog and async WinBridgeInvoker."""
    if not enabled:
        async def _disabled(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
            return 1, f"Windows bridge plugin disabled: {plugin_id}:{tool_name}"

        return [], WinBridgeInvoker(_disabled)

    deny_t = tuple(deny_paths)
    apps_map: dict[str, str] = {
        str(k): str(v) for k, v in (allowed_apps or {}).items()
        if isinstance(cast(object, k), str) and k.strip() and isinstance(cast(object, v), str) and v.strip()
    }
    valid_ports = tuple(p for p in cdp_ports if type(p) is int and 1 <= p <= 65535)
    secrets_list = [s for s in extra_secrets if isinstance(cast(object, s), str) and s]
    if skydesk_token:
        secrets_list.append(skydesk_token)
    secrets_t = tuple(secrets_list)
    runner = exec_fn or _default_win_exec
    skydesk_cli = (
        SkydeskClient(skydesk_url, token=skydesk_token, extra_secrets=secrets_t, transport=skydesk_transport)
        if skydesk_url
        else None
    )
    catalog = _build_catalog(readonly=readonly, allow_cdp=allow_cdp, has_skydesk=skydesk_cli is not None)
    allowed_tools = frozenset(item["tool_name"] for item in catalog)

    async def _invoke(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        if plugin_id != _PLUGIN_ID or tool_name not in allowed_tools:
            return 1, f"Windows tool unavailable: {plugin_id}:{tool_name}"
        if tool_name == "win.processes":
            limit = args.get("limit", 30)
            if type(limit) is not int or not (1 <= limit <= 100):
                return 1, "limit must be an int in 1..100"
            cmd = (
                f"Get-Process | Sort-Object CPU -Descending | Select-Object -First {limit} "
                "Id,ProcessName,CPU,WorkingSet64 | ConvertTo-Json -Compress"
            )
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", cmd], None, 15.0, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.disks":
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", _PS_DISKS_CMD], None, 15.0, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.windows":
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", _PS_WINDOWS_CMD], None, 15.0, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.sysinfo":
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", _PS_SYSINFO_CMD], None, 15.0, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.clipboard_read":
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", _PS_CLIPBOARD_CMD], None, 10.0, _MAX_CLIPBOARD_BYTES)
            raw_b = out.replace("\x00", "").encode("utf-8", "replace")[:_MAX_CLIPBOARD_BYTES]
            return rc, f"[UNTRUSTED_DATA:win.clipboard_read]\n{_redact(raw_b.decode('utf-8', 'replace'), secrets_t)}"
        if tool_name == "win.chrome_cdp_list":
            host = args.get("host", "127.0.0.1")
            port = args.get("port", valid_ports[0] if valid_ports else 9222)
            if not isinstance(host, str) or type(port) is not int:
                return 1, "Invalid host or port"
            return await _cdp_http_request(
                "GET", host, port, "/json/list", allowed_ports=valid_ports, secrets=secrets_t, transport=cdp_transport,
            )
        if tool_name in ("win.skydesk_screenshot", "win.skydesk_ui_tree"):
            assert skydesk_cli is not None
            return await _handle_skydesk(skydesk_cli, tool_name, args)
        if readonly:
            return 1, f"Readonly mode blocks {tool_name}"
        if tool_name == "win.powershell":
            script = args.get("script")
            if not isinstance(script, str) or not script.strip() or "\x00" in script or len(script) > _MAX_SCRIPT_LEN:
                return 1, f"script must be a non-empty str without NUL (<= {_MAX_SCRIPT_LEN} chars)"
            if _has_encoded_command_flag(script):
                return 1, "Blocked PowerShell -EncodedCommand smuggling flag"
            if denied_hits := scan_text_for_denied_win_paths(script, deny_t):
                return 1, f"Denied Windows path(s) in script: {', '.join(denied_hits[:5])}"
            t_val = _parse_timeout(args.get("timeout_sec"), 30.0)
            if t_val is None:
                return 1, "timeout_sec must be a finite number in 1..120"
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", script], None, t_val, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.launch_app":
            app_id = args.get("app_id")
            if not isinstance(app_id, str) or app_id not in apps_map:
                return 1, f"Application not in allowlist: {app_id!r}"
            exe_path = apps_map[app_id]
            if is_denied_win_path(exe_path, deny_t):
                return 1, f"Allowlisted executable path is denied: {exe_path!r}"
            raw_args: object = args.get("args", [])
            if not isinstance(raw_args, list):
                return 1, "args must be a list of strings"
            extra_argv: list[str] = []
            for item in cast(list[object], raw_args):
                if not isinstance(item, str) or not item or "\x00" in item:
                    return 1, "args items must be non-empty strings without NUL"
                if scan_text_for_denied_win_paths(item, deny_t):
                    return 1, f"Denied Windows path in app argument: {item!r}"
                extra_argv.append(item)
            rc, out = await runner([exe_path, *extra_argv], None, 15.0, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.toast":
            title, body = args.get("title"), args.get("body")
            if not isinstance(title, str) or not title.strip() or "\x00" in title or len(title) > _MAX_TOAST_TITLE:
                return 1, f"title must be a non-empty str without NUL (<= {_MAX_TOAST_TITLE} chars)"
            if not isinstance(body, str) or not body.strip() or "\x00" in body or len(body) > _MAX_TOAST_BODY:
                return 1, f"body must be a non-empty str without NUL (<= {_MAX_TOAST_BODY} chars)"
            env = {"VERKT_TOAST_TITLE": title, "VERKT_TOAST_BODY": body}
            rc, out = await runner([*_PS_BASE_ARGV, "-Command", _PS_TOAST_CMD], env, 15.0, _MAX_OUTPUT_BYTES)
            return rc, _redact(out, secrets_t)
        if tool_name == "win.chrome_cdp":
            return await _handle_cdp_action(args, allowed_ports=valid_ports, secrets=secrets_t, transport=cdp_transport)
        if tool_name in ("win.skydesk_click", "win.skydesk_type", "win.skydesk_hotkey"):
            assert skydesk_cli is not None
            return await _handle_skydesk(skydesk_cli, tool_name, args)
        return 1, f"Unsupported Windows tool: {tool_name}"

    return catalog, WinBridgeInvoker(_invoke, skydesk_cli)

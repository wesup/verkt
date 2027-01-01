"""Sovereign Host Ops plugin for Verkt (RO inspection, SSRF-safe web_fetch, Tier-3 host ops)."""

from __future__ import annotations

import asyncio
import contextlib
import fnmatch
import ipaddress
import json
import math
import os
import re
import shutil
import signal
import socket
import stat
import tempfile
import urllib.parse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import httpx

from verkt.aci.primitives import PluginInvoker
from verkt.security.pep import is_secret_path
from verkt.security.sanitizer import clean_cut_redact
from verkt_plugins.q_llm import QuarantinedLlmRunner, format_for_p_llm, quarantine_untrusted_text
from verkt_plugins.web_extract import html_to_markdown

_PLUGIN_ID = "host"
_MAX_READ_BYTES, _MAX_OUTPUT_BYTES, _MAX_WEB_BYTES, _MAX_REDIRECTS = 262_144, 65_536, 65_536, 3
_UNIT_RE = re.compile(r"^[A-Za-z0-9@._:-]{1,128}$")
_HARD_DENIED = tuple(
    Path(p) for p in ("/proc", "/sys", "/dev", "/etc/shadow", "/etc/gshadow", "/etc/sudoers", "/etc/sudoers.d")
)
_SECRET_DIRS = frozenset({".ssh", ".aws", ".gnupg", ".kube", ".docker"})
_DEFAULT_PROTECTED_UNITS = ("ssh*", "sshd*", "systemd-*", "verkt*", "dbus*")
_SENSITIVE_ENV_SFX = ("_TOKEN", "_KEY", "_SECRET", "_PASSWORD")
_SYSINFO_CMDS: tuple[tuple[str, list[str]], ...] = (
    ("uname", ["uname", "-a"]),
    ("uptime", ["uptime"]),
    ("df", ["df", "-h"]),
    ("free", ["free", "-h"]),
    ("ss", ["ss", "-tln"]),
    ("ps", ["ps", "-eo", "pid,ppid,user,%cpu,%mem,comm", "--sort=-%cpu"]),
    ("systemctl_failed", ["systemctl", "--failed", "--no-pager", "--plain"]),
)


def _lex(raw: str) -> Path:
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(raw))))


def _real(raw: str) -> Path:
    return Path(os.path.realpath(os.path.expanduser(raw)))


def is_denied_host_path(path: str, deny_paths: Sequence[str] = ()) -> bool:
    """Fail-closed check against hard-blocked paths, secret dirs/files, and caller deny_paths."""
    if not isinstance(cast(object, path), str) or not path.strip() or "\x00" in path:
        return True
    try:
        cands = (_lex(path), _real(path))
    except (OSError, ValueError):
        return True
    extras: list[Path] = []
    for raw in deny_paths:
        if isinstance(cast(object, raw), str) and raw.strip() and "\x00" not in raw:
            extras.extend((_lex(raw), _real(raw)))
    for c in cands:
        if any(c == blk or c.is_relative_to(blk) for blk in _HARD_DENIED):
            return True
        if any(part.lower() in _SECRET_DIRS for part in c.parts):
            return True
        if is_secret_path(str(c), "/") or any(c == r or c.is_relative_to(r) for r in extras):
            return True
    return False


def _sanitized_env() -> dict[str, str]:
    return {
        k: v for k, v in os.environ.items()
        if not (ku := k.upper()).startswith("VERKT_") and not any(ku.endswith(s) for s in _SENSITIVE_ENV_SFX)
    }


def _redact(text: str) -> str:
    return clean_cut_redact(text)[0]


def _has_systemd() -> bool:
    """Return True iff systemd is active (/run/systemd/system) and systemctl is on PATH."""
    return Path("/run/systemd/system").is_dir() and shutil.which("systemctl") is not None


def _validate_unit(raw: object) -> str:
    if not isinstance(raw, str) or not raw or raw.startswith("-") or not _UNIT_RE.fullmatch(raw):
        raise ValueError(f"Invalid systemd unit name: {raw!r}")
    return raw


def _is_protected_unit(unit: str, extra_patterns: Sequence[str]) -> bool:
    low, norm = unit.lower(), unit.lower().removesuffix(".service")
    for pat in (*_DEFAULT_PROTECTED_UNITS, *extra_patterns):
        if (
            isinstance(cast(object, pat), str)
            and (pl := pat.strip().lower())
            and (fnmatch.fnmatchcase(norm, pl.removesuffix(".service")) or fnmatch.fnmatchcase(low, pl))
        ):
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


async def _run_subproc(
    argv: list[str], *, cwd: str | None = None, timeout_sec: float = 30.0, max_bytes: int = _MAX_OUTPUT_BYTES,
) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=_sanitized_env(), start_new_session=True,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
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
    return (proc.returncode if proc.returncode is not None else 1), _redact(buf[:max_bytes].decode("utf-8", "replace"))


def _read_file_sync(path: str, start_line: int, end_line: int, deny_paths: Sequence[str]) -> tuple[int, str]:
    if is_denied_host_path(path, deny_paths):
        return 1, f"Denied host path: {path}"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(_real(path)), flags)
    except OSError as exc:
        return 1, f"Cannot open file: {exc}"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return 1, f"Not a regular file: {path}"
        chunks: list[bytes] = []
        rem = _MAX_READ_BYTES
        while rem > 0 and (chunk := os.read(fd, min(65536, rem))):
            chunks.append(chunk)
            rem -= len(chunk)
    finally:
        os.close(fd)
    lines = b"".join(chunks).decode("utf-8", "replace").splitlines()
    s, e = max(1, start_line), min(len(lines), end_line)
    return 0, _redact("\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1)))


def _list_dir_sync(path: str, limit: int, deny_paths: Sequence[str]) -> tuple[int, str]:
    if is_denied_host_path(path, deny_paths):
        return 1, f"Denied host path: {path}"
    rp = _real(path)
    if not rp.is_dir():
        return 1, f"Not a directory: {path}"
    try:
        entries = sorted(os.listdir(rp))
    except OSError as exc:
        return 1, f"Cannot list directory: {exc}"
    suffix = f"\n... ({len(entries) - limit} more)" if len(entries) > limit else ""
    return 0, _redact("\n".join(entries[:limit]) + suffix)


def _write_file_sync(
    path: str, *, content: str | None, old_text: str | None, new_text: str | None, deny_paths: Sequence[str],
) -> tuple[int, str]:
    if is_denied_host_path(path, deny_paths):
        return 1, f"Denied host path: {path}"
    mode = 0o644
    try:
        lst = os.lstat(_lex(path))
        if stat.S_ISLNK(lst.st_mode):
            return 1, f"Refusing to write through symlink: {path}"
        if not stat.S_ISREG(lst.st_mode):
            return 1, f"Target is not a regular file: {path}"
        mode = stat.S_IMODE(lst.st_mode)
    except FileNotFoundError:
        pass
    except OSError as exc:
        return 1, f"Cannot stat target: {exc}"
    rp = _real(path)
    if is_denied_host_path(str(rp), deny_paths):
        return 1, f"Denied host path: {path}"
    if content is not None and old_text is None and new_text is None:
        final_text = content
    elif content is None and isinstance(old_text, str) and old_text and isinstance(new_text, str):
        if not rp.is_file():
            return 1, f"File not found for patch: {path}"
        cur = rp.read_text(encoding="utf-8")
        if (cnt := cur.count(old_text)) != 1:
            return 1, "old_text not found" if cnt == 0 else f"old_text matched {cnt} times (must be unique)"
        final_text = cur.replace(old_text, new_text, 1)
    else:
        return 1, "Provide either content OR (non-empty old_text and new_text)"
    rp.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".verkt-host-", dir=str(rp.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(final_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, rp)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return 0, f"wrote {rp}"


async def _resolve_and_pin_ip(host: str, port: int) -> str:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError(f"DNS resolution returned no addresses for {host!r}")
    pinned: str | None = None
    for info in infos:
        ip = ipaddress.ip_address(str(info[4][0]).split("%", 1)[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_global:
            raise ValueError(f"Blocked non-global IP {ip} for host {host!r}")
        if pinned is None:
            pinned = str(ip)
    assert pinned is not None
    return pinned


async def _web_fetch(
    url: str, *, raw: bool = False, quarantine: bool = False,
    q_llm_runner: QuarantinedLlmRunner | None = None,
    _transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[int, str]:
    if type(raw) is not bool:
        return 1, "raw must be a boolean"
    if type(quarantine) is not bool:
        return 1, "quarantine must be a boolean"
    if not isinstance(cast(object, url), str) or not url.strip() or any(c.isspace() for c in url) or "\x00" in url:
        return 1, "Invalid URL"
    cur_url = url.strip()
    timeout = httpx.Timeout(15.0, connect=5.0)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False, transport=_transport) as cli:
        for _ in range(_MAX_REDIRECTS + 1):
            try:
                parsed = urllib.parse.urlsplit(cur_url)
                if parsed.scheme not in ("http", "https") or not parsed.hostname:
                    return 1, f"Unsupported or invalid URL: {cur_url}"
                host, default_p = parsed.hostname, (443 if parsed.scheme == "https" else 80)
                raw_p = parsed.port
                port = default_p if raw_p is None else raw_p
                if not (1 <= port <= 65535):
                    raise ValueError(f"Port out of range: {port}")
                pinned_ip = await _resolve_and_pin_ip(host, port)
            except (OSError, ValueError) as exc:
                return 1, f"Blocked URL target: {exc}"
            ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
            path_q = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
            headers = {"Host": (host if port == default_p else f"{host}:{port}"), "Accept-Encoding": "identity"}
            exts: dict[str, Any] = {"sni_hostname": host} if parsed.scheme == "https" else {}
            try:
                req_url = f"{parsed.scheme}://{ip_host}:{port}{path_q}"
                async with cli.stream("GET", req_url, headers=headers, extensions=exts) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        if not (loc := resp.headers.get("location", "").strip()):
                            return 1, f"Redirect {resp.status_code} missing Location"
                        cur_url = urllib.parse.urljoin(cur_url, loc)
                        continue
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        if (rem := _MAX_WEB_BYTES - len(buf)) <= 0:
                            break
                        buf.extend(chunk[:rem])
                    body = buf.decode("utf-8", "replace")
                    ctype = resp.headers.get("content-type", "").lower()
                    if not raw and ("text/html" in ctype or "application/xhtml" in ctype):
                        body = html_to_markdown(body, base_url=cur_url)
                    if quarantine or (q_llm_runner is not None and not raw):
                        q_res = await quarantine_untrusted_text(body, runner=q_llm_runner, source_ref=cur_url)
                        return 0, _redact(f"HTTP {resp.status_code}\n{format_for_p_llm(q_res)}")
                    return 0, _redact(f"HTTP {resp.status_code}\n{body}")
            except httpx.HTTPError as exc:
                return 1, f"HTTP error: {exc}"
    return 1, f"Too many redirects (>{_MAX_REDIRECTS})"


def _cat(tool_name: str, desc: str, risk_tier: str, args: dict[str, str]) -> dict[str, Any]:
    return {"plugin_id": _PLUGIN_ID, "tool_name": tool_name, "description": desc, "risk_tier": risk_tier, "args": args}


def _check_exec_protected(argv: list[str], protected_units: Sequence[str]) -> str | None:
    if os.path.basename(argv[0]) not in ("systemctl", "service"):
        return None
    for tok in argv[1:]:
        if not tok.startswith("-") and _is_protected_unit(tok, protected_units):
            return f"Protected service unit blocked: {tok}"
    return None


def build_host_ops_plugin(
    *, readonly: bool = False, allow_network: bool = False,
    deny_paths: Sequence[str] = (), protected_units: Sequence[str] = (),
    has_systemd: Callable[[], bool] | None = None,
    q_llm_runner: QuarantinedLlmRunner | None = None,
) -> tuple[list[dict[str, Any]], PluginInvoker]:
    """Build Sovereign Host Ops tool catalog and async PluginInvoker."""
    deny_t, prot_t = tuple(deny_paths), tuple(protected_units)
    check_systemd = has_systemd if has_systemd is not None else _has_systemd
    catalog: list[dict[str, Any]] = [
        _cat("host.system_info", "Read host OS, uptime, disk, mem, sockets, procs, failed.", "RO", {}),
        _cat("host.service_status", "Inspect systemd unit status & journal.", "RO", {"unit": "str", "lines": "int"}),
        _cat("host.list_dir", "List sorted host directory entries.", "RO", {"path": "str", "limit": "int"}),
        _cat("host.read_file", "Read bounded lines of host file.", "RO", {"path": "str", "start_line": "int"}),
    ]
    if allow_network:
        catalog.append(_cat(
            "host.web_fetch", "SSRF-safe HTTP(S) GET with pinned IP & HTML->MD.", "RO",
            {"url": "str", "raw": "bool", "quarantine": "bool"},
        ))
    if not readonly:
        catalog.extend([
            _cat("host.exec_cmd", "Run host command (shell=False, Tier-3).", "TIER3_EXTERNAL", {"argv": "list[str]"}),
            _cat("host.write_file", "Atomically write/patch host file (Tier-3).", "TIER3_EXTERNAL", {"path": "str"}),
            _cat("host.service_ctl", "Control non-protected systemd unit.", "TIER3_EXTERNAL", {"unit": "str"}),
        ])
    allowed = frozenset(item["tool_name"] for item in catalog)

    async def _invoke(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        if plugin_id != _PLUGIN_ID or tool_name not in allowed:
            return 1, f"Host tool unavailable: {plugin_id}:{tool_name}"
        if tool_name == "host.system_info":
            parts: list[str] = []
            systemd_ok = check_systemd()
            for lbl, cmd in _SYSINFO_CMDS:
                if lbl == "systemctl_failed" and not systemd_ok:
                    parts.append("=== systemctl_failed (rc=0) ===\n[systemd unavailable: WSL2/container]")
                    continue
                rc, out = await _run_subproc(cmd, timeout_sec=10.0, max_bytes=16_384)
                parts.append(f"=== {lbl} (rc={rc}) ===\n{out}")
            return 0, _redact("\n\n".join(parts)[:_MAX_OUTPUT_BYTES])
        if tool_name == "host.service_status":
            try:
                unit = _validate_unit(args.get("unit"))
            except ValueError as exc:
                return 1, str(exc)
            lines = args.get("lines", 30)
            if type(lines) is not int or not (1 <= lines <= 100):
                return 1, "lines must be an int in 1..100"
            if _is_protected_unit(unit, prot_t):
                return 1, f"Protected service unit blocked: {unit}"
            if not check_systemd():
                return 0, json.dumps({
                    "systemd_available": False,
                    "unit": unit,
                    "detail": "systemd unavailable (WSL2/container)",
                })
            rc1, o1 = await _run_subproc(["systemctl", "status", "--no-pager", "--", unit], timeout_sec=15.0)
            rc2, o2 = await _run_subproc(["journalctl", "-u", unit, "-n", str(lines), "--no-pager"], timeout_sec=15.0)
            out = _redact(f"[systemctl rc={rc1}]\n{o1}\n\n[journalctl rc={rc2}]\n{o2}")
            return (0 if rc1 == 0 or rc2 == 0 else rc1), out
        if tool_name == "host.list_dir":
            path, limit = args.get("path"), args.get("limit", 100)
            if not isinstance(path, str) or type(limit) is not int or not (1 <= limit <= 200):
                return 1, "Invalid arguments for host.list_dir"
            return await asyncio.to_thread(_list_dir_sync, path, limit, deny_t)
        if tool_name == "host.read_file":
            path, sl, el = args.get("path"), args.get("start_line", 1), args.get("end_line", 200)
            if not isinstance(path, str) or type(sl) is not int or type(el) is not int or sl < 1 or el < sl:
                return 1, "Invalid arguments for host.read_file"
            return await asyncio.to_thread(_read_file_sync, path, sl, el, deny_t)
        if tool_name == "host.web_fetch":
            if not allow_network:
                return 1, "Network access is disabled"
            raw_flag, q_flag = args.get("raw", False), args.get("quarantine", False)
            if type(raw_flag) is not bool:
                return 1, "raw must be a boolean"
            if type(q_flag) is not bool:
                return 1, "quarantine must be a boolean"
            return await _web_fetch(
                str(args.get("url", "")), raw=raw_flag, quarantine=q_flag, q_llm_runner=q_llm_runner,
            )
        if readonly:
            return 1, f"Readonly mode blocks {tool_name}"
        if tool_name == "host.exec_cmd":
            raw_argv: object = args.get("argv")
            if not isinstance(raw_argv, list):
                return 1, "argv must be a non-empty list of non-empty strings"
            items = cast(list[object], raw_argv)
            if not items or not all(isinstance(x, str) and x and "\x00" not in x for x in items):
                return 1, "argv must be a non-empty list of non-empty strings"
            argv = [cast(str, x) for x in items]
            if err := _check_exec_protected(argv, prot_t):
                return 1, err
            cwd = args.get("cwd")
            if cwd is not None:
                if not isinstance(cwd, str) or is_denied_host_path(cwd, deny_t) or not _real(cwd).is_dir():
                    return 1, f"Invalid or denied cwd: {cwd!r}"
                cwd = str(_real(cwd))
            t = args.get("timeout_sec", 30.0)
            try:
                t_val = float(t) if (not isinstance(t, bool) and isinstance(t, (int, float))) else float("nan")
            except OverflowError:
                t_val = float("nan")
            if not math.isfinite(t_val) or not (1 <= t_val <= 120):
                return 1, "timeout_sec must be a finite number in 1..120"
            return await _run_subproc(argv, cwd=cwd, timeout_sec=t_val, max_bytes=_MAX_OUTPUT_BYTES)
        if tool_name == "host.write_file":
            p, c, ot, nt = args.get("path"), args.get("content"), args.get("old_text"), args.get("new_text")
            if not isinstance(p, str) or (c is not None and not isinstance(c, str)):
                return 1, "Invalid path or content"
            if (ot is not None and not isinstance(ot, str)) or (nt is not None and not isinstance(nt, str)):
                return 1, "old_text and new_text must be strings"
            return await asyncio.to_thread(_write_file_sync, p, content=c, old_text=ot, new_text=nt, deny_paths=deny_t)
        if tool_name == "host.service_ctl":
            try:
                unit = _validate_unit(args.get("unit"))
            except ValueError as exc:
                return 1, str(exc)
            action = args.get("action")
            if action not in ("start", "stop", "restart", "reload"):
                return 1, f"Invalid action: {action!r}"
            if _is_protected_unit(unit, prot_t):
                return 1, f"Protected service unit blocked: {unit}"
            if not check_systemd():
                return 1, "systemd unavailable on this host (WSL2/container)"
            return await _run_subproc(["systemctl", str(action), "--", unit], timeout_sec=30.0)
        return 1, f"Unsupported host tool: {tool_name}"

    return catalog, _invoke

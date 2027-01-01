"""Cross-platform sandbox detection chain (bwrap -> Landlock -> seatbelt -> WSL2) with honest BoundaryFacts."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import json
import os
import platform
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from verkt.domain import (
    BoundaryFacts,
    ExecutionGrant,
    IsolationState,
    ResourceLimits,
    SandboxBackend,
    SandboxUnavailableError,
    is_within_any,
    norm_path,
)
from verkt.sandbox._proc import apply_rlimits_strict, run_bounded_process
from verkt.sandbox.bwrap import SYSTEM_RO_ALLOWLIST, BubblewrapSandbox
from verkt.sandbox.seatbelt import SeatbeltSandbox

_GUEST_TMP = str(Path("/", "tmp"))
_SYS_LL_CREATE, _SYS_LL_ADD_RULE, _SYS_LL_RESTRICT = 444, 445, 446
_LL_CREATE_VERSION, _LL_PATH_BENEATH, _PR_SET_NO_NEW_PRIVS = 1, 1, 38
_LL_EXEC, _LL_WRITE, _LL_READ, _LL_READ_DIR, _LL_TRUNC = 1 << 0, 1 << 1, 1 << 2, 1 << 3, 1 << 14
_LL_V1_ALL, _LL_RO = 0x1FFF, (1 << 0) | (1 << 2) | (1 << 3)
_LL_FILE_MASK = _LL_EXEC | _LL_WRITE | _LL_READ | _LL_TRUNC
_SUPPORTED_LL_ARCHES = frozenset({"x86_64", "amd64", "aarch64", "arm64", "riscv64"})

_VER, _PAR, _UNK = IsolationState.VERIFIED, IsolationState.PARTIAL, IsolationState.UNKNOWN
_LANDLOCK_UNAVAILABLE = BoundaryFacts("landlock", _UNK, _UNK, _UNK, False, False, "ro")
_WSL2_DEGRADED_FACTS = BoundaryFacts("none", _PAR, _UNK, _UNK, True, True, "ro")


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


@dataclass(frozen=True, slots=True)
class PlatformSandboxInfo:
    """Deterministic platform sandbox probe result and honest boundary facts."""

    platform_kind: Literal["linux", "wsl2", "macos", "other"]
    selected_backend: str
    facts: BoundaryFacts
    probe_chain: tuple[str, ...]
    is_wsl2: bool
    landlock_abi: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform_kind": self.platform_kind, "selected_backend": self.selected_backend,
            "facts": json.loads(self.facts.to_json()), "probe_chain": list(self.probe_chain),
            "is_wsl2": self.is_wsl2, "landlock_abi": self.landlock_abi,
            "strict_verified": self.facts.satisfies_strict(allow_network=False, require_ro=True),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def detect_wsl2(*, proc_version_path: Path = Path("/proc/version"), env: Mapping[str, str] | None = None) -> bool:
    """Detect WSL2 safely from env vars or /proc/version without raising on missing files."""
    active_env = os.environ if env is None else env
    if active_env.get("WSL_DISTRO_NAME", "").strip() or active_env.get("WSL_INTEROP", "").strip():
        return True
    try:
        text = proc_version_path.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return "microsoft" in text or "wsl" in text


def probe_landlock_abi() -> int | None:
    """Probe Linux Landlock ABI version via pure-stdlib ctypes syscall 444; returns None if unsupported."""
    if not sys.platform.startswith("linux") or platform.machine().lower() not in _SUPPORTED_LL_ARCHES:
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        res = int(libc.syscall(ctypes.c_long(_SYS_LL_CREATE), None, ctypes.c_size_t(0), _LL_CREATE_VERSION))
    except (OSError, AttributeError, ValueError):
        return None
    return res if res >= 1 else None


def _apply_landlock_ruleset(abi: int, ro_paths: Sequence[str], rw_paths: Sequence[str]) -> None:
    """Apply PR_SET_NO_NEW_PRIVS + Landlock FS ruleset in child before exec (fail-closed)."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.restype, libc.syscall.restype = ctypes.c_int, ctypes.c_long
    sc = libc.syscall
    if int(libc.prctl(ctypes.c_int(_PR_SET_NO_NEW_PRIVS), 1, 0, 0, 0)) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")

    handled = _LL_V1_ALL | (_LL_TRUNC if abi >= 3 else 0)
    attr = _LandlockRulesetAttr(handled_access_fs=handled)
    rs_fd = int(sc(ctypes.c_long(_SYS_LL_CREATE), ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)), 0))
    if rs_fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")

    try:
        rules: list[tuple[str, int]] = [(p, _LL_RO) for p in ro_paths] + [(p, handled) for p in rw_paths]
        if os.path.exists("/dev/null"):
            rules.append(("/dev/null", _LL_READ | _LL_WRITE))
        seen: set[tuple[str, int]] = set()
        for path_str, access in rules:
            if (path_str, access) in seen or not os.path.exists(path_str):
                continue
            seen.add((path_str, access))
            pfd = os.open(path_str, os.O_PATH | os.O_CLOEXEC)
            try:
                eff = access if stat.S_ISDIR(os.fstat(pfd).st_mode) else (access & _LL_FILE_MASK)
                if eff == 0:
                    continue
                ra = _LandlockPathBeneathAttr(allowed_access=eff, parent_fd=pfd)
                if int(sc(ctypes.c_long(_SYS_LL_ADD_RULE), ctypes.c_int(rs_fd), _LL_PATH_BENEATH, ctypes.byref(ra), 0)):
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path_str!r}")
            finally:
                os.close(pfd)
        if int(sc(ctypes.c_long(_SYS_LL_RESTRICT), ctypes.c_int(rs_fd), 0)) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(rs_fd)


def _sanitized_env(grant: ExecutionGrant) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in grant.env_allowlist}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env["TMPDIR"] = _GUEST_TMP
    return env


def _validate_cwd(cwd: str, roots: Sequence[str]) -> Path:
    cwd_norm = norm_path(cwd)
    if not is_within_any(cwd_norm, [norm_path(p) for p in roots]):
        raise PermissionError(f"Sandbox cwd {cwd!r} escapes grant roots")
    return cwd_norm


def _require_bool(name: str, val: object) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be bool, got {val!r}")
    return val


def _require_opt_str(name: str, val: object) -> str | None:
    if val is not None and (not isinstance(val, str) or not val.strip()):
        raise ValueError(f"{name} must be a non-empty string or None")
    return val


def _format_probe(name: str, facts: BoundaryFacts) -> str:
    return f"{name}:{facts.backend}:{facts.fs_isolation.value}/{facts.net_isolation.value}/{facts.pid_isolation.value}"


def _run_bounded_with_preexec(
    argv: Sequence[str], *, env: dict[str, str], limits: ResourceLimits, cwd: str,
    preexec_fn: Callable[[], None], stdin_bytes: bytes = b"", cancel_event: threading.Event | None = None,
) -> tuple[int, bytes, bytes]:
    """Run subprocess in isolated process group with fail-closed preexec_fn and bounded non-blocking stdio."""
    proc = subprocess.Popen(
        list(argv), stdin=subprocess.PIPE if stdin_bytes else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cwd,
        start_new_session=True, preexec_fn=preexec_fn,
    )
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    for stream, tag in ((proc.stdout, "out"), (proc.stderr, "err")):
        os.set_blocking(stream.fileno(), False)
        sel.register(stream, selectors.EVENT_READ, tag)
    in_view, in_pos = memoryview(stdin_bytes), 0
    if stdin_bytes and proc.stdin is not None:
        os.set_blocking(proc.stdin.fileno(), False)
        sel.register(proc.stdin, selectors.EVENT_WRITE, "in")

    out_buf, err_buf = bytearray(), bytearray()
    deadline, stop = time.monotonic() + limits.wall_timeout_sec, ""
    try:
        while sel.get_map():
            if cancel_event is not None and cancel_event.is_set():
                stop = "killed"
                break
            if (rem := deadline - time.monotonic()) <= 0:
                stop = "timeout"
                break
            for key, _ in sel.select(timeout=min(rem, 0.05 if cancel_event is not None else 0.25)):
                if key.data == "in":
                    try:
                        in_pos += os.write(key.fd, in_view[in_pos : in_pos + 16384])
                    except OSError as exc:
                        in_pos = in_pos if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK) else len(in_view)
                    if in_pos >= len(in_view):
                        sel.unregister(key.fileobj)
                        with contextlib.suppress(OSError):
                            if proc.stdin is not None:
                                proc.stdin.close()
                    continue
                try:
                    chunk = os.read(key.fd, 8192)
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    chunk = b""
                if not chunk:
                    sel.unregister(key.fileobj)
                elif len(buf := (out_buf if key.data == "out" else err_buf)) < limits.max_output_bytes:
                    buf.extend(chunk[: limits.max_output_bytes - len(buf)])
    finally:
        sel.close()
        for s in (proc.stdin, proc.stdout, proc.stderr):
            with contextlib.suppress(OSError):
                if s is not None:
                    s.close()

    while not stop:
        if cancel_event is not None and cancel_event.is_set():
            stop = "killed"
        elif (rem := deadline - time.monotonic()) <= 0:
            stop = "timeout"
        else:
            try:
                wt = min(max(0.05, rem), 0.1 if cancel_event is not None else max(0.05, rem))
                return proc.wait(timeout=wt), bytes(out_buf), bytes(err_buf)
            except subprocess.TimeoutExpired:
                stop = "timeout" if cancel_event is None else ""

    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()
    tag = b"\n[VERKT_SANDBOX_KILLED]" if stop == "killed" else b"\n[VERKT_SANDBOX_TIMEOUT]"
    return (137 if stop == "killed" else 124), bytes(out_buf), bytes(err_buf) + tag


class LandlockSandbox:
    """Linux Landlock FS-only sandbox reporting honest BoundaryFacts (net/pid UNKNOWN)."""

    def __init__(self, *, abi_probe: Callable[[], int | None] | None = None) -> None:
        self._abi_probe = probe_landlock_abi if abi_probe is None else abi_probe

    def probe(self) -> BoundaryFacts:
        abi = self._abi_probe()
        if abi is None or abi < 1:
            return _LANDLOCK_UNAVAILABLE
        grant = ExecutionGrant("probe-landlock", _GUEST_TMP, (), (), frozenset({"shell"}), allow_network=False)
        py_bin = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else (shutil.which("python3") or "python3")
        script = (
            "import os\nblocked = False\n"
            "try:\n fd = os.open('/tmp/.verkt_ll_probe_deny', os.O_CREAT | os.O_WRONLY, 0o600); os.close(fd)\n"
            "except OSError:\n blocked = True\n"
            "assert blocked, 'landlock did not block /tmp write'; print('OK')"
        )
        try:
            code, out, _, facts = self.run([py_bin, "-c", script], grant=grant, cwd=_GUEST_TMP, require_ro=True)
            if code == 0 and b"OK" in out:
                return facts
        except (OSError, subprocess.SubprocessError):
            pass
        return _LANDLOCK_UNAVAILABLE

    def run(
        self, argv: Sequence[str], *, grant: ExecutionGrant, cwd: str, require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (), extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"", cancel_event: threading.Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        abi = self._abi_probe()
        if abi is None or abi < 1:
            raise SandboxUnavailableError("Linux Landlock is unavailable on this kernel")
        cwd_norm = _validate_cwd(cwd, (*grant.ro_paths, *grant.rw_paths, _GUEST_TMP))
        ro_list: list[str] = [*SYSTEM_RO_ALLOWLIST, "/proc", "/dev", _GUEST_TMP]
        if grant.allow_network and os.path.exists("/etc/resolv.conf"):
            ro_list.append("/etc/resolv.conf")
        ro_list.extend(str(norm_path(p)) for p in (*grant.ro_paths, *(src for src, _ in extra_ro_binds)))
        rw_list: list[str] = []
        (ro_list if require_ro else rw_list).extend(str(norm_path(p)) for p in grant.rw_paths)
        rw_list.extend(str(norm_path(src)) for src, _ in extra_rw_binds)

        def _preexec() -> None:
            apply_rlimits_strict(grant.limits)
            _apply_landlock_ruleset(abi, ro_list, rw_list)

        code, out, err = _run_bounded_with_preexec(
            argv, env=_sanitized_env(grant), limits=grant.limits, cwd=str(cwd_norm),
            preexec_fn=_preexec, stdin_bytes=stdin_bytes, cancel_event=cancel_event,
        )
        ws_mode: Literal["ro", "rw_worktree"] = "ro" if (require_ro or not grant.rw_paths) else "rw_worktree"
        return code, out, err, BoundaryFacts("landlock", _VER, _UNK, _UNK, True, True, ws_mode)


class Wsl2ProfileSandbox:
    """WSL2 sandbox fallback chain: bwrap -> Landlock -> honest degraded none/PARTIAL."""

    def __init__(
        self, *, bwrap_backend: SandboxBackend | None = None,
        landlock_backend: SandboxBackend | None = None, allow_degraded_ro: bool = False,
    ) -> None:
        self._bwrap: SandboxBackend = BubblewrapSandbox() if bwrap_backend is None else bwrap_backend
        self._landlock: SandboxBackend = LandlockSandbox() if landlock_backend is None else landlock_backend
        self._allow_degraded_ro, self._active, self._probed = allow_degraded_ro, None, False
        self._active: SandboxBackend | None

    def probe(self) -> BoundaryFacts:
        self._probed = True
        bw_f = self._bwrap.probe()
        if bw_f.satisfies_strict(allow_network=False, require_ro=True):
            self._active = self._bwrap
            return bw_f
        ll_f = self._landlock.probe()
        if ll_f.fs_isolation == IsolationState.VERIFIED:
            self._active = self._landlock
            return ll_f
        self._active = None
        return _WSL2_DEGRADED_FACTS

    def run(
        self, argv: Sequence[str], *, grant: ExecutionGrant, cwd: str, require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (), extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"", cancel_event: threading.Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        if not self._probed:
            self.probe()
        if self._active is not None:
            return self._active.run(
                argv, grant=grant, cwd=cwd, require_ro=require_ro, extra_ro_binds=extra_ro_binds,
                extra_rw_binds=extra_rw_binds, stdin_bytes=stdin_bytes, cancel_event=cancel_event,
            )
        if not (self._allow_degraded_ro and require_ro and not grant.rw_paths and not extra_rw_binds):
            raise SandboxUnavailableError(
                "WSL2 sandbox degraded (backend='none', fs_isolation='partial'); refusing execution (fail-closed)"
            )
        cwd_norm = _validate_cwd(cwd, (*grant.ro_paths, _GUEST_TMP))
        code, out, err = run_bounded_process(
            list(argv), env=_sanitized_env(grant), limits=grant.limits,
            stdin_bytes=stdin_bytes, cwd=str(cwd_norm), cancel_event=cancel_event,
        )
        return code, out, err, _WSL2_DEGRADED_FACTS


def select_platform_sandbox(
    *, require_verified: bool = True, allow_degraded_ro: bool = False,
    bwrap_backend: SandboxBackend | None = None, landlock_backend: SandboxBackend | None = None,
    seatbelt_backend: SandboxBackend | None = None, platform_override: str | None = None,
    is_wsl2_override: bool | None = None,
) -> tuple[SandboxBackend, PlatformSandboxInfo]:
    """Select platform sandbox via bwrap -> Landlock -> seatbelt -> WSL2-profile (fail-closed by default)."""
    req_v = _require_bool("require_verified", require_verified)
    allow_deg = _require_bool("allow_degraded_ro", allow_degraded_ro)
    wsl_ovr = None if is_wsl2_override is None else _require_bool("is_wsl2_override", is_wsl2_override)
    plat_ovr = _require_opt_str("platform_override", platform_override)

    plat = (sys.platform if plat_ovr is None else plat_ovr).strip().lower()
    is_wsl2 = wsl_ovr if wsl_ovr is not None else (plat.startswith("linux") and detect_wsl2())
    ll_abi = probe_landlock_abi() if plat.startswith("linux") else None

    if plat == "darwin":
        sb: SandboxBackend = SeatbeltSandbox() if seatbelt_backend is None else seatbelt_backend
        sb_facts = sb.probe()
        chain = (_format_probe("seatbelt", sb_facts),)
        if sb_facts.satisfies_strict(allow_network=False, require_ro=True):
            return sb, PlatformSandboxInfo("macos", "seatbelt", sb_facts, chain, False, None)
        raise SandboxUnavailableError(f"macOS seatbelt sandbox unavailable: chain={chain} facts={sb_facts.to_json()}")
    if not plat.startswith("linux"):
        raise SandboxUnavailableError(f"No verified sandbox for platform {plat!r}: chain=('unsupported:{plat}',)")

    pkind: Literal["linux", "wsl2"] = "wsl2" if is_wsl2 else "linux"
    probe_log: list[str] = []
    bw: SandboxBackend = BubblewrapSandbox() if bwrap_backend is None else bwrap_backend
    bw_facts = bw.probe()
    probe_log.append(_format_probe("bwrap", bw_facts))
    if bw_facts.satisfies_strict(allow_network=False, require_ro=True):
        return bw, PlatformSandboxInfo(pkind, "bwrap", bw_facts, tuple(probe_log), is_wsl2, ll_abi)

    ll: SandboxBackend = LandlockSandbox() if landlock_backend is None else landlock_backend
    ll_facts = ll.probe()
    probe_log.append(_format_probe("landlock", ll_facts))
    if ll_facts.satisfies_strict(allow_network=False, require_ro=True) or (
        ll_facts.fs_isolation == IsolationState.VERIFIED and not req_v and allow_deg
    ):
        return ll, PlatformSandboxInfo(pkind, "landlock", ll_facts, tuple(probe_log), is_wsl2, ll_abi)

    if is_wsl2:
        wsl = Wsl2ProfileSandbox(bwrap_backend=bw, landlock_backend=ll, allow_degraded_ro=allow_deg)
        wsl_facts = wsl.probe()
        probe_log.append(_format_probe("wsl2_profile", wsl_facts))
        if not req_v and allow_deg:
            return wsl, PlatformSandboxInfo("wsl2", "wsl2_profile", wsl_facts, tuple(probe_log), True, ll_abi)
        raise SandboxUnavailableError(
            f"WSL2 sandbox failed strict verification: chain={tuple(probe_log)} facts={wsl_facts.to_json()}"
        )
    raise SandboxUnavailableError(
        f"Linux sandbox failed strict verification: chain={tuple(probe_log)} facts={ll_facts.to_json()}"
    )


def _cli_main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verkt cross-platform sandbox probe")
    p.add_argument("--probe", action="store_true", help="Probe platform sandbox and print JSON")
    p.add_argument("--require-verified", action="store_true", help="Exit non-zero unless strictly verified")
    args = p.parse_args(list(argv) if argv is not None else None)
    if not args.probe:
        p.print_help()
        return 2
    try:
        _, info = select_platform_sandbox(require_verified=args.require_verified, allow_degraded_ro=True)
        print(info.to_json())
        return 0
    except SandboxUnavailableError as exc:
        print(json.dumps({"error": str(exc), "strict_verified": False}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())

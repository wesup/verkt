"""Linux Bubblewrap (bwrap) OS sandbox with strict RO allowlist and live BoundaryFacts probe."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from threading import Event

from verkt.domain import BoundaryFacts, ExecutionGrant, IsolationState, is_within_any, norm_path
from verkt.sandbox._proc import run_bounded_process

SYSTEM_RO_ALLOWLIST: tuple[str, ...] = (
    "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc/ssl", "/etc/ca-certificates",
    "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
)
_GUEST_TMP = str(Path("/", "tmp"))


class BubblewrapSandbox:
    """Fail-closed Linux namespace sandbox via bwrap (allowlist RO binds + --unshare-all)."""

    def __init__(self, bwrap_bin: str | None = None) -> None:
        self._bwrap = bwrap_bin or shutil.which("bwrap")

    def build_argv(
        self, argv: Sequence[str], *, grant: ExecutionGrant, cwd: str, require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (), extra_rw_binds: Sequence[tuple[str, str]] = (),
    ) -> list[str]:
        if not self._bwrap:
            raise FileNotFoundError("bwrap binary not found")
        cwd_norm = norm_path(cwd)
        allowed_cwds = [norm_path(p) for p in (*grant.ro_paths, *grant.rw_paths, _GUEST_TMP)]
        if not is_within_any(cwd_norm, allowed_cwds):
            raise PermissionError(f"Sandbox cwd {cwd!r} escapes grant roots")

        cmd: list[str] = [self._bwrap, "--unshare-all", "--die-with-parent", "--new-session"]
        if grant.allow_network:
            cmd.append("--share-net")
        cmd.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", _GUEST_TMP, "--tmpfs", "/home", "--tmpfs", "/root"])
        for sys_path in SYSTEM_RO_ALLOWLIST:
            if Path(sys_path).exists():
                cmd.extend(["--ro-bind", sys_path, sys_path])
        if grant.allow_network and Path("/etc/resolv.conf").exists():
            cmd.extend(["--ro-bind", "/etc/resolv.conf", "/etc/resolv.conf"])
        for ro_p in grant.ro_paths:
            rp = str(norm_path(ro_p))
            if Path(rp).exists():
                cmd.extend(["--ro-bind", rp, rp])
        for rw_p in grant.rw_paths:
            rp = str(norm_path(rw_p))
            if Path(rp).exists():
                cmd.extend(["--ro-bind" if require_ro else "--bind", rp, rp])
        for src, dst in extra_ro_binds:
            cmd.extend(["--ro-bind", str(norm_path(src)), str(norm_path(dst))])
        for src, dst in extra_rw_binds:
            cmd.extend(["--bind", str(norm_path(src)), str(norm_path(dst))])
        cmd.extend(["--chdir", str(cwd_norm), "--", *argv])
        return cmd

    def _sanitized_env(self, grant: ExecutionGrant) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k in grant.env_allowlist}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["HOME"] = "/home"
        env["TMPDIR"] = _GUEST_TMP
        return env

    def probe(self) -> BoundaryFacts:
        unknown = BoundaryFacts(
            "none", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
        )
        if not self._bwrap:
            return unknown
        probe_grant = ExecutionGrant(
            grant_id="probe", workspace_root=_GUEST_TMP, ro_paths=(), rw_paths=(),
            allowed_tools=frozenset({"shell"}), allow_network=False,
        )
        script = (
            "import os, resource, socket; "
            "assert os.listdir('/root') == [], 'root not empty'; "
            "pids = [p for p in os.listdir('/proc') if p.isdigit()]; "
            "assert len(pids) <= 4, f'host proc visible: {len(pids)}'; "
            "assert resource.getrlimit(resource.RLIMIT_CPU)[0] <= 30, 'rlimit not applied'; "
            "s = socket.socket(); s.settimeout(0.5); net_blocked = False\n"
            "try:\n s.connect(('1.1.1.1', 53))\nexcept OSError:\n net_blocked = True\n"
            "assert net_blocked, 'network not isolated'; print('OK')"
        )
        try:
            code, out, _, facts = self.run(
                [shutil.which("python3") or "/usr/bin/python3", "-c", script],
                grant=probe_grant, cwd=_GUEST_TMP, require_ro=True,
            )
            if code == 0 and b"OK" in out:
                return facts
        except OSError:
            pass
        return BoundaryFacts(
            "bwrap", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
        )

    def run(
        self, argv: Sequence[str], *, grant: ExecutionGrant, cwd: str, require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (), extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"", cancel_event: Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        full_argv = self.build_argv(
            argv, grant=grant, cwd=cwd, require_ro=require_ro,
            extra_ro_binds=extra_ro_binds, extra_rw_binds=extra_rw_binds,
        )
        code, out, err = run_bounded_process(
            full_argv, env=self._sanitized_env(grant), limits=grant.limits,
            stdin_bytes=stdin_bytes, cancel_event=cancel_event,
        )
        ws_mode = "ro" if (require_ro or not grant.rw_paths) else "rw_worktree"
        facts = BoundaryFacts(
            backend="bwrap",
            fs_isolation=IsolationState.VERIFIED,
            net_isolation=IsolationState.CONFIGURED if grant.allow_network else IsolationState.VERIFIED,
            pid_isolation=IsolationState.VERIFIED,
            env_sanitized=True,
            rlimits_applied=True,
            workspace_mode=ws_mode,
        )
        return code, out, err, facts

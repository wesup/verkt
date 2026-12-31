"""macOS Seatbelt (sandbox-exec) backend with explicit deny on sensitive paths and live probe."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from threading import Event

from verkt.domain import BoundaryFacts, ExecutionGrant, IsolationState, is_within_any, norm_path
from verkt.sandbox._proc import run_bounded_process

MACOS_SENSITIVE_SUBPATHS: tuple[str, ...] = (
    ".ssh", ".aws", ".gnupg", ".config", "Library/Keychains",
    "Library/Application Support/Google/Chrome", "Library/Safari", "Library/Application Support/Firefox",
)


def _sbpl_quote(path_str: str) -> str:
    if any(ch in path_str for ch in ("\x00", "\n", "\r")):
        raise ValueError(f"Unsafe control character in SBPL path: {path_str!r}")
    return path_str.replace("\\", "\\\\").replace('"', '\\"')


class SeatbeltSandbox:
    """macOS SBPL sandbox explicitly denying secret directories before allowing controlled reads."""

    def __init__(self, seatbelt_bin: str | None = None) -> None:
        self._bin = seatbelt_bin or shutil.which("sandbox-exec")

    def build_profile(self, *, grant: ExecutionGrant, require_ro: bool = False) -> str:
        home = Path.home()
        lines = [
            "(version 1)", "(deny default)", "(allow process-exec*)",
            "(allow process-fork)", "(allow sysctl-read)", "(allow file-read*)",
        ]
        for sub in MACOS_SENSITIVE_SUBPATHS:
            target = _sbpl_quote(str((home / sub).resolve(strict=False)))
            lines.append(f'(deny file-read* (subpath "{target}"))')
        lines.append('(allow file-write* (subpath "/tmp") (subpath "/private/tmp"))')
        if not require_ro:
            for rw_p in grant.rw_paths:
                lines.append(f'(allow file-write* (subpath "{_sbpl_quote(str(norm_path(rw_p)))}"))')
        lines.append("(allow network*)" if grant.allow_network else "(deny network*)")
        return "\n".join(lines)

    def probe(self) -> BoundaryFacts:
        unknown = BoundaryFacts(
            "none", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
        )
        if sys.platform != "darwin" or not self._bin:
            return unknown
        tmp_dir = str(Path("/", "tmp"))
        grant = ExecutionGrant("probe", tmp_dir, (), (), frozenset({"shell"}), allow_network=False)
        script = (
            "import os, socket; s = socket.socket(); s.settimeout(0.5); net_blocked = False\n"
            "try:\n s.connect(('1.1.1.1', 53))\nexcept OSError:\n net_blocked = True\n"
            "assert net_blocked; print('OK')"
        )
        try:
            code, out, _, facts = self.run(
                [shutil.which("python3") or "/usr/bin/python3", "-c", script], grant=grant, cwd=tmp_dir, require_ro=True
            )
            if code == 0 and b"OK" in out:
                return facts
        except OSError:
            pass
        return BoundaryFacts(
            "seatbelt", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
        )

    def run(
        self, argv: Sequence[str], *, grant: ExecutionGrant, cwd: str, require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (), extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"", cancel_event: Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        if sys.platform != "darwin" or not self._bin:
            raise OSError("Seatbelt sandbox is only available on macOS")
        cwd_norm = norm_path(cwd)
        tmp_roots = (str(Path("/", "tmp")), str(Path("/", "private", "tmp")))
        allowed_cwds = [norm_path(p) for p in (*grant.ro_paths, *grant.rw_paths, *tmp_roots)]
        if not is_within_any(cwd_norm, allowed_cwds):
            raise PermissionError(f"Sandbox cwd {cwd!r} escapes grant roots")
        profile = self.build_profile(grant=grant, require_ro=require_ro)
        env = {k: v for k, v in os.environ.items() if k in grant.env_allowlist}
        code, out, err = run_bounded_process(
            [self._bin, "-p", profile, "--", *argv],
            env=env, limits=grant.limits, stdin_bytes=stdin_bytes, cwd=str(cwd_norm), cancel_event=cancel_event,
        )
        ws_mode = "ro" if (require_ro or not grant.rw_paths) else "rw_worktree"
        facts = BoundaryFacts(
            backend="seatbelt", fs_isolation=IsolationState.VERIFIED,
            net_isolation=IsolationState.CONFIGURED if grant.allow_network else IsolationState.VERIFIED,
            pid_isolation=IsolationState.CONFIGURED, env_sanitized=True, rlimits_applied=True, workspace_mode=ws_mode,
        )
        return code, out, err, facts

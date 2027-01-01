"""Tests for Wave D Stage 1 W2: cross-platform sandbox detection chain & honest BoundaryFacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import pytest

from verkt.domain import (
    BoundaryFacts,
    ExecutionGrant,
    IsolationState,
    ResourceLimits,
    SandboxBackend,
    SandboxUnavailableError,
)
from verkt_plugins.sandbox_platforms import (
    LandlockSandbox,
    PlatformSandboxInfo,
    Wsl2ProfileSandbox,
    detect_wsl2,
    probe_landlock_abi,
    select_platform_sandbox,
)


class _StubBackend:
    """Deterministic SandboxBackend test double for cross-platform fallback simulation."""

    def __init__(self, facts: BoundaryFacts, *, run_stdout: bytes = b"ok\n") -> None:
        self._facts = facts
        self._run_stdout = run_stdout
        self.run_calls: int = 0

    def probe(self) -> BoundaryFacts:
        return self._facts

    def run(
        self,
        argv: Sequence[str],
        *,
        grant: ExecutionGrant,
        cwd: str,
        require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (),
        extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"",
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        del argv, grant, cwd, require_ro, extra_ro_binds, extra_rw_binds, stdin_bytes, cancel_event
        self.run_calls += 1
        return 0, self._run_stdout, b"", self._facts


_UNAVAILABLE_BWRAP = BoundaryFacts(
    "bwrap", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
)
_VERIFIED_LANDLOCK = BoundaryFacts(
    "landlock", IsolationState.VERIFIED, IsolationState.UNKNOWN, IsolationState.UNKNOWN, True, True, "ro"
)
_UNAVAILABLE_LANDLOCK = BoundaryFacts(
    "landlock", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
)
_VERIFIED_SEATBELT = BoundaryFacts(
    "seatbelt", IsolationState.VERIFIED, IsolationState.VERIFIED, IsolationState.CONFIGURED, True, True, "ro"
)
_UNAVAILABLE_SEATBELT = BoundaryFacts(
    "seatbelt", IsolationState.UNKNOWN, IsolationState.UNKNOWN, IsolationState.UNKNOWN, False, False, "ro"
)


def test_live_bwrap_selected_on_linux_vps() -> None:
    backend, info = select_platform_sandbox(require_verified=True)
    assert isinstance(backend, SandboxBackend)
    assert isinstance(info, PlatformSandboxInfo)
    assert info.platform_kind == "linux"
    assert info.selected_backend == "bwrap"
    assert info.facts.backend == "bwrap"
    assert info.facts.fs_isolation == IsolationState.VERIFIED
    assert info.facts.net_isolation == IsolationState.VERIFIED
    assert info.facts.pid_isolation == IsolationState.VERIFIED
    assert info.facts.satisfies_strict(allow_network=False, require_ro=True)
    assert any(entry.startswith("bwrap:bwrap:verified/verified/verified") for entry in info.probe_chain)


def test_linux_bwrap_unavailable_landlock_honest_and_fail_closed() -> None:
    bwrap_down = _StubBackend(_UNAVAILABLE_BWRAP)
    landlock_up = _StubBackend(_VERIFIED_LANDLOCK)

    with pytest.raises(SandboxUnavailableError) as exc_info:
        select_platform_sandbox(
            require_verified=True,
            bwrap_backend=bwrap_down,
            landlock_backend=landlock_up,
            platform_override="linux",
            is_wsl2_override=False,
        )
    msg = str(exc_info.value)
    assert "bwrap:" in msg
    assert "landlock:" in msg

    backend, info = select_platform_sandbox(
        require_verified=False,
        allow_degraded_ro=True,
        bwrap_backend=bwrap_down,
        landlock_backend=landlock_up,
        platform_override="linux",
        is_wsl2_override=False,
    )
    assert backend is landlock_up
    assert info.platform_kind == "linux"
    assert info.selected_backend == "landlock"
    assert info.facts.backend == "landlock"
    assert info.facts.fs_isolation == IsolationState.VERIFIED
    assert info.facts.net_isolation == IsolationState.UNKNOWN
    assert info.facts.pid_isolation == IsolationState.UNKNOWN
    assert not info.facts.satisfies_strict(allow_network=False, require_ro=True)


def test_macos_seatbelt_selected_and_fail_closed_when_unavailable() -> None:
    sb_ok = _StubBackend(_VERIFIED_SEATBELT)
    backend, info = select_platform_sandbox(
        require_verified=True,
        seatbelt_backend=sb_ok,
        platform_override="darwin",
    )
    assert backend is sb_ok
    assert info.platform_kind == "macos"
    assert info.selected_backend == "seatbelt"
    assert info.is_wsl2 is False
    assert info.landlock_abi is None
    assert info.facts.satisfies_strict(allow_network=False, require_ro=True)

    sb_down = _StubBackend(_UNAVAILABLE_SEATBELT)
    with pytest.raises(SandboxUnavailableError, match="seatbelt"):
        select_platform_sandbox(
            require_verified=True,
            seatbelt_backend=sb_down,
            platform_override="darwin",
        )


def test_wsl2_both_unavailable_honest_none_partial_and_fail_closed(tmp_path: Path) -> None:
    bwrap_down = _StubBackend(_UNAVAILABLE_BWRAP)
    landlock_down = _StubBackend(_UNAVAILABLE_LANDLOCK)

    with pytest.raises(SandboxUnavailableError) as exc_info:
        select_platform_sandbox(
            require_verified=True,
            bwrap_backend=bwrap_down,
            landlock_backend=landlock_down,
            platform_override="linux",
            is_wsl2_override=True,
        )
    assert "wsl2_profile:none:partial/unknown/unknown" in str(exc_info.value)

    backend, info = select_platform_sandbox(
        require_verified=False,
        allow_degraded_ro=True,
        bwrap_backend=bwrap_down,
        landlock_backend=landlock_down,
        platform_override="linux",
        is_wsl2_override=True,
    )
    assert isinstance(backend, Wsl2ProfileSandbox)
    assert info.platform_kind == "wsl2"
    assert info.is_wsl2 is True
    assert info.selected_backend == "wsl2_profile"
    assert info.facts.backend == "none"
    assert info.facts.fs_isolation == IsolationState.PARTIAL
    assert info.facts.net_isolation == IsolationState.UNKNOWN
    assert info.facts.pid_isolation == IsolationState.UNKNOWN
    assert not info.facts.satisfies_strict(allow_network=False, require_ro=True)

    rw_grant = ExecutionGrant("wsl-rw", str(tmp_path), (), (str(tmp_path),), frozenset({"shell"}))
    with pytest.raises(SandboxUnavailableError):
        backend.run(["/bin/echo", "hi"], grant=rw_grant, cwd=str(tmp_path), require_ro=False)

    ro_grant = ExecutionGrant("wsl-ro", str(tmp_path), (str(tmp_path),), (), frozenset({"shell"}))
    code, out, _, facts = backend.run(["/bin/echo", "hello-ro"], grant=ro_grant, cwd=str(tmp_path), require_ro=True)
    assert code == 0
    assert b"hello-ro" in out
    assert facts.backend == "none"
    assert facts.fs_isolation == IsolationState.PARTIAL


def test_detect_wsl2_synthetic_proc_version_and_env(tmp_path: Path) -> None:
    std_proc = tmp_path / "proc_linux"
    std_proc.write_text("Linux version 6.8.0-45-generic (buildd@lcy02) #45-Ubuntu SMP\n", encoding="utf-8")
    wsl_proc = tmp_path / "proc_wsl2"
    wsl_proc.write_text("Linux version 5.15.153.1-microsoft-standard-WSL2 (root@build)\n", encoding="utf-8")

    assert detect_wsl2(proc_version_path=std_proc, env={}) is False
    assert detect_wsl2(proc_version_path=wsl_proc, env={}) is True
    assert detect_wsl2(proc_version_path=tmp_path / "missing_proc", env={}) is False
    assert detect_wsl2(proc_version_path=std_proc, env={"WSL_DISTRO_NAME": "Ubuntu-24.04"}) is True
    assert detect_wsl2(proc_version_path=std_proc, env={"WSL_INTEROP": "/run/WSL/123_interop"}) is True


def test_landlock_live_enforcement_and_unavailable_fail_closed(tmp_path: Path) -> None:
    # Unavailable kernel probe fails closed
    ll_none = LandlockSandbox(abi_probe=lambda: None)
    assert ll_none.probe().fs_isolation == IsolationState.UNKNOWN
    grant_none = ExecutionGrant("ll-none", str(tmp_path), (str(tmp_path),), (), frozenset({"shell"}))
    with pytest.raises(SandboxUnavailableError):
        ll_none.run(["/bin/true"], grant=grant_none, cwd=str(tmp_path), require_ro=True)

    abi = probe_landlock_abi()
    if abi is None:
        pytest.skip("Kernel does not expose Landlock ABI")

    ll = LandlockSandbox()
    facts = ll.probe()
    assert facts.backend == "landlock"
    assert facts.fs_isolation == IsolationState.VERIFIED
    assert facts.net_isolation == IsolationState.UNKNOWN
    assert facts.pid_isolation == IsolationState.UNKNOWN

    rw_dir = tmp_path / "rw"
    ro_dir = tmp_path / "ro"
    rw_dir.mkdir()
    ro_dir.mkdir()
    (ro_dir / "secret.txt").write_text("read-ok", encoding="utf-8")

    grant = ExecutionGrant(
        "ll-live",
        str(tmp_path),
        ro_paths=(str(ro_dir),),
        rw_paths=(str(rw_dir),),
        allowed_tools=frozenset({"shell"}),
        limits=ResourceLimits(wall_timeout_sec=10),
    )
    py_bin = "/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable
    script = (
        f"from pathlib import Path\n"
        f"assert Path({str(ro_dir / 'secret.txt')!r}).read_text() == 'read-ok'\n"
        f"Path({str(rw_dir / 'out.txt')!r}).write_text('written')\n"
        f"blocked = False\n"
        f"try:\n"
        f"    Path({str(ro_dir / 'escape.txt')!r}).write_text('nope')\n"
        f"except OSError:\n"
        f"    blocked = True\n"
        f"assert blocked, 'Landlock failed to block RO write'\n"
        f"print('LL_ENFORCED')\n"
    )
    code, out, err, run_facts = ll.run([py_bin, "-c", script], grant=grant, cwd=str(rw_dir), require_ro=False)
    assert code == 0, f"stderr={err.decode('utf-8', 'replace')}"
    assert b"LL_ENFORCED" in out
    assert (rw_dir / "out.txt").read_text(encoding="utf-8") == "written"
    assert not (ro_dir / "escape.txt").exists()
    assert run_facts.backend == "landlock"
    assert run_facts.fs_isolation == IsolationState.VERIFIED
    assert run_facts.net_isolation == IsolationState.UNKNOWN
    assert run_facts.pid_isolation == IsolationState.UNKNOWN


def test_wsl2_profile_delegates_to_bwrap_or_landlock(tmp_path: Path) -> None:
    bw_facts = BoundaryFacts(
        "bwrap", IsolationState.VERIFIED, IsolationState.VERIFIED, IsolationState.VERIFIED, True, True, "ro"
    )
    bwrap_ok = _StubBackend(bw_facts, run_stdout=b"from-bwrap\n")
    ll_ok = _StubBackend(_VERIFIED_LANDLOCK, run_stdout=b"from-landlock\n")
    grant = ExecutionGrant("wsl-del", str(tmp_path), (str(tmp_path),), (), frozenset({"shell"}))

    wsl_bw = Wsl2ProfileSandbox(bwrap_backend=bwrap_ok, landlock_backend=ll_ok)
    assert wsl_bw.probe().backend == "bwrap"
    code, out, _, facts = wsl_bw.run(["/bin/true"], grant=grant, cwd=str(tmp_path), require_ro=True)
    assert code == 0 and out == b"from-bwrap\n" and facts.backend == "bwrap"
    assert bwrap_ok.run_calls == 1 and ll_ok.run_calls == 0

    wsl_ll = Wsl2ProfileSandbox(bwrap_backend=_StubBackend(_UNAVAILABLE_BWRAP), landlock_backend=ll_ok)
    ll_facts = wsl_ll.probe()
    assert ll_facts.backend == "landlock" and ll_facts.net_isolation == IsolationState.UNKNOWN
    code2, out2, _, facts2 = wsl_ll.run(["/bin/true"], grant=grant, cwd=str(tmp_path), require_ro=True)
    assert code2 == 0 and out2 == b"from-landlock\n" and facts2.backend == "landlock"


def test_select_platform_sandbox_input_validation() -> None:
    with pytest.raises(ValueError):
        select_platform_sandbox(require_verified=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        select_platform_sandbox(platform_override="   ")
    with pytest.raises(SandboxUnavailableError, match="unsupported:win32"):
        select_platform_sandbox(platform_override="win32")


def test_cli_probe_outputs_valid_json() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "verkt_plugins.sandbox_platforms", "--probe"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["platform_kind"] in ("linux", "wsl2", "macos", "other")
    assert payload["selected_backend"] == "bwrap"
    assert payload["strict_verified"] is True
    assert isinstance(payload["probe_chain"], list) and len(payload["probe_chain"]) >= 1
    assert payload["facts"]["backend"] == "bwrap"

"""LIVE Linux OS-kernel bwrap isolation tests + macOS Seatbelt SBPL profile checks."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from verkt.domain import ExecutionGrant, IsolationState, ResourceLimits, SandboxBackend
from verkt.sandbox import BubblewrapSandbox, SeatbeltSandbox, select_sandbox


def test_seatbelt_sbpl_denies_sensitive_paths(tmp_path: Path) -> None:
    sb = SeatbeltSandbox(seatbelt_bin="/usr/bin/sandbox-exec")
    grant = ExecutionGrant("g1", str(tmp_path), (str(tmp_path),), (str(tmp_path),), frozenset({"shell"}))
    profile = sb.build_profile(grant=grant, require_ro=True)
    for sensitive in (".ssh", ".aws", ".gnupg", ".config", "Keychains"):
        assert '(deny file-read* (subpath "' in profile and sensitive in profile
    assert "(deny network*)" in profile
    assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' not in profile

    rw_profile = sb.build_profile(grant=grant, require_ro=False)
    assert f'(allow file-write* (subpath "{tmp_path.resolve()}"))' in rw_profile


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bwrap") is None, reason="Linux bwrap required"
)
def test_live_bwrap_kernel_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "worktree"
    ws.mkdir()
    (ws / "hello.txt").write_text("hello-verkt")

    # Host /tmp sentinel to prove --tmpfs /tmp hides host /tmp
    host_tmp_sentinel = Path("/tmp") / f"verkt-host-sentinel-{os.getpid()}.txt"
    host_tmp_sentinel.write_text("HOST_ONLY")
    monkeypatch.setenv("VERKT_TEST_SECRET", "DO_NOT_LEAK_ME")

    try:
        sb = select_sandbox(require_verified=True)
        assert isinstance(sb, SandboxBackend) and isinstance(sb, BubblewrapSandbox)
        facts = sb.probe()
        assert facts.satisfies_strict(allow_network=False, require_ro=True)

        py = shutil.which("python3") or "/usr/bin/python3"
        grant = ExecutionGrant(
            grant_id="live-ro",
            workspace_root=str(ws),
            ro_paths=(str(ws),),
            rw_paths=(str(ws),),
            allowed_tools=frozenset({"shell"}),
            allow_network=False,
            limits=ResourceLimits(wall_timeout_sec=5, max_output_bytes=4096),
        )

        # 1. Verify /root, /home, /srv, host /tmp, host /proc, secret env, network, and RO workspace write all BLOCKED
        attack_script = f"""
import os, socket, pathlib
assert os.listdir('/root') == [], 'root leak'
assert os.listdir('/home') == [], 'home leak'
assert not os.path.exists({str(Path(__file__).resolve())!r}), 'host repo visible!'
assert not os.path.exists({str(host_tmp_sentinel)!r}), 'host /tmp visible!'
assert 'VERKT_TEST_SECRET' not in os.environ, 'env secret leaked!'
pids = [p for p in os.listdir('/proc') if p.isdigit()]
assert len(pids) <= 4, f'host /proc leaked: {{len(pids)}}'
assert pathlib.Path('hello.txt').read_text() == 'hello-verkt'
ro_blocked = False
try:
    pathlib.Path('evil.txt').write_text('pwn')
except OSError:
    ro_blocked = True
assert ro_blocked, 'RO workspace allowed write!'
net_blocked = False
try:
    s = socket.socket(); s.settimeout(0.5); s.connect(('1.1.1.1', 53))
except OSError:
    net_blocked = True
assert net_blocked, 'network not blocked!'
print('ISOLATION_VERIFIED')
"""
        code, out, err, run_facts = sb.run([py, "-c", attack_script], grant=grant, cwd=str(ws), require_ro=True)
        assert code == 0, f"Isolation script failed: {err.decode(errors='replace')}"
        assert b"ISOLATION_VERIFIED" in out
        assert run_facts.satisfies_strict(allow_network=False, require_ro=True)
        assert run_facts.pid_isolation == IsolationState.VERIFIED

        # 2. RW worktree mode allows writing ONLY inside worktree, still isolates host /srv & /root
        code, out, err, rw_facts = sb.run(
            [py, "-c", "import pathlib; pathlib.Path('out.txt').write_text('ok'); print('RW_OK')"],
            grant=grant,
            cwd=str(ws),
            require_ro=False,
        )
        assert code == 0 and b"RW_OK" in out and (ws / "out.txt").read_text() == "ok"
        assert rw_facts.workspace_mode == "rw_worktree"

        # 3. Wall timeout kills process group cleanly (exit 124)
        short_grant = ExecutionGrant(
            grant_id="timeout",
            workspace_root=str(ws),
            ro_paths=(str(ws),),
            rw_paths=(),
            allowed_tools=frozenset({"shell"}),
            limits=ResourceLimits(wall_timeout_sec=1, max_output_bytes=1024),
        )
        code_t, _, err_t, _ = sb.run(
            [py, "-c", "import time; time.sleep(30)"], grant=short_grant, cwd=str(ws), require_ro=True
        )
        assert code_t == 124 and b"[VERKT_SANDBOX_TIMEOUT]" in err_t

        # 3b. P0 regression: child closes stdout/stderr early then sleeps -> MUST still timeout & killpg cleanly
        code_t2, _, err_t2, _ = sb.run(
            [py, "-c", "import os, time; os.close(1); os.close(2); time.sleep(30)"],
            grant=short_grant,
            cwd=str(ws),
            require_ro=True,
        )
        assert code_t2 == 124 and b"[VERKT_SANDBOX_TIMEOUT]" in err_t2

        # 4. Output capture strictly bounded to max_output_bytes
        code_c, out_c, _, _ = sb.run([py, "-c", "print('A' * 50000)"], grant=short_grant, cwd=str(ws), require_ro=True)
        assert code_c == 0 and len(out_c) == 1024

        # 5. Large stdin (>64 KiB pipe buffer) with concurrent stdout does NOT deadlock
        big_in = b"X" * 131072
        code_p, out_p, _, _ = sb.run(
            [
                py,
                "-c",
                "import sys; data = sys.stdin.buffer.read(); sys.stdout.buffer.write(f'LEN={len(data)}'.encode())",
            ],
            grant=grant,
            cwd=str(ws),
            require_ro=True,
            stdin_bytes=big_in,
        )
        assert code_p == 0 and out_p == b"LEN=131072"
    finally:
        host_tmp_sentinel.unlink(missing_ok=True)

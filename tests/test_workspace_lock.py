"""Tests for cross-process fcntl.flock workspace locks (plugins/verkt_plugins/workspace_lock.py)."""

from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from verkt_plugins.workspace_lock import (
    AsyncWorkspaceFlock,
    LockOwnerInfo,
    WorkspaceFlock,
    WorkspaceLockError,
    WorkspaceLockTimeoutError,
    lock_path_for_workspace,
    read_lock_owner,
)

_HOLDER_SCRIPT = """
import sys
from pathlib import Path
from verkt_plugins.workspace_lock import WorkspaceFlock

ws = Path(sys.argv[1])
lock_dir = Path(sys.argv[2])
run_id = sys.argv[3]

with WorkspaceFlock(ws, lock_dir=lock_dir, run_id=run_id, timeout_sec=5.0):
    print("LOCKED", flush=True)
    sys.stdin.readline()
print("RELEASED", flush=True)
"""


def _spawn_holder(ws: Path, lock_dir: Path, run_id: str) -> subprocess.Popen[str]:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parents[1]
    extra = f"{repo_root / 'src'}:{repo_root / 'plugins'}"
    env["PYTHONPATH"] = f"{extra}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else extra
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_SCRIPT, str(ws), str(lock_dir), run_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    if line != "LOCKED":
        _, stderr = proc.communicate(timeout=5)
        raise AssertionError(f"Holder subprocess failed to acquire lock: stdout={line!r}, stderr={stderr!r}")
    return proc


def _stop_holder(proc: subprocess.Popen[str]) -> None:
    try:
        stdout, stderr = proc.communicate(input="go\n", timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise
    assert proc.returncode == 0, f"Holder exited with {proc.returncode}: stdout={stdout!r} stderr={stderr!r}"


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


def test_cross_process_flock_timeout_reports_owner_pid(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    lock_dir = tmp_path / "locks"

    proc = _spawn_holder(ws, lock_dir, "holder-run-1")
    try:
        owner = read_lock_owner(ws, lock_dir=lock_dir)
        assert isinstance(owner, LockOwnerInfo)
        assert owner.pid == proc.pid
        assert owner.run_id == "holder-run-1"
        assert owner.workspace == str(ws.resolve())
        assert owner.acquired_at_ms > 0
        assert owner.hostname

        with (
            pytest.raises(WorkspaceLockTimeoutError) as exc_info,
            WorkspaceFlock(ws, lock_dir=lock_dir, run_id="waiter-run-2", timeout_sec=0.3, poll_interval_sec=0.02),
        ):
            pass

        err = exc_info.value
        assert err.owner_pid == proc.pid
        assert err.owner_run_id == "holder-run-1"
        assert err.workspace == str(ws.resolve())
        assert err.lock_path == str(lock_path_for_workspace(ws, lock_dir=lock_dir))
        assert err.timeout_sec == pytest.approx(0.3)
        assert err.owner_info is not None
        assert err.owner_info["pid"] == proc.pid
    finally:
        _stop_holder(proc)

    assert read_lock_owner(ws, lock_dir=lock_dir) is None
    with WorkspaceFlock(ws, lock_dir=lock_dir, run_id="waiter-run-2", timeout_sec=1.0) as lock:
        assert lock.locked
        assert lock.owner is not None
        assert lock.owner.pid == os.getpid()
        assert lock.owner.run_id == "waiter-run-2"
    assert not lock.locked


async def test_async_workspace_flock_contention_and_subprocess(tmp_path: Path) -> None:
    ws = tmp_path / "ws_async"
    ws.mkdir()
    lock_dir = tmp_path / "locks"

    # 1. Two concurrent async tasks contend with strict mutual exclusion.
    active = 0
    max_active = 0
    order: list[str] = []
    first_entered = asyncio.Event()

    async def worker(name: str, hold_sec: float, wait_for_first: bool) -> None:
        nonlocal active, max_active
        if wait_for_first:
            await first_entered.wait()
        async with AsyncWorkspaceFlock(ws, lock_dir=lock_dir, run_id=name, timeout_sec=2.0, poll_interval_sec=0.01):
            active += 1
            max_active = max(max_active, active)
            order.append(f"enter:{name}")
            if not wait_for_first:
                first_entered.set()
            await asyncio.sleep(hold_sec)
            order.append(f"exit:{name}")
            active -= 1

    await asyncio.gather(worker("task-1", 0.12, False), worker("task-2", 0.02, True))
    assert max_active == 1
    assert order == ["enter:task-1", "exit:task-1", "enter:task-2", "exit:task-2"]

    # 2. Real subprocess holder causes AsyncWorkspaceFlock timeout with real owner_pid.
    proc = _spawn_holder(ws, lock_dir, "async-holder-1")
    try:
        with pytest.raises(WorkspaceLockTimeoutError) as exc_info:
            async with AsyncWorkspaceFlock(
                ws, lock_dir=lock_dir, run_id="async-waiter-2", timeout_sec=0.25, poll_interval_sec=0.02
            ):
                pass
        assert exc_info.value.owner_pid == proc.pid
        assert exc_info.value.owner_run_id == "async-holder-1"
    finally:
        _stop_holder(proc)


async def test_async_workspace_flock_cancel_no_fd_leak(tmp_path: Path) -> None:
    ws = tmp_path / "ws_cancel"
    ws.mkdir()
    lock_dir = tmp_path / "locks"

    proc = _spawn_holder(ws, lock_dir, "cancel-holder")
    try:
        fds_before = _open_fd_count()

        async def contender() -> None:
            async with AsyncWorkspaceFlock(
                ws, lock_dir=lock_dir, run_id="cancel-waiter", timeout_sec=5.0, poll_interval_sec=0.02
            ):
                await asyncio.sleep(1.0)

        task = asyncio.create_task(contender())
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        fds_after = _open_fd_count()
        assert fds_after == fds_before
    finally:
        _stop_holder(proc)


def test_lockfile_location_permissions_and_inode_preserved(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    lock_dir = tmp_path / "state_locks"
    expected_lock = lock_path_for_workspace(ws, lock_dir=lock_dir)

    with WorkspaceFlock(ws, lock_dir=lock_dir, run_id="run-a", timeout_sec=1.0) as lock:
        assert lock.lock_path == expected_lock
        assert expected_lock.parent == lock_dir.resolve()
        assert list(ws.iterdir()) == []
        assert stat.S_IMODE(lock_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(expected_lock.stat().st_mode) == 0o600
        inode_first = expected_lock.stat().st_ino

    # Release must NOT unlink the lockfile (critical flock inode invariant).
    assert expected_lock.exists()
    assert expected_lock.stat().st_ino == inode_first
    assert list(ws.iterdir()) == []
    assert read_lock_owner(ws, lock_dir=lock_dir) is None

    # Idempotent release does not fail or unlink.
    lock.release()
    assert expected_lock.exists()

    with WorkspaceFlock(ws, lock_dir=lock_dir, run_id="run-b", timeout_sec=1.0):
        assert expected_lock.stat().st_ino == inode_first


async def test_symlink_trap_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws_sym"
    ws.mkdir()
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(mode=0o700)
    decoy = tmp_path / "decoy.txt"
    decoy.write_text("do-not-touch", encoding="utf-8")

    lock_path = lock_path_for_workspace(ws, lock_dir=lock_dir)
    os.symlink(decoy, lock_path)

    with pytest.raises(WorkspaceLockError), WorkspaceFlock(ws, lock_dir=lock_dir, run_id="sym-sync", timeout_sec=0.5):
        pass

    with pytest.raises(WorkspaceLockError):
        async with AsyncWorkspaceFlock(ws, lock_dir=lock_dir, run_id="sym-async", timeout_sec=0.5):
            pass

    with pytest.raises(WorkspaceLockError):
        read_lock_owner(ws, lock_dir=lock_dir)

    assert decoy.read_text(encoding="utf-8") == "do-not-touch"

    # Symlink lock_dir itself must also fail closed.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_locks"
    os.symlink(real_dir, sym_dir)
    with pytest.raises(WorkspaceLockError), WorkspaceFlock(ws, lock_dir=sym_dir, run_id="sym-dir", timeout_sec=0.5):
        pass


def test_fail_closed_invalid_arguments(tmp_path: Path) -> None:
    ws = tmp_path / "ws_bad"
    ws.mkdir()
    lock_dir = tmp_path / "locks"

    for bad_timeout in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            WorkspaceFlock(ws, lock_dir=lock_dir, timeout_sec=bad_timeout)

    for bad_poll in (0, -0.1, float("nan"), float("inf"), False):
        with pytest.raises(ValueError):
            WorkspaceFlock(ws, lock_dir=lock_dir, poll_interval_sec=bad_poll)

    with pytest.raises(ValueError):
        WorkspaceFlock(ws, lock_dir=lock_dir, run_id="bad\x00id")

    for bad_ws in (cast(Any, ""), cast(Any, "   "), cast(Any, None), Path("bad\x00path")):
        with pytest.raises(ValueError):
            WorkspaceFlock(bad_ws, lock_dir=lock_dir)

    lock = WorkspaceFlock(ws, lock_dir=lock_dir, run_id="double-acq", timeout_sec=1.0)
    with lock, pytest.raises(WorkspaceLockError):
        lock.acquire()

"""Cross-process fcntl.flock workspace locks stored strictly outside target workspaces."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import hashlib
import json
import os
import socket
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, NoReturn, Self, cast

from verkt.domain.models import VerktError, require_pos_finite_float
from verkt.domain.security import norm_path

__all__ = [
    "AsyncWorkspaceFlock", "LockOwnerInfo", "WorkspaceFlock",
    "WorkspaceLockError", "WorkspaceLockTimeoutError", "lock_path_for_workspace", "read_lock_owner",
]
_MAX_OWNER_BYTES = 8192


class WorkspaceLockError(VerktError, RuntimeError):
    """Base fail-closed error for cross-process workspace flock operations."""


class WorkspaceLockTimeoutError(WorkspaceLockError):
    """Raised when acquiring a workspace flock exceeds timeout_sec."""

    def __init__(
        self, *, workspace: str, lock_path: str, timeout_sec: float,
        owner_pid: int | None = None, owner_run_id: str | None = None, owner_info: dict[str, Any] | None = None,
    ) -> None:
        self.workspace, self.lock_path, self.timeout_sec = workspace, lock_path, timeout_sec
        self.owner_pid, self.owner_run_id, self.owner_info = owner_pid, owner_run_id, owner_info
        super().__init__(
            f"Timed out after {timeout_sec:.3f}s waiting for workspace lock {lock_path} "
            f"(workspace={workspace!r}, owner_pid={owner_pid}, owner_run_id={owner_run_id!r})"
        )


@dataclass(frozen=True, slots=True)
class LockOwnerInfo:
    """Metadata describing the current holder of a workspace flock."""

    pid: int
    run_id: str
    workspace: str
    acquired_at_ms: int
    hostname: str

    def to_dict(self) -> dict[str, Any]:
        return {"pid": self.pid, "run_id": self.run_id, "workspace": self.workspace,
                "acquired_at_ms": self.acquired_at_ms, "hostname": self.hostname}


def _lex_path(name: str, raw: object) -> Path:
    if not isinstance(raw, (Path, str)):
        raise ValueError(f"{name} must be a Path or str, got {type(raw).__name__}")
    text = str(raw)
    if not text.strip() or "\x00" in text:
        raise ValueError(f"Invalid {name}: {raw!r}")
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(text))))


def lock_path_for_workspace(workspace: Path, *, lock_dir: Path) -> Path:
    """Compute deterministic lockfile path strictly inside lock_dir."""
    ws_resolved = norm_path(str(_lex_path("workspace", workspace)))
    return _lex_path("lock_dir", lock_dir) / f"{hashlib.sha256(str(ws_resolved).encode()).hexdigest()}.lock"


def _is_symlink(path: Path) -> bool:
    with contextlib.suppress(OSError):
        return stat.S_ISLNK(os.lstat(path).st_mode)
    return False
def _open_lockfile(lock_dir: Path, lock_path: Path) -> int:
    try:
        st = os.lstat(lock_dir)
    except FileNotFoundError:
        lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = os.lstat(lock_dir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise WorkspaceLockError(f"Refusing to use symlink or non-directory lock_dir: {lock_dir}")
    os.chmod(lock_dir, 0o700)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP or _is_symlink(lock_path):
            raise WorkspaceLockError(f"Refusing to follow symlink lockfile: {lock_path}") from exc
        raise WorkspaceLockError(f"Failed to open lockfile {lock_path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise WorkspaceLockError(f"Refusing to lock non-regular file: {lock_path}")
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd

def _try_flock_nb(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN):
            return False
        raise WorkspaceLockError(f"fcntl.flock failed: {exc}") from exc

def _write_owner_metadata(fd: int, info: LockOwnerInfo) -> None:
    payload = json.dumps(info.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    view, written = memoryview(payload), 0
    while written < len(payload):
        if (n := os.write(fd, view[written:])) <= 0:
            raise WorkspaceLockError("Short write while writing lock owner metadata")
        written += n
    os.fsync(fd)

def _read_owner_dict_from_fd(fd: int) -> dict[str, Any] | None:
    try:
        raw = os.pread(fd, _MAX_OWNER_BYTES, 0)
        parsed: object = json.loads(raw.decode("utf-8", errors="replace")) if raw.strip() else None
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else None

def _release_fd(fd: int) -> None:
    """Clear owner metadata, unlock flock, and close fd; NEVER unlink lockfile."""
    try:
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def read_lock_owner(workspace: Path, *, lock_dir: Path) -> LockOwnerInfo | None:
    """Read current lock owner metadata for workspace, or None if unlocked/missing."""
    lock_path = lock_path_for_workspace(workspace, lock_dir=lock_dir)
    try:
        fd = os.open(str(lock_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP or _is_symlink(lock_path):
            raise WorkspaceLockError(f"Refusing to follow symlink lockfile: {lock_path}") from exc
        raise WorkspaceLockError(f"Failed to read lockfile {lock_path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise WorkspaceLockError(f"Refusing to read non-regular lockfile: {lock_path}")
        data = _read_owner_dict_from_fd(fd)
    finally:
        os.close(fd)
    if data is None:
        return None
    pid, run_id, ws, acq, host = (
        data.get("pid"), data.get("run_id"), data.get("workspace"), data.get("acquired_at_ms"), data.get("hostname"),
    )
    if (type(pid) is not int or pid <= 0 or not isinstance(run_id, str) or not isinstance(ws, str)
            or not ws or type(acq) is not int or acq <= 0 or not isinstance(host, str)):
        return None
    return LockOwnerInfo(pid=pid, run_id=run_id, workspace=ws, acquired_at_ms=acq, hostname=host)


class _BaseWorkspaceFlock:
    def __init__(
        self, workspace: Path, *, lock_dir: Path, run_id: str = "",
        timeout_sec: float = 10.0, poll_interval_sec: float = 0.05,
    ) -> None:
        if not isinstance(cast(object, run_id), str) or "\x00" in run_id:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        require_pos_finite_float("timeout_sec", timeout_sec)
        require_pos_finite_float("poll_interval_sec", poll_interval_sec)
        self.workspace = norm_path(str(_lex_path("workspace", workspace)))
        self._lock_dir = _lex_path("lock_dir", lock_dir)
        self.lock_path = lock_path_for_workspace(self.workspace, lock_dir=self._lock_dir)
        self._run_id, self._timeout_sec, self._poll_interval_sec = run_id, float(timeout_sec), float(poll_interval_sec)
        self._fd: int | None = None
        self.owner: LockOwnerInfo | None = None

    @property
    def locked(self) -> bool:
        return self._fd is not None

    def _start_acquire(self) -> tuple[int, float]:
        if self._fd is not None:
            raise WorkspaceLockError(f"{type(self).__name__} is already acquired")
        return _open_lockfile(self._lock_dir, self.lock_path), time.monotonic() + self._timeout_sec

    def _finalize_acquire(self, fd: int) -> LockOwnerInfo:
        info = LockOwnerInfo(
            pid=os.getpid(), run_id=self._run_id, workspace=str(self.workspace),
            acquired_at_ms=int(time.time() * 1000), hostname=socket.gethostname(),
        )
        _write_owner_metadata(fd, info)
        self._fd, self.owner = fd, info
        return info

    def _raise_timeout(self, fd: int) -> NoReturn:
        data = _read_owner_dict_from_fd(fd)
        raw_pid, raw_run = (data.get("pid"), data.get("run_id")) if data is not None else (None, None)
        raise WorkspaceLockTimeoutError(
            workspace=str(self.workspace), lock_path=str(self.lock_path), timeout_sec=self._timeout_sec,
            owner_pid=raw_pid if type(raw_pid) is int and raw_pid > 0 else None,
            owner_run_id=raw_run if isinstance(raw_run, str) else None, owner_info=data,
        )

    def _cleanup_failed(self, fd: int, locked: bool) -> None:
        if self._fd is None:
            _release_fd(fd) if locked else os.close(fd)

    def release(self) -> None:
        if (fd := self._fd) is None:
            return
        self._fd, self.owner = None, None
        _release_fd(fd)


class WorkspaceFlock(_BaseWorkspaceFlock):
    """Synchronous cross-process workspace flock context manager."""

    def acquire(self) -> LockOwnerInfo:
        fd, deadline = self._start_acquire()
        locked = False
        try:
            while True:
                if _try_flock_nb(fd):
                    locked = True
                    return self._finalize_acquire(fd)
                if (remaining := deadline - time.monotonic()) <= 0.0:
                    self._raise_timeout(fd)
                time.sleep(min(remaining, self._poll_interval_sec))
        except BaseException:
            self._cleanup_failed(fd, locked)
            raise

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(self, et: type[BaseException] | None, ex: BaseException | None, tb: TracebackType | None) -> None:
        self.release()


class AsyncWorkspaceFlock(_BaseWorkspaceFlock):
    """Async cross-process workspace flock context manager (non-blocking event-loop polling)."""

    async def acquire(self) -> LockOwnerInfo:
        fd, deadline = self._start_acquire()
        locked = False
        try:
            while True:
                if _try_flock_nb(fd):
                    locked = True
                    return self._finalize_acquire(fd)
                if (remaining := deadline - time.monotonic()) <= 0.0:
                    self._raise_timeout(fd)
                await asyncio.sleep(min(remaining, self._poll_interval_sec))
        except BaseException:
            self._cleanup_failed(fd, locked)
            raise

    async def __aenter__(self) -> Self:
        await self.acquire()
        return self

    async def __aexit__(
        self, et: type[BaseException] | None, ex: BaseException | None, tb: TracebackType | None,
    ) -> None:
        self.release()

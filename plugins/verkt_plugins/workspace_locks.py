"""Safe topic context/state file I/O (O_NOFOLLOW, atomic writes) and per-workspace async RW locks."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import stat
import tempfile
from collections import deque
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from verkt.domain.models import require_pos_int
from verkt.domain.security import norm_path
from verkt.security.pep import is_secret_path
from verkt_plugins.host_ops import is_denied_host_path

if TYPE_CHECKING:
    from verkt_plugins.profile_topics import TopicProfile

__all__ = [
    "WorkspaceLockManager",
    "_check_no_symlink_components",
    "_lex_path",
    "_open_regular_nofollow",
    "default_topic_state_path",
    "read_context_file_safe",
    "write_topic_state_safe",
]


def _lex_path(raw: str | Path) -> Path:
    s = str(raw)
    if not s.strip() or "\x00" in s:
        raise ValueError(f"Invalid path: {raw!r}")
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(s))))


def _open_regular_nofollow(path: Path) -> int:
    """Open an existing regular file with O_NOFOLLOW; raise PermissionError on symlink or non-regular."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Refusing to follow symlink: {path}") from None
        if exc.errno == errno.ENXIO:
            raise PermissionError(f"Refusing to open non-regular file: {path}") from None
        with contextlib.suppress(OSError):
            if stat.S_ISLNK(os.lstat(path).st_mode):
                raise PermissionError(f"Refusing to follow symlink: {path}") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Refusing to open non-regular file: {path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _check_no_symlink_components(target: Path, root: Path) -> None:
    """Verify target is lexically under root and no component below root is a symlink."""
    root_real = norm_path(str(root))
    lex = _lex_path(target)
    if not lex.is_relative_to(root_real):
        raise PermissionError(f"Path {target} escapes allowed root {root_real}")
    rel_parts = lex.relative_to(root_real).parts
    cur = root_real
    for part in rel_parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            raise PermissionError(f"Symlink component rejected under {root_real}: {cur}")
    if lex.parent.exists():
        real_parent = Path(os.path.realpath(lex.parent))
        if not real_parent.is_relative_to(root_real):
            raise PermissionError(f"Canonical parent {real_parent} escapes allowed root {root_real}")
    if lex.exists():
        real_target = Path(os.path.realpath(lex))
        if not real_target.is_relative_to(root_real):
            raise PermissionError(f"Canonical path {real_target} escapes allowed root {root_real}")


def read_context_file_safe(
    path: Path,
    *,
    allowed_root: Path | None = None,
    deny_paths: Sequence[str] = (),
    max_bytes: int = 16_384,
) -> str | None:
    """Safely read a topic context file (O_NOFOLLOW, regular file, size cap, secret/deny check)."""
    require_pos_int("max_bytes", max_bytes)
    target = _lex_path(path)
    if is_secret_path(str(target), "/") or is_denied_host_path(str(target), deny_paths):
        raise PermissionError(f"Secret or denied context file path: {target}")
    if allowed_root is not None:
        _check_no_symlink_components(target, allowed_root)
    try:
        fd = _open_regular_nofollow(target)
    except FileNotFoundError:
        return None
    try:
        chunks: list[bytes] = []
        rem = max_bytes + 1
        while rem > 0 and (chunk := os.read(fd, min(16_384, rem))):
            chunks.append(chunk)
            rem -= len(chunk)
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    truncated = len(raw) > max_bytes
    text = raw[:max_bytes].decode("utf-8", errors="replace").replace("\x00", "")
    return f"{text}\n...[truncated]" if truncated else text


def write_topic_state_safe(
    path: Path,
    content: str,
    *,
    state_dir: Path,
    max_bytes: int = 16_384,
) -> None:
    """Atomically write topic STATE.md strictly inside state_dir/topics with 0o600 permissions."""
    require_pos_int("max_bytes", max_bytes)
    if not isinstance(cast(object, content), str) or "\x00" in content:
        raise ValueError("Topic state content must be a string without NUL bytes")
    encoded = content.encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"Topic state exceeds max_bytes ({len(encoded)} > {max_bytes})")
    st_root = norm_path(str(state_dir))
    topics_root = st_root / "topics"
    st_root.mkdir(parents=True, exist_ok=True)
    if topics_root.exists() and stat.S_ISLNK(os.lstat(topics_root).st_mode):
        raise PermissionError(f"Symlink topics directory rejected: {topics_root}")
    topics_root.mkdir(parents=True, exist_ok=True)
    target = _lex_path(path)
    if target == topics_root or not target.is_relative_to(topics_root):
        raise PermissionError(f"Topic state path must reside inside {topics_root}: {target}")
    _check_no_symlink_components(target, topics_root)
    if target.exists():
        lst = os.lstat(target)
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            raise PermissionError(f"Refusing to overwrite non-regular or symlink file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".topic-state-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def default_topic_state_path(profile: TopicProfile, *, state_dir: Path) -> Path:
    """Return explicit profile.state_md or default state_dir/topics/<topic_id>.STATE.md."""
    if profile.state_md is not None:
        return profile.state_md
    return norm_path(str(state_dir)) / "topics" / f"{profile.topic_id}.STATE.md"


class _RWLockState:
    __slots__ = ("readers", "writer_active", "reader_waiters", "writer_waiters")

    def __init__(self) -> None:
        self.readers: int = 0
        self.writer_active: bool = False
        self.reader_waiters: deque[asyncio.Future[None]] = deque()
        self.writer_waiters: deque[asyncio.Future[None]] = deque()


class WorkspaceLockManager:
    """Per-workspace writer-preferring async RW lock keyed by normalized workspace path."""

    def __init__(self) -> None:
        self._states: dict[str, _RWLockState] = {}

    def active_keys(self) -> tuple[str, ...]:
        return tuple(self._states.keys())

    def _cleanup_if_idle(self, key: str, st: _RWLockState) -> None:
        if (
            st.readers == 0
            and not st.writer_active
            and not st.reader_waiters
            and not st.writer_waiters
            and self._states.get(key) is st
        ):
            del self._states[key]

    def _dispatch(self, key: str, st: _RWLockState) -> None:
        if st.writer_active:
            return
        while st.writer_waiters and st.writer_waiters[0].cancelled():
            st.writer_waiters.popleft()
        if st.writer_waiters:
            if st.readers == 0:
                wf = st.writer_waiters.popleft()
                st.writer_active = True
                wf.set_result(None)
            return
        while st.reader_waiters:
            rf = st.reader_waiters.popleft()
            if not rf.cancelled():
                st.readers += 1
                rf.set_result(None)
        self._cleanup_if_idle(key, st)

    @contextlib.asynccontextmanager
    async def acquire(self, workspace: Path, *, readonly: bool) -> AsyncGenerator[None]:
        key = str(norm_path(str(workspace)))
        st = self._states.get(key)
        if st is None:
            st = _RWLockState()
            self._states[key] = st
        loop = asyncio.get_running_loop()
        if readonly:
            if not st.writer_active and not st.writer_waiters:
                st.readers += 1
            else:
                fut: asyncio.Future[None] = loop.create_future()
                st.reader_waiters.append(fut)
                try:
                    await fut
                except BaseException:
                    if fut in st.reader_waiters:
                        st.reader_waiters.remove(fut)
                    elif fut.done() and not fut.cancelled():
                        st.readers -= 1
                    self._dispatch(key, st)
                    raise
            try:
                yield
            finally:
                st.readers -= 1
                self._dispatch(key, st)
        else:
            if not st.writer_active and st.readers == 0:
                st.writer_active = True
            else:
                fut = loop.create_future()
                st.writer_waiters.append(fut)
                try:
                    await fut
                except BaseException:
                    if fut in st.writer_waiters:
                        st.writer_waiters.remove(fut)
                    elif fut.done() and not fut.cancelled():
                        st.writer_active = False
                    self._dispatch(key, st)
                    raise
            try:
                yield
            finally:
                st.writer_active = False
                self._dispatch(key, st)

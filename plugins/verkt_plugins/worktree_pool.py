"""Ephemeral detached git worktree pool with fail-closed merge, rollback, and RO .venv verification."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from verkt.domain.models import require_pos_finite_float
from verkt_plugins.review_diff import DiffBundle, collect_worktree_diff

__all__ = ["EphemeralWorktreePool", "MergeConflictError", "MergeResult", "WorktreeError", "WorktreeLease"]

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_MAX_UNTRACKED_COPY_BYTES = 16 * 1024 * 1024


class WorktreeError(RuntimeError):
    """Raised when worktree lifecycle operations fail."""


class MergeConflictError(WorktreeError):
    """Raised when a worktree cannot be merged cleanly without mutating the base repo."""


@dataclass(frozen=True, slots=True)
class WorktreeLease:
    run_id: str
    repo_root: Path
    wt_path: Path
    base_sha: str
    extra_ro_paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MergeResult:
    merged: bool
    base_sha: str
    changed_files: tuple[str, ...]
    detail: str


def _git_bin() -> str:
    return shutil.which("git") or "/usr/bin/git"


def _validate_run_id(run_id: str) -> str:
    if (
        not isinstance(cast(object, run_id), str)
        or not _RUN_ID_RE.fullmatch(run_id)
        or ".." in run_id
        or "/" in run_id
        or "\\" in run_id
    ):
        raise WorktreeError(f"Invalid run_id for worktree: {run_id!r}")
    return run_id


def _validate_sha(sha: str) -> str:
    if not isinstance(cast(object, sha), str) or not _SHA_RE.fullmatch(sha):
        raise WorktreeError(f"Invalid git SHA: {sha!r}")
    return sha


def _safe_rel_path(rel_path: str) -> Path | None:
    if not rel_path or rel_path.startswith("/") or rel_path.startswith("\\") or "\x00" in rel_path:
        return None
    p = Path(rel_path)
    if p.is_absolute() or ".." in p.parts:
        return None
    return p


def _detect_safe_venv(repo_resolved: Path) -> tuple[str, ...]:
    venv = repo_resolved / ".venv"
    try:
        st = os.lstat(venv)
    except OSError:
        return ()
    if venv.is_symlink() or not stat.S_ISDIR(st.st_mode):
        return ()
    try:
        resolved = venv.resolve(strict=True)
    except OSError:
        return ()
    if not resolved.is_relative_to(repo_resolved):
        return ()
    return (str(resolved),)


def _read_untracked_regular_bytes(wt_resolved: Path, rel_path: str) -> tuple[bytes, int] | None:
    rel = _safe_rel_path(rel_path)
    if rel is None:
        return None
    candidate = wt_resolved / rel
    try:
        lstat_res = os.lstat(candidate)
    except OSError:
        return None
    if not stat.S_ISREG(lstat_res.st_mode):
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(wt_resolved):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(candidate, flags)
    except OSError:
        return None
    try:
        fstat_res = os.fstat(fd)
        if not stat.S_ISREG(fstat_res.st_mode):
            return None
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_UNTRACKED_COPY_BYTES:
                raise MergeConflictError(f"Untracked file exceeds size limit: {rel_path}")
            chunks.append(chunk)
        return b"".join(chunks), stat.S_IMODE(fstat_res.st_mode)
    finally:
        os.close(fd)


def _verify_dst_safe(repo_resolved: Path, rel_path: str) -> Path:
    rel = _safe_rel_path(rel_path)
    if rel is None:
        raise MergeConflictError(f"Unsafe untracked file path: {rel_path!r}")
    dst = repo_resolved / rel
    cur = repo_resolved
    for part in rel.parts[:-1]:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise MergeConflictError(f"Destination parent is not a safe directory: {cur}")
    if not dst.resolve(strict=False).is_relative_to(repo_resolved):
        raise MergeConflictError(f"Destination path escapes repo_root: {rel_path!r}")
    try:
        os.lstat(dst)
    except FileNotFoundError:
        return dst
    raise MergeConflictError(f"Untracked file already exists in base repo: {rel_path}")


class EphemeralWorktreePool:
    """Manages isolated detached git worktrees with fail-closed merge and guaranteed cleanup."""

    def __init__(self, state_dir: Path, *, git_timeout_sec: float = 30.0) -> None:
        if not isinstance(cast(object, state_dir), Path) or "\x00" in str(state_dir):
            raise WorktreeError(f"Invalid state_dir: {state_dir!r}")
        require_pos_finite_float("git_timeout_sec", git_timeout_sec)
        self._state_dir = state_dir.resolve()
        self._worktrees_root = self._state_dir / "worktrees"
        self._git_timeout_sec = float(git_timeout_sec)

    def _run_git(
        self,
        args: list[str],
        *,
        cwd: Path,
        stdin_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(
                [_git_bin(), *args],
                cwd=str(cwd),
                input=stdin_bytes,
                capture_output=True,
                timeout=self._git_timeout_sec,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorktreeError(f"git {' '.join(args[:2])} failed: {exc}") from exc

    def _resolve_head_sha(self, repo_resolved: Path) -> str:
        proc = self._run_git(["rev-parse", "--verify", "HEAD"], cwd=repo_resolved)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeError(f"Failed to resolve HEAD in {repo_resolved}: {err}")
        return _validate_sha(proc.stdout.decode("utf-8", errors="replace").strip())

    def _create_sync(self, repo_root: Path, run_id: str, base_sha: str | None) -> WorktreeLease:
        safe_id = _validate_run_id(run_id)
        if not isinstance(cast(object, repo_root), Path) or "\x00" in str(repo_root):
            raise WorktreeError(f"Invalid repo_root: {repo_root!r}")
        try:
            repo_resolved = repo_root.resolve(strict=True)
        except OSError as exc:
            raise WorktreeError(f"Invalid repo_root {repo_root}: {exc}") from exc
        if not repo_resolved.is_dir():
            raise WorktreeError(f"repo_root is not a directory: {repo_resolved}")

        resolved_sha = self._resolve_head_sha(repo_resolved) if base_sha is None else _validate_sha(base_sha)
        self._worktrees_root.mkdir(parents=True, exist_ok=True)
        wt_path = self._worktrees_root / safe_id
        if not wt_path.resolve(strict=False).is_relative_to(self._worktrees_root):
            raise WorktreeError(f"Worktree path escapes pool root: {wt_path}")
        if wt_path.exists() or wt_path.is_symlink():
            raise WorktreeError(f"Worktree path already exists: {wt_path}")

        proc = self._run_git(["worktree", "add", "--detach", str(wt_path), resolved_sha], cwd=repo_resolved)
        if proc.returncode != 0:
            if wt_path.exists() and wt_path.resolve(strict=False).is_relative_to(self._worktrees_root):
                shutil.rmtree(wt_path, ignore_errors=True)
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise WorktreeError(f"git worktree add failed: {err}")

        extra_ro = _detect_safe_venv(repo_resolved)
        return WorktreeLease(
            run_id=safe_id,
            repo_root=repo_resolved,
            wt_path=wt_path.resolve(),
            base_sha=resolved_sha,
            extra_ro_paths=extra_ro,
        )

    async def create(
        self,
        repo_root: Path,
        run_id: str,
        base_sha: str | None = None,
    ) -> WorktreeLease:
        """Create a detached ephemeral worktree for run_id under state_dir/worktrees/run_id."""
        return await asyncio.to_thread(self._create_sync, repo_root, run_id, base_sha)

    async def collect_diff(self, lease: WorktreeLease, *, max_chars: int = 24_000) -> DiffBundle:
        """Collect sanitized diff bundle for the leased worktree."""
        return await collect_worktree_diff(lease.wt_path, lease.base_sha, max_chars=max_chars)

    def _merge_to_base_sync(self, lease: WorktreeLease) -> MergeResult:
        try:
            repo_resolved = lease.repo_root.resolve(strict=True)
            wt_resolved = lease.wt_path.resolve(strict=True)
        except OSError as exc:
            raise MergeConflictError(f"Invalid lease path: {exc}") from exc
        base_sha = _validate_sha(lease.base_sha)

        current_head = self._resolve_head_sha(repo_resolved)
        if current_head != base_sha:
            raise MergeConflictError(f"Base repo HEAD drifted: expected {base_sha}, got {current_head}")
        status_proc = self._run_git(["status", "--porcelain"], cwd=repo_resolved)
        if status_proc.returncode != 0:
            err = status_proc.stderr.decode("utf-8", errors="replace").strip()
            raise MergeConflictError(f"Failed to check base repo status: {err}")
        if status_proc.stdout.strip():
            raise MergeConflictError("Base repo has uncommitted changes")

        patch_proc = self._run_git(["diff", "--binary", base_sha], cwd=wt_resolved)
        if patch_proc.returncode != 0:
            err = patch_proc.stderr.decode("utf-8", errors="replace").strip()
            raise MergeConflictError(f"Failed to generate worktree patch: {err}")
        patch_bytes = patch_proc.stdout

        names_proc = self._run_git(["diff", "--name-only", "-z", base_sha], cwd=wt_resolved)
        if names_proc.returncode != 0:
            err = names_proc.stderr.decode("utf-8", errors="replace").strip()
            raise MergeConflictError(f"Failed to list changed tracked files: {err}")
        tracked_files = [p.decode("utf-8", errors="replace") for p in names_proc.stdout.split(b"\x00") if p]

        ls_proc = self._run_git(["ls-files", "--others", "--exclude-standard", "-z"], cwd=wt_resolved)
        if ls_proc.returncode != 0:
            err = ls_proc.stderr.decode("utf-8", errors="replace").strip()
            raise MergeConflictError(f"Failed to list untracked files: {err}")
        untracked_payloads: list[tuple[str, Path, bytes, int]] = []
        raw_untracked = [p.decode("utf-8", errors="replace") for p in ls_proc.stdout.split(b"\x00") if p]
        for rel in sorted(raw_untracked):
            read_res = _read_untracked_regular_bytes(wt_resolved, rel)
            if read_res is None:
                continue
            data, mode = read_res
            dst = _verify_dst_safe(repo_resolved, rel)
            untracked_payloads.append((rel, dst, data, mode))

        if not patch_bytes and not untracked_payloads:
            return MergeResult(merged=True, base_sha=base_sha, changed_files=(), detail="no changes")

        if patch_bytes:
            check_proc = self._run_git(["apply", "--check", "--binary"], cwd=repo_resolved, stdin_bytes=patch_bytes)
            if check_proc.returncode != 0:
                err = check_proc.stderr.decode("utf-8", errors="replace").strip()
                raise MergeConflictError(f"Patch check failed: {err}")
            apply_proc = self._run_git(["apply", "--binary"], cwd=repo_resolved, stdin_bytes=patch_bytes)
            if apply_proc.returncode != 0:
                err = apply_proc.stderr.decode("utf-8", errors="replace").strip()
                raise MergeConflictError(f"Patch apply failed: {err}")

        created_files: list[Path] = []
        try:
            for _rel, dst, data, mode in untracked_payloads:
                dst.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(prefix=".verkt_merge_", dir=str(dst.parent))
                fd_owned = True
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fd_owned = False
                        fh.write(data)
                    os.chmod(tmp_name, mode)
                    os.replace(tmp_name, dst)
                    created_files.append(dst)
                except BaseException:
                    if fd_owned:
                        os.close(fd)
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_name)
                    raise
        except Exception as exc:
            for created in reversed(created_files):
                created.unlink(missing_ok=True)
            if patch_bytes:
                with contextlib.suppress(WorktreeError):
                    self._run_git(["apply", "-R", "--binary"], cwd=repo_resolved, stdin_bytes=patch_bytes)
            raise MergeConflictError(f"Failed copying untracked files: {exc}") from exc

        all_changed = tuple(sorted({*tracked_files, *(rel for rel, _, _, _ in untracked_payloads)}))
        return MergeResult(
            merged=True,
            base_sha=base_sha,
            changed_files=all_changed,
            detail=f"merged {len(all_changed)} file(s)",
        )

    async def merge_to_base(self, lease: WorktreeLease) -> MergeResult:
        """Fail-closed merge of tracked + regular untracked worktree changes back to base repo."""
        return await asyncio.to_thread(self._merge_to_base_sync, lease)

    def _cleanup_sync(self, lease: WorktreeLease) -> None:
        wt_resolved = lease.wt_path.resolve(strict=False)
        if wt_resolved == self._worktrees_root or not wt_resolved.is_relative_to(self._worktrees_root):
            raise WorktreeError(f"Refusing to remove worktree outside pool root: {lease.wt_path}")

        if lease.repo_root.is_dir():
            with contextlib.suppress(WorktreeError):
                self._run_git(["worktree", "remove", "--force", str(lease.wt_path)], cwd=lease.repo_root)
            with contextlib.suppress(WorktreeError):
                self._run_git(["worktree", "prune"], cwd=lease.repo_root)

        if lease.wt_path.is_symlink():
            lease.wt_path.unlink(missing_ok=True)
        elif lease.wt_path.exists():
            shutil.rmtree(lease.wt_path, ignore_errors=False)

    async def cleanup(self, lease: WorktreeLease) -> None:
        """Idempotently remove and prune the ephemeral worktree inside state_dir/worktrees."""
        await asyncio.to_thread(self._cleanup_sync, lease)

    @contextlib.asynccontextmanager
    async def lease(
        self, repo_root: Path, run_id: str, base_sha: str | None = None,
    ) -> AsyncGenerator[WorktreeLease, None]:
        """Async context manager guaranteeing worktree cleanup on success or failure."""
        wt_lease = await self.create(repo_root, run_id, base_sha)
        try:
            yield wt_lease
        finally:
            await self.cleanup(wt_lease)

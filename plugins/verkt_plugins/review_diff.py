"""Safe worktree diff collection with O_NOFOLLOW untracked scanning and truncation markers."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from verkt.domain.models import VerktError, require_pos_int
from verkt.security.sanitizer import clean_cut_redact, sanitize_untrusted_input

__all__ = [
    "DiffBundle",
    "capture_base_sha",
    "collect_worktree_diff",
]

_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_GIT_TIMEOUT_SEC = 15.0
_MAX_UNTRACKED_FILE_BYTES = 65_536
_MAX_UNTRACKED_FILES = 64
_DEFAULT_MAX_CHARS = 24_000


@dataclass(frozen=True, slots=True)
class DiffBundle:
    diff_text: str
    total_chars: int
    truncated: bool
    changed_files: tuple[str, ...]


def _git_bin() -> str:
    return shutil.which("git") or "/usr/bin/git"


def _capture_base_sha_sync(repo_root: Path) -> str | None:
    if not isinstance(cast(object, repo_root), Path) or "\x00" in str(repo_root):
        return None
    try:
        proc = subprocess.run(
            [_git_bin(), "rev-parse", "--verify", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if _SHA_RE.fullmatch(sha) else None


async def capture_base_sha(repo_root: Path) -> str | None:
    """Capture HEAD commit SHA; returns None if repo_root is not a git repo with HEAD."""
    return await asyncio.to_thread(_capture_base_sha_sync, repo_root)


def _read_untracked_regular_text(wt_resolved: Path, rel_path: str) -> str | None:
    if not rel_path or rel_path.startswith("/") or rel_path.startswith("\\") or "\x00" in rel_path:
        return None
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts:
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
        raw = os.read(fd, _MAX_UNTRACKED_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if b"\x00" in raw:
        return None
    if len(raw) > _MAX_UNTRACKED_FILE_BYTES:
        return None
    return raw.decode("utf-8", errors="replace")


def _collect_tracked_names(git: str, worktree_path: Path, base_sha: str) -> list[str]:
    try:
        proc = subprocess.run(
            [git, "diff", "--name-only", "-z", base_sha],
            cwd=str(worktree_path),
            capture_output=True,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VerktError(f"git diff --name-only failed: {exc}") from exc
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise VerktError(f"git diff --name-only exited with {proc.returncode}: {err_msg}")
    return [p.decode("utf-8", errors="replace") for p in proc.stdout.split(b"\x00") if p]


def _format_truncation_suffix(total_chars: int, shown_chars: int, changed_files: tuple[str, ...]) -> str:
    omitted = total_chars - shown_chars
    header = (
        f"\n\n[DIFF_TRUNCATED total_chars={total_chars} shown_chars={shown_chars} "
        f"omitted_chars={omitted} — inspect full files with RO tools before APPROVE]"
    )
    if not changed_files:
        return header
    manifest = "\n".join(f"- {p}" for p in changed_files)
    return f"{header}\nChanged files ({len(changed_files)}):\n{manifest}"


def _collect_worktree_diff_sync(worktree_path: Path, base_sha: str | None, max_chars: int) -> DiffBundle:
    if not isinstance(cast(object, worktree_path), Path) or "\x00" in str(worktree_path):
        raise VerktError(f"Invalid worktree_path: {worktree_path!r}")
    require_pos_int("max_chars", max_chars)

    resolved_sha = _capture_base_sha_sync(worktree_path) if base_sha is None else base_sha
    if not isinstance(resolved_sha, str) or not _SHA_RE.fullmatch(resolved_sha):
        raise VerktError(f"Invalid base_sha for diff collection: {resolved_sha!r}")

    git = _git_bin()
    parts: list[str] = []
    changed: set[str] = set()

    try:
        diff_proc = subprocess.run(
            [git, "diff", "--no-color", resolved_sha],
            cwd=str(worktree_path),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VerktError(f"git diff failed: {exc}") from exc
    if diff_proc.returncode != 0:
        raise VerktError(f"git diff exited with {diff_proc.returncode}: {diff_proc.stderr.strip()}")
    if diff_proc.stdout.strip():
        parts.append(diff_proc.stdout)
    changed.update(_collect_tracked_names(git, worktree_path, resolved_sha))

    try:
        ls_proc = subprocess.run(
            [git, "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=str(worktree_path),
            capture_output=True,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VerktError(f"git ls-files failed: {exc}") from exc
    if ls_proc.returncode != 0:
        err_msg = ls_proc.stderr.decode("utf-8", errors="replace").strip()
        raise VerktError(f"git ls-files exited with {ls_proc.returncode}: {err_msg}")
    if ls_proc.stdout:
        wt_resolved = worktree_path.resolve()
        raw_names = [p.decode("utf-8", errors="replace") for p in ls_proc.stdout.split(b"\x00") if p]
        for rel in sorted(raw_names)[:_MAX_UNTRACKED_FILES]:
            body = _read_untracked_regular_text(wt_resolved, rel)
            if body is None:
                continue
            changed.add(rel)
            parts.append(f"diff --git a/{rel} b/{rel}\n--- /dev/null\n+++ b/{rel}\n{body}\n")

    changed_files = tuple(sorted(changed))
    combined = "\n".join(parts).strip()
    if not combined:
        return DiffBundle(diff_text="", total_chars=0, truncated=False, changed_files=changed_files)

    redacted, _ = clean_cut_redact(combined)
    sanitized = sanitize_untrusted_input(redacted)
    total_chars = len(sanitized)
    if total_chars > max_chars:
        suffix = _format_truncation_suffix(total_chars, max_chars, changed_files)
        return DiffBundle(
            diff_text=f"{sanitized[:max_chars]}{suffix}",
            total_chars=total_chars,
            truncated=True,
            changed_files=changed_files,
        )
    return DiffBundle(diff_text=sanitized, total_chars=total_chars, truncated=False, changed_files=changed_files)


async def collect_worktree_diff(
    worktree_path: Path,
    base_sha: str | None = None,
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
) -> DiffBundle:
    """Collect redacted, sanitized diff bundle (tracked + regular untracked files) since base_sha."""
    return await asyncio.to_thread(_collect_worktree_diff_sync, worktree_path, base_sha, max_chars)

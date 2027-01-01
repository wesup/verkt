"""Tests for review_diff and EphemeralWorktreePool (real git repos, fail-closed checks)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import cast

import pytest

from verkt.domain.models import VerktError
from verkt_plugins.review_diff import (
    DiffBundle,
    capture_base_sha,
    collect_worktree_diff,
)
from verkt_plugins.worktree_pool import (
    EphemeralWorktreePool,
    MergeConflictError,
    MergeResult,
    WorktreeError,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "dev@example.com")
    _git(repo, "config", "user.name", "Verkt Test")
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "initial")
    return _git(repo, "rev-parse", "--verify", "HEAD")


async def test_review_diff_capture_untracked_and_nofollow_safety(tmp_path: Path) -> None:
    non_git = tmp_path / "plain"
    non_git.mkdir()
    assert await capture_base_sha(non_git) is None

    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    assert await capture_base_sha(repo) == base_sha

    clean = await collect_worktree_diff(repo)
    assert clean == DiffBundle(diff_text="", total_chars=0, truncated=False, changed_files=())

    external = tmp_path / "outside_secret.txt"
    external.write_text("TOP_SECRET_EXTERNAL_CONTENT\n", encoding="utf-8")
    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "notes.txt").write_text("hello untracked\n", encoding="utf-8")
    (repo / "evil_link.txt").symlink_to(external)
    (repo / "binary.bin").write_bytes(b"\x00\x01\x02binary")
    (repo / "huge.txt").write_text("Z" * 70_000, encoding="utf-8")

    bundle = await collect_worktree_diff(repo, base_sha)
    assert bundle.truncated is False
    assert bundle.changed_files == ("app.py", "notes.txt")
    assert "x = 2" in bundle.diff_text
    assert "hello untracked" in bundle.diff_text
    assert "TOP_SECRET_EXTERNAL_CONTENT" not in bundle.diff_text
    assert "evil_link.txt" not in bundle.changed_files
    assert "binary.bin" not in bundle.changed_files
    assert "huge.txt" not in bundle.changed_files


async def test_review_diff_truncation_marker_and_manifest(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "big.txt").write_text("A" * 1500 + "\n", encoding="utf-8")

    limit = 200
    bundle = await collect_worktree_diff(repo, base_sha, max_chars=limit)
    assert bundle.truncated is True
    assert bundle.total_chars > limit
    assert bundle.changed_files == ("app.py", "big.txt")

    expected_marker = (
        f"[DIFF_TRUNCATED total_chars={bundle.total_chars} shown_chars={limit} "
        f"omitted_chars={bundle.total_chars - limit} — inspect full files with RO tools before APPROVE]"
    )
    assert expected_marker in bundle.diff_text
    assert "Changed files (2):" in bundle.diff_text
    assert "- app.py" in bundle.diff_text
    assert "- big.txt" in bundle.diff_text

    with pytest.raises(VerktError):
        await collect_worktree_diff(repo, "not-a-sha")
    with pytest.raises(ValueError):
        await collect_worktree_diff(repo, base_sha, max_chars=cast(int, True))


async def test_worktree_pool_full_lifecycle_merge_and_cleanup(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    base_sha = _init_repo(repo)
    pool = EphemeralWorktreePool(state_dir)

    lease = await pool.create(repo, "run-merge-1")
    assert lease.base_sha == base_sha
    assert lease.wt_path.is_dir()

    (lease.wt_path / "app.py").write_text("x = 42\n", encoding="utf-8")
    (lease.wt_path / "sub" / "added.py").parent.mkdir(parents=True, exist_ok=True)
    (lease.wt_path / "sub" / "added.py").write_text("VAL = 7\n", encoding="utf-8")
    external = tmp_path / "ext.txt"
    external.write_text("external\n", encoding="utf-8")
    (lease.wt_path / "bad_symlink.txt").symlink_to(external)

    diff = await pool.collect_diff(lease, max_chars=100)
    assert diff.truncated is True
    assert diff.changed_files == ("app.py", "sub/added.py")
    assert "[DIFF_TRUNCATED " in diff.diff_text

    res = await pool.merge_to_base(lease)
    assert isinstance(res, MergeResult)
    assert res.merged is True
    assert res.base_sha == base_sha
    assert res.changed_files == ("app.py", "sub/added.py")
    assert "2 file(s)" in res.detail
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 42\n"
    assert (repo / "sub" / "added.py").read_text(encoding="utf-8") == "VAL = 7\n"
    assert not (repo / "bad_symlink.txt").exists()

    await pool.cleanup(lease)
    await pool.cleanup(lease)  # Idempotent
    assert not lease.wt_path.exists()
    assert str(lease.wt_path) not in _git(repo, "worktree", "list", "--porcelain")


async def test_worktree_pool_rollback_on_review_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    pool = EphemeralWorktreePool(state_dir)

    wt_path_seen: Path | None = None
    with pytest.raises(RuntimeError, match="REVIEW_REJECTED"):
        async with pool.lease(repo, "run-reject-1") as lease:
            wt_path_seen = lease.wt_path
            (lease.wt_path / "app.py").write_text("x = 999\n", encoding="utf-8")
            (lease.wt_path / "scratch.txt").write_text("temp\n", encoding="utf-8")
            raise RuntimeError("REVIEW_REJECTED")

    assert wt_path_seen is not None
    assert not wt_path_seen.exists()
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (repo / "scratch.txt").exists()
    assert _git(repo, "status", "--porcelain") == ""


async def test_worktree_pool_merge_conflict_dirty_and_drifted_head(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    state_dir = tmp_path / "state"
    _init_repo(repo)
    pool = EphemeralWorktreePool(state_dir)

    # Dirty base repo -> MergeConflictError (RuntimeError), zero mutation.
    lease1 = await pool.create(repo, "run-dirty-1")
    (lease1.wt_path / "app.py").write_text("x = 10\n", encoding="utf-8")
    (repo / "app.py").write_text("x = 20\n", encoding="utf-8")
    with pytest.raises(MergeConflictError, match="uncommitted changes") as exc_info:
        await pool.merge_to_base(lease1)
    assert isinstance(exc_info.value, RuntimeError)
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 20\n"
    await pool.cleanup(lease1)

    # Drifted HEAD -> MergeConflictError, zero mutation.
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "update")
    lease2 = await pool.create(repo, "run-drift-1")
    (lease2.wt_path / "app.py").write_text("x = 30\n", encoding="utf-8")
    (repo / "other.txt").write_text("drift\n", encoding="utf-8")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-m", "drift commit")

    with pytest.raises(MergeConflictError, match="HEAD drifted"):
        await pool.merge_to_base(lease2)
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 20\n"
    await pool.cleanup(lease2)


async def test_worktree_pool_shared_venv_and_run_id_validation(tmp_path: Path) -> None:
    pool = EphemeralWorktreePool(tmp_path / "state")

    repo_bad = tmp_path / "repo_bad"
    _init_repo(repo_bad)
    (repo_bad / ".venv").symlink_to(Path("/etc"))
    lease_bad = await pool.create(repo_bad, "run-venv-bad")
    assert lease_bad.extra_ro_paths == ()
    await pool.cleanup(lease_bad)

    repo_good = tmp_path / "repo_good"
    _init_repo(repo_good)
    real_venv = repo_good / ".venv"
    real_venv.mkdir()
    lease_good = await pool.create(repo_good, "run-venv-good")
    assert lease_good.extra_ro_paths == (str(real_venv.resolve()),)
    await pool.cleanup(lease_good)

    for bad_id in ("../escape", "bad/id", "bad\\id", "", "a..b"):
        with pytest.raises(WorktreeError) as exc_info:
            await pool.create(repo_good, bad_id)
        assert isinstance(exc_info.value, RuntimeError)


async def test_worktree_pool_untracked_merge_no_double_close_and_large_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    repo = tmp_path / "repo_large"
    _init_repo(repo)
    pool = EphemeralWorktreePool(tmp_path / "state_large")

    # 1. Larger untracked file (300 KB) merges cleanly byte-for-byte
    large_data = bytes(range(256)) * 1200  # 307,200 bytes
    lease = await pool.create(repo, "run-large-1")
    (lease.wt_path / "assets").mkdir()
    (lease.wt_path / "assets" / "blob.bin").write_bytes(large_data)
    res = await pool.merge_to_base(lease)
    assert res.merged is True
    assert "assets/blob.bin" in res.changed_files
    assert (repo / "assets" / "blob.bin").read_bytes() == large_data
    await pool.cleanup(lease)

    # 2. Failure during os.replace must NOT double-close the temp file FD
    import tempfile

    repo2 = tmp_path / "repo_fail"
    _init_repo(repo2)
    lease2 = await pool.create(repo2, "run-fail-fd")
    (lease2.wt_path / "new_file.txt").write_text("hello world\n", encoding="utf-8")

    temp_fds: set[int] = set()
    temp_fd_os_closes: list[int] = []
    real_mkstemp = tempfile.mkstemp
    real_close = os.close

    def _tracking_mkstemp(
        suffix: str | None = None, prefix: str | None = None, dir: str | None = None, text: bool = False,
    ) -> tuple[int, str]:
        fd, name = real_mkstemp(suffix=suffix, prefix=prefix, dir=dir, text=text)
        temp_fds.add(fd)
        return fd, name

    def _tracking_close(fd: int) -> None:
        if fd in temp_fds:
            temp_fd_os_closes.append(fd)
        real_close(fd)

    def _boom_replace(_src: str | Path, _dst: str | Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(tempfile, "mkstemp", _tracking_mkstemp)
    monkeypatch.setattr(os, "close", _tracking_close)
    monkeypatch.setattr(os, "replace", _boom_replace)

    with pytest.raises(MergeConflictError, match="simulated replace failure"):
        await pool.merge_to_base(lease2)

    assert temp_fds, "Expected mkstemp to be called"
    assert temp_fd_os_closes == [], f"Unexpected manual os.close on fdopen-owned FD: {temp_fd_os_closes}"
    assert not (repo2 / "new_file.txt").exists()
    assert not list(repo2.glob(".verkt_merge_*"))
    await pool.cleanup(lease2)

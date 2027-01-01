"""Deterministic TTL/GC maintenance for Verkt SQLite state, blobs, and worktrees."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import sqlite3
import stat
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from verkt.storage.engine import SqliteEngine

_INT64_MAX = (1 << 63) - 1
_ACTIVE_PHASES = ("INGRESS", "ADMIT", "STEP_LOOP", "SETTLE")
_DEFAULT_TURNS_TRIGGER_SQL = (
    "CREATE TRIGGER IF NOT EXISTS trg_turns_no_delete BEFORE DELETE ON turns "
    "BEGIN SELECT RAISE(ABORT, 'turns table is append-only; deletion is forbidden'); END"
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _require_int(name: str, value: object, *, min_val: int = 0, max_val: int = _INT64_MAX) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_val or value > max_val:
        raise ValueError(f"{name} out of range [{min_val}, {max_val}]: {value}")
    return value


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_db(db: object) -> SqliteEngine:
    if not isinstance(db, SqliteEngine):
        raise TypeError(f"db must be a SqliteEngine instance, got {type(db).__name__}")
    return db


def _validate_state_dir(state_dir: Path) -> Path:
    raw = str(state_dir)
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"Invalid state_dir: {raw!r}")
    p = Path(state_dir)
    if p.is_symlink() or (p.exists() and not p.is_dir()):
        raise ValueError(f"state_dir must be a non-symlink directory: {p}")
    return p


@dataclass(frozen=True, slots=True)
class GcReport:
    """Summary of a single deterministic GC/TTL maintenance run."""

    expired_nonces_deleted: int
    expired_rules_deleted: int
    stale_worktrees_removed: int
    orphan_blobs_deleted: int
    archived_turns_deleted: int
    orphan_artifacts_deleted: int
    skipped_active_runs: int
    dry_run: bool


def _collect_active_runs_sync(conn: sqlite3.Connection, now_ms: int) -> set[str]:
    ph = ",".join("?" for _ in _ACTIVE_PHASES)
    active = {str(r[0]) for r in conn.execute(f"SELECT run_id FROM runs WHERE phase IN ({ph})", _ACTIVE_PHASES)}  # noqa: S608
    for r in conn.execute(
        "SELECT owner_run_id FROM lane_leases WHERE typeof(expires_at_ms) = 'integer' AND expires_at_ms > ?",
        (now_ms,),
    ):
        active.add(str(r[0]))
    return active


def _gc_db_defaults_sync(
    conn: sqlite3.Connection, *, now_ms: int, nonce_cutoff_ms: int, dry_run: bool,
) -> tuple[int, int, set[str]]:
    active_runs = _collect_active_runs_sync(conn, now_ms)
    if active_runs:
        ph = ",".join("?" for _ in active_runs)
        nonce_where = f"typeof(expires_at_ms) = 'integer' AND expires_at_ms < ? AND run_id NOT IN ({ph})"
        nonce_params: tuple[object, ...] = (nonce_cutoff_ms, *sorted(active_runs))
    else:
        nonce_where = "typeof(expires_at_ms) = 'integer' AND expires_at_ms < ?"
        nonce_params = (nonce_cutoff_ms,)

    rule_where = "ttl_expires_at_ms IS NOT NULL AND typeof(ttl_expires_at_ms) = 'integer' AND ttl_expires_at_ms < ?"
    if dry_run:
        n_c = int(conn.execute(f"SELECT COUNT(*) FROM mandate_nonces WHERE {nonce_where}", nonce_params).fetchone()[0])  # noqa: S608
        r_c = int(conn.execute(f"SELECT COUNT(*) FROM regression_rules WHERE {rule_where}", (now_ms,)).fetchone()[0])  # noqa: S608
        return n_c, r_c, active_runs

    cur_n = conn.execute(f"DELETE FROM mandate_nonces WHERE {nonce_where}", nonce_params)  # noqa: S608
    cur_r = conn.execute(f"DELETE FROM regression_rules WHERE {rule_where}", (now_ms,))  # noqa: S608
    return max(0, cur_n.rowcount), max(0, cur_r.rowcount), active_runs


def _prune_archived_turns_and_artifacts_sync(
    conn: sqlite3.Connection, *, now_ms: int, turns_cutoff_ms: int, dry_run: bool,
) -> tuple[int, int, list[tuple[str, str]]]:
    active_runs = _collect_active_runs_sync(conn, now_ms)
    eligible = [
        str(r[0])
        for r in conn.execute(
            "SELECT s.session_id FROM sessions s WHERE s.status = 'ARCHIVED' "
            "AND NOT EXISTS (SELECT 1 FROM runs r WHERE r.session_id = s.session_id "
            "  AND r.phase IN ('INGRESS', 'ADMIT', 'STEP_LOOP', 'SETTLE')) "
            "AND NOT EXISTS (SELECT 1 FROM lane_leases ll JOIN runs r ON r.run_id = ll.owner_run_id "
            "  WHERE r.session_id = s.session_id AND typeof(ll.expires_at_ms) = 'integer' AND ll.expires_at_ms > ?)",
            (now_ms,),
        ).fetchall()
    ]
    if not eligible:
        return 0, 0, []

    sess_ph = ",".join("?" for _ in eligible)
    turns_where = f"session_id IN ({sess_ph}) AND typeof(created_at_ms) = 'integer' AND created_at_ms < ?"
    turns_params: tuple[object, ...] = (*eligible, turns_cutoff_ms)

    if dry_run:
        t_cnt = int(conn.execute(f"SELECT COUNT(*) FROM turns WHERE {turns_where}", turns_params).fetchone()[0])  # noqa: S608
        art_sql = (
            f"SELECT COUNT(*) FROM artifacts a WHERE a.session_id IN ({sess_ph}) "  # noqa: S608
            f"AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.offload_artifact_id = a.artifact_id "
            f"  AND NOT (t.session_id IN ({sess_ph}) AND typeof(t.created_at_ms) = 'integer' AND t.created_at_ms < ?)) "
            f"AND NOT EXISTS (SELECT 1 FROM tool_receipts tr WHERE tr.offload_artifact_id = a.artifact_id) "
            f"AND NOT EXISTS (SELECT 1 FROM regression_rules rr WHERE rr.source_artifact_id = a.artifact_id)"
        )
        a_cnt = int(conn.execute(art_sql, (*eligible, *eligible, turns_cutoff_ms)).fetchone()[0])
        return t_cnt, a_cnt, []

    trig_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'trg_turns_no_delete'"
    ).fetchone()
    trigger_sql = str(trig_row[0]) if (trig_row is not None and trig_row[0]) else _DEFAULT_TURNS_TRIGGER_SQL

    conn.execute("DROP TRIGGER IF EXISTS trg_turns_no_delete")
    cur_t = conn.execute(f"DELETE FROM turns WHERE {turns_where}", turns_params)  # noqa: S608
    turns_deleted = max(0, cur_t.rowcount)
    conn.execute(trigger_sql)

    active_clause = ""
    art_params: list[object] = list(eligible)
    if active_runs:
        act_ph = ",".join("?" for _ in active_runs)
        active_clause = f" AND (a.run_id IS NULL OR a.run_id NOT IN ({act_ph}))"
        art_params.extend(sorted(active_runs))

    orphan_rows = conn.execute(
        f"SELECT a.artifact_id, a.content_sha256, a.rel_path FROM artifacts a "  # noqa: S608
        f"WHERE a.session_id IN ({sess_ph}){active_clause} "
        f"AND NOT EXISTS (SELECT 1 FROM turns t WHERE t.offload_artifact_id = a.artifact_id) "
        f"AND NOT EXISTS (SELECT 1 FROM tool_receipts tr WHERE tr.offload_artifact_id = a.artifact_id) "
        f"AND NOT EXISTS (SELECT 1 FROM regression_rules rr WHERE rr.source_artifact_id = a.artifact_id)",
        tuple(art_params),
    ).fetchall()

    pruned_blobs: list[tuple[str, str]] = []
    if orphan_rows:
        art_ids = [str(r["artifact_id"]) for r in orphan_rows]
        art_ph = ",".join("?" for _ in art_ids)
        conn.execute(f"DELETE FROM artifacts WHERE artifact_id IN ({art_ph})", tuple(art_ids))  # noqa: S608
        pruned_blobs = [(str(r["content_sha256"]), str(r["rel_path"])) for r in orphan_rows]
    return turns_deleted, len(orphan_rows), pruned_blobs


def _list_referenced_blobs_sync(conn: sqlite3.Connection) -> tuple[set[str], set[str]]:
    shas: set[str] = set()
    rels: set[str] = set()
    for row in conn.execute("SELECT content_sha256, rel_path FROM artifacts"):
        shas.add(str(row["content_sha256"]))
        rels.add(str(row["rel_path"]))
    return shas, rels


def _verify_turns_trigger_sync(conn: sqlite3.Connection) -> bool:
    q = "SELECT 1 FROM sqlite_master WHERE type = 'trigger' AND name = 'trg_turns_no_delete'"
    return conn.execute(q).fetchone() is not None


def _is_safe_child(path: Path, root_resolved: Path) -> bool:
    try:
        cur = path
        while cur != root_resolved and cur != cur.parent:
            if cur.is_symlink():
                return False
            cur = cur.parent
        return path.resolve().is_relative_to(root_resolved)
    except OSError:
        return False


def _cleanup_worktrees(worktrees_dir: Path, active_runs: set[str], *, dry_run: bool) -> int:
    if not worktrees_dir.exists() or worktrees_dir.is_symlink() or not worktrees_dir.is_dir():
        return 0
    root_res, removed = worktrees_dir.resolve(), 0
    with os.scandir(worktrees_dir) as it:
        for entry in it:
            cand = Path(entry.path)
            if (
                entry.is_symlink()
                or not entry.is_dir(follow_symlinks=False)
                or entry.name in active_runs
                or not _is_safe_child(cand, root_res)
            ):
                continue
            if not dry_run:
                shutil.rmtree(cand)
            removed += 1
    return removed


def _safe_unlink_regular(path: Path, root_res: Path, *, min_age_cutoff_ms: int | None, dry_run: bool) -> bool:
    if not _is_safe_child(path, root_res):
        return False
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or (
            min_age_cutoff_ms is not None and int(st.st_mtime * 1000) >= min_age_cutoff_ms
        ):
            return False
    finally:
        os.close(fd)
    if not dry_run:
        path.unlink()
    return True


def _cleanup_orphan_blobs(
    blobs_dir: Path, referenced_shas: set[str], referenced_rels: set[str], *,
    blob_cutoff_ms: int, pruned_artifact_blobs: Sequence[tuple[str, str]], dry_run: bool,
) -> int:
    if not blobs_dir.exists() or blobs_dir.is_symlink() or not blobs_dir.is_dir():
        return 0
    root_res = blobs_dir.resolve()
    pruned_shas = {sha for sha, _ in pruned_artifact_blobs if sha not in referenced_shas}
    pruned_rels = {rel for _, rel in pruned_artifact_blobs if rel not in referenced_rels}
    deleted = 0

    def _scan_dir(cur_dir: Path, depth: int) -> None:
        nonlocal deleted
        if depth > 2:
            return
        with os.scandir(cur_dir) as it:
            entries = list(it)
        for entry in entries:
            cand = Path(entry.path)
            if entry.is_symlink() or not _is_safe_child(cand, root_res):
                continue
            if entry.is_dir(follow_symlinks=False):
                _scan_dir(cand, depth + 1)
                if not dry_run:
                    with contextlib.suppress(OSError):
                        cand.rmdir()
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            rel_posix = cand.relative_to(blobs_dir).as_posix()
            if entry.name in referenced_shas or rel_posix in referenced_rels:
                continue
            cutoff = None if (entry.name in pruned_shas or rel_posix in pruned_rels) else blob_cutoff_ms
            if _safe_unlink_regular(cand, root_res, min_age_cutoff_ms=cutoff, dry_run=dry_run):
                deleted += 1

    _scan_dir(blobs_dir, 0)
    return deleted


async def run_gc(
    db: SqliteEngine, *, state_dir: Path, now_ms: int | None = None, nonce_grace_ms: int = 300_000,
    blob_min_age_ms: int = 600_000, prune_turns: bool = False, turns_max_age_days: int = 30, dry_run: bool = False,
) -> GcReport:
    """Run deterministic TTL/GC maintenance with active-run protection and transactional safety."""
    eng = _require_db(db)
    sdir = _validate_state_dir(state_dir)
    ts_ms = _now_ms() if now_ms is None else _require_int("now_ms", now_ms, min_val=1)
    grace = _require_int("nonce_grace_ms", nonce_grace_ms, min_val=0)
    blob_age = _require_int("blob_min_age_ms", blob_min_age_ms, min_val=0)
    max_age_days = _require_int("turns_max_age_days", turns_max_age_days, min_val=0, max_val=36500)
    do_prune_turns = _require_bool("prune_turns", prune_turns)
    is_dry_run = _require_bool("dry_run", dry_run)

    nonce_cutoff_ms, blob_cutoff_ms = max(0, ts_ms - grace), max(0, ts_ms - blob_age)
    turns_cutoff_ms = max(0, ts_ms - max_age_days * 86_400_000)

    db_runner = eng.run_read if is_dry_run else eng.run_write
    n_del, r_del, active_runs = await db_runner(
        lambda c: _gc_db_defaults_sync(c, now_ms=ts_ms, nonce_cutoff_ms=nonce_cutoff_ms, dry_run=is_dry_run)
    )
    t_del, a_del, pruned_blobs = (0, 0, [])
    if do_prune_turns:
        t_del, a_del, pruned_blobs = await db_runner(
            lambda c: _prune_archived_turns_and_artifacts_sync(
                c, now_ms=ts_ms, turns_cutoff_ms=turns_cutoff_ms, dry_run=is_dry_run
            )
        )
    ref_shas, ref_rels = await eng.run_read(_list_referenced_blobs_sync)
    stale_wt = await asyncio.to_thread(_cleanup_worktrees, sdir / "worktrees", active_runs, dry_run=is_dry_run)
    orphan_blobs = await asyncio.to_thread(
        _cleanup_orphan_blobs, sdir / "blobs", ref_shas, ref_rels,
        blob_cutoff_ms=blob_cutoff_ms, pruned_artifact_blobs=pruned_blobs, dry_run=is_dry_run,
    )
    if not await eng.run_read(_verify_turns_trigger_sync):
        raise RuntimeError("Invariant violated: trg_turns_no_delete is missing after GC")
    return GcReport(n_del, r_del, stale_wt, orphan_blobs, t_del, a_del, len(active_runs), is_dry_run)


def _validate_db_path(raw: str) -> Path:
    p = Path(raw)
    if not raw.strip() or "\x00" in raw or p.is_symlink() or p.is_dir() or not p.parent.is_dir():
        raise ValueError(f"Invalid --db path: {raw!r}")
    return p


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verkt gc", description="Run deterministic Verkt TTL/GC maintenance")
    for flag in ("--db", "--state-dir"):
        p.add_argument(flag, required=True)
    for flag, default in (("--turns-max-age-days", 30), ("--nonce-grace-ms", 300_000), ("--blob-min-age-ms", 600_000)):
        p.add_argument(flag, type=int, default=default)
    p.add_argument("--prune-turns", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true", dest="as_json")
    return p


async def _run_cli(args: argparse.Namespace) -> int:
    eng = SqliteEngine(_validate_db_path(args.db))
    try:
        await eng.migrate()
        r = await run_gc(
            eng, state_dir=Path(args.state_dir), nonce_grace_ms=args.nonce_grace_ms,
            blob_min_age_ms=args.blob_min_age_ms, prune_turns=args.prune_turns,
            turns_max_age_days=args.turns_max_age_days, dry_run=args.dry_run,
        )
        if args.as_json:
            print(json.dumps(asdict(r), ensure_ascii=False))
        else:
            print(
                f"gc dry_run={r.dry_run} nonces={r.expired_nonces_deleted} rules={r.expired_rules_deleted} "
                f"worktrees={r.stale_worktrees_removed} blobs={r.orphan_blobs_deleted} "
                f"turns={r.archived_turns_deleted} artifacts={r.orphan_artifacts_deleted} "
                f"active_skipped={r.skipped_active_runs}"
            )
        return 0
    finally:
        await eng.close()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    try:
        return asyncio.run(_run_cli(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

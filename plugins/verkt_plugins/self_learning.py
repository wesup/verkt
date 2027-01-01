"""Closed-loop 0-LLM self-learning harvester for TTL-bounded regression rules."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import sqlite3
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from verkt.storage.engine import SqliteEngine

RuleKind = Literal["ast_gate", "pep_policy", "eval_case"]
HarvestStatus = Literal["RUNNING", "DONE", "FAILED", "ABORTED"]

_MAX_INT64 = (1 << 63) - 1
_MS_PER_DAY = 86_400_000
_MAX_TTL_DAYS = 3650
_MAX_DETAIL_LEN = 512

_REASON_TO_KIND: dict[str, RuleKind] = {
    "STOP_GATE_REJECTED": "ast_gate",
    "REVIEW_REJECTED": "eval_case",
    "DOOM_LOOP_TRIPPED": "pep_policy",
}
_HARVEST_RUNS_DDL = (
    "CREATE TABLE IF NOT EXISTS harvest_runs ("
    "harvest_id TEXT PRIMARY KEY, "
    "status TEXT NOT NULL CHECK (status IN ('RUNNING', 'DONE', 'FAILED', 'ABORTED')), "
    "scanned_runs INTEGER NOT NULL DEFAULT 0 CHECK (scanned_runs >= 0), "
    "rules_upserted INTEGER NOT NULL DEFAULT 0 CHECK (rules_upserted >= 0), "
    "verified_done INTEGER NOT NULL DEFAULT 0 CHECK (verified_done IN (0, 1)), "
    "started_at_ms INTEGER NOT NULL CHECK (started_at_ms > 0), "
    "finished_at_ms INTEGER CHECK (finished_at_ms IS NULL OR finished_at_ms >= started_at_ms), "
    "error_detail TEXT) STRICT",
    "CREATE INDEX IF NOT EXISTS idx_harvest_runs_started ON harvest_runs(started_at_ms DESC, harvest_id)",
)
_SELECT_FAILED_RUNS_SQL = (
    "SELECT run_id, error_code, error_detail, started_at_ms FROM runs "
    "WHERE phase = 'FAILED' AND error_code IN ('STOP_GATE_REJECTED', 'REVIEW_REJECTED', 'DOOM_LOOP_TRIPPED') "
    "ORDER BY started_at_ms DESC, run_id ASC"
)
_SELECT_DOOM_EVENTS_SQL = (
    "SELECT run_id, event_type, detail_json, created_at_ms FROM security_events "
    "WHERE event_type = 'DOOM_LOOP_TRIPPED' ORDER BY created_at_ms DESC, event_id ASC"
)


@dataclass(frozen=True, slots=True)
class HarvestReport:
    harvest_id: str
    status: HarvestStatus
    verified_done: bool
    scanned_runs: int
    rules_upserted: int
    expired_disabled: int
    error_detail: str | None = None


@dataclass(frozen=True, slots=True)
class _CandidateRule:
    rule_kind: RuleKind
    rule_fingerprint: str
    rule_spec_json: str
    ttl_expires_at_ms: int


def _now_ms() -> int:
    return max(1, int(time.time() * 1000))


def _require_db(val: object) -> SqliteEngine:
    if not isinstance(val, SqliteEngine):
        raise TypeError(f"db must be a SqliteEngine, got {type(val).__name__}")
    return val


def _require_pos_int64(name: str, val: object) -> int:
    if type(val) is not int or val <= 0 or val > _MAX_INT64:
        raise ValueError(f"{name} must be a strictly positive int64, got {val!r}")
    return val


def _build_candidate(
    run_id: str, reason: str, raw_detail: str | None, *, harvest_id: str, ttl_expires_at_ms: int
) -> _CandidateRule | None:
    rule_kind = _REASON_TO_KIND.get(reason)
    if rule_kind is None:
        return None
    pattern = " ".join((raw_detail or "").replace("\x00", "").split())[:_MAX_DETAIL_LEN] or reason
    fp_payload = json.dumps([rule_kind, reason, pattern], separators=(",", ":"), ensure_ascii=False)
    fingerprint = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()
    spec_json = json.dumps(
        {"version": 1, "reason": reason, "pattern": pattern, "source_run_id": run_id, "harvest_id": harvest_id},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    )
    return _CandidateRule(rule_kind, fingerprint, spec_json, ttl_expires_at_ms)


def _validate_staged_rows(rows: Sequence[sqlite3.Row], *, now_ms: int) -> None:
    for row in rows:
        if not str(row["rule_fingerprint"]).strip():
            raise ValueError(f"Staged rule {row['rule_id']} has empty fingerprint")
        parsed: object = json.loads(str(row["rule_spec_json"]))
        if not isinstance(parsed, dict) or not parsed:
            raise ValueError(f"Staged rule {row['rule_id']} has invalid rule_spec_json")
        ttl = row["ttl_expires_at_ms"]
        if type(ttl) is not int or ttl <= now_ms:
            raise ValueError(f"Staged rule {row['rule_id']} has non-future ttl_expires_at_ms={ttl!r}")
        if int(row["enabled"]) != 0:
            raise ValueError(f"Staged rule {row['rule_id']} must remain disabled until terminal commit")


def _stage_one_sync(
    conn: sqlite3.Connection, cand: _CandidateRule, ts_ms: int
) -> tuple[str | None, tuple[str, int] | None]:
    existing = conn.execute(
        "SELECT rule_id, enabled FROM regression_rules WHERE rule_fingerprint = ?", (cand.rule_fingerprint,)
    ).fetchone()
    if existing is None:
        rid = uuid.uuid4().hex
        conn.execute(
            "INSERT INTO regression_rules "
            "(rule_id, source_artifact_id, rule_kind, rule_fingerprint, rule_spec_json, "
            "hit_count, ttl_expires_at_ms, enabled, created_at_ms) VALUES (?, NULL, ?, ?, ?, 0, ?, 0, ?)",
            (rid, cand.rule_kind, cand.rule_fingerprint, cand.rule_spec_json, cand.ttl_expires_at_ms, ts_ms),
        )
        return rid, None
    rid = str(existing["rule_id"])
    if int(existing["enabled"]) == 0:
        conn.execute(
            "UPDATE regression_rules SET rule_spec_json = ?, ttl_expires_at_ms = ? WHERE rule_id = ?",
            (cand.rule_spec_json, cand.ttl_expires_at_ms, rid),
        )
        return rid, None
    return None, (rid, cand.ttl_expires_at_ms)


def _commit_harvest_sync(
    conn: sqlite3.Connection,
    harvest_id: str,
    staged_ids: Sequence[str],
    refresh_active: Sequence[tuple[str, int]],
    scanned_count: int,
    ts_ms: int,
) -> None:
    if staged_ids:
        ph = ",".join("?" for _ in staged_ids)
        conn.execute(f"UPDATE regression_rules SET enabled = 1 WHERE rule_id IN ({ph})", tuple(staged_ids))  # noqa: S608
    for rid, new_ttl in refresh_active:
        conn.execute(
            "UPDATE regression_rules SET ttl_expires_at_ms = max(coalesce(ttl_expires_at_ms, 0), ?) "
            "WHERE rule_id = ? AND enabled = 1",
            (new_ttl, rid),
        )
    conn.execute(
        "UPDATE harvest_runs SET status = 'DONE', verified_done = 1, scanned_runs = ?, "
        "rules_upserted = ?, finished_at_ms = ?, error_detail = NULL WHERE harvest_id = ?",
        (scanned_count, len(staged_ids) + len(refresh_active), max(ts_ms, _now_ms()), harvest_id),
    )


async def ensure_harvest_schema(db: SqliteEngine) -> None:
    """Create the additive harvest_runs table on the shared SqliteEngine."""
    eng = _require_db(db)
    await eng.run_write(lambda conn: [conn.execute(stmt) for stmt in _HARVEST_RUNS_DDL])


async def _mark_harvest_incomplete(
    db: SqliteEngine, harvest_id: str, *, status: Literal["FAILED", "ABORTED"],
    started_at_ms: int, scanned_runs: int, error_detail: str,
) -> None:
    fin = max(started_at_ms, _now_ms())
    await db.run_write(
        lambda c: c.execute(
            "UPDATE harvest_runs SET status = ?, verified_done = 0, scanned_runs = ?, "
            "rules_upserted = 0, finished_at_ms = ?, error_detail = ? WHERE harvest_id = ?",
            (status, scanned_runs, fin, error_detail[:_MAX_DETAIL_LEN], harvest_id),
        )
    )


async def _collect_failures(db: SqliteEngine) -> list[tuple[str, str, str | None]]:
    def _read(conn: sqlite3.Connection) -> list[tuple[str, str, str | None]]:
        out: list[tuple[str, str, str | None]] = []
        seen: set[tuple[str, str]] = set()
        for r in conn.execute(_SELECT_FAILED_RUNS_SQL).fetchall():
            key = (str(r["run_id"]), str(r["error_code"]))
            seen.add(key)
            out.append((key[0], key[1], None if r["error_detail"] is None else str(r["error_detail"])))
        for ev in conn.execute(_SELECT_DOOM_EVENTS_SQL).fetchall():
            key = ("" if ev["run_id"] is None else str(ev["run_id"]), str(ev["event_type"]))
            if key not in seen:
                seen.add(key)
                out.append((key[0], key[1], str(ev["detail_json"])))
        return out

    return await db.run_read(_read)


async def harvest_failures(
    db: SqliteEngine,
    *,
    now_ms: int | None = None,
    ttl_days: int = 14,
    abort_hook: Callable[[int], None] | None = None,
) -> HarvestReport:
    """Deterministically harvest failed runs/events into TTL-bounded regression rules."""
    eng = _require_db(db)
    ts_ms = _now_ms() if now_ms is None else _require_pos_int64("now_ms", now_ms)
    ttl_d = _require_pos_int64("ttl_days", ttl_days)
    if ttl_d > _MAX_TTL_DAYS:
        raise ValueError(f"ttl_days must be <= {_MAX_TTL_DAYS}, got {ttl_d}")
    if abort_hook is not None and not callable(abort_hook):
        raise TypeError("abort_hook must be callable or None")
    ttl_expires_at_ms = ts_ms + ttl_d * _MS_PER_DAY
    if ttl_expires_at_ms > _MAX_INT64:
        raise ValueError("ttl_expires_at_ms overflows int64")

    await ensure_harvest_schema(eng)
    harvest_id = uuid.uuid4().hex

    def _init_harvest(conn: sqlite3.Connection) -> int:
        cur = conn.execute(
            "UPDATE regression_rules SET enabled = 0 "
            "WHERE enabled = 1 AND ttl_expires_at_ms IS NOT NULL AND ttl_expires_at_ms <= ?",
            (ts_ms,),
        )
        conn.execute(
            "INSERT INTO harvest_runs (harvest_id, status, scanned_runs, rules_upserted, verified_done, started_at_ms) "
            "VALUES (?, 'RUNNING', 0, 0, 0, ?)",
            (harvest_id, ts_ms),
        )
        return cur.rowcount

    expired_disabled = await eng.run_write(_init_harvest)
    scanned_count = 0

    try:
        failures = await _collect_failures(eng)
        staged_ids: list[str] = []
        refresh_active: list[tuple[str, int]] = []
        seen_fps: set[str] = set()

        for idx, (run_id, reason, detail) in enumerate(failures):
            if abort_hook is not None:
                abort_hook(idx)
            scanned_count += 1
            cand = _build_candidate(run_id, reason, detail, harvest_id=harvest_id, ttl_expires_at_ms=ttl_expires_at_ms)
            if cand is None or cand.rule_fingerprint in seen_fps:
                continue
            seen_fps.add(cand.rule_fingerprint)
            staged_id, refresh_pair = await eng.run_write(lambda c, item=cand: _stage_one_sync(c, item, ts_ms))
            if staged_id is not None:
                staged_ids.append(staged_id)
            elif refresh_pair is not None:
                refresh_active.append(refresh_pair)

        if staged_ids:
            ph = ",".join("?" for _ in staged_ids)
            staged_rows = await eng.run_read(
                lambda c: c.execute(
                    f"SELECT rule_id, rule_fingerprint, rule_spec_json, ttl_expires_at_ms, enabled "  # noqa: S608
                    f"FROM regression_rules WHERE rule_id IN ({ph})",
                    tuple(staged_ids),
                ).fetchall()
            )
            if len(staged_rows) != len(staged_ids):
                raise RuntimeError("Staged rule count mismatch before terminal commit")
            _validate_staged_rows(staged_rows, now_ms=ts_ms)

        await eng.run_write(
            lambda c: _commit_harvest_sync(c, harvest_id, staged_ids, refresh_active, scanned_count, ts_ms)
        )
        return HarvestReport(
            harvest_id, "DONE", True, scanned_count, len(staged_ids) + len(refresh_active), expired_disabled
        )
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await asyncio.shield(
                _mark_harvest_incomplete(
                    eng, harvest_id, status="ABORTED", started_at_ms=ts_ms,
                    scanned_runs=scanned_count, error_detail="harvest cancelled before terminal commit",
                )
            )
        raise
    except BaseException as exc:
        await _mark_harvest_incomplete(
            eng, harvest_id, status="FAILED", started_at_ms=ts_ms,
            scanned_runs=scanned_count, error_detail=f"{type(exc).__name__}: {exc}",
        )
        raise


async def list_active_regression_rules(db: SqliteEngine, *, now_ms: int | None = None) -> list[dict[str, Any]]:
    """Return ONLY enabled, non-expired regression rules with valid specs."""
    eng = _require_db(db)
    ts_ms = _now_ms() if now_ms is None else _require_pos_int64("now_ms", now_ms)
    rows = await eng.run_read(
        lambda c: c.execute(
            "SELECT rule_id, rule_kind, rule_fingerprint, rule_spec_json, hit_count, "
            "ttl_expires_at_ms, enabled, created_at_ms FROM regression_rules "
            "WHERE enabled = 1 AND ttl_expires_at_ms IS NOT NULL AND ttl_expires_at_ms > ? "
            "ORDER BY created_at_ms DESC, rule_id ASC",
            (ts_ms,),
        ).fetchall()
    )
    out: list[dict[str, Any]] = []
    for row in rows:
        parsed: object = json.loads(str(row["rule_spec_json"]))
        if isinstance(parsed, dict) and parsed:
            out.append({
                "rule_id": str(row["rule_id"]), "rule_kind": str(row["rule_kind"]),
                "rule_fingerprint": str(row["rule_fingerprint"]), "rule_spec": parsed,
                "hit_count": int(row["hit_count"]), "ttl_expires_at_ms": int(row["ttl_expires_at_ms"]),
                "enabled": int(row["enabled"]), "created_at_ms": int(row["created_at_ms"]),
            })
    return out


def _validate_db_path(raw: str) -> Path:
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"Invalid --db path: {raw!r}")
    p = Path(raw)
    if p.is_symlink() or p.is_dir() or not p.parent.is_dir():
        raise ValueError(f"Invalid --db path (must be a non-symlink file in an existing dir): {raw}")
    return p


async def _run_cli(args: argparse.Namespace) -> int:
    db = SqliteEngine(_validate_db_path(args.db))
    try:
        await db.migrate()
        report = await harvest_failures(db, ttl_days=args.ttl_days)
    finally:
        await db.close()
    if args.as_json:
        print(json.dumps(asdict(report), ensure_ascii=False))
    else:
        print(
            f"harvest_id={report.harvest_id} status={report.status} "
            f"scanned={report.scanned_runs} upserted={report.rules_upserted} expired={report.expired_disabled}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "harvest":
        raw = raw[1:]
    p = argparse.ArgumentParser(prog="verkt harvest", description="Harvest failed runs into regression rules")
    p.add_argument("--db", required=True, help="Path to verkt SQLite database")
    p.add_argument("--ttl-days", type=int, default=14, help="Rule TTL in days (default: 14)")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    try:
        args = p.parse_args(raw)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    try:
        return asyncio.run(_run_cli(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

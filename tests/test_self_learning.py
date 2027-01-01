"""Tests for Wave C4-A self-learning regression_rules harvester."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from verkt.storage.engine import SqliteEngine
from verkt_plugins.self_learning import (
    HarvestReport,
    ensure_harvest_schema,
    harvest_failures,
    list_active_regression_rules,
    main,
)

BASE_MS = 1_798_675_200_000  # 2027-01-01T00:00:00Z
DAY_MS = 86_400_000


async def _init_db(db_path: Path) -> SqliteEngine:
    db = SqliteEngine(db_path)
    await db.migrate()
    return db


async def _seed_session_and_runs(
    db: SqliteEngine,
    runs: list[tuple[str, str, str, str, int]],
    events: list[tuple[str, str, str, int]] | None = None,
) -> None:
    def _op(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO sessions "
            "(session_id, lane_key, channel_id, workspace_root, model_profile, status, created_at_ms, updated_at_ms) "
            "VALUES ('sess-1', 'lane-1', 'cli', '/tmp/ws', 'frontier', 'ACTIVE', ?, ?)",
            (BASE_MS, BASE_MS),
        )
        for run_id, phase, error_code, error_detail, started_at_ms in runs:
            conn.execute(
                "INSERT INTO runs "
                "(run_id, root_run_id, parent_run_id, session_id, role, grant_json, grant_sha256, "
                "phase, taint_level, budget_usd_limit, budget_tokens_limit, max_steps, "
                "started_at_ms, finished_at_ms, error_code, error_detail) "
                "VALUES (?, ?, NULL, 'sess-1', 'primary', '{}', 'deadbeef', ?, 'TRUSTED_USER', "
                "5.0, 100000, 10, ?, ?, ?, ?)",
                (run_id, run_id, phase, started_at_ms, started_at_ms + 500, error_code, error_detail),
            )
        for run_id, event_type, detail_json, created_at_ms in events or []:
            conn.execute(
                "INSERT INTO security_events (run_id, session_id, event_type, detail_json, created_at_ms) "
                "VALUES (?, 'sess-1', ?, ?, ?)",
                (run_id, event_type, detail_json, created_at_ms),
            )

    await db.run_write(_op)


@pytest.mark.asyncio
async def test_harvest_failures_extracts_all_failure_classes(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "verkt.db")
    try:
        await _seed_session_and_runs(
            db,
            runs=[
                ("run-1", "FAILED", "STOP_GATE_REJECTED", "bare except in handler.py", BASE_MS + 10),
                ("run-2", "FAILED", "REVIEW_REJECTED", "missing null check on timeout", BASE_MS + 20),
                ("run-3", "FAILED", "DOOM_LOOP_TRIPPED", "repeated failing shell command", BASE_MS + 30),
                ("run-4", "FAILED", "UNRELATED_ERROR", "ignored error code", BASE_MS + 40),
                ("run-5", "COMPLETED", "", "", BASE_MS + 50),
            ],
            events=[
                ("run-5", "DOOM_LOOP_TRIPPED", json.dumps({"tool": "file", "repeat": 4}), BASE_MS + 55),
            ],
        )

        report = await harvest_failures(db, now_ms=BASE_MS + 1000, ttl_days=14)
        assert isinstance(report, HarvestReport)
        assert report.status == "DONE"
        assert report.verified_done is True
        assert report.scanned_runs == 4
        assert report.rules_upserted == 4
        assert report.expired_disabled == 0
        assert report.error_detail is None

        active = await list_active_regression_rules(db, now_ms=BASE_MS + 1000)
        assert len(active) == 4
        assert {r["rule_kind"] for r in active} == {"ast_gate", "eval_case", "pep_policy"}
        assert all(r["enabled"] == 1 for r in active)
        assert all(r["ttl_expires_at_ms"] == BASE_MS + 1000 + 14 * DAY_MS for r in active)

        hr = await db.run_read(
            lambda c: c.execute(
                "SELECT status, verified_done, scanned_runs, rules_upserted FROM harvest_runs WHERE harvest_id = ?",
                (report.harvest_id,),
            ).fetchone()
        )
        assert hr is not None
        assert hr["status"] == "DONE"
        assert hr["verified_done"] == 1
        assert hr["scanned_runs"] == 4
        assert hr["rules_upserted"] == 4
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_anti_false_compiled_on_mid_harvest_abort_and_cancel(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "verkt.db")
    try:
        await _seed_session_and_runs(
            db,
            runs=[
                ("run-a1", "FAILED", "STOP_GATE_REJECTED", "eval() forbidden", BASE_MS + 10),
                ("run-a2", "FAILED", "REVIEW_REJECTED", "skipped assertion in test", BASE_MS + 20),
            ],
        )

        def _abort_on_second(idx: int) -> None:
            if idx == 1:
                raise RuntimeError("mid-harvest abort")

        with pytest.raises(RuntimeError, match="mid-harvest abort"):
            await harvest_failures(db, now_ms=BASE_MS + 2000, ttl_days=14, abort_hook=_abort_on_second)

        hr = await db.run_read(
            lambda c: c.execute("SELECT status, verified_done, error_detail FROM harvest_runs").fetchone()
        )
        assert hr is not None
        assert hr["status"] in ("ABORTED", "FAILED")
        assert hr["verified_done"] == 0
        assert "mid-harvest abort" in str(hr["error_detail"])

        # Zero staged rules may be enabled!
        assert await list_active_regression_rules(db, now_ms=BASE_MS + 2000) == []
        all_rules = await db.run_read(lambda c: c.execute("SELECT enabled FROM regression_rules").fetchall())
        assert all(int(r["enabled"]) == 0 for r in all_rules)

        # Also verify asyncio.CancelledError marks ABORTED and re-raises
        def _cancel_hook(_idx: int) -> None:
            raise asyncio.CancelledError()

        with pytest.raises(asyncio.CancelledError):
            await harvest_failures(db, now_ms=BASE_MS + 3000, ttl_days=14, abort_hook=_cancel_hook)

        rows = await db.run_read(
            lambda c: c.execute("SELECT status, verified_done FROM harvest_runs ORDER BY started_at_ms DESC").fetchall()
        )
        assert rows[0]["status"] == "ABORTED"
        assert rows[0]["verified_done"] == 0
        assert await list_active_regression_rules(db, now_ms=BASE_MS + 3000) == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_expired_rules_disabled_and_excluded(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "verkt.db")
    try:
        await ensure_harvest_schema(db)
        await _seed_session_and_runs(
            db,
            runs=[("run-exp", "FAILED", "STOP_GATE_REJECTED", "lenient=True detected", BASE_MS + 10)],
        )
        await harvest_failures(db, now_ms=BASE_MS + 1000, ttl_days=1)

        # Active before expiry
        assert len(await list_active_regression_rules(db, now_ms=BASE_MS + 1000 + DAY_MS - 1)) == 1
        # Excluded at exact expiry boundary
        assert await list_active_regression_rules(db, now_ms=BASE_MS + 1000 + DAY_MS) == []

        # Next harvest at expired time disables the expired rule in DB
        # Insert a new non-expired run? No, even with no new runs, expired rule is disabled.
        await db.run_write(
            lambda c: c.execute(
                "INSERT INTO regression_rules "
                "(rule_id, source_artifact_id, rule_kind, rule_fingerprint, rule_spec_json, "
                "hit_count, ttl_expires_at_ms, enabled, created_at_ms) "
                "VALUES ('old-1', NULL, 'ast_gate', 'fp-old-1', '{\"pattern\":\"x\"}', 0, ?, 1, ?)",
                (BASE_MS + 500, BASE_MS + 100),
            )
        )
        report = await harvest_failures(db, now_ms=BASE_MS + 1000 + DAY_MS, ttl_days=14)
        assert report.expired_disabled >= 1
        old_row = await db.run_read(
            lambda c: c.execute("SELECT enabled FROM regression_rules WHERE rule_id = 'old-1'").fetchone()
        )
        assert old_row is not None
        assert int(old_row["enabled"]) == 0
    finally:
        await db.close()


def test_cli_main_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "verkt.db"

    async def _seed() -> None:
        db = await _init_db(db_path)
        try:
            await _seed_session_and_runs(
                db,
                runs=[("run-cli-1", "FAILED", "REVIEW_REJECTED", "missing e2e test", BASE_MS + 10)],
            )
        finally:
            await db.close()

    asyncio.run(_seed())

    rc = main(["--db", str(db_path), "--ttl-days", "14", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "DONE"
    assert out["verified_done"] is True
    assert out["scanned_runs"] == 1
    assert out["rules_upserted"] == 1


@pytest.mark.asyncio
async def test_fail_closed_invalid_inputs(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "verkt.db")
    try:
        with pytest.raises(ValueError):
            await harvest_failures(db, ttl_days=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await harvest_failures(db, ttl_days=0)
        with pytest.raises(ValueError):
            await harvest_failures(db, now_ms=-1)
        with pytest.raises(ValueError):
            await list_active_regression_rules(db, now_ms=False)  # type: ignore[arg-type]
    finally:
        await db.close()

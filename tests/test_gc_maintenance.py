"""Tests for plugins/verkt_plugins/gc_maintenance.py (real SQLite + real blobs/worktrees)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from verkt.storage.engine import SqliteEngine
from verkt_plugins.gc_maintenance import main as gc_main
from verkt_plugins.gc_maintenance import run_gc

SCHEMA_SQL = Path(__file__).resolve().parents[1] / "docs" / "schema.sql"


async def _init_db(db_path: Path) -> SqliteEngine:
    db = SqliteEngine(db_path)
    sql = SCHEMA_SQL.read_text(encoding="utf-8")
    await db.run_read(lambda c: c.executescript(sql))
    return db


def _touch_mtime_ms(path: Path, mtime_ms: int) -> None:
    sec = mtime_ms / 1000.0
    os.utime(path, (sec, sec))


async def _seed_session_run(
    db: SqliteEngine,
    *,
    session_id: str,
    status: str,
    run_id: str,
    phase: str,
    ts_ms: int,
) -> None:
    def _op(c: sqlite3.Connection) -> None:
        c.execute(
            "INSERT OR IGNORE INTO sessions(session_id,lane_key,channel_id,workspace_root,"
            "model_profile,status,compaction_epoch,turn_count,created_at_ms,updated_at_ms) "
            "VALUES (?,?,?,'/tmp/ws','frontier',?,0,0,?,?)",
            (session_id, f"lane:{session_id}", "tg:1", status, ts_ms, ts_ms),
        )
        c.execute(
            "INSERT OR IGNORE INTO runs(run_id,root_run_id,parent_run_id,session_id,role,grant_json,"
            "grant_sha256,phase,taint_level,budget_usd_limit,budget_tokens_limit,max_steps,started_at_ms) "
            "VALUES (?,?,NULL,?,'primary','{}','sha',?,'TRUSTED_USER',10.0,100000,20,?)",
            (run_id, run_id, session_id, phase, ts_ms),
        )

    await db.run_write(_op)


async def test_default_gc_prunes_stale_and_preserves_active(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "gc.db")
    state_dir = tmp_path / "state"
    blobs_dir = state_dir / "blobs"
    wt_dir = state_dir / "worktrees"
    blobs_dir.mkdir(parents=True)
    wt_dir.mkdir(parents=True)
    now_ms = 1_800_000_000_000

    try:
        await _seed_session_run(
            db, session_id="s_done", status="ACTIVE", run_id="r_done", phase="COMPLETED", ts_ms=now_ms - 10_000_000
        )
        await _seed_session_run(
            db, session_id="s_act", status="ACTIVE", run_id="r_act", phase="STEP_LOOP", ts_ms=now_ms - 1_000
        )
        await _seed_session_run(
            db, session_id="s_lease", status="ACTIVE", run_id="r_lease", phase="COMPLETED", ts_ms=now_ms - 1_000
        )

        # Active lease protects r_lease even though phase is COMPLETED
        await db.run_write(
            lambda c: c.execute(
                "INSERT INTO lane_leases(lane_key,owner_run_id,lease_token,"
                "acquired_at_ms,heartbeat_at_ms,expires_at_ms) "
                "VALUES ('lane:s_lease','r_lease','tok-1',?,?,?)",
                (now_ms - 1000, now_ms - 500, now_ms + 60_000),
            )
        )

        # Mandate nonces: 1 expired past grace, 1 fresh, 1 expired but owned by active run
        await db.run_write(
            lambda c: c.executemany(
                "INSERT INTO mandate_nonces(nonce,action_hash,run_id,issued_by,expires_at_ms,consumed_at_ms) "
                "VALUES (?,?,?,?,?,?)",
                [
                    ("n_exp", "h1", "r_done", "user", now_ms - 400_000, now_ms - 500_000),
                    ("n_fresh", "h2", "r_done", "user", now_ms - 100_000, now_ms - 200_000),
                    ("n_act", "h3", "r_act", "user", now_ms - 400_000, now_ms - 500_000),
                ],
            )
        )

        # Regression rules: 1 expired, 1 active, 1 no-TTL
        await db.run_write(
            lambda c: c.executemany(
                "INSERT INTO regression_rules(rule_id,source_artifact_id,rule_kind,rule_fingerprint,"
                "rule_spec_json,hit_count,ttl_expires_at_ms,enabled,created_at_ms) "
                "VALUES (?,NULL,'ast_gate',?,'{}',0,?,1,?)",
                [
                    ("rule_exp", "fp1", now_ms - 1000, now_ms - 10_000),
                    ("rule_live", "fp2", now_ms + 100_000, now_ms - 10_000),
                    ("rule_perm", "fp3", None, now_ms - 10_000),
                ],
            )
        )

        # Worktrees: stale completed, stale unknown, active phase, active lease
        for name in ("r_done", "r_ghost", "r_act", "r_lease"):
            d = wt_dir / name
            d.mkdir()
            (d / "file.txt").write_text("x", encoding="utf-8")

        # Blobs: referenced old, orphan old, orphan fresh
        ref_sha = "aa" + "1" * 62
        (blobs_dir / "aa").mkdir()
        ref_blob = blobs_dir / "aa" / ref_sha
        ref_blob.write_bytes(b"referenced")
        _touch_mtime_ms(ref_blob, now_ms - 1_000_000)

        await db.run_write(
            lambda c: c.execute(
                "INSERT INTO artifacts(artifact_id,content_sha256,session_id,run_id,kind,rel_path,"
                "byte_size,token_estimate,redacted,created_at_ms) "
                "VALUES ('a1',?,'s_done','r_done','tool_offload',?,10,2,1,?)",
                (ref_sha, f"aa/{ref_sha}", now_ms - 1_000_000),
            )
        )

        old_orphan = blobs_dir / "bb" / ("bb" + "2" * 62)
        old_orphan.parent.mkdir()
        old_orphan.write_bytes(b"orphan-old")
        _touch_mtime_ms(old_orphan, now_ms - 1_000_000)

        fresh_orphan = blobs_dir / "cc" / ("cc" + "3" * 62)
        fresh_orphan.parent.mkdir()
        fresh_orphan.write_bytes(b"orphan-fresh")
        _touch_mtime_ms(fresh_orphan, now_ms - 10_000)

        # Dry run mutates nothing
        dry = await run_gc(db, state_dir=state_dir, now_ms=now_ms, dry_run=True)
        assert dry.dry_run is True
        assert dry.expired_nonces_deleted == 1
        assert dry.expired_rules_deleted == 1
        assert dry.stale_worktrees_removed == 2
        assert dry.orphan_blobs_deleted == 1
        assert dry.skipped_active_runs == 2
        assert old_orphan.exists()
        assert (wt_dir / "r_done").exists()

        # Real run
        rep = await run_gc(db, state_dir=state_dir, now_ms=now_ms, dry_run=False)
        assert rep.dry_run is False
        assert rep.expired_nonces_deleted == 1
        assert rep.expired_rules_deleted == 1
        assert rep.stale_worktrees_removed == 2
        assert rep.orphan_blobs_deleted == 1
        assert rep.archived_turns_deleted == 0
        assert rep.orphan_artifacts_deleted == 0
        assert rep.skipped_active_runs == 2

        remaining_nonces = {
            r[0] for r in await db.run_read(lambda c: c.execute("SELECT nonce FROM mandate_nonces").fetchall())
        }
        assert remaining_nonces == {"n_fresh", "n_act"}

        remaining_rules = {
            r[0] for r in await db.run_read(lambda c: c.execute("SELECT rule_id FROM regression_rules").fetchall())
        }
        assert remaining_rules == {"rule_live", "rule_perm"}

        assert not (wt_dir / "r_done").exists()
        assert not (wt_dir / "r_ghost").exists()
        assert (wt_dir / "r_act").exists()
        assert (wt_dir / "r_lease").exists()

        assert ref_blob.exists()
        assert fresh_orphan.exists()
        assert not old_orphan.exists()
    finally:
        await db.close()


async def test_prune_turns_archived_only_and_trigger_preserved(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "prune.db")
    state_dir = tmp_path / "state"
    blobs_dir = state_dir / "blobs"
    blobs_dir.mkdir(parents=True)
    now_ms = 1_800_000_000_000
    old_ms = now_ms - 45 * 86_400_000
    recent_ms = now_ms - 2 * 86_400_000

    try:
        await _seed_session_run(
            db, session_id="s_arch", status="ARCHIVED", run_id="r_arch", phase="COMPLETED", ts_ms=old_ms
        )
        await _seed_session_run(
            db, session_id="s_active", status="ACTIVE", run_id="r_active", phase="COMPLETED", ts_ms=old_ms
        )

        # Artifacts in archived session:
        # - a_free: referenced ONLY by old turn (should be pruned + blob unlinked)
        # - a_receipt: referenced by tool_receipt (MUST be preserved, no FK error!)
        sha_free = "dd" + "4" * 62
        sha_rcpt = "ee" + "5" * 62
        for prefix, sha in (("dd", sha_free), ("ee", sha_rcpt)):
            (blobs_dir / prefix).mkdir(exist_ok=True)
            p = blobs_dir / prefix / sha
            p.write_bytes(b"payload")
            _touch_mtime_ms(p, now_ms - 1_000)

        def _seed_turns(c: sqlite3.Connection) -> None:
            c.executemany(
                "INSERT INTO artifacts(artifact_id,content_sha256,session_id,run_id,kind,rel_path,"
                "byte_size,token_estimate,redacted,created_at_ms) VALUES (?,?,?,'r_arch','tool_offload',?,7,2,1,?)",
                [
                    ("a_free", sha_free, "s_arch", f"dd/{sha_free}", old_ms),
                    ("a_receipt", sha_rcpt, "s_arch", f"ee/{sha_rcpt}", old_ms),
                ],
            )
            c.execute(
                "INSERT INTO tool_intents(intent_id,run_id,step_idx,tool_call_id,tool_name,"
                "args_canonical_json,idempotency_key,attempt,risk_tier,taint_at_call,decision,"
                "decision_reason,status,created_at_ms,updated_at_ms) "
                "VALUES ('ti1','r_arch',0,'tc1','file','{}','k1',1,'RO','TRUSTED_USER','ALLOW','ok','COMPLETED',?,?)",
                (old_ms, old_ms),
            )
            c.execute(
                "INSERT INTO tool_receipts(receipt_id,intent_id,exit_code,output_preview,"
                "offload_artifact_id,output_taint,boundary_facts_json,duration_ms,created_at_ms) "
                "VALUES ('tr1','ti1',0,'ok','a_receipt','TRUSTED_USER','{}',10,?)",
                (old_ms,),
            )
            # Old archived turn referencing a_free -> deleted
            c.execute(
                "INSERT INTO turns(session_id,run_id,compaction_epoch,seq,role,content_json,"
                "offload_artifact_id,taint_level,prefix_hash,created_at_ms) "
                "VALUES ('s_arch','r_arch',0,0,'tool','{}','a_free','TRUSTED_USER','ph',?)",
                (old_ms,),
            )
            # Recent archived turn -> preserved
            c.execute(
                "INSERT INTO turns(session_id,run_id,compaction_epoch,seq,role,content_json,"
                "offload_artifact_id,taint_level,prefix_hash,created_at_ms) "
                "VALUES ('s_arch','r_arch',0,1,'assistant','{}',NULL,'TRUSTED_USER','ph',?)",
                (recent_ms,),
            )
            # Old ACTIVE session turn -> preserved
            c.execute(
                "INSERT INTO turns(session_id,run_id,compaction_epoch,seq,role,content_json,"
                "offload_artifact_id,taint_level,prefix_hash,created_at_ms) "
                "VALUES ('s_active','r_active',0,0,'user','{}',NULL,'TRUSTED_USER','ph',?)",
                (old_ms,),
            )

        await db.run_write(_seed_turns)

        rep = await run_gc(db, state_dir=state_dir, now_ms=now_ms, prune_turns=True, turns_max_age_days=30)
        assert rep.archived_turns_deleted == 1
        assert rep.orphan_artifacts_deleted == 1
        assert rep.orphan_blobs_deleted == 1

        remaining_turns = await db.run_read(
            lambda c: [
                (r["session_id"], r["seq"])
                for r in c.execute("SELECT session_id, seq FROM turns ORDER BY turn_id").fetchall()
            ]
        )
        assert remaining_turns == [("s_arch", 1), ("s_active", 0)]

        remaining_arts = {
            r[0] for r in await db.run_read(lambda c: c.execute("SELECT artifact_id FROM artifacts").fetchall())
        }
        assert remaining_arts == {"a_receipt"}
        assert not (blobs_dir / "dd" / sha_free).exists()
        assert (blobs_dir / "ee" / sha_rcpt).exists()

        # Verify trg_turns_no_delete is STILL enforced!
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            await db.run_write(lambda c: c.execute("DELETE FROM turns"))
    finally:
        await db.close()


async def test_gc_never_follows_symlinks_outside_state_dir(tmp_path: Path) -> None:
    db = await _init_db(tmp_path / "sym.db")
    state_dir = tmp_path / "state"
    blobs_dir = state_dir / "blobs"
    wt_dir = state_dir / "worktrees"
    blobs_dir.mkdir(parents=True)
    wt_dir.mkdir(parents=True)

    outside_dir = tmp_path / "outside_secret_dir"
    outside_dir.mkdir()
    outside_file = outside_dir / "important.txt"
    outside_file.write_text("do-not-delete", encoding="utf-8")

    (blobs_dir / "evil_blob_link").symlink_to(outside_file)
    (wt_dir / "evil_wt_link").symlink_to(outside_dir)

    now_ms = 1_800_000_000_000
    _touch_mtime_ms(outside_file, now_ms - 5_000_000)

    try:
        rep = await run_gc(db, state_dir=state_dir, now_ms=now_ms)
        assert rep.orphan_blobs_deleted == 0
        assert rep.stale_worktrees_removed == 0
        assert outside_file.exists()
        assert outside_file.read_text(encoding="utf-8") == "do-not-delete"
        assert outside_dir.exists()
    finally:
        await db.close()


def test_gc_cli_main_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli.db"
    state_dir = tmp_path / "state"
    (state_dir / "worktrees" / "r_stale").mkdir(parents=True)

    rc = gc_main(["--db", str(db_path), "--state-dir", str(state_dir), "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["stale_worktrees_removed"] == 1
    assert payload["dry_run"] is False
    assert not (state_dir / "worktrees" / "r_stale").exists()

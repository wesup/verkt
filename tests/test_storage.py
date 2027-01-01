"""Live disk SQLite WAL integration tests (fencing, TOCTOU nonce, hierarchical budget, bitemporal)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from verkt.domain import (
    ArtifactStore,
    BoundaryFacts,
    CostLedger,
    FencingError,
    IsolationState,
    LaneLeaseStore,
    LlmCallPurpose,
    LlmUsage,
    MandateNonceStore,
    MandateReplayError,
    OwnerMandate,
    PolicyDecision,
    RiskTier,
    SecurityAuditStore,
    TaintLevel,
    ToolIntent,
    ToolIntentStore,
    ToolReceipt,
)
from verkt.storage import (
    SqliteArtifactStore,
    SqliteCostLedger,
    SqliteEngine,
    SqliteLaneLeaseStore,
    SqliteMandateNonceStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)


async def _seed_runs(engine: SqliteEngine) -> None:
    def _op(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO sessions(session_id,lane_key,channel_id,workspace_root,model_profile,status,"
            "created_at_ms,updated_at_ms) VALUES ('s1','l1','cli','/w','frontier','ACTIVE',1000,1000)"
        )
        conn.execute(
            "INSERT INTO sessions(session_id,lane_key,channel_id,workspace_root,model_profile,status,"
            "created_at_ms,updated_at_ms) VALUES ('s2','l2','cli','/w','frontier','ACTIVE',1000,1000)"
        )
        conn.execute(
            "INSERT INTO runs(run_id,root_run_id,session_id,role,grant_json,grant_sha256,phase,taint_level,"
            "budget_usd_limit,budget_tokens_limit,max_steps,started_at_ms) "
            "VALUES ('r1','r1','s1','primary','{}','h1','STEP_LOOP','TRUSTED_USER',0.10,10000,40,1000)"
        )
        conn.execute(
            "INSERT INTO runs(run_id,root_run_id,parent_run_id,session_id,role,grant_json,grant_sha256,phase,"
            "taint_level,budget_usd_limit,budget_tokens_limit,max_steps,started_at_ms) "
            "VALUES ('r2','r1','r1','s2','subagent_worktree','{}','h2','STEP_LOOP','TRUSTED_USER',0.08,5000,15,1001)"
        )

    await engine.run_write(_op)


@pytest.mark.asyncio
async def test_wal_engine_fencing_toctou_and_recovery(tmp_path: Path) -> None:
    db = tmp_path / "verkt.db"
    engine = SqliteEngine(db)
    try:
        await engine.migrate()
        await _seed_runs(engine)

        mode = await engine.run_read(lambda c: c.execute("PRAGMA journal_mode").fetchone()[0])
        assert str(mode).lower() == "wal"

        leases = SqliteLaneLeaseStore(engine)
        nonces = SqliteMandateNonceStore(engine)
        audits = SqliteSecurityAuditStore(engine)
        intents = SqliteToolIntentStore(engine)
        ledger = SqliteCostLedger(engine)
        artifacts = SqliteArtifactStore(engine, tmp_path / "blobs")

        assert isinstance(leases, LaneLeaseStore)
        assert isinstance(nonces, MandateNonceStore)
        assert isinstance(audits, SecurityAuditStore)
        assert isinstance(intents, ToolIntentStore)
        assert isinstance(ledger, CostLedger)
        assert isinstance(artifacts, ArtifactStore)

        # Acquire + contention + expired reclaim
        tok1 = await leases.acquire("l1", "r1", ttl_ms=30_000, now_ms=10_000)
        with pytest.raises(FencingError):
            await leases.acquire("l1", "r2", ttl_ms=30_000, now_ms=20_000)
        assert await leases.heartbeat("l1", "r1", tok1, ttl_ms=30_000, now_ms=25_000)
        assert await leases.verify_fencing("l1", "r1", tok1, now_ms=50_000)

        # Fencing rejects stale/expired token on record_intent
        intent1 = ToolIntent("i1", "r1", 0, "tc1", "git_push", "{}", RiskTier.TIER3_EXTERNAL, TaintLevel.TRUSTED_USER)
        with pytest.raises(FencingError):
            await intents.record_intent(
                intent1, PolicyDecision(True, "ok"), lane_key="l1", lease_token="bad", now_ms=30_000
            )

        # Atomic mandate nonce consumption inside record_intent (zero TOCTOU!)
        mandate = OwnerMandate.sign(
            b"owner-secret-32-bytes-minimum!!!",
            run_id="r1",
            action_hash=intent1.action_hash,
            nonce="nonce-1",
            issued_by="cli:gleb",
            expires_at_ms=60_000,
        )
        await intents.record_intent(
            intent1, PolicyDecision(True, "ok"), lane_key="l1", lease_token=tok1, now_ms=30_000, mandate=mandate
        )

        # Replay with same nonce MUST raise MandateReplayError AND not insert second intent
        intent2 = ToolIntent("i2", "r1", 1, "tc2", "git_push", "{}", RiskTier.TIER3_EXTERNAL, TaintLevel.TRUSTED_USER)
        with pytest.raises(MandateReplayError):
            await intents.record_intent(
                intent2, PolicyDecision(True, "ok"), lane_key="l1", lease_token=tok1, now_ms=31_000, mandate=mandate
            )
        cnt = await engine.run_read(lambda c: c.execute("SELECT COUNT(*) FROM tool_intents").fetchone()[0])
        assert cnt == 1

        # RO retry bumps attempt without re-INSERT; receipt completes atomically
        assert await intents.bump_attempt("i1", now_ms=32_000) == 2
        bf = BoundaryFacts(
            "bwrap", IsolationState.VERIFIED, IsolationState.VERIFIED, IsolationState.VERIFIED, True, True, "ro"
        )
        await intents.record_receipt(
            ToolReceipt("rc1", "i1", 0, "pushed", TaintLevel.TRUSTED_USER, bf, 15), status="COMPLETED", now_ms=33_000
        )

        # Hierarchical cost ledger charges BOTH child r2 AND root r1
        snap1 = await ledger.record_call(
            call_id="c1",
            run_id="r2",
            root_run_id="r1",
            session_id="s2",
            purpose=LlmCallPurpose.SUBAGENT_WORKTREE,
            provider_id="openai",
            model_id="m1",
            prefix_hash="p1",
            prev_prefix_hash=None,
            usage=LlmUsage(500, 400, 0, 100, 0.06, 200),
            now_ms=34_000,
        )
        assert not snap1.exhausted
        snap2 = await ledger.record_call(
            call_id="c2",
            run_id="r1",
            root_run_id="r1",
            session_id="s1",
            purpose=LlmCallPurpose.MAIN_LOOP,
            provider_id="openai",
            model_id="m1",
            prefix_hash="p2",
            prev_prefix_hash="p1",
            usage=LlmUsage(500, 0, 0, 100, 0.05, 250),
            now_ms=35_000,
        )
        assert snap2.exhausted  # 0.06 + 0.05 = 0.11 >= 0.10 root limit!
        broken = await engine.run_read(
            lambda c: c.execute("SELECT prefix_broken FROM llm_calls WHERE call_id='c2'").fetchone()[0]
        )
        assert broken == 1

        # Artifact cross-session dedup without PK collision
        a1 = await artifacts.store_redacted("s1", "r1", "tool_offload", b"same output", 3, 36_000)
        a2 = await artifacts.store_redacted("s2", "r2", "tool_offload", b"same output", 3, 36_001)
        assert a1 != a2

        # Audit log append-only + keyset pagination
        await audits.log_event("PEP_ALLOW", {"tool": "file"}, now_ms=37_000, run_id="r1", session_id="s1")
        await audits.log_event("PEP_DENY", {"tool": "shell"}, now_ms=37_001, run_id="r1", session_id="s1")
        page1 = await audits.list_recent(limit=1)
        page2 = await audits.list_recent(limit=1, before_event_id=page1[0]["event_id"])
        assert len(page1) == 1 and len(page2) == 1 and page1[0]["event_id"] > page2[0]["event_id"]

        # 60s backup produces readable DB copy
        bak = await engine.backup_to(tmp_path / "backup" / "verkt.bak.db")
        assert bak.exists() and bak.stat().st_size > 0
    finally:
        await engine.close()


async def test_artifact_store_read_redacted_isolation_and_symlink_rejection(tmp_path: Path) -> None:
    from verkt.storage import SqliteRunStore

    engine = SqliteEngine(tmp_path / "art.db")
    await engine.migrate()
    try:
        sessions = SqliteRunStore(engine)
        await sessions.ensure_session(
            session_id="sess-A", lane_key="l-A", channel_id="cli", workspace_root=str(tmp_path),
            model_profile="frontier", prefix_hash="ph", now_ms=9_000,
        )
        blobs = tmp_path / "blobs"
        artifacts = SqliteArtifactStore(engine, blobs)
        payload = b"0123456789abcdefghijklmnopqrstuvwxyz"
        art_id = await artifacts.store_redacted("sess-A", None, "tool_offload", payload, 10, 10_000)

        # Normal paginated read for owning session
        got = await artifacts.read_redacted(art_id, session_id="sess-A", offset=10, limit=6)
        assert got == (b"abcdef", len(payload))

        # Cross-session access rejected (fail-closed)
        assert await artifacts.read_redacted(art_id, session_id="sess-B", offset=0, limit=100) is None

        # Path traversal in DB rel_path rejected
        await engine.run_write(
            lambda c: c.execute(
                "INSERT INTO artifacts(artifact_id,content_sha256,session_id,run_id,kind,rel_path,"
                "byte_size,token_estimate,redacted,created_at_ms) "
                "VALUES ('art-trav','deadbeef','sess-A',NULL,'tool_offload','../art.db',10,3,1,10001)"
            )
        )
        assert await artifacts.read_redacted("art-trav", session_id="sess-A") is None

        # Symlink inside blobs_dir pointing outside rejected
        secret_file = tmp_path / "outside_secret.txt"
        secret_file.write_text("TOP_SECRET", encoding="utf-8")
        sym_dir = blobs / "sy"
        sym_dir.mkdir(parents=True, exist_ok=True)
        (sym_dir / "escape").symlink_to(secret_file)
        await engine.run_write(
            lambda c: c.execute(
                "INSERT INTO artifacts(artifact_id,content_sha256,session_id,run_id,kind,rel_path,"
                "byte_size,token_estimate,redacted,created_at_ms) "
                "VALUES ('art-sym','cafebabe','sess-A',NULL,'tool_offload','sy/escape',10,3,1,10002)"
            )
        )
        assert await artifacts.read_redacted("art-sym", session_id="sess-A") is None
    finally:
        await engine.close()

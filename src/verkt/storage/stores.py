"""Concrete SQLite WAL stores implementing Verkt domain storage Protocols."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from verkt.domain import (
    FencingError,
    LlmCallPurpose,
    LlmUsage,
    MandateReplayError,
    OwnerMandate,
    PolicyDecision,
    ToolIntent,
    ToolReceipt,
    TurnBudgetSnapshot,
)
from verkt.storage.engine import SqliteEngine


def _check_fencing(conn: sqlite3.Connection, lane_key: str, run_id: str, lease_token: str, now_ms: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM lane_leases WHERE lane_key=? AND owner_run_id=? AND lease_token=? AND expires_at_ms > ?",
        (lane_key, run_id, lease_token, now_ms),
    ).fetchone()
    return row is not None


def _insert_mandate_nonce(conn: sqlite3.Connection, mandate: OwnerMandate, now_ms: int) -> None:
    conn.execute(
        "INSERT INTO mandate_nonces(nonce,action_hash,run_id,issued_by,expires_at_ms,consumed_at_ms) "
        "VALUES (?,?,?,?,?,?)",
        (mandate.nonce, mandate.action_hash, mandate.run_id, mandate.issued_by, mandate.expires_at_ms, now_ms),
    )


class SqliteLaneLeaseStore:
    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = engine

    async def acquire(self, lane_key: str, run_id: str, ttl_ms: int, now_ms: int) -> str:
        token, exp = secrets.token_hex(16), now_ms + ttl_ms

        def _op(conn: sqlite3.Connection) -> str:
            row = conn.execute(
                "SELECT owner_run_id, expires_at_ms FROM lane_leases WHERE lane_key=?", (lane_key,)
            ).fetchone()
            if row is not None and int(row["expires_at_ms"]) > now_ms:
                raise FencingError(f"Lane {lane_key!r} held by {row['owner_run_id']}")
            conn.execute(
                "INSERT INTO lane_leases(lane_key,owner_run_id,lease_token,acquired_at_ms,heartbeat_at_ms,"
                "expires_at_ms) VALUES (?,?,?,?,?,?) ON CONFLICT(lane_key) DO UPDATE SET "
                "owner_run_id=excluded.owner_run_id,lease_token=excluded.lease_token,"
                "acquired_at_ms=excluded.acquired_at_ms,heartbeat_at_ms=excluded.heartbeat_at_ms,"
                "expires_at_ms=excluded.expires_at_ms",
                (lane_key, run_id, token, now_ms, now_ms, exp),
            )
            return token

        return await self._engine.run_write(_op)

    async def heartbeat(self, lane_key: str, run_id: str, lease_token: str, ttl_ms: int, now_ms: int) -> bool:
        def _op(conn: sqlite3.Connection) -> bool:
            cur = conn.execute(
                "UPDATE lane_leases SET heartbeat_at_ms=?, expires_at_ms=? "
                "WHERE lane_key=? AND owner_run_id=? AND lease_token=? AND expires_at_ms > ?",
                (now_ms, now_ms + ttl_ms, lane_key, run_id, lease_token, now_ms),
            )
            return cur.rowcount == 1

        return await self._engine.run_write(_op)

    async def verify_fencing(self, lane_key: str, run_id: str, lease_token: str, now_ms: int) -> bool:
        return await self._engine.run_read(lambda c: _check_fencing(c, lane_key, run_id, lease_token, now_ms))

    async def release(self, lane_key: str, run_id: str, lease_token: str) -> None:
        q = "DELETE FROM lane_leases WHERE lane_key=? AND owner_run_id=? AND lease_token=?"
        await self._engine.run_write(lambda c: c.execute(q, (lane_key, run_id, lease_token)))


class SqliteMandateNonceStore:
    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = engine

    async def consume_once(self, mandate: OwnerMandate, now_ms: int) -> bool:
        if now_ms > mandate.expires_at_ms:
            return False

        def _op(conn: sqlite3.Connection) -> bool:
            try:
                _insert_mandate_nonce(conn, mandate, now_ms)
                return True
            except sqlite3.IntegrityError:
                return False

        return await self._engine.run_write(_op)


class SqliteSecurityAuditStore:
    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = engine

    async def log_event(
        self, event_type: str, detail: dict[str, Any], *, now_ms: int,
        run_id: str | None = None, session_id: str | None = None,
    ) -> None:
        payload = json.dumps(detail, sort_keys=True, separators=(",", ":"))
        q = "INSERT INTO security_events(run_id,session_id,event_type,detail_json,created_at_ms) VALUES (?,?,?,?,?)"
        await self._engine.run_write(lambda c: c.execute(q, (run_id, session_id, event_type, payload, now_ms)))

    async def list_recent(self, *, limit: int = 50, before_event_id: int | None = None) -> list[dict[str, Any]]:
        def _op(conn: sqlite3.Connection) -> list[dict[str, Any]]:
            q = (
                "SELECT * FROM security_events ORDER BY event_id DESC LIMIT ?"
                if before_event_id is None
                else "SELECT * FROM security_events WHERE event_id < ? ORDER BY event_id DESC LIMIT ?"
            )
            params: tuple[int, ...] = (limit,) if before_event_id is None else (before_event_id, limit)
            return [dict(r) for r in conn.execute(q, params).fetchall()]

        return await self._engine.run_read(_op)


class SqliteToolIntentStore:
    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = engine

    async def record_intent(
        self, intent: ToolIntent, decision: PolicyDecision, *, lane_key: str, lease_token: str,
        now_ms: int, mandate: OwnerMandate | None = None,
    ) -> str:
        def _op(conn: sqlite3.Connection) -> str:
            if not _check_fencing(conn, lane_key, intent.run_id, lease_token, now_ms):
                raise FencingError(f"Invalid or expired lease token for lane {lane_key!r}")
            if mandate is not None and decision.allowed:
                if (now_ms > mandate.expires_at_ms or mandate.run_id != intent.run_id
                        or mandate.action_hash != intent.action_hash):
                    raise MandateReplayError("Mandate expired or mismatched intent")
                try:
                    _insert_mandate_nonce(conn, mandate, now_ms)
                except sqlite3.IntegrityError as exc:
                    raise MandateReplayError(f"Mandate nonce {mandate.nonce!r} already consumed") from exc
            elif decision.allowed and (decision.requires_mandate or intent.risk_tier.value == "TIER3_EXTERNAL"):
                raise MandateReplayError("Missing OwnerMandate for mandated/Tier3 intent")
            conn.execute(
                "INSERT INTO tool_intents(intent_id,run_id,step_idx,tool_call_id,tool_name,args_canonical_json,"
                "idempotency_key,attempt,risk_tier,taint_at_call,mandate_nonce,decision,decision_reason,status,"
                "created_at_ms,updated_at_ms) VALUES (?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?)",
                (intent.intent_id, intent.run_id, intent.step_idx, intent.tool_call_id, intent.tool_name,
                 intent.args_canonical_json, intent.idempotency_key, intent.risk_tier.value, intent.taint_at_call.value,
                 mandate.nonce if mandate else None, "ALLOW" if decision.allowed else "DENY", decision.reason,
                 "DISPATCHED" if decision.allowed else "DENIED", now_ms, now_ms),
            )
            return intent.intent_id

        return await self._engine.run_write(_op)

    async def bump_attempt(self, intent_id: str, now_ms: int) -> int:
        def _op(conn: sqlite3.Connection) -> int:
            conn.execute(
                "UPDATE tool_intents SET attempt=attempt+1, updated_at_ms=? WHERE intent_id=?", (now_ms, intent_id)
            )
            row = conn.execute("SELECT attempt FROM tool_intents WHERE intent_id=?", (intent_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown intent_id: {intent_id}")
            return int(row["attempt"])

        return await self._engine.run_write(_op)

    async def record_receipt(self, receipt: ToolReceipt, *, status: str, now_ms: int) -> None:
        def _op(conn: sqlite3.Connection) -> None:
            if status not in ("COMPLETED", "FAILED", "ORPHAN_REPAIRED"):
                raise ValueError(f"Invalid receipt status: {status!r}")
            conn.execute(
                "INSERT INTO tool_receipts(receipt_id,intent_id,exit_code,output_preview,offload_artifact_id,"
                "output_taint,boundary_facts_json,workspace_state_hash,duration_ms,created_at_ms) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (receipt.receipt_id, receipt.intent_id, receipt.exit_code, receipt.output_preview,
                 receipt.offload_artifact_id, receipt.output_taint.value, receipt.boundary_facts.to_json(),
                 receipt.workspace_state_hash, receipt.duration_ms, now_ms),
            )
            cur = conn.execute(
                "UPDATE tool_intents SET status=?, updated_at_ms=? WHERE intent_id=?",
                (status, now_ms, receipt.intent_id),
            )
            if cur.rowcount != 1:
                raise KeyError(f"Unknown intent_id: {receipt.intent_id}")

        await self._engine.run_write(_op)


class SqliteCostLedger:
    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = engine

    async def record_call(
        self, *, call_id: str, run_id: str, root_run_id: str, session_id: str, purpose: LlmCallPurpose,
        provider_id: str, model_id: str, prefix_hash: str, prev_prefix_hash: str | None, usage: LlmUsage, now_ms: int,
    ) -> TurnBudgetSnapshot:
        broken = 1 if (prev_prefix_hash is not None and prev_prefix_hash != prefix_hash) else 0
        total_tok = usage.input_tokens + usage.output_tokens

        def _op(conn: sqlite3.Connection) -> TurnBudgetSnapshot:
            conn.execute(
                "INSERT INTO llm_calls(call_id,run_id,root_run_id,session_id,purpose,provider_id,model_id,"
                "prefix_hash,prev_prefix_hash,prefix_broken,input_tokens,cached_input_tokens,cache_write_tokens,"
                "output_tokens,cost_usd,latency_ms,created_at_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (call_id, run_id, root_run_id, session_id, purpose.value, provider_id, model_id, prefix_hash,
                 prev_prefix_hash, broken, usage.input_tokens, usage.cached_input_tokens, usage.cache_write_tokens,
                 usage.output_tokens, usage.cost_usd, usage.latency_ms, now_ms),
            )
            for rid in ({run_id, root_run_id}):
                conn.execute(
                    "UPDATE runs SET budget_usd_spent=budget_usd_spent+?, "
                    "budget_tokens_spent=budget_tokens_spent+? WHERE run_id=?",
                    (usage.cost_usd, total_tok, rid),
                )
            rows = conn.execute(
                "SELECT run_id, budget_usd_limit, budget_usd_spent, budget_tokens_limit, "
                "budget_tokens_spent, step_count, max_steps FROM runs WHERE run_id IN (?, ?)",
                (run_id, root_run_id),
            ).fetchall()
            by_id = {
                str(r[0]): TurnBudgetSnapshot(float(r[1]), float(r[2]), int(r[3]), int(r[4]), int(r[5]), int(r[6]))
                for r in rows
            }
            return next((s for s in by_id.values() if s.exhausted), by_id[run_id])

        return await self._engine.run_write(_op)


class SqliteArtifactStore:
    def __init__(self, engine: SqliteEngine, blobs_dir: str | Path) -> None:
        self._engine = engine
        self._blobs_dir = Path(blobs_dir)
        self._blobs_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self._blobs_dir, 0o700)

    async def store_redacted(
        self, session_id: str, run_id: str | None, kind: str, content: bytes, token_estimate: int, now_ms: int
    ) -> str:
        digest, art_id = hashlib.sha256(content).hexdigest(), str(uuid.uuid4())
        rel = f"{digest[:2]}/{digest}"
        disk_path = self._blobs_dir / rel

        def _op(conn: sqlite3.Connection) -> str:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            if not disk_path.exists():
                fd = os.open(disk_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(content)
            conn.execute(
                "INSERT INTO artifacts(artifact_id,content_sha256,session_id,run_id,kind,rel_path,"
                "byte_size,token_estimate,redacted,created_at_ms) VALUES (?,?,?,?,?,?,?,?,1,?)",
                (art_id, digest, session_id, run_id, kind, rel, len(content), token_estimate, now_ms),
            )
            return art_id

        return await self._engine.run_write(_op)

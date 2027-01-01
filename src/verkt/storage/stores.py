"""Concrete SQLite WAL stores implementing Verkt domain & kernel storage Protocols."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import stat
import uuid
from pathlib import Path
from typing import Any, cast

from verkt import domain as dm
from verkt.storage.engine import SqliteEngine


def _budget_from_row(r: sqlite3.Row) -> dm.TurnBudgetSnapshot:
    return dm.TurnBudgetSnapshot(float(r[0]), float(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5]))


class _Store:
    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = engine


def _check_fencing(conn: sqlite3.Connection, lane_key: str, run_id: str, lease_token: str, now_ms: int) -> bool:
    q = "SELECT 1 FROM lane_leases WHERE lane_key=? AND owner_run_id=? AND lease_token=? AND expires_at_ms > ?"
    return conn.execute(q, (lane_key, run_id, lease_token, now_ms)).fetchone() is not None


def _insert_mandate_nonce(conn: sqlite3.Connection, mandate: dm.OwnerMandate, now_ms: int) -> None:
    q = ("INSERT INTO mandate_nonces(nonce,action_hash,run_id,issued_by,expires_at_ms,consumed_at_ms) "
         "VALUES (?,?,?,?,?,?)")
    conn.execute(q, (mandate.nonce, mandate.action_hash, mandate.run_id, mandate.issued_by,
                     mandate.expires_at_ms, now_ms))


class SqliteLaneLeaseStore(_Store):
    async def acquire(self, lane_key: str, run_id: str, ttl_ms: int, now_ms: int) -> str:
        token, exp = secrets.token_hex(16), now_ms + ttl_ms

        def _op(conn: sqlite3.Connection) -> str:
            q_sel = "SELECT owner_run_id,expires_at_ms FROM lane_leases WHERE lane_key=?"
            row = conn.execute(q_sel, (lane_key,)).fetchone()
            if row is not None and int(row["expires_at_ms"]) > now_ms:
                raise dm.FencingError(f"Lane {lane_key!r} held by {row['owner_run_id']}")
            q = ("INSERT OR REPLACE INTO lane_leases(lane_key,owner_run_id,lease_token,"
                 "acquired_at_ms,heartbeat_at_ms,expires_at_ms) VALUES (?,?,?,?,?,?)")
            conn.execute(q, (lane_key, run_id, token, now_ms, now_ms, exp))
            return token

        return await self._engine.run_write(_op)

    async def heartbeat(self, lane_key: str, run_id: str, lease_token: str, ttl_ms: int, now_ms: int) -> bool:
        q = ("UPDATE lane_leases SET heartbeat_at_ms=?,expires_at_ms=? "
             "WHERE lane_key=? AND owner_run_id=? AND lease_token=? AND expires_at_ms > ?")
        return await self._engine.run_write(
            lambda c: c.execute(q, (now_ms, now_ms + ttl_ms, lane_key, run_id, lease_token, now_ms)).rowcount == 1)

    async def verify_fencing(self, lane_key: str, run_id: str, lease_token: str, now_ms: int) -> bool:
        return await self._engine.run_read(lambda c: _check_fencing(c, lane_key, run_id, lease_token, now_ms))

    async def release(self, lane_key: str, run_id: str, lease_token: str) -> None:
        q = "DELETE FROM lane_leases WHERE lane_key=? AND owner_run_id=? AND lease_token=?"
        await self._engine.run_write(lambda c: c.execute(q, (lane_key, run_id, lease_token)))


class SqliteMandateNonceStore(_Store):
    async def consume_once(self, mandate: dm.OwnerMandate, now_ms: int) -> bool:
        if now_ms > mandate.expires_at_ms:
            return False

        def _op(conn: sqlite3.Connection) -> bool:
            try:
                _insert_mandate_nonce(conn, mandate, now_ms)
                return True
            except sqlite3.IntegrityError:
                return False

        return await self._engine.run_write(_op)


class SqliteSecurityAuditStore(_Store):
    async def log_event(self, event_type: str, detail: dict[str, Any], *, now_ms: int,
                        run_id: str | None = None, session_id: str | None = None) -> None:
        p = (run_id, session_id, event_type, json.dumps(detail, sort_keys=True, separators=(",", ":")), now_ms)
        q = "INSERT INTO security_events(run_id,session_id,event_type,detail_json,created_at_ms) VALUES (?,?,?,?,?)"
        await self._engine.run_write(lambda c: c.execute(q, p))

    async def list_recent(self, *, limit: int = 50, before_event_id: int | None = None) -> list[dict[str, Any]]:
        q = "SELECT * FROM security_events WHERE (? IS NULL OR event_id < ?) ORDER BY event_id DESC LIMIT ?"
        return await self._engine.run_read(
            lambda c: [dict(r) for r in c.execute(q, (before_event_id, before_event_id, limit)).fetchall()])


class SqliteToolIntentStore(_Store):
    async def record_intent(self, intent: dm.ToolIntent, decision: dm.PolicyDecision, *, lane_key: str,
                            lease_token: str, now_ms: int, mandate: dm.OwnerMandate | None = None) -> str:
        def _op(conn: sqlite3.Connection) -> str:
            if not _check_fencing(conn, lane_key, intent.run_id, lease_token, now_ms):
                raise dm.FencingError(f"Invalid or expired lease token for lane {lane_key!r}")
            if mandate is not None and decision.allowed:
                if (now_ms > mandate.expires_at_ms or mandate.run_id != intent.run_id
                        or mandate.action_hash != intent.action_hash):
                    raise dm.MandateReplayError("Mandate expired or mismatched intent")
                try:
                    _insert_mandate_nonce(conn, mandate, now_ms)
                except sqlite3.IntegrityError as exc:
                    raise dm.MandateReplayError(f"Mandate nonce {mandate.nonce!r} already consumed") from exc
            elif decision.allowed and (decision.requires_mandate or intent.risk_tier.value == "TIER3_EXTERNAL"):
                raise dm.MandateReplayError("Missing OwnerMandate for mandated/Tier3 intent")
            q = ("INSERT INTO tool_intents(intent_id,run_id,step_idx,tool_call_id,tool_name,args_canonical_json,"
                 "idempotency_key,attempt,risk_tier,taint_at_call,mandate_nonce,decision,decision_reason,status,"
                 "created_at_ms,updated_at_ms) VALUES (?,?,?,?,?,?,?,1,?,?,?,?,?,?,?,?)")
            conn.execute(q, (intent.intent_id, intent.run_id, intent.step_idx, intent.tool_call_id, intent.tool_name,
                             intent.args_canonical_json, intent.idempotency_key, intent.risk_tier.value,
                             intent.taint_at_call.value, mandate.nonce if mandate else None,
                             "ALLOW" if decision.allowed else "DENY", decision.reason,
                             "DISPATCHED" if decision.allowed else "DENIED", now_ms, now_ms))
            return intent.intent_id

        return await self._engine.run_write(_op)

    async def bump_attempt(self, intent_id: str, now_ms: int) -> int:
        def _op(conn: sqlite3.Connection) -> int:
            row = conn.execute("UPDATE tool_intents SET attempt=attempt+1,updated_at_ms=? WHERE intent_id=? "
                               "RETURNING attempt", (now_ms, intent_id)).fetchone()
            if row is None:
                raise KeyError(f"Unknown intent_id: {intent_id}")
            return int(row[0])

        return await self._engine.run_write(_op)

    async def record_receipt(self, receipt: dm.ToolReceipt, *, status: str, now_ms: int) -> None:
        def _op(conn: sqlite3.Connection) -> None:
            if status not in ("COMPLETED", "FAILED", "ORPHAN_REPAIRED"):
                raise ValueError(f"Invalid receipt status: {status!r}")
            q = ("INSERT INTO tool_receipts(receipt_id,intent_id,exit_code,output_preview,offload_artifact_id,"
                 "output_taint,boundary_facts_json,workspace_state_hash,duration_ms,created_at_ms) "
                 "VALUES (?,?,?,?,?,?,?,?,?,?)")
            conn.execute(q, (receipt.receipt_id, receipt.intent_id, receipt.exit_code, receipt.output_preview,
                             receipt.offload_artifact_id, receipt.output_taint.value, receipt.boundary_facts.to_json(),
                             receipt.workspace_state_hash, receipt.duration_ms, now_ms))
            if conn.execute("UPDATE tool_intents SET status=?,updated_at_ms=? WHERE intent_id=?",
                            (status, now_ms, receipt.intent_id)).rowcount != 1:
                raise KeyError(f"Unknown intent_id: {receipt.intent_id}")

        await self._engine.run_write(_op)


class SqliteCostLedger(_Store):
    async def record_call(self, *, call_id: str, run_id: str, root_run_id: str, session_id: str,
                          purpose: dm.LlmCallPurpose, provider_id: str, model_id: str, prefix_hash: str,
                          prev_prefix_hash: str | None, usage: dm.LlmUsage, now_ms: int) -> dm.TurnBudgetSnapshot:
        broken = 1 if (prev_prefix_hash is not None and prev_prefix_hash != prefix_hash) else 0
        total_tok = usage.input_tokens + usage.output_tokens

        def _op(conn: sqlite3.Connection) -> dm.TurnBudgetSnapshot:
            q = ("INSERT INTO llm_calls(call_id,run_id,root_run_id,session_id,purpose,provider_id,model_id,"
                 "prefix_hash,prev_prefix_hash,prefix_broken,input_tokens,cached_input_tokens,cache_write_tokens,"
                 "output_tokens,cost_usd,latency_ms,created_at_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)")
            conn.execute(q, (call_id, run_id, root_run_id, session_id, purpose.value, provider_id, model_id,
                             prefix_hash, prev_prefix_hash, broken, usage.input_tokens, usage.cached_input_tokens,
                             usage.cache_write_tokens, usage.output_tokens, usage.cost_usd, usage.latency_ms, now_ms))
            for rid in {run_id, root_run_id}:
                conn.execute("UPDATE runs SET budget_usd_spent=budget_usd_spent+?,budget_tokens_spent="
                             "budget_tokens_spent+? WHERE run_id=?", (usage.cost_usd, total_tok, rid))
            q_r = ("SELECT budget_usd_limit,budget_usd_spent,budget_tokens_limit,budget_tokens_spent,"
                   "step_count,max_steps,run_id FROM runs WHERE run_id IN (?,?)")
            rows = conn.execute(q_r, (run_id, root_run_id)).fetchall()
            by_id = {str(r[6]): _budget_from_row(r) for r in rows}
            return next((s for s in by_id.values() if s.exhausted), by_id[run_id])

        return await self._engine.run_write(_op)


class SqliteArtifactStore:
    def __init__(self, engine: SqliteEngine, blobs_dir: str | Path) -> None:
        self._engine, self._blobs_dir = engine, Path(blobs_dir)
        self._blobs_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self._blobs_dir, 0o700)

    async def store_redacted(self, session_id: str, run_id: str | None, kind: str, content: bytes,
                             token_estimate: int, now_ms: int) -> str:
        digest, art_id = hashlib.sha256(content).hexdigest(), str(uuid.uuid4())
        rel = f"{digest[:2]}/{digest}"
        disk_path = self._blobs_dir / rel

        def _op(conn: sqlite3.Connection) -> str:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            if not disk_path.exists():
                with os.fdopen(os.open(disk_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                    f.write(content)
            q = ("INSERT INTO artifacts(artifact_id,content_sha256,session_id,run_id,kind,rel_path,"
                 "byte_size,token_estimate,redacted,created_at_ms) VALUES (?,?,?,?,?,?,?,?,1,?)")
            conn.execute(q, (art_id, digest, session_id, run_id, kind, rel, len(content), token_estimate, now_ms))
            return art_id

        return await self._engine.run_write(_op)

    async def read_redacted(
        self, artifact_id: str, *, session_id: str | None = None, offset: int = 0, limit: int = 8000,
    ) -> tuple[bytes, int] | None:
        if not isinstance(cast(object, artifact_id), str) or not artifact_id.strip() or "\x00" in artifact_id:
            return None
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit <= 0:
            raise ValueError("offset must be >= 0 and limit > 0")
        q = "SELECT session_id, rel_path FROM artifacts WHERE artifact_id=?"
        row = await self._engine.run_read(lambda c: c.execute(q, (artifact_id,)).fetchone())
        if row is None or (session_id is not None and str(row["session_id"]) != session_id):
            return None
        rel = str(row["rel_path"] or "")
        rel_p = Path(rel)
        if not rel or "\x00" in rel or rel_p.is_absolute() or ".." in rel_p.parts:
            return None
        cur = self._blobs_dir
        for part in rel_p.parts:
            if (cur := cur / part).is_symlink():
                return None
        if not cur.resolve().is_relative_to(self._blobs_dir.resolve()):
            return None
        try:
            fd = os.open(cur, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            return None
        try:
            if not stat.S_ISREG((st := os.fstat(fd)).st_mode):
                return None
            os.lseek(fd, min(offset, st.st_size), os.SEEK_SET)
            return os.read(fd, limit), st.st_size
        finally:
            os.close(fd)


class SqliteRunStore(_Store):
    """Session, run, fenced append-only turns, and crash-recovery intent queries."""

    async def ensure_session(self, *, session_id: str, lane_key: str, channel_id: str, workspace_root: str,
                             model_profile: str, prefix_hash: str, now_ms: int) -> int:
        def _op(c: sqlite3.Connection) -> int:
            q = ("INSERT OR IGNORE INTO sessions(session_id,lane_key,channel_id,workspace_root,model_profile,"
                 "status,prefix_hash,compaction_epoch,turn_count,created_at_ms,updated_at_ms) "
                 "VALUES (?,?,?,?,?,'ACTIVE',?,0,0,?,?)")
            c.execute(q, (session_id, lane_key, channel_id, workspace_root, model_profile, prefix_hash, now_ms, now_ms))
            row = c.execute("SELECT compaction_epoch FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            return int(row[0]) if row is not None else 0

        return await self._engine.run_write(_op)

    async def get_run_budget(self, run_id: str) -> dm.TurnBudgetSnapshot | None:
        q = ("SELECT budget_usd_limit,budget_usd_spent,budget_tokens_limit,budget_tokens_spent,"
             "step_count,max_steps FROM runs WHERE run_id=?")
        return await self._engine.run_read(
            lambda c: _budget_from_row(r) if (r := c.execute(q, (run_id,)).fetchone()) else None)

    async def create_run(self, *, run_id: str, root_run_id: str, parent_run_id: str | None, session_id: str,
                         role: str, grant: dm.ExecutionGrant, taint_level: dm.TaintLevel, worktree_path: str | None,
                         now_ms: int) -> None:
        q = ("INSERT INTO runs(run_id,root_run_id,parent_run_id,session_id,role,grant_json,grant_sha256,phase,"
             "taint_level,budget_usd_limit,budget_tokens_limit,max_steps,worktree_path,started_at_ms) "
             "VALUES (?,?,?,?,?,?,?,'INGRESS',?,?,?,?,?,?)")
        await self._engine.run_write(lambda c: c.execute(
            q, (run_id, root_run_id, parent_run_id, session_id, role, grant.to_canonical_json(), grant.sha256(),
                taint_level.value, grant.budget_usd_limit, grant.budget_tokens_limit, grant.max_steps,
                worktree_path, now_ms)))

    async def update_run(self, run_id: str, *, phase: dm.RunPhase | None = None,
                         taint_level: dm.TaintLevel | None = None, step_count: int | None = None,
                         finished_at_ms: int | None = None, error_code: str | None = None,
                         error_detail: str | None = None, taint_reason: str | None = None) -> None:
        q = ("UPDATE runs SET phase=COALESCE(?,phase),taint_level=COALESCE(?,taint_level),"
             "step_count=COALESCE(?,step_count),finished_at_ms=COALESCE(?,finished_at_ms),"
             "error_code=COALESCE(?,error_code),error_detail=COALESCE(?,error_detail),"
             "taint_reason=COALESCE(?,taint_reason) WHERE run_id=?")
        p = (phase.value if phase else None, taint_level.value if taint_level else None, step_count,
             finished_at_ms, error_code, error_detail, taint_reason, run_id)
        await self._engine.run_write(lambda c: c.execute(q, p))

    async def append_turn(self, *, session_id: str, run_id: str, lane_key: str, lease_token: str,
                          compaction_epoch: int, role: str, content_json: str, taint_level: dm.TaintLevel,
                          prefix_hash: str, now_ms: int, tool_call_id: str | None = None,
                          offload_artifact_id: str | None = None) -> int:
        def _op(conn: sqlite3.Connection) -> int:
            if not _check_fencing(conn, lane_key, run_id, lease_token, now_ms):
                raise dm.FencingError(f"Invalid or expired lease token for lane {lane_key!r}")
            r = conn.execute("SELECT COALESCE(MAX(seq),-1)+1 FROM turns WHERE session_id=? AND compaction_epoch=?",
                             (session_id, compaction_epoch)).fetchone()
            seq = int(r[0]) if r is not None else 0
            q = ("INSERT INTO turns(session_id,run_id,compaction_epoch,seq,role,tool_call_id,content_json,"
                 "offload_artifact_id,taint_level,prefix_hash,created_at_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)")
            conn.execute(q, (session_id, run_id, compaction_epoch, seq, role, tool_call_id, content_json,
                             offload_artifact_id, taint_level.value, prefix_hash, now_ms))
            conn.execute("UPDATE sessions SET turn_count=turn_count+1,compaction_epoch=?,updated_at_ms=? "
                         "WHERE session_id=?", (compaction_epoch, now_ms, session_id))
            return seq

        return await self._engine.run_write(_op)

    async def load_turns(self, session_id: str, compaction_epoch: int) -> list[dict[str, Any]]:
        q = ("SELECT seq,role,tool_call_id,content_json,offload_artifact_id,taint_level "
             "FROM turns WHERE session_id=? AND compaction_epoch=? ORDER BY seq ASC")
        return await self._engine.run_read(lambda c: [dict(r) for r in c.execute(q, (session_id, compaction_epoch))])

    async def list_dispatched_intents(self, run_id: str | None = None) -> list[dict[str, Any]]:
        q = ("SELECT ti.*, r.session_id, s.compaction_epoch, s.lane_key, s.prefix_hash "
             "FROM tool_intents ti JOIN runs r ON r.run_id=ti.run_id "
             "JOIN sessions s ON s.session_id=r.session_id LEFT JOIN tool_receipts tr ON tr.intent_id=ti.intent_id "
             "WHERE ti.status='DISPATCHED' AND tr.receipt_id IS NULL AND (? IS NULL OR ti.run_id=?) "
             "ORDER BY ti.step_idx ASC, ti.created_at_ms ASC")
        return await self._engine.run_read(lambda c: [dict(r) for r in c.execute(q, (run_id, run_id)).fetchall()])

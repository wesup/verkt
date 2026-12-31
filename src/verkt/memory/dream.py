"""Offline dream consolidation for TRUSTED facts with deterministic state hash and atomic rollback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import cast

from verkt.domain.models import VerktError
from verkt.memory.fts import DbExecutor, require_nonempty_str, require_strict_pos_int

_ACTIVE_TRUSTED_NS_SQL = (
    "SELECT fact_id, namespace, entity_key, value_text, source_kind, provenance_ref, trust_level, "
    "valid_from_ms, valid_to_ms, tx_from_ms, tx_to_ms, supersedes_id, confidence "
    "FROM memory_facts WHERE namespace = ? AND trust_level = 'TRUSTED' "
    "AND tx_to_ms IS NULL AND valid_to_ms IS NULL ORDER BY fact_id ASC"
)


@dataclass(frozen=True, slots=True)
class DreamResult:
    dream_id: str
    namespace: str
    consolidated_count: int
    state_hash_before: str
    state_hash_after: str


def _parse_str_list(obj: dict[str, object], key: str) -> list[str]:
    raw = obj.get(key)
    if not isinstance(raw, list):
        raise VerktError(f"Corrupted delta_json: {key!r} must be a list")
    out: list[str] = []
    for item in cast(list[object], raw):
        if not isinstance(item, str):
            raise VerktError(f"Corrupted delta_json: {key!r} items must be strings")
        out.append(item)
    return out


class DreamConsolidator:
    """Consolidates duplicate active TRUSTED facts with verifiable atomic rollback."""

    def __init__(self, db: DbExecutor) -> None:
        self._db = db

    @staticmethod
    def compute_state_hash(conn: sqlite3.Connection, namespace: str) -> str:
        ns = require_nonempty_str("namespace", namespace)
        hasher = hashlib.sha256()
        for row in conn.execute(_ACTIVE_TRUSTED_NS_SQL, (ns,)).fetchall():
            hasher.update(json.dumps(list(row), separators=(",", ":")).encode("utf-8"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    async def consolidate(self, namespace: str, *, now_ms: int) -> DreamResult:
        ns = require_nonempty_str("namespace", namespace)
        ts = require_strict_pos_int("now_ms", now_ms)

        def _op(conn: sqlite3.Connection) -> DreamResult:
            state_before = self.compute_state_hash(conn, ns)
            rows = conn.execute(
                "SELECT fact_id, value_text, tx_from_ms FROM memory_facts "
                "WHERE namespace = ? AND trust_level = 'TRUSTED' AND tx_to_ms IS NULL AND valid_to_ms IS NULL "
                "ORDER BY tx_from_ms DESC, valid_from_ms DESC, fact_id DESC",
                (ns,),
            ).fetchall()

            seen_norm: set[str] = set()
            closed_ids: list[str] = []
            for row in rows:
                norm = " ".join(str(row["value_text"]).casefold().split())
                if norm not in seen_norm:
                    seen_norm.add(norm)
                    continue
                fid = str(row["fact_id"])
                conn.execute(
                    "UPDATE memory_facts SET tx_to_ms = ? "
                    "WHERE fact_id = ? AND namespace = ? AND trust_level = 'TRUSTED' AND tx_to_ms IS NULL",
                    (max(ts, int(row["tx_from_ms"])), fid, ns),
                )
                closed_ids.append(fid)

            state_after = self.compute_state_hash(conn, ns)
            dream_id = uuid.uuid4().hex
            delta_json = json.dumps({"closed": closed_ids, "inserted": []}, separators=(",", ":"))
            conn.execute(
                "INSERT INTO memory_dream_runs (dream_id, namespace, started_at_ms, finished_at_ms, "
                "state_hash_before, state_hash_after, delta_json, rolled_back_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (dream_id, ns, ts, ts, state_before, state_after, delta_json),
            )
            return DreamResult(dream_id, ns, len(closed_ids), state_before, state_after)

        return await self._db.run_write(_op)

    async def rollback(self, dream_id: str, *, now_ms: int) -> None:
        clean_id = require_nonempty_str("dream_id", dream_id)
        ts = require_strict_pos_int("now_ms", now_ms)

        def _op(conn: sqlite3.Connection) -> None:
            row = conn.execute(
                "SELECT namespace, started_at_ms, state_hash_before, state_hash_after, delta_json, rolled_back_at_ms "
                "FROM memory_dream_runs WHERE dream_id = ?",
                (clean_id,),
            ).fetchone()
            if row is None:
                raise VerktError(f"Unknown dream_id: {clean_id}")
            if row["rolled_back_at_ms"] is not None:
                raise VerktError(f"Dream run {clean_id!r} was already rolled back")
            if ts < int(row["started_at_ms"]):
                raise VerktError("now_ms must be >= dream started_at_ms")

            ns = str(row["namespace"])
            state_before, state_after = str(row["state_hash_before"]), str(row["state_hash_after"])
            current_hash = self.compute_state_hash(conn, ns)
            if current_hash != state_after:
                raise VerktError(f"State drift detected: expected {state_after}, got {current_hash}")

            try:
                raw_delta: object = json.loads(str(row["delta_json"]))
            except json.JSONDecodeError as exc:
                raise VerktError(f"Corrupted delta_json: {exc}") from exc
            if not isinstance(raw_delta, dict):
                raise VerktError("Corrupted delta_json: expected JSON object")

            delta = cast(dict[str, object], raw_delta)
            for fid in _parse_str_list(delta, "inserted"):
                conn.execute("DELETE FROM memory_facts WHERE fact_id = ? AND namespace = ?", (fid, ns))
            for fid in _parse_str_list(delta, "closed"):
                cur = conn.execute(
                    "UPDATE memory_facts SET tx_to_ms = NULL "
                    "WHERE fact_id = ? AND namespace = ? AND trust_level = 'TRUSTED'",
                    (fid, ns),
                )
                if cur.rowcount != 1:
                    raise VerktError(f"Cannot restore fact {fid!r}: missing or modified")

            restored_hash = self.compute_state_hash(conn, ns)
            if restored_hash != state_before:
                raise VerktError(f"Post-rollback hash mismatch: expected {state_before}, got {restored_hash}")
            conn.execute("UPDATE memory_dream_runs SET rolled_back_at_ms = ? WHERE dream_id = ?", (ts, clean_id))

        await self._db.run_write(_op)

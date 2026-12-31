"""Bitemporal SQLite FTS5 memory store with quarantine isolation."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Sequence
from typing import cast

from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel, VerktError
from verkt.memory.fts import (
    DbExecutor,
    SourceKind,
    require_no_nul_str,
    require_nonempty_str,
    require_strict_pos_int,
    row_to_fact,
    sanitize_fts5_query,
)

_DbExecutor = DbExecutor
_MAX_RECALL_LIMIT = 1000

_INSERT_SQL = (
    "INSERT INTO memory_facts (fact_id, namespace, entity_key, value_text, source_kind, provenance_ref, "
    "trust_level, valid_from_ms, valid_to_ms, tx_from_ms, tx_to_ms, supersedes_id, confidence) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_ACTIVE_TRUSTED_SQL = (
    "SELECT fact_id, value_text, source_kind, provenance_ref, valid_from_ms, tx_from_ms, confidence "
    "FROM memory_facts WHERE namespace = ? AND entity_key = ? "
    "AND valid_to_ms IS NULL AND tx_to_ms IS NULL AND trust_level = 'TRUSTED'"
)
_RECALL_FTS_SQL = (
    "SELECT f.fact_id, f.namespace, f.entity_key, f.value_text, f.source_kind, f.provenance_ref, f.trust_level, "
    "f.valid_from_ms, f.tx_from_ms, f.valid_to_ms, f.tx_to_ms, f.supersedes_id, f.confidence "
    "FROM memory_facts_fts JOIN memory_facts f ON f.rowid_id = memory_facts_fts.rowid "
    "WHERE memory_facts_fts MATCH ? AND f.namespace = ? AND (? = 1 OR f.trust_level = 'TRUSTED') "
    "AND ((? IS NULL AND f.tx_to_ms IS NULL) "
    "OR (? IS NOT NULL AND f.tx_from_ms <= ? AND (f.tx_to_ms IS NULL OR f.tx_to_ms > ?))) "
    "AND ((? IS NULL AND f.valid_to_ms IS NULL) "
    "OR (? IS NOT NULL AND f.valid_from_ms <= ? AND (f.valid_to_ms IS NULL OR f.valid_to_ms > ?))) "
    "ORDER BY bm25(memory_facts_fts), f.tx_from_ms DESC LIMIT ?"
)
_RECALL_SCAN_SQL = (
    "SELECT f.fact_id, f.namespace, f.entity_key, f.value_text, f.source_kind, f.provenance_ref, f.trust_level, "
    "f.valid_from_ms, f.tx_from_ms, f.valid_to_ms, f.tx_to_ms, f.supersedes_id, f.confidence "
    "FROM memory_facts f WHERE f.namespace = ? AND (? = 1 OR f.trust_level = 'TRUSTED') "
    "AND ((? IS NULL AND f.tx_to_ms IS NULL) "
    "OR (? IS NOT NULL AND f.tx_from_ms <= ? AND (f.tx_to_ms IS NULL OR f.tx_to_ms > ?))) "
    "AND ((? IS NULL AND f.valid_to_ms IS NULL) "
    "OR (? IS NOT NULL AND f.valid_from_ms <= ? AND (f.valid_to_ms IS NULL OR f.valid_to_ms > ?))) "
    "ORDER BY f.tx_from_ms DESC LIMIT ?"
)


def _insert_fact(conn: sqlite3.Connection, f: MemoryFact) -> None:
    conn.execute(_INSERT_SQL, (
        f.fact_id, f.namespace, f.entity_key, f.value_text, f.source_kind, f.provenance_ref,
        f.trust_level.value, f.valid_from_ms, f.valid_to_ms, f.tx_from_ms, f.tx_to_ms, f.supersedes_id, f.confidence,
    ))


def _upsert_trusted_sync(conn: sqlite3.Connection, fact: MemoryFact) -> str:
    r0 = conn.execute(_ACTIVE_TRUSTED_SQL, (fact.namespace, fact.entity_key)).fetchone()
    if r0 is None:
        _insert_fact(conn, fact)
        return fact.fact_id

    r0_id, r0_valid_from = str(r0["fact_id"]), int(r0["valid_from_ms"])
    tx_now_ms = max(fact.tx_from_ms, int(r0["tx_from_ms"]))
    conn.execute("UPDATE memory_facts SET tx_to_ms = ? WHERE fact_id = ?", (tx_now_ms, r0_id))

    if fact.valid_from_ms > r0_valid_from:
        _insert_fact(
            conn,
            MemoryFact(
                fact_id=uuid.uuid4().hex, namespace=fact.namespace, entity_key=fact.entity_key,
                value_text=str(r0["value_text"]), source_kind=cast(SourceKind, str(r0["source_kind"])),
                provenance_ref=str(r0["provenance_ref"]), trust_level=TrustLevel.TRUSTED,
                valid_from_ms=r0_valid_from, valid_to_ms=fact.valid_from_ms,
                tx_from_ms=tx_now_ms, tx_to_ms=None, supersedes_id=r0_id, confidence=float(r0["confidence"]),
            ),
        )

    _insert_fact(
        conn,
        MemoryFact(
            fact_id=fact.fact_id, namespace=fact.namespace, entity_key=fact.entity_key,
            value_text=fact.value_text, source_kind=fact.source_kind, provenance_ref=fact.provenance_ref,
            trust_level=TrustLevel.TRUSTED, valid_from_ms=fact.valid_from_ms, valid_to_ms=fact.valid_to_ms,
            tx_from_ms=tx_now_ms, tx_to_ms=None, supersedes_id=r0_id, confidence=fact.confidence,
        ),
    )
    return fact.fact_id


class BitemporalMemoryStore:
    """Native bitemporal SQLite FTS5 memory store implementing verkt.domain.MemoryStore."""

    def __init__(self, db: _DbExecutor) -> None:
        self._db = db

    async def upsert(self, fact: MemoryFact) -> str:
        for k, v in (("fact_id", fact.fact_id), ("namespace", fact.namespace),
                     ("entity_key", fact.entity_key), ("provenance_ref", fact.provenance_ref)):
            require_nonempty_str(k, v)
        require_no_nul_str("value_text", fact.value_text)
        require_strict_pos_int("valid_from_ms", fact.valid_from_ms)
        require_strict_pos_int("tx_from_ms", fact.tx_from_ms)
        if fact.valid_to_ms is not None:
            require_strict_pos_int("valid_to_ms", fact.valid_to_ms)
        if fact.tx_to_ms is not None:
            require_strict_pos_int("tx_to_ms", fact.tx_to_ms)
            raise ValueError("Cannot upsert a fact with tx_to_ms already set")

        def _op(conn: sqlite3.Connection) -> str:
            if fact.trust_level == TrustLevel.QUARANTINED:
                _insert_fact(conn, fact)
                return fact.fact_id
            return _upsert_trusted_sync(conn, fact)

        return await self._db.run_write(_op)

    async def recall(self, query: MemoryQuery) -> Sequence[MemoryFact]:
        ns = require_nonempty_str("namespace", query.namespace)
        if not isinstance(cast(object, query.query_text), str):
            raise ValueError("query_text must be a string")
        if type(query.include_quarantined) is not bool:
            raise ValueError("include_quarantined must be a bool")
        limit = require_strict_pos_int("limit", query.limit)
        if limit > _MAX_RECALL_LIMIT:
            raise ValueError(f"limit must be <= {_MAX_RECALL_LIMIT}, got {limit}")
        v_ms = None if query.as_of_valid_ms is None else require_strict_pos_int("as_of_valid_ms", query.as_of_valid_ms)
        t_ms = None if query.as_of_tx_ms is None else require_strict_pos_int("as_of_tx_ms", query.as_of_tx_ms)

        base: tuple[object, ...] = (
            ns, 1 if query.include_quarantined else 0, t_ms, t_ms, t_ms, t_ms, v_ms, v_ms, v_ms, v_ms,
        )
        if query.query_text.strip():
            fts_q = sanitize_fts5_query(query.query_text)
            if not fts_q:
                return ()
            sql, params = _RECALL_FTS_SQL, (fts_q, *base, limit)
        else:
            sql, params = _RECALL_SCAN_SQL, (*base, limit)

        return await self._db.run_read(lambda c: tuple(row_to_fact(r) for r in c.execute(sql, params).fetchall()))

    async def promote_quarantined(self, fact_id: str, *, now_ms: int) -> str:
        clean_id = require_nonempty_str("fact_id", fact_id)
        ts = require_strict_pos_int("now_ms", now_ms)

        def _op(conn: sqlite3.Connection) -> str:
            qrow = conn.execute(
                "SELECT namespace, entity_key, value_text, source_kind, provenance_ref, "
                "valid_from_ms, valid_to_ms, tx_from_ms, confidence FROM memory_facts "
                "WHERE fact_id = ? AND trust_level = 'QUARANTINED' AND tx_to_ms IS NULL",
                (clean_id,),
            ).fetchone()
            if qrow is None:
                raise VerktError(f"Active quarantined fact not found: {clean_id}")
            tx_now = max(ts, int(qrow["tx_from_ms"]))
            conn.execute("UPDATE memory_facts SET tx_to_ms = ? WHERE fact_id = ?", (tx_now, clean_id))
            promoted = MemoryFact(
                fact_id=uuid.uuid4().hex, namespace=str(qrow["namespace"]), entity_key=str(qrow["entity_key"]),
                value_text=str(qrow["value_text"]), source_kind=cast(SourceKind, str(qrow["source_kind"])),
                provenance_ref=str(qrow["provenance_ref"]), trust_level=TrustLevel.TRUSTED,
                valid_from_ms=int(qrow["valid_from_ms"]),
                valid_to_ms=None if qrow["valid_to_ms"] is None else int(qrow["valid_to_ms"]),
                tx_from_ms=tx_now, tx_to_ms=None, supersedes_id=clean_id, confidence=float(qrow["confidence"]),
            )
            return _upsert_trusted_sync(conn, promoted)

        return await self._db.run_write(_op)

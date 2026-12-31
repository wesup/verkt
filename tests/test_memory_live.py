"""Live SQLite WAL + FTS5 tests for Verkt Wave 3a.1 memory module (0 mocks)."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel, VerktError
from verkt.domain.protocols import MemoryStore
from verkt.memory import BitemporalMemoryStore, DreamConsolidator, DreamResult, sanitize_fts5_query
from verkt.storage.engine import SqliteEngine


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[SqliteEngine]:
    eng = SqliteEngine(tmp_path / "verkt.db")
    await eng.migrate()
    try:
        yield eng
    finally:
        await eng.close()


def _fact(
    fact_id: str,
    *,
    namespace: str = "ns:main",
    entity_key: str = "city",
    value_text: str = "Berlin",
    source_kind: str = "user_explicit",
    provenance_ref: str = "turn:1",
    trust_level: TrustLevel = TrustLevel.TRUSTED,
    valid_from_ms: int = 1000,
    tx_from_ms: int = 1000,
) -> MemoryFact:
    return MemoryFact(
        fact_id=fact_id,
        namespace=namespace,
        entity_key=entity_key,
        value_text=value_text,
        source_kind=source_kind,  # type: ignore[arg-type]
        provenance_ref=provenance_ref,
        trust_level=trust_level,
        valid_from_ms=valid_from_ms,
        tx_from_ms=tx_from_ms,
    )


async def test_bitemporal_time_travel_and_backdated_correction(engine: SqliteEngine) -> None:
    store = BitemporalMemoryStore(engine)
    assert isinstance(store, MemoryStore)

    # R0 at V0=1000, T0=1000
    r0 = _fact("r0", value_text="Berlin", valid_from_ms=1000, tx_from_ms=1000)
    assert await store.upsert(r0) == "r0"

    # Update at T1=5000 with V1=3000 > V0
    r2 = _fact("r2", value_text="Tokyo", valid_from_ms=3000, tx_from_ms=5000)
    assert await store.upsert(r2) == "r2"

    # Slice 1: as_of_tx=T0 (1000) -> R0 (valid_to_ms still NULL, tx_to_ms == 5000)
    at_t0 = await store.recall(MemoryQuery(namespace="ns:main", query_text="", as_of_tx_ms=1000))
    assert len(at_t0) == 1
    assert at_t0[0].fact_id == "r0"
    assert at_t0[0].value_text == "Berlin"
    assert at_t0[0].valid_to_ms is None
    assert at_t0[0].tx_to_ms == 5000

    # Slice 2: as_of_tx=T1 (5000), as_of_valid=V0 (1000) -> R1 [1000, 3000)
    at_t1_v0 = await store.recall(
        MemoryQuery(namespace="ns:main", query_text="", as_of_tx_ms=5000, as_of_valid_ms=1000)
    )
    assert len(at_t1_v0) == 1
    r1 = at_t1_v0[0]
    assert r1.fact_id not in {"r0", "r2"}
    assert r1.value_text == "Berlin"
    assert r1.valid_from_ms == 1000
    assert r1.valid_to_ms == 3000
    assert r1.tx_from_ms == 5000
    assert r1.tx_to_ms is None
    assert r1.supersedes_id == "r0"

    # Half-open boundary: as_of_valid_ms == V1 (3000) returns R2, not R1
    at_v1 = await store.recall(MemoryQuery(namespace="ns:main", query_text="", as_of_valid_ms=3000))
    assert [f.fact_id for f in at_v1] == ["r2"]

    # Slice 3: current -> R2
    current = await store.recall(MemoryQuery(namespace="ns:main", query_text=""))
    assert len(current) == 1
    assert current[0].fact_id == "r2"
    assert current[0].value_text == "Tokyo"
    assert current[0].supersedes_id == "r0"

    # Backdated correction (V2 <= V1) must NOT insert an invalid R1 slice
    r3 = _fact("r3", value_text="Kyoto", valid_from_ms=2000, tx_from_ms=6000)
    assert await store.upsert(r3) == "r3"
    after_backdate = await store.recall(MemoryQuery(namespace="ns:main", query_text=""))
    assert [f.fact_id for f in after_backdate] == ["r3"]
    assert after_backdate[0].supersedes_id == "r2"

    # Clamped tx_from_ms when incoming tx_from_ms < R0.tx_from_ms obeys CHECK(tx_to_ms >= tx_from_ms)
    r4 = _fact("r4", value_text="Osaka", valid_from_ms=4000, tx_from_ms=5500)
    assert await store.upsert(r4) == "r4"
    latest = await store.recall(MemoryQuery(namespace="ns:main", query_text=""))
    assert len(latest) == 1
    assert latest[0].fact_id == "r4"
    assert latest[0].tx_from_ms == 6000


async def test_adversarial_fts5_and_fail_closed_boundaries(engine: SqliteEngine) -> None:
    store = BitemporalMemoryStore(engine)
    await store.upsert(_fact("f1", entity_key="db", value_text="SQLite WAL mode with FTS5 search", tx_from_ms=1000))
    await store.upsert(
        _fact("f2", entity_key="fts", value_text="FTS5 FTS5 FTS5 bm25 ranking in SQLite", tx_from_ms=2000)
    )

    # Pure operators and special characters -> sanitized to empty, no OperationalError
    for payload in (
        "AND OR NOT NEAR",
        '*** ^^^ ::: """ \x00 () []',
        'AND "NOT"* ^ : \x00 NEAR/3',
    ):
        assert sanitize_fts5_query(payload) == ""
        res = await store.recall(MemoryQuery(namespace="ns:main", query_text=payload))
        assert list(res) == []

    # Mixed adversarial tokens + real keyword still matches safely
    mixed = await store.recall(MemoryQuery(namespace="ns:main", query_text='AND "WAL"* : ^ \x00 NOT'))
    assert [f.fact_id for f in mixed] == ["f1"]

    # BM25 ranking orders denser FTS5 match first
    ranked = await store.recall(MemoryQuery(namespace="ns:main", query_text="FTS5"))
    assert [f.fact_id for f in ranked] == ["f2", "f1"]

    # Empty/whitespace query returns active namespace facts ordered by tx_from_ms DESC
    all_active = await store.recall(MemoryQuery(namespace="ns:main", query_text="   "))
    assert [f.fact_id for f in all_active] == ["f2", "f1"]

    # 50 KB adversarial garbage must sanitize in < 50ms (ReDoS-free)
    garbage_50kb = ('AND OR NOT NEAR * ^ : " \x00 ' * 2000)[:51_200]
    t0 = time.perf_counter()
    assert sanitize_fts5_query(garbage_50kb) == ""
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Sanitization took {elapsed_ms:.2f}ms (cap 50ms)"

    long_tokens_50kb = ("token" + "x" * 200 + " ") * 250
    t1 = time.perf_counter()
    sanitized_long = sanitize_fts5_query(long_tokens_50kb)
    elapsed_long_ms = (time.perf_counter() - t1) * 1000.0
    assert elapsed_long_ms < 50.0
    assert len(sanitized_long.split()) <= 32

    # Fail-closed on bool / <=0 / int64 overflow in as_of_valid_ms, as_of_tx_ms, limit
    bad_queries = [
        MemoryQuery(namespace="ns:main", query_text="", limit=0),
        MemoryQuery(namespace="ns:main", query_text="", limit=-5),
        MemoryQuery(namespace="ns:main", query_text="", limit=True),  # type: ignore[arg-type]
        MemoryQuery(namespace="ns:main", query_text="", as_of_valid_ms=0),
        MemoryQuery(namespace="ns:main", query_text="", as_of_valid_ms=-1),
        MemoryQuery(namespace="ns:main", query_text="", as_of_valid_ms=True),  # type: ignore[arg-type]
        MemoryQuery(namespace="ns:main", query_text="", as_of_tx_ms=0),
        MemoryQuery(namespace="ns:main", query_text="", as_of_tx_ms=False),  # type: ignore[arg-type]
        MemoryQuery(namespace="ns:main", query_text="", as_of_tx_ms=1 << 63),
        MemoryQuery(namespace="", query_text=""),
    ]
    for q in bad_queries:
        with pytest.raises(ValueError):
            await store.recall(q)

    # Fail-closed on int64 overflow in valid_to_ms / tx_to_ms (ValueError, not OverflowError)
    with pytest.raises(ValueError):
        await store.upsert(
            MemoryFact(
                fact_id="f-overflow-vt",
                namespace="ns:main",
                entity_key="ov",
                value_text="overflow",
                source_kind="user_explicit",
                provenance_ref="turn:ov",
                trust_level=TrustLevel.TRUSTED,
                valid_from_ms=1000,
                valid_to_ms=1 << 63,
                tx_from_ms=1000,
            )
        )
    with pytest.raises(ValueError):
        await store.upsert(
            MemoryFact(
                fact_id="f-overflow-tt",
                namespace="ns:main",
                entity_key="ov2",
                value_text="overflow",
                source_kind="user_explicit",
                provenance_ref="turn:ov2",
                trust_level=TrustLevel.TRUSTED,
                valid_from_ms=1000,
                tx_from_ms=1000,
                tx_to_ms=1 << 63,
            )
        )


async def test_quarantined_taint_isolation_and_promotion(engine: SqliteEngine) -> None:
    store = BitemporalMemoryStore(engine)
    dream = DreamConsolidator(engine)

    await store.upsert(_fact("t1", entity_key="env", value_text="staging", trust_level=TrustLevel.TRUSTED))
    await store.upsert(
        _fact(
            "q1",
            entity_key="env",
            value_text="production",
            source_kind="tool_output",
            trust_level=TrustLevel.QUARANTINED,
            valid_from_ms=2000,
            tx_from_ms=2000,
        )
    )
    await store.upsert(
        _fact(
            "q2",
            entity_key="env_dup",
            value_text="staging",
            source_kind="tool_output",
            trust_level=TrustLevel.QUARANTINED,
            valid_from_ms=2100,
            tx_from_ms=2100,
        )
    )

    # Default recall hides QUARANTINED and preserves TRUSTED intact
    trusted_only = await store.recall(MemoryQuery(namespace="ns:main", query_text=""))
    assert [f.fact_id for f in trusted_only] == ["t1"]
    assert trusted_only[0].value_text == "staging"

    # include_quarantined=True reveals QUARANTINED facts
    with_q = await store.recall(MemoryQuery(namespace="ns:main", query_text="", include_quarantined=True))
    assert {f.fact_id for f in with_q} == {"t1", "q1", "q2"}

    # Dream consolidation NEVER promotes or touches QUARANTINED
    res = await dream.consolidate("ns:main", now_ms=3000)
    assert res.consolidated_count == 0
    assert res.state_hash_before == res.state_hash_after
    still_trusted = await store.recall(MemoryQuery(namespace="ns:main", query_text=""))
    assert [f.fact_id for f in still_trusted] == ["t1"]

    # Explicit promote_quarantined supersedes active TRUSTED fact
    promoted_id = await store.promote_quarantined("q1", now_ms=4000)
    assert promoted_id != "q1"
    after_promote = await store.recall(MemoryQuery(namespace="ns:main", query_text=""))
    assert len(after_promote) == 1
    assert after_promote[0].fact_id == promoted_id
    assert after_promote[0].value_text == "production"
    assert after_promote[0].trust_level == TrustLevel.TRUSTED

    # Re-promoting already closed quarantined fact fails closed with VerktError
    with pytest.raises(VerktError):
        await store.promote_quarantined("q1", now_ms=4100)


async def test_dream_consolidation_and_atomic_rollback(engine: SqliteEngine) -> None:
    store = BitemporalMemoryStore(engine)
    dream = DreamConsolidator(engine)
    ns = "dream:ns"

    # Two active TRUSTED facts with duplicate normalized value_text + one distinct + one QUARANTINED
    await store.upsert(_fact("t-old", namespace=ns, entity_key="k1", value_text="Use WAL Mode", tx_from_ms=1000))
    await store.upsert(_fact("t-new", namespace=ns, entity_key="k2", value_text="  use   wal mode ", tx_from_ms=2000))
    await store.upsert(_fact("t-other", namespace=ns, entity_key="k3", value_text="Enable FTS5", tx_from_ms=1500))
    await store.upsert(
        _fact(
            "q-keep",
            namespace=ns,
            entity_key="k4",
            value_text="use wal mode",
            trust_level=TrustLevel.QUARANTINED,
            tx_from_ms=2500,
        )
    )

    hash_before = await engine.run_read(lambda c: dream.compute_state_hash(c, ns))
    result = await dream.consolidate(ns, now_ms=3000)

    assert isinstance(result, DreamResult)
    assert result.namespace == ns
    assert result.consolidated_count == 1
    assert result.state_hash_before == hash_before
    assert result.state_hash_after != hash_before
    assert await engine.run_read(lambda c: dream.compute_state_hash(c, ns)) == result.state_hash_after

    # Older duplicate t-old is closed; t-new, t-other remain active TRUSTED; q-keep untouched
    active_trusted = await store.recall(MemoryQuery(namespace=ns, query_text=""))
    assert {f.fact_id for f in active_trusted} == {"t-new", "t-other"}
    active_all = await store.recall(MemoryQuery(namespace=ns, query_text="", include_quarantined=True))
    assert {f.fact_id for f in active_all} == {"t-new", "t-other", "q-keep"}

    # Atomic rollback restores exact state_hash_before and original active facts
    await dream.rollback(result.dream_id, now_ms=3500)
    assert await engine.run_read(lambda c: dream.compute_state_hash(c, ns)) == hash_before
    restored = await store.recall(MemoryQuery(namespace=ns, query_text=""))
    assert {f.fact_id for f in restored} == {"t-old", "t-new", "t-other"}

    # Repeated rollback must fail closed with VerktError
    with pytest.raises(VerktError, match="already rolled back"):
        await dream.rollback(result.dream_id, now_ms=3600)

    # Unknown dream_id must fail closed with VerktError
    with pytest.raises(VerktError, match="Unknown dream_id"):
        await dream.rollback("nonexistent-dream-id", now_ms=3600)

    # Drift detection: modifying TRUSTED state after dream blocks rollback atomically
    result2 = await dream.consolidate(ns, now_ms=4000)
    await store.upsert(_fact("t-drift", namespace=ns, entity_key="k9", value_text="New fact", tx_from_ms=4500))
    hash_drifted = await engine.run_read(lambda c: dream.compute_state_hash(c, ns))

    with pytest.raises(VerktError, match="State drift detected"):
        await dream.rollback(result2.dream_id, now_ms=4600)

    # Failed rollback must not mutate state or mark rolled_back_at_ms
    assert await engine.run_read(lambda c: dream.compute_state_hash(c, ns)) == hash_drifted

    def _is_rolled_back(conn: sqlite3.Connection) -> object:
        row = conn.execute(
            "SELECT rolled_back_at_ms FROM memory_dream_runs WHERE dream_id = ?",
            (result2.dream_id,),
        ).fetchone()
        return row["rolled_back_at_ms"]

    assert await engine.run_read(_is_rolled_back) is None

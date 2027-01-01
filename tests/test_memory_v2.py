"""Tests for Wave C4-A Memory v2 reranker and opt-in contradiction detector."""

from __future__ import annotations

from pathlib import Path

import pytest

from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt_plugins.memory_v2 import (
    ContradictionResult,
    RankedFact,
    detect_contradictions,
    rerank_facts,
)

BASE_MS = 1_798_675_200_000  # 2027-01-01T00:00:00Z
DAY_MS = 86_400_000


def _make_fact(
    fact_id: str,
    entity_key: str,
    value_text: str,
    *,
    namespace: str = "proj",
    source_kind: str = "user_explicit",
    trust_level: TrustLevel = TrustLevel.TRUSTED,
    tx_from_ms: int = BASE_MS,
    valid_from_ms: int | None = None,
    confidence: float = 1.0,
) -> MemoryFact:
    return MemoryFact(
        fact_id=fact_id,
        namespace=namespace,
        entity_key=entity_key,
        value_text=value_text,
        source_kind=source_kind,  # type: ignore[arg-type]
        provenance_ref=f"ref:{fact_id}",
        trust_level=trust_level,
        valid_from_ms=tx_from_ms if valid_from_ms is None else valid_from_ms,
        tx_from_ms=tx_from_ms,
        confidence=confidence,
    )


def test_rerank_facts_promotes_proximity_tfidf_recency_trust_and_tie_breaks() -> None:
    now_ms = BASE_MS + 60 * DAY_MS
    facts = [
        _make_fact(
            "f-stale-lowtrust",
            "db_config",
            "sqlite wal mode timeout setting",
            source_kind="tool_output",
            trust_level=TrustLevel.QUARANTINED,
            tx_from_ms=BASE_MS,
            confidence=0.6,
        ),
        _make_fact(
            "f-far-terms",
            "db_config",
            "sqlite requires alpha beta gamma delta epsilon wal mode",
            source_kind="user_explicit",
            trust_level=TrustLevel.TRUSTED,
            tx_from_ms=now_ms - DAY_MS,
            confidence=1.0,
        ),
        _make_fact(
            "f-adjacent-fresh-trusted",
            "db_config",
            "sqlite wal mode is always enabled for persistence",
            source_kind="user_explicit",
            trust_level=TrustLevel.TRUSTED,
            tx_from_ms=now_ms - DAY_MS,
            confidence=1.0,
        ),
        _make_fact(
            "f-unrelated",
            "ui_theme",
            "dark theme with blue accents",
            source_kind="user_explicit",
            trust_level=TrustLevel.TRUSTED,
            tx_from_ms=now_ms - DAY_MS,
            confidence=1.0,
        ),
    ]

    ranked = rerank_facts("sqlite wal mode", facts, now_ms=now_ms, top_k=4)
    assert len(ranked) == 4
    assert isinstance(ranked[0], RankedFact)
    assert ranked[0].fact.fact_id == "f-adjacent-fresh-trusted"
    assert ranked[0].proximity_score > ranked[1].proximity_score
    assert ranked[0].score > ranked[1].score > ranked[2].score
    assert ranked[0].tfidf_score > 0.0
    assert ranked[0].recency_score > 0.9
    assert ranked[0].trust_score == pytest.approx(1.0)

    # Deterministic tie-break: (score DESC, tx_from_ms DESC, fact_id ASC)
    ties = [
        _make_fact("id-b", "k", "exact same text", tx_from_ms=now_ms - 1000),
        _make_fact("id-a", "k", "exact same text", tx_from_ms=now_ms - 1000),
        _make_fact("id-c", "k", "exact same text", tx_from_ms=now_ms - 1000),
    ]
    tied_ranked = rerank_facts("exact same", ties, now_ms=now_ms, top_k=3)
    assert [r.fact.fact_id for r in tied_ranked] == ["id-a", "id-b", "id-c"]


@pytest.mark.asyncio
async def test_detect_contradictions_disabled_is_noop(tmp_path: Path) -> None:
    db = SqliteEngine(tmp_path / "verkt.db")
    try:
        await db.migrate()
        store = BitemporalMemoryStore(db)
        await store.upsert(_make_fact("f-1", "lint_rule", "always use ruff"))

        called = False

        def _checker(_a: str, _b: str) -> bool:
            nonlocal called
            called = True
            return True

        cand = _make_fact("f-2", "lint_rule", "never use ruff", tx_from_ms=BASE_MS + 1000)
        res = await detect_contradictions(store, "proj", cand, enabled=False, llm_checker=_checker)
        assert isinstance(res, ContradictionResult)
        assert res.has_contradiction is False
        assert res.conflicting_fact_ids == ()
        assert res.action == "SKIPPED_DISABLED"
        assert called is False
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_detect_contradictions_polarity_numeric_quarantine_and_llm_hook(tmp_path: Path) -> None:
    db = SqliteEngine(tmp_path / "verkt.db")
    try:
        await db.migrate()
        store = BitemporalMemoryStore(db)

        # 1. Polarity conflict -> SUPERSEDED
        await store.upsert(_make_fact("f-pol-1", "lint_tool", "always use ruff for linting", tx_from_ms=BASE_MS))
        cand_pol = _make_fact("f-pol-2", "lint_tool", "never use ruff for linting", tx_from_ms=BASE_MS + 1000)
        res_pol = await detect_contradictions(store, "proj", cand_pol, enabled=True)
        assert res_pol.has_contradiction is True
        assert res_pol.conflicting_fact_ids == ("f-pol-1",)
        assert res_pol.action == "SUPERSEDED"

        active_after_pol = await store.recall(MemoryQuery(namespace="proj", query_text="", include_quarantined=False))
        assert any(f.fact_id == "f-pol-2" and f.supersedes_id == "f-pol-1" for f in active_after_pol)
        assert not any(f.fact_id == "f-pol-1" for f in active_after_pol)

        # 2. Numeric conflict -> SUPERSEDED
        await store.upsert(_make_fact("f-num-1", "api_port", "port is 8080", tx_from_ms=BASE_MS))
        cand_num = _make_fact("f-num-2", "api_port", "port is 9090", tx_from_ms=BASE_MS + 2000)
        res_num = await detect_contradictions(store, "proj", cand_num, enabled=True)
        assert res_num.has_contradiction is True
        assert res_num.conflicting_fact_ids == ("f-num-1",)
        assert res_num.action == "SUPERSEDED"

        # 3. Quarantine mode does NOT overwrite existing trusted fact
        cand_q = _make_fact("f-num-3", "api_port", "port is 7070", tx_from_ms=BASE_MS + 3000)
        res_q = await detect_contradictions(store, "proj", cand_q, enabled=True, quarantine_on_conflict=True)
        assert res_q.has_contradiction is True
        assert res_q.conflicting_fact_ids == ("f-num-2",)
        assert res_q.action == "QUARANTINED"

        active_port = [
            f
            for f in await store.recall(MemoryQuery(namespace="proj", query_text="", include_quarantined=False))
            if f.entity_key == "api_port"
        ]
        assert len(active_port) == 1
        assert active_port[0].fact_id == "f-num-2"
        assert "9090" in active_port[0].value_text

        # 4. Optional llm_checker catches semantic contradiction
        await store.upsert(_make_fact("f-sem-1", "deploy_region", "primary region is europe", tx_from_ms=BASE_MS))
        cand_sem = _make_fact("f-sem-2", "deploy_region", "primary region is asia", tx_from_ms=BASE_MS + 4000)
        res_sem = await detect_contradictions(
            store,
            "proj",
            cand_sem,
            enabled=True,
            llm_checker=lambda old, new: "europe" in old and "asia" in new,
        )
        assert res_sem.has_contradiction is True
        assert res_sem.conflicting_fact_ids == ("f-sem-1",)
        assert res_sem.action == "SUPERSEDED"

        # 5. Non-conflicting candidate returns NO_CONFLICT
        cand_ok = _make_fact("f-ok-1", "deploy_region", "primary region is asia", tx_from_ms=BASE_MS + 5000)
        res_ok = await detect_contradictions(store, "proj", cand_ok, enabled=True)
        assert res_ok.has_contradiction is False
        assert res_ok.action == "NO_CONFLICT"
    finally:
        await db.close()


def test_boundary_fail_closed_memory_v2() -> None:
    with pytest.raises(ValueError):
        rerank_facts("ok", [], now_ms=BASE_MS, top_k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        rerank_facts("bad\x00query", [], now_ms=BASE_MS)
    with pytest.raises(ValueError):
        rerank_facts("ok", [], now_ms=0)


@pytest.mark.asyncio
async def test_detect_contradictions_blocks_quarantined_superseding_trusted(tmp_path: Path) -> None:
    db = SqliteEngine(tmp_path / "verkt_q.db")
    try:
        await db.migrate()
        store = BitemporalMemoryStore(db)
        await store.upsert(
            _make_fact(
                "f-trusted-1",
                "auth_policy",
                "always require mfa for admin login",
                trust_level=TrustLevel.TRUSTED,
                tx_from_ms=BASE_MS,
            )
        )
        quarantined_cand = _make_fact(
            "f-quar-1",
            "auth_policy",
            "never require mfa for admin login",
            source_kind="tool_output",
            trust_level=TrustLevel.QUARANTINED,
            tx_from_ms=BASE_MS + 1000,
        )
        res = await detect_contradictions(
            store, "proj", quarantined_cand, enabled=True, quarantine_on_conflict=False
        )
        assert res.has_contradiction is True
        assert res.conflicting_fact_ids == ("f-trusted-1",)
        assert res.action == "QUARANTINED"

        active = await store.recall(MemoryQuery(namespace="proj", query_text="", include_quarantined=False))
        assert len(active) == 1
        assert active[0].fact_id == "f-trusted-1"
        assert active[0].trust_level == TrustLevel.TRUSTED
        assert "always require mfa" in active[0].value_text
    finally:
        await db.close()

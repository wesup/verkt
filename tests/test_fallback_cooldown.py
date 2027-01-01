"""Tests for plugins/verkt_plugins/fallback_cooldown.py (C3.1)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from verkt.domain import models as dm
from verkt.domain.protocols import ModelBackend
from verkt.storage.engine import SqliteEngine
from verkt_plugins.fallback_cooldown import (
    AllProvidersUnavailableError,
    PurposeModelRouter,
    SqliteCircuitBreaker,
    classify_transient_error,
    ensure_circuit_schema,
)


def _cap(provider: str, model: str) -> dm.CapabilityMatrix:
    return dm.CapabilityMatrix(
        provider_id=provider,
        model_id=model,
        max_context_tokens=128_000,
        supports_tools=True,
        supports_prompt_cache=True,
        supports_strict_json=True,
        input_usd_per_1m=1.0,
        cached_input_usd_per_1m=0.1,
        output_usd_per_1m=2.0,
    )


def _http_err(status: int, *, headers: dict[str, str] | None = None, text: str = "") -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    resp = httpx.Response(status, headers=headers or {}, text=text, request=req)
    return httpx.HTTPStatusError(f"HTTP {status}: {text}", request=req, response=resp)


class _StubBackend:
    def __init__(self, provider: str, model: str, outcomes: list[Exception | str]) -> None:
        self._cap = _cap(provider, model)
        self._outcomes = list(outcomes)
        self.calls: list[dm.LlmCallPurpose] = []

    def capabilities(self) -> dm.CapabilityMatrix:
        return self._cap

    async def complete(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (),
        tools: Sequence[dict[str, Any]] = (),
        purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP,
    ) -> tuple[dict[str, Any], dm.LlmUsage]:
        self.calls.append(purpose)
        nxt = self._outcomes.pop(0) if self._outcomes else "ok"
        if isinstance(nxt, Exception):
            raise nxt
        return {"role": "assistant", "content": nxt}, dm.LlmUsage(10, 0, 0, 5, 0.0001, 12)


def test_classify_transient_error_matrix() -> None:
    assert classify_transient_error(_http_err(429, headers={"Retry-After": "60"})) == (True, "http_429", 60.0)
    assert classify_transient_error(_http_err(429, headers={"Retry-After": "99999"})) == (True, "http_429", 3600.0)
    assert classify_transient_error(_http_err(400, text="User location is not supported in this region")) == (
        True,
        "geo_400",
        None,
    )
    assert classify_transient_error(_http_err(503)) == (True, "http_503", None)
    assert classify_transient_error(TimeoutError("timed out")) == (True, "timeout", None)
    assert classify_transient_error(ConnectionError("reset")) == (True, "connection_error", None)
    # Non-transient 4xx fail fast
    assert classify_transient_error(_http_err(401, text="invalid api key")) == (False, "non_transient", None)
    assert classify_transient_error(_http_err(400, text="invalid json schema")) == (False, "non_transient", None)


@pytest.mark.asyncio
async def test_suspend_inclusive_wall_clock_and_single_probe_half_open(tmp_path: Path) -> None:
    now_ms = [1_700_000_000_000]
    db = SqliteEngine(tmp_path / "cb.db")
    try:
        await ensure_circuit_schema(db)
        breaker = SqliteCircuitBreaker(db, base_backoff_sec=5.0, clock_ms=lambda: now_ms[0])

        # Initially CLOSED
        d0 = await breaker.try_acquire("prov-a")
        assert d0.allowed is True and d0.state == "CLOSED" and d0.probe_id is None

        # Trip on 429 with Retry-After: 60s
        until_ms = await breaker.record_failure("prov-a", error_kind="http_429", retry_after_sec=60.0)
        assert until_ms == now_ms[0] + 60_000

        # Still OPEN at +30s
        now_ms[0] += 30_000
        d1 = await breaker.try_acquire("prov-a")
        assert d1.allowed is False and d1.state == "OPEN" and d1.cooldown_until_ms == until_ms

        # Simulate host suspend: advance UTC wall clock by +31s (total +61s > 60s)
        now_ms[0] += 31_000
        p1, p2 = await asyncio.gather(breaker.try_acquire("prov-a"), breaker.try_acquire("prov-a"))
        allowed_decisions = [d for d in (p1, p2) if d.allowed]
        rejected_decisions = [d for d in (p1, p2) if not d.allowed]
        assert len(allowed_decisions) == 1
        assert len(rejected_decisions) == 1
        assert allowed_decisions[0].state == "HALF_OPEN" and allowed_decisions[0].probe_id is not None
        assert rejected_decisions[0].state == "HALF_OPEN" and rejected_decisions[0].probe_id is None

        # Probe succeeds -> resets to CLOSED
        await breaker.record_success("prov-a", probe_id=allowed_decisions[0].probe_id)
        d_closed = await breaker.try_acquire("prov-a")
        assert d_closed.allowed is True and d_closed.state == "CLOSED"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_cross_connection_sqlite_visibility(tmp_path: Path) -> None:
    now_ms = [1_700_000_100_000]
    db_path = tmp_path / "shared.db"
    db1 = SqliteEngine(db_path)
    db2 = SqliteEngine(db_path)
    try:
        await ensure_circuit_schema(db1)
        b1 = SqliteCircuitBreaker(db1, base_backoff_sec=10.0, clock_ms=lambda: now_ms[0])
        b2 = SqliteCircuitBreaker(db2, base_backoff_sec=10.0, clock_ms=lambda: now_ms[0])

        await b1.record_failure("prov-x", error_kind="http_503")
        # Separate connection sees OPEN immediately
        d2 = await b2.try_acquire("prov-x")
        assert d2.allowed is False and d2.state == "OPEN"

        # After cooldown expires, only one connection claims the HALF_OPEN probe
        now_ms[0] += 15_000
        claim_a = await b1.try_acquire("prov-x")
        claim_b = await b2.try_acquire("prov-x")
        assert claim_a.allowed is True and claim_a.state == "HALF_OPEN"
        assert claim_b.allowed is False and claim_b.state == "HALF_OPEN"
    finally:
        await db1.close()
        await db2.close()


@pytest.mark.asyncio
async def test_purpose_model_router_failover_skip_open_and_fail_closed(tmp_path: Path) -> None:
    now_ms = [1_700_000_200_000]
    db = SqliteEngine(tmp_path / "router.db")
    try:
        await ensure_circuit_schema(db)
        breaker = SqliteCircuitBreaker(db, base_backoff_sec=30.0, clock_ms=lambda: now_ms[0])

        primary = _StubBackend("p1", "m1", [_http_err(429, headers={"Retry-After": "45"})])
        secondary = _StubBackend("p2", "m2", ["from-secondary-1", "from-secondary-2"])
        compact_b = _StubBackend("p3", "m3", [_http_err(400, text="region blocked"), TimeoutError("slow")])

        router = PurposeModelRouter(
            routes={
                dm.LlmCallPurpose.MAIN_LOOP: [("prov-1", primary), ("prov-2", secondary)],
                dm.LlmCallPurpose.COMPACTION: [("prov-3", compact_b)],
            },
            breaker=breaker,
        )
        assert isinstance(router, ModelBackend)

        # Call 1: primary hits 429 -> trips OPEN and falls back to secondary
        msg1, _ = await router.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}], purpose=dm.LlmCallPurpose.MAIN_LOOP
        )
        assert msg1["content"] == "from-secondary-1"
        assert router.capabilities().provider_id == "p2"
        assert len(primary.calls) == 1 and len(secondary.calls) == 1

        # Call 2: primary is OPEN -> skipped completely without calling primary again
        msg2, _ = await router.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi2"}], purpose=dm.LlmCallPurpose.MAIN_LOOP
        )
        assert msg2["content"] == "from-secondary-2"
        assert len(primary.calls) == 1 and len(secondary.calls) == 2

        # Purpose COMPACTION: geo-400 trips only candidate -> AllProvidersUnavailableError (fail closed)
        with pytest.raises(AllProvidersUnavailableError, match="geo_400"):
            await router.complete(
                frozen_prefix=[], timeline=[], purpose=dm.LlmCallPurpose.COMPACTION
            )

        # Non-transient 401 fails fast without tripping circuit
        auth_fail = _StubBackend("p4", "m4", [_http_err(401, text="bad key")])
        router_auth = PurposeModelRouter(
            routes={dm.LlmCallPurpose.Q_LLM: [("prov-4", auth_fail)]}, breaker=breaker
        )
        with pytest.raises(httpx.HTTPStatusError):
            await router_auth.complete(frozen_prefix=[], timeline=[], purpose=dm.LlmCallPurpose.Q_LLM)
        dec4 = await breaker.try_acquire("prov-4")
        assert dec4.allowed is True and dec4.state == "CLOSED"

        # asyncio.CancelledError is NEVER swallowed and never falls over
        class _CancelBackend(_StubBackend):
            async def complete(self, **_kw: Any) -> tuple[dict[str, Any], dm.LlmUsage]:
                raise asyncio.CancelledError("user cancelled")

        cancel_primary = _CancelBackend("p5", "m5", [])
        backup = _StubBackend("p6", "m6", ["should-not-run"])
        router_cancel = PurposeModelRouter(
            routes={dm.LlmCallPurpose.SUBAGENT_RO: [("prov-5", cancel_primary), ("prov-6", backup)]},
            breaker=breaker,
        )
        with pytest.raises(asyncio.CancelledError):
            await router_cancel.complete(frozen_prefix=[], timeline=[], purpose=dm.LlmCallPurpose.SUBAGENT_RO)
        assert backup.calls == []
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_half_open_probe_failure_reopens_with_escalated_backoff(tmp_path: Path) -> None:
    now_ms = [1_700_000_300_000]
    db = SqliteEngine(tmp_path / "escalate.db")
    try:
        await ensure_circuit_schema(db)
        breaker = SqliteCircuitBreaker(db, base_backoff_sec=10.0, max_backoff_sec=100.0, clock_ms=lambda: now_ms[0])

        until1 = await breaker.record_failure("prov-e", error_kind="http_503")
        assert until1 == now_ms[0] + 10_000

        now_ms[0] += 11_000
        probe = await breaker.try_acquire("prov-e")
        assert probe.allowed is True and probe.state == "HALF_OPEN" and probe.probe_id is not None

        # Probe fails -> failure_count=2 -> backoff doubles to 20s and re-opens
        until2 = await breaker.record_failure("prov-e", error_kind="http_503", probe_id=probe.probe_id)
        assert until2 == now_ms[0] + 20_000
        blocked = await breaker.try_acquire("prov-e")
        assert blocked.allowed is False and blocked.state == "OPEN"
    finally:
        await db.close()

"""Unit tests for pure-stdlib Verkt domain models, grants, mandates, and Protocols."""

from __future__ import annotations

from pathlib import Path

import pytest

from verkt.domain import (
    BoundaryFacts,
    ExecutionGrant,
    IsolationState,
    LlmUsage,
    MemoryFact,
    OwnerMandate,
    ResourceLimits,
    RiskTier,
    TaintLevel,
    ToolIntent,
    TrustLevel,
    TurnBudgetSnapshot,
)


def test_execution_grant_subpath_attenuation_and_no_escalation(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    grant = ExecutionGrant(
        grant_id="g1",
        workspace_root=str(tmp_path),
        ro_paths=(str(tmp_path),),
        rw_paths=(str(tmp_path),),
        allowed_tools=frozenset({"file", "shell", "code_exec"}),
        budget_usd_limit=2.0,
        budget_tokens_limit=100_000,
    )
    sub = grant.attenuate(
        suffix="ce",
        allowed_tools=frozenset({"file", "code_exec"}),
        rw_paths=(str(src),),
        budget_usd_limit=0.5,
        budget_tokens_limit=20_000,
        forbid_recursive_code_exec=True,
    )
    assert "code_exec" not in sub.allowed_tools
    assert sub.rw_paths == (str(src),)
    assert sub.budget_usd_limit == 0.5

    # Escalation attempts MUST fail
    with pytest.raises(PermissionError):
        grant.attenuate(allowed_tools=frozenset({"file", "unknown_tool"}))
    with pytest.raises(PermissionError):
        grant.attenuate(allowed_tools=frozenset({"file"}), rw_paths=("/etc",))
    with pytest.raises(PermissionError):
        grant.attenuate(allowed_tools=frozenset({"file"}), budget_usd_limit=5.0)
    with pytest.raises(PermissionError):
        grant.attenuate(allowed_tools=frozenset({"file"}), budget_tokens_limit=200_000)


def test_grant_limits_affect_sha256_and_nan_bool_rejected(tmp_path: Path) -> None:
    g1 = ExecutionGrant("g", str(tmp_path), (str(tmp_path),), (), frozenset({"file"}))
    g2 = ExecutionGrant(
        "g", str(tmp_path), (str(tmp_path),), (), frozenset({"file"}), limits=ResourceLimits(rlimit_cpu_sec=99)
    )
    assert g1.sha256() != g2.sha256()

    with pytest.raises(ValueError):
        TurnBudgetSnapshot(float("nan"), 0.0, 100, 0, 0, 10)
    with pytest.raises(ValueError):
        TurnBudgetSnapshot(float("inf"), 0.0, 100, 0, 0, 10)
    with pytest.raises(ValueError):
        ResourceLimits(rlimit_cpu_sec=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LlmUsage(10, 0, 0, 5, float("nan"), 10)
    with pytest.raises(ValueError):
        MemoryFact("f", "ns", "k", "v", "user_explicit", "r1", TrustLevel.TRUSTED, 100, 100, valid_to_ms=50)


def test_owner_mandate_delimiter_injection_and_ttl_cap() -> None:
    sec = b"super-secret-owner-key-32-bytes!"
    m = OwnerMandate.sign(
        sec, run_id="r1", action_hash="ah1", nonce="n1", issued_by="tg:123|owner", expires_at_ms=200_000
    )
    assert m.verify(sec, expected_run_id="r1", expected_action_hash="ah1", now_ms=100_000)

    # Spliced delimiter replay MUST fail
    spliced = OwnerMandate("r1", "ah1", "n1|tg:123", "owner", 200_000, m.signature_hex)
    assert not spliced.verify(sec, expected_run_id="r1", expected_action_hash="ah1", now_ms=100_000)

    # TTL > 300_000 ms MUST fail
    too_long = OwnerMandate.sign(
        sec, run_id="r1", action_hash="ah1", nonce="n2", issued_by="gleb", expires_at_ms=500_000
    )
    assert not too_long.verify(sec, expected_run_id="r1", expected_action_hash="ah1", now_ms=100_000)

    # Expired & bool MUST fail
    assert not m.verify(sec, expected_run_id="r1", expected_action_hash="ah1", now_ms=200_001)
    assert not m.verify(sec, expected_run_id="r1", expected_action_hash="ah1", now_ms=True)  # type: ignore[arg-type]


def test_tool_intent_code_exec_idempotency_and_boundary_facts() -> None:
    i1 = ToolIntent("i1", "r1", 1, "tc1:0", "file", '{"p":"a"}', RiskTier.RO, TaintLevel.TRUSTED_USER)
    i2 = ToolIntent("i2", "r1", 1, "tc1:1", "file", '{"p":"a"}', RiskTier.RO, TaintLevel.TRUSTED_USER)
    assert i1.idempotency_key != i2.idempotency_key
    assert i1.action_hash == i2.action_hash

    bf_rw = BoundaryFacts(
        "bwrap", IsolationState.VERIFIED, IsolationState.VERIFIED, IsolationState.VERIFIED, True, True, "rw_worktree"
    )
    assert bf_rw.satisfies_strict(allow_network=False, require_ro=False)
    assert not bf_rw.satisfies_strict(allow_network=False, require_ro=True)
    bf_none = BoundaryFacts(
        "none", IsolationState.VERIFIED, IsolationState.VERIFIED, IsolationState.VERIFIED, True, True, "ro"
    )
    assert not bf_none.satisfies_strict(allow_network=False, require_ro=True)

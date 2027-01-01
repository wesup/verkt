"""Tests for plugins/verkt_plugins/kv_economics.py (C3.2)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from verkt.domain.models import TurnBudgetSnapshot
from verkt.kernel.ports import StepBudgetPolicy
from verkt_plugins.kv_economics import (
    IterationBudgetController,
    KvCachePolicy,
    PrefixDriftError,
    ProviderPrefixGuard,
    describe_provider_prefix,
    summarize_timeout_recovery,
)


def _budget(
    *,
    usd_limit: float = 10.0,
    usd_spent: float = 0.0,
    tokens_limit: int = 100_000,
    tokens_spent: int = 0,
    step_count: int = 0,
    max_steps: int = 10,
) -> TurnBudgetSnapshot:
    return TurnBudgetSnapshot(
        usd_limit=usd_limit,
        usd_spent=usd_spent,
        tokens_limit=tokens_limit,
        tokens_spent=tokens_spent,
        step_count=step_count,
        max_steps=max_steps,
    )


def test_kv_cache_policy_defers_warm_soft_compacts_after_ttl_and_forces_hard() -> None:
    policy = KvCachePolicy(cache_ttl_sec=300.0, soft_ratio=0.75, hard_ratio=0.90)

    # Below soft threshold
    compact, reason = policy.should_compact(70_000, 100_000, last_call_mono=1000.0, now_mono=1010.0)
    assert (compact, reason) == (False, "below_soft")

    # 78% with warm cache (<300s) -> deferred to preserve KV prefix
    compact, reason = policy.should_compact(78_000, 100_000, last_call_mono=1000.0, now_mono=1100.0)
    assert (compact, reason) == (False, "cache_warm_deferred")

    # 78% after 301s -> TTL expired -> compact
    compact, reason = policy.should_compact(78_000, 100_000, last_call_mono=1000.0, now_mono=1301.0)
    assert (compact, reason) == (True, "cache_ttl_expired")

    # 92% even with warm cache (5s elapsed) -> ALWAYS compact
    compact, reason = policy.should_compact(92_000, 100_000, last_call_mono=1000.0, now_mono=1005.0)
    assert (compact, reason) == (True, "hard_pressure")

    # Soft pressure with no prior call -> compact
    compact, reason = policy.should_compact(78_000, 100_000, last_call_mono=None, now_mono=1005.0)
    assert (compact, reason) == (True, "soft_pressure_cold")


def test_kv_cache_policy_fail_closed_validation() -> None:
    with pytest.raises(ValueError):
        KvCachePolicy(cache_ttl_sec=float("nan"))
    with pytest.raises(ValueError):
        KvCachePolicy(soft_ratio=0.90, hard_ratio=0.80)
    policy = KvCachePolicy()
    with pytest.raises(ValueError):
        policy.should_compact(True, 1000, last_call_mono=10.0, now_mono=20.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        policy.should_compact(800, 1000, last_call_mono=50.0, now_mono=40.0)


def test_provider_prefix_guard_stable_and_detects_drift() -> None:
    tools = [{"name": "file", "parameters": {"type": "object"}}]
    snap0 = describe_provider_prefix("You are Verkt.", "Pinned: repo=verkt", tools)
    snap1 = ProviderPrefixGuard.describe_provider_prefix("You are Verkt.", "Pinned: repo=verkt", tools)
    assert snap0 == snap1
    assert snap0.byte_len > 0

    guard = ProviderPrefixGuard()
    assert guard.assert_prefix_stable(snap0) == (True, "baseline_captured")
    assert guard.assert_prefix_stable(snap1) == (True, "stable")

    # Mutated system prompt raises PrefixDriftError with field diff
    mutated_sys = describe_provider_prefix("You are Verkt v2.", "Pinned: repo=verkt", tools)
    with pytest.raises(PrefixDriftError, match="system_sha256 changed"):
        guard.assert_prefix_stable(mutated_sys)

    # Mutated tools schema with raise_on_drift=False returns (False, detail)
    mutated_tools = describe_provider_prefix(
        "You are Verkt.",
        "Pinned: repo=verkt",
        [*tools, {"name": "search", "parameters": {"type": "object"}}],
    )
    ok, detail = guard.assert_prefix_stable(mutated_tools, raise_on_drift=False)
    assert ok is False
    assert "tools_sha256 changed" in detail
    assert "byte_len changed" in detail


def test_iteration_budget_controller_protocol_refund_and_soft_landing() -> None:
    ctrl = IterationBudgetController()
    assert isinstance(ctrl, StepBudgetPolicy)

    # Refund cap for max_steps=10 is min(6, max(1, 5)) == 5
    b_low = _budget(max_steps=10)
    for step in range(1, 6):
        refund, stop, warn = ctrl.evaluate_step(step, 10, b_low, ("code_exec",), True)
        assert (refund, stop, warn) == (True, False, None)
    assert ctrl.refunds_used == 5

    # 6th code_exec turn hits cap -> no refund
    refund, stop, warn = ctrl.evaluate_step(6, 10, b_low, ("code_exec",), True)
    assert (refund, stop, warn) == (False, False, None)

    # Mixed tools or failed code_exec never refund
    ctrl2 = IterationBudgetController()
    assert ctrl2.evaluate_step(2, 10, b_low, ("code_exec", "file"), True) == (False, False, None)
    assert ctrl2.evaluate_step(2, 10, b_low, ("code_exec",), False) == (False, False, None)

    # 80% warning emitted once, then suppressed on subsequent 80-89% checks
    ctrl3 = IterationBudgetController()
    refund, stop, warn1 = ctrl3.evaluate_step(8, 10, b_low, ("file",), True)
    assert refund is False and stop is False and warn1 is not None and "80%" in warn1
    refund, stop, warn2 = ctrl3.evaluate_step(8, 10, b_low, ("file",), True)
    assert (refund, stop, warn2) == (False, False, None)

    # 90% hard-stop (including via USD or token utilization)
    refund, stop, warn3 = ctrl3.evaluate_step(9, 10, b_low, ("file",), True)
    assert refund is False and stop is True and warn3 is not None and "90%" in warn3

    # Token/USD >= 90% forces stop even on a code_exec-only turn (no refund!)
    b_usd_92 = _budget(usd_limit=1.0, usd_spent=0.92, max_steps=10)
    ctrl4 = IterationBudgetController()
    refund, stop, warn4 = ctrl4.evaluate_step(2, 10, b_usd_92, ("code_exec",), True)
    assert refund is False and stop is True and warn4 is not None and "90%" in warn4
    assert ctrl4.refunds_used == 0


def test_iteration_budget_controller_resets_across_runs_without_infinite_refund() -> None:
    ctrl = IterationBudgetController(max_refunds_cap=3)
    # Within a single run, repeated step_count=1 due to code_exec refunds MUST still enforce cap
    for i in range(3):
        b = _budget(max_steps=10, tokens_spent=100 * (i + 1))
        refund, stop, warn = ctrl.evaluate_step(1, 10, b, ("code_exec",), True)
        assert (refund, stop, warn) == (True, False, None)
    assert ctrl.refunds_used == 3
    # 4th consecutive code_exec at step_count=1 in same run hits cap
    refund, stop, warn = ctrl.evaluate_step(1, 10, _budget(max_steps=10, tokens_spent=400), ("code_exec",), True)
    assert (refund, stop, warn) == (False, False, None)

    # Run 1 reaches 80% warning at step 8
    _, _, warn1 = ctrl.evaluate_step(8, 10, _budget(max_steps=10, tokens_spent=800), ("file",), True)
    assert warn1 is not None and "80%" in warn1
    assert ctrl.warned_80 is True

    # New run starts at step_count=1 -> counters reset so refunds and 80% warning work again
    refund2, stop2, warn2 = ctrl.evaluate_step(1, 10, _budget(max_steps=10, tokens_spent=50), ("code_exec",), True)
    assert (refund2, stop2, warn2) == (True, False, None)
    assert ctrl.refunds_used == 1
    assert ctrl.warned_80 is False

    _, _, warn3 = ctrl.evaluate_step(8, 10, _budget(max_steps=10, tokens_spent=200), ("file",), True)
    assert warn3 is not None and "80%" in warn3


def test_summarize_timeout_recovery_deterministic() -> None:
    turns: list[dict[str, Any]] = [
        {"role": "user", "content": "Fix the bug in app.py"},
        {
            "role": "assistant",
            "content": "Inspecting app.py first.",
            "tool_calls": [
                {"id": "tc1", "name": "file", "arguments": json.dumps({"action": "read", "path": "src/app.py"})}
            ],
        },
        {"role": "tool", "name": "file", "content": "def main(): pass"},
        {
            "role": "assistant",
            "content_json": json.dumps(
                {
                    "role": "assistant",
                    "content": "Running tests before final patch.",
                    "tool_calls": [
                        {"id": "tc2", "function": {"name": "shell", "arguments": '{"cmd": "pytest"}'}}
                    ],
                }
            ),
        },
    ]
    summary = summarize_timeout_recovery(turns, run_id="run-42", reason="wall_timeout")
    assert "[RECOVERY_SUMMARY reason=wall_timeout run_id=run-42]" in summary
    assert "total=4 (user=1, assistant=2, tool=1)" in summary
    assert "Tools called: file, shell" in summary
    assert "Files observed: src/app.py" in summary
    assert "Running tests before final patch." in summary
    # Deterministic across repeated calls
    assert summary == summarize_timeout_recovery(turns, run_id="run-42", reason="wall_timeout")

"""Integration tests for C3.2 StepBudgetPolicy hook in KernelEngine."""

from __future__ import annotations

import json
import threading
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from verkt.aci import core_tool_schemas
from verkt.context import ContextBuilder, DoomLoopBreaker, OutputOffloader, build_frozen_prefix
from verkt.domain import (
    BoundaryFacts,
    CapabilityMatrix,
    ExecutionGrant,
    IsolationState,
    LlmCallPurpose,
    LlmUsage,
    RiskTier,
    RunPhase,
    TaintLevel,
    ToolIntent,
    TurnBudgetSnapshot,
)
from verkt.kernel import (
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    KernelDeps,
    KernelEngine,
    RunRequest,
    StepBudgetPolicy,
    ToolExecOutcome,
)
from verkt.llm import repair_tool_args
from verkt.security import CorePolicyEnforcementPoint, clean_cut_redact
from verkt.storage import (
    SqliteArtifactStore,
    SqliteCostLedger,
    SqliteEngine,
    SqliteLaneLeaseStore,
    SqliteRunStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)


def _ok_facts() -> BoundaryFacts:
    ok = IsolationState.VERIFIED
    return BoundaryFacts("bwrap", ok, ok, ok, False, False, "ro")


class _StrictProbeSandbox:
    def probe(self) -> BoundaryFacts:
        return _ok_facts()

    def run(self, *_a: Any, **_kw: Any) -> tuple[int, bytes, bytes, BoundaryFacts]:
        raise NotImplementedError


class _RecordingModel:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.recorded_tails: list[list[dict[str, Any]]] = []
        self.recorded_prefixes: list[list[dict[str, Any]]] = []

    def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix("test-prov", "test-model", 128_000, True, True, True, 0.001, 0.0005, 0.002)

    async def complete(
        self, *, frozen_prefix: Sequence[dict[str, Any]], timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (), tools: Sequence[dict[str, Any]],
        purpose: LlmCallPurpose,
    ) -> tuple[dict[str, Any], LlmUsage]:
        self.recorded_prefixes.append(list(frozen_prefix))
        self.recorded_tails.append(list(ephemeral_tail))
        msg = self._responses.pop(0) if self._responses else {"role": "assistant", "content": "done"}
        return msg, LlmUsage(100, 50, 0, 20, 0.0001, 10)


class _RealContext:
    def __init__(self, artifacts: SqliteArtifactStore) -> None:
        self._tools = core_tool_schemas()
        self._prefix = build_frozen_prefix(core_instructions="Test policy.", tools=self._tools)
        self._builder = ContextBuilder(max_context_tokens=128_000, keep_recent_turns=8)
        self._off = OutputOffloader(artifacts, redactor=clean_cut_redact)
        self._doom = DoomLoopBreaker(window_size=16, repeat_limit=10, readonly_repeat_limit=10)

    @property
    def prefix_hash(self) -> str:
        return self._prefix.prefix_hash

    @property
    def tools(self) -> Sequence[dict[str, Any]]:
        return self._tools

    def build_request(
        self, timeline: Sequence[dict[str, Any]], ephemeral_tail: Sequence[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        return self._builder.build_request(self._prefix, timeline, ephemeral_tail)

    def check_compaction(self, timeline: Sequence[dict[str, Any]], current_epoch: int) -> ContextCompactionOutcome:
        p = self._builder.check_compaction(self._prefix, timeline, current_epoch)
        return ContextCompactionOutcome(p.needed, p.next_epoch, p.compacted_turns, p.estimated_tokens)

    async def offload(
        self, session_id: str, run_id: str | None, kind: str, raw_text: str, now_ms: int,
    ) -> ContextOffloadOutcome:
        r = await self._off.process(session_id=session_id, run_id=run_id, kind=kind, raw_text=raw_text, now_ms=now_ms)
        return ContextOffloadOutcome(r.preview_text, r.artifact_id)

    def record_doom_loop(
        self, tool_name: str, args_canonical_json: str, workspace_state_hash: str, *, is_read_only: bool,
    ) -> ContextDoomOutcome:
        r = self._doom.record(tool_name, args_canonical_json, workspace_state_hash, is_read_only=is_read_only)
        return ContextDoomOutcome(r.tripped, r.reason, r.warning_message, r.hard_stop)


class _SimpleToolPort:
    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(self, tool_name: str, args: dict[str, Any], workspace_root: str) -> tuple[RiskTier, tuple[str, ...]]:
        return RiskTier.RO, (workspace_root,)

    async def execute(
        self, intent: ToolIntent, args: dict[str, Any], *, grant: ExecutionGrant, cwd: str,
        dispatch_subcall: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecOutcome:
        return ToolExecOutcome(
            0, f"ok:{intent.tool_name}:{intent.tool_call_id}", TaintLevel.TRUSTED_USER, _ok_facts(), 5
        )


class _TestBudgetPolicy:
    """Implements StepBudgetPolicy: code_exec refund + 80% warning + 90% force_stop."""

    def __init__(self, *, max_refunds: int = 2) -> None:
        self._max_refunds = max_refunds
        self.refunds_used = 0
        self.seen_calls: list[tuple[int, int, tuple[str, ...], bool]] = []

    def evaluate_step(
        self, step_count: int, max_steps: int, budget: TurnBudgetSnapshot,
        tool_names: tuple[str, ...], all_ok: bool,
    ) -> tuple[bool, bool, str | None]:
        self.seen_calls.append((step_count, max_steps, tool_names, all_ok))
        refund = False
        is_code = bool(tool_names) and all(t == "code_exec" for t in tool_names)
        if is_code and all_ok and self.refunds_used < self._max_refunds:
            self.refunds_used += 1
            refund = True
        eff_step = max(0, step_count - (1 if refund else 0))
        ratio = eff_step / max(1, max_steps)
        if ratio >= 0.90:
            return refund, True, "[BUDGET_HARD_STOP] 90% step budget reached"
        if ratio >= 0.80:
            return refund, False, "[BUDGET_WARNING] 80% step budget reached; wrap up now"
        return refund, False, None


async def _make_env(
    tmp_path: Path, responses: list[dict[str, Any]], *, max_steps: int, step_policy: StepBudgetPolicy | None,
) -> tuple[SqliteEngine, KernelEngine, _RecordingModel, ExecutionGrant]:
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    model = _RecordingModel(responses)
    deps = KernelDeps(
        model=model,
        pep=CorePolicyEnforcementPoint(owner_secret=b"test-secret-32-bytes-long-000000"),
        sandbox=_StrictProbeSandbox(),
        leases=SqliteLaneLeaseStore(db),
        intents=SqliteToolIntentStore(db),
        ledger=SqliteCostLedger(db),
        audit=SqliteSecurityAuditStore(db),
        sessions=SqliteRunStore(db),
        tools=_SimpleToolPort(),
        context=_RealContext(SqliteArtifactStore(db, tmp_path / "blobs")),
        step_policy=step_policy,
    )
    grant = ExecutionGrant(
        grant_id="g-pol",
        workspace_root=str(ws),
        allowed_tools=frozenset({"file", "search", "code_exec"}),
        ro_paths=(str(ws),),
        rw_paths=(str(ws),),
        max_steps=max_steps,
        budget_usd_limit=1.0,
        require_verified_sandbox=False,
    )
    return db, KernelEngine(deps), model, grant


def _tc_msg(cid: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    tc = {"id": cid, "name": name, "arguments": json.dumps(args)}
    return {"role": "assistant", "content": "", "tool_calls": [tc]}


@pytest.mark.asyncio
async def test_refund_step_extends_effective_steps_for_code_exec(tmp_path: Path) -> None:
    policy = _TestBudgetPolicy(max_refunds=2)
    assert isinstance(policy, StepBudgetPolicy)
    responses = [
        _tc_msg("c0", "code_exec", {"code": "print(1)"}),
        _tc_msg("c1", "code_exec", {"code": "print(2)"}),
        {"role": "assistant", "content": "final after 2 refunded code_exec steps"},
    ]
    db, eng, model, grant = await _make_env(tmp_path, responses, max_steps=2, step_policy=policy)
    try:
        res = await eng.run(RunRequest("s-ref", "lane-ref", "run code", grant))
        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "final after 2 refunded code_exec steps"
        assert policy.refunds_used == 2
        assert len(model.recorded_tails) == 3
        assert res.step_count == 1  # 2 refunded code_exec steps + 1 final answer step
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_ephemeral_warning_at_80_pct_without_breaking_prefix_or_turns(tmp_path: Path) -> None:
    policy = _TestBudgetPolicy(max_refunds=0)
    responses = [
        _tc_msg("c0", "file", {"action": "read", "path": "a.py"}),
        _tc_msg("c1", "file", {"action": "read", "path": "b.py"}),
        _tc_msg("c2", "file", {"action": "read", "path": "c.py"}),
        _tc_msg("c3", "file", {"action": "read", "path": "d.py"}),  # step 4/5 == 80% -> warning
        {"role": "assistant", "content": "wrapped up cleanly"},
    ]
    db, eng, model, grant = await _make_env(tmp_path, responses, max_steps=5, step_policy=policy)
    try:
        res = await eng.run(RunRequest("s-warn", "lane-warn", "inspect", grant))
        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "wrapped up cleanly"
        # First 4 calls had empty ephemeral_tail; 5th call received the 80% warning
        assert all(t == [] for t in model.recorded_tails[:4])
        assert any("[BUDGET_WARNING]" in str(m.get("content", "")) for m in model.recorded_tails[4])
        # Frozen prefix remained 100% immutable across all 5 calls
        assert all(p == model.recorded_prefixes[0] for p in model.recorded_prefixes)
        # Warning was NOT persisted into SQLite turns
        stored = await db.run_read(
            lambda c: [str(r["content_json"]) for r in c.execute(
                "SELECT content_json FROM turns WHERE session_id = ?", ("s-warn",)
            ).fetchall()]
        )
        assert not any("[BUDGET_WARNING]" in s for s in stored)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_force_stop_triggers_clean_settle_at_90_pct(tmp_path: Path) -> None:
    policy = _TestBudgetPolicy(max_refunds=0)
    # 10 tool calls queued, max_steps=10 -> at step 9 (90%), force_stop triggers clean SETTLE
    responses = [_tc_msg(f"c{i}", "file", {"action": "read", "path": f"f{i}.py"}) for i in range(10)]
    db, eng, model, grant = await _make_env(tmp_path, responses, max_steps=10, step_policy=policy)
    try:
        res = await eng.run(RunRequest("s-stop", "lane-stop", "loop", grant))
        assert res.phase == RunPhase.COMPLETED
        assert res.step_count == 9
        assert len(model.recorded_tails) == 9
        row = await db.run_read(
            lambda c: dict(c.execute("SELECT phase, step_count FROM runs WHERE session_id = ?", ("s-stop",)).fetchone())
        )
        assert row["phase"] == RunPhase.COMPLETED.value
        assert row["step_count"] == 9
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_step_policy_none_preserves_exact_baseline(tmp_path: Path) -> None:
    responses = [
        _tc_msg("c0", "code_exec", {"code": "print(1)"}),
        _tc_msg("c1", "code_exec", {"code": "print(2)"}),
        {"role": "assistant", "content": "unreachable with max_steps=2 and no policy"},
    ]
    db, eng, model, grant = await _make_env(tmp_path, responses, max_steps=2, step_policy=None)
    try:
        res = await eng.run(RunRequest("s-base", "lane-base", "run code", grant))
        assert res.phase == RunPhase.COMPLETED
        assert res.step_count == 2
        assert len(model.recorded_tails) == 2
        assert res.final_output == ""
    finally:
        await db.close()

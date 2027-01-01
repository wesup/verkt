"""Integration tests for C1.1 parallel RO tool batching in KernelEngine + dispatch."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal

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
    OwnerMandate,
    PolicyDecision,
    RiskTier,
    RunPhase,
    TaintLevel,
    ToolIntent,
)
from verkt.kernel import (
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    KernelDeps,
    KernelEngine,
    RunRequest,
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


def _ok_facts(ws_mode: Literal["ro", "rw_worktree"] = "ro") -> BoundaryFacts:
    ok = IsolationState.VERIFIED
    return BoundaryFacts("bwrap", ok, ok, ok, False, False, ws_mode)


class _StrictProbeSandbox:
    def probe(self) -> BoundaryFacts:
        return _ok_facts("ro")

    def run(self, *_a: Any, **_kw: Any) -> tuple[int, bytes, bytes, BoundaryFacts]:
        raise NotImplementedError


class _ScriptedModel:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix("test-prov", "test-model", 128_000, True, True, True, 0.001, 0.0005, 0.002)

    async def complete(
        self, *, frozen_prefix: Sequence[dict[str, Any]], timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (), tools: Sequence[dict[str, Any]],
        purpose: LlmCallPurpose,
    ) -> tuple[dict[str, Any], LlmUsage]:
        self.calls.append({"prefix": list(frozen_prefix), "timeline": list(timeline), "tail": list(ephemeral_tail)})
        msg = self._responses.pop(0) if self._responses else {"role": "assistant", "content": "done"}
        return msg, LlmUsage(100, 50, 0, 20, 0.0001, 10)


class _RealContext:
    def __init__(self, artifacts: SqliteArtifactStore) -> None:
        self._tools = core_tool_schemas()
        self._prefix = build_frozen_prefix(core_instructions="Test kernel.", tools=self._tools)
        self._builder = ContextBuilder(max_context_tokens=128_000, keep_recent_turns=6)
        self._off = OutputOffloader(artifacts, redactor=clean_cut_redact)
        self._doom = DoomLoopBreaker(window_size=16, repeat_limit=5, readonly_repeat_limit=6)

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


class _TimedToolPort:
    """Async tool port tracking concurrency, event order, delays, taint, and cancellation."""

    def __init__(
        self,
        *,
        delays: dict[str, float] | None = None,
        taints: dict[str, TaintLevel] | None = None,
        events: list[str] | None = None,
        cancel_on_call_id: str | None = None,
    ) -> None:
        self._delays = delays or {}
        self._taints = taints or {}
        self.events = events if events is not None else []
        self._cancel_on_call_id = cancel_on_call_id
        self.in_flight = 0
        self.max_in_flight = 0
        self.exec_starts: list[str] = []
        self.exec_ends: list[str] = []

    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(self, tool_name: str, args: dict[str, Any], workspace_root: str) -> tuple[RiskTier, tuple[str, ...]]:
        if tool_name == "file":
            action = str(args.get("action", "read"))
            p = str(Path(workspace_root) / str(args.get("path", "a.txt")))
            return (RiskTier.RO if action == "read" else RiskTier.RW_WORKTREE), (p,)
        if tool_name in ("search", "tool_search", "artifact_read"):
            return RiskTier.RO, (workspace_root,)
        if tool_name == "shell":
            return (RiskTier.RO if args.get("readonly") else RiskTier.RW_WORKTREE), (workspace_root,)
        return RiskTier.RW_WORKTREE, (workspace_root,)

    async def execute(
        self, intent: ToolIntent, args: dict[str, Any], *, grant: ExecutionGrant, cwd: str,
        dispatch_subcall: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecOutcome:
        cid = intent.tool_call_id
        self.events.append(f"exec_start:{cid}")
        self.exec_starts.append(cid)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            delay = self._delays.get(cid, 0.01)
            if self._cancel_on_call_id == cid:
                raise asyncio.CancelledError()
            await asyncio.sleep(delay)
            taint = self._taints.get(cid, TaintLevel.TRUSTED_USER)
            return ToolExecOutcome(0, f"out:{cid}:{intent.tool_name}", taint, _ok_facts(), int(delay * 1000))
        finally:
            self.in_flight -= 1
            self.exec_ends.append(cid)
            self.events.append(f"exec_end:{cid}")


class _TracingIntentStore(SqliteToolIntentStore):
    def __init__(self, db: SqliteEngine, events: list[str]) -> None:
        super().__init__(db)
        self._events = events

    async def record_intent(
        self, intent: ToolIntent, decision: PolicyDecision, *, lane_key: str, lease_token: str,
        now_ms: int, mandate: OwnerMandate | None = None,
    ) -> str:
        self._events.append(f"intent:{intent.tool_call_id}")
        return await super().record_intent(
            intent, decision, lane_key=lane_key, lease_token=lease_token, now_ms=now_ms, mandate=mandate,
        )


async def _make_engine(
    tmp_path: Path,
    responses: list[dict[str, Any]],
    tool_port: _TimedToolPort,
    events: list[str] | None = None,
) -> tuple[SqliteEngine, KernelEngine, ExecutionGrant]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    artifacts = SqliteArtifactStore(db, tmp_path / "blobs")
    intents = _TracingIntentStore(db, events if events is not None else tool_port.events)
    deps = KernelDeps(
        model=_ScriptedModel(responses),
        pep=CorePolicyEnforcementPoint(owner_secret=b"test-secret-32-bytes-long-000000"),
        sandbox=_StrictProbeSandbox(),
        leases=SqliteLaneLeaseStore(db),
        intents=intents,
        ledger=SqliteCostLedger(db),
        audit=SqliteSecurityAuditStore(db),
        sessions=SqliteRunStore(db),
        tools=tool_port,
        context=_RealContext(artifacts),
    )
    grant = ExecutionGrant(
        grant_id="g-test",
        workspace_root=str(ws),
        allowed_tools=frozenset({"file", "search", "tool_search", "artifact_read", "shell"}),
        ro_paths=(str(ws),),
        rw_paths=(str(ws),),
        max_steps=6,
        budget_usd_limit=1.0,
        require_verified_sandbox=False,
    )
    return db, KernelEngine(deps), grant


async def _tool_turns(db: SqliteEngine, session_id: str) -> list[dict[str, Any]]:
    rows = await db.run_read(
        lambda c: [dict(r) for r in c.execute(
            "SELECT seq, role, tool_call_id, content_json FROM turns WHERE session_id = ? ORDER BY seq ASC",
            (session_id,),
        ).fetchall()]
    )
    return [r for r in rows if r["role"] == "tool"]


@pytest.mark.asyncio
async def test_parallel_ro_speedup_semaphore_and_deterministic_order(tmp_path: Path) -> None:
    # 6 RO calls with staggered delays; Semaphore(4) caps peak concurrency at 4,
    # and turns.seq strictly matches raw_tcs order [c0..c5] even though c1 finishes first.
    delays = {"c0": 0.28, "c1": 0.04, "c2": 0.18, "c3": 0.10, "c4": 0.06, "c5": 0.08}
    events: list[str] = []
    tools = _TimedToolPort(delays=delays, events=events)
    tcs = [
        {"id": "c0", "name": "file", "arguments": json.dumps({"action": "read", "path": "f0.txt"})},
        {"id": "c1", "name": "search", "arguments": json.dumps({"query": "q1"})},
        {"id": "c2", "name": "tool_search", "arguments": json.dumps({"query": "q2"})},
        {"id": "c3", "name": "artifact_read", "arguments": json.dumps({"artifact_id": "a3"})},
        {"id": "c4", "name": "file", "arguments": json.dumps({"action": "read", "path": "f4.txt"})},
        {"id": "c5", "name": "search", "arguments": json.dumps({"query": "q5"})},
    ]
    db, eng, grant = await _make_engine(
        tmp_path,
        [{"role": "assistant", "content": "", "tool_calls": tcs}, {"role": "assistant", "content": "all read"}],
        tools,
        events,
    )
    try:
        t0 = time.monotonic()
        res = await eng.run(RunRequest("s-par", "lane-par", "read all", grant))
        elapsed = time.monotonic() - t0
        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "all read"
        # Speedup: sum(delays) = 0.74s; parallel with sem=4 (~0.28s + SQLite overhead) finishes under 0.60s
        assert elapsed < 0.60, f"expected parallel speedup, took {elapsed:.3f}s"
        assert 2 <= tools.max_in_flight <= 4

        # Phase 1: all 6 intents recorded sequentially BEFORE first exec_start
        first_exec_idx = next(i for i, e in enumerate(events) if e.startswith("exec_start:"))
        assert events[:first_exec_idx] == [f"intent:c{i}" for i in range(6)]

        # Phase 3: SQLite turns.seq strictly matches raw_tcs order [c0..c5]
        turns = await _tool_turns(db, "s-par")
        assert [t["tool_call_id"] for t in turns] == [f"c{i}" for i in range(6)]
        assert [json.loads(t["content_json"])["tool_call_id"] for t in turns] == [f"c{i}" for i in range(6)]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_sequential_barriers_for_shell_rw_and_malformed_args(tmp_path: Path) -> None:
    # [RO c0, RO c1, shell(readonly=True) c2, RO c3, RO c4, file(edit) c5, malformed c6, RO c7]
    delays = {"c0": 0.05, "c1": 0.05, "c2": 0.03, "c3": 0.05, "c4": 0.05, "c5": 0.02, "c7": 0.02}
    events: list[str] = []
    tools = _TimedToolPort(delays=delays, events=events)
    tcs = [
        {"id": "c0", "name": "file", "arguments": json.dumps({"action": "read", "path": "a.py"})},
        {"id": "c1", "name": "search", "arguments": json.dumps({"query": "foo"})},
        {"id": "c2", "name": "shell", "arguments": json.dumps({"command": "ls", "readonly": True})},
        {"id": "c3", "name": "file", "arguments": json.dumps({"action": "read", "path": "b.py"})},
        {"id": "c4", "name": "search", "arguments": json.dumps({"query": "bar"})},
        {"id": "c5", "name": "file", "arguments": json.dumps({"action": "edit_patch", "path": "a.py"})},
        {"id": "c6", "name": "file", "arguments": 12345},  # malformed args type
        {"id": "c7", "name": "file", "arguments": json.dumps({"action": "read", "path": "c.py"})},
    ]
    db, eng, grant = await _make_engine(
        tmp_path,
        [{"role": "assistant", "content": "", "tool_calls": tcs}, {"role": "assistant", "content": "barrier ok"}],
        tools,
        events,
    )
    try:
        res = await eng.run(RunRequest("s-bar", "lane-bar", "run mixed", grant))
        assert res.phase == RunPhase.COMPLETED
        # shell(readonly=True) c2 must start AFTER both c0 and c1 end
        assert events.index("exec_end:c0") < events.index("exec_start:c2")
        assert events.index("exec_end:c1") < events.index("exec_start:c2")
        # batch [c3, c4] must start AFTER c2 ends
        assert events.index("exec_end:c2") < events.index("exec_start:c3")
        assert events.index("exec_end:c2") < events.index("exec_start:c4")
        # RW c5 must start AFTER both c3 and c4 end
        assert events.index("exec_end:c3") < events.index("exec_start:c5")
        assert events.index("exec_end:c4") < events.index("exec_start:c5")
        # c7 must start AFTER c5 ends
        assert events.index("exec_end:c5") < events.index("exec_start:c7")

        turns = await _tool_turns(db, "s-bar")
        assert [t["tool_call_id"] for t in turns] == [f"c{i}" for i in range(8)]
        assert "[TOOL_ARGS_ERROR]" in json.loads(turns[6]["content_json"])["content"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_parallel_ro_pep_deny_preserves_order_and_taint_escalation(tmp_path: Path) -> None:
    tools = _TimedToolPort(
        delays={"c0": 0.06, "c2": 0.02},
        taints={"c2": TaintLevel.UNTRUSTED_DATA},
    )
    tcs = [
        {"id": "c0", "name": "file", "arguments": json.dumps({"action": "read", "path": "a.py"})},
        {"id": "c1", "name": "tool_search", "arguments": json.dumps({"query": "blocked"})},
        {"id": "c2", "name": "search", "arguments": json.dumps({"query": "untrusted"})},
    ]
    db, eng, grant = await _make_engine(
        tmp_path,
        [{"role": "assistant", "content": "", "tool_calls": tcs}, {"role": "assistant", "content": "done"}],
        tools,
    )
    # Remove tool_search from allowed_tools so c1 is PEP-denied mid-batch
    restricted_grant = ExecutionGrant(
        grant_id="g-deny",
        workspace_root=grant.workspace_root,
        allowed_tools=frozenset({"file", "search"}),
        ro_paths=grant.ro_paths,
        rw_paths=grant.rw_paths,
        max_steps=4,
        budget_usd_limit=1.0,
        require_verified_sandbox=False,
    )
    try:
        res = await eng.run(RunRequest("s-taint", "lane-taint", "check", restricted_grant))
        assert res.phase == RunPhase.COMPLETED
        assert res.taint_level == TaintLevel.UNTRUSTED_DATA
        turns = await _tool_turns(db, "s-taint")
        assert [t["tool_call_id"] for t in turns] == ["c0", "c1", "c2"]
        assert "[PEP_DENIED]" in json.loads(turns[1]["content_json"])["content"]
        aud = await db.run_read(
            lambda c: [r["event_type"] for r in c.execute(
                "SELECT event_type FROM security_events WHERE session_id = ?", ("s-taint",)
            ).fetchall()]
        )
        assert "TAINT_ESCALATED" in aud
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_parallel_ro_propagates_cancelled_error_and_respects_cancel_event(tmp_path: Path) -> None:
    # Case 1: CancelledError raised inside parallel RO batch MUST propagate (never swallowed)
    tools1 = _TimedToolPort(delays={"c0": 0.2, "c1": 0.01}, cancel_on_call_id="c1")
    tcs = [
        {"id": "c0", "name": "file", "arguments": json.dumps({"action": "read", "path": "a.py"})},
        {"id": "c1", "name": "search", "arguments": json.dumps({"query": "x"})},
    ]
    db1, eng1, grant1 = await _make_engine(
        tmp_path / "c1", [{"role": "assistant", "content": "", "tool_calls": tcs}], tools1
    )
    try:
        with pytest.raises(asyncio.CancelledError):
            await eng1.run(RunRequest("s-c1", "lane-c1", "cancel me", grant1))
        row = await db1.run_read(
            lambda c: dict(c.execute("SELECT phase, error_code FROM runs WHERE session_id = ?", ("s-c1",)).fetchone())
        )
        assert row["phase"] == RunPhase.CANCELLED.value
    finally:
        await db1.close()

    # Case 2: cancel_event set while parallel RO batch is sleeping cancels cleanly -> CANCELLED
    tools2 = _TimedToolPort(delays={"c0": 2.0, "c1": 2.0})
    db2, eng2, grant2 = await _make_engine(
        tmp_path / "c2", [{"role": "assistant", "content": "", "tool_calls": tcs}], tools2
    )
    try:
        ev = asyncio.Event()
        async def _trigger() -> None:
            await asyncio.sleep(0.05)
            ev.set()

        trig = asyncio.create_task(_trigger())
        try:
            res = await eng2.run(RunRequest("s-c2", "lane-c2", "cancel ev", grant2), cancel_event=ev)
        finally:
            await trig
        assert res.phase == RunPhase.CANCELLED
        assert res.error_code == "CANCELLED"
    finally:
        await db2.close()


@pytest.mark.asyncio
async def test_dispatch_ro_batch_rejects_non_parallel_tool(tmp_path: Path) -> None:
    from verkt.kernel.dispatch import RunState, dispatch_ro_batch

    tools = _TimedToolPort()
    db, eng, grant = await _make_engine(tmp_path / "rej", [], tools)
    try:
        deps = eng._deps  # pyright: ignore[reportPrivateUsage]
        req = RunRequest("s-rej", "lane-rej", "test", grant)
        st = RunState(
            run_id="r-rej", root_run_id="r-rej", req=req, lease_token="tok",
            taint=TaintLevel.TRUSTED_USER, cwd=grant.workspace_root, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        with pytest.raises(ValueError, match="non-parallel tool in RO batch"):
            await dispatch_ro_batch(deps, st, [("tc-1", "shell", {"command": "ls"}, (grant.workspace_root,), "{}")])
    finally:
        await db.close()

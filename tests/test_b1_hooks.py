"""Tests for Slice B1-Core: TurnHooks, TurnControl, and SSE on_delta streaming."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from verkt.context import ContextBuilder, DoomLoopBreaker, OutputOffloader, build_frozen_prefix
from verkt.domain import (
    BoundaryFacts,
    CapabilityMatrix,
    ExecutionGrant,
    IsolationState,
    LlmCallPurpose,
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
    TurnControl,
    TurnHooks,
)
from verkt.llm import (
    AnthropicBackend,
    CapabilityRouter,
    OpenAICompatBackend,
    SseAccumulator,
    repair_tool_args,
)
from verkt.sandbox import BubblewrapSandbox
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

OWNER_SECRET = b"verkt-b1-hooks-owner-secret-32b!"


def _sse(payload: dict[str, Any] | str, event: str | None = None) -> bytes:
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    body = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    lines.append(f"data: {body}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def _oai_turn(
    *,
    deltas: Sequence[str] = (),
    tool_calls: Sequence[tuple[str, str, str]] = (),
) -> list[bytes]:
    chunks: list[bytes] = [
        _sse({"choices": [{"delta": {"content": d}, "finish_reason": None}]}) for d in deltas
    ]
    for idx, (cid, name, args_str) in enumerate(tool_calls):
        tc = {"index": idx, "id": cid, "function": {"name": name, "arguments": args_str}}
        chunks.append(_sse({"choices": [{"delta": {"tool_calls": [tc]}, "finish_reason": None}]}))
    fr = "tool_calls" if tool_calls else "stop"
    chunks.append(_sse({"choices": [{"delta": {}, "finish_reason": fr}]}))
    chunks.append(_sse({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}))
    chunks.append(_sse("[DONE]"))
    return chunks


def _anth_turn(deltas: Sequence[str]) -> list[bytes]:
    a_usage = {"input_tokens": 40, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 1}
    chunks = [
        _sse({"type": "message_start", "message": {"usage": a_usage}}, "message_start"),
        _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
    ]
    for d in deltas:
        chunks.append(_sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": d}}))
    chunks.extend([
        _sse({"type": "content_block_stop", "index": 0}),
        _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 15}}),
        _sse({"type": "message_stop"}, "message_stop"),
    ])
    return chunks


@asynccontextmanager
async def _local_sse_server(turns: Sequence[list[bytes]]) -> AsyncIterator[str]:
    queue = list(turns)

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = (await reader.readline()).decode("utf-8")
            if not req_line:
                return
            headers: dict[str, str] = {}
            while True:
                h = (await reader.readline()).decode("utf-8")
                if h in ("\r\n", "\n", ""):
                    break
                k, _, v = h.partition(":")
                headers[k.strip().lower()] = v.strip()
            clen = int(headers.get("content-length", "0"))
            if clen > 0:
                await reader.readexactly(clen)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()
            chunks = queue.pop(0) if queue else _oai_turn(deltas=("done",))
            for c in chunks:
                writer.write(c)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    async with server:
        yield f"http://127.0.0.1:{port}"


def _cap(provider: str = "openai", model: str = "gpt-5") -> CapabilityMatrix:
    return CapabilityMatrix(
        provider_id=provider,
        model_id=model,
        max_context_tokens=128_000,
        supports_tools=True,
        supports_prompt_cache=True,
        supports_strict_json=True,
        input_usd_per_1m=1.0,
        cached_input_usd_per_1m=0.2,
        output_usd_per_1m=4.0,
    )


class _LocalToolPort:
    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(
        self, tool_name: str, args: dict[str, Any], workspace_root: str,
    ) -> tuple[RiskTier, tuple[str, ...]]:
        if tool_name == "danger_op":
            return RiskTier.TIER3_EXTERNAL, (workspace_root,)
        return RiskTier.RO, (workspace_root,)

    async def execute(
        self,
        intent: ToolIntent,
        args: dict[str, Any],
        *,
        grant: ExecutionGrant,
        cwd: str,
        dispatch_subcall: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    ) -> ToolExecOutcome:
        unk = IsolationState.UNKNOWN
        facts = BoundaryFacts("none", unk, unk, unk, False, False, "ro")
        if intent.tool_name == "fail_op":
            return ToolExecOutcome(1, "boom", TaintLevel.TRUSTED_USER, facts, 5)
        return ToolExecOutcome(0, f"ok:{args.get('msg', '')}", TaintLevel.TRUSTED_USER, facts, 3)


class _LocalContextPort:
    def __init__(self, artifacts: SqliteArtifactStore) -> None:
        self._tools: list[dict[str, Any]] = [
            {"name": "echo_op", "description": "Echo", "parameters": {"type": "object", "properties": {}}},
            {"name": "danger_op", "description": "Danger", "parameters": {"type": "object", "properties": {}}},
            {"name": "fail_op", "description": "Fail", "parameters": {"type": "object", "properties": {}}},
        ]
        self._prefix = build_frozen_prefix(core_instructions="Test agent", tools=self._tools)
        self._builder = ContextBuilder(max_context_tokens=128_000, keep_recent_turns=6)
        self._offloader = OutputOffloader(artifacts, redactor=clean_cut_redact)
        self._doom = DoomLoopBreaker(window_size=16, repeat_limit=5, readonly_repeat_limit=5)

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

    def check_compaction(
        self, timeline: Sequence[dict[str, Any]], current_epoch: int,
    ) -> ContextCompactionOutcome:
        p = self._builder.check_compaction(self._prefix, timeline, current_epoch)
        return ContextCompactionOutcome(p.needed, p.next_epoch, p.compacted_turns, p.estimated_tokens)

    async def offload(
        self, session_id: str, run_id: str | None, kind: str, raw_text: str, now_ms: int,
    ) -> ContextOffloadOutcome:
        r = await self._offloader.process(
            session_id=session_id, run_id=run_id, kind=kind, raw_text=raw_text, now_ms=now_ms,
        )
        return ContextOffloadOutcome(r.preview_text, r.artifact_id)

    def record_doom_loop(
        self, tool_name: str, args_canonical_json: str, workspace_state_hash: str, *, is_read_only: bool,
    ) -> ContextDoomOutcome:
        st = self._doom.record(tool_name, args_canonical_json, workspace_state_hash, is_read_only=is_read_only)
        return ContextDoomOutcome(st.tripped, st.reason, st.warning_message, st.hard_stop)


async def _make_engine(
    tmp_path: Path,
    base_url: str,
    *,
    mandate_provider: Callable[[ToolIntent, PolicyDecision], Awaitable[OwnerMandate | None]] | None = None,
) -> tuple[KernelEngine, SqliteEngine, ExecutionGrant]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = SqliteEngine(tmp_path / "state.db")
    await db.migrate()
    blobs = tmp_path / "blobs"
    blobs.mkdir(exist_ok=True)
    artifacts = SqliteArtifactStore(db, blobs)
    deps = KernelDeps(
        model=OpenAICompatBackend(base_url=base_url, api_key="sk-test", capability=_cap()),
        pep=CorePolicyEnforcementPoint(owner_secret=OWNER_SECRET),
        sandbox=BubblewrapSandbox(),
        leases=SqliteLaneLeaseStore(db),
        intents=SqliteToolIntentStore(db),
        ledger=SqliteCostLedger(db),
        audit=SqliteSecurityAuditStore(db),
        sessions=SqliteRunStore(db),
        tools=_LocalToolPort(),
        context=_LocalContextPort(artifacts),
        mandate_provider=mandate_provider,
    )
    grant = ExecutionGrant(
        grant_id="g-b1",
        workspace_root=str(tmp_path),
        allowed_tools=frozenset({"echo_op", "danger_op", "fail_op"}),
        ro_paths=(str(tmp_path),),
        rw_paths=(str(tmp_path),),
        max_steps=6,
        require_verified_sandbox=False,
    )
    return KernelEngine(deps), db, grant


def test_sse_accumulator_feed_line_returns_exact_deltas() -> None:
    oai = SseAccumulator("openai")
    assert oai.feed_line(": keep-alive") is None
    assert oai.feed_line('data: {"choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}') == "Hel"
    assert oai.feed_line('data: {"choices":[{"delta":{"content":""},"finish_reason":null}]}') is None
    assert oai.feed_line('data: {"choices":[{"delta":{"content":"lo!"},"finish_reason":"stop"}]}') == "lo!"
    assert oai.feed_line("data: [DONE]") is None
    msg, _ = oai.finalize()
    assert msg["content"] == "Hello!"

    anth = SseAccumulator("anthropic")
    blk = 'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"Hi "}}'
    dlt = 'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"there"}}'
    assert anth.feed_line(blk) == "Hi "
    assert anth.feed_line(dlt) == "there"
    assert anth.feed_line('data: {"type":"content_block_stop","index":0}') is None
    assert anth.feed_line('data: {"type":"message_stop"}') is None
    amsg, _ = anth.finalize()
    assert amsg["content"] == "Hi there"


async def test_openai_anthropic_and_router_sse_on_delta() -> None:
    oai_chunks = _oai_turn(deltas=("Hello ", "world", "!"))
    anth_chunks = _anth_turn(("Anthropic ", "stream ", "ok"))
    router_chunks = _oai_turn(deltas=("Routed ", "delta"))

    async with _local_sse_server([oai_chunks, anth_chunks, router_chunks]) as base_url:
        got_oai: list[str] = []
        oai = OpenAICompatBackend(base_url=base_url, api_key="k", capability=_cap())
        msg, _ = await oai.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}],
            purpose=LlmCallPurpose.MAIN_LOOP, on_delta=got_oai.append,
        )
        assert got_oai == ["Hello ", "world", "!"]
        assert msg["content"] == "Hello world!"

        got_anth: list[str] = []

        async def _async_collect(chunk: str) -> None:
            got_anth.append(chunk)

        anth = AnthropicBackend(base_url=base_url, api_key="k", capability=_cap("anthropic", "claude-4"))
        amsg, _ = await anth.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}],
            purpose=LlmCallPurpose.MAIN_LOOP, on_delta=_async_collect,
        )
        assert got_anth == ["Anthropic ", "stream ", "ok"]
        assert amsg["content"] == "Anthropic stream ok"

        got_router: list[str] = []
        router = CapabilityRouter([oai])
        rmsg, _ = await router.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}],
            purpose=LlmCallPurpose.MAIN_LOOP, on_delta=got_router.append,
        )
        assert got_router == ["Routed ", "delta"]
        assert rmsg["content"] == "Routed delta"


async def test_sse_on_delta_crashing_callback_and_cancelled_error() -> None:
    async with _local_sse_server([
        _oai_turn(deltas=("a", "b")),
        _anth_turn(("x", "y")),
        _oai_turn(deltas=("c", "d")),
        _anth_turn(("p", "q")),
    ]) as base_url:
        oai = OpenAICompatBackend(base_url=base_url, api_key="k", capability=_cap())
        anth = AnthropicBackend(base_url=base_url, api_key="k", capability=_cap("anthropic", "claude-4"))

        def _crash_sync(_chunk: str) -> None:
            raise RuntimeError("UI widget exploded")

        async def _crash_async(_chunk: str) -> None:
            raise RuntimeError("async UI exploded")

        msg1, _ = await oai.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "1"}], on_delta=_crash_sync,
        )
        assert msg1["content"] == "ab"
        msg2, _ = await anth.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "2"}], on_delta=_crash_async,
        )
        assert msg2["content"] == "xy"

        async def _cancel_cb(_chunk: str) -> None:
            raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await oai.complete(frozen_prefix=[], timeline=[{"role": "user", "content": "3"}], on_delta=_cancel_cb)
        with pytest.raises(asyncio.CancelledError):
            await anth.complete(frozen_prefix=[], timeline=[{"role": "user", "content": "4"}], on_delta=_cancel_cb)


async def test_kernel_hooks_fire_in_order_including_approval_and_tool_status(tmp_path: Path) -> None:
    turns = [
        _oai_turn(
            deltas=("Step1 ", "calling"),
            tool_calls=[
                ("tc_1", "danger_op", '{"msg":"approve-me"}'),
                ("tc_2", "fail_op", '{"msg":"fail-me"}'),
            ],
        ),
        _oai_turn(deltas=("All ", "done.")),
    ]
    events: list[tuple[Any, ...]] = []

    async def _approve(intent: ToolIntent, _dec: PolicyDecision) -> OwnerMandate:
        events.append(("mandate_provider", intent.tool_name))
        now = int(time.time() * 1000)
        return OwnerMandate.sign(
            OWNER_SECRET,
            run_id=intent.run_id,
            action_hash=intent.action_hash,
            nonce=f"n-{intent.intent_id}",
            issued_by="owner",
            expires_at_ms=now + 60_000,
        )

    async def _on_step(step_num: int, phase: RunPhase) -> None:
        events.append(("step", step_num, phase))

    def _on_tool_start(cid: str, name: str, args: dict[str, Any]) -> None:
        events.append(("tool_start", cid, name, args))

    async def _on_tool_end(cid: str, name: str, rc: int, dur_ms: int) -> None:
        assert isinstance(dur_ms, int) and dur_ms >= 0
        events.append(("tool_end", cid, name, rc))

    def _on_delta(chunk: str) -> None:
        events.append(("delta", chunk))

    def _on_approval_wait(waiting: bool) -> None:
        events.append(("approval_wait", waiting))

    async with _local_sse_server(turns) as base_url:
        engine, db, grant = await _make_engine(tmp_path, base_url, mandate_provider=_approve)
        try:
            hooks = TurnHooks(
                on_step=_on_step,
                on_tool_start=_on_tool_start,
                on_tool_end=_on_tool_end,
                on_delta=_on_delta,
                on_approval_wait=_on_approval_wait,
            )
            res = await engine.run(
                RunRequest("s-order", "lane-order", "do work", grant),
                control=TurnControl(hooks=hooks),
            )
            assert res.phase == RunPhase.COMPLETED
            assert res.final_output == "All done."
            assert events == [
                ("step", 1, RunPhase.STEP_LOOP),
                ("delta", "Step1 "),
                ("delta", "calling"),
                ("tool_start", "tc_1", "danger_op", {"msg": "approve-me"}),
                ("approval_wait", True),
                ("mandate_provider", "danger_op"),
                ("approval_wait", False),
                ("tool_end", "tc_1", "danger_op", 0),
                ("tool_start", "tc_2", "fail_op", {"msg": "fail-me"}),
                ("tool_end", "tc_2", "fail_op", 1),
                ("step", 2, RunPhase.STEP_LOOP),
                ("delta", "All "),
                ("delta", "done."),
            ]
        finally:
            await db.close()


async def test_kernel_crashing_hooks_never_crash_turn(tmp_path: Path) -> None:
    turns = [
        _oai_turn(deltas=("chunk",), tool_calls=[("tc_1", "danger_op", '{"msg":"hi"}')]),
        _oai_turn(deltas=("survived",)),
    ]

    async def _deny(_intent: ToolIntent, _dec: PolicyDecision) -> OwnerMandate | None:
        return None

    def _boom(*_args: Any) -> None:
        raise RuntimeError("broken UI callback")

    async def _async_boom(*_args: Any) -> None:
        raise RuntimeError("broken async UI callback")

    async with _local_sse_server(turns) as base_url:
        engine, db, grant = await _make_engine(tmp_path, base_url, mandate_provider=_deny)
        try:
            hooks = TurnHooks(
                on_step=_boom,
                on_tool_start=_async_boom,
                on_tool_end=_boom,
                on_delta=_async_boom,
                on_approval_wait=_boom,
            )
            res = await engine.run(
                RunRequest("s-crash", "lane-crash", "run safely", grant),
                control=TurnControl(hooks=hooks),
            )
            assert res.phase == RunPhase.COMPLETED
            assert res.final_output == "survived"
        finally:
            await db.close()


async def test_kernel_cancelled_error_in_hooks_propagates(tmp_path: Path) -> None:
    async def _cancel(*_args: Any) -> None:
        raise asyncio.CancelledError

    async def _deny(_intent: ToolIntent, _dec: PolicyDecision) -> OwnerMandate | None:
        return None

    # 1. CancelledError in on_step
    async with _local_sse_server([_oai_turn(deltas=("ok",))]) as base_url:
        engine, db, grant = await _make_engine(tmp_path / "c1", base_url)
        try:
            with pytest.raises(asyncio.CancelledError):
                await engine.run(
                    RunRequest("s-c1", "l-c1", "hi", grant),
                    control=TurnControl(hooks=TurnHooks(on_step=_cancel)),
                )
        finally:
            await db.close()

    # 2. CancelledError in on_delta
    async with _local_sse_server([_oai_turn(deltas=("tok",))]) as base_url:
        engine, db, grant = await _make_engine(tmp_path / "c2", base_url)
        try:
            with pytest.raises(asyncio.CancelledError):
                await engine.run(
                    RunRequest("s-c2", "l-c2", "hi", grant),
                    control=TurnControl(hooks=TurnHooks(on_delta=_cancel)),
                )
        finally:
            await db.close()

    # 3. CancelledError in on_tool_start
    async with _local_sse_server([_oai_turn(tool_calls=[("t1", "echo_op", "{}")])]) as base_url:
        engine, db, grant = await _make_engine(tmp_path / "c3", base_url)
        try:
            with pytest.raises(asyncio.CancelledError):
                await engine.run(
                    RunRequest("s-c3", "l-c3", "hi", grant),
                    control=TurnControl(hooks=TurnHooks(on_tool_start=_cancel)),
                )
        finally:
            await db.close()

    # 4. CancelledError in on_approval_wait
    async with _local_sse_server([_oai_turn(tool_calls=[("t1", "danger_op", "{}")])]) as base_url:
        engine, db, grant = await _make_engine(tmp_path / "c4", base_url, mandate_provider=_deny)
        try:
            with pytest.raises(asyncio.CancelledError):
                await engine.run(
                    RunRequest("s-c4", "l-c4", "hi", grant),
                    control=TurnControl(hooks=TurnHooks(on_approval_wait=_cancel)),
                )
        finally:
            await db.close()


async def test_backward_compatibility_run_and_cancel_event(tmp_path: Path) -> None:
    async with _local_sse_server([_oai_turn(deltas=("plain ok",)), _oai_turn(deltas=("never",))]) as base_url:
        engine, db, grant = await _make_engine(tmp_path, base_url)
        try:
            # 1. Legacy run(req)
            res1 = await engine.run(RunRequest("s-bc1", "l-bc1", "hello", grant))
            assert res1.phase == RunPhase.COMPLETED
            assert res1.final_output == "plain ok"

            # 2. Legacy run(req, cancel_event=ev)
            ev_legacy = asyncio.Event()
            ev_legacy.set()
            res2 = await engine.run(RunRequest("s-bc2", "l-bc2", "hello", grant), cancel_event=ev_legacy)
            assert res2.phase == RunPhase.CANCELLED

            # 3. TurnControl.cancel_event takes precedence over cancel_event
            ev_unset = asyncio.Event()
            ev_ctrl = asyncio.Event()
            ev_ctrl.set()
            res3 = await engine.run(
                RunRequest("s-bc3", "l-bc3", "hello", grant),
                cancel_event=ev_unset,
                control=TurnControl(cancel_event=ev_ctrl, steer_queue=asyncio.Queue()),
            )
            assert res3.phase == RunPhase.CANCELLED
        finally:
            await db.close()

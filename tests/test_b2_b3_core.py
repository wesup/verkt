"""Red-proof E2E and boundary tests for Slice Core-B2B3 (Multimodal ContentBlock + Append-Only /steer)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from verkt.context import ContextBuilder, DoomLoopBreaker, OutputOffloader, build_frozen_prefix
from verkt.domain import (
    BoundaryFacts,
    CapabilityMatrix,
    ContentBlock,
    ExecutionGrant,
    IsolationState,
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
)
from verkt.llm import AnthropicBackend, CapabilityRouter, OpenAICompatBackend, repair_tool_args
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

OWNER_SECRET = b"verkt-b2b3-core-owner-secret-32!"
PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
PDF_B64 = "JVBERi0xLjQKJeLjz9MK"


def _sse(payload: dict[str, Any] | str, event: str | None = None) -> bytes:
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    body = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    lines.append(f"data: {body}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def _oai_turn(
    *, deltas: Sequence[str] = (), tool_calls: Sequence[tuple[str, str, str]] = (),
) -> list[bytes]:
    chunks = [_sse({"choices": [{"delta": {"content": d}, "finish_reason": None}]}) for d in deltas]
    for idx, (cid, name, args_str) in enumerate(tool_calls):
        tc = {"index": idx, "id": cid, "function": {"name": name, "arguments": args_str}}
        chunks.append(_sse({"choices": [{"delta": {"tool_calls": [tc]}, "finish_reason": None}]}))
    chunks.append(_sse({"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool_calls else "stop"}]}))
    chunks.append(_sse({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}))
    chunks.append(_sse("[DONE]"))
    return chunks


def _anth_turn(deltas: Sequence[str]) -> list[bytes]:
    u = {"input_tokens": 40, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 1}
    chunks = [
        _sse({"type": "message_start", "message": {"usage": u}}, "message_start"),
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
async def _recording_sse_server(
    turns: Sequence[list[bytes]],
) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    queue = list(turns)
    recorded: list[dict[str, Any]] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = (await reader.readline()).decode("utf-8")
            if not req_line:
                return
            _, path, _ = req_line.strip().split(" ", 2)
            headers: dict[str, str] = {}
            while True:
                h = (await reader.readline()).decode("utf-8")
                if h in ("\r\n", "\n", ""):
                    break
                k, _, v = h.partition(":")
                headers[k.strip().lower()] = v.strip()
            clen = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(clen) if clen > 0 else b"{}"
            recorded.append({"path": path, "body": json.loads(raw_body.decode("utf-8"))})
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
        yield f"http://127.0.0.1:{port}", recorded


def _cap(provider: str = "openai", model: str = "gpt-5", *, vision: bool = False) -> CapabilityMatrix:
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
        supports_vision=vision,
    )


class _HookableToolPort:
    def __init__(self, on_exec: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None) -> None:
        self._on_exec = on_exec

    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(
        self, tool_name: str, args: dict[str, Any], workspace_root: str,
    ) -> tuple[RiskTier, tuple[str, ...]]:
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
        if self._on_exec is not None:
            await self._on_exec(intent.tool_name, args)
        unk = IsolationState.UNKNOWN
        facts = BoundaryFacts("none", unk, unk, unk, False, False, "ro")
        return ToolExecOutcome(0, f"ok:{args.get('msg', '')}", TaintLevel.TRUSTED_USER, facts, 2)


class _LocalContextPort:
    def __init__(self, artifacts: SqliteArtifactStore) -> None:
        self._tools: list[dict[str, Any]] = [
            {"name": "echo_op", "description": "Echo", "parameters": {"type": "object", "properties": {}}},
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
    provider: str = "openai",
    vision: bool = False,
    max_steps: int = 6,
    on_exec: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
    ingress_sanitizer: Callable[[str], str] | None = None,
) -> tuple[KernelEngine, SqliteEngine, ExecutionGrant]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    db = SqliteEngine(tmp_path / "state.db")
    await db.migrate()
    blobs = tmp_path / "blobs"
    blobs.mkdir(exist_ok=True)
    artifacts = SqliteArtifactStore(db, blobs)
    cap = _cap(provider, "claude-4" if provider == "anthropic" else "gpt-5", vision=vision)
    model = (
        AnthropicBackend(base_url=base_url, api_key="sk-test", capability=cap)
        if provider == "anthropic"
        else OpenAICompatBackend(base_url=base_url, api_key="sk-test", capability=cap)
    )
    deps = KernelDeps(
        model=model,
        pep=CorePolicyEnforcementPoint(owner_secret=OWNER_SECRET),
        sandbox=BubblewrapSandbox(),
        leases=SqliteLaneLeaseStore(db),
        intents=SqliteToolIntentStore(db),
        ledger=SqliteCostLedger(db),
        audit=SqliteSecurityAuditStore(db),
        sessions=SqliteRunStore(db),
        tools=_HookableToolPort(on_exec=on_exec),
        context=_LocalContextPort(artifacts),
        ingress_sanitizer=ingress_sanitizer,
    )
    grant = ExecutionGrant(
        grant_id="g-b2b3",
        workspace_root=str(tmp_path),
        allowed_tools=frozenset({"echo_op"}),
        ro_paths=(str(tmp_path),),
        rw_paths=(str(tmp_path),),
        max_steps=max_steps,
        require_verified_sandbox=False,
    )
    return KernelEngine(deps), db, grant


# ---------------------------------------------------------------------------
# 1. ContentBlock Fail-Closed Validation
# ---------------------------------------------------------------------------


def test_content_block_validation_and_serialization() -> None:
    tb = ContentBlock(type="text", text="hello")
    assert tb.to_storage_dict() == {"type": "text", "text": "hello"}
    assert tb.to_wire_dict() == {"type": "text", "text": "hello"}

    ib = ContentBlock(
        type="image",
        mime_type="image/png",
        data_b64=PNG_B64,
        artifact_id="art-1",
        filename="dot.png",
        byte_size=68,
    )
    sd = ib.to_storage_dict()
    assert "data_b64" not in sd
    assert sd == {
        "type": "image",
        "mime_type": "image/png",
        "artifact_id": "art-1",
        "filename": "dot.png",
        "byte_size": 68,
    }
    wd = ib.to_wire_dict()
    assert wd["data_b64"] == PNG_B64

    db_blk = ContentBlock(type="document", mime_type="application/pdf", artifact_id="art-pdf", byte_size=0)
    assert db_blk.to_storage_dict()["byte_size"] == 0
    assert "data_b64" not in db_blk.to_wire_dict()

    # Invalid cases (fail-closed)
    with pytest.raises(ValueError):
        ContentBlock(type="text", text=None)
    with pytest.raises(ValueError):
        ContentBlock(type="text", text=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ContentBlock(type="image", mime_type="", data_b64=PNG_B64)
    with pytest.raises(ValueError):
        ContentBlock(type="image", mime_type="image/png\x00", data_b64=PNG_B64)
    with pytest.raises(ValueError):
        ContentBlock(type="image", mime_type="image/png extra", data_b64=PNG_B64)
    with pytest.raises(ValueError):
        ContentBlock(type="image", mime_type="image/png", data_b64=PNG_B64, byte_size=True)
    with pytest.raises(ValueError):
        ContentBlock(type="image", mime_type="image/png", data_b64=PNG_B64, byte_size=-1)
    with pytest.raises(ValueError):
        ContentBlock(type="image", mime_type="image/png")
    with pytest.raises(ValueError):
        ContentBlock(type="document", mime_type="application/pdf", data_b64="   ", artifact_id="")
    with pytest.raises(ValueError):
        ContentBlock(type="audio", mime_type="audio/wav", data_b64="AA==")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Multimodal E2E: OpenAI Vision, Anthropic Vision + PDF, Vision=False Fallback, ZERO data_b64 in SQLite
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multimodal_e2e_openai_vision_and_zero_b64_in_sqlite(tmp_path: Path) -> None:
    blocks = (
        ContentBlock(type="text", text="Inspect SECRET_TOKEN image"),
        ContentBlock(
            type="image", mime_type="image/png", data_b64=PNG_B64,
            artifact_id="art-img-1", filename="screen.png", byte_size=68,
        ),
    )
    async with _recording_sse_server([_oai_turn(deltas=("Looks good",))]) as (url, recorded):
        engine, db, grant = await _make_engine(
            tmp_path / "oai_v", url, provider="openai", vision=True,
            ingress_sanitizer=lambda s: s.replace("SECRET_TOKEN", "[REDACTED]"),
        )
        req = RunRequest(
            session_id="s-mm-oai", lane_key="l-mm-oai", prompt="fallback",
            grant=grant, content_blocks=blocks,
        )
        res = await engine.run(req)
        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "Looks good"

        # Wire payload sent to OpenAI includes sanitized text and data: URI image_url
        user_msgs = [m for m in recorded[0]["body"]["messages"] if m["role"] == "user"]
        assert len(user_msgs) == 1
        wire_content = user_msgs[0]["content"]
        assert isinstance(wire_content, list)
        assert wire_content[0] == {"type": "text", "text": "Inspect [REDACTED] image"}
        assert wire_content[1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}

        # SQLite turns.content_json has ZERO data_b64 and sanitized text!
        rows = await db.run_read(lambda c: c.execute("SELECT role, content_json FROM turns ORDER BY seq").fetchall())
        user_row = next(r for r in rows if r["role"] == "user")
        assert PNG_B64 not in user_row["content_json"]
        assert "data_b64" not in user_row["content_json"]
        assert "SECRET_TOKEN" not in user_row["content_json"]
        stored = json.loads(user_row["content_json"])
        assert stored["content"][0] == {"type": "text", "text": "Inspect [REDACTED] image"}
        assert stored["content"][1]["artifact_id"] == "art-img-1"


@pytest.mark.asyncio
async def test_multimodal_e2e_anthropic_vision_pdf_and_non_vision_fallback(tmp_path: Path) -> None:
    blocks = (
        ContentBlock(type="text", text="Read image and pdf"),
        ContentBlock(
            type="image", mime_type="image/png", data_b64=PNG_B64,
            artifact_id="art-i", filename="a.png", byte_size=68,
        ),
        ContentBlock(
            type="document", mime_type="application/pdf", data_b64=PDF_B64,
            artifact_id="art-p", filename="spec.pdf", byte_size=15,
        ),
    )
    # Anthropic vision=True -> native image + document base64 blocks
    async with _recording_sse_server([_anth_turn(("ok-anth",))]) as (url, recorded):
        engine, db, grant = await _make_engine(tmp_path / "anth_v", url, provider="anthropic", vision=True)
        res = await engine.run(
            RunRequest("s-mm-a", "l-mm-a", "", grant, content_blocks=blocks),
        )
        assert res.phase == RunPhase.COMPLETED
        u_content = recorded[0]["body"]["messages"][0]["content"]
        assert u_content[0] == {"type": "text", "text": "Read image and pdf"}
        assert u_content[1] == {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64},
        }
        assert u_content[2] == {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64},
        }
        rows = await db.run_read(lambda c: c.execute("SELECT content_json FROM turns WHERE role='user'").fetchall())
        assert PNG_B64 not in rows[0]["content_json"]
        assert PDF_B64 not in rows[0]["content_json"]

    # supports_vision=False -> [ATTACHED ...] fallback text, no base64 on wire
    async with _recording_sse_server([_oai_turn(deltas=("ok-nv",))]) as (url, recorded):
        engine, _, grant = await _make_engine(tmp_path / "oai_nv", url, provider="openai", vision=False)
        res = await engine.run(
            RunRequest("s-mm-nv", "l-mm-nv", "", grant, content_blocks=blocks),
        )
        assert res.phase == RunPhase.COMPLETED
        user_msgs = [m for m in recorded[0]["body"]["messages"] if m["role"] == "user"]
        u_content = user_msgs[0]["content"]
        assert u_content[0] == {"type": "text", "text": "Read image and pdf"}
        assert u_content[1]["type"] == "text"
        assert u_content[1]["text"] == "[ATTACHED image filename=a.png mime=image/png artifact_id=art-i bytes=68]"
        assert u_content[2]["text"] == (
            "[ATTACHED document filename=spec.pdf mime=application/pdf artifact_id=art-p bytes=15]"
        )
        assert PNG_B64 not in json.dumps(recorded[0]["body"])


# ---------------------------------------------------------------------------
# 3. ContextBuilder Multimodal Token Estimation & Compaction
# ---------------------------------------------------------------------------


def test_context_builder_multimodal_tokens_and_compaction() -> None:
    prefix = build_frozen_prefix(core_instructions="Sys", tools=[])
    huge_b64 = "A" * 200_000
    mm_turn: dict[str, Any] = {
        "role": "user",
        "content": [
            {"type": "text", "text": "x" * 2000},
            {"type": "image", "mime_type": "image/png", "data_b64": huge_b64, "artifact_id": "a1", "byte_size": 150000},
            {"type": "document", "mime_type": "application/pdf", "artifact_id": "a2", "byte_size": 5000},
        ],
    }
    # If base64 length were counted, tokens would be > 50_000; with ~1000/media block it's ~2500
    builder = ContextBuilder(
        max_context_tokens=10_000, compaction_ratio=0.75, keep_recent_turns=1, max_old_turn_chars=300,
    )
    plan_no = builder.check_compaction(prefix, [mm_turn], current_epoch=0)
    assert not plan_no.needed
    assert 2000 <= plan_no.estimated_tokens < 4000

    # Trigger compaction with a smaller context window -> long text block summarized, image/doc blocks preserved!
    small_builder = ContextBuilder(
        max_context_tokens=3000, compaction_ratio=0.75, keep_recent_turns=1, max_old_turn_chars=300,
    )
    recent_turn = {"role": "assistant", "content": "recent"}
    plan_yes = small_builder.check_compaction(prefix, [mm_turn, recent_turn], current_epoch=0)
    assert plan_yes.needed
    assert plan_yes.next_epoch == 1
    compacted_blocks = plan_yes.compacted_turns[0]["content"]
    assert isinstance(compacted_blocks, list)
    assert len(compacted_blocks) == 3
    assert "[COMPACTED_TURN role=user" in compacted_blocks[0]["text"]
    assert compacted_blocks[1]["type"] == "image"
    assert compacted_blocks[1]["artifact_id"] == "a1"
    assert compacted_blocks[2]["type"] == "document"
    assert compacted_blocks[2]["artifact_id"] == "a2"


# ---------------------------------------------------------------------------
# 4. B3 Live Append-Only /steer: Mid-Turn Injection, Prefix Invariance, Leftover Persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_steer_mid_turn_preserves_prefix_and_appends_role_steer(tmp_path: Path) -> None:
    steer_q: asyncio.Queue[str] = asyncio.Queue()

    async def _inject_steer_during_tool(tool_name: str, args: dict[str, Any]) -> None:
        # Simulate user sending /steer while tool is executing!
        steer_q.put_nowait("   ")  # empty/whitespace must be ignored
        steer_q.put_nowait("Switch to plan B SECRET_X")

    turns = [
        _oai_turn(tool_calls=[("tc1", "echo_op", '{"msg":"step1"}')]),
        _oai_turn(deltas=("Following plan B",)),
    ]
    async with _recording_sse_server(turns) as (url, recorded):
        engine, db, grant = await _make_engine(
            tmp_path / "steer_mid",
            url,
            on_exec=_inject_steer_during_tool,
            ingress_sanitizer=lambda s: s.replace("SECRET_X", "[CLEAN]"),
        )
        res = await engine.run(
            RunRequest("s-steer", "l-steer", "Start plan A", grant),
            control=TurnControl(steer_queue=steer_q),
        )
        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "Following plan B"
        assert len(recorded) == 2

        # Step 1 messages did NOT have steer; Step 2 messages have earlier turns UNMUTATED + appended steer!
        msgs_1 = recorded[0]["body"]["messages"]
        msgs_2 = recorded[1]["body"]["messages"]
        assert msgs_2[: len(msgs_1)] == msgs_1
        assert msgs_2[-1] == {"role": "user", "content": "[STEER] Switch to plan B [CLEAN]"}

        # SQLite turns has role="steer" persisted, and llm_calls has prefix_broken == 0!
        def _inspect(conn: sqlite3.Connection) -> tuple[list[tuple[str, str]], list[int]]:
            t_rows = [
                (r["role"], r["content_json"])
                for r in conn.execute("SELECT role, content_json FROM turns ORDER BY seq")
            ]
            pb_rows = [
                int(r["prefix_broken"])
                for r in conn.execute("SELECT prefix_broken FROM llm_calls ORDER BY created_at_ms")
            ]
            return t_rows, pb_rows

        t_rows, pb_rows = await db.run_read(_inspect)
        steer_rows = [c for role, c in t_rows if role == "steer"]
        assert len(steer_rows) == 1
        assert json.loads(steer_rows[0]) == {"role": "steer", "content": "Switch to plan B [CLEAN]"}
        assert pb_rows == [0, 0]


@pytest.mark.asyncio
async def test_leftover_steer_persisted_on_max_steps_not_dropped(tmp_path: Path) -> None:
    steer_q: asyncio.Queue[str] = asyncio.Queue()

    async def _inject_after_last_tool(tool_name: str, args: dict[str, Any]) -> None:
        steer_q.put_nowait("Leftover steer after max_steps")

    # max_steps=1: step 1 runs a tool, loop exits due to max_steps -> leftover steer must still be persisted!
    turns = [_oai_turn(tool_calls=[("tc1", "echo_op", '{"msg":"only"}')])]
    async with _recording_sse_server(turns) as (url, _):
        engine, db, grant = await _make_engine(
            tmp_path / "steer_leftover", url, max_steps=1, on_exec=_inject_after_last_tool,
        )
        res = await engine.run(
            RunRequest("s-left", "l-left", "Run one step", grant),
            control=TurnControl(steer_queue=steer_q),
        )
        assert res.phase == RunPhase.COMPLETED
        assert res.step_count == 1
        assert steer_q.empty()

        rows = await db.run_read(
            lambda c: c.execute("SELECT role, content_json FROM turns WHERE role='steer'").fetchall()
        )
        assert len(rows) == 1
        assert json.loads(rows[0]["content_json"]) == {"role": "steer", "content": "Leftover steer after max_steps"}


@pytest.mark.asyncio
async def test_capability_router_allows_500kb_image_within_128k_context() -> None:
    import base64

    big_img_b64 = base64.b64encode(b"\x89PNG" + b"\x00" * 512_000).decode("ascii")
    img_blk = ContentBlock(
        type="image", mime_type="image/png", data_b64=big_img_b64,
        artifact_id="art-500k", filename="large.png", byte_size=512_004,
    )
    async with _recording_sse_server([_oai_turn(deltas=("vision-ok",))]) as (url, recorded):
        backend = OpenAICompatBackend(base_url=url, api_key="sk-test", capability=_cap("openai", "gpt-5", vision=True))
        router = CapabilityRouter([backend])
        msg, _usage = await router.complete(
            frozen_prefix=[{"role": "system", "content": "Inspect image"}],
            timeline=[{
                "role": "user",
                "content": [ContentBlock(type="text", text="Describe").to_wire_dict(), img_blk.to_wire_dict()],
            }],
        )
        assert msg["content"] == "vision-ok"
        assert len(recorded) == 1

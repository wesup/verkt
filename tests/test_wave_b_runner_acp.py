"""Wave B tests: ACP multimodal serialization & on_delta, runner/review_loop control & content_blocks."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from verkt.domain.models import (
    CapabilityMatrix,
    ContentBlock,
    LlmCallPurpose,
    LlmUsage,
    RunPhase,
)
from verkt.kernel.ports import TurnControl, TurnHooks
from verkt.sandbox.bwrap import BubblewrapSandbox
from verkt.storage.engine import SqliteEngine
from verkt_plugins import AcpPersistentBackend, run_agent_task

_BWRAP_OK = (
    sys.platform.startswith("linux")
    and shutil.which("bwrap") is not None
    and BubblewrapSandbox().probe().satisfies_strict(allow_network=False, require_ro=True)
)
NEEDS_BWRAP = pytest.mark.skipif(not _BWRAP_OK, reason="Verified bwrap sandbox unavailable")

_MOCK_ACP_SCRIPT = r'''
import json, os, sys

log_path = sys.argv[1]
pid = os.getpid()
sess_counter = 0
prompt_counter = 0


def record(entry):
    entry["pid"] = pid
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


for raw in sys.stdin:
    raw = raw.strip()
    if not raw:
        continue
    req = json.loads(raw)
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params") or {}
    record({"method": method, "params": params, "raw_len": len(raw)})

    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
    elif method == "session/new":
        sess_counter += 1
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": f"s-{pid}-{sess_counter}"}})
    elif method in ("session/set_model", "session/set_config_option"):
        send({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}})
    elif method == "session/prompt":
        prompt_counter += 1
        sid = params.get("sessionId", "")
        reply = json.dumps({"content": f"acp-ok-{prompt_counter}", "tool_calls": []})
        for part in (reply[:12], reply[12:24], reply[24:]):
            if part:
                send({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {
                        "sessionId": sid,
                        "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": part}},
                    },
                })
        send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
'''


def _write_mock_acp(tmp_path: Path) -> Path:
    script = tmp_path / "mock_acp_wave_b.py"
    script.write_text(f"#!{sys.executable}\n{_MOCK_ACP_SCRIPT}", encoding="utf-8")
    os.chmod(script, stat.S_IRWXU)
    return script


def _read_log(log_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "hello.txt").write_text("hello\n", encoding="utf-8")
    git = shutil.which("git") or "/usr/bin/git"
    for args in (
        [git, "init", "-q"],
        [git, "config", "user.email", "test@verkt.local"],
        [git, "config", "user.name", "Verkt Test"],
        [git, "add", "."],
        [git, "commit", "-q", "-m", "initial"],
    ):
        subprocess.run(args, cwd=str(repo), check=True, timeout=15)


# ---------------------------------------------------------------------------
# 1. AcpPersistentBackend: multimodal serialization (zero data_b64 inlined)
# ---------------------------------------------------------------------------
async def test_acp_serializes_multimodal_blocks_without_inlining_data_b64(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "acp_mm.jsonl"
    big_b64 = base64.b64encode(b"A" * (3 * 1024 * 1024)).decode("ascii")  # 4 MB base64
    doc_b64 = base64.b64encode(b"%PDF-1.4 fake payload").decode("ascii")

    user_msg: dict[str, Any] = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Inspect these attachments"},
            {
                "type": "image",
                "filename": "shot.png",
                "mime_type": "image/png",
                "artifact_id": "art-img-1",
                "byte_size": 3145728,
                "data_b64": big_b64,
            },
            {
                "type": "document",
                "filename": "spec.pdf",
                "mime_type": "application/pdf",
                "artifact_id": "art-doc-2",
                "byte_size": 21,
                "data_b64": doc_b64,
            },
        ],
    }
    plain_msg: dict[str, Any] = {"role": "assistant", "content": "plain string unchanged"}

    async with AcpPersistentBackend(str(script), acp_args=(str(log_path),), timeout_sec=10.0) as backend:
        parsed, _usage = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[user_msg, plain_msg],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert parsed["content"] == "acp-ok-1"

        # Turn 2: reload same turn 1 without data_b64 (like SQLite storage) -> KV-cache session reused!
        stored_user_msg = {
            "role": "user",
            "content": [
                {k: v for k, v in b.items() if k != "data_b64"}
                for b in user_msg["content"]
            ],
        }
        parsed2, _ = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[stored_user_msg, plain_msg, {"role": "user", "content": "follow-up"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert parsed2["content"] == "acp-ok-2"

    # Caller's dict was NOT mutated
    assert user_msg["content"][1]["data_b64"] == big_b64

    entries = _read_log(log_path)
    prompt_entries = [e for e in entries if e["method"] == "session/prompt"]
    assert len(prompt_entries) == 2

    # Line buffer stayed tiny (< 10 KB, nowhere near 4 MB)
    assert prompt_entries[0]["raw_len"] < 10_000
    prompt_text_1 = prompt_entries[0]["params"]["prompt"][0]["text"]
    assert big_b64[:64] not in prompt_text_1
    assert doc_b64 not in prompt_text_1
    assert "data_b64" not in prompt_text_1

    payload_1 = json.loads(prompt_text_1)
    msgs_1 = payload_1["messages"]
    assert msgs_1[1]["content"] == (
        "Inspect these attachments\n"
        "[ATTACHED image filename=shot.png mime=image/png artifact_id=art-img-1 bytes=3145728]\n"
        "[ATTACHED document filename=spec.pdf mime=application/pdf artifact_id=art-doc-2 bytes=21]"
    )
    assert msgs_1[2]["content"] == "plain string unchanged"

    # Session was reused on turn 2 (delta_messages, same sessionId)
    assert prompt_entries[1]["params"]["sessionId"] == prompt_entries[0]["params"]["sessionId"]
    payload_2 = json.loads(prompt_entries[1]["params"]["prompt"][0]["text"])
    assert "delta_messages" in payload_2


# ---------------------------------------------------------------------------
# 2. AcpPersistentBackend: streaming on_delta (sync, async, crash-resilient, cancel-safe)
# ---------------------------------------------------------------------------
async def test_acp_on_delta_streaming_and_fault_isolation(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "acp_delta.jsonl"

    async with AcpPersistentBackend(str(script), acp_args=(str(log_path),), timeout_sec=10.0) as backend:
        # Async callback receives chunks in order
        async_chunks: list[str] = []

        async def _async_delta(chunk: str) -> None:
            await asyncio.sleep(0)
            async_chunks.append(chunk)

        parsed, _ = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "hi"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
            on_delta=_async_delta,
        )
        assert parsed["content"] == "acp-ok-1"
        assert len(async_chunks) >= 2
        assert "".join(async_chunks) == json.dumps({"content": "acp-ok-1", "tool_calls": []})

        # Sync callback also works
        sync_chunks: list[str] = []
        parsed2, _ = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "hi"}, {"role": "user", "content": "sync"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
            on_delta=sync_chunks.append,
        )
        assert parsed2["content"] == "acp-ok-2"
        assert "".join(sync_chunks) == json.dumps({"content": "acp-ok-2", "tool_calls": []})

        # Crashing on_delta callback must NOT crash ACP
        def _crashing_delta(_chunk: str) -> None:
            raise RuntimeError("UI widget exploded")

        parsed3, _ = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "crash-cb"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
            on_delta=_crashing_delta,
        )
        assert parsed3["content"] == "acp-ok-3"

        # CancelledError inside on_delta MUST propagate (never swallowed)
        async def _cancelling_delta(_chunk: str) -> None:
            raise asyncio.CancelledError("user aborted stream")

        with pytest.raises(asyncio.CancelledError):
            await backend.complete(
                frozen_prefix=[{"role": "system", "content": "sys"}],
                timeline=[{"role": "user", "content": "cancel-cb"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
                on_delta=_cancelling_delta,
            )


# ---------------------------------------------------------------------------
# 3. run_agent_task: control (hooks + steer_queue + cancel_event) & content_blocks E2E
# ---------------------------------------------------------------------------
class _RecordingBackend:
    """In-process ModelBackend stub that exercises on_delta, tool calls, and inspects wire timeline."""

    def __init__(self, *, responses: list[dict[str, Any]], stream_chunks: Sequence[str] = ("he", "llo")) -> None:
        self._responses = list(responses)
        self._stream_chunks = tuple(stream_chunks)
        self.seen_timelines: list[list[dict[str, Any]]] = []
        self._cap = CapabilityMatrix(
            provider_id="test",
            model_id="test-model",
            max_context_tokens=128_000,
            supports_tools=True,
            supports_prompt_cache=True,
            supports_strict_json=True,
            input_usd_per_1m=0.0,
            cached_input_usd_per_1m=0.0,
            output_usd_per_1m=0.0,
            supports_vision=True,
        )

    def capabilities(self) -> CapabilityMatrix:
        return self._cap

    async def complete(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (),
        tools: Sequence[dict[str, Any]] = (),
        purpose: LlmCallPurpose = LlmCallPurpose.MAIN_LOOP,
        cancel_event: asyncio.Event | None = None,
        on_delta: Callable[[str], Awaitable[None] | None] | None = None,
    ) -> tuple[dict[str, Any], LlmUsage]:
        _ = (frozen_prefix, ephemeral_tail, tools, purpose, cancel_event)
        self.seen_timelines.append([dict(m) for m in timeline])
        if on_delta is not None:
            for ch in self._stream_chunks:
                res = on_delta(ch)
                if res is not None:
                    await res
        msg = self._responses.pop(0) if self._responses else {"role": "assistant", "content": "done", "tool_calls": []}
        return msg, LlmUsage(10, 0, 0, 5, 0.0, 1)


@NEEDS_BWRAP
async def test_run_agent_task_forwards_control_and_content_blocks_to_kernel_and_sqlite(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("alpha", encoding="utf-8")
    state_dir = tmp_path / "state"

    secret_b64 = base64.b64encode(b"PNG_BINARY_PAYLOAD_SECRET_BYTES").decode("ascii")
    blocks = (
        ContentBlock(type="text", text="Check this image"),
        ContentBlock(
            type="image",
            mime_type="image/png",
            data_b64=secret_b64,
            artifact_id="art-99",
            filename="screen.png",
            byte_size=31,
        ),
    )

    steps_seen: list[tuple[int, RunPhase]] = []
    deltas_seen: list[str] = []
    tool_starts: list[str] = []
    tool_ends: list[tuple[str, int]] = []
    steer_q: asyncio.Queue[str] = asyncio.Queue()
    steer_q.put_nowait("Also check note.txt carefully")

    hooks = TurnHooks(
        on_step=lambda step, phase: steps_seen.append((step, phase)),
        on_delta=lambda chunk: deltas_seen.append(chunk),
        on_tool_start=lambda _cid, name, _args: tool_starts.append(name),
        on_tool_end=lambda _cid, name, rc, _dur: tool_ends.append((name, rc)),
    )
    control = TurnControl(cancel_event=asyncio.Event(), steer_queue=steer_q, hooks=hooks)

    backend = _RecordingBackend(
        responses=[
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "tc-1", "name": "file", "arguments": json.dumps({"op": "read_range", "path": "note.txt"})},
                ],
            },
            {"role": "assistant", "content": "Verified alpha and image.", "tool_calls": []},
        ],
        stream_chunks=("chunk1", "chunk2"),
    )

    state_dir.mkdir(parents=True, exist_ok=True)
    db = SqliteEngine(state_dir / "verkt.db")
    await db.migrate()
    try:
        out = await run_agent_task(
            workspace=ws,
            prompt="Check this image",
            state_dir=state_dir,
            model_backend=backend,
            stop_gate=False,
            db=db,
            session_id="sess-wave-b",
            control=control,
            content_blocks=blocks,
        )
        assert out["status"] == RunPhase.COMPLETED.value
        assert out["final_text"] == "Verified alpha and image."

        # Hooks fired end-to-end
        assert len(steps_seen) == 2
        assert deltas_seen == ["chunk1", "chunk2", "chunk1", "chunk2"]
        assert tool_starts == ["file"]
        assert tool_ends == [("file", 0)]

        # Wire timeline received full multimodal blocks (with data_b64) AND drained steer message
        first_tl = backend.seen_timelines[0]
        assert first_tl[0]["role"] == "user"
        assert isinstance(first_tl[0]["content"], list)
        assert first_tl[0]["content"][1]["data_b64"] == secret_b64
        assert any(m.get("role") == "steer" and "note.txt" in str(m.get("content")) for m in first_tl)

        # SQLite turns table has ZERO data_b64 persisted!
        rows = await db.run_read(
            lambda conn: conn.execute(
                "SELECT role, content_json FROM turns WHERE session_id = ?",
                ("sess-wave-b",),
            ).fetchall(),
        )
        assert rows, "expected turns persisted in SQLite"
        all_json = "\n".join(str(r["content_json"]) for r in rows)
        assert secret_b64 not in all_json
        assert "data_b64" not in all_json
        assert any(r["role"] == "steer" for r in rows)
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_run_agent_task_control_cancel_and_review_loop_forwarding(tmp_path: Path) -> None:
    ws = tmp_path / "ws_cancel"
    _init_git_repo(ws)
    state_dir = tmp_path / "state_cancel"

    # Pre-cancelled control.cancel_event cancels cleanly without calling model
    cancel_ev = asyncio.Event()
    cancel_ev.set()
    backend = _RecordingBackend(responses=[{"role": "assistant", "content": "should not run", "tool_calls": []}])
    out = await run_agent_task(
        workspace=ws,
        prompt="hello",
        state_dir=state_dir,
        model_backend=backend,
        stop_gate=False,
        control=TurnControl(cancel_event=cancel_ev),
    )
    assert out["status"] == RunPhase.CANCELLED.value
    assert backend.seen_timelines == []

    # Backward compatibility: control=None, content_blocks=() still works
    backend_ok = _RecordingBackend(responses=[{"role": "assistant", "content": "compat ok", "tool_calls": []}])
    out_ok = await run_agent_task(
        workspace=ws,
        prompt="hello compat",
        state_dir=state_dir,
        model_backend=backend_ok,
        stop_gate=False,
    )
    assert out_ok["status"] == RunPhase.COMPLETED.value
    assert out_ok["final_text"] == "compat ok"

    # Review loop forwards control hooks to BOTH initial worker run and fix round
    fix_steps: list[int] = []
    review_backend = _RecordingBackend(
        responses=[
            # Worker round 1: edit hello.txt
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "w1",
                        "name": "file",
                        "arguments": json.dumps({
                            "op": "edit_patch",
                            "path": "hello.txt",
                            "old_text": "hello",
                            "new_text": "v1",
                        }),
                    },
                ],
            },
            {"role": "assistant", "content": "wrote v1", "tool_calls": []},
            # Reviewer round 1: REVISE
            {
                "role": "assistant",
                "content": json.dumps({
                    "verdict": "REVISE",
                    "summary": "use v2",
                    "findings": [{"severity": "low", "location": "hello.txt:1", "issue": "v1", "fix": "set v2"}],
                }),
                "tool_calls": [],
            },
            # Worker fix round: write v2
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "w2",
                        "name": "file",
                        "arguments": json.dumps({
                            "op": "edit_patch",
                            "path": "hello.txt",
                            "old_text": "v1",
                            "new_text": "v2",
                        }),
                    },
                ],
            },
            {"role": "assistant", "content": "wrote v2", "tool_calls": []},
            # Reviewer round 2: APPROVE
            {
                "role": "assistant",
                "content": json.dumps({"verdict": "APPROVE", "summary": "ok", "findings": []}),
                "tool_calls": [],
            },
        ],
    )
    out_rev = await run_agent_task(
        workspace=ws,
        prompt="update hello.txt",
        state_dir=state_dir,
        model_backend=review_backend,
        stop_gate=False,
        max_review_rounds=2,
        control=TurnControl(hooks=TurnHooks(on_step=lambda step, _ph: fix_steps.append(step))),
    )
    assert out_rev["status"] == RunPhase.COMPLETED.value
    assert out_rev["review_verdict"] == "APPROVE"
    assert out_rev["review_rounds"] == 2
    # Worker round 1 had 2 steps + worker fix round had 2 steps -> 4 on_step hook calls
    assert len(fix_steps) == 4


async def test_run_agent_task_rejects_invalid_control_and_content_blocks(tmp_path: Path) -> None:
    ws = tmp_path / "ws_bad"
    ws.mkdir()
    with pytest.raises(TypeError):
        await run_agent_task(
            workspace=ws,
            prompt="hi",
            state_dir=tmp_path / "st",
            model_backend=_RecordingBackend(responses=[]),
            control="not-a-control",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        await run_agent_task(
            workspace=ws,
            prompt="hi",
            state_dir=tmp_path / "st",
            model_backend=_RecordingBackend(responses=[]),
            content_blocks="not-a-sequence",  # type: ignore[arg-type]
        )

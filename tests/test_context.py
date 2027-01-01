"""Integration and unit tests for src/verkt/context/ (ZERO mocks at storage/security boundaries)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from verkt.context import (
    CompactionPlan,
    ContextBuilder,
    DoomLoopBreaker,
    FrozenPrefix,
    OffloadResult,
    OutputOffloader,
    build_frozen_prefix,
    estimate_tokens,
)
from verkt.domain import ModelProfile
from verkt.security import clean_cut_redact
from verkt.storage import SqliteArtifactStore, SqliteEngine

CORE_TOOLS: list[dict[str, Any]] = [
    {
        "name": "shell",
        "description": "Run sandboxed command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    },
    {
        "name": "file",
        "description": "Read/edit/write files",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    },
    {
        "name": "search",
        "description": "Search workspace",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
    },
    {
        "name": "code_exec",
        "description": "Run RO Python RPC",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}},
    },
    {
        "name": "tool_search",
        "description": "Search plugins",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    },
    {
        "name": "call_plugin_tool",
        "description": "Invoke plugin",
        "parameters": {"type": "object", "properties": {"plugin_id": {"type": "string"}}},
    },
]


async def _seed_session_and_run(engine: SqliteEngine) -> None:
    def _op(conn: sqlite3.Connection) -> None:
        conn.execute(
            "INSERT INTO sessions(session_id,lane_key,channel_id,workspace_root,model_profile,status,"
            "created_at_ms,updated_at_ms) VALUES ('s1','l1','cli','/w','frontier','ACTIVE',1000,1000)"
        )
        conn.execute(
            "INSERT INTO runs(run_id,root_run_id,session_id,role,grant_json,grant_sha256,phase,taint_level,"
            "budget_usd_limit,budget_tokens_limit,max_steps,started_at_ms) "
            "VALUES ('r1','r1','s1','primary','{}','h1','STEP_LOOP','TRUSTED_USER',1.0,100000,40,1000)"
        )

    await engine.run_write(_op)


def test_estimate_tokens_and_boundaries() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 400) == 100
    with pytest.raises(TypeError):
        estimate_tokens(None)  # type: ignore[arg-type]


def test_frozen_prefix_determinism_profiles_and_invariance() -> None:
    # Differently ordered dict keys in tool schemas must produce identical hash & JSON
    tools_reordered = [
        {"parameters": t["parameters"], "description": t["description"], "name": t["name"]}
        for t in CORE_TOOLS
    ]
    p1 = build_frozen_prefix(
        core_instructions="You are Verkt.",
        tools=CORE_TOOLS,
        pinned_memory=["Repo uses Python 3.12+.", "Never bypass PEP."],
        profile=ModelProfile.FRONTIER,
    )
    p2 = build_frozen_prefix(
        core_instructions="You are Verkt.",
        tools=tools_reordered,
        pinned_memory=["Repo uses Python 3.12+.", "Never bypass PEP."],
        profile=ModelProfile.FRONTIER,
    )
    assert isinstance(p1, FrozenPrefix)
    assert p1.prefix_hash == p2.prefix_hash
    assert p1.tools_canonical_json == p2.tools_canonical_json
    assert p1.token_estimate <= 2500

    # GUIDED profile appends deterministic step-by-step plan instruction
    guided = build_frozen_prefix(
        core_instructions="You are Verkt.",
        tools=CORE_TOOLS,
        pinned_memory=["Repo uses Python 3.12+.", "Never bypass PEP."],
        profile=ModelProfile.GUIDED,
    )
    assert guided.profile == ModelProfile.GUIDED
    assert "step-by-step plan" in guided.system_text
    assert guided.prefix_hash != p1.prefix_hash

    # Prefix hash remains invariant across turns and tool_search results in timeline
    builder = ContextBuilder(max_context_tokens=16_000)
    timeline: list[dict[str, Any]] = [
        {"role": "user", "content": "Find telegram plugin"},
        {"role": "tool", "tool_call_id": "tc1", "name": "tool_search", "content": '{"plugins":["telegram_send"]}'},
        {"role": "assistant", "content": "Found telegram_send."},
    ]
    msgs_t1, _, _ = builder.build_request(p1, timeline[:1])
    msgs_t3, _, _ = builder.build_request(p1, timeline)
    assert msgs_t1 == msgs_t3
    assert p1.prefix_hash == p2.prefix_hash

    # Mutating returned messages does not mutate FrozenPrefix
    msgs_t1.append({"role": "system", "content": "mutated"})
    assert len(p1.to_messages()) == 2


def test_frozen_prefix_caps_and_fail_closed() -> None:
    # Pinned memory > 700 tokens gets cleanly truncated to <= 700 tokens
    huge_memory = [f"Fact {i}: " + ("important context " * 20) for i in range(40)]
    prefix = build_frozen_prefix(
        core_instructions="Core system instructions.",
        tools=CORE_TOOLS,
        pinned_memory=huge_memory,
        max_pinned_tokens=700,
        max_turn0_tokens=2500,
    )
    assert estimate_tokens(prefix.pinned_memory_text) <= 700
    assert prefix.pinned_memory_text != ""

    # Turn-0 > 2500 tokens MUST fail closed with ValueError
    oversized_instructions = "A" * 10_004  # 2501 tokens alone
    with pytest.raises(ValueError, match="exceeds cap"):
        build_frozen_prefix(
            core_instructions=oversized_instructions,
            tools=CORE_TOOLS,
            max_turn0_tokens=2500,
        )

    # Boundary fail-closed checks: empty instructions, bool cap, NaN in tools
    with pytest.raises(ValueError):
        build_frozen_prefix(core_instructions="   ", tools=CORE_TOOLS)
    with pytest.raises(ValueError):
        build_frozen_prefix(core_instructions="ok", tools=CORE_TOOLS, max_turn0_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_frozen_prefix(core_instructions="ok", tools=[{"x": float("nan")}])


@pytest.mark.asyncio
async def test_output_offloader_real_storage_and_redaction(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "verkt.db")
    blobs_dir = tmp_path / "blobs"
    try:
        await engine.migrate()
        await _seed_session_and_run(engine)
        store = SqliteArtifactStore(engine, blobs_dir)
        offloader = OutputOffloader(
            artifact_store=store,
            redactor=clean_cut_redact,
            inline_token_cap=1000,
            head_lines=20,
            tail_lines=20,
        )

        # 1. Small inline output is STILL redacted and NOT written to disk/DB
        secret_inline = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
        res_inline = await offloader.process(
            session_id="s1",
            run_id="r1",
            kind="tool_offload",
            raw_text=f"line1 ok\ntoken={secret_inline}\nline3 ok",
            now_ms=10_000,
        )
        assert isinstance(res_inline, OffloadResult)
        assert res_inline.offloaded is False
        assert res_inline.artifact_id is None
        assert res_inline.redacted_count >= 1
        assert res_inline.total_lines == 3
        assert secret_inline not in res_inline.preview_text
        assert "[REDACTED]" in res_inline.preview_text

        count_before = await engine.run_read(lambda c: int(c.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0]))
        assert count_before == 0

        # 2. Large (>1000 tok) output is redacted BEFORE disk write, stored 0600, preview has head 20 + tail 20
        secret_big = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"
        lines = [f"L{i:03d}: " + ("payload-data-" * 5) for i in range(1, 121)]
        lines[49] = f"L050: leaked secret {secret_big} in middle"
        lines[114] = f"L115: API_KEY={secret_big}"
        raw_large = "\n".join(lines)
        assert estimate_tokens(raw_large) > 1000

        res_large = await offloader.process(
            session_id="s1",
            run_id="r1",
            kind="tool_offload",
            raw_text=raw_large,
            now_ms=10_500,
        )
        assert res_large.offloaded is True
        assert res_large.artifact_id is not None
        assert res_large.redacted_count >= 2
        assert res_large.total_lines == 120
        assert secret_big not in res_large.preview_text
        assert "L001:" in res_large.preview_text
        assert "L020:" in res_large.preview_text
        assert "L021:" not in res_large.preview_text
        assert "L101:" in res_large.preview_text
        assert "L120:" in res_large.preview_text
        assert res_large.artifact_id in res_large.preview_text
        assert "omitted_lines=80" in res_large.preview_text
        assert "total_lines=120" in res_large.preview_text

        # Verify DB row + real 0600 disk file has secrets redacted
        row = await engine.run_read(
            lambda c: dict(
                c.execute(
                    "SELECT rel_path, redacted FROM artifacts WHERE artifact_id=?",
                    (res_large.artifact_id,),
                ).fetchone()
            )
        )
        assert row["redacted"] == 1
        disk_file = blobs_dir / str(row["rel_path"])
        assert disk_file.exists()
        assert (os.stat(disk_file).st_mode & 0o777) == 0o600
        disk_text = disk_file.read_text(encoding="utf-8")
        assert secret_big not in disk_text
        assert "[REDACTED]" in disk_text

        # 3. Single-line huge output also offloads cleanly
        res_single = await offloader.process(
            session_id="s1",
            run_id="r1",
            kind="tool_offload",
            raw_text="Z" * 6000,
            now_ms=11_000,
        )
        assert res_single.offloaded is True
        assert res_single.artifact_id is not None
        assert res_single.artifact_id in res_single.preview_text
        assert res_single.total_lines == 1

        # Fail-closed boundary checks
        with pytest.raises(ValueError):
            await offloader.process(session_id="", run_id="r1", kind="tool_offload", raw_text="hi", now_ms=12_000)
        with pytest.raises(ValueError):
            await offloader.process(session_id="s1", run_id="r1", kind="tool_offload", raw_text="hi", now_ms=True)  # type: ignore[arg-type]
    finally:
        await engine.close()


def test_doom_loop_breaker_writes_reads_and_state_delta() -> None:
    breaker = DoomLoopBreaker(window_size=16, repeat_limit=3, readonly_repeat_limit=4)

    # 3 identical state-changing writes without state delta -> trips on 3rd
    s1 = breaker.record("file", '{"op":"edit","path":"a.py"}', "ws-hash-1", is_read_only=False)
    s2 = breaker.record("file", '{"op":"edit","path":"a.py"}', "ws-hash-1", is_read_only=False)
    s3 = breaker.record("file", '{"op":"edit","path":"a.py"}', "ws-hash-1", is_read_only=False)
    assert s1.tripped is False and s1.reason is None
    assert s2.tripped is False and s2.reason is None
    assert s3.tripped is True
    assert s3.reason == "DOOM_LOOP_TRIPPED"
    assert s3.warning_message is not None and "file" in s3.warning_message

    # State delta resets window -> no trip
    s4 = breaker.record("file", '{"op":"edit","path":"a.py"}', "ws-hash-2", is_read_only=False)
    s5 = breaker.record("file", '{"op":"edit","path":"a.py"}', "ws-hash-2", is_read_only=False)
    assert s4.tripped is False
    assert s5.tripped is False

    # RO reads allow 3 identical reads without false-tripping, and trip on 4th
    r1 = breaker.record("file", '{"op":"read","path":"a.py"}', "ws-hash-3", is_read_only=True)
    r2 = breaker.record("file", '{"op":"read","path":"a.py"}', "ws-hash-3", is_read_only=True)
    r3 = breaker.record("file", '{"op":"read","path":"a.py"}', "ws-hash-3", is_read_only=True)
    r4 = breaker.record("file", '{"op":"read","path":"a.py"}', "ws-hash-3", is_read_only=True)
    assert r1.tripped is False
    assert r2.tripped is False
    assert r3.tripped is False
    assert r4.tripped is True
    assert r4.reason == "DOOM_LOOP_TRIPPED"

    # Boundary fail-closed checks
    with pytest.raises(ValueError):
        DoomLoopBreaker(window_size=0)
    with pytest.raises(ValueError):
        DoomLoopBreaker(repeat_limit=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        breaker.record("", "{}", "ws-hash-3")


def test_context_builder_request_assembly_and_epoch_compaction() -> None:
    prefix = build_frozen_prefix(
        core_instructions="You are Verkt.",
        tools=CORE_TOOLS,
        profile=ModelProfile.FRONTIER,
    )
    builder = ContextBuilder(max_context_tokens=1000, compaction_ratio=0.75, keep_recent_turns=4)

    # 1. Request assembly keeps ephemeral_tail strictly separate from timeline
    short_timeline: list[dict[str, Any]] = [
        {"role": "user", "content": "Fix bug in parser"},
        {"role": "steer", "content": "Focus on edge cases"},
    ]
    p_msgs, t_msgs, e_msgs = builder.build_request(
        prefix,
        short_timeline,
        ephemeral_tail=["[DOOM_LOOP_TRIPPED] switch strategy", "   ", "Budget at 80%"],
    )
    assert len(p_msgs) == 1
    assert t_msgs == short_timeline
    assert len(e_msgs) == 2
    assert e_msgs[0] == {"role": "system", "content": "[DOOM_LOOP_TRIPPED] switch strategy"}
    assert e_msgs[1] == {"role": "system", "content": "Budget at 80%"}
    # Original timeline was not mutated with ephemeral warnings
    assert len(short_timeline) == 2

    # Below 75% threshold -> no compaction needed
    plan_no = builder.check_compaction(prefix, short_timeline, current_epoch=0)
    assert isinstance(plan_no, CompactionPlan)
    assert plan_no.needed is False
    assert plan_no.next_epoch == 0
    assert plan_no.compacted_turns == short_timeline

    # 2. At >= 75% max_context_tokens (750 tok) -> epoch compaction triggers
    long_timeline: list[dict[str, Any]] = [
        {"role": "user", "content": "Initial user prompt"},
        {"role": "tool", "tool_call_id": "tc1", "offload_artifact_id": "art-001", "content": "X" * 1200},
        {"role": "assistant", "content": "Checked first output"},
        {"role": "steer", "content": "Keep going carefully"},
        {"role": "tool", "tool_call_id": "tc2", "content": "Y" * 1200},
        # Last 4 turns (keep_recent_turns=4) must stay completely intact:
        {"role": "assistant", "content": "Recent assistant turn"},
        {"role": "tool", "tool_call_id": "tc3", "offload_artifact_id": "art-003", "content": "RECENT_TOOL_DATA"},
        {"role": "user", "content": "Recent user follow-up"},
        {"role": "assistant", "content": "Final recent turn"},
    ]
    plan_yes = builder.check_compaction(prefix, long_timeline, current_epoch=2)
    assert plan_yes.needed is True
    assert plan_yes.next_epoch == 3
    assert plan_yes.estimated_tokens >= 750

    # Older tool turns condensed; user/assistant/steer and recent 4 turns preserved intact
    assert plan_yes.compacted_turns[0] == long_timeline[0]
    assert plan_yes.compacted_turns[1]["content"] == "[COMPACTED_TOOL_OUTPUT artifact_id=art-001]"
    assert plan_yes.compacted_turns[2] == long_timeline[2]
    assert plan_yes.compacted_turns[3] == long_timeline[3]
    assert plan_yes.compacted_turns[4]["content"] == "[COMPACTED_TOOL_OUTPUT artifact_id=inline]"
    assert plan_yes.compacted_turns[5:] == long_timeline[5:]

    # Boundary fail-closed checks
    with pytest.raises(ValueError):
        ContextBuilder(max_context_tokens=1000, compaction_ratio=float("nan"))
    with pytest.raises(ValueError):
        ContextBuilder(max_context_tokens=1000, compaction_ratio=1.2)
    with pytest.raises(ValueError):
        builder.check_compaction(prefix, short_timeline, current_epoch=-1)


def test_estimate_tokens_cyrillic_and_code() -> None:
    ascii_plain = "a" * 40
    code_heavy = "{}[]();:=+-*/!@#$%^&*()" * 2  # 46 punctuation chars
    cyrillic = "Привет мир тест " * 3  # non-ASCII Cyrillic
    assert estimate_tokens(ascii_plain) == 10
    assert estimate_tokens(code_heavy) > estimate_tokens("a" * len(code_heavy))
    assert estimate_tokens(cyrillic) > estimate_tokens("a" * len(cyrillic))


def test_compaction_condenses_long_user_and_assistant_turns_preserving_prefix_and_tool_calls() -> None:
    prefix = build_frozen_prefix(core_instructions="You are Verkt.", tools=CORE_TOOLS, profile=ModelProfile.FRONTIER)
    hash_before = prefix.prefix_hash
    builder = ContextBuilder(
        max_context_tokens=1000, compaction_ratio=0.75, keep_recent_turns=2, max_old_turn_chars=1200,
    )
    long_user = "U" * 500 + "M" * 600 + "E" * 500
    long_asst = "A" * 500 + "N" * 600 + "Z" * 500
    tcs = [{"id": "tc1", "name": "file", "arguments": '{"op":"read_range","path":"a.py"}'}]
    timeline: list[dict[str, Any]] = [
        {"role": "user", "content": long_user},
        {"role": "assistant", "content": long_asst, "tool_calls": tcs},
        {"role": "user", "content": "Recent user turn"},
        {"role": "assistant", "content": "Recent assistant turn"},
    ]
    plan = builder.check_compaction(prefix, timeline, current_epoch=0)
    assert plan.needed is True
    assert plan.next_epoch == 1
    assert prefix.prefix_hash == hash_before
    c_user = str(plan.compacted_turns[0]["content"])
    c_asst = str(plan.compacted_turns[1]["content"])
    assert "[COMPACTED_TURN role=user omitted_chars=800]" in c_user
    assert c_user.startswith("U" * 400) and c_user.endswith("E" * 400)
    assert "[COMPACTED_TURN role=assistant omitted_chars=800]" in c_asst
    assert plan.compacted_turns[1]["tool_calls"] == tcs
    assert plan.compacted_turns[2:] == timeline[2:]


def test_compaction_small_max_old_turn_chars_no_negative_omitted() -> None:
    prefix = build_frozen_prefix(core_instructions="You are Verkt.", tools=CORE_TOOLS, profile=ModelProfile.FRONTIER)
    builder = ContextBuilder(
        max_context_tokens=500, compaction_ratio=0.75, keep_recent_turns=1, max_old_turn_chars=500,
    )
    turn_600 = "A" * 200 + "M" * 200 + "Z" * 200
    assert len(turn_600) == 600
    timeline: list[dict[str, Any]] = [
        {"role": "user", "content": turn_600},
        {"role": "assistant", "content": "Recent assistant turn"},
    ]
    plan = builder.check_compaction(prefix, timeline, current_epoch=0)
    assert plan.needed is True
    compacted = str(plan.compacted_turns[0]["content"])
    assert "omitted_chars=-" not in compacted
    assert "[COMPACTED_TURN role=user omitted_chars=268]" in compacted
    assert len(compacted) < len(turn_600)
    assert compacted.startswith("A" * 166) and compacted.endswith("Z" * 166)


def test_doom_loop_alternating_cycle_and_hard_stop() -> None:
    breaker = DoomLoopBreaker(window_size=16, repeat_limit=3, readonly_repeat_limit=4, hard_stop_limit=6)
    # Period-2 alternating cycle: A -> B -> A -> B warns; A -> B -> A -> B -> A -> B hard-stops
    s1 = breaker.record("file", '{"path":"a.py"}', "ws-1", is_read_only=True)
    s2 = breaker.record("file", '{"path":"b.py"}', "ws-1", is_read_only=True)
    s3 = breaker.record("file", '{"path":"a.py"}', "ws-1", is_read_only=True)
    s4 = breaker.record("file", '{"path":"b.py"}', "ws-1", is_read_only=True)
    assert not s1.tripped and not s2.tripped and not s3.tripped
    assert s4.tripped is True and s4.hard_stop is False and s4.reason == "DOOM_LOOP_TRIPPED"
    s5 = breaker.record("file", '{"path":"a.py"}', "ws-1", is_read_only=True)
    s6 = breaker.record("file", '{"path":"b.py"}', "ws-1", is_read_only=True)
    assert s5.tripped is True and s5.hard_stop is False
    assert s6.tripped is True and s6.hard_stop is True and s6.reason == "DOOM_LOOP_HARD_STOP"

    # 6x identical repeat -> hard_stop=True
    breaker.reset()
    states = [breaker.record("shell", '{"cmd":"ls"}', "ws-2", is_read_only=True) for _ in range(6)]
    assert all(not st.hard_stop for st in states[:5])
    assert states[5].tripped is True and states[5].hard_stop is True and states[5].reason == "DOOM_LOOP_HARD_STOP"

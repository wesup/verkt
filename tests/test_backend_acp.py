"""Live adversarial & unit tests for AcpPersistentBackend, runner, and Telegram ACP integration."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from verkt.domain.models import CapabilityMatrix, LlmCallPurpose, VerktError
from verkt.domain.protocols import ModelBackend
from verkt.llm.repair import ToolArgsRepairError
from verkt.sandbox.bwrap import BubblewrapSandbox
from verkt_plugins import AcpPersistentBackend, run_agent_task
from verkt_plugins.backend_acp import VALID_EFFORTS, _extract_usage, validate_effort
from verkt_plugins.backend_cli import MAX_OUTPUT_BYTES, parse_cli_response
from verkt_plugins.channel_telegram import TelegramChannelBot, TelegramConfig
from verkt_plugins.runner import VALID_BACKENDS, _build_backend

_BWRAP_OK = (
    sys.platform.startswith("linux")
    and shutil.which("bwrap") is not None
    and BubblewrapSandbox().probe().satisfies_strict(allow_network=False, require_ro=True)
)
NEEDS_BWRAP = pytest.mark.skipif(not _BWRAP_OK, reason="Verified bwrap sandbox unavailable")

_MOCK_ACP_SCRIPT = r'''
import json, os, sys, time

log_path = os.environ.get("MOCK_ACP_LOG") or sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "normal"
pid = os.getpid()
home = os.environ.get("HOME", "")
sess_counter = 0
prompt_counter = 0


def record(entry):
    entry["pid"] = pid
    entry["home"] = home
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
    record({"method": method, "params": params})

    if method == "initialize":
        resp_id = True if mode == "bool_id" else req_id
        send({"jsonrpc": "2.0", "id": resp_id, "result": {"protocolVersion": 1, "serverInfo": {"name": "mock-acp"}}})
    elif method == "session/new":
        sess_counter += 1
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": f"sess-{pid}-{sess_counter}"}})
    elif method == "session/set_model":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}})
    elif method == "session/set_config_option":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}})
    elif method == "session/prompt":
        prompt_counter += 1
        sid = params.get("sessionId", "")
        if mode == "sleep":
            time.sleep(30)
        elif mode == "tool_call":
            send({
                "jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": sid, "update": {"sessionUpdate": "tool_call", "name": "bash"}},
            })
            time.sleep(5)
        elif mode == "callback":
            send({"jsonrpc": "2.0", "id": 999, "method": "session/request_permission", "params": {}})
            time.sleep(5)
        elif mode == "overflow":
            big = "x" * (2 * 1024 * 1024 + 1024)
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": big}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        elif mode == "rpc_error":
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "boom"}})
        elif mode == "wrong_session_id":
            reply = json.dumps({"content": "leaked", "tool_calls": []})
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "other-sess", "update": upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        elif mode == "die_after_first" and prompt_counter == 1:
            reply = json.dumps({"content": f"ok-{pid}-1", "tool_calls": []})
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            # Exit cleanly after serving turn 1 so turn 2 sees a dead process
            sys.exit(0)
        elif mode == "stderr_burst_crash":
            fake_sk = "sk-" + "proj-" + "abcdefghijklmnopqrstuvwxyz123456"
            sys.stderr.write(("E" * 205000) + f"\nLEAK={fake_sk}\nTAIL_MARKER_END\n")
            sys.stderr.flush()
            sys.exit(1)
        elif mode == "bad_json_once" and prompt_counter == 1:
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "NOT VALID JSON {{{{"}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        elif mode == "bad_json_twice" and prompt_counter <= 2:
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "NOT VALID JSON {{{{"}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        elif mode == "non_contract_once" and prompt_counter == 1:
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": '{"ok": true}'}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            res = {"stopReason": "end_turn", "usage": {"inputTokens": 100, "outputTokens": 10}}
            send({"jsonrpc": "2.0", "id": req_id, "result": res})
        elif mode == "non_contract_once" and prompt_counter == 2:
            reply = json.dumps({"content": f"repaired-{pid}-{prompt_counter}", "tool_calls": []})
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            res = {"stopReason": "end_turn", "usage": {"inputTokens": 140, "outputTokens": 20, "cachedInputTokens": 90}}
            send({"jsonrpc": "2.0", "id": req_id, "result": res})
        elif mode == "non_contract_always":
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": '{"ok": true}'}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        elif mode == "prompt_driven":
            ptext = params.get("prompt", [{}])[0].get("text", "")
            if "SLEEP_FOREVER" in ptext:
                time.sleep(30)
            elif "SLEEP_SHORT" in ptext:
                time.sleep(0.35)
            reply = json.dumps({"content": f"driven-{pid}-{prompt_counter}", "tool_calls": []})
            upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": upd}})
            res = {"stopReason": "end_turn"}
            if "USAGE_CAMEL" in ptext:
                res["usage"] = {"inputTokens": 420, "outputTokens": 77, "cachedInputTokens": 120}
            elif "USAGE_SNAKE" in ptext:
                res["usage"] = {"input_tokens": 510, "output_tokens": 88, "cache_read_tokens": 200}
            elif "USAGE_BOOL" in ptext:
                res["usage"] = {"inputTokens": True, "outputTokens": False, "cachedInputTokens": True}
            send({"jsonrpc": "2.0", "id": req_id, "result": res})
        else:
            # Emit a thought chunk (must be ignored) followed by valid JSON in two chunks
            t_upd = {"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": "thinking..."}}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": t_upd}})
            reply = json.dumps({"content": f"reply-{pid}-{prompt_counter}", "tool_calls": []})
            half = len(reply) // 2
            for part in (reply[:half], reply[half:]):
                p_upd = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": part}}
                send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": p_upd}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
'''


def _write_mock_acp(tmp_path: Path, name: str = "mock_acp.py") -> Path:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{_MOCK_ACP_SCRIPT}", encoding="utf-8")
    os.chmod(script, stat.S_IRWXU)
    return script


def _read_log(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


# ---------------------------------------------------------------------------
# 1. Contract & Boundary Fail-Closed Checks
# ---------------------------------------------------------------------------
def test_acp_contract_and_fail_closed_validation(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    assert "acp-agy" in VALID_BACKENDS
    assert frozenset({"low", "medium", "high"}) == VALID_EFFORTS
    assert parse_cli_response('{"content":"ok","tool_calls":[]}')["content"] == "ok"

    backend = AcpPersistentBackend(
        str(script), model="gemini-test", effort="medium", acp_args=(str(tmp_path / "l.jsonl"),),
    )
    assert isinstance(backend, ModelBackend)
    cap = backend.capabilities()
    assert isinstance(cap, CapabilityMatrix)
    assert cap.provider_id == "acp-agy"
    assert cap.model_id == "gemini-test"
    assert cap.supports_prompt_cache is True

    # Invalid effort
    for bad_eff in ("", "ultra", None, True, 1):
        with pytest.raises(ValueError):
            validate_effort(bad_eff)
        with pytest.raises(ValueError):
            AcpPersistentBackend(str(script), effort=bad_eff)  # type: ignore[arg-type]

    # Invalid timeout / max_sessions / max_context_tokens
    for bad_num in (True, False, 0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            AcpPersistentBackend(str(script), timeout_sec=bad_num)  # type: ignore[arg-type]
    for bad_int in (True, False, 0, -3):
        with pytest.raises(ValueError):
            AcpPersistentBackend(str(script), max_sessions=bad_int)  # type: ignore[arg-type]

    # Missing/invalid acp_bin and oauth_token_file
    for bad_bin in ("", "   ", "bad\x00bin", str(tmp_path / "missing-bin")):
        with pytest.raises(VerktError):
            AcpPersistentBackend(bad_bin)
    with pytest.raises(VerktError):
        AcpPersistentBackend(str(script), oauth_token_file=tmp_path / "no-token")

    # Symlink oauth_token_file rejected fail-closed
    real_tok = tmp_path / "real.tok"
    real_tok.write_text("secret-token", encoding="utf-8")
    link_tok = tmp_path / "link.tok"
    link_tok.symlink_to(real_tok)
    with pytest.raises(VerktError):
        AcpPersistentBackend(str(script), oauth_token_file=link_tok)

    # _build_backend requires cli_bin or VERKT_ACP_BIN for acp-agy
    old_env = os.environ.pop("VERKT_ACP_BIN", None)
    try:
        with pytest.raises(VerktError, match="VERKT_ACP_BIN"):
            _build_backend("acp-agy", model=None, cli_bin=None, timeout_sec=10.0, max_context_tokens=8000)
    finally:
        if old_env is not None:
            os.environ["VERKT_ACP_BIN"] = old_env


# ---------------------------------------------------------------------------
# 2. Warm Process Reuse + OAuth/HOME Isolation + Incremental Delta KV-Cache
# ---------------------------------------------------------------------------
async def test_acp_warm_reuse_delta_kv_cache_and_isolation(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "acp.jsonl"
    oauth_src = tmp_path / "oauth.json"
    oauth_src.write_text('{"access_token":"tok-123"}', encoding="utf-8")

    prefix = [{"role": "system", "content": "You are Verkt."}]
    tools = [{"type": "function", "function": {"name": "file", "parameters": {}}}]
    tl1 = [{"role": "user", "content": "turn 1"}]
    ephem1 = [{"role": "system", "content": "[STOP_GATE_HINT_ONCE]"}]

    async with AcpPersistentBackend(
        str(script),
        model="gemini-3-flash",
        effort="low",
        oauth_token_file=oauth_src,
        acp_args=(str(log_path), "normal"),
        timeout_sec=10.0,
    ) as backend:
        # Turn 1: cold start -> initialize + session/new + set_model + set_config_option + prompt
        msg1, usage1 = await backend.complete(
            frozen_prefix=prefix, timeline=tl1, ephemeral_tail=ephem1, tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg1["content"].startswith("reply-")
        assert usage1.cached_input_tokens == 0
        assert usage1.input_tokens > 0

        # Verify isolated temp HOME, 0o700 dir, 0o600 oauth token, strict settings.json
        events1 = _read_log(log_path)
        home_dir = Path(events1[0]["home"])
        pid1 = events1[0]["pid"]
        assert home_dir.is_dir()
        assert stat.S_IMODE(home_dir.stat().st_mode) == 0o700
        tok_dst = home_dir / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
        assert tok_dst.read_text(encoding="utf-8") == '{"access_token":"tok-123"}'
        assert stat.S_IMODE(tok_dst.stat().st_mode) == 0o600
        settings = json.loads((home_dir / ".gemini" / "settings.json").read_text(encoding="utf-8"))
        assert settings["tools"]["exclude"] == ["*"]
        assert settings["mcpServers"] == {}
        assert settings["hooks"]["PreToolUse"]

        # Verify session/new passed mcpServers: [] and set_model was called
        new_evt = next(e for e in events1 if e["method"] == "session/new")
        assert new_evt["params"]["mcpServers"] == []
        model_evt = next(e for e in events1 if e["method"] == "session/set_model")
        assert model_evt["params"]["modelId"] == "gemini-3-flash"

        # Turn 2: extend timeline + delta ephemeral_tail -> reuses SAME process & sessionId, sends ONLY delta!
        ephem2 = [{"role": "system", "content": "[DELTA_EPHEMERAL_ONCE]"}]
        tl2 = [*tl1, {"role": "assistant", "content": "r1"}, {"role": "user", "content": "turn 2"}]
        msg2, usage2 = await backend.complete(
            frozen_prefix=prefix, timeline=tl2, ephemeral_tail=ephem2, tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg2["content"].startswith("reply-")
        assert usage2.cached_input_tokens > 0
        assert usage2.input_tokens > usage2.cached_input_tokens

        events2 = _read_log(log_path)
        inits = [e for e in events2 if e["method"] == "initialize"]
        news = [e for e in events2 if e["method"] == "session/new"]
        prompts = [e for e in events2 if e["method"] == "session/prompt"]
        assert len(inits) == 1
        assert len(news) == 1
        assert len(prompts) == 2
        assert prompts[0]["pid"] == prompts[1]["pid"] == pid1
        assert prompts[0]["params"]["sessionId"] == prompts[1]["params"]["sessionId"]

        # Verify ephemeral_tail was sent in turn 1 and NOT re-sent in turn 2, turn 1 msg is NOT re-sent,
        # and Turn 2's ephemeral_tail appears once in Turn 2's delta_messages
        p1_payload = json.loads(prompts[0]["params"]["prompt"][0]["text"])
        p2_payload = json.loads(prompts[1]["params"]["prompt"][0]["text"])
        assert any(m.get("content") == "[STOP_GATE_HINT_ONCE]" for m in p1_payload["messages"])
        assert "delta_messages" in p2_payload
        assert "messages" not in p2_payload
        assert all(m.get("content") != "turn 1" for m in p2_payload["delta_messages"])
        assert all(m.get("content") != "[STOP_GATE_HINT_ONCE]" for m in p2_payload["delta_messages"])
        assert [m["content"] for m in p2_payload["delta_messages"]] == ["r1", "turn 2", "[DELTA_EPHEMERAL_ONCE]"]

        # Turn 3: another delta turn -> Turn 2's ephemeral_tail must be absent on Turn 3
        tl3 = [*tl2, {"role": "assistant", "content": "r2"}, {"role": "user", "content": "turn 3"}]
        _, usage3 = await backend.complete(
            frozen_prefix=prefix, timeline=tl3, ephemeral_tail=(), tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert usage3.cached_input_tokens > usage2.cached_input_tokens
        events3 = _read_log(log_path)
        prompts3 = [e for e in events3 if e["method"] == "session/prompt"]
        assert len(prompts3) == 3
        p3_payload = json.loads(prompts3[2]["params"]["prompt"][0]["text"])
        assert "delta_messages" in p3_payload
        assert all(m.get("content") != "[DELTA_EPHEMERAL_ONCE]" for m in p3_payload["delta_messages"])
        assert [m["content"] for m in p3_payload["delta_messages"]] == ["r2", "turn 3"]

        # Turn 4: diverged timeline (compaction) -> fresh session on SAME warm process (still 1 initialize!)
        tl_compacted = [{"role": "user", "content": "compacted summary"}]
        _, usage4 = await backend.complete(
            frozen_prefix=prefix, timeline=tl_compacted, tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert usage4.cached_input_tokens == 0
        events4 = _read_log(log_path)
        assert len([e for e in events4 if e["method"] == "initialize"]) == 1
        assert len([e for e in events4 if e["method"] == "session/new"]) == 2
        assert all(e["pid"] == pid1 for e in events4)

    # After __aexit__/close(): temp HOME removed and subprocess reaped
    assert not home_dir.exists()
    await asyncio.sleep(0.05)
    assert not _pid_alive(pid1)


# ---------------------------------------------------------------------------
# 3. Multi-Session LRU Separation & Effort Routing by LlmCallPurpose
# ---------------------------------------------------------------------------
async def test_acp_multi_session_lru_and_effort_routing(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "effort.jsonl"
    prefix = [{"role": "system", "content": "sys"}]
    tools: list[dict[str, Any]] = []

    async with AcpPersistentBackend(
        str(script), effort="low", acp_args=(str(log_path), "normal"), max_sessions=2, timeout_sec=10.0,
    ) as backend:
        # Check default routing map
        assert backend.resolve_effort(LlmCallPurpose.MAIN_LOOP) == "low"
        assert backend.resolve_effort(LlmCallPurpose.SUBAGENT_RO) == "medium"
        assert backend.resolve_effort(LlmCallPurpose.SUBAGENT_WORKTREE) == "low"
        assert backend.resolve_effort(LlmCallPurpose.COMPACTION) == "low"

        # Turn 1: MAIN_LOOP
        tl_main = [{"role": "user", "content": "main-1"}]
        await backend.complete(frozen_prefix=prefix, timeline=tl_main, tools=tools, purpose=LlmCallPurpose.MAIN_LOOP)
        # Turn 2: SUBAGENT_RO (different session, effort=medium)
        tl_sub = [{"role": "user", "content": "sub-1"}]
        await backend.complete(frozen_prefix=prefix, timeline=tl_sub, tools=tools, purpose=LlmCallPurpose.SUBAGENT_RO)
        # Turn 3: MAIN_LOOP again -> must reuse MAIN_LOOP sessionId (no thrashing!)
        tl_main2 = [*tl_main, {"role": "user", "content": "main-2"}]
        _, u_main2 = await backend.complete(
            frozen_prefix=prefix, timeline=tl_main2, tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert u_main2.cached_input_tokens > 0

        # Turn 4: COMPACTION -> evicts LRU (SUBAGENT_RO) since max_sessions=2
        await backend.complete(
            frozen_prefix=prefix, timeline=[{"role": "user", "content": "compact"}],
            tools=tools, purpose=LlmCallPurpose.COMPACTION,
        )
        # Turn 5: SUBAGENT_RO again -> was evicted, so creates a fresh session (cached=0)
        _, u_sub2 = await backend.complete(
            frozen_prefix=prefix, timeline=[*tl_sub, {"role": "user", "content": "sub-2"}],
            tools=tools, purpose=LlmCallPurpose.SUBAGENT_RO,
        )
        assert u_sub2.cached_input_tokens == 0

        events = _read_log(log_path)
        assert len([e for e in events if e["method"] == "initialize"]) == 1
        cfg_calls = [e["params"] for e in events if e["method"] == "session/set_config_option"]
        assert [(c["configId"], c["value"]) for c in cfg_calls] == [
            ("thought_level", "low"),     # MAIN_LOOP
            ("thought_level", "medium"),  # SUBAGENT_RO
            ("thought_level", "low"),     # COMPACTION
            ("thought_level", "medium"),  # SUBAGENT_RO (after LRU eviction)
        ]
        prompts = [e["params"]["sessionId"] for e in events if e["method"] == "session/prompt"]
        assert prompts[0] == prompts[2]  # MAIN_LOOP reused
        assert prompts[0] != prompts[1]  # SUBAGENT_RO isolated from MAIN_LOOP

    # High base effort -> SUBAGENT_RO escalates to high, COMPACTION stays low
    b_high = AcpPersistentBackend(str(script), effort="high", acp_args=(str(log_path), "normal"))
    assert b_high.resolve_effort(LlmCallPurpose.MAIN_LOOP) == "high"
    assert b_high.resolve_effort(LlmCallPurpose.SUBAGENT_RO) == "high"
    assert b_high.resolve_effort(LlmCallPurpose.SUBAGENT_WORKTREE) == "high"
    assert b_high.resolve_effort(LlmCallPurpose.COMPACTION) == "low"


# ---------------------------------------------------------------------------
# 4. Fail-Closed Desync, Cancellation, Timeout & Dead-Process Recovery
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_mode", ["tool_call", "callback", "overflow", "rpc_error", "bool_id", "wrong_session_id"])
async def test_acp_protocol_desync_kills_process_and_cleans_home(tmp_path: Path, bad_mode: str) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / f"{bad_mode}.jsonl"
    backend = AcpPersistentBackend(str(script), acp_args=(str(log_path), bad_mode), timeout_sec=5.0)
    try:
        with pytest.raises(VerktError):
            await backend.complete(
                frozen_prefix=[{"role": "system", "content": "sys"}],
                timeline=[{"role": "user", "content": "hi"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
            )
        events = _read_log(log_path)
        assert events
        pid = events[0]["pid"]
        home = Path(events[0]["home"])
        assert not home.exists()
        await asyncio.sleep(0.05)
        assert not _pid_alive(pid)
    finally:
        await backend.close()


async def test_acp_cancellation_and_timeout_cleanup_and_recovery(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    # 1. Cancellation never swallowed, kills process, cleans temp HOME
    log_cancel = tmp_path / "cancel.jsonl"
    backend = AcpPersistentBackend(str(script), acp_args=(str(log_cancel), "sleep"), timeout_sec=10.0)
    task = asyncio.create_task(
        backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "hi"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        ),
    )
    # Wait until session/prompt has been received by child
    for _ in range(50):
        if any(e["method"] == "session/prompt" for e in _read_log(log_cancel)):
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    ev_c = _read_log(log_cancel)
    assert ev_c
    pid_c = ev_c[0]["pid"]
    assert not Path(ev_c[0]["home"]).exists()
    await asyncio.sleep(0.05)
    assert not _pid_alive(pid_c)

    # 2. Timeout kills process, cleans temp HOME, and switching mode recovers on next call
    log_to = tmp_path / "timeout.jsonl"
    b_to = AcpPersistentBackend(str(script), acp_args=(str(log_to), "sleep"), timeout_sec=0.35)
    with pytest.raises(VerktError, match="timed out"):
        await b_to.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "hi"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
    ev_to = _read_log(log_to)
    assert ev_to
    assert not Path(ev_to[0]["home"]).exists()
    await asyncio.sleep(0.05)
    assert not _pid_alive(ev_to[0]["pid"])
    await b_to.close()

    # 3. Dead warm process transparently restarts once on turn 2
    log_dead = tmp_path / "dead.jsonl"
    async with AcpPersistentBackend(
        str(script), acp_args=(str(log_dead), "die_after_first"), timeout_sec=5.0,
    ) as b_dead:
        m1, _ = await b_dead.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "t1"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert m1["content"].startswith("ok-")
        await asyncio.sleep(0.05)  # let child exit
        m2, u2 = await b_dead.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "t1"}, {"role": "user", "content": "t2"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert m2["content"].startswith("ok-")
        assert u2.cached_input_tokens == 0
        ev_dead = _read_log(log_dead)
        pids = {e["pid"] for e in ev_dead}
        assert len(pids) == 2


# ---------------------------------------------------------------------------
# 5. Runner & Telegram Lifecycle Ownership (Self-Created vs Caller-Owned)
# ---------------------------------------------------------------------------
def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "hello.txt").write_text("hi\n", encoding="utf-8")
    git = shutil.which("git") or "/usr/bin/git"
    for args in (
        [git, "init", "-q"],
        [git, "config", "user.email", "test@verkt.local"],
        [git, "config", "user.name", "Verkt Test"],
        [git, "add", "."],
        [git, "commit", "-q", "-m", "initial"],
    ):
        subprocess.run(args, cwd=str(repo), check=True, timeout=15)


@NEEDS_BWRAP
async def test_runner_closes_owned_backend_and_keeps_caller_owned_alive(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    _init_git_repo(ws)

    # Create a wrapper executable that forwards fixed args to mock_acp.py
    script = _write_mock_acp(tmp_path)
    log_owned = tmp_path / "runner_owned.jsonl"
    wrapper = tmp_path / "acp_wrapper.py"
    wrapper.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, {str(script)!r}, {str(log_owned)!r}, 'normal'])\n",
        encoding="utf-8",
    )
    os.chmod(wrapper, stat.S_IRWXU)

    # Case A: run_agent_task creates AcpPersistentBackend itself -> MUST close it on exit
    res1 = await run_agent_task(
        workspace=ws, state_dir=st, prompt="say hello",
        backend="acp-agy", cli_bin=str(wrapper), effort="low", stop_gate=False, timeout_sec=15.0,
    )
    assert res1["status"] == "COMPLETED"
    ev1 = _read_log(log_owned)
    assert ev1
    assert not Path(ev1[0]["home"]).exists()
    await asyncio.sleep(0.05)
    assert not _pid_alive(ev1[0]["pid"])

    # Case B: caller-owned AcpPersistentBackend -> MUST remain alive & warm across multiple run_agent_task calls
    log_shared = tmp_path / "runner_shared.jsonl"
    async with AcpPersistentBackend(str(script), acp_args=(str(log_shared), "normal"), timeout_sec=15.0) as shared:
        res2 = await run_agent_task(
            workspace=ws, state_dir=st, prompt="first", backend="acp-agy",
            model_backend=shared, stop_gate=False, timeout_sec=15.0,
        )
        res3 = await run_agent_task(
            workspace=ws, state_dir=st, prompt="second", backend="acp-agy",
            model_backend=shared, stop_gate=False, timeout_sec=15.0,
        )
        assert res2["status"] == "COMPLETED" and res3["status"] == "COMPLETED"
        ev_s = _read_log(log_shared)
        assert len([e for e in ev_s if e["method"] == "initialize"]) == 1
        pid_s = ev_s[0]["pid"]
        assert _pid_alive(pid_s)
        home_s = Path(ev_s[0]["home"])
        assert home_s.exists()
    assert not home_s.exists()
    await asyncio.sleep(0.05)
    assert not _pid_alive(pid_s)


async def test_telegram_config_and_shared_acp_backend_lifecycle(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    ws.mkdir()
    script = _write_mock_acp(tmp_path)
    log_tg = tmp_path / "tg_shared.jsonl"
    wrapper = tmp_path / "tg_acp_wrapper.py"
    wrapper.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"os.execv({sys.executable!r}, [{sys.executable!r}, {str(script)!r}, {str(log_tg)!r}, 'normal'])\n",
        encoding="utf-8",
    )
    os.chmod(wrapper, stat.S_IRWXU)
    cfg = TelegramConfig(
        bot_token="123:abc", allowed_user_ids=frozenset({42}), workspace=ws, state_dir=st,
        backend="acp-agy", cli_bin=str(wrapper), effort="medium",
    )
    bot = TelegramChannelBot(cfg)
    pid: int | None = None
    home_dir: Path | None = None
    try:
        b1 = bot._get_shared_backend()
        b2 = bot._get_shared_backend()
        assert isinstance(b1, AcpPersistentBackend)
        assert b1 is b2
        assert b1.resolve_effort(LlmCallPurpose.MAIN_LOOP) == "medium"
        assert MAX_OUTPUT_BYTES == 2 * 1024 * 1024

        msg, _ = await b1.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "hello from tg"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg["content"].startswith("reply-")
        events = _read_log(log_tg)
        assert events
        pid = events[0]["pid"]
        home_dir = Path(events[0]["home"])
        assert _pid_alive(pid)
        assert home_dir.is_dir()
    finally:
        await bot.close()
    assert bot._shared_backends == {}
    assert pid is not None and home_dir is not None
    assert not home_dir.exists()
    await asyncio.sleep(0.05)
    assert not _pid_alive(pid)


# ---------------------------------------------------------------------------
# 6. ADV-6: Stderr Ring Buffer, Parse Failure Survival, Worker Pool & Usage
# ---------------------------------------------------------------------------
async def test_adv6_stderr_burst_no_hang_and_redacted_tail(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "stderr_burst.jsonl"
    fake_sk = "sk-" + "proj-" + "abcdefghijklmnopqrstuvwxyz123456"
    async with AcpPersistentBackend(
        str(script), acp_args=(str(log_path), "stderr_burst_crash"), timeout_sec=5.0,
    ) as backend:
        with pytest.raises(VerktError) as exc_info:
            await backend.complete(
                frozen_prefix=[{"role": "system", "content": "sys"}],
                timeline=[{"role": "user", "content": "hi"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
            )
        err_msg = str(exc_info.value)
        assert "TAIL_MARKER_END" in err_msg
        assert fake_sk not in err_msg
        assert "[REDACTED]" in err_msg
        assert len(err_msg) < 1200


async def test_adv6_parse_failure_keeps_warm_worker_pid_alive(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "parse_survive.jsonl"
    prefix = [{"role": "system", "content": "sys"}]
    async with AcpPersistentBackend(
        str(script), acp_args=(str(log_path), "bad_json_twice"), timeout_sec=5.0, max_workers=1,
    ) as backend:
        with pytest.raises((ToolArgsRepairError, VerktError)):
            await backend.complete(
                frozen_prefix=prefix,
                timeline=[{"role": "user", "content": "turn 1 bad json"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
            )
        ev1 = _read_log(log_path)
        pid1 = ev1[0]["pid"]
        assert _pid_alive(pid1)

        msg2, u2 = await backend.complete(
            frozen_prefix=prefix,
            timeline=[{"role": "user", "content": "turn 2 ok"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg2["content"].startswith(f"reply-{pid1}-3")
        assert u2.cached_input_tokens == 0
        ev2 = _read_log(log_path)
        assert len([e for e in ev2 if e["method"] == "initialize"]) == 1
        assert {e["pid"] for e in ev2} == {pid1}


async def test_acp_format_repair_nudge_succeeds_on_second_reply(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "repair_ok.jsonl"
    prefix = [{"role": "system", "content": "sys"}]
    tl1 = [{"role": "user", "content": "turn 1"}]
    async with AcpPersistentBackend(
        str(script), acp_args=(str(log_path), "non_contract_once"), timeout_sec=5.0, max_workers=1,
    ) as backend:
        msg1, u1 = await backend.complete(
            frozen_prefix=prefix,
            timeline=tl1,
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg1["content"].startswith("repaired-")
        assert msg1["tool_calls"] == []
        assert u1.input_tokens == 240
        assert u1.output_tokens == 30
        assert u1.cached_input_tokens == 90

        ev = _read_log(log_path)
        inits = [e for e in ev if e["method"] == "initialize"]
        news = [e for e in ev if e["method"] == "session/new"]
        prompts = [e for e in ev if e["method"] == "session/prompt"]
        assert len(inits) == 1
        assert len(news) == 1
        assert len(prompts) == 2
        assert prompts[0]["params"]["sessionId"] == prompts[1]["params"]["sessionId"]
        nudge_text = prompts[1]["params"]["prompt"][0]["text"]
        assert "Protocol error: your previous reply was not a valid JSON object" in nudge_text

        # Follow-up turn reuses the same warm session
        tl2 = [*tl1, {"role": "assistant", "content": msg1["content"]}, {"role": "user", "content": "turn 2"}]
        msg2, u2 = await backend.complete(
            frozen_prefix=prefix,
            timeline=tl2,
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg2["content"].startswith("reply-")
        assert u2.cached_input_tokens > 0
        ev2 = _read_log(log_path)
        assert len([e for e in ev2 if e["method"] == "session/new"]) == 1


async def test_acp_format_repair_nudge_fails_closed_preserving_warm_worker(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "repair_fail.jsonl"
    prefix = [{"role": "system", "content": "sys"}]
    async with AcpPersistentBackend(
        str(script), acp_args=(str(log_path), "non_contract_always"), timeout_sec=5.0, max_workers=1,
    ) as backend:
        with pytest.raises(VerktError, match="content"):
            await backend.complete(
                frozen_prefix=prefix,
                timeline=[{"role": "user", "content": "turn 1"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
            )
        ev = _read_log(log_path)
        pid1 = ev[0]["pid"]
        assert _pid_alive(pid1)
        prompts = [e for e in ev if e["method"] == "session/prompt"]
        assert len(prompts) == 2
        assert prompts[0]["params"]["sessionId"] == prompts[1]["params"]["sessionId"]
        assert len(backend._workers) == 1
        assert len(backend._workers[0].sessions) == 0


async def test_adv6_concurrent_worker_pool_isolation_and_real_usage(tmp_path: Path) -> None:
    script = _write_mock_acp(tmp_path)
    log_path = tmp_path / "pool.jsonl"

    # Reject invalid max_workers
    for bad_w in (True, False, 0, -2):
        with pytest.raises(ValueError):
            AcpPersistentBackend(str(script), max_workers=bad_w)  # type: ignore[arg-type]

    async with AcpPersistentBackend(
        str(script), acp_args=(str(log_path), "prompt_driven"), timeout_sec=5.0, max_workers=2,
    ) as backend:
        # 1. Two concurrent calls overlap in wall time (< 1.5x single 0.35s latency)
        t0 = time.monotonic()
        (m_a, _), (m_b, _) = await asyncio.gather(
            backend.complete(
                frozen_prefix=[{"role": "system", "content": "topic-A"}],
                timeline=[{"role": "user", "content": "SLEEP_SHORT"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
            ),
            backend.complete(
                frozen_prefix=[{"role": "system", "content": "topic-B"}],
                timeline=[{"role": "user", "content": "SLEEP_SHORT"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
            ),
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.65, f"Expected parallel execution (<0.65s), took {elapsed:.3f}s"
        pid_a = int(m_a["content"].split("-")[1])
        pid_b = int(m_b["content"].split("-")[1])
        assert pid_a != pid_b
        assert _pid_alive(pid_a) and _pid_alive(pid_b)

        # 2. Cancelling Topic A tears down ONLY Topic A's worker; Topic B stays warm with KV-cache!
        cancel_a = asyncio.Event()
        task_a = asyncio.create_task(
            backend.complete(
                frozen_prefix=[{"role": "system", "content": "topic-A"}],
                timeline=[{"role": "user", "content": "SLEEP_SHORT"}, {"role": "user", "content": "SLEEP_FOREVER"}],
                tools=[],
                purpose=LlmCallPurpose.MAIN_LOOP,
                cancel_event=cancel_a,
            ),
        )
        await asyncio.sleep(0.1)
        cancel_a.set()
        with pytest.raises(asyncio.CancelledError):
            await task_a
        await asyncio.sleep(0.05)
        assert not _pid_alive(pid_a)
        assert _pid_alive(pid_b)

        # Topic B next turn hits warm worker pid_b with cached_input_tokens > 0
        m_b2, u_b2 = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "topic-B"}],
            timeline=[{"role": "user", "content": "SLEEP_SHORT"}, {"role": "user", "content": "turn2"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert int(m_b2["content"].split("-")[1]) == pid_b
        assert u_b2.cached_input_tokens > 0

        # 3. Real token usage extraction (camelCase, snake_case, and bool rejection fallback)
        _, u_camel = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "usage-test"}],
            timeline=[{"role": "user", "content": "USAGE_CAMEL"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert u_camel.input_tokens == 420
        assert u_camel.output_tokens == 77
        assert u_camel.cached_input_tokens == 120

        _, u_snake = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "usage-test"}],
            timeline=[{"role": "user", "content": "USAGE_CAMEL"}, {"role": "user", "content": "USAGE_SNAKE"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert u_snake.input_tokens == 510
        assert u_snake.output_tokens == 88
        assert u_snake.cached_input_tokens == 200

        _, u_bool = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "usage-bool"}],
            timeline=[{"role": "user", "content": "USAGE_BOOL"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert u_bool.input_tokens > 1
        assert u_bool.output_tokens > 1
        assert u_bool.cached_input_tokens == 0


def test_extract_usage_preserves_explicit_zero_cached_tokens() -> None:
    in_tok, cached_tok, write_tok, out_tok = _extract_usage(
        {"usage": {"inputTokens": 500, "cachedInputTokens": 0, "outputTokens": 50}},
        est_in=999,
        est_cached=300,
        est_out=99,
    )
    assert in_tok == 500
    assert cached_tok == 0
    assert write_tok == 0
    assert out_tok == 50

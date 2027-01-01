"""Wave D Stage 2 W6 E2E tests: runner_adapters, runner, sandbox_platforms, MCP aclose, and Telegram wiring."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from verkt.domain.models import CapabilityMatrix, LlmCallPurpose, LlmUsage
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteArtifactStore
from verkt_plugins import channel_telegram as ct
from verkt_plugins import runner as runner_mod
from verkt_plugins import tg_config as tgc
from verkt_plugins import tg_turn_exec as tte
from verkt_plugins.bg_jobs import BgJobRecord
from verkt_plugins.external_tools import ExternalToolSpec
from verkt_plugins.owner_keystore import McpSecretStore
from verkt_plugins.profile_topics import WorkspaceLockManager
from verkt_plugins.runner import _parse_args as runner_parse_args  # pyright: ignore[reportPrivateUsage]
from verkt_plugins.runner_adapters import build_plugin_stack, effective_system_prompt
from verkt_plugins.tg_approvals import ApprovalTaskManager
from verkt_plugins.tg_media import ExtractedTgInput


def _write_pid_mcp_server(path: Path) -> Path:
    script = (
        "import json, os, sys\n"
        "for raw in sys.stdin:\n"
        "    raw = raw.strip()\n"
        "    if not raw:\n"
        "        continue\n"
        "    msg = json.loads(raw)\n"
        "    mid = msg.get('id')\n"
        "    method = msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "        resp = {'jsonrpc': '2.0', 'id': mid, 'result': res}\n"
        "    elif method == 'tools/call':\n"
        "        res = {'content': [{'type': 'text', 'text': str(os.getpid())}]}\n"
        "        resp = {'jsonrpc': '2.0', 'id': mid, 'result': res}\n"
        "    elif mid is not None:\n"
        "        resp = {'jsonrpc': '2.0', 'id': mid, 'result': {}}\n"
        "    else:\n"
        "        continue\n"
        "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    path.write_text(script, encoding="utf-8")
    return path


class _StubModelBackend:
    """Minimal ModelBackend stub that inspects system prompt and runs tool_search(query='win')."""

    def __init__(self, *, fail_on_call: bool = False) -> None:
        self.fail_on_call = fail_on_call
        self.seen_system_texts: list[str] = []
        self.calls = 0

    def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            provider_id="stub", model_id="stub-model", max_context_tokens=32_000,
            supports_tools=True, supports_prompt_cache=True, supports_strict_json=True,
            input_usd_per_1m=0.0, cached_input_usd_per_1m=0.0, output_usd_per_1m=0.0,
        )

    async def complete(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (),
        tools: Sequence[dict[str, Any]] = (),
        purpose: LlmCallPurpose = LlmCallPurpose.MAIN_LOOP,
    ) -> tuple[dict[str, Any], LlmUsage]:
        del ephemeral_tail, tools, purpose
        self.calls += 1
        if frozen_prefix:
            self.seen_system_texts.append(str(frozen_prefix[0].get("content", "")))
        if self.fail_on_call:
            raise RuntimeError("simulated backend failure")
        usage = LlmUsage(10, 0, 0, 10, 0.0, 5)
        if self.calls == 1:
            tc = {"id": "tc-win-1", "name": "tool_search", "arguments": json.dumps({"query": "win"})}
            return {"content": "", "tool_calls": [tc]}, usage
        tool_msg = str(timeline[-1].get("content", "")) if timeline else ""
        summary = f"FOUND:{'win.processes' in tool_msg}:{'win.powershell' in tool_msg}"
        return {"content": summary, "tool_calls": []}, usage


@pytest.mark.asyncio
async def test_build_plugin_stack_win_ops_and_prompt() -> None:
    cat_off, inv_off, closers_off = build_plugin_stack(enable_win_ops=False)
    assert cat_off == []
    assert inv_off is None
    assert closers_off == []

    cat, inv, closers = build_plugin_stack(enable_win_ops=True, skydesk_url="http://127.0.0.1:18765")
    assert inv is not None
    assert len(closers) == 1
    for cb in closers:
        await cb()
    by_name = {entry["tool_name"]: entry for entry in cat}
    assert by_name["win.processes"]["risk_tier"] == "RO"
    assert by_name["win.clipboard_read"]["risk_tier"] == "RO"
    assert by_name["win.powershell"]["risk_tier"] == "TIER3_EXTERNAL"
    assert by_name["win.launch_app"]["risk_tier"] == "TIER3_EXTERNAL"
    assert by_name["win.skydesk_screenshot"]["risk_tier"] == "RO"
    assert by_name["win.skydesk_click"]["risk_tier"] == "TIER3_EXTERNAL"

    prompt = effective_system_prompt(None, cat)
    assert prompt is not None
    assert "win.processes" in prompt
    assert "win.powershell" in prompt
    assert len(prompt) < 4000

    cat_ro, _, closers_ro = build_plugin_stack(enable_win_ops=True, readonly=True)
    for cb in closers_ro:
        await cb()
    ro_names = {entry["tool_name"] for entry in cat_ro}
    assert "win.processes" in ro_names
    assert "win.powershell" not in ro_names

    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="enable_win_ops"):
            build_plugin_stack(enable_win_ops=cast(Any, bad))


@pytest.mark.asyncio
async def test_skydesk_env_contract_matches_install_wsl_and_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    install_txt = (repo_root / "scripts" / "install_wsl.sh").read_text(encoding="utf-8")
    doc_txt = (repo_root / "docs" / "WSL2_SETUP.md").read_text(encoding="utf-8")
    for var_name in ("SKYDESK_URL", "SKYDESK_TOKEN"):
        assert var_name in install_txt, f"{var_name} missing from scripts/install_wsl.sh"
        assert var_name in doc_txt, f"{var_name} missing from docs/WSL2_SETUP.md"

    monkeypatch.delenv("VERKT_SKYDESK_URL", raising=False)
    monkeypatch.delenv("VERKT_SKYDESK_TOKEN", raising=False)
    monkeypatch.setenv("SKYDESK_URL", "http://127.0.0.1:18787")
    monkeypatch.setenv("SKYDESK_TOKEN", "tok-canonical-123456")

    cat, inv, closers = build_plugin_stack(enable_win_ops=True)
    try:
        assert inv is not None
        assert len(closers) == 1
        names = {e["tool_name"] for e in cat}
        assert "win.skydesk_screenshot" in names
        assert "win.skydesk_click" in names
    finally:
        for cb in closers:
            await cb()

    # Keystore fallback when SKYDESK_TOKEN is unset
    monkeypatch.delenv("SKYDESK_TOKEN", raising=False)
    ks = McpSecretStore({"skydesk": {"SKYDESK_TOKEN": "tok-from-keystore-999"}})
    cat_ks, inv_ks, closers_ks = build_plugin_stack(enable_win_ops=True, keystore=ks)
    try:
        assert inv_ks is not None
        assert any(e["tool_name"] == "win.skydesk_screenshot" for e in cat_ks)
    finally:
        for cb in closers_ks:
            await cb()


@pytest.mark.asyncio
async def test_build_plugin_stack_mcp_pool_persistent_and_aclose(tmp_path: Path) -> None:
    srv_script = _write_pid_mcp_server(tmp_path / "echo_pid_mcp.py")
    spec = ExternalToolSpec(
        name="pid_echo",
        description="Return persistent MCP server PID",
        kind="mcp_stdio",
        command=(sys.executable, str(srv_script)),
        server_id="pid_srv",
        mcp_tool_name="pid_echo",
        risk_tier="RO",
        timeout_sec=10.0,
    )
    ks = McpSecretStore({"pid_srv": {"API_KEY": "secret-val-123456"}})
    cat, inv, closers = build_plugin_stack(external_tools=(spec,), keystore=ks, enable_win_ops=True)
    assert inv is not None
    assert len(closers) == 2
    assert any(e["tool_name"] == "ext.pid_echo" for e in cat)
    assert any(e["tool_name"] == "win.processes" for e in cat)

    rc1, out1 = await inv("ext", "ext.pid_echo", {})
    rc2, out2 = await inv("ext", "ext.pid_echo", {})
    assert rc1 == 0 and rc2 == 0
    pid = int(out1.strip())
    assert pid == int(out2.strip())

    for cb in closers:
        await cb()
    await asyncio.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_runner_cli_parses_enable_win_ops() -> None:
    ns_default = runner_parse_args(["--workspace", "/tmp", "hello"])
    assert ns_default.enable_win_ops is False
    ns_enabled = runner_parse_args(["--workspace", "/tmp", "--enable-win-ops", "hello"])
    assert ns_enabled.enable_win_ops is True


@pytest.mark.asyncio
async def test_runner_e2e_select_platform_sandbox_win_ops_and_aclose_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    ws.mkdir()
    st.mkdir()

    selected_calls: list[bool] = []
    real_select = runner_mod.select_platform_sandbox

    def _spy_select(*, require_verified: bool = True, **kwargs: Any) -> Any:
        selected_calls.append(require_verified)
        return real_select(require_verified=require_verified, **kwargs)

    monkeypatch.setattr(runner_mod, "select_platform_sandbox", _spy_select)

    stub = _StubModelBackend()
    res = await runner_mod.run_agent_task(
        workspace=ws, state_dir=st, prompt="check win tools", model_backend=stub,
        stop_gate=False, enable_win_ops=True,
    )
    assert selected_calls == [True]
    assert res["status"] == "COMPLETED"
    assert res["final_text"] == "FOUND:True:True"
    assert stub.seen_system_texts and "win.processes" in stub.seen_system_texts[0]

    # Verify MCP pool close_callbacks run in finally even when backend fails
    srv_script = _write_pid_mcp_server(tmp_path / "err_pid_mcp.py")
    spec = ExternalToolSpec(
        name="pid_fail", description="PID echo", kind="mcp_stdio",
        command=(sys.executable, str(srv_script)), server_id="pid_fail_srv",
        mcp_tool_name="pid_fail", risk_tier="RO", timeout_sec=10.0,
    )
    closed_flag: list[bool] = []
    real_build_stack = runner_mod.build_plugin_stack

    def _spy_build_stack(**kwargs: Any) -> Any:
        cat, inv, closers = real_build_stack(**kwargs)

        async def _wrapped_close() -> None:
            for cb in closers:
                await cb()
            closed_flag.append(True)

        return cat, inv, [_wrapped_close]

    monkeypatch.setattr(runner_mod, "build_plugin_stack", _spy_build_stack)
    failing_stub = _StubModelBackend(fail_on_call=True)
    res_fail = await runner_mod.run_agent_task(
        workspace=ws, state_dir=st, prompt="trigger error", model_backend=failing_stub,
        stop_gate=False, external_tools=(spec,),
    )
    assert res_fail["status"] == "FAILED"
    assert closed_flag == [True]


def test_tg_config_enable_win_ops_cli_and_bool_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    ws.mkdir()
    st.mkdir()

    ns_off = tgc.parse_args(["--workspace", str(ws), "--state-dir", str(st)])
    assert ns_off.enable_win_ops is False
    ns_on = tgc.parse_args(["--workspace", str(ws), "--state-dir", str(st), "--enable-win-ops"])
    assert ns_on.enable_win_ops is True

    monkeypatch.setenv("VERKT_TG_BOT_TOKEN", "123456:TESTTOKEN")
    monkeypatch.setenv("VERKT_TG_ALLOWED_USER_IDS", "42")
    cfg, _ = tgc.build_config_from_cli(["--workspace", str(ws), "--state-dir", str(st), "--enable-win-ops"])
    assert cfg.enable_win_ops is True

    for bad in (1, "true", None):
        with pytest.raises(ValueError, match="enable_win_ops"):
            tgc.TelegramConfig(
                bot_token="123456:TESTTOKEN", allowed_user_ids=frozenset({42}),
                workspace=ws, state_dir=st, enable_win_ops=cast(Any, bad),
            )


@pytest.mark.asyncio
async def test_tg_turn_exec_and_channel_forward_enable_win_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    ws.mkdir()
    st.mkdir()

    captured_kwargs: list[dict[str, Any]] = []

    async def _fake_run_agent_task(**kwargs: Any) -> dict[str, Any]:
        captured_kwargs.append(kwargs)
        return {"status": "COMPLETED", "final_text": "ok", "total_tokens": 5, "stop_gate_passed": True}

    monkeypatch.setattr(tte, "run_agent_task", _fake_run_agent_task)

    cfg = tgc.TelegramConfig(
        bot_token="123456:TESTTOKEN", allowed_user_ids=frozenset({42}),
        workspace=ws, state_dir=st, enable_win_ops=True, stop_gate=False,
    )
    db = SqliteEngine(st / "verkt.db")
    await db.migrate()
    try:
        async with httpx.AsyncClient() as client:
            async def _api_fn(method: str, payload: dict[str, Any]) -> Any:
                del method, payload
                return {"message_id": 1}

            async def _ensure_sid(skey: tgc.SessionKey) -> str:
                return f"tg-{skey[0]}"

            deps = tte.TurnExecDeps(
                cfg=cfg, db=db, memory=BitemporalMemoryStore(db),
                artifacts=SqliteArtifactStore(db, st / "blobs"),
                approvals=ApprovalTaskManager(), ws_locks=WorkspaceLockManager(),
                external_tools=(), client=client, api_fn=_api_fn,
                get_shared_backend=lambda _e: None, ensure_session_id=_ensure_sid,
            )
            await tte.execute_foreground_turn(
                deps, ExtractedTgInput(text="hello", media_refs=()),
                chat_id=100, thread_id=None, skey=(100, None), topic=None,
                ns="telegram", ws=ws, ro=False, net=False, host_ops=False, recent_history=[],
            )
            job = BgJobRecord(
                job_id="job-1", chat_id=100, thread_id=0, session_id="tg-100",
                workspace=str(ws), prompt="bg hello", priority=10, quiet_mode=False,
                status="RUNNING", schedule_id=None, max_ram_mb=512, timeout_sec=30,
                result_preview=None, error_detail=None, created_at_ms=1,
                started_at_ms=1, finished_at_ms=None,
            )
            ok, _ = await tte.execute_bg_job_turn(deps, job, asyncio.Event())
            assert ok is True
    finally:
        await db.close()

    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["enable_win_ops"] is True
    assert captured_kwargs[1]["enable_win_ops"] is True

    # Verify TelegramChannelBot exposes enable_win_ops via _turn_deps() and runs plugin closers on close()
    closed_bot_plugin: list[bool] = []
    async with httpx.AsyncClient() as client:
        bot = ct.TelegramChannelBot(cfg, http_client=client)
        await bot.start()

        async def _closer() -> None:
            closed_bot_plugin.append(True)

        bot._plugin_closers.append(_closer)  # pyright: ignore[reportPrivateUsage]
        turn_deps = bot._turn_deps()  # pyright: ignore[reportPrivateUsage]
        assert turn_deps.cfg.enable_win_ops is True
        await bot.close()
    assert closed_bot_plugin == [True]

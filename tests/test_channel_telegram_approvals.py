"""Live E2E tests for Telegram Wave 5: /cd, /net, Tier-3 OwnerMandate /approve, /deny, /cancel."""

from __future__ import annotations

import asyncio
import re
import sys
import time
from pathlib import Path
from typing import Any

from test_channel_telegram import NEEDS_BWRAP, _LocalTelegramServer, _mk_update, _write_exec_script

from verkt_plugins.channel_telegram import TelegramChannelBot, TelegramConfig


async def _wait_for_msg(srv: _LocalTelegramServer, predicate: Any, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for m in srv.sent_messages():
            if predicate(m):
                return m
        await asyncio.sleep(0.05)
    raise AssertionError(f"Timed out waiting for Telegram message; got: {srv.sent_messages()!r}")


async def test_cd_and_net_commands_fail_closed_and_attenuate(tmp_path: Path) -> None:
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()
    state_dir = tmp_path / "state"
    token = "777888:CD_NET_TOKEN_ABC"
    srv = _LocalTelegramServer(token)
    try:
        # 1. allow_network=False: /net on must be rejected; /cd / and /cd state_dir rejected
        cfg_off = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws1,
            state_dir=state_dir,
            allow_network=False,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg_off) as bot:
            await bot.handle_update(_mk_update(1, user_id=1001, chat_id=501, text="/cd /"))
            await bot.handle_update(_mk_update(2, user_id=1001, chat_id=501, text=f"/cd {state_dir}"))
            await bot.handle_update(_mk_update(3, user_id=1001, chat_id=501, text=f"/cd {ws2}"))
            await bot.handle_update(_mk_update(4, user_id=1001, chat_id=501, text="/cd"))
            await bot.handle_update(_mk_update(5, user_id=1001, chat_id=501, text="/net on"))
            await bot.handle_update(_mk_update(6, user_id=1001, chat_id=501, text="/net"))

        msgs = srv.sent_messages()
        assert "Rejected /cd" in msgs[0]["text"]
        assert "Rejected /cd" in msgs[1]["text"]
        assert str(ws2.resolve()) in msgs[2]["text"]
        assert str(ws2.resolve()) in msgs[3]["text"]
        assert "Rejected /net on" in msgs[4]["text"]
        assert "network: OFF" in msgs[5]["text"]

        # 2. allow_network=True: /net off attenuates session to OFF, /net on restores
        cfg_on = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws1,
            state_dir=state_dir,
            allow_network=True,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg_on) as bot:
            await bot.handle_update(_mk_update(10, user_id=1001, chat_id=502, text="/net"))
            await bot.handle_update(_mk_update(11, user_id=1001, chat_id=502, text="/net off"))
            await bot.handle_update(_mk_update(12, user_id=1001, chat_id=502, text="/net"))
            await bot.handle_update(_mk_update(13, user_id=1001, chat_id=502, text="/net on"))
            await bot.handle_update(_mk_update(14, user_id=1001, chat_id=502, text="/net"))

        msgs2 = srv.sent_messages()[6:]
        assert "network: ON" in msgs2[0]["text"]
        assert "OFF" in msgs2[1]["text"]
        assert "network: OFF" in msgs2[2]["text"]
        assert "ON" in msgs2[3]["text"]
        assert "network: ON" in msgs2[4]["text"]
    finally:
        srv.close()


@NEEDS_BWRAP
async def test_live_tier3_host_exec_approval_cross_chat_deny_and_cancel(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "666777:APPROVAL_E2E_TOKEN"
    marker = f"HOST_EXEC_OK_{int(time.time())}"

    fake_cli = _write_exec_script(
        tmp_path / "host_exec_cli.py",
        "import json, sys\n"
        f"PY_BIN = {sys.executable!r}\n"
        f"MARKER = {marker!r}\n"
        "payload = json.loads(sys.stdin.read())\n"
        "msgs = payload.get('messages', [])\n"
        "tool_msgs = [m for m in msgs if m.get('role') == 'tool']\n"
        "if not tool_msgs:\n"
        "    resp = {\n"
        "        'content': 'Running host.exec_cmd',\n"
        "        'tool_calls': [{'id': 'tc_host_1', 'name': 'call_plugin_tool', 'arguments': {\n"
        "            'plugin_id': 'host',\n"
        "            'tool_name': 'host.exec_cmd',\n"
        "            'args': {'argv': [PY_BIN, '-c', f'print({MARKER!r})']},\n"
        "        }}],\n"
        "    }\n"
        "else:\n"
        "    resp = {'content': 'HOST_OUT: ' + str(tool_msgs[-1].get('content', '')), 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )

    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws,
            state_dir=state_dir,
            backend="cli-custom",
            cli_bin=str(fake_cli),
            readonly=False,
            stop_gate=False,
            enable_host_ops=True,
            approval_timeout_sec=15.0,
            timeout_sec=30.0,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg) as bot:
            # 1. Trigger Tier-3 host.exec_cmd via poll_once(background_text=True)
            srv.pending_updates.append(_mk_update(1, user_id=1001, chat_id=9001, text="run host echo"))
            assert await bot.poll_once(background_text=True) == 1

            prompt_msg = await _wait_for_msg(srv, lambda m: "/approve " in m["text"])
            assert "call_plugin_tool" in prompt_msg["text"]
            assert "tier3_requires_valid_owner_mandate" in prompt_msg["text"]
            assert "TRUSTED_USER" in prompt_msg["text"]
            m_id = re.search(r"/approve\s+([0-9a-f]{8})", prompt_msg["text"])
            assert m_id is not None
            req_id = m_id.group(1)

            # Cross-chat /approve MUST be rejected without resolving or deadlocking
            srv.pending_updates.append(_mk_update(2, user_id=1001, chat_id=9999, text=f"/approve {req_id}"))
            assert await bot.poll_once(background_text=True) == 1
            cross_msg = await _wait_for_msg(srv, lambda m: m["chat_id"] == 9999)
            assert "different chat" in cross_msg["text"].lower()

            # Same-chat /approve signs real OwnerMandate and completes cleanly
            srv.pending_updates.append(_mk_update(3, user_id=1001, chat_id=9001, text=f"/approve {req_id}"))
            assert await bot.poll_once(background_text=True) == 1
            final_msg = await _wait_for_msg(srv, lambda m: m["chat_id"] == 9001 and "HOST_OUT:" in m["text"])
            assert marker in final_msg["text"]

            # 2. /deny rejects cleanly without executing Tier-3 command
            srv.pending_updates.append(_mk_update(4, user_id=1001, chat_id=9002, text="run host echo deny"))
            assert await bot.poll_once(background_text=True) == 1
            deny_prompt = await _wait_for_msg(srv, lambda m: m["chat_id"] == 9002 and "/deny " in m["text"])
            m_id2 = re.search(r"/deny\s+([0-9a-f]{8})", deny_prompt["text"])
            assert m_id2 is not None
            req_id2 = m_id2.group(1)

            srv.pending_updates.append(_mk_update(5, user_id=1001, chat_id=9002, text=f"/deny {req_id2}"))
            assert await bot.poll_once(background_text=True) == 1
            denied_final = await _wait_for_msg(srv, lambda m: m["chat_id"] == 9002 and "HOST_OUT:" in m["text"])
            assert "PEP_DENIED" in denied_final["text"]
            assert marker not in denied_final["text"]

            # 3. /cancel cancels an in-flight background run waiting for approval
            srv.pending_updates.append(_mk_update(6, user_id=1001, chat_id=9003, text="run host echo cancel"))
            assert await bot.poll_once(background_text=True) == 1
            await _wait_for_msg(srv, lambda m: m["chat_id"] == 9003 and "/approve " in m["text"])
            assert bot._approvals.has_active_task(9003)

            srv.pending_updates.append(_mk_update(7, user_id=1001, chat_id=9003, text="/cancel"))
            assert await bot.poll_once(background_text=True) == 1
            cancel_reply = await _wait_for_msg(srv, lambda m: m["chat_id"] == 9003 and "Cancelled" in m["text"])
            assert "Cancelled active run" in cancel_reply["text"]
            await asyncio.sleep(0.1)
            assert not bot._approvals.has_active_task(9003)
    finally:
        srv.close()

"""Comprehensive Wave B E2E tests for TelegramChannelBot (B1 Live UX, B2 Media/STT, B3 BG/Schedules/Steer)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from verkt.domain.models import ContentBlock
from verkt.kernel.ports import TurnControl
from verkt.sandbox.bwrap import BubblewrapSandbox
from verkt.storage.stores import SqliteSecurityAuditStore
from verkt_plugins.channel_telegram import TelegramChannelBot, TelegramConfig
from verkt_plugins.tg_live_ui import make_callback_data

_BWRAP_OK = (
    sys.platform.startswith("linux")
    and shutil.which("bwrap") is not None
    and BubblewrapSandbox().probe().satisfies_strict(allow_network=False, require_ro=True)
)
NEEDS_BWRAP = pytest.mark.skipif(not _BWRAP_OK, reason="Verified bwrap sandbox unavailable")


def _write_exec_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)
    return path


class _MockTelegramApi:
    """In-memory httpx.MockTransport speaking Telegram Bot API + OpenAI STT."""

    def __init__(self, token: str, *, stt_reply: str = "transcribed voice note") -> None:
        self.token = token
        self.stt_reply = stt_reply
        self.calls: list[tuple[str, Any]] = []
        self.pending_updates: list[dict[str, Any]] = []
        self.files_by_id: dict[str, tuple[str, bytes]] = {}
        self._next_mid = 100

    def register_file(self, file_id: str, file_path: str, data: bytes) -> None:
        self.files_by_id[file_id] = (file_path, data)

    def _by_method(self, method: str) -> list[dict[str, Any]]:
        return [p for m, p in self.calls if m == method and isinstance(p, dict)]

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/audio/transcriptions"):
            info = {"auth": request.headers.get("authorization"), "size": len(request.read())}
            self.calls.append(("stt_transcriptions", info))
            return httpx.Response(200, json={"text": self.stt_reply})

        file_prefix = f"/file/bot{self.token}/"
        if path.startswith(file_prefix):
            rel = path[len(file_prefix):]
            for fp, blob in self.files_by_id.values():
                if fp == rel:
                    return httpx.Response(200, content=blob)
            return httpx.Response(404)

        bot_prefix = f"/bot{self.token}/"
        if not path.startswith(bot_prefix):
            return httpx.Response(401, json={"ok": False, "description": "Unauthorized"})
        method = path[len(bot_prefix):]

        if method == "sendDocument":
            raw = request.read()
            self._next_mid += 1
            self.calls.append((method, {"bytes": raw}))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": self._next_mid}})

        raw_body = request.read()
        payload: dict[str, Any] = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        self.calls.append((method, payload))

        if method == "getUpdates":
            offset = payload.get("offset")
            batch = [u for u in self.pending_updates if offset is None or int(u.get("update_id", 0)) >= int(offset)]
            self.pending_updates = [
                u for u in self.pending_updates if offset is not None and int(u.get("update_id", 0)) < int(offset)
            ]
            return httpx.Response(200, json={"ok": True, "result": batch})
        if method == "getFile":
            fid = str(payload.get("file_id", ""))
            if fid not in self.files_by_id:
                return httpx.Response(400, json={"ok": False, "description": "file not found"})
            fp, blob = self.files_by_id[fid]
            return httpx.Response(200, json={"ok": True, "result": {"file_path": fp, "file_size": len(blob)}})
        if method == "sendMessage":
            self._next_mid += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": self._next_mid}})
        return httpx.Response(200, json={"ok": True, "result": True})

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


async def _wait_for_call(api: _MockTelegramApi, method: str, pred: Any, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for p in api._by_method(method):
            if pred(p):
                return p
        await asyncio.sleep(0.03)
    raise AssertionError(f"Timed out waiting for {method}; saw: {api._by_method(method)!r}")


# ---------------------------------------------------------------------------
# B1: Live UX, Inline Approve/Deny/Cancel callbacks, HTML chunking & sendDocument
# ---------------------------------------------------------------------------


@NEEDS_BWRAP
async def test_b1_inline_approval_callbacks_security_and_cancel(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "101010:WAVE_B1_SECRET_TOKEN"
    marker = f"B1_HOST_OK_{int(time.time())}"
    fake_cli = _write_exec_script(
        tmp_path / "b1_cli.py",
        "import json, sys\n"
        f"PY_BIN = {sys.executable!r}\n"
        f"MARKER = {marker!r}\n"
        "payload = json.loads(sys.stdin.read())\n"
        "tool_msgs = [m for m in payload.get('messages', []) if m.get('role') == 'tool']\n"
        "if not tool_msgs:\n"
        "    resp = {'content': 'step1', 'tool_calls': [{'id': 'tc1', 'name': 'call_plugin_tool', 'arguments': {\n"
        "        'plugin_id': 'host', 'tool_name': 'host.exec_cmd',\n"
        "        'args': {'argv': [PY_BIN, '-c', f'print({MARKER!r})']},\n"
        "    }}]}\n"
        "else:\n"
        "    resp = {'content': 'DONE: ' + str(tool_msgs[-1].get('content', '')), 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )
    api = _MockTelegramApi(token)
    cfg = TelegramConfig(
        bot_token=token, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=state_dir,
        backend="cli-custom", cli_bin=str(fake_cli), readonly=False, stop_gate=False,
        enable_host_ops=True, approval_timeout_sec=15.0, timeout_sec=30.0,
        api_base="https://api.telegram.test", poll_timeout_sec=1, enable_bg_jobs=False,
    )
    async with api.client() as client, TelegramChannelBot(cfg, http_client=client) as bot:
        # poll_once advertises both message and callback_query
        api.pending_updates.append({
            "update_id": 1,
            "message": {"message_id": 1, "chat": {"id": 5001}, "from": {"id": 1001}, "text": "run host"},
        })
        assert await bot.poll_once(background_text=True) == 1
        gu = api._by_method("getUpdates")
        assert gu and gu[0]["allowed_updates"] == ["message", "callback_query"]

        # Approval prompt has InlineKeyboardMarkup with Approve & Deny
        app_msg = await _wait_for_call(api, "sendMessage", lambda p: "reply_markup" in p and "/approve " in p["text"])
        kb = app_msg["reply_markup"]["inline_keyboard"][0]
        approve_cb = kb[0]["callback_data"]
        assert approve_cb.startswith("v1:a:")
        req_id = approve_cb.split(":")[2]
        pending = bot._approvals._pending[req_id]
        assert pending.message_id is not None and pending.action_hash
        real_mid = pending.message_id

        # 1. Non-owner spoof rejected + audited + show_alert=True
        await bot.handle_update({
            "update_id": 2,
            "callback_query": {
                "id": "cb_spoof", "from": {"id": 9999}, "data": approve_cb,
                "message": {"message_id": real_mid, "chat": {"id": 5001}},
            },
        })
        ans_spoof = await _wait_for_call(api, "answerCallbackQuery", lambda p: p["callback_query_id"] == "cb_spoof")
        assert ans_spoof["show_alert"] is True and "Unauthorized" in ans_spoof["text"]
        events = await SqliteSecurityAuditStore(bot._db).list_recent(limit=5)
        assert any(json.loads(e["detail_json"]).get("source") == "channel_telegram_callback" for e in events)

        # 2. Cross-chat and wrong-message_id replays rejected
        await bot.handle_update({
            "update_id": 3,
            "callback_query": {
                "id": "cb_xchat", "from": {"id": 1001}, "data": approve_cb,
                "message": {"message_id": real_mid, "chat": {"id": 9999}},
            },
        })
        ans_xc = await _wait_for_call(api, "answerCallbackQuery", lambda p: p["callback_query_id"] == "cb_xchat")
        assert ans_xc["show_alert"] is True

        await bot.handle_update({
            "update_id": 4,
            "callback_query": {
                "id": "cb_wmid", "from": {"id": 1001}, "data": approve_cb,
                "message": {"message_id": real_mid + 77, "chat": {"id": 5001}},
            },
        })
        ans_wm = await _wait_for_call(api, "answerCallbackQuery", lambda p: p["callback_query_id"] == "cb_wmid")
        assert ans_wm["show_alert"] is True

        # 3. Real owner click succeeds, clears keyboard, resolves OwnerMandate & executes Tier-3
        await bot.handle_update({
            "update_id": 5,
            "callback_query": {
                "id": "cb_ok", "from": {"id": 1001}, "data": approve_cb,
                "message": {"message_id": real_mid, "chat": {"id": 5001}},
            },
        })
        ans_ok = await _wait_for_call(api, "answerCallbackQuery", lambda p: p["callback_query_id"] == "cb_ok")
        assert ans_ok["show_alert"] is False
        cleared = await _wait_for_call(api, "editMessageReplyMarkup", lambda p: p["message_id"] == real_mid)
        assert cleared["reply_markup"] == {"inline_keyboard": []}

        # 4. Second click rejected (single-use)
        await bot.handle_update({
            "update_id": 6,
            "callback_query": {
                "id": "cb_dup", "from": {"id": 1001}, "data": approve_cb,
                "message": {"message_id": real_mid, "chat": {"id": 5001}},
            },
        })
        ans_dup = await _wait_for_call(api, "answerCallbackQuery", lambda p: p["callback_query_id"] == "cb_dup")
        assert ans_dup["show_alert"] is True and "Already resolved" in ans_dup["text"]

        final_msg = await _wait_for_call(
            api, "sendMessage", lambda p: "DONE:" in p.get("text", "") and marker in p.get("text", ""),
        )
        assert final_msg.get("parse_mode") == "HTML"

        # 5. Inline Cancel button cancels active run
        api.pending_updates.append({
            "update_id": 7,
            "message": {"message_id": 7, "chat": {"id": 5002}, "from": {"id": 1001}, "text": "run host cancel"},
        })
        assert await bot.poll_once(background_text=True) == 1
        await _wait_for_call(
            api, "sendMessage", lambda p: p.get("chat_id") == 5002 and "/approve " in p.get("text", ""),
        )
        state = bot._approvals.get_active_run((5002, None))
        assert state is not None
        cancel_cb = make_callback_data("c", state.cancel_token)
        await bot.handle_update({
            "update_id": 8,
            "callback_query": {
                "id": "cb_cancel", "from": {"id": 1001}, "data": cancel_cb,
                "message": {"message_id": 200, "chat": {"id": 5002}},
            },
        })
        ans_c = await _wait_for_call(api, "answerCallbackQuery", lambda p: p["callback_query_id"] == "cb_cancel")
        assert ans_c["show_alert"] is False
        await asyncio.sleep(0.1)
        assert not bot._approvals.has_active_task((5002, None))


async def test_b1_html_chunking_and_send_document_for_long_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from verkt_plugins import tg_turn_exec

    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "202020:DOC_CHUNK_TOKEN"
    api = _MockTelegramApi(token)

    async def _fake_run(**kwargs: Any) -> dict[str, Any]:
        ctrl: TurnControl | None = kwargs.get("control")
        if ctrl is not None and ctrl.hooks is not None and ctrl.hooks.on_step is not None:
            res = ctrl.hooks.on_step(1, kwargs.get("phase"))  # type: ignore[arg-type]
            if res is not None:
                await res
        prompt = str(kwargs.get("prompt", ""))
        if "HUGE" in prompt:
            return {
                "status": "COMPLETED", "final_text": "**Huge**\n" + ("A" * 6500),
                "total_tokens": 10, "stop_gate_passed": True,
            }
        return {
            "status": "COMPLETED", "final_text": "**Bold** and `code` <escaped>",
            "total_tokens": 5, "stop_gate_passed": True,
        }

    monkeypatch.setattr(tg_turn_exec, "run_agent_task", _fake_run)
    cfg = TelegramConfig(
        bot_token=token, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=state_dir,
        api_base="https://api.telegram.test", enable_bg_jobs=False,
    )
    async with api.client() as client, TelegramChannelBot(cfg, http_client=client) as bot:
        await bot.handle_update({
            "update_id": 1,
            "message": {"message_id": 1, "chat": {"id": 6001}, "from": {"id": 1001}, "text": "short"},
        })
        msgs = [p for p in api._by_method("sendMessage") if "Bold" in p.get("text", "")]
        assert len(msgs) == 1
        assert msgs[0]["parse_mode"] == "HTML"
        assert "<b>Bold</b>" in msgs[0]["text"] and "&lt;escaped&gt;" in msgs[0]["text"]

        await bot.handle_update({
            "update_id": 2,
            "message": {"message_id": 2, "chat": {"id": 6001}, "from": {"id": 1001}, "text": "HUGE output"},
        })
        docs = api._by_method("sendDocument")
        assert len(docs) == 1
        assert b"response.md" in docs[0]["bytes"] and b"AAAA" in docs[0]["bytes"]


# ---------------------------------------------------------------------------
# B2: Photo + Caption + Reply -> SqliteArtifactStore + ContentBlocks; Voice STT; Bad MIME
# ---------------------------------------------------------------------------


async def test_b2_photo_caption_reply_voice_stt_and_bad_mime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from verkt_plugins import tg_turn_exec

    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "303030:MEDIA_STT_TOKEN"
    api = _MockTelegramApi(token, stt_reply="deploy the release now")
    api.register_file("fid_img", "photos/pic.jpg", b"\xff\xd8\xff\xe0FAKE_JPEG_DATA")
    api.register_file("fid_voice", "voice/v.ogg", b"OggS-FAKE-VOICE-DATA")
    api.register_file("fid_big", "docs/big.txt", b"X" * 5000)

    captured: list[dict[str, Any]] = []

    async def _capture_run(**kwargs: Any) -> dict[str, Any]:
        captured.append({"prompt": kwargs["prompt"], "content_blocks": kwargs["content_blocks"]})
        return {"status": "COMPLETED", "final_text": "ACK", "total_tokens": 3, "stop_gate_passed": True}

    monkeypatch.setattr(tg_turn_exec, "run_agent_task", _capture_run)
    cfg = TelegramConfig(
        bot_token=token, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=state_dir,
        api_base="https://api.telegram.test", enable_bg_jobs=False,
        stt_backend="openai_api", stt_model="whisper-1",
        stt_api_base="https://stt.example.test/v1", stt_api_key="sk-test-stt",
        max_media_bytes=1024,
    )
    async with api.client() as client, TelegramChannelBot(cfg, http_client=client) as bot:
        # 1. Photo + caption + reply_to_message (no text field!)
        await bot.handle_update({
            "update_id": 1,
            "message": {
                "message_id": 10, "chat": {"id": 7001}, "from": {"id": 1001},
                "caption": "Inspect this screenshot",
                "reply_to_message": {"text": "Previous bug report"},
                "photo": [{"file_id": "fid_img", "width": 800, "height": 600, "file_size": 18}],
            },
        })
        assert len(captured) == 1
        assert "Previous bug report" in captured[0]["prompt"]
        assert "Inspect this screenshot" in captured[0]["prompt"]
        blocks: tuple[ContentBlock, ...] = captured[0]["content_blocks"]
        img_blocks = [b for b in blocks if b.type == "image"]
        assert len(img_blocks) == 1 and img_blocks[0].artifact_id is not None and img_blocks[0].data_b64 is not None
        # Verify persisted in real SqliteArtifactStore
        sid = bot._session_ids[(7001, None)]
        stored = await bot._artifacts.read_redacted(img_blocks[0].artifact_id, session_id=sid)
        assert stored is not None and stored[0] == b"\xff\xd8\xff\xe0FAKE_JPEG_DATA"

        # 2. Voice message triggers OpenAI STT API and prepends [Voice transcript]
        await bot.handle_update({
            "update_id": 2,
            "message": {
                "message_id": 11, "chat": {"id": 7001}, "from": {"id": 1001},
                "voice": {"file_id": "fid_voice", "mime_type": "audio/ogg", "file_size": 20},
            },
        })
        assert len(captured) == 2
        assert "[Voice transcript]: deploy the release now" in captured[1]["prompt"]

        # 3. Oversized and disallowed MIME attachments rejected cleanly without crashing
        await bot.handle_update({
            "update_id": 3,
            "message": {
                "message_id": 12, "chat": {"id": 7001}, "from": {"id": 1001},
                "document": {
                    "file_id": "fid_big", "mime_type": "text/plain",
                    "file_name": "big.txt", "file_size": 5000,
                },
            },
        })
        await bot.handle_update({
            "update_id": 4,
            "message": {
                "message_id": 13, "chat": {"id": 7001}, "from": {"id": 1001},
                "document": {"file_id": "fid_img", "mime_type": "application/x-executable", "file_name": "bad.exe"},
            },
        })
        all_sent = [p.get("text", "") for p in api._by_method("sendMessage")]
        assert any("Attachment rejected (big.txt)" in t for t in all_sent)
        assert any("Attachment rejected (bad.exe)" in t for t in all_sent)

    # 4. STT backend='none' gives honest fallback with artifact_id and never crashes
    cfg_none = TelegramConfig(
        bot_token=token, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=state_dir,
        api_base="https://api.telegram.test", enable_bg_jobs=False, stt_backend="none",
    )
    async with api.client() as client, TelegramChannelBot(cfg_none, http_client=client) as bot_none:
        await bot_none.handle_update({
            "update_id": 5,
            "message": {
                "message_id": 14, "chat": {"id": 7002}, "from": {"id": 1001},
                "voice": {"file_id": "fid_voice", "mime_type": "audio/ogg", "file_size": 20},
            },
        })
        sent_none = [p.get("text", "") for p in api._by_method("sendMessage") if p.get("chat_id") == 7002]
        assert any("Voice transcription unavailable" in t and "artifact_id=" in t for t in sent_none)


# ---------------------------------------------------------------------------
# B3: /steer, /bg, /jobs, /schedule, Foreground Priority, Quiet Mode, Pause-on-Approval Timeout
# ---------------------------------------------------------------------------


async def test_b3_steer_bg_jobs_schedules_and_pause_on_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from verkt_plugins import tg_turn_exec

    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "404040:WAVE_B3_TOKEN"
    api = _MockTelegramApi(token)

    fg_started = asyncio.Event()
    fg_release = asyncio.Event()
    steered_received: list[str] = []

    async def _controlled_run(**kwargs: Any) -> dict[str, Any]:
        prompt = str(kwargs.get("prompt", ""))
        ctrl: TurnControl | None = kwargs.get("control")
        if "FG_STEER" in prompt:
            fg_started.set()
            await fg_release.wait()
            if ctrl is not None and ctrl.steer_queue is not None:
                while not ctrl.steer_queue.empty():
                    steered_received.append(ctrl.steer_queue.get_nowait())
            return {"status": "COMPLETED", "final_text": "FG_DONE", "total_tokens": 1, "stop_gate_passed": True}
        if "PAUSE_APPROVAL" in prompt:
            approver = kwargs.get("mandate_approver")
            assert approver is not None
            from verkt.domain.models import PolicyDecision, RiskTier, TaintLevel, ToolIntent
            intent = ToolIntent(
                "i1", "r1", 1, "tc1", "host.exec_cmd", "{}",
                RiskTier.TIER3_EXTERNAL, TaintLevel.TRUSTED_USER,
            )
            dec = PolicyDecision(False, "tier3_requires_valid_owner_mandate", requires_mandate=True)
            approved_by = await approver(intent, dec)
            return {
                "status": "COMPLETED", "final_text": f"APPROVED={approved_by}",
                "total_tokens": 1, "stop_gate_passed": True,
            }
        return {"status": "COMPLETED", "final_text": f"BG_RESULT:{prompt}", "total_tokens": 1, "stop_gate_passed": True}

    monkeypatch.setattr(tg_turn_exec, "run_agent_task", _controlled_run)
    cfg = TelegramConfig(
        bot_token=token, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=state_dir,
        api_base="https://api.telegram.test", enable_bg_jobs=True,
        first_event_timeout_sec=1.0, timeout_sec=0.35, abort_grace_sec=0.5, approval_timeout_sec=5.0,
    )
    def _tmsg(uid_n: int, cid: int, text: str, tid: int | None = None) -> dict[str, Any]:
        m: dict[str, Any] = {"message_id": uid_n, "chat": {"id": cid}, "from": {"id": 1001}, "text": text}
        if tid is not None:
            m["message_thread_id"] = tid
        return {"update_id": uid_n, "message": m}

    async with api.client() as client, TelegramChannelBot(cfg, http_client=client) as bot:
        # 1. Start foreground turn, inject /steer, enqueue /bg + /schedule while FG is busy
        await bot.handle_update(_tmsg(1, 8001, "FG_STEER", 42), background_text=True)
        await asyncio.wait_for(fg_started.wait(), timeout=5.0)

        await bot.handle_update(_tmsg(2, 8001, "/steer focus on tests", 42))
        await bot.handle_update(_tmsg(3, 8001, "/bg run nightly audit", 42))
        await bot.handle_update(_tmsg(4, 8001, "/jobs", 42))
        await bot.handle_update(_tmsg(5, 8001, "/schedule add */5 * * * * --quiet | quiet health check", 42))
        await bot.handle_update(_tmsg(6, 8001, "/schedule list", 42))

        # While FG is busy, bg_worker.tick_once() MUST NOT dispatch the bg job
        assert bot._bg_worker is not None
        assert await bot._bg_worker.tick_once() == 0

        # Release FG -> verify steer arrived
        fg_release.set()
        await _wait_for_call(api, "sendMessage", lambda p: "FG_DONE" in p.get("text", ""))
        assert steered_received == ["focus on tests"]

        # Wait for FG lock to release, then tick bg_worker -> executes bg job and wakes (8001, 42)
        for _ in range(40):
            if not bot._is_foreground_busy(8001, 42, str(ws)):
                break
            await asyncio.sleep(0.02)
        assert await bot._bg_worker.tick_once() == 1
        wake_msg = await _wait_for_call(
            api, "sendMessage",
            lambda p: (
                p.get("chat_id") == 8001
                and p.get("message_thread_id") == 42
                and "BG_RESULT:run nightly audit" in p.get("text", "")
            ),
        )
        assert "Background job" in wake_msg["text"]

        # Quiet schedule: enqueue directly with quiet_mode=True -> OK suppresses wake_callback!
        quiet_job = await bot._bg_jobs.enqueue(8001, 42, "sched:q1", str(ws), "quiet ping", quiet_mode=True)
        assert await bot._bg_worker.tick_once() == 1
        for _ in range(40):
            rec = await bot._bg_jobs.get_job(quiet_job.job_id)
            if rec is not None and rec.status == "COMPLETED":
                break
            await asyncio.sleep(0.02)
        assert not any("quiet ping" in p.get("text", "") for p in api._by_method("sendMessage"))

        # Delete schedule via /schedule del <id>
        sched_msgs = [p["text"] for p in api._by_method("sendMessage") if "Created schedule:" in p.get("text", "")]
        m_sid = re.search(r"Created schedule:\s*(sched_[0-9a-f]+)", sched_msgs[0])
        assert m_sid is not None
        await bot.handle_update(_tmsg(7, 8001, f"/schedule del {m_sid.group(1)}", 42))
        assert await bot._schedules.list_schedules(chat_id=8001, thread_id=42) == []

        # 2. 3-phase timeout pauses idle timer while waiting > idle_sec (0.35s) on inline Approve!
        await bot.handle_update(_tmsg(8, 8002, "PAUSE_APPROVAL"), background_text=True)
        app_msg = await _wait_for_call(api, "sendMessage", lambda p: p.get("chat_id") == 8002 and "reply_markup" in p)
        cb_data = app_msg["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
        req_id = cb_data.split(":")[2]
        mid = bot._approvals._pending[req_id].message_id
        assert mid is not None
        # Sleep LONGER than idle_sec (0.35s) — must NOT time out because approval wait pauses idle clock!
        await asyncio.sleep(0.55)
        assert req_id in bot._approvals._pending
        await bot.handle_update({
            "update_id": 9,
            "callback_query": {
                "id": "cb_pause_ok", "from": {"id": 1001}, "data": cb_data,
                "message": {"message_id": mid, "chat": {"id": 8002}},
            },
        })
        done_msg = await _wait_for_call(
            api, "sendMessage",
            lambda p: p.get("chat_id") == 8002 and "APPROVED=telegram:1001" in p.get("text", ""),
        )
        assert "APPROVED=telegram:1001" in done_msg["text"]


async def test_b3_bg_job_enforces_topic_ceilings_and_revalidates_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from verkt_plugins import tg_turn_exec

    ws = tmp_path / "ws"
    ws.mkdir()
    topic_ws = tmp_path / "topic_ws"
    topic_ws.mkdir()
    denied_ws = tmp_path / "denied_secret"
    denied_ws.mkdir()
    state_dir = tmp_path / "state"
    topics_cfg = tmp_path / "topics.json"
    topics_cfg.write_text(
        json.dumps({
            "topics": [{
                "topic_id": "restricted",
                "chat_id": 9101,
                "thread_id": 77,
                "workspace": str(topic_ws),
                "readonly": True,
                "allow_network": False,
                "enable_host_ops": False,
                "lock_workspace": True,
                "allowed_external_tools": [],
            }],
        }),
        encoding="utf-8",
    )

    token = "505050:BG_TOPIC_CEILING_TOKEN"
    api = _MockTelegramApi(token)
    captured_kwargs: list[dict[str, Any]] = []

    async def _capture_run(**kwargs: Any) -> dict[str, Any]:
        captured_kwargs.append(dict(kwargs))
        return {"status": "COMPLETED", "final_text": "BG_OK", "total_tokens": 1, "stop_gate_passed": True}

    monkeypatch.setattr(tg_turn_exec, "run_agent_task", _capture_run)
    cfg = TelegramConfig(
        bot_token=token, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=state_dir,
        api_base="https://api.telegram.test", enable_bg_jobs=True,
        readonly=False, allow_network=True, enable_host_ops=True,
        deny_paths=(str(denied_ws),), topics_config=topics_cfg,
    )
    async with api.client() as client, TelegramChannelBot(cfg, http_client=client) as bot:
        assert bot._bg_worker is not None
        # 1. Enqueue /bg in restricted topic -> must execute with strict topic ceilings, never global cfg!
        await bot.handle_update({
            "update_id": 1,
            "message": {
                "message_id": 1, "chat": {"id": 9101}, "message_thread_id": 77,
                "from": {"id": 1001}, "text": "/bg audit repo",
            },
        })
        assert await bot._bg_worker.tick_once() == 1
        await _wait_for_call(
            api, "sendMessage",
            lambda p: p.get("chat_id") == 9101 and p.get("message_thread_id") == 77 and "BG_OK" in p.get("text", ""),
        )
        assert len(captured_kwargs) == 1
        call = captured_kwargs[0]
        assert call["readonly"] is True
        assert call["allow_network"] is False
        assert call["enable_host_ops"] is False
        assert call["allowed_external_tools"] == ()
        assert Path(call["workspace"]) == topic_ws.resolve()

        # 2. Tampered job.workspace pointing to denied_paths and state_dir -> rejected fail-closed!
        bad_denied = await bot._bg_jobs.enqueue(9101, 77, "sess-bad-1", str(denied_ws), "steal denied")
        bad_state = await bot._bg_jobs.enqueue(9101, 77, "sess-bad-2", str(state_dir), "steal state")
        ok1, msg1 = await bot._execute_bg_job(bad_denied, asyncio.Event())
        ok2, msg2 = await bot._execute_bg_job(bad_state, asyncio.Event())
        assert ok1 is False and msg1.startswith("Workspace rejected:")
        assert ok2 is False and msg2.startswith("Workspace rejected:")
        assert len(captured_kwargs) == 1  # run_agent_task was never invoked for tampered workspaces

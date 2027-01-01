"""Live tests for out-of-process Telegram Bot channel (0 mocks at module boundaries)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from verkt.sandbox.bwrap import BubblewrapSandbox
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteSecurityAuditStore
from verkt_plugins.channel_telegram import (
    _MAX_SESSIONS,
    _TURN_CLIP,
    TelegramChannelBot,
    TelegramConfig,
    _parse_allowed_user_ids,
    _redact_token,
    _split_chunks,
    main,
)

_BWRAP_OK = (
    sys.platform.startswith("linux")
    and shutil.which("bwrap") is not None
    and BubblewrapSandbox().probe().satisfies_strict(allow_network=False, require_ro=True)
)
NEEDS_BWRAP = pytest.mark.skipif(not _BWRAP_OK, reason="Verified bwrap sandbox unavailable")


class _LocalTelegramServer:
    """Real local HTTP server on 127.0.0.1:0 speaking Telegram Bot API JSON."""

    def __init__(self, expected_token: str) -> None:
        self.expected_token = expected_token
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.pending_updates: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                prefix = f"/bot{parent.expected_token}/"
                if not self.path.startswith(prefix):
                    self._send_json(401, {"ok": False, "description": "Unauthorized"})
                    return
                method = self.path[len(prefix):]
                with parent._lock:
                    parent.requests.append((method, payload))
                    if method == "getUpdates":
                        offset = payload.get("offset")
                        batch = [
                            u for u in parent.pending_updates
                            if offset is None or int(u.get("update_id", 0)) >= int(offset)
                        ]
                        parent.pending_updates = [
                            u for u in parent.pending_updates
                            if offset is not None and int(u.get("update_id", 0)) < int(offset)
                        ]
                        res: Any = batch
                    elif method == "sendMessage":
                        res = {"message_id": len(parent.requests), "text": payload.get("text", "")}
                    else:
                        res = True
                self._send_json(200, {"ok": True, "result": res})

            def _send_json(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def sent_messages(self) -> list[dict[str, Any]]:
        with self._lock:
            return [p for m, p in self.requests if m == "sendMessage"]

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    git = shutil.which("git") or "/usr/bin/git"
    for args in (
        [git, "init", "-q"],
        [git, "config", "user.email", "test@verkt.local"],
        [git, "config", "user.name", "Verkt Test"],
        [git, "add", "."],
        [git, "commit", "-q", "-m", "initial"],
    ):
        subprocess.run(args, cwd=str(repo), check=True, timeout=15)


def _write_exec_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)
    return path


def _mk_update(
    update_id: int,
    *,
    user_id: Any,
    chat_id: int,
    text: str,
    thread_id: int | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"message_id": update_id, "chat": {"id": chat_id}, "from": {"id": user_id}, "text": text}
    if thread_id is not None:
        msg["message_thread_id"] = thread_id
    return {"update_id": update_id, "message": msg}


def test_config_fail_closed_empty_allowlist_and_state_inside_ws(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ok_state = tmp_path / "state"

    # Empty allowlist -> fail-closed
    with pytest.raises(ValueError):
        TelegramConfig(bot_token="123:ABC", allowed_user_ids=frozenset(), workspace=ws, state_dir=ok_state)

    # Bool / <=0 user IDs -> fail-closed
    for bad_ids in (frozenset({True}), frozenset({0}), frozenset({-42})):
        with pytest.raises(ValueError):
            TelegramConfig(
                bot_token="123:ABC",
                allowed_user_ids=bad_ids,  # type: ignore[arg-type]
                workspace=ws,
                state_dir=ok_state,
            )

    # state_dir inside or equal to workspace -> fail-closed
    for bad_state in (ws, ws / "nested_state"):
        with pytest.raises(ValueError):
            TelegramConfig(bot_token="123:ABC", allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=bad_state)

    # Empty / whitespace bot token -> fail-closed
    for bad_tok in ("", "   ", "123:ABC DEF", "123:ABC\n"):
        with pytest.raises(ValueError):
            TelegramConfig(bot_token=bad_tok, allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=ok_state)

    # Invalid timeout / poll_timeout -> fail-closed
    for bad_t in (True, 0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TelegramConfig(
                bot_token="123:ABC", allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=ok_state,
                timeout_sec=bad_t,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        TelegramConfig(
            bot_token="123:ABC", allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=ok_state,
            poll_timeout_sec=True,  # type: ignore[arg-type]
        )

    # _parse_allowed_user_ids fail-closed
    for bad_raw in ("", "  ", "0", "-1", "abc", "101,"):
        with pytest.raises(ValueError):
            _parse_allowed_user_ids(bad_raw)
    assert _parse_allowed_user_ids("101, 202") == frozenset({101, 202})

    # CLI must NEVER accept --bot-token
    with pytest.raises(SystemExit) as exc_info:
        main(["--workspace", str(ws), "--state-dir", str(ok_state), "--bot-token", "123:ABC"])
    assert exc_info.value.code == 2

    # bot_token must be excluded from repr()
    good_cfg = TelegramConfig(
        bot_token="987654:NEVER_REPR_ME", allowed_user_ids=frozenset({1001}), workspace=ws, state_dir=ok_state,
    )
    assert "NEVER_REPR_ME" not in repr(good_cfg)

    # Empty/whitespace --workspace or --state-dir must fail closed BEFORE Path() turns "" into CWD
    old_tok, old_ids = os.environ.get("VERKT_TG_BOT_TOKEN"), os.environ.get("VERKT_TG_ALLOWED_USER_IDS")
    try:
        os.environ["VERKT_TG_BOT_TOKEN"] = "123:ABC"
        os.environ["VERKT_TG_ALLOWED_USER_IDS"] = "1001"
        for bad_args in (
            ["--workspace", "", "--state-dir", str(ok_state)],
            ["--workspace", "   ", "--state-dir", str(ok_state)],
            ["--workspace", str(ws), "--state-dir", ""],
            ["--workspace", str(ws), "--state-dir", "   "],
        ):
            assert main(bad_args) == 1
    finally:
        if old_tok is None:
            os.environ.pop("VERKT_TG_BOT_TOKEN", None)
        else:
            os.environ["VERKT_TG_BOT_TOKEN"] = old_tok
        if old_ids is None:
            os.environ.pop("VERKT_TG_ALLOWED_USER_IDS", None)
        else:
            os.environ["VERKT_TG_ALLOWED_USER_IDS"] = old_ids


async def test_session_lru_caps_and_turn_clipping(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "333444:LRU_TOKEN_XYZ"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws,
            state_dir=state_dir,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg) as bot:
            total = _MAX_SESSIONS + 20
            for idx in range(1, total + 1):
                await bot.handle_update(_mk_update(idx, user_id=1001, chat_id=10_000 + idx, text="/ro"))
                bot._record_history((10_000 + idx, None), "u" * (_TURN_CLIP + 99), "a" * (_TURN_CLIP + 99))
            assert len(bot._locks) <= _MAX_SESSIONS
            assert len(bot._ro_override) <= _MAX_SESSIONS
            assert len(bot._history) <= _MAX_SESSIONS
            assert (10_001, None) not in bot._ro_override
            assert (10_001, None) not in bot._history
            assert (10_000 + total, None) in bot._ro_override
            last_pair = bot._history[(10_000 + total, None)][0]
            assert len(last_pair[0]) == _TURN_CLIP and len(last_pair[1]) == _TURN_CLIP
    finally:
        srv.close()


async def test_unauthorized_user_ignored_and_audited(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    token = "999000:TEST_SECRET_TOKEN_XYZ"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({42}),
            workspace=ws,
            state_dir=state_dir,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg) as bot:
            await bot.handle_update(_mk_update(1, user_id=777, chat_id=500, text="/status"))
            await bot.handle_update(_mk_update(2, user_id=True, chat_id=500, text="hello"))
            await bot.handle_update(_mk_update(3, user_id=None, chat_id=500, text="hi"))

        assert srv.sent_messages() == []

        db = SqliteEngine(state_dir / "verkt.db")
        try:
            events = await SqliteSecurityAuditStore(db).list_recent(limit=10)
        finally:
            await db.close()

        assert len(events) == 3
        assert all(ev["event_type"] == "PLUGIN_REJECTED" for ev in events)
        details = [json.loads(ev["detail_json"]) for ev in events]
        assert all(d["source"] == "channel_telegram" for d in details)
        assert {d["rejected_user_id"] for d in details} == {777, True, None}
    finally:
        srv.close()


async def test_commands_memory_dream_rollback_gate_and_thread_id(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    _init_git_repo(ws, {"app.py": "def inc(x: int) -> int:\n    return x + 1\n"})
    state_dir = tmp_path / "state"
    token = "111222:CMD_TOKEN_ABC"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws,
            state_dir=state_dir,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg) as bot:
            srv.pending_updates.extend([
                _mk_update(1, user_id=1001, chat_id=-10099, text="/start", thread_id=77),
                _mk_update(2, user_id=1001, chat_id=-10099, text="/remember badformat", thread_id=77),
                _mk_update(3, user_id=1001, chat_id=-10099, text="/remember lang = python 3.12 strict", thread_id=77),
                _mk_update(4, user_id=1001, chat_id=-10099, text="/remember rt = python 3.12 strict", thread_id=77),
                _mk_update(5, user_id=1001, chat_id=-10099, text="/memory python", thread_id=77),
                _mk_update(6, user_id=1001, chat_id=-10099, text="/status", thread_id=77),
                _mk_update(7, user_id=1001, chat_id=-10099, text="/dream", thread_id=77),
                _mk_update(8, user_id=1001, chat_id=-10099, text="/gate", thread_id=77),
                _mk_update(9, user_id=1001, chat_id=-10099, text="/ro", thread_id=77),
                _mk_update(10, user_id=1001, chat_id=-10099, text="/status", thread_id=77),
                _mk_update(11, user_id=1001, chat_id=-10099, text="/rw", thread_id=77),
                _mk_update(12, user_id=1001, chat_id=-10099, text="/reset", thread_id=77),
            ])
            processed = await bot.poll_once()
            assert processed == 12

            msgs = srv.sent_messages()
            assert len(msgs) == 12
            assert all(m.get("message_thread_id") == 77 for m in msgs)
            assert "/remember" in msgs[0]["text"]
            assert "Usage: /remember" in msgs[1]["text"]
            assert "Remembered (TRUSTED)" in msgs[2]["text"]
            assert "python 3.12 strict" in msgs[4]["text"]
            assert "trusted_facts: 2" in msgs[5]["text"]
            assert "Dream consolidated: 1 duplicate(s)" in msgs[6]["text"]
            assert "Stop-Gate: PASS" in msgs[7]["text"]
            assert "mode: RO" in msgs[9]["text"]
            assert "RW" in msgs[10]["text"]
            assert "cleared" in msgs[11]["text"]

            m_dream = re.search(r"dream_id:\s*([0-9a-f]+)", msgs[6]["text"])
            assert m_dream is not None
            dream_id = m_dream.group(1)

            # Rollback dream + verify Stop-Gate catches violation
            rb_upd = _mk_update(13, user_id=1001, chat_id=-10099, text=f"/rollback {dream_id}", thread_id=77)
            await bot.handle_update(rb_upd)
            (ws / "test_bad.py").write_text("def test_noop():\n    assert True\n", encoding="utf-8")
            await bot.handle_update(_mk_update(14, user_id=1001, chat_id=-10099, text="/gate", thread_id=77))

            all_msgs = srv.sent_messages()
            assert f"Rolled back dream_id: {dream_id}" in all_msgs[12]["text"]
            assert all_msgs[12]["message_thread_id"] == 77
            assert "Stop-Gate: FAIL" in all_msgs[13]["text"]
            assert "assert True" in all_msgs[13]["text"]

        # Verify run_forever exits cleanly via stop_event
        stop_ev = asyncio.Event()
        stop_ev.set()
        await TelegramChannelBot(cfg).run_forever(stop_event=stop_ev)
    finally:
        srv.close()


@NEEDS_BWRAP
async def test_live_text_message_runs_kernel_and_redacts_token_and_chunks(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    marker = f"TG_LIVE_MARKER_{int(time.time())}"
    _init_git_repo(ws, {"info.txt": f"DATA={marker}\n"})
    state_dir = tmp_path / "state"
    token = "555666:SUPER_SECRET_TG_BOT_TOKEN_987"

    # Unit sanity on chunking and redaction
    assert _redact_token(f"err https://api.telegram.org/bot{token}/getUpdates", token) == (
        "err https://api.telegram.org/bot[REDACTED]/getUpdates"
    )
    chunks = _split_chunks(("line\n" * 1200), 3900)
    assert len(chunks) >= 2 and all(len(c) <= 3900 for c in chunks)

    fake_cli = _write_exec_script(
        tmp_path / "fake_cli.py",
        "import json, sys\n"
        f"LEAK_TOK = {token!r}\n"
        "payload = json.loads(sys.stdin.read())\n"
        "msgs = payload.get('messages', [])\n"
        "tool_msgs = [m for m in msgs if m.get('role') == 'tool']\n"
        "if not tool_msgs:\n"
        "    resp = {\n"
        "        'content': 'Reading info.txt',\n"
        "        'tool_calls': [{'id': 'tc_1', 'name': 'file', 'arguments': {\n"
        "            'op': 'read_range', 'path': 'info.txt', 'start_line': 1, 'end_line': 20\n"
        "        }}],\n"
        "    }\n"
        "else:\n"
        "    long_body = ('DETAIL_LINE_' + str(tool_msgs[-1].get('content', '')).strip() + '\\n') * 120\n"
        "    resp = {'content': f'TOKEN_LEAK={LEAK_TOK}\\n' + long_body, 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )

    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({2025}),
            workspace=ws,
            state_dir=state_dir,
            backend="cli-custom",
            cli_bin=str(fake_cli),
            readonly=True,
            stop_gate=True,
            timeout_sec=30.0,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg) as bot:
            long_prompt = "inspect info.txt " + ("X" * (_TURN_CLIP + 500))
            await bot.handle_update(_mk_update(1, user_id=2025, chat_id=8888, text=long_prompt, thread_id=5))
            stored = bot._history[(8888, 5)]
            assert len(stored) == 1
            assert len(stored[0][0]) <= _TURN_CLIP
            assert len(stored[0][1]) <= _TURN_CLIP
            assert token not in stored[0][1]

        typing_calls = [p for m, p in srv.requests if m == "sendChatAction"]
        assert len(typing_calls) == 1
        assert typing_calls[0]["action"] == "typing"
        assert typing_calls[0]["message_thread_id"] == 5

        msgs = srv.sent_messages()
        assert len(msgs) >= 2
        assert all(len(m["text"]) <= 3900 for m in msgs)
        assert all(m.get("message_thread_id") == 5 for m in msgs)
        joined = "\n".join(m["text"] for m in msgs)
        assert token not in joined
        assert "[REDACTED]" in joined
        assert marker in joined
        assert re.search(r"⚡ Verkt · \d+\.\d+s · \d+ tok · bwrap RO · gate ✓", msgs[-1]["text"])
    finally:
        srv.close()


async def test_telegram_restart_persistence_and_fail_closed_ws_reload(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    sub_ws = tmp_path / "sub_ws"
    ws.mkdir()
    sub_ws.mkdir()
    state_dir = tmp_path / "state"
    token = "777888:PERSIST_TOKEN_XYZ"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws,
            state_dir=state_dir,
            api_base=srv.base_url,
            poll_timeout_sec=1,
            allow_network=True,
        )
        skey = (5555, 12)
        async with TelegramChannelBot(cfg) as bot1:
            srv.pending_updates.extend([
                _mk_update(100, user_id=1001, chat_id=5555, text=f"/cd {sub_ws}", thread_id=12),
                _mk_update(101, user_id=1001, chat_id=5555, text="/ro", thread_id=12),
                _mk_update(102, user_id=1001, chat_id=5555, text="/net off", thread_id=12),
            ])
            assert await bot1.poll_once() == 3
            assert bot1._offset == 103
            sid_before_reset = await bot1._ensure_session_id(skey)
            assert sid_before_reset.startswith("tg-")

        # Restart Bot 2 on same state_dir -> offset, session_id, ws, ro, net must persist
        async with TelegramChannelBot(cfg) as bot2:
            assert bot2._offset == 103
            assert bot2._session_ids[skey] == sid_before_reset
            assert bot2._active_ws(skey) == sub_ws.resolve()
            assert bot2._is_readonly(skey) is True
            assert bot2._net_on(skey) is False

            # /reset rotates session_id and persists it
            await bot2.handle_update(_mk_update(103, user_id=1001, chat_id=5555, text="/reset", thread_id=12))
            sid_after_reset = bot2._session_ids[skey]
            assert sid_after_reset != sid_before_reset

        # Tamper ws_override in DB to forbidden path (/etc) -> Bot 3 must reject fail-closed & audit
        db = SqliteEngine(state_dir / "verkt.db")
        try:
            await db.run_write(
                lambda c: c.execute(
                    "UPDATE tg_channel_state SET ws_override=? WHERE chat_id=? AND thread_id=?",
                    ("/etc", 5555, 12),
                ),
            )
        finally:
            await db.close()

        async with TelegramChannelBot(cfg) as bot3:
            assert bot3._session_ids[skey] == sid_after_reset
            assert bot3._active_ws(skey) == ws.resolve()
            assert skey not in bot3._ws_override
            events = await SqliteSecurityAuditStore(bot3._db).list_recent(limit=10)
            assert any(
                ev["event_type"] == "PLUGIN_REJECTED"
                and json.loads(ev["detail_json"]).get("reason") == "invalid_persisted_ws_override"
                for ev in events
            )
    finally:
        srv.close()


@NEEDS_BWRAP
async def test_run_agent_task_reuses_passed_db_and_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from verkt_plugins import runner as runner_mod

    ws = tmp_path / "repo"
    _init_git_repo(ws, {"a.txt": "hello\n"})
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    fake_cli = _write_exec_script(
        tmp_path / "fake_cli_db.py",
        "import json, sys\nsys.stdin.read()\n"
        "sys.stdout.write(json.dumps({'content': 'done', 'tool_calls': []}) + '\\n')\n",
    )

    db = SqliteEngine(state_dir / "verkt.db")
    try:
        await db.migrate()
        init_calls = 0
        orig_cls = runner_mod.SqliteEngine

        class _CountingEngine(orig_cls):
            def __init__(self, db_path: str | Path) -> None:
                nonlocal init_calls
                init_calls += 1
                super().__init__(db_path)

        monkeypatch.setattr(runner_mod, "SqliteEngine", _CountingEngine)
        res = await runner_mod.run_agent_task(
            workspace=ws,
            state_dir=state_dir,
            prompt="hello",
            backend="cli-custom",
            cli_bin=str(fake_cli),
            readonly=True,
            stop_gate=False,
            timeout_sec=15.0,
            db=db,
            session_id="tg-persisted-session-1",
        )
        assert res["status"] == "COMPLETED"
        assert init_calls == 0, "run_agent_task must reuse caller-provided SqliteEngine"
        # Passed db must remain open and contain the persisted session_id
        row = await db.run_read(
            lambda c: c.execute(
                "SELECT session_id, lane_key FROM sessions WHERE session_id=?", ("tg-persisted-session-1",),
            ).fetchone(),
        )
        assert row is not None and row["session_id"] == "tg-persisted-session-1"
        assert row["lane_key"] == f"cli:{ws.resolve()}"
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_telegram_lane_key_persists_across_cd_and_runner_override(tmp_path: Path) -> None:
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    _init_git_repo(ws1, {"a.txt": "1\n"})
    _init_git_repo(ws2, {"b.txt": "2\n"})
    state_dir = tmp_path / "state"
    token = "444555:LANE_KEY_TOKEN_ABC"
    fake_cli = _write_exec_script(
        tmp_path / "fake_cli_lane.py",
        "import json, sys\nsys.stdin.read()\n"
        "sys.stdout.write(json.dumps({'content': 'ok', 'tool_calls': []}) + '\\n')\n",
    )
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws1,
            state_dir=state_dir,
            backend="cli-custom",
            cli_bin=str(fake_cli),
            readonly=True,
            stop_gate=False,
            timeout_sec=15.0,
            api_base=srv.base_url,
            poll_timeout_sec=1,
        )
        async with TelegramChannelBot(cfg) as bot:
            await bot.handle_update(_mk_update(1, user_id=1001, chat_id=7001, text="first", thread_id=9))
            await bot.handle_update(_mk_update(2, user_id=1001, chat_id=7001, text=f"/cd {ws2}", thread_id=9))
            await bot.handle_update(_mk_update(3, user_id=1001, chat_id=7001, text="second", thread_id=9))

            sid = bot._session_ids[(7001, 9)]
            row = await bot._db.run_read(
                lambda c: c.execute(
                    "SELECT lane_key FROM sessions WHERE session_id=?", (sid,),
                ).fetchone(),
            )
            assert row is not None
            assert row["lane_key"] == "tg:7001:9"
    finally:
        srv.close()

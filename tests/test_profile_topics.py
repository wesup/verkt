"""Comprehensive tests for W3.1: Telegram Forum Topics Profile Plugin, safe context I/O, and RW locks."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from test_channel_telegram import NEEDS_BWRAP, _LocalTelegramServer, _mk_update, _write_exec_script

from verkt_plugins.channel_telegram import TelegramChannelBot, TelegramConfig
from verkt_plugins.profile_topics import (
    TopicProfile,
    TopicsRegistry,
    WorkspaceLockManager,
    build_topic_context_sections,
    load_topics_config,
    read_context_file_safe,
    write_topic_state_safe,
)


async def _wait_for_msg(
    srv: _LocalTelegramServer,
    predicate: Callable[[dict[str, Any]], bool],
    timeout: float = 10.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for m in srv.sent_messages():
            if predicate(m):
                return m
        await asyncio.sleep(0.05)
    raise AssertionError(f"Timed out waiting for Telegram message; got: {srv.sent_messages()!r}")


def _write_json(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def test_load_topics_config_fail_closed_validation(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    # Malformed JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid topics JSON"):
        load_topics_config(bad_json, state_dir=state_dir)

    # Non-object root
    with pytest.raises(ValueError, match="JSON object"):
        load_topics_config(_write_json(tmp_path / "list.json", []), state_dir=state_dir)

    # Unknown keys
    with pytest.raises(ValueError, match="Unknown keys"):
        load_topics_config(
            _write_json(tmp_path / "unk.json", {"topics": [{"topic_id": "a", "workspace": str(ws), "extra": 1}]}),
            state_dir=state_dir,
        )

    # Duplicate topic_id
    with pytest.raises(ValueError, match="Duplicate topic_id"):
        load_topics_config(
            _write_json(
                tmp_path / "dup_id.json",
                {"topics": [{"topic_id": "ops", "workspace": str(ws)}, {"topic_id": "ops", "workspace": str(ws)}]},
            ),
            state_dir=state_dir,
        )

    # Duplicate (chat_id, thread_id) binding
    with pytest.raises(ValueError, match="Duplicate topic binding"):
        load_topics_config(
            _write_json(
                tmp_path / "dup_bind.json",
                {
                    "topics": [
                        {"topic_id": "t1", "chat_id": -1001, "thread_id": 10, "workspace": str(ws)},
                        {"topic_id": "t2", "chat_id": -1001, "thread_id": 10, "workspace": str(ws)},
                    ],
                },
            ),
            state_dir=state_dir,
        )

    # bool-as-int rejected for chat_id, thread_id, max_review_rounds
    with pytest.raises(ValueError, match="chat_id"):
        load_topics_config(
            _write_json(
                tmp_path / "bool_c.json", {"topics": [{"topic_id": "a", "chat_id": True, "workspace": str(ws)}]},
            ),
            state_dir=state_dir,
        )
    with pytest.raises(ValueError, match="thread_id"):
        load_topics_config(
            _write_json(
                tmp_path / "bool_t.json", {"topics": [{"topic_id": "a", "thread_id": True, "workspace": str(ws)}]},
            ),
            state_dir=state_dir,
        )
    with pytest.raises(ValueError, match="max_review_rounds"):
        load_topics_config(
            _write_json(
                tmp_path / "bool_r.json",
                {"topics": [{"topic_id": "a", "workspace": str(ws), "max_review_rounds": True}]},
            ),
            state_dir=state_dir,
        )

    # Symlink config rejected (O_NOFOLLOW)
    real_cfg = _write_json(tmp_path / "real.json", {"topics": [{"topic_id": "ok", "workspace": str(ws)}]})
    sym_cfg = tmp_path / "sym.json"
    sym_cfg.symlink_to(real_cfg)
    with pytest.raises(PermissionError, match="symlink"):
        load_topics_config(sym_cfg, state_dir=state_dir)

    # Secret / denied workspace path rejected
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    with pytest.raises(ValueError, match="secret or denied"):
        load_topics_config(
            _write_json(tmp_path / "sec.json", {"topics": [{"topic_id": "sec", "workspace": str(ssh_dir)}]}),
            state_dir=state_dir,
        )
    denied_ws = tmp_path / "denied_ws"
    denied_ws.mkdir()
    with pytest.raises(ValueError, match="secret or denied"):
        load_topics_config(
            _write_json(tmp_path / "den.json", {"topics": [{"topic_id": "den", "workspace": str(denied_ws)}]}),
            state_dir=state_dir,
            deny_paths=(str(denied_ws),),
        )

    # Overlapping state_dir rejected
    with pytest.raises(ValueError, match="overlap state_dir"):
        load_topics_config(
            _write_json(tmp_path / "ov.json", {"topics": [{"topic_id": "ov", "workspace": str(state_dir)}]}),
            state_dir=state_dir,
        )


def test_topics_registry_resolution_priority(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    p_exact = TopicProfile(topic_id="exact", chat_id=-1001, thread_id=55, workspace=ws)
    p_wild_thread = TopicProfile(topic_id="wild_thread", chat_id=None, thread_id=55, workspace=ws)
    p_chat_def = TopicProfile(topic_id="chat_def", chat_id=-1001, thread_id=None, workspace=ws)
    p_global_def = TopicProfile(topic_id="global_def", chat_id=None, thread_id=None, workspace=ws)

    reg = TopicsRegistry([p_global_def, p_chat_def, p_wild_thread, p_exact])
    assert reg.resolve((-1001, 55)) is p_exact
    assert reg.resolve((-2002, 55)) is p_wild_thread
    assert reg.resolve((-1001, 99)) is p_chat_def
    assert reg.resolve((-1001, None)) is p_chat_def
    assert reg.resolve((-3003, 99)) is p_global_def
    assert reg.resolve((-3003, None)) is p_global_def
    assert len(reg.list_profiles()) == 4


def test_safe_context_file_io_and_state_write(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    # Non-existent returns None
    assert read_context_file_safe(ws / "MISSING.md", allowed_root=ws) is None

    # Regular file + max_bytes truncation
    agents = ws / "AGENTS.md"
    agents.write_text("A" * 500, encoding="utf-8")
    out = read_context_file_safe(agents, allowed_root=ws, max_bytes=100)
    assert out is not None
    assert out.startswith("A" * 100)
    assert out.endswith("\n...[truncated]")

    # Symlink file rejected (O_NOFOLLOW)
    secret_target = outside / "secret.txt"
    secret_target.write_text("TOP_SECRET", encoding="utf-8")
    sym_file = ws / "LINK.md"
    sym_file.symlink_to(secret_target)
    with pytest.raises(PermissionError):
        read_context_file_safe(sym_file, allowed_root=ws)

    # Symlink parent directory escape rejected
    sym_dir = ws / "sub"
    sym_dir.symlink_to(outside)
    with pytest.raises(PermissionError):
        read_context_file_safe(sym_dir / "secret.txt", allowed_root=ws)

    # FIFO / non-regular file rejected
    fifo_path = ws / "pipe.md"
    os.mkfifo(fifo_path)
    with pytest.raises(PermissionError):
        read_context_file_safe(fifo_path, allowed_root=ws)

    # Secret and denied paths rejected
    env_file = ws / ".env"
    env_file.write_text("SECRET=1", encoding="utf-8")
    with pytest.raises(PermissionError):
        read_context_file_safe(env_file, allowed_root=ws)
    denied_f = ws / "blocked.md"
    denied_f.write_text("nope", encoding="utf-8")
    with pytest.raises(PermissionError):
        read_context_file_safe(denied_f, allowed_root=ws, deny_paths=(str(denied_f),))

    # write_topic_state_safe: atomic 0o600, rejects escape & oversized content
    st_file = state_dir / "topics" / "alpha.STATE.md"
    write_topic_state_safe(st_file, "Current milestone: W3", state_dir=state_dir)
    assert st_file.read_text(encoding="utf-8") == "Current milestone: W3"
    assert stat.S_IMODE(os.stat(st_file).st_mode) == 0o600

    with pytest.raises(PermissionError):
        write_topic_state_safe(outside / "escape.STATE.md", "bad", state_dir=state_dir)
    with pytest.raises(ValueError, match="max_bytes"):
        write_topic_state_safe(st_file, "X" * 100, state_dir=state_dir, max_bytes=32)

    # build_topic_context_sections
    prof = TopicProfile(topic_id="alpha", workspace=ws)
    sections = build_topic_context_sections(prof, state_dir=state_dir)
    assert any("[Topic Instructions (AGENTS.md)]" in s for s in sections)
    assert any("[Topic State (STATE.md)]" in s and "Current milestone: W3" in s for s in sections)


async def test_workspace_lock_manager_concurrency_priority_and_cancel(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    mgr = WorkspaceLockManager()

    # 1. Multiple readers on same workspace run truly concurrently
    r1_in, r2_in, release_readers = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def _reader(ev: asyncio.Event) -> None:
        async with mgr.acquire(ws_a, readonly=True):
            ev.set()
            await release_readers.wait()

    t1 = asyncio.create_task(_reader(r1_in))
    t2 = asyncio.create_task(_reader(r2_in))
    await asyncio.wait_for(asyncio.gather(r1_in.wait(), r2_in.wait()), timeout=2.0)

    # 2. Queued writer blocks new reader (writer-preferring) AND waits for active readers
    writer_in = asyncio.Event()
    late_reader_in = asyncio.Event()
    order: list[str] = []

    async def _writer() -> None:
        async with mgr.acquire(ws_a, readonly=False):
            order.append("writer")
            writer_in.set()
            await asyncio.sleep(0.05)

    async def _late_reader() -> None:
        async with mgr.acquire(ws_a, readonly=True):
            order.append("late_reader")
            late_reader_in.set()

    tw = asyncio.create_task(_writer())
    await asyncio.sleep(0.02)
    tr_late = asyncio.create_task(_late_reader())
    await asyncio.sleep(0.02)
    assert not writer_in.is_set()
    assert not late_reader_in.is_set()

    release_readers.set()
    await asyncio.wait_for(asyncio.gather(t1, t2, tw, tr_late), timeout=3.0)
    assert order == ["writer", "late_reader"]
    assert mgr.active_keys() == ()

    # 3. Different workspaces run 100% concurrently even in RW mode
    a_in, b_in, go = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def _rw_ws(ws: Path, ev: asyncio.Event) -> None:
        async with mgr.acquire(ws, readonly=False):
            ev.set()
            await go.wait()

    ta = asyncio.create_task(_rw_ws(ws_a, a_in))
    tb = asyncio.create_task(_rw_ws(ws_b, b_in))
    await asyncio.wait_for(asyncio.gather(a_in.wait(), b_in.wait()), timeout=2.0)
    go.set()
    await asyncio.gather(ta, tb)
    assert mgr.active_keys() == ()

    # 4. Cancelling a waiting writer unblocks waiting readers and never leaks
    hold_r = asyncio.Event()
    r_hold_in = asyncio.Event()

    async def _holder() -> None:
        async with mgr.acquire(ws_a, readonly=True):
            r_hold_in.set()
            await hold_r.wait()

    th = asyncio.create_task(_holder())
    await r_hold_in.wait()

    async def _cancelled_writer() -> None:
        async with mgr.acquire(ws_a, readonly=False):
            await asyncio.sleep(10)

    tw_cancel = asyncio.create_task(_cancelled_writer())
    await asyncio.sleep(0.02)
    r_after_cancel_in = asyncio.Event()

    async def _reader_behind_writer() -> None:
        async with mgr.acquire(ws_a, readonly=True):
            r_after_cancel_in.set()

    tr_behind = asyncio.create_task(_reader_behind_writer())
    await asyncio.sleep(0.02)
    assert not r_after_cancel_in.is_set()

    tw_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await tw_cancel
    # Reader behind cancelled writer must now proceed immediately even while holder still holds RO
    await asyncio.wait_for(r_after_cancel_in.wait(), timeout=2.0)
    hold_r.set()
    await asyncio.gather(th, tr_behind)
    assert mgr.active_keys() == ()


@NEEDS_BWRAP
async def test_telegram_topics_isolation_concurrency_ceilings_and_context(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_c = tmp_path / "ws_c"
    for d in (ws_a, ws_b, ws_c):
        d.mkdir()
    (ws_a / "AGENTS.md").write_text("TOPIC_A_INSTRUCTIONS_MARKER", encoding="utf-8")
    (ws_b / "AGENTS.md").write_text("TOPIC_B_INSTRUCTIONS_MARKER", encoding="utf-8")

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    topics_cfg = _write_json(
        tmp_path / "topics.json",
        {
            "topics": [
                {
                    "topic_id": "topic_a",
                    "chat_id": -100500,
                    "thread_id": 101,
                    "workspace": str(ws_a),
                    "memory_namespace": "tg:topic:alpha",
                    "readonly": False,
                    "allow_network": True,
                    "lock_workspace": True,
                },
                {
                    "topic_id": "topic_b",
                    "chat_id": -100500,
                    "thread_id": 202,
                    "workspace": str(ws_b),
                    "memory_namespace": "tg:topic:beta",
                    "readonly": True,
                    "allow_network": False,
                    "lock_workspace": False,
                },
            ],
        },
    )

    # CLI script that records prompt and sleeps briefly so we can verify true concurrency across topics
    log_dir = tmp_path / "cli_logs"
    log_dir.mkdir()
    fake_cli = _write_exec_script(
        tmp_path / "topic_cli.py",
        "import json, pathlib, sys, time\n"
        f"LOG_DIR = pathlib.Path({str(log_dir)!r})\n"
        "payload = json.loads(sys.stdin.read())\n"
        "msgs = payload.get('messages', [])\n"
        "user_txt = next((m.get('content', '') for m in reversed(msgs) if m.get('role') == 'user'), '')\n"
        "tag = 'A' if 'RUN_A' in user_txt else ('B' if 'RUN_B' in user_txt else 'X')\n"
        "if 'SLEEP_CONCUR' in user_txt:\n"
        "    (LOG_DIR / f'{tag}.start').write_text(str(time.monotonic()), encoding='utf-8')\n"
        "    time.sleep(0.35)\n"
        "    (LOG_DIR / f'{tag}.end').write_text(str(time.monotonic()), encoding='utf-8')\n"
        "has_agents = 'TOPIC_A_INSTRUCTIONS_MARKER' in user_txt or 'TOPIC_B_INSTRUCTIONS_MARKER' in user_txt\n"
        "has_state = 'ALPHA_STATE_MARKER' in user_txt\n"
        "resp = {'content': f'OK:{tag}:agents={has_agents}:state={has_state}', 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )

    token = "888999:TOPICS_INTEGRATION_TOKEN"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws_c,
            state_dir=state_dir,
            backend="cli-custom",
            cli_bin=str(fake_cli),
            readonly=False,
            allow_network=True,
            stop_gate=False,
            api_base=srv.base_url,
            poll_timeout_sec=1,
            topics_config=topics_cfg,
        )
        async with TelegramChannelBot(cfg) as bot:
            # 1. /topic & /state commands
            await bot.handle_update(_mk_update(1, user_id=1001, chat_id=-100500, text="/topic", thread_id=101))
            await bot.handle_update(
                _mk_update(2, user_id=1001, chat_id=-100500, text="/state ALPHA_STATE_MARKER", thread_id=101),
            )
            await bot.handle_update(_mk_update(3, user_id=1001, chat_id=-100500, text="/state", thread_id=101))

            # 2. Isolated memory namespaces
            await bot.handle_update(
                _mk_update(4, user_id=1001, chat_id=-100500, text="/remember secret_k = ONLY_IN_A", thread_id=101),
            )
            await bot.handle_update(
                _mk_update(5, user_id=1001, chat_id=-100500, text="/memory secret_k", thread_id=101),
            )
            await bot.handle_update(
                _mk_update(6, user_id=1001, chat_id=-100500, text="/memory secret_k", thread_id=202),
            )

            # 3. Permission ceilings enforced per topic
            await bot.handle_update(_mk_update(7, user_id=1001, chat_id=-100500, text="/rw", thread_id=202))
            await bot.handle_update(_mk_update(8, user_id=1001, chat_id=-100500, text="/net on", thread_id=202))
            await bot.handle_update(_mk_update(9, user_id=1001, chat_id=-100500, text=f"/cd {ws_c}", thread_id=101))

            msgs = srv.sent_messages()
            assert "topic: topic_a" in msgs[0]["text"]
            assert "Updated topic state (topic_a)" in msgs[1]["text"]
            assert "ALPHA_STATE_MARKER" in msgs[2]["text"]
            assert "ONLY_IN_A" in msgs[4]["text"]
            assert "No TRUSTED memories" in msgs[5]["text"]
            assert "Rejected /rw" in msgs[6]["text"]
            assert "Rejected /net on" in msgs[7]["text"]
            assert "Rejected /cd: workspace is locked" in msgs[8]["text"]

            # 4. Concurrent execution across two forum topics on different workspaces + context injection
            await bot.handle_update(
                _mk_update(10, user_id=1001, chat_id=-100500, text="RUN_A SLEEP_CONCUR", thread_id=101),
                background_text=True,
            )
            await bot.handle_update(
                _mk_update(11, user_id=1001, chat_id=-100500, text="RUN_B SLEEP_CONCUR", thread_id=202),
                background_text=True,
            )
            m_a = await _wait_for_msg(srv, lambda m: "OK:A:" in m["text"], timeout=15.0)
            m_b = await _wait_for_msg(srv, lambda m: "OK:B:" in m["text"], timeout=15.0)
            assert m_a["message_thread_id"] == 101
            assert m_b["message_thread_id"] == 202
            assert "agents=True:state=True" in m_a["text"]
            assert "agents=True:state=False" in m_b["text"]
            # Verify true temporal overlap!
            a_start = float((log_dir / "A.start").read_text(encoding="utf-8"))
            a_end = float((log_dir / "A.end").read_text(encoding="utf-8"))
            b_start = float((log_dir / "B.start").read_text(encoding="utf-8"))
            b_end = float((log_dir / "B.end").read_text(encoding="utf-8"))
            assert min(a_end, b_end) > max(a_start, b_start)
    finally:
        srv.close()


@NEEDS_BWRAP
async def test_telegram_topics_isolated_approvals_and_cancel(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    ws_b.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    topics_cfg = _write_json(
        tmp_path / "topics.json",
        {
            "topics": [
                {"topic_id": "ta", "chat_id": -100777, "thread_id": 101, "workspace": str(ws_a)},
                {"topic_id": "tb", "chat_id": -100777, "thread_id": 202, "workspace": str(ws_b)},
            ],
        },
    )
    fake_cli = _write_exec_script(
        tmp_path / "approve_cli.py",
        "import json, sys\n"
        f"PY_BIN = {sys.executable!r}\n"
        "payload = json.loads(sys.stdin.read())\n"
        "msgs = payload.get('messages', [])\n"
        "tool_msgs = [m for m in msgs if m.get('role') == 'tool']\n"
        "if not tool_msgs:\n"
        "    args = {'plugin_id': 'host', 'tool_name': 'host.exec_cmd',\n"
        "            'args': {'argv': [PY_BIN, '-c', 'print(\"APPROVED_OK\")']}}\n"
        "    resp = {'content': 'need approval', 'tool_calls': [\n"
        "        {'id': 'tc1', 'name': 'call_plugin_tool', 'arguments': args},\n"
        "    ]}\n"
        "else:\n"
        "    resp = {'content': 'FINAL:' + str(tool_msgs[-1].get('content', '')), 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )

    token = "777666:TOPIC_APPROVAL_TOKEN"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws_a,
            state_dir=state_dir,
            backend="cli-custom",
            cli_bin=str(fake_cli),
            enable_host_ops=True,
            stop_gate=False,
            api_base=srv.base_url,
            poll_timeout_sec=1,
            approval_timeout_sec=20.0,
            topics_config=topics_cfg,
        )
        async with TelegramChannelBot(cfg) as bot:
            await bot.handle_update(
                _mk_update(1, user_id=1001, chat_id=-100777, text="run host op", thread_id=101),
                background_text=True,
            )
            prompt_msg = await _wait_for_msg(srv, lambda m: "/approve " in m["text"], timeout=10.0)
            assert prompt_msg["message_thread_id"] == 101
            m_req = re.search(r"/approve\s+([0-9a-f]+)", prompt_msg["text"])
            assert m_req is not None
            req_id = m_req.group(1)

            # Cross-topic /approve from thread 202 MUST be rejected!
            await bot.handle_update(
                _mk_update(2, user_id=1001, chat_id=-100777, text=f"/approve {req_id}", thread_id=202),
            )
            rej = await _wait_for_msg(srv, lambda m: "Rejected:" in m["text"], timeout=5.0)
            assert rej["message_thread_id"] == 202

            # Cross-topic /cancel from thread 202 MUST NOT cancel thread 101!
            await bot.handle_update(_mk_update(3, user_id=1001, chat_id=-100777, text="/cancel", thread_id=202))
            no_act = await _wait_for_msg(srv, lambda m: "No active run" in m["text"], timeout=5.0)
            assert no_act["message_thread_id"] == 202

            # Same-topic /approve from thread 101 succeeds!
            await bot.handle_update(
                _mk_update(4, user_id=1001, chat_id=-100777, text=f"/approve {req_id}", thread_id=101),
            )
            done = await _wait_for_msg(srv, lambda m: "APPROVED_OK" in m["text"], timeout=15.0)
            assert done["message_thread_id"] == 101
    finally:
        srv.close()


def test_load_topics_config_rejects_duplicate_json_keys_and_relative_state_md(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()

    # (a) Duplicate JSON keys rejected
    dup_cfg = tmp_path / "dup_topics.json"
    dup_cfg.write_text(
        '{"topics": [{"topic_id": "t1", "topic_id": "t2", "workspace": ' + json.dumps(str(ws)) + "}]}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_topics_config(dup_cfg, state_dir=state_dir)

    # (b) Relative state_md rejected fail-closed
    with pytest.raises(ValueError, match="absolute path"):
        TopicProfile(topic_id="rel_st", workspace=ws, state_md=Path("relative/STATE.md"))

    rel_cfg = _write_json(
        tmp_path / "rel_state.json",
        {"topics": [{"topic_id": "rel_st", "workspace": str(ws), "state_md": "relative/STATE.md"}]},
    )
    with pytest.raises(ValueError, match="absolute path"):
        load_topics_config(rel_cfg, state_dir=state_dir)


async def test_per_topic_effort_uses_distinct_shared_acp_backends_and_closes_all(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    fake_acp = _write_exec_script(tmp_path / "fake_acp.py", "import sys\nsys.exit(0)\n")
    topics_cfg = _write_json(
        tmp_path / "topics_eff.json",
        {
            "topics": [
                {"topic_id": "low_t", "chat_id": -1001, "thread_id": 10, "workspace": str(ws), "effort": "low"},
                {"topic_id": "high_t", "chat_id": -1001, "thread_id": 20, "workspace": str(ws), "effort": "high"},
            ],
        },
    )
    cfg = TelegramConfig(
        bot_token="123456:EFFORT_TEST_TOKEN",
        allowed_user_ids=frozenset({1001}),
        workspace=ws,
        state_dir=state_dir,
        backend="acp-agy",
        cli_bin=str(fake_acp),
        effort="low",
        stop_gate=False,
        topics_config=topics_cfg,
    )
    bot = TelegramChannelBot(cfg)
    await bot.start()
    b_low = bot._get_shared_backend("low")
    b_high = bot._get_shared_backend("high")
    b_low2 = bot._get_shared_backend("low")
    assert b_low is not None and b_high is not None
    assert b_low is b_low2
    assert b_low is not b_high
    assert b_low._effort == "low"
    assert b_high._effort == "high"
    assert set(bot._shared_backends.keys()) == {"low", "high"}

    closed_efforts: list[str] = []
    orig_low_close = b_low.close
    orig_high_close = b_high.close

    async def _track_low() -> None:
        closed_efforts.append("low")
        await orig_low_close()

    async def _track_high() -> None:
        closed_efforts.append("high")
        await orig_high_close()

    b_low.close = _track_low  # type: ignore[method-assign]
    b_high.close = _track_high  # type: ignore[method-assign]
    await bot.close()
    assert set(closed_efforts) == {"low", "high"}
    assert bot._shared_backends == {}


@NEEDS_BWRAP
async def test_non_control_command_does_not_block_poll_once_during_active_task(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    topics_cfg = _write_json(
        tmp_path / "topics_busy.json",
        {"topics": [{"topic_id": "busy_t", "chat_id": -100888, "thread_id": 101, "workspace": str(ws)}]},
    )
    fake_cli = _write_exec_script(
        tmp_path / "busy_approve_cli.py",
        "import json, sys\n"
        f"PY_BIN = {sys.executable!r}\n"
        "payload = json.loads(sys.stdin.read())\n"
        "msgs = payload.get('messages', [])\n"
        "tool_msgs = [m for m in msgs if m.get('role') == 'tool']\n"
        "if not tool_msgs:\n"
        "    args = {'plugin_id': 'host', 'tool_name': 'host.exec_cmd',\n"
        "            'args': {'argv': [PY_BIN, '-c', 'print(\"UNBLOCKED_APPROVE_OK\")']}}\n"
        "    resp = {'content': 'need approval', 'tool_calls': [\n"
        "        {'id': 'tc1', 'name': 'call_plugin_tool', 'arguments': args},\n"
        "    ]}\n"
        "else:\n"
        "    resp = {'content': 'FINAL:' + str(tool_msgs[-1].get('content', '')), 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )
    token = "555444:NONBLOCK_POLL_TOKEN"
    srv = _LocalTelegramServer(token)
    try:
        cfg = TelegramConfig(
            bot_token=token,
            allowed_user_ids=frozenset({1001}),
            workspace=ws,
            state_dir=state_dir,
            backend="cli-custom",
            cli_bin=str(fake_cli),
            enable_host_ops=True,
            stop_gate=False,
            api_base=srv.base_url,
            poll_timeout_sec=1,
            approval_timeout_sec=15.0,
            topics_config=topics_cfg,
        )
        async with TelegramChannelBot(cfg) as bot:
            with srv._lock:
                srv.pending_updates.append(_mk_update(1, user_id=1001, chat_id=-100888, text="run op", thread_id=101))
            await bot.poll_once(background_text=True)
            prompt_msg = await _wait_for_msg(srv, lambda m: "/approve " in m["text"], timeout=10.0)
            m_req = re.search(r"/approve\s+([0-9a-f]+)", prompt_msg["text"])
            assert m_req is not None
            req_id = m_req.group(1)

            # Enqueue non-control command /state followed by /approve in the same poll_once batch
            with srv._lock:
                srv.pending_updates.append(_mk_update(2, user_id=1001, chat_id=-100888, text="/state", thread_id=101))
                srv.pending_updates.append(
                    _mk_update(3, user_id=1001, chat_id=-100888, text=f"/approve {req_id}", thread_id=101),
                )
            processed = await asyncio.wait_for(bot.poll_once(background_text=True), timeout=3.0)
            assert processed == 2

            busy_msg = await _wait_for_msg(srv, lambda m: "already running" in m["text"], timeout=3.0)
            assert busy_msg["message_thread_id"] == 101
            done_msg = await _wait_for_msg(srv, lambda m: "UNBLOCKED_APPROVE_OK" in m["text"], timeout=15.0)
            assert done_msg["message_thread_id"] == 101
    finally:
        srv.close()

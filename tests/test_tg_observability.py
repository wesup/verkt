"""Tests for Telegram /cost and /metrics observability command wiring (real SQLite, 0 mocks)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from verkt.aci.stop_gate import AstStopGate
from verkt.memory.dream import DreamConsolidator
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt_plugins.channel_telegram import TelegramChannelBot
from verkt_plugins.tg_approvals import ApprovalTaskManager
from verkt_plugins.tg_commands import CommandContext, handle_command
from verkt_plugins.tg_config import CONTROL_CMDS, SessionKey, TelegramConfig

SCHEMA_SQL = Path(__file__).resolve().parents[1] / "docs" / "schema.sql"


async def _init_db(tmp_path: Path) -> SqliteEngine:
    db = SqliteEngine(tmp_path / "tg_obs.db")
    sql = SCHEMA_SQL.read_text(encoding="utf-8")
    await db.run_read(lambda c: c.executescript(sql))
    return db


async def _seed_run(
    db: SqliteEngine,
    *,
    session_id: str,
    run_id: str,
    phase: str,
    started_at_ms: int,
    error_code: str | None = None,
) -> None:
    def _op(c: sqlite3.Connection) -> None:
        c.execute(
            "INSERT OR IGNORE INTO sessions(session_id,lane_key,channel_id,workspace_root,"
            "model_profile,status,compaction_epoch,turn_count,created_at_ms,updated_at_ms) "
            "VALUES (?,?,?,'/tmp/ws','frontier','ACTIVE',0,0,?,?)",
            (session_id, f"lane:{session_id}", "tg:100", started_at_ms, started_at_ms),
        )
        c.execute(
            "INSERT INTO runs(run_id,root_run_id,parent_run_id,session_id,role,grant_json,"
            "grant_sha256,phase,taint_level,budget_usd_limit,budget_tokens_limit,max_steps,"
            "started_at_ms,error_code) VALUES (?,?,NULL,?,'primary','{}','sha',?,'TRUSTED_USER',10.0,100000,20,?,?)",
            (run_id, run_id, session_id, phase, started_at_ms, error_code),
        )

    await db.run_write(_op)


async def _seed_call(
    db: SqliteEngine,
    *,
    call_id: str,
    run_id: str,
    session_id: str,
    provider_id: str,
    model_id: str,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: int,
    created_at_ms: int,
) -> None:
    await db.run_write(
        lambda c: c.execute(
            "INSERT INTO llm_calls(call_id,run_id,root_run_id,session_id,purpose,provider_id,"
            "model_id,prefix_hash,prefix_broken,input_tokens,cached_input_tokens,"
            "cache_write_tokens,output_tokens,cost_usd,latency_ms,created_at_ms) "
            "VALUES (?,?,?,?,'main_loop',?,?,'ph',0,?,?,0,?,?,?,?)",
            (
                call_id,
                run_id,
                run_id,
                session_id,
                provider_id,
                model_id,
                input_tokens,
                cached_input_tokens,
                output_tokens,
                cost_usd,
                latency_ms,
                created_at_ms,
            ),
        )
    )


def _make_ctx(
    tmp_path: Path,
    *,
    db: SqliteEngine | None,
    session_ids: OrderedDict[SessionKey, str] | None = None,
) -> CommandContext:
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    ws.mkdir(exist_ok=True)
    st.mkdir(exist_ok=True)
    cfg = TelegramConfig(
        bot_token="123456:TESTTOKEN",
        allowed_user_ids=frozenset({42}),
        workspace=ws,
        state_dir=st,
    )
    mem_db = db if db is not None else SqliteEngine(tmp_path / "mem_only.db")

    async def _noop_save(_skey: SessionKey) -> None:
        return None

    return CommandContext(
        cfg=cfg,
        memory=BitemporalMemoryStore(mem_db),
        dream=DreamConsolidator(mem_db),
        gate=AstStopGate(),
        approvals=ApprovalTaskManager(),
        topics=None,
        history=OrderedDict(),
        session_ids=session_ids if session_ids is not None else OrderedDict(),
        ro_override=OrderedDict(),
        ws_override=OrderedDict(),
        net_override=OrderedDict(),
        save_channel_state=_noop_save,
        topic=None,
        ns="telegram",
        ro=False,
        ro_ceiling=False,
        ws=ws,
        net_on=False,
        net_ceiling=False,
        host_ops_on=False,
        ext_count=0,
        db=db,
    )


def test_control_cmds_contains_cost_and_metrics() -> None:
    assert "/cost" in CONTROL_CMDS
    assert "/metrics" in CONTROL_CMDS


@pytest.mark.asyncio
async def test_tg_commands_cost_and_metrics_real_sqlite(tmp_path: Path) -> None:
    db = await _init_db(tmp_path)
    try:
        now_ms = int(time.time() * 1000)
        await _seed_run(db, session_id="s-active", run_id="r-1", phase="COMPLETED", started_at_ms=now_ms - 60_000)
        await _seed_run(
            db,
            session_id="s-active",
            run_id="r-2",
            phase="FAILED",
            started_at_ms=now_ms - 30_000,
            error_code="STOP_GATE_REJECTED",
        )
        await _seed_run(db, session_id="s-other", run_id="r-3", phase="COMPLETED", started_at_ms=now_ms - 10_000)

        await _seed_call(
            db,
            call_id="c-1",
            run_id="r-1",
            session_id="s-active",
            provider_id="google",
            model_id="gemini-2.5-pro",
            input_tokens=1000,
            cached_input_tokens=500,
            output_tokens=200,
            cost_usd=0.015,
            latency_ms=400,
            created_at_ms=now_ms - 55_000,
        )
        await _seed_call(
            db,
            call_id="c-2",
            run_id="r-2",
            session_id="s-active",
            provider_id="anthropic",
            model_id="claude-sonnet",
            input_tokens=1000,
            cached_input_tokens=500,
            output_tokens=100,
            cost_usd=0.025,
            latency_ms=1000,
            created_at_ms=now_ms - 25_000,
        )
        await _seed_call(
            db,
            call_id="c-3",
            run_id="r-3",
            session_id="s-other",
            provider_id="google",
            model_id="gemini-2.5-flash",
            input_tokens=500,
            cached_input_tokens=0,
            output_tokens=50,
            cost_usd=0.500,
            latency_ms=200,
            created_at_ms=now_ms - 5_000,
        )

        skey: SessionKey = (100, None)
        ctx = _make_ctx(tmp_path, db=db, session_ids=OrderedDict({skey: "s-active"}))

        cost_reply = await handle_command(ctx, "/cost", "24h", uid=42, chat_id=100, skey=skey)
        assert "Cost (24h): $0.0400 (2 calls)" in cost_reply
        assert "KV cache hit: 50.0%" in cost_reply
        assert "claude-sonnet" in cost_reply
        assert "gemini-2.5-pro" in cost_reply
        assert "gemini-2.5-flash" not in cost_reply

        metrics_reply = await handle_command(ctx, "/metrics", "24h", uid=42, chat_id=100, skey=skey)
        assert "Metrics (24h):" in metrics_reply
        assert "Runs: 1/2 completed" in metrics_reply
        assert "Rework rate: 50.0% (1/2)" in metrics_reply
        assert "KV cache hit: 50.0%" in metrics_reply
        assert "Cost: $0.0400 (2 calls)" in metrics_reply

        bad_arg_reply = await handle_command(ctx, "/cost", "invalid", uid=42, chat_id=100, skey=skey)
        assert bad_arg_reply == "Usage: /cost [24h|7d|all]"

        # Unregistered skey -> session_id=None -> aggregates across all sessions
        all_cost_reply = await handle_command(ctx, "/cost", "all", uid=42, chat_id=999, skey=(999, None))
        assert "Cost (all): $0.5400 (3 calls)" in all_cost_reply

        help_reply = await handle_command(ctx, "/help", "", uid=42, chat_id=100, skey=skey)
        assert "/cost" in help_reply
        assert "/metrics" in help_reply
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_tg_commands_observability_when_db_none(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, db=None)
    skey: SessionKey = (100, None)
    cost_reply = await handle_command(ctx, "/cost", "", uid=42, chat_id=100, skey=skey)
    metrics_reply = await handle_command(ctx, "/metrics", "", uid=42, chat_id=100, skey=skey)
    assert "Observability unavailable" in cost_reply
    assert "Observability unavailable" in metrics_reply


class _MiniTgServer:
    """Minimal local HTTP server capturing Telegram sendMessage calls."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.sent: list[dict[str, Any]] = []
        parent = self

        class _H(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload: dict[str, Any] = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == f"/bot{parent.token}/sendMessage":
                    parent.sent.append(payload)
                body = json.dumps({"ok": True, "result": {"message_id": len(parent.sent)}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._th = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._th.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


@pytest.mark.asyncio
async def test_channel_telegram_e2e_cost_and_metrics_wiring(tmp_path: Path) -> None:
    token = "999999:LOCALTEST"
    srv = _MiniTgServer(token)
    ws = tmp_path / "ws"
    st = tmp_path / "state"
    ws.mkdir()
    st.mkdir()
    cfg = TelegramConfig(
        bot_token=token,
        allowed_user_ids=frozenset({7}),
        workspace=ws,
        state_dir=st,
        api_base=srv.base_url,
        enable_bg_jobs=False,
    )
    try:
        async with TelegramChannelBot(cfg) as bot:
            now_ms = int(time.time() * 1000)
            seed_db = SqliteEngine(st / "verkt.db")
            try:
                await _seed_run(seed_db, session_id="tg-e2e", run_id="r-e2e", phase="COMPLETED", started_at_ms=now_ms)
                await _seed_call(
                    seed_db,
                    call_id="c-e2e",
                    run_id="r-e2e",
                    session_id="tg-e2e",
                    provider_id="google",
                    model_id="gemini-2.5-pro",
                    input_tokens=400,
                    cached_input_tokens=200,
                    output_tokens=100,
                    cost_usd=0.0123,
                    latency_ms=350,
                    created_at_ms=now_ms,
                )
            finally:
                await seed_db.close()
            await bot.handle_update({"message": {"chat": {"id": 55}, "from": {"id": 7}, "text": "/cost all"}})
            await bot.handle_update({"message": {"chat": {"id": 55}, "from": {"id": 7}, "text": "/metrics all"}})
        assert len(srv.sent) == 2
        assert "Cost (all): $0.0123 (1 calls)" in srv.sent[0]["text"]
        assert "Metrics (all):" in srv.sent[1]["text"]
        assert "Runs: 1/1 completed" in srv.sent[1]["text"]
    finally:
        srv.close()

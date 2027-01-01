"""Tests for plugins/verkt_plugins/observability.py (real SQLite + JSONL spans)."""

from __future__ import annotations

import json
import sqlite3
import stat
from pathlib import Path

import pytest

from verkt.storage.engine import SqliteEngine
from verkt_plugins.observability import (
    JsonlSpanTracer,
    aggregate_metrics,
    format_cost_report,
    format_metrics_report,
    handle_observability_cmd,
)

SCHEMA_SQL = Path(__file__).resolve().parents[1] / "docs" / "schema.sql"


async def _init_db(tmp_path: Path) -> SqliteEngine:
    db = SqliteEngine(tmp_path / "obs.db")
    sql = SCHEMA_SQL.read_text(encoding="utf-8")
    await db.run_read(lambda c: c.executescript(sql))
    return db


async def _seed_session_and_run(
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
            (session_id, f"lane:{session_id}", "tg:1", started_at_ms, started_at_ms),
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


def test_jsonl_span_tracer_perms_and_redaction(tmp_path: Path) -> None:
    spans_file = tmp_path / "telemetry" / "spans.jsonl"
    tracer = JsonlSpanTracer(spans_file, extra_secrets=("super-secret-custom-token",))

    secret_ant = "sk-ant-api03-1234567890abcdefghijklmnop"
    secret_gh = "ghp_1234567890abcdefghijklmnopqrstuv"

    rec = tracer.record(
        name=f"call_llm {secret_ant}",
        start_ms=1000,
        end_ms=1250,
        trace_id="t" * 32,
        attrs={
            "prompt": f"Use token {secret_ant} and {secret_gh}",
            "nested": [{"custom": "prefix super-secret-custom-token suffix"}],
            "count": 3,
        },
    )
    assert rec.duration_ms == 250
    assert rec.status == "OK"

    with tracer.span("ok_span", trace_id="t" * 32, parent_span_id=rec.span_id) as attrs:
        attrs["step"] = 1

    with pytest.raises(RuntimeError, match="boom"), tracer.span("err_span", trace_id="t" * 32):
        raise RuntimeError(f"boom with {secret_gh}")

    mode = stat.S_IMODE(spans_file.stat().st_mode)
    assert mode == 0o600

    raw = spans_file.read_text(encoding="utf-8")
    assert secret_ant not in raw
    assert secret_gh not in raw
    assert "super-secret-custom-token" not in raw

    lines = [json.loads(line) for line in raw.splitlines()]
    assert len(lines) == 3
    assert lines[0]["trace_id"] == "t" * 32
    assert "[REDACTED]" in lines[0]["name"]
    assert "[REDACTED]" in lines[0]["attrs"]["prompt"]
    assert "[REDACTED]" in lines[0]["attrs"]["nested"][0]["custom"]
    assert lines[1]["status"] == "OK"
    assert lines[1]["parent_span_id"] == rec.span_id
    assert lines[2]["status"] == "ERROR"
    assert lines[2]["attrs"]["error_type"] == "RuntimeError"
    assert "[REDACTED]" in lines[2]["attrs"]["error_message"]


def test_jsonl_span_tracer_fail_closed_validation(tmp_path: Path) -> None:
    target = tmp_path / "real.jsonl"
    target.write_text("", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(target)

    with pytest.raises(ValueError, match="symlink"):
        JsonlSpanTracer(link)

    tracer = JsonlSpanTracer(tmp_path / "ok.jsonl")
    with pytest.raises(ValueError):
        tracer.record(name="  ", start_ms=10, end_ms=20)
    with pytest.raises(ValueError):
        tracer.record(name="bad_time", start_ms=20, end_ms=10)
    with pytest.raises(ValueError):
        tracer.record(name="bad_bool", start_ms=True, end_ms=20)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tracer.record(name="bad_nan", start_ms=10, end_ms=20, attrs={"x": float("nan")})
    with pytest.raises(ValueError):
        tracer.record(name="bad_status", start_ms=10, end_ms=20, status="WARN")


async def test_aggregate_metrics_and_commands(tmp_path: Path) -> None:
    db = await _init_db(tmp_path)
    try:
        now_ms = 1_800_000_000_000
        h1 = now_ms - 3_600_000
        d3 = now_ms - 3 * 86_400_000

        # 3 runs inside 24h: 1 clean completed, 1 review rejected, 1 completed with tool retry
        await _seed_session_and_run(db, session_id="s1", run_id="r1", phase="COMPLETED", started_at_ms=h1)
        await _seed_session_and_run(
            db, session_id="s1", run_id="r2", phase="FAILED", started_at_ms=h1, error_code="REVIEW_REJECTED"
        )
        await _seed_session_and_run(db, session_id="s1", run_id="r3", phase="COMPLETED", started_at_ms=h1)
        await db.run_write(
            lambda c: c.execute(
                "INSERT INTO tool_intents(intent_id,run_id,step_idx,tool_call_id,tool_name,"
                "args_canonical_json,idempotency_key,attempt,risk_tier,taint_at_call,decision,"
                "decision_reason,status,created_at_ms,updated_at_ms) "
                "VALUES ('i1','r3',0,'tc1','file','{}','idem1',2,'RO','TRUSTED_USER','ALLOW','ok','COMPLETED',?,?)",
                (h1, h1),
            )
        )
        # 1 old run 3 days ago (outside 24h, inside 7d)
        await _seed_session_and_run(db, session_id="s2", run_id="r4", phase="COMPLETED", started_at_ms=d3)

        # Calls inside 24h
        await _seed_call(
            db,
            call_id="c1",
            run_id="r1",
            session_id="s1",
            provider_id="anthropic",
            model_id="claude-sonnet",
            input_tokens=1000,
            cached_input_tokens=600,
            output_tokens=200,
            cost_usd=0.05,
            latency_ms=100,
            created_at_ms=h1,
        )
        await _seed_call(
            db,
            call_id="c2",
            run_id="r2",
            session_id="s1",
            provider_id="anthropic",
            model_id="claude-sonnet",
            input_tokens=2000,
            cached_input_tokens=1200,
            output_tokens=300,
            cost_usd=0.10,
            latency_ms=200,
            created_at_ms=h1,
        )
        await _seed_call(
            db,
            call_id="c3",
            run_id="r3",
            session_id="s1",
            provider_id="openai",
            model_id="gpt-4o",
            input_tokens=1000,
            cached_input_tokens=200,
            output_tokens=100,
            cost_usd=0.02,
            latency_ms=500,
            created_at_ms=h1,
        )
        # Old call 3 days ago
        await _seed_call(
            db,
            call_id="c4",
            run_id="r4",
            session_id="s2",
            provider_id="openai",
            model_id="gpt-4o",
            input_tokens=4000,
            cached_input_tokens=0,
            output_tokens=400,
            cost_usd=0.25,
            latency_ms=1000,
            created_at_ms=d3,
        )

        s24 = await aggregate_metrics(db, window_hours=24, now_ms=now_ms)
        assert s24.total_runs == 3
        assert s24.completed_runs == 2
        assert s24.rework_runs == 2
        assert s24.rework_rate == pytest.approx(2 / 3)
        assert s24.total_calls == 3
        assert s24.input_tokens == 4000
        assert s24.cached_input_tokens == 2000
        assert s24.output_tokens == 600
        assert s24.kv_cache_hit_rate == pytest.approx(0.5)
        assert s24.total_cost_usd == pytest.approx(0.17)
        assert s24.latency_p50_ms == pytest.approx(200.0)
        assert s24.latency_p95_ms == pytest.approx(470.0)
        assert len(s24.by_model) == 2
        assert s24.by_model[0]["model_id"] == "claude-sonnet"
        assert s24.by_model[0]["cost_usd"] == pytest.approx(0.15)

        s7d = await aggregate_metrics(db, window_hours=168, now_ms=now_ms)
        assert s7d.total_runs == 4
        assert s7d.total_calls == 4
        assert s7d.total_cost_usd == pytest.approx(0.42)

        # Formatting & Telegram command handler
        cost_24 = await handle_observability_cmd("/cost", "", db, now_ms=now_ms)
        assert "Cost (24h): $0.1700" in cost_24
        assert "claude-sonnet" in cost_24

        cost_7d = await handle_observability_cmd("/cost", "7d", db, now_ms=now_ms)
        assert "Cost (7d): $0.4200" in cost_7d

        metrics_txt = await handle_observability_cmd("/metrics", "", db, now_ms=now_ms)
        assert "Metrics (24h):" in metrics_txt
        assert "Runs: 2/3 completed" in metrics_txt
        assert "KV cache hit: 50.0%" in metrics_txt
        assert "p50=200ms" in metrics_txt

        none_txt = await handle_observability_cmd("/cost", "", None)
        assert "unavailable" in none_txt.lower()

        bad_arg = await handle_observability_cmd("/metrics", "not-a-window", db, now_ms=now_ms)
        assert "Usage: /metrics" in bad_arg

        assert format_cost_report(s24) == cost_24
        assert format_metrics_report(s24) == metrics_txt

        with pytest.raises(ValueError):
            await aggregate_metrics(db, window_hours=True, now_ms=now_ms)  # type: ignore[arg-type]
    finally:
        await db.close()

"""OTel-compatible JSONL span tracer, SQLite metrics aggregator, and Telegram /cost & /metrics."""

from __future__ import annotations

import contextlib
import json
import math
import os
import secrets
import sqlite3
import stat
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from verkt.security.sanitizer import clean_cut_redact
from verkt.storage.engine import SqliteEngine

_INT64_MAX = (1 << 63) - 1
_VALID_SPAN_STATUSES = frozenset({"OK", "ERROR"})
_REWORK_ERROR_MARKERS = ("STOP_GATE", "REVIEW_REJECTED", "DOOM_LOOP", "REWORK", "RETRY")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _require_int(name: str, value: object, *, min_val: int = 0, max_val: int = _INT64_MAX) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_val or value > max_val:
        raise ValueError(f"{name} out of range [{min_val}, {max_val}]: {value}")
    return value


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    return value


def _require_db(db: object) -> SqliteEngine:
    if not isinstance(db, SqliteEngine):
        raise TypeError(f"db must be a SqliteEngine instance, got {type(db).__name__}")
    return db


def _redact_value(val: Any, extra_secrets: Sequence[str], *, _depth: int = 0) -> Any:
    if _depth > 8:
        return "[TRUNCATED_DEPTH]"
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float not allowed in span attrs: {val!r}")
        return val
    if isinstance(val, str):
        return clean_cut_redact(val, extra_secrets=extra_secrets)[0]
    if isinstance(val, Mapping):
        mapping = cast(Mapping[Any, Any], val)
        return {
            clean_cut_redact(str(k), extra_secrets=extra_secrets)[0]: _redact_value(
                v, extra_secrets, _depth=_depth + 1
            )
            for k, v in mapping.items()
        }
    if isinstance(val, (list, tuple)):
        seq = cast(Sequence[Any], val)
        return [_redact_value(item, extra_secrets, _depth=_depth + 1) for item in seq]
    return clean_cut_redact(str(val), extra_secrets=extra_secrets)[0]


@dataclass(frozen=True, slots=True)
class SpanRecord:
    """Single OTel-compatible span record serialized to JSONL."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_ms: int
    end_ms: int
    duration_ms: int
    status: str
    attrs: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id, "span_id": self.span_id, "parent_span_id": self.parent_span_id,
            "name": self.name, "start_ms": self.start_ms, "end_ms": self.end_ms,
            "duration_ms": self.duration_ms, "status": self.status, "attrs": dict(self.attrs),
        }


class JsonlSpanTracer:
    """Append-only JSONL span writer with 0o600 permissions and automatic secret redaction."""

    def __init__(self, path: str | Path, *, extra_secrets: Sequence[str] = ()) -> None:
        raw = str(path)
        if not raw.strip() or "\x00" in raw:
            raise ValueError(f"Invalid span trace path: {raw!r}")
        p = Path(path)
        if p.is_symlink() or p.is_dir():
            raise ValueError(f"Span trace path must not be a symlink or directory: {p}")
        self._path = p
        self._extra_secrets = tuple(s for s in extra_secrets if isinstance(cast(object, s), str) and s)

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self, *, name: str, start_ms: int, end_ms: int, status: str = "OK", trace_id: str | None = None,
        span_id: str | None = None, parent_span_id: str | None = None, attrs: Mapping[str, Any] | None = None,
    ) -> SpanRecord:
        clean_name = _require_nonempty_str("name", name)
        redacted_name, _ = clean_cut_redact(clean_name, extra_secrets=self._extra_secrets)
        s_ms = _require_int("start_ms", start_ms, min_val=1)
        e_ms = _require_int("end_ms", end_ms, min_val=s_ms)
        if status not in _VALID_SPAN_STATUSES:
            raise ValueError(f"Invalid span status: {status!r}")
        tid = secrets.token_hex(16) if trace_id is None else _require_nonempty_str("trace_id", trace_id)
        sid = secrets.token_hex(8) if span_id is None else _require_nonempty_str("span_id", span_id)
        pid = None if parent_span_id is None else _require_nonempty_str("parent_span_id", parent_span_id)
        clean_attrs: dict[str, Any] = {}
        if attrs is not None:
            if not isinstance(cast(object, attrs), Mapping):
                raise ValueError("attrs must be a mapping")
            clean_attrs = _redact_value(attrs, self._extra_secrets)
        rec = SpanRecord(
            trace_id=tid, span_id=sid, parent_span_id=pid, name=redacted_name,
            start_ms=s_ms, end_ms=e_ms, duration_ms=e_ms - s_ms, status=status, attrs=clean_attrs,
        )
        self._append_line(json.dumps(rec.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        return rec

    def _append_line(self, line: str) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.is_symlink():
            raise ValueError(f"Refusing to write to symlink span file: {self._path}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self._path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"Span trace path is not a regular file: {self._path}")
            os.fchmod(fd, 0o600)
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)

    @contextlib.contextmanager
    def span(
        self, name: str, *, trace_id: str | None = None, parent_span_id: str | None = None,
        attrs: Mapping[str, Any] | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        start_ms = _now_ms()
        span_attrs: dict[str, Any] = dict(attrs) if attrs is not None else {}
        status = "OK"
        try:
            yield span_attrs
        except BaseException as exc:
            status = "ERROR"
            span_attrs.setdefault("error_type", type(exc).__name__)
            span_attrs.setdefault("error_message", str(exc))
            raise
        finally:
            self.record(
                name=name, start_ms=start_ms, end_ms=max(start_ms, _now_ms()), status=status,
                trace_id=trace_id, parent_span_id=parent_span_id, attrs=span_attrs,
            )


@dataclass(frozen=True, slots=True)
class MetricsSummary:
    """Aggregated run, token, KV-cache, latency, and cost metrics."""

    window_hours: int
    total_runs: int
    completed_runs: int
    rework_runs: int
    rework_rate: float
    total_calls: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    kv_cache_hit_rate: float
    total_cost_usd: float
    latency_p50_ms: float
    latency_p95_ms: float
    by_model: tuple[dict[str, Any], ...]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo))


def _is_rework_error(error_code: object) -> bool:
    if not isinstance(error_code, str) or not error_code.strip():
        return False
    upper = error_code.upper()
    return any(marker in upper for marker in _REWORK_ERROR_MARKERS)


def _aggregate_sync(
    conn: sqlite3.Connection, *, window_hours: int, cutoff_ms: int | None, session_id: str | None,
) -> MetricsSummary:
    run_where: list[str] = []
    run_params: list[Any] = []
    if cutoff_ms is not None:
        run_where.append("typeof(r.started_at_ms) = 'integer' AND r.started_at_ms >= ?")
        run_params.append(cutoff_ms)
    if session_id is not None:
        run_where.append("r.session_id = ?")
        run_params.append(session_id)
    run_clause = f"WHERE {' AND '.join(run_where)}" if run_where else ""
    run_rows = conn.execute(
        f"SELECT r.run_id, r.phase, r.error_code, "  # noqa: S608
        f"EXISTS(SELECT 1 FROM tool_intents ti WHERE ti.run_id = r.run_id AND ti.attempt > 1) AS has_retry "
        f"FROM runs r {run_clause}",
        tuple(run_params),
    ).fetchall()

    total_runs = len(run_rows)
    completed_runs = sum(1 for r in run_rows if str(r["phase"]) == "COMPLETED")
    rework_runs = sum(1 for r in run_rows if bool(r["has_retry"]) or _is_rework_error(r["error_code"]))
    rework_rate = (rework_runs / total_runs) if total_runs > 0 else 0.0

    call_where: list[str] = []
    call_params: list[Any] = []
    if cutoff_ms is not None:
        call_where.append("typeof(created_at_ms) = 'integer' AND created_at_ms >= ?")
        call_params.append(cutoff_ms)
    if session_id is not None:
        call_where.append("session_id = ?")
        call_params.append(session_id)
    call_clause = f"WHERE {' AND '.join(call_where)}" if call_where else ""
    call_rows = conn.execute(
        f"SELECT provider_id, model_id, input_tokens, cached_input_tokens, "  # noqa: S608
        f"output_tokens, cost_usd, latency_ms FROM llm_calls {call_clause}",
        tuple(call_params),
    ).fetchall()

    input_tokens = cached_input_tokens = output_tokens = 0
    total_cost_usd = 0.0
    latencies: list[float] = []
    model_agg: dict[tuple[str, str], dict[str, Any]] = {}

    for row in call_rows:
        prov, mod = str(row["provider_id"]), str(row["model_id"])
        in_tok, cached_tok = int(row["input_tokens"]), int(row["cached_input_tokens"])
        out_tok, cost, lat = int(row["output_tokens"]), float(row["cost_usd"]), float(row["latency_ms"])
        input_tokens += in_tok
        cached_input_tokens += cached_tok
        output_tokens += out_tok
        total_cost_usd += cost
        latencies.append(lat)

        bucket = model_agg.setdefault(
            (prov, mod),
            {
                "provider_id": prov, "model_id": mod, "calls": 0,
                "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
            },
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += in_tok
        bucket["cached_input_tokens"] += cached_tok
        bucket["output_tokens"] += out_tok
        bucket["cost_usd"] += cost

    latencies.sort()
    by_model = tuple(
        sorted(model_agg.values(), key=lambda m: (-float(m["cost_usd"]), -int(m["calls"]), str(m["model_id"])))
    )
    return MetricsSummary(
        window_hours=window_hours, total_runs=total_runs, completed_runs=completed_runs,
        rework_runs=rework_runs, rework_rate=rework_rate, total_calls=len(call_rows),
        input_tokens=input_tokens, cached_input_tokens=cached_input_tokens, output_tokens=output_tokens,
        kv_cache_hit_rate=cached_input_tokens / max(1, input_tokens), total_cost_usd=total_cost_usd,
        latency_p50_ms=_percentile(latencies, 50.0), latency_p95_ms=_percentile(latencies, 95.0),
        by_model=by_model,
    )


async def aggregate_metrics(
    db: SqliteEngine, *, window_hours: int = 24, session_id: str | None = None, now_ms: int | None = None,
) -> MetricsSummary:
    """Aggregate LLM cost, token, KV-cache, latency, and run rework metrics from SQLite."""
    eng = _require_db(db)
    hours = _require_int("window_hours", window_hours, min_val=0, max_val=24 * 365 * 10)
    ts_ms = _now_ms() if now_ms is None else _require_int("now_ms", now_ms, min_val=1)
    sid = None if session_id is None else _require_nonempty_str("session_id", session_id)
    cutoff_ms = None if hours == 0 else max(0, ts_ms - hours * 3_600_000)
    return await eng.run_read(lambda c: _aggregate_sync(c, window_hours=hours, cutoff_ms=cutoff_ms, session_id=sid))


def _window_label(window_hours: int) -> str:
    if window_hours == 0:
        return "all"
    return f"{window_hours // 24}d" if (window_hours % 24 == 0 and window_hours >= 48) else f"{window_hours}h"


def format_cost_report(summary: MetricsSummary) -> str:
    """Format a concise mobile-friendly cost summary for Telegram."""
    win = _window_label(summary.window_hours)
    lines = [
        f"Cost ({win}): ${summary.total_cost_usd:.4f} ({summary.total_calls} calls)",
        f"Tokens: in={summary.input_tokens:,} · cached={summary.cached_input_tokens:,} · out={summary.output_tokens:,}",
        f"KV cache hit: {summary.kv_cache_hit_rate * 100:.1f}%",
    ]
    if summary.by_model:
        lines.append("By model:")
        for m in summary.by_model[:8]:
            lines.append(
                f"- {m['model_id']}: ${float(m['cost_usd']):.4f} "
                f"({int(m['calls'])} calls, in={int(m['input_tokens']):,}, out={int(m['output_tokens']):,})"
            )
    else:
        lines.append("No LLM calls recorded in window.")
    return "\n".join(lines)


def format_metrics_report(summary: MetricsSummary) -> str:
    """Format a concise mobile-friendly operational metrics report for Telegram."""
    win = _window_label(summary.window_hours)
    return "\n".join([
        f"Metrics ({win}):",
        f"Runs: {summary.completed_runs}/{summary.total_runs} completed",
        f"Rework rate: {summary.rework_rate * 100:.1f}% ({summary.rework_runs}/{summary.total_runs})",
        f"KV cache hit: {summary.kv_cache_hit_rate * 100:.1f}%",
        f"Latency: p50={summary.latency_p50_ms:.0f}ms · p95={summary.latency_p95_ms:.0f}ms",
        f"Cost: ${summary.total_cost_usd:.4f} ({summary.total_calls} calls)",
    ])


def _parse_window_arg(raw: str) -> int | None:
    win = raw.strip().lower()
    if not win or win == "24h":
        return 24
    if win == "7d":
        return 168
    if win == "all":
        return 0
    if len(win) >= 2 and win[-1] in ("h", "d") and win[:-1].isdigit():
        num = int(win[:-1])
        hours = num * 24 if win[-1] == "d" else num
        return hours if (num > 0 and hours <= 24 * 365 * 10) else None
    return None


async def handle_observability_cmd(
    cmd: str, args: str, db: SqliteEngine | None, *, session_id: str | None = None, now_ms: int | None = None,
) -> str:
    """Handle Telegram /cost [24h|7d|all] and /metrics [24h|7d|all] commands."""
    norm_cmd = cmd.strip().lower() if isinstance(cast(object, cmd), str) else ""
    if norm_cmd not in ("/cost", "/metrics"):
        return f"Unsupported observability command: {cmd}"
    if db is None:
        return "Observability unavailable: database is not configured."
    window_hours = _parse_window_arg(args if isinstance(cast(object, args), str) else "")
    if window_hours is None:
        return f"Usage: {norm_cmd} [24h|7d|all]"
    summary = await aggregate_metrics(db, window_hours=window_hours, session_id=session_id, now_ms=now_ms)
    return format_cost_report(summary) if norm_cmd == "/cost" else format_metrics_report(summary)

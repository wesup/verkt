"""Pure-stdlib 5-field UTC cron parser and SQLite-backed schedule store."""

from __future__ import annotations

import secrets
import sqlite3
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Literal

from verkt.storage.engine import SqliteEngine

__all__ = ["CronSpec", "ScheduleRecord", "ScheduleStore", "next_cron_run_ms", "parse_cron_expr"]

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_MAX_EPOCH_MS = 253_402_300_799_999  # 9999-12-31T23:59:59.999Z
_MAX_CRON_LEN = 256
_MAX_SEARCH_DAYS = 4 * 366

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS bg_schedules (
    schedule_id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    thread_id INTEGER NOT NULL DEFAULT 0,
    workspace TEXT NOT NULL,
    prompt TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('cron', 'once')),
    cron_expr TEXT,
    run_at_ms INTEGER CHECK (run_at_ms IS NULL OR run_at_ms > 0),
    quiet_mode INTEGER NOT NULL DEFAULT 0 CHECK (quiet_mode IN (0, 1)),
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    next_run_ms INTEGER NOT NULL CHECK (next_run_ms > 0),
    last_fired_slot INTEGER NOT NULL DEFAULT 0 CHECK (last_fired_slot >= 0),
    created_at_ms INTEGER NOT NULL CHECK (created_at_ms > 0)
) STRICT
"""
_CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_bg_schedules_due ON bg_schedules(enabled, next_run_ms ASC)"
_INSERT_SQL = (
    "INSERT INTO bg_schedules (schedule_id, chat_id, thread_id, workspace, prompt, kind, cron_expr, "
    "run_at_ms, quiet_mode, enabled, next_run_ms, last_fired_slot, created_at_ms) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_LIST_SQL = (
    "SELECT schedule_id, chat_id, thread_id, workspace, prompt, kind, cron_expr, run_at_ms, "
    "quiet_mode, enabled, next_run_ms, last_fired_slot, created_at_ms FROM bg_schedules "
    "WHERE (? IS NULL OR chat_id = ?) AND (? IS NULL OR thread_id = ?) "
    "ORDER BY next_run_ms ASC, created_at_ms ASC, schedule_id ASC"
)
_DUE_SQL = (
    "SELECT schedule_id, chat_id, thread_id, workspace, prompt, kind, cron_expr, run_at_ms, "
    "quiet_mode, enabled, next_run_ms, last_fired_slot, created_at_ms FROM bg_schedules "
    "WHERE enabled = 1 AND next_run_ms <= ? "
    "ORDER BY next_run_ms ASC, created_at_ms ASC, schedule_id ASC"
)


@dataclass(frozen=True)
class CronSpec:
    """Parsed 5-field UTC cron schedule."""

    expr: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days_of_month: frozenset[int]
    months: frozenset[int]
    days_of_week: frozenset[int]
    dom_wildcard: bool
    dow_wildcard: bool


@dataclass(frozen=True)
class ScheduleRecord:
    """Persistent background schedule row."""

    schedule_id: str
    chat_id: int
    thread_id: int
    workspace: str
    prompt: str
    kind: Literal["cron", "once"]
    cron_expr: str | None
    run_at_ms: int | None
    quiet_mode: bool
    enabled: bool
    next_run_ms: int
    last_fired_slot: int
    created_at_ms: int


def _req_str(name: str, val: object) -> str:
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    return val


def _req_bool(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _req_int(name: str, val: object, *, lo: int = _INT64_MIN, hi: int = _INT64_MAX) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {val!r}")
    return val


def _parse_uint(tok: str, lo: int, hi: int, name: str) -> int:
    if not tok or not tok.isascii() or not tok.isdigit():
        raise ValueError(f"Invalid {name} token: {tok!r}")
    val = int(tok)
    if val < lo or val > hi:
        raise ValueError(f"{name} value {val} out of bounds [{lo}, {hi}]")
    return val


def _parse_field(raw: str, lo: int, hi: int, name: str, *, map_sun: bool = False) -> frozenset[int]:
    if not raw or not raw.isascii():
        raise ValueError(f"Invalid {name} field: {raw!r}")
    values: set[int] = set()
    for part in raw.split(","):
        if not part:
            raise ValueError(f"Empty item in {name} field: {raw!r}")
        step = 1
        base = part
        if "/" in part:
            pieces = part.split("/")
            if len(pieces) != 2 or not pieces[0] or not pieces[1]:
                raise ValueError(f"Invalid step syntax in {name}: {part!r}")
            base, step_str = pieces
            if not step_str.isascii() or not step_str.isdigit():
                raise ValueError(f"Invalid step in {name}: {step_str!r}")
            step = int(step_str)
            if step <= 0:
                raise ValueError(f"Step must be > 0 in {name}: {part!r}")
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            bounds = base.split("-")
            if len(bounds) != 2 or not bounds[0] or not bounds[1]:
                raise ValueError(f"Invalid range in {name}: {part!r}")
            start, end = _parse_uint(bounds[0], lo, hi, name), _parse_uint(bounds[1], lo, hi, name)
            if start > end:
                raise ValueError(f"Inverted range in {name}: {part!r}")
        else:
            if "/" in part:
                raise ValueError(f"Step requires '*' or range in {name}: {part!r}")
            start = end = _parse_uint(base, lo, hi, name)
        for v in range(start, end + 1, step):
            values.add(0 if (map_sun and v == 7) else v)
    return frozenset(values)


def _req_expr_str(val: object) -> str:
    if not isinstance(val, str) or not val.isascii() or "\x00" in val:
        raise ValueError("Cron expression must be an ASCII string without NUL bytes")
    if len(val) > _MAX_CRON_LEN:
        raise ValueError(f"Cron expression exceeds {_MAX_CRON_LEN} characters")
    return val


def _req_engine(val: object) -> SqliteEngine:
    if not isinstance(val, SqliteEngine):
        raise TypeError(f"engine must be a SqliteEngine, got {type(val).__name__}")
    return val


def parse_cron_expr(expr: str) -> CronSpec:
    """Parse and strictly validate a 5-field ASCII UTC cron expression."""
    raw = _req_expr_str(expr)
    fields = raw.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Cron expression must have exactly 5 fields, got {len(fields)}")
    f_min, f_hour, f_dom, f_month, f_dow = fields
    return CronSpec(
        expr=" ".join(fields),
        minutes=_parse_field(f_min, 0, 59, "minute"),
        hours=_parse_field(f_hour, 0, 23, "hour"),
        days_of_month=_parse_field(f_dom, 1, 31, "dom"),
        months=_parse_field(f_month, 1, 12, "month"),
        days_of_week=_parse_field(f_dow, 0, 7, "dow", map_sun=True),
        dom_wildcard=(f_dom == "*"),
        dow_wildcard=(f_dow == "*"),
    )


def _day_matches(spec: CronSpec, dt: datetime) -> bool:
    cron_dow = (dt.weekday() + 1) % 7
    dom_ok, dow_ok = dt.day in spec.days_of_month, cron_dow in spec.days_of_week
    if spec.dom_wildcard and spec.dow_wildcard:
        return True
    if spec.dom_wildcard:
        return dow_ok
    if spec.dow_wildcard:
        return dom_ok
    return dom_ok or dow_ok


def next_cron_run_ms(expr: str, after_ms: int) -> int:
    """Return the next UTC epoch-ms matching expr strictly after after_ms (4-year bound)."""
    spec = parse_cron_expr(expr)
    _req_int("after_ms", after_ms, lo=0, hi=_MAX_EPOCH_MS)
    start_ms = ((after_ms // 60_000) + 1) * 60_000
    limit_ms = min(_MAX_EPOCH_MS, start_ms + _MAX_SEARCH_DAYS * 86_400_000)
    dt = datetime.fromtimestamp(start_ms / 1000.0, tz=UTC)

    while True:
        cur_ms = int(dt.timestamp()) * 1000
        if cur_ms > limit_ms:
            raise ValueError(f"Cron expression has no matching time within 4 years: {expr!r}")
        if dt.month not in spec.months:
            next_year = dt.year + (1 if dt.month == 12 else 0)
            if next_year > 9999:
                raise ValueError(f"Cron expression overflows supported date range: {expr!r}")
            dt = datetime(next_year, 1 if dt.month == 12 else dt.month + 1, 1, 0, 0, tzinfo=UTC)
            continue
        if not _day_matches(spec, dt):
            dt = dt.replace(hour=0, minute=0) + timedelta(days=1)
            continue
        if dt.hour not in spec.hours:
            dt = dt.replace(minute=0) + timedelta(hours=1)
            continue
        if dt.minute not in spec.minutes:
            dt += timedelta(minutes=1)
            continue
        return cur_ms


def _row_to_record(row: sqlite3.Row) -> ScheduleRecord:
    kind: Literal["cron", "once"] = "cron" if str(row["kind"]) == "cron" else "once"
    return ScheduleRecord(
        schedule_id=str(row["schedule_id"]),
        chat_id=int(row["chat_id"]),
        thread_id=int(row["thread_id"]),
        workspace=str(row["workspace"]),
        prompt=str(row["prompt"]),
        kind=kind,
        cron_expr=str(row["cron_expr"]) if row["cron_expr"] is not None else None,
        run_at_ms=int(row["run_at_ms"]) if row["run_at_ms"] is not None else None,
        quiet_mode=bool(row["quiet_mode"]),
        enabled=bool(row["enabled"]),
        next_run_ms=int(row["next_run_ms"]),
        last_fired_slot=int(row["last_fired_slot"]),
        created_at_ms=int(row["created_at_ms"]),
    )


class ScheduleStore:
    """Async persistent schedule store sharing an existing SqliteEngine."""

    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = _req_engine(engine)

    async def ensure_schema(self) -> None:
        def _init(conn: sqlite3.Connection) -> None:
            conn.execute(_CREATE_TABLE_SQL)
            conn.execute(_CREATE_INDEX_SQL)

        await self._engine.run_write(_init)

    async def _create(
        self, *, chat_id: int, thread_id: int, workspace: str, prompt: str,
        kind: Literal["cron", "once"], cron_expr: str | None, run_at_ms: int | None,
        next_run_ms: int, quiet_mode: bool, created_at_ms: int,
    ) -> ScheduleRecord:
        rec = ScheduleRecord(
            schedule_id=f"sched_{secrets.token_hex(12)}",
            chat_id=_req_int("chat_id", chat_id), thread_id=_req_int("thread_id", thread_id, lo=0),
            workspace=_req_str("workspace", workspace), prompt=_req_str("prompt", prompt),
            kind=kind, cron_expr=cron_expr, run_at_ms=run_at_ms,
            quiet_mode=_req_bool("quiet_mode", quiet_mode), enabled=True,
            next_run_ms=next_run_ms, last_fired_slot=0, created_at_ms=created_at_ms,
        )
        params = (
            rec.schedule_id, rec.chat_id, rec.thread_id, rec.workspace, rec.prompt, rec.kind, rec.cron_expr,
            rec.run_at_ms, int(rec.quiet_mode), int(rec.enabled), rec.next_run_ms, rec.last_fired_slot,
            rec.created_at_ms,
        )
        await self._engine.run_write(lambda conn: conn.execute(_INSERT_SQL, params))
        return rec

    async def create_cron(
        self, chat_id: int, thread_id: int, workspace: str, prompt: str, cron_expr: str,
        *, quiet_mode: bool = False, now_ms: int | None = None,
    ) -> ScheduleRecord:
        created = int(time.time() * 1000) if now_ms is None else _req_int("now_ms", now_ms, lo=1, hi=_MAX_EPOCH_MS)
        spec = parse_cron_expr(cron_expr)
        return await self._create(
            chat_id=chat_id, thread_id=thread_id, workspace=workspace, prompt=prompt,
            kind="cron", cron_expr=spec.expr, run_at_ms=None,
            next_run_ms=next_cron_run_ms(spec.expr, created), quiet_mode=quiet_mode, created_at_ms=created,
        )

    async def create_once(
        self, chat_id: int, thread_id: int, workspace: str, prompt: str, run_at_ms: int,
        *, quiet_mode: bool = False, now_ms: int | None = None,
    ) -> ScheduleRecord:
        run_at = _req_int("run_at_ms", run_at_ms, lo=1, hi=_MAX_EPOCH_MS)
        created = int(time.time() * 1000) if now_ms is None else _req_int("now_ms", now_ms, lo=1, hi=_MAX_EPOCH_MS)
        return await self._create(
            chat_id=chat_id, thread_id=thread_id, workspace=workspace, prompt=prompt,
            kind="once", cron_expr=None, run_at_ms=run_at,
            next_run_ms=run_at, quiet_mode=quiet_mode, created_at_ms=created,
        )

    async def list_schedules(self, chat_id: int | None = None, thread_id: int | None = None) -> list[ScheduleRecord]:
        cid = None if chat_id is None else _req_int("chat_id", chat_id)
        tid = None if thread_id is None else _req_int("thread_id", thread_id, lo=0)
        return await self._engine.run_read(
            lambda conn: [_row_to_record(r) for r in conn.execute(_LIST_SQL, (cid, cid, tid, tid)).fetchall()]
        )

    async def set_enabled(self, schedule_id: str, enabled: bool) -> bool:
        sid, flag = _req_str("schedule_id", schedule_id), _req_bool("enabled", enabled)
        sql = "UPDATE bg_schedules SET enabled = ? WHERE schedule_id = ?"
        return await self._engine.run_write(lambda conn: conn.execute(sql, (int(flag), sid)).rowcount > 0)

    async def delete_schedule(self, schedule_id: str) -> bool:
        sid = _req_str("schedule_id", schedule_id)
        sql = "DELETE FROM bg_schedules WHERE schedule_id = ?"
        return await self._engine.run_write(lambda conn: conn.execute(sql, (sid,)).rowcount > 0)

    async def claim_due_schedules(self, now_ms: int) -> list[ScheduleRecord]:
        now = _req_int("now_ms", now_ms, lo=1, hi=_MAX_EPOCH_MS)
        slot = now // 60_000

        def _claim(conn: sqlite3.Connection) -> list[ScheduleRecord]:
            rows = conn.execute(_DUE_SQL, (now,)).fetchall()
            claimed: list[ScheduleRecord] = []
            for row in rows:
                rec = _row_to_record(row)
                if rec.last_fired_slot >= slot:
                    continue
                if rec.kind == "cron":
                    assert rec.cron_expr is not None
                    new_next = next_cron_run_ms(rec.cron_expr, now)
                    conn.execute(
                        "UPDATE bg_schedules SET next_run_ms = ?, last_fired_slot = ? WHERE schedule_id = ?",
                        (new_next, slot, rec.schedule_id),
                    )
                    claimed.append(replace(rec, next_run_ms=new_next, last_fired_slot=slot))
                else:
                    conn.execute(
                        "UPDATE bg_schedules SET enabled = 0, last_fired_slot = ? WHERE schedule_id = ?",
                        (slot, rec.schedule_id),
                    )
                    claimed.append(replace(rec, enabled=False, last_fired_slot=slot))
            return claimed

        return await self._engine.run_write(_claim)

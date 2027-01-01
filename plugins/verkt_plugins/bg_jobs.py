"""Persistent background jobs SQLite store, bounded subprocess runner, and priority worker."""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import resource
import secrets
import signal
import sqlite3
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from verkt.storage.engine import SqliteEngine
from verkt_plugins.scheduler import ScheduleStore

__all__ = ["BackgroundJobWorker", "BgJobRecord", "BgJobStatus", "BgJobStore", "run_bounded_subproc"]

BgJobStatus = Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"]
FinishStatus = Literal["COMPLETED", "FAILED", "CANCELLED"]

_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1
_FINISH_STATUSES: frozenset[str] = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
_STATUS_MAP: dict[str, BgJobStatus] = {
    "QUEUED": "QUEUED", "RUNNING": "RUNNING", "COMPLETED": "COMPLETED", "FAILED": "FAILED", "CANCELLED": "CANCELLED",
}
_PREVIEW_CAP = 2000

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS bg_jobs (
    job_id TEXT PRIMARY KEY, chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL DEFAULT 0,
    session_id TEXT NOT NULL, workspace TEXT NOT NULL, prompt TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 10 CHECK (priority >= 0),
    quiet_mode INTEGER NOT NULL DEFAULT 0 CHECK (quiet_mode IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN ('QUEUED','RUNNING','COMPLETED','FAILED','CANCELLED')),
    schedule_id TEXT, max_ram_mb INTEGER NOT NULL DEFAULT 1024 CHECK (max_ram_mb > 0),
    timeout_sec INTEGER NOT NULL DEFAULT 300 CHECK (timeout_sec > 0),
    result_preview TEXT, error_detail TEXT,
    created_at_ms INTEGER NOT NULL CHECK (created_at_ms > 0), started_at_ms INTEGER, finished_at_ms INTEGER
) STRICT
"""
_CREATE_INDEX_SQL = "CREATE INDEX IF NOT EXISTS idx_bg_jobs_queue ON bg_jobs(status, priority ASC, created_at_ms ASC)"
_INSERT_SQL = (
    "INSERT INTO bg_jobs (job_id, chat_id, thread_id, session_id, workspace, prompt, priority, quiet_mode, status, "
    "schedule_id, max_ram_mb, timeout_sec, result_preview, error_detail, created_at_ms, started_at_ms, finished_at_ms) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_QUEUED_SQL = (
    "SELECT job_id, chat_id, thread_id, session_id, workspace, prompt, priority, quiet_mode, status, "
    "schedule_id, max_ram_mb, timeout_sec, result_preview, error_detail, created_at_ms, started_at_ms, finished_at_ms "
    "FROM bg_jobs WHERE status = 'QUEUED' ORDER BY priority ASC, created_at_ms ASC, rowid ASC"
)
_LIST_SQL = (
    "SELECT job_id, chat_id, thread_id, session_id, workspace, prompt, priority, quiet_mode, status, "
    "schedule_id, max_ram_mb, timeout_sec, result_preview, error_detail, created_at_ms, started_at_ms, finished_at_ms "
    "FROM bg_jobs WHERE (? IS NULL OR chat_id = ?) AND (? IS NULL OR thread_id = ?) "
    "ORDER BY created_at_ms DESC, rowid DESC LIMIT ?"
)
_GET_SQL = (
    "SELECT job_id, chat_id, thread_id, session_id, workspace, prompt, priority, quiet_mode, status, "
    "schedule_id, max_ram_mb, timeout_sec, result_preview, error_detail, created_at_ms, started_at_ms, finished_at_ms "
    "FROM bg_jobs WHERE job_id = ?"
)


@dataclass(frozen=True)
class BgJobRecord:
    """Persistent background job row."""

    job_id: str
    chat_id: int
    thread_id: int
    session_id: str
    workspace: str
    prompt: str
    priority: int
    quiet_mode: bool
    status: BgJobStatus
    schedule_id: str | None
    max_ram_mb: int
    timeout_sec: int
    result_preview: str | None
    error_detail: str | None
    created_at_ms: int
    started_at_ms: int | None
    finished_at_ms: int | None


def _req_type[T](name: str, val: object, cls: type[T]) -> T:
    if not isinstance(val, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(val).__name__}")
    return val

def _req_str(name: str, val: object) -> str:
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    return val

def _opt_str(name: str, val: object, *, allow_empty: bool = False) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or "\x00" in val or (not allow_empty and not val.strip()):
        raise ValueError(f"{name} must be a valid string without NUL bytes or None")
    return val

def _req_bool(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val

def _req_int(name: str, val: object, *, lo: int = _INT64_MIN, hi: int = _INT64_MAX) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {val!r}")
    return val

def _req_pos_float(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {val!r}")
    return float(val)

def _req_finish_status(val: object) -> FinishStatus:
    if not isinstance(val, str) or val not in _FINISH_STATUSES:
        raise ValueError(f"Invalid terminal status: {val!r}")
    return "COMPLETED" if val == "COMPLETED" else ("FAILED" if val == "FAILED" else "CANCELLED")

def _now_ms() -> int:
    return max(1, int(time.time() * 1000))


def _row_to_record(row: sqlite3.Row) -> BgJobRecord:
    return BgJobRecord(
        job_id=str(row["job_id"]), chat_id=int(row["chat_id"]), thread_id=int(row["thread_id"]),
        session_id=str(row["session_id"]), workspace=str(row["workspace"]), prompt=str(row["prompt"]),
        priority=int(row["priority"]), quiet_mode=bool(row["quiet_mode"]), status=_STATUS_MAP[str(row["status"])],
        schedule_id=str(row["schedule_id"]) if row["schedule_id"] is not None else None,
        max_ram_mb=int(row["max_ram_mb"]), timeout_sec=int(row["timeout_sec"]),
        result_preview=str(row["result_preview"]) if row["result_preview"] is not None else None,
        error_detail=str(row["error_detail"]) if row["error_detail"] is not None else None,
        created_at_ms=int(row["created_at_ms"]),
        started_at_ms=int(row["started_at_ms"]) if row["started_at_ms"] is not None else None,
        finished_at_ms=int(row["finished_at_ms"]) if row["finished_at_ms"] is not None else None,
    )


class BgJobStore:
    """Async persistent background job store sharing an existing SqliteEngine."""

    def __init__(self, engine: SqliteEngine) -> None:
        self._engine = _req_type("engine", engine, SqliteEngine)

    async def ensure_schema(self) -> None:
        await self._engine.run_write(lambda c: (c.execute(_CREATE_TABLE_SQL), c.execute(_CREATE_INDEX_SQL)))
    async def recover_stale_running(self) -> int:
        sql = "UPDATE bg_jobs SET status = 'QUEUED', started_at_ms = NULL WHERE status = 'RUNNING'"
        return await self._engine.run_write(lambda c: c.execute(sql).rowcount)

    async def enqueue(
        self, chat_id: int, thread_id: int, session_id: str, workspace: str, prompt: str, *,
        priority: int = 10, quiet_mode: bool = False, schedule_id: str | None = None,
        max_ram_mb: int = 1024, timeout_sec: int = 300,
    ) -> BgJobRecord:
        rec = BgJobRecord(
            f"job_{secrets.token_hex(12)}", _req_int("chat_id", chat_id), _req_int("thread_id", thread_id, lo=0),
            _req_str("session_id", session_id), _req_str("workspace", workspace), _req_str("prompt", prompt),
            _req_int("priority", priority, lo=0), _req_bool("quiet_mode", quiet_mode), "QUEUED",
            _opt_str("schedule_id", schedule_id), _req_int("max_ram_mb", max_ram_mb, lo=1),
            _req_int("timeout_sec", timeout_sec, lo=1), None, None, _now_ms(), None, None,
        )
        params = (
            rec.job_id, rec.chat_id, rec.thread_id, rec.session_id, rec.workspace, rec.prompt, rec.priority,
            int(rec.quiet_mode), rec.status, rec.schedule_id, rec.max_ram_mb, rec.timeout_sec,
            None, None, rec.created_at_ms, None, None,
        )
        await self._engine.run_write(lambda c: c.execute(_INSERT_SQL, params))
        return rec

    async def claim_next_queued(
        self, *, busy_sessions: AbstractSet[tuple[int, int]] = frozenset(),
        busy_workspaces: AbstractSet[str] = frozenset(), skip_job_ids: AbstractSet[str] = frozenset(),
    ) -> BgJobRecord | None:
        now = _now_ms()

        def _claim(conn: sqlite3.Connection) -> BgJobRecord | None:
            for row in conn.execute(_QUEUED_SQL).fetchall():
                rec = _row_to_record(row)
                if rec.job_id in skip_job_ids or rec.workspace in busy_workspaces:
                    continue
                if (rec.chat_id, rec.thread_id) in busy_sessions:
                    continue
                cur = conn.execute(
                    "UPDATE bg_jobs SET status = 'RUNNING', started_at_ms = ? WHERE job_id = ? AND status = 'QUEUED'",
                    (now, rec.job_id),
                )
                if cur.rowcount > 0:
                    return replace(rec, status="RUNNING", started_at_ms=now)
            return None

        return await self._engine.run_write(_claim)

    async def list_queued(self) -> list[BgJobRecord]:
        return await self._engine.run_read(lambda c: [_row_to_record(r) for r in c.execute(_QUEUED_SQL).fetchall()])
    async def mark_finished(
        self, job_id: str, *, status: FinishStatus, result_preview: str | None = None, error_detail: str | None = None,
    ) -> None:
        jid, st = _req_str("job_id", job_id), _req_finish_status(status)
        preview = _opt_str("result_preview", result_preview, allow_empty=True)
        err = _opt_str("error_detail", error_detail, allow_empty=True)
        sql = "UPDATE bg_jobs SET status = ?, result_preview = ?, error_detail = ?, finished_at_ms = ? WHERE job_id = ?"
        await self._engine.run_write(lambda c: c.execute(sql, (st, preview, err, _now_ms(), jid)))
    async def cancel_job(self, job_id: str) -> bool:
        jid = _req_str("job_id", job_id)
        sql = (
            "UPDATE bg_jobs SET status = 'CANCELLED', finished_at_ms = ? "
            "WHERE job_id = ? AND status IN ('QUEUED', 'RUNNING')"
        )
        return await self._engine.run_write(lambda c: c.execute(sql, (_now_ms(), jid)).rowcount > 0)

    async def list_jobs(
        self, chat_id: int | None = None, thread_id: int | None = None, *, limit: int = 20,
    ) -> list[BgJobRecord]:
        cid = None if chat_id is None else _req_int("chat_id", chat_id)
        tid = None if thread_id is None else _req_int("thread_id", thread_id, lo=0)
        lim = _req_int("limit", limit, lo=1, hi=1000)
        return await self._engine.run_read(
            lambda c: [_row_to_record(r) for r in c.execute(_LIST_SQL, (cid, cid, tid, tid, lim)).fetchall()]
        )
    async def get_job(self, job_id: str) -> BgJobRecord | None:
        jid = _req_str("job_id", job_id)
        row = await self._engine.run_read(lambda c: c.execute(_GET_SQL, (jid,)).fetchone())
        return _row_to_record(row) if row is not None else None


async def _read_bounded(stream: asyncio.StreamReader | None, max_bytes: int) -> str:
    if stream is None:
        return ""
    buf, truncated = bytearray(), False
    while chunk := await stream.read(4096):
        rem = max_bytes - len(buf)
        if rem > 0:
            buf.extend(chunk[:rem])
            truncated = truncated or (len(chunk) > rem)
        else:
            truncated = True
    text = buf.decode("utf-8", errors="replace").replace("\x00", "")
    return f"{text}\n...[truncated]" if truncated else text


def _kill_pg(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)


async def run_bounded_subproc(
    argv: Sequence[str], *, cwd: Path, max_ram_mb: int, timeout_sec: float,
    cancel_event: asyncio.Event | None = None, max_output_bytes: int = 65_536,
) -> tuple[int, str, str]:
    """Run a subprocess in its own process group with RLIMIT_AS, bounded pipes, and SIGKILL on timeout/cancel."""
    if not argv or isinstance(argv, (str, bytes)):
        raise ValueError("argv must be a non-empty sequence of strings")
    cmd = [_req_str("argv item", a) for a in argv]
    cwd_path = _req_type("cwd", cwd, Path)
    if not cwd_path.is_dir():
        raise ValueError(f"cwd must be an existing directory, got {cwd_path!r}")
    ram_mb, timeout = _req_int("max_ram_mb", max_ram_mb, lo=1, hi=1_048_576), _req_pos_float("timeout_sec", timeout_sec)
    cap = _req_int("max_output_bytes", max_output_bytes, lo=1, hi=16_777_216)
    if cancel_event is not None and cancel_event.is_set():
        return (-signal.SIGKILL, "", "[terminated: cancelled]")

    limit_bytes = ram_mb * 1024 * 1024

    def _preexec() -> None:
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        target = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_AS, (target, target))

    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(cwd_path), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        start_new_session=True, preexec_fn=_preexec,
    )
    out_t = asyncio.create_task(_read_bounded(proc.stdout, cap))
    err_t = asyncio.create_task(_read_bounded(proc.stderr, cap))
    wait_t = asyncio.create_task(proc.wait())
    cancel_t = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    reason = ""
    try:
        watch: set[asyncio.Task[int] | asyncio.Task[bool]] = {wait_t}
        if cancel_t is not None:
            watch.add(cancel_t)
        done, _ = await asyncio.wait(watch, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if wait_t not in done:
            reason = "cancelled" if (cancel_t is not None and cancel_t in done) else "timeout"
            _kill_pg(proc.pid)
            await wait_t
    except BaseException:
        _kill_pg(proc.pid)
        with contextlib.suppress(BaseException):
            await wait_t
        out_t.cancel()
        err_t.cancel()
        raise
    finally:
        if cancel_t is not None and not cancel_t.done():
            cancel_t.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cancel_t
    out_text, err_text = await asyncio.gather(out_t, err_t)
    rc = proc.returncode if proc.returncode is not None else -signal.SIGKILL
    if reason:
        err_text = f"{err_text}\n[terminated: {reason}]" if err_text else f"[terminated: {reason}]"
    return (rc, out_text, err_text)


class BackgroundJobWorker:
    """Priority background job worker with scheduler tick, foreground priority, quiet mode, and graceful drain."""

    def __init__(
        self, job_store: BgJobStore, schedule_store: ScheduleStore | None,
        execute_job: Callable[[BgJobRecord, asyncio.Event], Awaitable[tuple[bool, str]]],
        wake_callback: Callable[[BgJobRecord, bool, str], Awaitable[None]], *,
        is_foreground_busy: Callable[[int, int, str], bool] | None = None,
        max_concurrency: int = 2, poll_interval_sec: float = 0.5,
    ) -> None:
        self._job_store = _req_type("job_store", job_store, BgJobStore)
        self._schedule_store = (
            None if schedule_store is None else _req_type("schedule_store", schedule_store, ScheduleStore)
        )
        self._execute_job, self._wake_callback = execute_job, wake_callback
        self._is_foreground_busy = is_foreground_busy
        self._max_concurrency = _req_int("max_concurrency", max_concurrency, lo=1, hi=64)
        self._poll_interval_sec = _req_pos_float("poll_interval_sec", poll_interval_sec)
        self._stop_event, self._loop_task = asyncio.Event(), None
        self._active_tasks: dict[str, asyncio.Task[None]] = {}
        self._active_jobs: dict[str, BgJobRecord] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}

    async def start(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            return
        self._stop_event.clear()
        await self._job_store.recover_stale_running()
        self._loop_task = asyncio.create_task(self._run_loop())

    async def tick_once(self, *, now_ms: int | None = None) -> int:
        if self._stop_event.is_set():
            return 0
        if self._schedule_store is not None:
            ts = _now_ms() if now_ms is None else _req_int("now_ms", now_ms, lo=1)
            for sched in await self._schedule_store.claim_due_schedules(ts):
                await self._job_store.enqueue(
                    sched.chat_id, sched.thread_id, f"sched:{sched.schedule_id}", sched.workspace,
                    sched.prompt, priority=20, quiet_mode=sched.quiet_mode, schedule_id=sched.schedule_id,
                )
        dispatched = 0
        while not self._stop_event.is_set() and len(self._active_tasks) < self._max_concurrency:
            busy_s = {(j.chat_id, j.thread_id) for j in self._active_jobs.values()}
            busy_w = {j.workspace for j in self._active_jobs.values()}
            skip_ids: AbstractSet[str] = (
                {
                    q.job_id for q in await self._job_store.list_queued()
                    if self._is_foreground_busy(q.chat_id, q.thread_id, q.workspace)
                }
                if self._is_foreground_busy is not None else frozenset()
            )
            job = await self._job_store.claim_next_queued(
                busy_sessions=busy_s, busy_workspaces=busy_w, skip_job_ids=skip_ids,
            )
            if job is None:
                break
            ev = asyncio.Event()
            self._active_jobs[job.job_id], self._cancel_events[job.job_id] = job, ev
            self._active_tasks[job.job_id] = asyncio.create_task(self._run_job(job, ev))
            dispatched += 1
        return dispatched

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.tick_once()
            except Exception as exc:
                print(f"[verkt-bg-jobs] tick_once error: {type(exc).__name__}: {exc}", file=sys.stderr)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._poll_interval_sec)

    async def _run_job(self, job: BgJobRecord, cancel_event: asyncio.Event) -> None:
        ok, summary, status = False, "", "FAILED"
        try:
            ok, summary = await self._execute_job(job, cancel_event)
            status = "CANCELLED" if cancel_event.is_set() else ("COMPLETED" if ok else "FAILED")
            ok = False if status == "CANCELLED" else ok
        except asyncio.CancelledError:
            await self._job_store.mark_finished(job.job_id, status="CANCELLED", error_detail="cancelled")
            if not cancel_event.is_set():
                raise
            return
        except Exception as exc:
            ok, summary, status = False, f"{type(exc).__name__}: {exc}", "FAILED"
        finally:
            self._active_tasks.pop(job.job_id, None)
            self._active_jobs.pop(job.job_id, None)
            self._cancel_events.pop(job.job_id, None)
        clipped = summary[:_PREVIEW_CAP]
        if status == "COMPLETED":
            await self._job_store.mark_finished(job.job_id, status="COMPLETED", result_preview=clipped)
        else:
            st: FinishStatus = "CANCELLED" if status == "CANCELLED" else "FAILED"
            await self._job_store.mark_finished(job.job_id, status=st, error_detail=clipped or st.lower())
        updated = await self._job_store.get_job(job.job_id) or job
        if not (updated.quiet_mode and ok):
            await self._wake_callback(updated, ok, summary)

    async def cancel(self, job_id: str) -> bool:
        jid = _req_str("job_id", job_id)
        if (ev := self._cancel_events.get(jid)) is not None:
            ev.set()
            await self._job_store.cancel_job(jid)
            return True
        return await self._job_store.cancel_job(jid)

    async def stop(self, drain_timeout_sec: float = 10.0) -> None:
        timeout = _req_pos_float("drain_timeout_sec", drain_timeout_sec)
        self._stop_event.set()
        if self._loop_task is not None:
            await self._loop_task
            self._loop_task = None
        if not (tasks := list(self._active_tasks.values())):
            return
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        if pending:
            for ev in list(self._cancel_events.values()):
                ev.set()
            _, still = await asyncio.wait(pending, timeout=min(2.0, timeout))
            for task in still:
                task.cancel()
            if still:
                await asyncio.gather(*still, return_exceptions=True)

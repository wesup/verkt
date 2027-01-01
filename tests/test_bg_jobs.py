"""Unit and integration tests for plugins/verkt_plugins/bg_jobs.py."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from pathlib import Path

import pytest

from verkt.storage.engine import SqliteEngine
from verkt_plugins.bg_jobs import (
    BackgroundJobWorker,
    BgJobRecord,
    BgJobStore,
    run_bounded_subproc,
)
from verkt_plugins.scheduler import ScheduleStore


async def _wait_until(predicate: object, *, timeout: float = 3.0) -> None:
    assert callable(predicate)
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("Condition was not met before timeout")
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_store_persistence_and_recover_stale_running(tmp_path: Path) -> None:
    db_path = tmp_path / "bg.sqlite3"
    engine1 = SqliteEngine(db_path)
    store1 = BgJobStore(engine1)
    await store1.ensure_schema()

    j1 = await store1.enqueue(101, 2, "sess-1", "/ws/a", "build docs", priority=5, max_ram_mb=512, timeout_sec=60)
    j2 = await store1.enqueue(101, 3, "sess-2", "/ws/b", "run lint", priority=10, quiet_mode=True)
    claimed = await store1.claim_next_queued()
    assert claimed is not None
    assert claimed.job_id == j1.job_id
    assert claimed.status == "RUNNING"
    assert claimed.started_at_ms is not None
    await engine1.close()

    # Reopen on a fresh engine (simulating process restart)
    engine2 = SqliteEngine(db_path)
    try:
        store2 = BgJobStore(engine2)
        await store2.ensure_schema()
        persisted = await store2.get_job(j1.job_id)
        assert persisted is not None
        assert persisted.status == "RUNNING"
        assert persisted.max_ram_mb == 512
        assert persisted.timeout_sec == 60

        recovered = await store2.recover_stale_running()
        assert recovered == 1
        assert await store2.recover_stale_running() == 0

        after = await store2.get_job(j1.job_id)
        assert after is not None
        assert after.status == "QUEUED"
        assert after.started_at_ms is None

        reclaimed = await store2.claim_next_queued()
        assert reclaimed is not None
        assert reclaimed.job_id == j1.job_id
        other = await store2.get_job(j2.job_id)
        assert other is not None and other.quiet_mode is True
    finally:
        await engine2.close()


@pytest.mark.asyncio
async def test_priority_ordering_and_fifo_same_priority(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "prio.sqlite3")
    try:
        store = BgJobStore(engine)
        await store.ensure_schema()

        j_low = await store.enqueue(1, 0, "s1", "/w1", "low", priority=20)
        j_p5_a = await store.enqueue(2, 0, "s2", "/w2", "p5-a", priority=5)
        j_p10_a = await store.enqueue(3, 0, "s3", "/w3", "p10-a", priority=10)
        j_p5_b = await store.enqueue(4, 0, "s4", "/w4", "p5-b", priority=5)
        j_p5_c = await store.enqueue(5, 0, "s5", "/w5", "p5-c", priority=5)
        j_p10_b = await store.enqueue(6, 0, "s6", "/w6", "p10-b", priority=10)

        # Skip busy session (2, 0) and busy workspace /w4 on first claim -> gets j_p5_c
        first = await store.claim_next_queued(busy_sessions={(2, 0)}, busy_workspaces={"/w4"})
        assert first is not None and first.job_id == j_p5_c.job_id

        order: list[str] = []
        while (job := await store.claim_next_queued()) is not None:
            order.append(job.job_id)
        assert order == [j_p5_a.job_id, j_p5_b.job_id, j_p10_a.job_id, j_p10_b.job_id, j_low.job_id]
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_store_fail_closed_validation_and_cancel_list(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        BgJobStore("not-an-engine")  # type: ignore[arg-type]

    engine = SqliteEngine(tmp_path / "valid.sqlite3")
    try:
        store = BgJobStore(engine)
        await store.ensure_schema()

        with pytest.raises(ValueError):
            await store.enqueue(True, 0, "s", "/w", "p")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await store.enqueue(1, -1, "s", "/w", "p")
        with pytest.raises(ValueError):
            await store.enqueue(1, 0, "   ", "/w", "p")
        with pytest.raises(ValueError):
            await store.enqueue(1, 0, "s", "/w\x00x", "p")
        with pytest.raises(ValueError):
            await store.enqueue(1, 0, "s", "/w", "p", priority=-1)
        with pytest.raises(ValueError):
            await store.enqueue(1, 0, "s", "/w", "p", quiet_mode=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await store.enqueue(1, 0, "s", "/w", "p", max_ram_mb=0)
        with pytest.raises(ValueError):
            await store.enqueue(1, 0, "s", "/w", "p", timeout_sec=0)

        j1 = await store.enqueue(10, 1, "s1", "/w1", "task 1")
        j2 = await store.enqueue(10, 2, "s2", "/w2", "task 2")
        assert await store.cancel_job(j1.job_id) is True
        assert await store.cancel_job(j1.job_id) is False

        with pytest.raises(ValueError):
            await store.mark_finished(j2.job_id, status="QUEUED")  # type: ignore[arg-type]
        await store.mark_finished(j2.job_id, status="COMPLETED", result_preview="done")
        assert await store.cancel_job(j2.job_id) is False

        listed = await store.list_jobs(chat_id=10, thread_id=2, limit=10)
        assert [r.job_id for r in listed] == [j2.job_id]
        assert await store.get_job("job_missing") is None
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_foreground_priority_and_push_wakeup(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "fg.sqlite3")
    try:
        store = BgJobStore(engine)
        await store.ensure_schema()

        fg_busy = {(100, 7, "/ws/a")}
        executed: list[str] = []
        wakes: list[tuple[int, int, str, bool, str]] = []

        async def _exec(job: BgJobRecord, _cancel: asyncio.Event) -> tuple[bool, str]:
            executed.append(job.job_id)
            return (True, f"finished {job.prompt}")

        async def _wake(job: BgJobRecord, ok: bool, summary: str) -> None:
            wakes.append((job.chat_id, job.thread_id, job.job_id, ok, summary))

        j_fg_blocked = await store.enqueue(100, 7, "s-a", "/ws/a", "blocked-by-fg", priority=1)
        j_free = await store.enqueue(200, 0, "s-b", "/ws/b", "free-job", priority=10)

        worker = BackgroundJobWorker(
            store, None, _exec, _wake,
            is_foreground_busy=lambda c, t, w: (c, t, w) in fg_busy,
            max_concurrency=2, poll_interval_sec=0.05,
        )
        await worker.start()
        try:
            await _wait_until(lambda: len(wakes) == 1)
            assert wakes[0] == (200, 0, j_free.job_id, True, "finished free-job")
            # Foreground-blocked job must still be QUEUED even though it had higher priority (1 < 10)
            still_queued = await store.get_job(j_fg_blocked.job_id)
            assert still_queued is not None and still_queued.status == "QUEUED"
            assert j_fg_blocked.job_id not in executed

            # Release foreground lock -> job A now runs and wakes (100, 7)
            fg_busy.clear()
            await _wait_until(lambda: len(wakes) == 2)
            assert wakes[1] == (100, 7, j_fg_blocked.job_id, True, "finished blocked-by-fg")
        finally:
            await worker.stop(drain_timeout_sec=2.0)
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_quiet_mode_suppresses_ok_but_wakes_on_failure(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "quiet.sqlite3")
    try:
        store = BgJobStore(engine)
        await store.ensure_schema()

        wakes: list[tuple[str, bool, str]] = []

        async def _exec(job: BgJobRecord, _cancel: asyncio.Event) -> tuple[bool, str]:
            if job.prompt == "ok":
                return (True, "all good")
            if job.prompt == "fail":
                return (False, "tests failed")
            raise RuntimeError("boom")

        async def _wake(job: BgJobRecord, ok: bool, summary: str) -> None:
            wakes.append((job.job_id, ok, summary))

        j_ok = await store.enqueue(1, 0, "s1", "/w1", "ok", quiet_mode=True)
        j_fail = await store.enqueue(2, 0, "s2", "/w2", "fail", quiet_mode=True)
        j_err = await store.enqueue(3, 0, "s3", "/w3", "crash", quiet_mode=True)

        worker = BackgroundJobWorker(store, None, _exec, _wake, max_concurrency=3, poll_interval_sec=0.05)
        await worker.start()
        try:
            async def _all_done() -> bool:
                statuses = [
                    (await store.get_job(jid)) for jid in (j_ok.job_id, j_fail.job_id, j_err.job_id)
                ]
                return all(r is not None and r.status in ("COMPLETED", "FAILED") for r in statuses)

            for _ in range(100):
                if await _all_done():
                    break
                await asyncio.sleep(0.02)
            assert await _all_done()
        finally:
            await worker.stop(drain_timeout_sec=2.0)

        r_ok = await store.get_job(j_ok.job_id)
        r_fail = await store.get_job(j_fail.job_id)
        r_err = await store.get_job(j_err.job_id)
        assert r_ok is not None and r_ok.status == "COMPLETED"
        assert r_fail is not None and r_fail.status == "FAILED"
        assert r_err is not None and r_err.status == "FAILED"

        woke_ids = {jid for jid, _, _ in wakes}
        assert j_ok.job_id not in woke_ids
        assert woke_ids == {j_fail.job_id, j_err.job_id}
        assert all(ok is False for _, ok, _ in wakes)
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_schedule_store_shared_engine_concurrent_writes(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "shared.sqlite3")
    try:
        sched_store = ScheduleStore(engine)
        job_store = BgJobStore(engine)
        await sched_store.ensure_schema()
        await job_store.ensure_schema()

        base_ms = 1_700_000_000_000
        # Concurrent writes across both stores sharing ONE SqliteEngine (must yield 0 SQLITE_BUSY)
        tasks = [
            sched_store.create_once(
                i, 0, f"/ws/s{i}", f"sched-{i}", base_ms + 60_000, quiet_mode=(i % 2 == 0), now_ms=base_ms,
            )
            for i in range(15)
        ] + [
            job_store.enqueue(100 + i, 0, f"s-{i}", f"/ws/j{i}", f"direct-{i}", priority=10)
            for i in range(15)
        ]
        results = await asyncio.gather(*tasks)
        assert len(results) == 30

        wakes: list[tuple[BgJobRecord, bool, str]] = []
        gate = asyncio.Event()

        async def _exec(job: BgJobRecord, _cancel: asyncio.Event) -> tuple[bool, str]:
            await gate.wait()
            return (True, f"ran:{job.prompt}")

        async def _wake(job: BgJobRecord, ok: bool, summary: str) -> None:
            wakes.append((job, ok, summary))

        worker = BackgroundJobWorker(job_store, sched_store, _exec, _wake, max_concurrency=4, poll_interval_sec=0.05)
        dispatched = await worker.tick_once(now_ms=base_ms + 60_000)
        assert dispatched == 4
        gate.set()

        all_jobs = await job_store.list_jobs(limit=50)
        sched_jobs = [j for j in all_jobs if j.schedule_id is not None]
        assert len(sched_jobs) == 15
        assert all(j.priority == 20 for j in sched_jobs)
        await worker.stop(drain_timeout_sec=2.0)
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_run_bounded_subproc_timeout_killpg_and_rlimit_as(tmp_path: Path) -> None:
    # 1. Normal execution
    rc, out, err = await run_bounded_subproc(
        [sys.executable, "-c", "print('hello')"], cwd=tmp_path, max_ram_mb=512, timeout_sec=5.0,
    )
    assert rc == 0 and out.strip() == "hello" and err == ""

    # 2. Timeout + killpg kills grandchild process in the same process group
    pid_file = tmp_path / "grandchild.pid"
    spawn_script = (
        "import subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(30)"
    )
    rc_to, _, err_to = await run_bounded_subproc(
        [sys.executable, "-c", spawn_script], cwd=tmp_path, max_ram_mb=512, timeout_sec=0.4,
    )
    assert rc_to == -signal.SIGKILL
    assert "[terminated: timeout]" in err_to
    assert pid_file.exists()
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    await asyncio.sleep(0.05)
    proc_status = Path(f"/proc/{grandchild_pid}/status")
    if proc_status.exists():
        assert "State:\tZ" in proc_status.read_text(encoding="utf-8", errors="ignore")
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(grandchild_pid, 0)

    # 3. Cancel event kills process group cleanly
    cancel_ev = asyncio.Event()

    async def _trigger_cancel() -> None:
        await asyncio.sleep(0.15)
        cancel_ev.set()

    trigger = asyncio.create_task(_trigger_cancel())
    rc_c, _, err_c = await run_bounded_subproc(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        cwd=tmp_path, max_ram_mb=512, timeout_sec=5.0, cancel_event=cancel_ev,
    )
    await trigger
    assert rc_c == -signal.SIGKILL
    assert "[terminated: cancelled]" in err_c

    # 4. RLIMIT_AS memory cap cleanly fails over-allocation
    rc_ram, _, err_ram = await run_bounded_subproc(
        [sys.executable, "-c", "b = bytearray(256 * 1024 * 1024); print(len(b))"],
        cwd=tmp_path, max_ram_mb=128, timeout_sec=5.0,
    )
    assert rc_ram != 0
    assert "MemoryError" in err_ram or rc_ram < 0

    # 5. Bounded stdout truncation + fail-closed validation
    rc_big, out_big, _ = await run_bounded_subproc(
        [sys.executable, "-c", "print('A' * 50000)"],
        cwd=tmp_path, max_ram_mb=512, timeout_sec=5.0, max_output_bytes=256,
    )
    assert rc_big == 0 and "...[truncated]" in out_big and len(out_big) < 400

    with pytest.raises(ValueError):
        await run_bounded_subproc([], cwd=tmp_path, max_ram_mb=128, timeout_sec=1.0)
    with pytest.raises(ValueError):
        await run_bounded_subproc(
            [sys.executable, "-c", "pass"], cwd=tmp_path, max_ram_mb=128, timeout_sec=float("nan"),
        )


@pytest.mark.asyncio
async def test_worker_graceful_drain_and_active_cancel(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "drain.sqlite3")
    try:
        store = BgJobStore(engine)
        await store.ensure_schema()

        started_fast = asyncio.Event()
        wakes: list[tuple[str, bool]] = []

        async def _exec_fast(job: BgJobRecord, _cancel: asyncio.Event) -> tuple[bool, str]:
            started_fast.set()
            await asyncio.sleep(0.15)
            return (True, "drained-ok")

        async def _wake(job: BgJobRecord, ok: bool, _summary: str) -> None:
            wakes.append((job.job_id, ok))

        j1 = await store.enqueue(1, 0, "s1", "/w1", "fast-1")
        j2 = await store.enqueue(2, 0, "s2", "/w2", "queued-2")

        w1 = BackgroundJobWorker(store, None, _exec_fast, _wake, max_concurrency=1, poll_interval_sec=0.05)
        await w1.start()
        await asyncio.wait_for(started_fast.wait(), timeout=2.0)
        # Graceful drain waits for j1 to complete and does NOT claim j2
        await w1.stop(drain_timeout_sec=2.0)

        r1, r2 = await store.get_job(j1.job_id), await store.get_job(j2.job_id)
        assert r1 is not None and r1.status == "COMPLETED"
        assert r2 is not None and r2.status == "QUEUED"
        assert wakes == [(j1.job_id, True)]

        # Drain timeout triggers cancel_event and cleans up cleanly
        started_slow = asyncio.Event()
        saw_cancel = asyncio.Event()

        async def _exec_slow(_job: BgJobRecord, cancel_ev: asyncio.Event) -> tuple[bool, str]:
            started_slow.set()
            await cancel_ev.wait()
            saw_cancel.set()
            return (False, "cancelled-by-drain")

        w2 = BackgroundJobWorker(store, None, _exec_slow, _wake, max_concurrency=1, poll_interval_sec=0.05)
        await w2.start()
        await asyncio.wait_for(started_slow.wait(), timeout=2.0)
        await w2.stop(drain_timeout_sec=0.1)
        assert saw_cancel.is_set()
        r2_after = await store.get_job(j2.job_id)
        assert r2_after is not None and r2_after.status == "CANCELLED"

        # Active worker.cancel(job_id) cancels a running job cleanly
        started_c = asyncio.Event()
        j3 = await store.enqueue(3, 0, "s3", "/w3", "cancel-me")

        async def _exec_c(_job: BgJobRecord, cancel_ev: asyncio.Event) -> tuple[bool, str]:
            started_c.set()
            await cancel_ev.wait()
            return (False, "user-cancelled")

        w3 = BackgroundJobWorker(store, None, _exec_c, _wake, max_concurrency=1, poll_interval_sec=0.05)
        await w3.start()
        try:
            await asyncio.wait_for(started_c.wait(), timeout=2.0)
            assert await w3.cancel(j3.job_id) is True
            await _wait_until(lambda: len(w3._active_tasks) == 0)  # noqa: SLF001
            r3 = await store.get_job(j3.job_id)
            assert r3 is not None and r3.status == "CANCELLED"
        finally:
            await w3.stop(drain_timeout_sec=1.0)
    finally:
        await engine.close()


@pytest.mark.asyncio
async def test_worker_survives_transient_tick_once_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = SqliteEngine(tmp_path / "transient.sqlite3")
    try:
        store = BgJobStore(engine)
        await store.ensure_schema()

        wakes: list[tuple[str, bool, str]] = []

        async def _exec(job: BgJobRecord, _cancel: asyncio.Event) -> tuple[bool, str]:
            return (True, f"ran:{job.prompt}")

        async def _wake(job: BgJobRecord, ok: bool, summary: str) -> None:
            wakes.append((job.job_id, ok, summary))

        job = await store.enqueue(7, 0, "s-transient", "/ws/t", "after-transient-err")
        worker = BackgroundJobWorker(store, None, _exec, _wake, max_concurrency=1, poll_interval_sec=0.03)

        orig_tick = worker.tick_once
        calls = 0

        async def _flaky_tick(*, now_ms: int | None = None) -> int:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient sqlite hiccup")
            return await orig_tick(now_ms=now_ms)

        monkeypatch.setattr(worker, "tick_once", _flaky_tick)
        await worker.start()
        try:
            await _wait_until(lambda: len(wakes) == 1, timeout=2.0)
            assert calls >= 2
            assert wakes == [(job.job_id, True, "ran:after-transient-err")]
        finally:
            await worker.stop(drain_timeout_sec=2.0)
    finally:
        await engine.close()

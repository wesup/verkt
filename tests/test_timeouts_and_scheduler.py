"""Unit tests for turn_timeouts.py and scheduler.py."""

from __future__ import annotations

import asyncio
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from verkt.storage.engine import SqliteEngine
from verkt_plugins.scheduler import ScheduleStore, next_cron_run_ms, parse_cron_expr
from verkt_plugins.turn_timeouts import TimeoutPhase, TimeoutPolicy, TurnTimeoutController


class FakeClock:
    """Deterministic monotonic clock for timeout controller tests."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _utc_ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, second, tzinfo=UTC).timestamp()) * 1000


# --- TimeoutPolicy & TurnTimeoutController tests ---


@pytest.mark.parametrize(
    ("kwargs",),
    [
        ({"first_event_sec": 0},),
        ({"first_event_sec": -1.0},),
        ({"idle_sec": math.nan},),
        ({"abort_grace_sec": math.inf},),
        ({"max_approval_wait_sec": -math.inf},),
        ({"first_event_sec": True},),
        ({"idle_sec": False},),
        ({"abort_grace_sec": None},),
        ({"max_approval_wait_sec": "10"},),
    ],
)
def test_timeout_policy_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TimeoutPolicy(**kwargs)


async def test_first_event_timeout_sets_cancel_and_aborts_after_grace() -> None:
    clock = FakeClock()
    cancel_event = asyncio.Event()
    policy = TimeoutPolicy(first_event_sec=10.0, idle_sec=30.0, abort_grace_sec=5.0, max_approval_wait_sec=60.0)
    ctrl = TurnTimeoutController(policy, cancel_event, clock, tick_sec=0.005)
    saw_cancel = False

    async def stuck_turn() -> str:
        nonlocal saw_cancel
        clock.advance(11.0)
        await asyncio.wait_for(cancel_event.wait(), timeout=1.0)
        saw_cancel = True
        assert ctrl.phase == TimeoutPhase.ABORT_GRACE
        clock.advance(6.0)
        await asyncio.sleep(10.0)
        return "unreachable"

    with pytest.raises(TimeoutError, match="first_event"):
        await ctrl.run_with_timeout(stuck_turn())

    assert saw_cancel
    assert cancel_event.is_set()
    assert ctrl.phase == TimeoutPhase.ABORTED
    assert ctrl.timed_out_reason == "first_event"


async def test_mark_event_transitions_to_idle_and_prevents_first_event_timeout() -> None:
    clock = FakeClock()
    cancel_event = asyncio.Event()
    policy = TimeoutPolicy(first_event_sec=5.0, idle_sec=20.0, abort_grace_sec=3.0, max_approval_wait_sec=60.0)
    ctrl = TurnTimeoutController(policy, cancel_event, clock, tick_sec=0.005)

    async def active_turn() -> str:
        clock.advance(3.0)
        ctrl.mark_event()
        assert ctrl.phase == TimeoutPhase.IDLE
        clock.advance(10.0)  # > first_event_sec (5s), < idle_sec (20s)
        await asyncio.sleep(0.02)
        ctrl.mark_event()
        clock.advance(15.0)  # reset idle clock again
        await asyncio.sleep(0.02)
        return "ok"

    result = await ctrl.run_with_timeout(active_turn())
    assert result == "ok"
    assert not cancel_event.is_set()
    assert ctrl.phase == TimeoutPhase.COMPLETED
    assert ctrl.timed_out_reason is None


async def test_pause_on_approval_freezes_idle_timer_and_resumes_cleanly() -> None:
    clock = FakeClock()
    cancel_event = asyncio.Event()
    policy = TimeoutPolicy(first_event_sec=5.0, idle_sec=10.0, abort_grace_sec=3.0, max_approval_wait_sec=50.0)
    ctrl = TurnTimeoutController(policy, cancel_event, clock, tick_sec=0.005)

    async def approval_turn() -> str:
        ctrl.mark_event()
        ctrl.set_approval_wait(True)
        assert ctrl.phase == TimeoutPhase.PAUSED_APPROVAL
        # Wait 30s (> idle_sec=10s, < max_approval_wait_sec=50s): must NOT time out.
        clock.advance(30.0)
        await asyncio.sleep(0.02)
        assert not cancel_event.is_set()
        # Resume idle clock; resets last_activity so another 8s (< idle_sec) succeeds.
        ctrl.set_approval_wait(False)
        assert ctrl.phase == TimeoutPhase.IDLE
        clock.advance(8.0)
        await asyncio.sleep(0.02)
        return "approved_and_done"

    result = await ctrl.run_with_timeout(approval_turn())
    assert result == "approved_and_done"
    assert not cancel_event.is_set()
    assert ctrl.phase == TimeoutPhase.COMPLETED
    assert ctrl.timed_out_reason is None


async def test_max_approval_wait_bounds_stuck_approval() -> None:
    clock = FakeClock()
    cancel_event = asyncio.Event()
    policy = TimeoutPolicy(first_event_sec=5.0, idle_sec=10.0, abort_grace_sec=2.0, max_approval_wait_sec=25.0)
    ctrl = TurnTimeoutController(policy, cancel_event, clock, tick_sec=0.005)

    async def stuck_approval() -> str:
        ctrl.mark_event()
        ctrl.set_approval_wait(True)
        clock.advance(26.0)
        await asyncio.wait_for(cancel_event.wait(), timeout=1.0)
        clock.advance(3.0)
        await asyncio.sleep(10.0)
        return "never"

    with pytest.raises(TimeoutError, match="paused_approval"):
        await ctrl.run_with_timeout(stuck_approval())

    assert ctrl.phase == TimeoutPhase.ABORTED
    assert ctrl.timed_out_reason == "paused_approval"


async def test_abort_grace_allows_cooperative_exit() -> None:
    clock = FakeClock()
    cancel_event = asyncio.Event()
    policy = TimeoutPolicy(first_event_sec=5.0, idle_sec=10.0, abort_grace_sec=10.0, max_approval_wait_sec=30.0)
    ctrl = TurnTimeoutController(policy, cancel_event, clock, tick_sec=0.005)

    async def cooperative_turn() -> str:
        ctrl.mark_event()
        clock.advance(11.0)  # exceed idle_sec
        await asyncio.wait_for(cancel_event.wait(), timeout=1.0)
        assert ctrl.phase == TimeoutPhase.ABORT_GRACE
        clock.advance(2.0)  # within abort_grace_sec=10.0
        return "graceful_partial"

    result = await ctrl.run_with_timeout(cooperative_turn())
    assert result == "graceful_partial"
    assert cancel_event.is_set()
    assert ctrl.timed_out_reason == "idle"
    assert ctrl.phase == TimeoutPhase.ABORT_GRACE


async def test_external_cancellation_is_not_swallowed() -> None:
    clock = FakeClock()
    cancel_event = asyncio.Event()
    ctrl = TurnTimeoutController(TimeoutPolicy(), cancel_event, clock, tick_sec=0.005)
    started = asyncio.Event()

    async def slow_turn() -> str:
        started.set()
        await asyncio.sleep(10.0)
        return "done"

    task = asyncio.create_task(ctrl.run_with_timeout(slow_turn()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


# --- Cron parser & evaluator tests ---


def test_parse_cron_expr_valid_patterns() -> None:
    spec = parse_cron_expr("*/15 9-17/2 1,15 * 1-5")
    assert spec.minutes == frozenset({0, 15, 30, 45})
    assert spec.hours == frozenset({9, 11, 13, 15, 17})
    assert spec.days_of_month == frozenset({1, 15})
    assert spec.months == frozenset(range(1, 13))
    assert spec.days_of_week == frozenset({1, 2, 3, 4, 5})

    sun_spec = parse_cron_expr("0 0 * * 7")
    assert sun_spec.days_of_week == frozenset({0})


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "* * * *",
        "* * * * * *",
        "*/0 * * * *",
        "*/-5 * * * *",
        "60 * * * *",
        "* 24 * * *",
        "* * 0 * *",
        "* * 32 * *",
        "* * * 13 *",
        "* * * * 8",
        "10-5 * * * *",
        "1,,2 * * * *",
        "5/15 * * * *",
        "NaN * * * *",
        "0 0 * * *\x00",
        "٠ * * * *",
    ],
)
def test_parse_cron_expr_rejects_invalid(bad_expr: str) -> None:
    with pytest.raises(ValueError):
        parse_cron_expr(bad_expr)


def test_next_cron_run_ms_edge_cases() -> None:
    # Strictly > after_ms even when after_ms is on an exact match.
    base = _utc_ms(2027, 1, 1, 10, 0, 0)
    assert next_cron_run_ms("*/15 * * * *", base) == _utc_ms(2027, 1, 1, 10, 15)

    # Mid-minute advances to next matching minute.
    mid = _utc_ms(2027, 1, 1, 10, 14, 30)
    assert next_cron_run_ms("*/15 * * * *", mid) == _utc_ms(2027, 1, 1, 10, 15)

    # Day of week: 2027-01-01 is Friday (dow=5); next Monday (dow=1) is 2027-01-04.
    assert next_cron_run_ms("30 8 * * 1", base) == _utc_ms(2027, 1, 4, 8, 30)

    # Impossible date Feb 31 raises ValueError within 4-year bound.
    with pytest.raises(ValueError, match="4 years"):
        next_cron_run_ms("0 0 31 2 *", base)

    # Rejects bool as after_ms.
    with pytest.raises(ValueError):
        next_cron_run_ms("* * * * *", True)  # type: ignore[arg-type]


# --- ScheduleStore SQLite tests ---


async def test_schedule_store_crud_and_persistence_across_instances(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "verkt.db")
    try:
        store1 = ScheduleStore(engine)
        await store1.ensure_schema()

        now = _utc_ms(2027, 1, 1, 10, 0)
        cron_rec = await store1.create_cron(
            chat_id=-10042,
            thread_id=7,
            workspace="/srv/work/demo",
            prompt="check status",
            cron_expr="*/15 * * * *",
            quiet_mode=True,
            now_ms=now,
        )
        once_rec = await store1.create_once(
            chat_id=99,
            thread_id=0,
            workspace="/srv/work/demo",
            prompt="one-shot reminder",
            run_at_ms=_utc_ms(2027, 1, 1, 10, 5),
            now_ms=now,
        )

        # Second store sharing the exact same SqliteEngine sees persisted rows.
        store2 = ScheduleStore(engine)
        all_rows = await store2.list_schedules()
        assert [r.schedule_id for r in all_rows] == [once_rec.schedule_id, cron_rec.schedule_id]
        assert cron_rec.next_run_ms == _utc_ms(2027, 1, 1, 10, 15)
        assert cron_rec.quiet_mode is True

        filtered = await store2.list_schedules(chat_id=-10042, thread_id=7)
        assert [r.schedule_id for r in filtered] == [cron_rec.schedule_id]

        assert await store2.set_enabled(cron_rec.schedule_id, False) is True
        assert await store2.set_enabled("missing_id", True) is False
        disabled = (await store2.list_schedules(chat_id=-10042))[0]
        assert disabled.enabled is False

        assert await store2.delete_schedule(once_rec.schedule_id) is True
        assert await store2.delete_schedule(once_rec.schedule_id) is False
        assert len(await store2.list_schedules()) == 1
    finally:
        await engine.close()


async def test_claim_due_schedules_atomic_at_most_once_and_no_backfill_storm(tmp_path: Path) -> None:
    engine = SqliteEngine(tmp_path / "sched.db")
    try:
        store = ScheduleStore(engine)
        await store.ensure_schema()

        created = _utc_ms(2027, 1, 1, 10, 0)
        cron_rec = await store.create_cron(1, 0, "/ws", "heartbeat", "*/15 * * * *", now_ms=created)
        once_rec = await store.create_once(1, 0, "/ws", "once-job", _utc_ms(2027, 1, 1, 10, 10), now_ms=created)

        # Simulate restart 3 hours later (missed 12 cron slots): must fire ONCE and advance past now_ms!
        restart_ms = _utc_ms(2027, 1, 1, 13, 2, 10)
        first_claim, second_claim = await asyncio.gather(
            store.claim_due_schedules(restart_ms),
            store.claim_due_schedules(restart_ms + 20_000),  # same minute slot
        )
        total_claimed = first_claim + second_claim
        assert sorted(r.schedule_id for r in total_claimed) == sorted([cron_rec.schedule_id, once_rec.schedule_id])

        # Another call in the same minute slot yields nothing.
        assert await store.claim_due_schedules(restart_ms + 30_000) == []

        # Verify DB state: cron advanced to 13:15 (no backfill), once disabled.
        rows = {r.schedule_id: r for r in await store.list_schedules()}
        assert rows[cron_rec.schedule_id].enabled is True
        assert rows[cron_rec.schedule_id].next_run_ms == _utc_ms(2027, 1, 1, 13, 15)
        assert rows[cron_rec.schedule_id].last_fired_slot == restart_ms // 60_000
        assert rows[once_rec.schedule_id].enabled is False
        assert rows[once_rec.schedule_id].last_fired_slot == restart_ms // 60_000

        # Calling at 13:14 still yields nothing; calling at 13:15 fires cron once.
        assert await store.claim_due_schedules(_utc_ms(2027, 1, 1, 13, 14, 59)) == []
        next_claimed = await store.claim_due_schedules(_utc_ms(2027, 1, 1, 13, 15, 0))
        assert [r.schedule_id for r in next_claimed] == [cron_rec.schedule_id]
        assert next_claimed[0].next_run_ms == _utc_ms(2027, 1, 1, 13, 30)
    finally:
        await engine.close()

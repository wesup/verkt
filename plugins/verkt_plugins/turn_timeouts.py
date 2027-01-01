"""Three-phase monotonic turn timeout controller with approval-wait pause and abort grace."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from verkt.domain.models import require_pos_finite_float

T = TypeVar("T")

__all__ = [
    "TimeoutPhase",
    "TimeoutPolicy",
    "TurnTimeoutController",
]


class TimeoutPhase(StrEnum):
    """Lifecycle phase of a turn timeout controller."""

    FIRST_EVENT = "first_event"
    IDLE = "idle"
    PAUSED_APPROVAL = "paused_approval"
    ABORT_GRACE = "abort_grace"
    ABORTED = "aborted"
    COMPLETED = "completed"


@dataclass(frozen=True)
class TimeoutPolicy:
    """Strict positive-finite timeout budgets (in seconds) for a turn."""

    first_event_sec: float = 45.0
    idle_sec: float = 90.0
    abort_grace_sec: float = 10.0
    max_approval_wait_sec: float = 150.0

    def __post_init__(self) -> None:
        require_pos_finite_float("first_event_sec", self.first_event_sec)
        require_pos_finite_float("idle_sec", self.idle_sec)
        require_pos_finite_float("abort_grace_sec", self.abort_grace_sec)
        require_pos_finite_float("max_approval_wait_sec", self.max_approval_wait_sec)


def _req_instance[U](name: str, val: object, expected: type[U]) -> U:
    if not isinstance(val, expected):
        raise TypeError(f"{name} must be a {expected.__name__}, got {type(val).__name__}")
    return val


def _req_finite_float(val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"clock must return a finite float, got {val!r}")
    return float(val)


def _req_bool(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool, got {type(val).__name__}")
    return val


class TurnTimeoutController:
    """Monitors an async turn across first_event, idle, paused_approval, and abort_grace phases."""

    def __init__(
        self,
        policy: TimeoutPolicy,
        cancel_event: asyncio.Event,
        clock: Callable[[], float] = time.monotonic,
        *,
        tick_sec: float = 0.05,
    ) -> None:
        self._policy = _req_instance("policy", policy, TimeoutPolicy)
        self._cancel_event = _req_instance("cancel_event", cancel_event, asyncio.Event)
        if not callable(clock):
            raise TypeError("clock must be callable")
        require_pos_finite_float("tick_sec", tick_sec)

        self._clock = clock
        self._tick_sec = float(tick_sec)
        now = self._now()
        self._started_at: float = now
        self._last_activity: float = now
        self._pause_started: float | None = None
        self._grace_started: float | None = None
        self._phase: TimeoutPhase = TimeoutPhase.FIRST_EVENT
        self._timed_out_reason: str | None = None

    def _now(self) -> float:
        return _req_finite_float(self._clock())

    @property
    def phase(self) -> TimeoutPhase:
        return self._phase

    @property
    def timed_out_reason(self) -> str | None:
        return self._timed_out_reason

    def mark_event(self) -> None:
        """Record turn activity; transitions first_event -> idle and resets last_activity."""
        if self._phase in (TimeoutPhase.ABORT_GRACE, TimeoutPhase.ABORTED, TimeoutPhase.COMPLETED):
            return
        now = self._now()
        self._last_activity = now
        if self._phase == TimeoutPhase.FIRST_EVENT:
            self._phase = TimeoutPhase.IDLE

    def set_approval_wait(self, waiting: bool) -> None:
        """Freeze idle clock while awaiting approval (True) or resume idle clock (False)."""
        flag = _req_bool("waiting", waiting)
        if self._phase in (TimeoutPhase.ABORT_GRACE, TimeoutPhase.ABORTED, TimeoutPhase.COMPLETED):
            return
        now = self._now()
        if flag:
            if self._phase != TimeoutPhase.PAUSED_APPROVAL:
                self._phase = TimeoutPhase.PAUSED_APPROVAL
                self._pause_started = now
        elif self._phase == TimeoutPhase.PAUSED_APPROVAL:
            self._phase = TimeoutPhase.IDLE
            self._pause_started = None
            self._last_activity = now

    def _check_expired(self, now: float) -> str | None:
        if self._phase == TimeoutPhase.FIRST_EVENT:
            if (now - self._started_at) > self._policy.first_event_sec:
                return TimeoutPhase.FIRST_EVENT.value
            return None
        if self._phase == TimeoutPhase.IDLE:
            if (now - self._last_activity) > self._policy.idle_sec:
                return TimeoutPhase.IDLE.value
            return None
        if self._phase == TimeoutPhase.PAUSED_APPROVAL:
            if self._pause_started is not None and (now - self._pause_started) > self._policy.max_approval_wait_sec:
                return TimeoutPhase.PAUSED_APPROVAL.value
            return None
        return None

    async def _watchdog(self) -> str:
        while True:
            await asyncio.sleep(self._tick_sec)
            now = self._now()
            reason = self._check_expired(now)
            if reason is not None:
                self._timed_out_reason = reason
                self._grace_started = now
                self._phase = TimeoutPhase.ABORT_GRACE
                self._cancel_event.set()
                return reason

    async def _wait_abort_grace(self, work_task: asyncio.Task[T]) -> bool:
        grace_started = self._grace_started if self._grace_started is not None else self._now()
        while not work_task.done():
            if (self._now() - grace_started) > self._policy.abort_grace_sec:
                return False
            await asyncio.wait({work_task}, timeout=self._tick_sec)
        return True

    async def run_with_timeout(self, coro: Awaitable[T]) -> T:
        """Run an awaitable under the 3-phase timeout policy without swallowing CancelledError."""
        now = self._now()
        self._started_at = now
        self._last_activity = now
        self._pause_started = None
        self._grace_started = None
        self._phase = TimeoutPhase.FIRST_EVENT
        self._timed_out_reason = None

        async def _runner() -> T:
            return await coro

        work_task: asyncio.Task[T] = asyncio.create_task(_runner())
        watchdog_task: asyncio.Task[str] = asyncio.create_task(self._watchdog())
        try:
            done, _ = await asyncio.wait({work_task, watchdog_task}, return_when=asyncio.FIRST_COMPLETED)
            if watchdog_task not in done:
                watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watchdog_task
                result = work_task.result()
                self._phase = TimeoutPhase.COMPLETED
                return result

            reason = watchdog_task.result()
            if await self._wait_abort_grace(work_task):
                return work_task.result()

            self._phase = TimeoutPhase.ABORTED
            work_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await work_task
            raise TimeoutError(f"Turn timed out in {reason}")
        except asyncio.CancelledError:
            watchdog_task.cancel()
            work_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog_task
            with contextlib.suppress(asyncio.CancelledError):
                await work_task
            raise
        finally:
            if not watchdog_task.done():
                watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watchdog_task

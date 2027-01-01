"""Sliding-window Runaway Doom-Loop Breaker (SPEC §3.3 item 5)."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass

from verkt.context.prefix import require_str
from verkt.domain.models import require_pos_int


def _require_bool(name: str, val: object) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be bool, got {type(val).__name__}")
    return val


@dataclass(frozen=True, slots=True)
class DoomLoopState:
    tripped: bool
    reason: str | None
    warning_message: str | None
    hard_stop: bool = False


class DoomLoopBreaker:
    """Detects repeated identical or alternating tool calls without workspace state progress."""

    def __init__(
        self, window_size: int = 16, repeat_limit: int = 3, readonly_repeat_limit: int = 4, hard_stop_limit: int = 6,
    ) -> None:
        require_pos_int("window_size", window_size)
        require_pos_int("repeat_limit", repeat_limit)
        require_pos_int("readonly_repeat_limit", readonly_repeat_limit)
        require_pos_int("hard_stop_limit", hard_stop_limit)
        self._window: deque[tuple[str, str, str]] = deque(maxlen=window_size)
        self._repeat_limit = repeat_limit
        self._readonly_repeat_limit = readonly_repeat_limit
        self._hard_stop_limit = hard_stop_limit
        self._last_state_hash: str | None = None

    def reset(self) -> None:
        self._window.clear()
        self._last_state_hash = None

    def record(
        self, tool_name: str, args_canonical_json: str, workspace_state_hash: str, *, is_read_only: bool = False
    ) -> DoomLoopState:
        require_str("tool_name", tool_name, non_empty=True)
        require_str("args_canonical_json", args_canonical_json)
        require_str("workspace_state_hash", workspace_state_hash, non_empty=True)
        ro = _require_bool("is_read_only", is_read_only)

        if self._last_state_hash is not None and workspace_state_hash != self._last_state_hash:
            self._window.clear()
        self._last_state_hash = workspace_state_hash

        args_hash = hashlib.sha256(args_canonical_json.encode("utf-8")).hexdigest()
        key = (tool_name, args_hash, workspace_state_hash)
        self._window.append(key)

        count = sum(1 for entry in self._window if entry == key)
        limit = self._readonly_repeat_limit if ro else self._repeat_limit
        kind = "read-only" if ro else "state-changing"
        if count >= self._hard_stop_limit:
            msg = f"[DOOM_LOOP_HARD_STOP] {kind} tool {tool_name!r} repeated {count} times; terminating."
            return DoomLoopState(True, "DOOM_LOOP_HARD_STOP", msg, hard_stop=True)
        win = list(self._window)
        if len(win) >= 6 and win[-6] == win[-4] == win[-2] and win[-5] == win[-3] == win[-1] and win[-6] != win[-5]:
            msg = f"[DOOM_LOOP_HARD_STOP] alternating cycle on {tool_name!r} repeated 3 times; terminating."
            return DoomLoopState(True, "DOOM_LOOP_HARD_STOP", msg, hard_stop=True)
        if count >= limit:
            msg = (
                f"[DOOM_LOOP_TRIPPED] {kind} tool {tool_name!r} repeated {count} times "
                "with unchanged workspace state; switch strategy."
            )
            return DoomLoopState(True, "DOOM_LOOP_TRIPPED", msg, hard_stop=False)
        if len(win) >= 4 and win[-4] == win[-2] and win[-3] == win[-1] and win[-4] != win[-3]:
            msg = (
                f"[DOOM_LOOP_TRIPPED] alternating cycle detected on {tool_name!r} "
                "with unchanged workspace state; switch strategy."
            )
            return DoomLoopState(True, "DOOM_LOOP_TRIPPED", msg, hard_stop=False)
        return DoomLoopState(False, None, None, hard_stop=False)

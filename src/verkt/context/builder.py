"""Append-only ContextBuilder and 75% epoch compaction planner."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from verkt.context.prefix import FrozenPrefix, estimate_tokens, require_str
from verkt.domain.models import require_nonneg_int, require_pos_finite_float, require_pos_int


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    needed: bool
    next_epoch: int
    compacted_turns: list[dict[str, Any]]
    estimated_tokens: int


def _estimate_turn_tokens(turn: dict[str, Any]) -> int:
    return estimate_tokens(json.dumps(turn, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _compact_tool_turn(turn: dict[str, Any]) -> dict[str, Any]:
    artifact_id = turn.get("offload_artifact_id") or turn.get("artifact_id") or "inline"
    compacted = dict(turn)
    compacted["content"] = f"[COMPACTED_TOOL_OUTPUT artifact_id={artifact_id}]"
    return compacted


class ContextBuilder:
    """Assembles (frozen_prefix, timeline, ephemeral_tail) and plans epoch compaction."""

    def __init__(self, max_context_tokens: int, compaction_ratio: float = 0.75, keep_recent_turns: int = 6) -> None:
        require_pos_int("max_context_tokens", max_context_tokens)
        require_pos_finite_float("compaction_ratio", compaction_ratio)
        if compaction_ratio > 1.0:
            raise ValueError(f"compaction_ratio must be <= 1.0, got {compaction_ratio!r}")
        require_nonneg_int("keep_recent_turns", keep_recent_turns)
        self._max_context_tokens = max_context_tokens
        self._compaction_ratio = compaction_ratio
        self._keep_recent_turns = keep_recent_turns

    def build_request(
        self,
        prefix: FrozenPrefix,
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[str] = (),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Return (frozen_prefix_msgs, timeline_msgs, ephemeral_tail_msgs) without mutating inputs."""
        tail_msgs = [
            {"role": "system", "content": s}
            for note in ephemeral_tail
            if (s := require_str("ephemeral_tail item", note).strip())
        ]
        return prefix.to_messages(), [dict(t) for t in timeline], tail_msgs

    def check_compaction(
        self, prefix: FrozenPrefix, timeline: Sequence[dict[str, Any]], current_epoch: int
    ) -> CompactionPlan:
        """Trigger epoch compaction when total estimated tokens >= max_context_tokens * compaction_ratio."""
        require_nonneg_int("current_epoch", current_epoch)
        total_tokens = prefix.token_estimate + sum(_estimate_turn_tokens(t) for t in timeline)
        threshold = int(self._max_context_tokens * self._compaction_ratio)
        if total_tokens < threshold:
            return CompactionPlan(False, current_epoch, [dict(t) for t in timeline], total_tokens)

        cutoff = max(0, len(timeline) - self._keep_recent_turns)
        compacted = [
            _compact_tool_turn(turn) if (idx < cutoff and turn.get("role") == "tool") else dict(turn)
            for idx, turn in enumerate(timeline)
        ]
        return CompactionPlan(True, current_epoch + 1, compacted, total_tokens)

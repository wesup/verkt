"""Append-only ContextBuilder and 75% epoch compaction planner."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from verkt.context.prefix import FrozenPrefix, estimate_tokens, require_str
from verkt.domain.models import require_nonneg_int, require_pos_finite_float, require_pos_int


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    needed: bool
    next_epoch: int
    compacted_turns: list[dict[str, Any]]
    estimated_tokens: int


def _estimate_turn_tokens(turn: dict[str, Any]) -> int:
    c: object = turn.get("content")
    if not isinstance(c, list):
        return estimate_tokens(json.dumps(turn, sort_keys=True, separators=(",", ":"), allow_nan=False))
    toks = 4
    for raw in cast(list[object], c):
        if isinstance(raw, dict):
            b = cast(dict[str, Any], raw)
            bt = b.get("type")
            toks += 1000 if bt in ("image", "document") else estimate_tokens(
                str(b.get("text", "")) if bt == "text" else json.dumps(b, sort_keys=True, separators=(",", ":"))
            )
    return toks


def _shrink_text(text: str, role: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = min(400, max(1, max_chars // 3))
    omitted = len(text) - 2 * keep
    if omitted <= 0:
        return text
    return f"{text[:keep]}\n... [COMPACTED_TURN role={role} omitted_chars={omitted}] ...\n{text[-keep:]}"


def _compact_block(raw: object, role: str, max_chars: int) -> Any:
    if not isinstance(raw, dict):
        return raw
    b = cast(dict[str, Any], raw)
    if b.get("type") == "text" and isinstance(b.get("text"), str):
        return {**b, "text": _shrink_text(b["text"], role, max_chars)}
    return dict(b)


def _compact_turn(turn: dict[str, Any], max_old_turn_chars: int) -> dict[str, Any]:
    role = turn.get("role")
    if role == "tool":
        artifact_id = turn.get("offload_artifact_id") or turn.get("artifact_id") or "inline"
        return {**turn, "content": f"[COMPACTED_TOOL_OUTPUT artifact_id={artifact_id}]"}
    content: object = turn.get("content")
    if role in ("user", "assistant"):
        if isinstance(content, str):
            return {**turn, "content": _shrink_text(content, role, max_old_turn_chars)}
        if isinstance(content, list):
            blks = [_compact_block(b, role, max_old_turn_chars) for b in cast(list[object], content)]
            return {**turn, "content": blks}
    return dict(turn)


class ContextBuilder:
    """Assembles (frozen_prefix, timeline, ephemeral_tail) and plans epoch compaction."""

    def __init__(
        self, max_context_tokens: int, compaction_ratio: float = 0.75,
        keep_recent_turns: int = 6, max_old_turn_chars: int = 1200,
    ) -> None:
        require_pos_int("max_context_tokens", max_context_tokens)
        require_pos_finite_float("compaction_ratio", compaction_ratio)
        if compaction_ratio > 1.0:
            raise ValueError(f"compaction_ratio must be <= 1.0, got {compaction_ratio!r}")
        require_nonneg_int("keep_recent_turns", keep_recent_turns)
        require_pos_int("max_old_turn_chars", max_old_turn_chars)
        self._max_context_tokens = max_context_tokens
        self._compaction_ratio = compaction_ratio
        self._keep_recent_turns = keep_recent_turns
        self._max_old_turn_chars = max_old_turn_chars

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
            _compact_turn(turn, self._max_old_turn_chars) if idx < cutoff else dict(turn)
            for idx, turn in enumerate(timeline)
        ]
        return CompactionPlan(True, current_epoch + 1, compacted, total_tokens)

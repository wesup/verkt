"""KV-cache invariant FrozenPrefix builder and deterministic token estimator."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from verkt.domain.models import ModelProfile, require_nonneg_int, require_pos_int

GUIDED_PLAN_INSTRUCTION = (
    "\n\n[GUIDED_WORKFLOW]\n"
    "1. Restate the task goal and constraints.\n"
    "2. Draft a concise numbered step-by-step plan.\n"
    "3. Execute one verified step at a time and check outputs before continuing."
)


def require_str(name: str, val: object, *, non_empty: bool = False) -> str:
    if not isinstance(val, str):
        raise TypeError(f"{name} must be str, got {type(val).__name__}")
    if non_empty and not val.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return val


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token, 0 for empty string)."""
    s = require_str("text", text)
    return 0 if not s else max(1, (len(s) + 3) // 4)


def _truncate_pinned_memory(items: Sequence[str], max_pinned_tokens: int) -> str:
    if max_pinned_tokens == 0 or not items:
        return ""
    cleaned = [s for item in items if (s := require_str("pinned_memory item", item).strip())]
    if not cleaned:
        return ""
    max_chars, used = max_pinned_tokens * 4, 0
    parts: list[str] = []
    for entry in cleaned:
        sep = 1 if parts else 0
        if used + sep + len(entry) <= max_chars:
            parts.append(entry)
            used += sep + len(entry)
            continue
        rem = max_chars - used - sep
        if rem > 0 and (snippet := entry[:rem].rstrip()):
            parts.append(snippet)
        break
    return "\n".join(parts)


def _require_profile(val: object) -> ModelProfile:
    if not isinstance(val, ModelProfile):
        raise ValueError(f"profile must be ModelProfile, got {val!r}")
    return val


@dataclass(frozen=True, slots=True)
class FrozenPrefix:
    """100% static prompt prefix invariant across an entire compaction epoch."""

    system_text: str
    pinned_memory_text: str
    tools_canonical_json: str
    profile: ModelProfile
    prefix_hash: str
    token_estimate: int

    def to_messages(self) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": self.system_text}]
        if self.pinned_memory_text:
            msgs.append({"role": "system", "content": self.pinned_memory_text})
        return msgs


def build_frozen_prefix(
    *,
    core_instructions: str,
    tools: Sequence[dict[str, Any]],
    pinned_memory: Sequence[str] = (),
    profile: ModelProfile = ModelProfile.FRONTIER,
    max_turn0_tokens: int = 2500,
    max_pinned_tokens: int = 700,
) -> FrozenPrefix:
    """Build deterministic, KV-cache invariant FrozenPrefix with Turn-0 token cap."""
    system_text = require_str("core_instructions", core_instructions, non_empty=True).strip()
    validated_profile = _require_profile(profile)
    require_pos_int("max_turn0_tokens", max_turn0_tokens)
    require_nonneg_int("max_pinned_tokens", max_pinned_tokens)

    if validated_profile == ModelProfile.GUIDED:
        system_text = f"{system_text}{GUIDED_PLAN_INSTRUCTION}"

    pinned_text = _truncate_pinned_memory(pinned_memory, max_pinned_tokens)
    tools_json = json.dumps(list(tools), sort_keys=True, separators=(",", ":"), allow_nan=False)
    tok_est = estimate_tokens(system_text) + estimate_tokens(pinned_text) + estimate_tokens(tools_json)
    if tok_est > max_turn0_tokens:
        raise ValueError(f"Turn-0 FrozenPrefix exceeds cap: {tok_est} > {max_turn0_tokens} tokens")

    canonical = json.dumps([system_text, pinned_text, tools_json], separators=(",", ":"), ensure_ascii=False)
    prefix_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return FrozenPrefix(system_text, pinned_text, tools_json, validated_profile, prefix_hash, tok_est)

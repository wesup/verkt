"""Context engine: KV-cache invariant FrozenPrefix, Offloader, Doom-Loop, Compaction."""

from __future__ import annotations

from verkt.context.builder import CompactionPlan, ContextBuilder
from verkt.context.doom_loop import DoomLoopBreaker, DoomLoopState
from verkt.context.offload import OffloadResult, OutputOffloader
from verkt.context.prefix import FrozenPrefix, build_frozen_prefix, estimate_tokens

__all__ = [
    "CompactionPlan", "ContextBuilder", "DoomLoopBreaker", "DoomLoopState",
    "FrozenPrefix", "OffloadResult", "OutputOffloader", "build_frozen_prefix", "estimate_tokens",
]

"""Verkt execution kernel: 4-phase loop, fencing leases, crash recovery, and DI ports."""

from __future__ import annotations

from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import (
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    ContextPort,
    KernelDeps,
    RunRequest,
    RunResult,
    RunSessionStore,
    StepBudgetPolicy,
    ToolExecOutcome,
    ToolExecutionPort,
    TurnControl,
    TurnHooks,
)
from verkt.kernel.recovery import ORPHAN_CONTENT, RecoveryReport, recover_all_orphaned_runs, recover_orphaned_intents

__all__ = [
    "ContextCompactionOutcome", "ContextDoomOutcome", "ContextOffloadOutcome", "ContextPort", "KernelDeps",
    "KernelEngine", "ORPHAN_CONTENT", "RecoveryReport", "RunRequest", "RunResult", "RunSessionStore",
    "StepBudgetPolicy", "ToolExecOutcome", "ToolExecutionPort", "TurnControl", "TurnHooks",
    "recover_all_orphaned_runs", "recover_orphaned_intents",
]

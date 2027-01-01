"""Kernel dependency-inversion ports, request/result types, and DI bundle."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from verkt.domain.models import (
    BoundaryFacts,
    ContentBlock,
    LlmCallPurpose,
    ModelProfile,
    PolicyDecision,
    RiskTier,
    RunPhase,
    TaintLevel,
    ToolIntent,
    TurnBudgetSnapshot,
)
from verkt.domain.protocols import (
    CostLedger,
    LaneLeaseStore,
    ModelBackend,
    PolicyEnforcementPoint,
    SandboxBackend,
    SecurityAuditStore,
    StopGateVerifier,
    ToolIntentStore,
)
from verkt.domain.security import ExecutionGrant, OwnerMandate


def default_clock_ms() -> int:
    return int(time.time() * 1000)


@runtime_checkable
class RunSessionStore(Protocol):
    async def ensure_session(
        self, *, session_id: str, lane_key: str, channel_id: str, workspace_root: str,
        model_profile: str, prefix_hash: str, now_ms: int,
    ) -> int: ...

    async def get_run_budget(self, run_id: str) -> TurnBudgetSnapshot | None: ...

    async def create_run(
        self, *, run_id: str, root_run_id: str, parent_run_id: str | None, session_id: str,
        role: str, grant: ExecutionGrant, taint_level: TaintLevel, worktree_path: str | None, now_ms: int,
    ) -> None: ...

    async def update_run(
        self, run_id: str, *, phase: RunPhase | None = None, taint_level: TaintLevel | None = None,
        step_count: int | None = None, finished_at_ms: int | None = None,
        error_code: str | None = None, error_detail: str | None = None,
        taint_reason: str | None = None,
    ) -> None: ...

    async def append_turn(
        self, *, session_id: str, run_id: str, lane_key: str, lease_token: str,
        compaction_epoch: int, role: str, content_json: str, taint_level: TaintLevel,
        prefix_hash: str, now_ms: int, tool_call_id: str | None = None,
        offload_artifact_id: str | None = None,
    ) -> int: ...

    async def load_turns(self, session_id: str, compaction_epoch: int) -> list[dict[str, Any]]: ...
    async def list_dispatched_intents(self, run_id: str | None = None) -> list[dict[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class ToolExecOutcome:
    exit_code: int
    output: str
    output_taint: TaintLevel
    boundary_facts: BoundaryFacts
    duration_ms: int


@runtime_checkable
class ToolExecutionPort(Protocol):
    def repair_args(self, raw: str) -> dict[str, Any]: ...
    def classify(
        self, tool_name: str, args: dict[str, Any], workspace_root: str,
    ) -> tuple[RiskTier, tuple[str, ...]]: ...
    async def execute(
        self, intent: ToolIntent, args: dict[str, Any], *, grant: ExecutionGrant, cwd: str,
        dispatch_subcall: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecOutcome: ...


@dataclass(frozen=True, slots=True)
class ContextOffloadOutcome:
    preview_text: str
    artifact_id: str | None


@dataclass(frozen=True, slots=True)
class ContextDoomOutcome:
    tripped: bool
    reason: str | None
    warning_message: str | None
    hard_stop: bool = False


@dataclass(frozen=True, slots=True)
class ContextCompactionOutcome:
    needed: bool
    next_epoch: int
    compacted_turns: list[dict[str, Any]]
    estimated_tokens: int


@runtime_checkable
class ContextPort(Protocol):
    @property
    def prefix_hash(self) -> str: ...
    @property
    def tools(self) -> Sequence[dict[str, Any]]: ...
    def build_request(
        self, timeline: Sequence[dict[str, Any]], ephemeral_tail: Sequence[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]: ...
    def check_compaction(
        self, timeline: Sequence[dict[str, Any]], current_epoch: int,
    ) -> ContextCompactionOutcome: ...
    async def offload(
        self, session_id: str, run_id: str | None, kind: str, raw_text: str, now_ms: int,
    ) -> ContextOffloadOutcome: ...
    def record_doom_loop(
        self, tool_name: str, args_canonical_json: str, workspace_state_hash: str, *, is_read_only: bool,
    ) -> ContextDoomOutcome: ...


@dataclass(frozen=True, slots=True)
class KernelDeps:
    model: ModelBackend
    pep: PolicyEnforcementPoint
    sandbox: SandboxBackend
    leases: LaneLeaseStore
    intents: ToolIntentStore
    ledger: CostLedger
    audit: SecurityAuditStore
    sessions: RunSessionStore
    tools: ToolExecutionPort
    context: ContextPort
    stop_gate: StopGateVerifier | None = None
    ingress_sanitizer: Callable[[str], str] | None = None
    mandate_provider: Callable[[ToolIntent, PolicyDecision], Awaitable[OwnerMandate | None]] | None = None
    workspace_hasher: Callable[[str], str] | None = None
    clock_ms: Callable[[], int] = default_clock_ms


@dataclass(frozen=True, slots=True)
class RunRequest:
    session_id: str
    lane_key: str
    prompt: str
    grant: ExecutionGrant
    run_id: str = ""
    root_run_id: str | None = None
    parent_run_id: str | None = None
    role: Literal["primary", "subagent_ro", "subagent_worktree"] = "primary"
    channel_id: str = "cli"
    model_profile: ModelProfile = ModelProfile.FRONTIER
    initial_taint: TaintLevel = TaintLevel.TRUSTED_USER
    worktree_path: str | None = None
    base_ref: str = "HEAD"
    purpose: LlmCallPurpose | None = None
    content_blocks: tuple[ContentBlock, ...] = ()


@dataclass(frozen=True, slots=True)
class TurnHooks:
    on_step: Callable[[int, RunPhase], Awaitable[None] | None] | None = None
    on_tool_start: Callable[[str, str, dict[str, Any]], Awaitable[None] | None] | None = None
    on_tool_end: Callable[[str, str, int, int], Awaitable[None] | None] | None = None
    on_delta: Callable[[str], Awaitable[None] | None] | None = None
    on_approval_wait: Callable[[bool], Awaitable[None] | None] | None = None


@dataclass(slots=True)
class TurnControl:
    cancel_event: asyncio.Event | None = None
    steer_queue: asyncio.Queue[str] | None = None
    hooks: TurnHooks | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    run_id: str
    session_id: str
    phase: RunPhase
    final_output: str
    taint_level: TaintLevel
    step_count: int
    error_code: str | None = None
    error_detail: str | None = None

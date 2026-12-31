"""Twelve architectural boundary Protocols (Inversion of Control, pure stdlib)."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Event
from typing import Any, Literal, Protocol, runtime_checkable

from verkt.domain.models import (
    BoundaryFacts,
    CapabilityMatrix,
    LlmCallPurpose,
    LlmUsage,
    MemoryFact,
    MemoryQuery,
    PolicyDecision,
    TaintLevel,
    ToolIntent,
    ToolReceipt,
    TurnBudgetSnapshot,
)
from verkt.domain.security import ExecutionGrant, OwnerMandate


@runtime_checkable
class SandboxBackend(Protocol):
    def probe(self) -> BoundaryFacts: ...
    def run(
        self, argv: Sequence[str], *, grant: ExecutionGrant, cwd: str, require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (), extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"", cancel_event: Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]: ...


@runtime_checkable
class PolicyEnforcementPoint(Protocol):
    def authorize(
        self, intent: ToolIntent, *, grant: ExecutionGrant, current_taint: TaintLevel,
        mandate: OwnerMandate | None = None, now_ms: int | None = None,
    ) -> PolicyDecision: ...


@runtime_checkable
class ModelBackend(Protocol):
    def capabilities(self) -> CapabilityMatrix: ...
    async def complete(
        self, *, frozen_prefix: Sequence[dict[str, Any]], timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (), tools: Sequence[dict[str, Any]], purpose: LlmCallPurpose,
    ) -> tuple[dict[str, Any], LlmUsage]: ...


@runtime_checkable
class LaneLeaseStore(Protocol):
    async def acquire(self, lane_key: str, run_id: str, ttl_ms: int, now_ms: int) -> str: ...
    async def heartbeat(self, lane_key: str, run_id: str, lease_token: str, ttl_ms: int, now_ms: int) -> bool: ...
    async def verify_fencing(self, lane_key: str, run_id: str, lease_token: str, now_ms: int) -> bool: ...
    async def release(self, lane_key: str, run_id: str, lease_token: str) -> None: ...


@runtime_checkable
class MandateNonceStore(Protocol):
    async def consume_once(self, mandate: OwnerMandate, now_ms: int) -> bool: ...


@runtime_checkable
class SecurityAuditStore(Protocol):
    async def log_event(
        self, event_type: str, detail: dict[str, Any], *, now_ms: int,
        run_id: str | None = None, session_id: str | None = None,
    ) -> None: ...


@runtime_checkable
class ArtifactStore(Protocol):
    async def store_redacted(
        self, session_id: str, run_id: str | None, kind: str, content: bytes, token_estimate: int, now_ms: int,
    ) -> str: ...


@runtime_checkable
class CostLedger(Protocol):
    async def record_call(
        self, *, call_id: str, run_id: str, root_run_id: str, session_id: str, purpose: LlmCallPurpose,
        provider_id: str, model_id: str, prefix_hash: str, prev_prefix_hash: str | None,
        usage: LlmUsage, now_ms: int,
    ) -> TurnBudgetSnapshot: ...


@runtime_checkable
class ToolIntentStore(Protocol):
    async def record_intent(
        self, intent: ToolIntent, decision: PolicyDecision, *, lane_key: str, lease_token: str,
        now_ms: int, mandate: OwnerMandate | None = None,
    ) -> str: ...
    async def bump_attempt(self, intent_id: str, now_ms: int) -> int: ...
    async def record_receipt(self, receipt: ToolReceipt, *, status: str, now_ms: int) -> None: ...


@runtime_checkable
class MemoryStore(Protocol):
    async def upsert(self, fact: MemoryFact) -> str: ...
    async def recall(self, query: MemoryQuery) -> Sequence[MemoryFact]: ...


@runtime_checkable
class StopGateVerifier(Protocol):
    def verify_worktree(self, worktree_path: str, base_ref: str) -> tuple[bool, Sequence[str]]: ...


@runtime_checkable
class RpcChannelPlugin(Protocol):
    plugin_id: str
    protocol_version: Literal["1.0"]
    async def send_message(self, channel_id: str, text: str) -> None: ...
    async def request_owner_approval(
        self, channel_id: str, *, challenge_id: str, run_id: str, action_summary: str, action_hash: str, ttl_sec: int,
    ) -> dict[str, Any] | None: ...

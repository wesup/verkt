"""
Verkt Clean-Slate Domain Contracts (Rev 1.1 — Post Pre-Code Architect Review).

Pure Python 3.12+ stdlib — ZERO external dependencies.
Layer rule: `domain` NEVER imports `storage`, `llm`, `sandbox`, `rpc`, or third-party libs.
Wire-boundary adapters validate untrusted JSON with Pydantic v2 and construct these
immutable domain value objects.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence, runtime_checkable


MAX_MANDATE_TTL_MS = 300_000  # 300 seconds hard upper bound


def _require_pos_int(name: str, val: int) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a strictly positive int, got {val!r}")


def _require_nonneg_int(name: str, val: int) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")


def _require_pos_finite_float(name: str, val: float) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a strictly positive finite float, got {val!r}")


def _require_nonneg_finite_float(name: str, val: float) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {val!r}")


def _norm_path(raw: str) -> Path:
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid path: {raw!r}")
    return Path(raw).resolve(strict=False)


def _is_within_any(candidate: Path, allowed_roots: Sequence[Path]) -> bool:
    return any(candidate.is_relative_to(root) for root in allowed_roots)


# ---------------------------------------------------------------------------
# 1. Core Enums (Fail-Closed Closed Sets)
# ---------------------------------------------------------------------------

class RunPhase(StrEnum):
    INGRESS = "INGRESS"
    ADMIT = "ADMIT"
    STEP_LOOP = "STEP_LOOP"
    SETTLE = "SETTLE"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaintLevel(StrEnum):
    TRUSTED_SYSTEM = "TRUSTED_SYSTEM"
    TRUSTED_USER = "TRUSTED_USER"
    UNTRUSTED_DATA = "UNTRUSTED_DATA"

    def escalate(self, incoming: TaintLevel) -> TaintLevel:
        """Monotonic sticky escalation: once UNTRUSTED_DATA, never downgrades within a run."""
        order = {
            TaintLevel.TRUSTED_SYSTEM: 0,
            TaintLevel.TRUSTED_USER: 1,
            TaintLevel.UNTRUSTED_DATA: 2,
        }
        return self if order[self] >= order[incoming] else incoming


class RiskTier(StrEnum):
    RO = "RO"
    RW_WORKTREE = "RW_WORKTREE"
    TIER3_EXTERNAL = "TIER3_EXTERNAL"


class IsolationState(StrEnum):
    VERIFIED = "verified"
    CONFIGURED = "configured"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class ModelProfile(StrEnum):
    FRONTIER = "frontier"  # Minimal 6-tool static bare ACI (<= 2.5k Turn-0)
    GUIDED = "guided"      # Structured plan/guardrail profile for mid/local models


class TrustLevel(StrEnum):
    TRUSTED = "TRUSTED"
    QUARANTINED = "QUARANTINED"


class LlmCallPurpose(StrEnum):
    MAIN_LOOP = "main_loop"
    Q_LLM = "q_llm"
    MEMORY_EXTRACT = "memory_extract"
    SUBAGENT_RO = "subagent_ro"
    SUBAGENT_WORKTREE = "subagent_worktree"
    COMPACTION = "compaction"


# ---------------------------------------------------------------------------
# 2. Security & Capability Value Objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ResourceLimits:
    # 2048 MB virtual address space avoids false OOM on Node/V8, Go, Rust, NumPy mmap;
    # Linux backend prefers cgroup v2 memory.max when available.
    rlimit_as_mb: int = 2048
    rlimit_cpu_sec: int = 30
    rlimit_fsize_mb: int = 64
    rlimit_nofile: int = 256
    wall_timeout_sec: int = 60
    max_output_bytes: int = 262_144  # 256 KiB hard capture cap

    def __post_init__(self) -> None:
        _require_pos_int("rlimit_as_mb", self.rlimit_as_mb)
        _require_pos_int("rlimit_cpu_sec", self.rlimit_cpu_sec)
        _require_pos_int("rlimit_fsize_mb", self.rlimit_fsize_mb)
        _require_pos_int("rlimit_nofile", self.rlimit_nofile)
        _require_pos_int("wall_timeout_sec", self.wall_timeout_sec)
        _require_pos_int("max_output_bytes", self.max_output_bytes)

    def to_canonical_dict(self) -> dict[str, int]:
        return {
            "rlimit_as_mb": self.rlimit_as_mb,
            "rlimit_cpu_sec": self.rlimit_cpu_sec,
            "rlimit_fsize_mb": self.rlimit_fsize_mb,
            "rlimit_nofile": self.rlimit_nofile,
            "wall_timeout_sec": self.wall_timeout_sec,
            "max_output_bytes": self.max_output_bytes,
        }


@dataclass(frozen=True, slots=True)
class ExecutionGrant:
    """Immutable capability scope issued at ADMIT phase; strictly attenuated for subagents & code_exec."""
    grant_id: str
    workspace_root: str
    ro_paths: tuple[str, ...]
    rw_paths: tuple[str, ...]
    allowed_tools: frozenset[str]
    allow_network: bool = False
    require_verified_sandbox: bool = True
    env_allowlist: frozenset[str] = frozenset({"PATH", "LANG", "LC_ALL", "TERM"})
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    budget_usd_limit: float = 1.00
    budget_tokens_limit: int = 250_000
    max_steps: int = 40
    ttl_sec: int = 1800

    def __post_init__(self) -> None:
        if not self.grant_id or not self.workspace_root:
            raise ValueError("grant_id and workspace_root are required")
        ws = _norm_path(self.workspace_root)
        for p in self.ro_paths:
            _norm_path(p)
        for p in self.rw_paths:
            rp = _norm_path(p)
            if not rp.is_relative_to(ws):
                raise ValueError(f"rw_path {p!r} escapes workspace_root {self.workspace_root!r}")
        if not self.allowed_tools:
            raise ValueError("ExecutionGrant must declare at least one allowed tool")
        _require_pos_finite_float("budget_usd_limit", self.budget_usd_limit)
        _require_pos_int("budget_tokens_limit", self.budget_tokens_limit)
        _require_pos_int("max_steps", self.max_steps)
        _require_pos_int("ttl_sec", self.ttl_sec)

    def attenuate(
        self,
        *,
        suffix: str = "sub",
        allowed_tools: frozenset[str],
        ro_paths: tuple[str, ...] | None = None,
        rw_paths: tuple[str, ...] = (),
        budget_usd_limit: float | None = None,
        budget_tokens_limit: int | None = None,
        max_steps: int | None = None,
        ttl_sec: int | None = None,
        forbid_recursive_code_exec: bool = False,
    ) -> ExecutionGrant:
        """Strictly narrow a grant using resolved path containment & budget caps. Never escalates."""
        tools = allowed_tools - frozenset({"code_exec"}) if forbid_recursive_code_exec else allowed_tools
        if not tools or not tools.issubset(self.allowed_tools):
            raise PermissionError("Cannot escalate or empty allowed_tools during grant attenuation")

        parent_ro = [_norm_path(p) for p in self.ro_paths]
        parent_rw = [_norm_path(p) for p in self.rw_paths]
        parent_all_readable = parent_ro + parent_rw

        child_ro = self.ro_paths if ro_paths is None else ro_paths
        for p in child_ro:
            if not _is_within_any(_norm_path(p), parent_all_readable):
                raise PermissionError(f"Cannot escalate ro_path {p!r} outside parent grant")
        for p in rw_paths:
            if not _is_within_any(_norm_path(p), parent_rw):
                raise PermissionError(f"Cannot escalate rw_path {p!r} outside parent rw_paths")

        child_usd = min(self.budget_usd_limit, 0.25 * self.budget_usd_limit) if budget_usd_limit is None else budget_usd_limit
        _require_pos_finite_float("budget_usd_limit", child_usd)
        if child_usd > self.budget_usd_limit:
            raise PermissionError("Cannot escalate budget_usd_limit during grant attenuation")

        child_tok = max(1, min(self.budget_tokens_limit, self.budget_tokens_limit // 4)) if budget_tokens_limit is None else budget_tokens_limit
        _require_pos_int("budget_tokens_limit", child_tok)
        if child_tok > self.budget_tokens_limit:
            raise PermissionError("Cannot escalate budget_tokens_limit during grant attenuation")

        child_steps = min(self.max_steps, 15) if max_steps is None else max_steps
        _require_pos_int("max_steps", child_steps)
        if child_steps > self.max_steps:
            raise PermissionError("Cannot escalate max_steps during grant attenuation")

        child_ttl = min(self.ttl_sec, 600) if ttl_sec is None else ttl_sec
        _require_pos_int("ttl_sec", child_ttl)
        if child_ttl > self.ttl_sec:
            raise PermissionError("Cannot escalate ttl_sec during grant attenuation")

        return ExecutionGrant(
            grant_id=f"{self.grant_id}:{suffix}",
            workspace_root=self.workspace_root,
            ro_paths=child_ro,
            rw_paths=rw_paths,
            allowed_tools=tools,
            allow_network=False,
            require_verified_sandbox=True,
            env_allowlist=self.env_allowlist,
            limits=self.limits,
            budget_usd_limit=child_usd,
            budget_tokens_limit=child_tok,
            max_steps=child_steps,
            ttl_sec=child_ttl,
        )

    def sha256(self) -> str:
        payload = json.dumps(
            {
                "grant_id": self.grant_id,
                "workspace_root": str(_norm_path(self.workspace_root)),
                "ro_paths": sorted(str(_norm_path(p)) for p in self.ro_paths),
                "rw_paths": sorted(str(_norm_path(p)) for p in self.rw_paths),
                "allowed_tools": sorted(self.allowed_tools),
                "allow_network": self.allow_network,
                "require_verified_sandbox": self.require_verified_sandbox,
                "env_allowlist": sorted(self.env_allowlist),
                "limits": self.limits.to_canonical_dict(),
                "budget_usd_limit": self.budget_usd_limit,
                "budget_tokens_limit": self.budget_tokens_limit,
                "max_steps": self.max_steps,
                "ttl_sec": self.ttl_sec,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class OwnerMandate:
    """Single-use cryptographic approval (issued by core after verified owner challenge)."""
    run_id: str
    action_hash: str
    nonce: str
    issued_by: str
    expires_at_ms: int
    signature_hex: str

    @staticmethod
    def canonical_payload(
        run_id: str,
        action_hash: str,
        nonce: str,
        issued_by: str,
        expires_at_ms: int,
    ) -> bytes:
        """Delimiter-safe canonical JSON array prevents field-boundary splicing / replay."""
        return json.dumps(
            ["verkt-mandate-v1", run_id, action_hash, nonce, issued_by, expires_at_ms],
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def sign(
        cls,
        secret_key: bytes,
        *,
        run_id: str,
        action_hash: str,
        nonce: str,
        issued_by: str,
        expires_at_ms: int,
    ) -> OwnerMandate:
        payload = cls.canonical_payload(run_id, action_hash, nonce, issued_by, expires_at_ms)
        sig = hmac.new(secret_key, payload, hashlib.sha256).hexdigest()
        return cls(
            run_id=run_id,
            action_hash=action_hash,
            nonce=nonce,
            issued_by=issued_by,
            expires_at_ms=expires_at_ms,
            signature_hex=sig,
        )

    def verify(
        self,
        secret_key: bytes,
        *,
        expected_run_id: str,
        expected_action_hash: str,
        now_ms: int,
        max_ttl_ms: int = MAX_MANDATE_TTL_MS,
    ) -> bool:
        if not secret_key or not self.nonce or not self.issued_by:
            return False
        if isinstance(self.expires_at_ms, bool) or not isinstance(self.expires_at_ms, int):
            return False
        if isinstance(now_ms, bool) or not isinstance(now_ms, int) or now_ms <= 0:
            return False
        remaining_ms = self.expires_at_ms - now_ms
        if remaining_ms < 0 or remaining_ms > max_ttl_ms:
            return False
        if self.run_id != expected_run_id or self.action_hash != expected_action_hash:
            return False
        payload = self.canonical_payload(
            self.run_id, self.action_hash, self.nonce, self.issued_by, self.expires_at_ms
        )
        expected_sig = hmac.new(secret_key, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected_sig, self.signature_hex)


@dataclass(frozen=True, slots=True)
class BoundaryFacts:
    """Honest epistemic report of OS isolation actually enforced for an execution."""
    backend: Literal["bwrap", "landlock", "seatbelt", "appcontainer", "docker", "firecracker", "none"]
    fs_isolation: IsolationState
    net_isolation: IsolationState
    pid_isolation: IsolationState
    env_sanitized: bool
    rlimits_applied: bool
    workspace_mode: Literal["ro", "rw_worktree"]

    def satisfies_strict(self, *, allow_network: bool, require_ro: bool = False) -> bool:
        if self.backend == "none":
            return False
        net_ok = allow_network or self.net_isolation == IsolationState.VERIFIED
        mode_ok = (not require_ro) or (self.workspace_mode == "ro")
        return (
            self.fs_isolation == IsolationState.VERIFIED
            and self.pid_isolation in (IsolationState.VERIFIED, IsolationState.CONFIGURED)
            and net_ok
            and mode_ok
            and self.env_sanitized
            and self.rlimits_applied
        )


@dataclass(frozen=True, slots=True)
class ToolIntent:
    intent_id: str
    run_id: str
    step_idx: int
    tool_call_id: str  # For code_exec sub-calls: "<parent_tool_call_id>:<rpc_seq>"
    tool_name: str
    args_canonical_json: str
    risk_tier: RiskTier
    taint_at_call: TaintLevel
    target_paths: tuple[str, ...] = ()

    @property
    def idempotency_key(self) -> str:
        raw = json.dumps(
            ["verkt-intent-v1", self.run_id, self.step_idx, self.tool_call_id, self.tool_name, self.args_canonical_json],
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @property
    def action_hash(self) -> str:
        raw = json.dumps(
            ["verkt-action-v1", self.tool_name, self.args_canonical_json],
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    reason: str
    requires_mandate: bool = False
    forced_memory_trust: TrustLevel = TrustLevel.TRUSTED


@dataclass(frozen=True, slots=True)
class ToolReceipt:
    receipt_id: str
    intent_id: str
    exit_code: int
    output_preview: str
    output_taint: TaintLevel
    boundary_facts: BoundaryFacts
    duration_ms: int
    offload_artifact_id: str | None = None
    workspace_state_hash: str | None = None


# ---------------------------------------------------------------------------
# 3. Model Backend, CapabilityMatrix & Unified Cost Accounting
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CapabilityMatrix:
    provider_id: str
    model_id: str
    max_context_tokens: int
    supports_tools: bool
    supports_prompt_cache: bool
    supports_strict_json: bool
    input_usd_per_1m: float
    cached_input_usd_per_1m: float
    output_usd_per_1m: float
    recommended_profile: ModelProfile = ModelProfile.FRONTIER


@dataclass(frozen=True, slots=True)
class LlmUsage:
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


@dataclass(frozen=True, slots=True)
class TurnBudgetSnapshot:
    usd_limit: float
    usd_spent: float
    tokens_limit: int
    tokens_spent: int
    step_count: int
    max_steps: int

    def __post_init__(self) -> None:
        _require_pos_finite_float("usd_limit", self.usd_limit)
        _require_nonneg_finite_float("usd_spent", self.usd_spent)
        _require_pos_int("tokens_limit", self.tokens_limit)
        _require_nonneg_int("tokens_spent", self.tokens_spent)
        _require_nonneg_int("step_count", self.step_count)
        _require_pos_int("max_steps", self.max_steps)

    @property
    def exhausted(self) -> bool:
        return (
            self.usd_spent >= self.usd_limit
            or self.tokens_spent >= self.tokens_limit
            or self.step_count >= self.max_steps
        )


# ---------------------------------------------------------------------------
# 4. Bitemporal Memory Value Objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class MemoryFact:
    fact_id: str
    namespace: str
    entity_key: str
    value_text: str
    source_kind: Literal["user_explicit", "agent_observed", "tool_output", "dream_consolidated", "extracted_llm"]
    provenance_ref: str
    trust_level: TrustLevel
    valid_from_ms: int
    tx_from_ms: int
    valid_to_ms: int | None = None
    tx_to_ms: int | None = None
    supersedes_id: str | None = None
    confidence: float = 1.0

    def __post_init__(self) -> None:
        _require_pos_int("valid_from_ms", self.valid_from_ms)
        _require_pos_int("tx_from_ms", self.tx_from_ms)
        if self.valid_to_ms is not None:
            _require_pos_int("valid_to_ms", self.valid_to_ms)
            if self.valid_to_ms <= self.valid_from_ms:
                raise ValueError("valid_to_ms must be > valid_from_ms")
        if self.tx_to_ms is not None:
            _require_pos_int("tx_to_ms", self.tx_to_ms)
            if self.tx_to_ms < self.tx_from_ms:
                raise ValueError("tx_to_ms must be >= tx_from_ms")
        _require_nonneg_finite_float("confidence", self.confidence)
        if self.confidence > 1.0:
            raise ValueError("confidence must be <= 1.0")


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    namespace: str
    query_text: str
    as_of_valid_ms: int | None = None  # None => currently valid (valid_to_ms IS NULL)
    as_of_tx_ms: int | None = None     # None => currently believed (tx_to_ms IS NULL)
    include_quarantined: bool = False
    limit: int = 8


# ---------------------------------------------------------------------------
# 5. Architectural Boundary Protocols (Inversion of Control — Zero Storage Leaks)
# ---------------------------------------------------------------------------

@runtime_checkable
class SandboxBackend(Protocol):
    def probe(self) -> BoundaryFacts: ...

    def run(
        self,
        argv: Sequence[str],
        *,
        grant: ExecutionGrant,
        cwd: str,
        require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (),
        extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"",
    ) -> tuple[int, bytes, bytes, BoundaryFacts]: ...


@runtime_checkable
class PolicyEnforcementPoint(Protocol):
    def authorize(
        self,
        intent: ToolIntent,
        *,
        grant: ExecutionGrant,
        current_taint: TaintLevel,
        mandate: OwnerMandate | None = None,
    ) -> PolicyDecision: ...


@runtime_checkable
class ModelBackend(Protocol):
    def capabilities(self) -> CapabilityMatrix: ...

    async def complete(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (),
        tools: Sequence[dict[str, Any]],
        purpose: LlmCallPurpose,
    ) -> tuple[dict[str, Any], LlmUsage]: ...


@runtime_checkable
class LaneLeaseStore(Protocol):
    async def acquire(self, lane_key: str, run_id: str, ttl_ms: int) -> str: ...
    async def heartbeat(self, lane_key: str, run_id: str, lease_token: str, ttl_ms: int) -> bool: ...
    async def verify_fencing(self, lane_key: str, run_id: str, lease_token: str) -> bool: ...
    async def release(self, lane_key: str, run_id: str, lease_token: str) -> None: ...


@runtime_checkable
class MandateNonceStore(Protocol):
    async def consume_once(self, mandate: OwnerMandate, now_ms: int) -> bool: ...


@runtime_checkable
class SecurityAuditStore(Protocol):
    async def log_event(
        self, event_type: str, detail: dict[str, Any], *, run_id: str | None = None, session_id: str | None = None
    ) -> None: ...


@runtime_checkable
class ArtifactStore(Protocol):
    async def store_redacted(
        self, session_id: str, run_id: str | None, kind: str, content: bytes, token_estimate: int
    ) -> str: ...


@runtime_checkable
class CostLedger(Protocol):
    async def record_call(
        self,
        *,
        run_id: str,
        root_run_id: str,
        session_id: str,
        purpose: LlmCallPurpose,
        provider_id: str,
        model_id: str,
        prefix_hash: str,
        prev_prefix_hash: str | None,
        usage: LlmUsage,
    ) -> TurnBudgetSnapshot: ...


@runtime_checkable
class ToolIntentStore(Protocol):
    async def record_intent(self, intent: ToolIntent, decision: PolicyDecision, *, lease_token: str) -> str: ...
    async def record_receipt(self, receipt: ToolReceipt, *, status: str) -> None: ...


@runtime_checkable
class MemoryStore(Protocol):
    async def upsert(self, fact: MemoryFact) -> str: ...
    async def recall(self, query: MemoryQuery) -> Sequence[MemoryFact]: ...


@runtime_checkable
class StopGateVerifier(Protocol):
    def verify_worktree(self, worktree_path: str, base_ref: str) -> tuple[bool, Sequence[str]]: ...


@runtime_checkable
class RpcChannelPlugin(Protocol):
    """Out-of-process JSON-RPC 2.0 channel contract (Telegram, CLI/TUI, Slack, ACP)."""
    plugin_id: str
    protocol_version: Literal["1.0"]

    async def send_message(self, channel_id: str, text: str) -> None: ...

    async def request_owner_approval(
        self,
        channel_id: str,
        *,
        challenge_id: str,
        run_id: str,
        action_summary: str,
        action_hash: str,
        ttl_sec: int,
    ) -> dict[str, Any] | None: ...

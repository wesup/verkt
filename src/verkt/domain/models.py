"""Core domain enums, value objects, and errors (pure stdlib)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal


def require_pos_int(name: str, val: object) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a strictly positive int, got {val!r}")


def require_nonneg_int(name: str, val: object) -> None:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative int, got {val!r}")


def require_pos_finite_float(name: str, val: object) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a strictly positive finite float, got {val!r}")


def require_nonneg_finite_float(name: str, val: object) -> None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {val!r}")


class VerktError(Exception):
    """Base domain error."""


class FencingError(VerktError):
    """Raised on expired or mismatched lane lease token."""


class MandateReplayError(VerktError):
    """Raised when an OwnerMandate nonce was already consumed."""


class SandboxUnavailableError(VerktError):
    """Fail-closed error when strict OS isolation cannot be verified."""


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
        order = {TaintLevel.TRUSTED_SYSTEM: 0, TaintLevel.TRUSTED_USER: 1, TaintLevel.UNTRUSTED_DATA: 2}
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


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    rlimit_as_mb: int = 2048
    rlimit_cpu_sec: int = 30
    rlimit_fsize_mb: int = 64
    rlimit_nofile: int = 256
    wall_timeout_sec: int = 60
    max_output_bytes: int = 262_144

    def __post_init__(self) -> None:
        for k, v in self.to_canonical_dict().items():
            require_pos_int(k, v)

    def to_canonical_dict(self) -> dict[str, int]:
        return {"rlimit_as_mb": self.rlimit_as_mb, "rlimit_cpu_sec": self.rlimit_cpu_sec,
                "rlimit_fsize_mb": self.rlimit_fsize_mb, "rlimit_nofile": self.rlimit_nofile,
                "wall_timeout_sec": self.wall_timeout_sec, "max_output_bytes": self.max_output_bytes}


@dataclass(frozen=True, slots=True)
class BoundaryFacts:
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
            and net_ok and mode_ok and self.env_sanitized and self.rlimits_applied
        )

    def to_json(self) -> str:
        d = {"backend": self.backend, "fs_isolation": self.fs_isolation.value,
             "net_isolation": self.net_isolation.value, "pid_isolation": self.pid_isolation.value,
             "env_sanitized": self.env_sanitized, "rlimits_applied": self.rlimits_applied,
             "workspace_mode": self.workspace_mode}
        return json.dumps(d, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class ToolIntent:
    intent_id: str
    run_id: str
    step_idx: int
    tool_call_id: str
    tool_name: str
    args_canonical_json: str
    risk_tier: RiskTier
    taint_at_call: TaintLevel
    target_paths: tuple[str, ...] = ()

    @property
    def idempotency_key(self) -> str:
        p = ["verkt-intent-v1", self.run_id, self.step_idx, self.tool_call_id, self.tool_name, self.args_canonical_json]
        return hashlib.sha256(json.dumps(p, separators=(",", ":")).encode("utf-8")).hexdigest()

    @property
    def action_hash(self) -> str:
        payload = ["verkt-action-v1", self.tool_name, self.args_canonical_json]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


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


@dataclass(frozen=True, slots=True)
class ContentBlock:
    type: Literal["text", "image", "document"]
    text: str | None = None
    mime_type: str | None = None
    data_b64: str | None = None
    artifact_id: str | None = None
    filename: str | None = None
    byte_size: int | None = None

    def __post_init__(self) -> None:
        if self.type == "text":
            if not isinstance(self.text, str):
                raise ValueError("text ContentBlock requires str text")
        elif self.type in ("image", "document"):
            m = self.mime_type
            if not isinstance(m, str) or not m or "\x00" in m or any(c.isspace() for c in m):
                raise ValueError(f"invalid mime_type: {m!r}")
            if self.byte_size is not None:
                require_nonneg_int("byte_size", self.byte_size)
            ok_d = isinstance(self.data_b64, str) and bool(self.data_b64.strip())
            ok_a = isinstance(self.artifact_id, str) and bool(self.artifact_id.strip())
            if not (ok_d or ok_a):
                raise ValueError("image/document ContentBlock requires data_b64 or artifact_id")
        else:
            raise ValueError(f"unsupported ContentBlock type: {self.type!r}")

    def to_storage_dict(self) -> dict[str, Any]:
        ks = ("text", "mime_type", "artifact_id", "filename", "byte_size")
        return {"type": self.type, **{k: v for k in ks if (v := getattr(self, k)) is not None}}

    def to_wire_dict(self) -> dict[str, Any]:
        d = self.to_storage_dict()
        return {**d, "data_b64": self.data_b64} if self.data_b64 is not None else d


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
    supports_vision: bool = False


@dataclass(frozen=True, slots=True)
class LlmUsage:
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int

    def __post_init__(self) -> None:
        for k in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "latency_ms"):
            require_nonneg_int(k, getattr(self, k))
        require_nonneg_finite_float("cost_usd", self.cost_usd)


@dataclass(frozen=True, slots=True)
class TurnBudgetSnapshot:
    usd_limit: float
    usd_spent: float
    tokens_limit: int
    tokens_spent: int
    step_count: int
    max_steps: int

    def __post_init__(self) -> None:
        require_pos_finite_float("usd_limit", self.usd_limit)
        require_nonneg_finite_float("usd_spent", self.usd_spent)
        require_pos_int("tokens_limit", self.tokens_limit)
        require_nonneg_int("tokens_spent", self.tokens_spent)
        require_nonneg_int("step_count", self.step_count)
        require_pos_int("max_steps", self.max_steps)

    @property
    def exhausted(self) -> bool:
        return (
            self.usd_spent >= self.usd_limit
            or self.tokens_spent >= self.tokens_limit or self.step_count >= self.max_steps
        )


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
        require_pos_int("valid_from_ms", self.valid_from_ms)
        require_pos_int("tx_from_ms", self.tx_from_ms)
        if self.valid_to_ms is not None:
            require_pos_int("valid_to_ms", self.valid_to_ms)
            if self.valid_to_ms <= self.valid_from_ms:
                raise ValueError("valid_to_ms must be > valid_from_ms")
        if self.tx_to_ms is not None:
            require_pos_int("tx_to_ms", self.tx_to_ms)
            if self.tx_to_ms < self.tx_from_ms:
                raise ValueError("tx_to_ms must be >= tx_from_ms")
        require_nonneg_finite_float("confidence", self.confidence)
        if self.confidence > 1.0:
            raise ValueError("confidence must be <= 1.0")


@dataclass(frozen=True, slots=True)
class MemoryQuery:
    namespace: str
    query_text: str
    as_of_valid_ms: int | None = None
    as_of_tx_ms: int | None = None
    include_quarantined: bool = False
    limit: int = 8

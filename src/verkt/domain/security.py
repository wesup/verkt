"""Capability grants and delimiter-safe cryptographic OwnerMandate (pure stdlib)."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from verkt.domain.models import ResourceLimits, require_pos_finite_float, require_pos_int

MAX_MANDATE_TTL_MS = 300_000


def norm_path(raw: str) -> Path:
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid path: {raw!r}")
    return Path(raw).resolve(strict=False)


def is_within_any(candidate: Path, allowed_roots: Sequence[Path]) -> bool:
    return any(candidate.is_relative_to(root) for root in allowed_roots)


@dataclass(frozen=True, slots=True)
class ExecutionGrant:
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
        ws = norm_path(self.workspace_root)
        for p in self.ro_paths:
            norm_path(p)
        for p in self.rw_paths:
            if not norm_path(p).is_relative_to(ws):
                raise ValueError(f"rw_path {p!r} escapes workspace_root {self.workspace_root!r}")
        if not self.allowed_tools:
            raise ValueError("ExecutionGrant must declare at least one allowed tool")
        require_pos_finite_float("budget_usd_limit", self.budget_usd_limit)
        require_pos_int("budget_tokens_limit", self.budget_tokens_limit)
        require_pos_int("max_steps", self.max_steps)
        require_pos_int("ttl_sec", self.ttl_sec)

    def attenuate(
        self, *, suffix: str = "sub", allowed_tools: frozenset[str], ro_paths: tuple[str, ...] | None = None,
        rw_paths: tuple[str, ...] = (), budget_usd_limit: float | None = None,
        budget_tokens_limit: int | None = None, max_steps: int | None = None, ttl_sec: int | None = None,
        forbid_recursive_code_exec: bool = False,
    ) -> ExecutionGrant:
        tools = allowed_tools - frozenset({"code_exec"}) if forbid_recursive_code_exec else allowed_tools
        if not tools or not tools.issubset(self.allowed_tools):
            raise PermissionError("Cannot escalate or empty allowed_tools")
        parent_readable = [norm_path(p) for p in (*self.ro_paths, *self.rw_paths)]
        parent_rw = [norm_path(p) for p in self.rw_paths]
        child_ro = self.ro_paths if ro_paths is None else ro_paths
        for p in child_ro:
            if not is_within_any(norm_path(p), parent_readable):
                raise PermissionError(f"Cannot escalate ro_path {p!r}")
        for p in rw_paths:
            if not is_within_any(norm_path(p), parent_rw):
                raise PermissionError(f"Cannot escalate rw_path {p!r}")

        child_usd = (
            min(self.budget_usd_limit, 0.25 * self.budget_usd_limit) if budget_usd_limit is None else budget_usd_limit
        )
        require_pos_finite_float("budget_usd_limit", child_usd)
        if child_usd > self.budget_usd_limit:
            raise PermissionError("Cannot escalate budget_usd_limit")
        default_tok = max(1, min(self.budget_tokens_limit, self.budget_tokens_limit // 4))
        child_tok = default_tok if budget_tokens_limit is None else budget_tokens_limit
        require_pos_int("budget_tokens_limit", child_tok)
        if child_tok > self.budget_tokens_limit:
            raise PermissionError("Cannot escalate budget_tokens_limit")
        child_steps = min(self.max_steps, 15) if max_steps is None else max_steps
        require_pos_int("max_steps", child_steps)
        if child_steps > self.max_steps:
            raise PermissionError("Cannot escalate max_steps")
        child_ttl = min(self.ttl_sec, 600) if ttl_sec is None else ttl_sec
        require_pos_int("ttl_sec", child_ttl)
        if child_ttl > self.ttl_sec:
            raise PermissionError("Cannot escalate ttl_sec")

        return ExecutionGrant(
            grant_id=f"{self.grant_id}:{suffix}", workspace_root=self.workspace_root,
            ro_paths=child_ro, rw_paths=rw_paths, allowed_tools=tools,
            allow_network=False, require_verified_sandbox=True, env_allowlist=self.env_allowlist,
            limits=self.limits, budget_usd_limit=child_usd, budget_tokens_limit=child_tok,
            max_steps=child_steps, ttl_sec=child_ttl,
        )

    def to_canonical_json(self) -> str:
        return json.dumps(
            {
                "grant_id": self.grant_id, "workspace_root": str(norm_path(self.workspace_root)),
                "ro_paths": sorted(str(norm_path(p)) for p in self.ro_paths),
                "rw_paths": sorted(str(norm_path(p)) for p in self.rw_paths),
                "allowed_tools": sorted(self.allowed_tools), "allow_network": self.allow_network,
                "require_verified_sandbox": self.require_verified_sandbox,
                "env_allowlist": sorted(self.env_allowlist), "limits": self.limits.to_canonical_dict(),
                "budget_usd_limit": self.budget_usd_limit, "budget_tokens_limit": self.budget_tokens_limit,
                "max_steps": self.max_steps, "ttl_sec": self.ttl_sec,
            },
            sort_keys=True, separators=(",", ":"),
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class OwnerMandate:
    run_id: str
    action_hash: str
    nonce: str
    issued_by: str
    expires_at_ms: int
    signature_hex: str

    @staticmethod
    def canonical_payload(run_id: str, action_hash: str, nonce: str, issued_by: str, expires_at_ms: int) -> bytes:
        return json.dumps(
            ["verkt-mandate-v1", run_id, action_hash, nonce, issued_by, expires_at_ms], separators=(",", ":")
        ).encode("utf-8")

    @classmethod
    def sign(
        cls, secret_key: bytes, *, run_id: str, action_hash: str, nonce: str, issued_by: str, expires_at_ms: int
    ) -> OwnerMandate:
        payload = cls.canonical_payload(run_id, action_hash, nonce, issued_by, expires_at_ms)
        sig = hmac.new(secret_key, payload, hashlib.sha256).hexdigest()
        return cls(run_id, action_hash, nonce, issued_by, expires_at_ms, sig)

    def verify(
        self, secret_key: bytes, *, expected_run_id: str, expected_action_hash: str,
        now_ms: int, max_ttl_ms: int = MAX_MANDATE_TTL_MS,
    ) -> bool:
        if not secret_key or not self.nonce or not self.issued_by:
            return False
        if type(self.expires_at_ms) is not int or type(now_ms) is not int or now_ms <= 0:
            return False
        rem = self.expires_at_ms - now_ms
        if rem < 0 or rem > max_ttl_ms:
            return False
        if self.run_id != expected_run_id or self.action_hash != expected_action_hash:
            return False
        payload = self.canonical_payload(self.run_id, self.action_hash, self.nonce, self.issued_by, self.expires_at_ms)
        return hmac.compare_digest(hmac.new(secret_key, payload, hashlib.sha256).hexdigest(), self.signature_hex)

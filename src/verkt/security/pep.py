"""Single Policy Enforcement Point (PEP): ExecutionGrant, Sticky Taint, Second-Order RCE Guard."""

from __future__ import annotations

import time
from pathlib import Path

from verkt.domain import (
    ExecutionGrant,
    OwnerMandate,
    PolicyDecision,
    RiskTier,
    TaintLevel,
    ToolIntent,
    TrustLevel,
    is_within_any,
    norm_path,
)

CONTROL_BASENAMES: frozenset[str] = frozenset({
    "conftest.py", "sitecustomize.py", "usercustomize.py", "makefile",
    "pyproject.toml", "setup.py", "setup.cfg", "package.json", "tox.ini",
    "noxfile.py", "pytest.ini", "cargo.toml", "build.rs", ".pre-commit-config.yaml",
})
CONTROL_SUFFIXES: tuple[str, ...] = (".pth", ".sh", ".bash", ".zsh")
CONTROL_DIR_NAMES: frozenset[str] = frozenset({".github", ".git", ".verkt"})
SECRET_DIR_NAMES: frozenset[str] = frozenset({".ssh", ".aws", ".gnupg"})
SECRET_BASENAMES: frozenset[str] = frozenset({
    "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa", ".netrc", ".npmrc", ".pypirc", "credentials.json",
})
SECRET_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx")
PATH_REQUIRED_TOOLS: frozenset[str] = frozenset({"file"})


def is_secret_path(raw_path: str, workspace_root: str) -> bool:
    """Case-insensitive secret-file detector blocking credential exfil without OwnerMandate."""
    resolved = norm_path(raw_path)
    ws = norm_path(workspace_root)
    rel = resolved.relative_to(ws) if resolved.is_relative_to(ws) else resolved
    parts_low = [p.lower() for p in rel.parts]
    if any(part in SECRET_DIR_NAMES for part in parts_low):
        return True
    name = resolved.name.lower()
    if name == ".env" or name.startswith(".env.") or name in SECRET_BASENAMES:
        return True
    return any(name.endswith(sfx) for sfx in SECRET_SUFFIXES)


def is_control_path(raw_path: str, workspace_root: str) -> bool:
    """Case-insensitive Second-Order RCE control-file detector."""
    resolved = norm_path(raw_path)
    ws = norm_path(workspace_root)
    rel = resolved.relative_to(ws) if resolved.is_relative_to(ws) else resolved
    parts_low = [p.lower() for p in rel.parts]
    if any(part in CONTROL_DIR_NAMES for part in parts_low):
        return True
    name = Path(resolved.name).name.lower()
    if name in CONTROL_BASENAMES or name.startswith("dockerfile") or ".env" in name:
        return True
    return any(name.endswith(sfx) for sfx in CONTROL_SUFFIXES)


def escalate_from_subagent(parent_taint: TaintLevel, child_taint: TaintLevel) -> TaintLevel:
    """Mandatory reverse taint escalation when merging any subagent result."""
    return parent_taint.escalate(child_taint)


class CorePolicyEnforcementPoint:
    """Single choke point for main loop, code_exec RPC, subagents, and plugin calls."""

    def __init__(self, owner_secret: bytes) -> None:
        if len(owner_secret) < 16:
            raise ValueError("owner_secret must be at least 16 bytes")
        self._owner_secret = owner_secret

    def _valid_mandate(self, intent: ToolIntent, mandate: OwnerMandate | None, now_ms: int) -> bool:
        if mandate is None:
            return False
        return mandate.verify(
            self._owner_secret,
            expected_run_id=intent.run_id,
            expected_action_hash=intent.action_hash,
            now_ms=now_ms,
        )

    def authorize(
        self,
        intent: ToolIntent,
        *,
        grant: ExecutionGrant,
        current_taint: TaintLevel,
        mandate: OwnerMandate | None = None,
        now_ms: int | None = None,
    ) -> PolicyDecision:
        ts = int(time.time() * 1000) if now_ms is None else now_ms
        eff_taint = current_taint.escalate(intent.taint_at_call)
        mem_trust = TrustLevel.QUARANTINED if eff_taint == TaintLevel.UNTRUSTED_DATA else TrustLevel.TRUSTED

        if intent.tool_name not in grant.allowed_tools:
            return PolicyDecision(False, f"tool_not_in_grant:{intent.tool_name}", forced_memory_trust=mem_trust)

        readable_roots = [norm_path(p) for p in (*grant.ro_paths, *grant.rw_paths)]
        rw_roots = [norm_path(p) for p in grant.rw_paths]

        if intent.tool_name in PATH_REQUIRED_TOOLS and not intent.target_paths:
            return PolicyDecision(False, "missing_target_paths_for_file_tool", forced_memory_trust=mem_trust)

        for raw_p in intent.target_paths:
            try:
                resolved = norm_path(raw_p)
            except ValueError:
                return PolicyDecision(False, f"invalid_path:{raw_p!r}", forced_memory_trust=mem_trust)
            if intent.risk_tier == RiskTier.RO:
                if not is_within_any(resolved, readable_roots):
                    return PolicyDecision(False, f"ro_path_out_of_grant:{raw_p}", forced_memory_trust=mem_trust)
            elif intent.risk_tier == RiskTier.RW_WORKTREE:
                if not is_within_any(resolved, rw_roots):
                    return PolicyDecision(False, f"rw_path_out_of_grant:{raw_p}", forced_memory_trust=mem_trust)
            elif not is_within_any(resolved, readable_roots):
                return PolicyDecision(False, f"tier3_path_out_of_grant:{raw_p}", forced_memory_trust=mem_trust)

        if intent.risk_tier == RiskTier.RO:
            for raw_p in intent.target_paths:
                if is_secret_path(raw_p, grant.workspace_root):
                    if self._valid_mandate(intent, mandate, ts):
                        return PolicyDecision(
                            True, "allow_secret_read_with_mandate",
                            requires_mandate=True, forced_memory_trust=mem_trust,
                        )
                    return PolicyDecision(
                        False, f"secret_path_read_requires_mandate:{raw_p}",
                        requires_mandate=True, forced_memory_trust=mem_trust,
                    )
            return PolicyDecision(True, "allow_ro", forced_memory_trust=mem_trust)

        if intent.risk_tier == RiskTier.RW_WORKTREE:
            if not rw_roots:
                return PolicyDecision(False, "rw_denied_on_ro_grant", forced_memory_trust=mem_trust)
            if eff_taint == TaintLevel.UNTRUSTED_DATA:
                # Strict allowlist when tainted: ONLY `file` with non-control target_paths passes without mandate
                if intent.tool_name != "file" or not intent.target_paths:
                    if self._valid_mandate(intent, mandate, ts):
                        return PolicyDecision(
                            True, "allow_tainted_rw_with_mandate", requires_mandate=True, forced_memory_trust=mem_trust
                        )
                    return PolicyDecision(
                        False, f"tainted_rw_tool_requires_mandate:{intent.tool_name}",
                        requires_mandate=True, forced_memory_trust=mem_trust,
                    )
                for raw_p in intent.target_paths:
                    if is_control_path(raw_p, grant.workspace_root):
                        if self._valid_mandate(intent, mandate, ts):
                            return PolicyDecision(
                                True, "allow_control_file_with_mandate",
                                requires_mandate=True, forced_memory_trust=mem_trust,
                            )
                        return PolicyDecision(
                            False, f"second_order_rce_control_file_blocked:{raw_p}",
                            requires_mandate=True, forced_memory_trust=mem_trust,
                        )
            return PolicyDecision(True, "allow_rw_worktree", forced_memory_trust=mem_trust)

        if self._valid_mandate(intent, mandate, ts):
            return PolicyDecision(
                True, "allow_tier3_with_mandate", requires_mandate=True, forced_memory_trust=mem_trust
            )
        return PolicyDecision(
            False, "tier3_requires_valid_owner_mandate",
            requires_mandate=True, forced_memory_trust=mem_trust,
        )

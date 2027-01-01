"""Read-only scout subagent tool schema, strict arg validation, and bounded runner."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Annotated, Any, cast

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

from verkt.domain.models import BoundaryFacts, IsolationState, RunPhase, TaintLevel, require_pos_int
from verkt.domain.security import ExecutionGrant
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import ToolExecOutcome

__all__ = [
    "MAX_PROMPT_CHARS",
    "MAX_SCOUTS_PER_RUN",
    "MAX_SCOUT_STEPS",
    "SCOUT_ALLOWED_TOOLS",
    "SCOUT_TOOL_NAME",
    "ScoutSubagentRunner",
    "SpawnSubagentArgs",
    "scout_tool_definition",
]

SCOUT_TOOL_NAME = "spawn_subagent"
SCOUT_ALLOWED_TOOLS: frozenset[str] = frozenset({"file", "search", "shell", "artifact_read"})
_FORBIDDEN_SCOUT_TOOLS: frozenset[str] = frozenset({SCOUT_TOOL_NAME, "code_exec"})
MAX_SCOUTS_PER_RUN = 6
MAX_SCOUT_STEPS = 12
MAX_PROMPT_CHARS = 4_000
_MAX_FOCUS_PATHS = 20


def _clean_prompt(val: str) -> str:
    if "\x00" in val:
        raise ValueError("prompt cannot contain NUL bytes")
    stripped = val.strip()
    if not stripped:
        raise ValueError("prompt must be a non-empty string")
    if len(stripped) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt cannot exceed {MAX_PROMPT_CHARS} characters")
    return stripped


ScoutPromptStr = Annotated[str, AfterValidator(_clean_prompt)]


class SpawnSubagentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: ScoutPromptStr
    focus_paths: list[str] = Field(default_factory=list)
    max_steps: StrictInt = Field(default=8, ge=1, le=MAX_SCOUT_STEPS)

    @field_validator("focus_paths")
    @classmethod
    def _validate_focus_paths(cls, paths: list[str]) -> list[str]:
        if len(paths) > _MAX_FOCUS_PATHS:
            raise ValueError(f"focus_paths cannot exceed {_MAX_FOCUS_PATHS} entries")
        cleaned: list[str] = []
        for raw in paths:
            if not isinstance(cast(object, raw), str) or not raw.strip() or "\x00" in raw:
                raise ValueError(f"focus_paths entry must be a non-empty string without NUL: {raw!r}")
            if raw.startswith("/") or raw.startswith("\\"):
                raise ValueError(f"focus_paths entry must be relative: {raw!r}")
            rel = Path(raw)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"focus_paths entry cannot traverse outside workspace: {raw!r}")
            cleaned.append(raw)
        return cleaned


def scout_tool_definition() -> dict[str, Any]:
    """Return flat JSON tool schema for spawn_subagent compatible with RunnerContextAdapter."""
    return {
        "name": SCOUT_TOOL_NAME,
        "description": (
            "Spawn an isolated read-only scout subagent to inspect files or answer focused codebase questions. "
            "Cannot modify files or spawn nested subagents."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "prompt": {
                    "type": "string",
                    "maxLength": MAX_PROMPT_CHARS,
                    "description": "Focused read-only research task for the scout.",
                },
                "focus_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": _MAX_FOCUS_PATHS,
                    "default": [],
                    "description": "Optional relative workspace paths to prioritize.",
                },
                "max_steps": {
                    "type": "integer",
                    "default": 8,
                    "minimum": 1,
                    "maximum": MAX_SCOUT_STEPS,
                    "description": "Maximum reasoning steps for the scout (1..12).",
                },
            },
            "required": ["prompt"],
        },
    }


def _scout_ro_facts() -> BoundaryFacts:
    cfg, ver = IsolationState.CONFIGURED, IsolationState.VERIFIED
    return BoundaryFacts("none", cfg, ver, cfg, True, True, "ro")


def _validate_focus_within_cwd(cwd_resolved: Path, focus_paths: list[str]) -> list[str]:
    verified: list[str] = []
    for rel in focus_paths:
        candidate = cwd_resolved / rel
        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(cwd_resolved):
            raise ValueError(f"focus_path escapes workspace via symlink or traversal: {rel!r}")
        verified.append(rel)
    return verified


def _build_scout_prompt(args: SpawnSubagentArgs, verified_paths: list[str]) -> str:
    lines = [
        "You are an isolated read-only scout subagent.",
        f"Complete the research task within at most {args.max_steps} steps and return concise factual findings.",
        "Do NOT attempt to modify files or spawn other subagents.",
    ]
    if verified_paths:
        lines.append("Focus paths: " + ", ".join(verified_paths))
    lines.append("")
    lines.append(args.prompt)
    return "\n".join(lines)


class ScoutSubagentRunner:
    """Enforces per-root-run quota, strict RO attenuation, and zero recursion for scout subagents."""

    def __init__(self, *, max_scouts_per_run: int = MAX_SCOUTS_PER_RUN) -> None:
        require_pos_int("max_scouts_per_run", max_scouts_per_run)
        self._max_scouts = max_scouts_per_run
        self._counts: dict[str, int] = {}

    def count_for_root(self, root_run_id: str) -> int:
        return self._counts.get(root_run_id, 0)

    async def run(
        self,
        engine: KernelEngine,
        *,
        parent_run_id: str,
        root_run_id: str,
        parent_grant: ExecutionGrant,
        parent_taint: TaintLevel,
        cwd: Path,
        raw_args: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
    ) -> ToolExecOutcome:
        t0 = time.monotonic()
        facts = _scout_ro_facts()

        def _err(msg: str, taint: TaintLevel = parent_taint) -> ToolExecOutcome:
            return ToolExecOutcome(1, msg, taint, facts, max(0, int((time.monotonic() - t0) * 1000)))

        if not isinstance(cast(object, parent_run_id), str) or not parent_run_id.strip():
            return _err("[SCOUT_ARGS_ERROR] parent_run_id must be a non-empty string")
        if not isinstance(cast(object, root_run_id), str) or not root_run_id.strip():
            return _err("[SCOUT_ARGS_ERROR] root_run_id must be a non-empty string")

        try:
            parsed = SpawnSubagentArgs.model_validate(raw_args)
        except ValidationError as exc:
            return _err(f"[SCOUT_ARGS_ERROR] {exc}")

        try:
            cwd_resolved = cwd.resolve(strict=True)
            if not cwd_resolved.is_dir():
                return _err(f"[SCOUT_PATH_ERROR] cwd is not a directory: {cwd}")
            verified_paths = _validate_focus_within_cwd(cwd_resolved, parsed.focus_paths)
        except (OSError, ValueError) as exc:
            return _err(f"[SCOUT_PATH_ERROR] {exc}")

        used = self._counts.get(root_run_id, 0)
        if used >= self._max_scouts:
            return _err(
                f"[SCOUT_LIMIT_EXCEEDED] Maximum {self._max_scouts} scout subagents per root run reached",
            )

        effective_tools = (SCOUT_ALLOWED_TOOLS & parent_grant.allowed_tools) - _FORBIDDEN_SCOUT_TOOLS
        if not effective_tools:
            return _err("[SCOUT_PERMISSION_ERROR] Parent grant permits no read-only scout tools")

        step_capped_grant = parent_grant.attenuate(
            suffix="scout_cap",
            allowed_tools=effective_tools,
            rw_paths=(),
            budget_usd_limit=parent_grant.budget_usd_limit,
            budget_tokens_limit=parent_grant.budget_tokens_limit,
            max_steps=min(parent_grant.max_steps, parsed.max_steps),
            ttl_sec=parent_grant.ttl_sec,
        )

        self._counts[root_run_id] = used + 1
        scout_prompt = _build_scout_prompt(parsed, verified_paths)
        res, escalated_taint = await engine.run_subagent(
            parent_run_id=parent_run_id,
            root_run_id=root_run_id,
            parent_grant=step_capped_grant,
            parent_taint=parent_taint,
            role="subagent_ro",
            prompt=scout_prompt,
            allowed_tools=effective_tools,
            rw_paths=(),
            worktree_path=str(cwd_resolved),
            cancel_event=cancel_event,
        )
        elapsed_ms = max(0, int((time.monotonic() - t0) * 1000))
        if res.phase == RunPhase.COMPLETED:
            return ToolExecOutcome(0, res.final_output, escalated_taint, facts, elapsed_ms)

        detail = res.error_detail or res.error_code or res.phase.value
        body = f"[SCOUT_{res.phase.value}] {detail}"
        if res.final_output:
            body = f"{body}\n{res.final_output}"
        return ToolExecOutcome(1, body, escalated_taint, facts, elapsed_ms)

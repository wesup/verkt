"""Tests for RO scout subagent schema, attenuation, cap, taint escalation, and cancellation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from pydantic import ValidationError

from verkt.domain.models import RunPhase, TaintLevel
from verkt.domain.security import ExecutionGrant
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import RunResult
from verkt_plugins.scout_subagent import (
    MAX_PROMPT_CHARS,
    MAX_SCOUT_STEPS,
    MAX_SCOUTS_PER_RUN,
    SCOUT_ALLOWED_TOOLS,
    SCOUT_TOOL_NAME,
    ScoutSubagentRunner,
    SpawnSubagentArgs,
    scout_tool_definition,
)


class _RecordingEngine:
    """Fake KernelEngine exercising real ExecutionGrant.attenuate and recording subagent calls."""

    def __init__(
        self,
        *,
        result_taint: TaintLevel = TaintLevel.TRUSTED_USER,
        phase: RunPhase = RunPhase.COMPLETED,
        output: str = "scout findings",
    ) -> None:
        self.result_taint = result_taint
        self.phase = phase
        self.output = output
        self.calls: list[dict[str, Any]] = []

    async def run_subagent(
        self,
        *,
        parent_run_id: str,
        root_run_id: str,
        parent_grant: ExecutionGrant,
        parent_taint: TaintLevel,
        role: Literal["subagent_ro", "subagent_worktree"],
        prompt: str,
        allowed_tools: frozenset[str],
        rw_paths: tuple[str, ...] = (),
        worktree_path: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[RunResult, TaintLevel]:
        if role == "subagent_ro" and rw_paths:
            raise PermissionError("subagent_ro cannot be granted rw_paths")
        child_grant = parent_grant.attenuate(suffix=role, allowed_tools=allowed_tools, rw_paths=())
        self.calls.append(
            {
                "parent_run_id": parent_run_id,
                "root_run_id": root_run_id,
                "role": role,
                "prompt": prompt,
                "allowed_tools": allowed_tools,
                "rw_paths": rw_paths,
                "worktree_path": worktree_path,
                "cancel_event": cancel_event,
                "child_grant": child_grant,
            },
        )
        phase = RunPhase.CANCELLED if (cancel_event is not None and cancel_event.is_set()) else self.phase
        res = RunResult(
            run_id="sub-1",
            session_id="sub:sub-1",
            phase=phase,
            final_output="" if phase == RunPhase.CANCELLED else self.output,
            taint_level=self.result_taint,
            step_count=1,
            error_code="CANCELLED" if phase == RunPhase.CANCELLED else None,
        )
        return res, parent_taint.escalate(res.taint_level)


def _make_parent_grant(ws: Path) -> ExecutionGrant:
    ws_str = str(ws.resolve())
    return ExecutionGrant(
        grant_id="g-parent",
        workspace_root=ws_str,
        ro_paths=(ws_str,),
        rw_paths=(ws_str,),
        allowed_tools=frozenset({"file", "search", "shell", "artifact_read", "code_exec", SCOUT_TOOL_NAME}),
    )


def test_scout_tool_definition_and_args_validation() -> None:
    defn = scout_tool_definition()
    assert defn["name"] == SCOUT_TOOL_NAME
    assert defn["parameters"]["additionalProperties"] is False
    assert defn["parameters"]["required"] == ["prompt"]

    ok = SpawnSubagentArgs.model_validate(
        {"prompt": "  find config  ", "focus_paths": ["src/a.py"], "max_steps": 4},
    )
    assert ok.prompt == "find config"
    assert ok.max_steps == 4
    assert ok.focus_paths == ["src/a.py"]

    # StrictInt rejects bool, out-of-range max_steps, empty/oversized prompt, traversal focus_paths, extra fields.
    invalid_payloads: list[dict[str, Any]] = [
        {"prompt": "x", "max_steps": True},
        {"prompt": "x", "max_steps": False},
        {"prompt": "x", "max_steps": MAX_SCOUT_STEPS + 1},
        {"prompt": "x", "max_steps": 0},
        {"prompt": "   "},
        {"prompt": "a\x00b"},
        {"prompt": "x" * (MAX_PROMPT_CHARS + 1)},
        {"prompt": "x", "focus_paths": ["../etc/passwd"]},
        {"prompt": "x", "focus_paths": ["/etc/passwd"]},
        {"prompt": "x", "focus_paths": ["a\x00b"]},
        {"prompt": "x", "focus_paths": [f"f{i}.py" for i in range(21)]},
        {"prompt": "x", "unexpected": 1},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValidationError):
            SpawnSubagentArgs.model_validate(payload)


async def test_scout_runner_attenuation_cap_taint_and_cancel(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "src").mkdir()
    (ws / "escape_link").symlink_to(Path("/etc"))

    grant = _make_parent_grant(ws)
    engine = _RecordingEngine(result_taint=TaintLevel.UNTRUSTED_DATA, output="found 3 matches")
    runner = ScoutSubagentRunner()

    # Symlink escape in focus_paths is rejected fail-closed without consuming quota.
    bad_path_out = await runner.run(
        cast(KernelEngine, engine),
        parent_run_id="p-1",
        root_run_id="root-1",
        parent_grant=grant,
        parent_taint=TaintLevel.TRUSTED_USER,
        cwd=ws,
        raw_args={"prompt": "inspect", "focus_paths": ["escape_link"]},
    )
    assert bad_path_out.exit_code == 1
    assert "[SCOUT_PATH_ERROR]" in bad_path_out.output
    assert runner.count_for_root("root-1") == 0
    assert len(engine.calls) == 0

    # Up to MAX_SCOUTS_PER_RUN (6) succeed; verify attenuation, max_steps cap, RO mode, and reverse taint escalation.
    for idx in range(MAX_SCOUTS_PER_RUN):
        out = await runner.run(
            cast(KernelEngine, engine),
            parent_run_id=f"p-{idx}",
            root_run_id="root-1",
            parent_grant=grant,
            parent_taint=TaintLevel.TRUSTED_USER,
            cwd=ws,
            raw_args={"prompt": f"task {idx}", "focus_paths": ["src"], "max_steps": 5},
        )
        assert out.exit_code == 0
        assert out.output == "found 3 matches"
        assert out.output_taint == TaintLevel.UNTRUSTED_DATA
        assert out.boundary_facts.workspace_mode == "ro"

    call = engine.calls[0]
    assert call["role"] == "subagent_ro"
    assert call["rw_paths"] == ()
    assert call["allowed_tools"] == SCOUT_ALLOWED_TOOLS
    assert SCOUT_TOOL_NAME not in call["child_grant"].allowed_tools
    assert "code_exec" not in call["child_grant"].allowed_tools
    assert call["child_grant"].rw_paths == ()
    assert call["child_grant"].max_steps == 5

    # 7th invocation for same root_run_id fails closed.
    over = await runner.run(
        cast(KernelEngine, engine),
        parent_run_id="p-7",
        root_run_id="root-1",
        parent_grant=grant,
        parent_taint=TaintLevel.TRUSTED_USER,
        cwd=ws,
        raw_args={"prompt": "one too many"},
    )
    assert over.exit_code == 1
    assert "[SCOUT_LIMIT_EXCEEDED]" in over.output
    assert len(engine.calls) == MAX_SCOUTS_PER_RUN

    # Cancel event propagation on a separate root_run_id.
    cancel_ev = asyncio.Event()
    cancel_ev.set()
    cancelled = await runner.run(
        cast(KernelEngine, engine),
        parent_run_id="p-cancel",
        root_run_id="root-2",
        parent_grant=grant,
        parent_taint=TaintLevel.TRUSTED_USER,
        cwd=ws,
        raw_args={"prompt": "cancelled task"},
        cancel_event=cancel_ev,
    )
    assert cancelled.exit_code == 1
    assert "[SCOUT_CANCELLED]" in cancelled.output
    assert cancelled.output_taint == TaintLevel.UNTRUSTED_DATA
    assert engine.calls[-1]["cancel_event"] is cancel_ev

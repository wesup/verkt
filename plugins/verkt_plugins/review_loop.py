"""Adversarial Worker -> RO Reviewer orchestration loop with 3-phase critic and worktree lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import verkt_plugins.review_diff as _review_diff
from verkt.domain.models import RunPhase, TaintLevel, VerktError
from verkt.domain.protocols import SandboxBackend
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import RunRequest, RunResult, TurnControl
from verkt.storage.stores import SqliteRunStore
from verkt_plugins.critic_probes import (
    ProbeResult,
    ProbeSpec,
    aggregate_critic_verdict,
    execute_critic_probes,
    parse_probe_specs,
)
from verkt_plugins.gate_integrity import IntegrityGateReport, run_integrity_gates
from verkt_plugins.review_diff import DiffBundle as DiffBundle
from verkt_plugins.review_diff import capture_base_sha as capture_base_sha
from verkt_plugins.review_verdict import (
    ReviewFinding as ReviewFinding,
)
from verkt_plugins.review_verdict import (
    ReviewVerdict as ReviewVerdict,
)
from verkt_plugins.review_verdict import (
    SeverityLevel as SeverityLevel,
)
from verkt_plugins.review_verdict import (
    VerdictKind as VerdictKind,
)
from verkt_plugins.review_verdict import (
    _extract_json_object as _extract_json_object,
)
from verkt_plugins.review_verdict import (
    parse_review_verdict as parse_review_verdict,
)
from verkt_plugins.review_verdict import (
    validate_max_review_rounds as validate_max_review_rounds,
)
from verkt_plugins.worktree_pool import EphemeralWorktreePool, MergeConflictError, WorktreeLease

__all__ = [
    "DiffBundle",
    "ReviewFinding",
    "ReviewVerdict",
    "SeverityLevel",
    "VerdictKind",
    "_extract_json_object",
    "capture_base_sha",
    "collect_worktree_diff",
    "execute_with_review",
    "parse_review_verdict",
    "validate_max_review_rounds",
]

_MAX_RETRY_SNIPPET_CHARS = 8_000
_REVIEWER_TOOLS: frozenset[str] = frozenset({"file", "search", "shell"})
_FORMAT_RETRY_TOOLS: frozenset[str] = frozenset({"search"})
_ORIG_GIT_BIN = _review_diff._git_bin  # pyright: ignore[reportPrivateUsage]
_git_bin = _ORIG_GIT_BIN


async def collect_worktree_diff(ws: Path, base_sha: str, *, max_chars: int = 24_000) -> str:
    """Collect redacted, sanitized diff since base_sha (delegating to review_diff)."""
    if _git_bin is not _ORIG_GIT_BIN:
        prev = _review_diff._git_bin  # pyright: ignore[reportPrivateUsage]
        _review_diff._git_bin = _git_bin  # pyright: ignore[reportPrivateUsage]
        try:
            bundle = await _review_diff.collect_worktree_diff(ws, base_sha, max_chars=max_chars)
        finally:
            _review_diff._git_bin = prev  # pyright: ignore[reportPrivateUsage]
        return bundle.diff_text
    bundle = await _review_diff.collect_worktree_diff(ws, base_sha, max_chars=max_chars)
    return bundle.diff_text


def _build_reviewer_prompt(
    original_prompt: str,
    diff_text: str,
    *,
    round_idx: int,
    enable_critic_probes: bool = False,
) -> str:
    probes_note = (
        ', "probes": [{"id": "p1", "kind": "command"|"python", "payload": "...", '
        '"timeout_sec": 5, "expect_exit": 0, "description": "..."}]'
        if enable_critic_probes
        else ""
    )
    return (
        f"You are an independent read-only adversarial code reviewer (review round {round_idx}).\n"
        "Inspect the modified files and tests using your read-only tools (file, search, shell) and hunt for "
        "semantic bugs, regex or edge-case false positives, missing requirements, or security holes.\n"
        "Do NOT assume the diff is correct; verify behavior against the task requirements.\n\n"
        f"## Original Task\n{original_prompt}\n\n"
        f"## Worktree Diff Since Baseline\n```diff\n{diff_text}\n```\n\n"
        "Return ONLY a single JSON object matching this exact schema (no extra commentary):\n"
        '{"verdict": "APPROVE"|"REVISE", "summary": "...", '
        '"findings": [{"severity": "high"|"medium"|"low", "location": "file:line", "issue": "...", "fix": "..."}]'
        f"{probes_note}}}\n"
        "Rules: APPROVE MUST have findings: []; REVISE MUST have at least one finding."
    )


def _build_format_retry_prompt(prior_output: str, parse_error: str) -> str:
    snippet = prior_output.strip()[:_MAX_RETRY_SNIPPET_CHARS]
    return (
        "Your previous review response could not be parsed as a valid verdict JSON.\n"
        f"Parse error: {parse_error}\n\n"
        "## Previous Review Output\n"
        f"{snippet}\n\n"
        "Do NOT call any tools. Return ONLY a single strict JSON object matching this exact schema "
        "(no markdown fences, no prose, no duplicate keys):\n"
        '{"verdict": "APPROVE"|"REVISE", "summary": "...", '
        '"findings": [{"severity": "high"|"medium"|"low", "location": "file:line", "issue": "...", "fix": "..."}]}\n'
        "Rules: APPROVE MUST have findings: []; REVISE MUST have at least one finding."
    )


async def _parse_or_retry_verdict(
    reviewer: KernelEngine,
    req: RunRequest,
    *,
    cur_result: RunResult,
    root_run_id: str,
    cur_taint: TaintLevel,
    ws: Path,
    raw_output: str,
    cancel_event: asyncio.Event | None,
) -> tuple[ReviewVerdict | None, dict[str, Any] | None, str | None, TaintLevel]:
    """Parse reviewer verdict; if non-empty output fails parsing, run one RO format-retry."""
    try:
        return parse_review_verdict(raw_output), _extract_json_object(raw_output), None, cur_taint
    except VerktError as exc:
        if not isinstance(cast(object, raw_output), str) or not raw_output.strip():
            return None, None, str(exc), cur_taint

        retry_res, retry_taint = await reviewer.run_subagent(
            parent_run_id=cur_result.run_id,
            root_run_id=root_run_id,
            parent_grant=req.grant,
            parent_taint=cur_taint,
            role="subagent_ro",
            prompt=_build_format_retry_prompt(raw_output, str(exc)),
            allowed_tools=_FORMAT_RETRY_TOOLS,
            rw_paths=(),
            worktree_path=str(ws),
            cancel_event=cancel_event,
        )
        if retry_res.phase != RunPhase.COMPLETED:
            return None, None, str(exc), retry_taint
        try:
            verdict = parse_review_verdict(retry_res.final_output)
            return verdict, _extract_json_object(retry_res.final_output), None, retry_taint
        except VerktError as retry_exc:
            return None, None, str(retry_exc), retry_taint


def _build_fix_prompt(summary: str, findings: tuple[ReviewFinding, ...], *, round_idx: int) -> str:
    lines = [
        f"Adversarial review round {round_idx} returned REVISE.",
        f"Summary: {summary}" if summary else "Address all findings below:",
        "",
        "Findings to fix:",
    ]
    for idx, f in enumerate(findings, start=1):
        lines.append(f"{idx}. [{f.severity.upper()}] {f.location}: {f.issue}\n   Required fix: {f.fix}")
    lines.append("")
    lines.append("Fix every finding cleanly, re-run the relevant tests to verify, and summarize the changes.")
    return "\n".join(lines)


def _forced_reason_findings(reasons: tuple[str, ...]) -> list[ReviewFinding]:
    return [
        ReviewFinding(
            severity="high",
            location="mechanical_critic",
            issue=reason,
            fix="Resolve the mechanical integrity gate or critic probe failure cleanly without weakening checks.",
        )
        for reason in reasons
    ]


async def _fail_review(
    sessions: SqliteRunStore,
    cur_result: RunResult,
    *,
    taint: Any,
    error_code: str,
    error_detail: str,
    round_idx: int,
    review_verdict: str,
    findings: list[dict[str, Any]],
) -> tuple[RunResult, dict[str, Any]]:
    await sessions.update_run(
        cur_result.run_id,
        phase=RunPhase.FAILED,
        taint_level=taint,
        error_code=error_code,
        error_detail=error_detail,
    )
    failed = RunResult(
        run_id=cur_result.run_id,
        session_id=cur_result.session_id,
        phase=RunPhase.FAILED,
        final_output=cur_result.final_output,
        taint_level=taint,
        step_count=cur_result.step_count,
        error_code=error_code,
        error_detail=error_detail,
    )
    return failed, {
        "review_rounds": round_idx,
        "review_verdict": review_verdict,
        "review_findings": findings,
    }


async def _run_three_phase_critic(
    *,
    ws: Path,
    base_sha: str,
    parsed: ReviewVerdict,
    raw_obj: dict[str, Any] | None,
    enable_integrity_gates: bool,
    enable_critic_probes: bool,
    sandbox: SandboxBackend | None,
    extra_ro_paths: tuple[str, ...],
    cancel_event: asyncio.Event | None,
) -> tuple[VerdictKind, str, tuple[ReviewFinding, ...]]:
    gate_report: IntegrityGateReport | None = (
        await asyncio.to_thread(run_integrity_gates, ws, base_sha) if enable_integrity_gates else None
    )
    probe_specs: tuple[ProbeSpec, ...] = ()
    probe_errors: tuple[str, ...] = ()
    probe_results: tuple[ProbeResult, ...] = ()

    if enable_critic_probes and raw_obj is not None:
        probe_specs, probe_errors = parse_probe_specs(raw_obj)
        if probe_specs:
            if sandbox is None:
                probe_errors = (*probe_errors, "sandbox is required to execute critic probes")
            else:
                probe_results = await execute_critic_probes(
                    probe_specs,
                    sandbox=sandbox,
                    worktree_path=ws,
                    ro_paths=extra_ro_paths,
                    cancel_event=cancel_event,
                )

    agg = aggregate_critic_verdict(
        llm_verdict=parsed.verdict,
        llm_summary=parsed.summary,
        llm_findings=tuple(f"[{f.severity}] {f.location}: {f.issue}" for f in parsed.findings),
        gate_report=gate_report,
        probe_results=probe_results,
        probe_parse_errors=probe_errors,
    )
    merged_findings = (*parsed.findings, *_forced_reason_findings(agg.forced_revise_reasons))
    summary = parsed.summary
    if agg.forced_revise_reasons:
        prefix = "; ".join(agg.forced_revise_reasons)
        summary = f"Mechanical critic forced REVISE: {prefix}" + (f" ({summary})" if summary else "")
    return agg.verdict, summary, merged_findings


async def _try_merge_worktree(
    worktree_pool: EphemeralWorktreePool | None,
    worktree_lease: WorktreeLease | None,
) -> str | None:
    if worktree_pool is None or worktree_lease is None:
        return None
    try:
        await worktree_pool.merge_to_base(worktree_lease)
        return None
    except MergeConflictError as exc:
        return str(exc)


async def execute_with_review(
    engine: KernelEngine,
    req: RunRequest,
    *,
    ws: Path,
    sessions: SqliteRunStore,
    max_review_rounds: int,
    readonly: bool,
    cancel_event: asyncio.Event | None = None,
    control: TurnControl | None = None,
    reviewer_engine: KernelEngine | None = None,
    enable_integrity_gates: bool = True,
    enable_critic_probes: bool = False,
    sandbox: SandboxBackend | None = None,
    worktree_pool: EphemeralWorktreePool | None = None,
    worktree_lease: WorktreeLease | None = None,
) -> tuple[RunResult, dict[str, Any]]:
    """Run Worker followed by up to max_review_rounds RO adversarial review/fix cycles."""
    max_review_rounds = validate_max_review_rounds(max_review_rounds)
    effective_cancel = (
        control.cancel_event if (control is not None and control.cancel_event is not None) else cancel_event
    )
    active_reviewer = reviewer_engine or engine
    extra_ro = worktree_lease.extra_ro_paths if worktree_lease is not None else ()

    try:
        base_sha = (
            worktree_lease.base_sha if worktree_lease is not None else await capture_base_sha(ws)
        )
        result = await engine.run(req, cancel_event=effective_cancel, control=control)

        if max_review_rounds <= 0 or readonly or result.phase != RunPhase.COMPLETED or base_sha is None:
            if result.phase == RunPhase.COMPLETED and not readonly:
                merge_err = await _try_merge_worktree(worktree_pool, worktree_lease)
                if merge_err is not None:
                    return await _fail_review(
                        sessions,
                        result,
                        taint=result.taint_level,
                        error_code="WORKTREE_MERGE_CONFLICT",
                        error_detail=merge_err,
                        round_idx=0,
                        review_verdict="FAILED",
                        findings=[],
                    )
            return result, {"review_rounds": 0, "review_verdict": "SKIPPED", "review_findings": []}

        root_run_id = req.root_run_id or result.run_id
        cur_taint = result.taint_level
        cur_result = result
        last_findings: list[dict[str, Any]] = []

        for round_idx in range(1, max_review_rounds + 1):
            try:
                diff_text = await collect_worktree_diff(ws, base_sha)
            except VerktError as exc:
                return await _fail_review(
                    sessions, cur_result, taint=cur_taint, error_code="REVIEW_DIFF_ERROR",
                    error_detail=str(exc), round_idx=round_idx - 1, review_verdict="FAILED", findings=last_findings,
                )

            if not diff_text.strip():
                if round_idx == 1:
                    return cur_result, {"review_rounds": 0, "review_verdict": "SKIPPED", "review_findings": []}
                return await _fail_review(
                    sessions, cur_result, taint=cur_taint, error_code="REVIEW_REJECTED",
                    error_detail="Worker reverted all changes after REVISE; refusing fabricated APPROVE",
                    round_idx=round_idx - 1, review_verdict="REVISE", findings=last_findings,
                )

            review_prompt = _build_reviewer_prompt(
                req.prompt, diff_text, round_idx=round_idx, enable_critic_probes=enable_critic_probes,
            )
            sub_res, escalated_taint = await active_reviewer.run_subagent(
                parent_run_id=cur_result.run_id, root_run_id=root_run_id, parent_grant=req.grant,
                parent_taint=cur_taint, role="subagent_ro", prompt=review_prompt,
                allowed_tools=_REVIEWER_TOOLS, rw_paths=(), worktree_path=str(ws), cancel_event=effective_cancel,
            )
            cur_taint = escalated_taint

            if sub_res.phase != RunPhase.COMPLETED:
                return await _fail_review(
                    sessions, cur_result, taint=cur_taint, error_code="REVIEW_FAILED",
                    error_detail=f"Adversarial reviewer did not complete ({sub_res.phase.value}: {sub_res.error_code})",
                    round_idx=round_idx, review_verdict="FAILED", findings=[],
                )

            parsed, raw_obj, parse_err, cur_taint = await _parse_or_retry_verdict(
                active_reviewer, req, cur_result=cur_result, root_run_id=root_run_id,
                cur_taint=cur_taint, ws=ws, raw_output=sub_res.final_output, cancel_event=effective_cancel,
            )
            if parsed is None:
                return await _fail_review(
                    sessions, cur_result, taint=cur_taint, error_code="REVIEW_PARSE_ERROR",
                    error_detail=parse_err or "REVIEW_PARSE_ERROR: invalid reviewer output",
                    round_idx=round_idx, review_verdict="PARSE_ERROR", findings=[],
                )

            final_verdict, final_summary, final_findings = await _run_three_phase_critic(
                ws=ws, base_sha=base_sha, parsed=parsed, raw_obj=raw_obj,
                enable_integrity_gates=enable_integrity_gates, enable_critic_probes=enable_critic_probes,
                sandbox=sandbox, extra_ro_paths=extra_ro, cancel_event=effective_cancel,
            )

            if final_verdict == "APPROVE":
                merge_err = await _try_merge_worktree(worktree_pool, worktree_lease)
                if merge_err is None:
                    return cur_result, {"review_rounds": round_idx, "review_verdict": "APPROVE", "review_findings": []}
                final_verdict = "REVISE"
                final_summary = f"Worktree merge conflict: {merge_err}"
                final_findings = (
                    ReviewFinding(
                        severity="high", location="worktree_merge",
                        issue=merge_err, fix="Resolve merge conflict against base repository.",
                    ),
                )

            serialized_findings = [asdict(f) for f in final_findings]
            last_findings = serialized_findings
            if round_idx >= max_review_rounds:
                summary_suffix = f" {final_summary}" if final_summary else ""
                return await _fail_review(
                    sessions, cur_result, taint=cur_taint, error_code="REVIEW_REJECTED",
                    error_detail=f"Reviewer rejected after {round_idx} round(s):{summary_suffix}".strip(),
                    round_idx=round_idx, review_verdict="REVISE", findings=serialized_findings,
                )

            fix_req = RunRequest(
                session_id=req.session_id, lane_key=req.lane_key,
                prompt=_build_fix_prompt(final_summary, final_findings, round_idx=round_idx),
                grant=req.grant, run_id=str(uuid.uuid4()), root_run_id=root_run_id,
                parent_run_id=cur_result.run_id, role=req.role, channel_id=req.channel_id,
                model_profile=req.model_profile, initial_taint=cur_taint,
                worktree_path=req.worktree_path, base_ref=req.base_ref, purpose=req.purpose,
            )
            cur_result = await engine.run(fix_req, cancel_event=effective_cancel, control=control)
            cur_taint = cur_taint.escalate(cur_result.taint_level)
            if cur_result.phase != RunPhase.COMPLETED:
                return cur_result, {
                    "review_rounds": round_idx, "review_verdict": "REVISE", "review_findings": serialized_findings,
                }

        return cur_result, {"review_rounds": max_review_rounds, "review_verdict": "SKIPPED", "review_findings": []}
    finally:
        if worktree_pool is not None and worktree_lease is not None:
            with contextlib.suppress(Exception):
                await worktree_pool.cleanup(worktree_lease)

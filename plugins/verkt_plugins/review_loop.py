"""Adversarial Worker -> RO Reviewer orchestration loop with fail-closed verdict parsing."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import stat
import subprocess
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from verkt.domain.models import RunPhase, TaintLevel, VerktError
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import RunRequest, RunResult
from verkt.security.sanitizer import clean_cut_redact, sanitize_untrusted_input
from verkt.storage.stores import SqliteRunStore

SeverityLevel = Literal["high", "medium", "low"]
VerdictKind = Literal["APPROVE", "REVISE"]

_VALID_SEVERITIES: frozenset[str] = frozenset({"high", "medium", "low"})
_VALID_VERDICTS: frozenset[str] = frozenset({"APPROVE", "REVISE"})
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_GIT_TIMEOUT_SEC = 15.0
_MAX_DIFF_CHARS = 24_000
_MAX_UNTRACKED_FILE_BYTES = 65_536
_MAX_UNTRACKED_FILES = 64
_MAX_BRACE_SCAN_ATTEMPTS = 32
_MAX_BRACE_SCAN_CHARS = 65_536
_MAX_RETRY_SNIPPET_CHARS = 8_000
_REVIEWER_TOOLS: frozenset[str] = frozenset({"file", "search", "shell"})
_FORMAT_RETRY_TOOLS: frozenset[str] = frozenset({"search"})


@dataclass(frozen=True, slots=True)
class ReviewFinding:
    severity: SeverityLevel
    location: str
    issue: str
    fix: str


@dataclass(frozen=True, slots=True)
class ReviewVerdict:
    verdict: VerdictKind
    findings: tuple[ReviewFinding, ...]
    summary: str


def validate_max_review_rounds(value: object) -> int:
    """Validate max_review_rounds as an int in 0..5 (rejecting bools)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"max_review_rounds must be an int in 0..5, got {type(value).__name__}")
    if value < 0 or value > 5:
        raise ValueError(f"max_review_rounds must be in 0..5, got {value}")
    return value


def _git_bin() -> str:
    return shutil.which("git") or "/usr/bin/git"


def _capture_base_sha_sync(ws: Path) -> str | None:
    try:
        proc = subprocess.run(
            [_git_bin(), "rev-parse", "--verify", "HEAD"],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha if _SHA_RE.fullmatch(sha) else None


async def capture_base_sha(ws: Path) -> str | None:
    """Capture HEAD commit SHA before Worker round 1; returns None if not a git repo."""
    return await asyncio.to_thread(_capture_base_sha_sync, ws)


def _read_untracked_regular_text(ws_resolved: Path, rel_path: str) -> str | None:
    if not rel_path or rel_path.startswith("/") or "\x00" in rel_path:
        return None
    candidate = ws_resolved / rel_path
    try:
        lstat_res = os.lstat(candidate)
    except OSError:
        return None
    if not stat.S_ISREG(lstat_res.st_mode):
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_relative_to(ws_resolved):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(candidate, flags)
    except OSError:
        return None
    try:
        fstat_res = os.fstat(fd)
        if not stat.S_ISREG(fstat_res.st_mode):
            return None
        raw = os.read(fd, _MAX_UNTRACKED_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if b"\x00" in raw:
        return None
    truncated = len(raw) > _MAX_UNTRACKED_FILE_BYTES
    text = raw[:_MAX_UNTRACKED_FILE_BYTES].decode("utf-8", errors="replace")
    if truncated:
        text += "\n... [truncated]"
    return text


def _collect_worktree_diff_sync(ws: Path, base_sha: str) -> str:
    if not isinstance(cast(object, base_sha), str) or not _SHA_RE.fullmatch(base_sha):
        raise VerktError(f"Invalid base_sha for diff collection: {base_sha!r}")
    git = _git_bin()
    parts: list[str] = []
    try:
        diff_proc = subprocess.run(
            [git, "diff", "--no-color", base_sha],
            cwd=str(ws),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VerktError(f"git diff failed: {exc}") from exc
    if diff_proc.returncode != 0:
        raise VerktError(f"git diff exited with {diff_proc.returncode}: {diff_proc.stderr.strip()}")
    if diff_proc.stdout.strip():
        parts.append(diff_proc.stdout)

    try:
        ls_proc = subprocess.run(
            [git, "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=str(ws),
            capture_output=True,
            timeout=_GIT_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VerktError(f"git ls-files failed: {exc}") from exc
    if ls_proc.returncode != 0:
        err_msg = ls_proc.stderr.decode("utf-8", errors="replace").strip()
        raise VerktError(f"git ls-files exited with {ls_proc.returncode}: {err_msg}")
    if ls_proc.stdout:
        ws_resolved = ws.resolve()
        raw_names = [p.decode("utf-8", errors="replace") for p in ls_proc.stdout.split(b"\x00") if p]
        for rel in sorted(raw_names)[:_MAX_UNTRACKED_FILES]:
            body = _read_untracked_regular_text(ws_resolved, rel)
            if body is None:
                continue
            parts.append(f"diff --git a/{rel} b/{rel}\n--- /dev/null\n+++ b/{rel}\n{body}\n")

    combined = "\n".join(parts).strip()
    if not combined:
        return ""
    redacted, _ = clean_cut_redact(combined)
    sanitized = sanitize_untrusted_input(redacted)
    if len(sanitized) > _MAX_DIFF_CHARS:
        return sanitized[:_MAX_DIFF_CHARS]
    return sanitized


async def collect_worktree_diff(ws: Path, base_sha: str) -> str:
    """Collect committed + staged + unstaged diff since base_sha plus untracked files."""
    return await asyncio.to_thread(_collect_worktree_diff_sync, ws, base_sha)


class _DuplicateJsonKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise _DuplicateJsonKeyError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    if text:
        try:
            direct = json.loads(text, parse_constant=_reject_nonfinite, object_pairs_hook=_reject_dup_keys)
            if isinstance(direct, dict):
                return cast(dict[str, Any], direct)
        except _DuplicateJsonKeyError as exc:
            raise VerktError(f"REVIEW_PARSE_ERROR: {exc}") from exc
        except (ValueError, RecursionError):
            pass

    found: list[tuple[int, dict[str, Any]]] = []
    pos = 0
    while True:
        fence_start = text.find("```", pos)
        if fence_start == -1:
            break
        nl = text.find("\n", fence_start + 3)
        if nl == -1:
            break
        fence_end = text.find("```", nl + 1)
        if fence_end == -1:
            break
        block = text[nl + 1 : fence_end].strip()
        if block:
            try:
                obj = json.loads(block, parse_constant=_reject_nonfinite, object_pairs_hook=_reject_dup_keys)
                if isinstance(obj, dict):
                    found.append((fence_start, cast(dict[str, Any], obj)))
            except _DuplicateJsonKeyError as exc:
                raise VerktError(f"REVIEW_PARSE_ERROR: {exc}") from exc
            except (ValueError, RecursionError):
                pass
        pos = fence_end + 3

    decoder = json.JSONDecoder(parse_constant=_reject_nonfinite, object_pairs_hook=_reject_dup_keys)
    scan_text = text[:_MAX_BRACE_SCAN_CHARS]
    brace = scan_text.find("{")
    attempts = 0
    while brace != -1 and attempts < _MAX_BRACE_SCAN_ATTEMPTS:
        attempts += 1
        try:
            obj, end_pos = decoder.raw_decode(scan_text, brace)
            if isinstance(obj, dict):
                found.append((brace, cast(dict[str, Any], obj)))
            brace = scan_text.find("{", end_pos)
            continue
        except _DuplicateJsonKeyError as exc:
            raise VerktError(f"REVIEW_PARSE_ERROR: {exc}") from exc
        except (ValueError, RecursionError):
            pass
        brace = scan_text.find("{", brace + 1)

    if not found:
        raise VerktError("REVIEW_PARSE_ERROR: reviewer output does not contain a valid JSON object")

    found.sort(key=lambda item: item[0])
    for _, candidate in reversed(found):
        if "verdict" in candidate:
            return candidate
    return found[0][1]


def parse_review_verdict(raw_text: str) -> ReviewVerdict:
    """Strictly parse and validate an adversarial reviewer JSON verdict (fail-closed)."""
    if not isinstance(cast(object, raw_text), str) or not raw_text.strip():
        raise VerktError("REVIEW_PARSE_ERROR: empty reviewer output")
    data = _extract_json_object(raw_text)

    verdict_raw = data.get("verdict")
    if not isinstance(verdict_raw, str) or verdict_raw not in _VALID_VERDICTS:
        raise VerktError(f"REVIEW_PARSE_ERROR: invalid verdict {verdict_raw!r}")
    verdict = cast(VerdictKind, verdict_raw)

    summary_raw = data.get("summary", "")
    if not isinstance(summary_raw, str):
        raise VerktError("REVIEW_PARSE_ERROR: summary must be a string")
    summary = summary_raw.strip()

    findings_raw = data.get("findings")
    if not isinstance(findings_raw, list):
        raise VerktError("REVIEW_PARSE_ERROR: findings must be a list")

    parsed_findings: list[ReviewFinding] = []
    for idx, item in enumerate(cast(list[Any], findings_raw)):
        if not isinstance(item, dict):
            raise VerktError(f"REVIEW_PARSE_ERROR: finding[{idx}] must be an object")
        fmap = cast(dict[str, Any], item)
        sev = fmap.get("severity")
        loc = fmap.get("location")
        issue = fmap.get("issue")
        fix = fmap.get("fix")
        if not isinstance(sev, str) or sev not in _VALID_SEVERITIES:
            raise VerktError(f"REVIEW_PARSE_ERROR: finding[{idx}].severity invalid: {sev!r}")
        if not isinstance(loc, str) or not loc.strip():
            raise VerktError(f"REVIEW_PARSE_ERROR: finding[{idx}].location must be non-empty")
        if not isinstance(issue, str) or not issue.strip():
            raise VerktError(f"REVIEW_PARSE_ERROR: finding[{idx}].issue must be non-empty")
        if not isinstance(fix, str) or not fix.strip():
            raise VerktError(f"REVIEW_PARSE_ERROR: finding[{idx}].fix must be non-empty")
        parsed_findings.append(
            ReviewFinding(
                severity=cast(SeverityLevel, sev),
                location=loc.strip(),
                issue=issue.strip(),
                fix=fix.strip(),
            )
        )

    if verdict == "APPROVE" and parsed_findings:
        raise VerktError("REVIEW_PARSE_ERROR: APPROVE verdict cannot include findings")
    if verdict == "REVISE" and not parsed_findings:
        raise VerktError("REVIEW_PARSE_ERROR: REVISE verdict requires at least one finding")

    return ReviewVerdict(verdict=verdict, findings=tuple(parsed_findings), summary=summary)


def _build_reviewer_prompt(original_prompt: str, diff_text: str, *, round_idx: int) -> str:
    return (
        f"You are an independent read-only adversarial code reviewer (review round {round_idx}).\n"
        "Inspect the modified files and tests using your read-only tools (file, search, shell) and hunt for "
        "semantic bugs, regex or edge-case false positives, missing requirements, or security holes.\n"
        "Do NOT assume the diff is correct; verify behavior against the task requirements.\n\n"
        f"## Original Task\n{original_prompt}\n\n"
        f"## Worktree Diff Since Baseline\n```diff\n{diff_text}\n```\n\n"
        "Return ONLY a single JSON object matching this exact schema (no extra commentary):\n"
        '{"verdict": "APPROVE"|"REVISE", "summary": "...", '
        '"findings": [{"severity": "high"|"medium"|"low", "location": "file:line", "issue": "...", "fix": "..."}]}\n'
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
    engine: KernelEngine,
    req: RunRequest,
    *,
    cur_result: RunResult,
    root_run_id: str,
    cur_taint: TaintLevel,
    ws: Path,
    raw_output: str,
    cancel_event: asyncio.Event | None,
) -> tuple[ReviewVerdict | None, str | None, TaintLevel]:
    """Parse reviewer verdict; if non-empty output fails parsing, run one RO format-retry."""
    try:
        return parse_review_verdict(raw_output), None, cur_taint
    except VerktError as exc:
        if not isinstance(cast(object, raw_output), str) or not raw_output.strip():
            return None, str(exc), cur_taint

        retry_res, retry_taint = await engine.run_subagent(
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
            return None, str(exc), retry_taint
        try:
            return parse_review_verdict(retry_res.final_output), None, retry_taint
        except VerktError as retry_exc:
            return None, str(retry_exc), retry_taint


def _build_fix_prompt(parsed: ReviewVerdict, *, round_idx: int) -> str:
    lines = [
        f"Adversarial review round {round_idx} returned REVISE.",
        f"Summary: {parsed.summary}" if parsed.summary else "Address all findings below:",
        "",
        "Findings to fix:",
    ]
    for idx, f in enumerate(parsed.findings, start=1):
        lines.append(f"{idx}. [{f.severity.upper()}] {f.location}: {f.issue}\n   Required fix: {f.fix}")
    lines.append("")
    lines.append("Fix every finding cleanly, re-run the relevant tests to verify, and summarize the changes.")
    return "\n".join(lines)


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


async def execute_with_review(
    engine: KernelEngine,
    req: RunRequest,
    *,
    ws: Path,
    sessions: SqliteRunStore,
    max_review_rounds: int,
    readonly: bool,
    cancel_event: asyncio.Event | None = None,
) -> tuple[RunResult, dict[str, Any]]:
    """Run Worker followed by up to max_review_rounds RO adversarial review/fix cycles."""
    max_review_rounds = validate_max_review_rounds(max_review_rounds)

    base_sha = await capture_base_sha(ws)
    result = await engine.run(req, cancel_event=cancel_event)

    if max_review_rounds <= 0 or readonly or result.phase != RunPhase.COMPLETED or base_sha is None:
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
                sessions,
                cur_result,
                taint=cur_taint,
                error_code="REVIEW_DIFF_ERROR",
                error_detail=str(exc),
                round_idx=round_idx - 1,
                review_verdict="FAILED",
                findings=last_findings,
            )

        if not diff_text.strip():
            if round_idx == 1:
                return cur_result, {
                    "review_rounds": 0,
                    "review_verdict": "SKIPPED",
                    "review_findings": [],
                }
            return await _fail_review(
                sessions,
                cur_result,
                taint=cur_taint,
                error_code="REVIEW_REJECTED",
                error_detail="Worker reverted all changes after REVISE; refusing fabricated APPROVE",
                round_idx=round_idx - 1,
                review_verdict="REVISE",
                findings=last_findings,
            )

        review_prompt = _build_reviewer_prompt(req.prompt, diff_text, round_idx=round_idx)
        sub_res, escalated_taint = await engine.run_subagent(
            parent_run_id=cur_result.run_id,
            root_run_id=root_run_id,
            parent_grant=req.grant,
            parent_taint=cur_taint,
            role="subagent_ro",
            prompt=review_prompt,
            allowed_tools=_REVIEWER_TOOLS,
            rw_paths=(),
            worktree_path=str(ws),
            cancel_event=cancel_event,
        )
        cur_taint = escalated_taint

        if sub_res.phase != RunPhase.COMPLETED:
            return await _fail_review(
                sessions,
                cur_result,
                taint=cur_taint,
                error_code="REVIEW_FAILED",
                error_detail=f"Adversarial reviewer did not complete ({sub_res.phase.value}: {sub_res.error_code})",
                round_idx=round_idx,
                review_verdict="FAILED",
                findings=[],
            )

        parsed, parse_err, cur_taint = await _parse_or_retry_verdict(
            engine,
            req,
            cur_result=cur_result,
            root_run_id=root_run_id,
            cur_taint=cur_taint,
            ws=ws,
            raw_output=sub_res.final_output,
            cancel_event=cancel_event,
        )
        if parsed is None:
            return await _fail_review(
                sessions,
                cur_result,
                taint=cur_taint,
                error_code="REVIEW_PARSE_ERROR",
                error_detail=parse_err or "REVIEW_PARSE_ERROR: invalid reviewer output",
                round_idx=round_idx,
                review_verdict="PARSE_ERROR",
                findings=[],
            )

        if parsed.verdict == "APPROVE":
            return cur_result, {"review_rounds": round_idx, "review_verdict": "APPROVE", "review_findings": []}

        serialized_findings = [asdict(f) for f in parsed.findings]
        last_findings = serialized_findings
        if round_idx >= max_review_rounds:
            summary_suffix = f" {parsed.summary}" if parsed.summary else ""
            return await _fail_review(
                sessions,
                cur_result,
                taint=cur_taint,
                error_code="REVIEW_REJECTED",
                error_detail=f"Reviewer rejected after {round_idx} round(s):{summary_suffix}".strip(),
                round_idx=round_idx,
                review_verdict="REVISE",
                findings=serialized_findings,
            )

        fix_req = RunRequest(
            session_id=req.session_id,
            lane_key=req.lane_key,
            prompt=_build_fix_prompt(parsed, round_idx=round_idx),
            grant=req.grant,
            run_id=str(uuid.uuid4()),
            root_run_id=root_run_id,
            parent_run_id=cur_result.run_id,
            role=req.role,
            channel_id=req.channel_id,
            model_profile=req.model_profile,
            initial_taint=cur_taint,
            worktree_path=req.worktree_path,
            base_ref=req.base_ref,
            purpose=req.purpose,
        )
        cur_result = await engine.run(fix_req, cancel_event=cancel_event)
        cur_taint = cur_taint.escalate(cur_result.taint_level)
        if cur_result.phase != RunPhase.COMPLETED:
            return cur_result, {
                "review_rounds": round_idx,
                "review_verdict": "REVISE",
                "review_findings": serialized_findings,
            }

    return cur_result, {"review_rounds": max_review_rounds, "review_verdict": "SKIPPED", "review_findings": []}

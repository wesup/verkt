"""Adversarial review verdict types, fail-closed JSON extraction, and schema validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, cast

from verkt.domain.models import VerktError

__all__ = [
    "ReviewFinding",
    "ReviewVerdict",
    "SeverityLevel",
    "VerdictKind",
    "_extract_json_object",
    "parse_review_verdict",
    "validate_max_review_rounds",
]

SeverityLevel = Literal["high", "medium", "low"]
VerdictKind = Literal["APPROVE", "REVISE"]

_VALID_SEVERITIES: frozenset[str] = frozenset({"high", "medium", "low"})
_VALID_VERDICTS: frozenset[str] = frozenset({"APPROVE", "REVISE"})
_MAX_BRACE_SCAN_ATTEMPTS = 32
_MAX_BRACE_SCAN_CHARS = 65_536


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

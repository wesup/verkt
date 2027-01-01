"""4-tier deterministic JSON tool-argument repair and Pydantic v2 validation."""

from __future__ import annotations

import json
from typing import Any, NoReturn, cast

from pydantic import BaseModel, ValidationError

from verkt.domain.models import VerktError

_MAX_INPUT_BYTES = 1_048_576
_MAX_SCAN_OFFSETS = 16


class ToolArgsRepairError(VerktError):
    """Fail-closed error when tool arguments cannot be repaired into a valid object."""


class _FatalJsonError(ValueError):
    """Unrecoverable JSON security error (duplicate keys or non-finite constants)."""


def _reject_const(tok: str) -> NoReturn:
    raise _FatalJsonError(f"Non-finite JSON constant: {tok!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _FatalJsonError(f"Duplicate JSON object key: {k!r}")
        out[k] = v
    return out


_DECODER = json.JSONDecoder(parse_constant=_reject_const, object_pairs_hook=_reject_dup_keys)


def _loads_dict(text: str) -> dict[str, Any]:
    obj: object = json.loads(text, parse_constant=_reject_const, object_pairs_hook=_reject_dup_keys)
    if not isinstance(obj, dict):
        raise _FatalJsonError(f"Tool arguments must be a JSON object, got {type(obj).__name__}")
    return cast(dict[str, Any], obj)


def _strip_trailing_commas(s: str) -> str:
    out: list[str] = []
    in_str, esc, n = False, False, len(s)
    for i, ch in enumerate(s):
        if in_str:
            out.append(ch)
            esc, in_str = (not esc) and ch == "\\", esc or ch != '"'
        elif ch == ",":
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            if j >= n or s[j] not in "}]":
                out.append(ch)
        else:
            in_str = ch == '"'
            out.append(ch)
    return "".join(out)


def _strip_fences_and_commas(text: str) -> str:
    s = text.strip()
    start = s.find("```")
    if start != -1 and "{" not in s[:start]:
        nl = s.find("\n", start + 3)
        b = nl + 1 if nl != -1 else start + 3
        end = s.find("```", b)
        s = (s[b:end] if end != -1 else s[b:]).strip()
    return _strip_trailing_commas(s)


def _tier3_raw_decode(text: str) -> dict[str, Any]:
    pos, scanned, last_err = 0, 0, cast(Exception, ToolArgsRepairError("No JSON object found"))
    while scanned < _MAX_SCAN_OFFSETS and (idx := text.find("{", pos)) != -1:
        scanned += 1
        sub, start_at = (_strip_trailing_commas(text[idx:]), 0) if idx > 0 and '"' in text[:idx] else (text, idx)
        try:
            obj, end = _DECODER.raw_decode(sub, start_at)
        except _FatalJsonError:
            raise
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            last_err, pos = exc, idx + 1
            continue
        if isinstance(obj, dict) and "{" not in sub[end:]:
            return cast(dict[str, Any], obj)
        raise ToolArgsRepairError("Ambiguous or non-object JSON payload")
    raise last_err


def _close_structure(text: str) -> str:
    stack: list[str] = []
    in_str = esc = False
    for ch in text:
        if in_str:
            esc, in_str = (not esc) and ch == "\\", esc or ch != '"'
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                raise ToolArgsRepairError(f"Unmatched closing bracket {ch!r}")
            stack.pop()
    fixed = (text[:-1] if in_str and esc else text) + ('"' if in_str else "")
    return _strip_trailing_commas(fixed.rstrip().rstrip(",").rstrip() + "".join(reversed(stack)))


def repair_tool_args(raw: str, *, allow_empty: bool = False) -> dict[str, Any]:
    """Deterministically repair LLM tool-call JSON across 4 tiers (fail-closed)."""
    if not isinstance(cast(object, raw), str):
        raise ToolArgsRepairError("Tool arguments must be a JSON object string")
    if not raw.strip():
        if allow_empty:
            return {}
        raise ToolArgsRepairError("Tool arguments must be a non-empty JSON object string")
    if len(raw) > _MAX_INPUT_BYTES or len(raw.encode("utf-8")) > _MAX_INPUT_BYTES:
        raise ToolArgsRepairError(f"Tool arguments exceed {_MAX_INPUT_BYTES} byte limit")
    err, t2 = cast(Exception | None, None), _strip_fences_and_commas(raw)
    fb = t2.find("{")
    for fn in (lambda: _loads_dict(raw), lambda: _loads_dict(t2), lambda: _tier3_raw_decode(t2),
               lambda: _loads_dict(_close_structure(t2[fb:])) if fb != -1 else _loads_dict("")):
        try:
            return fn()
        except _FatalJsonError as exc:
            raise ToolArgsRepairError(f"Failed to repair tool arguments JSON: {exc}") from exc
        except (json.JSONDecodeError, ValueError, ToolArgsRepairError, RecursionError) as exc:
            err = exc
    raise ToolArgsRepairError(f"Failed to repair tool arguments JSON: {err}") from err


def validate_tool_args[T: BaseModel](raw: str, model_cls: type[T]) -> T:
    """Repair raw tool-call JSON and validate against a Pydantic v2 model."""
    try:
        return model_cls.model_validate(repair_tool_args(raw))
    except ValidationError as exc:
        raise ToolArgsRepairError(f"Tool arguments failed schema validation: {exc}") from exc

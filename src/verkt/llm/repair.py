"""3-tier deterministic JSON tool-argument repair and Pydantic v2 validation."""

from __future__ import annotations

import json
from typing import Any, NoReturn, cast

from pydantic import BaseModel, ValidationError

from verkt.domain.models import VerktError


class ToolArgsRepairError(VerktError):
    """Fail-closed error when tool arguments cannot be repaired into a valid object."""


def _reject_const(tok: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant: {tok!r}")


def _loads_dict(text: str) -> dict[str, Any]:
    obj: object = json.loads(text, parse_constant=_reject_const)
    if not isinstance(obj, dict):
        raise ToolArgsRepairError(f"Tool arguments must be a JSON object, got {type(obj).__name__}")
    return cast(dict[str, Any], obj)


def _strip_fences_and_commas(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        s = (s[nl + 1 :] if nl != -1 else s[3:])
        s = (s[:-3] if s.endswith("```") else s).strip()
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
    return _strip_fences_and_commas(fixed.rstrip().rstrip(",").rstrip() + "".join(reversed(stack)))


def repair_tool_args(raw: str) -> dict[str, Any]:
    """Deterministically repair LLM tool-call JSON across 3 tiers (fail-closed)."""
    if not isinstance(cast(object, raw), str) or not raw.strip():
        raise ToolArgsRepairError("Tool arguments must be a non-empty JSON object string")
    t2, err = _strip_fences_and_commas(raw), cast(Exception | None, None)
    for cand in (raw, t2, None):
        try:
            return _loads_dict(_close_structure(t2) if cand is None else cand)
        except (json.JSONDecodeError, ValueError) as exc:
            err = exc
    raise ToolArgsRepairError(f"Failed to repair tool arguments JSON: {err}") from err


def validate_tool_args[T: BaseModel](raw: str, model_cls: type[T]) -> T:
    """Repair raw tool-call JSON and validate against a Pydantic v2 model."""
    try:
        return model_cls.model_validate(repair_tool_args(raw))
    except ValidationError as exc:
        raise ToolArgsRepairError(f"Tool arguments failed schema validation: {exc}") from exc

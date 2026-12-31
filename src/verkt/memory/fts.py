"""FTS5 query sanitization, strict boundary validators, and SQLite row mapping."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable
from typing import Literal, Protocol, TypeVar, cast, runtime_checkable

from verkt.domain.models import MemoryFact, TrustLevel

T = TypeVar("T")
SourceKind = Literal["user_explicit", "agent_observed", "tool_output", "dream_consolidated", "extracted_llm"]

_MAX_INT64 = (1 << 63) - 1
_MAX_FTS_TOKENS = 32
_MAX_TOKEN_LEN = 64
_FTS_OPERATORS = frozenset({"AND", "OR", "NOT", "NEAR"})
_TOKEN_RE = re.compile(r"(?i:NEAR/\d+)|\w+", re.UNICODE)


@runtime_checkable
class DbExecutor(Protocol):
    async def run_read(self, fn: Callable[[sqlite3.Connection], T]) -> T: ...
    async def run_write(self, fn: Callable[[sqlite3.Connection], T]) -> T: ...


def require_strict_pos_int(name: str, val: object) -> int:
    if type(val) is not int or val <= 0 or val > _MAX_INT64:
        raise ValueError(f"{name} must be a strictly positive int64, got {val!r}")
    return val


def require_nonempty_str(name: str, val: object) -> str:
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    return val


def require_no_nul_str(name: str, val: object) -> str:
    if not isinstance(val, str) or "\x00" in val:
        raise ValueError(f"{name} must be a string without NUL bytes")
    return val


def sanitize_fts5_query(raw: str) -> str:
    if not isinstance(cast(object, raw), str):
        raise ValueError(f"query_text must be str, got {type(raw).__name__}")
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.finditer(raw):
        tok = match.group(0)[:_MAX_TOKEN_LEN]
        upper = tok.upper()
        if upper in _FTS_OPERATORS or upper.startswith("NEAR/"):
            continue
        key = tok.casefold()
        if key in seen:
            continue
        seen.add(key)
        tokens.append(f'"{tok}"')
        if len(tokens) >= _MAX_FTS_TOKENS:
            break
    return " ".join(tokens)


def row_to_fact(row: sqlite3.Row) -> MemoryFact:
    return MemoryFact(
        fact_id=str(row["fact_id"]),
        namespace=str(row["namespace"]),
        entity_key=str(row["entity_key"]),
        value_text=str(row["value_text"]),
        source_kind=cast(SourceKind, str(row["source_kind"])),
        provenance_ref=str(row["provenance_ref"]),
        trust_level=TrustLevel(str(row["trust_level"])),
        valid_from_ms=int(row["valid_from_ms"]),
        tx_from_ms=int(row["tx_from_ms"]),
        valid_to_ms=None if row["valid_to_ms"] is None else int(row["valid_to_ms"]),
        tx_to_ms=None if row["tx_to_ms"] is None else int(row["tx_to_ms"]),
        supersedes_id=None if row["supersedes_id"] is None else str(row["supersedes_id"]),
        confidence=float(row["confidence"]),
    )


_row_to_fact = row_to_fact

"""Suspend-inclusive SQLite circuit breaker and purpose-based ModelBackend router."""

from __future__ import annotations

import asyncio
import email.utils
import inspect
import math
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast

import httpx

from verkt.domain import models as dm
from verkt.domain.protocols import ModelBackend
from verkt.llm.sse import StreamTruncatedError
from verkt.storage.engine import SqliteEngine

CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]
DeltaCb = Callable[[str], Awaitable[None] | None]

_MAX_INT64, _MAX_RETRY_AFTER_SEC = (1 << 63) - 1, 3600.0
_GEO_KEYWORDS = ("region", "country", "location", "geo")
_CIRCUIT_TABLE_DDL = """CREATE TABLE IF NOT EXISTS provider_circuit_state (
    provider_key       TEXT    PRIMARY KEY,
    state              TEXT    NOT NULL CHECK (state IN ('CLOSED', 'OPEN', 'HALF_OPEN')),
    failure_count      INTEGER NOT NULL DEFAULT 0 CHECK (failure_count >= 0),
    last_error_kind    TEXT,
    opened_at_ms       INTEGER CHECK (opened_at_ms IS NULL OR opened_at_ms > 0),
    cooldown_until_ms  INTEGER NOT NULL DEFAULT 0 CHECK (cooldown_until_ms >= 0),
    half_open_probe_id TEXT,
    updated_at_ms      INTEGER NOT NULL CHECK (updated_at_ms > 0)
) STRICT"""
_UPSERT_SQL = (
    "INSERT INTO provider_circuit_state (provider_key, state, failure_count, last_error_kind, opened_at_ms, "
    "cooldown_until_ms, half_open_probe_id, updated_at_ms) VALUES (?, ?, ?, ?, ?, ?, NULL, ?) "
    "ON CONFLICT(provider_key) DO UPDATE SET state = excluded.state, failure_count = excluded.failure_count, "
    "last_error_kind = excluded.last_error_kind, opened_at_ms = excluded.opened_at_ms, "
    "cooldown_until_ms = excluded.cooldown_until_ms, half_open_probe_id = NULL, "
    "updated_at_ms = excluded.updated_at_ms"
)


class AllProvidersUnavailableError(RuntimeError):
    """Fail-closed error raised when every candidate provider is open or fails transiently."""


@dataclass(frozen=True, slots=True)
class CircuitDecision:
    allowed: bool
    state: CircuitState
    probe_id: str | None
    cooldown_until_ms: int


def _require_inst[T](name: str, val: object, cls: type[T]) -> T:
    if not isinstance(val, cls):
        raise TypeError(f"{name} must be {cls.__name__}, got {type(val).__name__}")
    return val


def _require_nonempty_str(name: str, val: object) -> str:
    if not isinstance(val, str) or "\x00" in val or not val.strip():
        raise ValueError(f"{name} must be a non-empty string without NUL bytes, got {val!r}")
    return val.strip()


def _require_pos_int64(name: str, val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0 or val > _MAX_INT64:
        raise ValueError(f"{name} must be a strictly positive int64, got {val!r}")
    return val


async def ensure_circuit_schema(db: SqliteEngine) -> None:
    """Create the cross-process provider_circuit_state STRICT table idempotently."""
    engine = _require_inst("db", db, SqliteEngine)
    await engine.run_write(lambda conn: conn.execute(_CIRCUIT_TABLE_DDL))


def _clamp_retry_after(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        fval = float(raw)
        return min(_MAX_RETRY_AFTER_SEC, fval) if math.isfinite(fval) and fval >= 0.0 else None
    if isinstance(raw, str) and (s := raw.strip()):
        try:
            fval = float(s)
            return min(_MAX_RETRY_AFTER_SEC, fval) if math.isfinite(fval) and fval >= 0.0 else None
        except ValueError:
            pass
        try:
            dt = email.utils.parsedate_to_datetime(s)
            dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt
            return min(_MAX_RETRY_AFTER_SEC, max(0.0, (dt - datetime.now(tz=UTC)).total_seconds()))
        except (TypeError, ValueError, OverflowError):
            return None
    return None


def _headers_retry_after(headers: object) -> float | None:
    if not isinstance(headers, Mapping):
        return None
    for k, v in cast(Mapping[object, object], headers).items():
        if isinstance(k, str) and k.lower() == "retry-after":
            return _clamp_retry_after(v)
    return None


def _extract_status_and_retry(exc: BaseException) -> tuple[int | None, float | None, str]:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            body = exc.response.text
        except Exception:
            body = ""
        return int(exc.response.status_code), _headers_retry_after(exc.response.headers), body

    resp: object = getattr(exc, "response", None)
    raw_st: object = getattr(exc, "status_code", None)
    if raw_st is None and resp is not None:
        raw_st = getattr(resp, "status_code", None)
    status = raw_st if (isinstance(raw_st, int) and not isinstance(raw_st, bool)) else None
    retry = _clamp_retry_after(getattr(exc, "retry_after", None)) or _headers_retry_after(getattr(exc, "headers", None))
    if retry is None and resp is not None:
        retry = _headers_retry_after(getattr(resp, "headers", None))
    body = str(getattr(resp, "text", "")) if resp is not None and isinstance(getattr(resp, "text", None), str) else ""
    return status, retry, body


def classify_transient_error(exc: BaseException) -> tuple[bool, str, float | None]:
    """Classify whether an exception is transient (cooldown-eligible) vs fail-fast."""
    if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
        return False, "non_transient", None
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return True, "timeout", None
    if isinstance(exc, (ConnectionError, httpx.ConnectError, httpx.RemoteProtocolError, httpx.NetworkError)):
        return True, "connection_error", None
    if isinstance(exc, StreamTruncatedError):
        return True, "stream_truncated", None

    status, retry_after, body_text = _extract_status_and_retry(exc)
    if status == 429:
        return True, "http_429", retry_after
    if status is not None and 500 <= status <= 599:
        return True, f"http_{status}", retry_after
    if status == 400 and any(kw in f"{exc} {body_text}".lower() for kw in _GEO_KEYWORDS):
        return True, "geo_400", retry_after
    return False, "non_transient", None


class SqliteCircuitBreaker:
    """Cross-process suspend-inclusive SQLite circuit breaker using UTC wall-clock ms."""

    def __init__(
        self, db: SqliteEngine, *, base_backoff_sec: float = 5.0, max_backoff_sec: float = 3600.0,
        failure_threshold: int = 1, probe_lease_sec: float = 120.0, clock_ms: Callable[[], int] | None = None,
    ) -> None:
        self._db = _require_inst("db", db, SqliteEngine)
        dm.require_pos_finite_float("base_backoff_sec", base_backoff_sec)
        dm.require_pos_finite_float("max_backoff_sec", max_backoff_sec)
        dm.require_pos_int("failure_threshold", failure_threshold)
        dm.require_pos_finite_float("probe_lease_sec", probe_lease_sec)
        if max_backoff_sec < base_backoff_sec:
            raise ValueError("max_backoff_sec must be >= base_backoff_sec")
        self._base_backoff_sec, self._max_backoff_sec = float(base_backoff_sec), float(max_backoff_sec)
        self._failure_threshold = failure_threshold
        self._probe_lease_ms = max(1, int(probe_lease_sec * 1000))
        self._clock_ms = clock_ms
        self._schema_ready = False

    def _now_ms(self) -> int:
        raw = self._clock_ms() if self._clock_ms is not None else int(time.time() * 1000)
        return _require_pos_int64("clock_ms()", raw)

    def _ensure_table_sync(self, conn: sqlite3.Connection) -> None:
        if not self._schema_ready:
            conn.execute(_CIRCUIT_TABLE_DDL)
            self._schema_ready = True

    async def try_acquire(self, provider_key: str) -> CircuitDecision:
        """Atomically check circuit state and claim single-probe HALF_OPEN lease if expired."""
        key = _require_nonempty_str("provider_key", provider_key)
        now_ms = self._now_ms()

        def _txn(conn: sqlite3.Connection) -> CircuitDecision:
            self._ensure_table_sync(conn)
            row = conn.execute(
                "SELECT state, cooldown_until_ms, half_open_probe_id, updated_at_ms "
                "FROM provider_circuit_state WHERE provider_key = ?",
                (key,),
            ).fetchone()
            if row is None or str(row["state"]) == "CLOSED":
                return CircuitDecision(True, "CLOSED", None, 0)

            state, cooldown_until = str(row["state"]), int(row["cooldown_until_ms"])
            if state == "OPEN":
                if now_ms < cooldown_until:
                    return CircuitDecision(False, "OPEN", None, cooldown_until)
                pid = uuid.uuid4().hex
                conn.execute(
                    "UPDATE provider_circuit_state SET state = 'HALF_OPEN', half_open_probe_id = ?, "
                    "updated_at_ms = ? WHERE provider_key = ?",
                    (pid, now_ms, key),
                )
                return CircuitDecision(True, "HALF_OPEN", pid, cooldown_until)

            if row["half_open_probe_id"] is not None and (now_ms - int(row["updated_at_ms"])) < self._probe_lease_ms:
                return CircuitDecision(False, "HALF_OPEN", None, cooldown_until)
            pid = uuid.uuid4().hex
            conn.execute(
                "UPDATE provider_circuit_state SET half_open_probe_id = ?, updated_at_ms = ? WHERE provider_key = ?",
                (pid, now_ms, key),
            )
            return CircuitDecision(True, "HALF_OPEN", pid, cooldown_until)

        return await self._db.run_write(_txn)

    async def record_success(self, provider_key: str, *, probe_id: str | None = None) -> None:
        """Reset provider circuit to CLOSED and clear cooldown/probe state."""
        key = _require_nonempty_str("provider_key", provider_key)
        clean_probe = _require_nonempty_str("probe_id", probe_id) if probe_id is not None else None
        now_ms = self._now_ms()

        def _txn(conn: sqlite3.Connection) -> None:
            self._ensure_table_sync(conn)
            row = conn.execute(
                "SELECT state, half_open_probe_id FROM provider_circuit_state WHERE provider_key = ?", (key,)
            ).fetchone()
            if (row is not None and str(row["state"]) == "HALF_OPEN"
                    and clean_probe is not None and row["half_open_probe_id"] not in (None, clean_probe)):
                return
            conn.execute(_UPSERT_SQL, (key, "CLOSED", 0, None, None, 0, now_ms))

        await self._db.run_write(_txn)

    async def record_failure(
        self, provider_key: str, *, error_kind: str, retry_after_sec: float | None = None, probe_id: str | None = None
    ) -> int:
        """Increment failures, compute suspend-inclusive cooldown_until_ms, and open circuit."""
        key = _require_nonempty_str("provider_key", provider_key)
        kind = _require_nonempty_str("error_kind", error_kind)
        if retry_after_sec is not None:
            dm.require_nonneg_finite_float("retry_after_sec", retry_after_sec)
        if probe_id is not None:
            _require_nonempty_str("probe_id", probe_id)
        now_ms = self._now_ms()

        def _txn(conn: sqlite3.Connection) -> int:
            self._ensure_table_sync(conn)
            row = conn.execute(
                "SELECT state, failure_count, opened_at_ms FROM provider_circuit_state WHERE provider_key = ?", (key,)
            ).fetchone()
            prev_state = str(row["state"]) if row is not None else "CLOSED"
            new_failures = (int(row["failure_count"]) if row is not None else 0) + 1
            backoff_sec = min(self._max_backoff_sec, self._base_backoff_sec * (2 ** min(new_failures - 1, 30)))
            if retry_after_sec is not None:
                backoff_sec = max(backoff_sec, min(self._max_backoff_sec, float(retry_after_sec)))

            if new_failures >= self._failure_threshold or prev_state == "HALF_OPEN":
                next_state: CircuitState = "OPEN"
                opened_at = (
                    int(row["opened_at_ms"])
                    if (row is not None and row["opened_at_ms"] is not None and prev_state == "OPEN")
                    else now_ms
                )
                cooldown_until = now_ms + int(backoff_sec * 1000)
            else:
                next_state, opened_at, cooldown_until = "CLOSED", None, 0

            conn.execute(_UPSERT_SQL, (key, next_state, new_failures, kind, opened_at, cooldown_until, now_ms))
            return cooldown_until

        return await self._db.run_write(_txn)


def _validate_chain(label: str, chain: object) -> tuple[tuple[str, ModelBackend], ...]:
    if isinstance(chain, (str, bytes)) or not isinstance(chain, Sequence):
        raise TypeError(f"{label} must be a sequence of (provider_key, ModelBackend)")
    out: list[tuple[str, ModelBackend]] = []
    for idx, entry in enumerate(cast(Sequence[object], chain)):
        if not isinstance(entry, tuple) or len(pair := cast(tuple[object, ...], entry)) != 2:
            raise TypeError(f"{label}[{idx}] must be a (provider_key, ModelBackend) tuple")
        clean_key = _require_nonempty_str(f"{label}[{idx}].provider_key", pair[0])
        if not isinstance(pair[1], ModelBackend):
            raise TypeError(f"{label}[{idx}].backend must satisfy ModelBackend protocol")
        out.append((clean_key, pair[1]))
    return tuple(out)


def _require_mapping(name: str, val: object) -> Mapping[object, object]:
    if not isinstance(val, Mapping):
        raise TypeError(f"{name} must be a Mapping, got {type(val).__name__}")
    return cast(Mapping[object, object], val)


class PurposeModelRouter:
    """Routes LlmCallPurpose to ordered ModelBackend chains with circuit-breaker failover."""

    def __init__(
        self, routes: Mapping[dm.LlmCallPurpose, Sequence[tuple[str, ModelBackend]]], *,
        default_chain: Sequence[tuple[str, ModelBackend]] = (), breaker: SqliteCircuitBreaker | None = None,
    ) -> None:
        raw_routes = _require_mapping("routes", routes)
        validated_routes: dict[dm.LlmCallPurpose, tuple[tuple[str, ModelBackend], ...]] = {}
        first_backend: ModelBackend | None = None
        for k, v in raw_routes.items():
            purpose = _require_inst("route key", k, dm.LlmCallPurpose)
            validated = _validate_chain(f"routes[{purpose.value}]", v)
            validated_routes[purpose] = validated
            if first_backend is None and validated:
                first_backend = validated[0][1]

        validated_default = _validate_chain("default_chain", default_chain)
        if first_backend is None and validated_default:
            first_backend = validated_default[0][1]
        if first_backend is None:
            raise ValueError("PurposeModelRouter requires at least one backend in routes or default_chain")
        self._breaker = None if breaker is None else _require_inst("breaker", breaker, SqliteCircuitBreaker)
        self._routes, self._default_chain = validated_routes, validated_default
        self._last_cap = first_backend.capabilities()
        self._last_cap_var: ContextVar[dm.CapabilityMatrix | None] = ContextVar("verkt_purpose_last_cap", default=None)

    def capabilities(self) -> dm.CapabilityMatrix:
        return self._last_cap_var.get() or self._last_cap

    async def complete(
        self, *, frozen_prefix: Sequence[dict[str, Any]], timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (), tools: Sequence[dict[str, Any]] = (),
        purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP, on_delta: DeltaCb | None = None,
    ) -> tuple[dict[str, Any], dm.LlmUsage]:
        """Dispatch to the purpose's backend chain, skipping OPEN circuits and failing over."""
        purp = _require_inst("purpose", purpose, dm.LlmCallPurpose)
        chain = self._routes.get(purp) or self._default_chain
        if not chain:
            raise AllProvidersUnavailableError(f"No backend chain configured for purpose={purp.value}")

        reasons: list[str] = []
        for provider_key, backend in chain:
            probe_id: str | None = None
            if self._breaker is not None:
                dec = await self._breaker.try_acquire(provider_key)
                if not dec.allowed:
                    reasons.append(f"{provider_key}: circuit_{dec.state.lower()}(until_ms={dec.cooldown_until_ms})")
                    continue
                probe_id = dec.probe_id
            try:
                kw: dict[str, Any] = {
                    "frozen_prefix": frozen_prefix, "timeline": timeline,
                    "ephemeral_tail": ephemeral_tail, "tools": tools, "purpose": purp,
                }
                if on_delta is not None and "on_delta" in inspect.signature(backend.complete).parameters:
                    kw["on_delta"] = on_delta
                res = await cast(Callable[..., Awaitable[tuple[dict[str, Any], dm.LlmUsage]]], backend.complete)(**kw)
                if self._breaker is not None:
                    await self._breaker.record_success(provider_key, probe_id=probe_id)
                cap = backend.capabilities()
                self._last_cap_var.set(cap)
                self._last_cap = cap
                return res
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                is_transient, error_kind, retry_after = classify_transient_error(exc)
                if not is_transient:
                    raise
                if self._breaker is not None:
                    await self._breaker.record_failure(
                        provider_key, error_kind=error_kind, retry_after_sec=retry_after, probe_id=probe_id
                    )
                reasons.append(f"{provider_key}: {error_kind}({exc})")

        raise AllProvidersUnavailableError(f"All providers unavailable for purpose={purp.value}: {'; '.join(reasons)}")

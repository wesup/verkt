"""KV-cache economics, prefix drift guard, iteration budget soft-landing, and timeout recovery."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from verkt.domain.models import TurnBudgetSnapshot, require_nonneg_int, require_pos_finite_float, require_pos_int

_WARN_80_MSG = "Budget >= 80% reached: wrap up remaining work and prepare final answer."
_STOP_90_MSG = "Budget >= 90% reached: stop tool calls and finalize immediately."
_PATH_KEYS = ("path", "file_path", "target_path", "filepath", "filename")
_SNIPPET_CAP = 300
_FILES_CAP = 20


class PrefixDriftError(RuntimeError):
    """Raised when the immutable provider prompt prefix drifts unexpectedly."""


def _require_inst[T](name: str, val: object, cls: type[T]) -> T:
    if not isinstance(val, cls):
        raise TypeError(f"{name} must be {cls.__name__}, got {type(val).__name__}")
    return val


def _require_seq(name: str, val: object) -> Sequence[object]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence):
        raise TypeError(f"{name} must be a Sequence, got {type(val).__name__}")
    return cast(Sequence[object], val)


def _require_str_no_nul(name: str, val: object, *, non_empty: bool = False) -> str:
    s = _require_inst(name, val, str)
    if "\x00" in s:
        raise ValueError(f"{name} must not contain NUL bytes")
    if non_empty and not s.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return s


def _require_nonneg_finite_float(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {val!r}")
    return float(val)


def _require_ratio(name: str, val: object) -> float:
    require_pos_finite_float(name, val)
    fval = float(cast(int | float, val))
    if fval > 1.0:
        raise ValueError(f"{name} must be <= 1.0, got {val!r}")
    return fval


class KvCachePolicy:
    """Cache-TTL-aware compaction policy preserving warm KV prefixes under soft pressure."""

    def __init__(self, *, cache_ttl_sec: float = 300.0, soft_ratio: float = 0.75, hard_ratio: float = 0.90) -> None:
        require_pos_finite_float("cache_ttl_sec", cache_ttl_sec)
        soft, hard = _require_ratio("soft_ratio", soft_ratio), _require_ratio("hard_ratio", hard_ratio)
        if soft >= hard:
            raise ValueError(f"soft_ratio ({soft}) must be < hard_ratio ({hard})")
        self._cache_ttl_sec, self._soft_ratio, self._hard_ratio = float(cache_ttl_sec), soft, hard

    @property
    def cache_ttl_sec(self) -> float:
        return self._cache_ttl_sec

    @property
    def soft_ratio(self) -> float:
        return self._soft_ratio

    @property
    def hard_ratio(self) -> float:
        return self._hard_ratio

    def should_compact(
        self, ctx_tokens: int, max_ctx: int, *, last_call_mono: float | None, now_mono: float | None = None
    ) -> tuple[bool, str]:
        """Decide whether to compact now or defer to keep a warm provider KV prefix cache."""
        require_nonneg_int("ctx_tokens", ctx_tokens)
        require_pos_int("max_ctx", max_ctx)
        last_val = None if last_call_mono is None else _require_nonneg_finite_float("last_call_mono", last_call_mono)
        now_val = time.monotonic() if now_mono is None else _require_nonneg_finite_float("now_mono", now_mono)

        if ctx_tokens >= self._hard_ratio * max_ctx:
            return True, "hard_pressure"
        if ctx_tokens >= self._soft_ratio * max_ctx:
            if last_val is None:
                return True, "soft_pressure_cold"
            elapsed = now_val - last_val
            if elapsed < 0.0:
                raise ValueError(f"now_mono ({now_val}) must be >= last_call_mono ({last_val})")
            return (False, "cache_warm_deferred") if elapsed < self._cache_ttl_sec else (True, "cache_ttl_expired")
        return False, "below_soft"


@dataclass(frozen=True, slots=True)
class PrefixSnapshot:
    """Immutable SHA-256 fingerprint of the provider-visible static prompt prefix."""

    system_sha256: str
    pinned_sha256: str
    tools_sha256: str
    combined_hash: str
    byte_len: int


def describe_provider_prefix(
    system_prompt: str, pinned_context: str, tools_schema: Sequence[dict[str, Any]]
) -> PrefixSnapshot:
    """Compute a deterministic SHA-256 snapshot for (system_prompt, pinned_context, tools_schema)."""
    sys_b = _require_str_no_nul("system_prompt", system_prompt).encode("utf-8")
    pin_b = _require_str_no_nul("pinned_context", pinned_context).encode("utf-8")
    tools_list = [cast(dict[str, Any], _require_inst(f"tools_schema[{i}]", it, dict))
                  for i, it in enumerate(_require_seq("tools_schema", tools_schema))]
    tools_json = json.dumps(tools_list, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    tools_b = tools_json.encode("utf-8")

    sys_sha = hashlib.sha256(sys_b).hexdigest()
    pin_sha = hashlib.sha256(pin_b).hexdigest()
    tools_sha = hashlib.sha256(tools_b).hexdigest()
    combined = hashlib.sha256(f"{sys_sha}:{pin_sha}:{tools_sha}".encode("ascii")).hexdigest()
    return PrefixSnapshot(sys_sha, pin_sha, tools_sha, combined, len(sys_b) + len(pin_b) + len(tools_b))


class ProviderPrefixGuard:
    """Captures Turn-0 prefix snapshot and asserts zero unexpected drift across calls."""

    def __init__(self) -> None:
        self._baseline: PrefixSnapshot | None = None

    @property
    def baseline(self) -> PrefixSnapshot | None:
        return self._baseline

    @staticmethod
    def describe_provider_prefix(
        system_prompt: str, pinned_context: str, tools_schema: Sequence[dict[str, Any]]
    ) -> PrefixSnapshot:
        return describe_provider_prefix(system_prompt, pinned_context, tools_schema)

    def reset(self) -> None:
        self._baseline = None

    def assert_prefix_stable(self, current: PrefixSnapshot, *, raise_on_drift: bool = True) -> tuple[bool, str]:
        """Record baseline on first call and verify zero drift on all subsequent calls."""
        snap = _require_inst("current", current, PrefixSnapshot)
        do_raise = _require_inst("raise_on_drift", raise_on_drift, bool)
        if self._baseline is None:
            self._baseline = snap
            return True, "baseline_captured"
        if snap == self._baseline:
            return True, "stable"

        diffs = [
            f"{f} changed ({str(getattr(self._baseline, f))[:12]}.. -> {str(getattr(snap, f))[:12]}..)"
            for f in ("system_sha256", "pinned_sha256", "tools_sha256")
            if getattr(self._baseline, f) != getattr(snap, f)
        ]
        if self._baseline.byte_len != snap.byte_len:
            diffs.append(f"byte_len changed ({self._baseline.byte_len} -> {snap.byte_len})")
        detail = f"Prefix drift detected: {'; '.join(diffs)}"
        if do_raise:
            raise PrefixDriftError(detail)
        return False, detail


class IterationBudgetController:
    """StepBudgetPolicy with code_exec step refunds and 80%/90% budget soft-landing."""

    def __init__(self, *, warn_ratio: float = 0.80, stop_ratio: float = 0.90, max_refunds_cap: int = 6) -> None:
        warn, stop = _require_ratio("warn_ratio", warn_ratio), _require_ratio("stop_ratio", stop_ratio)
        if warn >= stop:
            raise ValueError(f"warn_ratio ({warn}) must be < stop_ratio ({stop})")
        require_nonneg_int("max_refunds_cap", max_refunds_cap)
        self._warn_ratio, self._stop_ratio, self._max_refunds_cap = warn, stop, max_refunds_cap
        self._refunds_used, self._warned_80 = 0, False
        self._last_step, self._last_refunded, self._last_tokens = 0, False, 0

    @property
    def refunds_used(self) -> int:
        return self._refunds_used

    @property
    def warned_80(self) -> bool:
        return self._warned_80

    def reset(self) -> None:
        """Reset per-run counters between independent runs."""
        self._refunds_used, self._warned_80 = 0, False
        self._last_step, self._last_refunded, self._last_tokens = 0, False, 0

    def evaluate_step(
        self, step_count: int, max_steps: int, budget: TurnBudgetSnapshot,
        tool_names: tuple[str, ...], all_ok: bool,
    ) -> tuple[bool, bool, str | None]:
        """Evaluate step refund, soft-landing warning (80%), and hard-stop (90%)."""
        require_nonneg_int("step_count", step_count)
        require_pos_int("max_steps", max_steps)
        snap = _require_inst("budget", budget, TurnBudgetSnapshot)
        ok_flag = _require_inst("all_ok", all_ok, bool)
        seq_names = _require_seq("tool_names", tool_names)
        names = tuple(_require_inst(f"tool_names[{i}]", t, str) for i, t in enumerate(seq_names))

        if (
            step_count < self._last_step
            or (step_count <= 1 and self._last_step > 0 and not self._last_refunded)
            or snap.tokens_spent < self._last_tokens
        ):
            self.reset()

        refund_cap = min(self._max_refunds_cap, max(1, max_steps // 2)) if self._max_refunds_cap > 0 else 0
        is_code_only = ok_flag and bool(names) and all(t == "code_exec" for t in names)
        refund_step = is_code_only and self._refunds_used < refund_cap

        eff_step = max(0, step_count - (1 if refund_step else 0))
        util = max(eff_step / max_steps, snap.tokens_spent / snap.tokens_limit, snap.usd_spent / snap.usd_limit)
        if util >= self._stop_ratio:
            self._last_step, self._last_refunded, self._last_tokens = step_count, False, snap.tokens_spent
            return False, True, _STOP_90_MSG
        if refund_step:
            self._refunds_used += 1
        self._last_step, self._last_refunded, self._last_tokens = step_count, refund_step, snap.tokens_spent
        if util >= self._warn_ratio and not self._warned_80:
            self._warned_80 = True
            return refund_step, False, _WARN_80_MSG
        return refund_step, False, None


def _decode_turn(raw: Mapping[str, Any]) -> dict[str, Any]:
    cj = raw.get("content_json")
    if isinstance(cj, str):
        try:
            parsed: object = json.loads(cj)
            if isinstance(parsed, dict):
                merged = dict(cast(dict[str, Any], parsed))
                if "role" not in merged and isinstance(raw.get("role"), str):
                    merged["role"] = raw["role"]
                return merged
        except json.JSONDecodeError:
            pass
    return dict(raw)


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            cast(str, b["text"])
            for item in cast(list[object], content)
            if isinstance(item, dict) and (b := cast(dict[str, Any], item)).get("type") == "text"
            and isinstance(b.get("text"), str)
        ]
        return " ".join(parts)
    return ""


def _extract_paths_from_args(raw_args: object, seen: set[str], out: list[str]) -> None:
    parsed: object = raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return
    if not isinstance(parsed, dict):
        return
    args = cast(dict[str, Any], parsed)
    candidates: list[object] = [args.get(k) for k in _PATH_KEYS]
    if isinstance(args.get("paths"), list):
        candidates.extend(cast(list[object], args["paths"]))
    for val in candidates:
        if isinstance(val, str) and (clean := val.strip()) and clean not in seen and len(out) < _FILES_CAP:
            seen.add(clean)
            out.append(clean)


def summarize_timeout_recovery(
    turns: Sequence[Mapping[str, Any]], *, run_id: str = "", reason: str = "timeout"
) -> str:
    """Build a deterministic 0-LLM progress report from SQLite turns after timeout or cancel."""
    seq = _require_seq("turns", turns)
    clean_run_id = _require_str_no_nul("run_id", run_id).strip()
    clean_reason = _require_str_no_nul("reason", reason, non_empty=True).strip()

    user_cnt = assistant_cnt = tool_cnt = 0
    tools_called: list[str] = []
    tools_seen: set[str] = set()
    files_touched: list[str] = []
    files_seen: set[str] = set()
    last_assistant = ""

    for idx, raw in enumerate(seq):
        if not isinstance(raw, Mapping):
            raise TypeError(f"turns[{idx}] must be a Mapping, got {type(raw).__name__}")
        turn = _decode_turn(cast(Mapping[str, Any], raw))
        role = str(turn.get("role", "")).strip()
        if role == "user":
            user_cnt += 1
        elif role == "assistant":
            assistant_cnt += 1
            if snippet := " ".join(_extract_text(turn.get("content")).split()):
                last_assistant = snippet[:_SNIPPET_CAP]
            if isinstance(tcs := turn.get("tool_calls"), list):
                for tc_obj in cast(list[object], tcs):
                    if not isinstance(tc_obj, dict):
                        continue
                    tc = cast(dict[str, Any], tc_obj)
                    fn = cast(dict[str, Any], tc["function"]) if isinstance(tc.get("function"), dict) else tc
                    if (tname := str(fn.get("name", "")).strip()) and tname not in tools_seen:
                        tools_seen.add(tname)
                        tools_called.append(tname)
                    _extract_paths_from_args(fn.get("arguments"), files_seen, files_touched)
        elif role == "tool":
            tool_cnt += 1
            if (tname := str(turn.get("name", "")).strip()) and tname not in tools_seen:
                tools_seen.add(tname)
                tools_called.append(tname)

    rid_part = f" run_id={clean_run_id}" if clean_run_id else ""
    return "\n".join([
        f"[RECOVERY_SUMMARY reason={clean_reason}{rid_part}]",
        f"Turns recorded: total={len(seq)} (user={user_cnt}, assistant={assistant_cnt}, tool={tool_cnt})",
        f"Tools called: {', '.join(tools_called) if tools_called else 'none'}",
        f"Files observed: {', '.join(files_touched) if files_touched else 'none'}",
        f"Last assistant note: {last_assistant if last_assistant else 'none'}",
        "Next step: inspect workspace status and resume from the last completed tool receipt.",
    ])

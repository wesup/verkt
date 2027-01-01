"""Write-ahead intent-first crash recovery for orphaned DISPATCHED intents."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

from verkt.domain.models import (
    BoundaryFacts,
    FencingError,
    IsolationState,
    RiskTier,
    RunPhase,
    TaintLevel,
    ToolIntent,
    ToolReceipt,
    require_nonneg_int,
    require_pos_int,
)
from verkt.domain.protocols import LaneLeaseStore, ToolIntentStore
from verkt.kernel.ports import RunSessionStore, ToolExecOutcome, default_clock_ms

ORPHAN_CONTENT = "crash_interrupted_unknown_side_effect"


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    retried_ro_ids: tuple[str, ...]
    repaired_orphan_ids: tuple[str, ...]


def _orphan_facts() -> BoundaryFacts:
    unk = IsolationState.UNKNOWN
    return BoundaryFacts("none", unk, unk, unk, False, False, "rw_worktree")


async def _record_orphan(
    sessions: RunSessionStore, intents: ToolIntentStore, *, intent_id: str, run_id: str,
    session_id: str, epoch: int, tool_call_id: str, lane_key: str, lease_token: str,
    prefix_hash: str, taint: TaintLevel, ts: int,
) -> None:
    rec = ToolReceipt(
        str(uuid.uuid4()), intent_id, -1, ORPHAN_CONTENT, taint, _orphan_facts(), 0,
    )
    await intents.record_receipt(rec, status="ORPHAN_REPAIRED", now_ms=ts)
    turn_json = json.dumps({"role": "tool", "tool_call_id": tool_call_id, "content": ORPHAN_CONTENT})
    await sessions.append_turn(
        session_id=session_id, run_id=run_id, lane_key=lane_key, lease_token=lease_token,
        compaction_epoch=epoch, role="tool", content_json=turn_json, taint_level=taint,
        prefix_hash=prefix_hash, now_ms=ts, tool_call_id=tool_call_id,
    )


async def recover_orphaned_intents(
    sessions: RunSessionStore, intents: ToolIntentStore, *, run_id: str, lane_key: str,
    lease_token: str, prefix_hash: str, now_ms: int | None = None,
    re_executor: Callable[[ToolIntent, dict[str, Any]], Awaitable[ToolExecOutcome]] | None = None,
    repair_ro_without_executor: bool = False,
) -> RecoveryReport:
    """Recover DISPATCHED intents without receipts: retry RO idempotently, repair RW/Tier3 without re-execution."""
    if not isinstance(cast(object, run_id), str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    ts = default_clock_ms() if now_ms is None else now_ms
    require_pos_int("now_ms", ts)
    rows = await sessions.list_dispatched_intents(run_id)
    retried_ro: list[str] = []
    repaired_orphan: list[str] = []

    for row in rows:
        intent_id, row_run_id, row_session_id = str(row["intent_id"]), str(row["run_id"]), str(row["session_id"])
        row_epoch = int(row.get("compaction_epoch", 0))
        require_nonneg_int("compaction_epoch", row_epoch)
        tool_call_id, tool_name = str(row["tool_call_id"]), str(row["tool_name"])
        args_json, risk_tier = str(row["args_canonical_json"]), RiskTier(str(row["risk_tier"]))

        if risk_tier == RiskTier.RO:
            await intents.bump_attempt(intent_id, ts)
            if re_executor is not None:
                intent = ToolIntent(
                    intent_id, row_run_id, int(row["step_idx"]), tool_call_id, tool_name,
                    args_json, risk_tier, TaintLevel(str(row["taint_at_call"])),
                )
                parsed_obj: Any = json.loads(args_json)
                args_d = cast(dict[str, Any], parsed_obj) if isinstance(parsed_obj, dict) else {}
                outcome = await re_executor(intent, args_d)
                receipt = ToolReceipt(
                    str(uuid.uuid4()), intent_id, outcome.exit_code, outcome.output,
                    outcome.output_taint, outcome.boundary_facts, outcome.duration_ms,
                )
                st_str = "COMPLETED" if outcome.exit_code == 0 else "FAILED"
                await intents.record_receipt(receipt, status=st_str, now_ms=ts)
                turn_json = json.dumps({"role": "tool", "tool_call_id": tool_call_id, "content": outcome.output})
                await sessions.append_turn(
                    session_id=row_session_id, run_id=row_run_id, lane_key=lane_key, lease_token=lease_token,
                    compaction_epoch=row_epoch, role="tool", content_json=turn_json,
                    taint_level=outcome.output_taint, prefix_hash=prefix_hash, now_ms=ts, tool_call_id=tool_call_id,
                )
            elif repair_ro_without_executor:
                await _record_orphan(
                    sessions, intents, intent_id=intent_id, run_id=row_run_id, session_id=row_session_id,
                    epoch=row_epoch, tool_call_id=tool_call_id, lane_key=lane_key, lease_token=lease_token,
                    prefix_hash=prefix_hash, taint=TaintLevel.TRUSTED_USER, ts=ts,
                )
                repaired_orphan.append(intent_id)
                continue
            retried_ro.append(intent_id)
            continue

        # RW_WORKTREE / TIER3_EXTERNAL: NEVER re-execute!
        await _record_orphan(
            sessions, intents, intent_id=intent_id, run_id=row_run_id, session_id=row_session_id,
            epoch=row_epoch, tool_call_id=tool_call_id, lane_key=lane_key, lease_token=lease_token,
            prefix_hash=prefix_hash, taint=TaintLevel.UNTRUSTED_DATA, ts=ts,
        )
        await sessions.update_run(
            row_run_id, taint_level=TaintLevel.UNTRUSTED_DATA, taint_reason="crash_recovery_orphan_repaired",
        )
        repaired_orphan.append(intent_id)

    return RecoveryReport(tuple(retried_ro), tuple(repaired_orphan))


async def recover_all_orphaned_runs(
    sessions: RunSessionStore, intents: ToolIntentStore, leases: LaneLeaseStore, *, now_ms: int | None = None,
) -> list[RecoveryReport]:
    """Recover all crashed runs with orphaned DISPATCHED intents while skipping actively leased lanes."""
    ts = default_clock_ms() if now_ms is None else now_ms
    require_pos_int("now_ms", ts)
    groups: dict[str, tuple[str, str]] = {}
    for row in await sessions.list_dispatched_intents(run_id=None):
        groups.setdefault(str(row["run_id"]), (str(row["lane_key"]), str(row.get("prefix_hash") or "")))
    reports: list[RecoveryReport] = []
    for rid, (lane_key, prefix_hash) in groups.items():
        try:
            token = await leases.acquire(lane_key, rid, 10_000, ts)
        except FencingError:
            continue
        try:
            rep = await recover_orphaned_intents(
                sessions, intents, run_id=rid, lane_key=lane_key, lease_token=token,
                prefix_hash=prefix_hash, now_ms=ts, repair_ro_without_executor=True,
            )
            await sessions.update_run(rid, phase=RunPhase.FAILED, finished_at_ms=ts, error_code="CRASH_RECOVERED")
            reports.append(rep)
        finally:
            await leases.release(lane_key, rid, token)
    return reports

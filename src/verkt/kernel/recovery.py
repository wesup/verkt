"""Write-ahead intent-first crash recovery for orphaned DISPATCHED intents."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

from verkt.domain.models import (
    BoundaryFacts,
    IsolationState,
    RiskTier,
    TaintLevel,
    ToolIntent,
    ToolReceipt,
    require_nonneg_int,
    require_pos_int,
)
from verkt.domain.protocols import ToolIntentStore
from verkt.kernel.ports import RunSessionStore, ToolExecOutcome, default_clock_ms

ORPHAN_CONTENT = "crash_interrupted_unknown_side_effect"


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    retried_ro_ids: tuple[str, ...]
    repaired_orphan_ids: tuple[str, ...]


def _orphan_facts() -> BoundaryFacts:
    unk = IsolationState.UNKNOWN
    return BoundaryFacts("none", unk, unk, unk, False, False, "rw_worktree")


async def recover_orphaned_intents(
    sessions: RunSessionStore,
    intents: ToolIntentStore,
    *,
    run_id: str,
    lane_key: str,
    lease_token: str,
    prefix_hash: str,
    now_ms: int | None = None,
    re_executor: Callable[[ToolIntent, dict[str, Any]], Awaitable[ToolExecOutcome]] | None = None,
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
        intent_id = str(row["intent_id"])
        row_run_id = str(row["run_id"])
        row_session_id = str(row["session_id"])
        row_epoch = int(row.get("compaction_epoch", 0))
        require_nonneg_int("compaction_epoch", row_epoch)
        step_idx = int(row["step_idx"])
        tool_call_id = str(row["tool_call_id"])
        tool_name = str(row["tool_name"])
        args_json = str(row["args_canonical_json"])
        risk_tier = RiskTier(str(row["risk_tier"]))
        taint_at_call = TaintLevel(str(row["taint_at_call"]))

        if risk_tier == RiskTier.RO:
            await intents.bump_attempt(intent_id, ts)
            if re_executor is not None:
                intent = ToolIntent(
                    intent_id=intent_id, run_id=row_run_id, step_idx=step_idx,
                    tool_call_id=tool_call_id, tool_name=tool_name,
                    args_canonical_json=args_json, risk_tier=risk_tier, taint_at_call=taint_at_call,
                )
                parsed_obj: Any = json.loads(args_json)
                args_dict = cast(dict[str, Any], parsed_obj) if isinstance(parsed_obj, dict) else {}
                outcome = await re_executor(intent, args_dict)
                receipt = ToolReceipt(
                    receipt_id=str(uuid.uuid4()), intent_id=intent_id, exit_code=outcome.exit_code,
                    output_preview=outcome.output, output_taint=outcome.output_taint,
                    boundary_facts=outcome.boundary_facts, duration_ms=outcome.duration_ms,
                )
                status = "COMPLETED" if outcome.exit_code == 0 else "FAILED"
                await intents.record_receipt(receipt, status=status, now_ms=ts)
                turn_json = json.dumps(
                    {"role": "tool", "tool_call_id": tool_call_id, "content": outcome.output},
                    separators=(",", ":"),
                )
                await sessions.append_turn(
                    session_id=row_session_id, run_id=row_run_id, lane_key=lane_key,
                    lease_token=lease_token, compaction_epoch=row_epoch, role="tool",
                    content_json=turn_json, taint_level=outcome.output_taint, prefix_hash=prefix_hash,
                    now_ms=ts, tool_call_id=tool_call_id,
                )
            retried_ro.append(intent_id)
            continue

        # RW_WORKTREE / TIER3_EXTERNAL: NEVER re-execute!
        receipt = ToolReceipt(
            receipt_id=str(uuid.uuid4()), intent_id=intent_id, exit_code=-1,
            output_preview=ORPHAN_CONTENT, output_taint=TaintLevel.UNTRUSTED_DATA,
            boundary_facts=_orphan_facts(), duration_ms=0,
        )
        await intents.record_receipt(receipt, status="ORPHAN_REPAIRED", now_ms=ts)
        turn_json = json.dumps(
            {"role": "tool", "tool_call_id": tool_call_id, "content": ORPHAN_CONTENT},
            separators=(",", ":"),
        )
        await sessions.append_turn(
            session_id=row_session_id, run_id=row_run_id, lane_key=lane_key,
            lease_token=lease_token, compaction_epoch=row_epoch, role="tool",
            content_json=turn_json, taint_level=TaintLevel.UNTRUSTED_DATA, prefix_hash=prefix_hash,
            now_ms=ts, tool_call_id=tool_call_id,
        )
        await sessions.update_run(
            row_run_id,
            taint_level=TaintLevel.UNTRUSTED_DATA,
            taint_reason="crash_recovery_orphan_repaired",
        )
        repaired_orphan.append(intent_id)

    return RecoveryReport(tuple(retried_ro), tuple(repaired_orphan))

"""Tool-call authorization, write-ahead intent recording, execution, and receipts."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from verkt.domain.models import (
    BoundaryFacts,
    IsolationState,
    LlmCallPurpose,
    MandateReplayError,
    RiskTier,
    TaintLevel,
    ToolIntent,
    ToolReceipt,
    TurnBudgetSnapshot,
    VerktError,
    require_pos_int,
)
from verkt.domain.security import ExecutionGrant, OwnerMandate
from verkt.kernel.ports import KernelDeps, RunRequest


def now_ms(deps: KernelDeps) -> int:
    ts = deps.clock_ms()
    require_pos_int("clock_ms", ts)
    return ts


def canon_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(slots=True)
class RunState:
    run_id: str
    root_run_id: str
    req: RunRequest
    lease_token: str
    taint: TaintLevel
    cwd: str
    purpose: LlmCallPurpose
    step_count: int = 0
    epoch: int = 0
    prev_prefix_hash: str | None = None
    budget: TurnBudgetSnapshot | None = None
    final_output: str = ""
    timeline: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    ephemeral_tail: list[str] = field(default_factory=list[str])
    cancel_event: asyncio.Event | None = None
    thread_cancel: threading.Event | None = None
    doom_hard_stopped: bool = False


async def append_turn_msg(
    deps: KernelDeps, st: RunState, msg: dict[str, Any], *, role: str, taint: TaintLevel,
    tool_call_id: str | None = None, offload_artifact_id: str | None = None,
) -> None:
    await deps.sessions.append_turn(
        session_id=st.req.session_id, run_id=st.run_id, lane_key=st.req.lane_key,
        lease_token=st.lease_token, compaction_epoch=st.epoch, role=role,
        content_json=json.dumps(msg, separators=(",", ":")), taint_level=taint,
        prefix_hash=deps.context.prefix_hash, now_ms=now_ms(deps),
        tool_call_id=tool_call_id, offload_artifact_id=offload_artifact_id,
    )


async def audit_event(
    deps: KernelDeps, event_type: str, detail: dict[str, Any], *, run_id: str, session_id: str,
) -> None:
    await deps.audit.log_event(event_type, detail, now_ms=now_ms(deps), run_id=run_id, session_id=session_id)


async def _record_tool_err(
    deps: KernelDeps, st: RunState, tc_id: str, text: str, *, is_subcall: bool,
) -> dict[str, Any]:
    if not is_subcall:
        msg = {"role": "tool", "tool_call_id": tc_id, "content": text}
        await append_turn_msg(deps, st, msg, role="tool", taint=st.taint, tool_call_id=tc_id)
        st.timeline.append(msg)
    return {"ok": False, "error": text, "output_taint": st.taint.value}


async def dispatch_tool_call(
    deps: KernelDeps, st: RunState, *, tc_id: str, tool_name: str,
    args_dict: dict[str, Any], is_subcall: bool, grant: ExecutionGrant | None = None,
) -> dict[str, Any]:
    """Run PEP -> write-ahead intent -> execute -> taint -> offload -> receipt -> doom-loop."""
    eff_grant = st.req.grant if grant is None else grant
    try:
        risk_tier, target_paths = deps.tools.classify(tool_name, args_dict, st.cwd)
        args_canonical = canon_json(args_dict)
    except (VerktError, ValueError, TypeError) as exc:
        return await _record_tool_err(deps, st, tc_id, f"[TOOL_VALIDATION_ERROR] {exc}", is_subcall=is_subcall)

    intent = ToolIntent(
        intent_id=str(uuid.uuid4()), run_id=st.run_id, step_idx=st.step_count,
        tool_call_id=tc_id, tool_name=tool_name, args_canonical_json=args_canonical,
        risk_tier=risk_tier, taint_at_call=st.taint, target_paths=target_paths,
    )
    decision = deps.pep.authorize(intent, grant=eff_grant, current_taint=st.taint, now_ms=now_ms(deps))
    mandate: OwnerMandate | None = None
    if not decision.allowed and decision.requires_mandate and deps.mandate_provider is not None:
        mandate = await deps.mandate_provider(intent, decision)
        if mandate is not None:
            decision = deps.pep.authorize(
                intent, grant=eff_grant, current_taint=st.taint, mandate=mandate, now_ms=now_ms(deps),
            )
        ev = "MANDATE_VERIFIED" if (mandate is not None and decision.allowed) else "MANDATE_REJECTED"
        await audit_event(
            deps, ev, {"intent_id": intent.intent_id, "tool_name": tool_name, "reason": decision.reason},
            run_id=st.run_id, session_id=st.req.session_id,
        )

    ev_type = (
        "PEP_ALLOW" if decision.allowed
        else ("SECOND_ORDER_RCE_BLOCKED" if "second_order_rce" in decision.reason else "PEP_DENY")
    )
    await audit_event(
        deps, ev_type,
        {"intent_id": intent.intent_id, "tool_name": tool_name, "risk_tier": risk_tier.value,
         "reason": decision.reason},
        run_id=st.run_id, session_id=st.req.session_id,
    )

    try:
        await deps.intents.record_intent(
            intent, decision, lane_key=st.req.lane_key, lease_token=st.lease_token,
            now_ms=now_ms(deps), mandate=mandate,
        )
    except MandateReplayError as exc:
        await audit_event(
            deps, "MANDATE_REJECTED", {"intent_id": intent.intent_id, "reason": str(exc)},
            run_id=st.run_id, session_id=st.req.session_id,
        )
        return await _record_tool_err(deps, st, tc_id, f"[PEP_DENIED] {exc}", is_subcall=is_subcall)

    if not decision.allowed:
        return await _record_tool_err(deps, st, tc_id, f"[PEP_DENIED] {decision.reason}", is_subcall=is_subcall)

    async def _subcall(sub_call_id: str, sub_tool: str, sub_args: dict[str, Any]) -> dict[str, Any]:
        try:
            sub_grant = eff_grant.attenuate(
                suffix="code_exec", allowed_tools=eff_grant.allowed_tools,
                rw_paths=eff_grant.rw_paths, forbid_recursive_code_exec=True,
            )
        except PermissionError as exc:
            return await _record_tool_err(deps, st, sub_call_id, f"[PEP_DENIED] {exc}", is_subcall=True)
        return await dispatch_tool_call(
            deps, st, tc_id=sub_call_id, tool_name=sub_tool, args_dict=sub_args,
            is_subcall=True, grant=sub_grant,
        )

    t0 = now_ms(deps)
    sub_cb = _subcall if tool_name == "code_exec" else None
    exec_fn = deps.tools.execute
    use_cancel = st.thread_cancel is not None and "cancel_event" in inspect.signature(exec_fn).parameters
    try:
        if use_cancel:
            outcome = await exec_fn(
                intent, args_dict, grant=eff_grant, cwd=st.cwd,
                dispatch_subcall=sub_cb, cancel_event=st.thread_cancel,
            )
        else:
            outcome = await exec_fn(intent, args_dict, grant=eff_grant, cwd=st.cwd, dispatch_subcall=sub_cb)
    except Exception as exc:
        err_text = f"[TOOL_EXEC_ERROR] {type(exc).__name__}: {exc}"
        unk = IsolationState.UNKNOWN
        ws_mode = "ro" if risk_tier == RiskTier.RO else "rw_worktree"
        fail_receipt = ToolReceipt(
            receipt_id=str(uuid.uuid4()), intent_id=intent.intent_id, exit_code=-1,
            output_preview=err_text[:4000], output_taint=st.taint,
            boundary_facts=BoundaryFacts("none", unk, unk, unk, False, False, ws_mode),
            duration_ms=max(0, now_ms(deps) - t0),
        )
        await deps.intents.record_receipt(fail_receipt, status="FAILED", now_ms=now_ms(deps))
        return await _record_tool_err(deps, st, tc_id, err_text, is_subcall=is_subcall)
    new_taint = st.taint.escalate(outcome.output_taint)
    if new_taint != st.taint:
        await audit_event(
            deps, "TAINT_ESCALATED",
            {"from": st.taint.value, "to": new_taint.value, "tool_name": tool_name, "intent_id": intent.intent_id},
            run_id=st.run_id, session_id=st.req.session_id,
        )
        st.taint = new_taint

    off = await deps.context.offload(st.req.session_id, st.run_id, "tool_offload", outcome.output, now_ms(deps))
    ws_hash = (
        await asyncio.to_thread(deps.workspace_hasher, st.cwd)
        if deps.workspace_hasher is not None else "static"
    )
    receipt = ToolReceipt(
        receipt_id=str(uuid.uuid4()), intent_id=intent.intent_id, exit_code=outcome.exit_code,
        output_preview=off.preview_text, output_taint=outcome.output_taint,
        boundary_facts=outcome.boundary_facts, duration_ms=outcome.duration_ms,
        offload_artifact_id=off.artifact_id, workspace_state_hash=ws_hash,
    )
    await deps.intents.record_receipt(
        receipt, status=("COMPLETED" if outcome.exit_code == 0 else "FAILED"), now_ms=now_ms(deps),
    )
    if not is_subcall:
        msg: dict[str, Any] = {"role": "tool", "tool_call_id": tc_id, "content": off.preview_text}
        if off.artifact_id is not None:
            msg["offload_artifact_id"] = off.artifact_id
        await append_turn_msg(
            deps, st, msg, role="tool", taint=outcome.output_taint,
            tool_call_id=tc_id, offload_artifact_id=off.artifact_id,
        )
        st.timeline.append(msg)
        doom = deps.context.record_doom_loop(
            tool_name, args_canonical, ws_hash, is_read_only=(risk_tier == RiskTier.RO),
        )
        if doom.tripped:
            await audit_event(
                deps, "DOOM_LOOP_TRIPPED",
                {"tool_name": tool_name, "reason": doom.reason, "workspace_state_hash": ws_hash,
                 "hard_stop": doom.hard_stop},
                run_id=st.run_id, session_id=st.req.session_id,
            )
            if doom.warning_message:
                st.ephemeral_tail.append(doom.warning_message)
            if doom.hard_stop:
                st.doom_hard_stopped = True
    return {
        "ok": outcome.exit_code == 0, "exit_code": outcome.exit_code,
        "output": off.preview_text, "output_taint": outcome.output_taint.value,
    }

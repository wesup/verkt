"""Tool-call authorization, write-ahead intent recording, execution, and receipts."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import threading
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, cast

from verkt.domain import models as dm
from verkt.domain.security import ExecutionGrant, OwnerMandate
from verkt.kernel.ports import KernelDeps, RunRequest, ToolExecOutcome, TurnHooks

_PARALLEL_RO_TOOLS: frozenset[str] = frozenset({"file", "search", "tool_search", "artifact_read"})


async def emit_hook(fn: Callable[..., Awaitable[None] | None] | None, *args: Any) -> None:
    if fn is None:
        return
    try:
        res = fn(*args)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logging.getLogger(__name__).debug("hook error: %s", exc)


def now_ms(deps: KernelDeps) -> int:
    ts = deps.clock_ms()
    dm.require_pos_int("clock_ms", ts)
    return ts


def canon_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(slots=True)
class RunState:
    run_id: str
    root_run_id: str
    req: RunRequest
    lease_token: str
    taint: dm.TaintLevel
    cwd: str
    purpose: dm.LlmCallPurpose
    step_count: int = 0
    epoch: int = 0
    prev_prefix_hash: str | None = None
    budget: dm.TurnBudgetSnapshot | None = None
    final_output: str = ""
    timeline: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    ephemeral_tail: list[str] = field(default_factory=list[str])
    cancel_event: asyncio.Event | None = None
    thread_cancel: threading.Event | None = None
    hooks: TurnHooks | None = None
    steer_queue: asyncio.Queue[str] | None = None
    doom_hard_stopped: bool = False


async def append_turn_msg(
    deps: KernelDeps, st: RunState, msg: dict[str, Any], *, role: str, taint: dm.TaintLevel,
    tool_call_id: str | None = None, offload_artifact_id: str | None = None,
) -> None:
    raw_c: object = msg.get("content")
    if isinstance(raw_c, list):
        clean_c: list[Any] = [
            {str(k): v for k, v in cast(dict[str, Any], b).items() if k != "data_b64"} if isinstance(b, dict) else b
            for b in cast(list[object], raw_c)
        ]
        msg = {**msg, "content": clean_c}
    await deps.sessions.append_turn(
        session_id=st.req.session_id, run_id=st.run_id, lane_key=st.req.lane_key, lease_token=st.lease_token,
        compaction_epoch=st.epoch, role=role, content_json=json.dumps(msg, separators=(",", ":")), taint_level=taint,
        prefix_hash=deps.context.prefix_hash, now_ms=now_ms(deps),
        tool_call_id=tool_call_id, offload_artifact_id=offload_artifact_id)


def prepare_user_turn(req: RunRequest, sanitize_fn: Callable[[str], str]) -> tuple[dict[str, Any], dict[str, Any]]:
    if not req.content_blocks:
        m: dict[str, Any] = {"role": "user", "content": sanitize_fn(req.prompt)}
        return m, m
    s_blks, w_blks = list[dict[str, Any]](), list[dict[str, Any]]()
    for b in req.content_blocks:
        sd, wd = b.to_storage_dict(), b.to_wire_dict()
        if b.type == "text" and b.text is not None:
            sd["text"] = wd["text"] = sanitize_fn(b.text)
        s_blks.append(sd)
        w_blks.append(wd)
    return {"role": "user", "content": s_blks}, {"role": "user", "content": w_blks}


async def drain_steer(
    state: RunState, *, sanitize_fn: Callable[[str], str], append_turn_fn: Callable[[dict[str, Any]], Awaitable[None]],
) -> int:
    if state.steer_queue is None:
        return 0
    count = 0
    while True:
        try:
            raw = cast(object, state.steer_queue.get_nowait())
        except asyncio.QueueEmpty:
            return count
        if isinstance(raw, str) and (clean := sanitize_fn(raw).strip()):
            msg: dict[str, Any] = {"role": "steer", "content": clean}
            await append_turn_fn(msg)
            state.timeline.append(msg)
            count += 1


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


async def _authorize_intent(
    deps: KernelDeps, st: RunState, intent: dm.ToolIntent, eff_grant: ExecutionGrant,
) -> str | None:
    decision = deps.pep.authorize(intent, grant=eff_grant, current_taint=st.taint, now_ms=now_ms(deps))
    mandate: OwnerMandate | None = None
    if not decision.allowed and decision.requires_mandate and deps.mandate_provider is not None:
        await emit_hook(st.hooks.on_approval_wait if st.hooks else None, True)
        try:
            mandate = await deps.mandate_provider(intent, decision)
        finally:
            await emit_hook(st.hooks.on_approval_wait if st.hooks else None, False)
        if mandate is not None:
            decision = deps.pep.authorize(
                intent, grant=eff_grant, current_taint=st.taint, mandate=mandate, now_ms=now_ms(deps))
        ev = "MANDATE_VERIFIED" if (mandate is not None and decision.allowed) else "MANDATE_REJECTED"
        await audit_event(deps, ev, {"intent_id": intent.intent_id, "tool_name": intent.tool_name,
                                     "reason": decision.reason}, run_id=st.run_id, session_id=st.req.session_id)
    ev_type = ("PEP_ALLOW" if decision.allowed
               else ("SECOND_ORDER_RCE_BLOCKED" if "second_order_rce" in decision.reason else "PEP_DENY"))
    await audit_event(deps, ev_type, {"intent_id": intent.intent_id, "tool_name": intent.tool_name,
                                      "risk_tier": intent.risk_tier.value, "reason": decision.reason},
                      run_id=st.run_id, session_id=st.req.session_id)
    try:
        await deps.intents.record_intent(intent, decision, lane_key=st.req.lane_key, lease_token=st.lease_token,
                                         now_ms=now_ms(deps), mandate=mandate)
    except dm.MandateReplayError as exc:
        await audit_event(deps, "MANDATE_REJECTED", {"intent_id": intent.intent_id, "reason": str(exc)},
                          run_id=st.run_id, session_id=st.req.session_id)
        return f"[PEP_DENIED] {exc}"
    return None if decision.allowed else f"[PEP_DENIED] {decision.reason}"


async def _record_exec_failure(
    deps: KernelDeps, st: RunState, intent: dm.ToolIntent, risk_tier: dm.RiskTier,
    exc: Exception, t0: int, *, is_subcall: bool,
) -> dict[str, Any]:
    err_text, unk = f"[TOOL_EXEC_ERROR] {type(exc).__name__}: {exc}", dm.IsolationState.UNKNOWN
    fail_rec = dm.ToolReceipt(
        str(uuid.uuid4()), intent.intent_id, -1, err_text[:4000], st.taint,
        dm.BoundaryFacts("none", unk, unk, unk, False, False, "ro" if risk_tier == dm.RiskTier.RO else "rw_worktree"),
        max(0, now_ms(deps) - t0))
    await deps.intents.record_receipt(fail_rec, status="FAILED", now_ms=now_ms(deps))
    return await _record_tool_err(deps, st, intent.tool_call_id, err_text, is_subcall=is_subcall)


async def _finalize_tool_outcome(
    deps: KernelDeps, st: RunState, intent: dm.ToolIntent, args_canonical: str,
    risk_tier: dm.RiskTier, outcome: ToolExecOutcome, *, is_subcall: bool,
) -> dict[str, Any]:
    new_taint = st.taint.escalate(outcome.output_taint)
    if new_taint != st.taint:
        await audit_event(deps, "TAINT_ESCALATED", {
            "from": st.taint.value, "to": new_taint.value, "tool_name": intent.tool_name,
            "intent_id": intent.intent_id}, run_id=st.run_id, session_id=st.req.session_id)
        st.taint = new_taint
    off = await deps.context.offload(st.req.session_id, st.run_id, "tool_offload", outcome.output, now_ms(deps))
    ws_hash = await asyncio.to_thread(deps.workspace_hasher, st.cwd) if deps.workspace_hasher is not None else "static"
    rec = dm.ToolReceipt(str(uuid.uuid4()), intent.intent_id, outcome.exit_code, off.preview_text, outcome.output_taint,
                         outcome.boundary_facts, outcome.duration_ms, off.artifact_id, ws_hash)
    await deps.intents.record_receipt(
        rec, status=("COMPLETED" if outcome.exit_code == 0 else "FAILED"), now_ms=now_ms(deps))
    if not is_subcall:
        msg: dict[str, Any] = {"role": "tool", "tool_call_id": intent.tool_call_id, "content": off.preview_text}
        if off.artifact_id is not None:
            msg["offload_artifact_id"] = off.artifact_id
        await append_turn_msg(deps, st, msg, role="tool", taint=outcome.output_taint,
                              tool_call_id=intent.tool_call_id, offload_artifact_id=off.artifact_id)
        st.timeline.append(msg)
        doom = deps.context.record_doom_loop(
            intent.tool_name, args_canonical, ws_hash, is_read_only=(risk_tier == dm.RiskTier.RO))
        if doom.tripped:
            await audit_event(deps, "DOOM_LOOP_TRIPPED", {
                "tool_name": intent.tool_name, "reason": doom.reason, "workspace_state_hash": ws_hash,
                "hard_stop": doom.hard_stop}, run_id=st.run_id, session_id=st.req.session_id)
            if doom.warning_message:
                st.ephemeral_tail.append(doom.warning_message)
            if doom.hard_stop:
                st.doom_hard_stopped = True
    return {"ok": outcome.exit_code == 0, "exit_code": outcome.exit_code,
            "output": off.preview_text, "output_taint": outcome.output_taint.value}


async def dispatch_tool_call(
    deps: KernelDeps, st: RunState, *, tc_id: str, tool_name: str,
    args_dict: dict[str, Any], is_subcall: bool, grant: ExecutionGrant | None = None,
) -> dict[str, Any]:
    """Run PEP -> write-ahead intent -> execute -> taint -> offload -> receipt -> doom-loop."""
    t0, res = now_ms(deps), cast(dict[str, Any] | None, None)
    await emit_hook(st.hooks.on_tool_start if st.hooks else None, tc_id, tool_name, args_dict)
    try:
        eff_grant = st.req.grant if grant is None else grant
        try:
            risk_tier, target_paths = deps.tools.classify(tool_name, args_dict, st.cwd)
            args_canonical = canon_json(args_dict)
        except (dm.VerktError, ValueError, TypeError) as exc:
            res = await _record_tool_err(deps, st, tc_id, f"[TOOL_VALIDATION_ERROR] {exc}", is_subcall=is_subcall)
            return res
        intent = dm.ToolIntent(str(uuid.uuid4()), st.run_id, st.step_count, tc_id, tool_name,
                               args_canonical, risk_tier, st.taint, target_paths)
        if (deny_err := await _authorize_intent(deps, st, intent, eff_grant)) is not None:
            res = await _record_tool_err(deps, st, tc_id, deny_err, is_subcall=is_subcall)
            return res

        async def _subcall(sub_call_id: str, sub_tool: str, sub_args: dict[str, Any]) -> dict[str, Any]:
            try:
                sub_grant = eff_grant.attenuate(
                    suffix="code_exec", allowed_tools=eff_grant.allowed_tools,
                    rw_paths=eff_grant.rw_paths, forbid_recursive_code_exec=True)
            except PermissionError as exc:
                return await _record_tool_err(deps, st, sub_call_id, f"[PEP_DENIED] {exc}", is_subcall=True)
            return await dispatch_tool_call(
                deps, st, tc_id=sub_call_id, tool_name=sub_tool, args_dict=sub_args, is_subcall=True, grant=sub_grant)

        t0, exec_fn = now_ms(deps), deps.tools.execute
        sub_cb = _subcall if tool_name == "code_exec" else None
        kw_ex: dict[str, Any] = ({"cancel_event": st.thread_cancel} if st.thread_cancel is not None
                                 and "cancel_event" in inspect.signature(exec_fn).parameters else {})
        try:
            outcome = await exec_fn(intent, args_dict, grant=eff_grant, cwd=st.cwd, dispatch_subcall=sub_cb, **kw_ex)
        except Exception as exc:
            res = await _record_exec_failure(deps, st, intent, risk_tier, exc, t0, is_subcall=is_subcall)
            return res
        res = await _finalize_tool_outcome(deps, st, intent, args_canonical, risk_tier, outcome, is_subcall=is_subcall)
        return res
    finally:
        rc = 0 if (res is not None and res.get("ok")) else 1
        await emit_hook(st.hooks.on_tool_end if st.hooks else None, tc_id, tool_name, rc, max(0, now_ms(deps) - t0))


async def dispatch_ro_batch(
    deps: KernelDeps, st: RunState, batch: list[tuple[str, str, dict[str, Any], tuple[str, ...], str]],
) -> bool:
    """3-phase parallel RO batch: sequential PEP/intent -> concurrent gather(sem=4) -> ordered finalize."""
    entries: list[tuple[str, str, dict[str, Any], str, dm.ToolIntent, str | None, int]] = []
    for tc_id, tool_name, args_dict, target_paths, args_canonical in batch:
        if tool_name not in _PARALLEL_RO_TOOLS:
            raise ValueError(f"non-parallel tool in RO batch: {tool_name}")
        if st.cancel_event is not None and st.cancel_event.is_set():
            return False
        t0 = now_ms(deps)
        await emit_hook(st.hooks.on_tool_start if st.hooks else None, tc_id, tool_name, args_dict)
        intent = dm.ToolIntent(str(uuid.uuid4()), st.run_id, st.step_count, tc_id, tool_name,
                               args_canonical, dm.RiskTier.RO, st.taint, target_paths)
        entries.append((tc_id, tool_name, args_dict, args_canonical, intent,
                        await _authorize_intent(deps, st, intent, st.req.grant), t0))

    sem, exec_fn = asyncio.Semaphore(4), deps.tools.execute
    kw_ex: dict[str, Any] = ({"cancel_event": st.thread_cancel} if st.thread_cancel is not None
                             and "cancel_event" in inspect.signature(exec_fn).parameters else {})

    async def _run_one(it: tuple[str, str, dict[str, Any], str, dm.ToolIntent, str | None, int]) -> Any:
        if it[5] is not None:
            return None
        async with sem:
            if st.cancel_event is not None and st.cancel_event.is_set():
                raise asyncio.CancelledError()
            try:
                return await exec_fn(it[4], it[2], grant=st.req.grant, cwd=st.cwd, dispatch_subcall=None, **kw_ex)
            except Exception as exc:
                return exc

    tasks = [asyncio.create_task(_run_one(e)) for e in entries]
    async def _cancel_tasks() -> None:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    try:
        if st.cancel_event is not None and tasks:
            wait_t, gather_f = asyncio.create_task(st.cancel_event.wait()), asyncio.gather(*tasks)
            try:
                done, _ = await asyncio.wait({gather_f, wait_t}, return_when=asyncio.FIRST_COMPLETED)
                if wait_t in done and not gather_f.done():
                    gather_f.cancel()
                    await _cancel_tasks()
                    return False
                results = list(gather_f.result())
            finally:
                wait_t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await wait_t
        else:
            results = list(await asyncio.gather(*tasks))
    except BaseException:
        await _cancel_tasks()
        raise

    all_ok = True
    for (tc_id, tool_name, _ad, args_canonical, intent, deny_err, t0), res in zip(entries, results, strict=True):
        if deny_err is not None:
            await _record_tool_err(deps, st, tc_id, deny_err, is_subcall=False)
            rc, all_ok = 1, False
        elif isinstance(res, ToolExecOutcome):
            out = await _finalize_tool_outcome(deps, st, intent, args_canonical, dm.RiskTier.RO, res, is_subcall=False)
            rc, all_ok = (0 if res.exit_code == 0 else 1), (all_ok and bool(out.get("ok")))
        else:
            exc = res if isinstance(res, Exception) else RuntimeError("missing tool outcome")
            await _record_exec_failure(deps, st, intent, dm.RiskTier.RO, exc, t0, is_subcall=False)
            rc, all_ok = 1, False
        await emit_hook(st.hooks.on_tool_end if st.hooks else None, tc_id, tool_name, rc, max(0, now_ms(deps) - t0))
    return all_ok

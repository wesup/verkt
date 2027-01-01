"""4-Phase KernelEngine: INGRESS -> ADMIT -> STEP_LOOP -> SETTLE + Subagent Isolation."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import threading
import uuid
from typing import Any, Literal, cast

from verkt.domain.models import (
    FencingError,
    LlmCallPurpose,
    RunPhase,
    TaintLevel,
    VerktError,
    require_nonneg_int,
    require_pos_finite_float,
    require_pos_int,
)
from verkt.domain.security import ExecutionGrant
from verkt.kernel.dispatch import (
    RunState,
    append_turn_msg,
    audit_event,
    dispatch_tool_call,
    drain_steer,
    emit_hook,
    now_ms,
    prepare_user_turn,
)
from verkt.kernel.ports import KernelDeps, RunRequest, RunResult, TurnControl


def _id_str(s: str) -> str:
    return s


def _purpose_for_role(role: str) -> LlmCallPurpose:
    return {"subagent_ro": LlmCallPurpose.SUBAGENT_RO, "subagent_worktree": LlmCallPurpose.SUBAGENT_WORKTREE}.get(
        role, LlmCallPurpose.MAIN_LOOP
    )


class KernelEngine:
    """Deterministic 4-phase execution kernel with fencing leases, PEP, and stop-gate."""

    def __init__(
        self, deps: KernelDeps, *, lease_ttl_ms: int = 30_000,
        heartbeat_interval_sec: float = 10.0, max_stop_gate_retries: int = 2,
    ) -> None:
        require_pos_int("lease_ttl_ms", lease_ttl_ms)
        require_pos_finite_float("heartbeat_interval_sec", heartbeat_interval_sec)
        require_nonneg_int("max_stop_gate_retries", max_stop_gate_retries)
        self._deps, self._lease_ttl_ms = deps, lease_ttl_ms
        self._heartbeat_interval_sec, self._max_stop_gate_retries = heartbeat_interval_sec, max_stop_gate_retries

    async def _heartbeat_loop(self, lane_key: str, run_id: str, token: str, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._heartbeat_interval_sec)
                return
            except TimeoutError:
                ok = await self._deps.leases.heartbeat(
                    lane_key, run_id, token, self._lease_ttl_ms, now_ms(self._deps),
                )
                if not ok:
                    return

    async def _fail(
        self, run_id: str, req: RunRequest, taint: TaintLevel, steps: int,
        code: str, detail: str, final_output: str = "",
    ) -> RunResult:
        await self._deps.sessions.update_run(
            run_id, phase=RunPhase.FAILED, taint_level=taint, step_count=steps,
            finished_at_ms=now_ms(self._deps), error_code=code, error_detail=detail)
        return RunResult(run_id, req.session_id, RunPhase.FAILED, final_output, taint, steps, code, detail)

    async def _cancel(self, st: RunState) -> RunResult:
        await self._deps.sessions.update_run(
            st.run_id, phase=RunPhase.CANCELLED, taint_level=st.taint,
            step_count=st.step_count, finished_at_ms=now_ms(self._deps), error_code="CANCELLED")
        return RunResult(
            st.run_id, st.req.session_id, RunPhase.CANCELLED, st.final_output, st.taint, st.step_count, "CANCELLED")

    async def _complete_model(
        self, st: RunState, frozen_prefix: list[dict[str, Any]],
        tl_msgs: list[dict[str, Any]], tail_msgs: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], Any] | None:
        fn = self._deps.model.complete
        params = inspect.signature(fn).parameters
        kw: dict[str, Any] = {
            "frozen_prefix": frozen_prefix, "timeline": tl_msgs, "ephemeral_tail": tail_msgs,
            "tools": self._deps.context.tools, "purpose": st.purpose,
        }
        if st.cancel_event is not None and "cancel_event" in params:
            kw["cancel_event"] = st.cancel_event
        if st.hooks is not None and st.hooks.on_delta is not None and "on_delta" in params:
            cb = st.hooks.on_delta
            async def _on_delta(chunk: str) -> None:
                await emit_hook(cb, chunk)
            kw["on_delta"] = _on_delta
        if st.cancel_event is None:
            return await fn(**kw)
        if st.cancel_event.is_set():
            return None
        comp_t, wait_t = asyncio.create_task(fn(**kw)), asyncio.create_task(st.cancel_event.wait())
        try:
            done, _ = await asyncio.wait({comp_t, wait_t}, return_when=asyncio.FIRST_COMPLETED)
            if wait_t in done and not comp_t.done():
                return None
            return comp_t.result()
        finally:
            for t in (comp_t, wait_t):
                if not t.done():
                    t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

    async def _maybe_compact(self, st: RunState) -> None:
        comp = self._deps.context.check_compaction(st.timeline, st.epoch)
        if not comp.needed or comp.compacted_turns == st.timeline:
            return
        st.epoch = comp.next_epoch
        for ct in comp.compacted_turns:
            await append_turn_msg(
                self._deps, st, ct, role=str(ct.get("role", "user")), taint=st.taint,
                tool_call_id=cast(str | None, ct.get("tool_call_id")),
                offload_artifact_id=cast(str | None, ct.get("offload_artifact_id")),
            )
        st.timeline = list(comp.compacted_turns)

    async def _handle_tool_calls(self, st: RunState, raw_tcs: list[Any]) -> None:
        for idx, tc_raw in enumerate(raw_tcs):
            if (st.cancel_event is not None and st.cancel_event.is_set()) or st.doom_hard_stopped:
                break
            tc = cast(dict[str, Any], tc_raw)
            tc_id = str(tc.get("id") or f"call_{st.step_count}_{idx}")
            t_name = str(tc.get("name") or "")
            raw_args = tc.get("arguments", "{}")
            try:
                if isinstance(raw_args, str):
                    args_dict = self._deps.tools.repair_args(raw_args if raw_args.strip() else "{}")
                elif isinstance(raw_args, dict):
                    args_dict = cast(dict[str, Any], raw_args)
                else:
                    raise VerktError(f"Unsupported tool arguments type: {type(raw_args).__name__}")
            except VerktError as exc:
                err_msg = {"role": "tool", "tool_call_id": tc_id, "content": f"[TOOL_ARGS_ERROR] {exc}"}
                await append_turn_msg(self._deps, st, err_msg, role="tool", taint=st.taint, tool_call_id=tc_id)
                st.timeline.append(err_msg)
                continue
            await dispatch_tool_call(
                self._deps, st, tc_id=tc_id, tool_name=t_name, args_dict=args_dict, is_subcall=False,
            )
            if (st.cancel_event is not None and st.cancel_event.is_set()) or st.doom_hard_stopped:
                break

    async def _drain_steer(self, st: RunState) -> int:
        san = self._deps.ingress_sanitizer or _id_str
        async def _app(m: dict[str, Any]) -> None:
            await append_turn_msg(self._deps, st, m, role="steer", taint=st.taint)
        return await drain_steer(st, sanitize_fn=san, append_turn_fn=_app)

    async def _step_and_settle(self, st: RunState, cancel_event: asyncio.Event | None) -> RunResult:
        stop_gate_retries = 0
        while True:
            await self._deps.sessions.update_run(
                st.run_id, phase=RunPhase.STEP_LOOP, taint_level=st.taint, step_count=st.step_count)
            while st.step_count < st.req.grant.max_steps:
                if cancel_event is not None and cancel_event.is_set():
                    return await self._cancel(st)
                await emit_hook(st.hooks.on_step if st.hooks else None, st.step_count + 1, RunPhase.STEP_LOOP)
                await self._drain_steer(st)
                await self._maybe_compact(st)
                frozen_prefix, tl_msgs, tail_msgs = self._deps.context.build_request(st.timeline, st.ephemeral_tail)
                st.ephemeral_tail.clear()
                comp = await self._complete_model(st, frozen_prefix, tl_msgs, tail_msgs)
                if comp is None:
                    return await self._cancel(st)
                assistant_msg, usage = comp
                cap, cur_ph = self._deps.model.capabilities(), self._deps.context.prefix_hash
                budget = await self._deps.ledger.record_call(
                    call_id=str(uuid.uuid4()), run_id=st.run_id, root_run_id=st.root_run_id,
                    session_id=st.req.session_id, purpose=st.purpose, provider_id=cap.provider_id,
                    model_id=cap.model_id, prefix_hash=cur_ph, prev_prefix_hash=st.prev_prefix_hash,
                    usage=usage, now_ms=now_ms(self._deps))
                st.budget, st.prev_prefix_hash = budget, cur_ph
                await append_turn_msg(self._deps, st, assistant_msg, role="assistant", taint=st.taint)
                st.timeline.append(assistant_msg)

                raw_tcs = cast(list[Any], assistant_msg.get("tool_calls") or [])
                if not raw_tcs:
                    st.final_output, st.step_count = str(assistant_msg.get("content") or ""), st.step_count + 1
                    await self._deps.sessions.update_run(
                        st.run_id, phase=RunPhase.STEP_LOOP, taint_level=st.taint, step_count=st.step_count)
                    break

                await self._handle_tool_calls(st, raw_tcs)
                st.step_count += 1
                if cancel_event is not None and cancel_event.is_set():
                    return await self._cancel(st)
                if st.doom_hard_stopped:
                    return await self._fail(
                        st.run_id, st.req, st.taint, st.step_count,
                        "DOOM_LOOP_HARD_STOP", "Doom-loop hard-stop limit exceeded", st.final_output)
                await self._deps.sessions.update_run(
                    st.run_id, phase=RunPhase.STEP_LOOP, taint_level=st.taint, step_count=st.step_count)
                if budget.exhausted:
                    break

            await self._drain_steer(st)
            await self._deps.sessions.update_run(
                st.run_id, phase=RunPhase.SETTLE, taint_level=st.taint, step_count=st.step_count)
            if self._deps.stop_gate is not None and st.req.worktree_path is not None:
                ok, violations = await asyncio.to_thread(
                    self._deps.stop_gate.verify_worktree, st.req.worktree_path, st.req.base_ref)
                if not ok:
                    b_ex = st.budget is not None and st.budget.exhausted
                    can_r = stop_gate_retries < self._max_stop_gate_retries and st.step_count < st.req.grant.max_steps
                    if not b_ex and can_r:
                        stop_gate_retries += 1
                        st.ephemeral_tail.append("[STOP_GATE_VIOLATIONS]\n" + "\n".join(violations))
                        continue
                    return await self._fail(
                        st.run_id, st.req, st.taint, st.step_count,
                        "STOP_GATE_REJECTED", "; ".join(violations), st.final_output)

            await self._deps.sessions.update_run(
                st.run_id, phase=RunPhase.COMPLETED, taint_level=st.taint,
                step_count=st.step_count, finished_at_ms=now_ms(self._deps))
            return RunResult(st.run_id, st.req.session_id, RunPhase.COMPLETED, st.final_output, st.taint, st.step_count)

    async def run(
        self, req: RunRequest, *, cancel_event: asyncio.Event | None = None, control: TurnControl | None = None,
    ) -> RunResult:
        """Execute a single run through INGRESS -> ADMIT -> STEP_LOOP -> SETTLE."""
        if control is not None and control.cancel_event is not None:
            cancel_event = control.cancel_event
        run_id = req.run_id or str(uuid.uuid4())
        root_run_id = req.root_run_id or run_id
        if not isinstance(cast(object, req.prompt), str) or (not req.content_blocks and not req.prompt.strip()):
            return RunResult(run_id, req.session_id, RunPhase.FAILED, "", req.initial_taint, 0,
                             "INVALID_PROMPT", "Prompt must be a non-empty string")
        san = self._deps.ingress_sanitizer or _id_str
        ts = now_ms(self._deps)
        epoch = await self._deps.sessions.ensure_session(
            session_id=req.session_id, lane_key=req.lane_key, channel_id=req.channel_id,
            workspace_root=req.grant.workspace_root, model_profile=req.model_profile.value,
            prefix_hash=self._deps.context.prefix_hash, now_ms=ts)
        await self._deps.sessions.create_run(
            run_id=run_id, root_run_id=root_run_id, parent_run_id=req.parent_run_id,
            session_id=req.session_id, role=req.role, grant=req.grant,
            taint_level=req.initial_taint, worktree_path=req.worktree_path, now_ms=ts)
        await self._deps.sessions.update_run(
            run_id, phase=RunPhase.ADMIT, taint_level=req.initial_taint, step_count=0)
        root_budget = await self._deps.sessions.get_run_budget(root_run_id)
        if root_budget is not None and root_budget.exhausted:
            return await self._fail(
                run_id, req, req.initial_taint, 0, "BUDGET_EXHAUSTED",
                f"Root run {root_run_id} budget is already exhausted")
        if req.grant.require_verified_sandbox:
            facts = await asyncio.to_thread(self._deps.sandbox.probe)
            if not facts.satisfies_strict(allow_network=req.grant.allow_network):
                await audit_event(
                    self._deps, "SANDBOX_FALLBACK_BLOCKED",
                    {"backend": facts.backend, "facts": json.loads(facts.to_json())},
                    run_id=run_id, session_id=req.session_id)
                return await self._fail(
                    run_id, req, req.initial_taint, 0, "SANDBOX_UNAVAILABLE",
                    f"Sandbox backend {facts.backend!r} failed strict probe")
        try:
            lease_token = await self._deps.leases.acquire(
                req.lane_key, run_id, self._lease_ttl_ms, now_ms(self._deps))
        except FencingError as exc:
            await audit_event(
                self._deps, "FENCING_LEASE_REJECTED", {"lane_key": req.lane_key, "reason": str(exc)},
                run_id=run_id, session_id=req.session_id)
            return await self._fail(run_id, req, req.initial_taint, 0, "FENCING_LEASE_REJECTED", str(exc))

        hb_stop = asyncio.Event()
        hb_task = asyncio.create_task(self._heartbeat_loop(req.lane_key, run_id, lease_token, hb_stop))
        thread_cancel = threading.Event() if cancel_event is not None else None
        bridge_task: asyncio.Task[None] | None = None
        if cancel_event is not None and thread_cancel is not None:
            if cancel_event.is_set():
                thread_cancel.set()
            else:
                async def _bridge(ev: asyncio.Event = cancel_event, tev: threading.Event = thread_cancel) -> None:
                    await ev.wait()
                    tev.set()
                bridge_task = asyncio.create_task(_bridge())
        st = RunState(
            run_id=run_id, root_run_id=root_run_id, req=req, lease_token=lease_token,
            taint=req.initial_taint, cwd=(req.worktree_path or req.grant.workspace_root),
            purpose=(req.purpose or _purpose_for_role(req.role)), epoch=epoch,
            cancel_event=cancel_event, thread_cancel=thread_cancel,
            hooks=control.hooks if control is not None else None,
            steer_queue=control.steer_queue if control is not None else None)
        try:
            prior = await self._deps.sessions.load_turns(req.session_id, st.epoch)
            st.timeline = [
                {**cast(dict[str, Any], json.loads(str(r["content_json"]))),
                 **({"offload_artifact_id": str(r["offload_artifact_id"])} if r.get("offload_artifact_id") else {})}
                for r in prior]
            store_msg, wire_msg = prepare_user_turn(req, san)
            await append_turn_msg(self._deps, st, store_msg, role="user", taint=st.taint)
            st.timeline.append(wire_msg)
            return await self._step_and_settle(st, cancel_event)
        except asyncio.CancelledError:
            await self._deps.sessions.update_run(
                run_id, phase=RunPhase.CANCELLED, taint_level=st.taint,
                step_count=st.step_count, finished_at_ms=now_ms(self._deps), error_code="CANCELLED")
            raise
        except FencingError as exc:
            await audit_event(
                self._deps, "FENCING_LEASE_REJECTED", {"lane_key": req.lane_key, "reason": str(exc)},
                run_id=run_id, session_id=req.session_id)
            return await self._fail(run_id, req, st.taint, st.step_count, "FENCING_LEASE_REJECTED", str(exc))
        except Exception as exc:
            return await self._fail(run_id, req, st.taint, st.step_count, "KERNEL_ERROR", str(exc))
        finally:
            if bridge_task is not None:
                bridge_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bridge_task
            hb_stop.set()
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await hb_task
            await self._deps.leases.release(req.lane_key, run_id, lease_token)

    async def run_subagent(
        self, *, parent_run_id: str, root_run_id: str, parent_grant: ExecutionGrant, parent_taint: TaintLevel,
        role: Literal["subagent_ro", "subagent_worktree"], prompt: str, allowed_tools: frozenset[str],
        rw_paths: tuple[str, ...] = (), worktree_path: str | None = None, cancel_event: asyncio.Event | None = None,
    ) -> tuple[RunResult, TaintLevel]:
        """Run an isolated subagent with attenuated grant, shared root_run_id budget, and reverse taint escalation."""
        if role == "subagent_ro" and rw_paths:
            raise PermissionError("subagent_ro cannot be granted rw_paths")
        child_run_id = str(uuid.uuid4())
        child_grant = parent_grant.attenuate(
            suffix=role, allowed_tools=allowed_tools, rw_paths=rw_paths if role == "subagent_worktree" else ())
        child_req = RunRequest(
            f"sub:{child_run_id}", f"{role}:{child_run_id}", prompt, child_grant,
            run_id=child_run_id, root_run_id=root_run_id, parent_run_id=parent_run_id,
            role=role, initial_taint=parent_taint, worktree_path=worktree_path)
        res = await self.run(child_req, cancel_event=cancel_event)
        return res, parent_taint.escalate(res.taint_level)

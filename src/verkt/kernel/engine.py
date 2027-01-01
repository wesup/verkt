"""4-Phase KernelEngine: INGRESS -> ADMIT -> STEP_LOOP -> SETTLE + Subagent Isolation."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import threading
import uuid
from typing import Any, Literal, cast

from verkt.domain import models as dm
from verkt.domain.security import ExecutionGrant
from verkt.kernel import dispatch as kd
from verkt.kernel.ports import KernelDeps, RunRequest, RunResult, TurnControl


def _id_str(s: str) -> str:
    return s


def _purpose_for_role(role: str) -> dm.LlmCallPurpose:
    return {"subagent_ro": dm.LlmCallPurpose.SUBAGENT_RO, "subagent_worktree": dm.LlmCallPurpose.SUBAGENT_WORKTREE}.get(
        role, dm.LlmCallPurpose.MAIN_LOOP)


class KernelEngine:
    """Deterministic 4-phase execution kernel with fencing leases, PEP, and stop-gate."""

    def __init__(
        self, deps: KernelDeps, *, lease_ttl_ms: int = 30_000,
        heartbeat_interval_sec: float = 10.0, max_stop_gate_retries: int = 2,
    ) -> None:
        dm.require_pos_int("lease_ttl_ms", lease_ttl_ms)
        dm.require_pos_finite_float("heartbeat_interval_sec", heartbeat_interval_sec)
        dm.require_nonneg_int("max_stop_gate_retries", max_stop_gate_retries)
        self._deps, self._lease_ttl_ms = deps, lease_ttl_ms
        self._heartbeat_interval_sec, self._max_stop_gate_retries = heartbeat_interval_sec, max_stop_gate_retries

    async def _heartbeat_loop(self, lane_key: str, run_id: str, token: str, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._heartbeat_interval_sec)
                return
            except TimeoutError:
                ok = await self._deps.leases.heartbeat(
                    lane_key, run_id, token, self._lease_ttl_ms, kd.now_ms(self._deps))
                if not ok:
                    return

    async def _fail(
        self, run_id: str, req: RunRequest, taint: dm.TaintLevel, steps: int,
        code: str, detail: str, final_output: str = "",
    ) -> RunResult:
        await self._deps.sessions.update_run(
            run_id, phase=dm.RunPhase.FAILED, taint_level=taint, step_count=steps,
            finished_at_ms=kd.now_ms(self._deps), error_code=code, error_detail=detail)
        return RunResult(run_id, req.session_id, dm.RunPhase.FAILED, final_output, taint, steps, code, detail)

    async def _cancel(self, st: kd.RunState) -> RunResult:
        await self._deps.sessions.update_run(
            st.run_id, phase=dm.RunPhase.CANCELLED, taint_level=st.taint,
            step_count=st.step_count, finished_at_ms=kd.now_ms(self._deps), error_code="CANCELLED")
        return RunResult(
            st.run_id, st.req.session_id, dm.RunPhase.CANCELLED, st.final_output, st.taint, st.step_count, "CANCELLED")

    async def _complete_model(
        self, st: kd.RunState, frozen_prefix: list[dict[str, Any]],
        tl_msgs: list[dict[str, Any]], tail_msgs: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], Any] | None:
        fn, params = self._deps.model.complete, inspect.signature(self._deps.model.complete).parameters
        kw: dict[str, Any] = {
            "frozen_prefix": frozen_prefix, "timeline": tl_msgs, "ephemeral_tail": tail_msgs,
            "tools": self._deps.context.tools, "purpose": st.purpose}
        if st.cancel_event is not None and "cancel_event" in params:
            kw["cancel_event"] = st.cancel_event
        if st.hooks is not None and st.hooks.on_delta is not None and "on_delta" in params:
            cb = st.hooks.on_delta
            async def _on_delta(chunk: str) -> None:
                await kd.emit_hook(cb, chunk)
            kw["on_delta"] = _on_delta
        if st.cancel_event is None:
            return await fn(**kw)
        if st.cancel_event.is_set():
            return None
        comp_t, wait_t = asyncio.create_task(fn(**kw)), asyncio.create_task(st.cancel_event.wait())
        try:
            done, _ = await asyncio.wait({comp_t, wait_t}, return_when=asyncio.FIRST_COMPLETED)
            return None if (wait_t in done and not comp_t.done()) else comp_t.result()
        finally:
            for t in (comp_t, wait_t):
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await t

    async def _maybe_compact(self, st: kd.RunState) -> None:
        comp = self._deps.context.check_compaction(st.timeline, st.epoch)
        if not comp.needed or comp.compacted_turns == st.timeline:
            return
        st.epoch = comp.next_epoch
        for ct in comp.compacted_turns:
            await kd.append_turn_msg(
                self._deps, st, ct, role=str(ct.get("role", "user")), taint=st.taint,
                tool_call_id=cast(str | None, ct.get("tool_call_id")),
                offload_artifact_id=cast(str | None, ct.get("offload_artifact_id")))
        st.timeline = list(comp.compacted_turns)

    async def _handle_tool_calls(self, st: kd.RunState, raw_tcs: list[Any]) -> tuple[tuple[str, ...], bool]:
        tool_names, all_ok = list[str](), True
        ro_buf: list[tuple[str, str, dict[str, Any], tuple[str, ...], str]] = []
        def _stopped() -> bool:
            return (st.cancel_event is not None and st.cancel_event.is_set()) or st.doom_hard_stopped
        async def _flush_ro() -> None:
            nonlocal all_ok
            if not ro_buf:
                return
            if len(ro_buf) >= 2:
                all_ok = (await kd.dispatch_ro_batch(self._deps, st, ro_buf)) and all_ok
            else:
                r0 = ro_buf[0]
                res = await kd.dispatch_tool_call(
                    self._deps, st, tc_id=r0[0], tool_name=r0[1], args_dict=r0[2], is_subcall=False)
                all_ok = all_ok and bool(res.get("ok"))
            ro_buf.clear()

        for idx, tc_raw in enumerate(raw_tcs):
            if _stopped():
                break
            tc = cast(dict[str, Any], tc_raw)
            tc_id, t_name = str(tc.get("id") or f"call_{st.step_count}_{idx}"), str(tc.get("name") or "")
            raw_args = tc.get("arguments", "{}")
            tool_names.append(t_name)
            try:
                args_dict = (
                    self._deps.tools.repair_args(raw_args if raw_args.strip() else "{}")
                    if isinstance(raw_args, str) else cast(dict[str, Any], raw_args)
                )
                if not isinstance(raw_args, (str, dict)):
                    raise dm.VerktError(f"Unsupported tool arguments type: {type(raw_args).__name__}")
            except dm.VerktError as exc:
                await _flush_ro()
                if _stopped():
                    break
                err_msg = {"role": "tool", "tool_call_id": tc_id, "content": f"[TOOL_ARGS_ERROR] {exc}"}
                await kd.append_turn_msg(self._deps, st, err_msg, role="tool", taint=st.taint, tool_call_id=tc_id)
                st.timeline.append(err_msg)
                all_ok = False
                continue
            if t_name in kd._PARALLEL_RO_TOOLS:  # pyright: ignore[reportPrivateUsage]
                try:
                    tier, tpaths = self._deps.tools.classify(t_name, args_dict, st.cwd)
                    acanon = kd.canon_json(args_dict)
                except (dm.VerktError, ValueError, TypeError):
                    tier, tpaths, acanon = None, (), ""
                if tier == dm.RiskTier.RO:
                    ro_buf.append((tc_id, t_name, args_dict, tpaths, acanon))
                    continue
            await _flush_ro()
            if _stopped():
                break
            res = await kd.dispatch_tool_call(
                self._deps, st, tc_id=tc_id, tool_name=t_name, args_dict=args_dict, is_subcall=False)
            all_ok = all_ok and bool(res.get("ok"))
        if ro_buf and not _stopped():
            await _flush_ro()
        return tuple(tool_names), all_ok

    async def _drain_steer(self, st: kd.RunState) -> int:
        san = self._deps.ingress_sanitizer or _id_str
        async def _app(m: dict[str, Any]) -> None:
            await kd.append_turn_msg(self._deps, st, m, role="steer", taint=st.taint)
        return await kd.drain_steer(st, sanitize_fn=san, append_turn_fn=_app)

    async def _step_and_settle(self, st: kd.RunState, cancel_event: asyncio.Event | None) -> RunResult:
        stop_gate_retries, force_stopped = 0, False
        while True:
            await self._deps.sessions.update_run(
                st.run_id, phase=dm.RunPhase.STEP_LOOP, taint_level=st.taint, step_count=st.step_count)
            while st.step_count < st.req.grant.max_steps:
                if cancel_event is not None and cancel_event.is_set():
                    return await self._cancel(st)
                await kd.emit_hook(st.hooks.on_step if st.hooks else None, st.step_count + 1, dm.RunPhase.STEP_LOOP)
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
                    usage=usage, now_ms=kd.now_ms(self._deps))
                st.budget, st.prev_prefix_hash = budget, cur_ph
                await kd.append_turn_msg(self._deps, st, assistant_msg, role="assistant", taint=st.taint)
                st.timeline.append(assistant_msg)

                raw_tcs = cast(list[Any], assistant_msg.get("tool_calls") or [])
                if not raw_tcs:
                    st.final_output, st.step_count = str(assistant_msg.get("content") or ""), st.step_count + 1
                    await self._deps.sessions.update_run(
                        st.run_id, phase=dm.RunPhase.STEP_LOOP, taint_level=st.taint, step_count=st.step_count)
                    break

                t_names, all_ok = await self._handle_tool_calls(st, raw_tcs)
                st.step_count += 1
                if cancel_event is not None and cancel_event.is_set():
                    return await self._cancel(st)
                if st.doom_hard_stopped:
                    return await self._fail(
                        st.run_id, st.req, st.taint, st.step_count,
                        "DOOM_LOOP_HARD_STOP", "Doom-loop hard-stop limit exceeded", st.final_output)
                if self._deps.step_policy is not None:
                    refund, force_stopped, warn = self._deps.step_policy.evaluate_step(
                        st.step_count, st.req.grant.max_steps, budget, t_names, all_ok)
                    if refund and st.step_count > 0:
                        st.step_count -= 1
                    if isinstance(warn, str) and warn.strip():
                        st.ephemeral_tail.append(warn)
                await self._deps.sessions.update_run(
                    st.run_id, phase=dm.RunPhase.STEP_LOOP, taint_level=st.taint, step_count=st.step_count)
                if budget.exhausted or force_stopped:
                    break

            await self._drain_steer(st)
            await self._deps.sessions.update_run(
                st.run_id, phase=dm.RunPhase.SETTLE, taint_level=st.taint, step_count=st.step_count)
            if self._deps.stop_gate is not None and st.req.worktree_path is not None:
                ok, violations = await asyncio.to_thread(
                    self._deps.stop_gate.verify_worktree, st.req.worktree_path, st.req.base_ref)
                if not ok:
                    b_ex = (st.budget is not None and st.budget.exhausted) or force_stopped
                    can_r = stop_gate_retries < self._max_stop_gate_retries and st.step_count < st.req.grant.max_steps
                    if not b_ex and can_r:
                        stop_gate_retries += 1
                        st.ephemeral_tail.append("[STOP_GATE_VIOLATIONS]\n" + "\n".join(violations))
                        continue
                    return await self._fail(st.run_id, st.req, st.taint, st.step_count,
                                            "STOP_GATE_REJECTED", "; ".join(violations), st.final_output)

            await self._deps.sessions.update_run(
                st.run_id, phase=dm.RunPhase.COMPLETED, taint_level=st.taint,
                step_count=st.step_count, finished_at_ms=kd.now_ms(self._deps))
            return RunResult(
                st.run_id, st.req.session_id, dm.RunPhase.COMPLETED, st.final_output, st.taint, st.step_count)

    async def run(
        self, req: RunRequest, *, cancel_event: asyncio.Event | None = None, control: TurnControl | None = None,
    ) -> RunResult:
        """Execute a single run through INGRESS -> ADMIT -> STEP_LOOP -> SETTLE."""
        if control is not None and control.cancel_event is not None:
            cancel_event = control.cancel_event
        run_id, root_run_id = req.run_id or str(uuid.uuid4()), req.root_run_id or (req.run_id or "")
        root_run_id = root_run_id or run_id
        if not isinstance(cast(object, req.prompt), str) or (not req.content_blocks and not req.prompt.strip()):
            return RunResult(run_id, req.session_id, dm.RunPhase.FAILED, "", req.initial_taint, 0,
                             "INVALID_PROMPT", "Prompt must be a non-empty string")
        san, ts, d = self._deps.ingress_sanitizer or _id_str, kd.now_ms(self._deps), self._deps
        epoch = await d.sessions.ensure_session(
            session_id=req.session_id, lane_key=req.lane_key, channel_id=req.channel_id,
            workspace_root=req.grant.workspace_root, model_profile=req.model_profile.value,
            prefix_hash=d.context.prefix_hash, now_ms=ts)
        await d.sessions.create_run(
            run_id=run_id, root_run_id=root_run_id, parent_run_id=req.parent_run_id, session_id=req.session_id,
            role=req.role, grant=req.grant, taint_level=req.initial_taint, worktree_path=req.worktree_path, now_ms=ts)
        await d.sessions.update_run(run_id, phase=dm.RunPhase.ADMIT, taint_level=req.initial_taint, step_count=0)
        if (rb := await d.sessions.get_run_budget(root_run_id)) is not None and rb.exhausted:
            return await self._fail(run_id, req, req.initial_taint, 0, "BUDGET_EXHAUSTED",
                                    f"Root run {root_run_id} budget is already exhausted")
        if req.grant.require_verified_sandbox:
            facts = await asyncio.to_thread(d.sandbox.probe)
            if not facts.satisfies_strict(allow_network=req.grant.allow_network):
                await kd.audit_event(d, "SANDBOX_FALLBACK_BLOCKED", {
                    "backend": facts.backend, "facts": json.loads(facts.to_json())},
                    run_id=run_id, session_id=req.session_id)
                return await self._fail(run_id, req, req.initial_taint, 0, "SANDBOX_UNAVAILABLE",
                                        f"Sandbox backend {facts.backend!r} failed strict probe")
        try:
            lease_token = await d.leases.acquire(req.lane_key, run_id, self._lease_ttl_ms, kd.now_ms(d))
        except dm.FencingError as exc:
            await kd.audit_event(self._deps, "FENCING_LEASE_REJECTED", {"lane_key": req.lane_key, "reason": str(exc)},
                                 run_id=run_id, session_id=req.session_id)
            return await self._fail(run_id, req, req.initial_taint, 0, "FENCING_LEASE_REJECTED", str(exc))

        hb_stop, thread_cancel = asyncio.Event(), (threading.Event() if cancel_event is not None else None)
        hb_task = asyncio.create_task(self._heartbeat_loop(req.lane_key, run_id, lease_token, hb_stop))
        bridge_task: asyncio.Task[None] | None = None
        if cancel_event is not None and thread_cancel is not None:
            async def _bridge(ev: asyncio.Event = cancel_event, tev: threading.Event = thread_cancel) -> None:
                await ev.wait()
                tev.set()
            if cancel_event.is_set():
                thread_cancel.set()
            else:
                bridge_task = asyncio.create_task(_bridge())
        st = kd.RunState(
            run_id=run_id, root_run_id=root_run_id, req=req, lease_token=lease_token, taint=req.initial_taint,
            cwd=(req.worktree_path or req.grant.workspace_root), purpose=(req.purpose or _purpose_for_role(req.role)),
            epoch=epoch, cancel_event=cancel_event, thread_cancel=thread_cancel,
            hooks=control.hooks if control is not None else None,
            steer_queue=control.steer_queue if control is not None else None)
        try:
            prior = await self._deps.sessions.load_turns(req.session_id, st.epoch)
            st.timeline = [
                {**cast(dict[str, Any], json.loads(str(r["content_json"]))),
                 **({"offload_artifact_id": str(r["offload_artifact_id"])} if r.get("offload_artifact_id") else {})}
                for r in prior]
            store_msg, wire_msg = kd.prepare_user_turn(req, san)
            await kd.append_turn_msg(self._deps, st, store_msg, role="user", taint=st.taint)
            st.timeline.append(wire_msg)
            return await self._step_and_settle(st, cancel_event)
        except asyncio.CancelledError:
            await self._deps.sessions.update_run(
                run_id, phase=dm.RunPhase.CANCELLED, taint_level=st.taint,
                step_count=st.step_count, finished_at_ms=kd.now_ms(self._deps), error_code="CANCELLED")
            raise
        except dm.FencingError as exc:
            await kd.audit_event(self._deps, "FENCING_LEASE_REJECTED", {"lane_key": req.lane_key, "reason": str(exc)},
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
        self, *, parent_run_id: str, root_run_id: str, parent_grant: ExecutionGrant, parent_taint: dm.TaintLevel,
        role: Literal["subagent_ro", "subagent_worktree"], prompt: str, allowed_tools: frozenset[str],
        rw_paths: tuple[str, ...] = (), worktree_path: str | None = None, cancel_event: asyncio.Event | None = None,
    ) -> tuple[RunResult, dm.TaintLevel]:
        """Run an isolated subagent with attenuated grant, shared root_run_id budget, and reverse taint escalation."""
        if role == "subagent_ro" and rw_paths:
            raise PermissionError("subagent_ro cannot be granted rw_paths")
        child_run_id = str(uuid.uuid4())
        rw = rw_paths if role == "subagent_worktree" else ()
        child_grant = parent_grant.attenuate(suffix=role, allowed_tools=allowed_tools, rw_paths=rw)
        child_req = RunRequest(
            f"sub:{child_run_id}", f"{role}:{child_run_id}", prompt, child_grant, run_id=child_run_id,
            root_run_id=root_run_id, parent_run_id=parent_run_id, role=role,
            initial_taint=parent_taint, worktree_path=worktree_path)
        res = await self.run(child_req, cancel_event=cancel_event)
        return res, parent_taint.escalate(res.taint_level)

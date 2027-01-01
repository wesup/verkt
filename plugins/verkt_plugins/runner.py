"""Standalone CLI runner wiring KernelEngine, OS sandbox, SQLite WAL, and Wave C plugins."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Collection, Sequence
from pathlib import Path
from typing import Any, cast

from verkt.aci.code_exec import CodeExecRunner
from verkt.aci.primitives import AciPrimitives, PluginInvoker
from verkt.aci.stop_gate import AstStopGate
from verkt.domain.models import (
    ContentBlock,
    LlmCallPurpose,
    PolicyDecision,
    RunPhase,
    ToolIntent,
    VerktError,
    require_pos_finite_float,
)
from verkt.domain.protocols import ModelBackend
from verkt.domain.security import norm_path
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import KernelDeps, RunRequest, TurnControl
from verkt.kernel.recovery import recover_all_orphaned_runs
from verkt.security.mandate import OwnerKeyStore
from verkt.security.pep import CorePolicyEnforcementPoint
from verkt.security.sanitizer import sanitize_untrusted_input
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import (
    SqliteArtifactStore,
    SqliteCostLedger,
    SqliteLaneLeaseStore,
    SqliteRunStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)
from verkt_plugins.backend_acp import VALID_EFFORTS, EffortLevel, validate_effort
from verkt_plugins.external_tools import ExternalToolSpec, compose_plugins
from verkt_plugins.fallback_cooldown import PurposeModelRouter, SqliteCircuitBreaker
from verkt_plugins.kv_economics import (
    IterationBudgetController,
    KvCachePolicy,
    ProviderPrefixGuard,
    summarize_timeout_recovery,
)
from verkt_plugins.lsp_diag import build_lsp_diag_plugin
from verkt_plugins.observability import JsonlSpanTracer
from verkt_plugins.repo_map import build_repo_map_plugin
from verkt_plugins.review_loop import execute_with_review, validate_max_review_rounds
from verkt_plugins.runner_adapters import VALID_BACKENDS as VALID_BACKENDS
from verkt_plugins.runner_adapters import BackendName as BackendName
from verkt_plugins.runner_adapters import (
    RunnerContextAdapter,
    RunnerToolAdapter,
    build_backend,
    build_grant,
    build_mandate_provider,
    build_plugin_stack,
    close_backend,
    effective_system_prompt,
    workspace_hash,
)
from verkt_plugins.sandbox_platforms import select_platform_sandbox
from verkt_plugins.scout_subagent import ScoutSubagentRunner
from verkt_plugins.workspace_lock import AsyncWorkspaceFlock, WorkspaceLockTimeoutError
from verkt_plugins.worktree_pool import EphemeralWorktreePool, WorktreeLease

# Legacy private re-exports for tests and sibling plugins
_RunnerToolAdapter = RunnerToolAdapter
_RunnerContextAdapter = RunnerContextAdapter
_workspace_hash = workspace_hash
_build_backend = build_backend
_build_mandate_provider = build_mandate_provider
_effective_system_prompt = effective_system_prompt
_close_backend = close_backend
_build_grant = build_grant


async def recover_timeout_summary(db: SqliteEngine, *, run_id: str, reason: str = "timeout") -> str:
    """Build deterministic 0-LLM recovery summary from SQLite turns for a timed-out/cancelled run."""
    sql = "SELECT role, content_json FROM turns WHERE run_id = ? ORDER BY seq ASC"
    rows = await db.run_read(lambda conn: [dict(r) for r in conn.execute(sql, (run_id,)).fetchall()])
    return summarize_timeout_recovery(rows, run_id=run_id, reason=reason)


def _fail_result(
    error_code: str, error_detail: str, *, final_text: str = "", total_tokens: int = 0, cost_usd: float = 0.0,
) -> dict[str, Any]:
    return {
        "status": RunPhase.FAILED.value, "final_text": final_text, "total_tokens": total_tokens,
        "cost_usd": cost_usd, "stop_gate_passed": False, "review_rounds": 0, "review_verdict": "SKIPPED",
        "review_findings": [], "error_code": error_code, "error_detail": error_detail,
    }


def _should_recover_summary(phase: RunPhase, error_code: str | None, error_detail: str | None, text: str) -> bool:
    if text.strip() or phase not in (RunPhase.CANCELLED, RunPhase.FAILED):
        return False
    code, detail = (error_code or "").upper(), (error_detail or "").lower()
    return code in ("CANCELLED", "TIMEOUT", "TIMEOUTERROR") or any(
        tok in detail for tok in ("timeout", "timed out", "timeouterror")
    )


async def run_agent_task(
    *,
    workspace: str | Path, prompt: str, state_dir: str | Path | None = None,
    backend: BackendName = "openai", model: str | None = None, cli_bin: str | None = None,
    effort: EffortLevel | None = None, acp_oauth_file: str | Path | None = None,
    model_backend: ModelBackend | None = None,
    reviewer_backend: BackendName | None = None, reviewer_model: str | None = None,
    reviewer_effort: EffortLevel | None = None, reviewer_model_backend: ModelBackend | None = None,
    fallback_backends: Sequence[tuple[str, ModelBackend]] = (),
    readonly: bool = False, stop_gate: bool | None = None, timeout_sec: float = 120.0,
    max_context_tokens: int = 128_000, allow_network: bool = False,
    enable_host_ops: bool = False, enable_win_ops: bool = False,
    host_deny_paths: Sequence[str] = (), protected_units: Sequence[str] = (),
    external_tools: Sequence[ExternalToolSpec] = (), external_tools_config: str | Path | None = None,
    allowed_external_tools: Collection[str] | None = None,
    mandate_approver: Callable[[ToolIntent, PolicyDecision], Awaitable[str | None]] | None = None,
    system_prompt: str | None = None, max_review_rounds: int = 0, use_worktree: bool = False,
    enable_scout: bool = False, enable_critic_probes: bool = False, cache_ttl_sec: float = 300.0,
    span_log: str | Path | None = None, cancel_event: asyncio.Event | None = None,
    control: TurnControl | None = None, content_blocks: Sequence[ContentBlock] = (),
    db: SqliteEngine | None = None, session_id: str | None = None, lane_key: str | None = None,
    enable_repo_map: bool = True, enable_lsp: bool = True,
    lock_workspace: bool = True, workspace_lock_timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Assemble full KernelEngine + OS sandbox + SQLite WAL + Wave C/E plugins and run a task."""
    require_pos_finite_float("timeout_sec", timeout_sec)
    require_pos_finite_float("cache_ttl_sec", cache_ttl_sec)
    require_pos_finite_float("workspace_lock_timeout_sec", workspace_lock_timeout_sec)
    validated_review_rounds = validate_max_review_rounds(max_review_rounds)
    if control is not None and not isinstance(cast(object, control), TurnControl):
        raise TypeError("control must be TurnControl or None")
    if isinstance(content_blocks, (str, bytes)):
        raise TypeError("content_blocks must be a sequence of ContentBlock")
    blocks_tuple = tuple(content_blocks)
    if any(not isinstance(cast(object, b), ContentBlock) for b in blocks_tuple):
        raise TypeError("content_blocks must contain only ContentBlock instances")
    effective_cancel = (
        control.cancel_event if (control is not None and control.cancel_event is not None) else cancel_event
    )
    if session_id is not None and (
        not isinstance(cast(object, session_id), str) or not session_id.strip() or "\x00" in session_id
    ):
        raise ValueError("session_id must be a non-empty string without NUL bytes")
    if lane_key is not None and (
        not isinstance(cast(object, lane_key), str) or not lane_key.strip() or "\x00" in lane_key
    ):
        raise ValueError("lane_key must be a non-empty string without NUL bytes")
    resolved_effort = validate_effort(
        effort if effort is not None else (os.environ.get("VERKT_EFFORT", "").strip() or "low"),
    )
    ws = norm_path(str(workspace))
    if not ws.is_dir():
        raise VerktError(f"Workspace directory does not exist: {ws}")
    st_dir = norm_path(str(state_dir)) if state_dir is not None else norm_path(str(Path.home() / ".local/state/verkt"))
    if st_dir.is_relative_to(ws):
        raise PermissionError(f"state_dir {st_dir} must NEVER reside inside workspace {ws}")
    st_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(st_dir, 0o700)

    owner_secret = OwnerKeyStore(st_dir / "owner.key", forbidden_workspace=ws).load_or_create()
    sandbox, _sandbox_info = select_platform_sandbox(require_verified=True)
    owns_backend = model_backend is None
    active_backend: ModelBackend = (
        _build_backend(
            backend, model=model, cli_bin=cli_bin, timeout_sec=timeout_sec,
            max_context_tokens=max_context_tokens, effort=resolved_effort, acp_oauth_file=acp_oauth_file,
        )
        if model_backend is None
        else model_backend
    )
    owns_reviewer = False
    active_reviewer_be: ModelBackend | None = reviewer_model_backend
    if active_reviewer_be is None and any(x is not None for x in (reviewer_backend, reviewer_model, reviewer_effort)):
        rev_effort = validate_effort(reviewer_effort if reviewer_effort is not None else resolved_effort)
        active_reviewer_be = _build_backend(
            reviewer_backend or backend, model=reviewer_model or model, cli_bin=cli_bin,
            timeout_sec=timeout_sec, max_context_tokens=max_context_tokens,
            effort=rev_effort, acp_oauth_file=acp_oauth_file,
        )
        owns_reviewer = True

    owns_db = db is None
    active_db: SqliteEngine | None = db
    wt_pool: EphemeralWorktreePool | None = None
    wt_lease: WorktreeLease | None = None
    ws_lock: AsyncWorkspaceFlock | None = None
    plugin_closers: list[Callable[[], Awaitable[None]]] = []
    tracer = JsonlSpanTracer(span_log) if span_log is not None else None
    try:
        effective_deny = (*host_deny_paths, str(st_dir))
        plugin_catalog, plugin_invoker, plugin_closers = build_plugin_stack(
            readonly=readonly, allow_network=allow_network, deny_paths=effective_deny,
            enable_host_ops=enable_host_ops, protected_units=protected_units,
            external_tools=external_tools, external_tools_config=external_tools_config,
            allowed_external_tools=allowed_external_tools, enable_win_ops=enable_win_ops,
        )

        mandate_provider = _build_mandate_provider(owner_secret, mandate_approver)

        if owns_db:
            active_db = SqliteEngine(st_dir / "verkt.db")
            await active_db.migrate()
        assert active_db is not None
        sessions = SqliteRunStore(active_db)
        leases = SqliteLaneLeaseStore(active_db)
        intents = SqliteToolIntentStore(active_db)
        if owns_db:
            await recover_all_orphaned_runs(sessions, intents, leases)

        run_id = str(uuid.uuid4())
        if lock_workspace and not use_worktree:
            ws_lock = AsyncWorkspaceFlock(
                ws, lock_dir=st_dir / "locks", run_id=run_id, timeout_sec=workspace_lock_timeout_sec,
            )
            try:
                await ws_lock.acquire()
            except WorkspaceLockTimeoutError as exc:
                return _fail_result("WORKSPACE_LOCKED", str(exc))
        active_ws = ws
        extra_ro: tuple[str, ...] = ()
        if use_worktree:
            wt_pool = EphemeralWorktreePool(st_dir)
            wt_lease = await wt_pool.create(ws, run_id)
            active_ws = wt_lease.wt_path
            extra_ro = wt_lease.extra_ro_paths

        use_stop_gate = (active_ws / ".git").exists() if stop_gate is None else stop_gate
        gate = AstStopGate() if use_stop_gate else None

        active_session_id = session_id.strip() if session_id is not None else f"cli-{run_id[:8]}"
        artifact_store = SqliteArtifactStore(active_db, st_dir / "blobs")
        if enable_repo_map or enable_lsp:
            to_compose: list[tuple[str, list[dict[str, Any]], PluginInvoker]] = []
            if plugin_catalog and plugin_invoker is not None:
                by_pid: dict[str, list[dict[str, Any]]] = {}
                for entry in plugin_catalog:
                    by_pid.setdefault(str(entry["plugin_id"]), []).append(entry)
                to_compose.extend((pid, entries, plugin_invoker) for pid, entries in by_pid.items())
            if enable_repo_map:
                rm_cat, rm_inv = build_repo_map_plugin(active_ws)
                to_compose.append(("repo", rm_cat, rm_inv))
            if enable_lsp:
                lsp_cat, lsp_inv = build_lsp_diag_plugin(
                    active_ws, artifact_store=artifact_store, session_id=active_session_id, run_id=run_id,
                )
                plugin_closers.append(lsp_inv.aclose)
                to_compose.append(("lsp", lsp_cat, lsp_inv))
            plugin_catalog, plugin_invoker = compose_plugins(to_compose)
        eff_prompt = _effective_system_prompt(system_prompt, plugin_catalog)

        async def _read_artifact(artifact_id: str, offset: int, limit: int) -> tuple[int, str]:
            res = await artifact_store.read_redacted(
                artifact_id, session_id=active_session_id, offset=offset, limit=limit,
            )
            if res is None:
                return 1, f"Artifact not found or forbidden: {artifact_id}"
            chunk, total = res
            text = sanitize_untrusted_input(chunk.decode("utf-8", errors="replace"))
            return 0, f"[artifact_id={artifact_id} offset={offset} total_bytes={total}]\n{text}"

        routed_model: ModelBackend = active_backend
        if fallback_backends or active_reviewer_be is not None:
            breaker = SqliteCircuitBreaker(active_db)
            primary_key = f"primary:{active_backend.capabilities().model_id}"
            main_chain: list[tuple[str, ModelBackend]] = [(primary_key, active_backend), *fallback_backends]
            routes: dict[LlmCallPurpose, Sequence[tuple[str, ModelBackend]]] = {
                LlmCallPurpose.MAIN_LOOP: main_chain,
            }
            if active_reviewer_be is not None:
                rev_key = f"reviewer:{active_reviewer_be.capabilities().model_id}"
                routes[LlmCallPurpose.SUBAGENT_RO] = [(rev_key, active_reviewer_be), *main_chain]
            routed_model = PurposeModelRouter(routes, default_chain=main_chain, breaker=breaker)

        scout_runner = ScoutSubagentRunner() if enable_scout else None
        primitives = AciPrimitives(
            sandbox, plugin_catalog=plugin_catalog, plugin_invoker=plugin_invoker, artifact_reader=_read_artifact,
        )
        tool_adapter = _RunnerToolAdapter(
            primitives, CodeExecRunner(sandbox), plugin_catalog=plugin_catalog,
            scout_runner=scout_runner, root_run_id=run_id,
        )
        context_adapter = _RunnerContextAdapter(
            artifact_store, max_context_tokens, system_prompt=eff_prompt,
            scout_runner=scout_runner, kv_policy=KvCachePolicy(cache_ttl_sec=cache_ttl_sec),
            prefix_guard=ProviderPrefixGuard(),
        )
        deps = KernelDeps(
            model=routed_model, pep=CorePolicyEnforcementPoint(owner_secret), sandbox=sandbox,
            leases=leases, intents=intents, ledger=SqliteCostLedger(active_db),
            audit=SqliteSecurityAuditStore(active_db), sessions=sessions, tools=tool_adapter,
            context=context_adapter, stop_gate=gate, ingress_sanitizer=sanitize_untrusted_input,
            mandate_provider=mandate_provider, workspace_hasher=_workspace_hash,
            step_policy=IterationBudgetController(),
        )
        engine = KernelEngine(deps)
        tool_adapter.bind_engine(engine)
        reviewer_engine = (
            KernelEngine(
                dataclasses.replace(deps, model=active_reviewer_be, step_policy=IterationBudgetController()),
            )
            if active_reviewer_be is not None
            else None
        )

        grant = _build_grant(
            run_id, active_ws, readonly=readonly, has_plugins=bool(plugin_catalog),
            enable_scout=enable_scout, extra_ro_paths=extra_ro,
            allow_network=allow_network, max_review_rounds=validated_review_rounds,
        )
        active_lane_key = lane_key.strip() if lane_key is not None else f"cli:{ws.resolve()}"
        req = RunRequest(
            session_id=active_session_id, lane_key=active_lane_key, prompt=prompt,
            grant=grant, run_id=run_id, worktree_path=str(active_ws) if gate is not None else None,
            content_blocks=blocks_tuple,
        )

        span_cm = (
            tracer.span("runner.task", attrs={"run_id": run_id, "backend": backend, "worktree": use_worktree})
            if tracer is not None
            else contextlib.nullcontext()
        )
        with span_cm:
            try:
                result, review_meta = await execute_with_review(
                    engine, req, ws=active_ws, sessions=sessions, max_review_rounds=validated_review_rounds,
                    readonly=readonly, cancel_event=effective_cancel, control=control,
                    reviewer_engine=reviewer_engine, enable_critic_probes=enable_critic_probes,
                    sandbox=sandbox, worktree_pool=wt_pool, worktree_lease=wt_lease,
                )
            except TimeoutError as exc:
                rec_text = await recover_timeout_summary(active_db, run_id=run_id, reason="timeout")
                budget = await sessions.get_run_budget(run_id)
                return _fail_result(
                    "TIMEOUT", str(exc) or "Task timed out", final_text=rec_text,
                    total_tokens=budget.tokens_spent if budget is not None else 0,
                    cost_usd=budget.usd_spent if budget is not None else 0.0,
                )

        final_text = result.final_output
        if _should_recover_summary(result.phase, result.error_code, result.error_detail, final_text):
            reason = "cancelled" if result.phase == RunPhase.CANCELLED else "timeout"
            final_text = await recover_timeout_summary(active_db, run_id=run_id, reason=reason)

        budget = await sessions.get_run_budget(run_id)
        return {
            "status": result.phase.value,
            "final_text": final_text,
            "total_tokens": budget.tokens_spent if budget is not None else 0,
            "cost_usd": budget.usd_spent if budget is not None else 0.0,
            "stop_gate_passed": (
                result.phase == RunPhase.COMPLETED and result.error_code != "STOP_GATE_REJECTED"
            ),
            "review_rounds": review_meta["review_rounds"],
            "review_verdict": review_meta["review_verdict"],
            "review_findings": review_meta["review_findings"],
            "error_code": result.error_code,
            "error_detail": result.error_detail,
        }
    finally:
        for close_cb in plugin_closers:
            with contextlib.suppress(Exception):
                await close_cb()
        if ws_lock is not None:
            with contextlib.suppress(Exception):
                ws_lock.release()
        if wt_pool is not None and wt_lease is not None:
            with contextlib.suppress(Exception):
                await wt_pool.cleanup(wt_lease)
        try:
            if owns_db and active_db is not None:
                await active_db.close()
        finally:
            try:
                if owns_reviewer and active_reviewer_be is not None:
                    await _close_backend(active_reviewer_be)
            finally:
                if owns_backend:
                    await _close_backend(active_backend)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="verkt-run", description="Run a Verkt coding agent task.")
    p.add_argument("--workspace", required=True, help="Target project workspace directory.")
    p.add_argument("--state-dir", default=None, help="State dir outside workspace (default ~/.local/state/verkt).")
    p.add_argument("--backend", default="openai", choices=tuple(sorted(VALID_BACKENDS)))
    p.add_argument("--model", default=None, help="Model ID override.")
    p.add_argument("--cli-bin", default=None, help="Explicit CLI/ACP executable path for cli-*/acp-agy backends.")
    p.add_argument("--effort", default=None, choices=tuple(sorted(VALID_EFFORTS)), help="Effort level for ACP backend.")
    p.add_argument("--acp-oauth-file", default=None, help="Optional OAuth token file for acp-agy.")
    p.add_argument("--reviewer-backend", default=None, choices=tuple(sorted(VALID_BACKENDS)), help="Reviewer backend.")
    p.add_argument("--reviewer-model", default=None, help="Reviewer B model ID override.")
    p.add_argument("--reviewer-effort", default=None, choices=tuple(sorted(VALID_EFFORTS)), help="Reviewer B effort.")
    p.add_argument("--readonly", action="store_true", help="Restrict workspace grant to read-only.")
    p.add_argument("--allow-network", action="store_true", help="Allow network access (default False).")
    p.add_argument("--enable-host-ops", action="store_true", help="Enable Sovereign Host Ops plugin (default False).")
    p.add_argument("--enable-win-ops", action="store_true", help="Enable Windows/WSL2 bridge plugin (default False).")
    p.add_argument("--external-tools-config", default=None, help="Optional SkillGuard-guarded external tools JSON.")
    p.add_argument("--stop-gate", action="store_true", default=None, help="Force AST stop-gate verification.")
    p.add_argument("--review", action="store_true", help="Enable adversarial RO review loop (default 2 rounds).")
    p.add_argument("--max-review-rounds", type=int, default=None, help="Max adversarial review rounds (0..5).")
    p.add_argument("--worktree", action="store_true", help="Isolate run in an ephemeral git worktree.")
    p.add_argument("--enable-scout", action="store_true", help="Enable spawn_subagent read-only scout tool.")
    p.add_argument("--critic-probes", action="store_true", help="Enable 3-phase RO critic probes in review loop.")
    p.add_argument("--cache-ttl-sec", type=float, default=300.0, help="Provider KV cache TTL in seconds.")
    p.add_argument("--span-log", default=None, help="Optional JSONL path for OTel-compatible span tracing.")
    p.add_argument("--timeout", type=float, default=120.0, help="Backend request timeout in seconds.")
    p.add_argument("prompt", help="Task prompt for the agent.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    review_rounds = args.max_review_rounds if args.max_review_rounds is not None else (2 if args.review else 0)
    try:
        out = asyncio.run(
            run_agent_task(
                workspace=args.workspace, prompt=args.prompt, state_dir=args.state_dir,
                backend=cast(BackendName, args.backend), model=args.model, cli_bin=args.cli_bin,
                effort=cast(EffortLevel | None, args.effort), acp_oauth_file=args.acp_oauth_file,
                reviewer_backend=cast(BackendName | None, args.reviewer_backend),
                reviewer_model=args.reviewer_model,
                reviewer_effort=cast(EffortLevel | None, args.reviewer_effort),
                readonly=bool(args.readonly), stop_gate=args.stop_gate, timeout_sec=float(args.timeout),
                allow_network=bool(args.allow_network), enable_host_ops=bool(args.enable_host_ops),
                enable_win_ops=bool(args.enable_win_ops), external_tools_config=args.external_tools_config,
                max_review_rounds=review_rounds, use_worktree=bool(args.worktree), enable_scout=bool(args.enable_scout),
                enable_critic_probes=bool(args.critic_probes), cache_ttl_sec=float(args.cache_ttl_sec),
                span_log=args.span_log,
            ),
        )
    except Exception as exc:
        err_payload = _fail_result(type(exc).__name__, str(exc))
        sys.stdout.write(json.dumps(err_payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0 if out.get("status") == RunPhase.COMPLETED.value else 1


if __name__ == "__main__":
    raise SystemExit(main())

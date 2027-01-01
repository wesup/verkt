"""Standalone CLI runner wiring KernelEngine, OS sandbox, SQLite WAL, and backends."""

from __future__ import annotations

import argparse
import asyncio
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
from verkt.sandbox.factory import select_sandbox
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
from verkt_plugins.external_tools import (
    ExternalToolSpec,
    build_external_tools_plugin,
    compose_plugins,
    load_external_tools_config,
)
from verkt_plugins.host_ops import build_host_ops_plugin
from verkt_plugins.review_loop import execute_with_review, validate_max_review_rounds
from verkt_plugins.runner_adapters import (
    VALID_BACKENDS as VALID_BACKENDS,
)
from verkt_plugins.runner_adapters import (
    BackendName as BackendName,
)
from verkt_plugins.runner_adapters import (
    RunnerContextAdapter,
    RunnerToolAdapter,
    build_backend,
    build_grant,
    build_mandate_provider,
    close_backend,
    effective_system_prompt,
    workspace_hash,
)

# Legacy private re-exports for tests and sibling plugins
_RunnerToolAdapter = RunnerToolAdapter
_RunnerContextAdapter = RunnerContextAdapter
_workspace_hash = workspace_hash
_build_backend = build_backend
_build_mandate_provider = build_mandate_provider
_effective_system_prompt = effective_system_prompt
_close_backend = close_backend
_build_grant = build_grant


async def run_agent_task(
    *,
    workspace: str | Path,
    prompt: str,
    state_dir: str | Path | None = None,
    backend: BackendName = "openai",
    model: str | None = None,
    cli_bin: str | None = None,
    effort: EffortLevel | None = None,
    acp_oauth_file: str | Path | None = None,
    model_backend: ModelBackend | None = None,
    readonly: bool = False,
    stop_gate: bool | None = None,
    timeout_sec: float = 120.0,
    max_context_tokens: int = 128_000,
    allow_network: bool = False,
    enable_host_ops: bool = False,
    host_deny_paths: Sequence[str] = (),
    protected_units: Sequence[str] = (),
    external_tools: Sequence[ExternalToolSpec] = (),
    external_tools_config: str | Path | None = None,
    allowed_external_tools: Collection[str] | None = None,
    mandate_approver: Callable[[ToolIntent, PolicyDecision], Awaitable[str | None]] | None = None,
    system_prompt: str | None = None,
    max_review_rounds: int = 0,
    cancel_event: asyncio.Event | None = None,
    control: TurnControl | None = None,
    content_blocks: Sequence[ContentBlock] = (),
    db: SqliteEngine | None = None,
    session_id: str | None = None,
    lane_key: str | None = None,
) -> dict[str, Any]:
    """Assemble full KernelEngine + OS sandbox + SQLite WAL and run a single task."""
    require_pos_finite_float("timeout_sec", timeout_sec)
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
    sandbox = select_sandbox(require_verified=True)
    owns_backend = model_backend is None
    active_backend: ModelBackend = (
        _build_backend(
            backend, model=model, cli_bin=cli_bin, timeout_sec=timeout_sec,
            max_context_tokens=max_context_tokens, effort=resolved_effort, acp_oauth_file=acp_oauth_file,
        )
        if model_backend is None
        else model_backend
    )
    owns_db = db is None
    active_db: SqliteEngine | None = db
    try:
        use_stop_gate = (ws / ".git").exists() if stop_gate is None else stop_gate
        gate = AstStopGate() if use_stop_gate else None

        plugin_catalog: list[dict[str, Any]] = []
        plugin_invoker: PluginInvoker | None = None
        effective_deny = (*host_deny_paths, str(st_dir))
        plugins_to_compose: list[tuple[str, list[dict[str, Any]], PluginInvoker]] = []
        if enable_host_ops:
            host_cat, host_inv = build_host_ops_plugin(
                readonly=readonly,
                allow_network=allow_network,
                deny_paths=effective_deny,
                protected_units=protected_units,
            )
            plugins_to_compose.append(("host", host_cat, host_inv))
        ext_specs = list(external_tools)
        if external_tools_config is not None:
            ext_specs.extend(load_external_tools_config(Path(external_tools_config), deny_paths=effective_deny))
        if ext_specs:
            ext_cat, ext_inv = build_external_tools_plugin(
                ext_specs,
                deny_paths=effective_deny,
                allowed_names=allowed_external_tools,
            )
            if ext_cat:
                plugins_to_compose.append(("ext", ext_cat, ext_inv))
        if plugins_to_compose:
            plugin_catalog, plugin_invoker = compose_plugins(plugins_to_compose)

        mandate_provider = _build_mandate_provider(owner_secret, mandate_approver)
        eff_prompt = _effective_system_prompt(system_prompt, plugin_catalog)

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
        active_session_id = session_id.strip() if session_id is not None else f"cli-{run_id[:8]}"
        artifact_store = SqliteArtifactStore(active_db, st_dir / "blobs")

        async def _read_artifact(artifact_id: str, offset: int, limit: int) -> tuple[int, str]:
            res = await artifact_store.read_redacted(
                artifact_id, session_id=active_session_id, offset=offset, limit=limit,
            )
            if res is None:
                return 1, f"Artifact not found or forbidden: {artifact_id}"
            chunk, total = res
            text = sanitize_untrusted_input(chunk.decode("utf-8", errors="replace"))
            return 0, f"[artifact_id={artifact_id} offset={offset} total_bytes={total}]\n{text}"

        primitives = AciPrimitives(
            sandbox, plugin_catalog=plugin_catalog, plugin_invoker=plugin_invoker, artifact_reader=_read_artifact,
        )
        deps = KernelDeps(
            model=active_backend,
            pep=CorePolicyEnforcementPoint(owner_secret),
            sandbox=sandbox,
            leases=leases,
            intents=intents,
            ledger=SqliteCostLedger(active_db),
            audit=SqliteSecurityAuditStore(active_db),
            sessions=sessions,
            tools=_RunnerToolAdapter(primitives, CodeExecRunner(sandbox), plugin_catalog=plugin_catalog),
            context=_RunnerContextAdapter(
                artifact_store,
                max_context_tokens,
                system_prompt=eff_prompt,
            ),
            stop_gate=gate,
            ingress_sanitizer=sanitize_untrusted_input,
            mandate_provider=mandate_provider,
            workspace_hasher=_workspace_hash,
        )
        grant = _build_grant(
            run_id,
            ws,
            readonly=readonly,
            has_plugins=bool(plugin_catalog),
            allow_network=allow_network,
            max_review_rounds=validated_review_rounds,
        )
        active_lane_key = lane_key.strip() if lane_key is not None else f"cli:{ws.resolve()}"
        req = RunRequest(
            session_id=active_session_id, lane_key=active_lane_key, prompt=prompt,
            grant=grant, run_id=run_id, worktree_path=str(ws) if gate is not None else None,
            content_blocks=blocks_tuple,
        )
        result, review_meta = await execute_with_review(
            KernelEngine(deps),
            req,
            ws=ws,
            sessions=sessions,
            max_review_rounds=validated_review_rounds,
            readonly=readonly,
            cancel_event=effective_cancel,
            control=control,
        )
        budget = await sessions.get_run_budget(run_id)
        return {
            "status": result.phase.value,
            "final_text": result.final_output,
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
        try:
            if owns_db and active_db is not None:
                await active_db.close()
        finally:
            if owns_backend:
                await _close_backend(active_backend)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="verkt-run", description="Run a Verkt coding agent task.")
    p.add_argument("--workspace", required=True, help="Target project workspace directory.")
    p.add_argument(
        "--state-dir", default=None, help="State dir outside workspace (default ~/.local/state/verkt).",
    )
    p.add_argument("--backend", default="openai", choices=tuple(sorted(VALID_BACKENDS)))
    p.add_argument("--model", default=None, help="Model ID override.")
    p.add_argument("--cli-bin", default=None, help="Explicit CLI/ACP executable path for cli-*/acp-agy backends.")
    p.add_argument(
        "--effort", default=None, choices=tuple(sorted(VALID_EFFORTS)),
        help="Effort level for ACP backend (default: VERKT_EFFORT or low).",
    )
    p.add_argument("--acp-oauth-file", default=None, help="Optional OAuth token file for acp-agy.")
    p.add_argument("--readonly", action="store_true", help="Restrict workspace grant to read-only.")
    p.add_argument("--allow-network", action="store_true", help="Allow network access (default False).")
    p.add_argument("--enable-host-ops", action="store_true", help="Enable Sovereign Host Ops plugin (default False).")
    p.add_argument("--external-tools-config", default=None, help="Optional SkillGuard-guarded external tools JSON.")
    p.add_argument("--stop-gate", action="store_true", default=None, help="Force AST stop-gate verification.")
    p.add_argument("--review", action="store_true", help="Enable adversarial RO review loop (default 2 rounds).")
    p.add_argument("--max-review-rounds", type=int, default=None, help="Max adversarial review rounds (0..5).")
    p.add_argument("--timeout", type=float, default=120.0, help="Backend request timeout in seconds.")
    p.add_argument("prompt", help="Task prompt for the agent.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    review_rounds = args.max_review_rounds if args.max_review_rounds is not None else (2 if args.review else 0)
    try:
        out = asyncio.run(
            run_agent_task(
                workspace=args.workspace,
                prompt=args.prompt,
                state_dir=args.state_dir,
                backend=cast(BackendName, args.backend),
                model=args.model,
                cli_bin=args.cli_bin,
                effort=cast(EffortLevel | None, args.effort),
                acp_oauth_file=args.acp_oauth_file,
                readonly=bool(args.readonly),
                stop_gate=args.stop_gate,
                timeout_sec=float(args.timeout),
                allow_network=bool(args.allow_network),
                enable_host_ops=bool(args.enable_host_ops),
                external_tools_config=args.external_tools_config,
                max_review_rounds=review_rounds,
            ),
        )
    except Exception as exc:
        err_payload: dict[str, Any] = {
            "status": "FAILED",
            "final_text": "",
            "total_tokens": 0,
            "cost_usd": 0.0,
            "stop_gate_passed": False,
            "review_rounds": 0,
            "review_verdict": "SKIPPED",
            "review_findings": [],
            "error_code": type(exc).__name__,
            "error_detail": str(exc),
        }
        sys.stdout.write(json.dumps(err_payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0 if out.get("status") == RunPhase.COMPLETED.value else 1


if __name__ == "__main__":
    raise SystemExit(main())

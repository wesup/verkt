"""Standalone CLI runner wiring KernelEngine, OS sandbox, SQLite WAL, and backends."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import sys
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Collection, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from verkt.aci.code_exec import CodeExecRunner
from verkt.aci.primitives import AciPrimitives, PluginInvoker
from verkt.aci.schemas import (
    ArtifactReadArgs,
    CallPluginToolArgs,
    CodeExecArgs,
    FileArgs,
    SearchArgs,
    ShellArgs,
    ToolSearchArgs,
    classify_tool_call,
    core_tool_schemas,
)
from verkt.aci.stop_gate import AstStopGate
from verkt.context.builder import ContextBuilder
from verkt.context.doom_loop import DoomLoopBreaker
from verkt.context.offload import OutputOffloader
from verkt.context.prefix import build_frozen_prefix
from verkt.domain.models import (
    CapabilityMatrix,
    PolicyDecision,
    RiskTier,
    RunPhase,
    ToolIntent,
    VerktError,
    require_pos_finite_float,
)
from verkt.domain.protocols import ModelBackend
from verkt.domain.security import ExecutionGrant, OwnerMandate, norm_path
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import (
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    KernelDeps,
    RunRequest,
    ToolExecOutcome,
)
from verkt.kernel.recovery import recover_all_orphaned_runs
from verkt.llm.providers import AnthropicBackend, OpenAICompatBackend
from verkt.llm.repair import repair_tool_args
from verkt.sandbox.factory import select_sandbox
from verkt.security.mandate import OwnerKeyStore
from verkt.security.pep import CorePolicyEnforcementPoint
from verkt.security.sanitizer import clean_cut_redact, sanitize_untrusted_input
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import (
    SqliteArtifactStore,
    SqliteCostLedger,
    SqliteLaneLeaseStore,
    SqliteRunStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)
from verkt_plugins.backend_acp import VALID_EFFORTS, AcpPersistentBackend, EffortLevel, validate_effort
from verkt_plugins.backend_cli import CliKind, CliSubscriptionBackend
from verkt_plugins.external_tools import (
    ExternalToolSpec,
    build_external_tools_plugin,
    compose_plugins,
    load_external_tools_config,
)
from verkt_plugins.host_ops import build_host_ops_plugin
from verkt_plugins.review_loop import execute_with_review, validate_max_review_rounds

VALID_BACKENDS: frozenset[str] = frozenset({
    "openai", "anthropic", "cli-gemini", "cli-claude", "cli-codex", "cli-custom", "acp-agy",
})
BackendName = Literal["openai", "anthropic", "cli-gemini", "cli-claude", "cli-codex", "cli-custom", "acp-agy"]
_ALLOWED_TOOLS: frozenset[str] = frozenset({"file", "shell", "search", "code_exec", "tool_search", "artifact_read"})
_DEFAULT_SYSTEM_PROMPT = (
    "You are Verkt, a sovereign coding and host operations agent. Reply in the user's language. "
    "Use minimal static ACI tools (file, shell, search, code_exec) to inspect or edit the workspace accurately, "
    "and use tool_search and call_plugin_tool when external or host plugins are available."
)


class _RunnerToolAdapter:
    """Wires AciPrimitives + CodeExecRunner to ToolExecutionPort without blocking event loop."""

    def __init__(
        self,
        primitives: AciPrimitives,
        code_exec: CodeExecRunner,
        *,
        plugin_catalog: Sequence[dict[str, Any]] = (),
    ) -> None:
        self._primitives = primitives
        self._code_exec = code_exec
        self._plugin_catalog = tuple(plugin_catalog)

    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(self, tool_name: str, args: dict[str, Any], workspace_root: str) -> tuple[RiskTier, tuple[str, ...]]:
        return classify_tool_call(tool_name, args, workspace_root, plugin_catalog=self._plugin_catalog)

    async def execute(
        self,
        intent: ToolIntent,
        args: dict[str, Any],
        *,
        grant: ExecutionGrant,
        cwd: str,
        dispatch_subcall: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecOutcome:
        if intent.tool_name == "file":
            res = await asyncio.to_thread(
                self._primitives.execute_file, FileArgs.model_validate(args), grant=grant, workspace_root=cwd,
            )
        elif intent.tool_name == "shell":
            res = await asyncio.to_thread(
                self._primitives.execute_shell,
                ShellArgs.model_validate(args),
                grant=grant,
                cwd=cwd,
                require_ro=(intent.risk_tier == RiskTier.RO),
                cancel_event=cancel_event,
            )
        elif intent.tool_name == "search":
            res = await asyncio.to_thread(
                self._primitives.execute_search,
                SearchArgs.model_validate(args),
                grant=grant,
                cwd=cwd,
                cancel_event=cancel_event,
            )
        elif intent.tool_name == "tool_search":
            res = await asyncio.to_thread(self._primitives.execute_tool_search, ToolSearchArgs.model_validate(args))
        elif intent.tool_name == "call_plugin_tool":
            res = await self._primitives.execute_call_plugin(CallPluginToolArgs.model_validate(args))
        elif intent.tool_name == "artifact_read":
            res = await self._primitives.execute_artifact_read(ArtifactReadArgs.model_validate(args))
        elif intent.tool_name == "code_exec":
            if dispatch_subcall is None:
                raise VerktError("dispatch_subcall is required for code_exec")
            parsed = CodeExecArgs.model_validate(args)
            res = await self._code_exec.run(
                code=parsed.code, parent_call_id=intent.tool_call_id,
                grant=grant, cwd=cwd, dispatch_subcall=dispatch_subcall, cancel_event=cancel_event,
            )
        else:
            raise ValueError(f"Unknown tool: {intent.tool_name!r}")
        return ToolExecOutcome(res.exit_code, res.output, res.output_taint, res.boundary_facts, res.duration_ms)


class _RunnerContextAdapter:
    """Wires FrozenPrefix + ContextBuilder + OutputOffloader + DoomLoopBreaker to ContextPort."""

    def __init__(
        self,
        artifact_store: SqliteArtifactStore,
        max_context_tokens: int = 128_000,
        *,
        system_prompt: str | None = None,
    ) -> None:
        self._tools = core_tool_schemas()
        instructions = (
            system_prompt.strip()
            if (isinstance(system_prompt, str) and system_prompt.strip())
            else _DEFAULT_SYSTEM_PROMPT
        )
        self._prefix = build_frozen_prefix(core_instructions=instructions, tools=self._tools)
        self._builder = ContextBuilder(max_context_tokens=max_context_tokens)
        self._offloader = OutputOffloader(artifact_store, redactor=clean_cut_redact)
        self._doom = DoomLoopBreaker(window_size=16, repeat_limit=3, readonly_repeat_limit=4)

    @property
    def prefix_hash(self) -> str:
        return self._prefix.prefix_hash

    @property
    def tools(self) -> Sequence[dict[str, Any]]:
        return self._tools

    def build_request(
        self, timeline: Sequence[dict[str, Any]], ephemeral_tail: Sequence[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        return self._builder.build_request(self._prefix, timeline, ephemeral_tail)

    def check_compaction(
        self, timeline: Sequence[dict[str, Any]], current_epoch: int,
    ) -> ContextCompactionOutcome:
        plan = self._builder.check_compaction(self._prefix, timeline, current_epoch)
        return ContextCompactionOutcome(plan.needed, plan.next_epoch, plan.compacted_turns, plan.estimated_tokens)

    async def offload(
        self, session_id: str, run_id: str | None, kind: str, raw_text: str, now_ms: int,
    ) -> ContextOffloadOutcome:
        res = await self._offloader.process(
            session_id=session_id, run_id=run_id, kind=kind, raw_text=raw_text, now_ms=now_ms,
        )
        return ContextOffloadOutcome(res.preview_text, res.artifact_id)

    def record_doom_loop(
        self, tool_name: str, args_canonical_json: str, workspace_state_hash: str, *, is_read_only: bool,
    ) -> ContextDoomOutcome:
        st = self._doom.record(tool_name, args_canonical_json, workspace_state_hash, is_read_only=is_read_only)
        return ContextDoomOutcome(st.tripped, st.reason, st.warning_message, st.hard_stop)


def _workspace_hash(cwd: str) -> str:
    root = Path(cwd)
    h = hashlib.sha256()
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in (".git", ".venv", "__pycache__"))
        for fname in sorted(filenames):
            fp = Path(dirpath) / fname
            try:
                st = fp.lstat()
            except OSError:
                continue
            rel = fp.relative_to(root).as_posix()
            h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode())
            count += 1
            if count >= 4096:
                return h.hexdigest()
    return h.hexdigest()


def _build_backend(
    backend: BackendName,
    *,
    model: str | None,
    cli_bin: str | None,
    timeout_sec: float,
    max_context_tokens: int,
    effort: EffortLevel = "low",
    acp_oauth_file: str | Path | None = None,
) -> ModelBackend:
    if not isinstance(cast(object, backend), str) or backend not in VALID_BACKENDS:
        raise VerktError(f"Unsupported backend: {backend!r}")
    if backend == "acp-agy":
        resolved_bin = (cli_bin or os.environ.get("VERKT_ACP_BIN", "")).strip()
        if not resolved_bin:
            raise VerktError("cli_bin or VERKT_ACP_BIN is required for backend 'acp-agy'")
        resolved_oauth: str | Path | None = acp_oauth_file
        if resolved_oauth is None:
            env_oauth = os.environ.get("VERKT_ACP_OAUTH_FILE", "").strip()
            resolved_oauth = env_oauth or None
        return AcpPersistentBackend(
            resolved_bin,
            model=model,
            effort=validate_effort(effort),
            oauth_token_file=resolved_oauth,
            timeout_sec=timeout_sec,
            max_context_tokens=max_context_tokens,
        )
    if backend.startswith("cli-"):
        kind = cast(CliKind, backend[4:])
        return CliSubscriptionBackend(
            kind, cli_bin=cli_bin, model_id=model, timeout_sec=timeout_sec, max_context_tokens=max_context_tokens,
        )
    if backend not in ("openai", "anthropic"):
        raise VerktError(f"Unsupported backend: {backend!r}")
    api_key = os.environ.get("VERKT_API_KEY", "").strip()
    if not api_key:
        raise VerktError(f"VERKT_API_KEY environment variable is required for backend {backend!r}")
    model_id = (model or os.environ.get("VERKT_MODEL", "")).strip()
    if backend == "openai":
        base_url = (os.environ.get("VERKT_BASE_URL") or "").strip() or "https://api.openai.com/v1"
        cap = CapabilityMatrix(
            provider_id="openai-compat", model_id=model_id or "gpt-4o-mini",
            max_context_tokens=max_context_tokens, supports_tools=True,
            supports_prompt_cache=True, supports_strict_json=True,
            input_usd_per_1m=0.5, cached_input_usd_per_1m=0.25, output_usd_per_1m=1.5,
        )
        return OpenAICompatBackend(base_url=base_url, api_key=api_key, capability=cap, timeout_sec=timeout_sec)
    if backend == "anthropic":
        base_url = (os.environ.get("VERKT_BASE_URL") or "").strip() or "https://api.anthropic.com"
        cap = CapabilityMatrix(
            provider_id="anthropic", model_id=model_id or "claude-sonnet-4-20250514",
            max_context_tokens=max_context_tokens, supports_tools=True,
            supports_prompt_cache=True, supports_strict_json=True,
            input_usd_per_1m=3.0, cached_input_usd_per_1m=0.3, output_usd_per_1m=15.0,
        )
        return AnthropicBackend(base_url=base_url, api_key=api_key, capability=cap, timeout_sec=timeout_sec)
    raise VerktError(f"Unsupported backend: {backend!r}")


def _build_mandate_provider(
    owner_secret: bytes,
    mandate_approver: Callable[[ToolIntent, PolicyDecision], Awaitable[str | None]] | None,
) -> Callable[[ToolIntent, PolicyDecision], Awaitable[OwnerMandate | None]] | None:
    if mandate_approver is None:
        return None

    async def _sign_mandate(intent: ToolIntent, decision: PolicyDecision) -> OwnerMandate | None:
        issued_by = await mandate_approver(intent, decision)
        if not isinstance(issued_by, str) or not issued_by.strip():
            return None
        return OwnerMandate.sign(
            owner_secret,
            run_id=intent.run_id,
            action_hash=intent.action_hash,
            nonce=uuid.uuid4().hex,
            issued_by=issued_by.strip(),
            expires_at_ms=int(time.time() * 1000) + 60_000,
        )

    return _sign_mandate


def _effective_system_prompt(
    system_prompt: str | None,
    plugin_catalog: Sequence[dict[str, Any]],
) -> str | None:
    if system_prompt is not None or not plugin_catalog:
        return system_prompt
    parts = [_DEFAULT_SYSTEM_PROMPT]
    host_names = [str(e["tool_name"]) for e in plugin_catalog if e.get("plugin_id") == "host" and e.get("tool_name")]
    if host_names:
        parts.append(
            f"Host plugin 'host' is enabled via call_plugin_tool(plugin_id='host', tool_name=..., args=...): "
            f"{', '.join(host_names)}. Use host.* tools (not sandboxed shell) for host OS diagnostics, "
            "systemd units, files outside workspace, web fetch, or owner-approved host ops "
            "(call tool_search(query='host') for exact arg schemas)."
        )
    ext_names = [str(e["tool_name"]) for e in plugin_catalog if e.get("plugin_id") == "ext" and e.get("tool_name")]
    if ext_names:
        parts.append(
            f"External plugin 'ext' (Tier-3, requires OwnerMandate) is enabled via call_plugin_tool("
            f"plugin_id='ext', tool_name=..., args=...): {', '.join(ext_names)} "
            "(call tool_search(query='ext') for exact arg schemas)."
        )
    return " ".join(parts)


async def _close_backend(backend: object) -> None:
    close_fn = getattr(backend, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


def _build_grant(
    run_id: str,
    ws: Path,
    *,
    readonly: bool,
    enable_host_ops: bool = False,
    has_plugins: bool = False,
    allow_network: bool,
    max_review_rounds: int = 0,
) -> ExecutionGrant:
    allowed = _ALLOWED_TOOLS | frozenset({"call_plugin_tool"}) if (enable_host_ops or has_plugins) else _ALLOWED_TOOLS
    budget_multiplier = 1 + max(0, max_review_rounds)
    return ExecutionGrant(
        grant_id=f"run-{run_id[:8]}", workspace_root=str(ws),
        ro_paths=(str(ws),), rw_paths=() if readonly else (str(ws),),
        allowed_tools=allowed, allow_network=allow_network, require_verified_sandbox=True,
        budget_tokens_limit=250_000 * budget_multiplier,
        budget_usd_limit=1.00 * budget_multiplier,
    )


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
    db: SqliteEngine | None = None,
    session_id: str | None = None,
    lane_key: str | None = None,
) -> dict[str, Any]:
    """Assemble full KernelEngine + OS sandbox + SQLite WAL and run a single task."""
    require_pos_finite_float("timeout_sec", timeout_sec)
    validated_review_rounds = validate_max_review_rounds(max_review_rounds)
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
        )
        result, review_meta = await execute_with_review(
            KernelEngine(deps),
            req,
            ws=ws,
            sessions=sessions,
            max_review_rounds=validated_review_rounds,
            readonly=readonly,
            cancel_event=cancel_event,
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

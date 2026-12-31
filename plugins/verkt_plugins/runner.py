"""Standalone CLI runner wiring KernelEngine, OS sandbox, SQLite WAL, and backends."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from verkt.aci.code_exec import CodeExecRunner
from verkt.aci.primitives import AciPrimitives
from verkt.aci.schemas import (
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
    RiskTier,
    RunPhase,
    ToolIntent,
    VerktError,
    require_pos_finite_float,
)
from verkt.domain.protocols import ModelBackend
from verkt.domain.security import ExecutionGrant, norm_path
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import (
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    KernelDeps,
    RunRequest,
    ToolExecOutcome,
)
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
from verkt_plugins.backend_cli import CliKind, CliSubscriptionBackend

BackendName = Literal["openai", "anthropic", "cli-gemini", "cli-claude", "cli-codex", "cli-custom"]
_ALLOWED_TOOLS: frozenset[str] = frozenset({"file", "shell", "search", "code_exec", "tool_search"})
_DEFAULT_SYSTEM_PROMPT = (
    "You are Verkt coding agent. Use minimal static ACI tools to inspect or edit the workspace accurately."
)


class _RunnerToolAdapter:
    """Wires AciPrimitives + CodeExecRunner to ToolExecutionPort without blocking event loop."""

    def __init__(self, primitives: AciPrimitives, code_exec: CodeExecRunner) -> None:
        self._primitives = primitives
        self._code_exec = code_exec

    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(self, tool_name: str, args: dict[str, Any], workspace_root: str) -> tuple[RiskTier, tuple[str, ...]]:
        return classify_tool_call(tool_name, args, workspace_root)

    async def execute(
        self,
        intent: ToolIntent,
        args: dict[str, Any],
        *,
        grant: ExecutionGrant,
        cwd: str,
        dispatch_subcall: Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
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
            )
        elif intent.tool_name == "search":
            res = await asyncio.to_thread(
                self._primitives.execute_search, SearchArgs.model_validate(args), grant=grant, cwd=cwd,
            )
        elif intent.tool_name == "tool_search":
            res = await asyncio.to_thread(self._primitives.execute_tool_search, ToolSearchArgs.model_validate(args))
        elif intent.tool_name == "call_plugin_tool":
            res = await self._primitives.execute_call_plugin(CallPluginToolArgs.model_validate(args))
        elif intent.tool_name == "code_exec":
            if dispatch_subcall is None:
                raise VerktError("dispatch_subcall is required for code_exec")
            parsed = CodeExecArgs.model_validate(args)
            res = await self._code_exec.run(
                code=parsed.code, parent_call_id=intent.tool_call_id,
                grant=grant, cwd=cwd, dispatch_subcall=dispatch_subcall,
            )
        else:
            raise ValueError(f"Unknown tool: {intent.tool_name!r}")
        return ToolExecOutcome(res.exit_code, res.output, res.output_taint, res.boundary_facts, res.duration_ms)


class _RunnerContextAdapter:
    """Wires FrozenPrefix + ContextBuilder + OutputOffloader + DoomLoopBreaker to ContextPort."""

    def __init__(self, artifact_store: SqliteArtifactStore, max_context_tokens: int = 128_000) -> None:
        self._tools = core_tool_schemas()
        self._prefix = build_frozen_prefix(core_instructions=_DEFAULT_SYSTEM_PROMPT, tools=self._tools)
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
        return ContextDoomOutcome(st.tripped, st.reason, st.warning_message)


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
) -> ModelBackend:
    if not isinstance(cast(object, backend), str):
        raise VerktError(f"Unsupported backend: {backend!r}")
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


async def run_agent_task(
    *,
    workspace: str | Path,
    prompt: str,
    state_dir: str | Path | None = None,
    backend: BackendName = "openai",
    model: str | None = None,
    cli_bin: str | None = None,
    readonly: bool = False,
    stop_gate: bool | None = None,
    timeout_sec: float = 120.0,
    max_context_tokens: int = 128_000,
) -> dict[str, Any]:
    """Assemble full KernelEngine + OS sandbox + SQLite WAL and run a single task."""
    require_pos_finite_float("timeout_sec", timeout_sec)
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
    model_backend = _build_backend(
        backend, model=model, cli_bin=cli_bin, timeout_sec=timeout_sec, max_context_tokens=max_context_tokens,
    )
    use_stop_gate = (ws / ".git").exists() if stop_gate is None else stop_gate
    gate = AstStopGate() if use_stop_gate else None

    db = SqliteEngine(st_dir / "verkt.db")
    try:
        await db.migrate()
        sessions = SqliteRunStore(db)
        deps = KernelDeps(
            model=model_backend,
            pep=CorePolicyEnforcementPoint(owner_secret),
            sandbox=sandbox,
            leases=SqliteLaneLeaseStore(db),
            intents=SqliteToolIntentStore(db),
            ledger=SqliteCostLedger(db),
            audit=SqliteSecurityAuditStore(db),
            sessions=sessions,
            tools=_RunnerToolAdapter(AciPrimitives(sandbox), CodeExecRunner(sandbox)),
            context=_RunnerContextAdapter(SqliteArtifactStore(db, st_dir / "blobs"), max_context_tokens),
            stop_gate=gate,
            ingress_sanitizer=sanitize_untrusted_input,
            workspace_hasher=_workspace_hash,
        )
        run_id = str(uuid.uuid4())
        grant = ExecutionGrant(
            grant_id=f"run-{run_id[:8]}",
            workspace_root=str(ws),
            ro_paths=(str(ws),),
            rw_paths=() if readonly else (str(ws),),
            allowed_tools=_ALLOWED_TOOLS,
            require_verified_sandbox=True,
        )
        req = RunRequest(
            session_id=f"cli-{run_id[:8]}",
            lane_key=f"cli:{ws}",
            prompt=prompt,
            grant=grant,
            run_id=run_id,
            worktree_path=str(ws) if gate is not None else None,
        )
        result = await KernelEngine(deps).run(req)
        budget = await sessions.get_run_budget(result.run_id)
        return {
            "status": result.phase.value,
            "final_text": result.final_output,
            "total_tokens": budget.tokens_spent if budget is not None else 0,
            "cost_usd": budget.usd_spent if budget is not None else 0.0,
            "stop_gate_passed": (
                result.phase == RunPhase.COMPLETED and result.error_code != "STOP_GATE_REJECTED"
            ),
            "error_code": result.error_code,
            "error_detail": result.error_detail,
        }
    finally:
        await db.close()


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="verkt-run", description="Run a Verkt coding agent task.")
    p.add_argument("--workspace", required=True, help="Target project workspace directory.")
    p.add_argument(
        "--state-dir", default=None, help="State dir outside workspace (default ~/.local/state/verkt).",
    )
    p.add_argument(
        "--backend", default="openai",
        choices=("openai", "anthropic", "cli-gemini", "cli-claude", "cli-codex", "cli-custom"),
    )
    p.add_argument("--model", default=None, help="Model ID override.")
    p.add_argument("--cli-bin", default=None, help="Explicit CLI executable path for cli-* backends.")
    p.add_argument("--readonly", action="store_true", help="Restrict workspace grant to read-only.")
    p.add_argument("--stop-gate", action="store_true", default=None, help="Force AST stop-gate verification.")
    p.add_argument("--timeout", type=float, default=120.0, help="Backend request timeout in seconds.")
    p.add_argument("prompt", help="Task prompt for the agent.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        out = asyncio.run(
            run_agent_task(
                workspace=args.workspace,
                prompt=args.prompt,
                state_dir=args.state_dir,
                backend=cast(BackendName, args.backend),
                model=args.model,
                cli_bin=args.cli_bin,
                readonly=bool(args.readonly),
                stop_gate=args.stop_gate,
                timeout_sec=float(args.timeout),
            ),
        )
    except Exception as exc:
        err_payload = {
            "status": "FAILED",
            "final_text": "",
            "total_tokens": 0,
            "cost_usd": 0.0,
            "stop_gate_passed": False,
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

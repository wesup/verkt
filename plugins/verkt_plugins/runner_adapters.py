"""Adapter classes, backend factory, grant builder, and prompt helpers for Verkt runner."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from verkt.aci.code_exec import CodeExecRunner
from verkt.aci.primitives import AciPrimitives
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
from verkt.context.builder import ContextBuilder
from verkt.context.doom_loop import DoomLoopBreaker
from verkt.context.offload import OutputOffloader
from verkt.context.prefix import build_frozen_prefix
from verkt.domain.models import (
    CapabilityMatrix,
    PolicyDecision,
    RiskTier,
    ToolIntent,
    VerktError,
)
from verkt.domain.protocols import ModelBackend
from verkt.domain.security import ExecutionGrant, OwnerMandate
from verkt.kernel.ports import (
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    ToolExecOutcome,
)
from verkt.llm.providers import AnthropicBackend, OpenAICompatBackend
from verkt.llm.repair import repair_tool_args
from verkt.security.sanitizer import clean_cut_redact
from verkt.storage.stores import SqliteArtifactStore
from verkt_plugins.backend_acp import AcpPersistentBackend, EffortLevel, validate_effort
from verkt_plugins.backend_cli import CliKind, CliSubscriptionBackend

VALID_BACKENDS: frozenset[str] = frozenset({
    "openai", "anthropic", "cli-gemini", "cli-claude", "cli-codex", "cli-custom", "acp-agy",
})
BackendName = Literal["openai", "anthropic", "cli-gemini", "cli-claude", "cli-codex", "cli-custom", "acp-agy"]
ALLOWED_TOOLS: frozenset[str] = frozenset({"file", "shell", "search", "code_exec", "tool_search", "artifact_read"})
DEFAULT_SYSTEM_PROMPT = (
    "You are Verkt, a sovereign coding and host operations agent. Reply in the user's language. "
    "Use minimal static ACI tools (file, shell, search, code_exec) to inspect or edit the workspace accurately, "
    "and use tool_search and call_plugin_tool when external or host plugins are available."
)


class RunnerToolAdapter:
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


class RunnerContextAdapter:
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
            else DEFAULT_SYSTEM_PROMPT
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


def workspace_hash(cwd: str) -> str:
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


def build_backend(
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


def build_mandate_provider(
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


def effective_system_prompt(
    system_prompt: str | None,
    plugin_catalog: Sequence[dict[str, Any]],
) -> str | None:
    if system_prompt is not None or not plugin_catalog:
        return system_prompt
    parts = [DEFAULT_SYSTEM_PROMPT]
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


async def close_backend(backend: object) -> None:
    close_fn = getattr(backend, "close", None)
    if callable(close_fn):
        res = close_fn()
        if inspect.isawaitable(res):
            await res


def build_grant(
    run_id: str,
    ws: Path,
    *,
    readonly: bool,
    enable_host_ops: bool = False,
    has_plugins: bool = False,
    allow_network: bool,
    max_review_rounds: int = 0,
) -> ExecutionGrant:
    allowed = ALLOWED_TOOLS | frozenset({"call_plugin_tool"}) if (enable_host_ops or has_plugins) else ALLOWED_TOOLS
    budget_multiplier = 1 + max(0, max_review_rounds)
    return ExecutionGrant(
        grant_id=f"run-{run_id[:8]}", workspace_root=str(ws),
        ro_paths=(str(ws),), rw_paths=() if readonly else (str(ws),),
        allowed_tools=allowed, allow_network=allow_network, require_verified_sandbox=True,
        budget_tokens_limit=250_000 * budget_multiplier,
        budget_usd_limit=1.00 * budget_multiplier,
    )

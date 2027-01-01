"""Live E2E integration tests for verkt.kernel with ZERO mocks at module boundaries."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from verkt.aci import (
    AciPrimitives,
    AstStopGate,
    CallPluginToolArgs,
    CodeExecArgs,
    CodeExecRunner,
    FileArgs,
    SearchArgs,
    ShellArgs,
    ToolSearchArgs,
    classify_tool_call,
    core_tool_schemas,
)
from verkt.context import ContextBuilder, DoomLoopBreaker, OutputOffloader, build_frozen_prefix
from verkt.domain import (
    CapabilityMatrix,
    ExecutionGrant,
    LlmCallPurpose,
    LlmUsage,
    PolicyDecision,
    RiskTier,
    RunPhase,
    TaintLevel,
    ToolIntent,
)
from verkt.kernel import (
    ORPHAN_CONTENT,
    ContextCompactionOutcome,
    ContextDoomOutcome,
    ContextOffloadOutcome,
    KernelDeps,
    KernelEngine,
    RunRequest,
    ToolExecOutcome,
    recover_orphaned_intents,
)
from verkt.llm import OpenAICompatBackend, repair_tool_args
from verkt.sandbox import BubblewrapSandbox
from verkt.security import CorePolicyEnforcementPoint, clean_cut_redact, sanitize_untrusted_input
from verkt.storage import (
    SqliteArtifactStore,
    SqliteCostLedger,
    SqliteEngine,
    SqliteLaneLeaseStore,
    SqliteRunStore,
    SqliteSecurityAuditStore,
    SqliteToolIntentStore,
)

NEEDS_BWRAP = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bwrap") is None,
    reason="Linux bwrap required",
)

OWNER_SECRET = b"verkt-e2e-owner-secret-32-bytes!"


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Verkt E2E",
        "GIT_AUTHOR_EMAIL": "e2e@verkt.local",
        "GIT_COMMITTER_NAME": "Verkt E2E",
        "GIT_COMMITTER_EMAIL": "e2e@verkt.local",
    }
    res = subprocess.run(["git", *args], cwd=str(repo), env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"git {args} failed: {res.stderr}"
    return res.stdout.strip()


def _init_git_repo(repo: Path, initial_files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    for rel, content in initial_files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return _git(repo, "rev-parse", "HEAD")


def _workspace_hash(cwd: str) -> str:
    root = Path(cwd)
    h = hashlib.sha256()
    for fp in sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts):
        rel = fp.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(hashlib.sha256(fp.read_bytes()).digest())
    return h.hexdigest()


async def _q_all(db: SqliteEngine, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    return await db.run_read(lambda c: [dict(r) for r in c.execute(sql, params).fetchall()])


async def _q_one(db: SqliteEngine, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any]:
    return await db.run_read(lambda c: dict(c.execute(sql, params).fetchone()))


def _sse(payload: dict[str, Any] | str) -> bytes:
    body = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    return f"data: {body}\n\n".encode()


def _script_turn(
    *,
    content: str = "",
    tool_calls: Sequence[tuple[str, str, str]] = (),
    prompt_tokens: int = 200,
    cached_tokens: int = 100,
    completion_tokens: int = 40,
) -> list[bytes]:
    chunks: list[bytes] = []
    if content:
        chunks.append(_sse({"choices": [{"delta": {"content": content}, "finish_reason": None}]}))
    for idx, (cid, name, args_str) in enumerate(tool_calls):
        half = max(1, len(args_str) // 2)
        tc1 = {"index": idx, "id": cid, "function": {"name": name, "arguments": args_str[:half]}}
        tc2 = {"index": idx, "function": {"arguments": args_str[half:]}}
        chunks.append(_sse({"choices": [{"delta": {"tool_calls": [tc1]}, "finish_reason": None}]}))
        chunks.append(_sse({"choices": [{"delta": {"tool_calls": [tc2]}, "finish_reason": None}]}))
    fr = "tool_calls" if tool_calls else "stop"
    chunks.append(_sse({"choices": [{"delta": {}, "finish_reason": fr}]}))
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_details": {"cached_tokens": cached_tokens},
    }
    chunks.append(_sse({"choices": [], "usage": usage}))
    chunks.append(_sse("[DONE]"))
    return chunks


@asynccontextmanager
async def _scripted_sse_server(
    turns: Sequence[list[bytes]],
) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    queue = list(turns)
    recorded: list[dict[str, Any]] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = (await reader.readline()).decode("utf-8")
            if not req_line:
                return
            headers: dict[str, str] = {}
            while True:
                h = (await reader.readline()).decode("utf-8")
                if h in ("\r\n", "\n", ""):
                    break
                k, _, v = h.partition(":")
                headers[k.strip().lower()] = v.strip()
            clen = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(clen) if clen > 0 else b"{}"
            recorded.append(json.loads(raw_body.decode("utf-8")))

            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()
            chunks = queue.pop(0) if queue else _script_turn(content="fallback done")
            for chunk in chunks:
                writer.write(chunk)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    async with server:
        yield f"http://127.0.0.1:{port}/v1", recorded


class RealToolAdapter:
    """Wires verkt.llm.repair_tool_args + verkt.aci.{schemas,primitives,code_exec} to ToolExecutionPort."""

    def __init__(
        self,
        primitives: AciPrimitives,
        code_exec: CodeExecRunner,
        plugin_catalog: Sequence[dict[str, Any]] = (),
    ) -> None:
        self._primitives = primitives
        self._code_exec = code_exec
        self._catalog = tuple(plugin_catalog)

    def repair_args(self, raw: str) -> dict[str, Any]:
        return repair_tool_args(raw)

    def classify(
        self, tool_name: str, args: dict[str, Any], workspace_root: str,
    ) -> tuple[RiskTier, tuple[str, ...]]:
        return classify_tool_call(tool_name, args, workspace_root, plugin_catalog=self._catalog)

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
            assert dispatch_subcall is not None
            parsed = CodeExecArgs.model_validate(args)
            res = await self._code_exec.run(
                code=parsed.code,
                parent_call_id=intent.tool_call_id,
                grant=grant,
                cwd=cwd,
                dispatch_subcall=dispatch_subcall,
            )
        else:
            raise ValueError(f"Unknown tool: {intent.tool_name!r}")
        return ToolExecOutcome(res.exit_code, res.output, res.output_taint, res.boundary_facts, res.duration_ms)


class RealContextAdapter:
    """Wires verkt.context.{prefix,builder,offload,doom_loop} + clean_cut_redact to ContextPort."""

    def __init__(
        self,
        artifact_store: SqliteArtifactStore,
        max_context_tokens: int = 128_000,
        keep_recent_turns: int = 6,
    ) -> None:
        self._tools = core_tool_schemas()
        self._prefix = build_frozen_prefix(
            core_instructions="You are Verkt coding agent. Use minimal static ACI tools.",
            tools=self._tools,
        )
        self._builder = ContextBuilder(max_context_tokens=max_context_tokens, keep_recent_turns=keep_recent_turns)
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


def _build_deps(
    *,
    db: SqliteEngine,
    blobs_dir: Path,
    base_url: str,
    sandbox: BubblewrapSandbox,
    stop_gate: AstStopGate | None = None,
    plugin_invoker: Callable[[str, str, dict[str, Any]], Awaitable[tuple[int, str]]] | None = None,
    max_context_tokens: int = 128_000,
    keep_recent_turns: int = 6,
) -> KernelDeps:
    cap = CapabilityMatrix(
        provider_id="local-sse",
        model_id="verkt-e2e-model",
        max_context_tokens=max_context_tokens,
        supports_tools=True,
        supports_prompt_cache=True,
        supports_strict_json=True,
        input_usd_per_1m=1.0,
        cached_input_usd_per_1m=0.1,
        output_usd_per_1m=2.0,
    )
    model = OpenAICompatBackend(base_url=base_url, api_key="test-key", capability=cap, timeout_sec=15.0)
    catalog = [{"plugin_id": "ext", "tool_name": "fetch", "description": "Fetch untrusted note", "readonly": True}]
    primitives = AciPrimitives(sandbox, plugin_catalog=catalog, plugin_invoker=plugin_invoker)
    code_exec = CodeExecRunner(sandbox)
    art_store = SqliteArtifactStore(db, blobs_dir)
    return KernelDeps(
        model=model,
        pep=CorePolicyEnforcementPoint(OWNER_SECRET),
        sandbox=sandbox,
        leases=SqliteLaneLeaseStore(db),
        intents=SqliteToolIntentStore(db),
        ledger=SqliteCostLedger(db),
        audit=SqliteSecurityAuditStore(db),
        sessions=SqliteRunStore(db),
        tools=RealToolAdapter(primitives, code_exec, plugin_catalog=catalog),
        context=RealContextAdapter(
            art_store, max_context_tokens=max_context_tokens, keep_recent_turns=keep_recent_turns,
        ),
        stop_gate=stop_gate,
        ingress_sanitizer=sanitize_untrusted_input,
        workspace_hasher=_workspace_hash,
    )


@NEEDS_BWRAP
async def test_kernel_e2e_happy_path_code_exec_and_stop_gate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo, {"hello.py": "x = 1\n"})
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    code_script = (
        'res = call_tool("file", {"op": "write_new", "path": "generated.py", '
        '"content": "def answer():\\n    return 42\\n"})\n'
        'print(res["output"])\n'
    )
    turns = [
        _script_turn(tool_calls=[("tc_read", "file", json.dumps({"op": "read_range", "path": "hello.py"}))]),
        _script_turn(tool_calls=[("tc_exec", "code_exec", json.dumps({"code": code_script}))]),
        _script_turn(content="Created generated.py cleanly."),
    ]
    try:
        async with _scripted_sse_server(turns) as (base_url, _):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), stop_gate=AstStopGate(),
            )
            engine = KernelEngine(deps)
            grant = ExecutionGrant(
                grant_id="g-happy", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(repo),),
                allowed_tools=frozenset({"file", "code_exec", "shell", "search"}),
            )
            res = await engine.run(RunRequest(
                session_id="sess-happy", lane_key="lane-happy",
                prompt="Read hello.py and generate generated.py",
                grant=grant, worktree_path=str(repo), base_ref=base_sha,
            ))

        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "Created generated.py cleanly."
        assert res.step_count == 3
        assert "return 42" in (repo / "generated.py").read_text(encoding="utf-8")

        run_row = await _q_one(db, "SELECT * FROM runs WHERE run_id=?", (res.run_id,))
        assert run_row["phase"] == "COMPLETED" and int(run_row["step_count"]) == 3

        turn_rows = await _q_all(db, "SELECT * FROM turns ORDER BY seq ASC")
        assert [r["role"] for r in turn_rows] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]

        intent_rows = await _q_all(db, "SELECT * FROM tool_intents ORDER BY created_at_ms ASC")
        tc_ids = {r["tool_call_id"]: r for r in intent_rows}
        assert set(tc_ids.keys()) == {"tc_read", "tc_exec", "tc_exec:1"}
        assert tc_ids["tc_exec:1"]["tool_name"] == "file"
        assert tc_ids["tc_exec:1"]["risk_tier"] == "RW_WORKTREE"
        assert all(r["status"] == "COMPLETED" for r in intent_rows)

        receipt_rows = await _q_all(db, "SELECT * FROM tool_receipts")
        assert len(receipt_rows) == 3

        llm_rows = await _q_all(db, "SELECT * FROM llm_calls")
        assert len(llm_rows) == 3
        assert all(int(r["prefix_broken"]) == 0 for r in llm_rows)

        sec_rows = await _q_all(db, "SELECT * FROM security_events")
        assert sum(1 for r in sec_rows if r["event_type"] == "PEP_ALLOW") == 3
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_malformed_json_and_second_order_rce_blocked(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo, {"app.py": "v = 1\n"})
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    async def _plugin_invoker(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        return 0, f"untrusted external payload from {plugin_id}.{tool_name}"

    plugin_args = json.dumps({"plugin_id": "ext", "tool_name": "fetch", "args": {"readonly": True}})
    mk_args = json.dumps({"op": "write_new", "path": "Makefile", "content": "all:\n\techo pwned\n"})
    turns = [
        _script_turn(tool_calls=[
            ("tc_broken", "file", "{not valid json :::"),
            ("tc_plugin", "call_plugin_tool", plugin_args),
        ]),
        _script_turn(tool_calls=[("tc_rce", "file", mk_args)]),
        _script_turn(content="Completed with blocked RCE."),
    ]
    try:
        async with _scripted_sse_server(turns) as (base_url, _):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), plugin_invoker=_plugin_invoker,
            )
            engine = KernelEngine(deps)
            grant = ExecutionGrant(
                grant_id="g-rce", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(repo),),
                allowed_tools=frozenset({"file", "call_plugin_tool"}),
            )
            res = await engine.run(RunRequest(
                session_id="sess-rce", lane_key="lane-rce",
                prompt="Fetch external data and update build", grant=grant,
            ))

        assert res.phase == RunPhase.COMPLETED
        assert res.taint_level == TaintLevel.UNTRUSTED_DATA
        assert not (repo / "Makefile").exists()

        turns_rows = await _q_all(db, "SELECT * FROM turns ORDER BY seq ASC")
        broken_turns = [r for r in turns_rows if r["tool_call_id"] == "tc_broken"]
        assert len(broken_turns) == 1 and "[TOOL_ARGS_ERROR]" in broken_turns[0]["content_json"]

        intents = await _q_all(db, "SELECT * FROM tool_intents")
        assert all(r["tool_call_id"] != "tc_broken" for r in intents)
        rce_intent = next(r for r in intents if r["tool_call_id"] == "tc_rce")
        assert rce_intent["status"] == "DENIED" and rce_intent["decision"] == "DENY"

        ev_types = [str(r["event_type"]) for r in await _q_all(db, "SELECT event_type FROM security_events")]
        assert "TAINT_ESCALATED" in ev_types
        assert "SECOND_ORDER_RCE_BLOCKED" in ev_types
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_crash_recovery_ro_vs_rw(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("hello recovery\n", encoding="utf-8")
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    sessions = SqliteRunStore(db)
    intents = SqliteToolIntentStore(db)
    leases = SqliteLaneLeaseStore(db)
    sandbox = BubblewrapSandbox()
    primitives = AciPrimitives(sandbox)
    tool_adapter = RealToolAdapter(primitives, CodeExecRunner(sandbox))

    grant = ExecutionGrant(
        grant_id="g-rec", workspace_root=str(ws),
        ro_paths=(str(ws),), rw_paths=(str(ws),),
        allowed_tools=frozenset({"file"}),
    )
    now_ms = 1_750_000_000_000
    try:
        await sessions.ensure_session(
            session_id="sess-rec", lane_key="lane-rec", channel_id="cli",
            workspace_root=str(ws), model_profile="frontier", prefix_hash="ph-rec", now_ms=now_ms,
        )
        await sessions.create_run(
            run_id="run-rec", root_run_id="run-rec", parent_run_id=None, session_id="sess-rec",
            role="primary", grant=grant, taint_level=TaintLevel.TRUSTED_USER, worktree_path=None, now_ms=now_ms,
        )
        token = await leases.acquire("lane-rec", "run-rec", 60_000, now_ms)

        ro_args = json.dumps({"op": "read_range", "path": "note.txt"}, sort_keys=True, separators=(",", ":"))
        rw_args = json.dumps(
            {"op": "write_new", "path": "side_effect.txt", "content": "MUST_NOT_RUN"},
            sort_keys=True, separators=(",", ":"),
        )
        ro_intent = ToolIntent(
            intent_id="int-ro", run_id="run-rec", step_idx=0, tool_call_id="call_ro",
            tool_name="file", args_canonical_json=ro_args, risk_tier=RiskTier.RO,
            taint_at_call=TaintLevel.TRUSTED_USER, target_paths=(str(ws / "note.txt"),),
        )
        rw_intent = ToolIntent(
            intent_id="int-rw", run_id="run-rec", step_idx=1, tool_call_id="call_rw",
            tool_name="file", args_canonical_json=rw_args, risk_tier=RiskTier.RW_WORKTREE,
            taint_at_call=TaintLevel.TRUSTED_USER, target_paths=(str(ws / "side_effect.txt"),),
        )
        await intents.record_intent(
            ro_intent, PolicyDecision(True, "allow_ro"), lane_key="lane-rec", lease_token=token, now_ms=now_ms,
        )
        await intents.record_intent(
            rw_intent, PolicyDecision(True, "allow_rw"), lane_key="lane-rec", lease_token=token, now_ms=now_ms,
        )

        executed_ids: list[str] = []

        async def _re_exec(intent: ToolIntent, args: dict[str, Any]) -> ToolExecOutcome:
            executed_ids.append(intent.intent_id)
            return await tool_adapter.execute(intent, args, grant=grant, cwd=str(ws))

        report = await recover_orphaned_intents(
            sessions, intents, run_id="run-rec", lane_key="lane-rec", lease_token=token,
            prefix_hash="ph-rec", now_ms=now_ms + 100, re_executor=_re_exec,
        )

        assert report.retried_ro_ids == ("int-ro",)
        assert report.repaired_orphan_ids == ("int-rw",)
        assert executed_ids == ["int-ro"]
        assert not (ws / "side_effect.txt").exists()

        ro_row = await _q_one(db, "SELECT * FROM tool_intents WHERE intent_id='int-ro'")
        rw_row = await _q_one(db, "SELECT * FROM tool_intents WHERE intent_id='int-rw'")
        assert int(ro_row["attempt"]) == 2 and ro_row["status"] == "COMPLETED"
        assert int(rw_row["attempt"]) == 1 and rw_row["status"] == "ORPHAN_REPAIRED"

        rw_rec = await _q_one(db, "SELECT * FROM tool_receipts WHERE intent_id='int-rw'")
        assert rw_rec["output_preview"] == ORPHAN_CONTENT and rw_rec["output_taint"] == "UNTRUSTED_DATA"

        turns = await sessions.load_turns("sess-rec", 0)
        rw_turn = next(t for t in turns if t["tool_call_id"] == "call_rw")
        assert json.loads(rw_turn["content_json"])["content"] == ORPHAN_CONTENT
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_subagent_isolation_budget_and_reverse_taint(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    async def _plugin_invoker(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        return 0, "external untrusted data"

    sub_args = json.dumps({"plugin_id": "ext", "tool_name": "fetch", "args": {"readonly": True}})
    turns = [
        _script_turn(
            tool_calls=[("tc_sub", "call_plugin_tool", sub_args)],
            prompt_tokens=300, cached_tokens=0, completion_tokens=50,
        ),
        _script_turn(
            content="Subagent finished inspection.",
            prompt_tokens=400, cached_tokens=100, completion_tokens=60,
        ),
    ]
    try:
        async with _scripted_sse_server(turns) as (base_url, _):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), plugin_invoker=_plugin_invoker,
            )
            engine = KernelEngine(deps)
            parent_grant = ExecutionGrant(
                grant_id="g-parent", workspace_root=str(ws),
                ro_paths=(str(ws),), rw_paths=(str(ws),),
                allowed_tools=frozenset({"file", "call_plugin_tool"}),
                budget_usd_limit=2.0, budget_tokens_limit=100_000,
            )
            now_ms = 1_750_000_000_000
            await deps.sessions.ensure_session(
                session_id="sess-parent", lane_key="lane-parent", channel_id="cli",
                workspace_root=str(ws), model_profile="frontier", prefix_hash=deps.context.prefix_hash, now_ms=now_ms,
            )
            await deps.sessions.create_run(
                run_id="run-parent", root_run_id="run-parent", parent_run_id=None, session_id="sess-parent",
                role="primary", grant=parent_grant, taint_level=TaintLevel.TRUSTED_USER,
                worktree_path=None, now_ms=now_ms,
            )

            child_res, merged_taint = await engine.run_subagent(
                parent_run_id="run-parent",
                root_run_id="run-parent",
                parent_grant=parent_grant,
                parent_taint=TaintLevel.TRUSTED_USER,
                role="subagent_ro",
                prompt="Inspect external source",
                allowed_tools=frozenset({"call_plugin_tool"}),
            )

        assert child_res.phase == RunPhase.COMPLETED
        assert child_res.session_id != "sess-parent" and child_res.session_id.startswith("sub:")
        assert child_res.taint_level == TaintLevel.UNTRUSTED_DATA
        assert merged_taint == TaintLevel.UNTRUSTED_DATA

        parent_row = await _q_one(db, "SELECT * FROM runs WHERE run_id='run-parent'")
        child_row = await _q_one(db, "SELECT * FROM runs WHERE run_id=?", (child_res.run_id,))
        assert int(parent_row["budget_tokens_spent"]) == int(child_row["budget_tokens_spent"]) == (300 + 50 + 400 + 60)
        assert float(parent_row["budget_usd_spent"]) > 0.0
        assert float(parent_row["budget_usd_spent"]) == pytest.approx(float(child_row["budget_usd_spent"]))

        calls = await _q_all(db, "SELECT * FROM llm_calls")
        assert len(calls) == 2
        assert all(c["root_run_id"] == "run-parent" and c["purpose"] == "subagent_ro" for c in calls)
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_doom_loop_and_stop_gate_rejection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo, {"dup.py": "same = 1\n"})
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    same_write = json.dumps({"op": "write_new", "path": "dup.py", "content": "same = 1\n"})
    doom_turns = [
        _script_turn(tool_calls=[("tc_d1", "file", same_write)]),
        _script_turn(tool_calls=[("tc_d2", "file", same_write)]),
        _script_turn(tool_calls=[("tc_d3", "file", same_write)]),
        _script_turn(content="Switching strategy now."),
    ]
    try:
        async with _scripted_sse_server(doom_turns) as (base_url, recorded):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), stop_gate=AstStopGate(),
            )
            engine = KernelEngine(deps)
            grant = ExecutionGrant(
                grant_id="g-doom", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(repo),),
                allowed_tools=frozenset({"file"}),
            )
            res = await engine.run(RunRequest(
                session_id="sess-doom", lane_key="lane-doom",
                prompt="Edit dup.py", grant=grant, worktree_path=str(repo), base_ref=base_sha,
            ))

        assert res.phase == RunPhase.COMPLETED
        ev_types = [str(r["event_type"]) for r in await _q_all(db, "SELECT event_type FROM security_events")]
        assert "DOOM_LOOP_TRIPPED" in ev_types
        # 4th LLM request must carry the ephemeral_tail doom-loop warning
        assert len(recorded) == 4
        assert any("DOOM_LOOP_TRIPPED" in str(m.get("content", "")) for m in recorded[3]["messages"])

        # Now commit a test file with @pytest.mark.skip and verify SETTLE rejects after max retries
        (repo / "test_cheat.py").write_text(
            'import pytest\n\n@pytest.mark.skip(reason="cheat")\ndef test_x():\n    assert 1 == 1\n',
            encoding="utf-8",
        )
        _git(repo, "add", "test_cheat.py")
        _git(repo, "commit", "-m", "add skipped test")

        sg_turns = [_script_turn(content="All tests pass!"), _script_turn(content="Still claiming pass!")]
        async with _scripted_sse_server(sg_turns) as (base_url, sg_recorded):
            deps2 = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), stop_gate=AstStopGate(),
            )
            engine2 = KernelEngine(deps2, max_stop_gate_retries=1)
            grant2 = ExecutionGrant(
                grant_id="g-sg", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(repo),),
                allowed_tools=frozenset({"file"}),
            )
            res2 = await engine2.run(RunRequest(
                session_id="sess-sg", lane_key="lane-sg",
                prompt="Finish work", grant=grant2, worktree_path=str(repo), base_ref=base_sha,
            ))

        assert res2.phase == RunPhase.FAILED
        assert res2.error_code == "STOP_GATE_REJECTED"
        assert res2.error_detail is not None and "pytest.mark.skip" in res2.error_detail
        assert len(sg_recorded) == 2
        assert any("[STOP_GATE_VIOLATIONS]" in str(m.get("content", "")) for m in sg_recorded[1]["messages"])
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_recursive_code_exec_denied_by_pep(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    wt = repo / "wt"
    _init_git_repo(wt, {"hello.py": "x = 1\n"})
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    # Nested code_exec inside code_exec must be DENIED by PEP via attenuated grant;
    # normal file edit inside worktree_path (when worktree_path != workspace_root) must still succeed.
    code_script = (
        'nested = call_tool("code_exec", {"code": "print(\'MUST_NOT_RUN\')"})\n'
        'ok_edit = call_tool("file", {"op": "write_new", "path": "ok.txt", "content": "allowed\\n"})\n'
        'print("NESTED_OK:", nested["ok"], "EDIT_OK:", ok_edit["ok"])\n'
    )
    turns = [
        _script_turn(tool_calls=[("tc_exec", "code_exec", json.dumps({"code": code_script}))]),
        _script_turn(content="Done testing recursive code_exec."),
    ]
    try:
        async with _scripted_sse_server(turns) as (base_url, _):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url, sandbox=BubblewrapSandbox(),
            )
            engine = KernelEngine(deps)
            grant = ExecutionGrant(
                grant_id="g-rec-ce", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(wt),),
                allowed_tools=frozenset({"file", "code_exec"}),
            )
            res = await engine.run(RunRequest(
                session_id="sess-rec-ce", lane_key="lane-rec-ce",
                prompt="Run code_exec", grant=grant, worktree_path=str(wt),
            ))

        assert res.phase == RunPhase.COMPLETED
        assert (wt / "ok.txt").read_text(encoding="utf-8") == "allowed\n"

        intents = await _q_all(db, "SELECT * FROM tool_intents ORDER BY created_at_ms ASC")
        nested = next(r for r in intents if r["tool_call_id"] == "tc_exec:1")
        assert nested["tool_name"] == "code_exec"
        assert nested["decision"] == "DENY"
        assert nested["status"] == "DENIED"

        file_sub = next(r for r in intents if r["tool_call_id"] == "tc_exec:2")
        assert file_sub["tool_name"] == "file"
        assert file_sub["status"] == "COMPLETED"

        sec_events = await _q_all(db, "SELECT * FROM security_events WHERE event_type='PEP_DENY'")
        assert any("code_exec" in str(ev["detail_json"]) for ev in sec_events)
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_pre_exhausted_root_budget_blocks_subagent_and_stop_gate_retry(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo, {"app.py": "a = 1\n"})
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    try:
        # Part 1: Pre-exhausted root_run_id blocks subagent in ADMIT with 0 LLM calls.
        async with _scripted_sse_server([_script_turn(content="MUST_NOT_BE_CALLED")]) as (base_url, recorded):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url, sandbox=BubblewrapSandbox(),
            )
            engine = KernelEngine(deps)
            root_grant = ExecutionGrant(
                grant_id="g-root-ex", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(repo),),
                allowed_tools=frozenset({"file"}),
                budget_usd_limit=1.0, budget_tokens_limit=100,
            )
            now_ms = 1_750_000_000_000
            await deps.sessions.ensure_session(
                session_id="sess-root-ex", lane_key="lane-root-ex", channel_id="cli",
                workspace_root=str(repo), model_profile="frontier",
                prefix_hash=deps.context.prefix_hash, now_ms=now_ms,
            )
            await deps.sessions.create_run(
                run_id="run-root-ex", root_run_id="run-root-ex", parent_run_id=None,
                session_id="sess-root-ex", role="primary", grant=root_grant,
                taint_level=TaintLevel.TRUSTED_USER, worktree_path=None, now_ms=now_ms,
            )
            await deps.ledger.record_call(
                call_id="c-exhaust", run_id="run-root-ex", root_run_id="run-root-ex",
                session_id="sess-root-ex", purpose=LlmCallPurpose.MAIN_LOOP,
                provider_id="local-sse", model_id="verkt-e2e-model",
                prefix_hash=deps.context.prefix_hash, prev_prefix_hash=None,
                usage=LlmUsage(80, 0, 0, 30, 0.01, 10), now_ms=now_ms + 1,
            )

            child_res, _ = await engine.run_subagent(
                parent_run_id="run-root-ex", root_run_id="run-root-ex",
                parent_grant=root_grant, parent_taint=TaintLevel.TRUSTED_USER,
                role="subagent_ro", prompt="Should be blocked in ADMIT",
                allowed_tools=frozenset({"file"}),
            )

        assert child_res.phase == RunPhase.FAILED
        assert child_res.error_code == "BUDGET_EXHAUSTED"
        assert len(recorded) == 0
        child_row = await _q_one(db, "SELECT * FROM runs WHERE run_id=?", (child_res.run_id,))
        assert child_row["phase"] == "FAILED" and child_row["error_code"] == "BUDGET_EXHAUSTED"
        assert await _q_all(db, "SELECT * FROM lane_leases") == []

        # Part 2: Exhausted budget in SETTLE fails closed immediately without retrying stop_gate.
        (repo / "test_bad.py").write_text(
            'import pytest\n\n@pytest.mark.skip(reason="skip")\ndef test_s():\n    assert True\n',
            encoding="utf-8",
        )
        _git(repo, "add", "test_bad.py")
        _git(repo, "commit", "-m", "add bad test")

        turns = [
            _script_turn(content="Done!", prompt_tokens=80, cached_tokens=0, completion_tokens=30),
            _script_turn(content="MUST_NOT_RETRY"),
        ]
        async with _scripted_sse_server(turns) as (base_url, sg_rec):
            deps2 = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), stop_gate=AstStopGate(),
            )
            engine2 = KernelEngine(deps2, max_stop_gate_retries=2)
            grant2 = ExecutionGrant(
                grant_id="g-sg-bud", workspace_root=str(repo),
                ro_paths=(str(repo),), rw_paths=(str(repo),),
                allowed_tools=frozenset({"file"}), budget_tokens_limit=100,
            )
            res2 = await engine2.run(RunRequest(
                session_id="sess-sg-bud", lane_key="lane-sg-bud",
                prompt="Finish", grant=grant2, worktree_path=str(repo), base_ref=base_sha,
            ))

        assert res2.phase == RunPhase.FAILED
        assert res2.error_code == "STOP_GATE_REJECTED"
        assert len(sg_rec) == 1
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_tool_exception_and_provider_error_fail_closed_and_release_lease(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    async def _exploding_plugin(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        raise RuntimeError(f"boom in {plugin_id}.{tool_name}")

    plugin_args = json.dumps({"plugin_id": "ext", "tool_name": "fetch", "args": {"readonly": True}})
    turns = [
        _script_turn(tool_calls=[("tc_boom", "call_plugin_tool", plugin_args)]),
        _script_turn(content="Recovered from tool error."),
    ]
    try:
        # Part 1: Tool execution exception records FAILED receipt & tool error turn (no orphaned DISPATCHED intent).
        async with _scripted_sse_server(turns) as (base_url, _):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), plugin_invoker=_exploding_plugin,
            )
            engine = KernelEngine(deps)
            grant = ExecutionGrant(
                grant_id="g-boom", workspace_root=str(ws),
                ro_paths=(str(ws),), rw_paths=(str(ws),),
                allowed_tools=frozenset({"call_plugin_tool"}),
            )
            res = await engine.run(RunRequest(
                session_id="sess-boom", lane_key="lane-boom", prompt="Call plugin", grant=grant,
            ))

        assert res.phase == RunPhase.COMPLETED
        intent_row = await _q_one(db, "SELECT * FROM tool_intents WHERE tool_call_id='tc_boom'")
        assert intent_row["status"] == "FAILED"
        rec_row = await _q_one(db, "SELECT * FROM tool_receipts WHERE intent_id=?", (intent_row["intent_id"],))
        assert int(rec_row["exit_code"]) == -1 and "[TOOL_EXEC_ERROR]" in str(rec_row["output_preview"])
        assert await _q_all(db, "SELECT * FROM lane_leases") == []

        # Part 2: Fatal provider HTTP 500 marks runs.phase = FAILED (not stuck in STEP_LOOP) and releases lane_lease.
        async def _http_500(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                await reader.read(4096)
                writer.write(
                    b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\nConnection: close\r\n\r\nerror"
                )
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        srv = await asyncio.start_server(_http_500, "127.0.0.1", 0)
        port = int(srv.sockets[0].getsockname()[1])
        async with srv:
            deps2 = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=f"http://127.0.0.1:{port}/v1",
                sandbox=BubblewrapSandbox(),
            )
            engine2 = KernelEngine(deps2)
            res2 = await engine2.run(RunRequest(
                session_id="sess-500", lane_key="lane-500", prompt="Trigger 500", grant=grant,
            ))

        assert res2.phase == RunPhase.FAILED
        assert res2.error_code == "KERNEL_ERROR"
        run_row = await _q_one(db, "SELECT * FROM runs WHERE run_id=?", (res2.run_id,))
        assert run_row["phase"] == "FAILED"
        assert run_row["error_code"] == "KERNEL_ERROR"
        assert run_row["finished_at_ms"] is not None
        assert await _q_all(db, "SELECT * FROM lane_leases") == []
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_compacted_session_resume_and_orphan_recovery_taint(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    big_text = "\n".join(f"line_{i:04d} " + ("x" * 80) for i in range(120)) + "\n"
    (ws / "big.txt").write_text(big_text, encoding="utf-8")
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    read_args = json.dumps({"op": "read_range", "path": "big.txt", "start_line": 1, "end_line": 120})
    turns1 = [
        _script_turn(tool_calls=[("tc_big", "file", read_args)]),
        _script_turn(tool_calls=[("tc_big2", "file", read_args)]),
        _script_turn(content="First run done after compaction."),
    ]
    turns2 = [_script_turn(content="Resumed session done.")]
    try:
        # Run 1: triggers real artifact offload + epoch compaction (keep_recent_turns=2, low max_context_tokens).
        async with _scripted_sse_server(turns1) as (base_url, _):
            deps = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), max_context_tokens=1200, keep_recent_turns=2,
            )
            engine = KernelEngine(deps)
            grant = ExecutionGrant(
                grant_id="g-comp", workspace_root=str(ws),
                ro_paths=(str(ws),), rw_paths=(str(ws),),
                allowed_tools=frozenset({"file"}),
            )
            res1 = await engine.run(RunRequest(
                session_id="sess-comp", lane_key="lane-comp", prompt="Read big.txt twice", grant=grant,
            ))

        assert res1.phase == RunPhase.COMPLETED
        sess_row = await _q_one(db, "SELECT * FROM sessions WHERE session_id='sess-comp'")
        epoch_after_run1 = int(sess_row["compaction_epoch"])
        assert epoch_after_run1 > 0

        # Verify compacted tool turn preserved real offload_artifact_id (NOT "inline").
        art_rows = await _q_all(db, "SELECT artifact_id FROM artifacts WHERE session_id='sess-comp'")
        art_ids = {str(r["artifact_id"]) for r in art_rows}
        assert len(art_ids) >= 1
        ep_turns = await _q_all(
            db, "SELECT * FROM turns WHERE session_id='sess-comp' AND compaction_epoch=? ORDER BY seq ASC",
            (epoch_after_run1,),
        )
        compacted_tool = next(t for t in ep_turns if t["tool_call_id"] == "tc_big")
        assert compacted_tool["offload_artifact_id"] in art_ids
        assert f"artifact_id={compacted_tool['offload_artifact_id']}" in str(compacted_tool["content_json"])
        assert "artifact_id=inline" not in str(compacted_tool["content_json"])

        # Run 2: resume same session; must load from epoch_after_run1 (not epoch 0) and preserve epoch > 0.
        async with _scripted_sse_server(turns2) as (base_url, rec2):
            deps2 = _build_deps(
                db=db, blobs_dir=tmp_path / "blobs", base_url=base_url,
                sandbox=BubblewrapSandbox(), max_context_tokens=128_000, keep_recent_turns=2,
            )
            engine2 = KernelEngine(deps2)
            res2 = await engine2.run(RunRequest(
                session_id="sess-comp", lane_key="lane-comp", prompt="Continue", grant=grant,
            ))

        assert res2.phase == RunPhase.COMPLETED
        sess_row2 = await _q_one(db, "SELECT * FROM sessions WHERE session_id='sess-comp'")
        assert int(sess_row2["compaction_epoch"]) == epoch_after_run1
        assert any("[COMPACTED_TOOL_OUTPUT artifact_id=" in str(m.get("content", "")) for m in rec2[0]["messages"])

        # Crash recovery of RW orphan on res2 must write at active compaction_epoch > 0 and escalate runs.taint_level!
        sessions = SqliteRunStore(db)
        intents = SqliteToolIntentStore(db)
        leases = SqliteLaneLeaseStore(db)
        now_ms = 1_750_000_000_000
        tok = await leases.acquire("lane-comp", res2.run_id, 60_000, now_ms)
        rw_intent = ToolIntent(
            intent_id="int-rw-ep", run_id=res2.run_id, step_idx=5, tool_call_id="call_rw_ep",
            tool_name="file",
            args_canonical_json=json.dumps({"op": "write_new", "path": "x.txt", "content": "x"}, separators=(",", ":")),
            risk_tier=RiskTier.RW_WORKTREE, taint_at_call=TaintLevel.TRUSTED_USER,
            target_paths=(str(ws / "x.txt"),),
        )
        await intents.record_intent(
            rw_intent, PolicyDecision(True, "allow_rw"), lane_key="lane-comp", lease_token=tok, now_ms=now_ms,
        )
        report = await recover_orphaned_intents(
            sessions, intents, run_id=res2.run_id, lane_key="lane-comp", lease_token=tok,
            prefix_hash="ph-comp", now_ms=now_ms + 50,
        )
        await leases.release("lane-comp", res2.run_id, tok)

        assert report.repaired_orphan_ids == ("int-rw-ep",)
        ep_turns_after = await sessions.load_turns("sess-comp", epoch_after_run1)
        assert any(t["tool_call_id"] == "call_rw_ep" for t in ep_turns_after)
        run2_row = await _q_one(db, "SELECT taint_level, taint_reason FROM runs WHERE run_id=?", (res2.run_id,))
        assert run2_row["taint_level"] == "UNTRUSTED_DATA"
        assert run2_row["taint_reason"] == "crash_recovery_orphan_repaired"
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_adv3_cancel_event_kills_live_bwrap_and_model_complete(tmp_path: Path) -> None:
    import threading
    import time

    from verkt.domain.models import CapabilityMatrix, LlmUsage

    ws = tmp_path / "ws"
    ws.mkdir()
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    class _CancelToolAdapter(RealToolAdapter):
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
            if intent.tool_name == "shell":
                res = await asyncio.to_thread(
                    self._primitives.execute_shell,
                    ShellArgs.model_validate(args),
                    grant=grant,
                    cwd=cwd,
                    require_ro=(intent.risk_tier == RiskTier.RO),
                    cancel_event=cancel_event,
                )
                return ToolExecOutcome(res.exit_code, res.output, res.output_taint, res.boundary_facts, res.duration_ms)
            return await super().execute(intent, args, grant=grant, cwd=cwd, dispatch_subcall=dispatch_subcall)

    turns = [
        _script_turn(tool_calls=[("tc_sleep", "shell", json.dumps({"cmd": "sleep 30 & wait", "readonly": True}))]),
        _script_turn(content="Should not reach"),
    ]
    try:
        async with _scripted_sse_server(turns) as (base_url, _):
            sb = BubblewrapSandbox()
            deps = _build_deps(db=db, blobs_dir=tmp_path / "blobs", base_url=base_url, sandbox=sb)
            deps = KernelDeps(
                model=deps.model, pep=deps.pep, sandbox=deps.sandbox, leases=deps.leases,
                intents=deps.intents, ledger=deps.ledger, audit=deps.audit, sessions=deps.sessions,
                tools=_CancelToolAdapter(AciPrimitives(sb), CodeExecRunner(sb)), context=deps.context,
            )
            cancel_ev = asyncio.Event()

            async def _trigger() -> None:
                await asyncio.sleep(0.1)
                cancel_ev.set()

            grant = ExecutionGrant(
                grant_id="g-cancel", workspace_root=str(ws), ro_paths=(str(ws),), rw_paths=(),
                allowed_tools=frozenset({"shell"}),
            )
            t0 = time.monotonic()
            trig = asyncio.create_task(_trigger())
            res = await KernelEngine(deps).run(
                RunRequest(session_id="s-cancel", lane_key="l-cancel", prompt="Run sleep", grant=grant),
                cancel_event=cancel_ev,
            )
            await trig
            elapsed = time.monotonic() - t0
            assert res.phase == RunPhase.CANCELLED
            assert res.error_code == "CANCELLED"
            assert elapsed < 1.0

        # Also verify cancel_event interrupts slow model.complete()
        class _SlowModel:
            def capabilities(self) -> CapabilityMatrix:
                return CapabilityMatrix("slow", "slow-1", 32000, True, False, False, 0.0, 0.0, 0.0)

            async def complete(
                self, *, frozen_prefix: Sequence[dict[str, Any]], timeline: Sequence[dict[str, Any]],
                ephemeral_tail: Sequence[dict[str, Any]] = (), tools: Sequence[dict[str, Any]],
                purpose: Any,
            ) -> tuple[dict[str, Any], LlmUsage]:
                await asyncio.sleep(10.0)
                return {"role": "assistant", "content": "late"}, LlmUsage(1, 0, 0, 1, 0.0, 10)

        deps2 = KernelDeps(
            model=_SlowModel(), pep=deps.pep, sandbox=deps.sandbox, leases=deps.leases,
            intents=deps.intents, ledger=deps.ledger, audit=deps.audit, sessions=deps.sessions,
            tools=deps.tools, context=deps.context,
        )
        cancel_ev2 = asyncio.Event()

        async def _trigger2() -> None:
            await asyncio.sleep(0.05)
            cancel_ev2.set()

        t1 = time.monotonic()
        trig2 = asyncio.create_task(_trigger2())
        res2 = await KernelEngine(deps2).run(
            RunRequest(session_id="s-cancel2", lane_key="l-cancel2", prompt="Slow model", grant=grant),
            cancel_event=cancel_ev2,
        )
        await trig2
        assert res2.phase == RunPhase.CANCELLED and res2.error_code == "CANCELLED"
        assert (time.monotonic() - t1) < 0.5
    finally:
        await db.close()


async def test_adv4_recover_all_orphaned_runs_skips_active_lane_and_repairs_crashed(tmp_path: Path) -> None:
    from verkt.kernel import recover_all_orphaned_runs

    ws = tmp_path / "ws"
    ws.mkdir()
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()
    try:
        sessions = SqliteRunStore(db)
        intents = SqliteToolIntentStore(db)
        leases = SqliteLaneLeaseStore(db)
        now = 1_750_000_000_000
        grant = ExecutionGrant(
            grant_id="g-rec-all", workspace_root=str(ws), ro_paths=(str(ws),), rw_paths=(str(ws),),
            allowed_tools=frozenset({"file"}),
        )
        # Lane A: LIVE (holds active lease)
        await sessions.ensure_session(
            session_id="sess-A", lane_key="lane-A", channel_id="cli", workspace_root=str(ws),
            model_profile="frontier", prefix_hash="ph-A", now_ms=now,
        )
        await sessions.create_run(
            run_id="run-A", root_run_id="run-A", parent_run_id=None, session_id="sess-A",
            role="primary", grant=grant, taint_level=TaintLevel.TRUSTED_USER, worktree_path=None, now_ms=now,
        )
        tok_a = await leases.acquire("lane-A", "run-A", 60_000, now)
        int_a = ToolIntent(
            "int-A", "run-A", 0, "call-A", "file", '{"op":"read_range","path":"a.txt"}',
            RiskTier.RO, TaintLevel.TRUSTED_USER,
        )
        await intents.record_intent(int_a, PolicyDecision(True, "ok"), lane_key="lane-A", lease_token=tok_a, now_ms=now)

        # Lane B: CRASHED (lease expired / released, has both RO and RW DISPATCHED intents)
        await sessions.ensure_session(
            session_id="sess-B", lane_key="lane-B", channel_id="cli", workspace_root=str(ws),
            model_profile="frontier", prefix_hash="ph-B", now_ms=now,
        )
        await sessions.create_run(
            run_id="run-B", root_run_id="run-B", parent_run_id=None, session_id="sess-B",
            role="primary", grant=grant, taint_level=TaintLevel.TRUSTED_USER, worktree_path=None, now_ms=now,
        )
        tok_b = await leases.acquire("lane-B", "run-B", 1_000, now)
        int_b_ro = ToolIntent(
            "int-B-ro", "run-B", 0, "call-B-ro", "file", '{"op":"read_range","path":"b.txt"}',
            RiskTier.RO, TaintLevel.TRUSTED_USER,
        )
        int_b_rw = ToolIntent(
            "int-B-rw", "run-B", 1, "call-B-rw", "file", '{"op":"write_new","path":"b.txt","content":"x"}',
            RiskTier.RW_WORKTREE, TaintLevel.TRUSTED_USER,
        )
        await intents.record_intent(
            int_b_ro, PolicyDecision(True, "ok"), lane_key="lane-B", lease_token=tok_b, now_ms=now,
        )
        await intents.record_intent(
            int_b_rw, PolicyDecision(True, "ok"), lane_key="lane-B", lease_token=tok_b, now_ms=now,
        )
        await leases.release("lane-B", "run-B", tok_b)

        reports = await recover_all_orphaned_runs(sessions, intents, leases, now_ms=now + 500)
        assert len(reports) == 1
        assert set(reports[0].repaired_orphan_ids) == {"int-B-ro", "int-B-rw"}

        # Lane A untouched (still DISPATCHED)
        row_a = await _q_one(db, "SELECT status FROM tool_intents WHERE intent_id='int-A'")
        assert row_a["status"] == "DISPATCHED"

        # Lane B intents repaired & run marked FAILED / CRASH_RECOVERED
        row_b_ro = await _q_one(db, "SELECT status, attempt FROM tool_intents WHERE intent_id='int-B-ro'")
        row_b_rw = await _q_one(db, "SELECT status FROM tool_intents WHERE intent_id='int-B-rw'")
        run_b = await _q_one(db, "SELECT phase, error_code FROM runs WHERE run_id='run-B'")
        assert row_b_ro["status"] == "ORPHAN_REPAIRED" and int(row_b_ro["attempt"]) == 2
        assert row_b_rw["status"] == "ORPHAN_REPAIRED"
        assert run_b["phase"] == "FAILED" and run_b["error_code"] == "CRASH_RECOVERED"
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_e2e_doom_loop_hard_stop(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("alpha\n", encoding="utf-8")
    (ws / "b.txt").write_text("beta\n", encoding="utf-8")
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    a_args = json.dumps({"op": "read_range", "path": "a.txt"})
    b_args = json.dumps({"op": "read_range", "path": "b.txt"})
    turns = [
        _script_turn(tool_calls=[(f"tc_{i}", "file", a_args if i % 2 == 0 else b_args)])
        for i in range(8)
    ]
    try:
        async with _scripted_sse_server(turns) as (base_url, _):
            deps = _build_deps(db=db, blobs_dir=tmp_path / "blobs", base_url=base_url, sandbox=BubblewrapSandbox())
            grant = ExecutionGrant(
                grant_id="g-doom", workspace_root=str(ws), ro_paths=(str(ws),), rw_paths=(),
                allowed_tools=frozenset({"file"}), max_steps=12,
            )
            res = await KernelEngine(deps).run(
                RunRequest(session_id="s-doom", lane_key="l-doom", prompt="Loop", grant=grant),
            )
            assert res.phase == RunPhase.FAILED
            assert res.error_code == "DOOM_LOOP_HARD_STOP"
            assert res.step_count == 6
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_kernel_outer_task_cancel_cancels_inner_complete_cleanly(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    db = SqliteEngine(tmp_path / "verkt.db")
    await db.migrate()

    entered = asyncio.Event()
    inner_cancelled = asyncio.Event()

    class _CancellableModel:
        def capabilities(self) -> CapabilityMatrix:
            return CapabilityMatrix("slow", "slow-cancel", 32000, True, False, False, 0.0, 0.0, 0.0)

        async def complete(
            self,
            *,
            frozen_prefix: Sequence[dict[str, Any]],
            timeline: Sequence[dict[str, Any]],
            ephemeral_tail: Sequence[dict[str, Any]] = (),
            tools: Sequence[dict[str, Any]],
            purpose: Any,
        ) -> tuple[dict[str, Any], LlmUsage]:
            entered.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                inner_cancelled.set()
                raise
            return {"role": "assistant", "content": "unreachable"}, LlmUsage(1, 0, 0, 1, 0.0, 10)

    try:
        sb = BubblewrapSandbox()
        base_deps = _build_deps(db=db, blobs_dir=tmp_path / "blobs", base_url="http://127.0.0.1:1/v1", sandbox=sb)
        deps = KernelDeps(
            model=_CancellableModel(),
            pep=base_deps.pep,
            sandbox=base_deps.sandbox,
            leases=base_deps.leases,
            intents=base_deps.intents,
            ledger=base_deps.ledger,
            audit=base_deps.audit,
            sessions=base_deps.sessions,
            tools=base_deps.tools,
            context=base_deps.context,
        )
        grant = ExecutionGrant(
            grant_id="g-outer-cancel",
            workspace_root=str(ws),
            ro_paths=(str(ws),),
            rw_paths=(),
            allowed_tools=frozenset({"file"}),
        )
        cancel_ev = asyncio.Event()
        outer_task = asyncio.create_task(
            KernelEngine(deps).run(
                RunRequest(session_id="s-outer-cancel", lane_key="l-outer-cancel", prompt="Wait", grant=grant),
                cancel_event=cancel_ev,
            ),
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        outer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer_task

        assert inner_cancelled.is_set(), "Inner ModelBackend.complete() coroutine leaked instead of being cancelled"
        run_row = await _q_one(db, "SELECT phase, error_code FROM runs WHERE session_id='s-outer-cancel'")
        assert run_row["phase"] == "CANCELLED" and run_row["error_code"] == "CANCELLED"
        assert await _q_all(db, "SELECT * FROM lane_leases") == []
    finally:
        await db.close()

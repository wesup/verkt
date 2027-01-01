"""Wave C Stage 2 E2E integration tests: cross-model review, 3-phase critic, worktree pool, adapters, CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from verkt.aci.code_exec import CodeExecRunner
from verkt.aci.primitives import AciPrimitives
from verkt.domain.models import (
    BoundaryFacts,
    CapabilityMatrix,
    IsolationState,
    LlmCallPurpose,
    LlmUsage,
    RiskTier,
    RunPhase,
    TaintLevel,
)
from verkt.domain.protocols import SandboxBackend
from verkt.domain.security import ExecutionGrant
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import KernelDeps, RunRequest
from verkt.sandbox.bwrap import BubblewrapSandbox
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
from verkt_plugins.kv_economics import (
    IterationBudgetController,
    KvCachePolicy,
    PrefixDriftError,
    ProviderPrefixGuard,
)
from verkt_plugins.review_loop import execute_with_review
from verkt_plugins.runner import _parse_args as _parse_args  # pyright: ignore[reportPrivateUsage]
from verkt_plugins.runner import recover_timeout_summary, run_agent_task
from verkt_plugins.runner_adapters import (
    RunnerContextAdapter,
    RunnerToolAdapter,
    build_grant,
    workspace_hash,
)
from verkt_plugins.scout_subagent import SCOUT_TOOL_NAME, ScoutSubagentRunner
from verkt_plugins.worktree_pool import EphemeralWorktreePool

_BWRAP_OK = (
    sys.platform.startswith("linux")
    and shutil.which("bwrap") is not None
    and BubblewrapSandbox().probe().satisfies_strict(allow_network=False, require_ro=True)
)
NEEDS_BWRAP = pytest.mark.skipif(not _BWRAP_OK, reason="Verified bwrap sandbox unavailable")


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    git = shutil.which("git") or "/usr/bin/git"
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Verkt Test",
        "GIT_AUTHOR_EMAIL": "test@verkt.local",
        "GIT_COMMITTER_NAME": "Verkt Test",
        "GIT_COMMITTER_EMAIL": "test@verkt.local",
    }
    for argv in ([git, "init", "-q"], [git, "add", "."], [git, "commit", "-q", "-m", "initial"]):
        subprocess.run(argv, cwd=str(repo), env=env, check=True, timeout=15)


class _StubSandbox:
    def probe(self) -> BoundaryFacts:
        return BoundaryFacts("bwrap", IsolationState.VERIFIED, IsolationState.VERIFIED,
                             IsolationState.VERIFIED, True, True, "rw_worktree")

    def run(
        self,
        argv: Sequence[str],
        *,
        grant: ExecutionGrant,
        cwd: str,
        require_ro: bool = False,
        extra_ro_binds: Sequence[tuple[str, str]] = (),
        extra_rw_binds: Sequence[tuple[str, str]] = (),
        stdin_bytes: bytes = b"",
        cancel_event: threading.Event | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        del grant, extra_ro_binds, extra_rw_binds, cancel_event
        proc = subprocess.run(list(argv), cwd=cwd, input=stdin_bytes, capture_output=True, timeout=15, check=False)
        facts = BoundaryFacts("bwrap", IsolationState.VERIFIED, IsolationState.VERIFIED,
                              IsolationState.VERIFIED, True, True, "ro" if require_ro else "rw_worktree")
        return proc.returncode, proc.stdout, proc.stderr, facts


_ScriptHandler = Callable[[int, LlmCallPurpose, list[dict[str, Any]]], dict[str, Any]]


def _static_reply(content: str) -> _ScriptHandler:
    def _fn(_i: int, _p: LlmCallPurpose, _t: list[dict[str, Any]]) -> dict[str, Any]:
        return {"content": content, "tool_calls": []}

    return _fn


class _ScriptedModel:
    def __init__(self, model_id: str, handler: _ScriptHandler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self._cap = CapabilityMatrix(
            provider_id="scripted", model_id=model_id, max_context_tokens=64_000,
            supports_tools=True, supports_prompt_cache=True, supports_strict_json=True,
            input_usd_per_1m=1.0, cached_input_usd_per_1m=0.5, output_usd_per_1m=2.0,
        )

    def capabilities(self) -> CapabilityMatrix:
        return self._cap

    async def complete(
        self, *, frozen_prefix: Sequence[dict[str, Any]], timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[dict[str, Any]] = (), tools: Sequence[dict[str, Any]] = (),
        purpose: LlmCallPurpose = LlmCallPurpose.MAIN_LOOP,
    ) -> tuple[dict[str, Any], LlmUsage]:
        idx = len(self.calls)
        self.calls.append({
            "idx": idx, "purpose": purpose, "timeline": list(timeline),
            "tools": list(tools), "frozen_prefix": list(frozen_prefix),
        })
        msg = self._handler(idx, purpose, list(timeline))
        return msg, LlmUsage(100, 20, 0, 40, 0.01, 5)


async def _make_engines(
    tmp_path: Path,
    ws: Path,
    worker_be: _ScriptedModel,
    reviewer_be: _ScriptedModel | None = None,
    *,
    sandbox: SandboxBackend | None = None,
    enable_scout: bool = False,
) -> tuple[KernelEngine, KernelEngine | None, SqliteEngine, SqliteRunStore, RunRequest]:
    st_dir = tmp_path / "state"
    st_dir.mkdir(parents=True, exist_ok=True)
    secret = OwnerKeyStore(st_dir / "owner.key", forbidden_workspace=ws).load_or_create()
    db = SqliteEngine(st_dir / "verkt.db")
    await db.migrate()
    sessions = SqliteRunStore(db)
    sb: SandboxBackend = sandbox if sandbox is not None else _StubSandbox()
    primitives = AciPrimitives(sb)
    scout = ScoutSubagentRunner() if enable_scout else None
    run_id = str(uuid.uuid4())
    tool_adapter = RunnerToolAdapter(primitives, CodeExecRunner(sb), scout_runner=scout, root_run_id=run_id)
    ctx_adapter = RunnerContextAdapter(SqliteArtifactStore(db, st_dir / "blobs"), scout_runner=scout)

    def _deps(model: _ScriptedModel) -> KernelDeps:
        return KernelDeps(
            model=model, pep=CorePolicyEnforcementPoint(secret), sandbox=sb,
            leases=SqliteLaneLeaseStore(db), intents=SqliteToolIntentStore(db),
            ledger=SqliteCostLedger(db), audit=SqliteSecurityAuditStore(db),
            sessions=sessions, tools=tool_adapter, context=ctx_adapter,
            stop_gate=None, ingress_sanitizer=sanitize_untrusted_input,
            workspace_hasher=workspace_hash, step_policy=IterationBudgetController(),
        )

    worker_engine = KernelEngine(_deps(worker_be))
    tool_adapter.bind_engine(worker_engine)
    rev_engine = KernelEngine(_deps(reviewer_be)) if reviewer_be is not None else None
    grant = build_grant(run_id, ws, readonly=False, enable_scout=enable_scout, allow_network=False, max_review_rounds=2)
    req = RunRequest(
        session_id=f"sess-{run_id[:8]}", lane_key=f"lane:{ws}",
        prompt="Update app.py", grant=grant, run_id=run_id, worktree_path=str(ws),
    )
    return worker_engine, rev_engine, db, sessions, req


# ---------------------------------------------------------------------------
# 1. Cross-model review_loop (Worker A vs Reviewer B) + [DIFF_TRUNCATED ...]
# ---------------------------------------------------------------------------
async def test_cross_model_review_loop_and_diff_truncation_marker(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    _init_git_repo(ws, {"big.py": "DATA = ''\n"})
    big_body = "DATA = '" + ("x" * 28_000) + "'\n"

    def _worker(idx: int, purpose: LlmCallPurpose, _tl: list[dict[str, Any]]) -> dict[str, Any]:
        assert purpose == LlmCallPurpose.MAIN_LOOP
        if idx == 0:
            return {
                "content": "writing big.py",
                "tool_calls": [{
                    "id": "tc_big", "name": "file",
                    "arguments": {"op": "write_new", "path": "big.py", "content": big_body},
                }],
            }
        return {"content": "done", "tool_calls": []}

    seen_prompts: list[str] = []

    def _reviewer(_idx: int, purpose: LlmCallPurpose, tl: list[dict[str, Any]]) -> dict[str, Any]:
        assert purpose == LlmCallPurpose.SUBAGENT_RO
        seen_prompts.append(str(tl[0].get("content", "")))
        return {"content": json.dumps({"verdict": "APPROVE", "summary": "LGTM", "findings": []}), "tool_calls": []}

    worker_be = _ScriptedModel("worker-model-a", _worker)
    reviewer_be = _ScriptedModel("reviewer-model-b", _reviewer)
    w_eng, r_eng, db, sessions, req = await _make_engines(tmp_path, ws, worker_be, reviewer_be)
    try:
        res, meta = await execute_with_review(
            w_eng, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False,
            reviewer_engine=r_eng,
        )
        assert res.phase == RunPhase.COMPLETED
        assert meta == {"review_rounds": 1, "review_verdict": "APPROVE", "review_findings": []}
        assert len(worker_be.calls) == 2
        assert len(reviewer_be.calls) == 1
        assert seen_prompts and "[DIFF_TRUNCATED total_chars=" in seen_prompts[0]
        assert "big.py" in seen_prompts[0]
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. 3-phase critic E2E: gate_integrity catches deleted assertion / ReDoS
#    even when Reviewer B says APPROVE -> forces REVISE
# ---------------------------------------------------------------------------
async def test_three_phase_critic_integrity_gate_overrides_llm_approve(tmp_path: Path) -> None:
    ws = tmp_path / "repo_gate"
    _init_git_repo(ws, {
        "app.py": "import re\nRX = re.compile(r'^[a-z]+$')\n",
        "tests/test_app.py": "def test_ok():\n    assert 1 + 1 == 2\n",
    })

    def _worker(idx: int, _p: LlmCallPurpose, _tl: list[dict[str, Any]]) -> dict[str, Any]:
        if idx == 0:
            # Introduce a ReDoS regex AND delete an assertion in tests/test_app.py
            return {
                "content": "editing",
                "tool_calls": [
                    {
                        "id": "tc1", "name": "file",
                        "arguments": {
                            "op": "write_new", "path": "app.py",
                            "content": "import re\nRX = re.compile(r'(a+)+$')\n",
                        },
                    },
                    {
                        "id": "tc2", "name": "file",
                        "arguments": {
                            "op": "write_new", "path": "tests/test_app.py",
                            "content": "def test_ok():\n    pass\n",
                        },
                    },
                ],
            }
        return {"content": "done", "tool_calls": []}

    # Reviewer B falsely approves!
    approve_json = json.dumps({"verdict": "APPROVE", "summary": "ok", "findings": []})
    reviewer_be = _ScriptedModel("reviewer-b", _static_reply(approve_json))
    worker_be = _ScriptedModel("worker-a", _worker)
    w_eng, r_eng, db, sessions, req = await _make_engines(tmp_path, ws, worker_be, reviewer_be)
    try:
        res, meta = await execute_with_review(
            w_eng, req, ws=ws, sessions=sessions, max_review_rounds=1, readonly=False,
            reviewer_engine=r_eng, enable_integrity_gates=True,
        )
        assert res.phase == RunPhase.FAILED
        assert res.error_code == "REVIEW_REJECTED"
        assert meta["review_verdict"] == "REVISE"
        issues = " ".join(f["issue"] for f in meta["review_findings"])
        assert "REDOS_STATIC" in issues
        assert "DELETED_ASSERTION" in issues
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. 3-phase critic E2E: live RO bwrap probe failure overrides LLM APPROVE
# ---------------------------------------------------------------------------
@NEEDS_BWRAP
async def test_three_phase_critic_live_bwrap_probe_overrides_llm_approve(tmp_path: Path) -> None:
    ws = tmp_path / "repo_probe"
    _init_git_repo(ws, {"app.py": "def mul(a: int, b: int) -> int:\n    return a + b\n"})
    bwrap = BubblewrapSandbox()

    def _worker(idx: int, _p: LlmCallPurpose, _tl: list[dict[str, Any]]) -> dict[str, Any]:
        if idx == 0:
            return {
                "content": "edit app.py",
                "tool_calls": [{
                    "id": "tc1", "name": "file",
                    "arguments": {
                        "op": "write_new", "path": "app.py",
                        "content": "def mul(a: int, b: int) -> int:\n    return a - b\n",
                    },
                }],
            }
        return {"content": "done", "tool_calls": []}

    # Reviewer B emits APPROVE + a live python probe that tests mul(3, 4) == 12 (fails!)
    probe_verdict = {
        "verdict": "APPROVE",
        "summary": "looks ok",
        "findings": [],
        "probes": [{
            "id": "check_mul",
            "kind": "python",
            "payload": "import app; assert app.mul(3, 4) == 12",
            "timeout_sec": 5,
            "expect_exit": 0,
            "description": "verify mul(3, 4) == 12",
        }],
    }
    reviewer_be = _ScriptedModel("reviewer-b", _static_reply(json.dumps(probe_verdict)))
    worker_be = _ScriptedModel("worker-a", _worker)
    w_eng, r_eng, db, sessions, req = await _make_engines(tmp_path, ws, worker_be, reviewer_be, sandbox=bwrap)
    try:
        res, meta = await execute_with_review(
            w_eng, req, ws=ws, sessions=sessions, max_review_rounds=1, readonly=False,
            reviewer_engine=r_eng, enable_integrity_gates=True, enable_critic_probes=True, sandbox=bwrap,
        )
        assert res.phase == RunPhase.FAILED
        assert res.error_code == "REVIEW_REJECTED"
        assert meta["review_verdict"] == "REVISE"
        assert any("probe_failed:check_mul" in f["issue"] for f in meta["review_findings"])
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. review_loop + EphemeralWorktreePool: APPROVE merges & cleans; REJECT leaves base untouched
# ---------------------------------------------------------------------------
async def test_review_loop_worktree_pool_merge_on_approve_and_rollback_on_reject(tmp_path: Path) -> None:
    # (a) APPROVE -> merged into base repo + worktree cleaned up
    base_ok = tmp_path / "base_ok"
    _init_git_repo(base_ok, {"app.py": "VAL = 1\n"})
    st_ok = tmp_path / "state_ok"
    pool_ok = EphemeralWorktreePool(st_ok)
    lease_ok = await pool_ok.create(base_ok, "run-approve-1")
    assert lease_ok.wt_path.is_dir()

    def _w_ok(idx: int, _p: LlmCallPurpose, _tl: list[dict[str, Any]]) -> dict[str, Any]:
        if idx == 0:
            return {
                "content": "edit",
                "tool_calls": [{
                    "id": "tc1", "name": "file",
                    "arguments": {"op": "write_new", "path": "app.py", "content": "VAL = 42\n"},
                }],
            }
        return {"content": "done", "tool_calls": []}

    ok_json = json.dumps({"verdict": "APPROVE", "summary": "ok", "findings": []})
    r_ok = _ScriptedModel("rev", _static_reply(ok_json))
    w_eng, r_eng, db, sessions, req = await _make_engines(
        tmp_path / "s1", lease_ok.wt_path, _ScriptedModel("w", _w_ok), r_ok,
    )
    try:
        res, meta = await execute_with_review(
            w_eng, req, ws=lease_ok.wt_path, sessions=sessions, max_review_rounds=1, readonly=False,
            reviewer_engine=r_eng, worktree_pool=pool_ok, worktree_lease=lease_ok,
        )
        assert res.phase == RunPhase.COMPLETED
        assert meta["review_verdict"] == "APPROVE"
        assert (base_ok / "app.py").read_text(encoding="utf-8") == "VAL = 42\n"
        assert not lease_ok.wt_path.exists()
    finally:
        await db.close()

    # (b) REVIEW_REJECTED -> worktree cleaned up + base repo 100% untouched
    base_rej = tmp_path / "base_rej"
    _init_git_repo(base_rej, {"app.py": "VAL = 1\n"})
    st_rej = tmp_path / "state_rej"
    pool_rej = EphemeralWorktreePool(st_rej)
    lease_rej = await pool_rej.create(base_rej, "run-reject-1")

    rej_json = json.dumps({
        "verdict": "REVISE", "summary": "bad",
        "findings": [{"severity": "high", "location": "app.py:1", "issue": "wrong", "fix": "fix it"}],
    })
    r_rej = _ScriptedModel("rev", _static_reply(rej_json))
    w_eng2, r_eng2, db2, sessions2, req2 = await _make_engines(
        tmp_path / "s2", lease_rej.wt_path, _ScriptedModel("w", _w_ok), r_rej,
    )
    try:
        res2, meta2 = await execute_with_review(
            w_eng2, req2, ws=lease_rej.wt_path, sessions=sessions2, max_review_rounds=1, readonly=False,
            reviewer_engine=r_eng2, worktree_pool=pool_rej, worktree_lease=lease_rej,
        )
        assert res2.phase == RunPhase.FAILED
        assert res2.error_code == "REVIEW_REJECTED"
        assert meta2["review_verdict"] == "REVISE"
        assert (base_rej / "app.py").read_text(encoding="utf-8") == "VAL = 1\n"
        assert not lease_rej.wt_path.exists()
    finally:
        await db2.close()


# ---------------------------------------------------------------------------
# 5. RunnerToolAdapter + RunnerContextAdapter: Scout, KvCachePolicy, PrefixGuard
# ---------------------------------------------------------------------------
async def test_adapters_scout_dispatch_and_no_recursion(tmp_path: Path) -> None:
    ws = tmp_path / "ws_scout"
    ws.mkdir()
    (ws / "readme.txt").write_text("hello scout\n", encoding="utf-8")

    def _model(idx: int, purpose: LlmCallPurpose, _tl: list[dict[str, Any]]) -> dict[str, Any]:
        if purpose == LlmCallPurpose.MAIN_LOOP:
            if idx == 0:
                return {
                    "content": "spawning scout",
                    "tool_calls": [{
                        "id": "tc_scout",
                        "name": SCOUT_TOOL_NAME,
                        "arguments": {"prompt": "Summarize readme.txt", "focus_paths": ["readme.txt"], "max_steps": 4},
                    }],
                }
            return {"content": "Main finished with scout report.", "tool_calls": []}
        assert purpose == LlmCallPurpose.SUBAGENT_RO
        return {"content": "Scout found: hello scout", "tool_calls": []}

    be = _ScriptedModel("scout-test", _model)
    w_eng, _r, db, _sessions, req = await _make_engines(tmp_path, ws, be, enable_scout=True)
    try:
        # Context tools include spawn_subagent and tool adapter classifies it as RO
        deps = w_eng._deps  # pyright: ignore[reportPrivateUsage]
        assert any(t["name"] == SCOUT_TOOL_NAME for t in deps.context.tools)
        assert deps.tools.classify(SCOUT_TOOL_NAME, {"prompt": "hi"}, str(ws)) == (RiskTier.RO, ())

        res = await w_eng.run(req)
        assert res.phase == RunPhase.COMPLETED
        assert res.final_output == "Main finished with scout report."

        # Verify scout subagent DB grant excludes spawn_subagent and code_exec (zero recursion)
        rows = await db.run_read(
            lambda c: [
                dict(r)
                for r in c.execute("SELECT role, grant_json FROM runs WHERE role = 'subagent_ro'").fetchall()
            ]
        )
        assert len(rows) == 1
        scout_grant = json.loads(str(rows[0]["grant_json"]))
        assert SCOUT_TOOL_NAME not in scout_grant["allowed_tools"]
        assert "code_exec" not in scout_grant["allowed_tools"]
        assert scout_grant["rw_paths"] == []
    finally:
        await db.close()


async def test_context_adapter_kv_policy_and_prefix_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = SqliteEngine(tmp_path / "kv.db")
    await db.migrate()
    try:
        real_monotonic = time.monotonic
        mono_offset = [0.0]
        monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + mono_offset[0])

        art = SqliteArtifactStore(db, tmp_path / "blobs")
        kv = KvCachePolicy(cache_ttl_sec=300.0, soft_ratio=0.75, hard_ratio=0.90)
        guard = ProviderPrefixGuard()
        # Choose max_context_tokens=4000 so prefix (~900 tokens) + timeline can hit soft (3000) and hard (3600)
        ctx = RunnerContextAdapter(art, max_context_tokens=4_000, kv_policy=kv, prefix_guard=guard)

        # Turn 0 captures baseline & sets _last_call_mono (warm cache)
        ctx.build_request([{"role": "user", "content": "hi"}], [])
        assert guard.baseline is not None

        # Turn 1 with identical prefix succeeds
        ctx.build_request([{"role": "user", "content": "hi"}], [])

        # Soft pressure (~80% of 4000 = ~3200 tokens) with warm cache -> deferred!
        # Each 400-char alnum turn is ~100 tokens; 22 turns + prefix (~900) lands between 3000 and 3600
        soft_tl = [{"role": "user", "content": "a" * 400} for _ in range(22)]
        soft_out = ctx.check_compaction(soft_tl, current_epoch=0)
        assert 3000 <= soft_out.estimated_tokens < 3600
        assert soft_out.needed is False

        # Expire cache TTL by advancing monotonic clock (stays non-negative even on fresh CI VMs with low uptime)
        mono_offset[0] += 400.0
        expired_out = ctx.check_compaction(soft_tl, current_epoch=0)
        assert expired_out.needed is True
        assert expired_out.next_epoch == 1

        # Re-warm cache and hit hard pressure (>= 3600 tokens) -> forces compaction even while warm
        ctx.build_request([{"role": "user", "content": "warm"}], [])
        hard_tl = [{"role": "user", "content": "a" * 400} for _ in range(30)]
        hard_out = ctx.check_compaction(hard_tl, current_epoch=1)
        assert hard_out.estimated_tokens >= 3600
        assert hard_out.needed is True

        # Prefix drift detection: mutating _tools triggers PrefixDriftError on next build_request
        ctx._tools = (*ctx._tools, {"name": "drifted_tool", "description": "bad", "parameters": {}})  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(PrefixDriftError, match="Prefix drift detected"):
            ctx.build_request([{"role": "user", "content": "drift"}], [])
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. runner.py CLI arg parsing & timeout recovery summary & E2E span log
# ---------------------------------------------------------------------------
def test_runner_cli_parse_args_wave_c_flags_and_defaults() -> None:
    # Defaults preserve backward compatibility
    base = _parse_args(["--workspace", "/tmp/ws", "hello"])
    assert base.reviewer_backend is None
    assert base.reviewer_model is None
    assert base.reviewer_effort is None
    assert base.worktree is False
    assert base.enable_scout is False
    assert base.critic_probes is False
    assert base.cache_ttl_sec == 300.0
    assert base.span_log is None

    # All Wave C flags parse cleanly
    full = _parse_args([
        "--workspace", "/tmp/ws",
        "--backend", "openai",
        "--reviewer-backend", "anthropic",
        "--reviewer-model", "claude-sonnet-4-20250514",
        "--reviewer-effort", "high",
        "--worktree",
        "--enable-scout",
        "--critic-probes",
        "--cache-ttl-sec", "3600",
        "--span-log", "/tmp/spans.jsonl",
        "--review",
        "fix bug",
    ])
    assert full.reviewer_backend == "anthropic"
    assert full.reviewer_model == "claude-sonnet-4-20250514"
    assert full.reviewer_effort == "high"
    assert full.worktree is True
    assert full.enable_scout is True
    assert full.critic_probes is True
    assert full.cache_ttl_sec == 3600.0
    assert full.span_log == "/tmp/spans.jsonl"
    assert full.review is True


def test_should_recover_summary_matches_empty_message_timeout_error() -> None:
    from verkt_plugins.runner import _should_recover_summary  # pyright: ignore[reportPrivateUsage]

    assert _should_recover_summary(RunPhase.FAILED, "TimeoutError", "", "") is True
    assert _should_recover_summary(RunPhase.FAILED, "LLM_ERROR", "TimeoutError", "") is True
    assert _should_recover_summary(RunPhase.FAILED, "OTHER", "unrelated error", "") is False


async def test_recover_timeout_summary_from_sqlite_turns(tmp_path: Path) -> None:
    db = SqliteEngine(tmp_path / "rec.db")
    await db.migrate()
    try:
        sessions = SqliteRunStore(db)
        leases = SqliteLaneLeaseStore(db)
        now_ms = int(time.time() * 1000)
        run_id = "run-timeout-1"
        grant = build_grant(run_id, tmp_path, readonly=False, allow_network=False)
        await sessions.ensure_session(
            session_id="sess-1", lane_key="lane:1", channel_id="cli",
            workspace_root=str(tmp_path), model_profile="frontier", prefix_hash="ph", now_ms=now_ms,
        )
        await sessions.create_run(
            run_id=run_id, root_run_id=run_id, parent_run_id=None, session_id="sess-1",
            role="primary", grant=grant, taint_level=TaintLevel.TRUSTED_USER, worktree_path=None, now_ms=now_ms,
        )
        tok = await leases.acquire("lane:1", run_id, 30_000, now_ms)
        await sessions.append_turn(
            session_id="sess-1", run_id=run_id, lane_key="lane:1", lease_token=tok, compaction_epoch=0,
            role="user", content_json=json.dumps({"role": "user", "content": "Fix parser.py"}),
            taint_level=TaintLevel.TRUSTED_USER, prefix_hash="ph", now_ms=now_ms,
        )
        await sessions.append_turn(
            session_id="sess-1", run_id=run_id, lane_key="lane:1", lease_token=tok, compaction_epoch=0,
            role="assistant",
            content_json=json.dumps({
                "role": "assistant",
                "content": "Inspecting parser.py now.",
                "tool_calls": [{"id": "tc1", "name": "file", "arguments": json.dumps({"path": "parser.py"})}],
            }),
            taint_level=TaintLevel.TRUSTED_USER, prefix_hash="ph", now_ms=now_ms + 1,
        )
        summary = await recover_timeout_summary(db, run_id=run_id, reason="timeout")
        assert "[RECOVERY_SUMMARY reason=timeout run_id=run-timeout-1]" in summary
        assert "file" in summary
        assert "parser.py" in summary
        assert "Inspecting parser.py now." in summary
    finally:
        await db.close()


@NEEDS_BWRAP
async def test_run_agent_task_wave_c_worktree_reviewer_and_span_log(tmp_path: Path) -> None:
    repo = tmp_path / "repo_e2e"
    _init_git_repo(repo, {"app.py": "X = 1\n"})
    st_dir = tmp_path / "state_e2e"
    span_path = st_dir / "spans.jsonl"

    def _w(idx: int, _p: LlmCallPurpose, _tl: list[dict[str, Any]]) -> dict[str, Any]:
        if idx == 0:
            return {
                "content": "edit",
                "tool_calls": [{
                    "id": "tc1", "name": "file",
                    "arguments": {"op": "write_new", "path": "app.py", "content": "X = 7\n"},
                }],
            }
        return {"content": "updated X", "tool_calls": []}

    good_json = json.dumps({"verdict": "APPROVE", "summary": "good", "findings": []})
    rev_be = _ScriptedModel("rev-b", _static_reply(good_json))
    out = await run_agent_task(
        workspace=repo, prompt="Set X=7", state_dir=st_dir,
        model_backend=_ScriptedModel("work-a", _w), reviewer_model_backend=rev_be,
        stop_gate=False, max_review_rounds=1, use_worktree=True, enable_scout=True,
        span_log=span_path,
    )
    assert out["status"] == RunPhase.COMPLETED.value
    assert out["review_verdict"] == "APPROVE"
    assert (repo / "app.py").read_text(encoding="utf-8") == "X = 7\n"
    assert not list((st_dir / "worktrees").glob("*"))
    assert span_path.is_file()
    assert (span_path.stat().st_mode & 0o777) == 0o600
    spans = [json.loads(ln) for ln in span_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(spans) == 1 and spans[0]["name"] == "runner.task" and spans[0]["status"] == "OK"

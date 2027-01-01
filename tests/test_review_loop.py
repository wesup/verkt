"""Adversarial review loop and A/B replay benchmark tests."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from verkt.aci.primitives import AciPrimitives
from verkt.aci.schemas import core_tool_schemas
from verkt.aci.stop_gate import AstStopGate
from verkt.domain.models import (
    BoundaryFacts,
    CapabilityMatrix,
    IsolationState,
    LlmCallPurpose,
    LlmUsage,
    RunPhase,
    TaintLevel,
    VerktError,
)
from verkt.domain.security import ExecutionGrant
from verkt.kernel.engine import KernelEngine
from verkt.kernel.ports import KernelDeps, RunRequest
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
from verkt_plugins.review_loop import (
    _extract_json_object,
    capture_base_sha,
    collect_worktree_diff,
    execute_with_review,
    parse_review_verdict,
)
from verkt_plugins.runner import _RunnerContextAdapter, _RunnerToolAdapter, _workspace_hash

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_replay_bench() -> Any:
    spec = importlib.util.spec_from_file_location("replay_bench", _REPO_ROOT / "scripts" / "replay_bench.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["replay_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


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
    """In-process verified sandbox stub for deterministic KernelEngine review-loop tests."""

    def probe(self) -> BoundaryFacts:
        return BoundaryFacts(
            backend="bwrap",
            fs_isolation=IsolationState.VERIFIED,
            net_isolation=IsolationState.VERIFIED,
            pid_isolation=IsolationState.VERIFIED,
            env_sanitized=True,
            rlimits_applied=True,
            workspace_mode="rw_worktree",
        )

    def run(
        self,
        argv: Sequence[str],
        *,
        grant: ExecutionGrant,
        cwd: str,
        require_ro: bool = False,
        env_overrides: dict[str, str] | None = None,
    ) -> tuple[int, bytes, bytes, BoundaryFacts]:
        del grant, env_overrides
        proc = subprocess.run(list(argv), cwd=cwd, capture_output=True, timeout=15, check=False)
        facts = BoundaryFacts(
            backend="bwrap",
            fs_isolation=IsolationState.VERIFIED,
            net_isolation=IsolationState.VERIFIED,
            pid_isolation=IsolationState.VERIFIED,
            env_sanitized=True,
            rlimits_applied=True,
            workspace_mode="ro" if require_ro else "rw_worktree",
        )
        return proc.returncode, proc.stdout, proc.stderr, facts


class _ScriptedBackend:
    """Deterministic ModelBackend recording call purposes, prompts, and returning scripted turns."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self._cap = CapabilityMatrix(
            provider_id="scripted",
            model_id="scripted-v1",
            max_context_tokens=64_000,
            supports_tools=True,
            supports_prompt_cache=True,
            supports_strict_json=True,
            input_usd_per_1m=1.0,
            cached_input_usd_per_1m=0.5,
            output_usd_per_1m=2.0,
        )

    def capabilities(self) -> CapabilityMatrix:
        return self._cap

    async def complete(
        self,
        *,
        frozen_prefix: Sequence[dict[str, Any]],
        timeline: Sequence[dict[str, Any]],
        ephemeral_tail: Sequence[str] = (),
        tools: Sequence[dict[str, Any]] = (),
        purpose: LlmCallPurpose = LlmCallPurpose.MAIN_LOOP,
    ) -> tuple[dict[str, Any], LlmUsage]:
        idx = len(self.calls)
        self.calls.append(
            {
                "idx": idx,
                "purpose": purpose,
                "timeline": list(timeline),
                "ephemeral_tail": list(ephemeral_tail),
                "tools": list(tools),
                "frozen_prefix": list(frozen_prefix),
            }
        )
        msg = self._handler(idx, purpose, list(timeline))
        usage = LlmUsage(
            input_tokens=100,
            cached_input_tokens=0,
            cache_write_tokens=0,
            output_tokens=50,
            cost_usd=0.01,
            latency_ms=5,
        )
        return msg, usage


async def _make_engine(
    tmp_path: Path,
    ws: Path,
    backend: _ScriptedBackend,
    *,
    use_stop_gate: bool = True,
    taint_on_read: bool = False,
) -> tuple[KernelEngine, SqliteEngine, SqliteRunStore, ExecutionGrant, RunRequest]:
    st_dir = tmp_path / "state"
    st_dir.mkdir(parents=True, exist_ok=True)
    owner_secret = OwnerKeyStore(st_dir / "owner.key", forbidden_workspace=ws).load_or_create()
    db = SqliteEngine(st_dir / "verkt.db")
    await db.migrate()
    sessions = SqliteRunStore(db)
    sandbox = _StubSandbox()
    primitives = AciPrimitives(sandbox)  # type: ignore[arg-type]
    from verkt.aci.code_exec import CodeExecRunner
    from verkt.kernel.ports import ToolExecOutcome

    base_tools = _RunnerToolAdapter(primitives, CodeExecRunner(sandbox))  # type: ignore[arg-type]

    class _TaintingTools(_RunnerToolAdapter):
        async def execute(
            self,
            intent: Any,
            args: dict[str, Any],
            *,
            grant: ExecutionGrant,
            cwd: str,
            dispatch_subcall: Any = None,
        ) -> ToolExecOutcome:
            out = await super().execute(intent, args, grant=grant, cwd=cwd, dispatch_subcall=dispatch_subcall)
            if taint_on_read and intent.tool_name == "file" and args.get("op") == "read_range":
                return ToolExecOutcome(
                    out.exit_code, out.output, TaintLevel.UNTRUSTED_DATA, out.boundary_facts, out.duration_ms
                )
            return out

    tools_port = _TaintingTools(primitives, CodeExecRunner(sandbox)) if taint_on_read else base_tools  # type: ignore[arg-type]

    deps = KernelDeps(
        model=backend,
        pep=CorePolicyEnforcementPoint(owner_secret),
        sandbox=sandbox,  # type: ignore[arg-type]
        leases=SqliteLaneLeaseStore(db),
        intents=SqliteToolIntentStore(db),
        ledger=SqliteCostLedger(db),
        audit=SqliteSecurityAuditStore(db),
        sessions=sessions,
        tools=tools_port,
        context=_RunnerContextAdapter(SqliteArtifactStore(db, st_dir / "blobs")),
        stop_gate=AstStopGate() if use_stop_gate else None,
        ingress_sanitizer=sanitize_untrusted_input,
        workspace_hasher=_workspace_hash,
    )
    run_id = str(uuid.uuid4())
    grant = ExecutionGrant(
        grant_id=f"run-{run_id[:8]}",
        workspace_root=str(ws),
        ro_paths=(str(ws),),
        rw_paths=(str(ws),),
        allowed_tools=frozenset({"file", "shell", "search", "code_exec", "tool_search"}),
        allow_network=False,
        require_verified_sandbox=True,
    )
    req = RunRequest(
        session_id=f"sess-{run_id[:8]}",
        lane_key=f"lane:{ws}",
        prompt="Fix add() in app.py",
        grant=grant,
        run_id=run_id,
        worktree_path=str(ws) if use_stop_gate else None,
    )
    return KernelEngine(deps), db, sessions, grant, req


# ---------------------------------------------------------------------------
# 1. Verdict parser fail-closed & fenced JSON tests
# ---------------------------------------------------------------------------
def test_parse_review_verdict_strict_and_fenced() -> None:
    v_ok = parse_review_verdict('{"verdict": "APPROVE", "summary": "Looks solid", "findings": []}')
    assert v_ok.verdict == "APPROVE"
    assert v_ok.findings == ()
    assert v_ok.summary == "Looks solid"

    fenced = (
        "Here is my review:\n```json\n"
        '{"verdict": "REVISE", "summary": "Off-by-one", '
        '"findings": [{"severity": "high", "location": "app.py:2", "issue": "wrong op", "fix": "use +"}]}\n'
        "```\n"
    )
    v_rev = parse_review_verdict(fenced)
    assert v_rev.verdict == "REVISE"
    assert len(v_rev.findings) == 1
    assert v_rev.findings[0].severity == "high"
    assert v_rev.findings[0].location == "app.py:2"

    # Consistency invariants (fail-closed)
    with pytest.raises(VerktError, match="APPROVE verdict cannot include findings"):
        parse_review_verdict(
            json.dumps(
                {
                    "verdict": "APPROVE",
                    "summary": "bad",
                    "findings": [{"severity": "low", "location": "a.py:1", "issue": "x", "fix": "y"}],
                }
            )
        )

    with pytest.raises(VerktError, match="REVISE verdict requires at least one finding"):
        parse_review_verdict('{"verdict": "REVISE", "summary": "missing findings", "findings": []}')

    # Malformed / NaN / invalid severity / empty fields
    for bad in (
        "",
        "   ",
        "not json at all",
        '{"verdict": "MAYBE", "findings": []}',
        '{"verdict": "APPROVE", "findings": [], "score": NaN}',
        '{"verdict": "APPROVE", "findings": "none"}',
        '{"verdict": "REVISE", "findings": [{"severity": "critical", "location": "a:1", "issue": "i", "fix": "f"}]}',
        '{"verdict": "REVISE", "findings": [{"severity": "high", "location": "  ", "issue": "i", "fix": "f"}]}',
    ):
        with pytest.raises(VerktError, match="REVIEW_PARSE_ERROR"):
            parse_review_verdict(bad)


# ---------------------------------------------------------------------------
# 2. Worker -> RO Reviewer APPROVE (ro grant, rw_paths=(), budget aggregation)
# ---------------------------------------------------------------------------
async def test_review_loop_approve_enforces_ro_subagent_and_aggregates_budget(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "def add(a: int, b: int) -> int:\n    return a - b\n"})
    assert core_tool_schemas()

    def _handler(idx: int, purpose: LlmCallPurpose, timeline: list[dict[str, Any]]) -> dict[str, Any]:
        if purpose == LlmCallPurpose.MAIN_LOOP:
            if idx == 0:
                return {
                    "content": "Fixing app.py",
                    "tool_calls": [
                        {
                            "id": "tc_w1",
                            "name": "file",
                            "arguments": {
                                "op": "write_new",
                                "path": "app.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                            },
                        }
                    ],
                }
            return {"content": "Fixed add().", "tool_calls": []}

        assert purpose == LlmCallPurpose.SUBAGENT_RO
        tool_msgs = [m for m in timeline if m.get("role") == "tool"]
        if not tool_msgs:
            # Reviewer attempts a write — MUST be denied because subagent_ro has rw_paths=()!
            return {
                "content": "Trying illegal write in RO reviewer",
                "tool_calls": [
                    {
                        "id": "tc_r_write",
                        "name": "file",
                        "arguments": {"op": "write_new", "path": "app.py", "content": "# hacked\n"},
                    }
                ],
            }
        assert "DENIED" in str(tool_msgs[-1].get("content", "")) or "PEP" in str(tool_msgs[-1].get("content", ""))
        return {
            "content": json.dumps({"verdict": "APPROVE", "summary": "Correct fix.", "findings": []}),
            "tool_calls": [],
        }

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend, taint_on_read=True)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
        )
        assert res.phase == RunPhase.COMPLETED
        assert meta == {"review_rounds": 1, "review_verdict": "APPROVE", "review_findings": []}
        # File must NOT have been overwritten by RO reviewer
        assert "return a + b" in (ws / "app.py").read_text(encoding="utf-8")

        # Verify subagent_ro grant in DB has empty rw_paths
        rows = await db.run_read(lambda c: [dict(r) for r in c.execute("SELECT role, grant_json FROM runs").fetchall()])
        sub_rows = [r for r in rows if r["role"] == "subagent_ro"]
        assert len(sub_rows) == 1
        assert json.loads(str(sub_rows[0]["grant_json"]))["rw_paths"] == []

        # Budget aggregated across root Worker (2 calls) + RO Reviewer (2 calls) = 4 calls = 600 tokens, $0.04
        budget = await sessions.get_run_budget(req.run_id)
        assert budget is not None
        assert budget.tokens_spent == 600
        assert pytest.approx(budget.usd_spent, rel=1e-6) == 0.04
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Worker -> REVISE -> Worker fix (reverse taint + root_run_id) -> APPROVE
# ---------------------------------------------------------------------------
async def test_review_loop_revise_then_fix_propagates_taint_and_approves(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "def add(a: int, b: int) -> int:\n    return 0\n"})
    reviewer_round = 0
    worker_round = 0

    def _handler(_idx: int, purpose: LlmCallPurpose, timeline: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal reviewer_round, worker_round
        if purpose == LlmCallPurpose.MAIN_LOOP:
            tool_msgs = [m for m in timeline if m.get("role") == "tool"]
            if worker_round == 0:
                if not tool_msgs:
                    return {
                        "content": "Initial attempt",
                        "tool_calls": [
                            {
                                "id": "tc_w1",
                                "name": "file",
                                "arguments": {
                                    "op": "write_new",
                                    "path": "app.py",
                                    "content": "def add(a: int, b: int) -> int:\n    return a - b\n",
                                },
                            }
                        ],
                    }
                worker_round = 1
                return {"content": "Done initial", "tool_calls": []}

            # Fix round: verify reviewer finding is in prompt
            assert any("uses subtraction" in str(m.get("content", "")) for m in timeline if m.get("role") == "user")
            if len(tool_msgs) == 1:
                return {
                    "content": "Applying fix",
                    "tool_calls": [
                        {
                            "id": "tc_w2",
                            "name": "file",
                            "arguments": {
                                "op": "write_new",
                                "path": "app.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                            },
                        }
                    ],
                }
            return {"content": "Fixed subtraction bug.", "tool_calls": []}

        # RO reviewer
        tool_msgs = [m for m in timeline if m.get("role") == "tool"]
        if reviewer_round == 0:
            if not tool_msgs:
                # Read app.py -> escalates reviewer taint to UNTRUSTED_DATA!
                return {
                    "content": "Inspecting app.py",
                    "tool_calls": [
                        {
                            "id": "tc_r1",
                            "name": "file",
                            "arguments": {"op": "read_range", "path": "app.py", "start_line": 1, "end_line": 20},
                        }
                    ],
                }
            reviewer_round = 1
            return {
                "content": json.dumps(
                    {
                        "verdict": "REVISE",
                        "summary": "Subtraction instead of addition",
                        "findings": [
                            {
                                "severity": "high",
                                "location": "app.py:2",
                                "issue": "uses subtraction instead of addition",
                                "fix": "change a - b to a + b",
                            }
                        ],
                    }
                ),
                "tool_calls": [],
            }

        return {
            "content": json.dumps({"verdict": "APPROVE", "summary": "Fixed.", "findings": []}),
            "tool_calls": [],
        }

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend, taint_on_read=True)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
        )
        assert res.phase == RunPhase.COMPLETED
        assert meta == {"review_rounds": 2, "review_verdict": "APPROVE", "review_findings": []}
        assert res.taint_level == TaintLevel.UNTRUSTED_DATA
        assert "return a + b" in (ws / "app.py").read_text(encoding="utf-8")

        rows = await db.run_read(
            lambda c: [
                dict(r)
                for r in c.execute(
                    "SELECT run_id, root_run_id, parent_run_id, session_id, role, taint_level "
                    "FROM runs ORDER BY started_at_ms ASC, rowid ASC"
                ).fetchall()
            ]
        )
        assert len(rows) == 4  # worker1, rev1, worker2, rev2
        assert all(r["root_run_id"] == req.run_id for r in rows)
        worker_fix = rows[2]
        assert worker_fix["role"] == "primary"
        assert worker_fix["session_id"] == req.session_id
        assert worker_fix["parent_run_id"] == req.run_id
        assert worker_fix["taint_level"] == TaintLevel.UNTRUSTED_DATA.value

        budget = await sessions.get_run_budget(req.run_id)
        assert budget is not None
        assert budget.tokens_spent == len(backend.calls) * 150
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 4. Worker git commit does NOT bypass diff collection + redaction + symlink guard
# ---------------------------------------------------------------------------
async def test_git_commit_does_not_bypass_diff_collection(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    _init_git_repo(ws, {"mod.py": "VAL = 1\n"})
    base_sha = await capture_base_sha(ws)
    assert base_sha is not None

    # Worker edits AND commits the change!
    fake_api_key = "sk-" + "proj-" + "1234567890abcdefghij123456"
    (ws / "mod.py").write_text(f"VAL = 2\nAPI_KEY = '{fake_api_key}'\n", encoding="utf-8")
    git = shutil.which("git") or "/usr/bin/git"
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "W",
        "GIT_AUTHOR_EMAIL": "w@verkt.local",
        "GIT_COMMITTER_NAME": "W",
        "GIT_COMMITTER_EMAIL": "w@verkt.local",
    }
    subprocess.run([git, "add", "mod.py"], cwd=str(ws), env=env, check=True, timeout=15)
    subprocess.run([git, "commit", "-q", "-m", "worker commit"], cwd=str(ws), env=env, check=True, timeout=15)

    # Also add an untracked regular file and an untracked symlink pointing outside
    (ws / "extra.py").write_text("EXTRA = 42\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("OUTSIDE_SECRET_CONTENT\n", encoding="utf-8")
    (ws / "escape_link.txt").symlink_to(outside)

    diff = await collect_worktree_diff(ws, base_sha)
    assert "+VAL = 2" in diff
    assert "[REDACTED]" in diff
    assert fake_api_key not in diff
    assert "EXTRA = 42" in diff
    assert "OUTSIDE_SECRET_CONTENT" not in diff


# ---------------------------------------------------------------------------
# 5. Exhausted max_review_rounds -> FAILED + REVIEW_REJECTED
# ---------------------------------------------------------------------------
async def test_review_loop_exhausted_rounds_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "X = 1\n"})

    def _handler(idx: int, purpose: LlmCallPurpose, _timeline: list[dict[str, Any]]) -> dict[str, Any]:
        if purpose == LlmCallPurpose.MAIN_LOOP:
            if idx == 0:
                return {
                    "content": "Edit",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "name": "file",
                            "arguments": {"op": "write_new", "path": "app.py", "content": "X = 2\n"},
                        }
                    ],
                }
            return {"content": "Done", "tool_calls": []}
        return {
            "content": json.dumps(
                {
                    "verdict": "REVISE",
                    "summary": "Still wrong",
                    "findings": [
                        {"severity": "high", "location": "app.py:1", "issue": "bad value", "fix": "set X = 3"}
                    ],
                }
            ),
            "tool_calls": [],
        }

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend, taint_on_read=True)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=1, readonly=False
        )
        assert res.phase == RunPhase.FAILED
        assert res.error_code == "REVIEW_REJECTED"
        assert meta["review_rounds"] == 1
        assert meta["review_verdict"] == "REVISE"
        assert len(meta["review_findings"]) == 1
        assert meta["review_findings"][0]["location"] == "app.py:1"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 6. Reviewer failure / unparseable / inconsistent verdict -> fail-closed FAILED
# ---------------------------------------------------------------------------
async def test_review_loop_reviewer_crash_and_bad_verdict_fail_closed(tmp_path: Path) -> None:
    cases = (
        ("crash", "REVIEW_FAILED"),
        ("garbage", "REVIEW_PARSE_ERROR"),
        ("inconsistent", "REVIEW_PARSE_ERROR"),
    )
    for mode, expected_code in cases:
        case_dir = tmp_path / mode
        ws = case_dir / "ws"
        _init_git_repo(ws, {"app.py": "X = 1\n"})

        def _handler(
            idx: int,
            purpose: LlmCallPurpose,
            _timeline: list[dict[str, Any]],
            *,
            _mode: str = mode,
        ) -> dict[str, Any]:
            if purpose == LlmCallPurpose.MAIN_LOOP:
                if idx == 0:
                    return {
                        "content": "Edit",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "name": "file",
                                "arguments": {"op": "write_new", "path": "app.py", "content": "X = 9\n"},
                            }
                        ],
                    }
                return {"content": "Done", "tool_calls": []}
            if _mode == "crash":
                raise RuntimeError("backend boom")
            if _mode == "garbage":
                return {"content": "Not JSON at all", "tool_calls": []}
            return {
                "content": json.dumps(
                    {
                        "verdict": "APPROVE",
                        "summary": "contradiction",
                        "findings": [{"severity": "low", "location": "app.py:1", "issue": "x", "fix": "y"}],
                    }
                ),
                "tool_calls": [],
            }

        backend = _ScriptedBackend(_handler)
        engine, db, sessions, _grant, req = await _make_engine(case_dir, ws, backend)
        try:
            res, meta = await execute_with_review(
                engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
            )
            assert res.phase == RunPhase.FAILED
            assert res.error_code == expected_code
            assert meta["review_rounds"] == 1
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 7. Empty diff or readonly -> SKIPPED with 0 reviewer calls
# ---------------------------------------------------------------------------
async def test_review_loop_skips_on_empty_diff_and_readonly(tmp_path: Path) -> None:
    for case_name, readonly in (("empty_diff", False), ("readonly", True)):
        case_dir = tmp_path / case_name
        ws = case_dir / "ws"
        _init_git_repo(ws, {"app.py": "X = 1\n"})

        backend = _ScriptedBackend(lambda _i, _p, _t: {"content": "No changes needed.", "tool_calls": []})
        engine, db, sessions, _grant, req = await _make_engine(case_dir, ws, backend)
        try:
            res, meta = await execute_with_review(
                engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=readonly
            )
            assert res.phase == RunPhase.COMPLETED
            assert meta == {"review_rounds": 0, "review_verdict": "SKIPPED", "review_findings": []}
            assert all(c["purpose"] == LlmCallPurpose.MAIN_LOOP for c in backend.calls)
        finally:
            await db.close()


# ---------------------------------------------------------------------------
# 8. scripts/replay_bench.py unit test (zero-git-leakage + hidden tests + reports)
# ---------------------------------------------------------------------------
async def test_replay_bench_isolated_workspace_hidden_tests_and_reports(tmp_path: Path) -> None:
    rb = _load_replay_bench()
    manifest = rb.build_demo_manifest(tmp_path / "demo_src")

    # Add a fake multi-commit git history to the source demo_repo to verify ZERO git leakage!
    src_repo = Path(manifest["tasks"][0]["repo_dir"])
    _init_git_repo(src_repo, {"extra_hist.txt": "secret commit 1\n"})
    git = shutil.which("git") or "/usr/bin/git"
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Orig",
        "GIT_AUTHOR_EMAIL": "orig@verkt.local",
        "GIT_COMMITTER_NAME": "Orig",
        "GIT_COMMITTER_EMAIL": "orig@verkt.local",
    }
    (src_repo / "extra_hist.txt").write_text("secret commit 2\n", encoding="utf-8")
    subprocess.run([git, "add", "extra_hist.txt"], cwd=str(src_repo), env=env, check=True, timeout=15)
    subprocess.run([git, "commit", "-q", "-m", "secret history"], cwd=str(src_repo), env=env, check=True, timeout=15)

    observed_workspaces: list[dict[str, Any]] = []

    async def _fake_runner(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["workspace"])
        state_dir = Path(kwargs["state_dir"])
        assert not state_dir.is_relative_to(ws)
        # Removed files MUST be gone before agent starts
        assert not (ws / "slugify.py").exists()
        assert not (ws / "tests" / "test_smoke.py").exists()
        # Hidden test MUST NOT exist before agent finishes
        assert not (ws / "tests" / "test_slugify_hidden.py").exists()
        # Fresh single-commit git repo (zero git history leakage!)
        cnt = subprocess.run(
            [git, "rev-list", "--count", "HEAD"], cwd=str(ws), capture_output=True, text=True, check=True
        )
        log = subprocess.run([git, "log", "--oneline"], cwd=str(ws), capture_output=True, text=True, check=True)
        observed_workspaces.append({"commits": int(cnt.stdout.strip()), "log": log.stdout.strip()})

        max_rounds = int(kwargs.get("max_review_rounds", 0))
        if max_rounds == 0:
            # Baseline writes buggy implementation that fails hidden TypeError edge case
            (ws / "slugify.py").write_text(
                "import re\n"
                "def slugify(text: str) -> str:\n"
                "    return re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-')\n",
                encoding="utf-8",
            )
            return {
                "status": "COMPLETED",
                "total_tokens": 500,
                "cost_usd": 0.01,
                "stop_gate_passed": True,
                "review_rounds": 0,
                "review_verdict": "SKIPPED",
                "error_code": None,
            }
        # Reviewed profile writes clean implementation passing all hidden tests
        (ws / "slugify.py").write_text(
            "import re\n"
            "def slugify(text: str) -> str:\n"
            "    if not isinstance(text, str):\n"
            "        raise TypeError('text must be str')\n"
            "    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')\n",
            encoding="utf-8",
        )
        return {
            "status": "COMPLETED",
            "total_tokens": 900,
            "cost_usd": 0.02,
            "stop_gate_passed": True,
            "review_rounds": 1,
            "review_verdict": "APPROVE",
            "error_code": None,
        }

    results = await rb.run_benchmark(manifest, runner_fn=_fake_runner)
    assert len(results) == 2
    assert all(w["commits"] == 1 and "secret history" not in w["log"] for w in observed_workspaces)

    by_profile = {r["profile"]: r for r in results}
    assert by_profile["baseline"]["hidden_tests_passed"] is False
    assert by_profile["baseline"]["review_verdict"] == "SKIPPED"
    assert by_profile["reviewed"]["hidden_tests_passed"] is True
    assert by_profile["reviewed"]["review_verdict"] == "APPROVE"
    assert by_profile["reviewed"]["review_rounds"] == 1

    md = rb.render_markdown_table(results)
    assert "| demo_slugify | baseline |" in md
    assert "| demo_slugify | reviewed |" in md
    assert "| PASS |" in md
    assert "APPROVE (1)" in md


# ---------------------------------------------------------------------------
# 9. Regression (a): round-2 empty diff after REVISE fails closed (REVIEW_REJECTED)
# ---------------------------------------------------------------------------
async def test_review_loop_round2_empty_diff_after_revise_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "X = 1\n"})
    worker_round = 0

    def _handler(_idx: int, purpose: LlmCallPurpose, timeline: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal worker_round
        if purpose == LlmCallPurpose.MAIN_LOOP:
            tool_msgs = [m for m in timeline if m.get("role") == "tool"]
            if worker_round == 0:
                if not tool_msgs:
                    return {
                        "content": "Initial edit",
                        "tool_calls": [
                            {
                                "id": "tc_w1",
                                "name": "file",
                                "arguments": {"op": "write_new", "path": "app.py", "content": "X = 2\n"},
                            }
                        ],
                    }
                worker_round = 1
                return {"content": "Done initial", "tool_calls": []}

            # Fix round: worker reverts app.py back to baseline (empty diff!)
            if len(tool_msgs) == 1:
                return {
                    "content": "Reverting back to baseline",
                    "tool_calls": [
                        {
                            "id": "tc_w2",
                            "name": "file",
                            "arguments": {"op": "write_new", "path": "app.py", "content": "X = 1\n"},
                        }
                    ],
                }
            return {"content": "Reverted changes.", "tool_calls": []}

        return {
            "content": json.dumps(
                {
                    "verdict": "REVISE",
                    "summary": "Wrong value",
                    "findings": [
                        {"severity": "high", "location": "app.py:1", "issue": "X should be 3", "fix": "set X = 3"}
                    ],
                }
            ),
            "tool_calls": [],
        }

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
        )
        assert res.phase == RunPhase.FAILED
        assert res.error_code == "REVIEW_REJECTED"
        assert "reverted all changes" in (res.error_detail or "")
        assert meta["review_verdict"] == "REVISE"
        assert meta["review_rounds"] == 1
        assert len(meta["review_findings"]) == 1
        assert meta["review_findings"][0]["location"] == "app.py:1"

        run_row = await db.run_read(
            lambda c: dict(c.execute("SELECT phase, error_code FROM runs WHERE run_id = ?", (res.run_id,)).fetchone())
        )
        assert run_row == {"phase": RunPhase.FAILED.value, "error_code": "REVIEW_REJECTED"}
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 10. Regression (b): collect_worktree_diff error -> FAILED (REVIEW_DIFF_ERROR) + budget preserved
# ---------------------------------------------------------------------------
async def test_collect_worktree_diff_ls_files_error_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    _init_git_repo(ws, {"app.py": "X = 1\n"})
    base_sha = await capture_base_sha(ws)
    assert base_sha is not None

    real_git = shutil.which("git") or "/usr/bin/git"
    fake_git = tmp_path / "fake_git.sh"
    fake_git.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "ls-files" ]; then\n'
        "  echo 'ls-files boom' >&2\n"
        "  exit 128\n"
        "fi\n"
        f'exec {real_git} "$@"\n',
        encoding="utf-8",
    )
    fake_git.chmod(0o755)
    monkeypatch.setattr("verkt_plugins.review_loop._git_bin", lambda: str(fake_git))

    with pytest.raises(VerktError, match="git ls-files exited with 128"):
        await collect_worktree_diff(ws, base_sha)


async def test_review_loop_diff_error_marks_failed_and_preserves_budget(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "X = 1\n"})

    def _handler(idx: int, purpose: LlmCallPurpose, _timeline: list[dict[str, Any]]) -> dict[str, Any]:
        assert purpose == LlmCallPurpose.MAIN_LOOP
        if idx == 0:
            # Worker corrupts git metadata so post-worker collect_worktree_diff fails
            shutil.rmtree(ws / ".git")
            return {
                "content": "Edit",
                "tool_calls": [
                    {
                        "id": "tc1",
                        "name": "file",
                        "arguments": {"op": "write_new", "path": "app.py", "content": "X = 2\n"},
                    }
                ],
            }
        return {"content": "Done", "tool_calls": []}

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend, use_stop_gate=False)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
        )
        assert res.phase == RunPhase.FAILED
        assert res.error_code == "REVIEW_DIFF_ERROR"
        assert meta == {"review_rounds": 0, "review_verdict": "FAILED", "review_findings": []}

        run_row = await db.run_read(
            lambda c: dict(c.execute("SELECT phase, error_code FROM runs WHERE run_id = ?", (res.run_id,)).fetchone())
        )
        assert run_row == {"phase": RunPhase.FAILED.value, "error_code": "REVIEW_DIFF_ERROR"}

        budget = await sessions.get_run_budget(req.run_id)
        assert budget is not None
        assert budget.tokens_spent == len(backend.calls) * 150
        assert budget.tokens_spent > 0
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 11. Regression (c): _extract_json_object fails fast (< 50ms) on 50KB adversarial input
# ---------------------------------------------------------------------------
def test_extract_json_object_adversarial_bounded_latency() -> None:
    for payload in ('{"a":' * 5000, "{" * 50_000):
        t0 = time.perf_counter()
        with pytest.raises(VerktError, match="REVIEW_PARSE_ERROR"):
            _extract_json_object(payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"Adversarial JSON scan too slow: {elapsed_ms:.2f}ms"


# ---------------------------------------------------------------------------
# 12. Regression (d): replay_bench input validation, symlink safety, and temp cleanup
# ---------------------------------------------------------------------------
async def test_replay_bench_validation_symlink_safety_and_cleanup(tmp_path: Path) -> None:
    rb = _load_replay_bench()
    repo_dir = tmp_path / "src_repo"
    repo_dir.mkdir()
    (repo_dir / "keep.txt").write_text("KEEP_ME\n", encoding="utf-8")
    (repo_dir / "internal_link.txt").symlink_to("keep.txt")

    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("OUTSIDE\n", encoding="utf-8")

    hidden_src = tmp_path / "hidden.py"
    hidden_src.write_text("OK = True\n", encoding="utf-8")

    async def _noop_runner(**kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {
            "status": "COMPLETED",
            "total_tokens": 10,
            "cost_usd": 0.0,
            "stop_gate_passed": True,
            "review_rounds": 0,
            "review_verdict": "SKIPPED",
            "error_code": None,
        }

    # 1. Unsafe task_id rejected before mkdtemp
    bad_task_manifest = {
        "profiles": {"baseline": {"backend": "openai", "max_review_rounds": 0, "timeout_sec": 30}},
        "tasks": [{"id": "../evil", "repo_dir": str(repo_dir), "prompt": "hi", "test_cmd": [sys.executable, "-c", ""]}],
    }
    with pytest.raises(ValueError, match="task_id"):
        await rb.run_benchmark(bad_task_manifest, runner_fn=_noop_runner)

    safe_task = {"id": "safe_task", "repo_dir": str(repo_dir), "prompt": "hi", "test_cmd": [sys.executable, "-c", ""]}

    # 2. Unsafe profile_name rejected
    bad_profile_manifest = {
        "profiles": {"../evil": {"backend": "openai", "max_review_rounds": 0, "timeout_sec": 30}},
        "tasks": [safe_task],
    }
    with pytest.raises(ValueError, match="profile_name"):
        await rb.run_benchmark(bad_profile_manifest, runner_fn=_noop_runner)

    # 3. Bool rejected for max_review_rounds and timeout_sec
    for bad_prof in (
        {"backend": "openai", "max_review_rounds": True, "timeout_sec": 30},
        {"backend": "openai", "max_review_rounds": 0, "timeout_sec": False},
    ):
        bool_manifest = {
            "profiles": {"baseline": bad_prof},
            "tasks": [safe_task],
        }
        with pytest.raises(ValueError):
            await rb.run_benchmark(bool_manifest, runner_fn=_noop_runner)

    # 4. Path traversal in remove_files and hidden_files rejected
    traversal_remove = {
        "profiles": {"baseline": {"backend": "openai", "max_review_rounds": 0, "timeout_sec": 30}},
        "tasks": [
            {
                "id": "safe_rm",
                "repo_dir": str(repo_dir),
                "remove_files": ["../outside.txt"],
                "prompt": "hi",
                "test_cmd": [sys.executable, "-c", ""],
            }
        ],
    }
    with pytest.raises(ValueError):
        await rb.run_benchmark(traversal_remove, runner_fn=_noop_runner)

    traversal_hidden = {
        "profiles": {"baseline": {"backend": "openai", "max_review_rounds": 0, "timeout_sec": 30}},
        "tasks": [
            {
                "id": "safe_hid",
                "repo_dir": str(repo_dir),
                "hidden_files": [{"src": str(hidden_src), "dst": "../escape.py"}],
                "prompt": "hi",
                "test_cmd": [sys.executable, "-c", ""],
            }
        ],
    }
    with pytest.raises(ValueError):
        await rb.run_benchmark(traversal_hidden, runner_fn=_noop_runner)

    # 5. Internal symlink in remove_files unlinks symlink itself without deleting target, and cleans up temp dir
    seen_tmp_roots: list[Path] = []

    async def _check_symlink_runner(**kwargs: Any) -> dict[str, Any]:
        ws = Path(kwargs["workspace"])
        seen_tmp_roots.append(ws.parent)
        assert not (ws / "internal_link.txt").exists()
        assert not (ws / "internal_link.txt").is_symlink()
        assert (ws / "keep.txt").read_text(encoding="utf-8") == "KEEP_ME\n"
        return await _noop_runner(**kwargs)

    symlink_manifest = {
        "profiles": {"baseline": {"backend": "openai", "max_review_rounds": 0, "timeout_sec": 30}},
        "tasks": [
            {
                "id": "safe_symlink",
                "repo_dir": str(repo_dir),
                "remove_files": ["internal_link.txt"],
                "prompt": "hi",
                "test_cmd": [sys.executable, "-c", "pass"],
            }
        ],
    }
    res = await rb.run_benchmark(symlink_manifest, keep_tmp=False, runner_fn=_check_symlink_runner)
    assert len(res) == 1
    assert res[0]["hidden_tests_passed"] is True
    assert len(seen_tmp_roots) == 1
    assert not seen_tmp_roots[0].exists()


def test_runner_build_grant_scales_budget_with_review_rounds(tmp_path: Path) -> None:
    from verkt_plugins.runner import _build_grant

    g0 = _build_grant("run-0", tmp_path, readonly=False, enable_host_ops=False, allow_network=False)
    g2 = _build_grant(
        "run-2", tmp_path, readonly=False, enable_host_ops=False, allow_network=False, max_review_rounds=2,
    )
    assert g0.budget_tokens_limit == 250_000
    assert g0.budget_usd_limit == 1.0
    assert g2.budget_tokens_limit == 750_000
    assert g2.budget_usd_limit == 3.0


def test_parse_review_verdict_rejects_duplicate_json_keys() -> None:
    with pytest.raises(VerktError, match="REVIEW_PARSE_ERROR"):
        parse_review_verdict('{"verdict": "REVISE", "verdict": "APPROVE", "summary": "ok", "findings": []}')

    # Duplicate key in verdict JSON preceded by a benign non-verdict JSON object MUST still fail closed
    prose_with_dup = (
        'Checked helper response {"ok": true}.\n'
        '{"verdict": "REVISE", "verdict": "APPROVE", "summary": "ok", "findings": []}'
    )
    with pytest.raises(VerktError, match="REVIEW_PARSE_ERROR"):
        parse_review_verdict(prose_with_dup)


def test_parse_review_verdict_prefers_last_verdict_dict_over_earlier_prose_json() -> None:
    prose = (
        'I inspected the endpoint which returns {"ok": true, "count": 3}.\n'
        'An example payload was ```json\n{"status": "draft"}\n```\n'
        "Here is my final verdict:\n"
        '{"verdict": "APPROVE", "summary": "All edge cases handled.", "findings": []}\n'
        'Trailing note: {"meta": "ignored"}'
    )
    parsed = parse_review_verdict(prose)
    assert parsed.verdict == "APPROVE"
    assert parsed.summary == "All edge cases handled."
    assert parsed.findings == ()


async def test_review_loop_format_retry_succeeds_after_prose_first_attempt(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "def add(a: int, b: int) -> int:\n    return a - b\n"})
    reviewer_calls = 0

    def _handler(idx: int, purpose: LlmCallPurpose, timeline: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal reviewer_calls
        if purpose == LlmCallPurpose.MAIN_LOOP:
            if idx == 0:
                return {
                    "content": "Fixing app.py",
                    "tool_calls": [
                        {
                            "id": "tc_w1",
                            "name": "file",
                            "arguments": {
                                "op": "write_new",
                                "path": "app.py",
                                "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                            },
                        }
                    ],
                }
            return {"content": "Fixed add().", "tool_calls": []}

        assert purpose == LlmCallPurpose.SUBAGENT_RO
        reviewer_calls += 1
        if reviewer_calls == 1:
            return {"content": "Looks completely fine to me, I approve the change.", "tool_calls": []}
        # Second call MUST be the format-retry receiving the prior prose snippet
        assert any("I approve the change." in str(m.get("content", "")) for m in timeline if m.get("role") == "user")
        return {
            "content": json.dumps({"verdict": "APPROVE", "summary": "Verified fix.", "findings": []}),
            "tool_calls": [],
        }

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
        )
        assert res.phase == RunPhase.COMPLETED
        assert meta == {"review_rounds": 1, "review_verdict": "APPROVE", "review_findings": []}
        assert reviewer_calls == 2

        # Verify format-retry subagent has minimal RO tool grant and zero rw_paths
        rows = await db.run_read(
            lambda c: [
                dict(r)
                for r in c.execute(
                    "SELECT role, grant_json FROM runs WHERE role = 'subagent_ro' ORDER BY started_at_ms ASC, rowid ASC"
                ).fetchall()
            ]
        )
        assert len(rows) == 2
        retry_grant = json.loads(str(rows[1]["grant_json"]))
        assert retry_grant["allowed_tools"] == ["search"]
        assert retry_grant["rw_paths"] == []
    finally:
        await db.close()


async def test_review_loop_format_retry_both_prose_fails_closed(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws, {"app.py": "X = 1\n"})
    reviewer_calls = 0

    def _handler(idx: int, purpose: LlmCallPurpose, _timeline: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal reviewer_calls
        if purpose == LlmCallPurpose.MAIN_LOOP:
            if idx == 0:
                return {
                    "content": "Edit",
                    "tool_calls": [
                        {
                            "id": "tc1",
                            "name": "file",
                            "arguments": {"op": "write_new", "path": "app.py", "content": "X = 2\n"},
                        }
                    ],
                }
            return {"content": "Done", "tool_calls": []}

        assert purpose == LlmCallPurpose.SUBAGENT_RO
        reviewer_calls += 1
        return {"content": f"Still plain prose attempt {reviewer_calls}, no JSON.", "tool_calls": []}

    backend = _ScriptedBackend(_handler)
    engine, db, sessions, _grant, req = await _make_engine(tmp_path, ws, backend)
    try:
        res, meta = await execute_with_review(
            engine, req, ws=ws, sessions=sessions, max_review_rounds=2, readonly=False
        )
        assert res.phase == RunPhase.FAILED
        assert res.error_code == "REVIEW_PARSE_ERROR"
        assert meta == {"review_rounds": 1, "review_verdict": "PARSE_ERROR", "review_findings": []}
        assert reviewer_calls == 2
    finally:
        await db.close()

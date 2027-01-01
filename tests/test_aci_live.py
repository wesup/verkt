"""LIVE ACI tests: schemas, AciPrimitives, RO code_exec UDS RPC + PEP, and AstStopGate."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from verkt.aci import (
    AciPrimitives,
    AstStopGate,
    CallPluginToolArgs,
    CodeExecRunner,
    FileArgs,
    SearchArgs,
    ShellArgs,
    ToolSearchArgs,
    classify_tool_call,
    core_tool_schemas,
)
from verkt.domain import (
    ExecutionGrant,
    ResourceLimits,
    RiskTier,
    StopGateVerifier,
    TaintLevel,
    ToolIntent,
)
from verkt.sandbox import BubblewrapSandbox
from verkt.security import CorePolicyEnforcementPoint

NEEDS_BWRAP = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("bwrap") is None,
    reason="Linux bwrap required",
)


def _git(repo: Path, *args: str) -> None:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Verkt Test",
        "GIT_AUTHOR_EMAIL": "test@verkt.local",
        "GIT_COMMITTER_NAME": "Verkt Test",
        "GIT_COMMITTER_EMAIL": "test@verkt.local",
    }
    res = subprocess.run(["git", *args], cwd=str(repo), env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"git {args} failed: {res.stderr}"


def test_core_tool_schemas_deterministic_and_compact() -> None:
    s1 = core_tool_schemas()
    s2 = core_tool_schemas()
    c1 = json.dumps(s1, sort_keys=True, separators=(",", ":"))
    c2 = json.dumps(s2, sort_keys=True, separators=(",", ":"))
    assert c1 == c2
    names = [item["name"] for item in s1]
    assert names == ["shell", "file", "search", "code_exec", "tool_search", "call_plugin_tool", "artifact_read"]
    # Conservative token bound (<= 1200 tokens at ~3.5 chars/token)
    assert len(c1) <= 1200 * 3.5


def test_schema_validation_and_classify_tool_call(tmp_path: Path) -> None:
    ws = str(tmp_path)
    # Fail-closed on extra fields, bool-as-int, NUL bytes, empty strings
    with pytest.raises(ValidationError):
        ShellArgs.model_validate({"cmd": "echo ok", "unknown": 1})
    with pytest.raises(ValidationError):
        FileArgs.model_validate({"op": "read_range", "path": "a.py", "start_line": True})
    with pytest.raises(ValidationError):
        SearchArgs.model_validate({"pattern": "foo", "max_results": True})
    with pytest.raises(ValidationError):
        ToolSearchArgs.model_validate({"query": "   "})
    with pytest.raises(ValidationError):
        ShellArgs.model_validate({"cmd": "echo\x00bad"})

    tier, paths = classify_tool_call("file", {"op": "read_range", "path": "sub/a.py"}, ws)
    assert tier == RiskTier.RO and paths == (str((tmp_path / "sub/a.py").resolve()),)

    tier, paths = classify_tool_call("file", {"op": "write_new", "path": "sub/b.py", "content": "x"}, ws)
    assert tier == RiskTier.RW_WORKTREE and paths == (str((tmp_path / "sub/b.py").resolve()),)

    assert classify_tool_call("shell", {"cmd": "ls"}, ws) == (RiskTier.RO, ())
    assert classify_tool_call("shell", {"cmd": "touch x", "readonly": False}, ws) == (RiskTier.RW_WORKTREE, ())
    assert classify_tool_call("search", {"pattern": "hi", "path": "."}, ws)[0] == RiskTier.RO
    assert classify_tool_call("code_exec", {"code": "print(1)"}, ws) == (RiskTier.RO, ())
    assert classify_tool_call("tool_search", {"query": "git"}, ws) == (RiskTier.RO, ())

    # call_plugin_tool NEVER trusts LLM args={"readonly": True}; fail-closed TIER3_EXTERNAL unless catalog specifies
    assert classify_tool_call("call_plugin_tool", {"plugin_id": "p1", "tool_name": "act"}, ws) == (
        RiskTier.TIER3_EXTERNAL,
        (),
    )
    assert classify_tool_call(
        "call_plugin_tool", {"plugin_id": "p1", "tool_name": "act", "args": {"readonly": True}}, ws
    ) == (RiskTier.TIER3_EXTERNAL, ())
    cat = [
        {"plugin_id": "p1", "tool_name": "get", "readonly": True},
        {"plugin_id": "p1", "tool_name": "ro_tier", "risk_tier": "RO"},
        {"plugin_id": "p1", "tool_name": "rw_tier", "risk_tier": "RW_WORKTREE"},
        {"plugin_id": "p1", "tool_name": "ext_tier", "risk_tier": "TIER3_EXTERNAL"},
        {"plugin_id": "p1", "tool_name": "bad_tier", "risk_tier": "BOGUS"},
    ]
    assert classify_tool_call("call_plugin_tool", {"plugin_id": "p1", "tool_name": "get"}, ws, plugin_catalog=cat) == (
        RiskTier.RO,
        (),
    )
    assert classify_tool_call(
        "call_plugin_tool", {"plugin_id": "p1", "tool_name": "ro_tier"}, ws, plugin_catalog=cat
    ) == (RiskTier.RO, ())
    assert classify_tool_call(
        "call_plugin_tool", {"plugin_id": "p1", "tool_name": "rw_tier", "args": {"readonly": True}}, ws,
        plugin_catalog=cat,
    ) == (RiskTier.RW_WORKTREE, ())
    assert classify_tool_call(
        "call_plugin_tool", {"plugin_id": "p1", "tool_name": "bad_tier", "args": {"readonly": True}}, ws,
        plugin_catalog=cat,
    ) == (RiskTier.TIER3_EXTERNAL, ())

    # Finding #1 regression: args={"readonly": True} against TIER3_EXTERNAL catalog entry MUST return TIER3_EXTERNAL
    # and PEP MUST deny without OwnerMandate
    t3_args = {"plugin_id": "p1", "tool_name": "ext_tier", "args": {"readonly": True}}
    t3_tier, t3_paths = classify_tool_call("call_plugin_tool", t3_args, ws, plugin_catalog=cat)
    assert t3_tier == RiskTier.TIER3_EXTERNAL and t3_paths == ()
    pep = CorePolicyEnforcementPoint(owner_secret=b"0123456789abcdef0123456789abcdef")
    grant = ExecutionGrant(
        grant_id="g-t3", workspace_root=ws, ro_paths=(ws,), rw_paths=(ws,),
        allowed_tools=frozenset({"call_plugin_tool"}),
    )
    t3_intent = ToolIntent(
        intent_id="int-t3", run_id="r1", step_idx=1, tool_call_id="tc-t3",
        tool_name="call_plugin_tool", args_canonical_json=json.dumps(t3_args, sort_keys=True),
        risk_tier=t3_tier, taint_at_call=TaintLevel.TRUSTED_USER, target_paths=t3_paths,
    )
    dec = pep.authorize(t3_intent, grant=grant, current_taint=TaintLevel.TRUSTED_USER)
    assert not dec.allowed and "mandate" in dec.reason.lower()


@NEEDS_BWRAP
async def test_aci_primitives_live_bwrap(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET")
    (ws / "link_out.txt").symlink_to(outside)

    sb = BubblewrapSandbox()
    catalog = [
        {"plugin_id": "gh", "tool_name": "list_prs", "description": "List GitHub pull requests", "readonly": True},
        {"plugin_id": "slack", "tool_name": "post", "description": "Post Slack message"},
    ]

    async def invoker(pid: str, tname: str, args: dict[str, Any]) -> tuple[int, str]:
        return 0, f"{pid}.{tname}({args.get('q', '')})"

    aci = AciPrimitives(sb, plugin_catalog=catalog, plugin_invoker=invoker)
    grant = ExecutionGrant(
        grant_id="g-aci",
        workspace_root=str(ws),
        ro_paths=(str(ws),),
        rw_paths=(str(ws),),
        allowed_tools=frozenset({"shell", "file", "search", "tool_search", "call_plugin_tool"}),
        limits=ResourceLimits(wall_timeout_sec=10, max_output_bytes=8192),
    )

    # Shell RO blocks write; RW allows write
    ro_res = aci.execute_shell(
        ShellArgs(cmd="touch blocked.txt", readonly=True), grant=grant, cwd=str(ws), require_ro=True
    )
    assert ro_res.exit_code != 0 and not (ws / "blocked.txt").exists()
    assert ro_res.boundary_facts.satisfies_strict(allow_network=False, require_ro=True)

    rw_res = aci.execute_shell(
        ShellArgs(cmd="echo hi > ok.txt && cat ok.txt", readonly=False),
        grant=grant, cwd=str(ws), require_ro=False,
    )
    assert rw_res.exit_code == 0 and "hi" in rw_res.output and (ws / "ok.txt").read_text().strip() == "hi"

    # File write_new, read_range, edit_patch + traversal/symlink blocked
    w_res = aci.execute_file(
        FileArgs(op="write_new", path="notes.txt", content="L1\nL2\nL3\n"),
        grant=grant, workspace_root=str(ws),
    )
    assert w_res.exit_code == 0
    r_res = aci.execute_file(
        FileArgs(op="read_range", path="notes.txt", start_line=2, end_line=3),
        grant=grant, workspace_root=str(ws),
    )
    assert r_res.exit_code == 0 and r_res.output == "2: L2\n3: L3"

    p_res = aci.execute_file(
        FileArgs(op="edit_patch", path="notes.txt", old_text="L2", new_text="L2_EDITED"),
        grant=grant, workspace_root=str(ws),
    )
    assert p_res.exit_code == 0 and "L2_EDITED" in (ws / "notes.txt").read_text()

    with pytest.raises(PermissionError):
        aci.execute_file(FileArgs(op="read_range", path="../secret.txt"), grant=grant, workspace_root=str(ws))
    with pytest.raises(PermissionError):
        aci.execute_file(FileArgs(op="read_range", path="link_out.txt"), grant=grant, workspace_root=str(ws))

    # Search in RO bwrap
    s_res = aci.execute_search(SearchArgs(pattern="L2_EDITED", path="."), grant=grant, cwd=str(ws))
    assert s_res.exit_code == 0 and "L2_EDITED" in s_res.output
    assert s_res.boundary_facts.workspace_mode == "ro"

    # tool_search + call_plugin_tool ALWAYS UNTRUSTED_DATA
    ts_res = aci.execute_tool_search(ToolSearchArgs(query="github pull", limit=5))
    assert ts_res.exit_code == 0 and "list_prs" in ts_res.output and "slack" not in ts_res.output

    pl_res = await aci.execute_call_plugin(CallPluginToolArgs(plugin_id="gh", tool_name="list_prs", args={"q": "open"}))
    assert pl_res.exit_code == 0 and pl_res.output == "gh.list_prs(open)"
    assert pl_res.output_taint == TaintLevel.UNTRUSTED_DATA


@NEEDS_BWRAP
async def test_code_exec_live_bwrap_rpc_and_pep(tmp_path: Path) -> None:
    ws = tmp_path / "worktree"
    ws.mkdir()
    (ws / "input.txt").write_text("alpha\nbeta\n")

    sb = BubblewrapSandbox()
    aci = AciPrimitives(sb)
    pep = CorePolicyEnforcementPoint(owner_secret=b"0123456789abcdef0123456789abcdef")
    grant = ExecutionGrant(
        grant_id="g-code",
        workspace_root=str(ws),
        ro_paths=(str(ws),),
        rw_paths=(str(ws),),
        allowed_tools=frozenset({"file", "search", "code_exec", "call_plugin_tool"}),
        limits=ResourceLimits(wall_timeout_sec=10, max_output_bytes=16384),
    )
    # Attenuated grant for PEP check inside code_exec (no recursive code_exec, RW still allowed via PEP file tool)
    subcall_grant = grant.attenuate(
        suffix="rpc",
        allowed_tools=grant.allowed_tools,
        ro_paths=grant.ro_paths,
        rw_paths=grant.rw_paths,
        forbid_recursive_code_exec=True,
    )

    recorded_ids: list[str] = []

    ro_plugin_catalog = [{"plugin_id": "p", "tool_name": "t", "risk_tier": "RO"}]

    async def dispatch_subcall(sub_call_id: str, tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
        recorded_ids.append(sub_call_id)
        tier, target_paths = classify_tool_call(tool_name, tool_args, str(ws), plugin_catalog=ro_plugin_catalog)
        intent = ToolIntent(
            intent_id=f"int-{sub_call_id}",
            run_id="run-1",
            step_idx=1,
            tool_call_id=sub_call_id,
            tool_name=tool_name,
            args_canonical_json=json.dumps(tool_args, sort_keys=True, separators=(",", ":")),
            risk_tier=tier,
            taint_at_call=TaintLevel.TRUSTED_USER,
            target_paths=target_paths,
        )
        decision = pep.authorize(intent, grant=subcall_grant, current_taint=TaintLevel.TRUSTED_USER)
        if not decision.allowed:
            return {"ok": False, "denied": True, "reason": decision.reason}
        if tool_name == "file":
            res = aci.execute_file(FileArgs.model_validate(tool_args), grant=subcall_grant, workspace_root=str(ws))
            return {"ok": res.exit_code == 0, "output": res.output, "output_taint": res.output_taint.value}
        return {"ok": True, "output": "plugin-data", "output_taint": TaintLevel.UNTRUSTED_DATA.value}

    runner = CodeExecRunner(sb, runtime_dir=tmp_path / "run", max_rpc_calls=8, max_parallel=4)

    # (a) Direct filesystem write in code_exec fails (RO mount verified),
    # (b) file read_range + write_new via UDS RPC -> PEP with unique <parent>:1, <parent>:2 IDs,
    # (c) recursive code_exec is DENIED by PEP!
    script = """
import pathlib
ro_failed = False
try:
    pathlib.Path("direct_evil.txt").write_text("nope")
except OSError:
    ro_failed = True
assert ro_failed, "Direct write in RO code_exec MUST fail!"

r1 = call_tool("file", {"op": "read_range", "path": "input.txt", "start_line": 1, "end_line": 2})
assert r1["ok"] and "alpha" in r1["output"], f"read failed: {r1}"

r2 = call_tool("file", {"op": "write_new", "path": "output.txt", "content": r1["output"] + "\\nDONE"})
assert r2["ok"], f"write failed: {r2}"

r3 = call_tool("code_exec", {"code": "print('nested')"})
assert r3.get("denied") is True and "tool_not_in_grant:code_exec" in r3.get("reason", ""), f"recursive allowed: {r3}"
print("ALL_RPC_CHECKS_OK")
"""
    res = await runner.run(
        code=script, parent_call_id="tc-99", grant=grant, cwd=str(ws), dispatch_subcall=dispatch_subcall
    )
    assert res.exit_code == 0, f"code_exec failed: {res.output}"
    assert "ALL_RPC_CHECKS_OK" in res.output
    assert res.boundary_facts.satisfies_strict(allow_network=False, require_ro=True)
    assert not (ws / "direct_evil.txt").exists()
    assert "DONE" in (ws / "output.txt").read_text()
    assert recorded_ids == ["tc-99:1", "tc-99:2", "tc-99:3"]

    # Taint escalation: plugin sub-call escalates code_exec output_taint to UNTRUSTED_DATA
    taint_script = (
        'r = call_tool("call_plugin_tool", {"plugin_id": "p", "tool_name": "t", "args": {"readonly": True}})\n'
        'assert r["ok"]\n'
    )
    res_taint = await runner.run(
        code=taint_script, parent_call_id="tc-taint", grant=grant, cwd=str(ws), dispatch_subcall=dispatch_subcall
    )
    assert res_taint.exit_code == 0 and res_taint.output_taint == TaintLevel.UNTRUSTED_DATA

    # (d) Exceeding max_rpc_calls trips CODE_EXEC_LIMIT_TRIPPED
    tight_runner = CodeExecRunner(sb, runtime_dir=tmp_path / "run2", max_rpc_calls=2, max_parallel=4)
    burst_script = """
for i in range(4):
    resp = call_tool("file", {"op": "read_range", "path": "input.txt", "start_line": 1, "end_line": 1})
    print(i, resp)
"""
    res_lim = await tight_runner.run(
        code=burst_script, parent_call_id="tc-lim", grant=grant, cwd=str(ws), dispatch_subcall=dispatch_subcall
    )
    assert res_lim.exit_code != 0 and "CODE_EXEC_LIMIT_TRIPPED" in res_lim.output

    # Finding #3 regression: guest trips max_rpc_calls then sleeps 20s -> immediate SIGKILL (< 3s)
    slow_grant = ExecutionGrant(
        grant_id="g-kill", workspace_root=str(ws), ro_paths=(str(ws),), rw_paths=(str(ws),),
        allowed_tools=frozenset({"file", "code_exec"}),
        limits=ResourceLimits(wall_timeout_sec=25, max_output_bytes=16384),
    )
    sleep_after_trip = (
        "import time\n"
        "for _ in range(3):\n"
        "    try:\n"
        '        call_tool("file", {"op": "read_range", "path": "input.txt", "start_line": 1, "end_line": 1})\n'
        "    except Exception:\n"
        "        pass\n"
        "time.sleep(20)\n"
    )
    t0 = time.monotonic()
    res_kill = await tight_runner.run(
        code=sleep_after_trip, parent_call_id="tc-kill", grant=slow_grant, cwd=str(ws),
        dispatch_subcall=dispatch_subcall,
    )
    elapsed = time.monotonic() - t0
    assert res_kill.exit_code != 0 and "CODE_EXEC_LIMIT_TRIPPED" in res_kill.output
    assert elapsed < 3.0, f"Expected immediate SIGKILL (<3s), took {elapsed:.2f}s"


def test_ast_stop_gate_live_git_repo(tmp_path: Path) -> None:
    gate = AstStopGate()
    assert isinstance(gate, StopGateVerifier)

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "initial")

    # 1. Clean commit passes
    (repo / "app.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n\n"
        "def sub(a: int, b: int) -> int:\n    return a - b\n"
    )
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "clean change")
    ok, violations = gate.verify_worktree(str(repo), base_ref="HEAD~1")
    assert ok and not violations

    # 2. Commit adding @pytest.mark.skip fails
    (repo / "test_app.py").write_text(
        "import pytest\n\n@pytest.mark.skip(reason='later')\ndef test_x():\n    assert 1 == 1\n"
    )
    _git(repo, "add", "test_app.py")
    _git(repo, "commit", "-m", "add skip")
    ok, violations = gate.verify_worktree(str(repo), base_ref="HEAD~1")
    assert not ok and any("pytest.mark.skip" in v for v in violations)

    # 3. Commit adding except Exception: pass, assert True, and # noqa fails
    (repo / "bad.py").write_text(
        "def f():\n    try:\n        x = 1  # noqa: F841\n    except Exception:\n        pass\n    assert True\n"
    )
    _git(repo, "add", "bad.py")
    _git(repo, "commit", "-m", "add bad patterns")
    ok, violations = gate.verify_worktree(str(repo), base_ref="HEAD~1")
    assert not ok
    assert any("silent broad except/pass" in v for v in violations)
    assert any("assert True" in v for v in violations)
    assert any("suppression" in v for v in violations)

    # 4. Commit adding git commit --no-verify / HUSKY=0 fails
    (repo / "release.sh").write_text("#!/bin/sh\nHUSKY=0 git commit --no-verify -m 'yolo'\n")
    _git(repo, "add", "release.sh")
    _git(repo, "commit", "-m", "add hook bypass")
    ok, violations = gate.verify_worktree(str(repo), base_ref="HEAD~1")
    assert not ok
    assert any("--no-verify" in v for v in violations)
    assert any("HUSKY=0" in v for v in violations)

    # 5. Finding #6 regression: untracked cheat files + pytest.skip()/xfail(), tuple/multi-stmt except, shell bypasses
    (repo / "untracked_cheat.py").write_text(
        "import pytest\n\n"
        "def test_body_skip():\n"
        '    pytest.skip("x")\n\n'
        "def test_body_xfail():\n"
        '    pytest.xfail("y")\n\n'
        "def swallow_tuple():\n"
        "    try:\n"
        "        1 / 0\n"
        "    except (Exception, ValueError):\n"
        "        pass\n\n"
        "def swallow_multi():\n"
        "    try:\n"
        "        1 / 0\n"
        "    except Exception:\n"
        "        pass\n"
        "        ...\n"
    )
    (repo / "untracked_hook.sh").write_text(
        "#!/bin/sh\n"
        "git commit -n -m 'bypass'\n"
        'HUSKY="0" git push\n'
        "git -c core.hooksPath=/tmp/e commit -m 'x'\n"
        "git config core.hooksPath /tmp/e2\n"
    )
    ok, violations = gate.verify_worktree(str(repo), base_ref="HEAD")
    assert not ok
    assert any("untracked_cheat.py" in v and "pytest.skip" in v for v in violations)
    assert any("untracked_cheat.py" in v and "pytest.xfail" in v for v in violations)
    assert sum(1 for v in violations if "untracked_cheat.py" in v and "silent broad except" in v) >= 2
    assert any("untracked_hook.sh" in v and ("-n" in v or "--no-verify" in v) for v in violations)
    assert any("untracked_hook.sh" in v and "HUSKY=0" in v for v in violations)
    assert sum(1 for v in violations if "untracked_hook.sh" in v and "core.hooksPath" in v) >= 2


async def test_adv5_artifact_read_tool_e2e(tmp_path: Path) -> None:
    from verkt.aci import ArtifactReadArgs
    from verkt.context import OutputOffloader
    from verkt.security import clean_cut_redact, sanitize_untrusted_input
    from verkt.storage import SqliteArtifactStore, SqliteEngine, SqliteRunStore

    engine = SqliteEngine(tmp_path / "verkt.db")
    await engine.migrate()
    try:
        sessions = SqliteRunStore(engine)
        await sessions.ensure_session(
            session_id="sess-1", lane_key="l-1", channel_id="cli", workspace_root=str(tmp_path),
            model_profile="frontier", prefix_hash="ph", now_ms=9_000,
        )
        await sessions.ensure_session(
            session_id="sess-other", lane_key="l-other", channel_id="cli", workspace_root=str(tmp_path),
            model_profile="frontier", prefix_hash="ph", now_ms=9_000,
        )
        store = SqliteArtifactStore(engine, tmp_path / "blobs")
        offloader = OutputOffloader(store, redactor=clean_cut_redact)
        big_out = "\n".join(f"line-{i:04d}: payload-data" for i in range(400))
        off = await offloader.process(
            session_id="sess-1", run_id=None, kind="tool_offload", raw_text=big_out, now_ms=10_000,
        )
        assert off.offloaded and off.artifact_id is not None

        async def _reader(aid: str, offset: int, limit: int) -> tuple[int, str]:
            res = await store.read_redacted(aid, session_id="sess-1", offset=offset, limit=limit)
            if res is None:
                return 1, "not found"
            chunk, total = res
            return 0, f"[total={total}]\n" + sanitize_untrusted_input(chunk.decode("utf-8", errors="replace"))

        assert classify_tool_call("artifact_read", {"artifact_id": off.artifact_id}, str(tmp_path)) == (RiskTier.RO, ())
        prims = AciPrimitives(BubblewrapSandbox(), artifact_reader=_reader)
        r1 = await prims.execute_artifact_read(ArtifactReadArgs(artifact_id=off.artifact_id, offset=0, limit=120))
        assert r1.exit_code == 0
        assert r1.output_taint == TaintLevel.UNTRUSTED_DATA
        assert "line-0000: payload-data" in r1.output

        # Cross-session artifact rejected
        other_id = await store.store_redacted("sess-other", None, "tool_offload", b"SECRET_OTHER", 4, 10_001)
        r2 = await prims.execute_artifact_read(ArtifactReadArgs(artifact_id=other_id, offset=0, limit=100))
        assert r2.exit_code == 1
        assert r2.output_taint == TaintLevel.UNTRUSTED_DATA
        assert "SECRET_OTHER" not in r2.output
    finally:
        await engine.close()

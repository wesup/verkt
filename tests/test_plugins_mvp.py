"""Live adversarial & E2E tests for verkt_plugins (0 mocks at module boundaries)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from verkt.domain.models import CapabilityMatrix, LlmCallPurpose, VerktError
from verkt.domain.protocols import ModelBackend
from verkt.llm.providers import AnthropicBackend, OpenAICompatBackend
from verkt.sandbox.bwrap import BubblewrapSandbox
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteSecurityAuditStore
from verkt_plugins import CliSubscriptionBackend, McpServer, run_agent_task
from verkt_plugins.backend_cli import parse_cli_response
from verkt_plugins.mcp_server import MAX_LINE_BYTES
from verkt_plugins.runner import _build_backend

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BWRAP_OK = (
    sys.platform.startswith("linux")
    and shutil.which("bwrap") is not None
    and BubblewrapSandbox().probe().satisfies_strict(allow_network=False, require_ro=True)
)
NEEDS_BWRAP = pytest.mark.skipif(not _BWRAP_OK, reason="Verified bwrap sandbox unavailable")


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    pp = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT / 'plugins'}"
    env["PYTHONPATH"] = f"{pp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else pp
    return env


def _write_exec_script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    os.chmod(path, stat.S_IRWXU)
    return path


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    git = shutil.which("git") or "/usr/bin/git"
    for args in (
        [git, "init", "-q"],
        [git, "config", "user.email", "test@verkt.local"],
        [git, "config", "user.name", "Verkt Test"],
        [git, "add", "."],
        [git, "commit", "-q", "-m", "initial"],
    ):
        subprocess.run(args, cwd=str(repo), check=True, timeout=15)


async def _rpc_send(proc: asyncio.subprocess.Process, line: bytes) -> dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line)
    await proc.stdin.drain()
    raw = await asyncio.wait_for(proc.stdout.readline(), timeout=15.0)
    assert raw, "MCP server closed stdout unexpectedly"
    return json.loads(raw.decode("utf-8"))


# ---------------------------------------------------------------------------
# ADV-3: contract_schema
# ---------------------------------------------------------------------------
def test_cli_backend_satisfies_model_backend_protocol() -> None:
    backend = CliSubscriptionBackend("custom", cli_bin=sys.executable, timeout_sec=10.0)
    assert isinstance(backend, ModelBackend)
    cap = backend.capabilities()
    assert isinstance(cap, CapabilityMatrix)
    assert cap.provider_id == "cli-custom"
    assert cap.supports_tools is True
    assert backend.build_argv() == [sys.executable]
    assert McpServer is not None and callable(run_agent_task)


# ---------------------------------------------------------------------------
# ADV-1: boundary_fail_closed (CliSubscriptionBackend)
# ---------------------------------------------------------------------------
async def test_cli_backend_timeout_kills_child_and_rejects_bad_json(tmp_path: Path) -> None:
    # Reject invalid timeout_sec (bool, NaN, Inf, <=0)
    for bad_timeout in (True, False, 0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            CliSubscriptionBackend("custom", cli_bin=sys.executable, timeout_sec=bad_timeout)  # type: ignore[arg-type]

    # Missing binary -> fail-closed VerktError
    with pytest.raises(VerktError):
        CliSubscriptionBackend("custom", cli_bin=str(tmp_path / "no-such-bin"))

    # Hanging script -> timeout + SIGKILL, child PID must be dead
    pid_file = tmp_path / "hang.pid"
    hang_script = _write_exec_script(
        tmp_path / "hang_cli.py",
        f"import os, sys, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "sys.stdin.read()\ntime.sleep(30)\n",
    )
    hang_backend = CliSubscriptionBackend("custom", cli_bin=str(hang_script), timeout_sec=0.3)
    with pytest.raises(VerktError, match="timed out"):
        await hang_backend.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "hi"}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
    # Give OS a brief moment to reap the killed child, then confirm PID is gone
    await asyncio.sleep(0.05)
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # Garbage non-JSON -> VerktError
    garbage_script = _write_exec_script(
        tmp_path / "garbage_cli.py",
        "import sys; sys.stdin.read(); sys.stdout.write('NOT JSON AT ALL!!!\\n')\n",
    )
    garbage_backend = CliSubscriptionBackend("custom", cli_bin=str(garbage_script), timeout_sec=5.0)
    with pytest.raises(VerktError):
        await garbage_backend.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}], tools=[], purpose=LlmCallPurpose.MAIN_LOOP,
        )

    # NaN in JSON -> VerktError
    nan_script = _write_exec_script(
        tmp_path / "nan_cli.py",
        "import sys; sys.stdin.read(); sys.stdout.write('{\"content\": \"ok\", \"x\": NaN}\\n')\n",
    )
    nan_backend = CliSubscriptionBackend("custom", cli_bin=str(nan_script), timeout_sec=5.0)
    with pytest.raises(VerktError):
        await nan_backend.complete(
            frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}], tools=[], purpose=LlmCallPurpose.MAIN_LOOP,
        )


# ---------------------------------------------------------------------------
# ADV-1 + ADV-2: MCP server live subprocess (fail-closed boundaries + full E2E)
# ---------------------------------------------------------------------------
async def test_mcp_server_live_subprocess_boundaries_and_e2e(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp.db"
    allowed_root = tmp_path / "repos"
    repo = allowed_root / "sample"
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    _init_git_repo(repo, {"mod.py": "def add(a: int, b: int) -> int:\n    return a + b\n"})

    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "verkt_plugins.mcp_server",
        "--db", str(db_path),
        "--allowed-root", str(allowed_root),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_subproc_env(),
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        # 1. initialize
        init_res = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test"}},
        }) + "\n").encode("utf-8"))
        assert init_res["id"] == 1
        assert init_res["result"]["protocolVersion"] == "2024-11-05"

        # 2. notifications/initialized -> MUST emit 0 bytes; verify by immediately sending ping (id=2)
        proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode("utf-8"))
        ping_res = await _rpc_send(proc, (json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}) + "\n").encode())
        assert ping_res["id"] == 2 and ping_res["result"] == {}

        # 3. tools/list -> 5 tools
        list_req = (json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}) + "\n").encode()
        list_res = await _rpc_send(proc, list_req)
        tool_names = {t["name"] for t in list_res["result"]["tools"]}
        assert tool_names == {"memory_recall", "memory_upsert", "memory_dream", "memory_rollback", "stop_gate_check"}

        # 4. ADV-1: > 1 MiB line -> JSON-RPC -32600 without OOM, server remains healthy
        oversized_line = b'{"jsonrpc":"2.0","id":4,"method":"ping","pad":"' + (b"A" * (MAX_LINE_BYTES + 128)) + b'"}\n'
        big_res = await _rpc_send(proc, oversized_line)
        assert big_res["error"]["code"] == -32600

        # 5. ADV-1: NaN in JSON -> -32700
        nan_res = await _rpc_send(proc, b'{"jsonrpc":"2.0","id":5,"method":"ping","params":{"x":NaN}}\n')
        assert nan_res["error"]["code"] in (-32700, -32600)

        # 6. ADV-1: limit: true (bool) -> -32602
        bool_res = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "memory_recall", "arguments": {"namespace": "ns1", "limit": True}},
        }) + "\n").encode())
        assert bool_res["error"]["code"] == -32602

        # 7. ADV-1: base_ref: "--exec=id" -> -32602; outside allowed_root -> -32602
        bad_ref = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "stop_gate_check", "arguments": {"worktree_path": str(repo), "base_ref": "--exec=id"}},
        }) + "\n").encode())
        assert bad_ref["error"]["code"] == -32602
        esc_res = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "stop_gate_check", "arguments": {"worktree_path": str(outside_dir)}},
        }) + "\n").encode())
        assert esc_res["error"]["code"] == -32602

        # 8. ADV-7: default McpServer allows QUARANTINED and REJECTS direct TRUSTED with -32602 + audit log
        up_q = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "memory_upsert", "arguments": {
                "namespace": "proj", "entity_key": "q_key", "value_text": "untrusted note alpha",
            }},
        }) + "\n").encode())
        up_q_body = json.loads(up_q["result"]["content"][0]["text"])
        assert up_q_body["trust_level"] == "QUARANTINED"

        blocked_t = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "memory_upsert", "arguments": {
                "namespace": "proj", "entity_key": "k_blocked", "value_text": "should fail",
                "trust_level": "TRUSTED",
            }},
        }) + "\n").encode())
        assert blocked_t["error"]["code"] == -32602
        assert "forbidden" in blocked_t["error"]["message"].lower()

        # 9. stop_gate_check on real git repo: clean -> pass; assert True -> fail
        sg_clean = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 16, "method": "tools/call",
            "params": {"name": "stop_gate_check", "arguments": {"worktree_path": str(repo)}},
        }) + "\n").encode())
        assert json.loads(sg_clean["result"]["content"][0]["text"])["passed"] is True

        (repo / "test_bad.py").write_text("def test_noop():\n    assert True\n", encoding="utf-8")
        sg_bad = await _rpc_send(proc, (json.dumps({
            "jsonrpc": "2.0", "id": 17, "method": "tools/call",
            "params": {"name": "stop_gate_check", "arguments": {"worktree_path": str(repo)}},
        }) + "\n").encode())
        sg_bad_body = json.loads(sg_bad["result"]["content"][0]["text"])
        assert sg_bad_body["passed"] is False
        assert any("assert True" in v for v in sg_bad_body["violations"])
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            proc.kill()
            await proc.wait()

    # Verify PLUGIN_REJECTED audit event was persisted for blocked TRUSTED write
    db = SqliteEngine(db_path)
    try:
        events = await SqliteSecurityAuditStore(db).list_recent(limit=10)
    finally:
        await db.close()
    assert any(
        ev["event_type"] == "PLUGIN_REJECTED"
        and json.loads(ev["detail_json"]).get("source") == "mcp_server"
        and json.loads(ev["detail_json"]).get("reason") == "untrusted_client_trusted_write_blocked"
        for ev in events
    )

    # ADV-7: --allow-trusted-writes enables TRUSTED writes, recall, dream consolidation & rollback
    proc_trusted = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "verkt_plugins.mcp_server",
        "--db", str(db_path),
        "--allowed-root", str(allowed_root),
        "--allow-trusted-writes",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=_subproc_env(),
    )
    assert proc_trusted.stdin is not None and proc_trusted.stdout is not None
    try:
        for req_id, ek in ((10, "k1"), (11, "k2")):
            up_t = await _rpc_send(proc_trusted, (json.dumps({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": "memory_upsert", "arguments": {
                    "namespace": "proj", "entity_key": ek, "value_text": "python 3.12 strict",
                    "trust_level": "TRUSTED",
                }},
            }) + "\n").encode())
            assert json.loads(up_t["result"]["content"][0]["text"])["trust_level"] == "TRUSTED"

        rec_default = await _rpc_send(proc_trusted, (json.dumps({
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": {"name": "memory_recall", "arguments": {"namespace": "proj"}},
        }) + "\n").encode())
        default_facts = json.loads(rec_default["result"]["content"][0]["text"])["facts"]
        assert len(default_facts) == 2
        assert all(f["trust_level"] == "TRUSTED" for f in default_facts)

        rec_inc_q = await _rpc_send(proc_trusted, (json.dumps({
            "jsonrpc": "2.0", "id": 13, "method": "tools/call",
            "params": {"name": "memory_recall", "arguments": {"namespace": "proj", "include_quarantined": True}},
        }) + "\n").encode())
        assert len(json.loads(rec_inc_q["result"]["content"][0]["text"])["facts"]) == 3

        dream_res = await _rpc_send(proc_trusted, (json.dumps({
            "jsonrpc": "2.0", "id": 14, "method": "tools/call",
            "params": {"name": "memory_dream", "arguments": {"namespace": "proj"}},
        }) + "\n").encode())
        dream_body = json.loads(dream_res["result"]["content"][0]["text"])
        assert dream_body["consolidated_count"] == 1
        dream_id = dream_body["dream_id"]

        rb_res = await _rpc_send(proc_trusted, (json.dumps({
            "jsonrpc": "2.0", "id": 15, "method": "tools/call",
            "params": {"name": "memory_rollback", "arguments": {"dream_id": dream_id}},
        }) + "\n").encode())
        assert json.loads(rb_res["result"]["content"][0]["text"])["rolled_back"] is True
    finally:
        proc_trusted.stdin.close()
        try:
            await asyncio.wait_for(proc_trusted.wait(), timeout=5.0)
        except TimeoutError:
            proc_trusted.kill()
            await proc_trusted.wait()


# ---------------------------------------------------------------------------
# ADV-2: Runner E2E seam (real subprocess + fake CLI + KernelEngine + bwrap)
# ---------------------------------------------------------------------------
@NEEDS_BWRAP
def test_runner_e2e_cli_custom_reads_workspace_file(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    secret_marker = f"VERKT_APP_TOKEN_{int(time.time())}"
    (ws / "app.py").write_text(f"VALUE = {secret_marker!r}\n", encoding="utf-8")
    state_dir = tmp_path / "state"

    fake_cli = _write_exec_script(
        tmp_path / "fake_cli.py",
        "import json, sys\n"
        "payload = json.loads(sys.stdin.read())\n"
        "msgs = payload.get('messages', [])\n"
        "tool_msgs = [m for m in msgs if m.get('role') == 'tool']\n"
        "if not tool_msgs:\n"
        "    resp = {\n"
        "        'content': 'Reading app.py',\n"
        "        'tool_calls': [{'id': 'tc_1', 'name': 'file', 'arguments': {\n"
        "            'op': 'read_range', 'path': 'app.py', 'start_line': 1, 'end_line': 50\n"
        "        }}],\n"
        "    }\n"
        "else:\n"
        "    resp = {'content': 'APP_CONTENT: ' + str(tool_msgs[-1].get('content', '')), 'tool_calls': []}\n"
        "sys.stdout.write(json.dumps(resp) + '\\n')\n",
    )

    proc = subprocess.run(
        [
            sys.executable, "-m", "verkt_plugins.runner",
            "--workspace", str(ws),
            "--state-dir", str(state_dir),
            "--backend", "cli-custom",
            "--cli-bin", str(fake_cli),
            "--readonly",
            "read app.py",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}\nstdout={proc.stdout!r}"
    data = json.loads(proc.stdout)
    assert data["status"] == "COMPLETED"
    assert secret_marker in data["final_text"]
    assert data["total_tokens"] > 0
    assert data["stop_gate_passed"] is True
    assert (state_dir / "verkt.db").is_file()
    assert (state_dir / "owner.key").is_file()


# ---------------------------------------------------------------------------
# Regression tests: CLI isolation argv, BrokenPipeError, model_id, _build_backend
# ---------------------------------------------------------------------------
def test_cli_backend_build_argv_isolation_flags() -> None:
    claude = CliSubscriptionBackend("claude", cli_bin=sys.executable)
    assert claude.build_argv() == [
        sys.executable,
        "-p",
        "--output-format",
        "text",
        "--tools",
        "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
    ]
    claude_m = CliSubscriptionBackend("claude", cli_bin=sys.executable, model_id="claude-sonnet-4-5")
    assert claude_m.build_argv()[-2:] == ["--model", "claude-sonnet-4-5"]

    gemini = CliSubscriptionBackend("gemini", cli_bin=sys.executable)
    gemini_argv = gemini.build_argv()
    assert gemini_argv == [
        sys.executable,
        "-p",
        "",
        "--output-format",
        "text",
        "--allowed-mcp-server-names",
        "",
    ]
    assert "--yolo" not in gemini_argv
    gemini_m = CliSubscriptionBackend("gemini", cli_bin=sys.executable, model_id="gemini-2.5-pro")
    assert gemini_m.build_argv()[-2:] == ["-m", "gemini-2.5-pro"]

    codex = CliSubscriptionBackend("codex", cli_bin=sys.executable)
    assert codex.build_argv() == [
        sys.executable,
        "exec",
        "--sandbox",
        "read-only",
        "--ephemeral",
        "-",
    ]
    codex_m = CliSubscriptionBackend("codex", cli_bin=sys.executable, model_id="o3")
    assert codex_m.build_argv()[-3:] == ["-m", "o3", "-"]


async def test_cli_backend_early_exit_large_prompt_raises_verkt_error_not_broken_pipe(tmp_path: Path) -> None:
    early_exit_script = _write_exec_script(
        tmp_path / "early_exit.py",
        "import sys\n"
        "sys.stderr.write('early-stderr-failure\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(2)\n",
    )
    backend = CliSubscriptionBackend("custom", cli_bin=str(early_exit_script), timeout_sec=10.0)
    big_prompt = "X" * (256 * 1024)
    with pytest.raises(VerktError, match=r"rc=2.*early-stderr-failure"):
        await backend.complete(
            frozen_prefix=[],
            timeline=[{"role": "user", "content": big_prompt}],
            tools=[],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )


def test_cli_backend_rejects_malicious_model_id() -> None:
    for bad_model in (
        "--evil-flag",
        "-m",
        "",
        "   ",
        "model with spaces",
        "model\x00null",
        "model\nnewline",
        "a" * 129,
    ):
        with pytest.raises(VerktError):
            CliSubscriptionBackend("claude", cli_bin=sys.executable, model_id=bad_model)


def test_runner_build_backend_fail_closed_and_empty_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERKT_API_KEY", "test-key")
    with pytest.raises(VerktError, match="Unsupported backend"):
        _build_backend(
            "bogus-backend",  # type: ignore[arg-type]
            model=None,
            cli_bin=None,
            timeout_sec=10.0,
            max_context_tokens=8192,
        )

    monkeypatch.setenv("VERKT_BASE_URL", "")
    oai = _build_backend("openai", model=None, cli_bin=None, timeout_sec=10.0, max_context_tokens=8192)
    anth = _build_backend("anthropic", model=None, cli_bin=None, timeout_sec=10.0, max_context_tokens=8192)
    assert isinstance(oai, OpenAICompatBackend)
    assert isinstance(anth, AnthropicBackend)
    assert oai._base_url == "https://api.openai.com/v1"
    assert anth._base_url == "https://api.anthropic.com"

    monkeypatch.setenv("VERKT_BASE_URL", "   ")
    oai_ws = _build_backend("openai", model=None, cli_bin=None, timeout_sec=10.0, max_context_tokens=8192)
    assert isinstance(oai_ws, OpenAICompatBackend)
    assert oai_ws._base_url == "https://api.openai.com/v1"


def test_parse_cli_response_bare_tool_call_and_prose_contract_scan() -> None:
    # 1. Bare single tool call normalized cleanly
    bare = parse_cli_response('{"name": "file", "arguments": {"op": "read", "path": "a.py"}}')
    assert bare["role"] == "assistant"
    assert bare["content"] == ""
    assert len(bare["tool_calls"]) == 1
    assert bare["tool_calls"][0]["name"] == "file"
    assert json.loads(bare["tool_calls"][0]["arguments"]) == {"op": "read", "path": "a.py"}

    # Bare single tool call with id and type="function"
    bare_typed = parse_cli_response(
        '{"id": "call_9", "type": "function", "name": "search", "arguments": {"query": "foo"}}',
    )
    assert bare_typed["tool_calls"][0]["id"] == "call_9"
    assert bare_typed["tool_calls"][0]["name"] == "search"

    # Ambiguous bare object with unexpected keys -> fail closed
    with pytest.raises(VerktError):
        parse_cli_response('{"name": "file", "arguments": {"op": "read"}, "unexpected": true}')

    # 2. Prose containing earlier non-contract dict followed by real contract dict
    prose = 'Checking status: {"ok": true}\nHere is the answer:\n{"content": "done", "tool_calls": []}'
    parsed_prose = parse_cli_response(prose)
    assert parsed_prose == {"role": "assistant", "content": "done", "tool_calls": []}

    # Fenced blocks containing earlier non-contract dict followed by real contract dict
    fenced = '```json\n{"ok": true}\n```\n\n```json\n{"content": "done", "tool_calls": []}\n```'
    parsed_fenced = parse_cli_response(fenced)
    assert parsed_fenced == {"role": "assistant", "content": "done", "tool_calls": []}

    # 3. Duplicate keys and non-finite constants still rejected fail-closed during scan
    with pytest.raises(VerktError):
        parse_cli_response('{"ok": true}\n{"content": "a", "content": "b"}')
    with pytest.raises(VerktError):
        parse_cli_response('{"ok": true}\n{"content": "done", "x": NaN}')
    with pytest.raises(VerktError):
        parse_cli_response('{"ok": true}')

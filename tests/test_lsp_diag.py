"""Tests for persistent stdio JSON-RPC LSP diagnostics plugin + CLI fallback + SQLite artifacts."""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

from verkt.aci.schemas import classify_tool_call
from verkt.domain.models import RiskTier
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteArtifactStore, SqliteRunStore
from verkt_plugins.lsp_diag import (
    PersistentLspClient,
    build_lsp_diag_plugin,
    collect_lsp_diagnostics,
)

_MOCK_LSP_SCRIPT = textwrap.dedent(
    """
    import json, sys

    def read_msg():
        cl = None
        while True:
            line = sys.stdin.buffer.readline()
            if not line:
                return None
            if line in (b"\\r\\n", b"\\n"):
                break
            txt = line.decode("ascii", "replace").strip()
            if txt.lower().startswith("content-length:"):
                cl = int(txt.split(":", 1)[1].strip())
        if not cl:
            return None
        return json.loads(sys.stdin.buffer.read(cl).decode("utf-8"))

    def write_msg(obj):
        body = json.dumps(obj).encode("utf-8")
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode("ascii") + body)
        sys.stdout.buffer.flush()

    while True:
        msg = read_msg()
        if msg is None:
            break
        method = msg.get("method")
        if method == "initialize":
            write_msg({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}})
        elif method in ("textDocument/didOpen", "textDocument/didChange"):
            td = msg["params"]["textDocument"]
            uri = td["uri"]
            text = td.get("text") if method == "textDocument/didOpen" else msg["params"]["contentChanges"][0]["text"]
            diags = []
            for idx, ln in enumerate(text.splitlines(), start=0):
                if "BUG_HERE" in ln:
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}, "end": {"line": idx, "character": 8}},
                        "severity": 1,
                        "code": "E999",
                        "source": "mock-lsp",
                        "message": f"Mock error on version {td.get('version', 1)}",
                    })
            write_msg({
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "diagnostics": diags},
            })
        elif method == "shutdown":
            write_msg({"jsonrpc": "2.0", "id": msg["id"], "result": None})
        elif method == "exit":
            break
    """
).strip()


async def test_persistent_lsp_framing_same_pid_and_clean_reap(tmp_path: Path) -> None:
    server_py = tmp_path / "mock_lsp.py"
    server_py.write_text(_MOCK_LSP_SCRIPT, encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "sample.py"
    target.write_text("x = 1\nBUG_HERE = 2\n", encoding="utf-8")

    client = PersistentLspClient(server_cmd_override=[sys.executable, str(server_py)])
    try:
        rep1 = await collect_lsp_diagnostics(ws, ["sample.py"], lsp_client=client, timeout_sec=10.0)
        pid1 = client.server_pid(ws)
        assert pid1 is not None
        assert rep1.fallback_used is False
        assert rep1.error_count == 1
        assert rep1.diagnostics[0].line == 2
        assert rep1.diagnostics[0].code == "E999"
        assert "version 1" in rep1.diagnostics[0].message

        # Second call reuses the exact same persistent PID and sends didChange (version 2)
        target.write_text("x = 1\n# fixed\nBUG_HERE = 3\n", encoding="utf-8")
        rep2 = await collect_lsp_diagnostics(ws, ["sample.py"], lsp_client=client, timeout_sec=10.0)
        pid2 = client.server_pid(ws)
        assert pid2 == pid1
        assert rep2.error_count == 1
        assert rep2.diagnostics[0].line == 3
        assert "version 2" in rep2.diagnostics[0].message
    finally:
        await client.aclose()

    assert client.server_pid(ws) is None
    with pytest.raises(ProcessLookupError):
        os.kill(pid1, 0)


async def test_live_pyright_detects_real_type_error(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.py"
    bad_file.write_text('value: int = "not_an_int"\n', encoding="utf-8")

    # Test live CLI pyright --outputjson
    cli_rep = await collect_lsp_diagnostics(tmp_path, ["broken.py"], force_cli_fallback=True, timeout_sec=20.0)
    assert cli_rep.fallback_used is True
    assert cli_rep.backend == "cli:pyright"
    assert cli_rep.error_count >= 1
    assert any("broken.py" in d.path for d in cli_rep.diagnostics)

    # Test live pyright-langserver --stdio
    client = PersistentLspClient()
    try:
        lsp_rep = await collect_lsp_diagnostics(tmp_path, ["broken.py"], lsp_client=client, timeout_sec=20.0)
        assert lsp_rep.error_count >= 1
        assert any("broken.py" in d.path for d in lsp_rep.diagnostics)
    finally:
        await client.aclose()


async def test_lsp_artifact_persistence_and_cli_fallback(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "err.py").write_text('num: int = "bad_type"\n', encoding="utf-8")

    engine = SqliteEngine(tmp_path / "verkt.db")
    await engine.migrate()
    run_store = SqliteRunStore(engine)
    art_store = SqliteArtifactStore(engine, tmp_path / "blobs")
    now_ms = int(time.time() * 1000)
    await run_store.ensure_session(
        session_id="sess-lsp-1",
        lane_key="lane-1",
        channel_id="cli",
        workspace_root=str(ws),
        model_profile="frontier",
        prefix_hash="abc123",
        now_ms=now_ms,
    )

    # Missing LSP binary triggers automatic CLI fallback and persists lsp_diag artifact
    missing_client = PersistentLspClient(server_cmd_override=["/nonexistent/verkt-missing-lsp"])
    try:
        report = await collect_lsp_diagnostics(
            ws,
            ["err.py"],
            lsp_client=missing_client,
            artifact_store=art_store,
            session_id="sess-lsp-1",
            run_id=None,
            timeout_sec=20.0,
        )
        assert report.fallback_used is True
        assert report.backend in ("cli:pyright", "cli:ruff")
        assert report.error_count >= 1
        assert report.artifact_id is not None

        row = await engine.run_read(
            lambda c: c.execute(
                "SELECT kind, session_id, redacted FROM artifacts WHERE artifact_id=?",
                (report.artifact_id,),
            ).fetchone()
        )
        assert row is not None
        assert row["kind"] == "lsp_diag"
        assert row["session_id"] == "sess-lsp-1"
        assert row["redacted"] == 1

        blob_res = await art_store.read_redacted(report.artifact_id, session_id="sess-lsp-1")
        assert blob_res is not None
        parsed = json.loads(blob_res[0].decode("utf-8"))
        assert parsed["error_count"] >= 1
    finally:
        await missing_client.aclose()
        await engine.close()


async def test_lsp_plugin_ro_tier_and_fail_closed_validation(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("x: int = 42\n", encoding="utf-8")
    catalog, invoker = build_lsp_diag_plugin(tmp_path)
    try:
        assert len(catalog) == 1
        assert catalog[0]["plugin_id"] == "lsp"
        assert catalog[0]["tool_name"] == "lsp.diagnostics"
        assert catalog[0]["risk_tier"] == "RO"

        tier, paths = classify_tool_call(
            "call_plugin_tool",
            {"plugin_id": "lsp", "tool_name": "lsp.diagnostics", "args": {"paths": ["ok.py"]}},
            str(tmp_path),
            plugin_catalog=catalog,
        )
        assert tier == RiskTier.RO
        assert paths == ()

        rc_bad, msg_bad = await invoker("lsp", "lsp.diagnostics", {"timeout_sec": True})
        assert rc_bad != 0 and "timeout_sec" in msg_bad

        with pytest.raises(ValueError):
            await collect_lsp_diagnostics(tmp_path, timeout_sec=float("nan"))
        with pytest.raises(ValueError):
            await collect_lsp_diagnostics(tmp_path, timeout_sec=True)  # type: ignore[arg-type]
    finally:
        await invoker.aclose()

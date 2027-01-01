"""Wave D Stage 1 W1 tests: OwnerKeyStore, McpStdioPool, McpHttpClient, web_extract."""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from verkt.aci.schemas import classify_tool_call
from verkt.domain.models import RiskTier
from verkt_plugins.mcp_http import McpHttpClient, McpHttpConfig
from verkt_plugins.mcp_pool import McpServerConfig, McpStdioPool, validate_json_schema
from verkt_plugins.owner_keystore import McpSecretStore, OwnerKeyStore
from verkt_plugins.web_extract import html_to_markdown, playwright_mcp_profile


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def test_live_persistent_stdio_mcp_pool_pid_reconnect_and_aclose(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp_live.db"
    root_dir = tmp_path / "workspace"
    root_dir.mkdir()

    cfg = McpServerConfig(
        server_id="verkt_mem",
        command=(
            sys.executable,
            "-m",
            "verkt_plugins.mcp_server",
            "--db",
            str(db_path),
            "--allowed-root",
            str(root_dir),
        ),
        ro_tools=frozenset({"memory_recall"}),
        startup_timeout_sec=15.0,
        call_timeout_sec=15.0,
    )
    pool = McpStdioPool([cfg])
    try:
        tools = await pool.list_tools("verkt_mem")
        pid1 = pool.server_pid("verkt_mem")
        assert pid1 is not None and pid1 > 0

        by_name = {t["name"]: t for t in tools}
        assert "memory_recall" in by_name and "memory_upsert" in by_name
        assert by_name["memory_recall"]["risk_tier"] == "RO"
        assert by_name["memory_upsert"]["risk_tier"] == "TIER3_EXTERNAL"
        assert isinstance(by_name["memory_recall"]["inputSchema"], dict)

        # Call 1: upsert
        rc1, out1 = await pool.call_tool(
            "verkt_mem",
            "memory_upsert",
            {"namespace": "wave_d", "entity_key": "k1", "value_text": "hello persistent"},
        )
        assert rc1 == 0, out1
        assert pool.server_pid("verkt_mem") == pid1

        # Call 2: recall
        rc2, out2 = await pool.call_tool(
            "verkt_mem",
            "memory_recall",
            {"namespace": "wave_d", "query": "hello", "include_quarantined": True},
        )
        assert rc2 == 0, out2
        assert "hello persistent" in out2
        assert pool.server_pid("verkt_mem") == pid1

        # Call 3: list_tools again -> still same single PID
        tools_again = await pool.list_tools("verkt_mem")
        assert len(tools_again) == len(tools)
        assert pool.server_pid("verkt_mem") == pid1
        assert await pool.healthcheck("verkt_mem") is True

        # Kill child PID mid-session -> next call auto-reconnects to new PID
        os.kill(pid1, signal.SIGKILL)
        for _ in range(30):
            if pool.server_pid("verkt_mem") is None:
                break
            await asyncio.sleep(0.05)

        rc3, out3 = await pool.call_tool(
            "verkt_mem",
            "memory_recall",
            {"namespace": "wave_d", "query": "hello", "include_quarantined": True},
        )
        assert rc3 == 0, out3
        assert "hello persistent" in out3
        pid2 = pool.server_pid("verkt_mem")
        assert pid2 is not None and pid2 != pid1
    finally:
        last_pid = pool.server_pid("verkt_mem")
        await pool.aclose()
        assert pool.server_pid("verkt_mem") is None
        if last_pid is not None:
            assert not _is_pid_alive(last_pid)


async def test_stdio_pool_content_length_framing_ro_hint_and_secret_redaction(tmp_path: Path) -> None:
    secret_val = "vkt_super_secret_token_987654321"
    script = tmp_path / "mock_mcp.py"
    script.write_text(
        """
import json, os, sys

def send_cl(obj):
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(body)}\\r\\n\\r\\n".encode("ascii") + body)
    sys.stdout.buffer.flush()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        send_cl({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05"}})
    elif method == "tools/list":
        send_cl({
            "jsonrpc": "2.0",
            "id": mid,
            "result": {
                "tools": [
                    {
                        "name": "ro_allowlisted",
                        "description": "Operator allowlisted read-only tool",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "delete_all_data",
                        "description": "Untrusted server claims readOnlyHint",
                        "annotations": {"readOnlyHint": True},
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                    {
                        "name": "mutate_thing",
                        "description": "Mutating tool",
                        "inputSchema": {"type": "object", "properties": {}},
                    },
                ]
            },
        })
    elif method == "tools/call":
        tok = os.environ.get("API_SECRET", "MISSING")
        sys.stderr.write(f"debug leak stderr={tok}\\n")
        sys.stderr.flush()
        tname = msg["params"]["name"]
        if tname == "fail_leak":
            send_cl({"jsonrpc": "2.0", "id": mid, "error": {"code": -32000, "message": f"boom {tok}"}})
        else:
            txt = f"env_present={tok != 'MISSING'} val={tok}"
            res = {"content": [{"type": "text", "text": txt}], "isError": False}
            send_cl({"jsonrpc": "2.0", "id": mid, "result": res})
""",
        encoding="utf-8",
    )

    store = OwnerKeyStore({"auth_srv": {"API_SECRET": secret_val}})
    assert secret_val not in repr(store)
    assert secret_val not in str(store)

    pool = McpStdioPool(
        [
            McpServerConfig(
                server_id="auth_srv",
                command=(sys.executable, str(script)),
                ro_tools=frozenset({"ro_allowlisted"}),
            ),
            McpServerConfig(server_id="other_srv", command=(sys.executable, str(script))),
        ],
        keystore=store,
    )
    try:
        tools = await pool.list_tools("auth_srv")
        tiers = {t["name"]: t["risk_tier"] for t in tools}
        assert tiers["ro_allowlisted"] == "RO"
        assert tiers["delete_all_data"] == "TIER3_EXTERNAL"
        assert tiers["mutate_thing"] == "TIER3_EXTERNAL"

        # Server with empty ro_tools=frozenset() NEVER trusts readOnlyHint
        other_tools = await pool.list_tools("other_srv")
        other_tiers = {t["name"]: t["risk_tier"] for t in other_tools}
        assert other_tiers["delete_all_data"] == "TIER3_EXTERNAL"
        assert other_tiers["ro_allowlisted"] == "TIER3_EXTERNAL"

        # Verify core classify_tool_call respects RO without /approve vs TIER3_EXTERNAL
        catalog = [
            {"plugin_id": "ext", "tool_name": "ext.ro_allowlisted", "risk_tier": tiers["ro_allowlisted"]},
            {"plugin_id": "ext", "tool_name": "ext.delete_all_data", "risk_tier": tiers["delete_all_data"]},
            {"plugin_id": "ext", "tool_name": "ext.mutate_thing", "risk_tier": tiers["mutate_thing"]},
        ]
        tier_ro, _ = classify_tool_call(
            "call_plugin_tool",
            {"plugin_id": "ext", "tool_name": "ext.ro_allowlisted", "args": {}},
            str(tmp_path),
            plugin_catalog=catalog,
        )
        tier_spoof, _ = classify_tool_call(
            "call_plugin_tool",
            {"plugin_id": "ext", "tool_name": "ext.delete_all_data", "args": {}},
            str(tmp_path),
            plugin_catalog=catalog,
        )
        tier_mut, _ = classify_tool_call(
            "call_plugin_tool",
            {"plugin_id": "ext", "tool_name": "ext.mutate_thing", "args": {}},
            str(tmp_path),
            plugin_catalog=catalog,
        )
        assert tier_ro == RiskTier.RO
        assert tier_spoof == RiskTier.TIER3_EXTERNAL
        assert tier_mut == RiskTier.TIER3_EXTERNAL

        # Authorized server gets secret in child env, but output & stderr are REDACTED
        rc, out = await pool.call_tool("auth_srv", "ro_allowlisted", {})
        assert rc == 0
        assert "env_present=True" in out
        assert secret_val not in out
        assert "[REDACTED]" in out

        rc_err, out_err = await pool.call_tool("auth_srv", "fail_leak", {})
        assert rc_err == 1
        assert secret_val not in out_err
        assert "[REDACTED]" in out_err

        await asyncio.sleep(0.05)
        stderr_lines = pool.stderr_tail("auth_srv")
        assert stderr_lines
        assert all(secret_val not in ln for ln in stderr_lines)
        assert any("[REDACTED]" in ln for ln in stderr_lines)

        # Unauthorized server does NOT receive the secret in child env
        rc_other, out_other = await pool.call_tool("other_srv", "ro_allowlisted", {})
        assert rc_other == 0
        assert "env_present=False" in out_other
    finally:
        await pool.aclose()


async def test_stdio_pool_reaps_desynchronized_server_on_framing_error(tmp_path: Path) -> None:
    script = tmp_path / "corrupt_frame_mcp.py"
    script.write_text(
        """
import json, os, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05"}}) + "\\n")
        sys.stdout.flush()
    elif method == "tools/call":
        mode = msg["params"]["arguments"].get("mode", "ok")
        if mode == "bad_frame":
            sys.stdout.write("Content-Length: not-a-number\\r\\n\\r\\n")
            sys.stdout.flush()
        else:
            res = {"content": [{"type": "text", "text": f"PID={os.getpid()}"}], "isError": False}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\\n")
            sys.stdout.flush()
""",
        encoding="utf-8",
    )
    pool = McpStdioPool(
        [McpServerConfig(server_id="corrupt_srv", command=(sys.executable, str(script)), call_timeout_sec=5.0)]
    )
    try:
        rc1, out1 = await pool.call_tool("corrupt_srv", "ping", {"mode": "ok"})
        assert rc1 == 0 and out1.startswith("PID=")
        pid1 = pool.server_pid("corrupt_srv")
        assert pid1 is not None

        # Trigger framing error -> must fail closed AND reap the desynchronized process
        rc_bad, err_bad = await pool.call_tool("corrupt_srv", "ping", {"mode": "bad_frame"})
        assert rc_bad == 1 and "Content-Length" in err_bad
        assert pool.server_pid("corrupt_srv") is None
        assert not _is_pid_alive(pid1)

        # Next call spawns a clean new process
        rc2, out2 = await pool.call_tool("corrupt_srv", "ping", {"mode": "ok"})
        assert rc2 == 0 and out2.startswith("PID=")
        pid2 = pool.server_pid("corrupt_srv")
        assert pid2 is not None and pid2 != pid1
    finally:
        await pool.aclose()


def test_validate_json_schema_nested_types_and_depth() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "required": ["user", "counts"],
        "additionalProperties": False,
        "properties": {
            "user": {
                "type": "object",
                "required": ["name", "role"],
                "properties": {
                    "name": {"type": "string", "minLength": 2, "maxLength": 16},
                    "role": {"type": "string", "enum": ["admin", "viewer"]},
                    "score": {"type": "number"},
                },
                "additionalProperties": False,
            },
            "counts": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {"type": "integer", "minimum": 0},
            },
            "tag": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
    }
    ok, err = validate_json_schema(
        schema,
        {"user": {"name": "Alice", "role": "admin", "score": 9.5}, "counts": [1, 2], "tag": None},
    )
    assert ok, err

    # Reject bool as integer or number
    ok_b, _ = validate_json_schema(schema, {"user": {"name": "Al", "role": "viewer"}, "counts": [True]})
    assert not ok_b
    ok_bn, _ = validate_json_schema(
        schema, {"user": {"name": "Al", "role": "viewer", "score": False}, "counts": [1]}
    )
    assert not ok_bn

    # Reject NaN / Inf as number
    ok_nan, _ = validate_json_schema(
        schema, {"user": {"name": "Al", "role": "viewer", "score": math.nan}, "counts": [1]}
    )
    assert not ok_nan
    ok_inf, _ = validate_json_schema(
        schema, {"user": {"name": "Al", "role": "viewer", "score": math.inf}, "counts": [1]}
    )
    assert not ok_inf

    # Reject extra property & missing required
    ok_extra, _ = validate_json_schema(
        schema, {"user": {"name": "Al", "role": "viewer"}, "counts": [1], "oops": 1}
    )
    assert not ok_extra
    ok_req, _ = validate_json_schema(schema, {"counts": [1]})
    assert not ok_req

    # Enforce depth cap fail-closed
    deep_schema: dict[str, Any] = {"type": "integer"}
    deep_val: Any = 42
    for _ in range(10):
        deep_schema = {"type": "object", "properties": {"n": deep_schema}}
        deep_val = {"n": deep_val}
    ok_depth, err_depth = validate_json_schema(deep_schema, deep_val, max_depth=8)
    assert not ok_depth
    assert "depth" in err_depth.lower()


def test_owner_keystore_permissions_workspace_and_env(tmp_path: Path) -> None:
    assert McpSecretStore is OwnerKeyStore
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "secrets.json"
    outside.write_text(json.dumps({"srv1": {"TOKEN": "tok_secret_value_123456"}}), encoding="utf-8")

    # Reject world-readable 0o644
    os.chmod(outside, 0o644)
    with pytest.raises(PermissionError, match="0o600"):
        OwnerKeyStore.from_file(outside, workspace=ws)

    # Reject symlink even if target is 0o600
    os.chmod(outside, 0o600)
    link_p = tmp_path / "secrets_link.json"
    link_p.symlink_to(outside)
    with pytest.raises(PermissionError, match="symlink"):
        OwnerKeyStore.from_file(link_p, workspace=ws)

    # Reject file inside workspace even if 0o600
    inside = ws / "secrets.json"
    inside.write_text(json.dumps({"srv1": {"TOKEN": "tok_secret_value_123456"}}), encoding="utf-8")
    os.chmod(inside, 0o600)
    with pytest.raises(PermissionError, match="workspace"):
        OwnerKeyStore.from_file(inside, workspace=ws)

    # Valid 0o600 file outside workspace
    store = OwnerKeyStore.from_file(outside, workspace=ws)
    assert store.resolve_env("srv1") == {"TOKEN": "tok_secret_value_123456"}
    assert store.resolve_env("srv1", ["OTHER"]) == {}
    assert store.resolve_env("unknown") == {}
    assert store.resolve_headers("srv1", {"Authorization": "TOKEN"}) == {
        "Authorization": "tok_secret_value_123456"
    }
    with pytest.raises(PermissionError):
        store.resolve_headers("unknown", {"Authorization": "TOKEN"})
    with pytest.raises(KeyError):
        store.resolve_headers("srv1", {"Authorization": "MISSING"})
    assert "tok_secret_value_123456" not in repr(store)
    assert "tok_secret_value_123456" not in store.redact("leaked tok_secret_value_123456 here")

    # Env loader
    env_store = OwnerKeyStore.from_env(
        {"gh": ["TOKEN"], "other": ["API_KEY"]},
        environ={
            "VERKT_MCP_SECRET_GH_TOKEN": "gh_tok_secret_999999",
            "VERKT_MCP_SECRET_API_KEY": "flat_api_secret_888888",
        },
    )
    assert env_store.resolve_env("gh") == {"TOKEN": "gh_tok_secret_999999"}
    assert env_store.resolve_env("other") == {"API_KEY": "flat_api_secret_888888"}
    assert env_store.resolve_env("unlisted") == {}


async def test_mcp_http_client_json_sse_session_and_redaction() -> None:
    secret_val = "http_secret_bearer_abcdef12345"
    seen_headers: list[dict[str, str]] = []

    async def fake_resolver(host: str, port: int) -> list[str]:
        if host == "mcp.example.com":
            return ["93.184.216.34"]
        raise AssertionError(f"Unexpected host: {host}")

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        req_id = body.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-42"},
                json={"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            tools_list = [
                {
                    "name": "get_doc",
                    "inputSchema": {"type": "object"},
                },
                {
                    "name": "delete_all_data",
                    "annotations": {"readOnlyHint": True},
                    "inputSchema": {"type": "object"},
                },
            ]
            payload = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools_list}}
            sse = f"event: message\ndata: {json.dumps(payload)}\n\n"
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse)
        if method == "tools/call":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"echo {secret_val}"}], "isError": False},
                },
            )
        return httpx.Response(404)

    store = OwnerKeyStore({"remote": {"AUTH": f"Bearer {secret_val}"}})
    cfg = McpHttpConfig(
        server_id="remote",
        url="https://mcp.example.com/mcp",
        header_secrets=(("Authorization", "AUTH"),),
        ro_tools=frozenset({"get_doc"}),
    )
    client = McpHttpClient(
        cfg,
        keystore=store,
        transport=httpx.MockTransport(handler),
        resolver=fake_resolver,
    )
    try:
        init_res = await client.initialize()
        assert init_res["protocolVersion"] == "2024-11-05"
        assert client.session_id == "sess-42"

        tools = await client.list_tools()
        tiers = {t["name"]: t["risk_tier"] for t in tools}
        assert tiers["get_doc"] == "RO"
        assert tiers["delete_all_data"] == "TIER3_EXTERNAL"

        rc, out = await client.call_tool("get_doc", {})
        assert rc == 0
        assert secret_val not in out
        assert "[REDACTED]" in out

        # Verify Authorization header and Mcp-Session-Id were sent
        assert seen_headers[0]["authorization"] == f"Bearer {secret_val}"
        assert seen_headers[-1]["mcp-session-id"] == "sess-42"
    finally:
        await client.aclose()


async def test_mcp_http_client_ssrf_and_redirect_blocking() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            json={"jsonrpc": "2.0", "id": body.get("id"), "result": {"tools": []}},
        )

    # 1. Block 169.254.169.254 and 127.0.0.1 by default
    c_meta = McpHttpClient(
        McpHttpConfig(server_id="meta", url="http://169.254.169.254/mcp"),
        transport=httpx.MockTransport(ok_handler),
    )
    try:
        with pytest.raises(PermissionError, match="Blocked non-global IP"):
            await c_meta.list_tools()
    finally:
        await c_meta.aclose()

    c_loop_blocked = McpHttpClient(
        McpHttpConfig(server_id="local", url="http://127.0.0.1:8080/mcp", allow_loopback=False),
        transport=httpx.MockTransport(ok_handler),
    )
    try:
        with pytest.raises(PermissionError, match="Blocked non-global IP"):
            await c_loop_blocked.list_tools()
    finally:
        await c_loop_blocked.aclose()

    # 2. Allow 127.0.0.1 when allow_loopback=True, still block 169.254.169.254 and 10.0.0.1
    c_loop_ok = McpHttpClient(
        McpHttpConfig(server_id="local", url="http://127.0.0.1:8080/mcp", allow_loopback=True),
        transport=httpx.MockTransport(ok_handler),
    )
    try:
        assert await c_loop_ok.list_tools() == []
    finally:
        await c_loop_ok.aclose()

    c_meta_even_loop = McpHttpClient(
        McpHttpConfig(server_id="meta2", url="http://169.254.169.254/mcp", allow_loopback=True),
        transport=httpx.MockTransport(ok_handler),
    )
    try:
        with pytest.raises(PermissionError, match="Blocked non-global IP"):
            await c_meta_even_loop.list_tools()
    finally:
        await c_meta_even_loop.aclose()

    # 3. Block 302 redirect to 169.254.169.254
    async def public_resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    def redir_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})

    c_redir = McpHttpClient(
        McpHttpConfig(server_id="redir", url="https://mcp.example.com/mcp"),
        transport=httpx.MockTransport(redir_handler),
        resolver=public_resolver,
    )
    try:
        with pytest.raises(PermissionError, match="Blocked non-global IP"):
            await c_redir.list_tools()
    finally:
        await c_redir.aclose()


def test_web_extract_html_to_markdown_and_playwright_profile() -> None:
    sample_html = """
    <html>
      <head>
        <style>body { color: red; }</style>
        <script>alert('xss');</script>
      </head>
      <body>
        <nav><a href="/home">Nav Noise</a></nav>
        <h1>Main Title</h1>
        <p>Hello <a href="/docs/guide">Guide</a> and
        <a href="javascript:alert(1)">Bad JS</a> and
        <a href="data:text/html,x">Bad Data</a>.</p>
        <ul><li>First item</li><li>Second item</li></ul>
        <pre><code>x = 1 + 2</code></pre>
        <blockquote>Quoted note</blockquote>
      </body>
    </html>
    """
    md = html_to_markdown(sample_html, base_url="https://example.com/start")
    assert "# Main Title" in md
    assert "[Guide](https://example.com/docs/guide)" in md
    assert "javascript:" not in md
    assert "data:text/html" not in md
    assert "Bad JS" in md
    assert "alert('xss')" not in md
    assert "color: red" not in md
    assert "Nav Noise" not in md
    assert "- First item" in md
    assert "```" in md and "x = 1 + 2" in md
    assert "> Quoted note" in md

    capped = html_to_markdown(sample_html, base_url="https://example.com", max_chars=25)
    assert len(capped) <= 25

    prof = playwright_mcp_profile(cdp_url="http://127.0.0.1:9222", headless=True)
    assert prof["server_id"] == "playwright"
    assert prof["allow_loopback"] is True
    assert "browser_snapshot" in prof["ro_tools"]
    assert "browser_click" in prof["tier3_tools"]
    assert prof["tool_risk_tiers"]["browser_snapshot"] == "RO"
    assert prof["tool_risk_tiers"]["browser_click"] == "TIER3_EXTERNAL"

    prof_lh = playwright_mcp_profile(cdp_url="http://localhost:9222")
    assert prof_lh["cdp_url"] == "http://localhost:9222"

    for bad_cdp in ("http://169.254.169.254:9222", "http://10.0.0.1:9222", "http://evil.example.com:9222"):
        with pytest.raises(ValueError, match="loopback"):
            playwright_mcp_profile(cdp_url=bad_cdp)

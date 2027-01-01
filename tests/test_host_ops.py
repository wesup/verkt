"""Adversarial and live tests for Sovereign Host Ops plugin (0 mocks at module boundaries)."""

from __future__ import annotations

import asyncio
import os
import stat
import sys
from pathlib import Path

import httpx
import pytest

from verkt.aci.schemas import classify_tool_call
from verkt.domain.models import RiskTier
from verkt_plugins.host_ops import _run_subproc, _web_fetch, build_host_ops_plugin, is_denied_host_path


# ---------------------------------------------------------------------------
# ADV-3: catalog entries match classify_tool_call RO vs TIER3_EXTERNAL
# ---------------------------------------------------------------------------
async def test_catalog_classification_and_network_readonly_gating(tmp_path: Path) -> None:
    cat_full, inv_full = build_host_ops_plugin(readonly=False, allow_network=True)
    by_name = {entry["tool_name"]: entry for entry in cat_full}
    assert set(by_name) == {
        "host.system_info",
        "host.service_status",
        "host.list_dir",
        "host.read_file",
        "host.web_fetch",
        "host.exec_cmd",
        "host.write_file",
        "host.service_ctl",
    }
    for entry in cat_full:
        assert entry["plugin_id"] == "host"
        assert entry["description"]
        assert isinstance(entry["args"], dict)
        tier, paths = classify_tool_call(
            "call_plugin_tool",
            {"plugin_id": "host", "tool_name": entry["tool_name"], "args": {}},
            str(tmp_path),
            plugin_catalog=cat_full,
        )
        assert paths == ()
        assert tier == RiskTier(entry["risk_tier"])

    # allow_network=False omits and blocks host.web_fetch
    cat_no_net, inv_no_net = build_host_ops_plugin(readonly=False, allow_network=False)
    assert "host.web_fetch" not in {e["tool_name"] for e in cat_no_net}
    rc, msg = await inv_no_net("host", "host.web_fetch", {"url": "https://example.com"})
    assert rc != 0 and "unavailable" in msg.lower()

    # readonly=True omits and rejects Tier-3 tools
    cat_ro, inv_ro = build_host_ops_plugin(readonly=True, allow_network=False)
    ro_names = {e["tool_name"] for e in cat_ro}
    assert ro_names == {"host.system_info", "host.service_status", "host.list_dir", "host.read_file"}
    for t3_tool, t3_args in (
        ("host.exec_cmd", {"argv": ["/bin/echo", "hi"]}),
        ("host.write_file", {"path": str(tmp_path / "x.txt"), "content": "nope"}),
        ("host.service_ctl", {"unit": "nginx.service", "action": "restart"}),
    ):
        rc_ro, msg_ro = await inv_ro("host", t3_tool, t3_args)
        assert rc_ro != 0 and "unavailable" in msg_ro.lower()
    assert callable(inv_full)


# ---------------------------------------------------------------------------
# ADV-1: fail-closed path, SSRF, and protected unit boundaries
# ---------------------------------------------------------------------------
async def test_read_file_and_write_file_reject_denied_paths_and_symlinks(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    owner_key = state_dir / "owner.key"
    owner_key.write_text("super-secret-owner-key-material", encoding="utf-8")

    fake_sk = "sk-" + "proj-" + "abcdefghijklmnopqrstuvwxyz123456"
    env_file = tmp_path / ".env"
    env_file.write_text(f"API_KEY={fake_sk}\n", encoding="utf-8")
    link_to_env = tmp_path / "innocent.txt"
    link_to_env.symlink_to(env_file)

    _, inv = build_host_ops_plugin(readonly=False, allow_network=False, deny_paths=(str(state_dir),))

    # Denied path checks (lexical + realpath + secret + hard-blocked)
    assert is_denied_host_path("/proc/self/environ")
    assert is_denied_host_path("/etc/shadow")
    assert is_denied_host_path(str(tmp_path / ".ssh" / "id_rsa"))
    assert is_denied_host_path(str(tmp_path / ".kube" / "config"))
    assert is_denied_host_path(str(link_to_env))
    assert is_denied_host_path(str(owner_key), deny_paths=(str(state_dir),))
    assert is_denied_host_path("")
    assert is_denied_host_path("foo\x00bar")

    for forbidden in ("/proc/self/environ", str(link_to_env), str(owner_key)):
        rc, out = await inv("host", "host.read_file", {"path": forbidden})
        assert rc != 0, f"Expected denial for {forbidden}, got rc=0 out={out!r}"
        assert "denied" in out.lower()

    # write_file rejects symlink target even if pointing to a normal file
    normal_target = tmp_path / "normal.txt"
    normal_target.write_text("original\n", encoding="utf-8")
    sym_target = tmp_path / "link_normal.txt"
    sym_target.symlink_to(normal_target)
    rc_w, out_w = await inv("host", "host.write_file", {"path": str(sym_target), "content": "hacked"})
    assert rc_w != 0 and "symlink" in out_w.lower()
    assert normal_target.read_text(encoding="utf-8") == "original\n"


async def test_web_fetch_rejects_ssrf_and_redirect_to_loopback() -> None:
    _, inv = build_host_ops_plugin(readonly=True, allow_network=True)

    # IPv4-mapped IPv6 loopback and cloud metadata IP must be rejected fail-closed
    for bad_url in (
        "http://[::ffff:127.0.0.1]/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/health",
        "http://10.0.0.1/internal",
        "file:///etc/passwd",
        "ftp://example.com/data",
    ):
        rc, out = await inv("host", "host.web_fetch", {"url": bad_url})
        assert rc != 0, f"Expected SSRF block for {bad_url}, got rc=0 out={out!r}"

    # Invalid ports must fail closed without uncaught ValueError
    for bad_port_url in ("http://example.com:99999/", "http://example.com:abc/"):
        rc_p, out_p = await inv("host", "host.web_fetch", {"url": bad_port_url})
        assert rc_p != 0 and "blocked" in out_p.lower()

    # Redirect from a global IP to 127.0.0.1 must be blocked on hop re-validation
    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://127.0.0.1:8080/secret"})

    transport = httpx.MockTransport(_redirect_handler)
    rc_r, out_r = await _web_fetch("http://93.184.216.34/start", _transport=transport)
    assert rc_r != 0
    assert "non-global" in out_r.lower() or "blocked" in out_r.lower()


async def test_service_ctl_and_exec_cmd_reject_protected_units() -> None:
    _, inv = build_host_ops_plugin(
        readonly=False, allow_network=False, protected_units=("postgres*", "custom-daemon.service"),
    )
    protected = (
        "sshd.service",
        "ssh",
        "systemd-journald.service",
        "verkt-telegram.service",
        "dbus.service",
        "postgresql.service",
        "custom-daemon",
    )
    for unit in protected:
        rc, out = await inv("host", "host.service_ctl", {"unit": unit, "action": "restart"})
        assert rc != 0, f"Expected protected block for {unit}"
        assert "protected" in out.lower()

    # exec_cmd calling systemctl/service on protected unit also blocked
    rc_e, out_e = await inv("host", "host.exec_cmd", {"argv": ["systemctl", "stop", "sshd.service"]})
    assert rc_e != 0 and "protected" in out_e.lower()

    # Invalid unit name / flag injection rejected
    rc_bad, _ = await inv("host", "host.service_ctl", {"unit": "--force", "action": "stop"})
    assert rc_bad != 0


# ---------------------------------------------------------------------------
# Live functional verification of RO + Tier-3 host tools
# ---------------------------------------------------------------------------
async def test_live_host_ops_tools_work_and_redact_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VERKT_TEST_SECRET", "top-secret-val")
    monkeypatch.setenv("MY_CUSTOM_TOKEN", "tok-secret-val")

    _, inv = build_host_ops_plugin(readonly=False, allow_network=False)

    # host.system_info
    rc_sys, out_sys = await inv("host", "host.system_info", {})
    assert rc_sys == 0
    assert "=== uname" in out_sys

    # host.write_file (create + preserve mode + patch)
    target = tmp_path / "note.txt"
    rc_w1, _ = await inv("host", "host.write_file", {"path": str(target), "content": "line1\nline2\n"})
    assert rc_w1 == 0
    os.chmod(target, 0o640)
    rc_w2, _ = await inv(
        "host", "host.write_file", {"path": str(target), "old_text": "line2", "new_text": "line2_updated"},
    )
    assert rc_w2 == 0
    assert stat.S_IMODE(target.stat().st_mode) == 0o640

    # host.list_dir
    rc_ls, out_ls = await inv("host", "host.list_dir", {"path": str(tmp_path), "limit": 50})
    assert rc_ls == 0 and "note.txt" in out_ls

    # host.read_file (with secret redaction)
    fake_sk = "sk-" + "proj-" + "abcdefghijklmnopqrstuvwxyz123456"
    secret_note = tmp_path / "app.log"
    secret_note.write_text(f"ok line\nAPI_KEY={fake_sk}\n", encoding="utf-8")
    rc_rf, out_rf = await inv("host", "host.read_file", {"path": str(secret_note), "start_line": 1, "end_line": 10})
    assert rc_rf == 0
    assert "ok line" in out_rf
    assert fake_sk not in out_rf
    assert "[REDACTED]" in out_rf

    # Huge int timeout_sec must fail closed without OverflowError
    rc_ov, out_ov = await inv("host", "host.exec_cmd", {"argv": [sys.executable, "-c", "pass"], "timeout_sec": 10**400})
    assert rc_ov != 0 and "timeout_sec" in out_ov

    # host.exec_cmd (shell=False, env stripped)
    rc_ex, out_ex = await inv(
        "host",
        "host.exec_cmd",
        {
            "argv": [
                sys.executable,
                "-c",
                "import os; print('V=' + os.environ.get('VERKT_TEST_SECRET', 'MISSING') "
                "+ ' T=' + os.environ.get('MY_CUSTOM_TOKEN', 'MISSING'))",
            ],
            "cwd": str(tmp_path),
            "timeout_sec": 10,
        },
    )
    assert rc_ex == 0
    assert "V=MISSING T=MISSING" in out_ex


def _is_pid_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.exists():
        raw = stat_p.read_text(encoding="utf-8", errors="replace")
        rparen = raw.rfind(")")
        if rparen != -1 and raw[rparen + 2 : rparen + 3] == "Z":
            return True
    return False


# ---------------------------------------------------------------------------
# ADV-3: _run_subproc kills entire process group on timeout and cancellation
# ---------------------------------------------------------------------------
async def test_adv3_run_subproc_kills_process_group_on_timeout_and_cancel(tmp_path: Path) -> None:
    # 1. Timeout kills both parent sh and spawned sleep child in the same process group
    pid_file_to = tmp_path / "child_to.pid"
    rc_to, out_to = await _run_subproc(
        ["sh", "-c", f"sleep 30 & echo $! > {str(pid_file_to)!r}; wait"],
        timeout_sec=0.35,
    )
    assert rc_to == 124
    assert "timed out" in out_to.lower()
    await asyncio.sleep(0.05)
    child_pid_to = int(pid_file_to.read_text(encoding="utf-8").strip())
    assert _is_pid_dead(child_pid_to)

    # 2. asyncio.CancelledError kills entire process group and re-raises CancelledError
    pid_file_cancel = tmp_path / "child_cancel.pid"
    task = asyncio.create_task(
        _run_subproc(
            ["sh", "-c", f"sleep 30 & echo $! > {str(pid_file_cancel)!r}; wait"],
            timeout_sec=30.0,
        ),
    )
    for _ in range(50):
        if pid_file_cancel.exists() and pid_file_cancel.read_text(encoding="utf-8").strip():
            break
        await asyncio.sleep(0.02)
    assert pid_file_cancel.exists()
    child_pid_cancel = int(pid_file_cancel.read_text(encoding="utf-8").strip())
    pgid_cancel = os.getpgid(child_pid_cancel)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.05)
    assert _is_pid_dead(child_pid_cancel)
    assert _is_pid_dead(pgid_cancel)

"""Tests for Wave D4: scripts/install_wsl.sh and docs/WSL2_SETUP.md."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

from verkt_plugins.profile_topics import load_topics_config

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SCRIPT = REPO_ROOT / "scripts" / "install_wsl.sh"
SETUP_DOC = REPO_ROOT / "docs" / "WSL2_SETUP.md"


def _clean_env(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["XDG_CONFIG_HOME"] = str(home / ".config")
    env["XDG_STATE_HOME"] = str(home / ".local" / "state")
    return env


def test_install_wsl_bash_syntax_and_limits() -> None:
    assert INSTALL_SCRIPT.is_file()
    assert os.access(INSTALL_SCRIPT, os.X_OK), "scripts/install_wsl.sh must be executable"
    lines = INSTALL_SCRIPT.read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 260, f"install_wsl.sh exceeds 260L cap ({len(lines)}L)"
    res = subprocess.run(
        ["bash", "-n", str(INSTALL_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"


def test_install_wsl_dry_run_zero_side_effects(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    env = _clean_env(tmp_path)

    res = subprocess.run(
        [
            "bash",
            str(INSTALL_SCRIPT),
            "--dry-run",
            "--non-interactive",
            "--enable-win-ops",
            "--state-dir",
            str(state_dir),
            "--workspace",
            str(ws_dir),
            "--repo-dir",
            str(REPO_ROOT),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"dry-run failed: stdout={res.stdout}\nstderr={res.stderr}"
    assert "--enable-win-ops" in res.stdout
    assert not state_dir.exists(), "--dry-run must create ZERO files or directories in state_dir"
    assert not (tmp_path / "home" / ".config").exists(), "--dry-run must not create systemd config files"


def test_install_wsl_idempotent_preserves_existing_configs(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    ws_dir = tmp_path / "ws"
    state_dir.mkdir(mode=0o700)
    ws_dir.mkdir()

    topics_file = state_dir / "topics.json"
    sentinel_topics = '{"topics": [{"topic_id": "custom-sentinel", "workspace": "/tmp"}]}\n'
    topics_file.write_text(sentinel_topics, encoding="utf-8")

    env_file = state_dir / "verkt.env"
    sentinel_env = 'VERKT_TG_BOT_TOKEN="sentinel-secret-do-not-overwrite"\n'
    env_file.write_text(sentinel_env, encoding="utf-8")
    env_file.chmod(0o600)

    env = _clean_env(tmp_path)
    res = subprocess.run(
        [
            "bash",
            str(INSTALL_SCRIPT),
            "--non-interactive",
            "--enable-win-ops",
            "--skip-venv",
            "--state-dir",
            str(state_dir),
            "--workspace",
            str(ws_dir),
            "--repo-dir",
            str(REPO_ROOT),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"idempotent install failed: stdout={res.stdout}\nstderr={res.stderr}"
    assert topics_file.read_text(encoding="utf-8") == sentinel_topics
    assert env_file.read_text(encoding="utf-8") == sentinel_env
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    unit_file = tmp_path / "home" / ".config" / "systemd" / "user" / "verkt-bot.service"
    launcher = state_dir / "start-verkt.sh"
    if Path("/run/systemd/system").is_dir():
        assert unit_file.is_file()
        assert "--enable-win-ops" in unit_file.read_text(encoding="utf-8")
    else:
        assert launcher.is_file()
        assert stat.S_IMODE(launcher.stat().st_mode) == 0o700
        assert "--enable-win-ops" in launcher.read_text(encoding="utf-8")


def test_install_wsl_fresh_generates_valid_topics_and_env(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    env = _clean_env(tmp_path)

    res = subprocess.run(
        [
            "bash",
            str(INSTALL_SCRIPT),
            "--non-interactive",
            "--skip-venv",
            "--state-dir",
            str(state_dir),
            "--workspace",
            str(ws_dir),
            "--repo-dir",
            str(REPO_ROOT),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, f"fresh install failed: stdout={res.stdout}\nstderr={res.stderr}"
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((state_dir / "verkt.env").stat().st_mode) == 0o600

    registry = load_topics_config(state_dir / "topics.json", state_dir=state_dir)
    prof = registry.get("default")
    assert prof is not None
    assert prof.workspace == ws_dir.resolve()


def test_install_wsl_rejects_unknown_flag_fail_closed() -> None:
    res = subprocess.run(
        ["bash", str(INSTALL_SCRIPT), "--definitely-unknown-flag"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode != 0


def test_wsl2_setup_doc_requirements() -> None:
    assert SETUP_DOC.is_file()
    content = SETUP_DOC.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert len(lines) > 20
    assert len(lines) <= 180, f"docs/WSL2_SETUP.md exceeds 180L cap ({len(lines)}L)"
    for required in ("--enable-win-ops", "deny_paths", "BoundaryFacts", "skydesk", "OwnerKeyStore", "Rollback"):
        assert required in content, f"Missing expected section/term {required!r} in docs/WSL2_SETUP.md"

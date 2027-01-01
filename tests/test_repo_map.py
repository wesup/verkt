"""Tests for AST/regex repo_map plugin (cache, symlink escape, ReDoS budget, RO tier)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from verkt.aci.schemas import classify_tool_call
from verkt.domain.models import RiskTier
from verkt_plugins.repo_map import RepoMapCache, build_repo_map, build_repo_map_plugin


def test_multilang_extraction_and_focus_ranking(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        "MAX_RETRIES = 3\n"
        "API_VERSION: str = 'v1'\n\n"
        "class Engine:\n"
        "    def start(self, port: int = 8080) -> bool:\n"
        "        return True\n\n"
        "async def run_job(job_id: str, *args: str) -> None:\n"
        "    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "web.ts").write_text(
        "export interface Config { host: string; }\n"
        "export class Router {}\n"
        "export async function fetchUsers(limit: number) { return []; }\n"
        "export const DEFAULT_TTL = 60;\n",
        encoding="utf-8",
    )
    (tmp_path / "srv.go").write_text(
        "package main\n"
        "type Server struct{}\n"
        "func (s *Server) Handle(req string) error { return nil }\n",
        encoding="utf-8",
    )
    (tmp_path / "lib.rs").write_text(
        "pub struct Worker {}\n"
        "pub trait Runner {}\n"
        "pub async fn execute<T>(item: T) -> bool { true }\n",
        encoding="utf-8",
    )
    (tmp_path / "schema.sql").write_text(
        "CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY);\n"
        "CREATE VIEW active_users AS SELECT * FROM users;\n"
        "CREATE INDEX idx_users_id ON users(id);\n",
        encoding="utf-8",
    )

    res = build_repo_map(tmp_path, max_tokens=2000, focus_paths=("schema.sql",))
    assert res.files_scanned == 5
    assert res.files_included == 5
    assert res.truncated is False
    assert res.text.startswith("schema.sql:\n")
    for expected in (
        "class Engine",
        "method Engine.start",
        "function run_job",
        "const MAX_RETRIES",
        "const API_VERSION",
        "interface Config",
        "function fetchUsers",
        "const DEFAULT_TTL",
        "struct Server",
        "function Handle",
        "struct Worker",
        "trait Runner",
        "function execute",
        "table users",
        "view active_users",
        "index idx_users_id",
    ):
        assert expected in res.text, f"Missing {expected!r} in:\n{res.text}"


def test_repo_map_cache_hit_invalidation_and_eviction(tmp_path: Path) -> None:
    f1 = tmp_path / "alpha.py"
    f2 = tmp_path / "beta.py"
    f1.write_text("def alpha_fn(x: int) -> int:\n    return x\n", encoding="utf-8")
    f2.write_text("def beta_fn() -> None:\n    pass\n", encoding="utf-8")

    cache = RepoMapCache()
    r1 = build_repo_map(tmp_path, cache=cache)
    assert r1.files_scanned == 2
    assert r1.files_cached == 0
    assert len(cache) == 2

    r2 = build_repo_map(tmp_path, cache=cache)
    assert r2.files_scanned == 2
    assert r2.files_cached == 2
    assert r2.text == r1.text

    # Modify f1 -> cache miss on f1, cache hit on f2
    f1.write_text("def alpha_fn_v2(x: int, y: int) -> int:\n    return x + y\n", encoding="utf-8")
    st = f1.stat()
    os.utime(f1, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    r3 = build_repo_map(tmp_path, cache=cache)
    assert r3.files_scanned == 2
    assert r3.files_cached == 1
    assert "alpha_fn_v2" in r3.text

    # Delete f2 -> evicted from cache
    f2.unlink()
    r4 = build_repo_map(tmp_path, cache=cache)
    assert r4.files_scanned == 1
    assert r4.files_cached == 1
    assert len(cache) == 1
    assert "beta_fn" not in r4.text


def test_symlink_escape_and_redos_budget(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()

    secret_outside = outside / "leaked.py"
    secret_outside.write_text("def OUTSIDE_SECRET_FN():\n    pass\n", encoding="utf-8")
    (ws / "escape.py").symlink_to(secret_outside)
    if Path("/etc/passwd").exists():
        (ws / "passwd.py").symlink_to(Path("/etc/passwd"))

    # Secret files, skipped dirs, binary file, and oversized file must be ignored
    (ws / ".env").write_text("SECRET_KEY=1234567890\n", encoding="utf-8")
    (ws / "prod.pem").write_text("def SHOULD_NOT_SCAN(): pass\n", encoding="utf-8")
    (ws / ".git").mkdir()
    (ws / ".git" / "hook.py").write_text("def GIT_INTERNAL(): pass\n", encoding="utf-8")
    (ws / "binary.py").write_bytes(b"def fake(): pass\x00\x01\x02\x03")
    (ws / "huge.py").write_text("X = 1\n" * 60_000, encoding="utf-8")

    # 50KB adversarial input for regex extractors (ReDoS budget < 100ms)
    adv_ts = ("export   async   function   " + "a" * 200 + "(" + "x," * 100 + "\n") * 200
    assert len(adv_ts.encode("utf-8")) > 50_000
    (ws / "adv.ts").write_text(adv_ts, encoding="utf-8")
    (ws / "good.py").write_text(
        "\n".join(f"def func_{i}(a: int, b: str) -> None:\n    pass" for i in range(40)),
        encoding="utf-8",
    )

    t0 = time.monotonic()
    res = build_repo_map(ws, max_tokens=40)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    assert elapsed_ms < 100.0, f"ReDoS / scan budget exceeded: {elapsed_ms:.1f}ms"
    assert "OUTSIDE_SECRET_FN" not in res.text
    assert "GIT_INTERNAL" not in res.text
    assert "SECRET_KEY" not in res.text
    assert "binary.py" not in res.text
    assert "huge.py" not in res.text
    assert res.truncated is True
    assert res.estimated_tokens <= 40
    assert len(res.text) <= 40 * 4
    assert "[truncated]" in res.text


async def test_repo_map_plugin_ro_tier_and_validation(tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("def greet(name: str) -> str:\n    return name\n", encoding="utf-8")
    catalog, invoker = build_repo_map_plugin(tmp_path)
    assert len(catalog) == 1
    assert catalog[0]["plugin_id"] == "repo"
    assert catalog[0]["tool_name"] == "repo.map"
    assert catalog[0]["risk_tier"] == "RO"

    tier, paths = classify_tool_call(
        "call_plugin_tool",
        {"plugin_id": "repo", "tool_name": "repo.map", "args": {"max_tokens": 500}},
        str(tmp_path),
        plugin_catalog=catalog,
    )
    assert tier == RiskTier.RO
    assert paths == ()

    rc, out = await invoker("repo", "repo.map", {"max_tokens": 500, "focus_paths": ["mod.py"]})
    assert rc == 0
    assert "greet" in out

    # Fail-closed on bool max_tokens (LR-001)
    rc_bad, msg_bad = await invoker("repo", "repo.map", {"max_tokens": True})
    assert rc_bad != 0 and "max_tokens" in msg_bad

    with pytest.raises(ValueError):
        build_repo_map(tmp_path, max_tokens=True)  # type: ignore[arg-type]

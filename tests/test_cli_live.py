"""Live subprocess tests for Verkt CLI (cold-start, lazy imports, memory, audit, fail-closed)."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import verkt
from verkt.domain import MemoryFact, TrustLevel
from verkt.memory import BitemporalMemoryStore
from verkt.storage import SqliteEngine, SqliteSecurityAuditStore


def _run_cli(*args: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "verkt.cli", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


async def _seed_memory_and_audit(db_path: Path) -> None:
    eng = SqliteEngine(db_path)
    try:
        await eng.migrate()
        store = BitemporalMemoryStore(eng)
        await store.upsert(
            MemoryFact(
                fact_id="f1",
                namespace="ns1",
                entity_key="lang_a",
                value_text="Python 3.12 sovereign harness",
                source_kind="user_explicit",
                provenance_ref="test:1",
                trust_level=TrustLevel.TRUSTED,
                valid_from_ms=1000,
                tx_from_ms=1000,
            )
        )
        await store.upsert(
            MemoryFact(
                fact_id="f2",
                namespace="ns1",
                entity_key="lang_b",
                value_text="  python  3.12   sovereign harness ",
                source_kind="agent_observed",
                provenance_ref="test:2",
                trust_level=TrustLevel.TRUSTED,
                valid_from_ms=2000,
                tx_from_ms=2000,
            )
        )
        await store.upsert(
            MemoryFact(
                fact_id="fq1",
                namespace="ns1",
                entity_key="untrusted_note",
                value_text="quarantined payload",
                source_kind="tool_output",
                provenance_ref="test:q",
                trust_level=TrustLevel.QUARANTINED,
                valid_from_ms=3000,
                tx_from_ms=3000,
            )
        )
        audit = SqliteSecurityAuditStore(eng)
        await audit.log_event("PEP_ALLOW", {"tool": "read_file"}, now_ms=4000)
    finally:
        await eng.close()


def test_cli_version_cold_start_and_output() -> None:
    # Warm filesystem/pycache once, then measure cold-start wall clock
    _run_cli("--version")
    t0 = time.perf_counter()
    res = _run_cli("--version")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.returncode == 0, res.stderr
    assert f"verkt {verkt.__version__}" in res.stdout.strip()
    assert elapsed_ms < 120.0, f"Cold start too slow: {elapsed_ms:.1f}ms"


def test_cli_version_lazy_imports_no_heavy_deps() -> None:
    code = (
        "import sys, verkt.cli; "
        "rc = verkt.cli.main(['--version']); "
        "assert rc == 0; "
        "loaded = [m for m in ('pydantic', 'httpx', 'sqlite3') if m in sys.modules]; "
        "assert not loaded, f'Heavy modules loaded on --version: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10.0, check=False)
    assert res.returncode == 0, res.stderr


def test_cli_memory_recall_dream_rollback_live(tmp_path: Path) -> None:
    db = tmp_path / "verkt.db"
    asyncio.run(_seed_memory_and_audit(db))

    # 1. Recall trusted facts (default excludes quarantined)
    r_rec = _run_cli("memory", "recall", "--db", str(db), "--namespace", "ns1", "--query", "sovereign")
    assert r_rec.returncode == 0, r_rec.stderr
    facts = json.loads(r_rec.stdout)
    assert len(facts) == 2
    assert {f["fact_id"] for f in facts} == {"f1", "f2"}

    # 2. Recall with --include-quarantined and no query
    r_q = _run_cli("memory", "recall", "--db", str(db), "--namespace", "ns1", "--include-quarantined")
    assert r_q.returncode == 0, r_q.stderr
    all_facts = json.loads(r_q.stdout)
    assert {f["fact_id"] for f in all_facts} == {"f1", "f2", "fq1"}

    # 3. Dream consolidation deduplicates f1/f2
    r_drm = _run_cli("memory", "dream", "--db", str(db), "--namespace", "ns1")
    assert r_drm.returncode == 0, r_drm.stderr
    dream = json.loads(r_drm.stdout)
    assert dream["namespace"] == "ns1"
    assert dream["consolidated_count"] == 1
    assert dream["dream_id"]
    assert dream["state_hash_before"] != dream["state_hash_after"]

    # After dream, only 1 active trusted fact remains
    r_after = _run_cli("memory", "recall", "--db", str(db), "--namespace", "ns1")
    assert r_after.returncode == 0, r_after.stderr
    assert len(json.loads(r_after.stdout)) == 1

    # 4. Rollback restores original 2 active trusted facts
    r_rb = _run_cli("memory", "rollback", "--db", str(db), "--dream-id", dream["dream_id"])
    assert r_rb.returncode == 0, r_rb.stderr
    assert json.loads(r_rb.stdout) == {"rolled_back": dream["dream_id"]}

    r_restored = _run_cli("memory", "recall", "--db", str(db), "--namespace", "ns1")
    assert r_restored.returncode == 0, r_restored.stderr
    assert {f["fact_id"] for f in json.loads(r_restored.stdout)} == {"f1", "f2"}


def test_cli_audit_live(tmp_path: Path) -> None:
    db = tmp_path / "verkt.db"
    asyncio.run(_seed_memory_and_audit(db))

    res = _run_cli("audit", "--db", str(db), "--limit", "10")
    assert res.returncode == 0, res.stderr
    events = json.loads(res.stdout)
    assert len(events) == 1
    assert events[0]["event_type"] == "PEP_ALLOW"
    assert json.loads(events[0]["detail_json"]) == {"tool": "read_file"}


def test_cli_serve_sigterm_clean_shutdown(tmp_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="vcli-") as td:
        sock_dir = Path(td) / "r"
        sock_dir.mkdir(mode=0o700)
        os.chmod(sock_dir, 0o700)
        sock_path = sock_dir / "verkt.sock"
        db = tmp_path / "serve.db"

        proc = subprocess.Popen(
            [sys.executable, "-m", "verkt.cli", "serve", "--socket", str(sock_path), "--db", str(db)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not sock_path.exists():
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
            if not sock_path.exists():
                err = proc.stderr.read() if proc.stderr else ""
                raise AssertionError(f"Socket not created; rc={proc.poll()} stderr={err}")
            proc.send_signal(signal.SIGTERM)
            rc = proc.wait(timeout=5.0)
            assert rc == 0
            assert not sock_path.exists()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)


def test_cli_fail_closed_invalid_args(tmp_path: Path) -> None:
    db = tmp_path / "verkt.db"
    asyncio.run(_seed_memory_and_audit(db))

    # --limit 0 on recall
    r1 = _run_cli("memory", "recall", "--db", str(db), "--namespace", "ns1", "--limit", "0")
    assert r1.returncode != 0 and r1.stderr.strip()

    # --limit 0 on audit
    r2 = _run_cli("audit", "--db", str(db), "--limit", "0")
    assert r2.returncode != 0 and r2.stderr.strip()

    # Unknown subcommand
    r3 = _run_cli("nonexistent_cmd")
    assert r3.returncode != 0 and r3.stderr.strip()

    # Unknown dream-id on rollback
    r4 = _run_cli("memory", "rollback", "--db", str(db), "--dream-id", "no-such-dream")
    assert r4.returncode != 0 and r4.stderr.strip()

    # Non-existent parent directory for --db
    r5 = _run_cli("audit", "--db", str(tmp_path / "no_such_dir" / "verkt.db"))
    assert r5.returncode != 0 and r5.stderr.strip()

    # `verkt memory` without subcommand -> clean exit 2, no AttributeError
    r6 = _run_cli("memory")
    assert r6.returncode == 2 and r6.stderr.strip() and "AttributeError" not in r6.stderr


def test_cli_gate_live(tmp_path: Path) -> None:
    repo = tmp_path / "wt"
    repo.mkdir()
    git_env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com",
               "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com"}

    def _git(*args: str) -> None:
        r = subprocess.run(["git", *args], cwd=str(repo), env=git_env, capture_output=True, text=True, timeout=10.0)
        assert r.returncode == 0, r.stderr

    _git("init")
    (repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    _git("add", "app.py")
    _git("commit", "-m", "init")

    # 1. Clean edit -> rc 0, passed=True, no violations
    (repo / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b + 0\n", encoding="utf-8")
    r_ok = _run_cli("gate", "--worktree", str(repo), "--base", "HEAD")
    assert r_ok.returncode == 0, r_ok.stderr
    data_ok = json.loads(r_ok.stdout)
    assert data_ok == {"passed": True, "violations": []}

    # 2. Adversarial `assert True` -> rc 1, passed=False, violation reported
    (repo / "test_bad.py").write_text("def test_noop():\n    assert True\n", encoding="utf-8")
    r_bad = _run_cli("gate", "--worktree", str(repo), "--base", "HEAD")
    assert r_bad.returncode == 1, r_bad.stdout
    data_bad = json.loads(r_bad.stdout)
    assert data_bad["passed"] is False
    assert any("assert True" in v for v in data_bad["violations"])

    # 3. Non-existent worktree -> fail-closed rc != 0
    r_missing = _run_cli("gate", "--worktree", str(tmp_path / "does-not-exist"))
    assert r_missing.returncode != 0 and r_missing.stderr.strip()

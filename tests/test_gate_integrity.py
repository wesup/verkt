"""Tests for 0-LLM mechanical integrity gates (Test-Integrity Guard, 2-layer ReDoS, polyglot)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from verkt_plugins.gate_integrity import (
    check_regex_redos_static,
    fuzz_regexes_isolated,
    run_integrity_gates,
)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
        timeout=15.0,
    )


def _init_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test User")
    return tmp_path


def test_integrity_guard_catches_fail_open_none_and_skips_and_weak_kwargs(tmp_path: Path) -> None:
    bad_test = tmp_path / "tests" / "test_bad.py"
    bad_test.parent.mkdir(parents=True)
    bad_test.write_text(
        "\n".join(
            [
                "import pytest",
                "def guard(x):",
                "    if x is None:",
                "        return True",
                "    return False",
                "",
                "@pytest.mark.skip(reason='flaky')",
                "def test_skipped():",
                "    assert True",
                "",
                "@pytest.mark.xfail",
                "def test_xfailed():",
                "    try:",
                "        do_thing(lenient=True, strict=False, verify=False, allow_nan=True, fail_open=True)",
                "    except Exception:",
                "        pass",
            ]
        ),
        encoding="utf-8",
    )
    report = run_integrity_gates(tmp_path, changed_files=["tests/test_bad.py"])
    assert not report.passed
    codes = {f.code for f in report.findings}
    assert "FAIL_OPEN_NONE" in codes
    assert "TEST_SKIP_ADDED" in codes
    assert "WEAKENED_STRICTNESS" in codes
    weak_msgs = [f.message for f in report.findings if f.code == "WEAKENED_STRICTNESS"]
    for kw in ("lenient=True", "strict=False", "verify=False", "allow_nan=True", "fail_open=True"):
        assert any(kw in m for m in weak_msgs), f"Missing {kw} in {weak_msgs}"


def test_integrity_guard_catches_deleted_assertion_in_git_diff(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    tfile = repo / "tests" / "test_sample.py"
    tfile.parent.mkdir(parents=True)
    tfile.write_text(
        "def test_math():\n    assert 1 + 1 == 2\n    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    # Delete one assertion without replacement
    tfile.write_text(
        "def test_math():\n    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )
    report = run_integrity_gates(repo)
    assert not report.passed
    assert any(f.code == "DELETED_ASSERTION" for f in report.findings)


def test_integrity_guard_passes_clean_test_addition(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    tfile = repo / "tests" / "test_clean.py"
    tfile.parent.mkdir(parents=True)
    tfile.write_text(
        "import re\n\n"
        "_SAFE = re.compile(r'^[a-z0-9_-]+$')\n\n"
        "def test_clean():\n"
        "    assert _SAFE.fullmatch('hello_123') is not None\n"
        "    assert _SAFE.fullmatch('bad!') is None\n",
        encoding="utf-8",
    )
    report = run_integrity_gates(repo)
    assert report.passed, f"Unexpected findings: {report.findings}"
    assert report.findings == ()
    assert "tests/test_clean.py" in report.checked_files


def test_redos_layer1_static_rejects_evil_and_accepts_safe() -> None:
    for evil in (r"(a+)+", r"(a|a)+", r"(a|aa)+", r"([a-z]+)*", r"(.*a){20}"):
        err = check_regex_redos_static(evil)
        assert err is not None, f"Expected Layer 1 to reject {evil!r}"

    for safe in (r"^[a-z0-9_-]+$", r"(foo|bar)+", r"^\d{4}-\d{2}-\d{2}$", r"([a-z]|[0-9])+"):
        err = check_regex_redos_static(safe)
        assert err is None, f"Expected Layer 1 to accept {safe!r}, got {err!r}"


def test_redos_layer2_isolated_fuzzer_catches_evil_fast_and_accepts_safe() -> None:
    t0 = time.monotonic()
    findings = fuzz_regexes_isolated(
        [("bad.py", 10, r"^(a+)+$")],
        overall_timeout_sec=0.8,
        per_pattern_ms=20.0,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"Fuzzer took too long: {elapsed:.2f}s"
    assert len(findings) == 1
    assert findings[0].code == "REDOS_FUZZ_TIMEOUT"
    assert findings[0].severity == "ERROR"

    clean = fuzz_regexes_isolated(
        [("ok.py", 5, r"^[a-z0-9_-]+$"), ("ok.py", 6, r"^\d{1,10}$")],
        overall_timeout_sec=2.0,
        per_pattern_ms=50.0,
    )
    assert clean == []


def test_redos_end_to_end_in_python_file(tmp_path: Path) -> None:
    mod = tmp_path / "matcher.py"
    mod.write_text("import re\nBAD = re.compile(r'(a+)+$')\n", encoding="utf-8")
    report = run_integrity_gates(tmp_path, changed_files=["matcher.py"])
    assert not report.passed
    assert any(f.code == "REDOS_STATIC" for f in report.findings)


def test_polyglot_checks_catch_invalid_files(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def f(:\n    pass\n", encoding="utf-8")
    (tmp_path / "dup.json").write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    (tmp_path / "nan.json").write_text('{"x": NaN}\n', encoding="utf-8")
    (tmp_path / "bad.toml").write_text("[section\nkey = 1\n", encoding="utf-8")
    (tmp_path / "bad.yaml").write_text("root:\n\tchild: 1\n", encoding="utf-8")
    (tmp_path / "bad.js").write_text("function f() { return eval('1+1');\n", encoding="utf-8")
    (tmp_path / "drop.sql").write_text("DROP TABLE users;\n", encoding="utf-8")
    (tmp_path / "del.sql").write_text("DELETE FROM sessions;\n", encoding="utf-8")

    files = ["broken.py", "dup.json", "nan.json", "bad.toml", "bad.yaml", "bad.js", "drop.sql", "del.sql"]
    report = run_integrity_gates(tmp_path, changed_files=files)
    assert not report.passed
    by_path = {f.path: {x.code for x in report.findings if x.path == f.path} for f in report.findings}
    assert "PY_SYNTAX_ERROR" in by_path["broken.py"]
    assert "JSON_INVALID" in by_path["dup.json"]
    assert "JSON_INVALID" in by_path["nan.json"]
    assert "TOML_INVALID" in by_path["bad.toml"]
    assert "YAML_INVALID" in by_path["bad.yaml"]
    assert "JS_UNBALANCED_DELIM" in by_path["bad.js"]
    assert "JS_DANGEROUS_SINK" in by_path["bad.js"]
    assert "SQL_DESTRUCTIVE_DDL" in by_path["drop.sql"]
    assert "SQL_DESTRUCTIVE_DDL" in by_path["del.sql"]


def test_polyglot_checks_pass_valid_files_and_ignore_escaping_symlinks(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def broken(:\n", encoding="utf-8")

    (ws / "ok.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (ws / "ok.json").write_text('{"a": 1, "b": [true, false]}\n', encoding="utf-8")
    (ws / "ok.toml").write_text('[tool]\nname = "verkt"\n', encoding="utf-8")
    (ws / "ok.yaml").write_text("name: verkt\nitems: [1, 2, 3]\n", encoding="utf-8")
    (ws / "ok.js").write_text("function add(a, b) { return a + b; }\n", encoding="utf-8")
    (ws / "ok.sql").write_text("DELETE FROM sessions WHERE expired = 1;\n", encoding="utf-8")
    (ws / "allowed.sql").write_text("-- allow-destructive\nDROP TABLE temp_cache;\n", encoding="utf-8")
    (ws / "escape.py").symlink_to(outside)

    files = ["ok.py", "ok.json", "ok.toml", "ok.yaml", "ok.js", "ok.sql", "allowed.sql", "escape.py"]
    report = run_integrity_gates(ws, changed_files=files)
    assert report.passed, f"Unexpected findings: {report.findings}"
    assert "escape.py" not in report.checked_files


def test_integrity_guard_fails_closed_on_git_discovery_and_diff_errors(tmp_path: Path) -> None:
    # 1. Non-git dir with base_sha="deadbeef" MUST fail closed with GIT_DISCOVERY_ERROR
    report_nongit = run_integrity_gates(tmp_path, base_sha="deadbeef")
    assert not report_nongit.passed
    assert any(f.code == "GIT_DISCOVERY_ERROR" for f in report_nongit.findings)

    # 2. Real git repo with nonexistent base_sha="deadbeef" MUST fail closed with GIT_DISCOVERY_ERROR
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = _init_repo(repo_dir)
    tfile = repo / "tests" / "test_tracked.py"
    tfile.parent.mkdir(parents=True)
    tfile.write_text("def test_ok():\n    assert 1 == 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")

    report_bad_sha = run_integrity_gates(repo, base_sha="deadbeef")
    assert not report_bad_sha.passed
    assert any(f.code == "GIT_DISCOVERY_ERROR" for f in report_bad_sha.findings)

    # 3. Existing tracked test file with failing git diff MUST emit GIT_DIFF_ERROR
    report_diff_err = run_integrity_gates(repo, base_sha="deadbeef", changed_files=["tests/test_tracked.py"])
    assert not report_diff_err.passed
    assert any(f.code == "GIT_DIFF_ERROR" for f in report_diff_err.findings)

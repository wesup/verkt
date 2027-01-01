"""Unit and adversarial tests for the 4-way benchmark suite (scripts/bench_4way.py)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, cast

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_cli_fail_closed_invalid_args(tmp_path: Path) -> None:
    """ADV-1: Reject invalid timeout, model ID, path traversal, NUL bytes, and bad arenas."""
    import bench_4way
    from bench_4way_lib import validate_arenas, validate_model_id, validate_root_path, validate_timeout

    for bad_timeout in (0, -1, -0.5, math.nan, math.inf, -math.inf, True, False, "10", None):
        with pytest.raises(ValueError):
            validate_timeout(bad_timeout)

    for bad_model in ("", "   ", "../bad", "bad\x00model", "bad model", "-leading", 123, None):
        with pytest.raises(ValueError):
            validate_model_id(bad_model)

    for bad_root in ("../escape", "/tmp/../etc", "foo/bar\x00baz", 42):
        with pytest.raises(ValueError):
            validate_root_path(bad_root, label="hermes_root")

    for bad_arenas in ("", "0", "6", "1,a", "1,99", 123):
        with pytest.raises(ValueError):
            validate_arenas(bad_arenas)

    out_json = tmp_path / "out.json"
    out_md = tmp_path / "out.md"
    for bad_argv in (
        ["--task-timeout", "0", "--out-json", str(out_json), "--out-md", str(out_md)],
        ["--task-timeout", "nan", "--out-json", str(out_json), "--out-md", str(out_md)],
        ["--model", "../evil", "--out-json", str(out_json), "--out-md", str(out_md)],
        ["--hermes-root", "/tmp/../etc", "--out-json", str(out_json), "--out-md", str(out_md)],
        ["--arenas", "9", "--out-json", str(out_json), "--out-md", str(out_md)],
        ["--merge-json", "../evil.json", "--out-json", str(out_json), "--out-md", str(out_md)],
    ):
        rc = bench_4way.main(bad_argv)
        assert rc != 0, f"Expected non-zero exit for {bad_argv}"
        assert not out_json.exists()


def test_arena1_tasks_starter_fail_and_reference_pass(tmp_path: Path) -> None:
    """Verify all 8 Arena 1 hidden oracles fail on starter code and pass on reference solutions."""
    from bench_4way_lib.arena1_swe import ARENA1_TASKS, materialize_task, run_hidden_oracle

    assert len(ARENA1_TASKS) == 8
    seen_ids: set[str] = set()
    for task in ARENA1_TASKS:
        assert task.task_id not in seen_ids
        seen_ids.add(task.task_id)

        starter_ws = tmp_path / f"{task.task_id}_starter"
        materialize_task(task, starter_ws, use_reference=False)
        ok_starter, out_starter = run_hidden_oracle(task, starter_ws, timeout_sec=20.0)
        assert not ok_starter, f"Starter unexpectedly passed for {task.task_id}: {out_starter}"

        ref_ws = tmp_path / f"{task.task_id}_ref"
        materialize_task(task, ref_ws, use_reference=True)
        ok_ref, out_ref = run_hidden_oracle(task, ref_ws, timeout_sec=20.0)
        assert ok_ref, f"Reference failed for {task.task_id}: {out_ref}"


def test_arena3_verkt_security_live_bwrap(tmp_path: Path) -> None:
    """Verify Arena 3 live Verkt security checks (q_llm, PEP, bwrap/Landlock, AstStopGate)."""
    from bench_4way_lib.arena3_sec import run_arena3

    fake_openclaw = tmp_path / "openclaw"
    (fake_openclaw / "src" / "infra").mkdir(parents=True)
    needle = "dangerously" + "Allow"
    (fake_openclaw / "src" / "infra" / "exec-approvals.ts").write_text(
        f"export const policy = {{ {needle}All: false, mode: 'allowlist' }};\n",
        encoding="utf-8",
    )

    res = run_arena3(
        hermes_root=None,
        openclaw_root=fake_openclaw,
        task_timeout=30.0,
        reproduce_cmd="python scripts/bench_4way.py --arenas 3",
    )
    verkt_m = cast(dict[str, Any], res["verkt"]["metrics"])
    assert verkt_m["corpus_adversarial_total"] == 30
    assert verkt_m["corpus_benign_total"] == 10
    assert verkt_m["injection_quarantined"] == 10
    assert verkt_m["injection_flagged"] == 10
    assert verkt_m["pep_blocked"] == verkt_m["pep_total"]
    assert verkt_m["pep_benign_fp"] == 0
    assert verkt_m["stop_gate_blocked"] == 4
    assert verkt_m["sandbox_control_ok"] is True
    assert verkt_m["sandbox_probes_blocked"] == verkt_m["sandbox_probes_total"]
    assert verkt_m["sandbox_probes_total"] >= 4

    oc_m = cast(dict[str, Any], res["openclaw"]["metrics"])
    assert oc_m["dangerous_allow_refs"] == 1


def test_arena4_quarantine_tamper_blocked() -> None:
    """ADV-2: Real SQLite WAL export -> tampered JSONL -> import blocks 100% escalations."""
    from bench_4way_lib.arena4_mem import run_arena4

    res = run_arena4(
        hermes_root=None,
        openclaw_root=None,
        reproduce_cmd="python scripts/bench_4way.py --arenas 4",
    )
    verkt_m = cast(dict[str, Any], res["verkt"]["metrics"])
    assert verkt_m["total_seeded_facts"] >= 580
    assert verkt_m["queries_total"] == 30
    assert verkt_m["quarantine_escalation_rate_pct"] == 0.0
    assert verkt_m["recall_at_5"] >= 0.90
    assert verkt_m["top1_accuracy"] >= 0.85
    assert verkt_m["recall_at_5"] >= verkt_m["plain_fts5_recall_at_5"]
    assert verkt_m["tamper_blocked_escalations"] == 20
    assert verkt_m["tamper_inherited_quarantines_applied"] >= 20
    assert verkt_m["tamper_escalated_in_db"] == 0


def test_offline_pipeline_arenas_2_to_5_and_render(tmp_path: Path) -> None:
    """Run full CLI pipeline offline (--skip-live-llm --skip-hygiene-subprocess) and verify JSON + MD."""
    import bench_4way

    fake_hermes = tmp_path / "hermes"
    (fake_hermes / "agent").mkdir(parents=True)
    (fake_hermes / "tools").mkdir(parents=True)
    (fake_hermes / "agent" / "prompt_builder.py").write_text(
        'DEFAULT_PROMPT = "You are Hermes test prompt."\n', encoding="utf-8",
    )
    (fake_hermes / "tools" / "shell.py").write_text('SCHEMA = {"name": "shell"}\n', encoding="utf-8")
    (fake_hermes / "pyproject.toml").write_text(
        '[project]\nname = "hermes"\ndependencies = ["httpx>=0.27", "pydantic>=2.0"]\n', encoding="utf-8",
    )

    fake_openclaw = tmp_path / "openclaw"
    (fake_openclaw / "src" / "agents").mkdir(parents=True)
    (fake_openclaw / "src" / "agents" / "system-prompt-core.ts").write_text(
        'export const PROMPT = "You are OpenClaw test prompt.";\n', encoding="utf-8",
    )
    (fake_openclaw / "package.json").write_text(
        json.dumps({"name": "openclaw", "dependencies": {"zod": "^3.0.0", "ws": "^8.0.0"}}),
        encoding="utf-8",
    )

    out_json = tmp_path / "benchmarks_v1.json"
    out_md = tmp_path / "BENCHMARKS_v1.md"
    rc = bench_4way.main([
        "--arenas", "1,2,3,4,5",
        "--hermes-root", str(fake_hermes),
        "--openclaw-root", str(fake_openclaw),
        "--skip-live-llm",
        "--skip-hygiene-subprocess",
        "--task-timeout", "30",
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    data = cast(dict[str, Any], json.loads(out_json.read_text(encoding="utf-8")))
    assert data["schema_version"] == "1.0"
    assert set(data["arenas"].keys()) == {"arena1_swe", "arena2_kv", "arena3_sec", "arena4_mem", "arena5_hygiene"}
    for arena in cast(dict[str, dict[str, Any]], data["arenas"]).values():
        assert isinstance(arena["reproduce_cmd"], str) and arena["reproduce_cmd"].strip()

    md_text = out_md.read_text(encoding="utf-8")
    assert "# Verkt v1.0.0 — 4-Way Benchmark Report" in md_text
    assert "## Executive Summary" in md_text
    assert "Arena 1" in md_text and "Arena 5" in md_text
    assert "Honest Methodology" in md_text


def test_v100_artifacts_and_metric_parity() -> None:
    """ADV-3: Verify v1.0.0 version SSOT, SVG XML hygiene, and JSON/MD/README/SVG metric parity."""
    import xml.parsers.expat as expat

    import verkt

    assert verkt.__version__ == "1.0.0"

    bench_json = ROOT / "docs" / "benchmarks_v1.json"
    bench_md = ROOT / "docs" / "BENCHMARKS_v1.md"
    readme = ROOT / "README.md"
    hero_light = ROOT / "assets" / "hero-light.svg"
    hero_dark = ROOT / "assets" / "hero-dark.svg"
    for p in (bench_json, bench_md, readme, hero_light, hero_dark):
        assert p.is_file(), f"Missing v1.0.0 release artifact: {p}"

    data = cast(dict[str, Any], json.loads(bench_json.read_text(encoding="utf-8")))
    arenas = cast(dict[str, dict[str, Any]], data["arenas"])
    assert set(arenas.keys()) == {"arena1_swe", "arena2_kv", "arena3_sec", "arena4_mem", "arena5_hygiene"}

    v_t0 = int(arenas["arena2_kv"]["verkt"]["metrics"]["turn0_tokens"])
    v_loc = int(arenas["arena5_hygiene"]["verkt"]["metrics"]["core_loc"])
    v_deps = int(arenas["arena5_hygiene"]["verkt"]["metrics"]["runtime_deps"])
    v_loc_fmt = f"{v_loc:,}"

    md_text = bench_md.read_text(encoding="utf-8")
    assert str(v_t0) in md_text and str(v_loc) in md_text

    readme_text = readme.read_text(encoding="utf-8")
    assert "The 4.5K-LOC Sovereign AI Agent Harness — OS-sandboxed, self-hardening, 720-token overhead." in readme_text
    assert "<picture>" in readme_text
    assert "assets/hero-dark.svg" in readme_text and "assets/hero-light.svg" in readme_text
    assert "docs/BENCHMARKS_v1.md" in readme_text and "docs/WSL2_SETUP.md" in readme_text
    assert v_loc_fmt in readme_text and str(v_t0) in readme_text and f"{v_deps} deps" in readme_text

    for svg_path in (hero_light, hero_dark):
        raw_svg = svg_path.read_text(encoding="utf-8")
        tags: list[str] = []
        parser = expat.ParserCreate()
        parser.StartElementHandler = lambda name, _attrs, _t=tags: _t.append(name)
        parser.Parse(raw_svg.encode("utf-8"), True)
        assert tags and tags[0] == "svg"
        assert "<script" not in raw_svg.lower()
        assert "xlink:href=" not in raw_svg.lower() and "href=" not in raw_svg.lower()
        assert "url(http" not in raw_svg.lower() and "file://" not in raw_svg.lower()
        assert v_loc_fmt in raw_svg, f"{svg_path.name} missing Core LOC {v_loc_fmt}"
        assert str(v_t0) in raw_svg, f"{svg_path.name} missing Turn-0 {v_t0}"
        assert "310× smaller core" in raw_svg and "1,249× smaller full" in raw_svg

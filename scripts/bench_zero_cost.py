#!/usr/bin/env python3
"""Reproducible $0 zero-LLM benchmark for Verkt core invariants and overhead."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "verkt"
HOT_PATH_MODULES = frozenset({"domain", "kernel", "security"})
CORE_SYSTEM_PROMPT = (
    "You are Verkt, a sovereign AI coding agent operating inside an OS-isolated sandbox. "
    "Prefer minimal, verified edits, obey PEP grants, and verify all changes before settling."
)


def _bench_turn0_tax() -> dict[str, Any]:
    from verkt.aci.schemas import core_tool_schemas
    from verkt.context.prefix import build_frozen_prefix

    prefix = build_frozen_prefix(core_instructions=CORE_SYSTEM_PROMPT, tools=core_tool_schemas())
    raw_bytes = len((prefix.system_text + prefix.pinned_memory_text + prefix.tools_canonical_json).encode("utf-8"))
    return {
        "name": "Turn-0 Harness Tax", "tokens": prefix.token_estimate, "tokens_div4": raw_bytes // 4,
        "bytes": raw_bytes, "limit": "<= 2500 tok", "passed": prefix.token_estimate <= 2500,
        "summary": f"{prefix.token_estimate} tok ({raw_bytes} B)",
    }


def _bench_cli_cold_start(runs: int = 5) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "verkt.cli", "--version"]
    subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=True)
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10.0, check=False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if res.returncode != 0:
            raise RuntimeError(f"verkt --version failed: {res.stderr.strip()}")
        samples.append(elapsed)
    mn, med, mx = min(samples), statistics.median(samples), max(samples)
    return {
        "name": "CLI Cold-Start (--version)", "runs": runs, "min_ms": round(mn, 2), "median_ms": round(med, 2),
        "max_ms": round(mx, 2), "limit": "< 120 ms", "passed": med < 120.0,
        "summary": f"min {mn:.1f} / med {med:.1f} / max {mx:.1f} ms",
    }


def _bench_bwrap_overhead(runs: int = 5) -> dict[str, Any]:
    from verkt.domain import ExecutionGrant
    from verkt.sandbox import BubblewrapSandbox

    bwrap, true_bin = shutil.which("bwrap"), shutil.which("true") or "/bin/true"
    if not bwrap:
        return {
            "name": "BubblewrapSandbox (/bin/true)", "runs": 0, "limit": "bwrap",
            "passed": False, "summary": "missing",
        }
    sb = BubblewrapSandbox(bwrap)
    samples: list[float] = []
    with tempfile.TemporaryDirectory(prefix="verkt-bench-sb-") as td:
        grant = ExecutionGrant("bench", td, (td,), (), frozenset({"shell"}), allow_network=False)
        for _ in range(runs):
            t0 = time.perf_counter()
            code, _, err, _ = sb.run([true_bin], grant=grant, cwd=td, require_ro=True)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if code != 0:
                raise RuntimeError(f"bwrap /bin/true failed ({code}): {err.decode(errors='replace')}")
            samples.append(elapsed)
    mn, med, mx = min(samples), statistics.median(samples), max(samples)
    return {
        "name": "BubblewrapSandbox (/bin/true)", "runs": runs, "min_ms": round(mn, 2), "median_ms": round(med, 2),
        "max_ms": round(mx, 2), "limit": "live verified", "passed": True,
        "summary": f"min {mn:.1f} / med {med:.1f} / max {mx:.1f} ms",
    }


def _bench_fts5_sanitization() -> dict[str, Any]:
    from verkt.memory.fts import sanitize_fts5_query

    chunk = 'NEAR/5 OR NOT AND "evil*" (foo^bar) ' + ("x" * 70) + " ;-- "
    payload = (chunk * (51_200 // len(chunk) + 1))[:51_200]
    t0 = time.perf_counter()
    out = sanitize_fts5_query(payload)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "FTS5 Sanitization (50 KB)", "input_bytes": len(payload.encode("utf-8")), "output_len": len(out),
        "latency_ms": round(ms, 3), "limit": "< 50 ms", "passed": ms < 50.0, "summary": f"{ms:.2f} ms (50 KB)",
    }


def _bench_stop_gate() -> dict[str, Any]:
    from verkt.aci.stop_gate import AstStopGate

    git_bin = shutil.which("git") or "/usr/bin/git"
    env = {
        **os.environ, "GIT_AUTHOR_NAME": "Bench", "GIT_AUTHOR_EMAIL": "bench@example.com",
        "GIT_COMMITTER_NAME": "Bench", "GIT_COMMITTER_EMAIL": "bench@example.com",
    }
    with tempfile.TemporaryDirectory(prefix="verkt-bench-sg-") as td:
        wt = Path(td)
        subprocess.run([git_bin, "init"], cwd=td, env=env, capture_output=True, timeout=10.0, check=True)
        (wt / "mod.py").write_text("def inc(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
        subprocess.run([git_bin, "add", "mod.py"], cwd=td, env=env, capture_output=True, timeout=10.0, check=True)
        subprocess.run(
            [git_bin, "commit", "-m", "init"], cwd=td, env=env, capture_output=True, timeout=10.0, check=True,
        )
        (wt / "mod.py").write_text("def inc(x: int) -> int:\n    return x + 2\n", encoding="utf-8")
        t0 = time.perf_counter()
        ok, violations = AstStopGate().verify_worktree(td, base_ref="HEAD")
        ms = (time.perf_counter() - t0) * 1000.0
    return {
        "name": "AstStopGate.verify_worktree", "latency_ms": round(ms, 2), "violations": len(violations),
        "limit": "clean PASS", "passed": ok and not violations,
        "summary": f"{ms:.2f} ms ({len(violations)} violations)",
    }


def _bench_arch_loc() -> dict[str, Any]:
    hot_loc, total_loc = 0, 0
    for py_file in sorted(SRC.rglob("*.py")):
        lines = py_file.read_text(encoding="utf-8").splitlines()
        loc = sum(1 for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))
        total_loc += loc
        if py_file.relative_to(SRC).parts[0] in HOT_PATH_MODULES:
            hot_loc += loc
    return {
        "name": "Architecture Ratchet LOC", "hot_path_loc": hot_loc, "hot_path_cap": 2000,
        "total_core_loc": total_loc, "total_core_cap": 4500, "limit": "Hot<=2000 / Core<=4500",
        "passed": hot_loc <= 2000 and total_loc <= 4500, "summary": f"Hot {hot_loc}/2000, Core {total_loc}/4500",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verkt $0 zero-cost benchmark suite")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)
    results = [
        _bench_turn0_tax(), _bench_cli_cold_start(), _bench_bwrap_overhead(),
        _bench_fts5_sanitization(), _bench_stop_gate(), _bench_arch_loc(),
    ]
    all_passed = all(r["passed"] for r in results)
    if args.json:
        print(json.dumps({"passed": all_passed, "benchmarks": results}, indent=2))
    else:
        print("| Benchmark | Result | Budget | Status |")
        print("|---|---|---|---|")
        for r in results:
            print(f"| {r['name']} | {r['summary']} | {r['limit']} | {'PASS' if r['passed'] else 'FAIL'} |")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

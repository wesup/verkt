#!/usr/bin/env python3
"""4-way reproducible benchmark suite for Verkt v1.0.0 (Arenas 1-5)."""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_4way_lib import (  # noqa: E402
    build_reproduce_cmd,
    resolve_binary,
    run_subprocess_safe,
    validate_arenas,
    validate_model_id,
    validate_root_path,
    validate_timeout,
)
from bench_4way_lib.arena1_swe import run_arena1  # noqa: E402
from bench_4way_lib.arena2_kv import run_arena2  # noqa: E402
from bench_4way_lib.arena3_sec import run_arena3  # noqa: E402
from bench_4way_lib.arena4_mem import run_arena4  # noqa: E402
from bench_4way_lib.arena5_hygiene import run_arena5  # noqa: E402
from bench_4way_lib.render import render_markdown  # noqa: E402


def _git_sha(repo_root: Path) -> str:
    git = shutil.which("git") or "/usr/bin/git"
    rc, out, _, _, timed_out = run_subprocess_safe(
        [git, "rev-parse", "--short", "HEAD"], cwd=repo_root, timeout_sec=10.0,
    )
    return out.strip() if rc == 0 and not timed_out and out.strip() else "unknown"


def _parse_float_strict(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid float value: {raw!r}") from exc
    return validate_timeout(val, label="task_timeout")


def _validate_out_path(raw: str, *, label: str) -> Path:
    if not raw.strip() or "\x00" in raw:
        raise ValueError(f"{label} must be a non-empty path without NUL bytes")
    p = Path(raw)
    if ".." in p.parts:
        raise ValueError(f"{label} must not contain '..' traversal: {raw!r}")
    return p


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bench_4way", description="Verkt 4-way benchmark suite (Arenas 1-5).")
    p.add_argument("--arenas", default="1,2,3,4,5", help="Comma-separated arena numbers in 1..5.")
    p.add_argument("--model", default="gemini-4-neon-medium", help="Model ID for live LLM arenas.")
    p.add_argument("--hermes-root", default="", help="Optional RO path to Hermes checkout.")
    p.add_argument("--openclaw-root", default="", help="Optional RO path to OpenClaw checkout.")
    p.add_argument("--agy-bin", default="agy", help="Path or binary name for agy CLI.")
    p.add_argument("--oauth-file", default="", help="Optional OAuth token file for isolated agy/ACP HOME.")
    p.add_argument("--task-timeout", default="180", help="Positive finite timeout in seconds.")
    p.add_argument("--skip-live-llm", action="store_true", help="Skip live LLM calls (offline $0 mode).")
    p.add_argument(
        "--skip-hygiene-subprocess", action="store_true", help="Skip pytest/ruff/pyright subprocesses in Arena 5.",
    )
    p.add_argument("--out-json", default="docs/benchmarks_v1.json", help="Output JSON report path.")
    p.add_argument("--out-md", default="docs/BENCHMARKS_v1.md", help="Output Markdown report path.")
    p.add_argument("--merge-json", default="", help="Optional existing JSON report to preserve unselected arenas.")
    return p


def run_benchmark(
    *,
    arenas: Sequence[int],
    model: str,
    hermes_root: Path | None,
    openclaw_root: Path | None,
    agy_bin: str | None,
    oauth_file: Path | None,
    task_timeout: float,
    skip_live_llm: bool,
    run_hygiene_tools: bool,
    repo_root: Path = ROOT,
) -> dict[str, Any]:
    """Execute selected benchmark arenas and return the complete JSON-serializable report."""
    model_ok = validate_model_id(model)
    timeout_ok = validate_timeout(task_timeout, label="task_timeout")

    arena_map: dict[str, dict[str, Any]] = {}
    for num in arenas:
        repro = build_reproduce_cmd(
            arena_num=num, model=model_ok, hermes_root=hermes_root,
            openclaw_root=openclaw_root, skip_live_llm=skip_live_llm,
        )
        if num == 1:
            arena_map["arena1_swe"] = run_arena1(
                model=model_ok, agy_bin=agy_bin, oauth_file=oauth_file,
                task_timeout=timeout_ok, skip_live_llm=skip_live_llm, reproduce_cmd=repro,
            )
        elif num == 2:
            arena_map["arena2_kv"] = run_arena2(
                model=model_ok, agy_bin=agy_bin, oauth_file=oauth_file,
                hermes_root=hermes_root, openclaw_root=openclaw_root,
                task_timeout=timeout_ok, skip_live_llm=skip_live_llm, reproduce_cmd=repro,
            )
        elif num == 3:
            arena_map["arena3_sec"] = run_arena3(
                hermes_root=hermes_root, openclaw_root=openclaw_root,
                task_timeout=timeout_ok, reproduce_cmd=repro,
            )
        elif num == 4:
            arena_map["arena4_mem"] = run_arena4(
                hermes_root=hermes_root, openclaw_root=openclaw_root, reproduce_cmd=repro,
            )
        elif num == 5:
            arena_map["arena5_hygiene"] = run_arena5(
                repo_root=repo_root, hermes_root=hermes_root, openclaw_root=openclaw_root,
                run_hygiene_tools=run_hygiene_tools, task_timeout=timeout_ok, reproduce_cmd=repro,
            )

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": _git_sha(repo_root),
        "host_os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "model": model_ok,
        "skip_live_llm": skip_live_llm,
        "arenas": arena_map,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for scripts/bench_4way.py."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2

    try:
        arenas = validate_arenas(args.arenas)
        model = validate_model_id(args.model)
        timeout_sec = _parse_float_strict(str(args.task_timeout))
        hermes_root = validate_root_path(args.hermes_root, label="hermes_root")
        openclaw_root = validate_root_path(args.openclaw_root, label="openclaw_root")
        oauth_file = validate_root_path(args.oauth_file, label="oauth_file")
        out_json = _validate_out_path(str(args.out_json), label="out_json")
        out_md = _validate_out_path(str(args.out_md), label="out_md")
        merge_p = _validate_out_path(str(args.merge_json), label="merge_json") if args.merge_json else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    agy_bin = resolve_binary(args.agy_bin)
    report = run_benchmark(
        arenas=arenas,
        model=model,
        hermes_root=hermes_root,
        openclaw_root=openclaw_root,
        agy_bin=agy_bin,
        oauth_file=oauth_file,
        task_timeout=timeout_sec,
        skip_live_llm=bool(args.skip_live_llm),
        run_hygiene_tools=not bool(args.skip_hygiene_subprocess),
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    if merge_p is not None and merge_p.is_file():
        prev = json.loads(merge_p.read_text(encoding="utf-8"))
        merged_arenas = dict(prev.get("arenas") or {})
        merged_arenas.update(report["arenas"])
        report["arenas"] = merged_arenas
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(f"bench_4way: wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

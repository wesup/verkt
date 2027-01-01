#!/usr/bin/env python3
"""Reusable A/B replay benchmark harness for Verkt coding agent profiles."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, cast

from verkt_plugins.backend_acp import EffortLevel
from verkt_plugins.runner import BackendName, run_agent_task

_EXCLUDED_COPY_NAMES = (".git", "__pycache__", ".venv", "data")
_GIT_TIMEOUT_SEC = 15.0
_TEST_TIMEOUT_SEC = 60.0
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")

RunnerCallable = Callable[..., Awaitable[dict[str, Any]]]


def _git_bin() -> str:
    return shutil.which("git") or "/usr/bin/git"


def _validate_identifier(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_IDENT_RE.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return value


def _parse_max_review_rounds(raw: object) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"max_review_rounds must be an int (not bool), got {raw!r}")
    if raw < 0 or raw > 5:
        raise ValueError(f"max_review_rounds must be in 0..5, got {raw}")
    return raw


def _parse_timeout_sec(raw: object) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"timeout_sec must be a positive finite number (not bool), got {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"timeout_sec must be a positive finite number, got {raw!r}")
    return val


def _safe_rel_target(root: Path, rel: str) -> Path:
    if not isinstance(cast(object, rel), str) or not rel.strip() or rel.startswith("/") or "\x00" in rel:
        raise ValueError(f"Unsafe relative path: {rel!r}")
    root_res = root.resolve()
    target = (root_res / rel).resolve()
    if not target.is_relative_to(root_res) or target == root_res:
        raise ValueError(f"Path escapes workspace root: {rel!r}")
    return target


def _safe_rel_remove_target(root: Path, rel: str) -> Path:
    if not isinstance(cast(object, rel), str) or not rel.strip() or rel.startswith("/") or "\x00" in rel:
        raise ValueError(f"Unsafe relative path: {rel!r}")
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"Path traversal rejected: {rel!r}")
    root_res = root.resolve()
    candidate = root_res / rel_path
    if not candidate.parent.resolve().is_relative_to(root_res):
        raise ValueError(f"Path escapes workspace root: {rel!r}")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_res) or resolved == root_res:
        raise ValueError(f"Path escapes workspace root: {rel!r}")
    return candidate


def _prepare_workspace(repo_dir: Path, ws: Path, remove_files: Sequence[object]) -> None:
    shutil.copytree(repo_dir, ws, symlinks=True, ignore=shutil.ignore_patterns(*_EXCLUDED_COPY_NAMES))
    for rel in remove_files:
        if not isinstance(rel, str):
            raise ValueError(f"Unsafe relative path: {rel!r}")
        target = _safe_rel_remove_target(ws, rel)
        if target.is_symlink():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    _init_single_commit_repo(ws)


def _apply_hidden_files(ws: Path, hidden_files: Sequence[dict[str, Any]]) -> None:
    for entry in hidden_files:
        src = Path(str(entry["src"])).resolve()
        dst = _safe_rel_target(ws, str(entry["dst"]))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _init_single_commit_repo(ws: Path) -> None:
    git = _git_bin()
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Verkt Replay",
        "GIT_AUTHOR_EMAIL": "replay@verkt.local",
        "GIT_COMMITTER_NAME": "Verkt Replay",
        "GIT_COMMITTER_EMAIL": "replay@verkt.local",
    }
    for argv in (
        [git, "init", "-q"],
        [git, "add", "-A"],
        [git, "commit", "-q", "--allow-empty", "-m", "baseline"],
    ):
        subprocess.run(argv, cwd=str(ws), env=env, capture_output=True, timeout=_GIT_TIMEOUT_SEC, check=True)


def build_demo_manifest(base_dir: Path) -> dict[str, Any]:
    """Create a self-contained pure-stdlib Python demo repo + hidden test for zero-setup A/B runs."""
    repo_dir = base_dir / "demo_repo"
    hidden_dir = base_dir / "demo_hidden"
    (repo_dir / "tests").mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)

    (repo_dir / "slugify.py").write_text(
        '"""Placeholder removed before replay."""\n',
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_smoke.py").write_text(
        "import unittest\n\n"
        "class SmokeTest(unittest.TestCase):\n"
        "    def test_placeholder(self) -> None:\n"
        "        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    hidden_test = hidden_dir / "test_slugify_hidden.py"
    hidden_test.write_text(
        "import unittest\n"
        "from slugify import slugify\n\n"
        "class SlugifyHiddenTest(unittest.TestCase):\n"
        "    def test_basic_and_edges(self) -> None:\n"
        "        self.assertEqual(slugify('Hello, World!'), 'hello-world')\n"
        "        self.assertEqual(slugify('  foo___bar  '), 'foo-bar')\n"
        "        self.assertEqual(slugify('---'), '')\n"
        "        with self.assertRaises(TypeError):\n"
        "            bad_input: object = None\n"
        "            slugify(bad_input)\n",
        encoding="utf-8",
    )

    backend = os.environ.get("VERKT_BENCH_BACKEND", "openai").strip() or "openai"
    return {
        "profiles": {
            "baseline": {"backend": backend, "max_review_rounds": 0, "timeout_sec": 120},
            "reviewed": {"backend": backend, "max_review_rounds": 2, "timeout_sec": 120},
        },
        "tasks": [
            {
                "id": "demo_slugify",
                "repo_dir": str(repo_dir),
                "remove_files": ["slugify.py", "tests/test_smoke.py"],
                "prompt": (
                    "Implement `slugify(text: str) -> str` in `slugify.py` using pure Python stdlib. "
                    "Lowercase ASCII alphanumerics separated by single hyphens, strip leading/trailing hyphens, "
                    "raise TypeError if `text` is not a str, and add unit tests in `tests/test_slugify.py`."
                ),
                "hidden_files": [{"src": str(hidden_test), "dst": "tests/test_slugify_hidden.py"}],
                "test_cmd": [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
            }
        ],
    }


def _run_hidden_tests(ws: Path, test_cmd: Sequence[str]) -> tuple[bool, int, str]:
    if not test_cmd:
        return False, -1, "empty test_cmd"
    try:
        proc = subprocess.run(
            list(test_cmd),
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=_TEST_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, -1, f"TIMEOUT ({_TEST_TIMEOUT_SEC}s)"
    except OSError as exc:
        return False, -1, f"OS_ERROR: {exc}"
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    last_line = combined.splitlines()[-1] if combined else ("OK" if proc.returncode == 0 else f"rc={proc.returncode}")
    return proc.returncode == 0, proc.returncode, last_line[:160]


async def _run_single_case(
    task: dict[str, Any],
    profile_name: str,
    profile: dict[str, Any],
    *,
    keep_tmp: bool,
    runner_fn: RunnerCallable,
) -> dict[str, Any]:
    task_id = _validate_identifier(task.get("id"), label="task_id")
    safe_profile = _validate_identifier(profile_name, label="profile_name")
    max_review_rounds = _parse_max_review_rounds(profile.get("max_review_rounds", 0))
    timeout_sec = _parse_timeout_sec(profile.get("timeout_sec", 120.0))

    repo_dir = Path(str(task["repo_dir"])).resolve()
    if not await asyncio.to_thread(repo_dir.is_dir):
        raise FileNotFoundError(f"Task {task_id!r} repo_dir does not exist: {repo_dir}")

    tmp_root = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix=f"verkt-replay-{task_id}-{safe_profile}-"))
    ws = tmp_root / "workspace"
    state_dir = tmp_root / "state"
    try:
        remove_files = cast(Sequence[object], task.get("remove_files", ()))
        await asyncio.to_thread(_prepare_workspace, repo_dir, ws, remove_files)

        t0 = time.perf_counter()
        try:
            agent_out = await runner_fn(
                workspace=ws,
                prompt=str(task["prompt"]),
                state_dir=state_dir,
                backend=cast(BackendName, str(profile.get("backend", "openai"))),
                model=cast(str | None, profile.get("model")),
                cli_bin=cast(str | None, profile.get("cli_bin")),
                effort=cast(EffortLevel | None, profile.get("effort")),
                acp_oauth_file=cast(str | None, profile.get("acp_oauth_file")),
                stop_gate=True,
                max_review_rounds=max_review_rounds,
                timeout_sec=timeout_sec,
            )
        except Exception as exc:
            agent_out = {
                "status": "FAILED",
                "total_tokens": 0,
                "cost_usd": 0.0,
                "stop_gate_passed": False,
                "review_rounds": 0,
                "review_verdict": "SKIPPED",
                "error_code": type(exc).__name__,
                "error_detail": str(exc),
            }
        latency_s = round(time.perf_counter() - t0, 3)

        hidden_files = cast(Sequence[dict[str, Any]], task.get("hidden_files", ()))
        await asyncio.to_thread(_apply_hidden_files, ws, hidden_files)

        test_cmd = [str(c) for c in task.get("test_cmd", ())]
        tests_ok, test_rc, test_summary = await asyncio.to_thread(_run_hidden_tests, ws, test_cmd)

        return {
            "task_id": task_id,
            "profile": safe_profile,
            "latency_s": latency_s,
            "status": str(agent_out.get("status", "FAILED")),
            "total_tokens": int(agent_out.get("total_tokens", 0)),
            "cost_usd": round(float(agent_out.get("cost_usd", 0.0)), 6),
            "stop_gate_passed": bool(agent_out.get("stop_gate_passed", False)),
            "review_rounds": int(agent_out.get("review_rounds", 0)),
            "review_verdict": str(agent_out.get("review_verdict", "SKIPPED")),
            "hidden_tests_passed": tests_ok,
            "hidden_test_exit_code": test_rc,
            "hidden_test_summary": test_summary,
            "error_code": agent_out.get("error_code"),
            "error_detail": agent_out.get("error_detail"),
            "workspace_dir": str(ws) if keep_tmp else None,
        }
    finally:
        if not keep_tmp:
            await asyncio.to_thread(shutil.rmtree, tmp_root, True)


async def run_benchmark(
    manifest: dict[str, Any],
    *,
    selected_profiles: Sequence[str] | None = None,
    keep_tmp: bool = False,
    runner_fn: RunnerCallable = run_agent_task,
) -> list[dict[str, Any]]:
    """Execute all (task, profile) pairs in manifest and collect A/B metrics."""
    profiles_raw = manifest.get("profiles")
    tasks_raw = manifest.get("tasks")
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise ValueError("Manifest must contain a non-empty 'profiles' object")
    if not isinstance(tasks_raw, list) or not tasks_raw:
        raise ValueError("Manifest must contain a non-empty 'tasks' list")

    profiles_map = cast(dict[str, Any], profiles_raw)
    profile_names: list[str] = list(selected_profiles) if selected_profiles else list(profiles_map.keys())
    for name in profile_names:
        if name not in profiles_map:
            raise ValueError(f"Unknown profile {name!r}; available: {sorted(profiles_map)}")

    results: list[dict[str, Any]] = []
    for task in cast(list[dict[str, Any]], tasks_raw):
        for pname in profile_names:
            row = await _run_single_case(
                task,
                pname,
                cast(dict[str, Any], profiles_raw[pname]),
                keep_tmp=keep_tmp,
                runner_fn=runner_fn,
            )
            results.append(row)
    return results


def render_markdown_table(results: Sequence[dict[str, Any]]) -> str:
    """Render A/B replay results as a GitHub-flavored Markdown comparison table."""
    lines = [
        "| Task | Profile | Status | Hidden Tests | Stop Gate | Review | Tokens | Cost USD | Latency (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        review_cell = f"{r['review_verdict']} ({r['review_rounds']})"
        hidden_cell = "PASS" if r["hidden_tests_passed"] else f"FAIL (rc={r['hidden_test_exit_code']})"
        gate_cell = "PASS" if r["stop_gate_passed"] else "FAIL"
        lines.append(
            f"| {r['task_id']} | {r['profile']} | {r['status']} | {hidden_cell} | "
            f"{gate_cell} | {review_cell} | {r['total_tokens']} | {r['cost_usd']:.4f} | {r['latency_s']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verkt A/B replay benchmark harness.")
    p.add_argument("--manifest", default=None, help="Path to replay manifest JSON (default: built-in demo).")
    p.add_argument("--profiles", default=None, help="Comma-separated profile names to run.")
    p.add_argument("--out-json", default=None, help="Optional path to write JSON results.")
    p.add_argument("--out-md", default=None, help="Optional path to write Markdown table.")
    p.add_argument("--keep-tmp", action="store_true", help="Keep isolated /tmp workspaces after run.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    demo_dir: Path | None = None
    try:
        if args.manifest:
            manifest = cast(dict[str, Any], json.loads(Path(args.manifest).read_text(encoding="utf-8")))
        else:
            demo_dir = Path(tempfile.mkdtemp(prefix="verkt-replay-demo-"))
            manifest = build_demo_manifest(demo_dir)

        selected = [p.strip() for p in args.profiles.split(",") if p.strip()] if args.profiles else None
        results = asyncio.run(run_benchmark(manifest, selected_profiles=selected, keep_tmp=bool(args.keep_tmp)))
        md = render_markdown_table(results)
        sys.stdout.write(md)
        sys.stdout.flush()
        if args.out_json:
            Path(args.out_json).write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
        if args.out_md:
            Path(args.out_md).write_text(md, encoding="utf-8")
        return 0 if all(r["hidden_tests_passed"] for r in results) else 1
    finally:
        if demo_dir is not None and not args.keep_tmp:
            shutil.rmtree(demo_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

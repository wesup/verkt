"""Arena 5: Engineering Hygiene & Codebase Footprint (Live LOC, Deps, Lint/Type/Test)."""

from __future__ import annotations

import json
import re
import shutil
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

from bench_4way_lib import ArenaResult, na_cell, ok_cell, run_subprocess_safe, validate_timeout

HOT_PATH_MODULES = frozenset({"domain", "kernel", "security"})
HERMES_CORE_DIRS = ("agent", "gateway", "approval", "persistence", "cron", "terminal_backends")
OPENCLAW_CORE_DIRS = ("src/agents", "src/gateway", "src/sessions", "src/security", "src/memory", "src/process")
_SKIP_DIRS = frozenset({".git", ".venv", "node_modules", "__pycache__", "dist", "build", ".pytest_cache"})


def _count_nonblank_loc(path: Path) -> int:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return sum(1 for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", "//")))


def _iter_code_files(root: Path, exts: frozenset[str], *, exclude_tests: bool = True) -> Iterable[Path]:
    for fp in sorted(root.rglob("*")):
        if not fp.is_file() or fp.suffix not in exts:
            continue
        if any(part in _SKIP_DIRS for part in fp.parts):
            continue
        low = fp.name.lower()
        if exclude_tests and (".test." in low or ".spec." in low or low.startswith("test_")):
            continue
        yield fp


def _count_tree_stats(root: Path, core_subdirs: tuple[str, ...], exts: frozenset[str]) -> dict[str, int]:
    core_loc = full_loc = max_file_loc = core_files = full_files = 0
    for sub in core_subdirs:
        sub_dir = root / sub
        if not sub_dir.is_dir():
            continue
        for fp in _iter_code_files(sub_dir, exts):
            loc = _count_nonblank_loc(fp)
            core_loc += loc
            core_files += 1
            max_file_loc = max(max_file_loc, len(fp.read_text(encoding="utf-8", errors="ignore").splitlines()))
    for fp in _iter_code_files(root, exts):
        loc = _count_nonblank_loc(fp)
        full_loc += loc
        full_files += 1
        max_file_loc = max(max_file_loc, len(fp.read_text(encoding="utf-8", errors="ignore").splitlines()))
    return {
        "core_loc": core_loc, "core_files": core_files,
        "full_repo_loc": full_loc, "full_repo_files": full_files,
        "max_file_loc": max_file_loc,
    }


def _count_pyproject_deps(pyproject_path: Path) -> int:
    if not pyproject_path.is_file():
        return 0
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    proj = cast(dict[str, Any], data.get("project") or {})
    deps = proj.get("dependencies")
    return len(cast(list[Any], deps)) if isinstance(deps, list) else 0


def _count_package_json_deps(pkg_path: Path) -> int:
    if not pkg_path.is_file():
        return 0
    data = cast(dict[str, Any], json.loads(pkg_path.read_text(encoding="utf-8")))
    deps = data.get("dependencies")
    return len(cast(dict[str, Any], deps)) if isinstance(deps, dict) else 0


def _measure_verkt(repo_root: Path, *, run_hygiene_tools: bool, timeout_sec: float) -> dict[str, Any]:
    src_dir = repo_root / "src" / "verkt"
    plugins_dir = repo_root / "plugins" / "verkt_plugins"
    core_loc = hot_loc = max_core_file = max_plugin_file = 0
    for fp in sorted(src_dir.rglob("*.py")):
        raw_lines = fp.read_text(encoding="utf-8").splitlines()
        loc = sum(1 for ln in raw_lines if ln.strip() and not ln.lstrip().startswith("#"))
        core_loc += loc
        max_core_file = max(max_core_file, len(raw_lines))
        if fp.relative_to(src_dir).parts[0] in HOT_PATH_MODULES:
            hot_loc += loc
    if plugins_dir.is_dir():
        for fp in sorted(plugins_dir.rglob("*.py")):
            max_plugin_file = max(max_plugin_file, len(fp.read_text(encoding="utf-8").splitlines()))

    deps_count = _count_pyproject_deps(repo_root / "pyproject.toml")
    rc_arch, _, _, _, to_arch = run_subprocess_safe(
        [sys.executable, str(repo_root / "tests" / "arch_check.py")], cwd=repo_root, timeout_sec=30.0,
    )
    arch_passed = rc_arch == 0 and not to_arch

    metrics: dict[str, Any] = {
        "core_loc": core_loc, "hot_path_loc": hot_loc,
        "max_core_file_loc": max_core_file, "max_plugin_file_loc": max_plugin_file,
        "runtime_deps": deps_count, "arch_check_passed": arch_passed,
    }

    if run_hygiene_tools:
        venv_bin = Path(sys.executable).parent
        ruff_bin = str(venv_bin / "ruff") if (venv_bin / "ruff").is_file() else (shutil.which("ruff") or "ruff")
        pyright_bin = (
            str(venv_bin / "pyright") if (venv_bin / "pyright").is_file() else (shutil.which("pyright") or "pyright")
        )
        pytest_bin = (
            str(venv_bin / "pytest") if (venv_bin / "pytest").is_file() else (shutil.which("pytest") or "pytest")
        )

        rc_ruff, out_ruff, _, _, _ = run_subprocess_safe(
            [ruff_bin, "check", "src", "plugins", "tests", "scripts"], cwd=repo_root, timeout_sec=timeout_sec,
        )
        rc_pyr, out_pyr, _, _, _ = run_subprocess_safe([pyright_bin], cwd=repo_root, timeout_sec=timeout_sec)
        rc_pt, out_pt, err_pt, _, _ = run_subprocess_safe(
            [pytest_bin, "--tb=no"], cwd=repo_root, timeout_sec=timeout_sec,
        )
        pt_lines = [ln.strip() for ln in (out_pt + "\n" + err_pt).splitlines() if ln.strip()]
        summary_ln = pt_lines[-1] if pt_lines else ""
        m_pass = re.search(r"(\d+)\s+passed", summary_ln)
        m_warn = re.search(r"(\d+)\s+warning", summary_ln)
        metrics.update({
            "ruff_errors": 0 if rc_ruff == 0 else max(1, len(out_ruff.splitlines())),
            "pyright_errors": 0 if rc_pyr == 0 else max(1, out_pyr.count(" - error:")),
            "pytest_passed": int(m_pass.group(1)) if m_pass else 0,
            "pytest_warnings": int(m_warn.group(1)) if m_warn else 0,
            "pytest_ok": rc_pt == 0,
        })
    else:
        metrics["hygiene_tools_note"] = "skipped via --skip-hygiene-subprocess"

    summary = f"{core_loc} Core LOC ({hot_loc} hot), {deps_count} deps, arch_check {'PASS' if arch_passed else 'FAIL'}"
    if "pytest_passed" in metrics:
        suffix = f", {metrics['pytest_passed']} tests"
        summary += f"{suffix} (0 warn)" if metrics["pytest_warnings"] == 0 else suffix
    return ok_cell(summary, metrics)


def _measure_hermes(hermes_root: Path | None) -> dict[str, Any]:
    if hermes_root is None or not hermes_root.is_dir():
        return na_cell("hermes-root not found")
    stats = _count_tree_stats(hermes_root, HERMES_CORE_DIRS, frozenset({".py", ".ts", ".js"}))
    deps = _count_pyproject_deps(hermes_root / "pyproject.toml")
    return ok_cell(
        f"{stats['core_loc']} Core LOC ({stats['full_repo_loc']} full), max {stats['max_file_loc']} L, {deps} deps",
        {**stats, "runtime_deps": deps},
    )


def _measure_openclaw(openclaw_root: Path | None) -> dict[str, Any]:
    if openclaw_root is None or not openclaw_root.is_dir():
        return na_cell("openclaw-root not found")
    stats = _count_tree_stats(openclaw_root, OPENCLAW_CORE_DIRS, frozenset({".ts", ".js"}))
    deps = _count_package_json_deps(openclaw_root / "package.json")
    return ok_cell(
        f"{stats['core_loc']} Core LOC ({stats['full_repo_loc']} full), max {stats['max_file_loc']} L, {deps} deps",
        {**stats, "runtime_deps": deps},
    )


def run_arena5(
    *, repo_root: Path, hermes_root: Path | None, openclaw_root: Path | None,
    run_hygiene_tools: bool, task_timeout: float, reproduce_cmd: str,
) -> dict[str, Any]:
    """Execute Arena 5 (Engineering Hygiene & Footprint)."""
    t_sec = validate_timeout(task_timeout, label="task_timeout")
    v_cell = _measure_verkt(repo_root, run_hygiene_tools=run_hygiene_tools, timeout_sec=t_sec)
    a_cell = na_cell("closed-source binary")
    h_cell = _measure_hermes(hermes_root)
    o_cell = _measure_openclaw(openclaw_root)
    notes = [
        "Core LOC counts non-empty, non-comment source lines in core runtime directories; "
        "max_file_loc counts total physical lines.",
    ]
    return ArenaResult(
        "arena5_hygiene", "Arena 5: Engineering Hygiene & Codebase Footprint",
        reproduce_cmd, v_cell, a_cell, h_cell, o_cell, notes,
    ).to_dict()

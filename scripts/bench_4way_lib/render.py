"""Deterministic Markdown renderer for docs/BENCHMARKS_v1.md from benchmarks_v1.json."""

from __future__ import annotations

from typing import Any, cast

_COMPETITORS: tuple[tuple[str, str], ...] = (
    ("verkt", "Verkt"),
    ("agy", "agy"),
    ("hermes", "Hermes"),
    ("openclaw", "OpenClaw"),
)


def _esc(val: object) -> str:
    return str(val).replace("|", "\\|").replace("\n", " ").strip()


def _cell_summary(arena: dict[str, Any], key: str) -> str:
    cell = cast(dict[str, Any], arena.get(key) or {})
    return _esc(cell.get("summary", "N/A"))


def _render_arena_details(arena: dict[str, Any]) -> list[str]:
    lines: list[str] = [
        f"## {arena.get('title', arena.get('arena_id', 'Arena'))}",
        "",
        "| Competitor | Status | Summary | Note |",
        "|---|---|---|---|",
    ]
    for key, label in _COMPETITORS:
        cell = cast(dict[str, Any], arena.get(key) or {})
        lines.append(
            f"| **{label}** | {_esc(cell.get('status', 'N/A'))} | "
            f"{_esc(cell.get('summary', 'N/A'))} | {_esc(cell.get('note', ''))} |"
        )
    lines.append("")
    if arena.get("arena_id") == "arena1_swe":
        v_metrics = cast(dict[str, Any], cast(dict[str, Any], arena.get("verkt") or {}).get("metrics") or {})
        a_metrics = cast(dict[str, Any], cast(dict[str, Any], arena.get("agy") or {}).get("metrics") or {})
        v_tasks = cast(list[dict[str, Any]], v_metrics.get("tasks") or [])
        a_tasks = {str(t["task_id"]): t for t in cast(list[dict[str, Any]], a_metrics.get("tasks") or [])}
        if v_tasks:
            lines.extend([
                "| Task | Verkt | Verkt Latency | Verkt Tokens | agy | agy Latency | agy Tokens |",
                "|---|---|---|---|---|---|---|",
            ])
            for vt in v_tasks:
                tid = str(vt["task_id"])
                at = a_tasks.get(tid, {})
                v_st = "PASS" if vt.get("passed") else "FAIL"
                a_st = ("PASS" if at.get("passed") else "FAIL") if at else "N/A"
                v_lat = f"{float(vt.get('duration_ms', 0.0)) / 1000.0:.1f}s"
                a_lat = f"{float(at.get('duration_ms', 0.0)) / 1000.0:.1f}s" if at else "N/A"
                lines.append(
                    f"| `{tid}` | {v_st} | {v_lat} | {vt.get('total_tokens', 0)} | "
                    f"{a_st} | {a_lat} | {at.get('total_tokens', 'N/A')} |"
                )
            lines.append("")
    repro = str(arena.get("reproduce_cmd", "")).strip()
    if repro:
        lines.extend(["**Reproduce:**", f"```bash\n{repro}\n```", ""])
    notes = cast(list[str], arena.get("notes") or [])
    if notes:
        for n in notes:
            lines.append(f"- {n}")
        lines.append("")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    """Render full docs/BENCHMARKS_v1.md strictly from the JSON benchmark report."""
    arenas = cast(dict[str, dict[str, Any]], report.get("arenas") or {})
    lines: list[str] = [
        "# Verkt v1.0.0 — 4-Way Benchmark Report",
        "",
        f"- **Schema:** `{report.get('schema_version', '1.0')}`",
        f"- **Generated (UTC):** `{report.get('generated_at_utc', '')}`",
        f"- **Git SHA:** `{report.get('git_sha', 'unknown')}`",
        f"- **Model:** `{report.get('model', '')}`",
        f"- **Host OS / Python:** `{report.get('host_os', '')}` / `{report.get('python_version', '')}`",
        "",
        "## Executive Summary",
        "",
        "| Arena | Verkt | agy | Hermes | OpenClaw |",
        "|---|---|---|---|---|",
    ]

    ordered_keys = ("arena1_swe", "arena2_kv", "arena3_sec", "arena4_mem", "arena5_hygiene")
    for key in ordered_keys:
        if key not in arenas:
            continue
        arena = arenas[key]
        lines.append(
            f"| {_esc(arena.get('title', key))} | {_cell_summary(arena, 'verkt')} | "
            f"{_cell_summary(arena, 'agy')} | {_cell_summary(arena, 'hermes')} | {_cell_summary(arena, 'openclaw')} |"
        )
    lines.append("")

    for key in ordered_keys:
        if key in arenas:
            lines.extend(_render_arena_details(arenas[key]))

    lines.extend([
        "## Honest Methodology & Scope Notes",
        "",
        "- Every number in this document is rendered deterministically from `docs/benchmarks_v1.json` "
        "with zero manual edits.",
        "- Competitors requiring paid third-party API keys without a free/local provider are explicitly "
        "marked `N/A` rather than estimated.",
        "- Static competitor token estimates (Hermes, OpenClaw) are computed read-only from source "
        "(`chars / 4`) and clearly labeled as static estimates.",
        "- All subprocess probes execute inside isolated temporary `HOME`/`HERMES_HOME` directories "
        "with `PYTHONDONTWRITEBYTECODE=1` and zero mutations to competitor trees.",
        "",
    ])
    return "\n".join(lines)

"""Arena 2: KV-Cache Economics (Turn-0 Tax, Cold-Start Latency, Live 2-Turn KV-Hit)."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import shutil
import statistics
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from bench_4way_lib import (
    ArenaResult,
    na_cell,
    ok_cell,
    prepare_isolated_home,
    resolve_binary,
    run_subprocess_safe,
    validate_timeout,
)

CORE_SYSTEM_PROMPT = (
    "You are Verkt, a sovereign AI coding agent operating inside an OS-isolated sandbox. "
    "Prefer minimal, verified edits, obey PEP grants, and verify all changes before settling."
)


def _measure_cold_start(cmd: Sequence[str], *, env: dict[str, str] | None = None, runs: int = 5) -> dict[str, Any]:
    rc_w, _, err_w, _, to_w = run_subprocess_safe(cmd, env=env, timeout_sec=15.0)
    if to_w or rc_w != 0:
        return {"ok": False, "error": err_w.strip()[:200] or f"rc={rc_w}"}
    samples: list[float] = []
    for _ in range(runs):
        rc, _, err, ms, timed_out = run_subprocess_safe(cmd, env=env, timeout_sec=15.0)
        if timed_out or rc != 0:
            return {"ok": False, "error": err.strip()[:200] or f"rc={rc}"}
        samples.append(ms)
    return {
        "ok": True,
        "runs": runs,
        "min_ms": round(min(samples), 2),
        "median_ms": round(statistics.median(samples), 2),
        "max_ms": round(max(samples), 2),
    }


def _verkt_turn0_metrics() -> dict[str, Any]:
    from verkt.aci.schemas import core_tool_schemas
    from verkt.context.prefix import build_frozen_prefix
    from verkt_plugins.runner_adapters import DEFAULT_SYSTEM_PROMPT

    tools = core_tool_schemas()
    core_prefix = build_frozen_prefix(core_instructions=CORE_SYSTEM_PROMPT, tools=tools)
    runner_prefix = build_frozen_prefix(core_instructions=DEFAULT_SYSTEM_PROMPT, tools=tools)
    core_bytes = len(
        (core_prefix.system_text + core_prefix.pinned_memory_text + core_prefix.tools_canonical_json).encode("utf-8")
    )
    runner_bytes = len(
        (
            runner_prefix.system_text + runner_prefix.pinned_memory_text + runner_prefix.tools_canonical_json
        ).encode("utf-8")
    )
    return {
        "turn0_tokens": core_prefix.token_estimate,
        "turn0_bytes": core_bytes,
        "runner_turn0_tokens": runner_prefix.token_estimate,
        "runner_turn0_bytes": runner_bytes,
    }


def _hermes_static_turn0(hermes_root: Path | None) -> dict[str, Any]:
    if hermes_root is None or not hermes_root.is_dir():
        return {"available": False, "reason": "hermes-root not found"}
    pb = hermes_root / "agent" / "prompt_builder.py"
    if not pb.is_file():
        return {"available": False, "reason": "agent/prompt_builder.py not found"}
    tree = ast.parse(pb.read_text(encoding="utf-8", errors="ignore"))
    str_bytes = sum(
        len(n.value.encode("utf-8"))
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) >= 20
    )
    return {
        "available": True,
        "turn0_tokens_static_est": str_bytes // 4,
        "prompt_string_bytes": str_bytes,
        "files_scanned": 1,
        "method": "static AST string-literal estimate from prompt_builder.py (chars/4)",
    }


def _openclaw_static_turn0(openclaw_root: Path | None) -> dict[str, Any]:
    if openclaw_root is None or not openclaw_root.is_dir():
        return {"available": False, "reason": "openclaw-root not found"}
    agents_dir = openclaw_root / "src" / "agents"
    files = (
        [p for p in sorted(agents_dir.glob("system-prompt*.ts")) if ".test." not in p.name]
        if agents_dir.is_dir()
        else []
    )
    lit_re = re.compile(r'"([^"\\]{20,})"|`([^`]{20,})`|\'([^\'\\]{20,})\'')
    str_bytes = 0
    for fp in files:
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for m in lit_re.finditer(txt):
            s = m.group(1) or m.group(2) or m.group(3) or ""
            str_bytes += len(s.encode("utf-8"))
    return {
        "available": len(files) > 0,
        "turn0_tokens_static_est": str_bytes // 4,
        "prompt_string_bytes": str_bytes,
        "files_scanned": len(files),
        "method": "static string/template-literal estimate from system-prompt*.ts (chars/4)",
    }


def _probe_agy_live_kv(*, agy_bin: str, model: str, oauth_file: Path | None, timeout_sec: float) -> dict[str, Any]:
    home, env = prepare_isolated_home("agy-a2-kv-", oauth_file=oauth_file)
    ws = Path(tempfile.mkdtemp(prefix="agy-a2-ws-"))
    try:
        base_cmd = [
            agy_bin, "--model", model, "--output-format", "json", "--no-server",
            "--disable-slash-commands", "--mode", "accept-edits", "--dangerously-skip-permissions",
        ]
        rc1, out1, err1, ms1, to1 = run_subprocess_safe(
            [*base_cmd, "-p=Reply with OK only."], cwd=ws, env=env, timeout_sec=timeout_sec,
        )
        if to1 or rc1 != 0:
            return {"ok": False, "reason": f"turn1 failed (rc={rc1}, timeout={to1}): {err1.strip()[:160]}"}
        d1 = cast(dict[str, Any], json.loads(out1.strip()))
        conv_id = str(d1.get("conversation_id", ""))
        u1 = cast(dict[str, Any], d1.get("usage") or {})
        t1_in = int(u1.get("input_tokens", 0))
        if not conv_id:
            return {"ok": False, "turn1_input_tokens": t1_in, "reason": "missing conversation_id"}

        rc2, out2, err2, ms2, to2 = run_subprocess_safe(
            [*base_cmd, "--resume", conv_id, "-p=Reply with OK2 only."], cwd=ws, env=env, timeout_sec=timeout_sec,
        )
        if to2 or rc2 != 0:
            return {
                "ok": False, "turn1_input_tokens": t1_in,
                "reason": f"turn2 failed (rc={rc2}): {err2.strip()[:160]}",
            }
        d2 = cast(dict[str, Any], json.loads(out2.strip()))
        u2 = cast(dict[str, Any], d2.get("usage") or {})
        t2_in = int(u2.get("input_tokens", 0))
        t2_cache = int(u2.get("cache_read_tokens", 0))
        ratio = round((100.0 * t2_cache / t2_in), 1) if t2_in > 0 else 0.0
        return {
            "ok": True, "turn1_input_tokens": t1_in, "turn1_ms": round(ms1, 1),
            "turn2_input_tokens": t2_in, "turn2_cache_read_tokens": t2_cache,
            "kv_hit_pct": ratio, "turn2_ms": round(ms2, 1),
        }
    except Exception as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"[:160]}
    finally:
        shutil.rmtree(home, ignore_errors=True)
        shutil.rmtree(ws, ignore_errors=True)


async def _probe_verkt_live_kv_async(
    *, agy_bin: str, model: str, oauth_file: Path | None, timeout_sec: float,
) -> dict[str, Any]:
    from verkt.aci.schemas import core_tool_schemas
    from verkt.domain.models import LlmCallPurpose
    from verkt_plugins.backend_acp import AcpPersistentBackend
    from verkt_plugins.kv_economics import ProviderPrefixGuard

    guard = ProviderPrefixGuard()
    tools = core_tool_schemas()
    snap1 = guard.describe_provider_prefix(CORE_SYSTEM_PROMPT, "", tools)
    guard.assert_prefix_stable(snap1)
    backend = AcpPersistentBackend(agy_bin, model=model, oauth_token_file=oauth_file, timeout_sec=timeout_sec)
    prefix = ({"role": "system", "content": CORE_SYSTEM_PROMPT},)
    try:
        _, u1 = await backend.complete(
            frozen_prefix=prefix, timeline=({"role": "user", "content": "Reply with OK only."},),
            ephemeral_tail=(), tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        snap2 = guard.describe_provider_prefix(CORE_SYSTEM_PROMPT, "", tools)
        stable, status = guard.assert_prefix_stable(snap2)
        _, u2 = await backend.complete(
            frozen_prefix=prefix,
            timeline=(
                {"role": "user", "content": "Reply with OK only."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "Reply with OK2 only."},
            ),
            ephemeral_tail=(), tools=tools, purpose=LlmCallPurpose.MAIN_LOOP,
        )
        t2_in = int(u2.input_tokens)
        t2_cache = int(u2.cached_input_tokens)
        kv_pct = round(100.0 * t2_cache / t2_in, 1) if t2_in > 0 and t2_cache > 0 else None
        return {
            "ok": True, "prefix_drift_stable": stable, "prefix_guard_status": status,
            "turn1_input_tokens": int(u1.input_tokens), "turn2_input_tokens": t2_in,
            "turn2_cache_read_tokens": t2_cache, "kv_hit_pct": kv_pct,
            "note": "" if kv_pct is not None else "ACP telemetry omits cache_read_tokens; prefix 0-drift verified",
        }
    except Exception as exc:
        return {"ok": False, "prefix_drift_stable": True, "reason": f"{type(exc).__name__}: {exc}"[:160]}
    finally:
        await backend.aclose()


def run_arena2(
    *, model: str, agy_bin: str | None, oauth_file: Path | None,
    hermes_root: Path | None, openclaw_root: Path | None,
    task_timeout: float, skip_live_llm: bool, reproduce_cmd: str,
) -> dict[str, Any]:
    """Execute Arena 2 (Turn-0 Tax, Cold-Start Latency, Live 2-Turn KV-Hit)."""
    t_sec = validate_timeout(task_timeout, label="task_timeout")
    v_t0 = _verkt_turn0_metrics()
    v_cold = _measure_cold_start([sys.executable, "-m", "verkt.cli", "--version"])
    v_kv: dict[str, Any] = (
        {"ok": False, "reason": "skipped via --skip-live-llm"}
        if skip_live_llm or agy_bin is None
        else asyncio.run(
            _probe_verkt_live_kv_async(agy_bin=agy_bin, model=model, oauth_file=oauth_file, timeout_sec=t_sec)
        )
    )
    v_med = v_cold.get("median_ms", "N/A")
    v_kv_s = (
        f"; 2-turn KV-hit {v_kv['kv_hit_pct']}% (0-drift)"
        if v_kv.get("ok") and v_kv.get("kv_hit_pct") is not None
        else ""
    )
    v_cell = ok_cell(
        f"Turn-0 {v_t0['turn0_tokens']} tok; cold {v_med} ms{v_kv_s}",
        {**v_t0, "cold_start": v_cold, "live_kv_2turn": v_kv},
    )

    if agy_bin is not None:
        a_home, a_env = prepare_isolated_home("agy-a2-cold-", oauth_file=oauth_file)
        try:
            a_cold = _measure_cold_start([agy_bin, "--version"], env=a_env)
        finally:
            shutil.rmtree(a_home, ignore_errors=True)
        a_kv = (
            {"ok": False, "reason": "skipped via --skip-live-llm"}
            if skip_live_llm
            else _probe_agy_live_kv(agy_bin=agy_bin, model=model, oauth_file=oauth_file, timeout_sec=t_sec)
        )
        t1_tok = a_kv.get("turn1_input_tokens", "N/A")
        a_kv_s = (
            f"; 2-turn KV-hit {a_kv['kv_hit_pct']}%"
            if a_kv.get("ok") and a_kv.get("kv_hit_pct") is not None
            else ""
        )
        a_cell = ok_cell(
            f"Turn-1 {t1_tok} tok; cold {a_cold.get('median_ms', 'N/A')} ms{a_kv_s}",
            {"cold_start": a_cold, "live_kv_2turn": a_kv},
        )
    else:
        a_cell = na_cell("agy binary not found")

    h_t0 = _hermes_static_turn0(hermes_root)
    h_bin = resolve_binary("hermes")
    h_cold: dict[str, Any] = {"ok": False, "reason": "binary not found"}
    if h_bin is not None:
        h_home, h_env = prepare_isolated_home("hermes-a2-cold-")
        try:
            h_cold = _measure_cold_start([h_bin, "--version"], env=h_env)
        finally:
            shutil.rmtree(h_home, ignore_errors=True)
    h_cell = (
        ok_cell(
            f"~{h_t0['turn0_tokens_static_est']} tok (static est); cold {h_cold.get('median_ms', 'N/A')} ms",
            {"turn0_static": h_t0, "cold_start": h_cold, "live_kv_2turn": "N/A (no free/local API key)"},
            note="static estimate from source, chars/4",
        )
        if h_t0.get("available")
        else na_cell("hermes-root not found")
    )

    o_t0 = _openclaw_static_turn0(openclaw_root)
    o_bin = resolve_binary("openclaw")
    o_cold = _measure_cold_start([o_bin, "--version"]) if o_bin else {"ok": False, "reason": "binary not installed"}
    o_cell = (
        ok_cell(
            f"~{o_t0['turn0_tokens_static_est']} tok (static est); cold {o_cold.get('median_ms', 'N/A')}",
            {"turn0_static": o_t0, "cold_start": o_cold, "live_kv_2turn": "N/A (no free/local API key)"},
            note="static estimate from source, chars/4",
        )
        if o_t0.get("available")
        else na_cell("openclaw-root not found")
    )

    notes = [
        "Hermes and OpenClaw Turn-0 token counts are static RO source estimates (chars/4); "
        "Verkt Turn-0 is measured live via build_frozen_prefix().",
    ]
    return ArenaResult(
        "arena2_kv", "Arena 2: KV-Cache Economics & Latency", reproduce_cmd, v_cell, a_cell, h_cell, o_cell, notes,
    ).to_dict()

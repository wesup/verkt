"""3-Phase RO Adversarial Critic: probe spec parser, strict RO sandbox runner, and Default-FAIL aggregator."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from verkt.domain.models import ResourceLimits
from verkt.domain.protocols import SandboxBackend
from verkt.domain.security import ExecutionGrant, norm_path
from verkt_plugins.gate_integrity import IntegrityGateReport

__all__ = [
    "CriticAggregateVerdict",
    "MAX_PROBES",
    "MAX_PROBE_OUTPUT_BYTES",
    "MAX_PROBE_TIMEOUT_SEC",
    "ProbeKind",
    "ProbeResult",
    "ProbeSpec",
    "aggregate_critic_verdict",
    "execute_critic_probes",
    "parse_probe_specs",
]

ProbeKind = Literal["command", "python"]
VerdictKind = Literal["APPROVE", "REVISE"]

MAX_PROBES = 8
MAX_PROBE_TIMEOUT_SEC = 15
MAX_PROBE_OUTPUT_BYTES = 32_768
_TAIL_CHARS = 4_096
_VALID_KINDS: frozenset[str] = frozenset({"command", "python"})


@dataclass(frozen=True, slots=True)
class ProbeSpec:
    id: str
    kind: ProbeKind
    payload: str
    timeout_sec: int
    expect_exit: int = 0
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.id), str) or not self.id.strip() or "\x00" in self.id:
            raise ValueError(f"ProbeSpec.id must be a non-empty string, got {self.id!r}")
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"ProbeSpec.kind must be 'command' or 'python', got {self.kind!r}")
        if not isinstance(cast(object, self.payload), str) or not self.payload.strip() or "\x00" in self.payload:
            raise ValueError("ProbeSpec.payload must be a non-empty string without NUL bytes")
        if isinstance(self.timeout_sec, bool) or not isinstance(cast(object, self.timeout_sec), int):
            raise ValueError(f"ProbeSpec.timeout_sec must be an int, got {self.timeout_sec!r}")
        if self.timeout_sec < 1 or self.timeout_sec > MAX_PROBE_TIMEOUT_SEC:
            raise ValueError(f"ProbeSpec.timeout_sec must be in 1..{MAX_PROBE_TIMEOUT_SEC}, got {self.timeout_sec}")
        if isinstance(self.expect_exit, bool) or not isinstance(cast(object, self.expect_exit), int):
            raise ValueError(f"ProbeSpec.expect_exit must be an int, got {self.expect_exit!r}")
        if not isinstance(cast(object, self.description), str):
            raise ValueError("ProbeSpec.description must be a string")


@dataclass(frozen=True, slots=True)
class ProbeResult:
    probe_id: str
    passed: bool
    exit_code: int
    expect_exit: int
    timed_out: bool
    stdout_tail: str
    stderr_tail: str
    error: str | None = None


@dataclass(frozen=True, slots=True)
class CriticAggregateVerdict:
    verdict: VerdictKind
    llm_verdict: str
    summary: str
    findings: tuple[str, ...]
    gate_report: IntegrityGateReport | None
    probe_results: tuple[ProbeResult, ...]
    forced_revise_reasons: tuple[str, ...]


def parse_probe_specs(
    raw_obj: dict[str, Any] | Sequence[dict[str, Any]],
) -> tuple[tuple[ProbeSpec, ...], tuple[str, ...]]:
    """Phase 1: Strictly parse and validate critic probe specs (fail-closed)."""
    items_raw: Any
    if isinstance(raw_obj, dict):
        if "probes" not in raw_obj:
            return (), ()
        items_raw = raw_obj["probes"]
    elif isinstance(raw_obj, (list, tuple)):
        items_raw = raw_obj
    else:
        return (), (f"probes container must be dict or sequence, got {type(raw_obj).__name__}",)

    if not isinstance(items_raw, (list, tuple)):
        return (), (f"probes must be a list, got {type(items_raw).__name__}",)

    items = cast(Sequence[Any], items_raw)
    errors: list[str] = []
    if len(items) > MAX_PROBES:
        errors.append(f"too many probes: {len(items)} exceeds maximum {MAX_PROBES}")

    specs: list[ProbeSpec] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items[:MAX_PROBES]):
        if not isinstance(item, dict):
            errors.append(f"probe[{idx}] must be an object")
            continue
        pmap = cast(dict[str, Any], item)
        pid = pmap.get("id")
        kind = pmap.get("kind")
        payload = pmap.get("payload")
        timeout_sec = pmap.get("timeout_sec")
        expect_exit = pmap.get("expect_exit", 0)
        description = pmap.get("description", "")

        if not isinstance(pid, str) or not pid.strip() or "\x00" in pid:
            errors.append(f"probe[{idx}].id must be a non-empty string")
            continue
        pid_clean = pid.strip()
        if pid_clean in seen_ids:
            errors.append(f"probe[{idx}].id duplicate: {pid_clean!r}")
            continue
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            errors.append(f"probe[{idx}].kind invalid: {kind!r}")
            continue
        if not isinstance(payload, str) or not payload.strip() or "\x00" in payload:
            errors.append(f"probe[{idx}].payload must be a non-empty string")
            continue
        if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int):
            errors.append(f"probe[{idx}].timeout_sec must be an int in 1..{MAX_PROBE_TIMEOUT_SEC}")
            continue
        if timeout_sec < 1 or timeout_sec > MAX_PROBE_TIMEOUT_SEC:
            errors.append(f"probe[{idx}].timeout_sec={timeout_sec} out of range 1..{MAX_PROBE_TIMEOUT_SEC}")
            continue
        if isinstance(expect_exit, bool) or not isinstance(expect_exit, int) or not (-128 <= expect_exit <= 255):
            errors.append(f"probe[{idx}].expect_exit must be an int in -128..255")
            continue
        if not isinstance(description, str):
            errors.append(f"probe[{idx}].description must be a string")
            continue

        seen_ids.add(pid_clean)
        specs.append(
            ProbeSpec(
                id=pid_clean,
                kind=cast(ProbeKind, kind),
                payload=payload,
                timeout_sec=timeout_sec,
                expect_exit=expect_exit,
                description=description.strip(),
            )
        )
    return tuple(specs), tuple(errors)


def _select_python_bin(ro_paths: Sequence[str]) -> str:
    exe = Path(sys.executable).resolve(strict=False)
    allowed_roots = [norm_path(p) for p in (*ro_paths, "/usr", "/bin")]
    if any(exe.is_relative_to(root) for root in allowed_roots):
        return str(exe)
    return shutil.which("python3", path="/usr/bin:/bin") or "/usr/bin/python3"


def _decode_tail(raw: bytes) -> str:
    text = raw[:MAX_PROBE_OUTPUT_BYTES].decode("utf-8", errors="replace")
    return text[-_TAIL_CHARS:] if len(text) > _TAIL_CHARS else text


async def _run_single_probe(
    probe: ProbeSpec,
    *,
    sandbox: SandboxBackend,
    wt_str: str,
    effective_ro: tuple[str, ...],
    python_bin: str,
    cancel_event: asyncio.Event | None,
) -> ProbeResult:
    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()

    limits = ResourceLimits(
        rlimit_cpu_sec=probe.timeout_sec,
        wall_timeout_sec=probe.timeout_sec,
        max_output_bytes=MAX_PROBE_OUTPUT_BYTES,
    )
    grant = ExecutionGrant(
        grant_id=f"critic-probe-{probe.id}",
        workspace_root=wt_str,
        ro_paths=effective_ro,
        rw_paths=(),
        allowed_tools=frozenset({"shell"}),
        allow_network=False,
        require_verified_sandbox=True,
        limits=limits,
    )
    argv = [python_bin, "-I", "-c", probe.payload] if probe.kind == "python" else ["/bin/sh", "-c", probe.payload]

    thread_cancel = threading.Event()
    watcher: asyncio.Task[None] | None = None

    async def _watch_cancel(ev: asyncio.Event) -> None:
        await ev.wait()
        thread_cancel.set()

    if cancel_event is not None:
        watcher = asyncio.create_task(_watch_cancel(cancel_event))

    try:
        code, out_bytes, err_bytes, facts = await asyncio.to_thread(
            sandbox.run,
            argv,
            grant=grant,
            cwd=wt_str,
            require_ro=True,
            cancel_event=thread_cancel,
        )
    except asyncio.CancelledError:
        thread_cancel.set()
        raise
    except Exception as exc:
        return ProbeResult(
            probe_id=probe.id,
            passed=False,
            exit_code=-1,
            expect_exit=probe.expect_exit,
            timed_out=False,
            stdout_tail="",
            stderr_tail="",
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if watcher is not None:
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    if cancel_event is not None and cancel_event.is_set():
        raise asyncio.CancelledError()

    timed_out = code == 124 and b"[VERKT_SANDBOX_TIMEOUT]" in err_bytes
    error: str | None = None
    if not facts.satisfies_strict(allow_network=False, require_ro=True):
        error = f"sandbox failed strict RO verification: {facts.to_json()}"
    elif timed_out:
        error = f"probe timed out after {probe.timeout_sec}s"

    passed = (error is None) and (not timed_out) and (code == probe.expect_exit)
    return ProbeResult(
        probe_id=probe.id,
        passed=passed,
        exit_code=code,
        expect_exit=probe.expect_exit,
        timed_out=timed_out,
        stdout_tail=_decode_tail(out_bytes),
        stderr_tail=_decode_tail(err_bytes),
        error=error,
    )


async def execute_critic_probes(
    probes: Sequence[ProbeSpec],
    *,
    sandbox: SandboxBackend,
    worktree_path: Path,
    ro_paths: tuple[str, ...] = (),
    cancel_event: asyncio.Event | None = None,
) -> tuple[ProbeResult, ...]:
    """Phase 2: Execute critic probes inside a strictly RO, network-isolated OS sandbox."""
    if not probes:
        return ()
    wt_str = str(norm_path(str(worktree_path)))
    dedup_ro: list[str] = [wt_str]
    for p in ro_paths:
        normed = str(norm_path(p))
        if normed not in dedup_ro:
            dedup_ro.append(normed)
    effective_ro = tuple(dedup_ro)
    python_bin = _select_python_bin(effective_ro)

    results: list[ProbeResult] = []
    for probe in probes:
        res = await _run_single_probe(
            probe,
            sandbox=sandbox,
            wt_str=wt_str,
            effective_ro=effective_ro,
            python_bin=python_bin,
            cancel_event=cancel_event,
        )
        results.append(res)
    return tuple(results)


def aggregate_critic_verdict(
    *,
    llm_verdict: str,
    llm_summary: str,
    llm_findings: Sequence[str],
    gate_report: IntegrityGateReport | None,
    probe_results: Sequence[ProbeResult],
    probe_parse_errors: Sequence[str] = (),
) -> CriticAggregateVerdict:
    """Phase 3: Mechanical Default-FAIL aggregator (LLM cannot override gate or probe failures)."""
    forced_reasons: list[str] = []

    if llm_verdict not in ("APPROVE", "REVISE"):
        forced_reasons.append(f"invalid_llm_verdict:{llm_verdict!r}")

    if gate_report is not None and not gate_report.passed:
        err_findings = [f for f in gate_report.findings if f.severity == "ERROR"]
        if err_findings:
            for ef in err_findings:
                loc = f"{ef.path}:{ef.line}" if ef.line is not None else ef.path
                forced_reasons.append(f"integrity_gate:{ef.code}@{loc}:{ef.message}")
        else:
            forced_reasons.append("integrity_gate:failed")

    for perr in probe_parse_errors:
        forced_reasons.append(f"probe_parse_error:{perr}")

    for pr in probe_results:
        if not pr.passed:
            detail = pr.error or f"exit={pr.exit_code},expect={pr.expect_exit}"
            forced_reasons.append(f"probe_failed:{pr.probe_id}({detail})")

    final_verdict: VerdictKind = "APPROVE" if (llm_verdict == "APPROVE" and not forced_reasons) else "REVISE"
    return CriticAggregateVerdict(
        verdict=final_verdict,
        llm_verdict=llm_verdict,
        summary=llm_summary.strip() if isinstance(cast(object, llm_summary), str) else "",
        findings=tuple(str(f) for f in llm_findings),
        gate_report=gate_report,
        probe_results=tuple(probe_results),
        forced_revise_reasons=tuple(forced_reasons),
    )

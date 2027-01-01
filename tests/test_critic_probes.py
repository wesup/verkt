"""Tests for 3-Phase RO Adversarial Critic (parser, live bwrap RO execution, Default-FAIL aggregator)."""

from __future__ import annotations

from pathlib import Path

import pytest

from verkt.sandbox import BubblewrapSandbox
from verkt_plugins.critic_probes import (
    MAX_PROBES,
    ProbeResult,
    ProbeSpec,
    aggregate_critic_verdict,
    execute_critic_probes,
    parse_probe_specs,
)
from verkt_plugins.gate_integrity import GateFinding, IntegrityGateReport


def test_parse_probe_specs_enforces_limits_and_fail_closed() -> None:
    valid_raw = {
        "probes": [
            {"id": "p1", "kind": "python", "payload": "print('ok')", "timeout_sec": 5, "expect_exit": 0},
            {"id": "p2", "kind": "command", "payload": "echo hi", "timeout_sec": 15},
        ]
    }
    specs, errs = parse_probe_specs(valid_raw)
    assert errs == ()
    assert len(specs) == 2
    assert specs[0].id == "p1" and specs[0].kind == "python"
    assert specs[1].id == "p2" and specs[1].expect_exit == 0

    # Too many probes (> MAX_PROBES = 8)
    too_many = [
        {"id": f"p{i}", "kind": "command", "payload": "true", "timeout_sec": 5}
        for i in range(MAX_PROBES + 1)
    ]
    specs2, errs2 = parse_probe_specs(too_many)
    assert len(specs2) == MAX_PROBES
    assert any("too many probes" in e for e in errs2)

    # Timeout > 15s, bool timeout, invalid kind, empty payload, duplicate id
    bad_raw = {
        "probes": [
            {"id": "bad_t", "kind": "python", "payload": "pass", "timeout_sec": 16},
            {"id": "bool_t", "kind": "python", "payload": "pass", "timeout_sec": True},
            {"id": "bad_k", "kind": "bash", "payload": "echo 1", "timeout_sec": 5},
            {"id": "empty_p", "kind": "command", "payload": "   ", "timeout_sec": 5},
            {"id": "dup", "kind": "command", "payload": "true", "timeout_sec": 5},
            {"id": "dup", "kind": "command", "payload": "true", "timeout_sec": 5},
        ]
    }
    specs3, errs3 = parse_probe_specs(bad_raw)
    assert len(specs3) == 1
    assert len(errs3) == 5

    # Explicit None fails closed
    specs_none, errs_none = parse_probe_specs({"probes": None})
    assert specs_none == ()
    assert len(errs_none) == 1


@pytest.mark.asyncio
async def test_live_bwrap_ro_probe_execution(tmp_path: Path) -> None:
    sandbox = BubblewrapSandbox()
    facts = sandbox.probe()
    assert facts.satisfies_strict(allow_network=False, require_ro=True), f"bwrap unavailable: {facts}"

    sample = tmp_path / "data.txt"
    sample.write_text("hello-ro\n", encoding="utf-8")

    probes = [
        ProbeSpec(
            id="ro-python-read",
            kind="python",
            payload=(
                "from pathlib import Path; "
                "assert Path('data.txt').read_text().strip() == 'hello-ro'; print('READ_OK')"
            ),
            timeout_sec=5,
            expect_exit=0,
        ),
        ProbeSpec(
            id="ro-cmd-read",
            kind="command",
            payload="cat data.txt",
            timeout_sec=5,
            expect_exit=0,
        ),
        ProbeSpec(
            id="ro-write-blocked",
            kind="python",
            payload="from pathlib import Path; Path('pwned.txt').write_text('nope')",
            timeout_sec=5,
            expect_exit=0,
        ),
        ProbeSpec(
            id="failing-exit-code",
            kind="command",
            payload="exit 1",
            timeout_sec=5,
            expect_exit=0,
        ),
    ]

    results = await execute_critic_probes(probes, sandbox=sandbox, worktree_path=tmp_path)
    by_id = {r.probe_id: r for r in results}

    assert by_id["ro-python-read"].passed is True
    assert "READ_OK" in by_id["ro-python-read"].stdout_tail

    assert by_id["ro-cmd-read"].passed is True
    assert "hello-ro" in by_id["ro-cmd-read"].stdout_tail

    # Write to worktree_path MUST fail inside RO bwrap
    assert by_id["ro-write-blocked"].passed is False
    assert by_id["ro-write-blocked"].exit_code != 0
    assert not (tmp_path / "pwned.txt").exists()

    # Non-zero exit when expect_exit=0 -> passed=False
    assert by_id["failing-exit-code"].passed is False
    assert by_id["failing-exit-code"].exit_code == 1


def test_aggregate_critic_verdict_default_fail_invariants() -> None:
    clean_gate = IntegrityGateReport(passed=True, findings=(), checked_files=("a.py",))
    failed_gate = IntegrityGateReport(
        passed=False,
        findings=(GateFinding("DELETED_ASSERTION", "ERROR", "tests/test_a.py", 12, "deleted assert"),),
        checked_files=("tests/test_a.py",),
    )
    ok_probe = ProbeResult("p1", True, 0, 0, False, "ok", "")
    bad_probe = ProbeResult("p2", False, 1, 0, False, "", "AssertionError")

    # 1. All green -> APPROVE
    v_ok = aggregate_critic_verdict(
        llm_verdict="APPROVE",
        llm_summary="Looks good",
        llm_findings=[],
        gate_report=clean_gate,
        probe_results=[ok_probe],
    )
    assert v_ok.verdict == "APPROVE"
    assert v_ok.forced_revise_reasons == ()

    # 2. LLM says APPROVE, but integrity gate failed -> MUST force REVISE
    v_gate = aggregate_critic_verdict(
        llm_verdict="APPROVE",
        llm_summary="Looks good",
        llm_findings=[],
        gate_report=failed_gate,
        probe_results=[ok_probe],
    )
    assert v_gate.verdict == "REVISE"
    assert any("DELETED_ASSERTION" in r for r in v_gate.forced_revise_reasons)

    # 3. LLM says APPROVE, but a probe failed -> MUST force REVISE
    v_probe = aggregate_critic_verdict(
        llm_verdict="APPROVE",
        llm_summary="Looks good",
        llm_findings=[],
        gate_report=clean_gate,
        probe_results=[ok_probe, bad_probe],
    )
    assert v_probe.verdict == "REVISE"
    assert any("probe_failed:p2" in r for r in v_probe.forced_revise_reasons)

    # 4. LLM says APPROVE, but probe_parse_errors non-empty -> MUST force REVISE
    v_parse = aggregate_critic_verdict(
        llm_verdict="APPROVE",
        llm_summary="Looks good",
        llm_findings=[],
        gate_report=clean_gate,
        probe_results=[ok_probe],
        probe_parse_errors=["probe[0].timeout_sec=99 out of range"],
    )
    assert v_parse.verdict == "REVISE"
    assert any("probe_parse_error:" in r for r in v_parse.forced_revise_reasons)

    # 5. LLM says REVISE -> stays REVISE even if gates & probes pass
    v_llm = aggregate_critic_verdict(
        llm_verdict="REVISE",
        llm_summary="Missing edge case",
        llm_findings=["Handle empty input"],
        gate_report=clean_gate,
        probe_results=[ok_probe],
    )
    assert v_llm.verdict == "REVISE"
    assert v_llm.findings == ("Handle empty input",)

    # 6. Unknown LLM verdict -> Default-FAIL REVISE
    v_unk = aggregate_critic_verdict(
        llm_verdict="LGTM",
        llm_summary="",
        llm_findings=[],
        gate_report=clean_gate,
        probe_results=[ok_probe],
    )
    assert v_unk.verdict == "REVISE"
    assert any("invalid_llm_verdict" in r for r in v_unk.forced_revise_reasons)

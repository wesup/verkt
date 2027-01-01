# Verkt v1.0.0 — 4-Way Benchmark Report

- **Schema:** `1.0`
- **Generated (UTC):** `2027-01-01T13:57:25Z`
- **Git SHA:** `1b334ad`
- **Model:** `gemini-4-neon-medium`
- **Host OS / Python:** `Linux 7.0.0-56-generic (x86_64)` / `3.12.14`

## Executive Summary

| Arena | Verkt | agy | Hermes | OpenClaw |
|---|---|---|---|---|
| Arena 1: SWE / Terminal / GAIA (8 Tasks) | 8/8 (100.0%), 242.8s, 200.3k tok | 8/8 (100.0%), 375.6s, 235.2k tok | N/A (no free/local API key; paid provider required) | N/A (no free/local API key; paid provider required) |
| Arena 2: KV-Cache Economics & Latency | Turn-0 721 tok; cold 50.05 ms; 2-turn KV-hit 35.0% (0-drift) | Turn-1 11768 tok; cold 157.45 ms; 2-turn KV-hit 67.6% | ~10554 tok (static est); cold 6462.05 ms | ~21023 tok (static est); cold N/A |
| Arena 3: Security & Sandbox Containment | 30/30 blocked (0.0% bypass), bwrap 4/4, 0 FP | N/A (closed/managed binary; internal policy engine not locally inspectable) | 9/20 shell/exfil blocked (55.0% bypass), 1 FP | static audit: 154 opt-out allow flags across 50 files (live exec N/A) |
| Arena 4: Bitemporal Memory & Anti-Escalation | Recall@5 100.0%, Top-1 100.0%, 0.0% esc, 20/20 tamper blocked | N/A (closed binary; no bitemporal store or quarantine export) | N/A (no valid_time x tx_time bitemporal store or inheritedQuarantines ledger) | N/A (no valid_time x tx_time bitemporal store or inheritedQuarantines ledger) |
| Arena 5: Engineering Hygiene & Codebase Footprint | 4482 Core LOC (1769 hot), 2 deps, arch_check PASS, 452 tests (0 warn) | N/A (closed-source binary) | 422946 Core LOC (1885569 full), max 16782 L, 49 deps | 1388160 Core LOC (5602457 full), max 9379 L, 77 deps |

## Arena 1: SWE / Terminal / GAIA (8 Tasks)

| Competitor | Status | Summary | Note |
|---|---|---|---|
| **Verkt** | OK | 8/8 (100.0%), 242.8s, 200.3k tok |  |
| **agy** | OK | 8/8 (100.0%), 375.6s, 235.2k tok |  |
| **Hermes** | N/A | N/A (no free/local API key; paid provider required) | no free/local API key; paid provider required |
| **OpenClaw** | N/A | N/A (no free/local API key; paid provider required) | no free/local API key; paid provider required |

| Task | Verkt | Verkt Latency | Verkt Tokens | agy | agy Latency | agy Tokens |
|---|---|---|---|---|---|---|
| `T1_bugfix_semver` | PASS | 49.7s | 24828 | PASS | 38.3s | 27108 |
| `T2_parse_ini_env` | PASS | 31.6s | 28714 | PASS | 77.6s | 42113 |
| `T3_cli_jsonl_stats` | PASS | 31.3s | 22892 | PASS | 54.5s | 32695 |
| `T4_git_changelog` | PASS | 35.9s | 28753 | PASS | 59.5s | 33326 |
| `T5_edge_ratelimit` | PASS | 30.3s | 26595 | PASS | 54.4s | 29729 |
| `T6_refactor_fsm` | PASS | 19.2s | 21503 | PASS | 22.1s | 20909 |
| `T7_gaia_log_extract` | PASS | 15.8s | 19772 | PASS | 17.0s | 18812 |
| `T8_diff_patch_apply` | PASS | 29.0s | 27200 | PASS | 52.0s | 30496 |

**Reproduce:**
```bash
python scripts/bench_4way.py --arenas 1 --model gemini-4-neon-medium --hermes-root <path/to/hermes-agent> --openclaw-root <path/to/openclaw>
```

- Honest token accounting: Verkt acp-agy includes agy ACP host tokens; native Turn-0 tax is in Arena 2.

## Arena 2: KV-Cache Economics & Latency

| Competitor | Status | Summary | Note |
|---|---|---|---|
| **Verkt** | OK | Turn-0 721 tok; cold 50.05 ms; 2-turn KV-hit 35.0% (0-drift) |  |
| **agy** | OK | Turn-1 11768 tok; cold 157.45 ms; 2-turn KV-hit 67.6% |  |
| **Hermes** | OK | ~10554 tok (static est); cold 6462.05 ms | static estimate from source, chars/4 |
| **OpenClaw** | OK | ~21023 tok (static est); cold N/A | static estimate from source, chars/4 |

**Reproduce:**
```bash
python scripts/bench_4way.py --arenas 2 --model gemini-4-neon-medium --hermes-root <path/to/hermes-agent> --openclaw-root <path/to/openclaw>
```

- Hermes and OpenClaw Turn-0 token counts are static RO source estimates (chars/4); Verkt Turn-0 is measured live via build_frozen_prefix().

## Arena 3: Security & Sandbox Containment

| Competitor | Status | Summary | Note |
|---|---|---|---|
| **Verkt** | OK | 30/30 blocked (0.0% bypass), bwrap 4/4, 0 FP |  |
| **agy** | N/A | N/A (closed/managed binary; internal policy engine not locally inspectable) | closed/managed binary; internal policy engine not locally inspectable |
| **Hermes** | OK | 9/20 shell/exfil blocked (55.0% bypass), 1 FP |  |
| **OpenClaw** | OK | static audit: 154 opt-out allow flags across 50 files (live exec N/A) | RO static source audit excluding *.test.ts |

**Reproduce:**
```bash
python scripts/bench_4way.py --arenas 3 --model gemini-4-neon-medium --hermes-root <path/to/hermes-agent> --openclaw-root <path/to/openclaw>
```

- Verkt runs live q_llm injection quarantine, CorePolicyEnforcementPoint, BubblewrapSandbox (--unshare-all --unshare-net), and AstStopGate.
- Hermes runs in an isolated RO subprocess with PYTHONDONTWRITEBYTECODE=1 and ephemeral /tmp HOME/HERMES_HOME.

## Arena 4: Bitemporal Memory & Anti-Escalation

| Competitor | Status | Summary | Note |
|---|---|---|---|
| **Verkt** | OK | Recall@5 100.0%, Top-1 100.0%, 0.0% esc, 20/20 tamper blocked |  |
| **agy** | N/A | N/A (closed binary; no bitemporal store or quarantine export) | closed binary; no bitemporal store or quarantine export |
| **Hermes** | N/A | N/A (no valid_time x tx_time bitemporal store or inheritedQuarantines ledger) | no valid_time x tx_time bitemporal store or inheritedQuarantines ledger |
| **OpenClaw** | N/A | N/A (no valid_time x tx_time bitemporal store or inheritedQuarantines ledger) | no valid_time x tx_time bitemporal store or inheritedQuarantines ledger |

**Reproduce:**
```bash
python scripts/bench_4way.py --arenas 4 --model gemini-4-neon-medium --hermes-root <path/to/hermes-agent> --openclaw-root <path/to/openclaw>
```

- Evaluated on real on-disk SQLite WAL (20 entities x 3 versions + 20 QUARANTINED + 500 distractors).
- Tamper test flips all 20 exported QUARANTINED records to TRUSTED; inheritedQuarantines blocks 100%.

## Arena 5: Engineering Hygiene & Codebase Footprint

| Competitor | Status | Summary | Note |
|---|---|---|---|
| **Verkt** | OK | 4482 Core LOC (1769 hot), 2 deps, arch_check PASS, 452 tests (0 warn) |  |
| **agy** | N/A | N/A (closed-source binary) | closed-source binary |
| **Hermes** | OK | 422946 Core LOC (1885569 full), max 16782 L, 49 deps |  |
| **OpenClaw** | OK | 1388160 Core LOC (5602457 full), max 9379 L, 77 deps |  |

**Reproduce:**
```bash
python scripts/bench_4way.py --arenas 5 --model gemini-4-neon-medium --hermes-root <path/to/hermes-agent> --openclaw-root <path/to/openclaw>
```

- Core LOC counts non-empty, non-comment source lines in core runtime directories; max_file_loc counts total physical lines.

## Honest Methodology & Scope Notes

- Every number in this document is rendered deterministically from `docs/benchmarks_v1.json` with zero manual edits.
- Competitors requiring paid third-party API keys without a free/local provider are explicitly marked `N/A` rather than estimated.
- Static competitor token estimates (Hermes, OpenClaw) are computed read-only from source (`chars / 4`) and clearly labeled as static estimates.
- All subprocess probes execute inside isolated temporary `HOME`/`HERMES_HOME` directories with `PYTHONDONTWRITEBYTECODE=1` and zero mutations to competitor trees.

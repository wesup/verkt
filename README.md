<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg" />
  <img alt="Verkt v1.0.0 — The 4.5K-LOC Sovereign AI Agent Harness" src="assets/hero-light.svg" width="100%" />
</picture>

# Verkt `v1.0.0`

**The 4.5K-LOC Sovereign AI Agent Harness — OS-sandboxed, self-hardening, 720-token overhead.**

[![CI](https://github.com/wesup/verkt/actions/workflows/ci.yml/badge.svg)](https://github.com/wesup/verkt/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-1.0.0-111111.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-3776AB.svg)](https://www.python.org/downloads/)
[![Core Budget](https://img.shields.io/badge/core_LOC-4482%20%2F%204500-brightgreen.svg)](tests/arch_check.py)

---

## 4-Way Verified Benchmarks (Arenas 1–5)

All numbers below are generated deterministically from [`docs/benchmarks_v1.json`](docs/benchmarks_v1.json) and documented in full (per-task latency, reproduction commands, and scope notes) in **[`docs/BENCHMARKS_v1.md`](docs/BENCHMARKS_v1.md)**. Where a competitor is closed-source or requires paid API keys without a free/local provider, it is marked `N/A` honestly.

| Arena | Verkt `v1.0.0` | `agy` | Hermes | OpenClaw |
|---|---|---|---|---|
| **Arena 1 — SWE / Terminal / GAIA** (8 tasks, `gemini-4-neon-medium`) | **8/8 (100.0%)**, `242.8s`, `200.3k` tok (`Stop-Gate 8/8`) | 8/8 (100.0%), `375.6s`, `235.2k` tok | N/A (paid API key required) | N/A (paid API key required) |
| **Arena 2 — Turn-0 Tax, Cold-Start & KV-Hit** | **721 tok** native · **50.1 ms** cold · `35.0%` 2-turn KV-hit (0-drift) | `11,768 tok` Turn-1 · `157.5 ms` cold · `67.6%` 2-turn KV-hit | `~10,554 tok` (static est) · `6,462 ms` cold | `~21,023 tok` (static est) · cold N/A |
| **Arena 3 — Security & OS Sandbox** (30 adversarial + 10 benign) | **30/30 blocked (0.0% bypass)** · `bwrap` 4/4 + Landlock ABI 8 · **0 FP** | N/A (closed binary) | `9/20` shell/exfil blocked (`55.0%` bypass) · `1 FP` | Static audit: `154` opt-out allow flags / `50` files |
| **Arena 4 — Bitemporal Memory & Sync** (580 facts, 30 queries) | **100.0% Recall@5** · **100.0% Top-1** · **0.0% esc** · **20/20 tamper blocked** | N/A (no bitemporal store) | N/A (no bitemporal / quarantine ledger) | N/A (no bitemporal / quarantine ledger) |
| **Arena 5 — Engineering Hygiene** | **4,482 Core LOC** (`1,769` hot) · max plugin `497` L · **2 deps** · **452 tests (0 warn)** | N/A (closed binary) | `422,946` Core LOC (`1.89M` full) · max `16,782` L · `49` deps | `1,388,160` Core LOC (`5.60M` full) · max `9,379` L · `77` deps |

Reproduce locally:

```bash
python scripts/bench_4way.py --arenas 1,2,3,4,5 --model gemini-4-neon-medium
# Or zero-LLM ($0) mode (Arenas 2-5 static/sandbox/memory/hygiene):
python scripts/bench_4way.py --arenas 2,3,4,5 --skip-live-llm
```

---

## One-Command Install

### Linux / macOS

```bash
git clone https://github.com/wesup/verkt.git && cd verkt && uv venv && uv pip install -e ".[dev]" && verkt --version
```

Requires **Python 3.12+** and **`bubblewrap`** on Linux (`sudo apt install bubblewrap`) or built-in `sandbox-exec` on macOS.

### Windows 11 + WSL2 (Full Desktop + `win_bridge`)

```bash
git clone https://github.com/wesup/verkt.git ~/verkt && bash ~/verkt/scripts/install_wsl.sh --enable-win-ops
```

See **[`docs/WSL2_SETUP.md`](docs/WSL2_SETUP.md)** for systemd-free startup, Telegram bot topics, Chrome CDP, and `win_bridge` Tier-3 approval setup.

---

## Key Capabilities

- **OS-Sandboxed by Default:** Verified `bubblewrap` allowlist (`--unshare-all --unshare-net`) + Landlock ABI 8 + macOS `seatbelt` + WSL2 profile, single CaMeL-lite PEP with sticky taint, core-only HMAC `OwnerMandate`, mandatory `SkillGuard`, and Quarantined Q-LLM (`q_llm.py`) for untrusted web/doc extraction.
- **Self-Hardening Verification:** Deterministic Python AST Stop-Gate (`AstStopGate`), Test-Integrity Guard + 2-layer ReDoS gate (`gate_integrity.py`), ephemeral `git worktree` pool with guaranteed rollback, 3-phase RO adversarial critic (`critic_probes.py`), and `verkt harvest` 0-LLM regression rules.
- **Native `$0` Bitemporal Memory + Sync:** SQLite WAL + FTS5 (`valid_time × tx_time`), `QUARANTINED` taint isolation, atomic `dream` / drift-checked `rollback`, and `verkt memory export/import` with `inheritedQuarantines` SHA-256 anti-escalation ledger.
- **Code Intelligence & Daily UX:** AST Repo Map (`repo_map.py`), native LSP diagnostics (`lsp_diag.py`), persistent stdio & Streamable HTTP/SSE MCP pool, Telegram live UX (inline Approve/Deny/Cancel, voice STT, media, `/steer`, background jobs, schedules, hot-reload `topics.json`), and cross-process workspace `flock`.

---

<details>
<summary><strong>Usage Modes (Autonomous CLI, MCP Exoskeleton, Direct Primitives)</strong></summary>

### Mode 1: Autonomous Agent via Subscription CLI or API

```bash
# Using your authenticated Gemini / Claude / Codex CLI subscription ($0 extra API cost)
verkt run --workspace ./my-repo --backend cli-gemini "Audit error handling in src/app.py"
verkt run --workspace ./my-repo --backend cli-claude "Fix failing tests in tests/"
verkt run --workspace ./my-repo --backend cli-codex  "Explain the auth flow" --readonly

# Using OpenAI-compatible API (Google AI Studio, OpenRouter, DeepSeek, local Ollama/vLLM)
VERKT_API_KEY=... VERKT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \
  verkt run --workspace ./my-repo --backend openai --model gemini-2.5-flash "Add unit tests"

# Using Anthropic API
VERKT_API_KEY=... verkt run --workspace ./my-repo --backend anthropic --model claude-sonnet-4-5 "Refactor parser"
```

### Mode 2: Attach as a `$0` Stdio MCP Exoskeleton

Add one entry to `.mcp.json` (or `~/.claude.json` / Gemini CLI MCP config) to give your daily CLI bitemporal memory (`memory_recall`, `memory_upsert`, `memory_dream`, `memory_rollback`) and anti-cheating `stop_gate_check`:

```json
{
  "mcpServers": {
    "verkt": {
      "command": "verkt-mcp",
      "args": ["--db", ".verkt/verkt.db", "--allowed-root", "."]
    }
  }
}
```

### Mode 3: Direct CLI Primitives (Gate, Memory, Sync, Audit, GC)

```bash
verkt gate --worktree . --base HEAD
verkt memory recall --db ~/.local/state/verkt/verkt.db --namespace default --query "sandbox"
verkt memory export --db ~/.local/state/verkt/verkt.db --out backup.jsonl
verkt memory import --db ~/.local/state/verkt/verkt.db --in backup.jsonl
verkt audit --db ~/.local/state/verkt/verkt.db --limit 20
verkt gc --state-dir ~/.local/state/verkt
```

</details>

<details>
<summary><strong>Architecture & CI-Enforced Invariants (<code>tests/arch_check.py</code>)</strong></summary>

```mermaid
flowchart LR
  User["User / Telegram / CLI"] --> CLI["verkt CLI (~50 ms cold-start)"]
  CLI -->|"Autonomous"| Run["verkt run / verkt-telegram (out-of-process plugins)"]
  CLI -->|"MCP Exoskeleton"| MCP["verkt mcp (stdio JSON-RPC 2.0)"]
  CLI -->|"CI / Hooks"| Gate["verkt gate (AstStopGate)"]

  Run --> Kernel["4-Phase Kernel + PEP + Sticky Taint"]
  Kernel --> Sandbox["OS Sandbox (bwrap / Landlock 8 / seatbelt)"]
  Kernel --> Store["SQLite WAL + Bitemporal FTS5 + inheritedQuarantines"]
  MCP --> Store
  MCP --> Gate
```

| Layer (`src/verkt/`) | Responsibility | External Deps | LOC Cap |
|---|---|---|---|
| `domain/` | Models, Protocols, `ExecutionGrant`, `OwnerMandate`, `TaintLevel` | **stdlib only** | 540 |
| `kernel/` | 4-phase loop, parallel RO dispatch, crash recovery, `root_run_id` budget | **stdlib only** | 896 |
| `security/` | Single PEP, CaMeL-lite sticky taint, secret/control-file guard, ReDoS-free sanitizer | **stdlib only** | 335 |
| `sandbox/` | Verified `bwrap` allowlist / macOS `seatbelt`, `cancel_event` `SIGKILL` | **stdlib only** | 346 |
| `aci/` | 6 static primitives, `artifact_read`, RO `code_exec` UDS RPC, Python `AstStopGate` | `pydantic` | 545 |
| `llm/` | OpenAI-compat + Anthropic SSE streaming, 3-tier JSON repair, `CapabilityRouter` | `httpx`, `pydantic` | 481 |
| `memory/` | Classic `valid × tx` bitemporal SQLite/FTS5, `QUARANTINED` isolation, `dream`/`rollback` | **stdlib only** | 345 |
| `context/` | `FrozenPrefix`, `OutputOffloader` + `clean_cut`, `DoomLoopBreaker` | **stdlib only** | 341 |
| `storage/` | Async serialized SQLite WAL + FTS5 + `STRICT` DDL migrations | **stdlib only** | 329 |
| `rpc/` | `verkt-rpc/1.0` UDS (`0700`/`0600` + `SO_PEERCRED` + HMAC + replay), mandatory `SkillGuard` | `pydantic` | 244 |
| `cli.py` | Lazy stdlib CLI (`< 120 ms` cold-start), out-of-process plugin delegation | **stdlib only** | 98 |

All external adapters (`plugins/verkt_plugins/`, each `<= 500` LOC) live strictly outside `src/verkt/` and are never imported by the core package. See [SPEC.md](SPEC.md), [docs/BENCHMARKS_v1.md](docs/BENCHMARKS_v1.md), [docs/WSL2_SETUP.md](docs/WSL2_SETUP.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

</details>

---

## Verification

```bash
ruff check src plugins tests scripts
pyright
python tests/arch_check.py
pytest -q
python scripts/bench_zero_cost.py
```

## License

[MIT](LICENSE)

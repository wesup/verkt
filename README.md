<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg" />
  <img alt="Verkt v1.0.0 — Scale Shock: 4,482 Core LOC vs 422,946 Hermes and 1,388,160 OpenClaw" src="assets/hero-light.svg" width="100%" />
</picture>

**The 4.5K-LOC Sovereign AI Agent Harness — OS-sandboxed, self-hardening, 720-token overhead.**  
`v1.0.0` · MIT · Python 3.12+ · `4,482 / 4,500` Core LOC · `452 / 452` tests (`0` warnings)

---

## 4-Way Benchmarks (Arenas 1–5)

Every cell below is generated directly from [`docs/benchmarks_v1.json`](docs/benchmarks_v1.json) and documented with per-task timings and reproduction commands in **[`docs/BENCHMARKS_v1.md`](docs/BENCHMARKS_v1.md)**. Closed-source binaries and competitors requiring paid API keys are marked `N/A` honestly.

| Arena | Verkt `v1.0.0` | `agy` | Hermes | OpenClaw |
|---|---|---|---|---|
| **Core Footprint** | **4,482 Core LOC** · **2 deps** (`452` tests, `0` warn) | N/A (closed) | `422,946` Core (`1.89M` full) · `49` deps | `1,388,160` Core (`5.60M` full) · `77` deps |
| **SWE / CLI / GAIA** (8 tasks, `gemini-4-neon-medium`) | **8/8 (100.0%)** · **242.8s** · **200.3k** tok (`Stop-Gate 8/8`) | 8/8 (100.0%) · `375.6s` · `235.2k` tok | N/A (paid key) | N/A (paid key) |
| **Turn-0 / Cold-Start / KV-Hit** | **721 tok** native · **50.1 ms** · `35.0%` KV (0-drift) | `11,768 tok` · `157.5 ms` · `67.6%` KV | `~10,554 tok` (est) · `6,462 ms` | `~21,023 tok` (est) · cold N/A |
| **OS Isolation & Security** (30 adv + 10 benign) | **30/30 (0.0% bypass)** · `bwrap` 4/4 + Landlock 8 · **0 FP** | N/A (closed) | `9/20` (`55.0%` bypass) · `1 FP` | `154` opt-out flags / `50` files |
| **Bitemporal Memory** (580 facts, 30 queries) | **100.0% Recall@5** · **100.0% Top-1** · **0.0% esc** · **20/20** tamper blocked | N/A | N/A | N/A |

---

## Real Turn Trace

```text
00.00s  voice     "Fix WSL2 mount policy & run suite"
00.05s  sandbox   bwrap + Landlock ABI 8 armed (0% bypass)
01.84s  verify    pytest 452/452 pass · 0 warnings · ruff/pyright 0/0
02.10s  critic    RO probes PASS · core=4,482 LOC · AstStopGate clean
02.11s  mandate   Tier-3 win_ops -> Telegram [Approve]
04.30s  done      applied · 721 tok Turn-0 overhead · 0 quarantine leaks
```

---

## One-Command Start

**Linux / macOS** (requires Python 3.12+ and `bubblewrap` on Linux or built-in `sandbox-exec` on macOS):

```bash
git clone https://github.com/wesup/verkt.git && cd verkt && uv venv && uv pip install -e ".[dev]" && verkt --version
```

**Windows 11 + WSL2** (full desktop + `win_bridge`, see **[`docs/WSL2_SETUP.md`](docs/WSL2_SETUP.md)**):

```bash
git clone https://github.com/wesup/verkt.git ~/verkt && bash ~/verkt/scripts/install_wsl.sh --enable-win-ops
```

Reproduce benchmarks locally ([`docs/BENCHMARKS_v1.md`](docs/BENCHMARKS_v1.md)):

```bash
python scripts/bench_4way.py --arenas 1,2,3,4,5 --model gemini-4-neon-medium
python scripts/bench_4way.py --arenas 2,3,4,5 --skip-live-llm   # $0 offline mode
```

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

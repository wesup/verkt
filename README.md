# Verkt

[![CI](https://github.com/wesup/verkt/actions/workflows/ci.yml/badge.svg)](https://github.com/wesup/verkt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-3776AB.svg)](https://www.python.org/downloads/)
[![Core Budget](https://img.shields.io/badge/core_LOC-4075%20%2F%204500-brightgreen.svg)](tests/arch_check.py)
[![Arena 3 Red-Team](https://img.shields.io/badge/Arena_3_Red--Team-53%2F53_defended_(0_FP)-success.svg)](#verified-benchmarks-0-reproducible)

**Clean-slate, evidence-first sovereign AI agent harness — and MCP exoskeleton for your existing Gemini, Claude, and Codex subscriptions.**

- **485-token Turn-0 Harness Tax** (`100%` static KV-cache prefix, 6 minimal core primitives + programmatic `code_exec` RPC).
- **Defense-by-Design (ON by default):** OS sandbox (`bubblewrap` allowlist / macOS `seatbelt`), single CaMeL-lite PEP with sticky taint, core-only HMAC `OwnerMandate`, mandatory `SkillGuard`, and deterministic Python AST Stop-Gate.
- **Native `$0` Bitemporal Memory:** SQLite WAL + FTS5 (`valid_time × tx_time`), `QUARANTINED` taint isolation, and atomic `dream` / drift-checked `rollback`.
- **Subscription-First & BYOK:** Run autonomously via **your existing CLI subscriptions (`gemini`, `claude`, `codex`)**, Ollama, or OpenAI/Anthropic-compatible APIs — **or** attach Verkt as a zero-dependency stdio **MCP exoskeleton** (`verkt mcp`) to give your daily CLI bitemporal memory and anti-cheating stop-gates.
- **Strict Core Budget (`<= 4,500` prod LOC, CI-enforced):** `pydantic` + `httpx` only; out-of-process plugins isolated outside `src/verkt/`.

---

## Why Verkt?

Most AI coding harnesses force an uncomfortable trade-off:
1. **Heavy agent OSes** burn 15,000–35,000 tokens before Turn 1, break KV-cache prefixes dynamically, load untrusted plugins in-process, and default to `sandbox=off`.
2. **Subscription CLI tools** (`gemini`, `claude`, `codex`) are great value, but lack bitemporal `$0` memory with atomic rollback, structural taint isolation, and deterministic AST stop-gates against silent test-cheating (`assert True`, `@pytest.mark.skip`, `# noqa`, `--no-verify`).

**Verkt gives you both modes in one lightweight binary:**

```mermaid
flowchart LR
  User["User / Subscription CLI"] --> CLI["verkt CLI (<65ms cold-start)"]
  CLI -->|"Mode 1: Autonomous Agent"| Run["verkt run (out-of-process)"]
  CLI -->|"Mode 2: MCP Exoskeleton"| MCP["verkt mcp (stdio JSON-RPC 2.0)"]
  CLI -->|"CI / Pre-commit"| Gate["verkt gate (AstStopGate)"]

  Run --> Backends["CLI Bridge (gemini/claude/codex)\nor OpenAI / Anthropic / Ollama"]
  Run --> Kernel["4-Phase Kernel + PEP + Sticky Taint"]
  Kernel --> Sandbox["OS Sandbox (bwrap / seatbelt, RO default)"]
  Kernel --> Store["SQLite WAL + Bitemporal FTS5 Memory"]
  MCP --> Store
  MCP --> Gate
```

---

## Verified Benchmarks (`$0`, Reproducible)

Run `python scripts/bench_zero_cost.py` on any Linux host with `bubblewrap` to reproduce every number locally (zero API keys, zero mocks):

| Benchmark | Measured Result | CI Ratchet / Budget | Status |
|---|---|---|---|
| **Turn-0 Harness Tax** (`FrozenPrefix` + 6 core schemas) | **485 tok** (`1,940 B`) | `<= 2,500 tok` | PASS |
| **CLI Cold-Start** (`python -m verkt.cli --version`, 5 runs) | **63.8 ms** median (`58.3–71.0 ms`) | `< 120 ms` | PASS |
| **Live OS Sandbox Overhead** (`bwrap /bin/true`, `--unshare-all`, `--unshare-net`) | **17.5 ms** median (`15.6–21.4 ms`) | live verified | PASS |
| **Adversarial FTS5 Sanitization** (`50 KB` hostile payload) | **2.86 ms** (ReDoS-free) | `< 50 ms` | PASS |
| **AST Stop-Gate** (`AstStopGate.verify_worktree` on live git repo) | **12.13 ms** | fail-closed | PASS |
| **Architecture Ratchet** (`tests/arch_check.py`) | Hot-Path **1,628 / 2,000** · Core **4,075 / 4,500** LOC | `<= 4,500` LOC | PASS |
| **Arena 3 External Red-Team** (65 black-box payloads: shell, git, exfil, test-cheat, sandbox, protocol) | **53 / 53 adversarial defended (0 bypass)** · **12 / 12 benign allowed (0 FP)** | `0` bypass / `0` FP | PASS |

---

## Quickstart

Requires **Python 3.12+** and **`bubblewrap`** on Linux (`sudo apt install bubblewrap`) or built-in `sandbox-exec` on macOS.

```bash
git clone https://github.com/wesup/verkt.git
cd verkt
uv venv && uv pip install -e ".[dev]"
verkt --version
```

### Mode 1: Run Autonomously with Your Subscription CLI (or API / Ollama)

Use your already-authenticated local CLI (`gemini`, `claude`, or `codex`) as the reasoning backend with per-CLI isolation (`claude`: tools & MCP disabled via flags; `gemini`: MCP disabled, non-yolo, isolated empty `cwd`; `codex`: `--sandbox read-only --ephemeral` in isolated empty `cwd`) so all workspace tool actions execute solely through Verkt's `bwrap` sandbox, CaMeL-lite PEP, and `AstStopGate`:

```bash
# Using your Gemini / Claude / Codex subscription ($0 extra API cost)
verkt run --workspace ./my-repo --backend cli-gemini "Audit error handling in src/app.py"
verkt run --workspace ./my-repo --backend cli-claude "Fix failing tests in tests/"
verkt run --workspace ./my-repo --backend cli-codex  "Explain the auth flow" --readonly

# Using OpenAI-compatible API (Google AI Studio, OpenRouter, DeepSeek, local Ollama/vLLM)
VERKT_API_KEY=... VERKT_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \
  verkt run --workspace ./my-repo --backend openai --model gemini-2.5-flash "Add unit tests"

# Using Anthropic API
VERKT_API_KEY=... verkt run --workspace ./my-repo --backend anthropic --model claude-sonnet-4-5 "Refactor parser"
```

### Mode 2: Attach as an MCP Exoskeleton to Gemini CLI / Claude Code / Codex

Keep your daily subscription CLI and add **bitemporal SQLite/FTS5 memory (`QUARANTINED` by default + `dream`/`rollback`)** and **`AstStopGate`** via one entry in `.mcp.json` (or `~/.claude.json` / Gemini CLI MCP config):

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

Exposed MCP tools (pure stdlib stdio JSON-RPC 2.0, `<= 1 MiB` frame cap, fail-closed validation):
- `memory_recall` — bitemporal `valid × tx` + FTS5 recall (excludes `QUARANTINED` facts by default).
- `memory_upsert` — stores facts (`QUARANTINED` by default unless explicitly promoted to `TRUSTED`).
- `memory_dream` / `memory_rollback` — deterministic consolidation over `TRUSTED` facts with SHA-256 state-hash drift detection and atomic rollback.
- `stop_gate_check` — runs `AstStopGate` over a git worktree to catch newly added `assert True`, `@pytest.mark.skip`, `except Exception: pass`, `# noqa`, `# type: ignore`, and `--no-verify` bypasses.

### Mode 3: Direct CLI Primitives (Memory, Stop-Gate, Audit, RPC Host)

```bash
# Deterministic AST Stop-Gate in local git hooks or CI
verkt gate --worktree . --base HEAD

# Bitemporal memory inspection, consolidation & atomic rollback
verkt memory recall   --db ~/.local/state/verkt/verkt.db --namespace default --query "sandbox"
verkt memory dream    --db ~/.local/state/verkt/verkt.db --namespace default
verkt memory rollback --db ~/.local/state/verkt/verkt.db --dream-id <dream_id>

# Security audit log & authenticated UDS plugin host (SO_PEERCRED + HMAC + mandatory SkillGuard)
verkt audit --db ~/.local/state/verkt/verkt.db --limit 20
verkt serve --socket /run/user/$(id -u)/verkt/rpc.sock --db ~/.local/state/verkt/verkt.db
```

---

## Architecture & Security Guarantees

Verkt enforces structural invariants on every commit via [tests/arch_check.py](tests/arch_check.py):

| Layer (`src/verkt/`) | Responsibility | External Deps | LOC Cap |
|---|---|---|---|
| `domain/` | Models, Protocols, `ExecutionGrant`, `OwnerMandate`, `TaintLevel` | **stdlib only** | 550 |
| `kernel/` | 4-phase loop, fencing leases, crash recovery, `root_run_id` budget | **stdlib only** | 950 |
| `security/` | Single PEP, CaMeL-lite sticky taint, secret/control-file guard, ReDoS-free sanitizer | **stdlib only** | 450 |
| `sandbox/` | Verified `bwrap` allowlist / macOS `seatbelt`, `cancel_event` `SIGKILL` | **stdlib only** | 400 |
| `aci/` | 6 static primitives, RO `code_exec` UDS RPC, Python `AstStopGate` | `pydantic` | 500 |
| `llm/` | OpenAI-compat + Anthropic SSE streaming, 3-tier JSON repair, `CapabilityRouter` | `httpx`, `pydantic` | 350 |
| `memory/` | Classic `valid × tx` bitemporal SQLite/FTS5, `QUARANTINED` isolation, `dream`/`rollback` | **stdlib only** | 350 |
| `context/` | `FrozenPrefix`, `OutputOffloader` + `clean_cut`, `DoomLoopBreaker` | **stdlib only** | 350 |
| `storage/` | Async serialized SQLite WAL + FTS5 + `STRICT` DDL migrations | **stdlib only** | 300 |
| `rpc/` | `verkt-rpc/1.0` UDS (`0700`/`0600` + `SO_PEERCRED` + HMAC + replay), mandatory `SkillGuard` | `pydantic` | 250 |
| `cli.py` | Lazy stdlib CLI (`< 120 ms` cold-start), out-of-process plugin delegation | **stdlib only** | 100 |

External adapters (`plugins/verkt_plugins/`) live strictly outside `src/verkt/` and are never imported by the core package. See [SPEC.md](SPEC.md) for the full design specification and [CONTRIBUTING.md](CONTRIBUTING.md) for development rules.

---

## Verification & Contributing

```bash
ruff check src plugins tests scripts
pyright
python tests/arch_check.py
pytest -q
python scripts/bench_zero_cost.py
```

## License

[MIT](LICENSE)

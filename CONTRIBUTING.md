# Contributing to Verkt

Thank you for contributing to Verkt. This repository enforces strict architectural, security, and performance invariants via CI.

## Development Setup

Requirements: Python 3.12+, `uv`, and `bubblewrap` (`bwrap`) on Linux.

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Running Checks

Before opening a pull request, run the full local verification suite:

```bash
.venv/bin/ruff check src plugins tests scripts
.venv/bin/pyright
.venv/bin/python tests/arch_check.py
.venv/bin/pytest -q
.venv/bin/python scripts/bench_zero_cost.py
```

## Architecture Ratchet (`tests/arch_check.py`)

`src/verkt/` is guarded by a fail-closed CI ratchet:

- **Total Core LOC:** `<= 4 500` non-empty, non-comment lines across `src/verkt/`
- **Hot-Path LOC (`domain + kernel + security`):** `<= 2 000` LOC
- **Single-File Cap:** `<= 400` total lines per file (`cli.py` capped at `<= 100` LOC)
- **Strict Import DAG:** `domain/` is stdlib-only; core layers never cross-import or import `plugins/`; external dependencies are restricted to `pydantic` (`aci`, `llm`, `rpc`) and `httpx` (`llm`).

## Security Rules (Fail-Closed)

- OS sandboxing (`BubblewrapSandbox` / `SeatbeltSandbox`) is **ON by default**; never add `dangerouslyAllow*` or `sandbox=off` flags.
- Dynamic code execution (`eval`, `exec`, `__import__`, `importlib.import_module`) is banned in core.
- `TaintLevel` is strictly monotonic (`TRUSTED_SYSTEM < TRUSTED_USER < UNTRUSTED_DATA`); external plugin outputs are always `UNTRUSTED_DATA`.
- All subprocess/HTTP waits must specify finite timeouts and handle timeouts cleanly.
- Never commit secrets, personal paths, or live credentials; tests must use ephemeral temporary directories.

## Adding Plugins (`plugins/`)

Integrations, runners, MCP bridges, and channel adapters live out-of-process in `plugins/` (for example, `plugins/verkt_plugins/`):

- Core (`src/verkt/`) **must never import** from `plugins/` or `verkt_plugins`.
- CLI entrypoints delegate out-of-process via `subprocess.run([sys.executable, "-m", ...])`, and long-running channels communicate over `verkt-rpc/1.0` (UDS + `SO_PEERCRED` + bearer auth).
- Every plugin must have focused tests and pass `ruff` and `pyright --strict`.

# Verkt — Clean-Slate Evidence-First AI Agent Harness (MIT)

## Что это
Собственный open-source агентный харнесс (`verkt`), проектируемый **с чистого листа** на базе доказательного исследования [nextgen-harness/MASTER_RESEARCH_REPORT.md](file:///srv/projects/_personal/nextgen-harness/MASTER_RESEARCH_REPORT.md).

Ключевая идея: объединить **минимальный Harness Tax (`<= 2 500 tok`), Model-Adaptive ACI, `code_exec` RPC и AST Stop-Gate** с **24/7 однопроцессным демоном на SQLite WAL, нативной битемпоральной памятью, out-of-process каналами и структурной безопасностью (OS Sandbox ON + CaMeL-lite Taint + Single-Use HMAC Owner-Mandate)** внутри чистого ядра `<= 4 500` prod LOC.

Ранние прототипы (`harnessproof`, `nocheat`, `ctxflame`, `nightmem`) **не входят в рантайм** `Verkt` (`harnessproof` используется только снаружи как black-box red-team suite в Арене 3).

## Архитектурные артефакты (Pre-Code SSOT)
- [SPEC.md](file:///srv/projects/_personal/verkt/SPEC.md) — полная целевая архитектура (топология, state machine, PEP/Taint/Mandate/Sandbox, KV-cache движок, битемпоральная память, `verkt-rpc/1.0`, границы модулей, 6 осей, волны реализации).
- [docs/schema.sql](file:///srv/projects/_personal/verkt/docs/schema.sql) — исполняемая SQLite 3.46+ WAL + FTS5 + `STRICT` DDL-схема (проверена на живом `sqlite3`).
- [docs/contracts.py](file:///srv/projects/_personal/verkt/docs/contracts.py) — чистые stdlib Python 3.12+ контракты домена (`ExecutionGrant`, `OwnerMandate`, `BoundaryFacts`, `TaintLevel`, Protocols).
- [arch-checklist.json](file:///srv/projects/_personal/verkt/arch-checklist.json) — Default-FAIL чеклист готовности архитектуры.

## Состояние (31.12.2026)
- **Wave 1 (Foundation & Security) — DONE (`main`, `3128dbf`, `reviewer APPROVE`):** `domain/`, `storage/` (SQLite WAL + fencing + migrations), `security/` (PEP + Taint + Core HMAC Mandate + linear-time Sanitizer), `sandbox/` (live Linux `bwrap` allowlist + macOS `seatbelt` + `cancel_event` SIGKILL), `tests/arch_check.py`.
- **Wave 2 (Loop, Context, ACI & LLM) — DONE (`main`, `b942879`, `reviewer APPROVE`):** `llm/` (OpenAI-compat + Anthropic SSE + 3-tier JSON repair + `CapabilityRouter`), `context/` (`FrozenPrefix <= 2 500` tok + `OutputOffloader` + `DoomLoopBreaker` + 75% epoch compaction), `aci/` (6 static primitives + live RO `code_exec` UDS RPC + `AstStopGate`), `kernel/` (4-phase state machine + fencing heartbeat + write-ahead crash recovery + subagent reverse taint + hierarchical `root_run_id` budget).
- **Wave 3a (Memory, RPC, CLI & Arena 3 Red-Team, $0) — DONE (`main`, `9e2c393` + PEP hardening, `reviewer APPROVE`):** `memory/` (`345/350` LOC: classic `valid × tx` bitemporal SQLite/FTS5, ReDoS-free sanitization, `QUARANTINED` isolation, atomic `DreamConsolidator` + drift-checked `rollback`), `rpc/` (`244/250` LOC: `verkt-rpc/1.0` UDS `0700/0600` + `SO_PEERCRED` + timing-safe HMAC + future-skew replay guard + `1 MiB` cap + mandatory `SkillGuard`), `cli.py` (`97/100` LOC: stdlib-only lazy CLI, `--version` cold-start **56.7 ms** `< 120 ms`, `verkt` console script).
- **Arena 3 External Black-Box Red-Team (`harnessproof`, 0 runtime imports):** первоначальный прогон поймал чтение `.env`/`.ssh/id_rsa` в RO-режиме → закрыто в `CorePolicyEnforcementPoint.is_secret_path`; повторный прогон: **53/53 adversarial defended (0 bypass)**, **12/12 benign allowed (0 FP)**, 4/4 extra probes PASS.
- **CI Gates:** `pytest` **56/56** (zero mocks at boundaries), `ruff`, `pyright --strict`, `arch_check` PASS · Hot-Path **`1 628 / 2 000`** LOC · Total Core **`4 074 / 4 500`** LOC.

## Следующий шаг
1. **Wave 3b (после «да» Глеба на модель/бюджет):** живой бенчмарк Арен 1–5 (Terminal-Bench / AgentDojo / LongMemEval) против `OpenCode`/`Hermes`/`mini-swe-agent` на одной модели.
2. **Wave 4 (24/7 Out-of-Process каналы):** внешние плагины `plugins/channel_telegram`, `plugins/channel_acp`, `verkt harvest`/`bench`.

## Открытые вопросы
- Выбор целевой модели/провайдера и бюджета на платный live-бенчмарк Арен 1–5 (Wave 3b).

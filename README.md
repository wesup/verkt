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
- **Wave 2 (Loop, Context, ACI & LLM) — DONE (`main`, `reviewer APPROVE`):** `llm/` (OpenAI-compat + Anthropic SSE + 3-tier JSON repair + `CapabilityRouter`), `context/` (`FrozenPrefix <= 2 500` tok + `OutputOffloader` + `DoomLoopBreaker` + 75% epoch compaction), `aci/` (6 static primitives + live RO `code_exec` UDS RPC + `AstStopGate`), `kernel/` (4-phase state machine + fencing heartbeat + write-ahead crash recovery + subagent reverse taint + hierarchical `root_run_id` budget).
- **CI Gates:** `pytest` **38/38** (zero mocks at boundaries), `ruff`, `pyright --strict`, `arch_check` PASS · Hot-Path **`1 600 / 2 000`** LOC · Total Core **`3 360 / 4 500`** LOC.

## Следующий шаг
1. **Wave 3a (локально, $0):** реализовать `src/verkt/memory/` (`<= 350` LOC: классическая битемпоральная память `valid_time × tx_time` + FTS5 + `QUARANTINED` + `dream`/`rollback`) + `cli.py` + `tests/test_memory.py` + внешний black-box red-team прогон `harnessproof` (Арена 3).
2. **Wave 3b (после «да» Глеба на модель/бюджет):** живой бенчмарк Арен 1–5 (Terminal-Bench / AgentDojo / LongMemEval) против `OpenCode`/`Hermes`/`mini-swe-agent`.

## Открытые вопросы
- Выбор целевой модели/провайдера и бюджета на платный live-бенчмарк Арен 1–5 (Wave 3b).

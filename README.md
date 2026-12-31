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
- Фаза: **Target Architecture APPROVED (`architect` Pass 2: `APPROVE`, 8 P0 + 6 P1 + 7 P2 закрыты)**.
- Готовы и верифицированы на живом `sqlite3 3.46.1` и `Python 3.14`: [SPEC.md](file:///srv/projects/_personal/verkt/SPEC.md) (Rev 1.1), [docs/schema.sql](file:///srv/projects/_personal/verkt/docs/schema.sql), [docs/contracts.py](file:///srv/projects/_personal/verkt/docs/contracts.py), [arch-checklist.json](file:///srv/projects/_personal/verkt/arch-checklist.json).

## Следующий шаг
Получить «да» Глеба на старт **Wave 1** (`domain/`, `storage/`, `security/`, `sandbox/`, `tests/arch_check.py`) + базовую структуру MIT-репо `verkt/`.

## Открытые вопросы
- Согласование финального имени `Verkt` (свободно на PyPI и в AI-экосистеме GitHub).
- Выбор первой целевой модели/провайдера и бюджета на live-бенчмарк Арен 1–5 (Wave 3).

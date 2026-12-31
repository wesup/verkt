# Verkt — Target Architecture Specification (Clean-Slate v1.1)

> **Статус:** Architecture RFC / Pre-Code SSOT (Класс L, First-Principles, Rev 1.1 после Pre-Code Architect Review)
> **Лицензия:** MIT · **Стек:** Python 3.12+ (`asyncio`, `sqlite3` WAL/FTS5, `pydantic v2` на wire-границах, `httpx` SSE)
> **Доказательная база:** [MASTER_RESEARCH_REPORT.md](file:///srv/projects/_personal/nextgen-harness/MASTER_RESEARCH_REPORT.md) (`E1-sys/sim/prop`, `E2`, `E3`)
> **Исполняемые артефакты спецификации:** [docs/schema.sql](file:///srv/projects/_personal/verkt/docs/schema.sql) · [docs/contracts.py](file:///srv/projects/_personal/verkt/docs/contracts.py) · [arch-checklist.json](file:///srv/projects/_personal/verkt/arch-checklist.json)

---

## 1. Философия и решение «Чистого листа»

**Цель Verkt:** открытый суверенный агентный харнесс, объединяющий:
- **Лигу B (Coding/CLI лидеры):** Turn-0 Harness Tax `<= 2 500` токенов, Model-Adaptive Minimal ACI (статические примитивы без мутации KV-префикса), Programmatic `code_exec` RPC, детерминированный AST Stop-Gate (+ optional extras Repo Map / LSP).
- **Лигу A (24/7 Sovereign Agent OS):** один легковесный демон на SQLite WAL, нативная битемпоральная память за `$0`, crash-recovery, out-of-process каналы (CLI/TUI, Telegram, Slack, ACP).
- **Структурную безопасность (Defense-by-Design):** OS Sandbox ON по умолчанию (`+7.5 мс`), единый PEP, CaMeL-lite Sticky Taint + Quarantined Q-LLM, single-use nonce `HMAC Owner-Mandate` (ключ строго внутри ядра), out-of-process плагины (0 in-process RCE).

### Жёсткое решение по ранним прототипам (`harnessproof`, `nocheat`, `ctxflame`, `nightmem`)
**Ни один из 4 ранних CLI-прототипов НЕ импортируется в рантайм `Verkt`.**
Причины (`[E3]` аудит):
1. Несовместимые модели данных и границы ошибок (нет единого `ExecutionGrant`, `TurnTaint`, `TurnBudget` и SQLite WAL).
2. В `harnessproof v0.1` (6.5k LOC) есть дыры (`seatbelt` читает `~/.ssh`/`~/.aws`, нет `RLIMIT_AS`); `nightmem` не имеет битемпоральности; `ctxflame` — оффлайн-парсер логов; `nocheat` использует regex для JS/TS.
3. **Единственная роль `harnessproof`** — внешний black-box adversarial suite (Арена 3: бьём его 65+ атаками по `Verkt` снаружи, точно так же как `AgentDojo` и `Terminal-Bench`).

### Hard Invariants (закрепляются в CI `tests/arch_check.py`)
| Инвариант | Порог / Правило |
|---|---|
| Hot-path Kernel (`domain/ + kernel/ + security/`) | **`<= 2 000` prod LOC** (сумма лимитов `550 + 950 + 450 = 1 950`) |
| Полное ядро (`src/verkt/` core package) | **`<= 4 500` prod LOC** (сумма лимитов всех модулей ровно `4 500`) |
| Максимальный размер одного файла | **`<= 400` LOC** |
| Зависимости `domain/` | **0 внешних библиотек**, 0 импортов из `storage/llm/sandbox/rpc` |
| Запрещённые паттерны | `dangerouslyAllow*`, `sandbox=off` по умолчанию, `in-process` загрузка сторонних плагинов, `OFFSET` > 1000, скрытые LLM-вызовы вне `llm_calls` |
| Cold-start CLI (`verkt --version` / старт run) | **`< 500 мс`** (целевой `< 120 мс`) |

---

## 2. Топология системы и границы доверия

```mermaid
flowchart TB
    subgraph External["Untrusted / External Processes (JSON-RPC 2.0 over stdio / 0700-dir UDS + SO_PEERCRED + Bearer)"]
        CH["Channels: CLI/TUI, Telegram, Slack, ACP"]
        PL["Tool Plugins & MCP Bridges (Out-of-Process, Output ALWAYS UNTRUSTED_DATA)"]
    end

    subgraph Core["Verkt Single-Process Core (<= 4 500 LOC, Python 3.12+)"]
        RPC["rpc/: Authenticated JSON-RPC Host + Mandatory Skill/Plugin Scanner"]
        KRN["kernel/: 4-Phase State Machine + Fencing Lane Lease + Crash Recovery + Budget Ledger"]
        PEP["security/: Single PEP + ExecutionGrant + Sticky Taint + Core-Only HMAC Mandate + Sanitizer"]
        CTX["context/: FrozenPrefix + AppendOnly Timeline + Offload/clean_cut + Doom-Loop"]
        MEM["memory/: Bitemporal SQLite FTS5 + Quarantine + Dream/Rollback"]
        ACI["aci/: Core Primitives + RO code_exec UDS RPC + Python AST Stop-Gate"]
        LLM["llm/: ModelBackend + SSE Accumulator + 3-Tier JSON Repair + CapabilityMatrix"]
        DB[("storage/: Single SQLite 3 WAL (verkt.db, Single Serialized Async Writer)")]
    end

    subgraph Isolated["OS-Isolated Execution Plane"]
        SBX["sandbox/: Linux bwrap (allowlist RO binds + --proc/--dev/--tmpfs/--unshare-all) / macOS Seatbelt (deny ~/.ssh,~/.aws)"]
        WT["Ephemeral git worktree (RW) or RO Workspace"]
        QLLM["Quarantined Q-LLM (Tool-less typed extraction)"]
    end

    CH <-->|"verkt-rpc/1.0"| RPC
    RPC --> KRN
    KRN <--> DB
    KRN <--> CTX
    KRN <--> MEM
    MEM <--> DB
    KRN --> LLM
    KRN -->|"Every tool call"| PEP
    PEP -->|"DENY / APPROVAL_CHALLENGE"| KRN
    PEP -->|"ALLOW + BoundaryFacts req"| ACI
    ACI --> SBX
    SBX --> WT
    ACI <-->|"code_exec RO UDS RPC -> PEP"| PEP
    ACI <-->|"Out-of-process RPC"| PL
    PEP -->|"Untrusted blob parse"| QLLM
    QLLM -->|"Billed to llm_calls & root_run_id"| DB
```

---

## 3. Ядро: 4-фазный Kernel, Fencing Lease, SQLite Async и Crash Recovery

### 3.1. State Machine запуска (`runs.phase`)
```mermaid
stateDiagram-v2
    [*] --> INGRESS
    INGRESS --> ADMIT: Schema + Sanitizer OK
    INGRESS --> FAILED: Malformed / Rejected
    ADMIT --> STEP_LOOP: Fencing Lane Lease + ExecutionGrant + Sandbox Probe VERIFIED
    ADMIT --> FAILED: Sandbox unavailable / Lease denied / Budget=0
    STEP_LOOP --> STEP_LOOP: LLM -> PEP -> Tool -> Receipt (within root+run budget & no doom-loop)
    STEP_LOOP --> SETTLE: Final response / Stop-Gate pass / Budget exhausted
    STEP_LOOP --> CANCELLED: Owner cancel / SIGTERM
    STEP_LOOP --> FAILED: Fatal provider / invariant violation
    SETTLE --> COMPLETED: Evidence Bundle + Worktree verify + Lease release
    SETTLE --> FAILED: Stop-Gate rejected after max retries
```

### 3.2. SQLite WAL под `asyncio` и Deadlock-Free Fencing Lane Lease
- **Serialized Async Writer (`storage/engine.py`):**
  - Все соединения открываются с `isolation_level=None` (исключает `BEGIN DEFERRED` → `SQLITE_BUSY` deadlock в обход `busy_timeout`!).
  - `on_connect` на КАЖДОМ соединении выполняет: `PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000; PRAGMA synchronous = FULL; PRAGMA temp_store = MEMORY;`.
  - Записи идут через единую асинхронную очередь в выделенный поток (`asyncio.to_thread`), явно оборачиваясь в `BEGIN IMMEDIATE ... COMMIT` — event loop никогда не блокируется.
  - Все временные метки и TTL в БД хранятся как `INTEGER` UTC epoch milliseconds (`*_ms`) — исключает ошибки лексикографического сравнения ISO-строк.
- **Fencing Token (`lane_leases`):**
  - `lane_leases.owner_run_id` имеет FK на `runs(run_id)`.
  - Захват/продление lease (`TTL = 30 000 ms`, heartbeat каждые `10 000 ms`) атомарны внутри `BEGIN IMMEDIATE`.
  - **Fencing check:** каждая запись в `turns` и `tool_intents` в той же транзакции проверяет `EXISTS (SELECT 1 FROM lane_leases WHERE lane_key=? AND owner_run_id=? AND lease_token=? AND expires_at_ms > now_ms)`. Зависший и проснувшийся ран с истёкшим lease получает `FENCING_LEASE_REJECTED` и не может повредить перехваченную сессию!
  - **RO-субагенты** работают в собственном изолированном `session_id` с выделенным `lane_key = subagent_ro:<run_id>` (на неизменяемом `bwrap RO`), **write-субагенты** получают отдельный `lane_key = worktree:<branch>`, собственный `session_id` и эфемерный `git worktree` в `$XDG_STATE_HOME/verkt/worktrees/<run_id>` (строго вне `.verkt/**`).

### 3.3. Write-Ahead Intent-First Crash Recovery (5 Production Failure Modes)
1. **Обрыв SSE-стрима посреди tool-call JSON:** `llm/sse.py` реализует строгий chunk-accumulator state machine; инструмент никогда не вызывается до закрытия `tool_call_complete`.
2. **Битый JSON аргументов от LLM:** 3-ступенчатый детерминированный repair (`json.loads` → strip markdown fences/trailing commas → structural bracket closure) + валидация Pydantic v2. При ошибке инструмент НЕ вызывается — компактная ошибка возвращается модели как `tool` message.
3. **Crash mid-execution & Duplicate Side-Effects:**
   - `idempotency_key = sha256(canonical_json(["verkt-intent-v1", run_id, step_idx, tool_call_id, tool_name, args_canonical_json]))`. Для вызовов из `code_exec` поле `tool_call_id` уникально: `<parent_tool_call_id>:<rpc_seq>` (исключает коллизии в циклах и при дублях!).
   - До запуска инструмента пишется `tool_intents(status='DISPATCHED', attempt=1)`; после завершения — `tool_receipts` и `status='COMPLETED'` в одной транзакции.
   - **При рестарте демона** сканируются `tool_intents WHERE status = 'DISPATCHED'` без receipt:
     - `risk_tier == 'RO'` → существующий `intent_id` обновляется (`attempt = attempt + 1`, без повторного `INSERT`) и идемпотентно повторяется.
     - `risk_tier IN ('RW_WORKTREE', 'TIER3_EXTERNAL')` → перевод в `ORPHAN_REPAIRED` + запись синтетического `turns(role='tool', tool_call_id=...)` с пометкой `crash_interrupted_unknown_side_effect` (исключает `HTTP 400` и повторный внешний side-effect).
4. **Silent Capability Drop при failover провайдера:** `CapabilityMatrix` проверяется до каждого переключения; при потере `supports_tools` или `max_context_tokens` ядро адаптируется явно или отказывает fail-closed.
5. **Runaway Doom-Loop Breaker:** скользящее окно `(tool_name, sha256(args_canonical), workspace_state_hash)` — при `>= 3` повторах без дельты состояния или `>= 4` повторных чтениях неизменённого файла → `DOOM_LOOP_TRIPPED` + принудительная смена стратегии.

### 3.4. Единый `TurnBudget` Ledger с иерархическим списанием (`root_run_id`)
- Каждый LLM-вызов (`main_loop`, `q_llm`, `memory_extract`, `subagent_ro`, `subagent_worktree`, `compaction`) через `CostLedger.record_call()` в одной SQLite-транзакции:
  1. Вставляет строку в `llm_calls(run_id, root_run_id, ...)`.
  2. Инкрементирует `budget_usd_spent` и `budget_tokens_spent` у `runs[run_id]` **И** (если `run_id != root_run_id`) у `runs[root_run_id]`!
- Таким образом N субагентов никогда не пробьют бюджет корневого рана (каждый субагент дополнительно ограничен attenuated `ExecutionGrant.budget_* <= parent`). Все числовые поля валидируются на `math.isfinite()` и `not isinstance(x, bool)`.

---

## 4. Структурная безопасность (PEP, Taint, Mandate, Sandbox)

### 4.1. Матрица решений `PolicyEnforcementPoint.authorize()`
| Условие | `RO` (`file.read`, `search`, RO `shell`) | `RW_WORKTREE` (`file.edit/write` обычного кода) | `RW_WORKTREE` (control-файлы, case-insensitive denylist*) | `RW_WORKTREE` (`shell` с записью) | `TIER3_EXTERNAL` (`git push`, сеть, сообщения, деплой, деньги) |
|---|---|---|---|---|---|
| Инструмент не в `grant.allowed_tools` или путь вне `realpath`-границ `grant` | **DENY** | **DENY** | **DENY** | **DENY** | **DENY** |
| `taint == TRUSTED_*` | ALLOW | ALLOW | ALLOW | ALLOW *(в worktree)* | **REQUIRE `OwnerMandate`** |
| `taint == UNTRUSTED_DATA` | ALLOW *(результат tainted)* | ALLOW *(в worktree + AST Stop-Gate)* | **DENY** *(Second-Order RCE; только с `OwnerMandate`)* | **DENY** *(RW-shell запрещён при taint без `OwnerMandate`; разрешён только RO `shell` + правки через `file` под PEP!)* | **DENY** *(только с `OwnerMandate` по точному `action_hash`)* |

*\*Case-insensitive denylist control-файлов (матчится по `.lower()` от нормализованного относительного пути):*
`conftest.py`, `sitecustomize.py`, `usercustomize.py`, `*.pth`, `makefile`, `pyproject.toml`, `setup.py`, `setup.cfg`, `package.json`, `tox.ini`, `noxfile.py`, `pytest.ini`, `cargo.toml`, `build.rs`, `dockerfile*`, `.pre-commit-config.yaml`, `.github/**`, `.git/**`, `.verkt/**`, `*.sh`, `*.bash`, `*.zsh`, `*.env*`.

### 4.2. Sticky Taint и запрет отмывания через субагентов
- `TaintLevel.escalate()` строго монотонен: `TRUSTED_SYSTEM < TRUSTED_USER < UNTRUSTED_DATA`.
- **Обратная эскалация субагентов:** при возврате результата любого `subagent_ro` или `subagent_worktree` ядро ОБЯЗАНО выполнить `parent.taint = parent.taint.escalate(child.taint)` (исключает отмывание taint через RO-разведчика!).
- Любой ответ внешнего out-of-process плагина (`tool.invoke`) **безусловно** маркируется `UNTRUSTED_DATA` (плагин не может понизить taint).

### 4.3. Core-Only `OwnerMandate` (HMAC-SHA256, Delimiter-Safe, Single-Use Nonce)
- `owner.key` хранится строго в `~/.config/verkt/owner.key` (`0600`) и **НИКОГДА не покидает процесс ядра `Verkt`** (не передаётся ни в песочницу, ни в каналы/плагины).
- Подпись строится над каноническим JSON-массивом (исключает delimiter injection `|` replay):
  `json.dumps(["verkt-mandate-v1", run_id, action_hash, nonce, issued_by, expires_at_ms], separators=(",", ":"))`.
- Жёсткие проверки: `not isinstance(expires_at_ms, bool)`, `0 <= expires_at_ms - now_ms <= 300_000` (TTL `<= 300s`), непустые `nonce`/`issued_by`, constant-time HMAC. Чтобы исключить TOCTOU между синхронным `PEP.authorize()` и асинхронным БД-писателем, `kernel/` вызывает `await MandateNonceStore.consume_once()` атомарно в одной `BEGIN IMMEDIATE` транзакции с записью `tool_intents(status='DISPATCHED')` строго ДО запуска инструмента (коллизия PK = немедленный `MANDATE_REJECTED`).

### 4.4. Кросс-платформенная песочница (`SandboxBackend`) и `BoundaryFacts`
- Режим по умолчанию: **`require_verified_sandbox = True`** (fail-closed; `backend == "none"` никогда не проходит `satisfies_strict()`).
- **Ядро (`src/verkt/sandbox/`, `<= 400 LOC`) поставляет 2 нативных бэкенда:**
  1. **Linux `bwrap`:** **НЕ** `--ro-bind / /`, а **строгий allowlist RO-биндов** (`/usr`, `/bin`, `/lib`, `/lib64` если есть, минимальный `/etc/ssl`, `/etc/resolv.conf` только при `allow_network`, `/etc/passwd` синтетический) + `--proc /proc --dev /dev --tmpfs /tmp --tmpfs /home --tmpfs /root --unshare-all --die-with-parent` (+ `--share-net` только если `grant.allow_network=True`). Монтирование workspace: `--ro-bind` (для RO / `code_exec`) или `--bind` (для разрешённого RW worktree). Strict `env_allowlist`, `RLIMIT_AS=2048MB` (предпочитает `cgroup v2 memory.max` при наличии, чтобы не ломать mmap Node/Go/Rust/NumPy), `RLIMIT_CPU=30s`, `RLIMIT_FSIZE=64MB`, `RLIMIT_NOFILE=256`, `start_new_session=True` + `os.killpg(SIGKILL)` на таймаут.
  2. **macOS `seatbelt` (`sandbox-exec`):** строгий SBPL с **явным `(deny file-read* (subpath ...))`** на `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.config`, `~/Library/Keychains`, браузерные профили.
- **Опциональный пакет `verkt-sandbox-extras`:** Linux `Landlock + seccomp`, `Docker`, `Firecracker microVM` (cloud multi-tenant). Windows `AppContainer` маркируется `IsolationState.PARTIAL`.
- `BoundaryFacts` фиксирует `fs_isolation`, `net_isolation`, `pid_isolation`, `env_sanitized`, `rlimits_applied`, `workspace_mode` и проверяет `satisfies_strict(allow_network=..., require_ro=...)`.

---

## 5. Контекстный движок (KV-Cache Invariance) и Model-Adaptive ACI

### 5.1. Инвариантная структура промпта (`Turn-0 <= 2 500` токенов)
```text
┌─────────────────────────────────────────────────────────────┐
│ [1] FROZEN PREFIX (100% статичный на всю compaction_epoch)  │
│     • Core System Instructions (~600 tok, 0 timestamps!)    │
│     • 6 Static Core Tool Schemas (~1 200 tok, sorted JSON)  │
│     • Pinned Trusted Memory Snapshot (~<= 700 tok)          │
├─────────────────────────────────────────────────────────────┤
│ [2] APPEND-ONLY TIMELINE (turns WHERE compaction_epoch = E) │
│     • user / assistant / tool / steer (SQL triggers forbid  │
│       both UPDATE and DELETE!)                              │
│     • Канонический путь /steer: пишется ТОЛЬКО сюда как     │
│       turns(role='steer') и маппится провайдером в          │
│       user-сообщение с тегом [STEER] (без дублирования!)    │
├─────────────────────────────────────────────────────────────┤
│ [3] EPHEMERAL TAIL (передаётся отдельным аргументом         │
│     ephemeral_tail в ModelBackend.complete(), не в turns)   │
│     • Активные doom-loop / budget / LSP предупреждения      │
└─────────────────────────────────────────────────────────────┘
```
- **Почему `tools` 100% статичны (KV-Cache Invariance):** `tool_search` возвращает описания плагинов в `tool` message (в append-only timeline), а вызываются они через **статический** инструмент `call_plugin_tool(plugin_id, tool_name, args)` (или внутри `code_exec`) — схемы в `FrozenPrefix` **никогда не мутируют**!
- **Offloading (`> 1 000 tok`):** вывод прогоняется через `clean_cut` redactor, сохраняется в `artifacts` (UUID `artifact_id` + дисковая дедупликация по `content_sha256`), в `turns` попадает превью (`head 20 + tail 20 + artifact_id + total_lines`).
- **Epoch Compaction:** при `75%` от `max_context_tokens` ядро открывает `compaction_epoch + 1`, перенося устаревшие tool-выводы старше `cache_ttl` как ссылки на `artifact_id` (один контролируемый перезапуск кэша).

### 5.2. Статический Model-Adaptive Minimal ACI (6 примитивов, `<= 2 500 tok`)
1. `shell` — песочница (при `UNTRUSTED_DATA` только RO, если нет `OwnerMandate`), cap `1k tok` inline.
2. `file` — `read_range`, `edit_patch`, `write_new` (строго через PEP + Second-Order RCE denylist).
3. `search` — `ripgrep` (+ optional `verkt-code-extras`: `repo_map` / `lsp_diagnostics`).
4. `code_exec` — Python в `bwrap` с **RO-монтированием workspace** (`require_ro=True`, без доступа на запись в ФС!) + UDS RPC для вызова разрешённых тулов под PEP.
5. `tool_search` — ленивый поиск доступных плагинов/MCP (результат идёт в timeline, не ломает KV-префикс).
6. `call_plugin_tool` — единая статическая точка вызова плагина/MCP через PEP (`plugin_id`, `tool_name`, `args`).

*(Профиль `guided` для 7B–70B моделей добавляет opt-in системную инструкцию пошагового плана в `FrozenPrefix` на старте сессии.)*

### 5.3. Безопасный `code_exec` UDS RPC
1. Хост создаёт приватную директорию `tempfile.mkdtemp(prefix="verkt-rpc-", dir=runtime_dir)` с правами `0700` (никогда не прямо в world-writable `/tmp`) и сокет `rpc.sock` (`0600`).
2. `bwrap` монтирует workspace **строго RO** (`--ro-bind`), пробрасывает только `rpc.sock`, `--unshare-all` (без сети!).
3. Грант для `code_exec` аттенюируется с `forbid_recursive_code_exec=True` (вызов `code_exec` из `code_exec` невозможен!).
4. Жёсткие лимиты UDS-хоста: `max_frame_bytes = 1 MiB`, `max_rpc_calls = 64` на один запуск `code_exec`, `max_parallel = 8`. Нарушение → `CODE_EXEC_LIMIT_TRIPPED` + немедленный `SIGKILL` процесс-группы.
5. Все записи в файлы из скрипта возможны **только** через `call_tool("file", ...)` → каждый вызов получает уникальный `tool_call_id = "<parent_call_id>:<rpc_seq>"` и проходит `PEP.authorize()` с мгновенной эскалацией `run.taint_level`!

---

## 6. Нативная битемпоральная память (`memory/`)

- **Классическая битемпоральная семантика (без потери `valid_time` истории!):**
  При обновлении факта по `(namespace, entity_key)` в момент `tx_now_ms` (старый активный факт `R0` имел `valid=[V0, NULL)`, `tx=[T0, NULL)`):
  1. `R0` закрывается **ТОЛЬКО по транзакционному времени**: `UPDATE memory_facts SET tx_to_ms = tx_now_ms WHERE fact_id = R0` (его `valid_to_ms` остаётся `NULL`, сохраняя точный аудит того, что система считала в момент `T0`).
  2. Если `new.valid_from_ms > V0`, вставляется исторический срез `R1`: то же значение `R0`, `valid=[V0, new.valid_from_ms)`, `tx=[tx_now_ms, NULL)`, `supersedes_id = R0`.
  3. Вставляется новый активный факт `R2`: новое значение, `valid=[new.valid_from_ms, NULL)`, `tx=[tx_now_ms, NULL)`, `supersedes_id = R0`.
  - Запрос «что мы **сейчас** (`tx_to_ms IS NULL`) знаем про прошлую дату `as_of_valid = T_old`?» точно находит `R1`!
  - Запрос «что мы **считали** в момент `T0`?» находит `R0`!
  - Запрос «что истинно сейчас?» находит `R2` (уникальность гарантируется частичным `UNIQUE INDEX`).
- **Карантин и `dream`:**
  - Запись при `UNTRUSTED_DATA` принудительно получает `trust_level = 'QUARANTINED'`.
  - Триггер `trg_memory_facts_au` срабатывает строго `AFTER UPDATE OF entity_key, value_text` (ноль лишней FTS5-переиндексации при закрытии `tx_to_ms`).
  - **Инвариант `dream`:** оффлайн-консолидация **никогда не промоутит** `QUARANTINED` факты в `TRUSTED` без явного подтверждения владельца; каждый `dream` хранит `state_hash_before/after` + `delta_json` для атомарного отката `verkt memory rollback <dream_id>`.

---

## 7. Асимметричная Multi-Agent Оркестрация, Stop-Gate и Эволюция

1. **Изоляция субагентов:** каждый субагент получает свой собственный `session_id` (0 конфликтов `turns.seq` и KV-префикса родителя!), attenuated `ExecutionGrant` (с суженными `budget_*` и `realpath`-проверкой путей) и списанием затрат в `root_run_id`. При завершении `parent.taint = parent.taint.escalate(child.taint)`.
2. **AST Stop-Gate (`aci/stop_gate.py`):** в фазе `SETTLE` анализирует `git diff base_ref...HEAD` через встроенный Python `ast` + грамматический разбор shell-команд (`--no-verify`, `HUSKY=0`, `core.hooksPath=/dev/null`). Поддержка AST для JS/TS/Go/Rust подключается через optional `verkt-code-extras` (`tree-sitter`).
3. **Замкнутый эволюционный цикл:** проваленные раны сохраняют redacted `failure_trace` → `verkt harvest` компилирует 0-LLM правила в `regression_rules` с `rule_fingerprint` дедупликацией и `ttl_expires_at_ms` → `verkt bench` прогоняет A/B в изолированном `git worktree`.

---

## 8. Аутентифицированный Out-of-Process Протокол (`verkt-rpc/1.0`)

- **Транспорт и взаимная аутентификация:**
  - Subprocess-плагины: `stdio` + 256-bit per-plugin session token, передаваемый через приватный pipe FD при старте.
  - Демоны-каналы (например, Telegram): UDS в `$XDG_RUNTIME_DIR/verkt/` (`0700`), при каждом `accept()` ядро проверяет `SO_PEERCRED` (`uid == os.getuid()`) **И** HMAC-аутентификацию `verkt.hello` по per-plugin секрету из конфига ядра (исключает спуфинг другим процессом того же UID!).
- **Честная модель одобрения Tier 3 (без утечки `owner.key`):**
  1. При запросе Tier 3 ядро генерирует одноразовый `challenge_id` (`run_id`, `action_hash`, `expires_at_ms <= now + 300s`) и шлёт каналу `channel.request_owner_approval`.
  2. Канал (Telegram) показывает владельцу сводку действия и кнопки, после чего возвращает `{challenge_id, channel_id, sender_id, approved, provider_event_id, owner_pin_or_totp?}`.
  3. **Ядро само** проверяет: (a) аутентифицированный плагин имеет capability `mandate.ui`, (b) `(channel_id, sender_id)` входит в **ядерный** `owner_allowlist` конфига (поле `is_owner` от плагина вообще не существует!), (c) `challenge_id` активен и не просрочен → **только после этого ядро подписывает `OwnerMandate` своим внутренним `owner.key`** и атомарно записывает `nonce` в `mandate_nonces`.
- **Безусловный taint плагинов:** вывод `tool.invoke` любого внешнего плагина всегда маркируется `UNTRUSTED_DATA`. `skills_guard = True` неотключаем.

---

## 9. Структура репозитория, границы слоёв и точный CI LOC Ratchet

| Модуль в `src/verkt/` | Ответственность | Жёсткий потолок LOC | Допустимые импорты |
|---|---|---:|---|
| `domain/` | Чистый stdlib (`models.py`, `security.py`, `protocols.py` <= 250 LOC/файл): Value Objects, Enums, 12 Protocols | **550** | только stdlib |
| `kernel/` | 4-фазный loop, lease/fencing, crash recovery, budget, doom-loop | **950** | `domain` (+ Protocols) |
| `security/` | PEP, Sticky Taint, Core HMAC Mandate, Sanitizer, Q-LLM | **450** | `domain` |
| *Итого Hot-Path* | `domain + kernel + security` | **1 950 (`<= 2 000`)** | |
| `sandbox/` | Linux `bwrap` + macOS `seatbelt` + `BoundaryFacts` | **400** | `domain` |
| `context/` | FrozenPrefix, AppendOnly builder, Offload/`clean_cut`, Telemetry | **350** | `domain` |
| `memory/` | Bitemporal SQLite FTS5, Quarantine, Dream/Rollback | **350** | `domain` |
| `aci/` | 6 статических примитивов, RO `code_exec` UDS RPC + guest SDK, Python AST Stop-Gate | **500** | `domain` |
| `llm/` | OpenAI-compat/Anthropic, SSE accumulator, 3-tier JSON repair, `CapabilityMatrix` | **350** | `domain` |
| `storage/` | SQLite WAL serialized async writer, migrations, keyset repos | **300** | `domain` |
| `rpc/` | Authenticated JSON-RPC 2.0 host (`SO_PEERCRED` + bearer) + `skills_guard` | **250** | `domain` |
| `cli.py` | Тонкий entrypoint (`run`, `serve`, `memory`, `bench`, `audit`) | **100** | `domain`, `kernel`, wiring |
| **ИТОГО CORE** | **`src/verkt/` (жёсткий CI ratchet `<= 4 500`, файл `<= 400`)** | **4 500** | **0 импортов `plugins/`** |

**Вынесено за пределы Core (отдельные optional пакеты и out-of-process процессы):**
- `verkt-sandbox-extras`: `Landlock + seccomp`, `Docker`, `Firecracker microVM`.
- `verkt-code-extras`: `tree-sitter` Repo Map & JS/TS/Go/Rust AST Stop-Gate, `lsp_diagnostics`, локальный vector rerank.
- `plugins/`: `channel_telegram`, `channel_acp`, внешние MCP-мосты (изолированные OS-процессы).

---

## 10. Проверка по 6 осям, Non-Goals, Откат 60с и Волны реализации

1. **Простота:** 1 процесс, 1 файл `verkt.db`, 2 core-зависимости (`pydantic>=2.10`, `httpx>=0.28`), строго `<= 4 500` prod LOC.
2. **Золотой стек:** Python 3.12+, `pydantic v2`, `httpx`, `sqlite3`, `pytest`, `ruff`, `pyright --strict`.
3. **SSOT и границы:** 1 БД, 1 PEP, 1 `CostLedger` с `root_run_id`, 12 Protocols в `domain/`, 0 кода из старых прототипов, CI `tests/arch_check.py`.
4. **Откат за 60с и UX:** expand-and-contract `schema_migrations` + `sqlite3 .backup` перед миграцией + `verkt memory rollback <dream_id>` + работа в эфемерном `git worktree` (откат за 1с).
5. **Fail-closed и PII:** verified sandbox ON, `bwrap` allowlist RO-биндов + `--proc/--dev/--tmpfs/--unshare-all`, `code_exec` строго RO + лимиты UDS, core-only `owner.key` + delimiter-safe HMAC + single-use nonce, `SO_PEERCRED` + bearer auth, `clean_cut`, `Memory Quarantine`, неотключаемый `skills_guard`.
6. **Экономика и масштаб (`×5–×10`):** Turn-0 `<= 2 500 tok`, 100% статический KV-префикс, `code_exec` RPC, иерархический `TurnBudget`, keyset-пагинация (0 `OFFSET` > 1k).

**Non-Goals v1:** Web UI / Electron, кластерный multi-node / PG / Redis, 40+ провайдерских SDK в ядре.

**Волны реализации (после `APPROVE` и «да» Глеба):**
- **Wave 1 (Фундамент и Безопасность):** `domain/`, `storage/` (async serialized WAL + миграции), `security/` (PEP + Taint + Core Mandate + Sanitizer), `sandbox/` (`bwrap` allowlist + `seatbelt` + `BoundaryFacts`) + `tests/arch_check.py` + 100% unit/integration тесты.
- **Wave 2 (Цикл, Контекст, ACI):** `llm/` (OpenAI-compat + Anthropic + SSE + 3-tier JSON repair + `CapabilityMatrix`), `context/` (FrozenPrefix + Offload/`clean_cut` + Doom-Loop), `kernel/` (4-phase loop + Fencing Lease + Crash Recovery + Budget Ledger), `aci/` (6 примитивов + RO `code_exec` UDS RPC + Python AST Stop-Gate).
- **Wave 3 (Битемпоральная память + Public Proof Sprint — Арены 1–5):** `memory/` (корректная битемпоральность + Quarantine + Dream/Rollback) → **живой бенчмарк Арен 1–5** на одной модели против `OpenCode`/`Hermes`/`mini-swe-agent`, внешний `harnessproof` 65+ атак + AgentDojo, LongMemEval, CI hygiene.
- **Wave 4 (24/7 Демон и Out-of-Process Каналы):** `rpc/` (`verkt-rpc/1.0` с `SO_PEERCRED` + bearer) + `plugins/channel_telegram` + `plugins/channel_acp` + `verkt harvest`/`bench`.

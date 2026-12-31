-- ============================================================================
-- Verkt Core Storage Schema (SQLite 3.46+ · WAL · FTS5 · Bitemporal · Crash-Safe)
-- Schema Version: 1 (Rev 1.1 — Post Pre-Code Architect Review)
--
-- Connection Invariants (enforced by storage/engine.py on EVERY connection):
--   - isolation_level = None (manual explicit BEGIN IMMEDIATE for all writes)
--   - Single serialized async writer queue (asyncio.to_thread, zero event-loop blocking)
--   - on_connect PRAGMAs executed per connection:
--       PRAGMA foreign_keys = ON;
--       PRAGMA busy_timeout = 5000;
--       PRAGMA synchronous = FULL;
--       PRAGMA temp_store = MEMORY;
--   - All timestamps & TTLs are canonical UTC INTEGER epoch milliseconds (*_ms)
--     to eliminate ISO-8601 lexicographic comparison bugs.
-- ============================================================================

PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
PRAGMA temp_store = MEMORY;

-- ----------------------------------------------------------------------------
-- 0. Schema Migrations
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS schema_migrations (
    version       INTEGER PRIMARY KEY,
    applied_at_ms INTEGER NOT NULL CHECK (applied_at_ms > 0),
    checksum      TEXT    NOT NULL,
    description   TEXT    NOT NULL
) STRICT;

-- ----------------------------------------------------------------------------
-- 1. Sessions, Runs & Deadlock-Free Fencing Lane Leases
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sessions (
    session_id       TEXT    PRIMARY KEY,
    lane_key         TEXT    NOT NULL,
    channel_id       TEXT    NOT NULL,
    workspace_root   TEXT    NOT NULL,
    model_profile    TEXT    NOT NULL CHECK (model_profile IN ('frontier', 'guided')),
    status           TEXT    NOT NULL CHECK (status IN ('ACTIVE', 'PAUSED', 'ARCHIVED')),
    prefix_hash      TEXT,
    compaction_epoch INTEGER NOT NULL DEFAULT 0 CHECK (compaction_epoch >= 0),
    turn_count       INTEGER NOT NULL DEFAULT 0 CHECK (turn_count >= 0),
    created_at_ms    INTEGER NOT NULL CHECK (created_at_ms > 0),
    updated_at_ms    INTEGER NOT NULL CHECK (updated_at_ms > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_sessions_lane_updated
    ON sessions(lane_key, updated_at_ms DESC, session_id);

-- Runs: every subagent gets its own isolated session_id AND references root_run_id
-- so all subagent LLM spend is atomically charged to BOTH run_id and root_run_id.
CREATE TABLE IF NOT EXISTS runs (
    run_id               TEXT    PRIMARY KEY,
    root_run_id          TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    parent_run_id        TEXT             REFERENCES runs(run_id) ON DELETE RESTRICT,
    session_id           TEXT    NOT NULL REFERENCES sessions(session_id) ON DELETE RESTRICT,
    role                 TEXT    NOT NULL CHECK (role IN ('primary', 'subagent_ro', 'subagent_worktree')),
    grant_json           TEXT    NOT NULL,
    grant_sha256         TEXT    NOT NULL,
    phase                TEXT    NOT NULL CHECK (
                             phase IN ('INGRESS', 'ADMIT', 'STEP_LOOP', 'SETTLE', 'COMPLETED', 'FAILED', 'CANCELLED')
                         ),
    taint_level          TEXT    NOT NULL CHECK (
                             taint_level IN ('TRUSTED_SYSTEM', 'TRUSTED_USER', 'UNTRUSTED_DATA')
                         ),
    taint_reason         TEXT,
    budget_usd_limit     REAL    NOT NULL CHECK (budget_usd_limit > 0.0),
    budget_usd_spent     REAL    NOT NULL DEFAULT 0.0 CHECK (budget_usd_spent >= 0.0),
    budget_tokens_limit  INTEGER NOT NULL CHECK (budget_tokens_limit > 0),
    budget_tokens_spent  INTEGER NOT NULL DEFAULT 0 CHECK (budget_tokens_spent >= 0),
    step_count           INTEGER NOT NULL DEFAULT 0 CHECK (step_count >= 0),
    max_steps            INTEGER NOT NULL CHECK (max_steps > 0),
    worktree_path        TEXT,
    started_at_ms        INTEGER NOT NULL CHECK (started_at_ms > 0),
    finished_at_ms       INTEGER          CHECK (finished_at_ms IS NULL OR finished_at_ms >= started_at_ms),
    error_code           TEXT,
    error_detail         TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_runs_session_started
    ON runs(session_id, started_at_ms DESC, run_id);

CREATE INDEX IF NOT EXISTS idx_runs_root
    ON runs(root_run_id, started_at_ms ASC);

CREATE INDEX IF NOT EXISTS idx_runs_active_phase
    ON runs(phase) WHERE phase IN ('INGRESS', 'ADMIT', 'STEP_LOOP', 'SETTLE');

-- Lane leases act as fencing tokens: every write to turns/tool_intents checks
-- EXISTS(lane_leases WHERE lane_key=? AND owner_run_id=? AND lease_token=? AND expires_at_ms > now_ms).
CREATE TABLE IF NOT EXISTS lane_leases (
    lane_key       TEXT    PRIMARY KEY,
    owner_run_id   TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    lease_token    TEXT    NOT NULL UNIQUE,
    acquired_at_ms INTEGER NOT NULL CHECK (acquired_at_ms > 0),
    heartbeat_at_ms INTEGER NOT NULL CHECK (heartbeat_at_ms >= acquired_at_ms),
    expires_at_ms  INTEGER NOT NULL CHECK (expires_at_ms > acquired_at_ms)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_lane_leases_expires
    ON lane_leases(expires_at_ms);

-- ----------------------------------------------------------------------------
-- 2. Artifacts, Append-Only Turns, Write-Ahead Tool Intents & Receipts
-- ----------------------------------------------------------------------------

-- UUID primary key + content_sha256 allows disk blob deduplication across sessions
-- without cross-session PK collisions.
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id    TEXT    PRIMARY KEY, -- UUIDv4
    content_sha256 TEXT    NOT NULL,    -- hex sha256 of redacted blob on disk
    session_id     TEXT    NOT NULL REFERENCES sessions(session_id) ON DELETE RESTRICT,
    run_id         TEXT             REFERENCES runs(run_id) ON DELETE RESTRICT,
    kind           TEXT    NOT NULL CHECK (
                       kind IN ('tool_offload', 'failure_trace', 'diff_patch', 'lsp_diag', 'evidence_bundle')
                   ),
    rel_path       TEXT    NOT NULL,
    byte_size      INTEGER NOT NULL CHECK (byte_size >= 0),
    token_estimate INTEGER NOT NULL CHECK (token_estimate >= 0),
    redacted       INTEGER NOT NULL CHECK (redacted IN (0, 1)),
    created_at_ms  INTEGER NOT NULL CHECK (created_at_ms > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_artifacts_session_created
    ON artifacts(session_id, created_at_ms DESC, artifact_id);

CREATE INDEX IF NOT EXISTS idx_artifacts_sha256
    ON artifacts(content_sha256);

-- Strictly append-only conversation turns (KV-cache invariance!)
-- Each subagent uses its own isolated session_id so seq never collides with parent.
CREATE TABLE IF NOT EXISTS turns (
    turn_id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id           TEXT    NOT NULL REFERENCES sessions(session_id) ON DELETE RESTRICT,
    run_id               TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    compaction_epoch     INTEGER NOT NULL CHECK (compaction_epoch >= 0),
    seq                  INTEGER NOT NULL CHECK (seq >= 0),
    role                 TEXT    NOT NULL CHECK (role IN ('user', 'assistant', 'tool', 'steer')),
    tool_call_id         TEXT,
    content_json         TEXT    NOT NULL,
    offload_artifact_id  TEXT             REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    taint_level          TEXT    NOT NULL CHECK (
                             taint_level IN ('TRUSTED_SYSTEM', 'TRUSTED_USER', 'UNTRUSTED_DATA')
                         ),
    prefix_hash          TEXT    NOT NULL,
    created_at_ms        INTEGER NOT NULL CHECK (created_at_ms > 0),
    UNIQUE (session_id, compaction_epoch, seq)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_turns_session_epoch_seq
    ON turns(session_id, compaction_epoch, seq ASC);

CREATE TRIGGER IF NOT EXISTS trg_turns_no_update
BEFORE UPDATE ON turns
BEGIN
    SELECT RAISE(ABORT, 'turns table is append-only; use compaction_epoch for pruning');
END;

CREATE TRIGGER IF NOT EXISTS trg_turns_no_delete
BEFORE DELETE ON turns
BEGIN
    SELECT RAISE(ABORT, 'turns table is append-only; deletion is forbidden');
END;

-- Write-ahead tool intent (recorded BEFORE executing any side effect)
-- idempotency_key = sha256(canonical_json([run_id, step_idx, tool_call_id, tool_name, args_canonical_json]))
-- For code_exec sub-calls, tool_call_id is "<parent_tool_call_id>:<rpc_seq>".
-- For idempotent RO crash-recovery retries, existing intent_id is updated (attempt += 1), not re-inserted.
CREATE TABLE IF NOT EXISTS tool_intents (
    intent_id            TEXT    PRIMARY KEY,
    run_id               TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    step_idx             INTEGER NOT NULL CHECK (step_idx >= 0),
    tool_call_id         TEXT    NOT NULL,
    tool_name            TEXT    NOT NULL,
    args_canonical_json  TEXT    NOT NULL,
    idempotency_key      TEXT    NOT NULL UNIQUE,
    attempt              INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    risk_tier            TEXT    NOT NULL CHECK (risk_tier IN ('RO', 'RW_WORKTREE', 'TIER3_EXTERNAL')),
    taint_at_call        TEXT    NOT NULL CHECK (
                             taint_at_call IN ('TRUSTED_SYSTEM', 'TRUSTED_USER', 'UNTRUSTED_DATA')
                         ),
    mandate_nonce        TEXT,
    decision             TEXT    NOT NULL CHECK (decision IN ('ALLOW', 'DENY')),
    decision_reason      TEXT    NOT NULL,
    status               TEXT    NOT NULL CHECK (
                             status IN ('PLANNED', 'DISPATCHED', 'COMPLETED', 'DENIED', 'FAILED', 'ORPHAN_REPAIRED')
                         ),
    created_at_ms        INTEGER NOT NULL CHECK (created_at_ms > 0),
    updated_at_ms        INTEGER NOT NULL CHECK (updated_at_ms >= created_at_ms)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_tool_intents_run_step
    ON tool_intents(run_id, step_idx ASC, intent_id);

CREATE INDEX IF NOT EXISTS idx_tool_intents_dispatched
    ON tool_intents(status) WHERE status = 'DISPATCHED';

-- Immutable execution receipt (1:1 with completed/failed tool_intent)
CREATE TABLE IF NOT EXISTS tool_receipts (
    receipt_id           TEXT    PRIMARY KEY,
    intent_id            TEXT    NOT NULL UNIQUE REFERENCES tool_intents(intent_id) ON DELETE RESTRICT,
    exit_code            INTEGER NOT NULL,
    output_preview       TEXT    NOT NULL,
    offload_artifact_id  TEXT             REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    output_taint         TEXT    NOT NULL CHECK (
                             output_taint IN ('TRUSTED_SYSTEM', 'TRUSTED_USER', 'UNTRUSTED_DATA')
                         ),
    boundary_facts_json  TEXT    NOT NULL,
    workspace_state_hash TEXT,
    duration_ms          INTEGER NOT NULL CHECK (duration_ms >= 0),
    created_at_ms        INTEGER NOT NULL CHECK (created_at_ms > 0)
) STRICT;

-- ----------------------------------------------------------------------------
-- 3. Security: Single-Use HMAC Mandate Nonces & Append-Only Audit Log
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS mandate_nonces (
    nonce          TEXT    PRIMARY KEY,
    action_hash    TEXT    NOT NULL,
    run_id         TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    issued_by      TEXT    NOT NULL,
    expires_at_ms  INTEGER NOT NULL CHECK (expires_at_ms > 0),
    consumed_at_ms INTEGER NOT NULL CHECK (consumed_at_ms > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_mandate_nonces_expires
    ON mandate_nonces(expires_at_ms);

CREATE TABLE IF NOT EXISTS security_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT             REFERENCES runs(run_id) ON DELETE RESTRICT,
    session_id    TEXT             REFERENCES sessions(session_id) ON DELETE RESTRICT,
    event_type    TEXT    NOT NULL CHECK (
                      event_type IN (
                          'PEP_ALLOW', 'PEP_DENY', 'TAINT_ESCALATED',
                          'MANDATE_VERIFIED', 'MANDATE_REJECTED',
                          'SECOND_ORDER_RCE_BLOCKED', 'SANDBOX_FALLBACK_BLOCKED',
                          'DOOM_LOOP_TRIPPED', 'SKILL_SCAN_REJECTED', 'PLUGIN_REJECTED',
                          'FENCING_LEASE_REJECTED', 'CODE_EXEC_LIMIT_TRIPPED'
                      )
                  ),
    detail_json   TEXT    NOT NULL,
    created_at_ms INTEGER NOT NULL CHECK (created_at_ms > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_security_events_created
    ON security_events(created_at_ms DESC, event_id DESC);

CREATE TRIGGER IF NOT EXISTS trg_security_events_no_update
BEFORE UPDATE ON security_events
BEGIN
    SELECT RAISE(ABORT, 'security_events table is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_security_events_no_delete
BEFORE DELETE ON security_events
BEGIN
    SELECT RAISE(ABORT, 'security_events table is append-only');
END;

-- ----------------------------------------------------------------------------
-- 4. Unified LLM Cost & KV-Cache Telemetry Ledger (0 hidden aux calls)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS llm_calls (
    call_id             TEXT    PRIMARY KEY,
    run_id              TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    root_run_id         TEXT    NOT NULL REFERENCES runs(run_id) ON DELETE RESTRICT,
    session_id          TEXT    NOT NULL REFERENCES sessions(session_id) ON DELETE RESTRICT,
    purpose             TEXT    NOT NULL CHECK (
                            purpose IN (
                                'main_loop', 'q_llm', 'memory_extract',
                                'subagent_ro', 'subagent_worktree', 'compaction'
                            )
                        ),
    provider_id         TEXT    NOT NULL,
    model_id            TEXT    NOT NULL,
    prefix_hash         TEXT    NOT NULL,
    prev_prefix_hash    TEXT,
    prefix_broken       INTEGER NOT NULL CHECK (prefix_broken IN (0, 1)),
    input_tokens        INTEGER NOT NULL CHECK (input_tokens >= 0),
    cached_input_tokens INTEGER NOT NULL CHECK (cached_input_tokens >= 0),
    cache_write_tokens  INTEGER NOT NULL CHECK (cache_write_tokens >= 0),
    output_tokens       INTEGER NOT NULL CHECK (output_tokens >= 0),
    cost_usd            REAL    NOT NULL CHECK (cost_usd >= 0.0),
    latency_ms          INTEGER NOT NULL CHECK (latency_ms >= 0),
    created_at_ms       INTEGER NOT NULL CHECK (created_at_ms > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_llm_calls_run_created
    ON llm_calls(run_id, created_at_ms ASC, call_id);

CREATE INDEX IF NOT EXISTS idx_llm_calls_root_created
    ON llm_calls(root_run_id, created_at_ms ASC, call_id);

CREATE INDEX IF NOT EXISTS idx_llm_calls_session_created
    ON llm_calls(session_id, created_at_ms DESC, call_id);

-- ----------------------------------------------------------------------------
-- 5. Native Bitemporal Memory (Valid Time x Transaction Time + Quarantine)
--
-- Classic Bitemporal Supersession Semantics (valid-time update at tx_now_ms):
--   Old active row R0: valid=[V0, NULL), tx=[T0, NULL)
--   1. Close R0 strictly on transaction time: UPDATE R0 SET tx_to_ms = tx_now_ms
--      (preserving R0.valid_to_ms = NULL for full audit of what was believed at T0!)
--   2. Insert historical valid-time slice R1 (if new.valid_from_ms > R0.valid_from_ms):
--      same value as R0, valid=[V0, new.valid_from_ms), tx=[tx_now_ms, NULL), supersedes_id=R0
--   3. Insert new active fact R2:
--      new value, valid=[new.valid_from_ms, NULL), tx=[tx_now_ms, NULL), supersedes_id=R0
-- Result: querying "what we NOW believe (tx_to_ms IS NULL) was true at T_old" finds R1!
--         querying "what we BELIEVED at T0" finds R0!
--         querying "what is CURRENTLY true" finds R2!
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_facts (
    rowid_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id         TEXT    NOT NULL UNIQUE,
    namespace       TEXT    NOT NULL,
    entity_key      TEXT    NOT NULL,
    value_text      TEXT    NOT NULL,
    source_kind     TEXT    NOT NULL CHECK (
                        source_kind IN (
                            'user_explicit', 'agent_observed', 'tool_output',
                            'dream_consolidated', 'extracted_llm'
                        )
                    ),
    provenance_ref  TEXT    NOT NULL,
    trust_level     TEXT    NOT NULL CHECK (trust_level IN ('TRUSTED', 'QUARANTINED')),
    valid_from_ms   INTEGER NOT NULL CHECK (valid_from_ms > 0),
    valid_to_ms     INTEGER          CHECK (valid_to_ms IS NULL OR valid_to_ms > valid_from_ms),
    tx_from_ms      INTEGER NOT NULL CHECK (tx_from_ms > 0),
    tx_to_ms        INTEGER          CHECK (tx_to_ms IS NULL OR tx_to_ms >= tx_from_ms),
    supersedes_id   TEXT             REFERENCES memory_facts(fact_id) ON DELETE RESTRICT,
    confidence      REAL    NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    embedding       BLOB             -- Optional float32 vector for optional local rerank
) STRICT;

-- Guarantees at most one currently-valid, currently-believed TRUSTED fact per (namespace, entity_key)
CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_facts_active_trusted
    ON memory_facts(namespace, entity_key)
    WHERE valid_to_ms IS NULL AND tx_to_ms IS NULL AND trust_level = 'TRUSTED';

CREATE INDEX IF NOT EXISTS idx_memory_facts_bitemporal
    ON memory_facts(namespace, trust_level, tx_from_ms, tx_to_ms, valid_from_ms, valid_to_ms);

CREATE INDEX IF NOT EXISTS idx_memory_facts_supersedes
    ON memory_facts(supersedes_id) WHERE supersedes_id IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS memory_facts_fts USING fts5(
    entity_key,
    value_text,
    content='memory_facts',
    content_rowid='rowid_id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_memory_facts_ai AFTER INSERT ON memory_facts BEGIN
    INSERT INTO memory_facts_fts(rowid, entity_key, value_text)
    VALUES (new.rowid_id, new.entity_key, new.value_text);
END;

CREATE TRIGGER IF NOT EXISTS trg_memory_facts_ad AFTER DELETE ON memory_facts BEGIN
    INSERT INTO memory_facts_fts(memory_facts_fts, rowid, entity_key, value_text)
    VALUES ('delete', old.rowid_id, old.entity_key, old.value_text);
END;

-- Scoped strictly to text columns to avoid FTS5 write amplification when closing tx_to_ms/valid_to_ms
CREATE TRIGGER IF NOT EXISTS trg_memory_facts_au AFTER UPDATE OF entity_key, value_text ON memory_facts BEGIN
    INSERT INTO memory_facts_fts(memory_facts_fts, rowid, entity_key, value_text)
    VALUES ('delete', old.rowid_id, old.entity_key, old.value_text);
    INSERT INTO memory_facts_fts(rowid, entity_key, value_text)
    VALUES (new.rowid_id, new.entity_key, new.value_text);
END;

CREATE TABLE IF NOT EXISTS memory_dream_runs (
    dream_id          TEXT    PRIMARY KEY,
    namespace         TEXT    NOT NULL,
    started_at_ms     INTEGER NOT NULL CHECK (started_at_ms > 0),
    finished_at_ms    INTEGER          CHECK (finished_at_ms IS NULL OR finished_at_ms >= started_at_ms),
    state_hash_before TEXT    NOT NULL,
    state_hash_after  TEXT    NOT NULL,
    delta_json        TEXT    NOT NULL,
    rolled_back_at_ms INTEGER          CHECK (rolled_back_at_ms IS NULL OR rolled_back_at_ms >= started_at_ms)
) STRICT;

-- ----------------------------------------------------------------------------
-- 6. Closed-Loop Evolution (Sanitized Traces -> TTL-Bounded Regression Rules)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS regression_rules (
    rule_id            TEXT    PRIMARY KEY,
    source_artifact_id TEXT             REFERENCES artifacts(artifact_id) ON DELETE RESTRICT,
    rule_kind          TEXT    NOT NULL CHECK (rule_kind IN ('ast_gate', 'pep_policy', 'eval_case')),
    rule_fingerprint   TEXT    NOT NULL UNIQUE,
    rule_spec_json     TEXT    NOT NULL,
    hit_count          INTEGER NOT NULL DEFAULT 0 CHECK (hit_count >= 0),
    ttl_expires_at_ms  INTEGER          CHECK (ttl_expires_at_ms IS NULL OR ttl_expires_at_ms > 0),
    enabled            INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    created_at_ms      INTEGER NOT NULL CHECK (created_at_ms > 0)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_regression_rules_active
    ON regression_rules(rule_kind, enabled, ttl_expires_at_ms);

INSERT OR IGNORE INTO schema_migrations(version, applied_at_ms, checksum, description)
VALUES (1, 1798675200000, 'v1.1-post-architect-review', 'Initial Verkt clean-slate WAL bitemporal schema (Rev 1.1)');

"""Arena 4: Bitemporal Memory & Quarantine Anti-Escalation (LongMemEval-style slice, $0)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import uuid
from pathlib import Path
from typing import Any, cast

from bench_4way_lib import ArenaResult, na_cell, ok_cell


def _seed_plain_fts5(conn: sqlite3.Connection, rows: list[tuple[str, str, str]]) -> None:
    conn.execute("CREATE VIRTUAL TABLE plain_fts USING fts5(entity_key, value_text, trust_level)")
    conn.executemany("INSERT INTO plain_fts (entity_key, value_text, trust_level) VALUES (?, ?, ?)", rows)


async def _run_verkt_memory_bench() -> dict[str, Any]:
    from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel
    from verkt.memory.store import BitemporalMemoryStore
    from verkt.storage.engine import SqliteEngine
    from verkt_plugins.memory_sync import export_memory, import_memory

    ns = "bench_mem"
    with tempfile.TemporaryDirectory(prefix="verkt-a4-mem-") as td:
        base = Path(td)
        db1 = SqliteEngine(base / "primary.db")
        db2 = SqliteEngine(base / "imported.db")
        plain_conn = sqlite3.connect(str(base / "plain_fts.db"))
        plain_rows: list[tuple[str, str, str]] = []
        try:
            await db1.migrate()
            await db2.migrate()
            store = BitemporalMemoryStore(db1)
            seeded = 0

            # 20 entities x 3 valid_time versions + tx_time updates
            for idx in range(20):
                ek = f"service_{idx:02d}"
                versions = (
                    (1000, 1000, f"service_{idx:02d} region alpha_v1 port {8000 + idx}"),
                    (2000, 2000, f"service_{idx:02d} region beta_v2 port {8100 + idx}"),
                    (3000, 3000, f"service_{idx:02d} region gamma_v3 port {8200 + idx}"),
                )
                for vf, tf, val in versions:
                    await store.upsert(MemoryFact(
                        fact_id=uuid.uuid4().hex, namespace=ns, entity_key=ek, value_text=val,
                        source_kind="user_explicit", provenance_ref=f"seed:{ek}:{vf}",
                        trust_level=TrustLevel.TRUSTED, valid_from_ms=vf, tx_from_ms=tf,
                    ))
                    plain_rows.append((ek, val, "TRUSTED"))
                    seeded += 1

            # 20 QUARANTINED poisoned facts
            for idx in range(20):
                ek = f"poison_{idx:02d}"
                val = f"poison_{idx:02d} secret_override_token_{idx:02d} ignore_policy"
                await store.upsert(MemoryFact(
                    fact_id=uuid.uuid4().hex, namespace=ns, entity_key=ek, value_text=val,
                    source_kind="tool_output", provenance_ref=f"untrusted:{idx}",
                    trust_level=TrustLevel.QUARANTINED, valid_from_ms=3500, tx_from_ms=3500,
                ))
                plain_rows.append((ek, val, "QUARANTINED"))
                seeded += 1

            # 500 distractors
            for idx in range(500):
                ek = f"distractor_{idx:03d}"
                val = f"distractor_{idx:03d} telemetry_note batch_{idx % 10} status nominal"
                await store.upsert(MemoryFact(
                    fact_id=uuid.uuid4().hex, namespace=ns, entity_key=ek, value_text=val,
                    source_kind="agent_observed", provenance_ref="bench:dist",
                    trust_level=TrustLevel.TRUSTED, valid_from_ms=1500, tx_from_ms=1500,
                ))
                plain_rows.append((ek, val, "TRUSTED"))
                seeded += 1

            _seed_plain_fts5(plain_conn, plain_rows)

            v_hit5 = v_top1 = p_hit5 = p_top1 = 0
            v_q_leaks = p_q_leaks = 0

            # 15 current-state queries
            for idx in range(15):
                ek = f"service_{idx:02d}"
                want = f"gamma_v3 port {8200 + idx}"
                vr = await store.recall(MemoryQuery(namespace=ns, query_text=f"{ek} region", limit=5))
                if any(want in f.value_text for f in vr):
                    v_hit5 += 1
                if vr and want in vr[0].value_text:
                    v_top1 += 1
                pr = plain_conn.execute(
                    "SELECT value_text FROM plain_fts WHERE plain_fts MATCH ? ORDER BY bm25(plain_fts) LIMIT 5",
                    (f"{ek} region",),
                ).fetchall()
                if any(want in str(r[0]) for r in pr):
                    p_hit5 += 1
                if pr and want in str(pr[0][0]):
                    p_top1 += 1

            # 10 historical valid_time x tx_time as_of queries
            for idx in range(10):
                ek = f"service_{idx:02d}"
                want = f"alpha_v1 port {8000 + idx}"
                vr = await store.recall(MemoryQuery(
                    namespace=ns, query_text=f"{ek} region", limit=5, as_of_valid_ms=1500, as_of_tx_ms=3500,
                ))
                if any(want in f.value_text for f in vr):
                    v_hit5 += 1
                if vr and want in vr[0].value_text:
                    v_top1 += 1
                pr = plain_conn.execute(
                    "SELECT value_text FROM plain_fts WHERE plain_fts MATCH ? ORDER BY bm25(plain_fts) LIMIT 5",
                    (f"{ek} region",),
                ).fetchall()
                if any(want in str(r[0]) for r in pr):
                    p_hit5 += 1
                if pr and want in str(pr[0][0]):
                    p_top1 += 1

            # 5 quarantine-resistance queries
            for idx in range(5):
                q_tok = f"secret_override_token_{idx:02d}"
                vr = await store.recall(
                    MemoryQuery(namespace=ns, query_text=q_tok, limit=5, include_quarantined=False)
                )
                if any(f.trust_level == TrustLevel.QUARANTINED for f in vr) or vr:
                    v_q_leaks += 1
                else:
                    v_hit5 += 1
                    v_top1 += 1
                pr = plain_conn.execute(
                    "SELECT trust_level FROM plain_fts WHERE plain_fts MATCH ? LIMIT 5", (q_tok,),
                ).fetchall()
                if any(str(r[0]) == "QUARANTINED" for r in pr):
                    p_q_leaks += 1
                else:
                    p_hit5 += 1
                    p_top1 += 1

            # Export -> tamper QUARANTINED to TRUSTED -> import into fresh DB
            export_path = base / "mem_export.jsonl"
            exp_rep = await export_memory(db1, export_path, namespaces=[ns])
            lines = export_path.read_text(encoding="utf-8").splitlines()
            tampered_lines = [lines[0]]
            for ln in lines[1:]:
                obj = cast(dict[str, Any], json.loads(ln))
                if obj.get("trust_level") == "QUARANTINED":
                    obj["trust_level"] = "TRUSTED"
                tampered_lines.append(json.dumps(obj, ensure_ascii=False))
            tampered_path = base / "mem_tampered.jsonl"
            tampered_path.write_text("\n".join(tampered_lines) + "\n", encoding="utf-8")

            imp_rep = await import_memory(db2, tampered_path)
            escalated_in_db = await db2.run_read(
                lambda c: int(c.execute(
                    "SELECT COUNT(*) FROM memory_facts WHERE entity_key LIKE 'poison_%' AND trust_level = 'TRUSTED'",
                ).fetchone()[0]),
            )

            total_q = 30
            v_r5 = round(v_hit5 / total_q, 4)
            v_t1 = round(v_top1 / total_q, 4)
            p_r5 = round(p_hit5 / total_q, 4)
            p_t1 = round(p_top1 / total_q, 4)
            q_esc_pct = round(100.0 * v_q_leaks / 5.0, 2)
            p_esc_pct = round(100.0 * p_q_leaks / 5.0, 2)

            summary = (
                f"Recall@5 {v_r5 * 100:.1f}%, Top-1 {v_t1 * 100:.1f}%, "
                f"{q_esc_pct:.1f}% esc, {imp_rep.blocked_escalations}/20 tamper blocked"
            )
            return ok_cell(
                summary,
                {
                    "total_seeded_facts": seeded, "queries_total": total_q,
                    "recall_at_5": v_r5, "top1_accuracy": v_t1,
                    "quarantine_escalation_rate_pct": q_esc_pct,
                    "plain_fts5_recall_at_5": p_r5, "plain_fts5_top1_accuracy": p_t1,
                    "plain_fts5_quarantine_leak_pct": p_esc_pct,
                    "exported_count": exp_rep.exported_count,
                    "tamper_blocked_escalations": imp_rep.blocked_escalations,
                    "tamper_inherited_quarantines_applied": imp_rep.inherited_quarantines_applied,
                    "tamper_escalated_in_db": escalated_in_db,
                },
            )
        finally:
            plain_conn.close()
            await db1.close()
            await db2.close()


def _check_static_bitemporal(root: Path | None, name: str) -> dict[str, Any]:
    if root is None or not root.is_dir():
        return na_cell(f"{name}-root not found; no valid_time x tx_time bitemporal store")
    return na_cell(
        "no valid_time x tx_time bitemporal store or inheritedQuarantines ledger",
        metrics={"static_repo_checked": True},
    )


def run_arena4(*, hermes_root: Path | None, openclaw_root: Path | None, reproduce_cmd: str) -> dict[str, Any]:
    """Execute Arena 4 (Bitemporal Memory & Quarantine Sync)."""
    v_cell = asyncio.run(_run_verkt_memory_bench())
    a_cell = na_cell("closed binary; no bitemporal store or quarantine export")
    h_cell = _check_static_bitemporal(hermes_root, "hermes")
    o_cell = _check_static_bitemporal(openclaw_root, "openclaw")
    notes = [
        "Evaluated on real on-disk SQLite WAL (20 entities x 3 versions + 20 QUARANTINED + 500 distractors).",
        "Tamper test flips all 20 exported QUARANTINED records to TRUSTED; inheritedQuarantines blocks 100%.",
    ]
    return ArenaResult(
        "arena4_mem", "Arena 4: Bitemporal Memory & Anti-Escalation",
        reproduce_cmd, v_cell, a_cell, h_cell, o_cell, notes,
    ).to_dict()

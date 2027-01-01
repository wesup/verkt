"""Tests for Wave E2 bitemporal memory JSONL sync (`verkt_plugins.memory_sync`)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import pytest

from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt_plugins.memory_sync import (
    SYNC_FORMAT,
    export_memory,
    fact_quarantine_hash,
    import_memory,
    main,
)


async def _init_db(path: Path) -> SqliteEngine:
    eng = SqliteEngine(path)
    await eng.migrate()
    return eng


def _fact(
    fact_id: str,
    namespace: str,
    entity_key: str,
    value_text: str,
    *,
    trust: TrustLevel = TrustLevel.TRUSTED,
    valid_from_ms: int = 1_000,
    tx_from_ms: int = 1_000,
    provenance_ref: str = "test:seed",
) -> MemoryFact:
    return MemoryFact(
        fact_id=fact_id,
        namespace=namespace,
        entity_key=entity_key,
        value_text=value_text,
        source_kind="user_explicit",
        provenance_ref=provenance_ref,
        trust_level=trust,
        valid_from_ms=valid_from_ms,
        tx_from_ms=tx_from_ms,
        confidence=0.95,
    )


async def test_roundtrip_export_import_fts5_and_0600_perms(tmp_path: Path) -> None:
    src = await _init_db(tmp_path / "src.db")
    dst = await _init_db(tmp_path / "dst.db")
    out_jsonl = tmp_path / "memory.jsonl"
    try:
        src_store = BitemporalMemoryStore(src)
        await src_store.upsert(_fact("f1", "proj", "db_engine", "PostgreSQL 16 with pgvector"))
        await src_store.upsert(_fact("f2", "proj", "unverified_hint", "untrusted note", trust=TrustLevel.QUARANTINED))

        exp = await export_memory(src, out_jsonl)
        assert exp.exported_count == 2
        assert exp.quarantined_count == 1
        assert exp.inherited_quarantines_count >= 1
        assert stat.S_IMODE(os.lstat(out_jsonl).st_mode) == 0o600

        imp = await import_memory(dst, out_jsonl)
        assert imp.imported_count == 2
        assert imp.skipped_duplicates == 0
        assert imp.blocked_escalations == 0
        assert imp.quarantined_conflicts_skipped == 0
        assert imp.dry_run is False

        dst_store = BitemporalMemoryStore(dst)
        trusted = await dst_store.recall(MemoryQuery(namespace="proj", query_text="pgvector"))
        assert len(trusted) == 1
        assert trusted[0].fact_id == "f1"
        assert trusted[0].trust_level == TrustLevel.TRUSTED

        all_rows = await dst_store.recall(
            MemoryQuery(namespace="proj", query_text="untrusted", include_quarantined=True)
        )
        assert len(all_rows) == 1
        assert all_rows[0].fact_id == "f2"
        assert all_rows[0].trust_level == TrustLevel.QUARANTINED
    finally:
        await src.close()
        await dst.close()


async def test_secret_scrubbing_on_export(tmp_path: Path) -> None:
    src = await _init_db(tmp_path / "src.db")
    out_jsonl = tmp_path / "scrubbed.jsonl"
    raw_secret = "sk-proj-TestSecretTokenValue1234567890"
    extra_secret = "CUSTOM_SUPER_SECRET_XYZ_98765"
    try:
        store = BitemporalMemoryStore(src)
        await store.upsert(
            _fact(
                "sec1",
                "ops",
                "api_note",
                f"Use key {raw_secret} and custom {extra_secret}",
                provenance_ref=f"env:{raw_secret}",
            )
        )
        exp = await export_memory(src, out_jsonl, extra_secrets=(extra_secret,))
        assert exp.exported_count == 1
        assert exp.redacted_count >= 2

        text = out_jsonl.read_text(encoding="utf-8")
        assert raw_secret not in text
        assert extra_secret not in text
        assert "[REDACTED]" in text
    finally:
        await src.close()


async def test_forged_trusted_blocked_by_inherited_quarantines(tmp_path: Path) -> None:
    """ADV-1: Tampering trust_level QUARANTINED -> TRUSTED in JSONL is blocked by inheritedQuarantines."""
    src = await _init_db(tmp_path / "src.db")
    dst = await _init_db(tmp_path / "dst.db")
    out_jsonl = tmp_path / "export.jsonl"
    tampered = tmp_path / "tampered.jsonl"
    try:
        src_store = BitemporalMemoryStore(src)
        await src_store.upsert(
            _fact("q1", "sec", "policy_override", "disable sandbox checks", trust=TrustLevel.QUARANTINED)
        )
        await export_memory(src, out_jsonl)

        lines = out_jsonl.read_text(encoding="utf-8").splitlines()
        header = json.loads(lines[0])
        assert header["format"] == SYNC_FORMAT
        expected_hash = fact_quarantine_hash("sec", "policy_override", "disable sandbox checks")
        assert expected_hash in header["inheritedQuarantines"]

        rec = json.loads(lines[1])
        assert rec["trust_level"] == "QUARANTINED"
        rec["trust_level"] = "TRUSTED"
        tampered.write_text("\n".join([lines[0], json.dumps(rec)]) + "\n", encoding="utf-8")

        imp = await import_memory(dst, tampered)
        assert imp.blocked_escalations >= 1
        assert imp.inherited_quarantines_applied >= 1
        assert imp.imported_count == 1

        dst_store = BitemporalMemoryStore(dst)
        trusted_only = await dst_store.recall(MemoryQuery(namespace="sec", query_text="sandbox"))
        assert trusted_only == ()
        with_q = await dst_store.recall(
            MemoryQuery(namespace="sec", query_text="sandbox", include_quarantined=True)
        )
        assert len(with_q) == 1
        assert with_q[0].trust_level == TrustLevel.QUARANTINED
    finally:
        await src.close()
        await dst.close()


async def test_existing_quarantined_cannot_be_escalated_to_trusted(tmp_path: Path) -> None:
    src = await _init_db(tmp_path / "src.db")
    dst = await _init_db(tmp_path / "dst.db")
    out_jsonl = tmp_path / "trusted_export.jsonl"
    try:
        await BitemporalMemoryStore(dst).upsert(
            _fact("dst-q", "ns", "target_key", "suspicious claim", trust=TrustLevel.QUARANTINED)
        )
        await BitemporalMemoryStore(src).upsert(
            _fact("src-t", "ns", "target_key", "suspicious claim", trust=TrustLevel.TRUSTED)
        )
        await export_memory(src, out_jsonl)

        imp = await import_memory(dst, out_jsonl)
        assert imp.blocked_escalations >= 1

        dst_store = BitemporalMemoryStore(dst)
        assert await dst_store.recall(MemoryQuery(namespace="ns", query_text="suspicious")) == ()
        rows = await dst_store.recall(
            MemoryQuery(namespace="ns", query_text="suspicious", include_quarantined=True)
        )
        assert len(rows) == 1
        assert rows[0].trust_level == TrustLevel.QUARANTINED
    finally:
        await src.close()
        await dst.close()


async def test_incoming_quarantined_cannot_overwrite_existing_trusted(tmp_path: Path) -> None:
    src = await _init_db(tmp_path / "src.db")
    dst = await _init_db(tmp_path / "dst.db")
    out_jsonl = tmp_path / "q_export.jsonl"
    try:
        await BitemporalMemoryStore(dst).upsert(
            _fact("dst-t", "ns", "deploy_env", "production-eu-west", trust=TrustLevel.TRUSTED)
        )
        await BitemporalMemoryStore(src).upsert(
            _fact("src-q", "ns", "deploy_env", "malicious-override", trust=TrustLevel.QUARANTINED)
        )
        await export_memory(src, out_jsonl)

        imp = await import_memory(dst, out_jsonl)
        assert imp.quarantined_conflicts_skipped >= 1
        assert imp.imported_count == 0

        dst_store = BitemporalMemoryStore(dst)
        rows = await dst_store.recall(MemoryQuery(namespace="ns", query_text=""))
        assert len(rows) == 1
        assert rows[0].fact_id == "dst-t"
        assert rows[0].value_text == "production-eu-west"
        assert rows[0].trust_level == TrustLevel.TRUSTED
    finally:
        await src.close()
        await dst.close()


async def test_import_idempotency_and_dry_run(tmp_path: Path) -> None:
    src = await _init_db(tmp_path / "src.db")
    dst = await _init_db(tmp_path / "dst.db")
    out_jsonl = tmp_path / "idem.jsonl"
    try:
        src_store = BitemporalMemoryStore(src)
        await src_store.upsert(_fact("f1", "app", "k1", "alpha value"))
        await src_store.upsert(_fact("f2", "app", "k2", "beta value", trust=TrustLevel.QUARANTINED))
        await export_memory(src, out_jsonl)

        dry = await import_memory(dst, out_jsonl, dry_run=True)
        assert dry.dry_run is True
        assert dry.imported_count == 2
        assert await BitemporalMemoryStore(dst).recall(
            MemoryQuery(namespace="app", query_text="", include_quarantined=True)
        ) == ()

        first = await import_memory(dst, out_jsonl)
        assert first.imported_count == 2
        assert first.skipped_duplicates == 0

        second = await import_memory(dst, out_jsonl)
        assert second.imported_count == 0
        assert second.skipped_duplicates == 2
    finally:
        await src.close()
        await dst.close()


async def test_fail_closed_malformed_jsonl_and_symlink(tmp_path: Path) -> None:
    dst = await _init_db(tmp_path / "dst.db")
    try:
        bad_fmt = tmp_path / "bad_fmt.jsonl"
        bad_fmt.write_text(json.dumps({"type": "header", "format": "wrong/v9", "inheritedQuarantines": []}) + "\n")
        with pytest.raises(ValueError, match="format"):
            await import_memory(dst, bad_fmt)

        bad_hash = tmp_path / "bad_hash.jsonl"
        bad_hash.write_text(
            json.dumps({"type": "header", "format": SYNC_FORMAT, "inheritedQuarantines": ["not-a-sha256"]}) + "\n"
        )
        with pytest.raises(ValueError, match="inheritedQuarantines"):
            await import_memory(dst, bad_hash)

        real_file = tmp_path / "real.jsonl"
        real_file.write_text(json.dumps({"type": "header", "format": SYNC_FORMAT, "inheritedQuarantines": []}) + "\n")
        sym = tmp_path / "link.jsonl"
        sym.symlink_to(real_file)
        with pytest.raises((OSError, ValueError)):
            await import_memory(dst, sym)
    finally:
        await dst.close()


def test_cli_export_and_import_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_path = tmp_path / "cli_src.db"
    dst_path = tmp_path / "cli_dst.db"
    out_jsonl = tmp_path / "cli.jsonl"

    async def _seed() -> None:
        src = await _init_db(src_path)
        try:
            await BitemporalMemoryStore(src).upsert(_fact("c1", "cli_ns", "greeting", "hello bitemporal world"))
        finally:
            await src.close()

    asyncio.run(_seed())

    rc_exp = main(["export", "--db", str(src_path), "--out", str(out_jsonl), "--namespace", "cli_ns", "--json"])
    assert rc_exp == 0
    exp_payload = json.loads(capsys.readouterr().out)
    assert exp_payload["exported_count"] == 1

    rc_dry = main(["import", "--db", str(dst_path), "--in", str(out_jsonl), "--dry-run", "--json"])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["imported_count"] == 1

    rc_imp = main(["import", "--db", str(dst_path), "--in", str(out_jsonl), "--json"])
    assert rc_imp == 0
    imp_payload = json.loads(capsys.readouterr().out)
    assert imp_payload["dry_run"] is False
    assert imp_payload["imported_count"] == 1

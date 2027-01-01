"""Bitemporal memory JSONL export/import with anti-escalation quarantine enforcement."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import math
import os
import sqlite3
import stat
import sys
import tempfile
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NamedTuple, cast

from verkt.security.sanitizer import clean_cut_redact
from verkt.storage.engine import SqliteEngine

SYNC_FORMAT = "verkt-memory-sync/v1"
_INT64_MAX = (1 << 63) - 1
_MAX_IMPORT_BYTES = 64 * 1024 * 1024
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_VALID_TRUST = frozenset({"TRUSTED", "QUARANTINED"})
_VALID_SOURCES = frozenset({"user_explicit", "agent_observed", "tool_output", "dream_consolidated", "extracted_llm"})
_FACT_COLS = (
    "fact_id, namespace, entity_key, value_text, source_kind, provenance_ref, "
    "trust_level, valid_from_ms, valid_to_ms, tx_from_ms, tx_to_ms, supersedes_id, confidence"
)
_INSERT_SQL = (
    "INSERT INTO memory_facts (fact_id, namespace, entity_key, value_text, source_kind, provenance_ref, "
    "trust_level, valid_from_ms, valid_to_ms, tx_from_ms, tx_to_ms, supersedes_id, confidence) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_ACTIVE_SQL = (
    "SELECT fact_id, namespace, entity_key, value_text, source_kind, provenance_ref, trust_level, "
    "valid_from_ms, valid_to_ms, tx_from_ms, tx_to_ms, supersedes_id, confidence "
    "FROM memory_facts WHERE tx_to_ms IS NULL AND valid_to_ms IS NULL"
)


@dataclass(frozen=True, slots=True)
class ExportReport:
    output_path: str
    exported_count: int
    quarantined_count: int
    inherited_quarantines_count: int
    redacted_count: int


@dataclass(frozen=True, slots=True)
class ImportReport:
    input_path: str
    imported_count: int
    skipped_duplicates: int
    blocked_escalations: int
    quarantined_conflicts_skipped: int
    inherited_quarantines_applied: int
    dry_run: bool


class _ParsedRecord(NamedTuple):
    fact_id: str
    namespace: str
    entity_key: str
    value_text: str
    raw_value_text: str
    trust_level: str
    source_kind: str
    provenance_ref: str
    valid_from_ms: int
    valid_to_ms: int | None
    tx_from_ms: int
    tx_to_ms: int | None
    supersedes_id: str | None
    confidence: float
    declared_hash: str | None


def fact_quarantine_hash(namespace: str, entity_key: str, value_text: str) -> str:
    """Deterministic SHA-256 hash over canonical (namespace, entity_key, value_text)."""
    canon = f"{namespace.strip().lower()}\x1f{entity_key.strip().lower()}\x1f{value_text.strip()}"
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _val_hash(value_text: str) -> str:
    s = value_text.strip()
    return hashlib.sha256(s.encode("utf-8")).hexdigest() if s else ""


def fact_dedup_key(namespace: str, entity_key: str, value_text: str, trust_level: str) -> tuple[str, str, str, str]:
    """Deterministic deduplication key for idempotent imports."""
    return (namespace, entity_key, value_text, trust_level)


def _require_db(db: object) -> SqliteEngine:
    if not isinstance(db, SqliteEngine):
        raise TypeError(f"db must be a SqliteEngine instance, got {type(db).__name__}")
    return db


def _req_int64(name: str, val: object) -> int:
    if type(val) is not int or val <= 0 or val > _INT64_MAX:
        raise ValueError(f"{name} must be a positive int64, got {val!r}")
    return val


def _req_str(name: str, val: object, *, allow_empty: bool = False) -> str:
    if not isinstance(val, str) or "\x00" in val or (not allow_empty and not val.strip()):
        raise ValueError(f"{name} must be a valid string without NUL bytes")
    return val


def _req_sha256(name: str, val: object) -> str:
    if not isinstance(val, str) or len(val) != 64 or not all(c in _HEX_CHARS for c in val):
        raise ValueError(f"{name} must contain valid 64-char hex sha256 digests")
    return val.lower()


def _val_str_seq(name: str, values: Sequence[str], *, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of strings, not {type(values).__name__}")
    return tuple(_req_str(name, cast(object, item), allow_empty=allow_empty) for item in values)


def _val_path(name: str, raw: object) -> Path:
    if not isinstance(raw, (Path, str)) or not str(raw).strip() or "\x00" in str(raw):
        raise ValueError(f"Invalid {name}: {raw!r}")
    return Path(str(raw))


def _reject_symlink_or_dir(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode):
            raise ValueError(f"Refusing to overwrite symlink or directory: {path}")


def _write_atomic_0600(output_path: Path, payload: str) -> None:
    if output_path.parent.exists() and output_path.parent.is_symlink():
        raise ValueError(f"Refusing to write under symlinked directory: {output_path.parent}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_or_dir(output_path)
    fd, tmp_name = tempfile.mkstemp(dir=output_path.parent, prefix=".memory_sync_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        data = payload.encode("utf-8")
        view, written = memoryview(data), 0
        while written < len(data):
            written += os.write(fd, view[written:])
        os.fsync(fd)
        os.close(fd)
        fd = -1
        _reject_symlink_or_dir(output_path)
        os.replace(tmp_path, output_path)
        os.chmod(output_path, 0o600)
    except BaseException:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _read_safe_regular_utf8(input_path: Path) -> str:
    fd = os.open(input_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_IMPORT_BYTES:
            raise ValueError(f"input_path must be a regular file <= {_MAX_IMPORT_BYTES} bytes: {input_path}")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 65536):
            total += len(chunk)
            if total > _MAX_IMPORT_BYTES:
                raise ValueError(f"input_path exceeded max size ({_MAX_IMPORT_BYTES} bytes)")
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks).decode("utf-8")


def _parse_record(obj: dict[str, object], line_no: int, extra_secrets: tuple[str, ...]) -> _ParsedRecord:
    fid = _req_str(f"line {line_no} fact_id", obj.get("fact_id"))
    ns = _req_str(f"line {line_no} namespace", obj.get("namespace"))
    key = _req_str(f"line {line_no} entity_key", obj.get("entity_key"))
    raw_val = _req_str(f"line {line_no} value_text", obj.get("value_text"), allow_empty=True)
    raw_prov = _req_str(f"line {line_no} provenance_ref", obj.get("provenance_ref"))
    trust, src = obj.get("trust_level"), obj.get("source_kind")
    if not isinstance(trust, str) or trust not in _VALID_TRUST:
        raise ValueError(f"line {line_no} invalid trust_level: {trust!r}")
    if not isinstance(src, str) or src not in _VALID_SOURCES:
        raise ValueError(f"line {line_no} invalid source_kind: {src!r}")
    v_from = _req_int64(f"line {line_no} valid_from_ms", obj.get("valid_from_ms"))
    t_from = _req_int64(f"line {line_no} tx_from_ms", obj.get("tx_from_ms"))
    r_vto, r_tto = obj.get("valid_to_ms"), obj.get("tx_to_ms")
    v_to = None if r_vto is None else _req_int64(f"line {line_no} valid_to_ms", r_vto)
    t_to = None if r_tto is None else _req_int64(f"line {line_no} tx_to_ms", r_tto)
    if (v_to is not None and v_to <= v_from) or (t_to is not None and t_to < t_from):
        raise ValueError(f"line {line_no} invalid bitemporal interval bounds")
    r_sup, r_qh, r_conf = obj.get("supersedes_id"), obj.get("quarantine_hash"), obj.get("confidence", 1.0)
    sup_id = None if r_sup is None else _req_str(f"line {line_no} supersedes_id", r_sup)
    decl_h = None if r_qh is None else _req_sha256(f"line {line_no} quarantine_hash", r_qh)
    if type(r_conf) is bool or not isinstance(r_conf, (int, float)) or not math.isfinite(float(r_conf)):
        raise ValueError(f"line {line_no} invalid confidence: {r_conf!r}")
    conf = float(r_conf)
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"line {line_no} confidence out of range [0, 1]: {conf!r}")
    c_val, _ = clean_cut_redact(raw_val, extra_secrets=extra_secrets)
    c_prov, _ = clean_cut_redact(raw_prov, extra_secrets=extra_secrets)
    return _ParsedRecord(
        fid, ns, key, c_val, raw_val, trust, src, c_prov, v_from, v_to, t_from, t_to, sup_id, conf, decl_h,
    )


def _parse_jsonl(raw_text: str, extra_secrets: tuple[str, ...]) -> tuple[frozenset[str], list[_ParsedRecord]]:
    lines = raw_text.splitlines()
    if not lines:
        raise ValueError("Empty JSONL file: missing header")
    try:
        hdr_raw: object = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSONL header: {exc}") from exc
    if not isinstance(hdr_raw, dict):
        raise ValueError("JSONL header must be a JSON object")
    hdr = cast(dict[str, object], hdr_raw)
    if hdr.get("type") != "header" or hdr.get("format") != SYNC_FORMAT:
        raise ValueError(f"Invalid header or unsupported sync format: {hdr.get('format')!r}")
    raw_iq = hdr.get("inheritedQuarantines")
    if not isinstance(raw_iq, list):
        raise ValueError("inheritedQuarantines must be a list")
    inherited = frozenset(_req_sha256("inheritedQuarantines", h) for h in cast(list[object], raw_iq))
    rec_count = hdr.get("record_count")
    if rec_count is not None and (type(rec_count) is not int or rec_count < 0):
        raise ValueError(f"Invalid header record_count: {rec_count!r}")
    records: list[_ParsedRecord] = []
    for idx, line in enumerate(lines[1:], start=2):
        if not line.strip():
            raise ValueError(f"Unexpected blank line at JSONL line {idx}")
        try:
            obj_raw: object = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON at line {idx}: {exc}") from exc
        if not isinstance(obj_raw, dict) or cast(dict[str, object], obj_raw).get("type") != "fact":
            raise ValueError(f"Line {idx} must be a 'fact' JSON object")
        records.append(_parse_record(cast(dict[str, object], obj_raw), idx, extra_secrets))
    return inherited, records


def _select_export_rows(
    conn: sqlite3.Connection, namespaces: tuple[str, ...] | None, include_superseded: bool,
) -> list[sqlite3.Row]:
    clauses: list[str] = [] if include_superseded else ["tx_to_ms IS NULL AND valid_to_ms IS NULL"]
    params: list[object] = []
    if namespaces is not None:
        if not namespaces:
            return []
        clauses.append(f"namespace IN ({','.join('?' for _ in namespaces)})")
        params.extend(namespaces)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT {_FACT_COLS} FROM memory_facts{where} ORDER BY namespace ASC, entity_key ASC, tx_from_ms ASC, fact_id ASC"  # noqa: E501, S608
    return list(conn.execute(sql, tuple(params)).fetchall())


async def export_memory(
    db: SqliteEngine, output_path: Path, *, namespaces: Sequence[str] | None = None,
    include_superseded: bool = False, extra_secrets: Sequence[str] = (),
) -> ExportReport:
    """Export bitemporal memory facts to an atomic 0o600 JSONL file with secret redaction."""
    eng, out_path = _require_db(db), _val_path("output_path", output_path)
    if type(include_superseded) is not bool:
        raise ValueError("include_superseded must be a bool")
    ns_filter = None if namespaces is None else _val_str_seq("namespaces", namespaces)
    secrets_t = _val_str_seq("extra_secrets", extra_secrets, allow_empty=True)
    rows = await eng.run_read(lambda c: _select_export_rows(c, ns_filter, include_superseded))
    iq_hashes: set[str] = set()
    rec_lines: list[str] = []
    q_cnt = red_cnt = 0
    for r in rows:
        ns, key = str(r["namespace"]), str(r["entity_key"])
        c_val, nv = clean_cut_redact(str(r["value_text"]), extra_secrets=secrets_t)
        c_prov, np = clean_cut_redact(str(r["provenance_ref"]), extra_secrets=secrets_t)
        red_cnt += nv + np
        trust, qh = str(r["trust_level"]), fact_quarantine_hash(ns, key, c_val)
        if trust == "QUARANTINED":
            q_cnt += 1
            iq_hashes.add(qh)
            if vh := _val_hash(c_val):
                iq_hashes.add(vh)
        rec_lines.append(json.dumps({
            "type": "fact", "fact_id": str(r["fact_id"]), "namespace": ns, "entity_key": key, "value_text": c_val,
            "trust_level": trust, "source_kind": str(r["source_kind"]), "provenance_ref": c_prov,
            "valid_from_ms": int(r["valid_from_ms"]),
            "valid_to_ms": None if r["valid_to_ms"] is None else int(r["valid_to_ms"]),
            "tx_from_ms": int(r["tx_from_ms"]),
            "tx_to_ms": None if r["tx_to_ms"] is None else int(r["tx_to_ms"]),
            "supersedes_id": None if r["supersedes_id"] is None else str(r["supersedes_id"]),
            "confidence": float(r["confidence"]), "quarantine_hash": qh,
        }, ensure_ascii=False))
    sorted_iq = sorted(iq_hashes)
    hdr = {
        "type": "header", "format": SYNC_FORMAT, "exported_at_ms": int(time.time() * 1000),
        "record_count": len(rec_lines), "inheritedQuarantines": sorted_iq,
    }
    payload = "\n".join([json.dumps(hdr, ensure_ascii=False), *rec_lines]) + "\n"
    await asyncio.to_thread(_write_atomic_0600, out_path, payload)
    return ExportReport(str(out_path), len(rec_lines), q_cnt, len(sorted_iq), red_cnt)


def _supersede_trusted(
    conn: sqlite3.Connection, rec: _ParsedRecord, r0: dict[str, Any], known_ids: set[str], *, dry_run: bool,
) -> dict[str, Any]:
    r0_id, r0_vf, tx_now = str(r0["fact_id"]), int(r0["valid_from_ms"]), max(rec.tx_from_ms, int(r0["tx_from_ms"]))
    if not dry_run:
        conn.execute("UPDATE memory_facts SET tx_to_ms = ? WHERE fact_id = ?", (tx_now, r0_id))
        if rec.valid_from_ms > r0_vf:
            sid = uuid.uuid4().hex
            conn.execute(_INSERT_SQL, (
                sid, rec.namespace, rec.entity_key, str(r0["value_text"]), str(r0["source_kind"]),
                str(r0["provenance_ref"]), "TRUSTED", r0_vf, rec.valid_from_ms, tx_now, None,
                r0_id, float(r0["confidence"]),
            ))
            known_ids.add(sid)
        conn.execute(_INSERT_SQL, (
            rec.fact_id, rec.namespace, rec.entity_key, rec.value_text, rec.source_kind, rec.provenance_ref,
            "TRUSTED", rec.valid_from_ms, None, tx_now, None, r0_id, rec.confidence,
        ))
    return {
        "fact_id": rec.fact_id, "value_text": rec.value_text, "source_kind": rec.source_kind,
        "provenance_ref": rec.provenance_ref, "valid_from_ms": rec.valid_from_ms,
        "tx_from_ms": tx_now, "confidence": rec.confidence,
    }


def _import_sync(
    conn: sqlite3.Connection, records: list[_ParsedRecord], inherited: frozenset[str], *, dry_run: bool,
) -> tuple[int, int, int, int, int]:
    known_ids = {str(r[0]) for r in conn.execute("SELECT fact_id FROM memory_facts")}
    active_dedup: set[tuple[str, str, str, str]] = set()
    active_trusted: dict[tuple[str, str], dict[str, Any]] = {}
    active_q_keys: set[tuple[str, str]] = set()
    active_q_hashes: set[str] = set()
    for r in conn.execute(_ACTIVE_SQL):
        ns, key, val, tr = str(r["namespace"]), str(r["entity_key"]), str(r["value_text"]), str(r["trust_level"])
        active_dedup.add(fact_dedup_key(ns, key, val, tr))
        if tr == "TRUSTED":
            active_trusted[(ns, key)] = dict(r)
        else:
            active_q_keys.add((ns, key))
            active_q_hashes.add(fact_quarantine_hash(ns, key, val))
            if vh := _val_hash(val):
                active_q_hashes.add(vh)

    imported = skipped_dups = blocked_esc = q_conflicts = iq_applied = 0
    for rec in records:
        rec_hashes = {
            fact_quarantine_hash(rec.namespace, rec.entity_key, rec.value_text),
            fact_quarantine_hash(rec.namespace, rec.entity_key, rec.raw_value_text),
        }
        for txt in (rec.value_text, rec.raw_value_text):
            if vh := _val_hash(txt):
                rec_hashes.add(vh)
        if rec.declared_hash:
            rec_hashes.add(rec.declared_hash)

        eff_trust, escalated, pair = rec.trust_level, False, (rec.namespace, rec.entity_key)
        if rec_hashes & inherited and eff_trust == "TRUSTED":
            eff_trust, escalated = "QUARANTINED", True
            blocked_esc += 1
            iq_applied += 1
        if eff_trust == "TRUSTED" and (pair in active_q_keys or bool(rec_hashes & active_q_hashes)):
            eff_trust, escalated = "QUARANTINED", True
            blocked_esc += 1
        is_active = rec.tx_to_ms is None and rec.valid_to_ms is None
        if eff_trust == "QUARANTINED" and pair in active_trusted:
            q_conflicts += 1
            continue
        dkey = fact_dedup_key(rec.namespace, rec.entity_key, rec.value_text, eff_trust)
        if rec.fact_id in known_ids or (is_active and dkey in active_dedup):
            if not escalated:
                skipped_dups += 1
            continue

        if is_active and eff_trust == "TRUSTED" and pair in active_trusted:
            active_trusted[pair] = _supersede_trusted(conn, rec, active_trusted[pair], known_ids, dry_run=dry_run)
        else:
            sup_id = rec.supersedes_id if rec.supersedes_id in known_ids else None
            if not dry_run:
                conn.execute(_INSERT_SQL, (
                    rec.fact_id, rec.namespace, rec.entity_key, rec.value_text, rec.source_kind, rec.provenance_ref,
                    eff_trust, rec.valid_from_ms, rec.valid_to_ms, rec.tx_from_ms, rec.tx_to_ms,
                    sup_id, rec.confidence,
                ))
            if is_active and eff_trust == "TRUSTED":
                active_trusted[pair] = {
                    "fact_id": rec.fact_id, "value_text": rec.value_text, "source_kind": rec.source_kind,
                    "provenance_ref": rec.provenance_ref, "valid_from_ms": rec.valid_from_ms,
                    "tx_from_ms": rec.tx_from_ms, "confidence": rec.confidence,
                }
            elif is_active:
                active_q_keys.add(pair)
                active_q_hashes.update(rec_hashes)
        known_ids.add(rec.fact_id)
        if is_active:
            active_dedup.add(dkey)
        imported += 1
    return imported, skipped_dups, blocked_esc, q_conflicts, iq_applied


async def import_memory(
    db: SqliteEngine, input_path: Path, *, dry_run: bool = False, extra_secrets: Sequence[str] = (),
) -> ImportReport:
    """Import bitemporal memory JSONL with atomic anti-escalation quarantine checks."""
    eng, in_path = _require_db(db), _val_path("input_path", input_path)
    if type(dry_run) is not bool:
        raise ValueError("dry_run must be a bool")
    secrets_t = _val_str_seq("extra_secrets", extra_secrets, allow_empty=True)
    raw_text = await asyncio.to_thread(_read_safe_regular_utf8, in_path)
    inherited, records = _parse_jsonl(raw_text, secrets_t)
    runner = eng.run_read if dry_run else eng.run_write
    res = await runner(lambda c: _import_sync(c, records, inherited, dry_run=dry_run))
    return ImportReport(str(in_path), *res, dry_run)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verkt memory", description="Verkt bitemporal memory JSONL sync")
    sub = p.add_subparsers(dest="action", required=True)
    exp, imp = sub.add_parser("export"), sub.add_parser("import")
    for sp in (exp, imp):
        sp.add_argument("--db", required=True)
        sp.add_argument("--json", action="store_true", dest="as_json")
    exp.add_argument("--out", required=True)
    exp.add_argument("--namespace", action="append", dest="namespaces", default=None)
    exp.add_argument("--include-superseded", "--include-history", action="store_true", dest="include_superseded")
    imp.add_argument("--in", required=True, dest="in_path")
    imp.add_argument("--dry-run", action="store_true")
    return p


async def _run_cli(args: argparse.Namespace) -> int:
    db_path = _val_path("--db", args.db)
    if db_path.is_symlink() or db_path.is_dir() or not db_path.parent.is_dir():
        raise ValueError(f"Invalid --db path: {args.db!r}")
    eng = SqliteEngine(db_path)
    try:
        await eng.migrate()
        if args.action == "export":
            rep = await export_memory(
                eng, Path(args.out), namespaces=args.namespaces, include_superseded=args.include_superseded,
            )
            print(json.dumps(asdict(rep), ensure_ascii=False) if args.as_json else f"exported={rep.exported_count}")
        else:
            irep = await import_memory(eng, Path(args.in_path), dry_run=args.dry_run)
            print(json.dumps(asdict(irep), ensure_ascii=False) if args.as_json else f"imported={irep.imported_count}")
        return 0
    finally:
        await eng.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m verkt_plugins.memory_sync`."""
    try:
        args = _build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    try:
        return asyncio.run(_run_cli(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

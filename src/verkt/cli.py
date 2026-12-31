"""Minimal stdlib-only Verkt CLI with lazy subcommand imports (<120ms cold start)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import verkt


def _check_db(raw: str) -> Path:
    p = Path(raw)
    if not raw.strip() or "\x00" in raw or p.is_symlink() or p.is_dir() or not p.parent.is_dir():
        raise ValueError(f"Invalid --db path: {raw}")
    return p


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verkt", description="Verkt sovereign AI agent harness CLI")
    p.add_argument("--version", action="store_true", help="Print version and exit")
    sub = p.add_subparsers(dest="cmd")
    msub = sub.add_parser("memory").add_subparsers(dest="mem_cmd", required=True)
    rec, drm, rb = msub.add_parser("recall"), msub.add_parser("dream"), msub.add_parser("rollback")
    aud, srv = sub.add_parser("audit"), sub.add_parser("serve")
    for sp in (rec, drm, rb, aud):
        sp.add_argument("--db", required=True)
    for sp in (rec, drm):
        sp.add_argument("--namespace", required=True)
    rec.add_argument("--query", default="")
    rec.add_argument("--limit", type=int, default=8)
    rec.add_argument("--as-of-valid", type=int, default=None)
    rec.add_argument("--as-of-tx", type=int, default=None)
    rec.add_argument("--include-quarantined", action="store_true")
    rb.add_argument("--dream-id", required=True)
    aud.add_argument("--limit", type=int, default=50)
    srv.add_argument("--socket", required=True)
    srv.add_argument("--db", default=None)
    return p


async def _dispatch(a: argparse.Namespace) -> None:
    import signal
    import time
    from dataclasses import asdict

    from verkt.storage import SqliteEngine, SqliteSecurityAuditStore

    eng = SqliteEngine(_check_db(a.db)) if a.db else None
    try:
        if eng is not None:
            await eng.migrate()
        if a.cmd == "serve":
            from verkt.rpc import RpcHost

            host = RpcHost(Path(a.socket), audit=SqliteSecurityAuditStore(eng) if eng else None)
            stop = asyncio.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                asyncio.get_running_loop().add_signal_handler(sig, stop.set)
            try:
                await host.start()
                await stop.wait()
            finally:
                await host.stop()
            return
        assert eng is not None
        if a.cmd == "audit":
            if a.limit <= 0 or a.limit > 1000:
                raise ValueError(f"limit must be in 1..1000, got {a.limit}")
            out: object = await SqliteSecurityAuditStore(eng).list_recent(limit=a.limit)
        else:
            from verkt.domain import MemoryQuery
            from verkt.memory import BitemporalMemoryStore, DreamConsolidator

            if a.mem_cmd == "recall":
                q = MemoryQuery(a.namespace, a.query, a.as_of_valid, a.as_of_tx, a.include_quarantined, a.limit)
                out = [asdict(f) for f in await BitemporalMemoryStore(eng).recall(q)]
            elif a.mem_cmd == "dream":
                out = asdict(await DreamConsolidator(eng).consolidate(a.namespace, now_ms=int(time.time() * 1000)))
            elif a.mem_cmd == "rollback":
                await DreamConsolidator(eng).rollback(a.dream_id, now_ms=int(time.time() * 1000))
                out = {"rolled_back": a.dream_id}
            else:
                raise ValueError("Missing memory subcommand (recall|dream|rollback)")
        print(json.dumps(out, ensure_ascii=False))
    finally:
        if eng is not None:
            await eng.close()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    if args.version:
        print(f"verkt {verkt.__version__}")
        return 0
    if not args.cmd:
        parser.print_usage(sys.stderr)
        return 2
    try:
        asyncio.run(_dispatch(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

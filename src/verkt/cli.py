"""Minimal stdlib-only Verkt CLI with lazy subcommand imports (<120ms cold start)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import verkt

_DELEGATES = {"run": "runner", "mcp": "mcp_server", "harvest": "self_learning", "gc": "gc_maintenance",
              "memory:export": "memory_sync", "memory:import": "memory_sync"}


def _check_path(raw: str, *, want_dir: bool = False) -> Path:
    p = Path(raw)
    bad = (not p.is_dir()) if want_dir else (p.is_dir() or not p.parent.is_dir())
    if not raw.strip() or "\x00" in raw or p.is_symlink() or bad:
        raise ValueError(f"Invalid path: {raw}")
    return p


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="verkt", description="Verkt sovereign AI agent harness CLI")
    p.add_argument("--version", action="store_true", help="Print version and exit")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("run", help="Run agent task via API or subscription CLI")
    sub.add_parser("mcp", help="Run stdio MCP exoskeleton server")
    gt, msub = sub.add_parser("gate"), sub.add_parser("memory").add_subparsers(dest="mem_cmd", required=True)
    rec, drm, rb = msub.add_parser("recall"), msub.add_parser("dream"), msub.add_parser("rollback")
    aud, srv = sub.add_parser("audit"), sub.add_parser("serve")
    reqs = ((rec, "--db"), (drm, "--db"), (rb, "--db"), (aud, "--db"), (rec, "--namespace"), (drm, "--namespace"))
    for sp, opt in (*reqs, (gt, "--worktree"), (rb, "--dream-id"), (srv, "--socket")):
        sp.add_argument(opt, required=True)
    for sp, opt, val in ((gt, "--base", "HEAD"), (rec, "--query", ""), (srv, "--db", None)):
        sp.add_argument(opt, default=val)
    for s, o, d in ((rec, "--limit", 8), (rec, "--as-of-valid", None), (rec, "--as-of-tx", None), (aud, "--limit", 50)):
        s.add_argument(o, type=int, default=d)
    rec.add_argument("--include-quarantined", action="store_true")
    return p


async def _dispatch(a: argparse.Namespace) -> int:
    if a.cmd == "gate":
        from verkt.aci.stop_gate import AstStopGate

        ok, violations = AstStopGate().verify_worktree(str(_check_path(a.worktree, want_dir=True)), base_ref=a.base)
        print(json.dumps({"passed": ok, "violations": list(violations)}, ensure_ascii=False))
        return 0 if ok else 1

    import signal
    import time
    from dataclasses import asdict

    from verkt.storage import SqliteEngine, SqliteSecurityAuditStore

    eng = SqliteEngine(_check_path(a.db)) if a.db else None
    try:
        if eng:
            await eng.migrate()
        if a.cmd == "serve":
            from verkt.rpc import RpcHost

            host, stop = RpcHost(Path(a.socket), audit=SqliteSecurityAuditStore(eng) if eng else None), asyncio.Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                asyncio.get_running_loop().add_signal_handler(sig, stop.set)
            try:
                await host.start()
                await stop.wait()
            finally:
                await host.stop()
        elif eng is not None and a.cmd == "audit":
            if not 1 <= a.limit <= 1000:
                raise ValueError(f"limit must be in 1..1000, got {a.limit}")
            print(json.dumps(await SqliteSecurityAuditStore(eng).list_recent(limit=a.limit), ensure_ascii=False))
        elif eng is not None:
            from verkt.domain import MemoryQuery
            from verkt.memory import BitemporalMemoryStore, DreamConsolidator

            if a.mem_cmd == "recall":
                q = MemoryQuery(a.namespace, a.query, a.as_of_valid, a.as_of_tx, a.include_quarantined, a.limit)
                out: object = [asdict(f) for f in await BitemporalMemoryStore(eng).recall(q)]
            elif a.mem_cmd == "dream":
                out = asdict(await DreamConsolidator(eng).consolidate(a.namespace, now_ms=int(time.time() * 1000)))
            else:
                await DreamConsolidator(eng).rollback(a.dream_id, now_ms=int(time.time() * 1000))
                out = {"rolled_back": a.dream_id}
            print(json.dumps(out, ensure_ascii=False))
        return 0
    finally:
        if eng:
            await eng.close()


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    if raw and (mod := _DELEGATES.get(":".join(raw[:2])) or _DELEGATES.get(raw[0])):
        import subprocess

        return subprocess.run([sys.executable, "-m", f"verkt_plugins.{mod}", *raw[1:]], check=False).returncode
    parser = _build_parser()
    try:
        args = parser.parse_args(raw)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    if args.version or not args.cmd:
        print(f"verkt {verkt.__version__}") if args.version else parser.print_usage(sys.stderr)
        return 0 if args.version else 2
    try:
        return asyncio.run(_dispatch(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

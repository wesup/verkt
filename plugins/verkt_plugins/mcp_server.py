"""Pure-stdlib stdio JSON-RPC 2.0 MCP server for Verkt memory and AST stop-gate."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO, Literal, NoReturn, cast

from verkt import __version__
from verkt.aci.stop_gate import AstStopGate
from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel, VerktError
from verkt.domain.security import norm_path
from verkt.memory.dream import DreamConsolidator
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteSecurityAuditStore

PROTOCOL_VERSION = "2024-11-05"
MAX_LINE_BYTES = 1_048_576
_BASE_REF_RE = re.compile(r"^[A-Za-z0-9._/@~^{}-]+$")
_SOURCE_KINDS: frozenset[str] = frozenset({
    "user_explicit", "agent_observed", "tool_output", "dream_consolidated", "extracted_llm",
})
SourceKind = Literal["user_explicit", "agent_observed", "tool_output", "dream_consolidated", "extracted_llm"]


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _reject_nan_inf(tok: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _now_ms() -> int:
    return max(1, int(time.time() * 1000))


def _req_str(args: dict[str, Any], key: str, *, allow_empty: bool = False, default: str | None = None) -> str:
    raw = args.get(key, default)
    if not isinstance(raw, str) or "\x00" in raw:
        raise _RpcError(-32602, f"Parameter {key!r} must be a string without NUL bytes")
    if not allow_empty and not raw.strip():
        raise _RpcError(-32602, f"Parameter {key!r} must be non-empty")
    return raw


def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _req_strict_int(
    args: dict[str, Any], key: str, *, lo: int, hi: int | None = None, default: int | None = None,
) -> int:
    raw = args.get(key, default)
    if type(raw) is not int or raw < lo or (hi is not None and raw > hi):
        raise _RpcError(-32602, f"Parameter {key!r} must be a strict int >= {lo}" + (f" and <= {hi}" if hi else ""))
    return raw


def _opt_pos_int(args: dict[str, Any], key: str) -> int | None:
    if key not in args or args[key] is None:
        return None
    raw = args[key]
    if type(raw) is not int or raw <= 0:
        raise _RpcError(-32602, f"Parameter {key!r} must be a strictly positive int")
    return raw


def _req_strict_bool(args: dict[str, Any], key: str, *, default: bool) -> bool:
    raw = args.get(key, default)
    if type(raw) is not bool:
        raise _RpcError(-32602, f"Parameter {key!r} must be a strict boolean")
    return raw


def _read_bounded_line(stream: BinaryIO, max_bytes: int) -> tuple[bool, bytes] | None:
    chunk = stream.readline(max_bytes + 1)
    if not chunk:
        return None
    if len(chunk) > max_bytes:
        if not chunk.endswith(b"\n"):
            while True:
                discard = stream.readline(65536)
                if not discard or discard.endswith(b"\n"):
                    break
        return True, b""
    return False, chunk


def _tool_definitions() -> list[dict[str, Any]]:
    return [
        {
            "name": "memory_recall",
            "description": "Recall bitemporal memory facts (excludes QUARANTINED by default).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {"type": "string"},
                    "query": {"type": "string", "default": ""},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 8},
                    "as_of_valid_ms": {"type": ["integer", "null"]},
                    "as_of_tx_ms": {"type": ["integer", "null"]},
                    "include_quarantined": {"type": "boolean", "default": False},
                },
                "required": ["namespace"],
                "additionalProperties": False,
            },
        },
        {
            "name": "memory_upsert",
            "description": "Upsert a bitemporal memory fact (defaults to QUARANTINED trust).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {"type": "string"},
                    "entity_key": {"type": "string"},
                    "value_text": {"type": "string"},
                    "source_kind": {"type": "string", "default": "tool_output"},
                    "provenance_ref": {"type": "string", "default": "mcp"},
                    "trust_level": {"type": "string", "enum": ["QUARANTINED", "TRUSTED"], "default": "QUARANTINED"},
                    "valid_from_ms": {"type": ["integer", "null"]},
                },
                "required": ["namespace", "entity_key", "value_text"],
                "additionalProperties": False,
            },
        },
        {
            "name": "memory_dream",
            "description": "Run deterministic dream consolidation on TRUSTED facts in a namespace.",
            "inputSchema": {
                "type": "object",
                "properties": {"namespace": {"type": "string"}},
                "required": ["namespace"],
                "additionalProperties": False,
            },
        },
        {
            "name": "memory_rollback",
            "description": "Atomically roll back a previous dream consolidation by dream_id.",
            "inputSchema": {
                "type": "object",
                "properties": {"dream_id": {"type": "string"}},
                "required": ["dream_id"],
                "additionalProperties": False,
            },
        },
        {
            "name": "stop_gate_check",
            "description": "Verify a git worktree against Verkt AST & shell-bypass Stop-Gate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "worktree_path": {"type": "string"},
                    "base_ref": {"type": "string", "default": "HEAD"},
                },
                "required": ["worktree_path"],
                "additionalProperties": False,
            },
        },
    ]


def _fact_to_dict(f: MemoryFact) -> dict[str, Any]:
    return {
        "fact_id": f.fact_id,
        "namespace": f.namespace,
        "entity_key": f.entity_key,
        "value_text": f.value_text,
        "source_kind": f.source_kind,
        "provenance_ref": f.provenance_ref,
        "trust_level": f.trust_level.value,
        "valid_from_ms": f.valid_from_ms,
        "valid_to_ms": f.valid_to_ms,
        "tx_from_ms": f.tx_from_ms,
        "tx_to_ms": f.tx_to_ms,
    }


class McpServer:
    """Stdio JSON-RPC 2.0 MCP server exposing Verkt memory and stop-gate tools."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        allowed_root: str | Path | None = None,
        allow_trusted_writes: bool = False,
    ) -> None:
        if type(allow_trusted_writes) is not bool:
            raise ValueError("allow_trusted_writes must be a boolean")
        self._db_path = Path(db_path)
        self._allowed_root = norm_path(str(allowed_root)) if allowed_root is not None else None
        self._allow_trusted_writes = allow_trusted_writes
        self._stop_gate = AstStopGate()

    async def _call_tool(
        self,
        name: str,
        args: dict[str, Any],
        mem: BitemporalMemoryStore,
        dream: DreamConsolidator,
        audit: SqliteSecurityAuditStore | None = None,
    ) -> dict[str, Any]:
        if name == "memory_recall":
            ns = _req_str(args, "namespace")
            q_text = _req_str(args, "query", allow_empty=True, default="")
            limit = _req_strict_int(args, "limit", lo=1, hi=1000, default=8)
            v_ms = _opt_pos_int(args, "as_of_valid_ms")
            t_ms = _opt_pos_int(args, "as_of_tx_ms")
            inc_q = _req_strict_bool(args, "include_quarantined", default=False)
            facts = await mem.recall(MemoryQuery(ns, q_text, v_ms, t_ms, inc_q, limit))
            return {"facts": [_fact_to_dict(f) for f in facts]}

        if name == "memory_upsert":
            ns = _req_str(args, "namespace")
            key = _req_str(args, "entity_key")
            val = _req_str(args, "value_text", allow_empty=True)
            src = _req_str(args, "source_kind", default="tool_output")
            if src not in _SOURCE_KINDS:
                raise _RpcError(-32602, f"Unsupported source_kind: {src!r}")
            prov = _req_str(args, "provenance_ref", default="mcp")
            tl_raw = _req_str(args, "trust_level", default="QUARANTINED")
            if tl_raw.strip().upper() == "TRUSTED" and not self._allow_trusted_writes:
                if audit is not None:
                    await audit.log_event(
                        "PLUGIN_REJECTED",
                        {
                            "source": "mcp_server",
                            "reason": "untrusted_client_trusted_write_blocked",
                            "namespace": ns,
                            "entity_key": key,
                        },
                        now_ms=_now_ms(),
                    )
                raise _RpcError(-32602, "Direct TRUSTED writes are forbidden for untrusted MCP clients")
            if tl_raw not in ("QUARANTINED", "TRUSTED"):
                raise _RpcError(-32602, f"Invalid trust_level: {tl_raw!r}")
            ts = _now_ms()
            vf = _opt_pos_int(args, "valid_from_ms") or ts
            fact = MemoryFact(
                fact_id=uuid.uuid4().hex,
                namespace=ns,
                entity_key=key,
                value_text=val,
                source_kind=cast(SourceKind, src),
                provenance_ref=prov,
                trust_level=TrustLevel(tl_raw),
                valid_from_ms=vf,
                tx_from_ms=ts,
            )
            fid = await mem.upsert(fact)
            return {"fact_id": fid, "trust_level": fact.trust_level.value}

        if name == "memory_dream":
            ns = _req_str(args, "namespace")
            res = await dream.consolidate(ns, now_ms=_now_ms())
            return {
                "dream_id": res.dream_id,
                "namespace": res.namespace,
                "consolidated_count": res.consolidated_count,
                "state_hash_before": res.state_hash_before,
                "state_hash_after": res.state_hash_after,
            }

        if name == "memory_rollback":
            did = _req_str(args, "dream_id")
            await dream.rollback(did, now_ms=_now_ms())
            return {"dream_id": did, "rolled_back": True}

        if name == "stop_gate_check":
            wt_raw = _req_str(args, "worktree_path")
            base_ref = _req_str(args, "base_ref", default="HEAD")
            if base_ref.startswith("-") or len(base_ref) > 256 or not _BASE_REF_RE.fullmatch(base_ref):
                raise _RpcError(-32602, f"Invalid base_ref: {base_ref!r}")
            try:
                resolved = norm_path(wt_raw)
            except ValueError as exc:
                raise _RpcError(-32602, str(exc)) from exc
            if not resolved.is_dir():
                raise _RpcError(-32602, f"worktree_path is not an existing directory: {wt_raw!r}")
            if self._allowed_root is not None and not resolved.is_relative_to(self._allowed_root):
                raise _RpcError(-32602, f"worktree_path escapes allowed_root: {wt_raw!r}")
            ok, violations = await asyncio.to_thread(self._stop_gate.verify_worktree, str(resolved), base_ref)
            return {"passed": ok, "violations": list(violations)}

        raise _RpcError(-32602, f"Unknown tool: {name!r}")

    async def handle_message(
        self,
        req: dict[str, Any],
        mem: BitemporalMemoryStore,
        dream: DreamConsolidator,
        audit: SqliteSecurityAuditStore | None = None,
    ) -> dict[str, Any] | None:
        if req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
            return {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32600, "message": "Invalid Request"}}
        method = cast(str, req["method"])
        has_id = "id" in req
        req_id = req.get("id")
        if not has_id:
            return None
        params_raw = req.get("params", {})
        if params_raw is None:
            params_raw = {}
        if not isinstance(params_raw, dict):
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "params must be an object"}}
        params = cast(dict[str, Any], params_raw)
        try:
            if method == "initialize":
                res: dict[str, Any] = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "verkt-mcp", "version": __version__},
                }
            elif method == "ping":
                res = {}
            elif method == "tools/list":
                res = {"tools": _tool_definitions()}
            elif method == "tools/call":
                t_name = _req_str(params, "name")
                t_args_raw = params.get("arguments", {})
                if not isinstance(t_args_raw, dict):
                    raise _RpcError(-32602, "tools/call 'arguments' must be an object")
                payload = await self._call_tool(t_name, cast(dict[str, Any], t_args_raw), mem, dream, audit)
                txt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                res = {"content": [{"type": "text", "text": txt}], "isError": False}
            else:
                raise _RpcError(-32601, f"Method not found: {method!r}")
            return {"jsonrpc": "2.0", "id": req_id, "result": res}
        except _RpcError as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": exc.code, "message": exc.message}}
        except (VerktError, ValueError) as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}

    async def serve_stdio(
        self,
        *,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
    ) -> None:
        inp = in_stream or sys.stdin.buffer
        out = out_stream or sys.stdout.buffer
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        db = SqliteEngine(self._db_path)
        try:
            await db.migrate()
            mem, dream, audit = BitemporalMemoryStore(db), DreamConsolidator(db), SqliteSecurityAuditStore(db)
            while True:
                item = await asyncio.to_thread(_read_bounded_line, inp, MAX_LINE_BYTES)
                if item is None:
                    break
                oversized, raw_line = item
                if oversized:
                    resp: dict[str, Any] | None = _err(None, -32600, "Request line exceeds 1 MiB limit")
                else:
                    text = raw_line.decode("utf-8", errors="replace").strip()
                    if not text:
                        continue
                    try:
                        parsed: object = json.loads(text, parse_constant=_reject_nan_inf)
                    except (json.JSONDecodeError, ValueError) as exc:
                        resp = _err(None, -32700, f"Parse error: {exc}")
                    else:
                        if not isinstance(parsed, dict):
                            resp = _err(None, -32600, "Invalid Request")
                        else:
                            resp = await self.handle_message(cast(dict[str, Any], parsed), mem, dream, audit)
                if resp is not None:
                    wire = json.dumps(resp, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                    out.write(wire.encode("utf-8"))
                    out.flush()
        finally:
            await db.close()


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="verkt-mcp", description="Verkt stdio JSON-RPC 2.0 MCP server.")
    p.add_argument("--db", required=True, help="Path to SQLite WAL database file.")
    p.add_argument("--allowed-root", default=None, help="Optional root directory restricting stop_gate_check.")
    p.add_argument(
        "--allow-trusted-writes",
        action="store_true",
        help="Allow direct TRUSTED memory_upsert writes (default: False, fail-closed).",
    )
    args = p.parse_args(argv)
    try:
        asyncio.run(
            McpServer(
                args.db,
                allowed_root=args.allowed_root,
                allow_trusted_writes=bool(args.allow_trusted_writes),
            ).serve_stdio(),
        )
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        sys.stderr.write(f"verkt-mcp fatal: {exc}\n")
        sys.stderr.flush()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

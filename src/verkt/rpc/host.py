import asyncio
import contextlib
import hmac
import json
import os
import socket
import stat
import struct
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from verkt.domain import SecurityAuditStore, TaintLevel, VerktError
from verkt.domain.models import require_nonneg_int, require_pos_finite_float, require_pos_int
from verkt.rpc.skills_guard import SkillGuard

NonEmpty = Annotated[str, Field(min_length=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HelloParams(_Strict):
    plugin_id: NonEmpty
    protocol_version: Literal["1.0"]
    ts_ms: StrictInt
    nonce: NonEmpty
    hmac_hex: NonEmpty


class RpcRequest(_Strict):
    id: NonEmpty
    method: NonEmpty
    params: dict[str, Any] = Field(default_factory=dict)


class ToolInvokeResult(_Strict):
    output: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RpcToolResult(_Strict):
    output: str
    taint: Literal[TaintLevel.UNTRUSTED_DATA] = TaintLevel.UNTRUSTED_DATA


class ApprovalResponseParams(_Strict):
    challenge_id: NonEmpty
    run_id: NonEmpty
    actor_id: NonEmpty
    decision: Literal["approve", "deny"]
    action_hash: NonEmpty


@dataclass(frozen=True, slots=True)
class PluginConfig:
    plugin_id: str
    secret: bytes
    capabilities: frozenset[str]
    root_dir: Path

    def __post_init__(self) -> None:
        if not self.plugin_id.strip() or "\x00" in self.plugin_id or len(self.secret) < 32:
            raise ValueError("plugin_id must be non-empty (no NUL) and secret >= 32 bytes")


def build_hello_signature(secret: bytes, plugin_id: str, ts_ms: int, nonce: str) -> str:
    if len(secret) < 32 or not plugin_id or not nonce or type(ts_ms) is not int or ts_ms <= 0:
        raise ValueError("secret (>=32 bytes), plugin_id, positive int ts_ms, and nonce are required")
    raw = json.dumps(["verkt-rpc-hello-v1", plugin_id, ts_ms, nonce], separators=(",", ":"), ensure_ascii=True)
    return hmac.new(secret, raw.encode("utf-8"), "sha256").hexdigest()


class RpcHost:
    _skill_guard: Final[SkillGuard] = SkillGuard()

    def __init__(self, socket_path: Path, audit: SecurityAuditStore | None = None, allowed_uid: int | None = None,
                 max_frame_bytes: int = 1_048_576, read_timeout_sec: float = 10.0, skew_ms: int = 30_000,
                 max_nonces: int = 4096,
                 tool_handler: Callable[[str, dict[str, Any]], Awaitable[ToolInvokeResult | str]] | None = None,
                 approval_handler: Callable[[str, ApprovalResponseParams], Awaitable[bool]] | None = None,
                 clock_ms: Callable[[], int] | None = None) -> None:
        require_nonneg_int("allowed_uid", uid := os.getuid() if allowed_uid is None else allowed_uid)
        require_pos_finite_float("read_timeout_sec", read_timeout_sec)
        for k, v in (("max_frame_bytes", max_frame_bytes), ("skew_ms", skew_ms), ("max_nonces", max_nonces)):
            require_pos_int(k, v)
        self._sock, self._audit, self._uid, self._max_frame = socket_path, audit, uid, max_frame_bytes
        self._timeout, self._skew_ms, self._max_nonces = read_timeout_sec, skew_ms, max_nonces
        self._tool_fn, self._approval_fn = tool_handler, approval_handler
        self._clock: Callable[[], int] = clock_ms or (lambda: int(time.time() * 1000))
        self._plugins, self._nonces = dict[str, PluginConfig](), dict[str, int]()
        self.approvals: list[tuple[str, ApprovalResponseParams]] = []
        self._server: asyncio.AbstractServer | None = None

    async def _audit_event(self, event_type: str, detail: dict[str, Any]) -> None:
        if self._audit is not None:
            await self._audit.log_event(event_type, detail, now_ms=self._clock())

    async def register_plugin(self, config: PluginConfig) -> None:
        if not (scan := await asyncio.to_thread(self._skill_guard.scan_directory, config.root_dir)).ok:
            await self._audit_event("SKILL_SCAN_REJECTED", {"plugin_id": config.plugin_id, "v": list(scan.violations)})
            raise VerktError(f"SkillGuard rejected {config.plugin_id!r}: {'; '.join(scan.violations)}")
        self._plugins[config.plugin_id] = config

    async def start(self) -> None:
        st = os.lstat(self._sock.parent) if os.path.lexists(self._sock.parent) else None
        if (st is None or stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode)
                or st.st_uid != self._uid or (stat.S_IMODE(st.st_mode) & 0o077)):
            raise VerktError(f"Socket parent must be a real 0700 dir owned by uid {self._uid}: {self._sock.parent}")
        if self._sock.is_symlink():
            raise VerktError(f"Socket path must not be a symlink: {self._sock}")
        self._sock.unlink(missing_ok=True)
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(self._sock), limit=self._max_frame)
        os.chmod(self._sock, 0o600)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._sock.unlink(missing_ok=True)

    async def _send(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        writer.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8") + b"\n")
        await asyncio.wait_for(writer.drain(), timeout=self._timeout)

    def _hello(self, params: dict[str, Any]) -> tuple[PluginConfig | None, str]:
        try:
            hp = HelloParams.model_validate(params)
        except ValidationError:
            return None, "invalid_hello_params"
        cfg, now_ms = self._plugins.get(hp.plugin_id), self._clock()
        if cfg is None or hp.ts_ms <= 0 or abs(now_ms - hp.ts_ms) > self._skew_ms:
            return None, "unknown_plugin" if cfg is None else "stale_timestamp"
        self._nonces = {k: exp for k, exp in self._nonces.items() if exp >= now_ms}
        if not hp.nonce.strip() or hp.nonce in self._nonces:
            return None, "replay_nonce"
        if not hmac.compare_digest(build_hello_signature(cfg.secret, hp.plugin_id, hp.ts_ms, hp.nonce), hp.hmac_hex):
            return None, "bad_hmac"
        if len(self._nonces) >= self._max_nonces:
            del self._nonces[next(iter(self._nonces))]
        self._nonces[hp.nonce] = max(now_ms, hp.ts_ms) + self._skew_ms
        return cfg, ""

    async def _dispatch(self, cfg: PluginConfig, req: RpcRequest) -> dict[str, Any]:
        if req.method == "ping":
            return {"id": req.id, "ok": True, "result": {"pong": True, "plugin_id": cfg.plugin_id}}
        if req.method == "tool.invoke":
            raw = (await self._tool_fn(cfg.plugin_id, req.params) if self._tool_fn
                   else ToolInvokeResult.model_validate(req.params))
            res = RpcToolResult(output=raw.output if isinstance(raw, ToolInvokeResult) else str(raw))
            return {"id": req.id, "ok": True, "result": res.model_dump(mode="json")}
        if req.method == "approval.response":
            if "mandate.ui" not in cfg.capabilities:
                await self._audit_event("PLUGIN_REJECTED", {"plugin_id": cfg.plugin_id, "reason": "capability_denied"})
                return {"id": req.id, "ok": False, "error": "capability_denied"}
            ap = ApprovalResponseParams.model_validate(req.params)
            ok = bool(await self._approval_fn(cfg.plugin_id, ap)) if self._approval_fn else True
            if self._approval_fn is None:
                self.approvals.append((cfg.plugin_id, ap))
            return {"id": req.id, "ok": True, "result": {"accepted": ok, "decision": ap.decision}}
        return {"id": req.id, "ok": False, "error": f"unknown_method:{req.method}"}

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        authed: PluginConfig | None = None
        try:
            if (sock := writer.get_extra_info("socket")) is None or not hasattr(socket, "SO_PEERCRED"):
                return await self._audit_event("PLUGIN_REJECTED", {"reason": "peercred_unavailable"})
            _, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            if uid != self._uid:
                return await self._audit_event("PLUGIN_REJECTED", {"reason": "peercred_uid_mismatch", "peer_uid": uid})
            while True:
                try:
                    line = await asyncio.wait_for(reader.readuntil(b"\n"), timeout=self._timeout)
                except asyncio.IncompleteReadError as exc:
                    if exc.partial:
                        await self._audit_event("PLUGIN_REJECTED", {"reason": "transport_or_frame_error"})
                    break
                try:
                    req = RpcRequest.model_validate_json(line)
                except ValidationError:
                    return await self._send(writer, {"id": None, "ok": False, "error": "invalid_request"})
                if authed is None:
                    cfg, err = self._hello(req.params) if req.method == "verkt.hello" else (None, "unauthenticated")
                    if cfg is None:
                        await self._audit_event("PLUGIN_REJECTED", {"reason": err, "method": req.method})
                        return await self._send(writer, {"id": req.id, "ok": False, "error": err})
                    authed, resp = cfg, {"id": req.id, "ok": True, "result": {"plugin_id": cfg.plugin_id}}
                else:
                    try:
                        resp = await self._dispatch(authed, req)
                    except ValidationError:
                        resp = {"id": req.id, "ok": False, "error": "invalid_params"}
                await self._send(writer, resp)
        except (ValueError, TimeoutError, OSError, asyncio.LimitOverrunError):
            await self._audit_event("PLUGIN_REJECTED", {"reason": "transport_or_frame_error"})
        finally:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

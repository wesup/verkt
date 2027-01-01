"""RO sandboxed code_exec runner with length-prefixed AF_UNIX RPC bridge."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import struct
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

from verkt.aci.primitives import ToolExecResult
from verkt.domain import ExecutionGrant, SandboxBackend, TaintLevel, VerktError
from verkt.domain.models import require_pos_int

DispatchSubcall = Callable[[str, str, dict[str, Any]], Awaitable[dict[str, Any]]]
_GUEST_SOCK = str(Path("/", "tmp", "verkt-rpc.sock"))
_GUEST_BOOTSTRAP = (
    f"import json,socket,struct,sys\n_S={_GUEST_SOCK!r}\n"
    "def _rx(s,n):\n b=bytearray()\n while len(b)<n:\n"
    "  c=s.recv(n-len(b))\n  if not c:raise EOFError()\n  b.extend(c)\n return bytes(b)\n"
    "def call_tool(t,a=None):\n p=json.dumps({'tool_name':t,'args':a or {}}).encode()\n"
    " with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:\n"
    "  s.connect(_S);s.sendall(struct.pack('!I',len(p))+p)\n"
    "  (n,)=struct.unpack('!I',_rx(s,4));return json.loads(_rx(s,n).decode())\n"
    "exec(compile(sys.stdin.read(),'<code_exec>','exec'),{'__name__':'__main__','call_tool':call_tool})\n"
)


class CodeExecLimitError(VerktError):
    """Raised or recorded when a code_exec RPC limit is exceeded."""


class CodeExecRunner:
    """Runs Python guest code in a strictly RO sandbox with bounded UDS RPC sub-calls."""

    def __init__(
        self, sandbox: SandboxBackend, *, runtime_dir: str | Path | None = None,
        max_frame_bytes: int = 1_048_576, max_rpc_calls: int = 64, max_parallel: int = 8,
    ) -> None:
        for k, v in (("max_frame_bytes", max_frame_bytes), ("max_rpc_calls", max_rpc_calls)):
            require_pos_int(k, v)
        require_pos_int("max_parallel", max_parallel)
        self._sandbox, self._runtime_dir = sandbox, (Path(runtime_dir) if runtime_dir is not None else None)
        self._max_frame_bytes, self._max_rpc_calls, self._max_parallel = max_frame_bytes, max_rpc_calls, max_parallel

    async def _send_frame(self, writer: asyncio.StreamWriter, payload: dict[str, Any]) -> bool:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(raw) > self._max_frame_bytes:
            return False
        writer.write(struct.pack("!I", len(raw)) + raw)
        await writer.drain()
        return True

    async def run(
        self, *, code: str, parent_call_id: str, grant: ExecutionGrant, cwd: str, dispatch_subcall: DispatchSubcall,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecResult:
        t0 = time.monotonic()
        base_dir = self._runtime_dir or Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
        if len(str(base_dir).encode("utf-8")) > 75:
            base_dir = Path(tempfile.gettempdir())
        base_dir.mkdir(parents=True, exist_ok=True)
        rpc_dir = Path(tempfile.mkdtemp(prefix="verkt-rpc-", dir=str(base_dir)))
        os.chmod(rpc_dir, 0o700)
        sock_path = rpc_dir / "rpc.sock"
        attenuated = grant.attenuate(
            suffix="code_exec", allowed_tools=grant.allowed_tools,
            ro_paths=tuple(dict.fromkeys((*grant.ro_paths, *grant.rw_paths))),
            rw_paths=(), forbid_recursive_code_exec=True,
        )
        rpc_calls, in_flight, output_taint = 0, 0, TaintLevel.TRUSTED_USER
        limit_tripped: str | None = None
        server: asyncio.AbstractServer | None = None
        kill_event, rpc_timeout = threading.Event(), min(5.0, float(grant.limits.wall_timeout_sec))

        async def _trip(reason: str, writer: asyncio.StreamWriter) -> None:
            nonlocal limit_tripped
            limit_tripped = f"CODE_EXEC_LIMIT_TRIPPED:{reason}"
            kill_event.set()
            if server is not None:
                server.close()
            try:
                body = json.dumps({"ok": False, "error": limit_tripped}).encode("utf-8")
                writer.write(struct.pack("!I", len(body)) + body)
                await asyncio.wait_for(writer.drain(), timeout=0.5)
            except (OSError, TimeoutError):
                pass

        async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            nonlocal rpc_calls, in_flight, output_taint
            entered = False
            try:
                if limit_tripped is not None or in_flight >= self._max_parallel:
                    await _trip("already_tripped" if limit_tripped else "max_parallel", writer)
                    return
                in_flight += 1
                entered = True
                (frame_len,) = struct.unpack("!I", await asyncio.wait_for(reader.readexactly(4), timeout=rpc_timeout))
                if frame_len == 0 or frame_len > self._max_frame_bytes:
                    await _trip("max_frame_bytes", writer)
                    return
                raw = await asyncio.wait_for(reader.readexactly(frame_len), timeout=rpc_timeout)
                req_obj: Any = json.loads(raw.decode("utf-8"))
                if not isinstance(req_obj, dict):
                    await _trip("invalid_frame", writer)
                    return
                req = cast(dict[str, Any], req_obj)
                t_name, raw_args = req.get("tool_name"), req.get("args", {})
                if not isinstance(t_name, str) or not isinstance(raw_args, dict):
                    await self._send_frame(writer, {"ok": False, "error": "invalid_rpc_request"})
                    return
                rpc_calls += 1
                if rpc_calls > self._max_rpc_calls:
                    await _trip("max_rpc_calls", writer)
                    return
                resp = await dispatch_subcall(f"{parent_call_id}:{rpc_calls}", t_name, cast(dict[str, Any], raw_args))
                if resp.get("output_taint") in (TaintLevel.UNTRUSTED_DATA, TaintLevel.UNTRUSTED_DATA.value):
                    output_taint = TaintLevel.UNTRUSTED_DATA
                if not await self._send_frame(writer, resp):
                    await _trip("response_frame_too_large", writer)
            except (asyncio.IncompleteReadError, TimeoutError, OSError, ValueError):
                pass
            finally:
                if entered:
                    in_flight -= 1
                writer.close()

        watch_task: asyncio.Task[None] | None = None
        if cancel_event is not None:
            if cancel_event.is_set():
                kill_event.set()
            else:
                async def _watch_cancel() -> None:
                    while not kill_event.is_set():
                        if cancel_event.is_set():
                            kill_event.set()
                            return
                        await asyncio.sleep(0.02)

                watch_task = asyncio.create_task(_watch_cancel())
        try:
            server = await asyncio.start_unix_server(_handle, path=str(sock_path))
            os.chmod(sock_path, 0o600)
            py_bin = shutil.which("python3") or "/usr/bin/python3"
            exit_code, out, err, facts = await asyncio.to_thread(
                self._sandbox.run, [py_bin, "-u", "-c", _GUEST_BOOTSTRAP], grant=attenuated,
                cwd=cwd, require_ro=True, extra_rw_binds=[(str(sock_path), _GUEST_SOCK)],
                stdin_bytes=code.encode("utf-8"), cancel_event=kill_event,
            )
        finally:
            if watch_task is not None:
                watch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watch_task
            if server is not None:
                server.close()
                await server.wait_closed()
            sock_path.unlink(missing_ok=True)
            shutil.rmtree(rpc_dir, ignore_errors=True)

        combined = out if not err else (out + b"\n[stderr]\n" + err if out else err)
        text = combined[: grant.limits.max_output_bytes].decode("utf-8", errors="replace")
        if limit_tripped is not None:
            exit_code, text = 1, f"{limit_tripped}\n{text}".strip()
        return ToolExecResult(exit_code, text, output_taint, facts, max(0, int((time.monotonic() - t0) * 1000)))

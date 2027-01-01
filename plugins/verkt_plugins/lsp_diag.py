"""Native persistent stdio JSON-RPC LSP diagnostics plugin + CLI fallback for Verkt."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import shutil
import signal
import stat
import sys
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from verkt.domain.protocols import ArtifactStore
from verkt.domain.security import norm_path
from verkt.security.pep import is_secret_path
from verkt.security.sanitizer import clean_cut_redact

_PLUGIN_ID, _MAX_LSP_BODY_BYTES, _MAX_FILE_BYTES = "lsp", 16 * 1024 * 1024, 512 * 1024
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", "dist", "build"})
_LANG_BY_EXT = {
    ".py": "python", ".pyi": "python", ".ts": "typescript", ".tsx": "typescriptreact",
    ".js": "javascript", ".jsx": "javascriptreact", ".go": "go", ".rs": "rust",
}
_LSP_SEV = {1: "error", 2: "warning", 3: "information", 4: "hint"}


def _as_dict(v: object) -> dict[str, Any]:
    return cast(dict[str, Any], v) if isinstance(v, dict) else {}


def _as_list(v: object) -> list[object]:
    return cast(list[object], v) if isinstance(v, list) else []


def _to_int(v: object, default: int = 0) -> int:
    return v if type(v) is int else default


def _valid_timeout(raw: object, *, lo: float = 0.0, hi: float = 600.0) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise ValueError("timeout_sec must be a positive finite number")
    val = float(raw)
    if (val <= 0.0 if lo == 0.0 else val < lo) or val > hi:
        raise ValueError(f"timeout_sec must be in ({lo}, {hi}]")
    return val


@dataclass(frozen=True, slots=True)
class LspDiagnostic:
    path: str
    line: int
    col: int
    severity: str
    code: str
    source: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LspDiagReport:
    backend: str
    diagnostics: tuple[LspDiagnostic, ...]
    artifact_id: str | None
    error_count: int
    warning_count: int
    fallback_used: bool
    detail: str

    def to_json(self) -> str:
        return json.dumps({**asdict(self), "diagnostics": [d.to_dict() for d in self.diagnostics]}, ensure_ascii=False)


def _find_bin(ws: Path, name: str) -> str | None:
    for c in (ws / ".venv" / "bin" / name, Path(sys.executable).parent / name):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return shutil.which(name)


def discover_lsp_server(workspace: Path) -> list[str] | None:
    """Discover an available stdio LSP server binary for the workspace."""
    for b in ("pyright-langserver", "basedpyright-langserver", "typescript-language-server"):
        if found := _find_bin(workspace, b):
            return [found, "--stdio"]
    return None


async def _reap(proc: asyncio.subprocess.Process) -> None:
    for sig, wait_s in ((signal.SIGTERM, 0.5), (signal.SIGKILL, 2.0)):
        if proc.returncode is not None:
            break
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, sig)
        if sig == signal.SIGKILL:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
        with contextlib.suppress(TimeoutError, asyncio.CancelledError, OSError):
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=wait_s)


async def _write_msg(stream: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    stream.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    await stream.drain()


async def _read_msg(stream: asyncio.StreamReader) -> dict[str, Any]:
    cl: int | None = None
    while (raw := await stream.readline()) not in (b"\r\n", b"\n"):
        if not raw:
            raise EOFError("LSP server closed stdout")
        ln = raw.decode("ascii", "replace").strip()
        if ln.lower().startswith("content-length:"):
            if not (val := ln.split(":", 1)[1].strip()).isdigit():
                raise ValueError(f"Invalid Content-Length: {ln!r}")
            cl = int(val)
    if cl is None or cl <= 0 or cl > _MAX_LSP_BODY_BYTES:
        raise ValueError(f"Invalid LSP Content-Length: {cl!r}")
    if not isinstance(parsed := cast(object, json.loads((await stream.readexactly(cl)).decode("utf-8"))), dict):
        raise ValueError("LSP message must be a JSON object")
    return cast(dict[str, Any], parsed)


def _parse_lsp_items(rel: str, items: list[object]) -> list[LspDiagnostic]:
    out: list[LspDiagnostic] = []
    for raw in items:
        if not (it := _as_dict(raw)):
            continue
        st = _as_dict(_as_dict(it.get("range")).get("start"))
        out.append(LspDiagnostic(
            rel, max(1, _to_int(st.get("line")) + 1), max(1, _to_int(st.get("character")) + 1),
            _LSP_SEV.get(_to_int(it.get("severity"), 1), "error"), str(it.get("code", "") or ""),
            str(it.get("source", "lsp") or "lsp"), clean_cut_redact(str(it.get("message", "")))[0],
        ))
    return out


class _LspSession:
    def __init__(self, proc: asyncio.subprocess.Process, cmd: tuple[str, ...], max_err: int) -> None:
        self.proc, self.cmd, self.lock, self.req_id, self.supports_pull = proc, cmd, asyncio.Lock(), 0, False
        self.doc_versions: dict[str, int] = {}
        self.stderr_ring: deque[str] = deque(maxlen=max_err)
        self.stderr_task: asyncio.Task[None] = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        with contextlib.suppress(OSError, asyncio.CancelledError):
            while self.proc.stderr is not None and (line := await self.proc.stderr.readline()):
                self.stderr_ring.append(line.decode("utf-8", "replace").rstrip())

    async def close(self) -> None:
        if self.proc.returncode is None and self.proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError, TimeoutError):
                self.req_id += 1
                await asyncio.wait_for(
                    _write_msg(self.proc.stdin, {"jsonrpc": "2.0", "id": self.req_id, "method": "shutdown"}), 0.5,
                )
                await asyncio.wait_for(_write_msg(self.proc.stdin, {"jsonrpc": "2.0", "method": "exit"}), 0.5)
        await _reap(self.proc)
        self.stderr_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.stderr_task


class PersistentLspClient:
    """Manages one persistent stdio JSON-RPC LSP server process per workspace."""

    def __init__(self, *, server_cmd_override: Sequence[str] | None = None, stderr_max_lines: int = 100) -> None:
        self._override = tuple(server_cmd_override) if server_cmd_override is not None else None
        self._stderr_max = stderr_max_lines
        self._sessions: dict[str, _LspSession] = {}
        self._init_lock = asyncio.Lock()

    def server_pid(self, workspace_key: str | Path) -> int | None:
        s = self._sessions.get(str(norm_path(str(workspace_key))))
        return s.proc.pid if s is not None and s.proc.returncode is None else None

    async def _drop(self, key: str) -> None:
        if (s := self._sessions.pop(key, None)) is not None:
            await s.close()

    async def _pump_until(
        self, s: _LspSession, deadline: float, *, target_id: int | None = None,
        uri_rel: dict[str, str] | None = None, by_uri: dict[str, list[LspDiagnostic]] | None = None,
        pending: set[str] | None = None,
    ) -> dict[str, Any] | None:
        assert s.proc.stdin is not None and s.proc.stdout is not None
        while (rem := deadline - time.monotonic()) > 0:
            try:
                msg = await asyncio.wait_for(_read_msg(s.proc.stdout), timeout=rem)
            except TimeoutError:
                break
            if target_id is not None and msg.get("id") == target_id:
                return msg
            if msg.get("method") == "textDocument/publishDiagnostics" and uri_rel is not None and by_uri is not None:
                params = _as_dict(msg.get("params"))
                if (uri := str(params.get("uri", ""))) in uri_rel:
                    by_uri[uri] = _parse_lsp_items(uri_rel[uri], _as_list(params.get("diagnostics")))
                    if pending is not None and (pending.discard(uri) or (target_id is None and not pending)):
                        return None
            elif "id" in msg and "method" in msg:
                items = _as_list(_as_dict(msg.get("params")).get("items"))
                res: Any = [{} for _ in (items or [0])] if str(msg["method"]) == "workspace/configuration" else None
                await _write_msg(s.proc.stdin, {"jsonrpc": "2.0", "id": msg["id"], "result": res})
        if target_id is not None:
            raise TimeoutError("LSP RPC timed out")
        return None

    async def _get_or_start(self, ws: Path, timeout_sec: float) -> _LspSession:
        key = str(ws)
        async with self._init_lock:
            if (cur := self._sessions.get(key)) is not None and cur.proc.returncode is None:
                return cur
            await self._drop(key)
            if not (cmd := list(self._override) if self._override is not None else discover_lsp_server(ws)):
                raise FileNotFoundError("No LSP server binary found")
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=key, start_new_session=True,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            sess = _LspSession(proc, tuple(cmd), self._stderr_max)
            try:
                assert proc.stdin is not None
                sess.req_id += 1
                caps = {"workspace": {"workspaceFolders": True, "configuration": True},
                        "textDocument": {"publishDiagnostics": {"relatedInformation": False},
                                         "diagnostic": {"dynamicRegistration": False}}}
                await _write_msg(proc.stdin, {"jsonrpc": "2.0", "id": sess.req_id, "method": "initialize", "params": {
                    "processId": os.getpid(), "rootUri": ws.as_uri(),
                    "workspaceFolders": [{"uri": ws.as_uri(), "name": ws.name}], "capabilities": caps,
                }})
                resp = await self._pump_until(sess, time.monotonic() + timeout_sec, target_id=sess.req_id)
                caps_res = _as_dict(_as_dict(_as_dict(resp).get("result")).get("capabilities"))
                sess.supports_pull = bool(caps_res.get("diagnosticProvider"))
                await _write_msg(proc.stdin, {"jsonrpc": "2.0", "method": "initialized", "params": {}})
                self._sessions[key] = sess
                return sess
            except BaseException:
                await sess.close()
                raise

    async def diagnose(
        self, workspace: Path, file_paths: Sequence[Path], *, timeout_sec: float = 20.0,
    ) -> tuple[str, tuple[LspDiagnostic, ...]]:
        ws = norm_path(str(workspace))
        sess = await self._get_or_start(ws, timeout_sec)
        async with sess.lock:
            try:
                return await self._diagnose_locked(sess, ws, file_paths, timeout_sec)
            except (asyncio.CancelledError, TimeoutError, EOFError, OSError, ValueError):
                await self._drop(str(ws))
                raise

    async def _diagnose_locked(
        self, s: _LspSession, ws: Path, file_paths: Sequence[Path], timeout_sec: float,
    ) -> tuple[str, tuple[LspDiagnostic, ...]]:
        assert s.proc.stdin is not None
        uri_rel: dict[str, str] = {}
        for fp in file_paths:
            if (text := await asyncio.to_thread(_read_text_safe, fp)) is None:
                continue
            uri, rel = fp.as_uri(), fp.relative_to(ws).as_posix()
            uri_rel[uri] = rel
            ver = s.doc_versions.get(uri, 0) + 1
            s.doc_versions[uri] = ver
            if ver == 1:
                lang = _LANG_BY_EXT.get(fp.suffix.lower(), "plaintext")
                params: dict[str, Any] = {"textDocument": {"uri": uri, "languageId": lang, "version": 1, "text": text}}
                method = "textDocument/didOpen"
            else:
                params = {"textDocument": {"uri": uri, "version": ver}, "contentChanges": [{"text": text}]}
                method = "textDocument/didChange"
            await _write_msg(s.proc.stdin, {"jsonrpc": "2.0", "method": method, "params": params})
        by_uri: dict[str, list[LspDiagnostic]] = {}
        pending, deadline = set(uri_rel), time.monotonic() + timeout_sec
        if s.supports_pull:
            for uri, rel in uri_rel.items():
                s.req_id += 1
                await _write_msg(s.proc.stdin, {"jsonrpc": "2.0", "id": s.req_id, "method": "textDocument/diagnostic",
                                                "params": {"textDocument": {"uri": uri}}})
                resp = await self._pump_until(
                    s, deadline, target_id=s.req_id, uri_rel=uri_rel, by_uri=by_uri, pending=pending,
                )
                by_uri[uri] = _parse_lsp_items(rel, _as_list(_as_dict(_as_dict(resp).get("result")).get("items")))
                pending.discard(uri)
        if pending:
            await self._pump_until(s, deadline, uri_rel=uri_rel, by_uri=by_uri, pending=pending)
        return f"lsp:{Path(s.cmd[0]).name}", tuple(d for u in uri_rel for d in by_uri.get(u, ()))

    async def aclose(self) -> None:
        for key in list(self._sessions):
            await self._drop(key)


def _read_text_safe(fp: Path) -> str | None:
    try:
        fd = os.open(str(fp), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_FILE_BYTES:
            return None
        raw = os.read(fd, _MAX_FILE_BYTES + 1)
        return None if (len(raw) > _MAX_FILE_BYTES or b"\x00" in raw[:4096]) else raw.decode("utf-8", "replace")
    finally:
        os.close(fd)


def _safe_target(ws: Path, fp: Path) -> Path | None:
    res = fp.resolve(strict=False)
    if not fp.is_symlink() and res.is_file() and res.is_relative_to(ws) and not is_secret_path(str(res), str(ws)):
        return res
    return None


def _resolve_targets(ws: Path, paths: Sequence[str]) -> list[Path]:
    if paths:
        out: list[Path] = []
        for raw in paths:
            if (
                isinstance(cast(object, raw), str) and raw.strip() and "\x00" not in raw
                and (res := _safe_target(ws, Path(raw) if Path(raw).is_absolute() else ws / raw)) is not None
            ):
                out.append(res)
        return out
    targets: list[Path] = []
    for dp, dnames, fnames in os.walk(ws, topdown=True, followlinks=False):
        cur = Path(dp)
        dnames[:] = sorted(d for d in dnames if d not in _SKIP_DIRS and not (cur / d).is_symlink())
        for fn in sorted(fnames):
            if (fp := cur / fn).suffix.lower() in _LANG_BY_EXT and (res := _safe_target(ws, fp)) is not None:
                targets.append(res)
                if len(targets) >= 20:
                    return targets
    return targets


async def _run_cli(argv: list[str], cwd: Path, timeout_sec: float) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=str(cwd), start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        return (proc.returncode or 0), out_b.decode("utf-8", "replace"), err_b.decode("utf-8", "replace")
    except TimeoutError:
        await _reap(proc)
        return 124, "", f"CLI diagnostic timed out after {timeout_sec:.1f}s"
    except asyncio.CancelledError:
        await _reap(proc)
        raise


def _rel(ws: Path, raw_file: str) -> str:
    fp = Path(raw_file).resolve(strict=False)
    return fp.relative_to(ws).as_posix() if fp.is_relative_to(ws) else raw_file


async def _run_cli_fallback(
    ws: Path, targets: Sequence[Path], t_sec: float,
) -> tuple[str, tuple[LspDiagnostic, ...], str]:
    rel_args = [t.relative_to(ws).as_posix() for t in targets]
    if pb := _find_bin(ws, "pyright"):
        _rc, out, err = await _run_cli([pb, "--outputjson", *rel_args], ws, t_sec)
        with contextlib.suppress(ValueError):
            if "generalDiagnostics" in (data := _as_dict(json.loads(out))):
                diags = [
                    LspDiagnostic(
                        _rel(ws, str(it.get("file", ""))),
                        max(1, _to_int(_as_dict(_as_dict(it.get("range")).get("start")).get("line")) + 1),
                        max(1, _to_int(_as_dict(_as_dict(it.get("range")).get("start")).get("character")) + 1),
                        str(it.get("severity", "error")).lower(), str(it.get("rule", "") or ""),
                        "pyright", clean_cut_redact(str(it.get("message", "")))[0],
                    )
                    for raw in _as_list(data.get("generalDiagnostics")) if (it := _as_dict(raw))
                ]
                return "cli:pyright", tuple(diags), clean_cut_redact(err.strip()[:200])[0]
    if rb := _find_bin(ws, "ruff"):
        _rc, out, err = await _run_cli([rb, "check", "--output-format", "json", *rel_args], ws, t_sec)
        with contextlib.suppress(ValueError):
            if isinstance(parsed := cast(object, json.loads(out)), list):
                diags = [
                    LspDiagnostic(
                        _rel(ws, str(it.get("filename", ""))),
                        max(1, _to_int(_as_dict(it.get("location")).get("row"), 1)),
                        max(1, _to_int(_as_dict(it.get("location")).get("column"), 1)), "error",
                        str(it.get("code", "")), "ruff", clean_cut_redact(str(it.get("message", "")))[0],
                    )
                    for raw in cast(list[object], parsed) if (it := _as_dict(raw))
                ]
                return "cli:ruff", tuple(diags), clean_cut_redact(err.strip()[:200])[0]
    return "none", (), "No LSP server or CLI diagnostic tool available"


async def collect_lsp_diagnostics(
    workspace: Path, paths: Sequence[str] = (), *, lsp_client: PersistentLspClient | None = None,
    artifact_store: ArtifactStore | None = None, session_id: str | None = None, run_id: str | None = None,
    timeout_sec: float = 20.0, force_cli_fallback: bool = False,
) -> LspDiagReport:
    """Collect diagnostics via persistent LSP or automatic CLI fallback and persist artifact."""
    t_val = _valid_timeout(timeout_sec)
    ws = norm_path(str(workspace))
    if not ws.is_dir():
        raise ValueError(f"Workspace is not a directory: {workspace}")
    targets = await asyncio.to_thread(_resolve_targets, ws, paths)
    backend, diags, fb, detail = "none", (), False, ""
    if not targets:
        detail = "No matching target files"
    elif not force_cli_fallback:
        owns, cli = lsp_client is None, (lsp_client if lsp_client is not None else PersistentLspClient())
        try:
            backend, diags = await cli.diagnose(ws, targets, timeout_sec=t_val)
        except (FileNotFoundError, TimeoutError, EOFError, OSError, ValueError) as exc:
            fb = True
            backend, diags, cd = await _run_cli_fallback(ws, targets, t_val)
            detail = f"LSP unavailable ({exc}); used CLI fallback" + (f": {cd}" if cd else "")
        finally:
            if owns:
                await cli.aclose()
    else:
        fb = True
        backend, diags, detail = await _run_cli_fallback(ws, targets, t_val)
    err_c, warn_c = sum(d.severity == "error" for d in diags), sum(d.severity == "warning" for d in diags)
    art_id: str | None = None
    if artifact_store is not None and session_id:
        blob = clean_cut_redact(
            LspDiagReport(backend, diags, None, err_c, warn_c, fb, detail).to_json()
        )[0].encode("utf-8")
        art_id = await artifact_store.store_redacted(
            session_id, run_id, "lsp_diag", blob, max(1, (len(blob) + 3) // 4), int(time.time() * 1000),
        )
    return LspDiagReport(backend, diags, art_id, err_c, warn_c, fb, detail)


class LspPluginInvoker:
    """Async PluginInvoker wrapper owning a PersistentLspClient with explicit `aclose()`."""

    def __init__(
        self, workspace: Path, *, lsp_client: PersistentLspClient | None = None,
        artifact_store: ArtifactStore | None = None, session_id: str | None = None, run_id: str | None = None,
    ) -> None:
        self._ws, self._owns = workspace, lsp_client is None
        self._client = lsp_client if lsp_client is not None else PersistentLspClient()
        self._art, self._sid, self._rid = artifact_store, session_id, run_id

    @property
    def client(self) -> PersistentLspClient:
        return self._client

    async def __call__(self, plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        if plugin_id != _PLUGIN_ID or tool_name != "lsp.diagnostics":
            return 1, f"LSP tool unavailable: {plugin_id}:{tool_name}"
        raw_p: object = args.get("paths", [])
        if not isinstance(raw_p, list):
            return 1, "paths must be a list of valid strings"
        p_items = cast(list[object], raw_p)
        if not all(isinstance(x, str) and "\x00" not in x for x in p_items):
            return 1, "paths must be a list of valid strings"
        try:
            tv = _valid_timeout(args.get("timeout_sec", 20.0), lo=0.5, hi=120.0)
        except ValueError as exc:
            return 1, str(exc)
        rep = await collect_lsp_diagnostics(
            self._ws, [cast(str, x) for x in cast(list[object], raw_p)], lsp_client=self._client,
            artifact_store=self._art, session_id=self._sid, run_id=self._rid, timeout_sec=tv,
        )
        return 0, clean_cut_redact(rep.to_json())[0]

    async def aclose(self) -> None:
        if self._owns:
            await self._client.aclose()


def build_lsp_diag_plugin(
    workspace: Path, *, lsp_client: PersistentLspClient | None = None,
    artifact_store: ArtifactStore | None = None, session_id: str | None = None, run_id: str | None = None,
) -> tuple[list[dict[str, Any]], LspPluginInvoker]:
    """Build read-only `lsp.diagnostics` plugin catalog and closeable invoker."""
    cat: list[dict[str, Any]] = [{
        "plugin_id": _PLUGIN_ID, "tool_name": "lsp.diagnostics", "risk_tier": "RO",
        "description": "Collect language server (or CLI fallback) diagnostics for workspace files.",
        "args": {"paths": "list[str]", "timeout_sec": "float"},
    }]
    return cat, LspPluginInvoker(
        workspace, lsp_client=lsp_client, artifact_store=artifact_store, session_id=session_id, run_id=run_id,
    )

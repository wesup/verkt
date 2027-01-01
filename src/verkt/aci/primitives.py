"""Core ACI primitives: shell, file, search, tool_search, call_plugin_tool."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from verkt.aci.schemas import ArtifactReadArgs, CallPluginToolArgs, FileArgs, SearchArgs, ShellArgs, ToolSearchArgs
from verkt.domain import BoundaryFacts, ExecutionGrant, IsolationState, SandboxBackend, TaintLevel
from verkt.domain.security import is_within_any, norm_path

PluginInvoker = Callable[[str, str, dict[str, Any]], Awaitable[tuple[int, str]]]
ArtifactReader = Callable[[str, int, int], Awaitable[tuple[int, str]]]

_PY_SEARCH_SCRIPT = (
    "import fnmatch,os,re,sys\n"
    "rx,root,gp,mx=re.compile(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4])\n"
    "hits=0;files=[root] if os.path.isfile(root) else ["
    "os.path.join(d,f) for d,_,fs in os.walk(root) for f in sorted(fs) if not gp or fnmatch.fnmatch(f,gp)]\n"
    "for fp in files:\n try:\n"
    "  for i,ln in enumerate(open(fp,encoding='utf-8',errors='replace'),1):\n"
    "   if rx.search(ln):\n    sys.stdout.write(f'{fp}:{i}:{ln}');hits+=1\n    if hits>=mx:sys.exit(0)\n"
    " except OSError:pass\n"
)


@dataclass(frozen=True, slots=True)
class ToolExecResult:
    exit_code: int
    output: str
    output_taint: TaintLevel
    boundary_facts: BoundaryFacts
    duration_ms: int


def _host_facts(mode: Literal["ro", "rw_worktree"]) -> BoundaryFacts:
    cfg, ver = IsolationState.CONFIGURED, IsolationState.VERIFIED
    return BoundaryFacts("none", cfg, ver, cfg, True, True, mode)


def _cap(out: bytes, err: bytes, max_bytes: int) -> str:
    buf = out if not err else (out + b"\n[stderr]\n" + err if out else err)
    return buf[:max_bytes].decode("utf-8", errors="replace")


def _res(c: int, out: str, f: BoundaryFacts, t0: float, t: TaintLevel = TaintLevel.TRUSTED_USER) -> ToolExecResult:
    return ToolExecResult(c, out, t, f, max(0, int((time.monotonic() - t0) * 1000)))


def _atomic_write(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".verkt-tmp-", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_checked(raw_path: str, base: str, roots: Sequence[str], label: str) -> Path:
    raw = Path(raw_path)
    target = norm_path(str(raw if raw.is_absolute() else Path(base) / raw))
    if not is_within_any(target, [norm_path(p) for p in roots]):
        raise PermissionError(f"Path {raw_path!r} escapes grant {label} roots")
    return target


class AciPrimitives:
    """Executes the static ACI primitives against an injected SandboxBackend."""

    def __init__(
        self, sandbox: SandboxBackend, plugin_catalog: Sequence[dict[str, Any]] = (),
        plugin_invoker: PluginInvoker | None = None, artifact_reader: ArtifactReader | None = None,
    ) -> None:
        self._sandbox, self._plugin_catalog = sandbox, tuple(plugin_catalog)
        self._plugin_invoker, self._artifact_reader = plugin_invoker, artifact_reader

    def execute_shell(
        self, args: ShellArgs, *, grant: ExecutionGrant, cwd: str, require_ro: bool,
        cancel_event: threading.Event | None = None,
    ) -> ToolExecResult:
        t0 = time.monotonic()
        code, out, err, facts = self._sandbox.run(
            ["/bin/sh", "-c", args.cmd], grant=grant, cwd=cwd, require_ro=(require_ro or args.readonly),
            cancel_event=cancel_event,
        )
        return _res(code, _cap(out, err, grant.limits.max_output_bytes), facts, t0)

    def execute_file(self, args: FileArgs, *, grant: ExecutionGrant, workspace_root: str) -> ToolExecResult:
        t0 = time.monotonic()
        if args.op == "read_range":
            target = _resolve_checked(args.path, workspace_root, (*grant.ro_paths, *grant.rw_paths), "RO")
            if not target.is_file():
                return ToolExecResult(1, f"File not found: {args.path}", TaintLevel.TRUSTED_USER, _host_facts("ro"), 0)
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            s, e = max(1, args.start_line), min(len(lines), args.end_line)
            body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
            capped = body.encode("utf-8")[: grant.limits.max_output_bytes].decode("utf-8", errors="replace")
            return _res(0, capped, _host_facts("ro"), t0)

        target, facts = _resolve_checked(args.path, workspace_root, grant.rw_paths, "RW"), _host_facts("rw_worktree")
        if args.op == "edit_patch":
            if not target.is_file():
                return ToolExecResult(1, f"File not found: {args.path}", TaintLevel.TRUSTED_USER, facts, 0)
            assert args.old_text is not None and args.new_text is not None
            current = target.read_text(encoding="utf-8")
            if (count := current.count(args.old_text)) != 1:
                msg = "old_text not found" if count == 0 else f"old_text matched {count} times (must be unique)"
                return ToolExecResult(1, msg, TaintLevel.TRUSTED_USER, facts, 0)
            _atomic_write(target, current.replace(args.old_text, args.new_text, 1))
            return _res(0, f"patched {target.name}", facts, t0)
        assert args.content is not None
        _atomic_write(target, args.content)
        return _res(0, f"wrote {target.name}", facts, t0)

    def execute_search(
        self, args: SearchArgs, *, grant: ExecutionGrant, cwd: str, cancel_event: threading.Event | None = None,
    ) -> ToolExecResult:
        t0, target = time.monotonic(), _resolve_checked(args.path, cwd, (*grant.ro_paths, *grant.rw_paths), "RO")
        rg_bin = shutil.which("rg")
        if rg_bin:
            argv = [rg_bin, "--line-number", "--no-heading", "--color", "never", "--max-count", str(args.max_results)]
            argv.extend([*(["--glob", args.glob] if args.glob else []), "--", args.pattern, str(target)])
        else:
            py = shutil.which("python3") or "/usr/bin/python3"
            argv = [py, "-c", _PY_SEARCH_SCRIPT, args.pattern, str(target), args.glob or "", str(args.max_results)]
        code, out, err, facts = self._sandbox.run(
            argv, grant=grant, cwd=cwd, require_ro=True, cancel_event=cancel_event,
        )
        code = 0 if (rg_bin and code == 1 and not err) else code
        return _res(code, _cap(out, err, grant.limits.max_output_bytes), facts, t0)

    def execute_tool_search(self, args: ToolSearchArgs) -> ToolExecResult:
        t0, toks = time.monotonic(), [t for t in args.query.lower().split() if t]
        matches = [
            dict(e) for e in self._plugin_catalog
            if all(t in " ".join(str(e.get(k, "")) for k in ("plugin_id", "tool_name", "name", "description")).lower()
                   for t in toks)
        ][: args.limit]
        return _res(0, json.dumps(matches, sort_keys=True, separators=(",", ":")), _host_facts("ro"), t0)

    async def execute_call_plugin(self, args: CallPluginToolArgs) -> ToolExecResult:
        t0, facts = time.monotonic(), _host_facts("ro")
        if self._plugin_invoker is None:
            return ToolExecResult(1, "plugin_invoker not configured", TaintLevel.UNTRUSTED_DATA, facts, 0)
        code, output = await self._plugin_invoker(args.plugin_id, args.tool_name, dict(args.args))
        return _res(code, output, facts, t0, TaintLevel.UNTRUSTED_DATA)

    async def execute_artifact_read(self, args: ArtifactReadArgs) -> ToolExecResult:
        t0, facts = time.monotonic(), _host_facts("ro")
        if self._artifact_reader is None:
            return ToolExecResult(1, "artifact_reader not configured", TaintLevel.UNTRUSTED_DATA, facts, 0)
        code, output = await self._artifact_reader(args.artifact_id, args.offset, args.limit)
        return _res(code, output, facts, t0, TaintLevel.UNTRUSTED_DATA)

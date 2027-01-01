"""AST & linear-time regex repository map plugin for Verkt (RO tool `repo.map`)."""

from __future__ import annotations

import ast
import asyncio
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from verkt.aci.primitives import PluginInvoker
from verkt.domain.security import norm_path
from verkt.security.pep import is_secret_path
from verkt.security.sanitizer import clean_cut_redact

_PLUGIN_ID = "repo"
_TRUNCATION_MARKER = "\n... [truncated]"
_MAX_LINE_SCAN_CHARS = 512
_MAX_SIG_CHARS = 96

SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".ruff_cache", ".mypy_cache", "dist", "build", ".verkt", ".ssh", ".aws", ".gnupg",
})
_PY_EXTS = frozenset({".py", ".pyi"})
_TS_JS_EXTS = frozenset({".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"})
_GO_EXTS = frozenset({".go"})
_RUST_EXTS = frozenset({".rs"})
_SQL_EXTS = frozenset({".sql"})
_SUPPORTED_EXTS = _PY_EXTS | _TS_JS_EXTS | _GO_EXTS | _RUST_EXTS | _SQL_EXTS

# Strictly linear-time regexes (zero nested quantifiers, bounded token lengths, LR-003).
_TS_TYPE_RE = re.compile(
    r"^[ \t]{0,16}(?:export[ \t]+)?(?:default[ \t]+)?(?:abstract[ \t]+)?"
    r"(class|interface|type|enum)[ \t]+([A-Za-z_$][A-Za-z0-9_$]{0,127})"
)
_TS_FUNC_RE = re.compile(
    r"^[ \t]{0,16}(?:export[ \t]+)?(?:default[ \t]+)?(?:async[ \t]+)?"
    r"function[ \t]+([A-Za-z_$][A-Za-z0-9_$]{0,127})[ \t]*(\([^)\n]{0,120}\))?"
)
_TS_EXPORT_CONST_RE = re.compile(r"^[ \t]{0,16}export[ \t]+const[ \t]+([A-Za-z_$][A-Za-z0-9_$]{0,127})")
_GO_FUNC_RE = re.compile(
    r"^func[ \t]+(?:\([^)\n]{1,80}\)[ \t]+)?([A-Za-z_][A-Za-z0-9_]{0,127})(\([^)\n]{0,120}\))"
)
_GO_TYPE_RE = re.compile(r"^type[ \t]+([A-Za-z_][A-Za-z0-9_]{0,127})[ \t]+(struct|interface)\b")
_RUST_FN_RE = re.compile(
    r"^[ \t]{0,16}(?:pub(?:\([^)\n]{1,32}\))?[ \t]+)?(?:async[ \t]+)?(?:unsafe[ \t]+)?"
    r"fn[ \t]+([A-Za-z_][A-Za-z0-9_]{0,127})(?:<[^>\n]{1,64}>)?(\([^)\n]{0,120}\))"
)
_RUST_ITEM_RE = re.compile(
    r"^[ \t]{0,16}(?:pub(?:\([^)\n]{1,32}\))?[ \t]+)?(struct|enum|trait)[ \t]+([A-Za-z_][A-Za-z0-9_]{0,127})"
)
_SQL_CREATE_RE = re.compile(
    r"^[ \t]{0,16}CREATE[ \t]+(?:OR[ \t]+REPLACE[ \t]+)?(?:TEMP(?:ORARY)?[ \t]+)?"
    r"(?:UNIQUE[ \t]+)?(?:VIRTUAL[ \t]+)?(TABLE|VIEW|FUNCTION|INDEX)[ \t]+"
    r"(?:IF[ \t]+NOT[ \t]+EXISTS[ \t]+)?([A-Za-z_\"`\[\]][A-Za-z0-9_.\"`\[\]]{0,127})",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RepoSymbol:
    rel_path: str
    kind: str
    name: str
    signature: str
    line: int


@dataclass(frozen=True, slots=True)
class RepoMapResult:
    text: str
    files_scanned: int
    files_cached: int
    files_included: int
    symbols_total: int
    estimated_tokens: int
    truncated: bool


class RepoMapCache:
    """In-memory symbol cache keyed by (rel_path, mtime_ns, size)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[int, int, tuple[RepoSymbol, ...]]] = {}

    def get(self, rel_path: str, mtime_ns: int, size: int) -> tuple[RepoSymbol, ...] | None:
        entry = self._entries.get(rel_path)
        return entry[2] if entry is not None and entry[0] == mtime_ns and entry[1] == size else None

    def put(self, rel_path: str, mtime_ns: int, size: int, symbols: tuple[RepoSymbol, ...]) -> None:
        self._entries[rel_path] = (mtime_ns, size, symbols)

    def evict_missing(self, live_rel_paths: set[str]) -> None:
        for k in [k for k in self._entries if k not in live_rel_paths]:
            del self._entries[k]

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def _compact(text: str, limit: int = _MAX_SIG_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def _unparse_node(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return _compact(ast.unparse(node), 40)
    except Exception:
        return ""


def _func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    parts: list[str] = []
    pos_args = list(args.posonlyargs) + list(args.args)
    first_default = len(pos_args) - len(args.defaults)
    for idx, arg in enumerate(pos_args):
        if idx == 0 and arg.arg in ("self", "cls"):
            continue
        ann = f": {_unparse_node(arg.annotation)}" if arg.annotation else ""
        parts.append(f"{arg.arg}{ann}{'=...' if idx >= first_default else ''}")
    if args.vararg is not None:
        parts.append(f"*{args.vararg.arg}")
    for kw, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=False):
        ann = f": {_unparse_node(kw.annotation)}" if kw.annotation else ""
        parts.append(f"{kw.arg}{ann}{'=...' if kw_def is not None else ''}")
    if args.kwarg is not None:
        parts.append(f"**{args.kwarg.arg}")
    ret = f" -> {_unparse_node(node.returns)}" if node.returns else ""
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    return _compact(f"{prefix}({', '.join(parts)}){ret}")


def _extract_python(rel_path: str, source: str) -> tuple[RepoSymbol, ...]:
    try:
        tree = ast.parse(source, filename=rel_path)
    except (SyntaxError, ValueError):
        return ()
    out: list[RepoSymbol] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(b for b in (_unparse_node(x) for x in node.bases) if b)
            out.append(RepoSymbol(rel_path, "class", node.name, _compact(f"({bases})" if bases else ""), node.lineno))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.append(RepoSymbol(rel_path, "method", f"{node.name}.{item.name}", _func_sig(item), item.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(RepoSymbol(rel_path, "function", node.name, _func_sig(node), node.lineno))
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper() and any(c.isalpha() for c in tgt.id):
                    out.append(RepoSymbol(rel_path, "const", tgt.id, "", node.lineno))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            ann = _unparse_node(node.annotation)
            if node.target.id.isupper() or ann:
                out.append(RepoSymbol(rel_path, "const", node.target.id, f": {ann}" if ann else "", node.lineno))
    return tuple(out)


def _extract_regex(rel_path: str, suffix: str, source: str) -> tuple[RepoSymbol, ...]:
    out: list[RepoSymbol] = []
    for lineno, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line[:_MAX_LINE_SCAN_CHARS]
        if suffix in _TS_JS_EXTS:
            if m := _TS_TYPE_RE.match(line):
                out.append(RepoSymbol(rel_path, m.group(1), m.group(2), "", lineno))
            elif m := _TS_FUNC_RE.match(line):
                out.append(RepoSymbol(rel_path, "function", m.group(1), _compact(m.group(2) or "()"), lineno))
            elif m := _TS_EXPORT_CONST_RE.match(line):
                out.append(RepoSymbol(rel_path, "const", m.group(1), "", lineno))
        elif suffix in _GO_EXTS:
            if m := _GO_FUNC_RE.match(line):
                out.append(RepoSymbol(rel_path, "function", m.group(1), _compact(m.group(2)), lineno))
            elif m := _GO_TYPE_RE.match(line):
                out.append(RepoSymbol(rel_path, m.group(2), m.group(1), "", lineno))
        elif suffix in _RUST_EXTS:
            if m := _RUST_FN_RE.match(line):
                out.append(RepoSymbol(rel_path, "function", m.group(1), _compact(m.group(2)), lineno))
            elif m := _RUST_ITEM_RE.match(line):
                out.append(RepoSymbol(rel_path, m.group(1), m.group(2), "", lineno))
        elif suffix in _SQL_EXTS and (m := _SQL_CREATE_RE.match(line)):
            out.append(RepoSymbol(rel_path, m.group(1).lower(), m.group(2).strip("\"`[]"), "", lineno))
    return tuple(out)


def _read_and_extract(
    full_path: Path, rel_path: str, max_file_bytes: int, cache: RepoMapCache | None,
) -> tuple[tuple[RepoSymbol, ...] | None, bool]:
    try:
        fd = os.open(str(full_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None, False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_file_bytes:
            return None, False
        if cache is not None and (cached := cache.get(rel_path, st.st_mtime_ns, st.st_size)) is not None:
            return cached, True
        chunks: list[bytes] = []
        total = 0
        while total <= max_file_bytes and (chunk := os.read(fd, min(65_536, max_file_bytes + 1 - total))):
            chunks.append(chunk)
            total += len(chunk)
        raw = b"".join(chunks)
        if len(raw) > max_file_bytes or b"\x00" in raw[:4096]:
            return None, False
        text, suffix = raw.decode("utf-8", errors="replace"), full_path.suffix.lower()
        syms = _extract_python(rel_path, text) if suffix in _PY_EXTS else _extract_regex(rel_path, suffix, text)
        if cache is not None:
            cache.put(rel_path, st.st_mtime_ns, st.st_size, syms)
        return syms, False
    finally:
        os.close(fd)


def _format_bounded(ranked: list[tuple[str, tuple[RepoSymbol, ...]]], max_tokens: int) -> tuple[str, int, bool]:
    char_budget, reserve = max_tokens * 4, len(_TRUNCATION_MARKER)
    lines: list[str] = []
    used_chars, files_included, truncated = 0, 0, False

    def _try_append(line: str) -> bool:
        nonlocal used_chars
        add_len = len(line) + (1 if lines else 0)
        if used_chars + add_len > max(0, char_budget - reserve):
            return False
        lines.append(line)
        used_chars += add_len
        return True

    for rel_path, syms in ranked:
        if not _try_append(f"{rel_path}:"):
            truncated = True
            break
        files_included += 1
        for sym in syms:
            sig_part = f" {sym.signature}" if sym.signature else ""
            if not _try_append(f"  L{sym.line} {sym.kind} {sym.name}{sig_part}"):
                truncated = True
                break
        if truncated:
            break

    text = "\n".join(lines)
    if truncated:
        if len(text) + reserve <= char_budget:
            text = (text + _TRUNCATION_MARKER) if text else _TRUNCATION_MARKER.lstrip("\n")
        else:
            text = _TRUNCATION_MARKER.lstrip("\n")[:char_budget]
    return text, files_included, truncated


def build_repo_map(
    workspace: Path,
    *,
    max_tokens: int = 2000,
    focus_paths: Sequence[str] = (),
    cache: RepoMapCache | None = None,
    max_files: int = 2000,
    max_file_bytes: int = 262_144,
) -> RepoMapResult:
    """Walk workspace safely and build a deterministic, token-bounded symbol map."""
    if not isinstance(cast(object, workspace), Path):
        raise ValueError("workspace must be a Path")
    for label, val in (("max_tokens", max_tokens), ("max_files", max_files), ("max_file_bytes", max_file_bytes)):
        if type(val) is not int or val < 1:
            raise ValueError(f"{label} must be a positive int")
    ws_root = norm_path(str(workspace))
    if not ws_root.is_dir():
        raise ValueError(f"Workspace is not a directory: {workspace}")

    focus_norm = tuple(
        p.replace("\\", "/").strip().lstrip("./").rstrip("/")
        for p in focus_paths
        if isinstance(cast(object, p), str) and p.strip() and "\x00" not in p
    )
    per_file: list[tuple[str, tuple[RepoSymbol, ...]]] = []
    live_rel_paths: set[str] = set()
    files_scanned, files_cached, walk_capped = 0, 0, False

    for dirpath, dirnames, filenames in os.walk(ws_root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not (cur_dir / d).is_symlink())
        for fname in sorted(filenames):
            if files_scanned >= max_files:
                walk_capped = True
                break
            full_path = cur_dir / fname
            if full_path.suffix.lower() not in _SUPPORTED_EXTS or full_path.is_symlink():
                continue
            resolved = full_path.resolve(strict=False)
            if not resolved.is_relative_to(ws_root) or is_secret_path(str(resolved), str(ws_root)):
                continue
            rel_path = resolved.relative_to(ws_root).as_posix()
            syms, was_cached = _read_and_extract(full_path, rel_path, max_file_bytes, cache)
            if syms is None:
                continue
            files_scanned += 1
            files_cached += int(was_cached)
            live_rel_paths.add(rel_path)
            if syms:
                per_file.append((rel_path, syms))
        if walk_capped:
            break

    if cache is not None and not walk_capped:
        cache.evict_missing(live_rel_paths)

    def _focus_rank(rel: str) -> int:
        return 0 if any(rel == fp or rel.startswith(f"{fp}/") for fp in focus_norm) else 1

    ranked = sorted(per_file, key=lambda item: (_focus_rank(item[0]), -len(item[1]), item[0]))
    symbols_total = sum(len(syms) for _, syms in ranked)
    text, files_included, truncated = _format_bounded(ranked, max_tokens)
    est_tokens = (len(text) + 3) // 4 if text else 0
    return RepoMapResult(
        text, files_scanned, files_cached, files_included, symbols_total, est_tokens, truncated or walk_capped,
    )


def build_repo_map_plugin(
    workspace: Path, *, cache: RepoMapCache | None = None,
) -> tuple[list[dict[str, Any]], PluginInvoker]:
    """Build read-only `repo.map` plugin catalog and async invoker."""
    shared_cache = cache if cache is not None else RepoMapCache()
    catalog: list[dict[str, Any]] = [{
        "plugin_id": _PLUGIN_ID, "tool_name": "repo.map", "risk_tier": "RO",
        "description": "Build a deterministic AST/regex symbol map of the workspace.",
        "args": {"max_tokens": "int", "focus_paths": "list[str]"},
    }]

    async def _invoke(plugin_id: str, tool_name: str, args: dict[str, Any]) -> tuple[int, str]:
        if plugin_id != _PLUGIN_ID or tool_name != "repo.map":
            return 1, f"Repo map tool unavailable: {plugin_id}:{tool_name}"
        raw_max = args.get("max_tokens", 2000)
        if type(raw_max) is not int or not (16 <= raw_max <= 16_000):
            return 1, "max_tokens must be an int in 16..16000"
        raw_focus: object = args.get("focus_paths", [])
        if not isinstance(raw_focus, list):
            return 1, "focus_paths must be a list of strings"
        focus_items = cast(list[object], raw_focus)
        if not all(isinstance(x, str) and "\x00" not in x for x in focus_items):
            return 1, "focus_paths must contain valid strings"
        focus_tuple = tuple(cast(str, x) for x in focus_items)
        try:
            res = await asyncio.to_thread(
                build_repo_map, workspace, max_tokens=raw_max, focus_paths=focus_tuple, cache=shared_cache,
            )
        except (OSError, ValueError) as exc:
            return 1, f"repo.map failed: {exc}"
        return 0, clean_cut_redact(res.text)[0]

    return catalog, _invoke

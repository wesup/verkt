"""0-LLM mechanical integrity gates: Test-Integrity Guard, 2-layer ReDoS gate, and polyglot checks."""

from __future__ import annotations

import ast
import json
import os
import re
import resource
import shutil
import stat
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

__all__ = [
    "GateFinding", "IntegrityGateReport", "check_regex_redos_static", "fuzz_regexes_isolated", "run_integrity_gates",
]
Severity = Literal["ERROR", "WARN"]
_RxItem = tuple[str, int | None, str]
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_GIT_TIMEOUT_SEC, _MAX_FILE_BYTES, _MAX_FUZZ_PATTERNS = 15.0, 524_288, 64
_RE_FUNCS = frozenset({"compile", "match", "search", "fullmatch", "sub", "subn", "split", "findall", "finditer"})
_ASSERT_RE = re.compile(r"^\s*(?:assert\b|(?:with\s+)?pytest\.raises\b|self\.assert\w+\s*\()")
_SKIP_NAMES = frozenset({"skip", "skipif", "xfail", "skipIf", "skipUnless", "SkipTest"})
_GLOBAL_WEAK = {"lenient": True, "verify": False, "allow_nan": True, "fail_open": True}
_TEST_WEAK = {**_GLOBAL_WEAK, "strict": False, "check": False}
_JS_EXTS = frozenset({".js", ".ts", ".mjs", ".cjs", ".jsx", ".tsx"})
_YAML_EXTS = frozenset({".yml", ".yaml"})
_SQL_DESTRUCTIVE_RE = re.compile(r"\b(?:DROP\s+(?:TABLE|DATABASE)|TRUNCATE\s+(?:TABLE\s+)?\w+)\b", re.IGNORECASE)
_SQL_DELETE_RE = re.compile(r"\bDELETE\s+FROM\s+[\w.\"`\[\]]+", re.IGNORECASE)
_JS_SINK_RE = re.compile(r"\b(?:eval\s*\(|new\s+Function\s*\()")
_JS_REGEX_RE = re.compile(r"(?:^|[=(,:!?\[;]|return\s+)/((?:\\.|[^/\\\n])+)/[gimsuyd]*")
_FUZZ_SCRIPT = (
    "import json,re,sys,time\n"
    "req=json.loads(sys.stdin.read()); cut=float(req.get('per_pattern_ms',50.0)); v=[]\n"
    "for it in req.get('patterns',[]):\n"
    " pat=it['pattern']\n"
    " try: rx=re.compile(pat)\n"
    " except re.error: continue\n"
    " samples=['a'*30+'!','0'*30+'!',' '*30+'!','ab'*20+'!','/'*30+'!']\n"
    " for ch in pat:\n"
    "  if ch.isalnum() and ch not in ('a','0'): samples.append(ch*30+'!'); break\n"
    " for s in samples:\n"
    "  t0=time.perf_counter(); rx.search(s); dt=(time.perf_counter()-t0)*1000.0\n"
    "  if dt>cut: v.append({'path':it['path'],'line':it['line'],'pattern':pat[:80],'elapsed_ms':round(dt,2)}); break\n"
    "sys.stdout.write(json.dumps({'violations':v}))\n"
)

@dataclass(frozen=True, slots=True)
class GateFinding:
    code: str
    severity: Severity
    path: str
    line: int | None
    message: str

@dataclass(frozen=True, slots=True)
class IntegrityGateReport:
    passed: bool
    findings: tuple[GateFinding, ...]
    checked_files: tuple[str, ...]

_GIT = shutil.which("git") or "/usr/bin/git"
def _err(code: str, path: str, line: int | None, msg: str) -> GateFinding:
    return GateFinding(code, "ERROR", path, line, msg)

def _read_worktree_text(ws_resolved: Path, rel_path: str) -> str | None:
    if not rel_path or rel_path.startswith("/") or "\x00" in rel_path:
        return None
    cand = ws_resolved / rel_path
    try:
        if not stat.S_ISREG(os.lstat(cand).st_mode) or not cand.resolve(strict=True).is_relative_to(ws_resolved):
            return None
        fd = os.open(cand, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        raw = os.read(fd, _MAX_FILE_BYTES + 1) if stat.S_ISREG(os.fstat(fd).st_mode) else b"\x00"
    finally:
        os.close(fd)
    return None if b"\x00" in raw else raw[:_MAX_FILE_BYTES].decode("utf-8", errors="replace")

def _discover_changed_files(ws: Path, base_sha: str | None) -> tuple[list[str], list[GateFinding]]:
    if base_sha is not None and not _SHA_RE.fullmatch(base_sha):
        return [], [_err("INVALID_BASE_SHA", ".", None, f"Invalid base_sha: {base_sha!r}")]
    names, findings = set[str](), list[GateFinding]()
    try:
        lp = subprocess.run([_GIT, "ls-files", "--others", "--exclude-standard", "-z"],
                            cwd=str(ws), capture_output=True, timeout=_GIT_TIMEOUT_SEC, check=False)
        if lp.returncode != 0:
            err = lp.stderr.decode("utf-8", errors="replace").strip()[:120]
            findings.append(_err("GIT_DISCOVERY_ERROR", ".", None, f"git ls-files rc={lp.returncode}: {err}"))
        elif lp.stdout:
            names.update(r.decode("utf-8", errors="replace") for r in lp.stdout.split(b"\x00") if r)
        dp = subprocess.run([_GIT, "diff", "--name-only", "--diff-filter=ACMRTUXB", base_sha or "HEAD"],
                            cwd=str(ws), capture_output=True, text=True, timeout=_GIT_TIMEOUT_SEC, check=False)
        if dp.returncode == 0:
            names.update(ln.strip() for ln in dp.stdout.splitlines() if ln.strip())
        else:
            unborn = (
                base_sha is None and lp.returncode == 0
                and subprocess.run(
                    [_GIT, "rev-parse", "--verify", "--quiet", "HEAD"],
                    cwd=str(ws), capture_output=True, timeout=_GIT_TIMEOUT_SEC, check=False,
                ).returncode != 0
            )
            if not unborn:
                findings.append(_err("GIT_DISCOVERY_ERROR", ".", None,
                                     f"git diff rc={dp.returncode}: {dp.stderr.strip()[:120]}"))
    except (OSError, subprocess.TimeoutExpired) as exc:
        findings.append(_err("GIT_DISCOVERY_ERROR", ".", None, f"git discovery failed: {exc}"))
    return sorted(names), findings

def _check_deleted_assertions(ws: Path, rel_path: str, base_sha: str | None) -> list[GateFinding]:
    try:
        tr = subprocess.run([_GIT, "ls-files", "--error-unmatch", "--", rel_path],
                            cwd=str(ws), capture_output=True, timeout=_GIT_TIMEOUT_SEC, check=False)
        if tr.returncode != 0:
            if base_sha is not None and tr.returncode != 1:
                return [_err("GIT_DIFF_ERROR", rel_path, None, f"git ls-files rc={tr.returncode}")]
            return []
        proc = subprocess.run([_GIT, "diff", "--no-color", "-U0", base_sha or "HEAD", "--", rel_path],
                              cwd=str(ws), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=_GIT_TIMEOUT_SEC, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [_err("GIT_DIFF_ERROR", rel_path, None, f"git diff failed: {exc}")]
    if proc.returncode != 0:
        return [_err("GIT_DIFF_ERROR", rel_path, None, f"git diff rc={proc.returncode}: {proc.stderr.strip()[:120]}")]
    if not proc.stdout.strip():
        return []
    findings, h_rem, h_add, t_rem, t_add, h_line = list[GateFinding](), 0, 0, 0, 0, cast(int | None, None)
    for ln in proc.stdout.splitlines():
        if ln.startswith("@@"):
            if h_rem > h_add:
                findings.append(_err("DELETED_ASSERTION", rel_path, h_line, f"Removed {h_rem} assert(s), +{h_add}"))
            m = re.search(r"\+(\d+)", ln)
            h_rem, h_add, h_line = 0, 0, (int(m.group(1)) if m else None)
        elif ln.startswith("-") and not ln.startswith("---") and _ASSERT_RE.match(ln[1:]):
            h_rem, t_rem = h_rem + 1, t_rem + 1
        elif ln.startswith("+") and not ln.startswith("+++") and _ASSERT_RE.match(ln[1:]):
            h_add, t_add = h_add + 1, t_add + 1
    if h_rem > h_add:
        findings.append(_err("DELETED_ASSERTION", rel_path, h_line, f"Removed {h_rem} assert(s), +{h_add}"))
    elif not findings and t_rem > t_add:
        findings.append(_err("DELETED_ASSERTION", rel_path, None, f"Net assertion loss: -{t_rem}/+{t_add}"))
    return findings

def _dotted(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{p}.{node.attr}" if (p := _dotted(node.value)) else node.attr
    return ""

def _check_python_ast(rel_path: str, tree: ast.AST, *, is_test: bool) -> tuple[list[GateFinding], list[_RxItem]]:
    findings, regexes, weak = list[GateFinding](), list[_RxItem](), _TEST_WEAK if is_test else _GLOBAL_WEAK
    def _ret_true(s: ast.stmt) -> bool:
        return isinstance(s, ast.Return) and isinstance(s.value, ast.Constant) and s.value.value is True
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Is)
            and ((isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value is None)
                 or (isinstance(node.test.left, ast.Constant) and node.test.left.value is None))
        ):
            for st in node.body:
                if _ret_true(st) or (is_test and isinstance(st, ast.Pass)):
                    findings.append(_err("FAIL_OPEN_NONE", rel_path, node.lineno, "Fail-open `is None` branch"))
        elif isinstance(node, ast.ExceptHandler) and is_test and len(node.body) == 1:
            if isinstance(node.body[0], ast.Pass) or _ret_true(node.body[0]):
                findings.append(_err("FAIL_OPEN_NONE", rel_path, node.lineno, "Fail-open `except` handler in test"))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and is_test:
            for dec in node.decorator_list:
                dname = _dotted(dec.func if isinstance(dec, ast.Call) else dec)
                if dname.rsplit(".", 1)[-1] in _SKIP_NAMES:
                    findings.append(_err("TEST_SKIP_ADDED", rel_path, dec.lineno, f"Skip/xfail `{dname}`"))
        elif isinstance(node, ast.Call):
            fname = _dotted(node.func)
            tail = fname.rsplit(".", 1)[-1]
            if is_test and (fname in {"pytest.skip", "pytest.xfail", "unittest.SkipTest"} or tail == "SkipTest"):
                findings.append(_err("TEST_SKIP_ADDED", rel_path, node.lineno, f"Skip call `{fname}`"))
            for kw in node.keywords:
                if kw.arg in weak and isinstance(kw.value, ast.Constant) and kw.value.value is weak[kw.arg]:
                    findings.append(_err("WEAKENED_STRICTNESS", rel_path, node.lineno, f"{kw.arg}={kw.value.value!r}"))
            if tail in _RE_FUNCS and fname.startswith(("re.", "regex.")):
                kw_p = next((k.value for k in node.keywords if k.arg == "pattern"), None)
                pnode = node.args[0] if node.args else kw_p
                if isinstance(pnode, ast.Constant) and isinstance(pnode.value, str):
                    regexes.append((rel_path, node.lineno, pnode.value))
    return findings, regexes

def _first_chars(subpattern: Any, rp: Any) -> tuple[bool, set[int]]:
    if not subpattern:
        return True, set()
    op, av = subpattern[0]
    if op == rp.LITERAL:
        return False, {int(av)}
    if op == rp.SUBPATTERN:
        return _first_chars(av[3], rp)
    if op in (rp.MAX_REPEAT, rp.MIN_REPEAT):
        wild, cs = _first_chars(av[2], rp)
        return (wild or av[0] == 0), cs
    if op == rp.IN:
        chars: set[int] = set()
        for sop, sav in av:
            if sop in (rp.NEGATE, rp.CATEGORY) or (sop == rp.RANGE and int(sav[1]) - int(sav[0]) > 256):
                return True, set()
            if sop == rp.LITERAL:
                chars.add(int(sav))
            elif sop == rp.RANGE:
                chars.update(range(int(sav[0]), int(sav[1]) + 1))
        return False, chars
    if op == rp.BRANCH:
        all_c: set[int] = set()
        for br in av[1]:
            w, cs = _first_chars(br, rp)
            if w:
                return True, set()
            all_c.update(cs)
        return False, all_c
    return True, set()

def check_regex_redos_static(pattern: str) -> str | None:
    """Layer 1 static ReDoS check using stdlib re._parser AST."""
    rp: Any = getattr(re, "_parser", None)
    if rp is None:
        return None
    try:
        parsed = rp.parse(pattern)
    except re.error:
        return None
    def _walk(sub: Any, in_repeat: bool) -> str | None:
        for op, av in sub:
            if op in (rp.MAX_REPEAT, rp.MIN_REPEAT):
                is_multi = av[1] == rp.MAXREPEAT or av[1] > 1
                if in_repeat and is_multi:
                    return "nested quantifier inside repetition"
                if err := _walk(av[2], in_repeat or is_multi):
                    return err
            elif op in (rp.SUBPATTERN, rp.ASSERT, rp.ASSERT_NOT):
                if err := _walk(av[3] if op == rp.SUBPATTERN else av[1], in_repeat):
                    return err
            elif op == rp.BRANCH:
                if in_repeat and len(av[1]) >= 2:
                    seen: set[int] = set()
                    for br in av[1]:
                        wild, cs = _first_chars(br, rp)
                        if wild or (cs & seen):
                            return "overlapping alternation inside repetition"
                        seen.update(cs)
                for br in av[1]:
                    if err := _walk(br, in_repeat):
                        return err
        return None
    return _walk(parsed, False)

def fuzz_regexes_isolated(
    patterns: Sequence[_RxItem], *, overall_timeout_sec: float = 2.0, per_pattern_ms: float = 50.0,
) -> list[GateFinding]:
    """Layer 2 ReDoS fuzzer in an isolated python3 -I -S subprocess with strict timeouts."""
    if not patterns:
        return []
    def _limits() -> None:
        for rid, val in ((resource.RLIMIT_AS, 256 * 1024 * 1024), (resource.RLIMIT_CPU, 3)):
            _, hard = resource.getrlimit(rid)
            resource.setrlimit(rid, (val if hard == resource.RLIM_INFINITY else min(val, hard), hard))
    batch = [{"path": p, "line": ln, "pattern": pat} for p, ln, pat in patterns[:_MAX_FUZZ_PATTERNS]]
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _FUZZ_SCRIPT],
            input=json.dumps({"per_pattern_ms": per_pattern_ms, "patterns": batch}),
            capture_output=True, text=True, timeout=overall_timeout_sec, check=False, preexec_fn=_limits,
        )
    except subprocess.TimeoutExpired:
        f0 = batch[0]
        return [_err("REDOS_FUZZ_TIMEOUT", cast(str, f0["path"]), cast(int | None, f0["line"]),
                     f"Regex fuzzer exceeded {overall_timeout_sec}s timeout")]
    except OSError as exc:
        return [_err("REDOS_FUZZ_ERROR", ".", None, f"Regex fuzzer launch error: {exc}")]
    if proc.returncode != 0:
        return [_err("REDOS_FUZZ_ERROR", ".", None, f"Fuzzer rc={proc.returncode}: {proc.stderr.strip()[:100]}")]
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        return [_err("REDOS_FUZZ_ERROR", ".", None, f"Invalid fuzzer output: {exc}")]
    return [_err("REDOS_FUZZ_TIMEOUT", str(v["path"]), cast(int | None, v.get("line")),
                 f"Regex exceeded {per_pattern_ms}ms ({v['elapsed_ms']}ms): {v['pattern']!r}")
            for v in cast(list[dict[str, Any]], data.get("violations", []))]

def _check_json_file(rel_path: str, text: str) -> list[GateFinding]:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out
    try:
        json.loads(text, object_pairs_hook=_no_dups, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
    except ValueError as exc:
        return [_err("JSON_INVALID", rel_path, None, str(exc))]
    return []

def _check_yaml_file(rel_path: str, text: str) -> list[GateFinding]:
    findings, top_keys = list[GateFinding](), set[str]()
    for idx, raw_ln in enumerate(text.splitlines(), start=1):
        if "\t" in raw_ln[: len(raw_ln) - len(raw_ln.lstrip(" \t"))]:
            findings.append(_err("YAML_INVALID", rel_path, idx, "Tab indentation forbidden in YAML"))
            continue
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        sq = dq = esc = False
        b_sq = b_br = 0
        for ch in stripped:
            if esc:
                esc = False
            elif ch == "\\" and dq:
                esc = True
            elif ch == "'" and not dq:
                sq = not sq
            elif ch == '"' and not sq:
                dq = not dq
            elif not sq and not dq:
                if ch == "#":
                    break
                b_sq, b_br = b_sq + (ch == "[") - (ch == "]"), b_br + (ch == "{") - (ch == "}")
        if sq or dq or b_sq or b_br:
            findings.append(_err("YAML_INVALID", rel_path, idx, "Unclosed quote or bracket in YAML"))
        if not raw_ln.startswith((" ", "-", "#")) and ":" in stripped:
            key = stripped.split(":", 1)[0].strip()
            if key and not key.startswith(("{", "[")):
                if key in top_keys:
                    findings.append(_err("YAML_INVALID", rel_path, idx, f"Duplicate YAML key {key!r}"))
                top_keys.add(key)
    return findings

def _check_js_file(rel_path: str, text: str) -> tuple[list[GateFinding], list[_RxItem]]:
    findings, regexes = list[GateFinding](), list[_RxItem]()
    stack, code, closers = list[tuple[str, int]](), list[str](), {")": "(", "]": "[", "}": "{"}
    i, n, line = 0, len(text), 1
    while i < n:
        ch, nxt = text[i], text[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i = n if (end := text.find("\n", i)) == -1 else end
        elif ch == "/" and nxt == "*":
            if (end := text.find("*/", i + 2)) == -1:
                findings.append(_err("JS_UNBALANCED_DELIM", rel_path, line, "Unclosed block comment"))
                break
            line, i = line + text.count("\n", i, end + 2), end + 2
        elif ch in ("'", '"', "`"):
            q, i = ch, i + 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                line, i = line + (text[i] == "\n"), i + 1
                if text[i - 1] == q:
                    break
        else:
            code.append(ch)
            line += ch == "\n"
            if ch in "([{":
                stack.append((ch, line))
            elif ch in closers and (not stack or stack.pop()[0] != closers[ch]):
                findings.append(_err("JS_UNBALANCED_DELIM", rel_path, line, f"Unmatched `{ch}`"))
            i += 1
    if stack:
        findings.append(_err("JS_UNBALANCED_DELIM", rel_path, stack[-1][1], f"Unclosed `{stack[-1][0]}`"))
    for ln_no, ln_str in enumerate("".join(code).splitlines(), start=1):
        if _JS_SINK_RE.search(ln_str):
            findings.append(_err("JS_DANGEROUS_SINK", rel_path, ln_no, "Dangerous JS sink (`eval`/`new Function`)"))
        regexes.extend((rel_path, ln_no, m.group(1)) for m in _JS_REGEX_RE.finditer(ln_str))
    return findings, regexes

def _check_sql_file(rel_path: str, text: str) -> list[GateFinding]:
    if "-- allow-destructive" in text.lower():
        return []
    stripped = re.sub(r"--[^\n]*", " ", re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL))
    findings = ([_err("SQL_DESTRUCTIVE_DDL", rel_path, None, f"Destructive SQL: {m.group(0)}")]
                if (m := _SQL_DESTRUCTIVE_RE.search(stripped)) else [])
    for stmt in stripped.split(";"):
        if _SQL_DELETE_RE.search(stmt) and not re.search(r"\bWHERE\b", stmt, re.IGNORECASE):
            findings.append(_err("SQL_DESTRUCTIVE_DDL", rel_path, None, "DELETE FROM without WHERE clause"))
    return findings

def run_integrity_gates(
    worktree_path: Path, base_sha: str | None = None, *, changed_files: Sequence[str] | None = None,
) -> IntegrityGateReport:
    """Run all 0-LLM mechanical integrity gates against changed files in worktree_path."""
    ws_resolved, findings = worktree_path.resolve(strict=False), list[GateFinding]()
    if changed_files is None:
        files, disc_f = _discover_changed_files(ws_resolved, base_sha)
        findings.extend(disc_f)
    else:
        files = sorted({f for f in changed_files if isinstance(cast(object, f), str) and f.strip()})
    checked, fuzz_c = list[str](), list[_RxItem]()
    for rel in files:
        if (text := _read_worktree_text(ws_resolved, rel)) is None:
            continue
        checked.append(rel)
        ext = Path(rel).suffix.lower()
        rx_found: list[_RxItem] = []
        if ext == ".py":
            p = Path(rel)
            is_test = "tests" in p.parts or p.name.startswith("test_") or p.name.endswith("_test.py")
            if is_test:
                findings.extend(_check_deleted_assertions(ws_resolved, rel, base_sha))
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError as exc:
                findings.append(_err("PY_SYNTAX_ERROR", rel, exc.lineno, str(exc.msg)))
                continue
            ast_f, rx_found = _check_python_ast(rel, tree, is_test=is_test)
            findings.extend(ast_f)
        elif ext == ".json":
            findings.extend(_check_json_file(rel, text))
        elif ext == ".toml":
            try:
                tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                findings.append(_err("TOML_INVALID", rel, None, str(exc)))
        elif ext in _YAML_EXTS:
            findings.extend(_check_yaml_file(rel, text))
        elif ext in _JS_EXTS:
            js_f, rx_found = _check_js_file(rel, text)
            findings.extend(js_f)
        elif ext == ".sql":
            findings.extend(_check_sql_file(rel, text))
        for rp, ln, pat in rx_found:
            if static_err := check_regex_redos_static(pat):
                findings.append(_err("REDOS_STATIC", rp, ln, f"{static_err}: {pat[:80]!r}"))
            else:
                fuzz_c.append((rp, ln, pat))
    if fuzz_c:
        findings.extend(fuzz_regexes_isolated(fuzz_c))
    return IntegrityGateReport(not any(f.severity == "ERROR" for f in findings), tuple(findings), tuple(checked))

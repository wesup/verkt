"""Deterministic Python AST & shell-bypass Stop-Gate verifier."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_SKIP_MARKS = frozenset({"skip", "skipif", "xfail"})
_BROAD_EXCEPTS = frozenset({"Exception", "BaseException"})
_SHELL_BYPASS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"--no-verify\b|\bgit\s+commit\b[^\n;]{0,200}\s-n\b"), "git hook bypass (--no-verify/-n)"),
    (re.compile(r"""\bHUSKY\s*=\s*["']?0["']?(?:\s|;|$)"""), "git hook bypass (HUSKY=0)"),
    (re.compile(r"\bcore\.hooksPath\b"), "git hook bypass (core.hooksPath)"),
)
_INLINE_SUPPRESS_RE = re.compile(r"#\s*(?:noqa\b|type:\s*ignore\b)", re.IGNORECASE)


def _run_git(wt: Path, args: Sequence[str], timeout: int = 15) -> subprocess.CompletedProcess[str]:
    git_bin = shutil.which("git") or "/usr/bin/git"
    return subprocess.run([git_bin, *args], cwd=str(wt), capture_output=True, text=True, timeout=timeout, check=False)


def _parse_diff(diff_text: str) -> dict[str, dict[int, str]]:
    added: dict[str, dict[int, str]] = {}
    cur_file: str | None = None
    cur_line = 0
    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            cur_file = line[6:]
            added.setdefault(cur_file, {})
        elif line.startswith("+++ /dev/null"):
            cur_file = None
        elif line.startswith("@@ ") and (m := _HUNK_RE.match(line)):
            cur_line = int(m.group(1))
        elif cur_file is not None and line.startswith("+") and not line.startswith("+++"):
            added[cur_file][cur_line] = line[1:]
            cur_line += 1
        elif cur_file is not None and not line.startswith("-"):
            cur_line += 1
    return added


def _skip_mark(node: ast.AST) -> str | None:
    t = node.func if isinstance(node, ast.Call) else node
    v = t.value if isinstance(t, ast.Attribute) and t.attr in _SKIP_MARKS else None
    ok = (isinstance(v, ast.Name) and v.id == "mark") or (isinstance(v, ast.Attribute) and v.attr == "mark")
    return t.attr if ok and isinstance(t, ast.Attribute) else None


def _is_broad(t: ast.expr | None) -> bool:
    return (
        t is None or (isinstance(t, ast.Name) and t.id in _BROAD_EXCEPTS)
        or (isinstance(t, ast.Tuple) and any(isinstance(e, ast.Name) and e.id in _BROAD_EXCEPTS for e in t.elts))
    )


def _is_noop(s: ast.stmt) -> bool:
    return isinstance(s, ast.Pass) or (
        isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis
    )


def _is_silent_except(h: ast.ExceptHandler) -> bool:
    return _is_broad(h.type) and bool(h.body) and all(_is_noop(s) for s in h.body)


def _check_python(rel: str, fp: Path, added_lines: dict[int, str]) -> list[str]:
    out = [
        f"{rel}:{ln}: newly added lint/type suppression ({txt.strip()})"
        for ln, txt in sorted(added_lines.items()) if _INLINE_SUPPRESS_RE.search(txt)
    ]
    try:
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=rel)
    except (OSError, SyntaxError) as exc:
        return [*out, f"{rel}: failed to parse Python AST ({exc})"]
    lset = set(added_lines)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                if (mark := _skip_mark(dec)) and dec.lineno in lset:
                    out.append(f"{rel}:{dec.lineno}: added pytest.mark.{mark}")
        elif (
            isinstance(node, ast.Call) and node.lineno in lset and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("skip", "xfail")
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "pytest"
        ):
            out.append(f"{rel}:{node.lineno}: added pytest.{node.func.attr}() call")
        elif isinstance(node, ast.Assert) and node.lineno in lset:
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                out.append(f"{rel}:{node.lineno}: trivial 'assert True'")
        elif isinstance(node, ast.ExceptHandler) and node.lineno in lset and _is_silent_except(node):
            out.append(f"{rel}:{node.lineno}: silent broad except/pass handler")
    return out


class AstStopGate:
    """Implements StopGateVerifier over a git worktree diff using Python AST + shell checks."""

    def verify_worktree(self, worktree_path: str, base_ref: str = "HEAD") -> tuple[bool, Sequence[str]]:
        wt = Path(worktree_path).resolve()
        try:
            b_rev = _run_git(wt, ["rev-parse", "--verify", base_ref])
            h_rev = _run_git(wt, ["rev-parse", "--verify", "HEAD"])
            if b_rev.returncode != 0 or h_rev.returncode != 0:
                return False, [f"git rev-parse failed for base_ref={base_ref!r}"]
            specs = [f"{base_ref}...HEAD", base_ref] if b_rev.stdout.strip() != h_rev.stdout.strip() else [base_ref]
            changed: dict[str, dict[int, str]] = {}
            for spec in specs:
                diff = _run_git(wt, ["diff", "--unified=0", "--no-color", spec])
                if diff.returncode != 0:
                    return False, [f"git diff failed: {diff.stderr.strip()}"]
                for rel, lmap in _parse_diff(diff.stdout).items():
                    changed.setdefault(rel, {}).update(lmap)
            untracked = _run_git(wt, ["ls-files", "--others", "--exclude-standard"])
        except subprocess.TimeoutExpired:
            return False, ["git diff timed out"]
        if untracked.returncode != 0:
            return False, [f"git ls-files failed: {untracked.stderr.strip()}"]
        for rel in untracked.stdout.splitlines():
            if rel and (full := wt / rel).is_file():
                changed[rel] = dict(enumerate(full.read_text("utf-8", "replace").splitlines(), 1))
        violations: list[str] = []
        for rel, lines in sorted(changed.items()):
            for ln, txt in sorted(lines.items()):
                violations.extend(f"{rel}:{ln}: {desc}" for rx, desc in _SHELL_BYPASS if rx.search(txt))
            if lines and (full := wt / rel).suffix == ".py" and full.is_file():
                violations.extend(_check_python(rel, full, lines))
        return len(violations) == 0, violations

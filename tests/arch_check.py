"""
Verkt CI Architecture Ratchet Gate (`tests/arch_check.py`).

Fail-closed static verification of every structural invariant in SPEC.md:
1. Per-module LOC limits (hot-path <= 2 000, total src/verkt <= 4 500).
2. Max single file size <= 400 LOC (counting all lines, zero gaming).
3. Strict import DAG (`domain` stdlib-only; layers never cross-import; zero legacy prototypes).
4. Banned security tokens (`dangerouslyAllow`, `sandbox=off`, raw `eval`/`exec`).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "verkt"
PLUGINS = ROOT / "plugins" / "verkt_plugins"

MODULE_CAPS: dict[str, int] = {
    "domain": 540,
    "kernel": 896,
    "security": 335,
    "sandbox": 346,
    "context": 341,
    "memory": 345,
    "aci": 545,
    "llm": 481,
    "storage": 329,
    "rpc": 244,
    "cli.py": 98,
}
HOT_PATH_MODULES = {"domain", "kernel", "security"}
HOT_PATH_CAP = 2000
TOTAL_CORE_CAP = 4500
MAX_FILE_LOC = 400
PLUGIN_MAX_FILE_LOC = 500

STDLIB = set(sys.stdlib_module_names) | {"__future__"}

ALLOWED_EXTERNAL_BY_MODULE: dict[str, set[str]] = {
    "domain": set(),
    "storage": set(),
    "security": set(),
    "sandbox": set(),
    "context": set(),
    "memory": set(),
    "aci": {"pydantic"},
    "llm": {"httpx", "pydantic"},
    "rpc": {"pydantic"},
    "kernel": set(),
    "cli.py": set(),
}

ALLOWED_INTERNAL_BY_MODULE: dict[str, set[str]] = {
    "domain": {"domain"},
    "storage": {"domain", "storage"},
    "security": {"domain", "security"},
    "sandbox": {"domain", "sandbox"},
    "context": {"domain", "context"},
    "memory": {"domain", "memory"},
    "aci": {"domain", "aci"},
    "llm": {"domain", "llm"},
    "rpc": {"domain", "rpc"},
    "kernel": {"domain", "kernel"},
    "cli.py": set(MODULE_CAPS.keys()),
}

BANNED_SUBSTRINGS = (
    "dangerouslyAllow",
    "dangerously_allow",
    "sandbox=off",
    "harnessproof",
    "nightmem",
    "ctxflame",
    "nocheat",
)


def _count_loc(path: Path) -> int:
    """Count non-empty, non-comment lines (total lines also capped by MAX_FILE_LOC)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(1 for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))


def _module_of(path: Path) -> str:
    rel = path.relative_to(SRC)
    if len(rel.parts) == 1:
        return rel.parts[0]
    return rel.parts[0]


def _imported_roots(tree: ast.AST, py_file: Path) -> list[tuple[str, str | None]]:
    """Return list of (top_level_pkg, verkt_subpkg_or_None), resolving relative imports accurately."""
    rel_parts = list(py_file.relative_to(SRC).parts)
    pkg_parts = ["verkt", *rel_parts[:-1]]
    out: list[tuple[str, str | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                sub = parts[1] if parts[0] == "verkt" and len(parts) > 1 else None
                out.append((parts[0], sub))
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up < len(pkg_parts) else []
                resolved = [*base, *(node.module.split(".") if node.module else [])]
                if not resolved:
                    out.append(("__escaped_relative__", None))
                elif resolved == ["verkt"]:
                    for alias in node.names:
                        out.append(("verkt", alias.name.split(".")[0]))
                else:
                    sub = resolved[1] if resolved[0] == "verkt" and len(resolved) > 1 else None
                    out.append((resolved[0], sub))
            elif node.module:
                parts = node.module.split(".")
                if parts == ["verkt"]:
                    for alias in node.names:
                        out.append(("verkt", alias.name.split(".")[0]))
                else:
                    sub = parts[1] if parts[0] == "verkt" and len(parts) > 1 else None
                    out.append((parts[0], sub))
    return out


def run_checks() -> list[str]:
    errors: list[str] = []
    if not SRC.exists():
        return [f"Missing source directory: {SRC}"]

    module_locs: dict[str, int] = {}
    total_loc = 0

    for py_file in sorted(SRC.rglob("*.py")):
        raw = py_file.read_text(encoding="utf-8")
        total_lines = len(raw.splitlines())
        loc = _count_loc(py_file)
        mod = _module_of(py_file)
        rel = py_file.relative_to(ROOT)

        if total_lines > MAX_FILE_LOC:
            errors.append(f"FILE_LOC_EXCEEDED: {rel} has {total_lines} lines (cap {MAX_FILE_LOC})")

        module_locs[mod] = module_locs.get(mod, 0) + loc
        total_loc += loc

        for banned in BANNED_SUBSTRINGS:
            if banned in raw:
                errors.append(f"BANNED_TOKEN: {rel} contains forbidden token {banned!r}")

        tree = ast.parse(raw, filename=str(rel))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec", "__import__", "import_module"):
                    errors.append(f"BANNED_BUILTIN: {rel}:{node.lineno} calls {node.func.id}()")
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                    errors.append(f"BANNED_DYNAMIC_IMPORT: {rel}:{node.lineno} calls import_module()")

        if mod == "__init__.py":
            continue
        if mod not in MODULE_CAPS:
            errors.append(f"UNKNOWN_MODULE: {rel} (module {mod!r} not declared in SPEC.md)")
            continue

        allowed_ext = ALLOWED_EXTERNAL_BY_MODULE[mod]
        allowed_int = ALLOWED_INTERNAL_BY_MODULE[mod]

        for top, sub in _imported_roots(tree, py_file):
            if top == "plugins":
                errors.append(f"FORBIDDEN_PLUGIN_IMPORT: {rel} imports plugins")
            elif top == "__escaped_relative__":
                errors.append(f"ESCAPED_RELATIVE_IMPORT: {rel} escapes package root")
            elif top == "verkt":
                if sub is not None and sub not in allowed_int:
                    errors.append(f"IMPORT_DAG_VIOLATION: {rel} ({mod}) imports verkt.{sub}")
            elif top not in STDLIB and top not in allowed_ext:
                errors.append(f"EXTERNAL_DEP_VIOLATION: {rel} ({mod}) imports {top!r}")

    for mod, loc in sorted(module_locs.items()):
        cap = MODULE_CAPS.get(mod)
        if cap is not None and loc > cap:
            errors.append(f"MODULE_LOC_EXCEEDED: {mod} has {loc} LOC (cap {cap})")

    hot_loc = sum(module_locs.get(m, 0) for m in HOT_PATH_MODULES)
    if hot_loc > HOT_PATH_CAP:
        errors.append(f"HOT_PATH_LOC_EXCEEDED: {hot_loc} LOC (cap {HOT_PATH_CAP})")

    if total_loc > TOTAL_CORE_CAP:
        errors.append(f"TOTAL_CORE_LOC_EXCEEDED: {total_loc} LOC (cap {TOTAL_CORE_CAP})")

    if PLUGINS.exists():
        for py_file in sorted(PLUGINS.rglob("*.py")):
            raw = py_file.read_text(encoding="utf-8")
            total_lines = len(raw.splitlines())
            rel = py_file.relative_to(ROOT)
            if total_lines > PLUGIN_MAX_FILE_LOC:
                errors.append(f"PLUGIN_FILE_LOC_EXCEEDED: {rel} has {total_lines} lines (cap {PLUGIN_MAX_FILE_LOC})")
            for banned in BANNED_SUBSTRINGS:
                if banned in raw:
                    errors.append(f"BANNED_TOKEN: {rel} contains forbidden token {banned!r}")

    return errors


def test_architecture_invariants() -> None:
    errors = run_checks()
    assert not errors, "Architecture violations:\n" + "\n".join(errors)


if __name__ == "__main__":
    errs = run_checks()
    if errs:
        print("\n".join(errs), file=sys.stderr)
        sys.exit(1)
    print("arch_check: PASS")

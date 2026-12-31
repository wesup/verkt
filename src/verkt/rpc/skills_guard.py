import ast
import os
from pathlib import Path
from typing import Final, Literal, NamedTuple

_BAD_CALLS: Final = frozenset({"eval", "exec", "__import__", "compile"})
_BAD_MODS: Final = frozenset({"subprocess", "ctypes", "socket", "pty", "shutil"})
_CONTROL_TOKENS: Final = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>",
    "<|tool|>", "<|begin_of_text|>", "<|end_of_text|>", "[inst]", "[/inst]", "<<sys>>", "<</sys>>")


def _is_os_exec(name: str) -> bool:
    return name in ("system", "popen") or name.startswith(("exec", "spawn", "posix_spawn"))


def _bad_call(fn: ast.expr) -> str | None:
    if isinstance(fn, ast.Name):
        return fn.id if fn.id in _BAD_CALLS or _is_os_exec(fn.id) or fn.id == "import_module" else None
    if isinstance(fn, ast.Attribute) and (fn.attr == "import_module" or fn.attr in _BAD_CALLS or _is_os_exec(fn.attr)):
        return fn.attr
    return None


class SkillScanResult(NamedTuple):
    ok: bool
    violations: tuple[str, ...]


class SkillGuard:
    ENABLED: Final[Literal[True]] = True

    def scan_directory(self, root: Path) -> SkillScanResult:
        if root.is_symlink() or not root.is_dir():
            return SkillScanResult(ok=False, violations=(f"invalid_root:{root!r}",))
        resolved, v = root.resolve(strict=True), list[str]()
        for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
            for name in (*dirnames, *filenames):
                entry, rel = Path(dirpath) / name, str((Path(dirpath) / name).relative_to(resolved))
                if entry.is_symlink() and not entry.resolve(strict=False).is_relative_to(resolved):
                    v.append(f"symlink_escape:{rel}")
                elif not entry.is_symlink() and entry.is_file():
                    self._scan_file(entry, rel, v)
        return SkillScanResult(ok=not v, violations=tuple(v))

    def _scan_file(self, path: Path, r: str, v: list[str]) -> None:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            return v.append(f"read_error:{r}:{exc}")
        if b"\x00" in raw:
            v.append(f"control_token:{r}:nul_byte")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return v.append(f"invalid_utf8:{r}") if path.suffix.lower() == ".py" else None
        low = text.lower()
        v.extend(f"control_token:{r}:{tok}" for tok in _CONTROL_TOKENS if tok in low)
        if path.suffix.lower() != ".py":
            return
        try:
            tree = ast.parse(text, filename=r)
        except SyntaxError as exc:
            return v.append(f"syntax_error:{r}:{exc.lineno}")
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                v.extend(f"banned_import:{r}:{n.lineno}:{a.name}" for a in n.names if a.name.split(".")[0] in _BAD_MODS)
            elif isinstance(n, ast.ImportFrom) and n.module:
                top = n.module.split(".")[0]
                if top in _BAD_MODS:
                    v.append(f"banned_import:{r}:{n.lineno}:{n.module}")
                elif top == "os":
                    v.extend(f"banned_import:{r}:{n.lineno}:os.{a.name}" for a in n.names
                             if a.name == "*" or _is_os_exec(a.name))
                elif top == "importlib":
                    v.extend(f"banned_import:{r}:{n.lineno}:importlib.{a.name}" for a in n.names
                             if a.name in ("*", "import_module"))
            elif isinstance(n, ast.Call) and (bad := _bad_call(n.func)):
                v.append(f"banned_call:{r}:{n.lineno}:{bad}")

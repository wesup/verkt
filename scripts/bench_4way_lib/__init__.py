"""Shared validation, isolated subprocess, and schema helpers for scripts/bench_4way.py."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")
_SAFE_ENV_KEYS: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TERM", "TZ")


def _empty_dict() -> dict[str, Any]:
    return {}


def _empty_str_list() -> list[str]:
    return []


@dataclass(frozen=True, slots=True)
class CompetitorCell:
    """Normalized benchmark result cell for a single competitor."""

    status: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=_empty_dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ArenaResult:
    """Normalized 4-way benchmark arena payload."""

    arena_id: str
    title: str
    reproduce_cmd: str
    verkt: dict[str, Any]
    agy: dict[str, Any]
    hermes: dict[str, Any]
    openclaw: dict[str, Any]
    notes: list[str] = field(default_factory=_empty_str_list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def na_cell(reason: str, *, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create an honest N/A competitor cell."""
    return CompetitorCell(status="N/A", summary=f"N/A ({reason})", metrics=metrics or {}, note=reason).to_dict()


def ok_cell(summary: str, metrics: dict[str, Any], *, note: str = "") -> dict[str, Any]:
    """Create a measured OK competitor cell."""
    return CompetitorCell(status="OK", summary=summary, metrics=metrics, note=note).to_dict()


def validate_timeout(value: object, *, label: str = "task_timeout") -> float:
    """Fail-closed validation for positive finite timeout seconds (rejects bool/NaN/Inf/<=0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    return out


def validate_model_id(value: object) -> str:
    """Fail-closed validation for model identifiers."""
    if not isinstance(value, str) or "\x00" in value or not _MODEL_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid model ID: {value!r}")
    return value


def validate_root_path(value: object, *, label: str) -> Path | None:
    """Validate optional RO competitor root path (rejects NUL bytes and '..' traversal)."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string path or None, got {type(value).__name__}")
    raw = value.strip()
    if not raw:
        return None
    if "\x00" in raw:
        raise ValueError(f"{label} must not contain NUL bytes")
    p = Path(raw)
    if ".." in p.parts:
        raise ValueError(f"{label} must not contain '..' path traversal: {raw!r}")
    return p.resolve()


def validate_arenas(raw: object) -> tuple[int, ...]:
    """Parse and validate comma-separated arena IDs in 1..5."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"arenas must be a non-empty comma-separated string, got {raw!r}")
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok.isdigit():
            raise ValueError(f"Invalid arena number: {part!r}")
        num = int(tok)
        if num < 1 or num > 5:
            raise ValueError(f"Arena number out of range 1..5: {num}")
        if num not in out:
            out.append(num)
    if not out:
        raise ValueError("At least one arena must be selected")
    return tuple(out)


def prepare_isolated_home(prefix: str, oauth_file: Path | None = None) -> tuple[Path, dict[str, str]]:
    """Create an isolated temporary HOME/HERMES_HOME directory and clean subprocess environment."""
    home = Path(tempfile.mkdtemp(prefix=prefix))
    hermes_home = home / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    if oauth_file is not None and oauth_file.is_file():
        dst = home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(oauth_file, dst)
        os.chmod(dst, 0o600)
    env: dict[str, str] = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
    env.update({
        "HOME": str(home),
        "HERMES_HOME": str(hermes_home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return home, env


def run_subprocess_safe(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    timeout_sec: float = 30.0,
) -> tuple[int, str, str, float, bool]:
    """Run a subprocess with strict positive timeout and TimeoutExpired handling."""
    t_sec = validate_timeout(timeout_sec, label="timeout_sec")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=None if cwd is None else str(cwd),
            env=None if env is None else dict(env),
            capture_output=True,
            text=True,
            timeout=t_sec,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return proc.returncode, proc.stdout, proc.stderr, elapsed_ms, False
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -1, out, err, elapsed_ms, True


def resolve_binary(raw: str | None) -> str | None:
    """Resolve an executable path safely without raising."""
    if not raw or not raw.strip():
        return None
    p = Path(raw.strip())
    if p.is_file() and os.access(p, os.X_OK):
        return str(p.resolve())
    return shutil.which(raw.strip())


def build_reproduce_cmd(
    *,
    arena_num: int,
    model: str,
    hermes_root: Path | None,
    openclaw_root: Path | None,
    skip_live_llm: bool,
) -> str:
    """Build deterministic reproduction CLI command string for a report."""
    parts = ["python", "scripts/bench_4way.py", "--arenas", str(arena_num), "--model", model]
    if hermes_root is not None:
        parts.extend(["--hermes-root", "<path/to/hermes-agent>"])
    if openclaw_root is not None:
        parts.extend(["--openclaw-root", "<path/to/openclaw>"])
    if skip_live_llm:
        parts.append("--skip-live-llm")
    return " ".join(parts)

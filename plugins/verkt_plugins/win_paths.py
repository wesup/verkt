"""Pure-stdlib Windows and WSL2 path normalization and fail-closed deny_paths gate."""

from __future__ import annotations

import os
import posixpath
import re
import string
from collections.abc import Sequence
from typing import cast


class WinPathError(ValueError):
    """Raised when a Windows or WSL2 path is malformed or violates safety rules."""


_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)

DEFAULT_DENY_SEGMENTS: frozenset[str] = frozenset({
    "appdata",
    ".ssh",
    ".aws",
    ".kube",
    ".gnupg",
    ".docker",
    "cookies",
    "login data",
    "web data",
    "local state",
    "ntuser.dat",
    "sam",
})

DEFAULT_DENY_SUBPATHS: tuple[tuple[str, ...], ...] = (
    ("google", "chrome", "user data"),
    ("microsoft", "edge", "user data"),
    ("bravesoftware", "brave-browser", "user data"),
    ("mozilla", "firefox", "profiles"),
    ("system32", "config"),
    ("windows", "system32", "config"),
    ("microsoft", "credentials"),
    ("microsoft", "vault"),
    ("microsoft", "protect"),
)

DEFAULT_DENY_PATTERNS: tuple[str, ...] = (
    *sorted(DEFAULT_DENY_SEGMENTS),
    *("/".join(p) for p in DEFAULT_DENY_SUBPATHS),
)

_SLASH_RUN_RE = re.compile(r"/+")
# Linear-time scanners (bounded lengths, zero nested quantifiers)
_QUOTED_WIN_RE = re.compile(r"""["']([A-Za-z]:[\\/][^"'`\r\n]{1,512})["']""")
_UNQUOTED_WIN_RE = re.compile(r"""(?<![A-Za-z0-9_])([A-Za-z]:[\\/][^\s"'`<>|;]{1,512})""")
_DEV_PATH_RE = re.compile(r"""(?:\\\\|//)[?.][\\/][^\s"'`<>|;]{1,512}""")
_UNC_PATH_RE = re.compile(r"""(?<![A-Za-z0-9_:])(\\\\[A-Za-z0-9._-]{1,128}\\[^\s"'`<>|;]{1,512})""")
_WSL_MNT_RE = re.compile(r"""(?<![A-Za-z0-9_])(/mnt/[A-Za-z](?:/[^\s"'`<>|;]{0,512})?)""")
_ENV_APPDATA_RE = re.compile(
    r"""(?i)(?:%(?:LOCAL)?APPDATA%|\$\{?env:(?:LOCAL)?APPDATA\}?)(?:[\\/][^\s"'`<>|;]{0,256})?"""
)
_ENV_USERPROF_RE = re.compile(
    r"""(?i)(?:%USERPROFILE%|\$\{?env:USERPROFILE\}?)([\\/][^\s"'`<>|;]{1,256})"""
)


def _ascii_lower(text: str) -> str:
    return text.translate(_ASCII_LOWER)


def _normalize_lexical(raw: str) -> str:
    if not isinstance(cast(object, raw), str):
        raise WinPathError(f"Path must be str, got {type(raw).__name__}")
    if "\x00" in raw or any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw):
        raise WinPathError("Path contains NUL or control characters")
    s = raw.strip()
    if not s:
        raise WinPathError("Path must not be empty")

    p = s.replace("\\", "/")
    if p.startswith(("//?/", "//./")):
        rest = p[4:]
        low_rest = _ascii_lower(rest)
        if not rest or rest.startswith("/") or low_rest == "unc" or low_rest.startswith("unc/"):
            raise WinPathError(f"UNC or malformed device path is blocked: {raw!r}")
        p = rest
    elif p.startswith("//"):
        raise WinPathError(f"UNC paths are blocked: {raw!r}")

    p = _SLASH_RUN_RE.sub("/", p)
    low_p = _ascii_lower(p)

    if low_p.startswith("/mnt/") and len(p) >= 6 and p[5].isascii() and p[5].isalpha():
        if len(p) == 6:
            p = f"{p[5]}:/"
        elif p[6] == "/":
            p = f"{p[5]}:{p[6:]}"

    if len(p) < 2 or not (p[0].isascii() and p[0].isalpha()) or p[1] != ":":
        raise WinPathError(f"Unsupported non-drive path: {raw!r}")
    if len(p) == 2:
        p = f"{p}/"
    elif p[2] != "/":
        raise WinPathError(f"Drive-relative paths are blocked: {raw!r}")

    tail = p[2:]
    if ":" in tail:
        raise WinPathError(f"Alternate Data Streams (ADS) are blocked: {raw!r}")

    stack: list[str] = []
    for seg in tail.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if not stack:
                raise WinPathError(f"Path traversal escapes drive root: {raw!r}")
            stack.pop()
        else:
            seg = seg.rstrip(". ")
            if not seg or seg in (".", ".."):
                raise WinPathError(f"Invalid Windows path segment after trailing dot/space strip: {raw!r}")
            stack.append(seg)

    drive = _ascii_lower(p[0])
    if not stack:
        return f"{drive}:/"
    joined = posixpath.normpath("/" + "/".join(stack)).lstrip("/")
    return f"{drive}:/{_ascii_lower(joined)}"


def _resolve_wsl_realpath(norm_win: str) -> str | None:
    drive = norm_win[0]
    rel = norm_win[3:]
    mnt_path = f"/mnt/{drive}/{rel}" if rel else f"/mnt/{drive}"
    if not (os.path.lexists(mnt_path) or os.path.exists(mnt_path)):
        return None
    real = os.path.realpath(mnt_path)
    return _normalize_lexical(real)


def normalize_win_path(raw: str) -> str:
    """Normalize a Windows or WSL2 /mnt/<drive> path to canonical lowercase '<drive>:/...'."""
    lex = _normalize_lexical(raw)
    real_norm = _resolve_wsl_realpath(lex)
    return real_norm if real_norm is not None else lex


def _segments_of(norm_win: str) -> tuple[str, ...]:
    rel = norm_win[3:]
    return tuple(seg for seg in rel.split("/") if seg)


def _has_subpath(segs: tuple[str, ...], sub: tuple[str, ...]) -> bool:
    n, m = len(segs), len(sub)
    if m == 0 or m > n:
        return False
    return any(segs[i : i + m] == sub for i in range(n - m + 1))


def _matches_denied(
    norm_win: str,
    extra_exact: Sequence[str],
    extra_subpaths: Sequence[tuple[str, ...]],
) -> bool:
    segs = _segments_of(norm_win)
    if any(seg in DEFAULT_DENY_SEGMENTS for seg in segs):
        return True
    if any(_has_subpath(segs, sub) for sub in DEFAULT_DENY_SUBPATHS):
        return True
    for ex in extra_exact:
        if norm_win == ex or norm_win.startswith(ex.rstrip("/") + "/"):
            return True
    return any(_has_subpath(segs, sub) for sub in extra_subpaths)


def _parse_extra_deny(extra_deny: Sequence[str]) -> tuple[list[str], list[tuple[str, ...]]]:
    exact: list[str] = []
    subpaths: list[tuple[str, ...]] = []
    for item in extra_deny:
        if not isinstance(cast(object, item), str) or "\x00" in item or not item.strip():
            raise WinPathError(f"Invalid extra_deny entry: {item!r}")
        try:
            exact.append(normalize_win_path(item))
        except WinPathError:
            cleaned = _ascii_lower(item.strip().replace("\\", "/")).strip("/")
            parts = tuple(p for p in cleaned.split("/") if p and p != ".")
            if not parts or ".." in parts:
                raise WinPathError(f"Invalid extra_deny pattern: {item!r}") from None
            subpaths.append(parts)
    return exact, subpaths


def is_denied_win_path(raw: str, extra_deny: Sequence[str] = ()) -> bool:
    """Fail-closed check whether a Windows/WSL2 path is malformed or targets a denied location."""
    try:
        extra_exact, extra_subpaths = _parse_extra_deny(extra_deny)
        lex = _normalize_lexical(raw)
        real_norm = _resolve_wsl_realpath(lex)
    except (WinPathError, OSError, ValueError):
        return True
    if _matches_denied(lex, extra_exact, extra_subpaths):
        return True
    return real_norm is not None and _matches_denied(real_norm, extra_exact, extra_subpaths)


def scan_text_for_denied_win_paths(text: str, extra_deny: Sequence[str] = ()) -> tuple[str, ...]:
    """Scan command/script text for denied Windows, WSL2, UNC, device, or env-var paths."""
    if not isinstance(cast(object, text), str):
        return ("<non-str-input>",)
    hits: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok not in seen:
            seen.add(tok)
            hits.append(tok)

    for m in _ENV_APPDATA_RE.finditer(text):
        _add(m.group(0))
    for m in _ENV_USERPROF_RE.finditer(text):
        suffix = m.group(1).rstrip(",;)]}")
        if is_denied_win_path(f"c:/users/user{suffix}", extra_deny):
            _add(m.group(0))
    for m in _UNC_PATH_RE.finditer(text):
        _add(m.group(1))
    for m in _DEV_PATH_RE.finditer(text):
        tok = m.group(0).rstrip(",;)]}")
        if is_denied_win_path(tok, extra_deny):
            _add(tok)
    for rx in (_QUOTED_WIN_RE, _UNQUOTED_WIN_RE, _WSL_MNT_RE):
        for m in rx.finditer(text):
            tok = m.group(1).rstrip(",;)]}")
            if is_denied_win_path(tok, extra_deny):
                _add(tok)
    return tuple(hits)

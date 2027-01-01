"""Scoped per-server secret store for external MCP servers with fail-closed file checks and redaction."""

from __future__ import annotations

import errno
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn, cast

from verkt.security.sanitizer import clean_cut_redact

__all__ = ["McpSecretStore", "OwnerKeyStore"]

_SERVER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SECRET_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")
_MAX_KEYSTORE_BYTES = 1_048_576


def _reject_nan_inf(tok: str) -> NoReturn:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key in keystore: {k!r}")
        out[k] = v
    return out


def _validate_server_id(server_id: object) -> str:
    if not isinstance(server_id, str) or not _SERVER_ID_RE.fullmatch(server_id):
        raise ValueError(f"Invalid server_id: {server_id!r}")
    return server_id


def _validate_secret_key(key: object) -> str:
    if not isinstance(key, str) or not _SECRET_KEY_RE.fullmatch(key):
        raise ValueError(f"Invalid secret key: {key!r}")
    return key


def _validate_secret_val(val: object) -> str:
    if not isinstance(val, str) or "\x00" in val:
        raise ValueError("Secret value must be a string without NUL bytes")
    return val


def _validate_header_name(name: object) -> str:
    if not isinstance(name, str) or not name.strip() or any(c in name for c in "\x00\r\n:"):
        raise ValueError(f"Invalid HTTP header name: {name!r}")
    return name


def _lex_path(raw: Path | str) -> Path:
    s = str(raw)
    if not s.strip() or "\x00" in s:
        raise ValueError(f"Invalid path: {raw!r}")
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(s))))


def _real_path(raw: Path | str) -> Path:
    s = str(raw)
    if not s.strip() or "\x00" in s:
        raise ValueError(f"Invalid path: {raw!r}")
    return Path(os.path.realpath(os.path.expanduser(s)))


def _read_0600_file_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Refusing to follow symlink keystore: {path}") from None
        if exc.errno == errno.ENXIO:
            raise PermissionError(f"Refusing to open non-regular keystore: {path}") from None
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"Keystore is not a regular file: {path}")
        if (st.st_mode & 0o077) != 0:
            mode_oct = oct(stat.S_IMODE(st.st_mode))
            raise PermissionError(f"Keystore permissions {mode_oct} too open (must be 0o600): {path}")
        chunks: list[bytes] = []
        rem = _MAX_KEYSTORE_BYTES + 1
        while rem > 0 and (chunk := os.read(fd, min(65_536, rem))):
            chunks.append(chunk)
            rem -= len(chunk)
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if len(raw) > _MAX_KEYSTORE_BYTES:
        raise ValueError(f"Keystore file exceeds max size ({_MAX_KEYSTORE_BYTES} bytes)")
    return raw


class OwnerKeyStore:
    """Per-server allowlisted secret store that never leaks values in repr/str or outputs."""

    __slots__ = ("_secrets",)

    def __init__(self, secrets: Mapping[str, Mapping[str, str]] | None = None) -> None:
        store: dict[str, dict[str, str]] = {}
        if secrets is not None:
            if not isinstance(cast(object, secrets), Mapping):
                raise ValueError("secrets must be a mapping of server_id -> {key: value}")
            for raw_sid, raw_kv in secrets.items():
                sid = _validate_server_id(raw_sid)
                if not isinstance(cast(object, raw_kv), Mapping):
                    raise ValueError(f"Secrets for server {sid!r} must be a mapping")
                clean_kv: dict[str, str] = {}
                for raw_k, raw_v in raw_kv.items():
                    k = _validate_secret_key(raw_k)
                    v = _validate_secret_val(raw_v)
                    clean_kv[k] = v
                store[sid] = clean_kv
        self._secrets: dict[str, dict[str, str]] = store

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        *,
        workspace: Path | str | None = None,
    ) -> OwnerKeyStore:
        """Load per-server secrets from a strict 0o600 regular JSON file outside workspace."""
        lex_p = _lex_path(path)
        if workspace is not None:
            ws_lex, ws_real = _lex_path(workspace), _real_path(workspace)
            real_p = _real_path(path)
            if lex_p == ws_lex or lex_p.is_relative_to(ws_lex) or real_p == ws_real or real_p.is_relative_to(ws_real):
                raise PermissionError(f"Keystore path must not reside inside workspace: {lex_p}")
        raw_bytes = _read_0600_file_nofollow(lex_p)
        try:
            parsed: object = json.loads(
                raw_bytes.decode("utf-8"),
                object_pairs_hook=_reject_dup_keys,
                parse_constant=_reject_nan_inf,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid keystore JSON: {exc}") from None
        if not isinstance(parsed, dict):
            raise ValueError("Keystore JSON root must be an object mapping server_id -> {key: value}")
        return cls(cast(Mapping[str, Mapping[str, str]], parsed))

    @classmethod
    def from_env(
        cls,
        server_allowlist: Mapping[str, Sequence[str]],
        *,
        prefix: str = "VERKT_MCP_SECRET_",
        environ: Mapping[str, str] | None = None,
    ) -> OwnerKeyStore:
        """Load allowlisted per-server secrets from environment variables."""
        if not isinstance(cast(object, prefix), str) or not prefix or "\x00" in prefix:
            raise ValueError("prefix must be a non-empty string without NUL")
        if not isinstance(cast(object, server_allowlist), Mapping):
            raise ValueError("server_allowlist must be a mapping of server_id -> sequence of keys")
        env = os.environ if environ is None else environ
        loaded: dict[str, dict[str, str]] = {}
        for raw_sid, raw_keys in server_allowlist.items():
            sid = _validate_server_id(raw_sid)
            if isinstance(raw_keys, (str, bytes)) or not isinstance(cast(object, raw_keys), Sequence):
                raise ValueError(f"Allowlist for server {sid!r} must be a sequence of key names")
            sid_env = re.sub(r"[^A-Za-z0-9_]", "_", sid).upper()
            bucket: dict[str, str] = {}
            for raw_k in raw_keys:
                k = _validate_secret_key(raw_k)
                scoped_var = f"{prefix}{sid_env}_{k}"
                flat_var = f"{prefix}{k}"
                if scoped_var in env:
                    bucket[k] = _validate_secret_val(env[scoped_var])
                elif flat_var in env:
                    bucket[k] = _validate_secret_val(env[flat_var])
            if bucket:
                loaded[sid] = bucket
        return cls(loaded)

    def resolve_env(self, server_id: str, allowed_keys: Sequence[str] | None = None) -> dict[str, str]:
        """Return secrets ONLY for authorized server_id (and intersection with allowed_keys if set)."""
        if not isinstance(cast(object, server_id), str) or server_id not in self._secrets:
            return {}
        scoped = self._secrets[server_id]
        if allowed_keys is None:
            return dict(scoped)
        allow_set = {k for k in allowed_keys if isinstance(cast(object, k), str)}
        return {k: v for k, v in scoped.items() if k in allow_set}

    def resolve_headers(self, server_id: str, header_map: Mapping[str, str]) -> dict[str, str]:
        """Map {header_name: secret_key} -> {header_name: secret_value} for authorized server_id only."""
        if not isinstance(cast(object, header_map), Mapping):
            raise ValueError("header_map must be a mapping")
        if not header_map:
            return {}
        if not isinstance(cast(object, server_id), str) or server_id not in self._secrets:
            raise PermissionError(f"Server {server_id!r} is not authorized in keystore")
        scoped = self._secrets[server_id]
        out: dict[str, str] = {}
        for raw_hdr, raw_key in header_map.items():
            hdr = _validate_header_name(raw_hdr)
            key = _validate_secret_key(raw_key)
            if key not in scoped:
                raise KeyError(f"Secret key {key!r} not configured for server {server_id!r}")
            val = scoped[key]
            if "\r" in val or "\n" in val:
                raise ValueError(f"Secret {key!r} contains illegal header newline characters")
            out[hdr] = val
        return out

    def secret_values(self) -> tuple[str, ...]:
        """Return all non-empty configured secret values (plus unprefixed auth tokens) for redaction."""
        seen: set[str] = set()
        vals: list[str] = []
        for bucket in self._secrets.values():
            for v in bucket.values():
                if not v:
                    continue
                if v not in seen:
                    seen.add(v)
                    vals.append(v)
                low = v.lower()
                for pfx in ("bearer ", "basic ", "token "):
                    if low.startswith(pfx):
                        tok = v[len(pfx) :].strip()
                        if len(tok) >= 6 and tok not in seen:
                            seen.add(tok)
                            vals.append(tok)
        return tuple(vals)

    def redact(self, text: str) -> str:
        """Redact all configured secrets and standard secret patterns from text."""
        if not isinstance(cast(object, text), str):
            text = str(text)
        redacted, _ = clean_cut_redact(text, extra_secrets=self.secret_values())
        return redacted

    def __repr__(self) -> str:
        total = sum(len(v) for v in self._secrets.values())
        return f"OwnerKeyStore(servers={sorted(self._secrets)!r}, keys={total})"

    def __str__(self) -> str:
        return self.__repr__()


McpSecretStore = OwnerKeyStore

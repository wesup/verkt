"""Telegram Forum Topics profile registry, safe context I/O, and per-workspace async RW locks."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from verkt.domain.security import norm_path
from verkt.security.pep import is_secret_path
from verkt_plugins.backend_acp import EffortLevel, validate_effort
from verkt_plugins.host_ops import is_denied_host_path
from verkt_plugins.review_loop import validate_max_review_rounds
from verkt_plugins.workspace_locks import (
    WorkspaceLockManager as WorkspaceLockManager,
)
from verkt_plugins.workspace_locks import (
    _check_no_symlink_components as _check_no_symlink_components,
)
from verkt_plugins.workspace_locks import (
    _lex_path as _lex_path,
)
from verkt_plugins.workspace_locks import (
    _open_regular_nofollow as _open_regular_nofollow,
)
from verkt_plugins.workspace_locks import (
    default_topic_state_path as default_topic_state_path,
)
from verkt_plugins.workspace_locks import (
    read_context_file_safe as read_context_file_safe,
)
from verkt_plugins.workspace_locks import (
    write_topic_state_safe as write_topic_state_safe,
)

__all__ = [
    "SessionKey",
    "TopicProfile",
    "TopicsHotReloader",
    "TopicsRegistry",
    "WorkspaceLockManager",
    "_check_no_symlink_components",
    "_open_regular_nofollow",
    "build_topic_context_sections",
    "default_topic_state_path",
    "load_topics_config",
    "read_context_file_safe",
    "write_topic_state_safe",
]

SessionKey = tuple[int, int | None]

_LOG = logging.getLogger(__name__)
_TOPIC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FORBIDDEN_WORKSPACES = frozenset(Path(p) for p in ("/", "/etc", "/proc", "/sys", "/dev", "/boot", "/usr", "/var"))
_MAX_CONFIG_BYTES = 1_048_576
_ALLOWED_TOPIC_KEYS = frozenset({
    "topic_id",
    "chat_id",
    "thread_id",
    "workspace",
    "memory_namespace",
    "agents_md",
    "state_md",
    "readonly",
    "allow_network",
    "enable_host_ops",
    "lock_workspace",
    "effort",
    "max_review_rounds",
    "allowed_external_tools",
})


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _validate_workspace_path(
    ws: Path,
    *,
    state_dir: Path | None = None,
    deny_paths: Sequence[str] = (),
) -> Path:
    resolved = norm_path(str(ws))
    if not resolved.is_dir():
        raise ValueError(f"Topic workspace directory does not exist: {resolved}")
    if resolved in _FORBIDDEN_WORKSPACES:
        raise ValueError(f"Topic workspace is a forbidden system directory: {resolved}")
    if is_secret_path(str(resolved), "/") or is_denied_host_path(str(resolved), deny_paths):
        raise ValueError(f"Topic workspace is a secret or denied path: {resolved}")
    if state_dir is not None:
        st = norm_path(str(state_dir))
        if st.is_relative_to(resolved) or resolved.is_relative_to(st):
            raise ValueError(f"Topic workspace {resolved} cannot overlap state_dir {st}")
    return resolved


@dataclass(frozen=True, slots=True)
class TopicProfile:
    """Validated per-topic profile with monotone permission ceilings."""

    topic_id: str
    workspace: Path
    chat_id: int | None = None
    thread_id: int | None = None
    memory_namespace: str = ""
    agents_md: Path | None = None
    state_md: Path | None = None
    readonly: bool | None = None
    allow_network: bool | None = None
    enable_host_ops: bool | None = None
    lock_workspace: bool = False
    effort: EffortLevel | None = None
    max_review_rounds: int | None = None
    allowed_external_tools: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        tid = cast(object, self.topic_id)
        if not isinstance(tid, str) or not _TOPIC_ID_RE.fullmatch(tid):
            raise ValueError(f"Invalid topic_id: {self.topic_id!r}")
        cid = cast(object, self.chat_id)
        if cid is not None and (type(cid) is not int or cid == 0):
            raise ValueError(f"chat_id must be a non-zero int or None, got {self.chat_id!r}")
        thid = cast(object, self.thread_id)
        if thid is not None and (type(thid) is not int or thid <= 0):
            raise ValueError(f"thread_id must be a positive int or None, got {self.thread_id!r}")
        raw_ws = cast(object, self.workspace)
        bad_ws_str = isinstance(raw_ws, str) and (not raw_ws.strip() or "\x00" in raw_ws)
        if not isinstance(raw_ws, (Path, str)) or bad_ws_str:
            raise ValueError(f"workspace must be a non-empty Path, got {self.workspace!r}")
        ws = _validate_workspace_path(Path(raw_ws))
        ns_obj = cast(object, self.memory_namespace)
        if not isinstance(ns_obj, str):
            raise ValueError(f"memory_namespace must be a str, got {self.memory_namespace!r}")
        ns = f"tg:topic:{tid}" if ns_obj == "" else ns_obj
        if not ns or "\x00" in ns or any(c.isspace() for c in ns):
            raise ValueError(f"memory_namespace must be non-empty without whitespace or NUL: {ns!r}")
        for bn, bv in (
            ("readonly", self.readonly),
            ("allow_network", self.allow_network),
            ("enable_host_ops", self.enable_host_ops),
        ):
            if bv is not None and type(bv) is not bool:
                raise ValueError(f"{bn} must be bool or None, got {bv!r}")
        if type(self.lock_workspace) is not bool:
            raise ValueError(f"lock_workspace must be bool, got {self.lock_workspace!r}")
        eff = validate_effort(self.effort) if self.effort is not None else None
        mrr = validate_max_review_rounds(self.max_review_rounds) if self.max_review_rounds is not None else None
        aet = cast(object, self.allowed_external_tools)
        if aet is not None:
            if not isinstance(aet, tuple):
                raise ValueError("allowed_external_tools must be a tuple of non-empty tool names")
            for item in cast(tuple[object, ...], aet):
                if not isinstance(item, str) or not item.strip() or "\x00" in item or any(c.isspace() for c in item):
                    raise ValueError("allowed_external_tools must be a tuple of non-empty tool names")
        agents_p = self._normalize_opt_path("agents_md", self.agents_md, base=ws)
        state_p = self._normalize_opt_path("state_md", self.state_md, base=None)
        object.__setattr__(self, "workspace", ws)
        object.__setattr__(self, "memory_namespace", ns)
        object.__setattr__(self, "effort", eff)
        object.__setattr__(self, "max_review_rounds", mrr)
        object.__setattr__(self, "agents_md", agents_p)
        object.__setattr__(self, "state_md", state_p)

    @staticmethod
    def _normalize_opt_path(field_name: str, val: object, *, base: Path | None) -> Path | None:
        if val is None:
            return None
        if not isinstance(val, (Path, str)) or (isinstance(val, str) and (not val.strip() or "\x00" in val)):
            raise ValueError(f"{field_name} must be a non-empty Path or None")
        p = Path(val).expanduser()
        if not p.is_absolute():
            if base is None:
                raise ValueError(f"{field_name} must be an absolute path")
            p = base / p
        return Path(os.path.normpath(os.path.abspath(str(p))))


class TopicsRegistry:
    """Registry resolving Telegram (chat_id, thread_id) sessions to TopicProfile instances."""

    def __init__(self, profiles: Sequence[TopicProfile]) -> None:
        seen_ids: set[str] = set()
        by_key: dict[tuple[int | None, int | None], TopicProfile] = {}
        ordered: list[TopicProfile] = []
        for prof in profiles:
            if not isinstance(cast(object, prof), TopicProfile):
                raise ValueError(f"Expected TopicProfile, got {type(prof).__name__}")
            if prof.topic_id in seen_ids:
                raise ValueError(f"Duplicate topic_id: {prof.topic_id!r}")
            bind_key = (prof.chat_id, prof.thread_id)
            if bind_key in by_key:
                raise ValueError(f"Duplicate topic binding (chat_id, thread_id)={bind_key!r}")
            seen_ids.add(prof.topic_id)
            by_key[bind_key] = prof
            ordered.append(prof)
        self._profiles = tuple(ordered)
        self._by_id = {p.topic_id: p for p in ordered}
        self._by_key = by_key

    def resolve(self, skey: SessionKey) -> TopicProfile | None:
        chat_id, thread_id = skey
        if (exact := self._by_key.get((chat_id, thread_id))) is not None:
            return exact
        if thread_id is not None and (wild_thread := self._by_key.get((None, thread_id))) is not None:
            return wild_thread
        if (chat_default := self._by_key.get((chat_id, None))) is not None:
            return chat_default
        return self._by_key.get((None, None))

    def list_profiles(self) -> tuple[TopicProfile, ...]:
        return self._profiles

    def get(self, topic_id: str) -> TopicProfile | None:
        return self._by_id.get(topic_id)


def _parse_topic_entry(
    raw: object,
    *,
    state_dir: Path,
    deny_paths: Sequence[str],
) -> TopicProfile:
    if not isinstance(raw, dict):
        raise ValueError("Each topic entry must be a JSON object")
    obj = cast(dict[str, Any], raw)
    unknown = set(obj.keys()) - _ALLOWED_TOPIC_KEYS
    if unknown:
        raise ValueError(f"Unknown keys in topic config: {sorted(unknown)}")
    if "topic_id" not in obj or "workspace" not in obj:
        raise ValueError("Topic config entry requires 'topic_id' and 'workspace'")
    if "memory_namespace" in obj:
        ns_raw = obj["memory_namespace"]
        if not isinstance(ns_raw, str) or not ns_raw.strip():
            raise ValueError("memory_namespace must be a non-empty string when specified")
    aet_raw = obj.get("allowed_external_tools")
    aet: tuple[str, ...] | None = None
    if aet_raw is not None:
        if not isinstance(aet_raw, list):
            raise ValueError("allowed_external_tools must be a list of strings")
        items = cast(list[object], aet_raw)
        if any(not isinstance(x, str) for x in items):
            raise ValueError("allowed_external_tools must contain only strings")
        aet = tuple(cast(str, x) for x in items)
    prof = TopicProfile(
        topic_id=obj["topic_id"],
        workspace=obj["workspace"],
        chat_id=obj.get("chat_id"),
        thread_id=obj.get("thread_id"),
        memory_namespace=obj.get("memory_namespace", ""),
        agents_md=obj.get("agents_md"),
        state_md=obj.get("state_md"),
        readonly=obj.get("readonly"),
        allow_network=obj.get("allow_network"),
        enable_host_ops=obj.get("enable_host_ops"),
        lock_workspace=obj.get("lock_workspace", False),
        effort=obj.get("effort"),
        max_review_rounds=obj.get("max_review_rounds"),
        allowed_external_tools=aet,
    )
    _validate_workspace_path(prof.workspace, state_dir=state_dir, deny_paths=deny_paths)
    for opt_p in (prof.agents_md, prof.state_md):
        if opt_p is not None and (is_secret_path(str(opt_p), "/") or is_denied_host_path(str(opt_p), deny_paths)):
            raise PermissionError(f"Topic context file path is secret or denied: {opt_p}")
    return prof


def _read_topics_bytes(
    path: Path,
    *,
    deny_paths: Sequence[str] = (),
) -> tuple[bytes, int, int]:
    cfg_path = _lex_path(path)
    if is_secret_path(str(cfg_path), "/") or is_denied_host_path(str(cfg_path), deny_paths):
        raise PermissionError(f"Denied topics config path: {cfg_path}")
    fd = _open_regular_nofollow(cfg_path)
    try:
        fst = os.fstat(fd)
        chunks: list[bytes] = []
        rem = _MAX_CONFIG_BYTES + 1
        while rem > 0 and (chunk := os.read(fd, min(65536, rem))):
            chunks.append(chunk)
            rem -= len(chunk)
    finally:
        os.close(fd)
    raw_bytes = b"".join(chunks)
    if len(raw_bytes) > _MAX_CONFIG_BYTES:
        raise ValueError(f"Topics config exceeds max size ({_MAX_CONFIG_BYTES} bytes)")
    return raw_bytes, fst.st_mtime_ns, fst.st_size


def _parse_topics_bytes(
    raw_bytes: bytes,
    *,
    state_dir: Path,
    deny_paths: Sequence[str] = (),
) -> TopicsRegistry:
    try:
        data: object = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid topics JSON config: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("Topics config root must be a JSON object")
    root = cast(dict[str, Any], data)
    unknown_top = set(root.keys()) - {"topics"}
    if unknown_top or "topics" not in root or not isinstance(root["topics"], list):
        raise ValueError("Topics config root must contain only a 'topics' list")
    st = norm_path(str(state_dir))
    raw_topics = cast(list[object], root["topics"])
    profiles = [_parse_topic_entry(item, state_dir=st, deny_paths=deny_paths) for item in raw_topics]
    return TopicsRegistry(profiles)


def load_topics_config(
    path: Path,
    *,
    state_dir: Path,
    deny_paths: Sequence[str] = (),
) -> TopicsRegistry:
    """Fail-closed loader for topics JSON config (O_NOFOLLOW, regular file, strict schema)."""
    raw_bytes, _, _ = _read_topics_bytes(path, deny_paths=deny_paths)
    return _parse_topics_bytes(raw_bytes, state_dir=state_dir, deny_paths=deny_paths)


class TopicsHotReloader:
    """Fail-closed hot-reloader for topics.json tracking (mtime_ns, size, sha256)."""

    def __init__(
        self,
        path: Path,
        initial: TopicsRegistry | None = None,
        *,
        state_dir: Path,
        deny_paths: Sequence[str] = (),
    ) -> None:
        self._path = _lex_path(path)
        self._state_dir = norm_path(str(state_dir))
        self._deny_paths = tuple(deny_paths)
        self._mtime_ns: int | None = None
        self._size: int | None = None
        self._sha256: str | None = None
        self._last_error: str | None = None
        self._reload_count = 0
        if initial is not None:
            if not isinstance(cast(object, initial), TopicsRegistry):
                raise TypeError(f"initial must be TopicsRegistry or None, got {type(initial).__name__}")
            self._current = initial
            try:
                raw_bytes, mtime_ns, size = _read_topics_bytes(self._path, deny_paths=self._deny_paths)
                self._mtime_ns, self._size = mtime_ns, size
                self._sha256 = hashlib.sha256(raw_bytes).hexdigest()
            except (OSError, PermissionError, ValueError) as exc:
                _LOG.debug("topics initial seed skipped for %s: %s", self._path, exc)
        else:
            raw_bytes, mtime_ns, size = _read_topics_bytes(self._path, deny_paths=self._deny_paths)
            self._current = _parse_topics_bytes(raw_bytes, state_dir=self._state_dir, deny_paths=self._deny_paths)
            self._mtime_ns, self._size = mtime_ns, size
            self._sha256 = hashlib.sha256(raw_bytes).hexdigest()

    @property
    def current(self) -> TopicsRegistry:
        return self._current

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def reload_count(self) -> int:
        return self._reload_count

    @property
    def last_sha256(self) -> str | None:
        return self._sha256

    def maybe_reload(self) -> tuple[TopicsRegistry, bool]:
        """Check file metadata/hash and atomically swap registry; fail-closed on any error."""
        try:
            st = os.lstat(self._path)
            if stat.S_ISLNK(st.st_mode):
                raise PermissionError(f"Refusing to follow symlink: {self._path}")
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"Refusing to open non-regular file: {self._path}")
            if self._mtime_ns is not None and st.st_mtime_ns == self._mtime_ns and st.st_size == self._size:
                return (self._current, False)
            raw_bytes, mtime_ns, size = _read_topics_bytes(self._path, deny_paths=self._deny_paths)
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if self._sha256 is not None and digest == self._sha256:
                self._mtime_ns, self._size = mtime_ns, size
                self._last_error = None
                return (self._current, False)
            new_cfg = _parse_topics_bytes(raw_bytes, state_dir=self._state_dir, deny_paths=self._deny_paths)
            self._current = new_cfg
            self._mtime_ns, self._size, self._sha256 = mtime_ns, size, digest
            self._last_error = None
            self._reload_count += 1
            return (new_cfg, True)
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"[:500]
            self._last_error = msg
            _LOG.warning("topics hot-reload failed for %s: %s", self._path, msg)
            return (self._current, False)


def build_topic_context_sections(
    profile: TopicProfile,
    *,
    state_dir: Path,
    deny_paths: Sequence[str] = (),
) -> list[str]:
    """Load AGENTS.md and STATE.md safely and return formatted prompt context sections."""
    sections: list[str] = []
    agents_path = profile.agents_md if profile.agents_md is not None else (profile.workspace / "AGENTS.md")
    agents_root = profile.workspace if profile.agents_md is None else None
    agents_text = read_context_file_safe(agents_path, allowed_root=agents_root, deny_paths=deny_paths)
    if agents_text and agents_text.strip():
        sections.append(f"[Topic Instructions (AGENTS.md)]\n{agents_text.strip()}")
    state_path = default_topic_state_path(profile, state_dir=state_dir)
    state_root = (norm_path(str(state_dir)) / "topics") if profile.state_md is None else None
    state_text = read_context_file_safe(state_path, allowed_root=state_root, deny_paths=deny_paths)
    if state_text and state_text.strip():
        sections.append(f"[Topic State (STATE.md)]\n{state_text.strip()}")
    return sections

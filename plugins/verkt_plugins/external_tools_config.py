"""External tools config models, fail-closed JSON loader, and schema/SkillGuard validators."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from verkt.domain.models import VerktError, require_pos_finite_float, require_pos_int
from verkt.security.pep import is_secret_path
from verkt_plugins.host_ops import is_denied_host_path

__all__ = [
    "_PLUGIN_ID",
    "ExternalArgSpec",
    "ExternalToolSpec",
    "_build_sanitized_env",
    "_check_control_tokens",
    "_is_blocked_env_name",
    "_open_config_nofollow",
    "_parse_arg_spec",
    "_parse_tool_spec",
    "_reject_duplicate_json_keys",
    "_validate_call_args",
    "_validate_command_binary",
    "load_external_tools_config",
]

_PLUGIN_ID = "ext"
_CONTROL_TOKENS: tuple[str, ...] = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>",
    "<|tool|>", "<|begin_of_text|>", "<|end_of_text|>", "[inst]", "[/inst]", "<<sys>>", "<</sys>>",
)
_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_ARG_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_VALID_ARG_TYPES = frozenset({"str", "int", "float", "bool"})
_VALID_KINDS = frozenset({"cli", "mcp_stdio"})
_MAX_TIMEOUT_SEC = 300.0
_MAX_OUTPUT_CAP = 262_144
_MAX_CONFIG_BYTES = 1_048_576
_SAFE_BASE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR")
_BLOCKED_ENV_EXACT = frozenset({
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "BASH_ENV",
    "ENV",
    "IFS",
    "GCONV_PATH",
    "VERKT_TG_BOT_TOKEN",
    "VERKT_API_KEY",
})
_BLOCKED_ENV_SUBSTR = ("TOKEN", "SECRET", "KEY", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
_ALLOWED_ARG_KEYS = frozenset({"name", "arg_type", "required", "flag", "positional", "max_len", "description"})
_ALLOWED_TOOL_KEYS = frozenset({
    "name",
    "description",
    "kind",
    "skill_dir",
    "command",
    "mcp_tool_name",
    "args_schema",
    "timeout_sec",
    "max_output_bytes",
    "env_passthrough",
    "risk_tier",
    "readonly",
})


def _is_blocked_env_name(name: str) -> bool:
    up = name.upper()
    if up.startswith("VERKT_") or up in _BLOCKED_ENV_EXACT:
        return True
    return any(tok in up for tok in _BLOCKED_ENV_SUBSTR)


def _check_control_tokens(label: str, text: str) -> None:
    if "\x00" in text:
        raise VerktError(f"Control token violation in {label}: NUL byte")
    low = text.lower()
    for tok in _CONTROL_TOKENS:
        if tok in low:
            raise VerktError(f"Control token violation in {label}: {tok}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _open_config_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"Refusing to follow symlink config: {path}") from None
        if exc.errno == errno.ENXIO:
            raise PermissionError(f"Refusing to open non-regular config: {path}") from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PermissionError(f"Config is not a regular file: {path}")
        chunks: list[bytes] = []
        rem = _MAX_CONFIG_BYTES + 1
        while rem > 0 and (chunk := os.read(fd, min(65536, rem))):
            chunks.append(chunk)
            rem -= len(chunk)
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if len(raw) > _MAX_CONFIG_BYTES:
        raise ValueError(f"External tools config exceeds max size ({_MAX_CONFIG_BYTES} bytes)")
    return raw


@dataclass(frozen=True, slots=True)
class ExternalArgSpec:
    """Strict argument specification for an external CLI or MCP stdio tool."""

    name: str
    arg_type: Literal["str", "int", "float", "bool"]
    required: bool = False
    flag: str | None = None
    positional: bool = False
    max_len: int = 4096
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.name), str) or not _ARG_NAME_RE.fullmatch(self.name):
            raise ValueError(f"Invalid arg name: {self.name!r}")
        if not isinstance(cast(object, self.arg_type), str) or self.arg_type not in _VALID_ARG_TYPES:
            raise ValueError(f"Invalid arg_type: {self.arg_type!r}")
        if type(self.required) is not bool:
            raise ValueError("required must be a boolean")
        if type(self.positional) is not bool:
            raise ValueError("positional must be a boolean")
        if self.flag is not None:
            if (
                not isinstance(cast(object, self.flag), str)
                or not self.flag
                or "\x00" in self.flag
                or any(c.isspace() for c in self.flag)
            ):
                raise ValueError(f"Invalid flag: {self.flag!r}")
            if self.positional:
                raise ValueError(f"Arg {self.name!r} cannot be both flag and positional")
        require_pos_int("max_len", self.max_len)
        if not isinstance(cast(object, self.description), str) or "\x00" in self.description:
            raise ValueError("arg description must be a string without NUL")


@dataclass(frozen=True, slots=True)
class ExternalToolSpec:
    """Validated specification for an external CLI or stdio MCP tool (unconditional TIER3_EXTERNAL)."""

    name: str
    description: str
    kind: Literal["cli", "mcp_stdio"]
    skill_dir: Path
    command: tuple[str, ...]
    mcp_tool_name: str | None = None
    args_schema: tuple[ExternalArgSpec, ...] = ()
    timeout_sec: float = 30.0
    max_output_bytes: int = 32_768
    env_passthrough: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.name), str) or not _TOOL_NAME_RE.fullmatch(self.name):
            raise ValueError(f"Invalid external tool name: {self.name!r}")
        desc_obj = cast(object, self.description)
        if not isinstance(desc_obj, str) or not desc_obj.strip() or "\x00" in desc_obj:
            raise ValueError("description must be a non-empty string without NUL")
        if not isinstance(cast(object, self.kind), str) or self.kind not in _VALID_KINDS:
            raise ValueError(f"Invalid kind: {self.kind!r}")
        raw_sd = cast(object, self.skill_dir)
        bad_sd_str = isinstance(raw_sd, str) and (not raw_sd.strip() or "\x00" in raw_sd)
        if not isinstance(raw_sd, (Path, str)) or bad_sd_str:
            raise ValueError("skill_dir must be a non-empty Path")
        if not isinstance(cast(object, self.command), tuple) or not self.command:
            raise ValueError("command must be a non-empty tuple of strings")
        if any(not isinstance(cast(object, c), str) or not c or "\x00" in c for c in self.command):
            raise ValueError("command entries must be non-empty strings without NUL")
        if not os.path.isabs(self.command[0]):
            raise ValueError(f"command[0] must be an absolute path: {self.command[0]!r}")
        if self.kind == "mcp_stdio":
            mtn = cast(object, self.mcp_tool_name)
            if not isinstance(mtn, str) or not mtn.strip() or "\x00" in mtn:
                raise ValueError("mcp_tool_name is required for kind='mcp_stdio'")
        elif self.mcp_tool_name is not None:
            raise ValueError("mcp_tool_name is only valid for kind='mcp_stdio'")
        if not isinstance(cast(object, self.args_schema), tuple):
            raise ValueError("args_schema must be a tuple of ExternalArgSpec")
        seen_args: set[str] = set()
        for arg in self.args_schema:
            if not isinstance(cast(object, arg), ExternalArgSpec):
                raise ValueError("args_schema entries must be ExternalArgSpec")
            if arg.name in seen_args:
                raise ValueError(f"Duplicate arg name {arg.name!r} in tool {self.name!r}")
            seen_args.add(arg.name)
        require_pos_finite_float("timeout_sec", self.timeout_sec)
        if self.timeout_sec > _MAX_TIMEOUT_SEC:
            raise ValueError(f"timeout_sec exceeds cap ({_MAX_TIMEOUT_SEC}s)")
        require_pos_int("max_output_bytes", self.max_output_bytes)
        if self.max_output_bytes > _MAX_OUTPUT_CAP:
            raise ValueError(f"max_output_bytes exceeds cap ({_MAX_OUTPUT_CAP})")
        if not isinstance(cast(object, self.env_passthrough), tuple):
            raise ValueError("env_passthrough must be a tuple of env variable names")
        for ek in self.env_passthrough:
            if not isinstance(cast(object, ek), str) or not _ENV_NAME_RE.fullmatch(ek):
                raise ValueError(f"Invalid env_passthrough variable name: {ek!r}")
            if _is_blocked_env_name(ek):
                raise ValueError(f"Blocked sensitive/dangerous env_passthrough variable: {ek!r}")
        object.__setattr__(self, "skill_dir", Path(raw_sd))


def _parse_arg_spec(raw: object) -> ExternalArgSpec:
    if not isinstance(raw, dict):
        raise ValueError("Each args_schema item must be a JSON object")
    obj = cast(dict[str, Any], raw)
    if unknown := set(obj.keys()) - _ALLOWED_ARG_KEYS:
        raise ValueError(f"Unknown keys in args_schema item: {sorted(unknown)}")
    if "name" not in obj or "arg_type" not in obj:
        raise ValueError("args_schema item requires 'name' and 'arg_type'")
    return ExternalArgSpec(
        name=obj["name"],
        arg_type=obj["arg_type"],
        required=obj.get("required", False),
        flag=obj.get("flag"),
        positional=obj.get("positional", False),
        max_len=obj.get("max_len", 4096),
        description=obj.get("description", ""),
    )


def _parse_tool_spec(raw: object) -> ExternalToolSpec:
    if not isinstance(raw, dict):
        raise ValueError("Each external tool entry must be a JSON object")
    obj = cast(dict[str, Any], raw)
    if unknown := set(obj.keys()) - _ALLOWED_TOOL_KEYS:
        raise ValueError(f"Unknown keys in external tool config: {sorted(unknown)}")
    if "risk_tier" in obj and obj["risk_tier"] != "TIER3_EXTERNAL":
        raise ValueError(f"External tools must have risk_tier='TIER3_EXTERNAL', got {obj['risk_tier']!r}")
    if "readonly" in obj and (type(obj["readonly"]) is not bool or obj["readonly"] is True):
        raise ValueError("External tools cannot declare readonly=true")
    for req in ("name", "description", "kind", "skill_dir", "command"):
        if req not in obj:
            raise ValueError(f"External tool entry missing required key {req!r}")
    raw_cmd = obj["command"]
    if not isinstance(raw_cmd, list) or not all(isinstance(x, str) for x in cast(list[object], raw_cmd)):
        raise ValueError("command must be a list of strings")
    raw_args = obj.get("args_schema", [])
    if not isinstance(raw_args, list):
        raise ValueError("args_schema must be a list")
    raw_env = obj.get("env_passthrough", [])
    if not isinstance(raw_env, list) or not all(isinstance(x, str) for x in cast(list[object], raw_env)):
        raise ValueError("env_passthrough must be a list of strings")
    t_raw = obj.get("timeout_sec", 30.0)
    if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float)):
        raise ValueError("timeout_sec must be a finite number")
    return ExternalToolSpec(
        name=obj["name"],
        description=obj["description"],
        kind=obj["kind"],
        skill_dir=Path(obj["skill_dir"]) if isinstance(obj["skill_dir"], str) else obj["skill_dir"],
        command=tuple(cast(list[str], raw_cmd)),
        mcp_tool_name=obj.get("mcp_tool_name"),
        args_schema=tuple(_parse_arg_spec(a) for a in cast(list[object], raw_args)),
        timeout_sec=float(t_raw),
        max_output_bytes=obj.get("max_output_bytes", 32_768),
        env_passthrough=tuple(cast(list[str], raw_env)),
    )


def load_external_tools_config(path: Path, *, deny_paths: Sequence[str] = ()) -> tuple[ExternalToolSpec, ...]:
    """Fail-closed loader for external tools JSON config (O_NOFOLLOW, rejects RO downgrade)."""
    s = str(path)
    if not s.strip() or "\x00" in s:
        raise ValueError(f"Invalid external tools config path: {path!r}")
    cfg_path = Path(os.path.normpath(os.path.abspath(os.path.expanduser(s))))
    if is_secret_path(str(cfg_path), "/") or is_denied_host_path(str(cfg_path), deny_paths):
        raise PermissionError(f"Denied external tools config path: {cfg_path}")
    raw_bytes = _open_config_nofollow(cfg_path)
    try:
        data: object = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid external tools JSON config: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("External tools config root must be a JSON object")
    root = cast(dict[str, Any], data)
    if set(root.keys()) != {"tools"} or not isinstance(root["tools"], list):
        raise ValueError("External tools config root must contain only a 'tools' list")
    return tuple(_parse_tool_spec(item) for item in cast(list[object], root["tools"]))


def _validate_command_binary(cmd0: str, deny_paths: Sequence[str]) -> None:
    if is_secret_path(cmd0, "/") or is_denied_host_path(cmd0, deny_paths):
        raise VerktError(f"External tool executable is in a secret or denied path: {cmd0}")
    real_cmd = Path(os.path.realpath(cmd0))
    if is_secret_path(str(real_cmd), "/") or is_denied_host_path(str(real_cmd), deny_paths):
        raise VerktError(f"External tool executable resolves to a secret or denied path: {real_cmd}")
    try:
        st = os.stat(real_cmd)
    except OSError as exc:
        raise VerktError(f"External tool executable not found: {cmd0} ({exc})") from None
    if not stat.S_ISREG(st.st_mode) or not os.access(real_cmd, os.X_OK):
        raise VerktError(f"External tool command[0] is not an executable regular file: {cmd0}")


def _build_sanitized_env(spec: ExternalToolSpec) -> dict[str, str]:
    env: dict[str, str] = {}
    for k in _SAFE_BASE_ENV:
        if k in os.environ:
            env[k] = os.environ[k]
    for k in spec.env_passthrough:
        if not _is_blocked_env_name(k) and k in os.environ:
            env[k] = os.environ[k]
    return env


def _validate_call_args(spec: ExternalToolSpec, raw_args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cast(object, raw_args), dict):
        raise ValueError("args must be a JSON object")
    by_name = {a.name: a for a in spec.args_schema}
    if unknown := set(raw_args.keys()) - set(by_name.keys()):
        raise ValueError(f"Unknown argument(s) for ext.{spec.name}: {sorted(unknown)}")
    validated: dict[str, Any] = {}
    for arg_spec in spec.args_schema:
        if arg_spec.name not in raw_args:
            if arg_spec.required:
                raise ValueError(f"Missing required argument {arg_spec.name!r} for ext.{spec.name}")
            continue
        val = raw_args[arg_spec.name]
        if arg_spec.arg_type == "str":
            if not isinstance(val, str):
                raise ValueError(f"Argument {arg_spec.name!r} must be str")
            if "\x00" in val:
                raise ValueError(f"Argument {arg_spec.name!r} contains NUL byte")
            if len(val) > arg_spec.max_len:
                raise ValueError(f"Argument {arg_spec.name!r} exceeds max_len={arg_spec.max_len}")
            if spec.kind == "cli" and arg_spec.positional and val.startswith("-"):
                raise ValueError(f"Positional argument {arg_spec.name!r} cannot start with '-'")
        elif arg_spec.arg_type == "int":
            if type(val) is not int:
                raise ValueError(f"Argument {arg_spec.name!r} must be int (not bool)")
            if val < -(2**63) or val > 2**63 - 1:
                raise ValueError(f"Argument {arg_spec.name!r} exceeds signed 64-bit int range")
        elif arg_spec.arg_type == "float":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Argument {arg_spec.name!r} must be finite float (not bool)")
            val = float(val)
        elif arg_spec.arg_type == "bool" and type(val) is not bool:
            raise ValueError(f"Argument {arg_spec.name!r} must be bool")
        validated[arg_spec.name] = val
    return validated

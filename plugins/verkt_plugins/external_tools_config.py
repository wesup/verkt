"""External tools config models, fail-closed JSON loader, and schema/SkillGuard validators."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import stat
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from verkt.domain.models import VerktError, require_pos_finite_float, require_pos_int
from verkt.security.pep import is_secret_path
from verkt_plugins.host_ops import is_denied_host_path
from verkt_plugins.mcp_pool import validate_json_schema
from verkt_plugins.owner_keystore import OwnerKeyStore
from verkt_plugins.web_extract import playwright_mcp_profile

__all__ = [
    "_PLUGIN_ID", "ExternalArgSpec", "ExternalMcpServerSpec", "ExternalToolSpec",
    "_build_sanitized_env", "_check_control_tokens", "_is_blocked_env_name",
    "_open_config_nofollow", "_parse_arg_spec", "_parse_mcp_server_spec",
    "_parse_tool_spec", "_reject_duplicate_json_keys", "_validate_call_args",
    "_validate_command_binary", "load_external_tools_and_servers_config",
    "load_external_tools_config", "playwright_mcp_server_spec",
]

_PLUGIN_ID = "ext"
_CONTROL_TOKENS: tuple[str, ...] = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>",
    "<|tool|>", "<|begin_of_text|>", "<|end_of_text|>", "[inst]", "[/inst]", "<<sys>>", "<</sys>>",
)
_TOOL_NAME_RE, _ARG_NAME_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$"), re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")
_ENV_NAME_RE, _SERVER_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"), re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_VALID_ARG_TYPES, _VALID_KINDS = frozenset({"str", "int", "float", "bool"}), frozenset({"cli", "mcp_stdio", "mcp_http"})
_VALID_TRANSPORTS, _VALID_RISK_TIERS = frozenset({"stdio", "http"}), frozenset({"RO", "TIER3_EXTERNAL"})
_MAX_TIMEOUT_SEC, _MAX_OUTPUT_CAP, _MAX_CONFIG_BYTES = 300.0, 262_144, 1_048_576
_SAFE_BASE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR")
_BLOCKED_ENV_EXACT = frozenset({
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONHOME",
    "NODE_OPTIONS", "BASH_ENV", "ENV", "IFS", "GCONV_PATH", "VERKT_TG_BOT_TOKEN", "VERKT_API_KEY",
})
_BLOCKED_ENV_SUBSTR = ("TOKEN", "SECRET", "KEY", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")
_ALLOWED_ARG_KEYS = frozenset({"name", "arg_type", "required", "flag", "positional", "max_len", "description"})
_ALLOWED_TOOL_KEYS = frozenset({
    "name", "description", "kind", "skill_dir", "command", "mcp_tool_name", "args_schema", "timeout_sec",
    "max_output_bytes", "env_passthrough", "risk_tier", "readonly", "server_id", "url", "allow_loopback",
    "secret_keys", "header_secrets", "input_schema",
})
_ALLOWED_SERVER_KEYS = frozenset({
    "server_id", "transport", "command", "url", "skill_dir", "allow_loopback", "ro_tools", "secret_keys",
    "header_secrets", "env_passthrough", "env_allowlist", "timeout_sec", "max_output_bytes", "cwd",
})


def _is_blocked_env_name(name: str) -> bool:
    up = name.upper()
    return up.startswith("VERKT_") or up in _BLOCKED_ENV_EXACT or any(tok in up for tok in _BLOCKED_ENV_SUBSTR)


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
        if exc.errno in (errno.ELOOP, errno.ENXIO):
            raise PermissionError(f"Refusing to follow symlink/non-regular config: {path}") from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PermissionError(f"Config is not a regular file: {path}")
        chunks, rem = list[bytes](), _MAX_CONFIG_BYTES + 1
        while rem > 0 and (chunk := os.read(fd, min(65536, rem))):
            chunks.append(chunk)
            rem -= len(chunk)
    finally:
        os.close(fd)
    if len(raw := b"".join(chunks)) > _MAX_CONFIG_BYTES:
        raise ValueError(f"External tools config exceeds max size ({_MAX_CONFIG_BYTES} bytes)")
    return raw


def _validate_target(is_http: bool, command: tuple[str, ...], url: object) -> None:
    if is_http:
        if command:
            raise ValueError("command must be empty for HTTP MCP transport")
        if not isinstance(url, str) or not url.strip() or any(c.isspace() for c in url) or "\x00" in url:
            raise ValueError(f"Invalid MCP HTTP url: {url!r}")
        if (p := urllib.parse.urlsplit(url)).scheme not in ("http", "https") or not p.hostname:
            raise ValueError(f"Unsupported MCP HTTP url: {url!r}")
        return
    if not isinstance(cast(object, command), tuple) or not command or any(
        not isinstance(cast(object, c), str) or not c or "\x00" in c for c in command
    ):
        raise ValueError("command must be a non-empty tuple of non-empty strings without NUL")
    if not os.path.isabs(command[0]) or url is not None:
        raise ValueError(f"command[0] must be absolute and url must be None: {command[0]!r}")


def _validate_skill_dir(raw_sd: object, *, required: bool) -> Path | None:
    if raw_sd is None:
        if required:
            raise ValueError("skill_dir is required for kind='cli'")
        return None
    if not isinstance(raw_sd, (Path, str)) or (isinstance(raw_sd, str) and (not raw_sd.strip() or "\x00" in raw_sd)):
        raise ValueError("skill_dir must be a non-empty Path")
    return Path(raw_sd)


def _validate_common_runtime(
    *, timeout_sec: float, max_output_bytes: int, allow_loopback: bool,
    env_passthrough: tuple[str, ...], secret_keys: tuple[str, ...],
    header_secrets: tuple[tuple[str, str], ...],
) -> None:
    if type(allow_loopback) is not bool:
        raise ValueError("allow_loopback must be a boolean")
    require_pos_finite_float("timeout_sec", timeout_sec)
    require_pos_int("max_output_bytes", max_output_bytes)
    if timeout_sec > _MAX_TIMEOUT_SEC or max_output_bytes > _MAX_OUTPUT_CAP:
        raise ValueError("timeout_sec or max_output_bytes exceeds cap")
    if not isinstance(cast(object, env_passthrough), tuple):
        raise ValueError("env_passthrough must be a tuple of env variable names")
    for ek in env_passthrough:
        if not isinstance(cast(object, ek), str) or not _ENV_NAME_RE.fullmatch(ek):
            raise ValueError(f"Invalid env_passthrough variable name: {ek!r}")
        if _is_blocked_env_name(ek):
            raise ValueError(f"Blocked sensitive/dangerous env_passthrough variable: {ek!r}")
    if not isinstance(cast(object, secret_keys), tuple) or any(
        not isinstance(cast(object, k), str) or not _ENV_NAME_RE.fullmatch(k) or k.upper() in _BLOCKED_ENV_EXACT
        for k in secret_keys
    ):
        raise ValueError("Invalid or blocked secret_keys entry")
    if not isinstance(cast(object, header_secrets), tuple) or any(
        not isinstance(cast(object, p), tuple) or len(p) != 2 or ":" in str(p[0])
        or any(not isinstance(cast(object, x), str) or not x.strip() or any(c in x for c in "\x00\r\n") for x in p)
        for p in header_secrets
    ):
        raise ValueError("Invalid header_secrets entry")


@dataclass(frozen=True, slots=True)
class ExternalArgSpec:
    """Strict argument specification for an external CLI or MCP tool."""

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
        if type(self.required) is not bool or type(self.positional) is not bool:
            raise ValueError("required and positional must be booleans")
        if self.flag is not None:
            if (
                not isinstance(cast(object, self.flag), str) or not self.flag
                or "\x00" in self.flag or any(c.isspace() for c in self.flag)
            ):
                raise ValueError(f"Invalid flag: {self.flag!r}")
            if self.positional:
                raise ValueError(f"Arg {self.name!r} cannot be both flag and positional")
        require_pos_int("max_len", self.max_len)
        if not isinstance(cast(object, self.description), str) or "\x00" in self.description:
            raise ValueError("arg description must be a string without NUL")


@dataclass(frozen=True, slots=True)
class ExternalToolSpec:
    """Validated specification for an external CLI, stdio MCP, or HTTP/SSE MCP tool."""

    name: str
    description: str
    kind: Literal["cli", "mcp_stdio", "mcp_http"]
    skill_dir: Path | None = None
    command: tuple[str, ...] = ()
    mcp_tool_name: str | None = None
    args_schema: tuple[ExternalArgSpec, ...] = ()
    timeout_sec: float = 30.0
    max_output_bytes: int = 32_768
    env_passthrough: tuple[str, ...] = ()
    server_id: str | None = None
    url: str | None = None
    allow_loopback: bool = False
    secret_keys: tuple[str, ...] = ()
    header_secrets: tuple[tuple[str, str], ...] = ()
    input_schema: dict[str, Any] | None = None
    risk_tier: Literal["RO", "TIER3_EXTERNAL"] = "TIER3_EXTERNAL"

    def __post_init__(self) -> None:
        desc_obj = cast(object, self.description)
        if not isinstance(cast(object, self.name), str) or not _TOOL_NAME_RE.fullmatch(self.name):
            raise ValueError(f"Invalid external tool name: {self.name!r}")
        if not isinstance(desc_obj, str) or not desc_obj.strip() or "\x00" in desc_obj:
            raise ValueError("description must be a non-empty string without NUL")
        if self.kind not in _VALID_KINDS or self.risk_tier not in _VALID_RISK_TIERS:
            raise ValueError(f"Invalid kind/risk_tier: {self.kind!r}/{self.risk_tier!r}")
        if self.kind == "cli" and self.risk_tier != "TIER3_EXTERNAL":
            raise ValueError("CLI external tools must have risk_tier='TIER3_EXTERNAL'")
        if (sd := _validate_skill_dir(cast(object, self.skill_dir), required=(self.kind == "cli"))) is not None:
            object.__setattr__(self, "skill_dir", sd)
        _validate_target(self.kind == "mcp_http", self.command, cast(object, self.url))
        mtn = cast(object, self.mcp_tool_name)
        if self.kind in ("mcp_stdio", "mcp_http"):
            if not isinstance(mtn, str) or not mtn.strip() or "\x00" in mtn:
                raise ValueError(f"mcp_tool_name is required for kind={self.kind!r}")
        elif mtn is not None:
            raise ValueError("mcp_tool_name is only valid for MCP tools")
        if self.server_id is not None and (
            not isinstance(cast(object, self.server_id), str) or not _SERVER_ID_RE.fullmatch(self.server_id)
        ):
            raise ValueError(f"Invalid server_id: {self.server_id!r}")
        if not isinstance(cast(object, self.args_schema), tuple) or len({
            a.name for a in self.args_schema if isinstance(cast(object, a), ExternalArgSpec)
        }) != len(self.args_schema):
            raise ValueError(f"Invalid or duplicate args_schema in tool {self.name!r}")
        if self.input_schema is not None and not isinstance(cast(object, self.input_schema), dict):
            raise ValueError("input_schema must be a JSON Schema dict")
        _validate_common_runtime(
            timeout_sec=self.timeout_sec, max_output_bytes=self.max_output_bytes, allow_loopback=self.allow_loopback,
            env_passthrough=self.env_passthrough, secret_keys=self.secret_keys, header_secrets=self.header_secrets,
        )


@dataclass(frozen=True, slots=True)
class ExternalMcpServerSpec:
    """Configuration for an MCP server supporting tools/list auto-discovery."""

    server_id: str
    transport: Literal["stdio", "http"] = "stdio"
    command: tuple[str, ...] = ()
    url: str | None = None
    skill_dir: Path | None = None
    allow_loopback: bool = False
    ro_tools: frozenset[str] = frozenset()
    secret_keys: tuple[str, ...] = ()
    header_secrets: tuple[tuple[str, str], ...] = ()
    env_passthrough: tuple[str, ...] = ()
    timeout_sec: float = 30.0
    max_output_bytes: int = 32_768
    cwd: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.server_id), str) or not _SERVER_ID_RE.fullmatch(self.server_id):
            raise ValueError(f"Invalid server_id: {self.server_id!r}")
        if not isinstance(cast(object, self.transport), str) or self.transport not in _VALID_TRANSPORTS:
            raise ValueError(f"Invalid transport: {self.transport!r}")
        _validate_target(self.transport == "http", self.command, cast(object, self.url))
        if (sd := _validate_skill_dir(cast(object, self.skill_dir), required=False)) is not None:
            object.__setattr__(self, "skill_dir", sd)
        if any(not isinstance(cast(object, t), str) or not t.strip() or "\x00" in t for t in self.ro_tools):
            raise ValueError("ro_tools entries must be non-empty strings without NUL")
        cwd_o = cast(object, self.cwd)
        if cwd_o is not None and (not isinstance(cwd_o, str) or not cwd_o.strip() or "\x00" in cwd_o):
            raise ValueError(f"Invalid cwd: {self.cwd!r}")
        _validate_common_runtime(
            timeout_sec=self.timeout_sec, max_output_bytes=self.max_output_bytes, allow_loopback=self.allow_loopback,
            env_passthrough=self.env_passthrough, secret_keys=self.secret_keys, header_secrets=self.header_secrets,
        )


def playwright_mcp_server_spec(
    *, npx_path: str, cdp_url: str | None = None, headless: bool = True,
    server_id: str = "playwright", skill_dir: Path | None = None,
) -> ExternalMcpServerSpec:
    """Build an ExternalMcpServerSpec from web_extract.playwright_mcp_profile with absolute npx_path."""
    profile = playwright_mcp_profile(cdp_url=cdp_url, headless=headless, server_id=server_id)
    cmd = (npx_path, *cast(tuple[str, ...], profile["command"])[1:])
    return ExternalMcpServerSpec(
        server_id=str(profile["server_id"]), transport="stdio", command=cmd, skill_dir=skill_dir,
        allow_loopback=bool(profile["allow_loopback"]), ro_tools=cast(frozenset[str], profile["ro_tools"]),
    )


def _parse_str_list(obj: dict[str, Any], key: str) -> tuple[str, ...]:
    raw = obj.get(key, [])
    if not isinstance(raw, list) or not all(isinstance(x, str) for x in cast(list[object], raw)):
        raise ValueError(f"{key} must be a list of strings")
    return tuple(cast(list[str], raw))


def _parse_header_secrets_raw(raw: object) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if isinstance(raw, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in cast(dict[object, object], raw).items()
    ):
        return tuple((cast(str, k), cast(str, v)) for k, v in cast(dict[object, object], raw).items())
    raise ValueError("header_secrets must be a JSON object mapping str -> str")


def _parse_timeout(obj: dict[str, Any]) -> float:
    t_raw = obj.get("timeout_sec", 30.0)
    if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float)):
        raise ValueError("timeout_sec must be a finite number")
    return float(t_raw)


def _parse_json_obj(raw: object, allowed: frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"Each {label} entry must be a JSON object")
    obj = cast(dict[str, Any], raw)
    if unknown := set(obj.keys()) - allowed:
        raise ValueError(f"Unknown keys in {label}: {sorted(unknown)}")
    return obj


def _parse_arg_spec(raw: object) -> ExternalArgSpec:
    o = _parse_json_obj(raw, _ALLOWED_ARG_KEYS, "args_schema item")
    if "name" not in o or "arg_type" not in o:
        raise ValueError("args_schema item requires 'name' and 'arg_type'")
    return ExternalArgSpec(
        o["name"], o["arg_type"], o.get("required", False), o.get("flag"),
        o.get("positional", False), o.get("max_len", 4096), o.get("description", ""),
    )


def _parse_tool_spec(raw: object) -> ExternalToolSpec:
    obj = _parse_json_obj(raw, _ALLOWED_TOOL_KEYS, "external tool config")
    if "readonly" in obj and (type(obj["readonly"]) is not bool or obj["readonly"] is True):
        raise ValueError("External tools cannot declare readonly=true")
    if any(req not in obj for req in ("name", "description", "kind")):
        raise ValueError("External tool entry missing required key ('name', 'description', 'kind')")
    kind, risk_tier = obj["kind"], obj.get("risk_tier", "TIER3_EXTERNAL")
    if kind == "cli" and risk_tier != "TIER3_EXTERNAL":
        raise ValueError(f"External tools must have risk_tier='TIER3_EXTERNAL', got {risk_tier!r}")
    if (kind in ("cli", "mcp_stdio") and "command" not in obj) or (kind == "cli" and "skill_dir" not in obj):
        raise ValueError("External tool entry missing required key 'command' or 'skill_dir'")
    if not isinstance(raw_args := obj.get("args_schema", []), list):
        raise ValueError("args_schema must be a list")
    sd_raw = obj.get("skill_dir")
    return ExternalToolSpec(
        name=obj["name"], description=obj["description"], kind=kind,
        skill_dir=Path(sd_raw) if isinstance(sd_raw, str) else sd_raw,
        command=_parse_str_list(obj, "command") if "command" in obj else (), mcp_tool_name=obj.get("mcp_tool_name"),
        args_schema=tuple(_parse_arg_spec(a) for a in cast(list[object], raw_args)), timeout_sec=_parse_timeout(obj),
        max_output_bytes=obj.get("max_output_bytes", 32_768), env_passthrough=_parse_str_list(obj, "env_passthrough"),
        server_id=obj.get("server_id"), url=obj.get("url"), allow_loopback=obj.get("allow_loopback", False),
        secret_keys=_parse_str_list(obj, "secret_keys"),
        header_secrets=_parse_header_secrets_raw(obj.get("header_secrets")),
        input_schema=obj.get("input_schema"), risk_tier=risk_tier,
    )


def _parse_mcp_server_spec(raw: object) -> ExternalMcpServerSpec:
    obj = _parse_json_obj(raw, _ALLOWED_SERVER_KEYS, "mcp_servers entry")
    if "server_id" not in obj:
        raise ValueError("mcp_servers entry missing required key 'server_id'")
    sd_raw = obj.get("skill_dir")
    sec_keys = tuple(dict.fromkeys(_parse_str_list(obj, "secret_keys") + _parse_str_list(obj, "env_allowlist")))
    return ExternalMcpServerSpec(
        server_id=obj["server_id"], transport=obj.get("transport", "stdio"),
        command=_parse_str_list(obj, "command") if "command" in obj else (), url=obj.get("url"),
        skill_dir=Path(sd_raw) if isinstance(sd_raw, str) else sd_raw, allow_loopback=obj.get("allow_loopback", False),
        ro_tools=frozenset(_parse_str_list(obj, "ro_tools")), secret_keys=sec_keys,
        header_secrets=_parse_header_secrets_raw(obj.get("header_secrets")),
        env_passthrough=_parse_str_list(obj, "env_passthrough"), timeout_sec=_parse_timeout(obj),
        max_output_bytes=obj.get("max_output_bytes", 32_768), cwd=obj.get("cwd"),
    )


def load_external_tools_and_servers_config(
    path: Path, *, deny_paths: Sequence[str] = (),
) -> tuple[tuple[ExternalToolSpec, ...], tuple[ExternalMcpServerSpec, ...]]:
    """Fail-closed loader for external tools and optional mcp_servers JSON config."""
    if not (s := str(path)).strip() or "\x00" in s:
        raise ValueError(f"Invalid external tools config path: {path!r}")
    cfg_path = Path(os.path.normpath(os.path.abspath(os.path.expanduser(s))))
    if is_secret_path(str(cfg_path), "/") or is_denied_host_path(str(cfg_path), deny_paths):
        raise PermissionError(f"Denied external tools config path: {cfg_path}")
    try:
        data: object = json.loads(_open_config_nofollow(cfg_path).decode("utf-8"),
                                  object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid external tools JSON config: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("External tools config root must be a JSON object")
    root = cast(dict[str, Any], data)
    if not set(root.keys()) or not set(root.keys()).issubset({"tools", "mcp_servers"}):
        raise ValueError("External tools config root must contain only 'tools' and/or 'mcp_servers'")
    raw_tools, raw_servers = root.get("tools", []), root.get("mcp_servers", [])
    if not isinstance(raw_tools, list) or not isinstance(raw_servers, list):
        raise ValueError("'tools' and 'mcp_servers' must be lists")
    return (
        tuple(_parse_tool_spec(i) for i in cast(list[object], raw_tools)),
        tuple(_parse_mcp_server_spec(i) for i in cast(list[object], raw_servers)),
    )


def load_external_tools_config(path: Path, *, deny_paths: Sequence[str] = ()) -> tuple[ExternalToolSpec, ...]:
    """Fail-closed loader for external tools JSON config (backward-compatible wrapper)."""
    return load_external_tools_and_servers_config(path, deny_paths=deny_paths)[0]


def _validate_command_binary(cmd0: str, deny_paths: Sequence[str]) -> None:
    for p in (cmd0, str(real_cmd := Path(os.path.realpath(cmd0)))):
        if is_secret_path(p, "/") or is_denied_host_path(p, deny_paths):
            raise VerktError(f"External tool executable is in a secret or denied path: {p}")
    try:
        st = os.stat(real_cmd)
    except OSError as exc:
        raise VerktError(f"External tool executable not found: {cmd0} ({exc})") from None
    if not stat.S_ISREG(st.st_mode) or not os.access(real_cmd, os.X_OK):
        raise VerktError(f"External tool command[0] is not an executable regular file: {cmd0}")


def _build_sanitized_env(spec: ExternalToolSpec, *, keystore: OwnerKeyStore | None = None) -> dict[str, str]:
    env = {
        k: os.environ[k] for k in (*_SAFE_BASE_ENV, *spec.env_passthrough)
        if k in os.environ and (k in _SAFE_BASE_ENV or not _is_blocked_env_name(k))
    }
    if keystore is not None and spec.server_id and spec.secret_keys:
        env.update(keystore.resolve_env(spec.server_id, spec.secret_keys))
    return env


def _contains_nul(val: object) -> bool:
    if isinstance(val, str):
        return "\x00" in val
    if isinstance(val, list):
        return any(_contains_nul(x) for x in cast(list[object], val))
    return isinstance(val, dict) and any(
        _contains_nul(k) or _contains_nul(v) for k, v in cast(dict[object, object], val).items()
    )


def _validate_call_args(spec: ExternalToolSpec, raw_args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cast(object, raw_args), dict):
        raise ValueError("args must be a JSON object")
    if spec.input_schema is not None:
        if _contains_nul(raw_args):
            raise ValueError(f"Arguments for ext.{spec.name} contain NUL byte")
        ok, err = validate_json_schema(spec.input_schema, raw_args)
        if not ok:
            raise ValueError(f"Schema validation failed for ext.{spec.name}: {err}")
        return dict(raw_args)
    by_name = {a.name: a for a in spec.args_schema}
    if unknown := set(raw_args.keys()) - set(by_name.keys()):
        raise ValueError(f"Unknown argument(s) for ext.{spec.name}: {sorted(unknown)}")
    validated: dict[str, Any] = {}
    for a in spec.args_schema:
        if a.name not in raw_args:
            if a.required:
                raise ValueError(f"Missing required argument {a.name!r} for ext.{spec.name}")
            continue
        val = raw_args[a.name]
        if a.arg_type == "str":
            if not isinstance(val, str) or "\x00" in val or len(val) > a.max_len:
                raise ValueError(f"Invalid str argument {a.name!r}")
            if spec.kind == "cli" and a.positional and val.startswith("-"):
                raise ValueError(f"Positional argument {a.name!r} cannot start with '-'")
        elif a.arg_type == "int":
            if type(val) is not int or not (-(2**63) <= val <= 2**63 - 1):
                raise ValueError(f"Argument {a.name!r} must be 64-bit int (not bool)")
        elif a.arg_type == "float":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Argument {a.name!r} must be finite float (not bool)")
            val = float(val)
        elif a.arg_type == "bool" and type(val) is not bool:
            raise ValueError(f"Argument {a.name!r} must be bool")
        validated[a.name] = val
    return validated

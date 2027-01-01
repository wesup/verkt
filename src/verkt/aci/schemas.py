"""Static 6-tool ACI JSON schemas, strict Pydantic v2 arg models, and call classification."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from verkt.domain import RiskTier, norm_path


def _nonempty(val: str) -> str:
    if "\x00" in val or not val.strip():
        raise ValueError("value must be a non-empty string without NUL bytes")
    return val


NonEmptyStr = Annotated[str, AfterValidator(_nonempty)]


class _StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ShellArgs(_StrictArgs):
    cmd: NonEmptyStr
    readonly: StrictBool = True


class FileArgs(_StrictArgs):
    op: Literal["read_range", "edit_patch", "write_new"]
    path: NonEmptyStr
    start_line: StrictInt = 1
    end_line: StrictInt = 200
    old_text: str | None = None
    new_text: str | None = None
    content: str | None = None

    @model_validator(mode="after")
    def _v_op_fields(self) -> FileArgs:
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError("start_line must be >= 1 and end_line >= start_line")
        if self.op == "edit_patch" and (not self.old_text or self.new_text is None):
            raise ValueError("edit_patch requires non-empty old_text and non-null new_text")
        if self.op == "write_new" and self.content is None:
            raise ValueError("write_new requires non-null content")
        return self


class SearchArgs(_StrictArgs):
    pattern: NonEmptyStr
    path: NonEmptyStr = "."
    glob: str | None = None
    max_results: StrictInt = Field(default=50, ge=1, le=500)


class CodeExecArgs(_StrictArgs):
    code: NonEmptyStr


class ToolSearchArgs(_StrictArgs):
    query: NonEmptyStr
    limit: StrictInt = Field(default=8, ge=1, le=50)


class CallPluginToolArgs(_StrictArgs):
    plugin_id: NonEmptyStr
    tool_name: NonEmptyStr
    args: dict[str, Any] = Field(default_factory=dict)


class ArtifactReadArgs(_StrictArgs):
    artifact_id: NonEmptyStr
    offset: StrictInt = Field(default=0, ge=0)
    limit: StrictInt = Field(default=8000, ge=1, le=32_000)


_ARG_MODELS: dict[str, type[_StrictArgs]] = {
    "shell": ShellArgs, "file": FileArgs, "search": SearchArgs,
    "code_exec": CodeExecArgs, "tool_search": ToolSearchArgs, "call_plugin_tool": CallPluginToolArgs,
    "artifact_read": ArtifactReadArgs,
}


def _schema(name: str, desc: str, props: dict[str, Any], req: list[str]) -> dict[str, Any]:
    params = {"type": "object", "additionalProperties": False, "properties": props, "required": req}
    return {"name": name, "description": desc, "parameters": params}


_CORE_SCHEMAS: tuple[dict[str, Any], ...] = (
    _schema("shell", "Run command in OS sandbox (RO by default).",
            {"cmd": {"type": "string"}, "readonly": {"type": "boolean", "default": True}}, ["cmd"]),
    _schema("file", "Read line range, apply exact patch, or write file.", {
        "op": {"type": "string", "enum": ["read_range", "edit_patch", "write_new"]},
        "path": {"type": "string"}, "start_line": {"type": "integer", "default": 1},
        "end_line": {"type": "integer", "default": 200}, "old_text": {"type": ["string", "null"]},
        "new_text": {"type": ["string", "null"]}, "content": {"type": ["string", "null"]},
    }, ["op", "path"]),
    _schema("search", "Search workspace text with ripgrep.", {"pattern": {"type": "string"},
            "path": {"type": "string", "default": "."}, "glob": {"type": ["string", "null"]},
            "max_results": {"type": "integer", "default": 50}}, ["pattern"]),
    _schema("code_exec", "Run Python in RO sandbox with call_tool RPC.", {"code": {"type": "string"}}, ["code"]),
    _schema("tool_search", "Search available external plugin tools.",
            {"query": {"type": "string"}, "limit": {"type": "integer", "default": 8}}, ["query"]),
    _schema("call_plugin_tool", "Invoke an external plugin tool (untrusted output).",
            {"plugin_id": {"type": "string"}, "tool_name": {"type": "string"}, "args": {"type": "object"}},
            ["plugin_id", "tool_name"]),
    _schema("artifact_read", "Read slice of offloaded artifact.",
            {"artifact_id": {"type": "string"}, "offset": {"type": "integer", "default": 0},
             "limit": {"type": "integer", "default": 8000}}, ["artifact_id"]),
)


def core_tool_schemas() -> list[dict[str, Any]]:
    """Return deterministic copy of the 7 static core tool JSON schemas."""
    return json.loads(json.dumps(_CORE_SCHEMAS, sort_keys=True, separators=(",", ":")))


_TIER_MAP: dict[str, RiskTier] = {t.value: t for t in RiskTier}


def _resolve_target(raw_path: str, workspace_root: str) -> str:
    p = Path(raw_path)
    return str(norm_path(str(p if p.is_absolute() else Path(workspace_root) / p)))


def classify_tool_call(
    tool_name: str, args: dict[str, Any], workspace_root: str, *, plugin_catalog: Sequence[dict[str, Any]] = (),
) -> tuple[RiskTier, tuple[str, ...]]:
    """Validate tool args via Pydantic v2 and classify RiskTier + resolved target_paths."""
    model_cls = _ARG_MODELS.get(tool_name)
    if model_cls is None:
        raise ValueError(f"Unknown core tool: {tool_name!r}")
    parsed, ws = model_cls.model_validate(args), workspace_root
    if isinstance(parsed, FileArgs):
        return (RiskTier.RO if parsed.op == "read_range" else RiskTier.RW_WORKTREE), (_resolve_target(parsed.path, ws),)
    if isinstance(parsed, ShellArgs):
        return (RiskTier.RO if parsed.readonly else RiskTier.RW_WORKTREE), ()
    if isinstance(parsed, SearchArgs):
        return RiskTier.RO, (_resolve_target(parsed.path, workspace_root),)
    if isinstance(parsed, (CodeExecArgs, ToolSearchArgs, ArtifactReadArgs)):
        return RiskTier.RO, ()
    assert isinstance(parsed, CallPluginToolArgs)
    for item in plugin_catalog:
        if item.get("plugin_id") == parsed.plugin_id and item.get("tool_name") == parsed.tool_name:
            rt = item.get("risk_tier")
            if isinstance(rt, str) and rt in _TIER_MAP:
                return _TIER_MAP[rt], ()
            return (RiskTier.RO, ()) if rt is None and item.get("readonly") is True else (RiskTier.TIER3_EXTERNAL, ())
    return RiskTier.TIER3_EXTERNAL, ()

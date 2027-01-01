"""Strict SSE chunk-accumulator state machine for OpenAI-compat and Anthropic streams."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, cast

from verkt.domain.models import VerktError


class StreamTruncatedError(VerktError):
    """Fail-closed error when an SSE stream ends before terminal completion."""


class RawUsage(NamedTuple):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class _ToolBuf:
    call_id: str = ""
    name: str = ""
    args: list[str] = field(default_factory=list[str])
    init_in: dict[str, Any] | None = None
    closed: bool = False


def _nn(v: object, default: int = 0) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else default


def _idx(v: object, label: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise StreamTruncatedError(f"Invalid {label} index: {v!r}")
    return v


def _as_dict(v: object) -> dict[str, Any] | None:
    return cast(dict[str, Any], v) if isinstance(v, dict) else None


class SseAccumulator:
    """Fail-closed SSE accumulator; never emits partial tool calls before completion."""

    def __init__(self, protocol: Literal["openai", "anthropic"]) -> None:
        if protocol not in ("openai", "anthropic"):
            raise ValueError(f"Unsupported SSE protocol: {protocol!r}")
        self._proto, self._event, self._finish, self._done = protocol, "", cast(str | None, None), False
        self._text: list[str] = []
        self._tools: dict[int, _ToolBuf] = {}
        self._open_text: set[int] = set()
        self._in = self._cached = self._write = self._out = 0

    def feed_line(self, line: str) -> str | None:
        s = line.rstrip("\r\n")
        if not s or s.startswith(":"):
            return None
        if s.startswith("event:"):
            self._event = s[6:].strip()
            return None
        if not s.startswith("data:"):
            return None
        data = s[5:].lstrip(" ")
        if self._proto == "openai" and data == "[DONE]":
            self._done = True
            return None
        try:
            payload = _as_dict(json.loads(data))
        except json.JSONDecodeError as exc:
            raise StreamTruncatedError(f"Malformed SSE JSON frame: {exc}") from exc
        if payload is None:
            raise StreamTruncatedError("SSE frame payload must be a JSON object")
        return (self._on_openai if self._proto == "openai" else self._on_anthropic)(payload)

    def _on_openai(self, p: dict[str, Any]) -> str | None:
        if (ud := _as_dict(p.get("usage"))) is not None:
            det = _as_dict(ud.get("prompt_tokens_details"))
            self._in, self._out = _nn(ud.get("prompt_tokens"), self._in), _nn(ud.get("completion_tokens"), self._out)
            self._cached = _nn(det.get("cached_tokens") if det else ud.get("cached_tokens"), self._cached)
        ch_list = p.get("choices")
        if not isinstance(ch_list, list) or not ch_list or (ch := _as_dict(cast(list[object], ch_list)[0])) is None:
            return None
        delta_text: str | None = None
        if (dd := _as_dict(ch.get("delta"))) is not None:
            if isinstance(c := dd.get("content"), str) and c:
                self._text.append(c)
                delta_text = c
            for it in (d for x in (dd.get("tool_calls") or ()) if (d := _as_dict(x)) is not None):
                buf = self._tools.setdefault(_idx(it.get("index"), "tool_call"), _ToolBuf())
                buf.call_id = cid if isinstance(cid := it.get("id"), str) and cid else buf.call_id
                if (fnd := _as_dict(it.get("function"))) is not None:
                    buf.name += fnd["name"] if isinstance(fnd.get("name"), str) else ""
                    if isinstance(ar := fnd.get("arguments"), str):
                        buf.args.append(ar)
        if isinstance(fr := ch.get("finish_reason"), str) and fr:
            self._finish = fr
        return delta_text

    def _on_anthropic(self, p: dict[str, Any]) -> str | None:
        ev = str(p.get("type") or self._event)
        if ev == "message_start" and (m := _as_dict(p.get("message"))) and (ud := _as_dict(m.get("usage"))):
            self._in, self._out = _nn(ud.get("input_tokens"), self._in), _nn(ud.get("output_tokens"), self._out)
            self._cached = _nn(ud.get("cache_read_input_tokens"), self._cached)
            self._write = _nn(ud.get("cache_creation_input_tokens"), self._write)
        elif ev == "content_block_start" and (bd := _as_dict(p.get("content_block"))):
            idx, bt = _idx(p.get("index"), "block_start"), bd.get("type")
            if bt == "text":
                self._open_text.add(idx)
                if isinstance(t := bd.get("text"), str) and t:
                    self._text.append(t)
                    return t
            elif bt == "tool_use":
                cid, nm = bd.get("id"), bd.get("name")
                if not (isinstance(cid, str) and cid and isinstance(nm, str) and nm):
                    raise StreamTruncatedError("Anthropic tool_use missing id or name")
                self._tools[idx] = _ToolBuf(call_id=cid, name=nm, init_in=_as_dict(bd.get("input")))
        elif ev == "content_block_delta" and (dd := _as_dict(p.get("delta"))):
            idx, dt = _idx(p.get("index"), "block_delta"), dd.get("type")
            if dt == "text_delta":
                if idx not in self._open_text:
                    raise StreamTruncatedError(f"text_delta for unopened block {idx}")
                if isinstance(t := dd.get("text"), str) and t:
                    self._text.append(t)
                    return t
            elif dt == "input_json_delta":
                buf = self._tools.get(idx)
                if buf is None or buf.closed:
                    raise StreamTruncatedError(f"input_json_delta for unopened/closed tool block {idx}")
                if isinstance(pj := dd.get("partial_json"), str):
                    buf.args.append(pj)
        elif ev == "content_block_stop":
            idx = _idx(p.get("index"), "block_stop")
            self._open_text.discard(idx)
            if idx in self._tools:
                self._tools[idx].closed = True
        elif ev == "message_delta":
            if (ud := _as_dict(p.get("usage"))) is not None:
                self._out = _nn(ud.get("output_tokens"), self._out)
            if (dd := _as_dict(p.get("delta"))) and isinstance(dd.get("stop_reason"), str):
                self._finish = dd["stop_reason"]
        elif ev == "message_stop":
            self._done = True
        elif ev == "error":
            raise StreamTruncatedError(f"Anthropic stream error: {p.get('error')!r}")
        return None

    def finalize(self) -> tuple[dict[str, Any], RawUsage]:
        bad = (not self._done or self._finish is None) if self._proto == "openai" else (
            not self._done or bool(self._open_text) or any(not b.closed for b in self._tools.values()))
        if bad:
            raise StreamTruncatedError(f"{self._proto} SSE stream ended incomplete or with unclosed block")
        tcs: list[dict[str, str]] = []
        for idx in sorted(self._tools):
            b = self._tools[idx]
            if not b.call_id or not b.name:
                raise StreamTruncatedError(f"Incomplete tool call at index {idx}")
            raw_ar = "".join(b.args)
            fallback = json.dumps(b.init_in, separators=(",", ":")) if b.init_in is not None else "{}"
            ar = raw_ar if raw_ar.strip() else fallback
            tcs.append({"id": b.call_id, "name": b.name, "arguments": ar})
        usage = RawUsage(self._in, self._cached, self._write, self._out)
        return {"role": "assistant", "content": "".join(self._text), "tool_calls": tcs}, usage

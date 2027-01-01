"""OpenAI-compat, Anthropic SSE backends, and fail-closed CapabilityRouter."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from contextlib import AsyncExitStack
from contextvars import ContextVar
from typing import Any, Literal, cast

import httpx

from verkt.domain import models as dm
from verkt.domain.protocols import ModelBackend
from verkt.llm.sse import RawUsage, SseAccumulator, StreamTruncatedError

Msgs = Sequence[dict[str, Any]]
Res = tuple[dict[str, Any], dm.LlmUsage]


def _pfx(m: dict[str, Any], p: str) -> str:
    s = str(m.get("content", ""))
    return s if s.startswith(p) else f"{p}{s}"


def _tc_fn(t: dict[str, Any]) -> dict[str, Any]:
    fn = t.get("function")
    return cast(dict[str, Any], fn) if t.get("type") == "function" and isinstance(fn, dict) else t


def _oai_args(ar: Any) -> str:
    return ar if isinstance(ar, str) else ("{}" if ar is None else json.dumps(ar, separators=(",", ":")))


def _to_oai_tc(t: dict[str, Any]) -> dict[str, Any]:
    fn = _tc_fn(t)
    f = {"name": fn["name"], "arguments": _oai_args(fn.get("arguments", "{}"))}
    return {"id": t["id"], "type": "function", "function": f}


def _to_oai_tool(t: dict[str, Any]) -> dict[str, Any]:
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        return dict(t)
    params = t.get("parameters", {"type": "object", "properties": {}})
    fn = {"name": t["name"], "description": t.get("description", ""), "parameters": params}
    return {"type": "function", "function": fn}


def _to_oai_msg(msg: dict[str, Any]) -> dict[str, Any]:
    role = str(msg.get("role", "user"))
    if role == "steer":
        return {"role": "user", "content": _pfx(msg, "[STEER] ")}
    out: dict[str, Any] = {"role": role, "content": msg.get("content", "")}
    if role == "tool":
        out.update({k: msg[k] for k in ("tool_call_id", "name") if k in msg})
    elif role == "assistant" and msg.get("tool_calls"):
        out["tool_calls"] = [_to_oai_tc(t) for t in msg["tool_calls"]]
    return out


def _parse_anth_input(ar: Any) -> dict[str, Any]:
    try:
        obj: object = json.loads(ar) if isinstance(ar, str) else ar
    except json.JSONDecodeError:
        return {"_raw": ar}
    return cast(dict[str, Any], obj) if isinstance(obj, dict) else {"_raw": ar}


def _make_usage(cap: dm.CapabilityMatrix, raw: RawUsage, lat: int, *, incl_cached: bool) -> dm.LlmUsage:
    nc = max(0, raw.input_tokens - raw.cached_input_tokens) if incl_cached else raw.input_tokens
    cost = ((nc + raw.cache_write_tokens) * cap.input_usd_per_1m + raw.cached_input_tokens * cap.cached_input_usd_per_1m
            + raw.output_tokens * cap.output_usd_per_1m) / 1_000_000.0
    return dm.LlmUsage(raw.input_tokens, raw.cached_input_tokens, raw.cache_write_tokens, raw.output_tokens, cost, lat)


def _to_anth_tool(t: dict[str, Any]) -> dict[str, Any]:
    if t.get("type") == "function" and isinstance(fn := t.get("function"), dict):
        d = cast(dict[str, Any], fn)
        return {"name": d["name"], "description": d.get("description", ""), "input_schema": d.get("parameters", {})}
    return dict(t)


def _to_anth_tc(tc: dict[str, Any]) -> dict[str, Any]:
    fn = _tc_fn(tc)
    inp = _parse_anth_input(fn.get("arguments", "{}"))
    return {"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": inp}


def _is_anth_tr(m: dict[str, Any]) -> bool:
    c: object = m.get("content")
    if m.get("role") != "user" or not isinstance(c, list) or not c:
        return False
    items = cast(list[object], c)
    return all(isinstance(b, dict) and cast(dict[str, Any], b).get("type") == "tool_result" for b in items)


def _merge_anth_tool_results(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in msgs:
        if out and _is_anth_tr(out[-1]) and _is_anth_tr(m):
            out[-1] = {"role": "user", "content": [*out[-1]["content"], *m["content"]]}
        else:
            out.append(m)
    return out


def _to_anth_msg(m: dict[str, Any]) -> dict[str, Any]:
    role = m.get("role", "user")
    if role in ("steer", "system"):
        return {"role": "user", "content": _pfx(m, "[STEER] " if role == "steer" else "[SYSTEM_NOTE] ")}
    if role == "tool":
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(m.get("tool_call_id", "")),
                                             "content": str(m.get("content", ""))}]}
    if role == "assistant" and m.get("tool_calls"):
        txt: list[dict[str, Any]] = [{"type": "text", "text": str(m["content"])}] if m.get("content") else []
        uses = [_to_anth_tc(tc) for tc in m["tool_calls"]]
        return {"role": "assistant", "content": [*txt, *uses]}
    return {"role": role, "content": m.get("content", "")}


class _HttpBackend:
    def __init__(self, *, base_url: str, api_key: str, capability: dm.CapabilityMatrix,
                 timeout_sec: float = 60.0, client: httpx.AsyncClient | None = None) -> None:
        if not base_url.strip():
            raise ValueError("base_url must be non-empty")
        dm.require_pos_finite_float("timeout_sec", timeout_sec)
        self._base_url, self._api_key, self._cap, self._timeout_sec, self._client = (
            base_url.rstrip("/"), api_key, capability, timeout_sec, client)

    def capabilities(self) -> dm.CapabilityMatrix:
        return self._cap

    async def _stream(self, url: str, headers: dict[str, str], payload: dict[str, Any],
                      proto: Literal["openai", "anthropic"]) -> Res:
        t0, acc = time.monotonic(), SseAccumulator(proto)
        async with AsyncExitStack() as stack:
            cli = self._client or await stack.enter_async_context(httpx.AsyncClient(timeout=self._timeout_sec))
            async with cli.stream("POST", url, headers=headers, json=payload, timeout=self._timeout_sec) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    acc.feed_line(line)
        msg, raw = acc.finalize()
        lat = max(0, int((time.monotonic() - t0) * 1000))
        return msg, _make_usage(self._cap, raw, lat, incl_cached=proto == "openai")


class OpenAICompatBackend(_HttpBackend):
    async def complete(self, *, frozen_prefix: Msgs, timeline: Msgs, ephemeral_tail: Msgs = (),
                       tools: Msgs = (), purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP) -> Res:
        payload: dict[str, Any] = {
            "model": self._cap.model_id, "stream": True, "stream_options": {"include_usage": True},
            "messages": [_to_oai_msg(m) for m in (*frozen_prefix, *timeline, *ephemeral_tail)],
            **({"tools": [_to_oai_tool(t) for t in tools]} if tools else {})}
        headers = {"Accept": "text/event-stream", "Content-Type": "application/json",
                   **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {})}
        return await self._stream(f"{self._base_url}/chat/completions", headers, payload, "openai")


class AnthropicBackend(_HttpBackend):
    def __init__(self, *, base_url: str, api_key: str, capability: dm.CapabilityMatrix, timeout_sec: float = 60.0,
                 api_version: str = "2023-06-01", max_tokens: int = 4096,
                 client: httpx.AsyncClient | None = None) -> None:
        super().__init__(base_url=base_url, api_key=api_key, capability=capability,
                         timeout_sec=timeout_sec, client=client)
        dm.require_pos_int("max_tokens", max_tokens)
        self._api_version, self._max_tokens = api_version, max_tokens

    async def complete(self, *, frozen_prefix: Msgs, timeline: Msgs, ephemeral_tail: Msgs = (),
                       tools: Msgs = (), purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP) -> Res:
        sys: list[dict[str, Any]] = [
            {"type": "text", "text": str(m.get("content", ""))} for m in frozen_prefix if m.get("role") == "system"]
        non_sys = (*(x for x in frozen_prefix if x.get("role") != "system"), *timeline, *ephemeral_tail)
        msgs = _merge_anth_tool_results([_to_anth_msg(m) for m in non_sys])
        a_tools = [_to_anth_tool(t) for t in tools]
        for g in ((sys, a_tools) if self._cap.supports_prompt_cache else ()):
            if g:
                g[-1]["cache_control"] = {"type": "ephemeral"}
        payload: dict[str, Any] = {
            "model": self._cap.model_id, "max_tokens": self._max_tokens, "messages": msgs, "stream": True,
            **({"system": sys} if sys else {}), **({"tools": a_tools} if a_tools else {})}
        url = f"{self._base_url}/messages" if self._base_url.endswith("/v1") else f"{self._base_url}/v1/messages"
        headers = {"x-api-key": self._api_key, "anthropic-version": self._api_version,
                   "Content-Type": "application/json", "Accept": "text/event-stream"}
        return await self._stream(url, headers, payload, "anthropic")


class CapabilityRouter:
    def __init__(self, candidates: Sequence[ModelBackend]) -> None:
        if not candidates:
            raise ValueError("CapabilityRouter requires at least one ModelBackend candidate")
        self._candidates = tuple(candidates)
        self._last_cap_var: ContextVar[dm.CapabilityMatrix | None] = ContextVar("verkt_router_last_cap", default=None)
        self._last_cap: dm.CapabilityMatrix = self._candidates[0].capabilities()

    def capabilities(self) -> dm.CapabilityMatrix:
        return self._last_cap_var.get() or self._last_cap

    async def complete(self, *, frozen_prefix: Msgs, timeline: Msgs, ephemeral_tail: Msgs = (),
                       tools: Msgs = (), purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP) -> Res:
        est = max(1, len(json.dumps([*frozen_prefix, *timeline, *ephemeral_tail, *tools], separators=(",", ":"))) // 4)
        reasons: list[str] = []
        for backend in self._candidates:
            cap = backend.capabilities()
            tag = f"{cap.provider_id}/{cap.model_id}"
            if tools and not cap.supports_tools:
                reasons.append(f"{tag}: capability_drop(supports_tools=False)")
            elif est >= cap.max_context_tokens:
                reasons.append(f"{tag}: context_exceeded({est}>={cap.max_context_tokens})")
            else:
                try:
                    res = await backend.complete(frozen_prefix=frozen_prefix, timeline=timeline,
                                                 ephemeral_tail=ephemeral_tail, tools=tools, purpose=purpose)
                    self._last_cap_var.set(cap)
                    self._last_cap = cap
                    return res
                except (httpx.HTTPError, StreamTruncatedError) as exc:
                    reasons.append(f"{tag}: {type(exc).__name__}({exc})")
        raise dm.VerktError(f"CapabilityRouter failed closed: {'; '.join(reasons)}")

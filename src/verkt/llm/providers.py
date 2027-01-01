"""OpenAI-compat, Anthropic SSE backends, and fail-closed CapabilityRouter."""

from __future__ import annotations

import inspect
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from contextvars import ContextVar
from typing import Any, Literal, cast

import httpx

from verkt.domain import models as dm
from verkt.domain.protocols import ModelBackend
from verkt.llm.sse import RawUsage, SseAccumulator, StreamTruncatedError

Msgs = Sequence[dict[str, Any]]
Res = tuple[dict[str, Any], dm.LlmUsage]
DeltaCb = Callable[[str], Awaitable[None] | None]


async def _emit_delta(on_delta: DeltaCb, chunk: str) -> None:
    try:
        res = on_delta(chunk)
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logging.getLogger(__name__).debug("on_delta error: %s", exc)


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
    return {"id": t["id"], "type": "function",
            "function": {"name": fn["name"], "arguments": _oai_args(fn.get("arguments", "{}"))}}


def _to_oai_tool(t: dict[str, Any]) -> dict[str, Any]:
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        return dict(t)
    return {"type": "function", "function": {
        "name": t["name"], "description": t.get("description", ""),
        "parameters": t.get("parameters", {"type": "object", "properties": {}})}}


def _wire_content(content: Any, *, provider: str, vision: bool) -> Any:
    if not isinstance(content, list):
        return content
    out: list[dict[str, Any]] = []
    for raw in cast(list[object], content):
        if not isinstance(raw, dict):
            continue
        b = cast(dict[str, Any], raw)
        bt, mime, b64 = str(b.get("type", "")), str(b.get("mime_type") or ""), str(b.get("data_b64") or "")
        if bt == "text":
            out.append({"type": "text", "text": str(b.get("text", ""))})
        elif bt == "image" and b64 and vision:
            img = ({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}} if provider == "openai"
                   else {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}})
            out.append(img)
        elif bt == "document" and mime == "application/pdf" and b64 and vision and provider == "anthropic":
            out.append({"type": "document", "source": {"type": "base64", "media_type": mime, "data": b64}})
        else:
            fn, a, s = b.get("filename"), b.get("artifact_id"), b.get("byte_size")
            out.append({"type": "text", "text": f"[ATTACHED {bt} filename={fn} mime={mime} artifact_id={a} bytes={s}]"})
    return out


def _to_oai_msg(msg: dict[str, Any], *, vision: bool = False) -> dict[str, Any]:
    role = str(msg.get("role", "user"))
    if role == "steer":
        return {"role": "user", "content": _pfx(msg, "[STEER] ")}
    body = _wire_content(msg.get("content", ""), provider="openai", vision=vision)
    out: dict[str, Any] = {"role": role, "content": body}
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
    f = _tc_fn(tc)
    return {"type": "tool_use", "id": tc["id"], "name": f["name"], "input": _parse_anth_input(f.get("arguments", "{}"))}


def _is_anth_tr(m: dict[str, Any]) -> bool:
    if m.get("role") != "user" or not isinstance(c := m.get("content"), list) or not c:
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


def _to_anth_msg(m: dict[str, Any], *, vision: bool = False) -> dict[str, Any]:
    role = m.get("role", "user")
    if role in ("steer", "system"):
        return {"role": "user", "content": _pfx(m, "[STEER] " if role == "steer" else "[SYSTEM_NOTE] ")}
    if role == "tool":
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(m.get("tool_call_id", "")),
                                             "content": str(m.get("content", ""))}]}
    if role == "assistant" and m.get("tool_calls"):
        txt: list[dict[str, Any]] = [{"type": "text", "text": str(m["content"])}] if m.get("content") else []
        return {"role": "assistant", "content": [*txt, *(_to_anth_tc(tc) for tc in m["tool_calls"])]}
    return {"role": role, "content": _wire_content(m.get("content", ""), provider="anthropic", vision=vision)}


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
                      proto: Literal["openai", "anthropic"], on_delta: DeltaCb | None = None) -> Res:
        t0, acc = time.monotonic(), SseAccumulator(proto)
        async with AsyncExitStack() as stack:
            cli = self._client or await stack.enter_async_context(httpx.AsyncClient(timeout=self._timeout_sec))
            async with cli.stream("POST", url, headers=headers, json=payload, timeout=self._timeout_sec) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    delta = acc.feed_line(line)
                    if delta and on_delta is not None:
                        await _emit_delta(on_delta, delta)
        msg, raw = acc.finalize()
        return msg, _make_usage(self._cap, raw, max(0, int((time.monotonic() - t0) * 1000)),
                                incl_cached=proto == "openai")


class OpenAICompatBackend(_HttpBackend):
    async def complete(self, *, frozen_prefix: Msgs, timeline: Msgs, ephemeral_tail: Msgs = (),
                       tools: Msgs = (), purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP,
                       on_delta: DeltaCb | None = None) -> Res:
        ms = [_to_oai_msg(m, vision=self._cap.supports_vision) for m in (*frozen_prefix, *timeline, *ephemeral_tail)]
        payload: dict[str, Any] = {
            "model": self._cap.model_id, "stream": True, "stream_options": {"include_usage": True}, "messages": ms,
            **({"tools": [_to_oai_tool(t) for t in tools]} if tools else {})}
        headers = {"Accept": "text/event-stream", "Content-Type": "application/json",
                   **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {})}
        return await self._stream(f"{self._base_url}/chat/completions", headers, payload, "openai", on_delta)


class AnthropicBackend(_HttpBackend):
    def __init__(self, *, base_url: str, api_key: str, capability: dm.CapabilityMatrix, timeout_sec: float = 60.0,
                 api_version: str = "2023-06-01", max_tokens: int = 4096,
                 client: httpx.AsyncClient | None = None) -> None:
        super().__init__(base_url=base_url, api_key=api_key, capability=capability,
                         timeout_sec=timeout_sec, client=client)
        dm.require_pos_int("max_tokens", max_tokens)
        self._api_version, self._max_tokens = api_version, max_tokens

    async def complete(self, *, frozen_prefix: Msgs, timeline: Msgs, ephemeral_tail: Msgs = (),
                       tools: Msgs = (), purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP,
                       on_delta: DeltaCb | None = None) -> Res:
        sys: list[dict[str, Any]] = [
            {"type": "text", "text": str(m.get("content", ""))} for m in frozen_prefix if m.get("role") == "system"]
        non_sys = (*(x for x in frozen_prefix if x.get("role") != "system"), *timeline, *ephemeral_tail)
        msgs = _merge_anth_tool_results([_to_anth_msg(m, vision=self._cap.supports_vision) for m in non_sys])
        a_tools = [_to_anth_tool(t) for t in tools]
        for g in [x for x in (sys, a_tools) if x and self._cap.supports_prompt_cache]:
            g[-1]["cache_control"] = {"type": "ephemeral"}
        payload: dict[str, Any] = {
            "model": self._cap.model_id, "max_tokens": self._max_tokens, "messages": msgs, "stream": True,
            **({"system": sys} if sys else {}), **({"tools": a_tools} if a_tools else {})}
        url = f"{self._base_url}/messages" if self._base_url.endswith("/v1") else f"{self._base_url}/v1/messages"
        headers = {"x-api-key": self._api_key, "anthropic-version": self._api_version,
                   "Content-Type": "application/json", "Accept": "text/event-stream"}
        return await self._stream(url, headers, payload, "anthropic", on_delta)


def _est_item(m: dict[str, Any]) -> tuple[int, int]:
    if not isinstance(c := m.get("content"), list):
        return len(json.dumps(m, separators=(",", ":"))), 0
    bs = [cast(dict[str, Any], b) for b in cast(list[object], c) if isinstance(b, dict)]
    md = sum(b.get("type") in ("image", "document") for b in bs)
    st = [{k: v for k, v in b.items() if k != "data_b64"} for b in bs]
    return len(json.dumps({**m, "content": st}, separators=(",", ":"))), md


class CapabilityRouter:
    def __init__(self, candidates: Sequence[ModelBackend]) -> None:
        if not candidates:
            raise ValueError("CapabilityRouter requires at least one ModelBackend candidate")
        self._candidates, self._last_cap = tuple(candidates), candidates[0].capabilities()
        self._last_cap_var: ContextVar[dm.CapabilityMatrix | None] = ContextVar("verkt_router_last_cap", default=None)

    def capabilities(self) -> dm.CapabilityMatrix:
        return self._last_cap_var.get() or self._last_cap

    async def complete(self, *, frozen_prefix: Msgs, timeline: Msgs, ephemeral_tail: Msgs = (),
                       tools: Msgs = (), purpose: dm.LlmCallPurpose = dm.LlmCallPurpose.MAIN_LOOP,
                       on_delta: DeltaCb | None = None) -> Res:
        pairs = [_est_item(x) for x in (*frozen_prefix, *timeline, *ephemeral_tail, *tools)]
        est = max(1, sum(c for c, _ in pairs) // 4 + sum(m for _, m in pairs) * 1000)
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
                    kw: dict[str, Any] = {"frozen_prefix": frozen_prefix, "timeline": timeline,
                                          "ephemeral_tail": ephemeral_tail, "tools": tools, "purpose": purpose}
                    if on_delta is not None and "on_delta" in inspect.signature(backend.complete).parameters:
                        kw["on_delta"] = on_delta
                    res = await cast(Callable[..., Awaitable[Res]], backend.complete)(**kw)
                    self._last_cap_var.set(cap)
                    self._last_cap = cap
                    return res
                except (httpx.HTTPError, StreamTruncatedError) as exc:
                    reasons.append(f"{tag}: {type(exc).__name__}({exc})")
        raise dm.VerktError(f"CapabilityRouter failed closed: {'; '.join(reasons)}")

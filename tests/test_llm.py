"""Live-server SSE, 3-tier JSON repair, and CapabilityRouter tests for verkt.llm."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from pydantic import BaseModel

from verkt.aci import core_tool_schemas
from verkt.domain.models import CapabilityMatrix, LlmCallPurpose, VerktError
from verkt.domain.protocols import ModelBackend
from verkt.llm import (
    AnthropicBackend,
    CapabilityRouter,
    OpenAICompatBackend,
    SseAccumulator,
    StreamTruncatedError,
    ToolArgsRepairError,
    repair_tool_args,
    validate_tool_args,
)


def _sse(payload: dict[str, Any] | str, event: str | None = None) -> bytes:
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    body = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    lines.append(f"data: {body}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


@asynccontextmanager
async def _local_sse_server() -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
    recorded: list[dict[str, Any]] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = (await reader.readline()).decode("utf-8")
            if not req_line:
                return
            _, path, _ = req_line.strip().split(" ", 2)
            headers: dict[str, str] = {}
            while True:
                h = (await reader.readline()).decode("utf-8")
                if h in ("\r\n", "\n", ""):
                    break
                k, _, v = h.partition(":")
                headers[k.strip().lower()] = v.strip()
            clen = int(headers.get("content-length", "0"))
            raw_body = await reader.readexactly(clen) if clen > 0 else b"{}"
            recorded.append({"path": path, "headers": headers, "body": json.loads(raw_body.decode("utf-8"))})

            if path == "/fail503/chat/completions":
                resp = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 11\r\nConnection: close\r\n\r\noverloaded!"
                writer.write(resp)
                await writer.drain()
                return

            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()

            if path == "/openai/chat/completions":
                tc1 = {"index": 0, "id": "call_1", "function": {"name": "file", "arguments": '{"path":'}}
                tc2 = {"index": 0, "function": {"arguments": ' "a.py"}'}}
                usage = {
                    "prompt_tokens": 2000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 1500},
                }
                chunks = [
                    _sse({"choices": [{"delta": {"content": "Checking "}, "finish_reason": None}]}),
                    _sse({"choices": [{"delta": {"content": "file..."}, "finish_reason": None}]}),
                    _sse({"choices": [{"delta": {"tool_calls": [tc1]}, "finish_reason": None}]}),
                    _sse({"choices": [{"delta": {"tool_calls": [tc2]}, "finish_reason": "tool_calls"}]}),
                    _sse({"choices": [], "usage": usage}),
                    _sse("[DONE]"),
                ]
                for c in chunks:
                    writer.write(c)
                    await writer.drain()
            elif path == "/anthropic/v1/messages":
                a_usage = {
                    "input_tokens": 500,
                    "cache_read_input_tokens": 1200,
                    "cache_creation_input_tokens": 300,
                    "output_tokens": 1,
                }
                tu_blk = {"type": "tool_use", "id": "toolu_1", "name": "shell", "input": {}}
                d_txt = {"type": "text_delta", "text": "Running tool"}
                d_j1 = {"type": "input_json_delta", "partial_json": '{"cmd":'}
                d_j2 = {"type": "input_json_delta", "partial_json": ' "ls"}'}
                chunks = [
                    _sse({"type": "message_start", "message": {"usage": a_usage}}, "message_start"),
                    _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                    _sse({"type": "content_block_delta", "index": 0, "delta": d_txt}),
                    _sse({"type": "content_block_stop", "index": 0}),
                    _sse({"type": "content_block_start", "index": 1, "content_block": tu_blk}),
                    _sse({"type": "content_block_delta", "index": 1, "delta": d_j1}),
                    _sse({"type": "content_block_delta", "index": 1, "delta": d_j2}),
                    _sse({"type": "content_block_stop", "index": 1}),
                    _sse(
                        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 80}}
                    ),
                    _sse({"type": "message_stop"}, "message_stop"),
                ]
                for c in chunks:
                    writer.write(c)
                    await writer.drain()
            elif path == "/truncated/chat/completions":
                tc_cut = {"index": 0, "id": "call_cut", "function": {"name": "file", "arguments": '{"path": "un'}}
                writer.write(_sse({"choices": [{"delta": {"tool_calls": [tc_cut]}, "finish_reason": None}]}))
                await writer.drain()
            elif path == "/truncated/v1/messages":
                tu_cut = {"type": "tool_use", "id": "toolu_cut", "name": "shell", "input": {}}
                pj_cut = {"type": "input_json_delta", "partial_json": '{"cmd": "rm'}
                writer.write(_sse({"type": "content_block_start", "index": 0, "content_block": tu_cut}))
                writer.write(_sse({"type": "content_block_delta", "index": 0, "delta": pj_cut}))
                await writer.drain()
            elif path in ("/fallback/chat/completions", "/notools/chat/completions"):
                writer.write(_sse({"choices": [{"delta": {"content": "fallback ok"}, "finish_reason": "stop"}]}))
                writer.write(_sse({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}))
                writer.write(_sse("[DONE]"))
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", recorded
    finally:
        server.close()
        await server.wait_closed()


def _cap(
    provider: str = "openai",
    model: str = "gpt-5",
    *,
    supports_tools: bool = True,
    max_ctx: int = 128_000,
    in_price: float = 2.0,
    cached_price: float = 0.5,
    out_price: float = 8.0,
) -> CapabilityMatrix:
    return CapabilityMatrix(
        provider_id=provider,
        model_id=model,
        max_context_tokens=max_ctx,
        supports_tools=supports_tools,
        supports_prompt_cache=True,
        supports_strict_json=True,
        input_usd_per_1m=in_price,
        cached_input_usd_per_1m=cached_price,
        output_usd_per_1m=out_price,
    )


async def test_openai_sse_streaming_steer_ephemeral_and_cached_cost() -> None:
    async with _local_sse_server() as (base_url, recorded):
        backend = OpenAICompatBackend(base_url=f"{base_url}/openai", api_key="sk-test", capability=_cap())
        assert isinstance(backend, ModelBackend)
        tools = [{"type": "function", "function": {"name": "file", "parameters": {"type": "object"}}}]
        msg, usage = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "Core instructions"}],
            timeline=[
                {"role": "user", "content": "inspect a.py"},
                {"role": "steer", "content": "focus on line 10"},
            ],
            ephemeral_tail=[{"role": "user", "content": "[BUDGET] 80% remaining"}],
            tools=tools,
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg == {
            "role": "assistant",
            "content": "Checking file...",
            "tool_calls": [{"id": "call_1", "name": "file", "arguments": '{"path": "a.py"}'}],
        }
        assert usage.input_tokens == 2000
        assert usage.cached_input_tokens == 1500
        assert usage.output_tokens == 100
        expected_cost = (500 * 2.0 + 1500 * 0.5 + 100 * 8.0) / 1_000_000.0
        assert usage.cost_usd == pytest.approx(expected_cost)

        assert len(recorded) == 1
        sent_msgs = recorded[0]["body"]["messages"]
        assert [m["role"] for m in sent_msgs] == ["system", "user", "user", "user"]
        assert sent_msgs[2]["content"] == "[STEER] focus on line 10"
        assert sum(1 for m in sent_msgs if "[STEER]" in m["content"]) == 1
        assert sent_msgs[-1]["content"] == "[BUDGET] 80% remaining"


async def test_anthropic_sse_streaming_cache_control_and_usage() -> None:
    async with _local_sse_server() as (base_url, recorded):
        cap = _cap("anthropic", "claude-sonnet-4", in_price=3.0, cached_price=0.3, out_price=15.0)
        backend = AnthropicBackend(base_url=f"{base_url}/anthropic", api_key="ant-key", capability=cap)
        assert isinstance(backend, ModelBackend)
        tools = [
            {"type": "function", "function": {"name": "file", "description": "Read", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "shell", "description": "Run", "parameters": {"type": "object"}}},
        ]
        msg, usage = await backend.complete(
            frozen_prefix=[{"role": "system", "content": "Frozen system prompt"}],
            timeline=[{"role": "user", "content": "list files"}, {"role": "steer", "content": "read-only only"}],
            ephemeral_tail=[{"role": "user", "content": "[REMINDER] stay concise"}],
            tools=tools,
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg == {
            "role": "assistant",
            "content": "Running tool",
            "tool_calls": [{"id": "toolu_1", "name": "shell", "arguments": '{"cmd": "ls"}'}],
        }
        assert usage.input_tokens == 500
        assert usage.cached_input_tokens == 1200
        assert usage.cache_write_tokens == 300
        assert usage.output_tokens == 80
        expected_cost = ((500 + 300) * 3.0 + 1200 * 0.3 + 80 * 15.0) / 1_000_000.0
        assert usage.cost_usd == pytest.approx(expected_cost)

        req_body = recorded[0]["body"]
        assert req_body["system"][-1]["cache_control"] == {"type": "ephemeral"}
        assert req_body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in req_body["tools"][0]
        assert req_body["messages"][1] == {"role": "user", "content": "[STEER] read-only only"}


async def test_truncated_sse_streams_raise_fail_closed() -> None:
    async with _local_sse_server() as (base_url, _):
        oai = OpenAICompatBackend(base_url=f"{base_url}/truncated", api_key="k", capability=_cap())
        with pytest.raises(StreamTruncatedError):
            await oai.complete(
                frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}],
                tools=[], purpose=LlmCallPurpose.MAIN_LOOP,
            )

        anth = AnthropicBackend(base_url=f"{base_url}/truncated", api_key="k", capability=_cap("anthropic", "claude"))
        with pytest.raises(StreamTruncatedError):
            await anth.complete(
                frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}],
                tools=[], purpose=LlmCallPurpose.MAIN_LOOP,
            )

    acc = SseAccumulator("anthropic")
    blk = {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "name": "sh"}}
    acc.feed_line(f"data: {json.dumps(blk)}")
    acc.feed_line('data: {"type":"message_stop"}')
    with pytest.raises(StreamTruncatedError):
        acc.finalize()


def test_repair_tool_args_three_tiers_and_pydantic_validation() -> None:
    assert repair_tool_args('{"path": "a.py", "limit": 5}') == {"path": "a.py", "limit": 5}

    fenced = '```json\n{"path": "a, }", "items": [1, 2,],}\n```'
    assert repair_tool_args(fenced) == {"path": "a, }", "items": [1, 2]}

    truncated = '{"path": "src/main.py", "tags": ["a", "b'
    assert repair_tool_args(truncated) == {"path": "src/main.py", "tags": ["a", "b"]}

    for bad in ("", "   ", "[1, 2]", "42", "null", "true", "not-json", '{"x": NaN}', '{"x": Infinity}'):
        with pytest.raises(ToolArgsRepairError):
            repair_tool_args(bad)
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args(None)  # type: ignore[arg-type]

    class ReadArgs(BaseModel):
        path: str
        limit: int = 10

    parsed = validate_tool_args('```json\n{"path": "README.md",}\n```', ReadArgs)
    assert parsed == ReadArgs(path="README.md", limit=10)
    with pytest.raises(ToolArgsRepairError):
        validate_tool_args('{"limit": "not-an-int"}', ReadArgs)


async def test_capability_router_failover_and_refuses_capability_drop() -> None:
    async with _local_sse_server() as (base_url, recorded):
        tools = [{"type": "function", "function": {"name": "file", "parameters": {"type": "object"}}}]
        primary = OpenAICompatBackend(base_url=f"{base_url}/fail503", api_key="k", capability=_cap("p1", "m1"))
        no_tools = OpenAICompatBackend(
            base_url=f"{base_url}/notools", api_key="k", capability=_cap("p2", "no-tools", supports_tools=False)
        )
        tiny_ctx = OpenAICompatBackend(
            base_url=f"{base_url}/notools", api_key="k", capability=_cap("p3", "tiny", max_ctx=5)
        )
        capable = OpenAICompatBackend(base_url=f"{base_url}/fallback", api_key="k", capability=_cap("p4", "ok"))

        router_fail = CapabilityRouter([primary, no_tools, tiny_ctx])
        assert isinstance(router_fail, ModelBackend)
        with pytest.raises(VerktError, match="supports_tools=False"):
            await router_fail.complete(
                frozen_prefix=[{"role": "system", "content": "sys"}],
                timeline=[{"role": "user", "content": "do work"}],
                tools=tools,
                purpose=LlmCallPurpose.MAIN_LOOP,
            )
        assert [r["path"] for r in recorded] == ["/fail503/chat/completions"]

        recorded.clear()
        router_ok = CapabilityRouter([primary, no_tools, tiny_ctx, capable])
        msg, usage = await router_ok.complete(
            frozen_prefix=[{"role": "system", "content": "sys"}],
            timeline=[{"role": "user", "content": "do work"}],
            tools=tools,
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        assert msg["content"] == "fallback ok"
        assert usage.input_tokens == 100
        assert [r["path"] for r in recorded] == ["/fail503/chat/completions", "/fallback/chat/completions"]


async def test_anthropic_ephemeral_system_note_and_malformed_tool_args() -> None:
    async with _local_sse_server() as (base_url, recorded):
        cap = _cap("anthropic", "claude-sonnet-4", in_price=3.0, cached_price=0.3, out_price=15.0)
        backend = AnthropicBackend(base_url=f"{base_url}/anthropic", api_key="ant-key", capability=cap)
        await backend.complete(
            frozen_prefix=[{"role": "system", "content": "Frozen system prompt"}],
            timeline=[
                {"role": "user", "content": "run tool"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [
                        {"id": "t_bad", "name": "shell", "arguments": '{"cmd": "unterminated'},
                        {"id": "t_list", "name": "file", "arguments": "[1, 2]"},
                        {"id": "t_ok", "name": "file", "arguments": '{"path": "a.py"}'},
                    ],
                },
                {"role": "tool", "tool_call_id": "t_bad", "content": "error"},
            ],
            ephemeral_tail=[
                {"role": "system", "content": "Budget warning: 10% left"},
                {"role": "system", "content": "[SYSTEM_NOTE] Already prefixed"},
            ],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        req_body = recorded[0]["body"]
        assert req_body["system"] == [
            {"type": "text", "text": "Frozen system prompt", "cache_control": {"type": "ephemeral"}}
        ]
        sent_msgs = req_body["messages"]
        assert all(m["role"] != "system" for m in sent_msgs)
        assert sent_msgs[-2] == {"role": "user", "content": "[SYSTEM_NOTE] Budget warning: 10% left"}
        assert sent_msgs[-1] == {"role": "user", "content": "[SYSTEM_NOTE] Already prefixed"}
        asst_blocks = sent_msgs[1]["content"]
        assert asst_blocks[1] == {
            "type": "tool_use",
            "id": "t_bad",
            "name": "shell",
            "input": {"_raw": '{"cmd": "unterminated'},
        }
        assert asst_blocks[2] == {"type": "tool_use", "id": "t_list", "name": "file", "input": {"_raw": "[1, 2]"}}
        assert asst_blocks[3] == {"type": "tool_use", "id": "t_ok", "name": "file", "input": {"path": "a.py"}}


async def test_openai_assistant_tool_calls_wire_format_and_omit_empty() -> None:
    async with _local_sse_server() as (base_url, recorded):
        backend = OpenAICompatBackend(base_url=f"{base_url}/openai", api_key="sk-test", capability=_cap())
        wire_tc = {"id": "call_2", "type": "function", "function": {"name": "shell", "arguments": '{"cmd": "ls"}'}}
        await backend.complete(
            frozen_prefix=[{"role": "system", "content": "Core"}],
            timeline=[
                {"role": "user", "content": "step 1"},
                {"role": "assistant", "content": "thinking", "tool_calls": []},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [{"id": "call_1", "name": "file", "arguments": '{"path": "a.py"}'}],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                {"role": "assistant", "content": "already wire", "tool_calls": [wire_tc]},
            ],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        sent_msgs = recorded[0]["body"]["messages"]
        assert "tool_calls" not in sent_msgs[2]
        assert sent_msgs[3]["tool_calls"] == [
            {"id": "call_1", "type": "function", "function": {"name": "file", "arguments": '{"path": "a.py"}'}}
        ]
        assert sent_msgs[5]["tool_calls"] == [wire_tc]


async def test_openai_wire_tools_wrapper_message_hygiene_and_dict_args() -> None:
    async with _local_sse_server() as (base_url, recorded):
        backend = OpenAICompatBackend(base_url=f"{base_url}/openai", api_key="sk-test", capability=_cap())
        flat_tools = core_tool_schemas()
        await backend.complete(
            frozen_prefix=[{"role": "system", "content": "Core", "offload_artifact_id": "art_sys"}],
            timeline=[
                {"role": "user", "content": "read file", "offload_artifact_id": "art_u1"},
                {
                    "role": "assistant",
                    "content": "",
                    "offload_artifact_id": "art_a1",
                    "tool_calls": [
                        {"id": "c1", "name": "file", "arguments": {"path": "a.py"}},
                        {"id": "c2", "type": "function", "function": {"name": "shell", "arguments": {"cmd": "ls"}}},
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "name": "file",
                    "content": "ok",
                    "offload_artifact_id": "art_t1",
                },
            ],
            tools=flat_tools,
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        body = recorded[0]["body"]
        assert len(body["tools"]) == len(flat_tools)
        for raw_t, wire_t in zip(flat_tools, body["tools"], strict=True):
            assert wire_t["type"] == "function"
            assert wire_t["function"]["name"] == raw_t["name"]
            assert wire_t["function"]["description"] == raw_t["description"]
            assert wire_t["function"]["parameters"] == raw_t["parameters"]
        sent_msgs = body["messages"]
        assert all("offload_artifact_id" not in m for m in sent_msgs)
        assert sent_msgs[2]["tool_calls"] == [
            {"id": "c1", "type": "function", "function": {"name": "file", "arguments": '{"path":"a.py"}'}},
            {"id": "c2", "type": "function", "function": {"name": "shell", "arguments": '{"cmd":"ls"}'}},
        ]
        assert sent_msgs[3] == {"role": "tool", "content": "ok", "tool_call_id": "c1", "name": "file"}


async def test_anthropic_merges_adjacent_tool_results_and_preserves_ephemeral_tail() -> None:
    async with _local_sse_server() as (base_url, recorded):
        cap = _cap("anthropic", "claude-sonnet-4")
        backend = AnthropicBackend(base_url=f"{base_url}/anthropic", api_key="ant-key", capability=cap)
        await backend.complete(
            frozen_prefix=[{"role": "system", "content": "Sys"}],
            timeline=[
                {"role": "user", "content": "run two"},
                {
                    "role": "assistant",
                    "content": "calling both",
                    "tool_calls": [
                        {"id": "t1", "name": "file", "arguments": '{"path": "a.py"}'},
                        {"id": "t2", "type": "function", "function": {"name": "shell", "arguments": '{"cmd": "pwd"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "t1", "content": "file ok"},
                {"role": "tool", "tool_call_id": "t2", "content": "shell ok"},
            ],
            ephemeral_tail=[{"role": "system", "content": "Budget 50%"}],
            purpose=LlmCallPurpose.MAIN_LOOP,
        )
        sent_msgs = recorded[0]["body"]["messages"]
        assert len(sent_msgs) == 4
        assert sent_msgs[1]["content"] == [
            {"type": "text", "text": "calling both"},
            {"type": "tool_use", "id": "t1", "name": "file", "input": {"path": "a.py"}},
            {"type": "tool_use", "id": "t2", "name": "shell", "input": {"cmd": "pwd"}},
        ]
        assert sent_msgs[2] == {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "file ok"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "shell ok"},
            ],
        }
        assert sent_msgs[3] == {"role": "user", "content": "[SYSTEM_NOTE] Budget 50%"}


async def test_capability_router_failover_telemetry_and_concurrency() -> None:
    async with _local_sse_server() as (base_url, _):
        primary = OpenAICompatBackend(base_url=f"{base_url}/fail503", api_key="k", capability=_cap("p1", "m1"))
        secondary = OpenAICompatBackend(base_url=f"{base_url}/fallback", api_key="k", capability=_cap("p2", "m2"))
        router = CapabilityRouter([primary, secondary])
        assert router.capabilities().provider_id == "p1"
        await router.complete(frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}])
        assert (router.capabilities().provider_id, router.capabilities().model_id) == ("p2", "m2")

        no_tools = OpenAICompatBackend(
            base_url=f"{base_url}/notools", api_key="k", capability=_cap("pa", "ma", supports_tools=False)
        )
        with_tools = OpenAICompatBackend(base_url=f"{base_url}/openai", api_key="k", capability=_cap("pb", "mb"))
        conc_router = CapabilityRouter([no_tools, with_tools])
        tools = [{"type": "function", "function": {"name": "file", "parameters": {"type": "object"}}}]

        async def run_task(use_tools: bool) -> tuple[str, str]:
            await conc_router.complete(
                frozen_prefix=[], timeline=[{"role": "user", "content": "hi"}], tools=tools if use_tools else ()
            )
            await asyncio.sleep(0)
            cap = conc_router.capabilities()
            return cap.provider_id, cap.model_id

        res_a, res_b = await asyncio.gather(run_task(False), run_task(True))
        assert res_a == ("pa", "ma")
        assert res_b == ("pb", "mb")


def test_sse_zero_arg_tool_call_normalizes_to_empty_json_object() -> None:
    acc = SseAccumulator("openai")
    tc0 = {"index": 0, "id": "c0", "function": {"name": "ping", "arguments": ""}}
    tc1 = {"index": 1, "id": "c1", "function": {"name": "pong", "arguments": "   "}}
    frame = {"choices": [{"delta": {"tool_calls": [tc0, tc1]}, "finish_reason": "tool_calls"}]}
    acc.feed_line(f"data: {json.dumps(frame)}")
    acc.feed_line("data: [DONE]")
    msg, _ = acc.finalize()
    assert msg["tool_calls"] == [
        {"id": "c0", "name": "ping", "arguments": "{}"},
        {"id": "c1", "name": "pong", "arguments": "{}"},
    ]

    a_acc = SseAccumulator("anthropic")
    blk = {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t0", "name": "ping"}}
    a_acc.feed_line(f"data: {json.dumps(blk)}")
    a_acc.feed_line('data: {"type":"content_block_stop","index":0}')
    a_acc.feed_line('data: {"type":"message_stop"}')
    a_msg, _ = a_acc.finalize()
    assert a_msg["tool_calls"] == [{"id": "t0", "name": "ping", "arguments": "{}"}]


def test_repair_tool_args_tier3_allow_empty_adversarial_and_perf() -> None:
    assert repair_tool_args('{"content": "ok", "tool_calls": []}}') == {"content": "ok", "tool_calls": []}
    assert repair_tool_args('Sure, here you go:\n{"path": "a.py"}\nHope that helps!') == {"path": "a.py"}
    prose_fenced = 'Here is the call:\n```json\n{"path": "a.py", "items": [1, 2,],}\n```\nDone!'
    assert repair_tool_args(prose_fenced) == {"path": "a.py", "items": [1, 2]}

    assert repair_tool_args("", allow_empty=True) == {}
    assert repair_tool_args("   ", allow_empty=True) == {}
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args("")

    with pytest.raises(ToolArgsRepairError):
        repair_tool_args('{"a": {"b": 1}, "a": 2}')
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args('Here: {"a": {"b": 1}, "a": 2}')
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args('{"a": 1} {"b": 2}')
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args('[{"a": 1}]')
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args('["x", {"a": 1}]')
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args('```json\n[{"a": 1}]\n```')

    t0 = time.perf_counter()
    with pytest.raises(ToolArgsRepairError):
        repair_tool_args("{" * 50_000)
    assert (time.perf_counter() - t0) < 0.1

"""Unit tests for plugins/verkt_plugins/tg_format.py and tg_live_ui.py."""

from __future__ import annotations

import asyncio
import json
import time
from html.parser import HTMLParser
from typing import Any

import httpx
import pytest

from verkt_plugins.tg_format import (
    chunk_telegram_html,
    render_telegram_html,
    send_telegram_document,
    send_telegram_photo,
    should_send_as_document,
)
from verkt_plugins.tg_live_ui import (
    LiveProgressReporter,
    build_approval_keyboard,
    build_cancel_keyboard,
    make_callback_data,
    parse_callback_data,
)


class _TagBalanceChecker(HTMLParser):
    """Strict HTML tag nesting validator using stdlib html.parser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self.errors: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.stack.append(tag.lower())

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if not self.stack or self.stack[-1] != t:
            self.errors.append(f"Mismatched closing tag </{t}> for stack {self.stack!r}")
            return
        self.stack.pop()

    def assert_balanced(self, chunk: str) -> None:
        self.feed(chunk)
        self.close()
        assert not self.errors, f"HTML errors in chunk {chunk!r}: {self.errors}"
        assert not self.stack, f"Unclosed tags in chunk {chunk!r}: {self.stack}"


def _assert_valid_chunks(chunks: list[str], max_chars: int) -> None:
    assert chunks, "Expected at least one chunk"
    for idx, chunk in enumerate(chunks):
        assert len(chunk) <= max_chars, f"Chunk {idx} exceeded {max_chars}: len={len(chunk)}"
        checker = _TagBalanceChecker()
        checker.assert_balanced(chunk)


# ---------------------------------------------------------------------------
# tg_format: render_telegram_html
# ---------------------------------------------------------------------------


def test_render_telegram_html_xss_and_url_blocking() -> None:
    raw = (
        '<script>alert("xss")</script> & <img src=x onerror=alert(1)>\n'
        "[bad-js](javascript:alert(1)) "
        "[bad-data](data:text/html,<script>1</script>) "
        "[bad-file](file:///etc/passwd) "
        "[good](https://example.com/a?x=1&y=2)"
    )
    rendered = render_telegram_html(raw)
    assert "<script>" not in rendered
    assert "<img " not in rendered
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in rendered
    assert 'href="javascript:' not in rendered
    assert 'href="data:' not in rendered
    assert 'href="file:' not in rendered
    assert '<a href="https://example.com/a?x=1&amp;y=2">good</a>' in rendered


def test_render_telegram_html_markdown_constructs() -> None:
    md = (
        "Hello **bold <tag>** and *italic & more* and `inline <code/>`.\n"
        "```python\n"
        "def f(x):\n"
        "    return x < 1 and '**not_bold**'\n"
        "```\n"
        "After [docs](http://example.org/docs)."
    )
    rendered = render_telegram_html(md)
    assert "<b>bold &lt;tag&gt;</b>" in rendered
    assert "<i>italic &amp; more</i>" in rendered
    assert "<code>inline &lt;code/&gt;</code>" in rendered
    assert "<pre><code>def f(x):\n    return x &lt; 1 and &#x27;**not_bold**&#x27;</code></pre>" in rendered
    assert '<a href="http://example.org/docs">docs</a>' in rendered
    checker = _TagBalanceChecker()
    checker.assert_balanced(rendered)


def test_render_telegram_html_redos_resistance_and_fail_closed() -> None:
    with pytest.raises(TypeError):
        render_telegram_html(None)  # type: ignore[arg-type]

    garbage = ("[" * 25000) + ("*" * 25000)
    t0 = time.monotonic()
    out = render_telegram_html(garbage)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert len(out) == len(garbage)
    assert elapsed_ms < 250.0


def test_render_telegram_html_unclosed_fences_linear_time() -> None:
    payload = "```a\n" * 4000
    t0 = time.monotonic()
    out = render_telegram_html(payload)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert out == payload
    assert elapsed_ms < 100.0


# ---------------------------------------------------------------------------
# tg_format: chunk_telegram_html & should_send_as_document
# ---------------------------------------------------------------------------


def test_chunk_telegram_html_multi_paragraph_and_nested_tags() -> None:
    paragraphs = [
        f"<b>Section {i}</b>: "
        f'See <a href="https://example.com/{i}">link &amp; ref</a> with '
        f"<i>detailed notes for paragraph {i} containing enough words to wrap</i>."
        for i in range(1, 10)
    ]
    html_text = "\n\n".join(paragraphs)
    chunks = chunk_telegram_html(html_text, max_chars=180)
    assert len(chunks) >= 4
    _assert_valid_chunks(chunks, 180)
    joined = "".join(chunks)
    for i in range(1, 10):
        assert f"Section {i}" in joined


def test_chunk_telegram_html_huge_unbroken_code_block_small_limit() -> None:
    unbroken = "A" * 520 + "&amp;" + "B" * 410
    html_text = f"<pre><code>{unbroken}</code></pre>"
    chunks = chunk_telegram_html(html_text, max_chars=180)
    assert len(chunks) >= 6
    _assert_valid_chunks(chunks, 180)
    for chunk in chunks:
        assert chunk.startswith("<pre><code>")
        assert chunk.endswith("</code></pre>")
    reconstructed = "".join(c.removeprefix("<pre><code>").removesuffix("</code></pre>") for c in chunks)
    assert reconstructed == unbroken


def test_chunk_telegram_html_fail_closed_and_document_threshold() -> None:
    assert chunk_telegram_html("") == []
    with pytest.raises(ValueError):
        chunk_telegram_html("hi", max_chars=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        chunk_telegram_html("hi", max_chars=10)
    with pytest.raises(TypeError):
        chunk_telegram_html(123)  # type: ignore[arg-type]

    assert should_send_as_document("a" * 6000) is False
    assert should_send_as_document("a" * 6001) is True
    assert should_send_as_document("hello", threshold_chars=3) is True
    with pytest.raises(ValueError):
        should_send_as_document("hi", threshold_chars=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# tg_format: send_telegram_document & send_telegram_photo
# ---------------------------------------------------------------------------


async def test_send_telegram_document_and_photo_multipart() -> None:
    captured: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), request.headers.get("content-type", ""), request.content))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 77}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        long_caption = "C" * 1500
        doc_res = await send_telegram_document(
            client,
            "https://api.telegram.org/botTEST",
            12345,
            "../../etc/\x00passwd\n.diff",
            b"diff --git a/x b/x\n",
            thread_id=42,
            caption=long_caption,
            timeout_sec=10.0,
        )
        assert doc_res["ok"] is True

        photo_res = await send_telegram_photo(
            client,
            "https://api.telegram.org/botTEST/",
            12345,
            "///\x00\x07",
            b"\x89PNG\r\n\x1a\nfake",
            caption="preview",
        )
        assert photo_res["ok"] is True

    assert len(captured) == 2
    doc_url, doc_ct, doc_body = captured[0]
    assert doc_url == "https://api.telegram.org/botTEST/sendDocument"
    assert "multipart/form-data" in doc_ct
    assert b'name="chat_id"\r\n\r\n12345' in doc_body
    assert b'name="message_thread_id"\r\n\r\n42' in doc_body
    assert b'filename="passwd.diff"' in doc_body
    assert b".." not in doc_body
    assert b"\x00" not in doc_body
    # Caption capped strictly at 1024 chars
    assert ("C" * 1024).encode("ascii") in doc_body
    assert ("C" * 1025).encode("ascii") not in doc_body

    photo_url, photo_ct, photo_body = captured[1]
    assert photo_url == "https://api.telegram.org/botTEST/sendPhoto"
    assert "multipart/form-data" in photo_ct
    assert b'name="photo"; filename="image.png"' in photo_body
    assert b"image/png" in photo_body
    assert b"message_thread_id" not in photo_body


async def test_send_multipart_fail_closed_validation() -> None:
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json={"ok": True}))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(TypeError):
            await send_telegram_document(client, "https://api.test/botX", True, "a.txt", b"x")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            await send_telegram_document(client, "https://api.test/botX", 1, "a.txt", b"")
        with pytest.raises(ValueError):
            await send_telegram_photo(client, "https://api.test/botX", 1, "a.png", b"x", timeout_sec=float("nan"))


# ---------------------------------------------------------------------------
# tg_live_ui: callback wire protocol & keyboards
# ---------------------------------------------------------------------------


def test_callback_protocol_valid_and_adversarial() -> None:
    tok = "a1b2c3d4e5f6"
    for act in ("a", "d", "c"):
        encoded = make_callback_data(act, tok)
        assert encoded == f"v1:{act}:{tok}"
        assert len(encoded.encode("ascii")) <= 64
        assert parse_callback_data(encoded) == (act, tok)

    # Approval and cancel keyboards
    appr_kb = build_approval_keyboard(tok)
    buttons = appr_kb["inline_keyboard"][0]
    assert [b["text"] for b in buttons] == ["Approve", "Deny"]
    assert parse_callback_data(buttons[0]["callback_data"]) == ("a", tok)
    assert parse_callback_data(buttons[1]["callback_data"]) == ("d", tok)

    cancel_kb = build_cancel_keyboard(tok)
    cbtn = cancel_kb["inline_keyboard"][0][0]
    assert cbtn["text"] == "Cancel"
    assert parse_callback_data(cbtn["callback_data"]) == ("c", tok)

    # Invalid / oversized / injection inputs fail closed
    bad_payloads: list[Any] = [
        "",
        "v2:a:12345678",
        "v1:x:12345678",
        "v1:a:short7",
        "v1:a:" + "a" * 33,
        "v1:a:" + "a" * 70,
        "v1:a:12345678:extra",
        "v1:a:12345678\n",
        "v1:a:1234_678",
        "v1:a:12345678\x00",
        "v1:a:тест1234",
        None,
    ]
    for bad in bad_payloads:
        assert parse_callback_data(bad) is None

    with pytest.raises(ValueError):
        make_callback_data("a", "short")
    with pytest.raises(ValueError):
        make_callback_data("z", tok)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# tg_live_ui: LiveProgressReporter
# ---------------------------------------------------------------------------


async def test_live_progress_reporter_throttling_and_finish_clears_keyboard() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    now = 100.0

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        payload = json.loads(request.content.decode("utf-8"))
        calls.append((method, payload))
        if method == "sendMessage":
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 501}})
        return httpx.Response(200, json={"ok": True, "result": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        reporter = LiveProgressReporter(
            client,
            "https://api.telegram.org/botTEST",
            chat_id=999,
            thread_id=7,
            cancel_token="deadbeef1234",
            min_interval_sec=1.5,
            clock=lambda: now,
        )
        mid = await reporter.start()
        assert mid == 501
        assert calls[0][0] == "sendMessage"
        assert calls[0][1]["message_thread_id"] == 7
        assert calls[0][1]["reply_markup"]["inline_keyboard"][0][0]["callback_data"] == "v1:c:deadbeef1234"

        # Rapid deltas within 1.5s coalesce (no edit sent)
        now = 100.3
        assert await reporter.update(step=1, tool_name="bash", tool_count=1, delta="chunk1 ") is False
        now = 100.9
        assert await reporter.update(delta="chunk2 ") is False
        now = 101.4
        assert await reporter.update(delta="chunk3") is False
        assert len(calls) == 1

        # After interval elapses, 1 coalesced edit includes all accumulated deltas
        now = 101.6
        assert await reporter.update(delta="!") is True
        assert len(calls) == 2
        assert calls[1][0] == "editMessageText"
        assert calls[1][1]["message_id"] == 501
        assert "chunk1 chunk2 chunk3!" in calls[1][1]["text"]
        assert "<code>bash</code>" in calls[1][1]["text"]

        # Finish clears inline keyboard
        now = 102.0
        assert await reporter.finish("<b>Done!</b>") is True
        assert calls[2][0] == "editMessageText"
        assert calls[2][1]["text"] == "<b>Done!</b>"
        assert calls[2][1]["reply_markup"] == {"inline_keyboard": []}


async def test_live_progress_reporter_429_not_modified_and_deleted_fallback() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    now = 50.0
    edit_responses = [
        httpx.Response(429, json={"ok": False, "error_code": 429, "parameters": {"retry_after": 4}}),
        httpx.Response(
            400, json={"ok": False, "error_code": 400, "description": "Bad Request: message is not modified"},
        ),
        httpx.Response(
            400, json={"ok": False, "error_code": 400, "description": "Bad Request: message to edit not found"},
        ),
    ]
    next_msg_id = 100

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal next_msg_id
        method = request.url.path.rsplit("/", 1)[-1]
        payload = json.loads(request.content.decode("utf-8"))
        calls.append((method, payload))
        if method == "sendMessage":
            next_msg_id += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": next_msg_id}})
        if method == "editMessageText":
            return edit_responses.pop(0)
        return httpx.Response(200, json={"ok": True, "result": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        reporter = LiveProgressReporter(
            client,
            "https://api.telegram.org/botTEST",
            chat_id=123,
            min_interval_sec=1.0,
            clock=lambda: now,
        )
        assert await reporter.start() == 101

        # 1) HTTP 429 triggers backoff for 4s
        now = 52.0
        assert await reporter.update(step=1, delta="first") is False
        assert reporter.backoff_until == pytest.approx(56.0)

        # Suppressed during backoff window
        now = 55.5
        assert await reporter.update(delta=" suppressed") is False
        assert len(calls) == 2  # sendMessage + 1 failed edit

        # 2) After backoff, "message is not modified" is ignored cleanly
        now = 56.5
        assert await reporter.update(delta=" second") is False
        assert len(calls) == 3

        # 3) Deleted message falls back to sendMessage with new message_id
        now = 58.0
        assert await reporter.update(step=2, delta=" third") is True
        assert reporter.message_id == 102
        assert calls[-2][0] == "editMessageText"
        assert calls[-1][0] == "sendMessage"

        # 4) finish(None) clears keyboard cleanly
        now = 59.0
        assert await reporter.finish() is True
        assert calls[-1][0] == "editMessageReplyMarkup"
        assert calls[-1][1]["reply_markup"] == {"inline_keyboard": []}


async def test_live_progress_reporter_propagates_cancelled_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise asyncio.CancelledError

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        reporter = LiveProgressReporter(client, "https://api.telegram.org/botTEST", chat_id=1)
        with pytest.raises(asyncio.CancelledError):
            await reporter.start()

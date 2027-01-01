"""Safe Markdown-to-Telegram HTML formatter, balanced HTML chunker, and multipart media senders."""

from __future__ import annotations

import html
import math
import re
from typing import Any, cast
from urllib.parse import urlsplit

import httpx

DEFAULT_MAX_HTML_CHARS = 4096
DEFAULT_DOC_THRESHOLD_CHARS = 6000
MAX_CAPTION_CHARS = 1024
_MIN_CHUNK_CHARS = 32
_MAX_FILENAME_LEN = 128

_TRACKED_TAGS = frozenset({"b", "i", "code", "pre", "a", "u", "s", "blockquote"})
_FENCE_OPEN_RE = re.compile(r"\A```[A-Za-z0-9_+-]{0,32}[ \t]*\r?\n?\Z")
_FENCE_CLOSE_RE = re.compile(r"\A```[ \t]*\r?\n?\Z")

# Single-pass, non-backtracking inline tokenizer (bounded classes, no nested quantifiers).
_INLINE_RE = re.compile(
    r"`([^`\n]{1,4096})`"
    r"|\[([^\[\]\n]{1,512})\]\(([^()\s]{1,2048})\)"
    r"|\*\*([^*\n]{1,4096})\*\*"
    r"|(?<!\*)\*([^*\n]{1,4096})\*(?!\*)"
)

# Atomic HTML token scanner for balanced chunking (tags, entities, or plain text).
_HTML_TOKEN_RE = re.compile(
    r"</([A-Za-z][A-Za-z0-9]{0,31})\s*>"
    r"|<([A-Za-z][A-Za-z0-9]{0,31})(?:\s[^<>]{0,1024})?>"
    r"|&(?:#[0-9]{1,7}|#x[0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});"
)

_IMAGE_MIME_BY_EXT: dict[str, str] = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif",
}


def _is_safe_http_url(raw_url: str) -> bool:
    if not raw_url or any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in raw_url):
        return False
    parsed = urlsplit(raw_url)
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def _render_inline(segment: str) -> str:
    out: list[str] = []
    pos = 0
    for match in _INLINE_RE.finditer(segment):
        start, end = match.span()
        if start > pos:
            out.append(html.escape(segment[pos:start], quote=True))
        code_inner, link_label, link_url, bold_inner, italic_inner = match.groups()
        if code_inner is not None:
            out.append(f"<code>{html.escape(code_inner, quote=True)}</code>")
        elif link_label is not None and link_url is not None:
            if _is_safe_http_url(link_url):
                safe_url = html.escape(link_url, quote=True)
                safe_label = html.escape(link_label, quote=True)
                out.append(f'<a href="{safe_url}">{safe_label}</a>')
            else:
                out.append(html.escape(match.group(0), quote=True))
        elif bold_inner is not None:
            if bold_inner.strip():
                out.append(f"<b>{html.escape(bold_inner, quote=True)}</b>")
            else:
                out.append(html.escape(match.group(0), quote=True))
        elif italic_inner is not None:
            if italic_inner.strip() and not italic_inner[0].isspace() and not italic_inner[-1].isspace():
                out.append(f"<i>{html.escape(italic_inner, quote=True)}</i>")
            else:
                out.append(html.escape(match.group(0), quote=True))
        pos = end
    if pos < len(segment):
        out.append(html.escape(segment[pos:], quote=True))
    return "".join(out)


def render_telegram_html(text: str) -> str:
    """Render a safe Markdown subset to Telegram HTML, escaping all untrusted text."""
    if not isinstance(cast(object, text), str):
        raise TypeError("text must be a str")
    if not text:
        return ""

    lines = text.splitlines(keepends=True)
    out: list[str] = []
    plain_buf: list[str] = []
    idx = 0
    total = len(lines)

    while idx < total:
        if _FENCE_OPEN_RE.match(lines[idx]):
            close_idx = -1
            for j in range(idx + 1, total):
                if _FENCE_CLOSE_RE.match(lines[j]):
                    close_idx = j
                    break
            if close_idx != -1:
                if plain_buf:
                    out.append(_render_inline("".join(plain_buf)))
                    plain_buf.clear()
                code_body = "".join(lines[idx + 1 : close_idx])
                if code_body.endswith("\r\n"):
                    code_body = code_body[:-2]
                elif code_body.endswith("\n"):
                    code_body = code_body[:-1]
                trailing_nl = "\n" if lines[close_idx].endswith("\n") else ""
                out.append(f"<pre><code>{html.escape(code_body, quote=True)}</code></pre>{trailing_nl}")
                idx = close_idx + 1
                continue
            plain_buf.extend(lines[idx:])
            break
        plain_buf.append(lines[idx])
        idx += 1

    if plain_buf:
        out.append(_render_inline("".join(plain_buf)))
    return "".join(out)


def _close_suffix(stack: list[tuple[str, str]]) -> str:
    return "".join(f"</{name}>" for name, _ in reversed(stack))


def _reopen_prefix(stack: list[tuple[str, str]]) -> str:
    return "".join(raw for _, raw in stack)


def _pop_tracked_tag(stack: list[tuple[str, str]], tag_name: str) -> None:
    for i in range(len(stack) - 1, -1, -1):
        if stack[i][0] == tag_name:
            del stack[i]
            return


def _pick_text_split(text: str, avail: int) -> int:
    if len(text) <= avail:
        return len(text)
    window = text[:avail]
    para = window.rfind("\n\n")
    if para > 0:
        return para + 2
    nl = window.rfind("\n")
    if nl > 0:
        return nl + 1
    sp = window.rfind(" ")
    if sp > 0:
        return sp + 1
    return avail


def _tokenize_html(html_text: str) -> list[tuple[str, str, str]]:
    """Return list of (kind, tag_name, raw_text) where kind is 'open' | 'close' | 'atom' | 'text'."""
    tokens: list[tuple[str, str, str]] = []
    pos = 0
    for match in _HTML_TOKEN_RE.finditer(html_text):
        start, end = match.span()
        if start > pos:
            tokens.append(("text", "", html_text[pos:start]))
        raw = match.group(0)
        close_name, open_name = match.group(1), match.group(2)
        if close_name is not None:
            tokens.append(("close", close_name.lower(), raw))
        elif open_name is not None:
            tokens.append(("open", open_name.lower(), raw))
        else:
            tokens.append(("atom", "", raw))
        pos = end
    if pos < len(html_text):
        tokens.append(("text", "", html_text[pos:]))
    return tokens


def chunk_telegram_html(html_text: str, max_chars: int = DEFAULT_MAX_HTML_CHARS) -> list[str]:
    """Split Telegram HTML into balanced chunks, each strictly <= max_chars."""
    if not isinstance(cast(object, html_text), str):
        raise TypeError("html_text must be a str")
    if type(max_chars) is not int or max_chars < _MIN_CHUNK_CHARS:
        raise ValueError(f"max_chars must be an int >= {_MIN_CHUNK_CHARS}")
    if not html_text:
        return []

    tokens = _tokenize_html(html_text)
    chunks: list[str] = []
    stack: list[tuple[str, str]] = []
    buf: list[str] = []
    cur_len = 0
    has_payload = False

    def _flush() -> None:
        nonlocal buf, cur_len, has_payload
        if not has_payload:
            return
        chunks.append("".join(buf) + _close_suffix(stack))
        prefix = _reopen_prefix(stack)
        buf = [prefix] if prefix else []
        cur_len = len(prefix)
        has_payload = False

    for kind, tag_name, raw in tokens:
        if kind == "open":
            extra_close = len(f"</{tag_name}>") if tag_name in _TRACKED_TAGS else 0
            needed = len(raw) + len(_close_suffix(stack)) + extra_close
            if cur_len + needed > max_chars and has_payload:
                _flush()
            if cur_len + needed > max_chars:
                raise ValueError("HTML nesting overhead exceeds max_chars")
            buf.append(raw)
            cur_len += len(raw)
            if tag_name in _TRACKED_TAGS:
                stack.append((tag_name, raw))
        elif kind == "close":
            if tag_name in _TRACKED_TAGS:
                _pop_tracked_tag(stack, tag_name)
            if cur_len + len(raw) + len(_close_suffix(stack)) > max_chars and has_payload:
                _flush()
            buf.append(raw)
            cur_len += len(raw)
        elif kind == "atom":
            if cur_len + len(raw) + len(_close_suffix(stack)) > max_chars and has_payload:
                _flush()
            if cur_len + len(raw) + len(_close_suffix(stack)) > max_chars:
                raise ValueError("Atomic HTML entity exceeds max_chars")
            buf.append(raw)
            cur_len += len(raw)
            has_payload = True
        else:
            rem = raw
            while rem:
                avail = max_chars - cur_len - len(_close_suffix(stack))
                if avail <= 0:
                    if not has_payload:
                        raise ValueError("HTML nesting overhead leaves no room for text")
                    _flush()
                    avail = max_chars - cur_len - len(_close_suffix(stack))
                    if avail <= 0:
                        raise ValueError("HTML nesting overhead leaves no room for text")
                if len(rem) <= avail:
                    buf.append(rem)
                    cur_len += len(rem)
                    has_payload = True
                    break
                cut = _pick_text_split(rem, avail)
                if cut == avail and has_payload:
                    # If the next word fits cleanly on a fresh chunk, flush before splitting it.
                    first_sep = next((i for i, ch in enumerate(rem) if ch in (" ", "\n")), len(rem))
                    fresh_avail = max_chars - len(_reopen_prefix(stack)) - len(_close_suffix(stack))
                    if 0 < first_sep <= fresh_avail:
                        _flush()
                        continue
                part = rem[:cut]
                buf.append(part)
                cur_len += len(part)
                has_payload = True
                rem = rem[cut:]
                if rem:
                    _flush()

    if has_payload or (not chunks and buf):
        chunks.append("".join(buf) + _close_suffix(stack))
    return chunks


def should_send_as_document(text: str, *, threshold_chars: int = DEFAULT_DOC_THRESHOLD_CHARS) -> bool:
    """Return True when text length exceeds threshold_chars and should be sent as a file."""
    if not isinstance(cast(object, text), str):
        raise TypeError("text must be a str")
    if type(threshold_chars) is not int or threshold_chars < 1:
        raise ValueError("threshold_chars must be a positive int")
    return len(text) > threshold_chars


def _sanitize_filename(filename: str, fallback: str) -> str:
    if not isinstance(cast(object, filename), str):
        return fallback
    cleaned = "".join(ch for ch in filename if ord(ch) >= 32 and ord(ch) != 127)
    parts = [seg for seg in re.split(r"[/\\]+", cleaned) if seg]
    base = parts[-1] if parts else ""
    base = base.strip().lstrip(".")
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not base or base in (".", ".."):
        return fallback
    if len(base) > _MAX_FILENAME_LEN:
        dot = base.rfind(".")
        if 0 < dot < len(base) - 1 and (len(base) - dot) <= 16:
            ext = base[dot:]
            base = base[: _MAX_FILENAME_LEN - len(ext)] + ext
        else:
            base = base[:_MAX_FILENAME_LEN]
    return base


def _guess_image_mime(filename: str) -> str:
    dot = filename.rfind(".")
    if dot != -1:
        return _IMAGE_MIME_BY_EXT.get(filename[dot:].lower(), "image/png")
    return "image/png"


def _validate_send_args(
    api_base: str, chat_id: int, content: bytes, thread_id: int, caption: str, timeout_sec: float,
) -> tuple[str, str]:
    if not isinstance(cast(object, api_base), str) or not api_base.strip():
        raise ValueError("api_base must be a non-empty str")
    if type(chat_id) is not int:
        raise TypeError("chat_id must be an int")
    if type(thread_id) is not int or thread_id < 0:
        raise ValueError("thread_id must be a non-negative int")
    if not isinstance(cast(object, content), (bytes, bytearray)) or len(content) == 0:
        raise ValueError("content must be non-empty bytes")
    if isinstance(timeout_sec, bool) or not isinstance(cast(object, timeout_sec), (int, float)):
        raise TypeError("timeout_sec must be a positive finite number")
    if not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("timeout_sec must be a positive finite number")
    if not isinstance(cast(object, caption), str):
        raise TypeError("caption must be a str")
    return api_base.rstrip("/"), caption[:MAX_CAPTION_CHARS]


async def _send_multipart(
    client: httpx.AsyncClient, api_base: str, method: str, field_name: str,
    chat_id: int, filename: str, fallback_name: str, content: bytes, mime_type: str,
    *, thread_id: int, caption: str, timeout_sec: float,
) -> dict[str, Any]:
    base_url, safe_caption = _validate_send_args(api_base, chat_id, content, thread_id, caption, timeout_sec)
    safe_name = _sanitize_filename(filename, fallback_name)
    data: dict[str, str] = {"chat_id": str(chat_id)}
    if thread_id > 0:
        data["message_thread_id"] = str(thread_id)
    if safe_caption:
        data["caption"] = safe_caption
    files = {field_name: (safe_name, bytes(content), mime_type)}
    resp = await client.post(f"{base_url}/{method}", data=data, files=files, timeout=float(timeout_sec))
    resp.raise_for_status()
    raw_body: object = resp.json()
    if not isinstance(raw_body, dict):
        raise RuntimeError(f"Telegram API {method} returned non-object JSON")
    body = cast(dict[str, Any], raw_body)
    if body.get("ok") is not True:
        desc = str(body.get("description", "unknown error"))
        raise RuntimeError(f"Telegram API {method} rejected: {desc}")
    return body


async def send_telegram_document(
    client: httpx.AsyncClient, api_base: str, chat_id: int, filename: str, content: bytes,
    *, thread_id: int = 0, caption: str = "", timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Send a binary/text file via Telegram sendDocument multipart/form-data."""
    return await _send_multipart(
        client, api_base, "sendDocument", "document", chat_id, filename, "artifact.txt",
        content, "application/octet-stream", thread_id=thread_id, caption=caption, timeout_sec=timeout_sec,
    )


async def send_telegram_photo(
    client: httpx.AsyncClient, api_base: str, chat_id: int, filename: str, content: bytes,
    *, thread_id: int = 0, caption: str = "", timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Send an image via Telegram sendPhoto multipart/form-data."""
    safe_name = _sanitize_filename(filename, "image.png")
    return await _send_multipart(
        client, api_base, "sendPhoto", "photo", chat_id, safe_name, "image.png",
        content, _guess_image_mime(safe_name), thread_id=thread_id, caption=caption, timeout_sec=timeout_sec,
    )

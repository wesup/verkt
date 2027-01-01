"""Telegram inline-keyboard callback protocol and throttled live progress reporter."""

from __future__ import annotations

import asyncio
import html
import math
import re
import time
from collections.abc import Callable
from typing import Any, Literal, cast

import httpx

CallbackAction = Literal["a", "d", "c"]

_PROTOCOL_VERSION = "v1"
_MAX_CALLBACK_BYTES = 64
_VALID_ACTIONS = frozenset({"a", "d", "c"})
_TOKEN_RE = re.compile(r"\A[A-Za-z0-9]{8,32}\Z")

_DEFAULT_RETRY_AFTER_SEC = 5.0
_MAX_RETRY_AFTER_SEC = 300.0
_DELETED_MSG_MARKERS = (
    "message to edit not found",
    "message can't be edited",
    "message_id_invalid",
)


def make_callback_data(action: CallbackAction, token: str) -> str:
    """Build a strict <=64-byte ASCII callback_data payload: 'v1:<action>:<token>'."""
    if not isinstance(cast(object, action), str) or action not in _VALID_ACTIONS:
        raise ValueError(f"Unsupported callback action: {action!r}")
    if not isinstance(cast(object, token), str) or _TOKEN_RE.match(token) is None:
        raise ValueError("Callback token must be 8..32 ASCII alphanumeric characters")
    payload = f"{_PROTOCOL_VERSION}:{action}:{token}"
    if len(payload.encode("ascii")) > _MAX_CALLBACK_BYTES:
        raise ValueError("Callback payload exceeds 64 ASCII bytes")
    return payload


def parse_callback_data(data: str) -> tuple[CallbackAction, str] | None:
    """Strictly parse 'v1:<a|d|c>:<token>' callback_data; returns None on any invalid input."""
    if not isinstance(cast(object, data), str) or not data:
        return None
    if not data.isascii() or len(data) > _MAX_CALLBACK_BYTES:
        return None
    parts = data.split(":")
    if len(parts) != 3:
        return None
    version, action, token = parts
    if version != _PROTOCOL_VERSION or action not in _VALID_ACTIONS:
        return None
    if _TOKEN_RE.match(token) is None:
        return None
    return (cast(CallbackAction, action), token)


def build_approval_keyboard(req_id: str) -> dict[str, Any]:
    """Return a Telegram InlineKeyboardMarkup with Approve and Deny buttons."""
    return {
        "inline_keyboard": [
            [
                {"text": "Approve", "callback_data": make_callback_data("a", req_id)},
                {"text": "Deny", "callback_data": make_callback_data("d", req_id)},
            ]
        ]
    }


def build_cancel_keyboard(cancel_token: str) -> dict[str, Any]:
    """Return a Telegram InlineKeyboardMarkup with a single Cancel button."""
    return {
        "inline_keyboard": [
            [
                {"text": "Cancel", "callback_data": make_callback_data("c", cancel_token)},
            ]
        ]
    }


def _require_finite_number(name: str, value: float, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(cast(object, value), (int, float)):
        raise TypeError(f"{name} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval) or (fval < 0.0 if allow_zero else fval <= 0.0):
        bound = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be finite and {bound}")
    return fval


def _extract_retry_after(body: dict[str, Any] | None) -> float:
    if body is None:
        return _DEFAULT_RETRY_AFTER_SEC
    params = body.get("parameters")
    if isinstance(params, dict):
        raw = cast(dict[str, Any], params).get("retry_after")
        if not isinstance(raw, bool) and isinstance(raw, (int, float)):
            fval = float(raw)
            if math.isfinite(fval) and fval > 0.0:
                return min(fval, _MAX_RETRY_AFTER_SEC)
    return _DEFAULT_RETRY_AFTER_SEC


def _decode_json_dict(resp: httpx.Response) -> dict[str, Any] | None:
    try:
        raw: object = resp.json()
    except ValueError:
        return None
    return cast(dict[str, Any], raw) if isinstance(raw, dict) else None


def _is_not_modified(description: str) -> bool:
    return "message is not modified" in description.lower()


def _is_deleted_message(description: str) -> bool:
    low = description.lower()
    return any(marker in low for marker in _DELETED_MSG_MARKERS)


class LiveProgressReporter:
    """Manages one throttled Telegram status message per active turn using monotonic time."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_base: str,
        chat_id: int,
        *,
        thread_id: int = 0,
        cancel_token: str | None = None,
        min_interval_sec: float = 1.5,
        timeout_sec: float = 15.0,
        max_preview_chars: int = 240,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(cast(object, api_base), str) or not api_base.strip():
            raise ValueError("api_base must be a non-empty str")
        if type(chat_id) is not int:
            raise TypeError("chat_id must be an int")
        if type(thread_id) is not int or thread_id < 0:
            raise ValueError("thread_id must be a non-negative int")
        if type(max_preview_chars) is not int or max_preview_chars < 16:
            raise ValueError("max_preview_chars must be an int >= 16")

        self._client = client
        self._api_base = api_base.rstrip("/")
        self._chat_id = chat_id
        self._thread_id = thread_id
        self._min_interval_sec = _require_finite_number("min_interval_sec", min_interval_sec, allow_zero=True)
        self._timeout_sec = _require_finite_number("timeout_sec", timeout_sec, allow_zero=False)
        self._max_preview_chars = max_preview_chars
        self._clock = clock
        self._reply_markup: dict[str, Any] | None = (
            build_cancel_keyboard(cancel_token) if cancel_token is not None else None
        )

        self._message_id: int | None = None
        self._step: int = 0
        self._active_tool: str = ""
        self._tool_count: int = 0
        self._preview: str = ""
        self._last_sent_at: float = float("-inf")
        self._backoff_until: float = 0.0
        self._last_rendered_html: str = ""
        self._finished: bool = False

    @property
    def message_id(self) -> int | None:
        return self._message_id

    @property
    def backoff_until(self) -> float:
        return self._backoff_until

    def render_status_html(self) -> str:
        """Render current step, active tool, tool count, and bounded delta preview as Telegram HTML."""
        header = f"<b>Working...</b> (step {self._step})" if self._step > 0 else "<b>Working...</b>"
        lines: list[str] = [header]
        if self._active_tool:
            safe_tool = html.escape(self._active_tool, quote=True)
            lines.append(f"Tool: <code>{safe_tool}</code> (total: {self._tool_count})")
        elif self._tool_count > 0:
            lines.append(f"Tools run: {self._tool_count}")
        if self._preview:
            safe_preview = html.escape(self._preview, quote=True)
            lines.append(f"<pre>{safe_preview}</pre>")
        return "\n".join(lines)

    async def _post_api(self, method: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
        try:
            resp = await self._client.post(
                f"{self._api_base}/{method}",
                json=payload,
                timeout=self._timeout_sec,
            )
            return resp.status_code, _decode_json_dict(resp)
        except asyncio.CancelledError:
            raise
        except Exception:
            return 0, None

    def _apply_rate_limit(self, now: float, body: dict[str, Any] | None) -> None:
        retry_after = _extract_retry_after(body)
        self._backoff_until = max(self._backoff_until, now + retry_after)

    async def _send_new_message(
        self,
        text_html: str,
        *,
        reply_markup: dict[str, Any] | None,
        now: float,
    ) -> bool:
        payload: dict[str, Any] = {
            "chat_id": self._chat_id,
            "text": text_html,
            "parse_mode": "HTML",
        }
        if self._thread_id > 0:
            payload["message_thread_id"] = self._thread_id
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        status, body = await self._post_api("sendMessage", payload)
        if status == 429:
            self._apply_rate_limit(now, body)
            return False
        if status != 200 or body is None or body.get("ok") is not True:
            return False
        result = body.get("result")
        if isinstance(result, dict):
            mid = cast(dict[str, Any], result).get("message_id")
            if type(mid) is int:
                self._message_id = mid
        self._last_sent_at = now
        self._last_rendered_html = text_html
        return True

    async def _edit_message(
        self,
        text_html: str,
        *,
        reply_markup: dict[str, Any] | None,
        now: float,
    ) -> bool:
        if self._message_id is None:
            return await self._send_new_message(text_html, reply_markup=reply_markup, now=now)

        payload: dict[str, Any] = {
            "chat_id": self._chat_id,
            "message_id": self._message_id,
            "text": text_html,
            "parse_mode": "HTML",
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup

        status, body = await self._post_api("editMessageText", payload)
        if status == 429:
            self._apply_rate_limit(now, body)
            return False
        if status == 200 and body is not None and body.get("ok") is True:
            self._last_sent_at = now
            self._last_rendered_html = text_html
            return True
        desc = str(body.get("description", "")) if body is not None else ""
        if status == 400 and _is_not_modified(desc):
            self._last_sent_at = now
            self._last_rendered_html = text_html
            return False
        if status == 400 and _is_deleted_message(desc):
            self._message_id = None
            return await self._send_new_message(text_html, reply_markup=reply_markup, now=now)
        return False

    async def start(self, initial_html: str | None = None) -> int | None:
        """Send the initial status message (with optional Cancel keyboard)."""
        now = self._clock()
        if now < self._backoff_until:
            return self._message_id
        text = initial_html if isinstance(initial_html, str) and initial_html else self.render_status_html()
        await self._send_new_message(text, reply_markup=self._reply_markup, now=now)
        return self._message_id

    async def update(
        self,
        *,
        step: int | None = None,
        tool_name: str | None = None,
        tool_count: int | None = None,
        delta: str | None = None,
        force: bool = False,
    ) -> bool:
        """Record progress state and perform a throttled edit (or initial send)."""
        if step is not None and type(step) is int and step >= 0:
            self._step = step
        if tool_name is not None:
            self._active_tool = tool_name.strip()[:80]
        if tool_count is not None and type(tool_count) is int and tool_count >= 0:
            self._tool_count = tool_count
        if delta:
            combined = self._preview + delta
            if len(combined) > self._max_preview_chars:
                combined = combined[-self._max_preview_chars :]
            self._preview = combined

        if self._finished:
            return False
        now = self._clock()
        if now < self._backoff_until:
            return False
        text_html = self.render_status_html()
        if self._message_id is None:
            return await self._send_new_message(text_html, reply_markup=self._reply_markup, now=now)
        if not force and (now - self._last_sent_at) < self._min_interval_sec:
            return False
        if not force and text_html == self._last_rendered_html:
            return False
        return await self._edit_message(text_html, reply_markup=self._reply_markup, now=now)

    async def clear_keyboard(self) -> bool:
        """Remove any inline keyboard from the status message without leaking errors."""
        self._reply_markup = None
        if self._message_id is None:
            return False
        now = self._clock()
        if now < self._backoff_until:
            return False
        payload: dict[str, Any] = {
            "chat_id": self._chat_id,
            "message_id": self._message_id,
            "reply_markup": {"inline_keyboard": []},
        }
        status, body = await self._post_api("editMessageReplyMarkup", payload)
        if status == 429:
            self._apply_rate_limit(now, body)
            return False
        if status == 200 and body is not None and body.get("ok") is True:
            return True
        desc = str(body.get("description", "")) if body is not None else ""
        if status == 400 and _is_deleted_message(desc):
            self._message_id = None
        return False

    async def finish(self, summary_html: str | None = None) -> bool:
        """Finalize the status message and clear its inline keyboard."""
        self._finished = True
        self._reply_markup = None
        empty_kb: dict[str, Any] = {"inline_keyboard": []}
        now = self._clock()
        if summary_html is not None:
            if now < self._backoff_until:
                return False
            if self._message_id is None:
                return await self._send_new_message(summary_html, reply_markup=empty_kb, now=now)
            edited = await self._edit_message(summary_html, reply_markup=empty_kb, now=now)
            if not edited and now >= self._backoff_until:
                await self.clear_keyboard()
            return edited
        return await self.clear_keyboard()

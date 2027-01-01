"""Interactive Telegram OwnerMandate approval and per-session background task manager."""

from __future__ import annotations

import asyncio
import secrets
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any

from verkt.domain.models import require_pos_finite_float

_MAX_PENDING = 256
SessionKey = tuple[int, int | None]
ApprovalKey = int | SessionKey


def _norm_key(key: ApprovalKey) -> SessionKey:
    if type(key) is int:
        return (key, None)
    if isinstance(key, tuple) and len(key) == 2:
        cid, tid = key
        if type(cid) is int and (tid is None or (type(tid) is int and tid > 0)):
            return (cid, tid)
    raise ValueError(f"Invalid approval/session key: {key!r}")


@dataclass(slots=True)
class PendingApproval:
    req_id: str
    session_key: SessionKey
    future: asyncio.Future[str | None]
    created_at: float

    @property
    def chat_id(self) -> int:
        return self.session_key[0]


class ApprovalTaskManager:
    """Manages LRU-capped pending approvals and at-most-one active background task per session key."""

    def __init__(self, *, max_pending: int = _MAX_PENDING) -> None:
        self._max_pending = max(1, max_pending)
        self._pending: OrderedDict[str, PendingApproval] = OrderedDict()
        self._active: dict[SessionKey, tuple[asyncio.Task[Any], asyncio.Event]] = {}

    def pending_count(self) -> int:
        return len(self._pending)

    def has_active_task(self, key: ApprovalKey) -> bool:
        skey = _norm_key(key)
        entry = self._active.get(skey)
        return entry is not None and not entry[0].done()

    async def request_approval(
        self,
        key: ApprovalKey,
        send_prompt_cb: Callable[[str], Awaitable[None]],
        prompt_text: str,
        timeout_sec: float = 120.0,
    ) -> str | None:
        """Issue a pending approval request, send prompt, and await owner resolution or timeout."""
        skey = _norm_key(key)
        require_pos_finite_float("timeout_sec", timeout_sec)
        loop = asyncio.get_running_loop()
        req_id = secrets.token_hex(4)
        while req_id in self._pending:
            req_id = secrets.token_hex(4)

        while len(self._pending) >= self._max_pending:
            _, evicted = self._pending.popitem(last=False)
            if not evicted.future.done():
                evicted.future.set_result(None)
        fut: asyncio.Future[str | None] = loop.create_future()
        self._pending[req_id] = PendingApproval(req_id, skey, fut, time.monotonic())
        rendered = (
            prompt_text.replace("{req_id}", req_id)
            if "{req_id}" in prompt_text
            else f"{prompt_text}\n/approve {req_id}\n/deny {req_id}"
        )
        try:
            await send_prompt_cb(rendered)
            return await asyncio.wait_for(fut, timeout=timeout_sec)
        except TimeoutError:
            return None
        finally:
            entry = self._pending.pop(req_id, None)
            if entry is not None and not entry.future.done():
                entry.future.set_result(None)

    def resolve(self, key: ApprovalKey, req_id: str, *, approve: bool, uid: int) -> str:
        """Resolve a pending approval strictly within the originating (chat_id, thread_id) session."""
        skey = _norm_key(key)
        tok = req_id.strip()
        if not tok:
            return "Usage: /approve <id> or /deny <id>"
        entry = self._pending.get(tok)
        if entry is None:
            return f"No pending approval found for ID: {tok}"
        if entry.session_key != skey:
            return "Rejected: approval request belongs to a different chat or topic."
        self._pending.pop(tok, None)
        if entry.future.done():
            return f"Approval {tok} already expired or resolved."
        if approve:
            entry.future.set_result(f"telegram:{uid}")
            return f"Approved request {tok}."
        entry.future.set_result(None)
        return f"Denied request {tok}."

    def start_chat_task(
        self,
        key: ApprovalKey,
        coro_factory: Callable[[asyncio.Event], Coroutine[Any, Any, Any]],
    ) -> asyncio.Task[Any] | None:
        """Launch at most one active background task per session key."""
        skey = _norm_key(key)
        if self.has_active_task(skey):
            return None
        cancel_ev = asyncio.Event()
        task = asyncio.create_task(coro_factory(cancel_ev))
        self._active[skey] = (task, cancel_ev)

        def _cleanup(done_task: asyncio.Task[Any]) -> None:
            cur = self._active.get(skey)
            if cur is not None and cur[0] is done_task:
                self._active.pop(skey, None)

        task.add_done_callback(_cleanup)
        return task

    def cancel_chat(self, key: ApprovalKey) -> bool:
        """Cancel active task and deny any pending approvals strictly for this session key."""
        skey = _norm_key(key)
        for req_id in [k for k, v in self._pending.items() if v.session_key == skey]:
            ev = self._pending.pop(req_id, None)
            if ev is not None and not ev.future.done():
                ev.future.set_result(None)
        entry = self._active.get(skey)
        if entry is None or entry[0].done():
            return False
        task, cancel_ev = entry
        cancel_ev.set()
        task.cancel()
        return True

    async def close(self) -> None:
        """Resolve all pending approvals and cancel+await all active tasks without swallowing CancelledError."""
        for entry in list(self._pending.values()):
            if not entry.future.done():
                entry.future.set_result(None)
        self._pending.clear()

        entries = list(self._active.values())
        self._active.clear()
        for task, cancel_ev in entries:
            cancel_ev.set()
            if not task.done():
                task.cancel()
        for task, _ in entries:
            try:
                await task
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
            except Exception as exc:
                sys.stderr.write(f"[verkt-tg-approvals] task error during close: {exc}\n")

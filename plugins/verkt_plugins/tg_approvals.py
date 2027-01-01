"""Interactive Telegram OwnerMandate approval, live run control, and per-session task manager."""

from __future__ import annotations

import asyncio
import secrets
import sys
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, cast

from verkt.domain.models import require_pos_finite_float
from verkt.kernel.ports import TurnControl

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


def _norm_chat_thread(chat_id: int, thread_id: int | None) -> SessionKey:
    if type(chat_id) is not int:
        raise ValueError(f"Invalid chat_id: {chat_id!r}")
    if thread_id is None or (type(thread_id) is int and thread_id == 0):
        return (chat_id, None)
    if type(thread_id) is int and thread_id > 0:
        return (chat_id, thread_id)
    raise ValueError(f"Invalid thread_id: {thread_id!r}")


@dataclass(slots=True)
class PendingApproval:
    req_id: str
    session_key: SessionKey
    future: asyncio.Future[str | None]
    created_at: float
    action_hash: str = ""
    message_id: int | None = None

    @property
    def chat_id(self) -> int:
        return self.session_key[0]


@dataclass(slots=True)
class ActiveRunState:
    control: TurnControl
    cancel_token: str
    active_message_id: int | None = None


class ApprovalTaskManager:
    """Manages LRU-capped pending approvals, live run controls, and per-session background tasks."""

    def __init__(self, *, max_pending: int = _MAX_PENDING) -> None:
        self._max_pending = max(1, max_pending)
        self._pending: OrderedDict[str, PendingApproval] = OrderedDict()
        self._active: dict[SessionKey, tuple[asyncio.Task[Any], asyncio.Event]] = {}
        self._run_states: dict[SessionKey, ActiveRunState] = {}

    def pending_count(self) -> int:
        return len(self._pending)

    def has_active_task(self, key: ApprovalKey) -> bool:
        skey = _norm_key(key)
        entry = self._active.get(skey)
        return entry is not None and not entry[0].done()

    def has_active_run(self, key: ApprovalKey) -> bool:
        skey = _norm_key(key)
        return self.has_active_task(skey) or skey in self._run_states

    def register_active_run(
        self,
        key: ApprovalKey,
        control: TurnControl,
        *,
        active_message_id: int | None = None,
    ) -> str:
        """Register an active foreground turn's TurnControl and return a CSPRNG 8-hex cancel_token."""
        skey = _norm_key(key)
        if not isinstance(cast(object, control), TurnControl):
            raise TypeError("control must be a TurnControl instance")
        if active_message_id is not None and (type(active_message_id) is not int or active_message_id <= 0):
            raise ValueError("active_message_id must be a positive int or None")
        used = {st.cancel_token for st in self._run_states.values()}
        cancel_token = secrets.token_hex(4)
        while cancel_token in used:
            cancel_token = secrets.token_hex(4)
        self._run_states[skey] = ActiveRunState(
            control=control,
            cancel_token=cancel_token,
            active_message_id=active_message_id,
        )
        return cancel_token

    def set_active_message_id(self, key: ApprovalKey, message_id: int | None) -> None:
        skey = _norm_key(key)
        if message_id is not None and (type(message_id) is not int or message_id <= 0):
            raise ValueError("message_id must be a positive int or None")
        state = self._run_states.get(skey)
        if state is not None:
            state.active_message_id = message_id

    def get_active_run(self, key: ApprovalKey) -> ActiveRunState | None:
        return self._run_states.get(_norm_key(key))

    def clear_active_run(self, key: ApprovalKey, cancel_token: str | None = None) -> None:
        skey = _norm_key(key)
        state = self._run_states.get(skey)
        if state is None:
            return
        if cancel_token is None or secrets.compare_digest(state.cancel_token, cancel_token):
            self._run_states.pop(skey, None)

    async def request_approval(
        self,
        key: ApprovalKey,
        send_prompt_cb: Callable[[str], Awaitable[Any]],
        prompt_text: str,
        timeout_sec: float = 120.0,
        *,
        action_hash: str = "",
        send_with_req_id: Callable[[str, str], Awaitable[int | None]] | None = None,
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
        pending = PendingApproval(req_id, skey, fut, time.monotonic(), action_hash=action_hash)
        self._pending[req_id] = pending
        rendered = (
            prompt_text.replace("{req_id}", req_id)
            if "{req_id}" in prompt_text
            else f"{prompt_text}\n/approve {req_id}\n/deny {req_id}"
        )
        try:
            sent_mid: Any = (
                await send_with_req_id(req_id, rendered)
                if send_with_req_id is not None
                else await send_prompt_cb(rendered)
            )
            if type(sent_mid) is int and sent_mid > 0:
                pending.message_id = sent_mid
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

    def resolve_approval_callback(
        self,
        req_id: str,
        approved: bool,
        *,
        chat_id: int,
        thread_id: int | None = None,
        message_id: int | None = None,
        uid: int = 0,
    ) -> tuple[bool, str]:
        """Fail-closed single-use resolution for inline Approve/Deny callback queries."""
        if not isinstance(cast(object, req_id), str) or not req_id.strip():
            return False, "Invalid approval request ID."
        if type(approved) is not bool:
            return False, "Invalid approval decision."
        try:
            skey = _norm_chat_thread(chat_id, thread_id)
        except ValueError:
            return False, "Invalid chat or thread context."
        if message_id is not None and (type(message_id) is not int or message_id <= 0):
            return False, "Invalid message_id."

        tok = req_id.strip()
        entry = self._pending.get(tok)
        if entry is None:
            return False, "Already resolved or expired"
        if entry.session_key != skey:
            return False, "Rejected: approval request belongs to a different chat or topic."
        if entry.message_id is not None and (message_id is None or entry.message_id != message_id):
            return False, "Rejected: approval message mismatch."

        popped = self._pending.pop(tok, None)
        if popped is None or popped.future.done():
            return False, "Already resolved or expired"
        if approved:
            popped.future.set_result(f"telegram:{uid}")
            return True, f"Approved request {tok}."
        popped.future.set_result(None)
        return True, f"Denied request {tok}."

    def cancel_by_callback(
        self,
        cancel_token: str,
        *,
        chat_id: int,
        thread_id: int | None = None,
    ) -> tuple[bool, str]:
        """Fail-closed cancellation for inline Cancel callback queries."""
        if not isinstance(cast(object, cancel_token), str) or not cancel_token.strip():
            return False, "Invalid cancel token."
        try:
            skey = _norm_chat_thread(chat_id, thread_id)
        except ValueError:
            return False, "Invalid chat or thread context."

        state = self._run_states.get(skey)
        if state is None or not secrets.compare_digest(state.cancel_token, cancel_token.strip()):
            return False, "No matching active run to cancel."
        if state.control.cancel_event is not None:
            state.control.cancel_event.set()
        self.cancel_chat(skey)
        return True, "Cancelled active run."

    def steer_active_run(self, key: ApprovalKey, text: str) -> tuple[bool, str]:
        """Non-blocking injection of steer text into the active foreground run's steer_queue."""
        skey = _norm_key(key)
        if not isinstance(cast(object, text), str) or "\x00" in text or not text.strip():
            return False, "Usage: /steer <text>"
        state = self._run_states.get(skey)
        if state is None or state.control.steer_queue is None:
            return False, "No active run in this chat to steer."
        try:
            state.control.steer_queue.put_nowait(text.strip())
        except asyncio.QueueFull:
            return False, "Steer queue is full; please wait for the agent to process pending input."
        return True, "Steer message queued for the active run."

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
        """Cancel active task/run and deny any pending approvals strictly for this session key."""
        skey = _norm_key(key)
        for req_id in [k for k, v in self._pending.items() if v.session_key == skey]:
            ev = self._pending.pop(req_id, None)
            if ev is not None and not ev.future.done():
                ev.future.set_result(None)
        signalled = False
        state = self._run_states.get(skey)
        if state is not None and state.control.cancel_event is not None:
            state.control.cancel_event.set()
            signalled = True
        entry = self._active.get(skey)
        if entry is None or entry[0].done():
            return signalled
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

        for state in list(self._run_states.values()):
            if state.control.cancel_event is not None:
                state.control.cancel_event.set()
        self._run_states.clear()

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

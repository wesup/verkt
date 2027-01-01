"""Wave B Telegram turn execution: Live UX, inline callbacks, media/STT, timeouts, and BG jobs."""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import httpx

from verkt.domain import models as dm
from verkt.kernel.ports import TurnControl, TurnHooks
from verkt.memory.store import BitemporalMemoryStore
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteArtifactStore, SqliteRunStore, SqliteSecurityAuditStore
from verkt_plugins import tg_config as _tgc
from verkt_plugins.backend_acp import AcpPersistentBackend, EffortLevel
from verkt_plugins.bg_jobs import BgJobRecord
from verkt_plugins.external_tools import ExternalToolSpec
from verkt_plugins.profile_topics import TopicProfile, WorkspaceLockManager
from verkt_plugins.runner import run_agent_task
from verkt_plugins.stt import SttConfig, SttResult, transcribe_audio
from verkt_plugins.tg_approvals import ApprovalTaskManager
from verkt_plugins.tg_commands import validate_ws_override
from verkt_plugins.tg_config import SessionKey, TelegramConfig
from verkt_plugins.tg_format import (
    chunk_telegram_html,
    render_telegram_html,
    send_telegram_document,
    should_send_as_document,
)
from verkt_plugins.tg_live_ui import LiveProgressReporter, build_approval_keyboard, parse_callback_data
from verkt_plugins.tg_media import ExtractedTgInput, download_telegram_media
from verkt_plugins.turn_timeouts import TimeoutPolicy, TurnTimeoutController

ApiCallFn = Callable[[str, dict[str, Any]], Awaitable[Any]]


@dataclass(slots=True)
class TurnExecDeps:
    cfg: TelegramConfig
    db: SqliteEngine
    memory: BitemporalMemoryStore
    artifacts: SqliteArtifactStore
    approvals: ApprovalTaskManager
    ws_locks: WorkspaceLockManager
    external_tools: tuple[ExternalToolSpec, ...]
    client: httpx.AsyncClient
    api_fn: ApiCallFn
    get_shared_backend: Callable[[EffortLevel | None], AcpPersistentBackend | None]
    ensure_session_id: Callable[[SessionKey], Awaitable[str]]


async def send_formatted_reply(
    api_fn: ApiCallFn, client: httpx.AsyncClient, cfg: TelegramConfig, chat_id: int, text: str,
    *, thread_id: int | None = None,
) -> None:
    """Send Telegram reply using HTML rendering/chunking, plain fallback, or sendDocument if huge."""
    safe = _tgc.redact_token(text, cfg.bot_token) or "(empty response)"
    base: dict[str, Any] = {"chat_id": chat_id, **({"message_thread_id": thread_id} if thread_id else {})}
    if should_send_as_document(safe):
        try:
            await send_telegram_document(
                client, f"{cfg.api_base}/bot{cfg.bot_token}", chat_id, "response.md",
                safe.encode("utf-8"), thread_id=thread_id or 0, caption="Full response attached.",
            )
            preview = safe[:600].rstrip() + ("\n..." if len(safe) > 600 else "")
            await api_fn("sendMessage", {**base, "text": render_telegram_html(preview), "parse_mode": "HTML"})
            return
        except Exception as exc:
            sys.stderr.write(f"[verkt-telegram] sendDocument fallback: {_tgc.redact_token(str(exc), cfg.bot_token)}\n")
    try:
        for chunk in chunk_telegram_html(render_telegram_html(safe), max_chars=_tgc.MAX_CHUNK_LEN):
            await api_fn("sendMessage", {**base, "text": chunk, "parse_mode": "HTML"})
        return
    except Exception as exc:
        sys.stderr.write(f"[verkt-telegram] HTML send fallback: {_tgc.redact_token(str(exc), cfg.bot_token)}\n")
    for chunk in _tgc.split_chunks(safe, _tgc.MAX_CHUNK_LEN):
        await api_fn("sendMessage", {**base, "text": chunk})


async def _answer_cb(api_fn: ApiCallFn, cb_id: str, text: str, *, show_alert: bool = False) -> None:
    if not cb_id:
        return
    with contextlib.suppress(Exception):
        await api_fn("answerCallbackQuery", {"callback_query_id": cb_id, "text": text[:180], "show_alert": show_alert})


async def _clear_inline_kb(api_fn: ApiCallFn, chat_id: int, message_id: int) -> None:
    with contextlib.suppress(Exception):
        await api_fn(
            "editMessageReplyMarkup",
            {"chat_id": chat_id, "message_id": message_id, "reply_markup": {"inline_keyboard": []}},
        )


async def handle_callback_query(
    cb: dict[str, Any], *, cfg: TelegramConfig, audit: SqliteSecurityAuditStore,
    approvals: ApprovalTaskManager, api_fn: ApiCallFn,
) -> None:
    """Strictly authenticate and dispatch Telegram callback_query (Approve, Deny, Cancel)."""
    cb_id = raw_id if isinstance(raw_id := cb.get("id"), str) else ""
    from_obj = cb.get("from")
    uid: object = cast(dict[str, Any], from_obj).get("id") if isinstance(from_obj, dict) else None
    if type(uid) is not int or uid not in cfg.allowed_user_ids:
        safe_uid: Any = uid if (uid is None or isinstance(uid, (int, str, bool))) else str(uid)
        await audit.log_event(
            "PLUGIN_REJECTED",
            {"source": "channel_telegram_callback", "rejected_user_id": safe_uid},
            now_ms=_tgc.now_ms(),
        )
        await _answer_cb(api_fn, cb_id, "Unauthorized", show_alert=True)
        return

    parsed = parse_callback_data(raw_data) if isinstance(raw_data := cb.get("data"), str) else None
    if parsed is None:
        await _answer_cb(api_fn, cb_id, "Invalid callback data", show_alert=True)
        return
    action, token = parsed

    if not isinstance(msg_obj := cb.get("message"), dict):
        await _answer_cb(api_fn, cb_id, "Missing callback message context", show_alert=True)
        return
    msg = cast(dict[str, Any], msg_obj)
    chat_id = cast(dict[str, Any], c).get("id") if isinstance(c := msg.get("chat"), dict) else None
    message_id = msg.get("message_id")
    raw_tid = msg.get("message_thread_id")
    thread_id = raw_tid if (type(raw_tid) is int and raw_tid > 0) else None
    if type(chat_id) is not int or type(message_id) is not int or message_id <= 0:
        await _answer_cb(api_fn, cb_id, "Invalid callback message metadata", show_alert=True)
        return

    if action in ("a", "d"):
        ok, reply_text = approvals.resolve_approval_callback(
            token, action == "a", chat_id=chat_id, thread_id=thread_id, message_id=message_id, uid=uid,
        )
    else:
        ok, reply_text = approvals.cancel_by_callback(token, chat_id=chat_id, thread_id=thread_id)

    await _answer_cb(api_fn, cb_id, reply_text, show_alert=not ok)
    if ok:
        await _clear_inline_kb(api_fn, chat_id, message_id)


async def ingest_telegram_media(
    extracted: ExtractedTgInput, *, client: httpx.AsyncClient, cfg: TelegramConfig, db: SqliteEngine,
    artifacts: SqliteArtifactStore, session_id: str, ws: Path, chat_id: int, thread_id: int | None,
) -> tuple[str, tuple[dm.ContentBlock, ...], list[str]]:
    """Download Telegram media into SqliteArtifactStore, run STT on voice/audio, build ContentBlocks."""
    if not extracted.media_refs:
        return extracted.text, (), []

    await SqliteRunStore(db).ensure_session(
        session_id=session_id, lane_key=f"tg:{chat_id}:{thread_id or 0}", channel_id="telegram",
        workspace_root=str(ws), model_profile="frontier", prefix_hash="tg-media", now_ms=_tgc.now_ms(),
    )
    api_base, file_base = f"{cfg.api_base}/bot{cfg.bot_token}", f"{cfg.api_base}/file/bot{cfg.bot_token}"
    stt_cfg = SttConfig(
        backend=cfg.stt_backend, model=cfg.stt_model, api_base=cfg.stt_api_base,
        api_key=cfg.stt_api_key, max_audio_bytes=cfg.max_media_bytes,
    )
    transcripts: list[str] = []
    notices: list[str] = []
    media_blocks: list[dm.ContentBlock] = []

    for ref in extracted.media_refs:
        kind = cast(Literal["image", "audio", "document"], ref["kind"])
        fname = str(ref.get("filename") or "attachment.bin")
        try:
            dl = await download_telegram_media(
                client, api_base, file_base, str(ref["file_id"]), kind=kind,
                mime_type=str(ref.get("mime_type") or "application/octet-stream"), filename=fname,
                artifact_store=artifacts, run_id=None, session_id=session_id, max_bytes=cfg.max_media_bytes,
            )
        except Exception as exc:
            notices.append(f"Attachment rejected ({fname}): {_tgc.redact_token(str(exc), cfg.bot_token)}")
            continue

        if dl.kind == "audio":
            stt_res = (
                await transcribe_audio(dl.blob_path, stt_cfg, http_client=client)
                if dl.blob_path is not None
                else SttResult(ok=False, error="Audio file path unavailable for STT")
            )
            if stt_res.ok and stt_res.text:
                transcripts.append(f"[Voice transcript]: {stt_res.text}")
            else:
                err_txt = _tgc.redact_token(stt_res.error or "transcription failed", cfg.bot_token)
                notices.append(f"Voice transcription unavailable ({err_txt}); audio artifact_id={dl.artifact_id}")
            media_blocks.append(dm.ContentBlock(
                type="document", mime_type=dl.mime_type, artifact_id=dl.artifact_id,
                filename=dl.filename, byte_size=dl.byte_size,
            ))
        else:
            media_blocks.append(dm.ContentBlock(
                type=dl.kind, mime_type=dl.mime_type, data_b64=dl.data_b64,
                artifact_id=dl.artifact_id, filename=dl.filename, byte_size=dl.byte_size,
            ))

    prompt_parts = [*transcripts, *([extracted.text] if extracted.text else [])]
    if not prompt_parts and media_blocks:
        prompt_parts.append("[Attached media]")
    prompt_text = "\n\n".join(prompt_parts)
    blocks: list[dm.ContentBlock] = (
        [dm.ContentBlock(type="text", text=prompt_text)] if (prompt_text and media_blocks) else []
    )
    blocks.extend(media_blocks)
    return prompt_text, tuple(blocks), notices


def _build_turn_hooks(
    skey: SessionKey, approvals: ApprovalTaskManager,
    timeout_ctrl: TurnTimeoutController, reporter: LiveProgressReporter,
) -> TurnHooks:
    tool_count = 0

    async def _on_step(step: int, _phase: dm.RunPhase) -> None:
        timeout_ctrl.mark_event()
        await reporter.update(step=step)
        if reporter.message_id is not None:
            approvals.set_active_message_id(skey, reporter.message_id)

    async def _on_tool_start(_cid: str, name: str, _args: dict[str, Any]) -> None:
        nonlocal tool_count
        tool_count += 1
        timeout_ctrl.mark_event()
        await reporter.update(tool_name=name, tool_count=tool_count)

    async def _on_tool_end(_cid: str, _name: str, _rc: int, _dur_ms: int) -> None:
        timeout_ctrl.mark_event()

    async def _on_delta(chunk: str) -> None:
        timeout_ctrl.mark_event()
        await reporter.update(delta=chunk)

    return TurnHooks(
        on_step=_on_step, on_tool_start=_on_tool_start, on_tool_end=_on_tool_end,
        on_delta=_on_delta, on_approval_wait=timeout_ctrl.set_approval_wait,
    )


async def execute_foreground_turn(
    deps: TurnExecDeps, extracted: ExtractedTgInput, *, chat_id: int, thread_id: int | None,
    skey: SessionKey, topic: TopicProfile | None, ns: str, ws: Path, ro: bool, net: bool,
    host_ops: bool, recent_history: list[tuple[str, str]], cancel_event: asyncio.Event | None = None,
) -> tuple[str, str, str]:
    """Run a foreground Telegram turn with media/STT, LiveProgressReporter, and 3-phase timeouts."""
    session_id = await deps.ensure_session_id(skey)
    prompt_text, content_blocks, notices = await ingest_telegram_media(
        extracted, client=deps.client, cfg=deps.cfg, db=deps.db, artifacts=deps.artifacts,
        session_id=session_id, ws=ws, chat_id=chat_id, thread_id=thread_id,
    )
    if not prompt_text and not content_blocks:
        msg = "\n".join(notices) if notices else "Empty message."
        return "", msg, msg

    facts = await deps.memory.recall(dm.MemoryQuery(ns, prompt_text, include_quarantined=False, limit=5))
    try:
        sections = _tgc.build_prompt_sections(
            prompt_text, topic=topic, state_dir=deps.cfg.state_dir,
            deny_paths=deps.cfg.deny_paths, facts=facts, recent_history=recent_history,
        )
    except PermissionError as exc:
        err = f"Topic context rejected (PermissionError): {_tgc.redact_token(str(exc), deps.cfg.bot_token)}"
        return prompt_text, err, err

    eff = topic.effort if (topic is not None and topic.effort is not None) else deps.cfg.effort
    rr = (
        topic.max_review_rounds
        if (topic is not None and topic.max_review_rounds is not None)
        else deps.cfg.max_review_rounds
    )
    use_gate, t0 = (deps.cfg.stop_gate and (ws / ".git").exists()), time.monotonic()

    cancel_ev = cancel_event if cancel_event is not None else asyncio.Event()
    max_app_wait = max(deps.cfg.approval_timeout_sec + 30.0, 60.0)
    timeout_ctrl = TurnTimeoutController(
        TimeoutPolicy(
            first_event_sec=deps.cfg.first_event_timeout_sec, idle_sec=deps.cfg.timeout_sec,
            abort_grace_sec=deps.cfg.abort_grace_sec, max_approval_wait_sec=max_app_wait,
        ),
        cancel_ev,
    )
    control = TurnControl(cancel_event=cancel_ev, steer_queue=asyncio.Queue(maxsize=16))
    cancel_token = deps.approvals.register_active_run(skey, control)
    reporter = LiveProgressReporter(
        deps.client, f"{deps.cfg.api_base}/bot{deps.cfg.bot_token}", chat_id,
        thread_id=thread_id or 0, cancel_token=cancel_token,
    )
    control.hooks = _build_turn_hooks(skey, deps.approvals, timeout_ctrl, reporter)

    async def _send_approval(req_id: str, rendered_text: str) -> int | None:
        payload: dict[str, Any] = {
            "chat_id": chat_id, "text": _tgc.redact_token(rendered_text, deps.cfg.bot_token),
            "reply_markup": build_approval_keyboard(req_id),
            **({"message_thread_id": thread_id} if thread_id else {}),
        }
        res_msg = await deps.api_fn("sendMessage", payload)
        if isinstance(res_msg, dict):
            mid = cast(dict[str, Any], res_msg).get("message_id")
            if type(mid) is int and mid > 0:
                return mid
        return None

    async def _approve(intent: dm.ToolIntent, decision: dm.PolicyDecision) -> str | None:
        msg = _tgc.format_approval_prompt(intent, decision, bot_token=deps.cfg.bot_token)
        timeout_ctrl.set_approval_wait(True)
        try:
            return await deps.approvals.request_approval(
                skey, lambda m: _send_approval("", m), msg,
                timeout_sec=deps.cfg.approval_timeout_sec, action_hash=intent.action_hash,
                send_with_req_id=_send_approval,
            )
        finally:
            timeout_ctrl.set_approval_wait(False)

    try:
        async with deps.ws_locks.acquire(ws, readonly=ro):
            res = await timeout_ctrl.run_with_timeout(
                run_agent_task(
                    prompt="\n\n".join(sections), workspace=ws, state_dir=deps.cfg.state_dir,
                    backend=deps.cfg.backend, model=deps.cfg.model, cli_bin=deps.cfg.cli_bin,
                    effort=eff, acp_oauth_file=deps.cfg.acp_oauth_file,
                    model_backend=deps.get_shared_backend(eff), readonly=ro, stop_gate=use_gate,
                    timeout_sec=deps.cfg.timeout_sec, allow_network=net, enable_host_ops=host_ops,
                    enable_win_ops=deps.cfg.enable_win_ops, host_deny_paths=deps.cfg.deny_paths,
                    protected_units=deps.cfg.protected_units, external_tools=deps.external_tools,
                    allowed_external_tools=topic.allowed_external_tools if topic is not None else None,
                    max_review_rounds=rr, mandate_approver=_approve, cancel_event=cancel_ev,
                    control=control, content_blocks=content_blocks, db=deps.db,
                    session_id=session_id, lane_key=f"tg:{chat_id}:{thread_id or 0}",
                )
            )
    except Exception as exc:
        err_msg = f"Agent run failed ({type(exc).__name__}): {_tgc.redact_token(str(exc), deps.cfg.bot_token)}"
        return prompt_text, err_msg, (("\n".join(notices) + "\n\n" + err_msg) if notices else err_msg)
    finally:
        deps.approvals.clear_active_run(skey, cancel_token)
        with contextlib.suppress(Exception):
            await reporter.finish()

    body, reply = _tgc.format_agent_reply(
        res, bot_token=deps.cfg.bot_token, elapsed=max(0.0, time.monotonic() - t0), readonly=ro,
    )
    return prompt_text, body, (("\n".join(notices) + "\n\n" + reply) if notices else reply)


async def execute_bg_job_turn(
    deps: TurnExecDeps, job: BgJobRecord, cancel_event: asyncio.Event, *,
    topic: TopicProfile | None = None, ro: bool | None = None, net: bool | None = None,
    host_ops: bool | None = None, allowed_external_tools: tuple[str, ...] | None = None,
    active_ws: Path | None = None,
) -> tuple[bool, str]:
    """Execute a persistent background job using the shared SqliteEngine and workspace locks."""
    eff_ro = deps.cfg.readonly if ro is None else ro
    eff_net = deps.cfg.allow_network if net is None else net
    eff_host_ops = deps.cfg.enable_host_ops if host_ops is None else host_ops
    eff_active_ws = deps.cfg.workspace if active_ws is None else active_ws
    try:
        ws, reason = validate_ws_override(
            job.workspace, active_ws=eff_active_ws, state_dir=deps.cfg.state_dir,
            deny_paths=deps.cfg.deny_paths, topic=topic, allow_relative=False,
        )
    except (ValueError, dm.VerktError) as exc:
        return False, _tgc.redact_token(f"Workspace rejected: {exc}", deps.cfg.bot_token)
    if ws is None:
        return False, _tgc.redact_token(f"Workspace rejected: {reason}", deps.cfg.bot_token)
    eff = topic.effort if (topic is not None and topic.effort is not None) else deps.cfg.effort
    rr = (
        topic.max_review_rounds
        if (topic is not None and topic.max_review_rounds is not None)
        else deps.cfg.max_review_rounds
    )
    try:
        async with deps.ws_locks.acquire(ws, readonly=eff_ro):
            res = await run_agent_task(
                prompt=job.prompt, workspace=ws, state_dir=deps.cfg.state_dir,
                backend=deps.cfg.backend, model=deps.cfg.model, cli_bin=deps.cfg.cli_bin,
                effort=eff, acp_oauth_file=deps.cfg.acp_oauth_file,
                model_backend=deps.get_shared_backend(eff), readonly=eff_ro,
                stop_gate=deps.cfg.stop_gate and (ws / ".git").exists(),
                timeout_sec=float(job.timeout_sec), allow_network=eff_net,
                enable_host_ops=eff_host_ops, enable_win_ops=deps.cfg.enable_win_ops,
                host_deny_paths=deps.cfg.deny_paths, protected_units=deps.cfg.protected_units,
                external_tools=deps.external_tools, allowed_external_tools=allowed_external_tools,
                max_review_rounds=rr, cancel_event=cancel_event,
                db=deps.db, session_id=job.session_id,
                lane_key=f"bg:{job.chat_id}:{job.thread_id}:{job.job_id}",
            )
    except Exception as exc:
        return False, _tgc.redact_token(f"{type(exc).__name__}: {exc}", deps.cfg.bot_token)

    ok = res.get("status") == dm.RunPhase.COMPLETED.value
    text = str(res.get("final_text") or res.get("error_detail") or "(empty response)").strip()
    return ok, _tgc.redact_token(text, deps.cfg.bot_token)

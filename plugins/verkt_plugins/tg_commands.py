"""Slash command handlers for Verkt Telegram Bot channel."""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from verkt.aci.stop_gate import AstStopGate
from verkt.domain import models as dm
from verkt.domain.security import norm_path
from verkt.memory.dream import DreamConsolidator
from verkt.memory.store import BitemporalMemoryStore
from verkt.security.pep import is_secret_path
from verkt.storage.engine import SqliteEngine
from verkt.storage.stores import SqliteSecurityAuditStore
from verkt_plugins.bg_jobs import BackgroundJobWorker, BgJobStore
from verkt_plugins.host_ops import is_denied_host_path
from verkt_plugins.observability import handle_observability_cmd
from verkt_plugins.profile_topics import (
    TopicProfile,
    TopicsRegistry,
    default_topic_state_path,
    read_context_file_safe,
    write_topic_state_safe,
)
from verkt_plugins.scheduler import ScheduleStore
from verkt_plugins.tg_approvals import ApprovalTaskManager
from verkt_plugins.tg_config import (
    FORBIDDEN_CD,
    SessionKey,
    TelegramConfig,
    clear_ws_override,
    load_channel_states,
    load_poll_offset,
    lru_set,
    now_ms,
)


@dataclass(slots=True)
class CommandContext:
    cfg: TelegramConfig
    memory: BitemporalMemoryStore
    dream: DreamConsolidator
    gate: AstStopGate
    approvals: ApprovalTaskManager
    topics: TopicsRegistry | None
    history: OrderedDict[SessionKey, list[tuple[str, str]]]
    session_ids: OrderedDict[SessionKey, str]
    ro_override: OrderedDict[SessionKey, bool]
    ws_override: OrderedDict[SessionKey, Path]
    net_override: OrderedDict[SessionKey, bool]
    save_channel_state: Callable[[SessionKey], Awaitable[None]]
    topic: TopicProfile | None
    ns: str
    ro: bool
    ro_ceiling: bool
    ws: Path
    net_on: bool
    net_ceiling: bool
    host_ops_on: bool
    ext_count: int
    bg_jobs: BgJobStore | None = None
    schedules: ScheduleStore | None = None
    bg_worker: BackgroundJobWorker | None = None
    ensure_session_id: Callable[[SessionKey], Awaitable[str]] | None = None
    db: SqliteEngine | None = None


def validate_ws_override(
    raw: str,
    *,
    active_ws: Path,
    state_dir: Path,
    deny_paths: tuple[str, ...],
    topic: TopicProfile | None,
    allow_relative: bool = False,
) -> tuple[Path | None, str]:
    if not raw or "\x00" in raw:
        return None, "Rejected /cd: invalid path."
    cand = Path(raw).expanduser()
    if not cand.is_absolute():
        if not allow_relative:
            return None, "Rejected /cd: path must be absolute."
        cand = active_ws / cand
    try:
        p = norm_path(str(cand))
    except ValueError:
        return None, "Rejected /cd: invalid path."
    if not p.is_dir():
        return None, f"Rejected /cd: not an existing directory: {p}"
    if state_dir.is_relative_to(p) or p.is_relative_to(state_dir):
        return None, "Rejected /cd: workspace cannot overlap state_dir."
    if p in FORBIDDEN_CD or is_secret_path(str(p), "/") or is_denied_host_path(str(p), deny_paths):
        return None, f"Rejected /cd: forbidden path: {p}"
    if topic is not None and topic.lock_workspace and not p.is_relative_to(topic.workspace):
        return None, f"Rejected /cd: workspace is locked to {topic.workspace}"
    return p, ""


def handle_cd(ctx: CommandContext, arg: str, skey: SessionKey) -> str:
    raw = arg.strip()
    if not raw:
        return f"workspace: {ctx.ws}"
    valid_p, err = validate_ws_override(
        raw,
        active_ws=ctx.ws,
        state_dir=ctx.cfg.state_dir,
        deny_paths=ctx.cfg.deny_paths,
        topic=ctx.topic,
        allow_relative=True,
    )
    if valid_p is None:
        return err
    lru_set(ctx.ws_override, skey, valid_p)
    return f"Workspace changed to: {valid_p}"


def handle_net(ctx: CommandContext, arg: str, skey: SessionKey) -> str:
    mode = arg.strip().lower()
    if not mode:
        return f"network: {'ON' if ctx.net_on else 'OFF'} (ceiling: {'ON' if ctx.net_ceiling else 'OFF'})"
    if mode == "off":
        lru_set(ctx.net_override, skey, False)
        return "Session network set to OFF."
    if mode == "on":
        if not ctx.net_ceiling:
            return "Rejected /net on: network ceiling is OFF for this bot/topic."
        lru_set(ctx.net_override, skey, True)
        return "Session network set to ON."
    return "Usage: /net [on|off]"


def handle_topic_cmd(ctx: CommandContext) -> str:
    if ctx.topics is None:
        return "No topics configured."
    if ctx.topic is not None:
        eff = ctx.topic.effort or ctx.cfg.effort
        rr = ctx.topic.max_review_rounds if ctx.topic.max_review_rounds is not None else ctx.cfg.max_review_rounds
        return (
            f"topic: {ctx.topic.topic_id}\nworkspace: {ctx.topic.workspace}\nnamespace: {ctx.topic.memory_namespace}\n"
            f"lock_workspace: {ctx.topic.lock_workspace}\neffort: {eff}\nreview_rounds: {rr}"
        )
    names = ", ".join(p.topic_id for p in ctx.topics.list_profiles()) or "(none)"
    return f"No active topic for this session. Configured topics: {names}"


def handle_state_cmd(ctx: CommandContext, arg: str) -> str:
    if ctx.topic is None:
        return "No active topic profile for /state."
    state_path = default_topic_state_path(ctx.topic, state_dir=ctx.cfg.state_dir)
    raw = arg.strip()
    if not raw:
        try:
            allowed_root = (ctx.cfg.state_dir / "topics") if ctx.topic.state_md is None else None
            content = read_context_file_safe(state_path, allowed_root=allowed_root, deny_paths=ctx.cfg.deny_paths)
        except (PermissionError, ValueError, OSError) as exc:
            return f"Rejected /state read: {exc}"
        return content if (content and content.strip()) else "(empty topic state)"
    try:
        write_topic_state_safe(state_path, raw, state_dir=ctx.cfg.state_dir)
    except (PermissionError, ValueError, OSError) as exc:
        return f"Rejected /state write: {exc}"
    return f"Updated topic state ({ctx.topic.topic_id})."


async def _handle_status(ctx: CommandContext, skey: SessionKey) -> str:
    facts = await ctx.memory.recall(dm.MemoryQuery(namespace=ctx.ns, query_text="", limit=1000))
    eff = ctx.topic.effort if (ctx.topic is not None and ctx.topic.effort is not None) else ctx.cfg.effort
    rr = (
        ctx.topic.max_review_rounds
        if (ctx.topic is not None and ctx.topic.max_review_rounds is not None)
        else ctx.cfg.max_review_rounds
    )
    lines = [
        f"workspace: {ctx.ws}",
        f"backend: {ctx.cfg.backend}",
        f"mode: {'RO' if ctx.ro else 'RW'}",
        f"network: {'ON' if ctx.net_on else 'OFF'}",
        f"host_ops: {'ON' if ctx.host_ops_on else 'OFF'}",
        f"trusted_facts: {len(facts)}",
        f"history_pairs: {len(ctx.history.get(skey, []))}",
        f"namespace: {ctx.ns}",
        f"effort: {eff}",
        f"review_rounds: {rr}",
    ]
    if ctx.topic is not None:
        lines.append(f"topic: {ctx.topic.topic_id}")
    if ctx.ext_count > 0:
        lines.append(f"ext_tools: {ctx.ext_count}")
    return "\n".join(lines)


async def _handle_memory_cmd(ctx: CommandContext, cmd: str, arg: str, *, uid: int, chat_id: int) -> str:
    if cmd == "/remember":
        key, sep, val = arg.partition("=")
        key, val = key.strip(), val.strip()
        if not sep or not key or not val:
            return "Usage: /remember <key> = <value>"
        now = now_ms()
        await ctx.memory.upsert(dm.MemoryFact(
            fact_id=uuid.uuid4().hex, namespace=ctx.ns, entity_key=key, value_text=val,
            source_kind="user_explicit", provenance_ref=f"tg:{uid}:{chat_id}",
            trust_level=dm.TrustLevel.TRUSTED, valid_from_ms=now, tx_from_ms=now,
        ))
        return f"Remembered (TRUSTED): {key} = {val}"
    if cmd == "/memory":
        q = dm.MemoryQuery(ctx.ns, arg.strip(), include_quarantined=False, limit=8)
        facts = await ctx.memory.recall(q)
        return "\n".join(f"- {f.entity_key} = {f.value_text}" for f in facts) if facts else "No TRUSTED memories."
    if cmd == "/dream":
        res = await ctx.dream.consolidate(namespace=ctx.ns, now_ms=now_ms())
        h = f"{res.state_hash_before[:12]} -> {res.state_hash_after[:12]}"
        return f"Dream consolidated: {res.consolidated_count} duplicate(s)\ndream_id: {res.dream_id}\nhash: {h}"
    if not (dream_id := arg.strip()):
        return "Usage: /rollback <dream_id>"
    try:
        await ctx.dream.rollback(dream_id, now_ms=now_ms())
    except (dm.VerktError, ValueError) as exc:
        return f"Rollback failed: {exc}"
    return f"Rolled back dream_id: {dream_id}"


async def _handle_bg_cmd(ctx: CommandContext, arg: str, *, chat_id: int, skey: SessionKey) -> str:
    if ctx.bg_jobs is None:
        return "Background jobs are disabled."
    prompt = arg.strip()
    if not prompt:
        return "Usage: /bg <prompt>"
    sid = (
        await ctx.ensure_session_id(skey)
        if ctx.ensure_session_id is not None
        else f"tg:{chat_id}:{skey[1] or 0}"
    )
    rec = await ctx.bg_jobs.enqueue(chat_id, skey[1] or 0, sid, str(ctx.ws), prompt)
    return f"Queued background job: {rec.job_id}"


async def _handle_jobs_cmd(ctx: CommandContext, arg: str, *, chat_id: int, skey: SessionKey) -> str:
    if ctx.bg_jobs is None:
        return "Background jobs are disabled."
    tid = skey[1] or 0
    raw = arg.strip()
    if raw.startswith("cancel"):
        jid = raw[6:].strip()
        if not jid:
            return "Usage: /jobs cancel <job_id>"
        job = await ctx.bg_jobs.get_job(jid)
        if job is None or job.chat_id != chat_id or job.thread_id != tid:
            return f"Job not found in this chat: {jid}"
        ok = await ctx.bg_worker.cancel(jid) if ctx.bg_worker is not None else await ctx.bg_jobs.cancel_job(jid)
        return f"Cancelled job: {jid}" if ok else f"Job could not be cancelled (status={job.status}): {jid}"
    jobs = await ctx.bg_jobs.list_jobs(chat_id=chat_id, thread_id=tid, limit=10)
    if not jobs:
        return "No background jobs in this chat."
    return "\n".join(f"- {j.job_id} [{j.status}] {j.prompt[:48]}" for j in jobs)


async def _handle_schedule_cmd(ctx: CommandContext, arg: str, *, chat_id: int, skey: SessionKey) -> str:
    if ctx.schedules is None:
        return "Schedules are disabled."
    tid = skey[1] or 0
    raw = arg.strip()
    if not raw or raw == "list":
        rows = await ctx.schedules.list_schedules(chat_id=chat_id, thread_id=tid)
        if not rows:
            return "No schedules in this chat."
        lines: list[str] = []
        for s in rows[:15]:
            spec = s.cron_expr if s.kind == "cron" else f"once@{s.next_run_ms}"
            q_tag = " [quiet]" if s.quiet_mode else ""
            st_tag = "ON" if s.enabled else "OFF"
            lines.append(f"- {s.schedule_id} [{st_tag}]{q_tag} ({spec}) {s.prompt[:40]}")
        return "\n".join(lines)
    if raw.startswith("del "):
        sid = raw[4:].strip()
        if not sid:
            return "Usage: /schedule del <schedule_id>"
        owned = {s.schedule_id for s in await ctx.schedules.list_schedules(chat_id=chat_id, thread_id=tid)}
        if sid not in owned:
            return f"Schedule not found in this chat: {sid}"
        ok = await ctx.schedules.delete_schedule(sid)
        return f"Deleted schedule: {sid}" if ok else f"Schedule not found: {sid}"
    if raw.startswith("add ") or raw.startswith("once "):
        sub, _, rest = raw.partition(" ")
        left, sep, prompt = rest.partition("|")
        prompt = prompt.strip()
        if not sep or not prompt:
            return (
                "Usage: /schedule add <5-field-cron> [--quiet] | <prompt>\n"
                "   or: /schedule once <N>m [--quiet] | <prompt>"
            )
        tokens = left.strip().split()
        quiet = "--quiet" in tokens
        spec_tokens = [t for t in tokens if t != "--quiet"]
        try:
            if sub == "add":
                rec = await ctx.schedules.create_cron(
                    chat_id, tid, str(ctx.ws), prompt, " ".join(spec_tokens), quiet_mode=quiet,
                )
            else:
                if len(spec_tokens) != 1 or not spec_tokens[0].endswith("m") or not spec_tokens[0][:-1].isdigit():
                    return "Usage: /schedule once <N>m [--quiet] | <prompt>"
                mins = int(spec_tokens[0][:-1])
                if mins <= 0:
                    return "Delay minutes must be > 0."
                rec = await ctx.schedules.create_once(
                    chat_id, tid, str(ctx.ws), prompt, now_ms() + mins * 60_000, quiet_mode=quiet,
                )
        except ValueError as exc:
            return f"Invalid schedule: {exc}"
        return f"Created schedule: {rec.schedule_id} (quiet={rec.quiet_mode})"
    return "Usage: /schedule list | add <cron> [--quiet] | <prompt> | once <N>m [--quiet] | <prompt> | del <id>"


async def handle_command(
    ctx: CommandContext,
    cmd: str,
    arg: str,
    *,
    uid: int,
    chat_id: int,
    skey: SessionKey,
) -> str:
    if cmd in ("/start", "/help"):
        return (
            f"Verkt Telegram Channel ({'RO' if ctx.ro else 'RW'} · {ctx.cfg.backend})\nCommands:\n"
            "/status · /topic · /state [text] · /cd [path] · /net [on|off]\n"
            "/ro · /rw · /steer <text> · /cancel · /reset\n"
            "/bg <prompt> · /jobs [cancel <id>] · /schedule [list|add|once|del]\n"
            "/approve <id> · /deny <id>\n/remember <key> = <value> · /memory [query]\n"
            "/dream · /rollback <dream_id> · /gate · /cost [24h|7d|all] · /metrics [24h|7d|all]"
        )
    if cmd == "/topic":
        return handle_topic_cmd(ctx)
    if cmd == "/state":
        return handle_state_cmd(ctx, arg)
    if cmd == "/status":
        return await _handle_status(ctx, skey)
    if cmd in ("/cost", "/metrics"):
        raw_sid = ctx.session_ids.get(skey)
        sid = raw_sid if (isinstance(raw_sid, str) and raw_sid.strip() and "\x00" not in raw_sid) else None
        return await handle_observability_cmd(cmd, arg, ctx.db, session_id=sid)
    if cmd in ("/approve", "/deny"):
        return ctx.approvals.resolve(skey, arg, approve=(cmd == "/approve"), uid=uid)
    if cmd == "/cancel":
        return "Cancelled active run." if ctx.approvals.cancel_chat(skey) else "No active run in this chat."
    if cmd == "/steer":
        _, msg = ctx.approvals.steer_active_run(skey, arg)
        return msg
    if cmd == "/bg":
        return await _handle_bg_cmd(ctx, arg, chat_id=chat_id, skey=skey)
    if cmd == "/jobs":
        return await _handle_jobs_cmd(ctx, arg, chat_id=chat_id, skey=skey)
    if cmd == "/schedule":
        return await _handle_schedule_cmd(ctx, arg, chat_id=chat_id, skey=skey)
    if cmd == "/cd":
        reply = handle_cd(ctx, arg, skey)
        if reply.startswith("Workspace changed to:"):
            await ctx.save_channel_state(skey)
        return reply
    if cmd == "/net":
        reply = handle_net(ctx, arg, skey)
        if reply.startswith("Session network set to"):
            await ctx.save_channel_state(skey)
        return reply
    if cmd in ("/remember", "/memory", "/dream", "/rollback"):
        return await _handle_memory_cmd(ctx, cmd, arg, uid=uid, chat_id=chat_id)
    if cmd == "/gate":
        ok, violations = await asyncio.to_thread(ctx.gate.verify_worktree, str(ctx.ws))
        if ok:
            return "Stop-Gate: PASS (0 violations)"
        return f"Stop-Gate: FAIL ({len(violations)} violation(s))\n" + "\n".join(f"- {v}" for v in violations[:20])
    if cmd in ("/ro", "/rw"):
        if cmd == "/rw" and ctx.ro_ceiling:
            return "Rejected /rw: readonly ceiling is enforced for this bot/topic."
        lru_set(ctx.ro_override, skey, cmd == "/ro")
        await ctx.save_channel_state(skey)
        return f"Session mode set to {'RO (read-only)' if cmd == '/ro' else 'RW (read-write)'}."
    if cmd == "/reset":
        ctx.history.pop(skey, None)
        lru_set(ctx.session_ids, skey, f"tg-{uuid.uuid4().hex}")
        await ctx.save_channel_state(skey)
        return "Session dialogue history cleared (SQLite memory preserved)."
    return f"Unknown command: {cmd}. Send /help for available commands."


async def reload_persisted_state(
    *,
    db: SqliteEngine,
    audit: SqliteSecurityAuditStore,
    cfg: TelegramConfig,
    session_ids: OrderedDict[SessionKey, str],
    ro_override: OrderedDict[SessionKey, bool],
    net_override: OrderedDict[SessionKey, bool],
    ws_override: OrderedDict[SessionKey, Path],
    active_ws_fn: Callable[[SessionKey], Path],
    topic_fn: Callable[[SessionKey], TopicProfile | None],
) -> int | None:
    offset = await load_poll_offset(db)
    for row in await load_channel_states(db):
        cid, tid_raw = int(row["chat_id"]), int(row["thread_id"])
        skey: SessionKey = (cid, None if tid_raw == 0 else tid_raw)
        sid = str(row["session_id"]).strip()
        if sid and "\x00" not in sid:
            lru_set(session_ids, skey, sid)
        if row["ro_override"] is not None:
            lru_set(ro_override, skey, bool(int(row["ro_override"])))
        if row["net_override"] is not None:
            lru_set(net_override, skey, bool(int(row["net_override"])))
        if row["ws_override"] is not None:
            valid_ws, reason = validate_ws_override(
                str(row["ws_override"]),
                active_ws=active_ws_fn(skey),
                state_dir=cfg.state_dir,
                deny_paths=cfg.deny_paths,
                topic=topic_fn(skey),
                allow_relative=False,
            )
            if valid_ws is not None:
                lru_set(ws_override, skey, valid_ws)
            else:
                await clear_ws_override(db, chat_id=cid, thread_id=tid_raw)
                await audit.log_event(
                    "PLUGIN_REJECTED",
                    {
                        "source": "channel_telegram",
                        "reason": "invalid_persisted_ws_override",
                        "detail": reason,
                        "chat_id": cid,
                        "thread_id": tid_raw,
                    },
                    now_ms=now_ms(),
                )
    return offset

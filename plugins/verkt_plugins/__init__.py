"""Verkt external plugins MVP: CLI/ACP backends, runner, review loop, topics, external tools, MCP."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verkt_plugins.backend_acp import AcpPersistentBackend
    from verkt_plugins.backend_cli import CliSubscriptionBackend
    from verkt_plugins.bg_jobs import BackgroundJobWorker, BgJobRecord, BgJobStore
    from verkt_plugins.external_tools import (
        ExternalArgSpec,
        ExternalToolSpec,
        build_external_tools_plugin,
        compose_plugins,
        load_external_tools_config,
    )
    from verkt_plugins.lsp_diag import PersistentLspClient, build_lsp_diag_plugin, collect_lsp_diagnostics
    from verkt_plugins.mcp_server import McpServer
    from verkt_plugins.memory_sync import export_memory, import_memory
    from verkt_plugins.profile_topics import (
        TopicProfile,
        TopicsHotReloader,
        TopicsRegistry,
        WorkspaceLockManager,
        build_topic_context_sections,
        load_topics_config,
        read_context_file_safe,
        write_topic_state_safe,
    )
    from verkt_plugins.q_llm import QuarantinedLlmRunner, format_for_p_llm, quarantine_untrusted_text
    from verkt_plugins.repo_map import RepoMapCache, build_repo_map, build_repo_map_plugin
    from verkt_plugins.review_loop import ReviewFinding, ReviewVerdict, execute_with_review, parse_review_verdict
    from verkt_plugins.runner import run_agent_task
    from verkt_plugins.scheduler import ScheduleRecord, ScheduleStore
    from verkt_plugins.stt import SttConfig, SttResult, transcribe_audio
    from verkt_plugins.tg_live_ui import LiveProgressReporter, build_approval_keyboard, build_cancel_keyboard
    from verkt_plugins.turn_timeouts import TimeoutPhase, TimeoutPolicy, TurnTimeoutController
    from verkt_plugins.workspace_lock import AsyncWorkspaceFlock, WorkspaceFlock, WorkspaceLockTimeoutError

__all__ = [
    "AcpPersistentBackend",
    "AsyncWorkspaceFlock",
    "BackgroundJobWorker",
    "BgJobRecord",
    "BgJobStore",
    "CliSubscriptionBackend",
    "ExternalArgSpec",
    "ExternalToolSpec",
    "LiveProgressReporter",
    "McpServer",
    "PersistentLspClient",
    "QuarantinedLlmRunner",
    "RepoMapCache",
    "ReviewFinding",
    "ReviewVerdict",
    "ScheduleRecord",
    "ScheduleStore",
    "SttConfig",
    "SttResult",
    "TimeoutPhase",
    "TimeoutPolicy",
    "TopicProfile",
    "TopicsHotReloader",
    "TopicsRegistry",
    "TurnTimeoutController",
    "WorkspaceFlock",
    "WorkspaceLockManager",
    "WorkspaceLockTimeoutError",
    "build_approval_keyboard",
    "build_cancel_keyboard",
    "build_external_tools_plugin",
    "build_lsp_diag_plugin",
    "build_repo_map",
    "build_repo_map_plugin",
    "build_topic_context_sections",
    "collect_lsp_diagnostics",
    "compose_plugins",
    "execute_with_review",
    "export_memory",
    "format_for_p_llm",
    "import_memory",
    "load_external_tools_config",
    "load_topics_config",
    "parse_review_verdict",
    "quarantine_untrusted_text",
    "read_context_file_safe",
    "run_agent_task",
    "transcribe_audio",
    "write_topic_state_safe",
]

_REVIEW_EXPORTS = frozenset({"ReviewFinding", "ReviewVerdict", "execute_with_review", "parse_review_verdict"})
_TOPICS_EXPORTS = frozenset({
    "TopicProfile",
    "TopicsHotReloader",
    "TopicsRegistry",
    "WorkspaceLockManager",
    "build_topic_context_sections",
    "load_topics_config",
    "read_context_file_safe",
    "write_topic_state_safe",
})
_EXT_EXPORTS = frozenset({
    "ExternalArgSpec",
    "ExternalToolSpec",
    "build_external_tools_plugin",
    "compose_plugins",
    "load_external_tools_config",
})
_WAVE_B_EXPORTS: dict[str, str] = {
    "BackgroundJobWorker": "verkt_plugins.bg_jobs",
    "BgJobRecord": "verkt_plugins.bg_jobs",
    "BgJobStore": "verkt_plugins.bg_jobs",
    "ScheduleRecord": "verkt_plugins.scheduler",
    "ScheduleStore": "verkt_plugins.scheduler",
    "SttConfig": "verkt_plugins.stt",
    "SttResult": "verkt_plugins.stt",
    "transcribe_audio": "verkt_plugins.stt",
    "LiveProgressReporter": "verkt_plugins.tg_live_ui",
    "build_approval_keyboard": "verkt_plugins.tg_live_ui",
    "build_cancel_keyboard": "verkt_plugins.tg_live_ui",
    "TimeoutPhase": "verkt_plugins.turn_timeouts",
    "TimeoutPolicy": "verkt_plugins.turn_timeouts",
    "TurnTimeoutController": "verkt_plugins.turn_timeouts",
}


_WAVE_E_EXPORTS: dict[str, str] = {
    "RepoMapCache": "repo_map", "build_repo_map": "repo_map", "build_repo_map_plugin": "repo_map",
    "PersistentLspClient": "lsp_diag", "build_lsp_diag_plugin": "lsp_diag", "collect_lsp_diagnostics": "lsp_diag",
    "QuarantinedLlmRunner": "q_llm", "format_for_p_llm": "q_llm", "quarantine_untrusted_text": "q_llm",
    "AsyncWorkspaceFlock": "workspace_lock", "WorkspaceFlock": "workspace_lock",
    "WorkspaceLockTimeoutError": "workspace_lock",
    "export_memory": "memory_sync", "import_memory": "memory_sync",
}


def __getattr__(name: str) -> Any:
    if name == "AcpPersistentBackend":
        from verkt_plugins.backend_acp import AcpPersistentBackend

        return AcpPersistentBackend
    if name == "CliSubscriptionBackend":
        from verkt_plugins.backend_cli import CliSubscriptionBackend

        return CliSubscriptionBackend
    if name == "McpServer":
        from verkt_plugins.mcp_server import McpServer

        return McpServer
    if name in _REVIEW_EXPORTS:
        from verkt_plugins import review_loop

        return getattr(review_loop, name)
    if name in _TOPICS_EXPORTS:
        from verkt_plugins import profile_topics

        return getattr(profile_topics, name)
    if name in _EXT_EXPORTS:
        from verkt_plugins import external_tools

        return getattr(external_tools, name)
    if name == "run_agent_task":
        from verkt_plugins.runner import run_agent_task

        return run_agent_task
    if name in _WAVE_B_EXPORTS:
        if _WAVE_B_EXPORTS[name] == "verkt_plugins.bg_jobs":
            from verkt_plugins import bg_jobs

            return getattr(bg_jobs, name)
        if _WAVE_B_EXPORTS[name] == "verkt_plugins.scheduler":
            from verkt_plugins import scheduler

            return getattr(scheduler, name)
        if _WAVE_B_EXPORTS[name] == "verkt_plugins.stt":
            from verkt_plugins import stt

            return getattr(stt, name)
        if _WAVE_B_EXPORTS[name] == "verkt_plugins.tg_live_ui":
            from verkt_plugins import tg_live_ui

            return getattr(tg_live_ui, name)
        from verkt_plugins import turn_timeouts

        return getattr(turn_timeouts, name)
    if (mod_e := _WAVE_E_EXPORTS.get(name)) is not None:
        if mod_e == "repo_map":
            from verkt_plugins import repo_map
            return getattr(repo_map, name)
        if mod_e == "lsp_diag":
            from verkt_plugins import lsp_diag
            return getattr(lsp_diag, name)
        if mod_e == "q_llm":
            from verkt_plugins import q_llm
            return getattr(q_llm, name)
        if mod_e == "workspace_lock":
            from verkt_plugins import workspace_lock
            return getattr(workspace_lock, name)
        from verkt_plugins import memory_sync
        return getattr(memory_sync, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

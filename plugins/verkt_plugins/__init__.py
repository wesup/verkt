"""Verkt external plugins MVP: CLI subscription backend, runner, review loop, and MCP server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verkt_plugins.backend_acp import AcpPersistentBackend
    from verkt_plugins.backend_cli import CliSubscriptionBackend
    from verkt_plugins.mcp_server import McpServer
    from verkt_plugins.review_loop import ReviewFinding, ReviewVerdict, execute_with_review, parse_review_verdict
    from verkt_plugins.runner import run_agent_task

__all__ = [
    "AcpPersistentBackend",
    "CliSubscriptionBackend",
    "McpServer",
    "ReviewFinding",
    "ReviewVerdict",
    "execute_with_review",
    "parse_review_verdict",
    "run_agent_task",
]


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
    if name in ("ReviewFinding", "ReviewVerdict", "execute_with_review", "parse_review_verdict"):
        from verkt_plugins import review_loop

        return getattr(review_loop, name)
    if name == "run_agent_task":
        from verkt_plugins.runner import run_agent_task

        return run_agent_task
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

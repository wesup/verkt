"""Tool output redaction and >1k-token disk offloading via ArtifactStore."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from verkt.context.prefix import estimate_tokens, require_str
from verkt.domain.models import require_nonneg_int, require_pos_int
from verkt.domain.protocols import ArtifactStore


@dataclass(frozen=True, slots=True)
class OffloadResult:
    preview_text: str
    artifact_id: str | None
    redacted_count: int
    total_lines: int
    offloaded: bool


class OutputOffloader:
    """Always redacts outputs and offloads large outputs (> inline_token_cap) to disk."""

    def __init__(
        self,
        artifact_store: ArtifactStore,
        redactor: Callable[[str], tuple[str, int]] | None = None,
        inline_token_cap: int = 1000,
        head_lines: int = 20,
        tail_lines: int = 20,
    ) -> None:
        require_pos_int("inline_token_cap", inline_token_cap)
        require_nonneg_int("head_lines", head_lines)
        require_nonneg_int("tail_lines", tail_lines)
        self._artifact_store = artifact_store
        self._redactor = redactor
        self._inline_token_cap = inline_token_cap
        self._head_lines = head_lines
        self._tail_lines = tail_lines

    async def process(
        self, *, session_id: str, run_id: str | None, kind: str, raw_text: str, now_ms: int
    ) -> OffloadResult:
        require_str("session_id", session_id, non_empty=True)
        require_str("kind", kind, non_empty=True)
        require_str("raw_text", raw_text)
        require_pos_int("now_ms", now_ms)

        redacted_text, redacted_count = self._redactor(raw_text) if self._redactor is not None else (raw_text, 0)
        lines = redacted_text.splitlines()
        total_lines, tokens = len(lines), estimate_tokens(redacted_text)
        if tokens <= self._inline_token_cap:
            return OffloadResult(redacted_text, None, redacted_count, total_lines, False)

        art_id = await self._artifact_store.store_redacted(
            session_id, run_id, kind, redacted_text.encode("utf-8"), tokens, now_ms
        )
        preview = self._build_preview(redacted_text, lines, art_id, total_lines)
        return OffloadResult(preview, art_id, redacted_count, total_lines, True)

    def _build_preview(self, text: str, lines: list[str], artifact_id: str, total_lines: int) -> str:
        if total_lines > self._head_lines + self._tail_lines:
            head = lines[: self._head_lines]
            tail = lines[-self._tail_lines :] if self._tail_lines > 0 else []
            omitted = total_lines - len(head) - len(tail)
            marker = f"... [OFFLOADED artifact_id={artifact_id} omitted_lines={omitted} total_lines={total_lines}] ..."
            return "\n".join([*head, marker, *tail])
        chunk = max(64, self._inline_token_cap * 2)
        marker = f"\n... [OFFLOADED artifact_id={artifact_id} omitted_lines=0 total_lines={total_lines}] ...\n"
        return f"{text[:chunk]}{marker}{text[-chunk:]}"

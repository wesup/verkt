"""Pure-stdlib HTML-to-Markdown extractor and Playwright/CDP MCP profile builder."""

from __future__ import annotations

import ipaddress
import re
import urllib.parse
from html.parser import HTMLParser
from typing import Any, cast

from verkt.domain.models import require_pos_int

__all__ = ["build_playwright_cdp_profile", "html_to_markdown", "playwright_mcp_profile"]

_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "iframe"})
_HEADING_LEVELS: dict[str, int] = {f"h{i}": i for i in range(1, 7)}
_BLOCK_TAGS = frozenset({"p", "div", "section", "article", "header", "footer", "main", "aside"})
_SAFE_LINK_SCHEMES = frozenset({"http", "https"})
_CDP_SCHEMES = frozenset({"http", "https", "ws", "wss"})
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")

_PLAYWRIGHT_RO_TOOLS: tuple[str, ...] = (
    "browser_console_messages",
    "browser_network_requests",
    "browser_snapshot",
    "browser_tabs",
    "browser_take_screenshot",
)
_PLAYWRIGHT_TIER3_TOOLS: tuple[str, ...] = (
    "browser_click",
    "browser_evaluate",
    "browser_file_upload",
    "browser_fill_form",
    "browser_navigate",
    "browser_press_key",
    "browser_type",
)


def _resolve_safe_url(href: str, base_url: str) -> str | None:
    raw = href.strip()
    if not raw or "\x00" in raw:
        return None
    joined = urllib.parse.urljoin(base_url, raw) if base_url else raw
    parsed = urllib.parse.urlsplit(joined)
    if parsed.scheme.lower() not in _SAFE_LINK_SCHEMES or not parsed.netloc:
        return None
    return joined


class _MarkdownHtmlParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._out: list[str] = []
        self._skip_depth = 0
        self._in_pre = False
        self._in_code = False
        self._in_blockquote = False
        self._list_stack: list[tuple[str, int]] = []
        self._link_stack: list[tuple[str | None, list[str]]] = []
        self._table_row: list[str] | None = None

    def _emit(self, text: str) -> None:
        if self._link_stack:
            self._link_stack[-1][1].append(text)
        elif self._table_row is not None:
            if not self._table_row:
                self._table_row.append(text)
            else:
                self._table_row[-1] += text
        else:
            self._out.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in _HEADING_LEVELS:
            self._emit(f"\n\n{'#' * _HEADING_LEVELS[t]} ")
        elif t == "br":
            self._emit("\n")
        elif t == "hr":
            self._emit("\n\n---\n\n")
        elif t in _BLOCK_TAGS:
            self._emit("\n\n")
        elif t == "blockquote":
            self._in_blockquote = True
            self._emit("\n\n> ")
        elif t == "pre":
            self._in_pre = True
            self._emit("\n\n```\n")
        elif t == "code":
            if not self._in_pre:
                self._in_code = True
                self._emit("`")
        elif t in ("strong", "b"):
            self._emit("**")
        elif t in ("em", "i"):
            self._emit("*")
        elif t == "ul":
            self._list_stack.append(("ul", 0))
            self._emit("\n")
        elif t == "ol":
            self._list_stack.append(("ol", 0))
            self._emit("\n")
        elif t == "li":
            indent = "  " * max(0, len(self._list_stack) - 1)
            if self._list_stack and self._list_stack[-1][0] == "ol":
                kind, idx = self._list_stack[-1]
                self._list_stack[-1] = (kind, idx + 1)
                self._emit(f"\n{indent}{idx + 1}. ")
            else:
                self._emit(f"\n{indent}- ")
        elif t == "a":
            safe_url = _resolve_safe_url(attr_map.get("href", ""), self._base_url)
            self._link_stack.append((safe_url, []))
        elif t == "tr":
            self._table_row = []
        elif t in ("th", "td") and self._table_row is not None:
            self._table_row.append("")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t in _HEADING_LEVELS or t in _BLOCK_TAGS:
            self._emit("\n\n")
        elif t == "blockquote":
            self._in_blockquote = False
            self._emit("\n\n")
        elif t == "pre":
            self._in_pre = False
            self._emit("\n```\n\n")
        elif t == "code":
            if not self._in_pre and self._in_code:
                self._in_code = False
                self._emit("`")
        elif t in ("strong", "b"):
            self._emit("**")
        elif t in ("em", "i"):
            self._emit("*")
        elif t in ("ul", "ol"):
            if self._list_stack:
                self._list_stack.pop()
            self._emit("\n\n")
        elif t == "a" and self._link_stack:
            safe_url, chunks = self._link_stack.pop()
            label = _MULTI_SPACE_RE.sub(" ", "".join(chunks)).strip()
            if safe_url and label:
                self._emit(f"[{label}]({safe_url})")
            elif label:
                self._emit(label)
        elif t == "tr" and self._table_row is not None:
            cells = [_MULTI_SPACE_RE.sub(" ", c).strip() for c in self._table_row]
            self._table_row = None
            if any(cells):
                self._out.append("\n| " + " | ".join(cells) + " |")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0 or not data:
            return
        clean = data.replace("\x00", "")
        if self._in_pre:
            self._emit(clean)
            return
        collapsed = _MULTI_SPACE_RE.sub(" ", clean.replace("\r", " ").replace("\n", " "))
        if collapsed == " " and self._out and self._out[-1].endswith(("\n", " ")):
            return
        self._emit(collapsed)

    def render(self) -> str:
        raw = "".join(self._out)
        lines = [ln.rstrip() if not ln.startswith("```") else ln for ln in raw.splitlines()]
        joined = "\n".join(lines)
        return _MULTI_NL_RE.sub("\n\n", joined).strip()


def html_to_markdown(html: str, *, base_url: str = "", max_chars: int = 32_768) -> str:
    """Convert HTML to compact Markdown using pure stdlib, stripping unsafe tags/URLs."""
    if not isinstance(cast(object, html), str):
        raise ValueError("html must be a string")
    if not isinstance(cast(object, base_url), str) or "\x00" in base_url:
        raise ValueError("base_url must be a string without NUL")
    require_pos_int("max_chars", max_chars)
    parser = _MarkdownHtmlParser(base_url.strip())
    parser.feed(html)
    parser.close()
    rendered = parser.render()
    if len(rendered) <= max_chars:
        return rendered
    return rendered[:max_chars].rstrip()


def _validate_loopback_cdp_url(cdp_url: str) -> str:
    raw = cast(object, cdp_url)
    if not isinstance(raw, str) or not raw.strip() or any(c.isspace() for c in raw) or "\x00" in raw:
        raise ValueError(f"Invalid cdp_url: {cdp_url!r}")
    parsed = urllib.parse.urlsplit(cdp_url.strip())
    if parsed.scheme.lower() not in _CDP_SCHEMES or not parsed.hostname:
        raise ValueError(f"Unsupported cdp_url scheme or missing host: {cdp_url!r}")
    host = parsed.hostname.lower()
    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(f"cdp_url host must be strictly loopback (127.0.0.1/::1/localhost): {host!r}") from None
        if str(ip) not in ("127.0.0.1", "::1"):
            raise ValueError(f"cdp_url host must be strictly loopback (127.0.0.1/::1/localhost): {host!r}")
    if parsed.port is not None and not (1 <= parsed.port <= 65535):
        raise ValueError(f"cdp_url port out of range: {parsed.port}")
    return cdp_url.strip()


def playwright_mcp_profile(
    *,
    cdp_url: str | None = None,
    headless: bool = True,
    server_id: str = "playwright",
) -> dict[str, Any]:
    """Build a Playwright/CDP MCP server profile with RO vs TIER3_EXTERNAL tool classification."""
    if not isinstance(cast(object, server_id), str) or not server_id.strip() or "\x00" in server_id:
        raise ValueError(f"Invalid server_id: {server_id!r}")
    if type(headless) is not bool:
        raise ValueError("headless must be a boolean")
    validated_cdp = _validate_loopback_cdp_url(cdp_url) if cdp_url is not None else None
    cmd: list[str] = ["npx", "-y", "@playwright/mcp@latest"]
    if headless and validated_cdp is None:
        cmd.append("--headless")
    if validated_cdp is not None:
        cmd.extend(["--cdp-endpoint", validated_cdp])
    tiers: dict[str, str] = {t: "RO" for t in _PLAYWRIGHT_RO_TOOLS}
    tiers.update({t: "TIER3_EXTERNAL" for t in _PLAYWRIGHT_TIER3_TOOLS})
    return {
        "server_id": server_id.strip(),
        "transport": "stdio",
        "command": tuple(cmd),
        "cdp_url": validated_cdp,
        "headless": headless,
        "allow_loopback": True,
        "ro_tools": frozenset(_PLAYWRIGHT_RO_TOOLS),
        "tier3_tools": frozenset(_PLAYWRIGHT_TIER3_TOOLS),
        "tool_risk_tiers": tiers,
    }


def build_playwright_cdp_profile(cdp_url: str, *, server_id: str = "playwright") -> dict[str, Any]:
    """Alias for playwright_mcp_profile with required loopback cdp_url."""
    return playwright_mcp_profile(cdp_url=cdp_url, headless=True, server_id=server_id)

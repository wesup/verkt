"""Linear-time ingress sanitizer, ReDoS-free proof-based clean_cut redactor, URL sanitizer."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

# 86 high-risk Cyrillic, Greek, and punctuation homoglyphs -> canonical ASCII
HOMOGLYPH_MAP: dict[int, int] = str.maketrans(
    "АВСЕНІЈКМОРСТХУавсеніјкморстхуΑΒΕΖΗΙΚΜΝΟΡΤΧΥαβεζηικμνορτχυ"
    "‐‑‒–—―‘’‚‛“”„‟′″‹›«»／＼｜：；＠＃＄％＆",
    "ABCEHIJKMOPCTXYabcehijkmopctxyABEZHIKMNOPTXYabezhikmnoptxy"
    "------''''\"\"\"\"''<>\"\"/\\|:;@#$%&",
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# 42 model control/special tokens stripped from untrusted ingress
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|im_start|>", "<|im_end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>",
    "<|endoftext|>", "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>", "<|eom_id|>",
    "<|start_header_id|>", "<|end_header_id|>", "<|finetune_right_pad_id|>", "<|python_tag|>",
    "<|reserved_special_token_0|>", "<|reserved_special_token_1|>", "<|pad|>", "<|sep|>",
    "<|cls|>", "<|mask|>", "<|unk|>", "<|bos|>", "<|eos|>", "[INST]", "[/INST]",
    "<<SYS>>", "<</SYS>>", "<start_of_turn>", "<end_of_turn>", "<|thought|>", "<|/thought|>",
    "<|call|>", "<|/call|>", "<|response|>", "<|/response|>", "<|channel|>", "<|message|>",
    "<|constrain|>", "<|return|>", "\x00", "\x1b",
)
_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS), flags=re.IGNORECASE)

# Strictly linear-time regexes (zero nested/overlapping quantifiers; PEM handled by linear scanner)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,})\b"),
    re.compile(r"\b(?:xox[baprs]-[A-Za-z0-9\-]{15,}|AKIA[0-9A-Z]{16})\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    re.compile(r"(?i)(Bearer[ \t]+)[A-Za-z0-9\-._~+/]+=*"),
)
_KV_KEY_KEYWORDS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "PRIVATE_KEY")
_KV_ASSIGN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([\"']?[A-Za-z0-9_]{3,64}[\"']?[ \t]*[:=][ \t]*)([^\s'\"`,}\]]{6,}|'[^'\n]{6,}'|\"[^\"\n]{6,}\")"
)
_MD_URL_RE = re.compile(r"\[([^\[\]\n]{1,256})\]\(([^)\n]{1,2048})\)")


def _redact_pem_blocks(text: str) -> tuple[str, int]:
    """O(n) linear scanner for PEM private keys (zero regex backtracking)."""
    if "-----BEGIN " not in text:
        return text, 0
    out: list[str] = []
    pos, count = 0, 0
    while True:
        start = text.find("-----BEGIN ", pos)
        if start == -1:
            out.append(text[pos:])
            break
        hdr_end = text.find("PRIVATE KEY-----", start, start + 64)
        if hdr_end == -1:
            out.append(text[pos : start + 11])
            pos = start + 11
            continue
        end_tag = text.find("-----END ", hdr_end)
        end_close = text.find("PRIVATE KEY-----", end_tag, end_tag + 64) if end_tag != -1 else -1
        out.append(text[pos:start])
        out.append("[REDACTED]")
        count += 1
        if end_close != -1:
            pos = end_close + len("PRIVATE KEY-----")
        else:
            # Fail-closed: unclosed private key header redacts remainder of block
            pos = len(text)
            break
    return "".join(out), count


def sanitize_untrusted_input(text: str) -> str:
    """Normalize homoglyphs, remove invisible direction/zero-width chars, strip model special tokens."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = cleaned.translate(HOMOGLYPH_MAP)
    return _SPECIAL_RE.sub("[STRIPPED_TOKEN]", cleaned)


def clean_cut_redact(text: str, extra_secrets: Sequence[str] = ()) -> tuple[str, int]:
    """Linear-time proof-based secret redaction preserving surrounding structure."""
    out, count = _redact_pem_blocks(text)
    for raw_sec in extra_secrets:
        if raw_sec and len(raw_sec) >= 6 and raw_sec in out:
            count += out.count(raw_sec)
            out = out.replace(raw_sec, "[REDACTED]")

    for pat in _SECRET_PATTERNS:
        repl = r"\1[REDACTED]" if pat.groups == 1 else "[REDACTED]"
        out, n = pat.subn(repl, out)
        count += n

    def _kv_repl(m: re.Match[str]) -> str:
        nonlocal count
        prefix = m.group(1)
        key_up = prefix.split(":")[0].split("=")[0].strip(" \t\"'").upper()
        if any(kw in key_up for kw in _KV_KEY_KEYWORDS):
            count += 1
            return f"{prefix}[REDACTED]"
        return m.group(0)

    out = _KV_ASSIGN_RE.sub(_kv_repl, out)
    return out, count


def sanitize_markdown_urls(text: str) -> str:
    """Allow only http/https markdown links on channel egress (blocks javascript:/data:/file:)."""
    def _repl(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2).strip()
        if url.lower().startswith(("http://", "https://")):
            return f"[{label}]({url})"
        return f"{label} [BLOCKED_URL]"

    return _MD_URL_RE.sub(_repl, text)

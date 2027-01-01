"""Pure-Python stdlib Memory v2 reranker and opt-in contradiction detector."""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from verkt.domain.models import MemoryFact, MemoryQuery, TrustLevel
from verkt.memory.store import BitemporalMemoryStore

ContradictionAction = Literal["SKIPPED_DISABLED", "NO_CONFLICT", "SUPERSEDED", "QUARANTINED"]

_MAX_INT64 = (1 << 63) - 1
_HALF_LIFE_MS = 30 * 86_400_000
_MAX_TOKENS = 512
_MAX_TOKEN_LEN = 64
_MAX_NUM_SCAN_LEN = 4096

_W_TFIDF = 0.45
_W_PROXIMITY = 0.20
_W_RECENCY = 0.20
_W_TRUST = 0.15

_SOURCE_TRUST_WEIGHT: dict[str, float] = {
    "user_explicit": 1.0,
    "dream_consolidated": 0.90,
    "agent_observed": 0.85,
    "tool_output": 0.75,
    "extracted_llm": 0.70,
}

# Linear-time regexes only (no nested/overlapping quantifiers)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])")

_POLARITY_PAIRS: tuple[tuple[str, str], ...] = (
    ("always", "never"), ("enable", "disable"), ("enabled", "disabled"), ("true", "false"),
    ("yes", "no"), ("on", "off"), ("allow", "deny"), ("allowed", "denied"),
    ("включен", "выключен"), ("включить", "выключить"), ("да", "нет"),
    ("разрешено", "запрещено"), ("всегда", "никогда"),
)
_NEGATION_TOKENS: frozenset[str] = frozenset({"not", "never", "no", "dont", "isnt", "arent", "не", "нет"})
_STOP_WORDS: frozenset[str] = frozenset({"is", "are", "the", "a", "an", "to", "for", "of", "in", "on", "do", "does"})


@dataclass(frozen=True, slots=True)
class RankedFact:
    fact: MemoryFact
    score: float
    tfidf_score: float
    proximity_score: float
    recency_score: float
    trust_score: float


@dataclass(frozen=True, slots=True)
class ContradictionResult:
    has_contradiction: bool
    conflicting_fact_ids: tuple[str, ...]
    action: ContradictionAction
    reason: str


def _require_pos_int64(name: str, val: object) -> int:
    if type(val) is not int or val <= 0 or val > _MAX_INT64:
        raise ValueError(f"{name} must be a strictly positive int64, got {val!r}")
    return val


def _require_nonempty_str(name: str, val: object) -> str:
    if not isinstance(val, str) or not val.strip() or "\x00" in val:
        raise ValueError(f"{name} must be a non-empty string without NUL bytes")
    return val


def _require_no_nul_str(name: str, val: object) -> str:
    if not isinstance(val, str) or "\x00" in val:
        raise ValueError(f"{name} must be a string without NUL bytes")
    return val


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _WORD_RE.finditer(text):
        tokens.append(match.group(0)[:_MAX_TOKEN_LEN].casefold())
        if len(tokens) >= _MAX_TOKENS:
            break
    return tokens


def _tfidf_vector(tokens: Sequence[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(tokens)
    return {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in counts.items() if tok in idf}


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(w * vec_b[t] for t, w in vec_a.items() if t in vec_b)
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
    norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


def _proximity_score(query_unique: Sequence[str], doc_tokens: Sequence[str]) -> float:
    if not query_unique or not doc_tokens:
        return 0.0
    q_index = {term: idx for idx, term in enumerate(query_unique)}
    occurrences: list[tuple[int, int]] = []
    matched_ids: set[int] = set()
    for pos, tok in enumerate(doc_tokens):
        tid = q_index.get(tok)
        if tid is not None:
            occurrences.append((pos, tid))
            matched_ids.add(tid)

    matched_count = len(matched_ids)
    if matched_count == 0:
        return 0.0
    coverage = matched_count / len(query_unique)
    if len(query_unique) == 1:
        return 1.0
    if matched_count == 1:
        return 0.5 * coverage

    window_counts: dict[int, int] = {}
    formed = left = 0
    min_span = len(doc_tokens) + 1
    for r_pos, r_tid in occurrences:
        prev = window_counts.get(r_tid, 0)
        window_counts[r_tid] = prev + 1
        if prev == 0:
            formed += 1
        while formed == matched_count:
            l_pos, l_tid = occurrences[left]
            min_span = min(min_span, r_pos - l_pos + 1)
            window_counts[l_tid] -= 1
            if window_counts[l_tid] == 0:
                formed -= 1
            left += 1

    return min(1.0, max(0.0, coverage * (matched_count / max(matched_count, min_span))))


def _recency_score(tx_from_ms: int, now_ms: int) -> float:
    return math.pow(0.5, max(0, now_ms - tx_from_ms) / _HALF_LIFE_MS)


def _trust_score(fact: MemoryFact) -> float:
    if fact.trust_level == TrustLevel.QUARANTINED:
        weight = 0.05
    elif fact.trust_level == TrustLevel.TRUSTED:
        weight = _SOURCE_TRUST_WEIGHT.get(fact.source_kind, 0.70)
    else:
        raise ValueError(f"Unsupported trust_level: {fact.trust_level!r}")
    return fact.confidence * weight


def rerank_facts(
    query: str,
    facts: Sequence[MemoryFact],
    *,
    now_ms: int,
    top_k: int = 8,
) -> list[RankedFact]:
    """Deterministically rerank facts by TF-IDF, proximity, recency, and trust."""
    clean_query = _require_no_nul_str("query", query)
    ts_ms = _require_pos_int64("now_ms", now_ms)
    k = _require_pos_int64("top_k", top_k)
    if not facts:
        return []

    query_tokens = _tokenize(clean_query)
    query_unique = list(dict.fromkeys(query_tokens))
    doc_tokens_list = [_tokenize(f"{f.entity_key} {f.value_text}") for f in facts]

    df: Counter[str] = Counter()
    for dtoks in doc_tokens_list:
        for tok in set(dtoks):
            df[tok] += 1
    n_docs = len(facts)
    vocab = set(query_tokens) | set(df.keys())
    idf = {tok: math.log((n_docs + 1.0) / (df.get(tok, 0) + 1.0)) + 1.0 for tok in vocab}
    q_vec = _tfidf_vector(query_tokens, idf)

    ranked: list[RankedFact] = []
    for fact, dtoks in zip(facts, doc_tokens_list, strict=True):
        tfidf = _cosine_similarity(q_vec, _tfidf_vector(dtoks, idf))
        prox = _proximity_score(query_unique, dtoks)
        rec = _recency_score(fact.tx_from_ms, ts_ms)
        trust = _trust_score(fact)
        total = _W_TFIDF * tfidf + _W_PROXIMITY * prox + _W_RECENCY * rec + _W_TRUST * trust
        ranked.append(RankedFact(fact, total, tfidf, prox, rec, trust))

    ranked.sort(key=lambda r: (-r.score, -r.fact.tx_from_ms, r.fact.fact_id))
    return ranked[:k]


def _extract_numbers(text: str) -> tuple[float, ...]:
    return tuple(
        val
        for match in _NUM_RE.finditer(text[:_MAX_NUM_SCAN_LEN])
        if math.isfinite(val := float(match.group(0)))
    )


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOP_WORDS and t not in _NEGATION_TOKENS}


def _has_high_overlap(existing: MemoryFact, candidate: MemoryFact) -> bool:
    if existing.entity_key == candidate.entity_key:
        return True
    a = _content_tokens(f"{existing.entity_key} {existing.value_text}")
    b = _content_tokens(f"{candidate.entity_key} {candidate.value_text}")
    return bool(a and b) and (len(a & b) / min(len(a), len(b)) >= 0.5)


def _detect_deterministic_conflict(existing_text: str, candidate_text: str) -> str | None:
    if " ".join(existing_text.casefold().split()) == " ".join(candidate_text.casefold().split()):
        return None
    old_toks, new_toks = set(_tokenize(existing_text)), set(_tokenize(candidate_text))

    for left, right in _POLARITY_PAIRS:
        old_l, old_r = left in old_toks, right in old_toks
        new_l, new_r = left in new_toks, right in new_toks
        if (old_l and not old_r and new_r and not new_l) or (old_r and not old_l and new_l and not new_r):
            return f"polarity_conflict:{left}/{right}"

    if bool(old_toks & _NEGATION_TOKENS) != bool(new_toks & _NEGATION_TOKENS):
        old_core, new_core = _content_tokens(existing_text), _content_tokens(candidate_text)
        if old_core and new_core and len(old_core & new_core) / min(len(old_core), len(new_core)) >= 0.6:
            return "polarity_conflict:negation"

    old_nums, new_nums = _extract_numbers(existing_text), _extract_numbers(candidate_text)
    if old_nums and new_nums and old_nums != new_nums:
        return f"numeric_conflict:{old_nums}->{new_nums}"
    return None


async def detect_contradictions(
    store: BitemporalMemoryStore,
    namespace: str,
    candidate: MemoryFact,
    *,
    enabled: bool = False,
    llm_checker: Callable[[str, str], bool] | None = None,
    quarantine_on_conflict: bool = False,
) -> ContradictionResult:
    """Strictly opt-in contradiction detector with supersede or quarantine resolution."""
    if type(enabled) is not bool:
        raise ValueError(f"enabled must be a bool, got {enabled!r}")
    if not enabled:
        return ContradictionResult(False, (), "SKIPPED_DISABLED", "contradiction detection disabled")

    if not isinstance(cast(object, store), BitemporalMemoryStore):
        raise TypeError(f"store must be a BitemporalMemoryStore, got {type(store).__name__}")
    ns = _require_nonempty_str("namespace", namespace)
    if not isinstance(cast(object, candidate), MemoryFact):
        raise TypeError(f"candidate must be a MemoryFact, got {type(candidate).__name__}")
    if type(quarantine_on_conflict) is not bool:
        raise ValueError(f"quarantine_on_conflict must be a bool, got {quarantine_on_conflict!r}")
    if llm_checker is not None and not callable(llm_checker):
        raise TypeError("llm_checker must be callable or None")

    rows = await store.recall(MemoryQuery(namespace=ns, query_text="", include_quarantined=False, limit=1000))
    relevant = [
        f
        for f in rows
        if f.fact_id != candidate.fact_id
        and f.tx_to_ms is None
        and f.valid_to_ms is None
        and _has_high_overlap(f, candidate)
    ]

    conflicts: list[tuple[MemoryFact, str]] = []
    for existing in relevant:
        reason = _detect_deterministic_conflict(existing.value_text, candidate.value_text)
        if reason is None and llm_checker is not None:
            verdict = llm_checker(existing.value_text, candidate.value_text)
            if type(verdict) is not bool:
                raise ValueError(f"llm_checker must return bool, got {verdict!r}")
            if verdict:
                reason = "llm_contradiction"
        if reason is not None:
            conflicts.append((existing, reason))

    if not conflicts:
        return ContradictionResult(False, (), "NO_CONFLICT", "no contradiction detected")

    conflict_ids = tuple(f.fact_id for f, _ in conflicts)
    primary_reason = conflicts[0][1]
    if candidate.trust_level == TrustLevel.QUARANTINED and any(
        existing.trust_level == TrustLevel.TRUSTED for existing, _ in conflicts
    ):
        return ContradictionResult(
            True, conflict_ids, "QUARANTINED", f"quarantined_candidate_blocked:{primary_reason}"
        )
    if quarantine_on_conflict:
        return ContradictionResult(True, conflict_ids, "QUARANTINED", primary_reason)

    upserted_keys: set[str] = set()
    for existing, _ in conflicts:
        target_key = existing.entity_key
        if target_key in upserted_keys:
            continue
        upserted_keys.add(target_key)
        fact_id = candidate.fact_id if target_key == candidate.entity_key else uuid.uuid4().hex
        await store.upsert(
            MemoryFact(
                fact_id=fact_id,
                namespace=ns,
                entity_key=target_key,
                value_text=candidate.value_text,
                source_kind=candidate.source_kind,
                provenance_ref=candidate.provenance_ref,
                trust_level=candidate.trust_level,
                valid_from_ms=max(candidate.valid_from_ms, existing.valid_from_ms + 1),
                tx_from_ms=max(candidate.tx_from_ms, existing.tx_from_ms),
                confidence=candidate.confidence,
            )
        )
    return ContradictionResult(True, conflict_ids, "SUPERSEDED", primary_reason)

"""Lightweight tokenizer and Reciprocal Rank Fusion (RRF) helpers for Qdrant hybrid search."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# Compact English stopword list; numbers, acronyms, gene names, and statistical terms are kept.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "over",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "too",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_STOPWORDS = STOPWORDS


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer that keeps tokens like ``p<0.05`` parts, ``covid-19``, ``1.5``."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        # Also index hyphen/dot sub-parts so "covid-19" matches "covid" and "19".
        if "-" in raw or "." in raw:
            tokens.extend(
                part for part in re.split(r"[.\-]", raw) if part and part not in _STOPWORDS
            )
    return tokens


def tokenize_detailed(text: str) -> dict[str, Any]:
    """Return full tokenization breakdown (raw matches, removed stopwords, sub-tokens, final tokens)."""
    raw_matches = _TOKEN_RE.findall(text.lower())
    removed_stopwords: list[str] = []
    sub_tokens: list[str] = []
    tokens: list[str] = []
    for raw in raw_matches:
        if raw in _STOPWORDS:
            removed_stopwords.append(raw)
            continue
        tokens.append(raw)
        if "-" in raw or "." in raw:
            for part in re.split(r"[.\-]", raw):
                if not part:
                    continue
                if part in _STOPWORDS:
                    removed_stopwords.append(part)
                else:
                    sub_tokens.append(part)
                    tokens.append(part)
    return {
        "raw_token_count": len(raw_matches),
        "tokens": tokens,
        "unique_tokens": list(dict.fromkeys(tokens)),
        "removed_stopwords": removed_stopwords,
        "expanded_sub_tokens": sub_tokens,
    }


@dataclass(slots=True)
class LexicalDocument:
    """A passage hit returned by sparse lexical search, sharing its key with the dense store."""

    key: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse ranked key lists with RRF: ``score(d) = sum(1 / (k + rank))`` (rank is 1-based)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return fused

"""Lightweight Okapi BM25 lexical index for hybrid (BM25 + vector) paper retrieval.

The corpus is the exact same set of passages that are embedded into
``DynamoDBMemoryStore``; documents are identified by the same storage key
(``memory/<store>/<sha256(content)[:32]>``) so lexical and semantic hits can be
deduplicated and fused before the second-stage reranker merges them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# Compact English stopword list; numbers, acronyms, gene names, and statistical terms are kept.
_STOPWORDS = frozenset(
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


@dataclass
class LexicalDocument:
    """A passage indexed for BM25, sharing its key with the DynamoDBMemoryStore vector entry."""

    key: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BM25Index:
    """In-memory Okapi BM25 (k1/b parametrized) over :class:`LexicalDocument` passages."""

    def __init__(
        self, documents: list[LexicalDocument], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.documents = documents
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            tf = Counter(tokenize(doc.content))
            self._term_freqs.append(tf)
            self._doc_lens.append(sum(tf.values()))
            doc_freq.update(tf.keys())
        n_docs = len(documents)
        self._avg_len = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        # BM25+ style non-negative IDF.
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def __len__(self) -> int:
        return len(self.documents)

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_paper_ids: set[str] | None = None,
    ) -> list[tuple[LexicalDocument, float]]:
        """Return the ``top_k`` documents with a positive BM25 score, best first."""
        query_terms = [t for t in dict.fromkeys(tokenize(query)) if t in self._idf]
        if not query_terms or not self.documents:
            return []
        scored: list[tuple[int, float]] = []
        avg_len = self._avg_len or 1.0
        for idx, tf in enumerate(self._term_freqs):
            if allowed_paper_ids is not None:
                pid = (self.documents[idx].metadata or {}).get("paper_id")
                if pid not in allowed_paper_ids:
                    continue
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * self._doc_lens[idx] / avg_len)
            for term in query_terms:
                freq = tf.get(term)
                if freq:
                    score += self._idf[term] * (freq * (self.k1 + 1.0)) / (freq + norm)
            if score > 0.0:
                scored.append((idx, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [(self.documents[idx], score) for idx, score in scored[: max(1, top_k)]]


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse ranked key lists with RRF: ``score(d) = sum(1 / (k + rank))`` (rank is 1-based)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return fused

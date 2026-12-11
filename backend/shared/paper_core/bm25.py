"""Inverted-index Okapi BM25 lexical retriever for hybrid (BM25 + vector) paper search.

Upgraded from brute-force O(N) scanning to a postings-list inverted index with incremental
updates and pre-filtering so lexical lookups run in sub-millisecond to low-millisecond time
even across tens of thousands of passages.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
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
    """A passage indexed for BM25, sharing its key with the vector store entry."""

    key: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BM25Index:
    """Inverted-index Okapi BM25+ over :class:`LexicalDocument` passages.

    Only visits documents that contain at least one query term (``O(sum(df(t)))`` instead of
    ``O(N)``), and uses ``heapq.nlargest`` for top-k extraction.
    """

    def __init__(
        self, documents: list[LexicalDocument], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.documents: list[LexicalDocument] = []
        self._doc_lens: list[int] = []
        self._paper_ids: list[str | None] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._active_count = 0
        self._total_len = 0
        self._avg_len = 0.0
        self._idf: dict[str, float] = {}
        self._deleted: set[int] = set()
        if documents:
            self.add_documents(documents)

    def _recompute_stats(self) -> None:
        n_docs = self._active_count
        self._avg_len = (self._total_len / n_docs) if n_docs > 0 else 0.0
        if not self._deleted:
            self._idf = {
                term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
                for term, plist in self._postings.items()
                if plist
            }
        else:
            idf: dict[str, float] = {}
            for term, plist in self._postings.items():
                df = sum(1 for doc_idx, _ in plist if doc_idx not in self._deleted)
                if df > 0:
                    idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            self._idf = idf

    def add_documents(self, docs: list[LexicalDocument]) -> None:
        """Incrementally append passages to the inverted index without a full rebuild."""
        for doc in docs:
            idx = len(self.documents)
            self.documents.append(doc)
            tf = Counter(tokenize(doc.content))
            doc_len = sum(tf.values())
            self._doc_lens.append(doc_len)
            self._paper_ids.append(
                str(doc.metadata["paper_id"])
                if isinstance(doc.metadata, dict) and doc.metadata.get("paper_id") is not None
                else None
            )
            self._active_count += 1
            self._total_len += doc_len
            for term, freq in tf.items():
                self._postings[term].append((idx, freq))
        self._recompute_stats()

    def remove_paper(self, paper_id: str) -> int:
        """Tombstone all passages belonging to ``paper_id`` without rebuilding postings."""
        removed = 0
        for idx, pid in enumerate(self._paper_ids):
            if pid == paper_id and idx not in self._deleted:
                self._deleted.add(idx)
                self._active_count -= 1
                self._total_len -= self._doc_lens[idx]
                removed += 1
        if removed:
            self._recompute_stats()
        return removed

    def __len__(self) -> int:
        return self._active_count

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_paper_ids: set[str] | None = None,
        excluded_paper_ids: set[str] | None = None,
    ) -> list[tuple[LexicalDocument, float]]:
        """Return the ``top_k`` documents with a positive BM25 score, best first."""
        query_terms = [t for t in dict.fromkeys(tokenize(query)) if t in self._idf]
        if not query_terms or self._active_count <= 0:
            return []

        avg_len = self._avg_len or 1.0
        k1 = self.k1
        b = self.b
        k1_plus_1 = k1 + 1.0
        one_minus_b = 1.0 - b
        b_over_avg = b / avg_len
        deleted = self._deleted
        paper_ids = self._paper_ids
        doc_lens = self._doc_lens

        scores: dict[int, float] = {}
        for term in query_terms:
            idf = self._idf[term]
            for doc_idx, freq in self._postings.get(term, ()):
                if deleted and doc_idx in deleted:
                    continue
                if allowed_paper_ids is not None and paper_ids[doc_idx] not in allowed_paper_ids:
                    continue
                if excluded_paper_ids is not None and paper_ids[doc_idx] in excluded_paper_ids:
                    continue
                norm = k1 * (one_minus_b + b_over_avg * doc_lens[doc_idx])
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (freq * k1_plus_1) / (freq + norm)

        if not scores:
            return []

        k = max(1, int(top_k))
        if len(scores) <= k:
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        else:
            ranked = heapq.nlargest(k, scores.items(), key=lambda item: item[1])
        return [(self.documents[idx], score) for idx, score in ranked]


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse ranked key lists with RRF: ``score(d) = sum(1 / (k + rank))`` (rank is 1-based)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return fused

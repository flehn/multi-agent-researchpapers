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
        self._key_to_idx: dict[str, int] = {}
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._doc_freq: Counter[str] = Counter()
        self._corpus_tf: Counter[str] = Counter()
        self._term_papers: dict[str, set[str]] = {}
        for idx, doc in enumerate(documents):
            self._key_to_idx[doc.key] = idx
            tf = Counter(tokenize(doc.content))
            self._term_freqs.append(tf)
            self._doc_lens.append(sum(tf.values()))
            self._doc_freq.update(tf.keys())
            self._corpus_tf.update(tf)
            pid = str((doc.metadata or {}).get("paper_id") or "")
            if pid:
                for term in tf:
                    self._term_papers.setdefault(term, set()).add(pid)
        n_docs = len(documents)
        self._avg_len = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        # BM25+ style non-negative IDF.
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freq.items()
        }

    def __len__(self) -> int:
        return len(self.documents)

    def analyze_query(self, query: str) -> dict[str, Any]:
        """Inspect how BM25 tokenizes and weights a query against the current corpus."""
        details = tokenize_detailed(query)
        unique_tokens: list[str] = details["unique_tokens"]
        matched_terms: list[dict[str, Any]] = []
        oov_terms: list[str] = []
        for term in unique_tokens:
            if term in self._idf:
                matched_terms.append(
                    {
                        "term": term,
                        "df": self._doc_freq[term],
                        "corpus_tf": self._corpus_tf[term],
                        "idf": round(self._idf[term], 4),
                    }
                )
            else:
                oov_terms.append(term)
        return {
            "raw_query": query,
            "tokens": details["tokens"],
            "unique_tokens": unique_tokens,
            "removed_stopwords": details["removed_stopwords"],
            "expanded_sub_tokens": details["expanded_sub_tokens"],
            "matched_terms": matched_terms,
            "oov_terms": oov_terms,
        }

    def search_explained(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_paper_ids: set[str] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]]]:
        """Return query analysis plus ``top_k`` hits with per-term BM25 score contributions."""
        query_analysis = self.analyze_query(query)
        query_terms = [item["term"] for item in query_analysis["matched_terms"]]
        if not query_terms or not self.documents:
            return query_analysis, []

        scored: list[tuple[int, float, dict[str, Any]]] = []
        avg_len = self._avg_len or 1.0
        for idx, tf in enumerate(self._term_freqs):
            if allowed_paper_ids is not None:
                pid = (self.documents[idx].metadata or {}).get("paper_id")
                if pid not in allowed_paper_ids:
                    continue
            score = 0.0
            doc_len = self._doc_lens[idx]
            norm = self.k1 * (1.0 - self.b + self.b * doc_len / avg_len)
            term_breakdown: list[dict[str, Any]] = []
            for term in query_terms:
                freq = tf.get(term)
                if freq:
                    idf = self._idf[term]
                    contrib = idf * (freq * (self.k1 + 1.0)) / (freq + norm)
                    score += contrib
                    term_breakdown.append(
                        {
                            "term": term,
                            "tf": freq,
                            "df": self._doc_freq[term],
                            "idf": round(idf, 4),
                            "score": round(contrib, 6),
                        }
                    )
            if score > 0.0:
                term_breakdown.sort(key=lambda item: item["score"], reverse=True)
                scored.append(
                    (
                        idx,
                        score,
                        {
                            "doc_len": doc_len,
                            "avg_doc_len": round(self._avg_len, 2),
                            "length_norm": round(norm, 4),
                            "matched_terms": term_breakdown,
                        },
                    )
                )
        scored.sort(key=lambda item: item[1], reverse=True)
        return query_analysis, [
            (self.documents[idx], score, explanation) for idx, score, explanation in scored[: max(1, top_k)]
        ]

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        allowed_paper_ids: set[str] | None = None,
    ) -> list[tuple[LexicalDocument, float]]:
        """Return the ``top_k`` documents with a positive BM25 score, best first."""
        _, explained = self.search_explained(query, top_k=top_k, allowed_paper_ids=allowed_paper_ids)
        return [(doc, score) for doc, score, _ in explained]

    def inspect_document(self, key: str, *, top_terms_limit: int = 25) -> dict[str, Any] | None:
        """Return BM25 indexing diagnostics for a single indexed passage key."""
        idx = self._key_to_idx.get(key)
        if idx is None:
            return None
        doc = self.documents[idx]
        tf = self._term_freqs[idx]
        doc_len = self._doc_lens[idx]
        avg_len = self._avg_len or 1.0
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / avg_len)
        details = tokenize_detailed(doc.content)
        ranked_terms: list[dict[str, Any]] = []
        for term, freq in tf.items():
            idf = self._idf.get(term, 0.0)
            bm25_weight = idf * (freq * (self.k1 + 1.0)) / (freq + norm) if (freq + norm) > 0 else 0.0
            ranked_terms.append(
                {
                    "term": term,
                    "tf": freq,
                    "df": self._doc_freq.get(term, 0),
                    "idf": round(idf, 4),
                    "bm25_weight": round(bm25_weight, 4),
                }
            )
        ranked_terms.sort(key=lambda item: (item["bm25_weight"], item["tf"]), reverse=True)
        return {
            "doc_len": doc_len,
            "unique_terms": len(tf),
            "avg_doc_len": round(self._avg_len, 2),
            "length_ratio": round(doc_len / avg_len, 3) if self._avg_len > 0 else 0.0,
            "length_norm": round(norm, 4),
            "raw_token_count": details["raw_token_count"],
            "removed_stopwords_count": len(details["removed_stopwords"]),
            "expanded_sub_tokens_count": len(details["expanded_sub_tokens"]),
            "top_terms": ranked_terms[:top_terms_limit],
            "tokens_preview": details["tokens"][:80],
        }

    def inspect_index(self, *, top_terms_limit: int = 100) -> dict[str, Any]:
        """Return BM25 parameters, corpus statistics, and top vocabulary terms."""
        n_docs = len(self.documents)
        total_tokens = sum(self._doc_lens)
        top_terms: list[dict[str, Any]] = []
        for term, corpus_tf in self._corpus_tf.most_common(top_terms_limit):
            df = self._doc_freq[term]
            top_terms.append(
                {
                    "term": term,
                    "df": df,
                    "doc_pct": round((df / n_docs) * 100, 1) if n_docs else 0.0,
                    "corpus_tf": corpus_tf,
                    "idf": round(self._idf.get(term, 0.0), 4),
                    "paper_ids": sorted(self._term_papers.get(term, set()))[:10],
                }
            )
        return {
            "algorithm": "Okapi BM25 (BM25+ non-negative IDF)",
            "parameters": {
                "k1": self.k1,
                "b": self.b,
                "idf_formula": "ln(1 + (N - df + 0.5) / (df + 0.5))",
                "score_formula": "sum(IDF(t) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * |D| / avgdl)))",
                "tokenizer_regex": _TOKEN_RE.pattern,
                "sub_token_splitting": "Hyphen/dot compounds also emit sub-parts (e.g. 'covid-19' -> 'covid-19', 'covid', '19')",
                "stopword_count": len(_STOPWORDS),
                "stopwords_sample": sorted(_STOPWORDS)[:30],
            },
            "corpus_stats": {
                "doc_count": n_docs,
                "vocab_size": len(self._doc_freq),
                "total_tokens": total_tokens,
                "avg_doc_len": round(self._avg_len, 2),
                "min_doc_len": min(self._doc_lens) if self._doc_lens else 0,
                "max_doc_len": max(self._doc_lens) if self._doc_lens else 0,
            },
            "top_terms": top_terms,
        }


def reciprocal_rank_fusion(rankings: list[list[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse ranked key lists with RRF: ``score(d) = sum(1 / (k + rank))`` (rank is 1-based)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return fused

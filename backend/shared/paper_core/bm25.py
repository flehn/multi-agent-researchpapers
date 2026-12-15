"""Inverted-index Okapi BM25 lexical retriever for hybrid (BM25 + vector) paper search.

Upgraded from brute-force O(N) scanning to a postings-list inverted index with incremental
updates and pre-filtering so lexical lookups run in sub-millisecond to low-millisecond time
even across tens of thousands of passages.
"""

from __future__ import annotations

import heapq
import math
import re
import sys
from array import array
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


@dataclass(slots=True)
class LexicalDocument:
    """A passage indexed for BM25, sharing its key with the vector store entry."""

    key: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BM25Index:
    """Memory-compact inverted-index Okapi BM25+ over :class:`LexicalDocument` passages.

    Only visits documents that contain at least one query term (``O(sum(df(t)))`` instead of
    ``O(N)``), uses ``heapq.nlargest`` for top-k extraction, stores postings in C ``array('I')``
    buffers (8 bytes/posting vs. ~112 bytes for Python tuples), and computes rare per-document /
    top-term diagnostics on demand so tens of thousands of chunks fit comfortably inside
    low-memory containers.
    """

    def __init__(
        self, documents: list[LexicalDocument], *, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.documents: list[LexicalDocument] = []
        self._key_to_idx: dict[str, int] = {}
        self._doc_lens: array[int] = array("I")
        self._paper_ids: list[str | None] = []
        self._postings_doc: dict[str, array[int]] = {}
        self._postings_tf: dict[str, array[int]] = {}
        self._doc_freq: Counter[str] = Counter()
        self._corpus_tf: Counter[str] = Counter()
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
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freq.items()
            if df > 0
        }

    def add_documents(self, docs: list[LexicalDocument]) -> None:
        """Incrementally append passages to the inverted index without a full rebuild."""
        intern = sys.intern
        postings_doc = self._postings_doc
        postings_tf = self._postings_tf
        doc_freq = self._doc_freq
        corpus_tf = self._corpus_tf
        doc_lens = self._doc_lens
        paper_ids = self._paper_ids
        key_to_idx = self._key_to_idx
        documents = self.documents

        for doc in docs:
            idx = len(documents)
            documents.append(doc)
            key_to_idx[doc.key] = idx
            tf = Counter(tokenize(doc.content))
            doc_len = sum(tf.values())
            doc_lens.append(doc_len)
            pid = (
                intern(str(doc.metadata["paper_id"]))
                if isinstance(doc.metadata, dict) and doc.metadata.get("paper_id") is not None
                else None
            )
            paper_ids.append(pid)
            self._active_count += 1
            self._total_len += doc_len
            for raw_term, freq in tf.items():
                term = intern(raw_term)
                doc_freq[term] = doc_freq.get(term, 0) + 1
                corpus_tf[term] = corpus_tf.get(term, 0) + freq
                p_doc = postings_doc.get(term)
                if p_doc is None:
                    postings_doc[term] = array("I", (idx,))
                    postings_tf[term] = array("I", (freq,))
                else:
                    p_doc.append(idx)
                    postings_tf[term].append(freq)
        self._recompute_stats()

    def remove_paper(self, paper_id: str, *, chunk_type: str | None = None) -> int:
        """Tombstone passages belonging to ``paper_id`` (optionally scoped to ``chunk_type``)."""
        removed = 0
        for idx, pid in enumerate(self._paper_ids):
            if pid != paper_id or idx in self._deleted:
                continue
            if chunk_type is not None:
                doc_meta = self.documents[idx].metadata
                doc_type = doc_meta.get("chunk_type") if isinstance(doc_meta, dict) else None
                if doc_type != chunk_type:
                    continue
            self._deleted.add(idx)
            self._active_count -= 1
            self._total_len -= int(self._doc_lens[idx])
            tf = Counter(tokenize(self.documents[idx].content))
            for term, freq in tf.items():
                new_df = max(0, self._doc_freq.get(term, 0) - 1)
                if new_df == 0:
                    self._doc_freq.pop(term, None)
                else:
                    self._doc_freq[term] = new_df
                new_ctf = max(0, self._corpus_tf.get(term, 0) - freq)
                if new_ctf == 0:
                    self._corpus_tf.pop(term, None)
                else:
                    self._corpus_tf[term] = new_ctf
            removed += 1
        if removed:
            self._recompute_stats()
        return removed

    def active_documents(self) -> list[LexicalDocument]:
        """Return all non-tombstoned documents in insertion order."""
        if not self._deleted:
            return list(self.documents)
        return [doc for idx, doc in enumerate(self.documents) if idx not in self._deleted]

    def __len__(self) -> int:
        return self._active_count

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
                        "df": self._doc_freq.get(term, 0),
                        "corpus_tf": self._corpus_tf.get(term, 0),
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
        excluded_paper_ids: set[str] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]]]:
        """Return query analysis plus ``top_k`` hits with per-term BM25 score contributions."""
        query_analysis = self.analyze_query(query)
        query_terms = [item["term"] for item in query_analysis["matched_terms"]]
        if not query_terms or self._active_count <= 0:
            return query_analysis, []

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
        breakdowns: dict[int, list[dict[str, Any]]] = {}
        for term in query_terms:
            p_doc = self._postings_doc.get(term)
            if p_doc is None:
                continue
            p_tf = self._postings_tf[term]
            idf = self._idf[term]
            df = self._doc_freq.get(term, 0)
            idf_round = round(idf, 4)
            for doc_idx, freq in zip(p_doc, p_tf, strict=False):
                if deleted and doc_idx in deleted:
                    continue
                pid = paper_ids[doc_idx]
                if allowed_paper_ids is not None and pid not in allowed_paper_ids:
                    continue
                if excluded_paper_ids is not None and pid in excluded_paper_ids:
                    continue
                norm = k1 * (one_minus_b + b_over_avg * doc_lens[doc_idx])
                contrib = idf * (freq * k1_plus_1) / (freq + norm)
                if contrib <= 0.0:
                    continue
                scores[doc_idx] = scores.get(doc_idx, 0.0) + contrib
                bd = breakdowns.get(doc_idx)
                entry = {
                    "term": term,
                    "tf": int(freq),
                    "df": df,
                    "idf": idf_round,
                    "score": round(contrib, 6),
                }
                if bd is None:
                    breakdowns[doc_idx] = [entry]
                else:
                    bd.append(entry)

        if not scores:
            return query_analysis, []

        k = max(1, int(top_k))
        if len(scores) <= k:
            ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        else:
            ranked = heapq.nlargest(k, scores.items(), key=lambda item: item[1])

        avg_len_round = round(self._avg_len, 2)
        results: list[tuple[LexicalDocument, float, dict[str, Any]]] = []
        for idx, score in ranked:
            doc_len = int(doc_lens[idx])
            norm = k1 * (one_minus_b + b_over_avg * doc_len)
            term_breakdown = breakdowns.get(idx, [])
            term_breakdown.sort(key=lambda item: item["score"], reverse=True)
            results.append(
                (
                    self.documents[idx],
                    score,
                    {
                        "doc_len": doc_len,
                        "avg_doc_len": avg_len_round,
                        "length_norm": round(norm, 4),
                        "matched_terms": term_breakdown,
                    },
                )
            )
        return query_analysis, results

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
            p_doc = self._postings_doc.get(term)
            if p_doc is None:
                continue
            p_tf = self._postings_tf[term]
            idf = self._idf[term]
            for doc_idx, freq in zip(p_doc, p_tf, strict=False):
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

    def inspect_document(self, key: str, *, top_terms_limit: int = 25) -> dict[str, Any] | None:
        """Return BM25 indexing diagnostics for a single indexed passage key (computed on-demand)."""
        idx = self._key_to_idx.get(key)
        if idx is None or idx in self._deleted:
            return None
        doc = self.documents[idx]
        doc_len = int(self._doc_lens[idx])
        avg_len = self._avg_len or 1.0
        norm = self.k1 * (1.0 - self.b + self.b * doc_len / avg_len)
        details = tokenize_detailed(doc.content)
        tf = Counter(details["tokens"])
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
        n_docs = self._active_count
        if not self._deleted:
            total_tokens = self._total_len
            min_len = int(min(self._doc_lens)) if self._doc_lens else 0
            max_len = int(max(self._doc_lens)) if self._doc_lens else 0
        else:
            active_lens = [
                int(length) for idx, length in enumerate(self._doc_lens) if idx not in self._deleted
            ]
            total_tokens = sum(active_lens)
            min_len = min(active_lens) if active_lens else 0
            max_len = max(active_lens) if active_lens else 0
        top_terms: list[dict[str, Any]] = []
        for term, corpus_tf in self._corpus_tf.most_common(top_terms_limit):
            df = self._doc_freq.get(term, 0)
            if df <= 0:
                continue
            p_doc = self._postings_doc.get(term)
            term_pids: set[str] = set()
            if p_doc is not None:
                for doc_idx in p_doc:
                    if self._deleted and doc_idx in self._deleted:
                        continue
                    pid = self._paper_ids[doc_idx]
                    if pid:
                        term_pids.add(pid)
                        if len(term_pids) >= 32:
                            break
            top_terms.append(
                {
                    "term": term,
                    "df": df,
                    "doc_pct": round((df / n_docs) * 100, 1) if n_docs else 0.0,
                    "corpus_tf": corpus_tf,
                    "idf": round(self._idf.get(term, 0.0), 4),
                    "paper_ids": sorted(term_pids)[:10],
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
                "min_doc_len": min_len,
                "max_doc_len": max_len,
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

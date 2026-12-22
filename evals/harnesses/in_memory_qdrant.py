"""Offline test/eval-only in-memory Qdrant hybrid search simulator.

Strictly for ``evals/`` and ``backend/tests/`` (never imported by runtime code).
Uses the production ``paper_core.search_engine.text_to_sparse_vector`` tokenizer + blake2b
hashing, server-side IDF weighting, cosine dense scoring, and native metadata pre-filtering
to exercise the exact Qdrant hybrid retrieval pipeline offline with zero network calls.
"""

from __future__ import annotations

import heapq
import math
import time
from collections import defaultdict
from typing import Any

from paper_core.bm25 import tokenize_detailed
from paper_core.search_engine import SearchChunk, SearchHit, text_to_sparse_vector


def _dot_cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=False):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    return dot / denom if denom > 0.0 else 0.0


class InMemoryQdrantHybridEngine:
    """Fast in-memory Qdrant dense + IDF-sparse inverted index for offline evals and tests."""

    backend_name: str = "qdrant"

    def __init__(self, *, collection_name: str = "paper_chunks") -> None:
        self.collection_name = collection_name
        self.index_name = collection_name
        self._chunks: list[SearchChunk] = []
        self._key_to_idx: dict[str, int] = {}
        self._deleted: set[int] = set()
        self._postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
        self._df: dict[int, int] = defaultdict(int)
        self._active_count: int = 0

    def _matches_filter(
        self,
        chunk: SearchChunk,
        *,
        allowed_set: set[str] | None,
        excluded_set: set[str] | None,
        tenant_id: str | None,
    ) -> bool:
        if tenant_id:
            item_tenant = str(chunk.metadata.get("tenant_id") or "")
            if item_tenant and item_tenant != tenant_id:
                return False
        if allowed_set is not None and chunk.paper_id not in allowed_set:
            return False
        return not (excluded_set is not None and chunk.paper_id in excluded_set)

    async def upsert_chunks(self, chunks: list[SearchChunk]) -> None:
        self.upsert_chunks_sync(chunks)

    def upsert_chunks_sync(self, chunks: list[SearchChunk]) -> None:
        for chunk in chunks:
            old_idx = self._key_to_idx.get(chunk.key)
            if old_idx is not None and old_idx not in self._deleted:
                self._deleted.add(old_idx)
                self._active_count -= 1
            idx = len(self._chunks)
            self._chunks.append(chunk)
            self._key_to_idx[chunk.key] = idx
            self._active_count += 1
            title = str(chunk.metadata.get("title") or "")
            sparse_text = f"{title} {chunk.content}".strip() if title else chunk.content
            sparse = text_to_sparse_vector(sparse_text)
            for b_idx, tf in zip(sparse["indices"], sparse["values"], strict=True):
                self._postings[b_idx].append((idx, tf))
                self._df[b_idx] += 1

    async def delete_paper(self, paper_id: str) -> None:
        for idx, chunk in enumerate(self._chunks):
            if idx not in self._deleted and chunk.paper_id == paper_id:
                self._deleted.add(idx)
                self._active_count -= 1

    async def delete_keys(self, keys: list[str]) -> None:
        for key in keys:
            idx = self._key_to_idx.get(key)
            if idx is not None and idx not in self._deleted:
                self._deleted.add(idx)
                self._active_count -= 1

    async def search_vector(
        self,
        *,
        query_vector: list[float],
        top_k: int = 20,
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        chunk_types: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        t0 = time.perf_counter()
        allowed_set = set(allowed_paper_ids) if allowed_paper_ids else None
        excluded_set = set(excluded_paper_ids) if excluded_paper_ids else None
        scored: list[tuple[float, int]] = []
        for idx, chunk in enumerate(self._chunks):
            if idx in self._deleted:
                continue
            if chunk_types and chunk.metadata.get("chunk_type") not in chunk_types:
                continue
            if not self._matches_filter(
                chunk, allowed_set=allowed_set, excluded_set=excluded_set, tenant_id=tenant_id
            ):
                continue
            sim = _dot_cosine(query_vector, chunk.vector)
            scored.append((sim, idx))
        top = heapq.nlargest(top_k, scored, key=lambda pair: pair[0])
        hits = [
            SearchHit(
                key=self._chunks[idx].key,
                content=self._chunks[idx].content,
                metadata=dict(self._chunks[idx].metadata),
                score=score,
                retrieval_sources=["vector"],
            )
            for score, idx in top
        ]
        return hits, round((time.perf_counter() - t0) * 1000.0, 2)

    def search_sparse_sync(
        self,
        *,
        query: str,
        top_k: int = 20,
        allowed_paper_ids: list[str] | set[str] | None = None,
        excluded_paper_ids: list[str] | set[str] | None = None,
        chunk_types: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        t0 = time.perf_counter()
        sparse = text_to_sparse_vector(query)
        q_indices = sparse["indices"]
        q_values = sparse["values"]
        if not q_indices or self._active_count <= 0:
            return [], round((time.perf_counter() - t0) * 1000.0, 2)
        allowed_set = set(allowed_paper_ids) if allowed_paper_ids else None
        excluded_set = set(excluded_paper_ids) if excluded_paper_ids else None
        n_docs = max(1, self._active_count)
        scores: dict[int, float] = {}
        chunks = self._chunks
        deleted = self._deleted
        postings = self._postings
        df_map = self._df

        for b_idx, q_tf in zip(q_indices, q_values, strict=True):
            plist = postings.get(b_idx)
            if not plist:
                continue
            df = df_map.get(b_idx, 1)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            weight = idf * q_tf
            for doc_idx, d_tf in plist:
                if doc_idx in deleted:
                    continue
                if chunk_types and chunks[doc_idx].metadata.get("chunk_type") not in chunk_types:
                    continue
                if allowed_set is not None and chunks[doc_idx].paper_id not in allowed_set:
                    continue
                if excluded_set is not None and chunks[doc_idx].paper_id in excluded_set:
                    continue
                if tenant_id:
                    item_tenant = str(chunks[doc_idx].metadata.get("tenant_id") or "")
                    if item_tenant and item_tenant != tenant_id:
                        continue
                scores[doc_idx] = scores.get(doc_idx, 0.0) + weight * d_tf

        top = heapq.nlargest(top_k, scores.items(), key=lambda pair: pair[1])
        hits = [
            SearchHit(
                key=chunks[idx].key,
                content=chunks[idx].content,
                metadata=dict(chunks[idx].metadata),
                score=score,
                retrieval_sources=["bm25"],
            )
            for idx, score in top
        ]
        return hits, round((time.perf_counter() - t0) * 1000.0, 2)

    async def search_bm25(
        self,
        *,
        query: str,
        top_k: int = 20,
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        chunk_types: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        return self.search_sparse_sync(
            query=query,
            top_k=top_k,
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            chunk_types=chunk_types,
            tenant_id=tenant_id,
        )

    async def search(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        top_k: int = 20,
        mode: str = "hybrid",
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        chunk_types: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        if mode == "keyword" or query_vector is None:
            return await self.search_bm25(
                query=query,
                top_k=top_k,
                allowed_paper_ids=allowed_paper_ids,
                excluded_paper_ids=excluded_paper_ids,
                chunk_types=chunk_types,
                tenant_id=tenant_id,
            )
        return await self.search_vector(
            query_vector=query_vector,
            top_k=top_k,
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            chunk_types=chunk_types,
            tenant_id=tenant_id,
        )

    async def paper_chunk_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for idx, chunk in enumerate(self._chunks):
            if idx not in self._deleted:
                counts[chunk.paper_id] = counts.get(chunk.paper_id, 0) + 1
        return counts

    async def list_chunks(
        self,
        *,
        paper_id: str | None = None,
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], int]:
        rows: list[dict[str, Any]] = []
        total = 0
        for idx, chunk in enumerate(self._chunks):
            if idx in self._deleted:
                continue
            if paper_id and chunk.paper_id != paper_id:
                continue
            total += 1
            if len(rows) < limit:
                rows.append(
                    {
                        "key": chunk.key,
                        "paper_id": chunk.paper_id,
                        "content": chunk.content,
                        "metadata": dict(chunk.metadata),
                        "vector_dimensions": len(chunk.vector),
                    }
                )
        return rows, total

    async def index_stats(self) -> dict[str, Any]:
        return {
            "backend": "qdrant",
            "index_name": self.collection_name,
            "index_exists": True,
            "doc_count": self._active_count,
            "deleted_count": len(self._deleted),
            "store_size_bytes": 0,
            "quantization": "int8",
        }

    async def analyze_query(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        details = tokenize_detailed(text)
        sparse = text_to_sparse_vector(text)
        return {
            "raw_query": text,
            "backend": "qdrant",
            "analyzer": "paper_core.bm25.tokenize_detailed -> blake2b_sparse",
            "raw_token_count": details["raw_token_count"],
            "tokens": details["tokens"],
            "unique_tokens": details["unique_tokens"],
            "removed_stopwords": details["removed_stopwords"],
            "expanded_sub_tokens": details["expanded_sub_tokens"],
            "sparse_bucket_count": len(sparse["indices"]),
            "matched_terms": [],
            "oov_terms": [],
            "corpus_doc_count": self._active_count,
            "load_ms": 0.0,
            "analyze_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

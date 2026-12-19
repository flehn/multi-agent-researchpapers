"""Pluggable sub-100ms hybrid search engine adapters (Qdrant & Amazon OpenSearch) + telemetry.

Designed for 100,000–500,000+ research papers (millions of chunks) with:
- Single-RPC in-VPC hybrid dense (HNSW INT8) + sparse/BM25 retrieval.
- Native server-side payload pre-filtering on ``tenant_id`` and ``paper_id`` (``allowed`` /
  ``excluded``), eliminating post-filter recall collapse at scale.
- Persistent HTTP keep-alive connection pooling (no per-request TCP/TLS handshake).
- Stage-level latency telemetry (embed, dense, sparse, fuse, rerank, total).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from paper_core.bm25 import reciprocal_rank_fusion, tokenize, tokenize_detailed
from paper_core.secrets import resolve_api_key

logger = logging.getLogger(__name__)

SPARSE_HASH_SPACE = 1 << 20  # 1,048,576 hashed sparse vocabulary buckets for Qdrant sparse vectors
DEFAULT_OPENSEARCH_INDEX = "paper_chunks"
DEFAULT_OPENSEARCH_HYBRID_PIPELINE = "paper-qa-hybrid-rrf"
OPENSEARCH_BULK_BATCH_SIZE = 100


@dataclass(slots=True)
class RetrievalTelemetry:
    """Stage-level timing and diagnostic metrics captured on every retrieval call."""

    backend: str = "dynamodb"
    mode: str = "hybrid"
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fuse_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0
    embed_cache_hit: bool = False
    rerank_skipped: bool = False
    rerank_skip_reason: str = ""
    rerank_model: str = ""
    rerank_active_model: str = ""
    rerank_fallback_used: bool = False
    rerank_fallback_reason: str = ""
    candidate_count: int = 0
    result_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "mode": self.mode,
            "embed_ms": round(self.embed_ms, 2),
            "dense_ms": round(self.dense_ms, 2),
            "sparse_ms": round(self.sparse_ms, 2),
            "fuse_ms": round(self.fuse_ms, 2),
            "rerank_ms": round(self.rerank_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "embed_cache_hit": self.embed_cache_hit,
            "rerank_skipped": self.rerank_skipped,
            "rerank_skip_reason": self.rerank_skip_reason,
            "rerank_model": self.rerank_model,
            "rerank_active_model": self.rerank_active_model,
            "rerank_fallback_used": self.rerank_fallback_used,
            "rerank_fallback_reason": self.rerank_fallback_reason,
            "candidate_count": self.candidate_count,
            "result_count": self.result_count,
        }


@dataclass(slots=True)
class SearchChunk:
    """Single indexed chunk/profile document for hybrid search engines."""

    key: str
    paper_id: str
    content: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    """Single ranked hit returned by a :class:`HybridSearchEngine`."""

    key: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_sources: list[str] = field(default_factory=lambda: ["hybrid"])


class HybridSearchEngine(Protocol):
    """Protocol for production in-VPC hybrid search backends (Qdrant / OpenSearch)."""

    backend_name: str

    async def upsert_chunks(self, chunks: list[SearchChunk]) -> None: ...

    async def delete_paper(self, paper_id: str) -> None: ...

    async def search(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        top_k: int,
        mode: str = "hybrid",
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]: ...


def text_to_sparse_vector(text: str) -> dict[str, list[Any]]:
    """Convert text into a Qdrant-compatible sparse vector ``{"indices": [...], "values": [...]}``.

    Uses sublinear TF weighting (``1 + log(tf)``) over BM25-tokenized terms hashed into a
    1M-bucket space. Combined with Qdrant's ``modifier: "idf"`` sparse index, this executes
    true BM25/TF-IDF lexical scoring server-side in Rust in a few milliseconds.
    """
    counts = Counter(tokenize(text))
    if not counts:
        return {"indices": [], "values": []}
    bucket_weights: dict[int, float] = {}
    for token, tf in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % SPARSE_HASH_SPACE
        weight = 1.0 + math.log(tf)
        bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight
    sorted_items = sorted(bucket_weights.items())
    return {
        "indices": [idx for idx, _ in sorted_items],
        "values": [round(val, 5) for _, val in sorted_items],
    }


def _stable_point_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class QdrantHybridSearchEngine:
    """In-VPC Qdrant hybrid search engine (HNSW INT8 dense + IDF sparse + native pre-filtering).

    Executes dense + sparse prefetch + server-side RRF fusion in a **single** HTTP call to
    ``POST /collections/{collection}/points/query`` (typically 10–30 ms at 100k–500k papers).
    """

    backend_name = "qdrant"

    def __init__(
        self,
        *,
        url: str,
        collection_name: str = DEFAULT_OPENSEARCH_INDEX,
        dimensions: int = 2048,
        api_key: str = "",
        api_key_secret_arn: str = "",
        aws_region: str = "us-east-1",
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
        secrets_client: Any | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.dimensions = int(dimensions)
        self._api_key = api_key.strip()
        self._api_key_secret_arn = api_key_secret_arn.strip()
        self._aws_region = aws_region.strip() or "us-east-1"
        self._secrets_client = secrets_client
        self._cached_api_key: str | None = None
        self._timeout = timeout_seconds
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self._collection_ready = False

    def _resolve_api_key(self) -> str:
        if self._cached_api_key is not None:
            return self._cached_api_key
        resolved, _ = resolve_api_key(
            direct_value=self._api_key,
            env_vars=("SEARCH_ENGINE_API_KEY", "QDRANT_API_KEY"),
            secret_arn=self._api_key_secret_arn,
            json_keys=("qdrant_api_key", "search_engine_api_key", "api_key", "key"),
            aws_region=self._aws_region,
            secrets_client=self._secrets_client,
        )
        self._cached_api_key = resolved
        return resolved

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.url,
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        api_key = self._resolve_api_key()
        if api_key:
            headers["api-key"] = api_key
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any | None = None,
        retry_on_timeout: bool = False,
    ) -> httpx.Response:
        client = self._get_client()
        full_url = f"{self.url}{path}" if path.startswith("/") else f"{self.url}/{path}"
        max_attempts = 2 if retry_on_timeout else 1
        for attempt in range(1, max_attempts + 1):
            try:
                return await client.request(
                    method.upper(),
                    full_url,
                    json=json_body,
                    headers=self._headers(),
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= max_attempts:
                    raise
                logger.warning(
                    "Qdrant %s %s failed (%s); retrying once.",
                    method.upper(),
                    path,
                    type(exc).__name__,
                )
                await asyncio.sleep(0.25)
        raise RuntimeError("Unreachable Qdrant request retry loop.")

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def ensure_collection(self) -> None:
        """Idempotently ensure the Qdrant collection with INT8 HNSW, IDF sparse, and payload indexes."""
        if self._collection_ready:
            return
        client = self._get_client()
        endpoint = f"{self.url}/collections/{self.collection_name}"
        resp = await client.get(endpoint, headers=self._headers())
        if resp.status_code == 404:
            schema = {
                "vectors": {
                    "dense": {
                        "size": self.dimensions,
                        "distance": "Cosine",
                        "on_disk": True,
                    }
                },
                "sparse_vectors": {
                    "lexical": {
                        "modifier": "idf",
                    }
                },
                "quantization_config": {
                    "scalar": {
                        "type": "int8",
                        "quantile": 0.99,
                        "always_ram": True,
                    }
                },
                "hnsw_config": {
                    "m": 16,
                    "ef_construct": 128,
                    "on_disk": False,
                },
                "on_disk_payload": True,
            }
            create_resp = await client.put(endpoint, json=schema, headers=self._headers())
            if create_resp.status_code == 409:
                pass
            else:
                create_resp.raise_for_status()
            for field_name in ("paper_id", "tenant_id", "chunk_type"):
                idx_resp = await client.put(
                    f"{endpoint}/index",
                    json={"field_name": field_name, "field_schema": "keyword"},
                    headers=self._headers(),
                )
                if idx_resp.status_code >= 400:
                    idx_resp.raise_for_status()
        elif resp.status_code >= 400:
            resp.raise_for_status()
        self._collection_ready = True

    async def upsert_chunks(
        self,
        chunks: list[SearchChunk],
        *,
        batch_size: int = 64,
        wait: bool = True,
    ) -> None:
        if not chunks:
            return
        await self.ensure_collection()
        client = self._get_client()
        points = []
        for chunk in chunks:
            payload = dict(chunk.metadata)
            payload.update(
                {
                    "_key": chunk.key,
                    "paper_id": chunk.paper_id,
                    "content": chunk.content,
                }
            )
            sparse = text_to_sparse_vector(chunk.content)
            vectors: dict[str, Any] = {"dense": chunk.vector}
            if sparse["indices"]:
                vectors["lexical"] = sparse
            points.append(
                {
                    "id": _stable_point_uuid(chunk.key),
                    "vector": vectors,
                    "payload": payload,
                }
            )
        size = max(1, int(batch_size))
        wait_param = "true" if wait else "false"
        for i in range(0, len(points), size):
            resp = await client.put(
                f"{self.url}/collections/{self.collection_name}/points?wait={wait_param}",
                json={"points": points[i : i + size]},
                headers=self._headers(),
            )
            resp.raise_for_status()

    async def delete_paper(self, paper_id: str) -> None:
        await self.ensure_collection()
        client = self._get_client()
        resp = await client.post(
            f"{self.url}/collections/{self.collection_name}/points/delete?wait=true",
            json={
                "filter": {
                    "must": [{"key": "paper_id", "match": {"value": paper_id}}],
                }
            },
            headers=self._headers(),
        )
        resp.raise_for_status()

    async def delete_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        await self.ensure_collection()
        client = self._get_client()
        point_ids = [_stable_point_uuid(k) for k in keys if k]
        if not point_ids:
            return
        resp = await client.post(
            f"{self.url}/collections/{self.collection_name}/points/delete?wait=true",
            json={"points": point_ids},
            headers=self._headers(),
        )
        resp.raise_for_status()

    @staticmethod
    def _build_filter(
        *,
        allowed_paper_ids: list[str] | None,
        excluded_paper_ids: list[str] | None,
        tenant_id: str | None,
    ) -> dict[str, Any] | None:
        must: list[dict[str, Any]] = []
        must_not: list[dict[str, Any]] = []
        if tenant_id:
            must.append({"key": "tenant_id", "match": {"value": tenant_id}})
        if allowed_paper_ids:
            must.append({"key": "paper_id", "match": {"any": list(allowed_paper_ids)}})
        if excluded_paper_ids:
            must_not.append({"key": "paper_id", "match": {"any": list(excluded_paper_ids)}})
        if not must and not must_not:
            return None
        flt: dict[str, Any] = {}
        if must:
            flt["must"] = must
        if must_not:
            flt["must_not"] = must_not
        return flt

    async def search(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        top_k: int,
        mode: str = "hybrid",
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        await self.ensure_collection()
        client = self._get_client()
        t0 = time.perf_counter()
        flt = self._build_filter(
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )
        sparse = text_to_sparse_vector(query)
        limit = max(1, int(top_k))
        prefetch_limit = max(limit * 2, 20)

        body: dict[str, Any]
        sources: list[str]
        if mode == "keyword":
            if not sparse["indices"]:
                return [], (time.perf_counter() - t0) * 1000.0
            body = {
                "query": sparse,
                "using": "lexical",
                "limit": limit,
                "with_payload": True,
            }
            sources = ["bm25"]
        elif mode == "semantic" or not sparse["indices"]:
            if query_vector is None:
                return [], (time.perf_counter() - t0) * 1000.0
            body = {
                "query": query_vector,
                "using": "dense",
                "limit": limit,
                "with_payload": True,
                "params": {"hnsw_ef": 64, "quantization": {"rescore": True}},
            }
            sources = ["vector"]
        else:
            prefetches: list[dict[str, Any]] = []
            if query_vector is not None:
                pf_dense: dict[str, Any] = {
                    "query": query_vector,
                    "using": "dense",
                    "limit": prefetch_limit,
                    "params": {"hnsw_ef": 64, "quantization": {"rescore": True}},
                }
                if flt:
                    pf_dense["filter"] = flt
                prefetches.append(pf_dense)
            pf_sparse: dict[str, Any] = {
                "query": sparse,
                "using": "lexical",
                "limit": prefetch_limit,
            }
            if flt:
                pf_sparse["filter"] = flt
            prefetches.append(pf_sparse)
            body = {
                "prefetch": prefetches,
                "query": {"fusion": "rrf"},
                "limit": limit,
                "with_payload": True,
            }
            sources = ["vector", "bm25"]

        if flt and "filter" not in body:
            body["filter"] = flt

        resp = await client.post(
            f"{self.url}/collections/{self.collection_name}/points/query",
            json=body,
            headers=self._headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        raw_points = (
            data.get("result", {}).get("points", [])
            if isinstance(data.get("result"), dict)
            else data.get("result", [])
        )
        hits: list[SearchHit] = []
        for point in raw_points or []:
            payload = dict(point.get("payload") or {})
            content = str(payload.pop("content", "") or "")
            key = str(payload.get("_key") or point.get("id") or "")
            score = float(point.get("score") or 0.0)
            hits.append(
                SearchHit(
                    key=key,
                    content=content,
                    score=score,
                    metadata=payload,
                    retrieval_sources=list(sources),
                )
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, elapsed_ms

    async def count_documents(self) -> int:
        resp = await self._request(
            "POST",
            f"/collections/{self.collection_name}/points/count",
            json_body={"exact": True},
            retry_on_timeout=True,
        )
        if resp.status_code == 404:
            return 0
        resp.raise_for_status()
        data = resp.json()
        result = data.get("result") if isinstance(data, dict) else None
        return int(result.get("count") or 0) if isinstance(result, dict) else 0

    async def index_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "backend": self.backend_name,
            "index_name": self.collection_name,
            "dimensions": self.dimensions,
            "quantization": "int8",
            "doc_count": 0,
            "indexed_vectors_count": 0,
            "segments_count": 0,
            "status": "missing",
            "index_exists": False,
        }
        try:
            resp = await self._request(
                "GET",
                f"/collections/{self.collection_name}",
                retry_on_timeout=True,
            )
            if resp.status_code == 404:
                return stats
            resp.raise_for_status()
            data = resp.json()
            result = data.get("result") if isinstance(data, dict) else None
            if isinstance(result, dict):
                stats["index_exists"] = True
                stats["doc_count"] = int(result.get("points_count") or 0)
                stats["indexed_vectors_count"] = int(result.get("indexed_vectors_count") or 0)
                stats["segments_count"] = int(result.get("segments_count") or 0)
                stats["status"] = str(result.get("status") or "green")
        except Exception as exc:
            stats["error"] = str(exc)
        return stats

    async def paper_chunk_counts(self, *, max_papers: int = 10000) -> dict[str, int]:
        """Return exact live chunk counts per ``paper_id`` via Qdrant's facet API."""
        try:
            resp = await self._request(
                "POST",
                f"/collections/{self.collection_name}/facet",
                json_body={
                    "key": "paper_id",
                    "limit": max(1, int(max_papers)),
                    "exact": True,
                },
                retry_on_timeout=True,
            )
            if resp.status_code == 404:
                return {}
            resp.raise_for_status()
            data = resp.json()
            hits = (
                data.get("result", {}).get("hits", [])
                if isinstance(data, dict) and isinstance(data.get("result"), dict)
                else []
            )
            return {
                str(item["value"]): int(item.get("count") or 0)
                for item in hits
                if isinstance(item, dict) and item.get("value")
            }
        except Exception:
            logger.warning("Qdrant paper_chunk_counts facet lookup failed.", exc_info=True)
            return {}

    async def list_chunks(
        self,
        *,
        paper_id: str | None = None,
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], int]:
        """Fetch a bounded page of indexed chunks directly from Qdrant (excluding vectors)."""
        cap = max(1, int(limit))
        flt = (
            {"must": [{"key": "paper_id", "match": {"value": paper_id}}]}
            if paper_id
            else None
        )
        scroll_body: dict[str, Any] = {
            "limit": cap,
            "with_payload": True,
            "with_vector": False,
        }
        count_body: dict[str, Any] = {"exact": True}
        if flt is not None:
            scroll_body["filter"] = flt
            count_body["filter"] = flt

        scroll_resp, count_resp = await asyncio.gather(
            self._request(
                "POST",
                f"/collections/{self.collection_name}/points/scroll",
                json_body=scroll_body,
                retry_on_timeout=True,
            ),
            self._request(
                "POST",
                f"/collections/{self.collection_name}/points/count",
                json_body=count_body,
                retry_on_timeout=True,
            ),
        )
        if scroll_resp.status_code == 404:
            return [], 0
        scroll_resp.raise_for_status()
        scroll_data = scroll_resp.json()
        raw_points = (
            scroll_data.get("result", {}).get("points", [])
            if isinstance(scroll_data, dict) and isinstance(scroll_data.get("result"), dict)
            else []
        )
        total_count = len(raw_points)
        if count_resp.status_code < 400:
            c_res = count_resp.json().get("result")
            if isinstance(c_res, dict) and c_res.get("count") is not None:
                total_count = int(c_res["count"])

        rows: list[dict[str, Any]] = []
        for point in raw_points:
            payload = dict(point.get("payload") or {})
            content = str(payload.pop("content", "") or "")
            key = str(payload.get("_key") or point.get("id") or "")
            rows.append(
                {
                    "key": key,
                    "paper_id": str(payload.get("paper_id") or ""),
                    "content": content,
                    "metadata": payload,
                    "vector_dimensions": self.dimensions,
                }
            )
        return rows, total_count

    async def analyze_query(self, text: str) -> dict[str, Any]:
        """Inspect Qdrant sparse lexical tokenization and hashed IDF bucket mapping."""
        t0 = time.perf_counter()
        details = tokenize_detailed(text)
        unique_tokens = list(details["unique_tokens"])[:25]
        sparse = text_to_sparse_vector(text)
        n_docs = 0
        try:
            n_docs = await self.count_documents()
        except Exception:
            n_docs = 0
        matched_terms = [
            {
                "term": tok,
                "df": 0,
                "corpus_tf": 0,
                "idf": 0.0,
            }
            for tok in unique_tokens
        ]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "raw_query": text,
            "analyzer": "qdrant-sparse-idf",
            "backend": self.backend_name,
            "tokens": list(details["tokens"]),
            "unique_tokens": unique_tokens,
            "removed_stopwords": list(details["removed_stopwords"]),
            "expanded_sub_tokens": list(details["expanded_sub_tokens"]),
            "sparse_bucket_count": len(sparse["indices"]),
            "matched_terms": matched_terms,
            "oov_terms": [],
            "corpus_doc_count": n_docs,
            "load_ms": 0.0,
            "analyze_ms": elapsed_ms,
        }

    async def search_vector(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        """Run Qdrant INT8 HNSW dense cosine search with float32 rescoring."""
        return await self.search(
            query="",
            query_vector=query_vector,
            top_k=top_k,
            mode="semantic",
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )

    async def search_bm25(
        self,
        *,
        query: str,
        top_k: int,
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        """Run Qdrant IDF-weighted sparse lexical search."""
        return await self.search(
            query=query,
            query_vector=None,
            top_k=top_k,
            mode="keyword",
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )


def _faiss_innerproduct_to_cosine(score: float) -> float:
    """Convert OpenSearch FAISS ``innerproduct`` ``_score`` back to true cosine similarity.

    For unit-normalized vectors with dot product ``d`` in ``[-1, 1]``, OpenSearch FAISS
    ``innerproduct`` reports ``1 + d`` when ``d >= 0`` (range ``[1.0, 2.0]``) and
    ``1 / (1 - d)`` when ``d < 0`` (range ``(0, 1)``).
    """
    if not math.isfinite(score):
        return 0.0
    if score >= 1.0:
        return round(min(1.0, score - 1.0), 6)
    if score > 0.0:
        return round(max(-1.0, 1.0 - (1.0 / score)), 6)
    return 0.0


class OpenSearchHybridSearchEngine:
    """In-VPC Amazon OpenSearch Service hybrid search engine (FAISS HNSW + Lucene BM25 + SigV4).

    Features:
    - Automatic AWS SigV4 request signing (``es`` or ``aoss``) when ``aws_region`` is set for
      ``*.amazonaws.com`` domains (or ``use_sigv4=True``), while keeping plain HTTP/Bearer
      support for local dev and unit tests.
    - Idempotent ``ensure_index()`` creating a FAISS HNSW cosine ``knn_vector`` index, English
      Lucene BM25 analyzer, keyword pre-filter fields, and ``paper-qa-hybrid-rrf`` search pipeline.
    - Dedicated ``search_vector`` and ``search_bm25`` methods for parallel FAISS k-NN + Lucene
      BM25 retrieval with client-side RRF fusion and complete per-stage RAG trace attribution.
    - Batched ``_bulk`` upserts (100 docs/batch) with per-item error checking, ``delete_paper``,
      ``delete_keys``, ``count_documents``, and ``index_stats``.
    """

    backend_name = "opensearch"

    def __init__(
        self,
        *,
        url: str,
        index_name: str = DEFAULT_OPENSEARCH_INDEX,
        dimensions: int = 2048,
        api_key: str = "",
        aws_region: str = "",
        aws_service: str = "",
        use_sigv4: bool | None = None,
        hybrid_pipeline_name: str = DEFAULT_OPENSEARCH_HYBRID_PIPELINE,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
        credentials: Any | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.index_name = index_name or DEFAULT_OPENSEARCH_INDEX
        self.dimensions = int(dimensions)
        self._api_key = api_key.strip()
        self._aws_region = aws_region.strip()
        parsed_host = (urlparse(self.url).hostname or "").lower()
        if aws_service.strip():
            self._aws_service = aws_service.strip().lower()
        elif parsed_host.endswith(".aoss.amazonaws.com"):
            self._aws_service = "aoss"
        else:
            self._aws_service = "es"

        if use_sigv4 is not None:
            self._use_sigv4 = bool(use_sigv4)
        else:
            self._use_sigv4 = bool(self._aws_region and parsed_host.endswith(".amazonaws.com"))

        self.hybrid_pipeline_name = hybrid_pipeline_name.strip() or DEFAULT_OPENSEARCH_HYBRID_PIPELINE
        self._timeout = timeout_seconds
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self._credentials = credentials
        self._botocore_session: Any | None = None
        self._index_ready = False
        self._hybrid_pipeline_ready: bool | None = None

    @property
    def sigv4_enabled(self) -> bool:
        return self._use_sigv4

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        return self._client

    def _resolve_frozen_credentials(self) -> Any:
        if self._credentials is not None:
            get_frozen = getattr(self._credentials, "get_frozen_credentials", None)
            return get_frozen() if callable(get_frozen) else self._credentials

        import botocore.session

        if self._botocore_session is None:
            self._botocore_session = botocore.session.get_session()
        creds = self._botocore_session.get_credentials()
        if creds is None:
            raise RuntimeError(
                "AWS credentials are required for SigV4-signed OpenSearch requests."
            )
        return creds.get_frozen_credentials()

    def _sign_headers(
        self,
        method: str,
        full_url: str,
        *,
        body: bytes | None = None,
        content_type: str = "application/json",
    ) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = content_type

        if not self._use_sigv4:
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            return headers

        if not self._aws_region:
            raise ValueError("aws_region is required when OpenSearch SigV4 signing is enabled.")

        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        payload_bytes = body if body is not None else b""
        parsed = urlparse(full_url)
        headers["Host"] = parsed.netloc
        headers["x-amz-content-sha256"] = hashlib.sha256(payload_bytes).hexdigest()

        aws_req = AWSRequest(
            method=method.upper(),
            url=full_url,
            data=payload_bytes,
            headers=headers,
        )
        creds = self._resolve_frozen_credentials()
        SigV4Auth(creds, self._aws_service, self._aws_region).add_auth(aws_req)
        return dict(aws_req.headers.items())

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any | None = None,
        raw_body: bytes | None = None,
        content_type: str = "application/json",
        retry_on_timeout: bool = False,
    ) -> httpx.Response:
        client = self._get_client()
        full_url = f"{self.url}{path}" if path.startswith("/") else f"{self.url}/{path}"
        body_bytes: bytes | None
        if raw_body is not None:
            body_bytes = raw_body
        elif json_body is not None:
            body_bytes = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
        else:
            body_bytes = None

        max_attempts = 2 if retry_on_timeout else 1
        for attempt in range(1, max_attempts + 1):
            headers = self._sign_headers(
                method,
                full_url,
                body=body_bytes,
                content_type=content_type,
            )
            try:
                return await client.request(
                    method.upper(),
                    full_url,
                    content=body_bytes,
                    headers=headers,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= max_attempts:
                    raise
                logger.warning(
                    "OpenSearch %s %s failed (%s); retrying once.",
                    method.upper(),
                    path,
                    type(exc).__name__,
                )
                await asyncio.sleep(0.25)
        raise RuntimeError("Unreachable OpenSearch request retry loop.")

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    def _index_schema(self) -> dict[str, Any]:
        return {
            "settings": {
                "index": {
                    "knn": True,
                    "number_of_replicas": 0,
                }
            },
            "mappings": {
                "properties": {
                    "vector": {
                        "type": "knn_vector",
                        "dimension": self.dimensions,
                        "method": {
                            "name": "hnsw",
                            # FAISS supports l2 & innerproduct in OpenSearch 2.17 (cosinesimil requires 2.19+).
                            # All embeddings are L2-normalized to unit length, so innerproduct == cosine similarity.
                            "space_type": "innerproduct",
                            "engine": "faiss",
                            "parameters": {
                                "ef_construction": 128,
                                "m": 16,
                            },
                        },
                    },
                    "content": {"type": "text", "analyzer": "english"},
                    "paper_id": {"type": "keyword"},
                    "tenant_id": {"type": "keyword"},
                    "chunk_type": {"type": "keyword"},
                    "_key": {"type": "keyword"},
                    "is_reference": {"type": "boolean"},
                    "title": {"type": "text"},
                    "page_number": {"type": "integer"},
                }
            },
        }

    def _hybrid_pipeline_body(self) -> dict[str, Any]:
        return {
            "description": "Hybrid BM25 and FAISS k-NN normalization pipeline for Paper QA",
            "phase_results_processors": [
                {
                    "normalization-processor": {
                        "normalization": {"technique": "min_max"},
                        "combination": {
                            "technique": "arithmetic_mean",
                            "parameters": {"weights": [0.35, 0.65]},
                        },
                    }
                }
            ],
        }

    async def ensure_index(self) -> None:
        """Idempotently ensure the OpenSearch k-NN index and hybrid search pipeline exist."""
        if self._index_ready:
            return

        head_resp = await self._request("HEAD", f"/{self.index_name}")
        if head_resp.status_code == 404:
            create_resp = await self._request(
                "PUT",
                f"/{self.index_name}",
                json_body=self._index_schema(),
            )
            if create_resp.status_code >= 400:
                if (
                    create_resp.status_code == 400
                    and "resource_already_exists_exception" in create_resp.text.lower()
                ):
                    pass
                else:
                    logger.error(
                        "OpenSearch index creation failed for '%s' (HTTP %d): %s",
                        self.index_name,
                        create_resp.status_code,
                        create_resp.text[:500],
                    )
                    create_resp.raise_for_status()
        elif head_resp.status_code >= 400:
            head_resp.raise_for_status()

        # Idempotently provision hybrid search pipeline; fail open to client-side RRF if unavailable.
        if self._hybrid_pipeline_ready is None:
            try:
                pipe_resp = await self._request(
                    "PUT",
                    f"/_search/pipeline/{self.hybrid_pipeline_name}",
                    json_body=self._hybrid_pipeline_body(),
                )
                if pipe_resp.status_code < 400:
                    self._hybrid_pipeline_ready = True
                else:
                    self._hybrid_pipeline_ready = False
                    logger.warning(
                        "OpenSearch hybrid search pipeline '%s' unavailable (HTTP %d); "
                        "falling back to client-side RRF.",
                        self.hybrid_pipeline_name,
                        pipe_resp.status_code,
                    )
            except Exception:
                self._hybrid_pipeline_ready = False
                logger.warning(
                    "OpenSearch hybrid search pipeline '%s' setup failed; "
                    "falling back to client-side RRF.",
                    self.hybrid_pipeline_name,
                    exc_info=True,
                )

        self._index_ready = True

    async def upsert_chunks(
        self,
        chunks: list[SearchChunk],
        *,
        batch_size: int = OPENSEARCH_BULK_BATCH_SIZE,
        refresh: bool = False,
    ) -> None:
        if not chunks:
            return
        await self.ensure_index()
        size = max(1, int(batch_size))
        refresh_param = "true" if refresh else "false"

        for start in range(0, len(chunks), size):
            batch = chunks[start : start + size]
            lines: list[str] = []
            for chunk in batch:
                lines.append(
                    json.dumps(
                        {"index": {"_index": self.index_name, "_id": chunk.key}},
                        separators=(",", ":"),
                    )
                )
                doc = {
                    **chunk.metadata,
                    "_key": chunk.key,
                    "paper_id": chunk.paper_id,
                    "content": chunk.content,
                    "vector": chunk.vector,
                }
                lines.append(json.dumps(doc, separators=(",", ":")))
            ndjson = ("\n".join(lines) + "\n").encode("utf-8")
            resp = await self._request(
                "POST",
                f"/_bulk?refresh={refresh_param}",
                raw_body=ndjson,
                content_type="application/x-ndjson",
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("errors"):
                failed_details: list[str] = []
                for item in data.get("items") or []:
                    if not isinstance(item, dict):
                        continue
                    op = item.get("index") or item.get("create") or item.get("update") or {}
                    if isinstance(op, dict) and op.get("error"):
                        failed_details.append(f"{op.get('_id', '?')}: {op.get('error')}")
                sample = "; ".join(failed_details[:5]) or "unknown bulk error"
                raise RuntimeError(
                    f"OpenSearch _bulk upsert failed for {len(failed_details)} item(s): {sample}"
                )

    async def delete_paper(self, paper_id: str) -> None:
        await self.ensure_index()
        resp = await self._request(
            "POST",
            f"/{self.index_name}/_delete_by_query?conflicts=proceed&refresh=true",
            json_body={"query": {"term": {"paper_id": paper_id}}},
        )
        if resp.status_code == 404:
            return
        resp.raise_for_status()

    async def delete_keys(
        self,
        keys: list[str],
        *,
        batch_size: int = OPENSEARCH_BULK_BATCH_SIZE,
        refresh: bool = True,
    ) -> None:
        cleaned = [k for k in keys if isinstance(k, str) and k]
        if not cleaned:
            return
        await self.ensure_index()
        size = max(1, int(batch_size))
        refresh_param = "true" if refresh else "false"
        for start in range(0, len(cleaned), size):
            batch = cleaned[start : start + size]
            lines = [
                json.dumps(
                    {"delete": {"_index": self.index_name, "_id": key}},
                    separators=(",", ":"),
                )
                for key in batch
            ]
            ndjson = ("\n".join(lines) + "\n").encode("utf-8")
            resp = await self._request(
                "POST",
                f"/_bulk?refresh={refresh_param}",
                raw_body=ndjson,
                content_type="application/x-ndjson",
            )
            if resp.status_code == 404:
                return
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("errors"):
                real_errors: list[str] = []
                for item in data.get("items") or []:
                    op = item.get("delete") if isinstance(item, dict) else None
                    if (
                        isinstance(op, dict)
                        and op.get("error")
                        and int(op.get("status") or 0) != 404
                    ):
                        real_errors.append(f"{op.get('_id', '?')}: {op.get('error')}")
                if real_errors:
                    raise RuntimeError(
                        f"OpenSearch _bulk delete failed for {len(real_errors)} key(s): "
                        + "; ".join(real_errors[:5])
                    )

    async def count_documents(self) -> int:
        resp = await self._request("GET", f"/{self.index_name}/_count")
        if resp.status_code == 404:
            return 0
        resp.raise_for_status()
        data = resp.json()
        return int(data.get("count") or 0) if isinstance(data, dict) else 0

    async def index_stats(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "backend": self.backend_name,
            "index_name": self.index_name,
            "dimensions": self.dimensions,
            "sigv4_enabled": self._use_sigv4,
            "aws_service": self._aws_service if self._use_sigv4 else "",
            "aws_region": self._aws_region,
            "hybrid_pipeline": self.hybrid_pipeline_name,
            "hybrid_pipeline_active": bool(self._hybrid_pipeline_ready),
            "doc_count": 0,
            "deleted_count": 0,
            "store_size_bytes": 0,
            "index_exists": False,
        }
        try:
            resp = await self._request("GET", f"/{self.index_name}/_stats/docs,store")
            if resp.status_code == 404:
                return stats
            resp.raise_for_status()
            data = resp.json()
            primaries = (
                data.get("_all", {}).get("primaries", {})
                if isinstance(data, dict)
                else {}
            )
            docs = primaries.get("docs") or {}
            store = primaries.get("store") or {}
            stats["index_exists"] = True
            stats["doc_count"] = int(docs.get("count") or 0)
            stats["deleted_count"] = int(docs.get("deleted") or 0)
            stats["store_size_bytes"] = int(store.get("size_in_bytes") or 0)
        except Exception as exc:
            stats["error"] = str(exc)
        return stats

    async def paper_chunk_counts(self, *, max_papers: int = 10000) -> dict[str, int]:
        """Return exact live chunk counts per ``paper_id`` via a single OpenSearch terms agg."""
        try:
            resp = await self._request(
                "POST",
                f"/{self.index_name}/_search",
                json_body={
                    "size": 0,
                    "aggs": {
                        "by_paper": {
                            "terms": {
                                "field": "paper_id",
                                "size": max(1, int(max_papers)),
                            }
                        }
                    },
                },
                retry_on_timeout=True,
            )
            if resp.status_code == 404:
                return {}
            resp.raise_for_status()
            data = resp.json()
            buckets = (
                data.get("aggregations", {}).get("by_paper", {}).get("buckets", [])
                if isinstance(data, dict)
                else []
            )
            return {
                str(b["key"]): int(b.get("doc_count") or 0)
                for b in buckets
                if isinstance(b, dict) and b.get("key")
            }
        except Exception:
            logger.warning("OpenSearch paper_chunk_counts aggregation failed.", exc_info=True)
            return {}

    async def list_chunks(
        self,
        *,
        paper_id: str | None = None,
        limit: int = 200,
    ) -> tuple[list[dict[str, Any]], int]:
        """Fetch a bounded page of indexed chunks directly from OpenSearch (excluding vectors)."""
        cap = max(1, int(limit))
        query_body: dict[str, Any] = (
            {"term": {"paper_id": paper_id}} if paper_id else {"match_all": {}}
        )
        resp = await self._request(
            "POST",
            f"/{self.index_name}/_search",
            json_body={
                "size": cap,
                "track_total_hits": True,
                "_source": {"excludes": ["vector"]},
                "query": query_body,
            },
            retry_on_timeout=True,
        )
        if resp.status_code == 404:
            return [], 0
        resp.raise_for_status()
        data = resp.json()
        hits_obj = data.get("hits", {}) if isinstance(data, dict) else {}
        total_raw = hits_obj.get("total", 0)
        total_count = (
            int(total_raw.get("value") or 0)
            if isinstance(total_raw, dict)
            else int(total_raw or 0)
        )
        rows: list[dict[str, Any]] = []
        for item in hits_obj.get("hits") or []:
            src = dict(item.get("_source") or {})
            content = str(src.pop("content", "") or "")
            key = str(src.get("_key") or item.get("_id") or "")
            rows.append(
                {
                    "key": key,
                    "paper_id": str(src.get("paper_id") or ""),
                    "content": content,
                    "metadata": src,
                    "vector_dimensions": self.dimensions,
                }
            )
        return rows, total_count

    async def analyze_query(self, text: str) -> dict[str, Any]:
        """Run live OpenSearch Lucene ``english`` analyzer and exact per-term DF/IDF lookup."""
        t0 = time.perf_counter()
        local_details = tokenize_detailed(text)
        tokens: list[str] = []
        analyzer_used = "english"
        try:
            resp = await self._request(
                "POST",
                f"/{self.index_name}/_analyze",
                json_body={"analyzer": analyzer_used, "text": text},
                retry_on_timeout=True,
            )
            if resp.status_code < 400:
                data = resp.json()
                tokens = [
                    str(tok.get("token") or "")
                    for tok in (data.get("tokens") or [])
                    if isinstance(tok, dict) and tok.get("token")
                ]
        except Exception:
            logger.warning("OpenSearch _analyze failed; using local tokenizer fallback.", exc_info=True)
            analyzer_used = "local-fallback"

        if not tokens:
            tokens = list(local_details["tokens"])

        unique_tokens = list(dict.fromkeys(tokens))[:25]
        t_analyze = time.perf_counter()
        n_docs = 0
        try:
            n_docs = await self.count_documents()
        except Exception:
            n_docs = 0

        matched_terms: list[dict[str, Any]] = []
        oov_terms: list[str] = []
        if unique_tokens and n_docs > 0:
            ndjson_lines: list[str] = []
            for term in unique_tokens:
                ndjson_lines.append(json.dumps({"index": self.index_name}, separators=(",", ":")))
                ndjson_lines.append(
                    json.dumps(
                        {
                            "size": 0,
                            "track_total_hits": True,
                            "query": {
                                "bool": {
                                    "should": [
                                        {"term": {"content": term}},
                                        {"term": {"title": term}},
                                    ],
                                    "minimum_should_match": 1,
                                }
                            },
                        },
                        separators=(",", ":"),
                    )
                )
            raw_body = ("\n".join(ndjson_lines) + "\n").encode("utf-8")
            try:
                ms_resp = await self._request(
                    "POST",
                    "/_msearch",
                    raw_body=raw_body,
                    content_type="application/x-ndjson",
                    retry_on_timeout=True,
                )
                ms_resp.raise_for_status()
                responses = ms_resp.json().get("responses") or []
                for term, sub in zip(unique_tokens, responses, strict=False):
                    total_raw = (sub.get("hits") or {}).get("total", 0) if isinstance(sub, dict) else 0
                    df = (
                        int(total_raw.get("value") or 0)
                        if isinstance(total_raw, dict)
                        else int(total_raw or 0)
                    )
                    if df > 0:
                        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                        matched_terms.append(
                            {
                                "term": term,
                                "df": df,
                                "corpus_tf": 0,
                                "idf": round(idf, 4),
                            }
                        )
                    else:
                        oov_terms.append(term)
            except Exception:
                logger.warning("OpenSearch _msearch DF lookup failed.", exc_info=True)
                oov_terms = list(unique_tokens)
        else:
            oov_terms = list(unique_tokens)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        analyze_ms = round((time.perf_counter() - t_analyze) * 1000.0, 2)
        return {
            "raw_query": text,
            "analyzer": analyzer_used,
            "backend": self.backend_name,
            "tokens": tokens,
            "unique_tokens": unique_tokens,
            "removed_stopwords": local_details["removed_stopwords"],
            "expanded_sub_tokens": local_details["expanded_sub_tokens"],
            "matched_terms": matched_terms,
            "oov_terms": oov_terms,
            "corpus_doc_count": n_docs,
            "load_ms": round(max(0.0, total_ms - analyze_ms), 2),
            "analyze_ms": analyze_ms,
        }

    @staticmethod
    def _build_bool_filter(
        *,
        allowed_paper_ids: list[str] | None,
        excluded_paper_ids: list[str] | None,
        tenant_id: str | None,
    ) -> dict[str, Any]:
        flt: list[dict[str, Any]] = []
        must_not: list[dict[str, Any]] = []
        if tenant_id:
            flt.append({"term": {"tenant_id": tenant_id}})
        if allowed_paper_ids:
            flt.append({"terms": {"paper_id": list(allowed_paper_ids)}})
        if excluded_paper_ids:
            must_not.append({"terms": {"paper_id": list(excluded_paper_ids)}})
        bool_q: dict[str, Any] = {}
        if flt:
            bool_q["filter"] = flt
        if must_not:
            bool_q["must_not"] = must_not
        return {"bool": bool_q} if bool_q else {"match_all": {}}

    @staticmethod
    def _parse_hits(
        data: dict[str, Any],
        sources: list[str],
        *,
        normalize_knn_score: bool = False,
    ) -> list[SearchHit]:
        raw_hits = data.get("hits", {}).get("hits", [])
        hits: list[SearchHit] = []
        for item in raw_hits:
            src = dict(item.get("_source") or {})
            content = str(src.pop("content", "") or "")
            key = str(src.get("_key") or item.get("_id") or "")
            raw_score = float(item.get("_score") or 0.0)
            score = (
                _faiss_innerproduct_to_cosine(raw_score)
                if normalize_knn_score
                else raw_score
            )
            hits.append(
                SearchHit(
                    key=key,
                    content=content,
                    score=score,
                    metadata=src,
                    retrieval_sources=list(sources),
                )
            )
        return hits

    def _build_keyword_dsl(self, query: str, limit: int, pre_filter: dict[str, Any]) -> dict[str, Any]:
        bool_body: dict[str, Any] = {
            "must": [
                {
                    "multi_match": {
                        "query": query,
                        "fields": ["title^2.0", "content"],
                        "type": "best_fields",
                    }
                }
            ],
            "should": [
                {
                    "multi_match": {
                        "query": query,
                        "fields": ["title^2.0", "content"],
                        "type": "cross_fields",
                        "operator": "and",
                        "boost": 2.0,
                    }
                },
                {
                    "match_phrase": {
                        "content": {"query": query, "slop": 2, "boost": 1.5},
                    }
                },
                {
                    "match_phrase": {
                        "title": {"query": query, "slop": 2, "boost": 2.5},
                    }
                },
            ],
        }
        if pre_filter != {"match_all": {}}:
            bool_body["filter"] = [pre_filter]
        return {
            "size": limit,
            "_source": {"excludes": ["vector"]},
            "query": {"bool": bool_body},
        }

    def _build_knn_dsl(
        self,
        query_vector: list[float],
        limit: int,
        pre_filter: dict[str, Any],
    ) -> dict[str, Any]:
        knn_spec: dict[str, Any] = {
            "vector": query_vector,
            "k": limit,
        }
        if pre_filter != {"match_all": {}}:
            knn_spec["filter"] = pre_filter
        return {
            "size": limit,
            "_source": {"excludes": ["vector"]},
            "query": {"knn": {"vector": knn_spec}},
        }

    async def search_vector(
        self,
        *,
        query_vector: list[float],
        top_k: int,
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        """Run FAISS HNSW k-NN vector search and return cosine-normalized hits with latency."""
        await self.ensure_index()
        t0 = time.perf_counter()
        limit = max(1, int(top_k))
        pre_filter = self._build_bool_filter(
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )
        dsl = self._build_knn_dsl(query_vector, limit, pre_filter)
        resp = await self._request(
            "POST",
            f"/{self.index_name}/_search",
            json_body=dsl,
            retry_on_timeout=True,
        )
        resp.raise_for_status()
        hits = self._parse_hits(resp.json(), ["vector"], normalize_knn_score=True)
        return hits, (time.perf_counter() - t0) * 1000.0

    async def search_bm25(
        self,
        *,
        query: str,
        top_k: int,
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        """Run Lucene BM25 lexical search over ``title^2.0`` and ``content`` with latency."""
        await self.ensure_index()
        t0 = time.perf_counter()
        cleaned = (query or "").strip()
        if not cleaned:
            return [], (time.perf_counter() - t0) * 1000.0
        limit = max(1, int(top_k))
        pre_filter = self._build_bool_filter(
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )
        dsl = self._build_keyword_dsl(cleaned, limit, pre_filter)
        resp = await self._request(
            "POST",
            f"/{self.index_name}/_search",
            json_body=dsl,
            retry_on_timeout=True,
        )
        resp.raise_for_status()
        hits = self._parse_hits(resp.json(), ["bm25"])
        return hits, (time.perf_counter() - t0) * 1000.0

    async def _search_client_side_rrf(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        limit: int,
        pre_filter: dict[str, Any],
    ) -> list[SearchHit]:
        fetch_k = max(limit * 2, 20)
        bm25_dsl = self._build_keyword_dsl(query, fetch_k, pre_filter)

        async def _run_single(
            dsl: dict[str, Any],
            sources: list[str],
            *,
            normalize_knn: bool = False,
        ) -> list[SearchHit]:
            resp = await self._request(
                "POST",
                f"/{self.index_name}/_search",
                json_body=dsl,
                retry_on_timeout=True,
            )
            resp.raise_for_status()
            return self._parse_hits(resp.json(), sources, normalize_knn_score=normalize_knn)

        if query_vector is None:
            return (await _run_single(bm25_dsl, ["bm25"]))[:limit]

        knn_dsl = self._build_knn_dsl(query_vector, fetch_k, pre_filter)
        vec_hits, bm25_hits = await asyncio.gather(
            _run_single(knn_dsl, ["vector"], normalize_knn=True),
            _run_single(bm25_dsl, ["bm25"]),
        )

        by_key: dict[str, SearchHit] = {}
        vec_keys: list[str] = []
        for hit in vec_hits:
            if hit.key not in by_key:
                by_key[hit.key] = hit
                vec_keys.append(hit.key)

        bm25_keys: list[str] = []
        for hit in bm25_hits:
            if hit.key not in bm25_keys:
                bm25_keys.append(hit.key)
            if hit.key in by_key:
                existing = by_key[hit.key]
                if "bm25" not in existing.retrieval_sources:
                    existing.retrieval_sources = [*existing.retrieval_sources, "bm25"]
            else:
                by_key[hit.key] = hit

        fused = reciprocal_rank_fusion([vec_keys, bm25_keys], k=60)
        ordered = sorted(by_key, key=lambda key: fused.get(key, 0.0), reverse=True)
        out: list[SearchHit] = []
        for key in ordered[:limit]:
            hit = by_key[key]
            out.append(
                SearchHit(
                    key=hit.key,
                    content=hit.content,
                    score=round(fused.get(key, 0.0), 6),
                    metadata=dict(hit.metadata),
                    retrieval_sources=list(hit.retrieval_sources),
                )
            )
        return out

    async def search(
        self,
        *,
        query: str,
        query_vector: list[float] | None,
        top_k: int,
        mode: str = "hybrid",
        allowed_paper_ids: list[str] | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> tuple[list[SearchHit], float]:
        await self.ensure_index()
        t0 = time.perf_counter()
        limit = max(1, int(top_k))
        pre_filter = self._build_bool_filter(
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )

        if mode == "keyword":
            return await self.search_bm25(
                query=query,
                top_k=limit,
                allowed_paper_ids=allowed_paper_ids,
                excluded_paper_ids=excluded_paper_ids,
                tenant_id=tenant_id,
            )

        if mode == "semantic":
            if query_vector is None:
                return [], (time.perf_counter() - t0) * 1000.0
            return await self.search_vector(
                query_vector=query_vector,
                top_k=limit,
                allowed_paper_ids=allowed_paper_ids,
                excluded_paper_ids=excluded_paper_ids,
                tenant_id=tenant_id,
            )

        # Hybrid mode
        if query_vector is None:
            return await self.search_bm25(
                query=query,
                top_k=limit,
                allowed_paper_ids=allowed_paper_ids,
                excluded_paper_ids=excluded_paper_ids,
                tenant_id=tenant_id,
            )

        if self._hybrid_pipeline_ready:
            bm25_sub: dict[str, Any] = {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": ["title^2.0", "content"],
                            "type": "best_fields",
                        }
                    }
                ]
            }
            if pre_filter != {"match_all": {}}:
                bm25_sub["filter"] = [pre_filter]
            knn_sub: dict[str, Any] = {
                "vector": query_vector,
                "k": max(limit * 2, 20),
            }
            if pre_filter != {"match_all": {}}:
                knn_sub["filter"] = pre_filter
            dsl = {
                "size": limit,
                "_source": {"excludes": ["vector"]},
                "query": {
                    "hybrid": {
                        "queries": [
                            {"bool": bm25_sub},
                            {"knn": {"vector": knn_sub}},
                        ]
                    }
                },
            }
            resp = await self._request(
                "POST",
                f"/{self.index_name}/_search?search_pipeline={self.hybrid_pipeline_name}",
                json_body=dsl,
                retry_on_timeout=True,
            )
            if resp.status_code < 400:
                hits = self._parse_hits(resp.json(), ["vector", "bm25"])
                return hits, (time.perf_counter() - t0) * 1000.0
            if 400 <= resp.status_code < 500:
                logger.warning(
                    "OpenSearch hybrid query failed (HTTP %d); switching to client-side RRF fallback.",
                    resp.status_code,
                )
                self._hybrid_pipeline_ready = False
            else:
                resp.raise_for_status()

        hits = await self._search_client_side_rrf(
            query=query,
            query_vector=query_vector,
            limit=limit,
            pre_filter=pre_filter,
        )
        return hits, (time.perf_counter() - t0) * 1000.0

    async def iter_all_chunks(
        self,
        *,
        batch_size: int = 200,
        scroll_ttl: str = "5m",
    ) -> AsyncIterator[list[SearchChunk]]:
        """Stream all indexed documents (including full vectors) via OpenSearch scroll API."""
        size = max(1, min(int(batch_size), 500))
        scroll_id: str | None = None
        try:
            resp = await self._request(
                "POST",
                f"/{self.index_name}/_search?scroll={scroll_ttl}",
                json_body={
                    "size": size,
                    "sort": ["_doc"],
                    "_source": True,
                    "query": {"match_all": {}},
                },
                retry_on_timeout=True,
            )
            if resp.status_code == 404:
                return
            resp.raise_for_status()
            data = resp.json()
            scroll_id = data.get("_scroll_id")
            while True:
                raw_hits = (data.get("hits") or {}).get("hits") or []
                if not raw_hits:
                    break
                batch: list[SearchChunk] = []
                for item in raw_hits:
                    src = dict(item.get("_source") or {})
                    vec = src.pop("vector", None)
                    content = str(src.pop("content", "") or "")
                    key = str(src.pop("_key", "") or item.get("_id") or "")
                    paper_id = str(src.get("paper_id") or "")
                    if not key or not content or not isinstance(vec, list) or len(vec) != self.dimensions:
                        continue
                    batch.append(
                        SearchChunk(
                            key=key,
                            paper_id=paper_id,
                            content=content,
                            vector=[float(v) for v in vec],
                            metadata=src,
                        )
                    )
                if batch:
                    yield batch
                if not scroll_id:
                    break
                resp = await self._request(
                    "POST",
                    "/_search/scroll",
                    json_body={"scroll": scroll_ttl, "scroll_id": scroll_id},
                    retry_on_timeout=True,
                )
                resp.raise_for_status()
                data = resp.json()
                scroll_id = data.get("_scroll_id") or scroll_id
        finally:
            if scroll_id:
                try:
                    await self._request(
                        "DELETE",
                        "/_search/scroll",
                        json_body={"scroll_id": [scroll_id]},
                    )
                except Exception:
                    logger.debug("Ignoring OpenSearch scroll cleanup error.", exc_info=True)


def build_search_engine(
    *,
    backend: str = "dynamodb",
    url: str = "",
    collection_name: str = DEFAULT_OPENSEARCH_INDEX,
    dimensions: int = 2048,
    api_key: str = "",
    api_key_secret_arn: str = "",
    aws_region: str = "",
    use_sigv4: bool | None = None,
    timeout_seconds: float = 15.0,
    http_client: httpx.AsyncClient | None = None,
) -> HybridSearchEngine | None:
    """Instantiate a production hybrid search engine (or ``None`` to use DynamoDB)."""
    normalized = (backend or "dynamodb").strip().lower()
    if normalized in {"dynamodb", "none", ""}:
        return None
    if not url.strip():
        raise ValueError(
            f"SEARCH_ENGINE_URL must be configured when SEARCH_ENGINE_BACKEND='{normalized}'."
        )
    if normalized == "qdrant":
        return QdrantHybridSearchEngine(
            url=url,
            collection_name=collection_name or DEFAULT_OPENSEARCH_INDEX,
            dimensions=dimensions,
            api_key=api_key,
            api_key_secret_arn=api_key_secret_arn,
            aws_region=aws_region or "us-east-1",
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    if normalized == "opensearch":
        return OpenSearchHybridSearchEngine(
            url=url,
            index_name=collection_name or DEFAULT_OPENSEARCH_INDEX,
            dimensions=dimensions,
            api_key=api_key,
            aws_region=aws_region,
            use_sigv4=use_sigv4,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    raise ValueError(
        f"Unsupported search engine backend '{backend}'. Expected 'dynamodb', 'qdrant', or 'opensearch'."
    )

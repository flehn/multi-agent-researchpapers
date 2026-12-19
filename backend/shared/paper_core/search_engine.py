"""Pluggable hybrid search engine adapter (Qdrant INT8 HNSW + IDF sparse) + telemetry.

Designed for 100,000–500,000+ research papers (millions of chunks) with:
- Hybrid dense (HNSW INT8 + float32 rescore) + IDF sparse lexical retrieval.
- Native server-side payload pre-filtering on ``tenant_id`` and ``paper_id`` (``allowed`` /
  ``excluded``), eliminating post-filter recall collapse at scale.
- Persistent HTTP keep-alive connection pooling (no per-request TCP/TLS handshake).
- Stage-level latency telemetry (embed, dense, sparse, fuse, total).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from paper_core.bm25 import tokenize, tokenize_detailed
from paper_core.secrets import resolve_api_key

logger = logging.getLogger(__name__)

SPARSE_HASH_SPACE = 1 << 20  # 1,048,576 hashed sparse vocabulary buckets for Qdrant sparse vectors
DEFAULT_SEARCH_COLLECTION = "paper_chunks"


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
    """Protocol for production hybrid search backends (Qdrant Cloud)."""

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
        collection_name: str = DEFAULT_SEARCH_COLLECTION,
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


def build_search_engine(
    *,
    backend: str = "dynamodb",
    url: str = "",
    collection_name: str = DEFAULT_SEARCH_COLLECTION,
    dimensions: int = 2048,
    api_key: str = "",
    api_key_secret_arn: str = "",
    aws_region: str = "",
    timeout_seconds: float = 15.0,
    http_client: httpx.AsyncClient | None = None,
) -> HybridSearchEngine | None:
    """Instantiate the production Qdrant hybrid search engine (or ``None`` for DynamoDB-only)."""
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
            collection_name=collection_name or DEFAULT_SEARCH_COLLECTION,
            dimensions=dimensions,
            api_key=api_key,
            api_key_secret_arn=api_key_secret_arn,
            aws_region=aws_region or "us-east-1",
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )
    raise ValueError(
        f"Unsupported search engine backend '{backend}'. Expected 'dynamodb' or 'qdrant'."
    )

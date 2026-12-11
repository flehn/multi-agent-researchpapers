"""Pluggable sub-100ms hybrid search engine adapters (Qdrant & Amazon OpenSearch) + telemetry.

Designed for 100,000–500,000+ research papers (millions of chunks) with:
- Single-RPC in-VPC hybrid dense (HNSW INT8) + sparse/BM25 retrieval.
- Native server-side payload pre-filtering on ``tenant_id`` and ``paper_id`` (``allowed`` /
  ``excluded``), eliminating post-filter recall collapse at scale.
- Persistent HTTP keep-alive connection pooling (no per-request TCP/TLS handshake).
- Stage-level latency telemetry (embed, dense, sparse, fuse, rerank, total).
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from paper_core.bm25 import tokenize

SPARSE_HASH_SPACE = 1 << 20  # 1,048,576 hashed sparse vocabulary buckets for Qdrant sparse vectors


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
        collection_name: str = "research_papers",
        dimensions: int = 1024,
        api_key: str = "",
        timeout_seconds: float = 5.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.dimensions = dimensions
        self._api_key = api_key.strip()
        self._timeout = timeout_seconds
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self._collection_ready = False

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if self._api_key:
                headers["api-key"] = self._api_key
            self._client = httpx.AsyncClient(
                base_url=self.url,
                headers=headers,
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["api-key"] = self._api_key
        return headers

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
            }
            create_resp = await client.put(endpoint, json=schema, headers=self._headers())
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

    async def upsert_chunks(self, chunks: list[SearchChunk]) -> None:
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
        batch_size = 128
        for i in range(0, len(points), batch_size):
            resp = await client.put(
                f"{self.url}/collections/{self.collection_name}/points?wait=true",
                json={"points": points[i : i + batch_size]},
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


class OpenSearchHybridSearchEngine:
    """In-VPC Amazon OpenSearch Service hybrid search engine (FAISS HNSW + Lucene BM25 + pre-filter)."""

    backend_name = "opensearch"

    def __init__(
        self,
        *,
        url: str,
        index_name: str = "research_papers",
        dimensions: int = 1024,
        api_key: str = "",
        timeout_seconds: float = 5.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.index_name = index_name
        self.dimensions = dimensions
        self._api_key = api_key.strip()
        self._timeout = timeout_seconds
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.url,
                headers=headers,
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def upsert_chunks(self, chunks: list[SearchChunk]) -> None:
        if not chunks:
            return
        client = self._get_client()
        lines: list[str] = []
        import json as _json

        for chunk in chunks:
            lines.append(_json.dumps({"index": {"_index": self.index_name, "_id": chunk.key}}))
            doc = {
                **chunk.metadata,
                "_key": chunk.key,
                "paper_id": chunk.paper_id,
                "content": chunk.content,
                "vector": chunk.vector,
            }
            lines.append(_json.dumps(doc))
        ndjson = "\n".join(lines) + "\n"
        headers = {**self._headers(), "Content-Type": "application/x-ndjson"}
        resp = await client.post(f"{self.url}/_bulk?refresh=false", content=ndjson, headers=headers)
        resp.raise_for_status()

    async def delete_paper(self, paper_id: str) -> None:
        client = self._get_client()
        resp = await client.post(
            f"{self.url}/{self.index_name}/_delete_by_query",
            json={"query": {"term": {"paper_id": paper_id}}},
            headers=self._headers(),
        )
        resp.raise_for_status()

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
        client = self._get_client()
        t0 = time.perf_counter()
        limit = max(1, int(top_k))
        pre_filter = self._build_bool_filter(
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
        )

        if mode == "keyword":
            dsl: dict[str, Any] = {
                "size": limit,
                "query": {
                    "bool": {
                        "must": [{"match": {"content": {"query": query}}}],
                        "filter": [pre_filter],
                    }
                },
            }
            sources = ["bm25"]
        elif mode == "semantic":
            if query_vector is None:
                return [], (time.perf_counter() - t0) * 1000.0
            dsl = {
                "size": limit,
                "query": {
                    "knn": {
                        "vector": {
                            "vector": query_vector,
                            "k": limit,
                            "filter": pre_filter,
                        }
                    }
                },
            }
            sources = ["vector"]
        else:
            sub_queries: list[dict[str, Any]] = [
                {
                    "bool": {
                        "must": [{"match": {"content": {"query": query}}}],
                        "filter": [pre_filter],
                    }
                }
            ]
            if query_vector is not None:
                sub_queries.append(
                    {
                        "knn": {
                            "vector": {
                                "vector": query_vector,
                                "k": max(limit * 2, 20),
                                "filter": pre_filter,
                            }
                        }
                    }
                )
            dsl = {"size": limit, "query": {"hybrid": {"queries": sub_queries}}}
            sources = ["vector", "bm25"]

        dsl["_source"] = {"excludes": ["vector"]}
        resp = await client.post(
            f"{self.url}/{self.index_name}/_search",
            json=dsl,
            headers=self._headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        raw_hits = data.get("hits", {}).get("hits", [])
        hits: list[SearchHit] = []
        for item in raw_hits:
            src = dict(item.get("_source") or {})
            content = str(src.pop("content", "") or "")
            key = str(src.get("_key") or item.get("_id") or "")
            hits.append(
                SearchHit(
                    key=key,
                    content=content,
                    score=float(item.get("_score") or 0.0),
                    metadata=src,
                    retrieval_sources=list(sources),
                )
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, elapsed_ms


def build_search_engine(
    *,
    backend: str = "dynamodb",
    url: str = "",
    collection_name: str = "research_papers",
    dimensions: int = 1024,
    api_key: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> HybridSearchEngine | None:
    """Instantiate a production in-VPC hybrid search engine (or ``None`` to use DynamoDB)."""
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
            collection_name=collection_name,
            dimensions=dimensions,
            api_key=api_key,
            http_client=http_client,
        )
    if normalized == "opensearch":
        return OpenSearchHybridSearchEngine(
            url=url,
            index_name=collection_name,
            dimensions=dimensions,
            api_key=api_key,
            http_client=http_client,
        )
    raise ValueError(
        f"Unsupported search engine backend '{backend}'. Expected 'dynamodb', 'qdrant', or 'opensearch'."
    )

"""RAG evaluation telemetry, search trace persistence, and live database/index inspection."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import logging
import math
import time
import uuid
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from paper_core.bm25 import BM25Index

if TYPE_CHECKING:
    from strands_dynamodb_storage import DynamoDBStorage

    from paper_core.dynamodb_store import DynamoDBPaperStore

logger = logging.getLogger(__name__)

RAG_SEARCHES_NAMESPACE = "rag/searches"
RAG_SEARCH_PREFIX = "run/"
MAX_STORED_SEARCH_TRACES = 100
DEFAULT_OVERVIEW_CHUNK_LIMIT = 200
_INVERTED_TS_CEILING = 9_999_999_999_999
_RAG_EVALS_CONCURRENCY = 20


class RagSearchLatency(BaseModel):
    """Per-stage retrieval latency breakdown in milliseconds."""

    vector_ms: float = 0.0
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    bm25_index_load_ms: float = 0.0
    bm25_score_ms: float = 0.0
    rrf_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


class RagSearchHit(BaseModel):
    """Single passage hit at any stage of the hybrid retrieval pipeline."""

    rank: int
    key: str
    paper_id: str = ""
    title: str = ""
    chunk_type: str = ""
    page_number: int | None = None
    chunk_index: int | None = None
    content: str = ""
    char_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    vector_distance: float | None = None
    vector_similarity: float | None = None
    bm25_score: float | None = None
    bm25_explanation: dict[str, Any] | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    retrieval_sources: list[str] = Field(default_factory=list)
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rrf_rank: int | None = None
    rank_delta_from_rrf: int | None = None


class RagSearchTrace(BaseModel):
    """Complete trace of a single RAG search showing vector, BM25, RRF, and reranked lists."""

    search_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    source: Literal[
        "memory_injection",
        "search_papers_tool",
        "ui_search",
        "rag_eval_playground",
        "fact_synthesis",
        "direct",
    ] = "direct"
    query: str
    mode: str = "hybrid"
    top_k: int = 5
    allowed_paper_ids: list[str] | None = None
    excluded_paper_ids: list[str] | None = None
    session_id: str = ""
    trace_id: str = ""
    embedding_model: str = ""
    embedding_dimensions: int | None = None
    reranker_model: str = ""
    reranker_used: bool = False
    rrf_k: int = 60
    bm25_query_analysis: dict[str, Any] = Field(default_factory=dict)
    latency: RagSearchLatency = Field(default_factory=RagSearchLatency)
    counts: dict[str, int] = Field(default_factory=dict)
    vector_results: list[RagSearchHit] = Field(default_factory=list)
    bm25_results: list[RagSearchHit] = Field(default_factory=list)
    rrf_results: list[RagSearchHit] = Field(default_factory=list)
    reranked_results: list[RagSearchHit] = Field(default_factory=list)


class RagEvalSearchStore:
    """Persists recent RAG search traces in the shared DynamoDBStorage table (newest first)."""

    def __init__(self, base_storage: DynamoDBStorage, *, max_entries: int = MAX_STORED_SEARCH_TRACES) -> None:
        self._storage: DynamoDBStorage = base_storage.namespace(RAG_SEARCHES_NAMESPACE)
        self._max_entries = max(10, int(max_entries))

    @staticmethod
    def _key_for(timestamp_ms: int, search_id: str) -> str:
        inv = max(0, _INVERTED_TS_CEILING - int(timestamp_ms))
        safe_id = "".join(ch for ch in search_id if ch.isalnum() or ch in ("-", "_"))[:24]
        return f"{RAG_SEARCH_PREFIX}{inv:013d}_{safe_id}.json"

    async def asave(self, record: RagSearchTrace) -> RagSearchTrace:
        key = self._key_for(record.timestamp_ms, record.search_id)
        await self._storage.write(key, record.model_dump_json().encode("utf-8"))
        # Best-effort trim so the inspection partition stays small and fast.
        with contextlib.suppress(Exception):
            keys = await self._storage.list(RAG_SEARCH_PREFIX)
            if len(keys) > self._max_entries:
                for stale_key in keys[self._max_entries :]:
                    with contextlib.suppress(Exception):
                        await self._storage.delete(stale_key)
        return record

    async def alist(self, *, limit: int = 50) -> list[RagSearchTrace]:
        """Fast bounded read of recent RAG search traces without loading full corpus metadata."""
        capped = max(1, min(int(limit), self._max_entries))
        keys = await self._storage.list(RAG_SEARCH_PREFIX)
        if not keys:
            return []
        selected = keys[:capped]
        sem = asyncio.Semaphore(_RAG_EVALS_CONCURRENCY)

        async def _read(k: str) -> bytes | None:
            async with sem:
                return await self._storage.read(k)

        payloads = await asyncio.gather(*(_read(k) for k in selected))
        items: list[RagSearchTrace] = []
        for raw in payloads:
            if not raw:
                continue
            with contextlib.suppress(Exception):
                items.append(RagSearchTrace.model_validate_json(raw.decode("utf-8")))
        items.sort(key=lambda r: r.timestamp_ms, reverse=True)
        return items

    async def list_search_traces(self, *, limit: int = 50) -> list[RagSearchTrace]:
        """Alias for ``alist`` for callers expecting ``list_search_traces``."""
        return await self.alist(limit=limit)


def _unmarshal_ddb_meta(attr: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(attr, dict) or "M" not in attr:
        return {}
    out: dict[str, Any] = {}
    for key, value in attr["M"].items():
        if not isinstance(value, dict):
            continue
        if "BOOL" in value:
            out[key] = value["BOOL"]
        elif "N" in value:
            raw = value["N"]
            num = float(raw)
            out[key] = int(num) if num.is_integer() and "." not in raw and "e" not in raw.lower() else num
        elif "S" in value:
            out[key] = value["S"]
    return out


def _parse_raw_memory_item(
    item: dict[str, Any],
    *,
    mem_storage: Any,
    partition: str,
    key_prefix: str,
    vector_attr: str,
    embedder_dims: int,
    include_vectors: bool,
    include_data: bool,
) -> tuple[str, dict[str, Any]] | None:
    full_key = item.get("k", {}).get("S") or f"{item.get('pk', {}).get('S', '')}/{item.get('sk', {}).get('S', '')}"
    rel_key = (
        full_key[len(mem_storage.prefix) :]
        if full_key.startswith(mem_storage.prefix)
        else item.get("sk", {}).get("S", "")
    )
    if not rel_key.startswith(key_prefix):
        return None

    meta_dict = _unmarshal_ddb_meta(item.get("meta"))
    vec_list = item.get(vector_attr, {}).get("L") if include_vectors else None
    vector_preview: list[float] = []
    vector_l2_norm: float | None = None
    if include_vectors:
        vector_dims = len(vec_list) if isinstance(vec_list, list) else 0
        if isinstance(vec_list, list) and vec_list:
            nums = [float(elem["N"]) for elem in vec_list if isinstance(elem, dict) and "N" in elem]
            if nums:
                vector_preview = [round(v, 5) for v in nums[:8]]
                vector_l2_norm = round(math.sqrt(sum(v * v for v in nums)), 5)
        has_vector = vector_dims > 0
    else:
        meta_dims = meta_dict.get("vector_dimensions")
        vector_dims = int(meta_dims) if isinstance(meta_dims, (int, float)) and meta_dims > 0 else embedder_dims
        has_vector = vector_dims > 0

    compressed = item.get("z", {}).get("BOOL") is True
    s3_offloaded = item.get("s3", {}).get("BOOL") is True
    raw_data = item.get("data", {}).get("B") if include_data else None
    stored_bytes = len(raw_data) if isinstance(raw_data, (bytes, bytearray, memoryview)) else 0
    text_content: str | None = None
    if include_data and isinstance(raw_data, (bytes, bytearray, memoryview)):
        with contextlib.suppress(Exception):
            plain = gzip.decompress(bytes(raw_data)) if compressed else bytes(raw_data)
            text_content = plain.decode("utf-8", errors="replace")

    return rel_key, {
        "key": rel_key,
        "full_key": full_key,
        "pk": item.get("pk", {}).get("S", partition),
        "sk": item.get("sk", {}).get("S", rel_key),
        "metadata": meta_dict,
        "has_vector": has_vector,
        "vector_dimensions": vector_dims,
        "vector_l2_norm": vector_l2_norm,
        "vector_preview": vector_preview,
        "stored_bytes": stored_bytes,
        "compressed": compressed,
        "s3_offloaded": s3_offloaded,
        "content": text_content,
    }


async def _inspect_raw_memory_items(
    store: DynamoDBPaperStore,
    *,
    include_vectors: bool = False,
    include_data: bool = True,
    max_items: int = DEFAULT_OVERVIEW_CHUNK_LIMIT,
    target_keys: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Inspect a bounded page of ``library/papers`` memory items (never scanning all 25k items).

    When ``target_keys`` is provided, fetches only those specific keys via bounded ``get_item``
    calls. Otherwise executes a bounded DynamoDB ``Query`` capped at ``max_items``.
    """
    mem_storage = store.memory_storage
    table_name = getattr(mem_storage, "_table_name", "")
    vector_attr = getattr(mem_storage, "_vector_attribute", "vector")
    embedder_dims = int(getattr(store.embedder, "dimensions", None) or 0)
    key_prefix = f"memory/{store.memory_store.name}/"
    partition = mem_storage.partition_key(f"{key_prefix}0")
    full_prefix = f"{mem_storage.prefix}{key_prefix}"
    cap = max(1, int(max_items))

    inspected: dict[str, dict[str, Any]] = {}
    try:
        client = mem_storage._get_client()
        expr_names: dict[str, str] = {
            "#pk": "pk",
            "#sk": "sk",
            "#k": "k",
            "#meta": "meta",
            "#z": "z",
            "#s3": "s3",
        }
        proj_fields = ["#pk", "#sk", "#k", "#meta", "#z", "#s3"]
        if include_data:
            expr_names["#data"] = "data"
            proj_fields.append("#data")
        if include_vectors:
            expr_names["#vec"] = vector_attr
            proj_fields.append("#vec")
        projection = ", ".join(proj_fields)

        if target_keys is not None:
            bounded_keys = [k for k in target_keys if k.startswith(key_prefix)][:cap]
            sem = asyncio.Semaphore(_RAG_EVALS_CONCURRENCY)

            async def _get_one(rel_key: str) -> dict[str, Any] | None:
                async with sem:
                    def _call() -> dict[str, Any] | None:
                        resp = client.get_item(
                            TableName=table_name,
                            Key={"pk": {"S": partition}, "sk": {"S": rel_key}},
                            ProjectionExpression=projection,
                            ExpressionAttributeNames=expr_names,
                        )
                        return resp.get("Item")

                    return await asyncio.to_thread(_call)

            raw_items = [item for item in await asyncio.gather(*(_get_one(k) for k in bounded_keys)) if item]
        else:
            def _query_bounded() -> list[dict[str, Any]]:
                rows: list[dict[str, Any]] = []
                kwargs: dict[str, Any] = {
                    "TableName": table_name,
                    "KeyConditionExpression": "#pk = :pk AND begins_with(#sk, :sk)",
                    "ProjectionExpression": projection,
                    "ExpressionAttributeNames": expr_names,
                    "ExpressionAttributeValues": {
                        ":pk": {"S": partition},
                        ":sk": {"S": key_prefix},
                    },
                    "Limit": cap,
                }
                while len(rows) < cap:
                    kwargs["Limit"] = cap - len(rows)
                    resp = client.query(**kwargs)
                    rows.extend(resp.get("Items", []))
                    last_key = resp.get("LastEvaluatedKey")
                    if not last_key or len(rows) >= cap:
                        break
                    kwargs["ExclusiveStartKey"] = last_key
                return rows[:cap]

            raw_items = await asyncio.to_thread(_query_bounded)

        for item in raw_items:
            parsed = _parse_raw_memory_item(
                item,
                mem_storage=mem_storage,
                partition=partition,
                key_prefix=key_prefix,
                vector_attr=vector_attr,
                embedder_dims=embedder_dims,
                include_vectors=include_vectors,
                include_data=include_data,
            )
            if parsed is not None:
                inspected[parsed[0]] = parsed[1]
        if inspected or raw_items == []:
            return inspected
    except Exception:
        logger.warning("Direct DynamoDB memory partition inspection failed; falling back to bounded read.", exc_info=True)

    # Bounded fallback via public DynamoDBStorage API
    keys = (target_keys[:cap] if target_keys is not None else (await mem_storage.list(key_prefix))[:cap])
    sem = asyncio.Semaphore(_RAG_EVALS_CONCURRENCY)

    async def _read_one(k: str) -> bytes | None:
        async with sem:
            return await mem_storage.read(k)

    payloads = await asyncio.gather(*(_read_one(k) for k in keys))
    for rel_key, raw in zip(keys, payloads, strict=True):
        text_content = raw.decode("utf-8", errors="replace") if raw else ""
        inspected[rel_key] = {
            "key": rel_key,
            "full_key": f"{full_prefix}{rel_key[len(key_prefix):]}",
            "pk": partition,
            "sk": rel_key,
            "metadata": {},
            "has_vector": True,
            "vector_dimensions": getattr(store.embedder, "dimensions", None) or 0,
            "vector_l2_norm": None,
            "vector_preview": [],
            "stored_bytes": len(raw) if raw else 0,
            "compressed": bool(getattr(mem_storage, "_compress", False)),
            "s3_offloaded": False,
            "content": text_content,
        }
    return inspected


def _describe_embedder(embedder: Any) -> dict[str, Any]:
    return {
        "class": type(embedder).__name__,
        "model_id": getattr(embedder, "model_id", type(embedder).__name__),
        "dimensions": getattr(embedder, "dimensions", None),
        "endpoint_url": getattr(embedder, "endpoint_url", ""),
        "api_format": getattr(embedder, "resolved_format", ""),
        "supports_multimodal": callable(getattr(embedder, "embed_multimodal", None)),
    }


def _describe_reranker(reranker: Any | None) -> dict[str, Any]:
    if reranker is None:
        return {
            "enabled": False,
            "class": "None",
            "model_id": "(disabled)",
            "endpoint_url": "",
        }
    info: dict[str, Any] = {
        "enabled": True,
        "class": type(reranker).__name__,
        "model_id": getattr(reranker, "model_id", type(reranker).__name__),
        "active_model_id": getattr(reranker, "active_model_id", getattr(reranker, "model_id", "")),
        "endpoint_url": getattr(reranker, "endpoint_url", ""),
    }
    fallback_model = getattr(reranker, "fallback_model_id", "")
    if fallback_model:
        info["fallback_model_id"] = fallback_model
        info["fallback_used"] = bool(getattr(reranker, "fallback_used", False))
    rerank_region = getattr(reranker, "rerank_region", "") or getattr(
        getattr(reranker, "primary", None), "rerank_region", ""
    )
    if rerank_region:
        info["rerank_region"] = rerank_region
    return info


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def summarize_search_latencies(searches: list[RagSearchTrace]) -> dict[str, Any]:
    """Compute aggregate retrieval latency statistics across recorded RAG searches."""
    if not searches:
        return {
            "total_searches": 0,
            "avg_total_ms": 0.0,
            "p50_total_ms": 0.0,
            "p95_total_ms": 0.0,
            "avg_vector_ms": 0.0,
            "avg_bm25_ms": 0.0,
            "avg_rrf_ms": 0.0,
            "avg_rerank_ms": 0.0,
            "by_mode": {},
            "by_source": {},
        }

    totals = [s.latency.total_ms for s in searches]
    vectors = [s.latency.vector_ms for s in searches]
    bm25s = [s.latency.bm25_ms for s in searches]
    rrfs = [s.latency.rrf_ms for s in searches]
    reranks = [s.latency.rerank_ms for s in searches if s.reranker_used]

    by_mode: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for s in searches:
        by_mode[s.mode] = by_mode.get(s.mode, 0) + 1
        by_source[s.source] = by_source.get(s.source, 0) + 1

    return {
        "total_searches": len(searches),
        "avg_total_ms": round(sum(totals) / len(totals), 2),
        "p50_total_ms": _percentile(totals, 50),
        "p95_total_ms": _percentile(totals, 95),
        "avg_vector_ms": round(sum(vectors) / len(vectors), 2),
        "avg_bm25_ms": round(sum(bm25s) / len(bm25s), 2),
        "avg_rrf_ms": round(sum(rrfs) / len(rrfs), 2),
        "avg_rerank_ms": round(sum(reranks) / len(reranks), 2) if reranks else 0.0,
        "by_mode": by_mode,
        "by_source": by_source,
    }


async def _inspect_memory_from_memkeys(store: DynamoDBPaperStore) -> dict[str, dict[str, Any]]:
    """Fast O(papers) memory key manifest read avoiding 1MB-paginated vector partition scans."""
    import json as _json

    embedder_dims = int(getattr(store.embedder, "dimensions", None) or 0)
    mem_storage = store.memory_storage
    key_prefix = f"memory/{store.memory_store.name}/"
    partition = mem_storage.partition_key(f"{key_prefix}0")
    mem_keys, fact_keys = await asyncio.gather(
        store.catalog_storage.list("memkeys/"),
        store.catalog_storage.list("factmemkeys/"),
    )
    all_manifest_keys = [*mem_keys, *fact_keys]
    if not all_manifest_keys:
        return {}
    sem = asyncio.Semaphore(_RAG_EVALS_CONCURRENCY)

    async def _read(k: str) -> bytes | None:
        async with sem:
            return await store.catalog_storage.read(k)

    payloads = await asyncio.gather(*(_read(k) for k in all_manifest_keys))
    inspected: dict[str, dict[str, Any]] = {}
    for mkey, raw in zip(all_manifest_keys, payloads, strict=True):
        if not raw:
            continue
        pid = mkey.split("/", 1)[-1].removesuffix(".json")
        try:
            keys = _json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        if not isinstance(keys, list):
            continue
        for rel_key in keys:
            if not isinstance(rel_key, str) or not rel_key:
                continue
            inspected[rel_key] = {
                "key": rel_key,
                "full_key": f"{mem_storage.prefix}{rel_key}",
                "pk": partition,
                "sk": rel_key,
                "metadata": {"paper_id": pid},
                "has_vector": True,
                "vector_dimensions": embedder_dims,
                "vector_l2_norm": None,
                "vector_preview": [],
                "stored_bytes": 0,
                "compressed": bool(getattr(mem_storage, "_compress", False)),
                "s3_offloaded": False,
                "content": None,
            }
    return inspected


def _serialize_search_trace(trace: RagSearchTrace, *, compact: bool = False) -> dict[str, Any]:
    data = trace.model_dump()
    if not compact:
        return data
    for list_key in ("vector_results", "bm25_results", "rrf_results", "reranked_results"):
        hits = data.get(list_key)
        if not isinstance(hits, list):
            continue
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            content = hit.get("content")
            if isinstance(content, str) and len(content) > 280:
                hit["content"] = f"{content[:280]}..."
    return data


async def build_rag_evals_overview(
    store: DynamoDBPaperStore,
    *,
    paper_id: str | None = None,
    search_limit: int = 40,
    include_chunks: bool = True,
    chunk_limit: int | None = None,
    include_vectors: bool = False,
    compact_searches: bool = False,
) -> dict[str, Any]:
    """Collect live database structure, documents, bounded chunks, index stats, latency, and searches.

    Never scans all 25k+ vector items: uses O(papers) manifests for corpus counts, bounds raw
    chunk hydration to ``chunk_limit`` (default 200), and reports OpenSearch stats directly
    without loading an in-memory BM25Index when ``store.search_engine`` is active.
    """
    from paper_core.dynamodb_store import (
        LEXICAL_PREFIX,
        LEXICAL_VERSION_KEY,
        MAX_TEXT_CHUNKS_PER_PAPER,
        PAPERS_CATALOG_NAMESPACE,
        PAPERS_MEMORY_NAMESPACE,
        PAPERS_MEMORY_STORE_NAME,
        TEXT_CHUNK_CHARS,
    )

    t_total = time.perf_counter()
    effective_chunk_limit = (
        max(1, int(chunk_limit))
        if (chunk_limit is not None and chunk_limit > 0)
        else DEFAULT_OVERVIEW_CHUNK_LIMIT
    )

    engine = store.search_engine
    has_engine_counts = engine is not None and callable(getattr(engine, "paper_chunk_counts", None))
    has_engine_chunks = engine is not None and callable(getattr(engine, "list_chunks", None))

    async def _load_catalog() -> tuple[Any, float]:
        t0 = time.perf_counter()
        res = await asyncio.gather(
            store.alist_papers(),
            store.catalog_storage.list("meta/"),
            store.catalog_storage.list("doc/"),
            store.catalog_storage.list("raw/"),
            store.catalog_storage.list("memkeys/"),
            store.catalog_storage.list(LEXICAL_PREFIX),
            store.catalog_storage.read(LEXICAL_VERSION_KEY),
        )
        return res, round((time.perf_counter() - t0) * 1000, 2)

    async def _load_memory_or_engine_counts() -> tuple[
        dict[str, dict[str, Any]],
        dict[str, int] | None,
        float,
    ]:
        t0 = time.perf_counter()
        if has_engine_counts and engine is not None:
            counts_by_paper = await engine.paper_chunk_counts()  # type: ignore[attr-defined]
            return {}, counts_by_paper, round((time.perf_counter() - t0) * 1000, 2)
        if engine is not None:
            return {}, None, round((time.perf_counter() - t0) * 1000, 2)
        res = await _inspect_memory_from_memkeys(store)
        return res, None, round((time.perf_counter() - t0) * 1000, 2)

    async def _load_bm25_or_engine() -> tuple[BM25Index | None, dict[str, Any] | None, float]:
        t0 = time.perf_counter()
        if engine is not None:
            stats_fn = getattr(engine, "index_stats", None)
            if callable(stats_fn):
                stats = await stats_fn()
            else:
                stats = {
                    "backend": engine.backend_name,
                    "index_name": getattr(
                        engine,
                        "index_name",
                        getattr(engine, "collection_name", ""),
                    ),
                }
            return None, stats, round((time.perf_counter() - t0) * 1000, 2)
        idx = await store._load_bm25_index()
        return idx, None, round((time.perf_counter() - t0) * 1000, 2)

    async def _load_searches() -> tuple[list[RagSearchTrace], float]:
        t0 = time.perf_counter()
        res = await store.alist_rag_searches(limit=search_limit)
        return res, round((time.perf_counter() - t0) * 1000, 2)

    (
        ((papers, meta_keys, doc_keys, raw_keys, memkeys_keys, lexical_keys, lexical_ver_raw), catalog_list_ms),
        (memory_items, engine_paper_counts, memory_inspect_ms),
        (bm25_index, search_engine_stats, bm25_load_ms),
        (recent_searches, searches_load_ms),
        search_keys,
    ) = await asyncio.gather(
        _load_catalog(),
        _load_memory_or_engine_counts(),
        _load_bm25_or_engine(),
        _load_searches(),
        store.rag_search_store._storage.list(RAG_SEARCH_PREFIX),
    )

    papers_by_id = {p.paper_id: p for p in papers}
    per_paper_vector_counts: dict[str, int] = {}
    per_paper_lexical_counts: dict[str, int] = {}
    per_paper_chunk_chars: dict[str, int] = {}
    chunks: list[dict[str, Any]] = []
    chunks_truncated = False
    matching_chunk_count = 0
    total_vector_chunks = 0
    total_lexical_chunks = 0

    if engine is not None:
        if engine_paper_counts is not None:
            per_paper_vector_counts = dict(engine_paper_counts)
            per_paper_lexical_counts = dict(engine_paper_counts)
        os_doc_count = int((search_engine_stats or {}).get("doc_count") or 0)
        if paper_id:
            matching_chunk_count = per_paper_vector_counts.get(paper_id, 0)
        else:
            matching_chunk_count = os_doc_count or sum(per_paper_vector_counts.values())
        total_vector_chunks = matching_chunk_count
        total_lexical_chunks = matching_chunk_count

        if include_chunks and has_engine_chunks:
            t_chunks = time.perf_counter()
            raw_os_chunks, os_total_hits = await engine.list_chunks(  # type: ignore[attr-defined]
                paper_id=paper_id,
                limit=effective_chunk_limit,
            )
            memory_inspect_ms = round(memory_inspect_ms + (time.perf_counter() - t_chunks) * 1000, 2)
            if os_total_hits > 0:
                if paper_id or matching_chunk_count == 0:
                    matching_chunk_count = os_total_hits
                if not paper_id:
                    total_vector_chunks = max(total_vector_chunks, os_total_hits)
                    total_lexical_chunks = max(total_lexical_chunks, os_total_hits)
            chunks_truncated = os_total_hits > len(raw_os_chunks)

            def _os_sort_key(row: dict[str, Any]) -> tuple[str, int, int, str]:
                meta = row.get("metadata") or {}
                ctype = str(meta.get("chunk_type") or "unknown")
                cidx = meta.get("chunk_index")
                return (
                    str(row.get("paper_id") or meta.get("paper_id") or ""),
                    0 if "profile" in ctype else 1,
                    cidx if isinstance(cidx, int) else -1,
                    str(row.get("key") or ""),
                )

            idx_name = str(
                (search_engine_stats or {}).get("index_name")
                or getattr(engine, "index_name", "paper_chunks")
            )
            for row in sorted(raw_os_chunks, key=_os_sort_key):
                meta = dict(row.get("metadata") or {})
                pid = str(row.get("paper_id") or meta.get("paper_id") or "")
                content = str(row.get("content") or "")
                key = str(row.get("key") or "")
                paper_meta = papers_by_id.get(pid)
                if pid and content:
                    per_paper_chunk_chars[pid] = per_paper_chunk_chars.get(pid, 0) + len(content)
                chunks.append(
                    {
                        "key": key,
                        "full_key": f"{idx_name}/{key}",
                        "pk": idx_name,
                        "sk": key,
                        "paper_id": pid,
                        "title": str(meta.get("title") or (paper_meta.title if paper_meta else "")),
                        "chunk_type": str(meta.get("chunk_type") or "unknown"),
                        "page_number": meta.get("page_number"),
                        "chunk_index": meta.get("chunk_index"),
                        "content": content,
                        "char_count": len(content),
                        "word_count": len(content.split()),
                        "metadata": meta,
                        "vector_indexed": True,
                        "vector_dimensions": int(
                            row.get("vector_dimensions")
                            or getattr(store.embedder, "dimensions", None)
                            or 0
                        ),
                        "vector_l2_norm": None,
                        "vector_preview": [],
                        "stored_bytes": len(content.encode("utf-8")),
                        "compressed": False,
                        "s3_offloaded": False,
                        "lexical_indexed": True,
                        "bm25": None,
                    }
                )
    else:
        # Index active lexical documents by key (when local BM25 is active)
        lexical_by_key = (
            {doc.key: doc for doc in bm25_index.active_documents()}
            if bm25_index is not None
            else {}
        )
        all_chunk_keys = list(dict.fromkeys([*memory_items.keys(), *lexical_by_key.keys()]))
        matching_keys: list[str] = []
        for key in all_chunk_keys:
            mem_info = memory_items.get(key)
            lex_doc = lexical_by_key.get(key)

            merged_meta: dict[str, Any] = {}
            if lex_doc and lex_doc.metadata:
                merged_meta.update(lex_doc.metadata)
            if mem_info and mem_info.get("metadata"):
                merged_meta.update(mem_info["metadata"])

            pid = str(merged_meta.get("paper_id") or "")
            if mem_info is not None and pid:
                per_paper_vector_counts[pid] = per_paper_vector_counts.get(pid, 0) + 1
            if lex_doc is not None and pid:
                per_paper_lexical_counts[pid] = per_paper_lexical_counts.get(pid, 0) + 1

            content = (
                (mem_info.get("content") if mem_info else None)
                or (lex_doc.content if lex_doc else "")
                or ""
            )
            if pid and content:
                per_paper_chunk_chars[pid] = per_paper_chunk_chars.get(pid, 0) + len(content)

            if paper_id and pid != paper_id:
                continue
            matching_keys.append(key)

        matching_chunk_count = len(matching_keys)
        total_vector_chunks = (
            per_paper_vector_counts.get(paper_id, 0)
            if paper_id
            else len(memory_items)
        )
        total_lexical_chunks = (
            per_paper_lexical_counts.get(paper_id, 0)
            if paper_id
            else len(lexical_by_key)
        )

        if include_chunks and matching_keys:
            # Sort deterministically before truncating to a bounded page of keys.
            def _sort_key(k: str) -> tuple[str, int, int, str]:
                mem_info = memory_items.get(k) or {}
                lex_doc = lexical_by_key.get(k)
                meta: dict[str, Any] = {}
                if lex_doc and lex_doc.metadata:
                    meta.update(lex_doc.metadata)
                if mem_info.get("metadata"):
                    meta.update(mem_info["metadata"])
                ctype = str(meta.get("chunk_type") or "unknown")
                cidx = meta.get("chunk_index")
                return (
                    str(meta.get("paper_id") or ""),
                    0 if "profile" in ctype else 1,
                    cidx if isinstance(cidx, int) else -1,
                    k,
                )

            ordered_matching = sorted(matching_keys, key=_sort_key)
            if len(ordered_matching) > effective_chunk_limit:
                chunks_truncated = True
            page_keys = ordered_matching[:effective_chunk_limit]

            # Only fetch raw DynamoDB items for the bounded page when vectors or missing text are needed.
            keys_needing_raw = (
                page_keys
                if include_vectors
                else [k for k in page_keys if k not in lexical_by_key and k in memory_items]
            )
            if keys_needing_raw:
                t_raw = time.perf_counter()
                hydrated = await _inspect_raw_memory_items(
                    store,
                    include_vectors=include_vectors,
                    include_data=True,
                    max_items=len(keys_needing_raw),
                    target_keys=keys_needing_raw,
                )
                memory_items.update(hydrated)
                memory_inspect_ms = round(memory_inspect_ms + (time.perf_counter() - t_raw) * 1000, 2)

            for key in page_keys:
                mem_info = memory_items.get(key)
                lex_doc = lexical_by_key.get(key)
                merged_meta = {}
                if lex_doc and lex_doc.metadata:
                    merged_meta.update(lex_doc.metadata)
                if mem_info and mem_info.get("metadata"):
                    merged_meta.update(mem_info["metadata"])
                pid = str(merged_meta.get("paper_id") or "")
                content = (
                    (mem_info.get("content") if mem_info else None)
                    or (lex_doc.content if lex_doc else "")
                    or ""
                )
                bm25_doc_stats = (
                    bm25_index.inspect_document(key, top_terms_limit=20)
                    if (bm25_index is not None and lex_doc is not None)
                    else None
                )
                paper_meta = papers_by_id.get(pid)
                chunks.append(
                    {
                        "key": key,
                        "full_key": (mem_info or {}).get("full_key") or f"{PAPERS_MEMORY_NAMESPACE}/{key}",
                        "pk": (mem_info or {}).get("pk") or PAPERS_MEMORY_NAMESPACE,
                        "sk": (mem_info or {}).get("sk") or key,
                        "paper_id": pid,
                        "title": str(merged_meta.get("title") or (paper_meta.title if paper_meta else "")),
                        "chunk_type": str(merged_meta.get("chunk_type") or "unknown"),
                        "page_number": merged_meta.get("page_number"),
                        "chunk_index": merged_meta.get("chunk_index"),
                        "content": content,
                        "char_count": len(content),
                        "word_count": len(content.split()),
                        "metadata": merged_meta,
                        "vector_indexed": bool(mem_info and mem_info.get("has_vector")),
                        "vector_dimensions": (mem_info or {}).get("vector_dimensions", 0),
                        "vector_l2_norm": (mem_info or {}).get("vector_l2_norm"),
                        "vector_preview": (mem_info or {}).get("vector_preview", []),
                        "stored_bytes": (mem_info or {}).get("stored_bytes", 0),
                        "compressed": bool((mem_info or {}).get("compressed", False)),
                        "s3_offloaded": bool((mem_info or {}).get("s3_offloaded", False)),
                        "lexical_indexed": lex_doc is not None,
                        "bm25": bm25_doc_stats,
                    }
                )

    documents_payload: list[dict[str, Any]] = []
    for paper in papers:
        vec_cnt = per_paper_vector_counts.get(paper.paper_id, 0)
        lex_cnt = per_paper_lexical_counts.get(paper.paper_id, 0)
        if engine is not None and engine_paper_counts is not None:
            in_sync = vec_cnt > 0
        elif engine is not None:
            in_sync = True
        else:
            in_sync = vec_cnt == lex_cnt and vec_cnt > 0
        documents_payload.append(
            {
                **paper.model_dump(),
                "vector_chunk_count": vec_cnt,
                "lexical_chunk_count": lex_cnt,
                "total_chunk_chars": per_paper_chunk_chars.get(paper.paper_id, 0),
                "in_sync": in_sync,
            }
        )

    base_storage = store.base_storage
    table_name = getattr(base_storage, "_table_name", "(unknown)")
    index_name = getattr(base_storage, "_index_name", "vector_index")
    s3_bucket = getattr(base_storage, "_s3_bucket", None) or "(local-offload)"
    s3_prefix = getattr(base_storage, "_s3_prefix", "agent-storage/")
    compressed_enabled = bool(getattr(base_storage, "_compress", False))
    ttl_attr = getattr(base_storage, "_ttl_attribute", "expireAt")

    storage_engine_desc = (
        f"Amazon {engine.backend_name.title()} Hybrid Search + strands-dynamodb-storage"
        if engine is not None
        else "strands-dynamodb-storage (DynamoDBStorage + DynamoDBMemoryStore)"
    )

    database_structure: dict[str, Any] = {
        "storage_engine": storage_engine_desc,
        "table_name": table_name,
        "vector_index": {
            "index_name": (
                search_engine_stats.get("index_name", index_name)
                if search_engine_stats
                else index_name
            ),
            "vector_attribute": getattr(base_storage, "_vector_attribute", "vector"),
            "distance_function": (
                "COSINE (FAISS HNSW innerproduct on unit vectors)"
                if engine is not None
                else "COSINE"
            ),
            "dimensions": getattr(store.embedder, "dimensions", None),
            "partition_key": (
                str(search_engine_stats.get("index_name", "paper_chunks"))
                if search_engine_stats
                else "pk"
            ),
            "projection": "FAISS HNSW + Lucene BM25" if engine is not None else "ALL",
        },
        "s3_offload": {
            "bucket": s3_bucket,
            "prefix": s3_prefix,
            "threshold_bytes": 380_000,
            "compression": "gzip" if compressed_enabled else "none",
        },
        "retrieval_pipeline": {
            "backend": engine.backend_name if engine else "dynamodb",
            "retrieval_mode": store.retrieval_mode,
            "default_search_results": store._default_search_results,
            "rerank_candidates": store._rerank_candidates,
            "bm25_candidates": store._bm25_candidates,
            "rrf_k": 60,
            "text_chunk_chars": TEXT_CHUNK_CHARS,
            "max_text_chunks_per_paper": MAX_TEXT_CHUNKS_PER_PAPER,
            "skip_reference_embeddings": bool(getattr(store, "_skip_reference_embeddings", True)),
            "embedder": _describe_embedder(store.embedder),
            "reranker": _describe_reranker(store.reranker),
        },
        "item_attributes": [
            {"name": "pk", "type": "S (HASH)", "description": "Partition key (first 2 key path segments, e.g. 'papers/catalog', 'library/papers')"},
            {"name": "sk", "type": "S (RANGE)", "description": "Sort key (remainder of key path, e.g. 'memory/papers/<sha256[:32]>')"},
            {"name": "k", "type": "S", "description": "Full normalized storage key"},
            {"name": "data", "type": "B", "description": "Inline payload bytes (gzip-compressed when smaller)"},
            {"name": "s3", "type": "BOOL", "description": "True when payload > 380 KB and offloaded to S3"},
            {"name": "z", "type": "BOOL", "description": "True when payload is gzip-compressed"},
            {"name": "vector", "type": "L<N>", "description": "Inline embedding vector indexed by DynamoDB native vector_index"},
            {"name": "meta", "type": "M", "description": "Flat chunk metadata map (paper_id, title, chunk_type, page_number, ...)"},
            {"name": ttl_attr, "type": "N", "description": "Optional epoch-seconds TTL attribute"},
        ],
        "namespaces": [
            {
                "namespace": PAPERS_CATALOG_NAMESPACE,
                "pk": PAPERS_CATALOG_NAMESPACE,
                "prefix": "meta/",
                "purpose": "Lightweight PaperMetadata JSON catalog records",
                "item_count": len(meta_keys),
                "sample_keys": meta_keys[:5],
            },
            {
                "namespace": PAPERS_CATALOG_NAMESPACE,
                "pk": PAPERS_CATALOG_NAMESPACE,
                "prefix": "doc/",
                "purpose": "Full PaperDocument JSON (metadata + extracted logical pages)",
                "item_count": len(doc_keys),
                "sample_keys": doc_keys[:5],
            },
            {
                "namespace": PAPERS_CATALOG_NAMESPACE,
                "pk": PAPERS_CATALOG_NAMESPACE,
                "prefix": "raw/",
                "purpose": "Raw uploaded PDF / image / text bytes (S3-offloaded if >380 KB)",
                "item_count": len(raw_keys),
                "sample_keys": raw_keys[:5],
            },
            {
                "namespace": PAPERS_CATALOG_NAMESPACE,
                "pk": PAPERS_CATALOG_NAMESPACE,
                "prefix": "memkeys/",
                "purpose": "Legacy DynamoDB per-paper manifest of vector memory keys",
                "item_count": len(memkeys_keys),
                "sample_keys": memkeys_keys[:5],
            },
            {
                "namespace": PAPERS_CATALOG_NAMESPACE,
                "pk": PAPERS_CATALOG_NAMESPACE,
                "prefix": LEXICAL_PREFIX,
                "purpose": "Legacy DynamoDB per-paper lexical payloads (local BM25 fallback)",
                "item_count": len(lexical_keys),
                "sample_keys": lexical_keys[:5],
            },
            {
                "namespace": (
                    str(search_engine_stats.get("index_name", "paper_chunks"))
                    if search_engine_stats is not None
                    else PAPERS_MEMORY_NAMESPACE
                ),
                "pk": (
                    f"opensearch:{search_engine_stats.get('index_name', 'paper_chunks')}"
                    if search_engine_stats is not None
                    else PAPERS_MEMORY_NAMESPACE
                ),
                "prefix": (
                    "FAISS HNSW + Lucene BM25"
                    if search_engine_stats is not None
                    else f"memory/{PAPERS_MEMORY_STORE_NAME}/"
                ),
                "purpose": (
                    "Active OpenSearch hybrid index storing embedded vectors and Lucene BM25 text chunks"
                    if search_engine_stats is not None
                    else "Embedded vector chunks + inline metadata indexed by DynamoDB vector_index"
                ),
                "item_count": (
                    int(search_engine_stats.get("doc_count", 0))
                    if search_engine_stats is not None
                    else len(memory_items)
                ),
                "sample_keys": [c["key"] for c in chunks[:5]] or list(memory_items.keys())[:5],
            },
            {
                "namespace": RAG_SEARCHES_NAMESPACE,
                "pk": RAG_SEARCHES_NAMESPACE,
                "prefix": RAG_SEARCH_PREFIX,
                "purpose": "Persisted RAG search evaluation traces (vector, BM25, RRF, rerank, latencies)",
                "item_count": len(search_keys),
                "sample_keys": search_keys[:5],
            },
        ],
    }
    if search_engine_stats is not None:
        database_structure["search_engine"] = search_engine_stats

    if bm25_index is not None:
        bm25_payload = bm25_index.inspect_index(top_terms_limit=120)
        bm25_payload["lexical_version"] = (
            lexical_ver_raw.decode("utf-8", errors="replace") if lexical_ver_raw else "(unset)"
        )
        bm25_payload["load_latency_ms"] = bm25_load_ms
    else:
        assert search_engine_stats is not None
        lucene_english_stopwords = [
            "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if",
            "in", "into", "is", "it", "no", "not", "of", "on", "or", "such",
            "that", "the", "their", "then", "there", "these", "they", "this",
            "to", "was", "will", "with",
        ]
        bm25_payload = {
            "algorithm": "Amazon OpenSearch Lucene BM25 + FAISS HNSW",
            "managed_by": search_engine_stats.get("backend", "opensearch"),
            "opensearch_stats": search_engine_stats,
            "parameters": {
                "k1": 1.2,
                "b": 0.75,
                "idf_formula": "ln(1 + (N - df + 0.5) / (df + 0.5))",
                "score_formula": "sum(IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl)))",
                "analyzer": "english",
                "fields": "title^2.0, content (multi_match best_fields)",
                "tokenizer_regex": "Lucene StandardTokenizer (UAX #29)",
                "sub_token_splitting": "Lucene english analyzer (possessive, lowercase, stopwords, Porter stemmer)",
                "stopword_count": len(lucene_english_stopwords),
                "stopwords_sample": lucene_english_stopwords,
                "hybrid_mode": "Parallel FAISS k-NN + Lucene BM25 -> RRF (k=60)",
                "hybrid_pipeline": search_engine_stats.get("hybrid_pipeline", ""),
                "hybrid_pipeline_active": bool(search_engine_stats.get("hybrid_pipeline_active", False)),
            },
            "corpus_stats": {
                "doc_count": int(search_engine_stats.get("doc_count", 0)),
                "deleted_count": int(search_engine_stats.get("deleted_count", 0)),
                "store_size_bytes": int(search_engine_stats.get("store_size_bytes", 0)),
                "indexed_papers": len(engine_paper_counts or {}),
                "vocab_size": 0,
                "total_tokens": 0,
                "avg_doc_len": 0.0,
                "min_doc_len": 0,
                "max_doc_len": 0,
            },
            "top_terms": [],
            "lexical_version": f"{search_engine_stats.get('backend', 'opensearch')}-managed",
            "load_latency_ms": bm25_load_ms,
        }

    total_ms = round((time.perf_counter() - t_total) * 1000, 2)
    total_chunks_reported = (
        int(search_engine_stats.get("doc_count", matching_chunk_count))
        if (search_engine_stats is not None and not paper_id and matching_chunk_count == 0)
        else matching_chunk_count
    )

    return {
        "measured_at_ms": int(time.time() * 1000),
        "filter_paper_id": paper_id,
        "latency_ms": {
            "catalog_list_ms": catalog_list_ms,
            "memory_inspect_ms": memory_inspect_ms,
            "bm25_load_ms": bm25_load_ms,
            "searches_load_ms": searches_load_ms,
            "total_ms": total_ms,
        },
        "database_structure": database_structure,
        "documents": documents_payload,
        "total_chunks": total_chunks_reported,
        "total_vector_chunks": total_vector_chunks,
        "total_lexical_chunks": total_lexical_chunks,
        "chunks_truncated": chunks_truncated,
        "chunks": chunks,
        "bm25_index": bm25_payload,
        "search_latency_summary": summarize_search_latencies(recent_searches),
        "recent_searches": [
            _serialize_search_trace(s, compact=(compact_searches and idx > 0))
            for idx, s in enumerate(recent_searches)
        ],
    }

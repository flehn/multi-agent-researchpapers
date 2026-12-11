"""Paper storage & semantic retrieval backed exclusively by aws/strands-dynamodb-storage.

Architecture:
- One shared ``DynamoDBStorage`` table (lowercase ``pk`` / ``sk`` + ``vector_index`` + S3 offload)
  serves:
  1. Paper catalog metadata, parsed documents, and raw PDF/image bytes under ``papers/catalog/``
     (values >380 KB automatically offload to S3 via ``DynamoDBStorage(s3_bucket=...)``).
  2. Semantic vector search via ``DynamoDBMemoryStore`` under ``library/papers/`` (dedicated
     partition ``pk = "library/papers"``), wired directly into Strands ``MemoryManager``.
  3. Agent session snapshots under ``session/<id>/`` via ``SnapshotSessionManager``.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import hashlib
import io
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from strands.memory import (
    MemoryEntry,
    MemoryInjectionConfig,
    MemoryManager,
    MemoryStore,
    SearchOptions,
)
from strands_dynamodb_storage import DynamoDBMemoryStore, DynamoDBStorage, Embedder

from paper_core.bm25 import BM25Index, LexicalDocument, reciprocal_rank_fusion
from paper_core.embedder import DEFAULT_NEMOTRON_DIMENSIONS, LocalHashEmbedder
from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata
from paper_core.rag_evals import (
    RagEvalSearchStore,
    RagSearchHit,
    RagSearchLatency,
    RagSearchTrace,
    build_rag_evals_overview,
)
from paper_core.store import PaperStore

logger = logging.getLogger(__name__)

PAPERS_CATALOG_NAMESPACE = "papers/catalog"
LEXICAL_PREFIX = "lexical/"
LEXICAL_VERSION_KEY = "lexical_version"
RETRIEVAL_MODES = ("hybrid", "vector")
# Per-search modes the agent can pick when refining a query.
SEARCH_MODES = ("hybrid", "semantic", "keyword")
PAPERS_MEMORY_NAMESPACE = "library/papers"
PAPERS_MEMORY_STORE_NAME = "papers"
MAX_TEXT_CHUNKS_PER_PAPER = 16
TEXT_CHUNK_CHARS = 3200


def _run_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Safely execute a coroutine from synchronous code, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Local / offline AWS client adapters so strands-dynamodb-storage runs for real
# in local development and automated unit tests (zero dual storage code paths).
# ---------------------------------------------------------------------------


def _serialize_ddb_attr(attr: dict[str, Any]) -> dict[str, Any]:
    if "B" in attr:
        raw = attr["B"]
        data = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else str(raw).encode("utf-8")
        return {"B_b64": base64.b64encode(data).decode("ascii")}
    if "M" in attr:
        return {"M": {k: _serialize_ddb_attr(v) for k, v in attr["M"].items()}}
    if "L" in attr:
        return {"L": [_serialize_ddb_attr(v) for v in attr["L"]]}
    return dict(attr)


def _deserialize_ddb_attr(attr: dict[str, Any]) -> dict[str, Any]:
    if "B_b64" in attr:
        return {"B": base64.b64decode(attr["B_b64"])}
    if "M" in attr:
        return {"M": {k: _deserialize_ddb_attr(v) for k, v in attr["M"].items()}}
    if "L" in attr:
        return {"L": [_deserialize_ddb_attr(v) for v in attr["L"]]}
    return dict(attr)


def _unmarshal_meta(attr: dict[str, Any] | None) -> dict[str, Any] | None:
    if attr is None or "M" not in attr:
        return None
    out: dict[str, Any] = {}
    for key, value in attr["M"].items():
        if "BOOL" in value:
            out[key] = value["BOOL"]
        elif "N" in value:
            raw = value["N"]
            num = float(raw)
            out[key] = int(num) if num.is_integer() and "." not in raw and "e" not in raw.lower() else num
        else:
            out[key] = value.get("S")
    return out


class LocalDynamoDBClient:
    """Low-level boto3 DynamoDB client stand-in (pk/sk + optional disk persistence) for DynamoDBStorage."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._tables: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        self._persist_path = persist_path
        if self._persist_path is not None and self._persist_path.exists():
            self._load_from_disk()

    def _load_from_disk(self) -> None:
        assert self._persist_path is not None
        try:
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        for table_name, rows in raw.items():
            table: dict[tuple[str, str], dict[str, Any]] = {}
            for row in rows:
                item = {k: _deserialize_ddb_attr(v) for k, v in row.items()}
                table[(item["pk"]["S"], item["sk"]["S"])] = item
            self._tables[table_name] = table

    def _flush_to_disk(self) -> None:
        if self._persist_path is None:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = {
            table_name: [
                {k: _serialize_ddb_attr(v) for k, v in item.items()}
                for item in table.values()
            ]
            for table_name, table in self._tables.items()
        }
        tmp = self._persist_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(serialized), encoding="utf-8")
        tmp.replace(self._persist_path)

    def put_item(
        self,
        *,
        TableName: str,
        Item: dict[str, Any],
        ReturnValues: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            table = self._tables.setdefault(TableName, {})
            key = (Item["pk"]["S"], Item["sk"]["S"])
            old = table.get(key)
            table[key] = dict(Item)
            self._flush_to_disk()
            if ReturnValues == "ALL_OLD" and old is not None:
                return {"Attributes": dict(old)}
            return {}

    def get_item(self, *, TableName: str, Key: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        with self._lock:
            item = self._tables.get(TableName, {}).get((Key["pk"]["S"], Key["sk"]["S"]))
            return {"Item": dict(item)} if item is not None else {}

    def delete_item(
        self,
        *,
        TableName: str,
        Key: dict[str, Any],
        ReturnValues: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            old = self._tables.get(TableName, {}).pop((Key["pk"]["S"], Key["sk"]["S"]), None)
            self._flush_to_disk()
            if ReturnValues == "ALL_OLD" and old is not None:
                return {"Attributes": dict(old)}
            return {}

    def query(
        self,
        *,
        TableName: str,
        KeyConditionExpression: str,
        ExpressionAttributeNames: dict[str, str],
        ExpressionAttributeValues: dict[str, Any],
        FilterExpression: str | None = None,
        Limit: int | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        with self._lock:
            table = self._tables.get(TableName, {})
            target_pk = ExpressionAttributeValues[":pk"]["S"]
            sk_prefix = (
                ExpressionAttributeValues[":sk"]["S"]
                if "begins_with" in KeyConditionExpression and ":sk" in ExpressionAttributeValues
                else None
            )
            sk_between = (
                (ExpressionAttributeValues[":from"]["S"], ExpressionAttributeValues[":to"]["S"])
                if "BETWEEN" in KeyConditionExpression
                else None
            )
            now_val = (
                float(ExpressionAttributeValues[":now"]["N"])
                if FilterExpression and ":now" in ExpressionAttributeValues
                else None
            )
            ttl_attr = ExpressionAttributeNames.get("#ttl")

            matched: list[tuple[str, dict[str, Any]]] = []
            for (pk, sk), item in table.items():
                if pk != target_pk:
                    continue
                if sk_prefix is not None and not sk.startswith(sk_prefix):
                    continue
                if sk_between is not None and not (sk_between[0] <= sk <= sk_between[1]):
                    continue
                if now_val is not None and ttl_attr and ttl_attr in item:
                    try:
                        if float(item[ttl_attr]["N"]) <= now_val:
                            continue
                    except (KeyError, TypeError, ValueError):
                        pass
                matched.append((sk, dict(item)))

            matched.sort(key=lambda pair: pair[0])
            items = [item for _, item in matched]
            if Limit is not None:
                items = items[:Limit]
            return {"Items": items}

    def all_items(self, table_name: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._tables.get(table_name, {}).values()]


class LocalS3Client:
    """Low-level boto3 S3 client stand-in (optional disk persistence) for DynamoDBStorage S3 offload."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._root = root_dir
        self._objects: dict[tuple[str, str], bytes] = {}
        if self._root is not None:
            self._root.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, bucket: str, key: str) -> Path:
        assert self._root is not None
        digest = hashlib.sha256(f"{bucket}/{key}".encode()).hexdigest()
        return self._root / f"{digest}.bin"

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs: Any) -> dict[str, Any]:
        raw = bytes(Body) if isinstance(Body, (bytes, bytearray, memoryview)) else str(Body).encode("utf-8")
        with self._lock:
            if self._root is not None:
                self._blob_path(Bucket, Key).write_bytes(raw)
            else:
                self._objects[(Bucket, Key)] = raw
        return {}

    def get_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> dict[str, Any]:
        with self._lock:
            if self._root is not None:
                path = self._blob_path(Bucket, Key)
                if not path.exists():
                    raise KeyError(f"s3://{Bucket}/{Key} not found")
                data = path.read_bytes()
            else:
                if (Bucket, Key) not in self._objects:
                    raise KeyError(f"s3://{Bucket}/{Key} not found")
                data = self._objects[(Bucket, Key)]
        return {"Body": io.BytesIO(data)}

    def delete_object(self, *, Bucket: str, Key: str, **_kwargs: Any) -> dict[str, Any]:
        with self._lock:
            if self._root is not None:
                self._blob_path(Bucket, Key).unlink(missing_ok=True)
            else:
                self._objects.pop((Bucket, Key), None)
        return {}


def _cosine_distance(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 2.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - (dot / (na * nb))


def make_local_vector_search_adapter(ddb_client: LocalDynamoDBClient, ttl_attribute: str = "expireAt"):
    """Create a ``VectorSearchAdapter`` executing exact COSINE distance over ``LocalDynamoDBClient``."""

    async def _search(params: dict[str, Any]) -> list[dict[str, Any]]:
        table_name = str(params["table_name"])
        vector_attr = str(params.get("vector_attribute") or "vector")
        query_vec = [float(x) for x in params["vector"]]
        top_k = int(params["top_k"])
        target_pk = params.get("pk")
        meta_filter = params.get("filter")

        scored: list[tuple[float, dict[str, Any]]] = []
        for item in ddb_client.all_items(table_name):
            if target_pk is not None and item.get("pk", {}).get("S") != target_pk:
                continue
            raw_vec = item.get(vector_attr, {}).get("L")
            if not raw_vec:
                continue
            item_vec = [float(elem["N"]) for elem in raw_vec if "N" in elem]
            if len(item_vec) != len(query_vec):
                continue
            meta = _unmarshal_meta(item.get("meta"))
            if isinstance(meta_filter, dict) and (
                meta is None or not all(meta.get(k) == v for k, v in meta_filter.items())
            ):
                continue
            dist = _cosine_distance(query_vec, item_vec)
            match: dict[str, Any] = {
                "key": item["k"]["S"],
                "score": dist,
            }
            if meta is not None:
                match["metadata"] = meta
            if ttl_attribute in item and "N" in item[ttl_attribute]:
                match["expire_at"] = float(item[ttl_attribute]["N"])
            scored.append((dist, match))

        scored.sort(key=lambda pair: pair[0])
        return [match for _, match in scored[:top_k]]

    return _search


# ---------------------------------------------------------------------------
# Scoped hybrid retriever over DynamoDBMemoryStore (vector) + BM25 (lexical),
# merged by RRF and a second-stage reranker, preserving UI paper_ids scoping.
# ---------------------------------------------------------------------------

LexicalSearchFn = Callable[[str, int, "set[str] | None"], Awaitable[list[tuple[LexicalDocument, float]]]]
LexicalSearchExplainedFn = Callable[
    [str, int, "set[str] | None"],
    Awaitable[tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]], float, float]],
]
SearchTraceHook = Callable[[RagSearchTrace], Awaitable[None]]


def _entry_key(entry: MemoryEntry) -> str:
    meta = entry.metadata or {}
    key = meta.get("_key")
    if isinstance(key, str) and key:
        return key
    return f"memory/{PAPERS_MEMORY_STORE_NAME}/{_content_hash(entry.content)}"


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]


def _public_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (meta or {}).items() if not str(k).startswith("_")}


def _opt_float(value: Any, digits: int = 6) -> float | None:
    try:
        return None if value is None else round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _opt_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _cosine_similarity_from_distance(dist: float | None) -> float | None:
    if dist is None:
        return None
    return round(1.0 - dist, 6)


class ScopedDynamoDBMemoryStore(MemoryStore):
    """Read-only hybrid view of ``DynamoDBMemoryStore`` with paper scoping, reranking, and RAG tracing.

    Retrieval pipeline (``retrieval_mode="hybrid"``):

    1. Dense: ``DynamoDBMemoryStore.search`` (DynamoDB ``SearchVectors``, Nemotron embeddings).
    2. Sparse: Okapi BM25 over the same passages (persisted in ``DynamoDBStorage``).
    3. Union + dedupe by storage key, ordered by Reciprocal Rank Fusion (RRF).
    4. The second-stage reranker scores the merged candidate pool and returns the final top-k.
       If the reranker is disabled or fails open, the RRF order is used.
    """

    def __init__(
        self,
        inner: DynamoDBMemoryStore,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int = 5,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
        lexical_search: LexicalSearchFn | None = None,
        lexical_search_explained: LexicalSearchExplainedFn | None = None,
        bm25_candidates: int | None = None,
        rrf_k: int = 60,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        on_search_trace: SearchTraceHook | None = None,
    ) -> None:
        self.name = inner.name
        self.description = inner.description
        self.max_search_results = max_search_results
        self.writable = False
        self.extraction = None
        self._inner = inner
        self._allowed = set(allowed_paper_ids) if allowed_paper_ids else None
        self._reranker = reranker
        self._rerank_candidates = max(1, int(rerank_candidates))
        self._lexical_search = lexical_search
        self._lexical_search_explained = lexical_search_explained
        self._bm25_candidates = max(1, int(bm25_candidates or rerank_candidates))
        self._rrf_k = rrf_k
        self._excluded = set(excluded_paper_ids) if excluded_paper_ids else None
        self._trace_source = trace_source
        self._session_id = session_id
        self._trace_id = trace_id
        self._on_search_trace = on_search_trace
        has_lexical = lexical_search is not None or lexical_search_explained is not None
        default_mode = "hybrid" if has_lexical else "semantic"
        resolved = (mode or default_mode).strip().lower()
        if resolved not in SEARCH_MODES:
            raise ValueError(f"search mode must be one of {SEARCH_MODES}; got {mode!r}")
        if resolved in ("hybrid", "keyword") and not has_lexical:
            resolved = "semantic"  # BM25 disabled (RETRIEVAL_MODE=vector): degrade gracefully
        self.mode = resolved

    def _passes(self, meta: dict[str, Any] | None) -> bool:
        pid = (meta or {}).get("paper_id")
        if self._allowed is not None and pid not in self._allowed:
            return False
        return not (self._excluded is not None and pid in self._excluded)

    async def _vector_search(self, query: str, target: int) -> tuple[list[MemoryEntry], float]:
        started = time.perf_counter()
        if self._allowed is None and self._excluded is None:
            entries = await self._inner.search(query, {"max_search_results": min(100, target)})
        else:
            overfetch = min(100, max(target * 5, 25))
            raw_entries = await self._inner.search(query, {"max_search_results": overfetch})
            entries = [e for e in raw_entries if self._passes(e.metadata)][:target]
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return entries, elapsed_ms

    async def _bm25_search(
        self, query: str
    ) -> tuple[
        dict[str, Any],
        list[tuple[LexicalDocument, float, dict[str, Any] | None]],
        float,
        float,
        float,
    ]:
        if self._lexical_search is None and self._lexical_search_explained is None:
            return {}, [], 0.0, 0.0, 0.0
        started = time.perf_counter()
        try:
            top_k = self._bm25_candidates * (3 if self._excluded else 1)
            if self._lexical_search_explained is not None:
                query_analysis, raw_hits, load_ms, score_ms = await self._lexical_search_explained(
                    query, top_k, self._allowed
                )
                filtered = [
                    (d, sc, exp) for d, sc, exp in raw_hits if self._passes(d.metadata)
                ][: self._bm25_candidates]
                total_ms = round((time.perf_counter() - started) * 1000, 2)
                return query_analysis, filtered, total_ms, load_ms, score_ms
            assert self._lexical_search is not None
            hits = await self._lexical_search(query, top_k, self._allowed)
            filtered = [
                (d, sc, None) for d, sc in hits if self._passes(d.metadata)
            ][: self._bm25_candidates]
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            return {}, filtered, total_ms, 0.0, total_ms
        except Exception:
            logger.warning("BM25 lexical search failed; continuing with vector results only.", exc_info=True)
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            return {}, [], total_ms, 0.0, 0.0

    def _fuse(
        self,
        vector_entries: list[MemoryEntry],
        lexical_hits: list[tuple[LexicalDocument, float, dict[str, Any] | None]],
    ) -> list[MemoryEntry]:
        """Union dense + sparse hits, dedupe by key, and order by RRF."""
        merged: dict[str, dict[str, Any]] = {}
        vector_keys: list[str] = []
        for entry in vector_entries:
            key = _entry_key(entry)
            if key in merged:
                continue
            meta = dict(entry.metadata or {})
            meta["_key"] = key
            meta["_retrieval_sources"] = ["vector"]
            if "_score" in meta:
                meta["_vector_score"] = meta["_score"]
            merged[key] = {"content": entry.content, "store_name": entry.store_name, "metadata": meta}
            vector_keys.append(key)

        lexical_keys: list[str] = []
        for doc, score, _exp in lexical_hits:
            if doc.key in lexical_keys:
                continue
            lexical_keys.append(doc.key)
            if doc.key in merged:
                meta = merged[doc.key]["metadata"]
                meta["_retrieval_sources"] = [*meta["_retrieval_sources"], "bm25"]
            else:
                meta = dict(doc.metadata or {})
                meta["_key"] = doc.key
                meta["_retrieval_sources"] = ["bm25"]
                merged[doc.key] = {"content": doc.content, "store_name": self.name, "metadata": meta}
            meta["_bm25_score"] = round(float(score), 6)

        fused = reciprocal_rank_fusion([vector_keys, lexical_keys], k=self._rrf_k)
        ordered = sorted(merged, key=lambda key: fused.get(key, 0.0), reverse=True)
        results: list[MemoryEntry] = []
        for key in ordered:
            item = merged[key]
            item["metadata"]["_rrf_score"] = round(fused.get(key, 0.0), 6)
            results.append(
                MemoryEntry(content=item["content"], store_name=item["store_name"], metadata=item["metadata"])
            )
        return results

    async def search_with_trace(
        self,
        query: str,
        options: SearchOptions | None = None,
        *,
        record_trace: bool = True,
    ) -> tuple[list[MemoryEntry], RagSearchTrace]:
        """Execute retrieval and return both final ``MemoryEntry`` list and full ``RagSearchTrace``."""
        t_total = time.perf_counter()
        requested = int((options or {}).get("max_search_results") or self.max_search_results or 5)
        mode = self.mode

        vector_entries: list[MemoryEntry] = []
        lexical_hits: list[tuple[LexicalDocument, float, dict[str, Any] | None]] = []
        bm25_query_analysis: dict[str, Any] = {}
        vector_ms = 0.0
        bm25_ms = 0.0
        bm25_load_ms = 0.0
        bm25_score_ms = 0.0
        rrf_ms = 0.0
        rerank_ms = 0.0

        vector_target = (
            max(requested, self._rerank_candidates)
            if (mode != "semantic" or self._reranker)
            else requested
        )

        if mode == "hybrid":
            (vector_entries, vector_ms), (
                bm25_query_analysis,
                lexical_hits,
                bm25_ms,
                bm25_load_ms,
                bm25_score_ms,
            ) = await asyncio.gather(
                self._vector_search(query, vector_target),
                self._bm25_search(query),
            )
            t_rrf = time.perf_counter()
            candidates = self._fuse(vector_entries, lexical_hits)
            rrf_ms = round((time.perf_counter() - t_rrf) * 1000, 2)
        elif mode == "keyword":
            (
                bm25_query_analysis,
                lexical_hits,
                bm25_ms,
                bm25_load_ms,
                bm25_score_ms,
            ) = await self._bm25_search(query)
            t_rrf = time.perf_counter()
            candidates = self._fuse([], lexical_hits)
            rrf_ms = round((time.perf_counter() - t_rrf) * 1000, 2)
        else:
            vector_entries, vector_ms = await self._vector_search(query, vector_target)
            candidates = vector_entries

        reranker_used = False
        final_entries: list[MemoryEntry]
        if self._reranker is not None and len(candidates) > 1:
            t_rerank = time.perf_counter()
            ranked = await self._reranker.rerank(
                query,
                [entry.content for entry in candidates],
                top_n=requested,
            )
            rerank_ms = round((time.perf_counter() - t_rerank) * 1000, 2)
            reranked_entries: list[MemoryEntry] = []
            for idx, score in ranked:
                if 0 <= idx < len(candidates):
                    entry = candidates[idx]
                    meta = dict(entry.metadata or {})
                    meta["_rerank_score"] = score
                    reranked_entries.append(
                        MemoryEntry(
                            content=entry.content,
                            store_name=entry.store_name,
                            metadata=meta,
                        )
                    )
            if reranked_entries:
                reranker_used = True
                final_entries = reranked_entries[:requested]
            else:
                final_entries = candidates[:requested]
        else:
            final_entries = candidates[:requested]

        total_ms = round((time.perf_counter() - t_total) * 1000, 2)

        # Build structured per-stage hit lists with cross-stage rank attribution
        vector_rank_by_key: dict[str, int] = {}
        vector_dist_by_key: dict[str, float | None] = {}
        vector_hits_out: list[RagSearchHit] = []
        for rank_idx, entry in enumerate(vector_entries, start=1):
            key = _entry_key(entry)
            if key in vector_rank_by_key:
                continue
            vector_rank_by_key[key] = rank_idx
            meta = entry.metadata or {}
            dist = _opt_float(meta.get("_score"))
            vector_dist_by_key[key] = dist
            vector_hits_out.append(
                RagSearchHit(
                    rank=rank_idx,
                    key=key,
                    paper_id=str(meta.get("paper_id") or ""),
                    title=str(meta.get("title") or ""),
                    chunk_type=str(meta.get("chunk_type") or ""),
                    page_number=_opt_int(meta.get("page_number")),
                    chunk_index=_opt_int(meta.get("chunk_index")),
                    content=entry.content,
                    char_count=len(entry.content),
                    metadata=_public_metadata(meta),
                    vector_distance=dist,
                    vector_similarity=_cosine_similarity_from_distance(dist),
                    retrieval_sources=["vector"],
                    vector_rank=rank_idx,
                )
            )

        bm25_rank_by_key: dict[str, int] = {}
        bm25_score_by_key: dict[str, float] = {}
        bm25_exp_by_key: dict[str, dict[str, Any] | None] = {}
        bm25_hits_out: list[RagSearchHit] = []
        for rank_idx, (doc, score, explanation) in enumerate(lexical_hits, start=1):
            if doc.key in bm25_rank_by_key:
                continue
            bm25_rank_by_key[doc.key] = rank_idx
            rounded_score = round(float(score), 6)
            bm25_score_by_key[doc.key] = rounded_score
            bm25_exp_by_key[doc.key] = explanation
            meta = doc.metadata or {}
            bm25_hits_out.append(
                RagSearchHit(
                    rank=rank_idx,
                    key=doc.key,
                    paper_id=str(meta.get("paper_id") or ""),
                    title=str(meta.get("title") or ""),
                    chunk_type=str(meta.get("chunk_type") or ""),
                    page_number=_opt_int(meta.get("page_number")),
                    chunk_index=_opt_int(meta.get("chunk_index")),
                    content=doc.content,
                    char_count=len(doc.content),
                    metadata=_public_metadata(meta),
                    bm25_score=rounded_score,
                    bm25_explanation=explanation,
                    retrieval_sources=["bm25"],
                    bm25_rank=rank_idx,
                )
            )

        rrf_rank_by_key: dict[str, int] = {}
        rrf_hits_out: list[RagSearchHit] = []
        for rank_idx, entry in enumerate(candidates, start=1):
            key = _entry_key(entry)
            rrf_rank_by_key[key] = rank_idx
            meta = entry.metadata or {}
            dist = _opt_float(meta.get("_vector_score", meta.get("_score")))
            if dist is None:
                dist = vector_dist_by_key.get(key)
            rrf_hits_out.append(
                RagSearchHit(
                    rank=rank_idx,
                    key=key,
                    paper_id=str(meta.get("paper_id") or ""),
                    title=str(meta.get("title") or ""),
                    chunk_type=str(meta.get("chunk_type") or ""),
                    page_number=_opt_int(meta.get("page_number")),
                    chunk_index=_opt_int(meta.get("chunk_index")),
                    content=entry.content,
                    char_count=len(entry.content),
                    metadata=_public_metadata(meta),
                    vector_distance=dist,
                    vector_similarity=_cosine_similarity_from_distance(dist),
                    bm25_score=_opt_float(meta.get("_bm25_score")) or bm25_score_by_key.get(key),
                    bm25_explanation=bm25_exp_by_key.get(key),
                    rrf_score=_opt_float(meta.get("_rrf_score")),
                    retrieval_sources=list(meta.get("_retrieval_sources") or (["vector"] if key in vector_rank_by_key else [])),
                    vector_rank=vector_rank_by_key.get(key),
                    bm25_rank=bm25_rank_by_key.get(key),
                    rrf_rank=rank_idx,
                )
            )

        reranked_hits_out: list[RagSearchHit] = []
        for rank_idx, entry in enumerate(final_entries, start=1):
            key = _entry_key(entry)
            meta = entry.metadata or {}
            dist = _opt_float(meta.get("_vector_score", meta.get("_score")))
            if dist is None:
                dist = vector_dist_by_key.get(key)
            prev_rrf = rrf_rank_by_key.get(key)
            reranked_hits_out.append(
                RagSearchHit(
                    rank=rank_idx,
                    key=key,
                    paper_id=str(meta.get("paper_id") or ""),
                    title=str(meta.get("title") or ""),
                    chunk_type=str(meta.get("chunk_type") or ""),
                    page_number=_opt_int(meta.get("page_number")),
                    chunk_index=_opt_int(meta.get("chunk_index")),
                    content=entry.content,
                    char_count=len(entry.content),
                    metadata=_public_metadata(meta),
                    vector_distance=dist,
                    vector_similarity=_cosine_similarity_from_distance(dist),
                    bm25_score=_opt_float(meta.get("_bm25_score")) or bm25_score_by_key.get(key),
                    bm25_explanation=bm25_exp_by_key.get(key),
                    rrf_score=_opt_float(meta.get("_rrf_score")),
                    rerank_score=_opt_float(meta.get("_rerank_score")),
                    retrieval_sources=list(meta.get("_retrieval_sources") or (["vector"] if key in vector_rank_by_key else [])),
                    vector_rank=vector_rank_by_key.get(key),
                    bm25_rank=bm25_rank_by_key.get(key),
                    rrf_rank=prev_rrf,
                    rank_delta_from_rrf=(prev_rrf - rank_idx) if prev_rrf is not None else None,
                )
            )

        vec_key_set = set(vector_rank_by_key)
        bm25_key_set = set(bm25_rank_by_key)
        overlap_count = len(vec_key_set & bm25_key_set)
        embedder_obj = getattr(self._inner, "_embedder", None)

        trace = RagSearchTrace(
            source=self._trace_source,  # type: ignore[arg-type]
            query=query,
            mode=mode,
            top_k=requested,
            allowed_paper_ids=sorted(self._allowed) if self._allowed is not None else None,
            excluded_paper_ids=sorted(self._excluded) if self._excluded is not None else None,
            session_id=self._session_id,
            trace_id=self._trace_id,
            embedding_model=str(getattr(embedder_obj, "model_id", type(embedder_obj).__name__ if embedder_obj else "")),
            embedding_dimensions=_opt_int(getattr(embedder_obj, "dimensions", None)),
            reranker_model=str(getattr(self._reranker, "model_id", type(self._reranker).__name__)) if self._reranker is not None else "",
            reranker_used=reranker_used,
            rrf_k=self._rrf_k,
            bm25_query_analysis=bm25_query_analysis,
            latency=RagSearchLatency(
                vector_ms=vector_ms,
                bm25_ms=bm25_ms,
                bm25_index_load_ms=bm25_load_ms,
                bm25_score_ms=bm25_score_ms,
                rrf_ms=rrf_ms,
                rerank_ms=rerank_ms,
                total_ms=total_ms,
            ),
            counts={
                "vector_hits": len(vector_hits_out),
                "bm25_hits": len(bm25_hits_out),
                "rrf_candidates": len(rrf_hits_out),
                "overlap_count": overlap_count,
                "vector_only_count": len(vec_key_set - bm25_key_set),
                "bm25_only_count": len(bm25_key_set - vec_key_set),
                "reranked_hits": len(reranked_hits_out),
            },
            vector_results=vector_hits_out,
            bm25_results=bm25_hits_out,
            rrf_results=rrf_hits_out,
            reranked_results=reranked_hits_out,
        )

        if record_trace and self._on_search_trace is not None and query.strip():
            try:
                await self._on_search_trace(trace)
            except Exception:
                logger.warning("Failed to persist RAG search trace; continuing.", exc_info=True)

        return final_entries, trace

    async def search(self, query: str, options: SearchOptions | None = None) -> list[MemoryEntry]:
        entries, _ = await self.search_with_trace(query, options)
        return entries


# ---------------------------------------------------------------------------
# PaperStore backed 100% by strands-dynamodb-storage
# ---------------------------------------------------------------------------


def _build_paper_profile_text(doc: PaperDocument) -> str:
    """Build the semantic retrieval profile text indexed into DynamoDBMemoryStore."""
    meta = doc.metadata
    analysis = meta.analysis
    lines = [
        f"Paper ID: {meta.paper_id}",
        f"Title: {meta.title}",
        f"Source: {meta.source_type} ({meta.source_ref})",
        f"Pages: {meta.page_count} | Format: {meta.content_type}",
    ]
    if analysis:
        if analysis.authors:
            lines.append(f"Authors: {', '.join(analysis.authors)}")
        if analysis.study_type:
            lines.append(f"Study Type: {analysis.study_type}")
        if analysis.sample_size:
            lines.append(f"Sample Size: {analysis.sample_size}")
        if analysis.topics:
            lines.append(f"Topics: {', '.join(analysis.topics)}")
        if analysis.summary:
            lines.append(f"Summary: {analysis.summary}")
        if analysis.main_approach:
            lines.append(f"Main Approach: {analysis.main_approach}")
        if analysis.key_findings:
            lines.append("Key Findings:\n- " + "\n- ".join(analysis.key_findings))
        if analysis.limitations:
            lines.append("Limitations:\n- " + "\n- ".join(analysis.limitations))
        if analysis.sections:
            lines.append(f"Sections: {', '.join(analysis.sections)}")
    elif doc.pages:
        excerpt = doc.full_text[:3000].strip()
        if excerpt:
            lines.append(f"Excerpt:\n{excerpt}")
    return "\n".join(lines)


def _format_passage(paper_id: str, title: str, page_num: int, chunk_text: str) -> str:
    return f"Paper ID: {paper_id} | Title: {title} | Page {page_num}\n{chunk_text}"


def _chunk_document_text(doc: PaperDocument) -> list[tuple[int, str]]:
    """Split extracted text pages into bounded passages for semantic indexing."""
    chunks: list[tuple[int, str]] = []
    for page in doc.pages:
        text = page.text.strip()
        if not text:
            continue
        start = 0
        while start < len(text) and len(chunks) < MAX_TEXT_CHUNKS_PER_PAPER:
            segment = text[start : start + TEXT_CHUNK_CHARS].strip()
            if segment:
                chunks.append((page.page_number, segment))
            start += TEXT_CHUNK_CHARS
        if len(chunks) >= MAX_TEXT_CHUNKS_PER_PAPER:
            break
    return chunks


class DynamoDBPaperStore(PaperStore):
    """Unified PaperStore backed exclusively by ``strands-dynamodb-storage``.

    - ``DynamoDBStorage`` (with S3 offload for payloads >380 KB) stores paper metadata,
      parsed documents, and raw PDF/image bytes under namespace ``papers/catalog/``.
    - ``DynamoDBMemoryStore`` indexes every paper's searchable profile, text chunks,
      and (when supported by the embedder, e.g. Nemotron-3.5-Embed-1B-BF16) multimodal
      document images under namespace ``library/papers/`` for vector search.
    - The same ``base_storage`` instance also backs Strands ``SnapshotSessionManager``.
    """

    def __init__(
        self,
        *,
        storage: DynamoDBStorage,
        embedder: Embedder | Any,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
        retrieval_mode: str = "hybrid",
        bm25_candidates: int = 20,
        s3_bucket: str = "",
        region_name: str = "us-east-1",
        staging_s3_client: Any | None = None,
        default_search_results: int = 5,
    ) -> None:
        mode = (retrieval_mode or "hybrid").strip().lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"retrieval_mode must be one of {RETRIEVAL_MODES}; got {retrieval_mode!r}")
        self.retrieval_mode = mode
        self._bm25_candidates = max(1, int(bm25_candidates))
        self._bm25_cache: tuple[bytes, BM25Index] | None = None
        self._bm25_lock = threading.Lock()
        self.base_storage: DynamoDBStorage = storage
        self.catalog_storage: DynamoDBStorage = storage.namespace(PAPERS_CATALOG_NAMESPACE)
        self.memory_storage: DynamoDBStorage = storage.namespace(PAPERS_MEMORY_NAMESPACE)
        self.rag_search_store: RagEvalSearchStore = RagEvalSearchStore(storage)
        self.embedder = embedder
        self.reranker = reranker
        self._rerank_candidates = max(1, int(rerank_candidates))
        self.memory_store: DynamoDBMemoryStore = DynamoDBMemoryStore(
            self.memory_storage,
            embedder=embedder,
            name=PAPERS_MEMORY_STORE_NAME,
            description=(
                "Semantic research paper library stored in Amazon DynamoDB vector storage. "
                "Each entry contains a paper's paper_id, title, summary, key findings, "
                "study design, sample size, and passages."
            ),
            max_search_results=default_search_results,
            writable=False,
        )
        self._s3_bucket = s3_bucket.strip()
        self._region_name = region_name
        self._staging_s3 = staging_s3_client
        self._default_search_results = default_search_results

    def _scoped_store(
        self,
        *,
        allowed_paper_ids: list[str] | None,
        max_search_results: int,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        record_traces: bool = True,
    ) -> ScopedDynamoDBMemoryStore:
        use_lexical = self.retrieval_mode == "hybrid"
        return ScopedDynamoDBMemoryStore(
            self.memory_store,
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=max_search_results,
            reranker=self.reranker,
            rerank_candidates=self._rerank_candidates,
            lexical_search=self._lexical_search if use_lexical else None,
            lexical_search_explained=self._lexical_search_explained if use_lexical else None,
            bm25_candidates=self._bm25_candidates,
            mode=mode,
            excluded_paper_ids=excluded_paper_ids,
            trace_source=trace_source,
            session_id=session_id,
            trace_id=trace_id,
            on_search_trace=self._record_rag_search_trace if record_traces else None,
        )

    async def _record_rag_search_trace(self, trace: RagSearchTrace) -> None:
        await self.rag_search_store.asave(trace)

    def build_memory_manager(
        self,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int | None = None,
        enable_injection: bool = True,
        session_id: str = "",
        trace_id: str = "",
    ) -> MemoryManager:
        """Build the Strands ``MemoryManager`` that pre-selects papers via automatic injection.

        The manager's generic ``search_memory`` tool is intentionally DISABLED: the agent's
        follow-up search tool is the purpose-built ``search_papers`` from
        ``app.agents.tools.build_paper_search_tools`` (query rewriting, search modes, paper
        exclusion, attempt tracking). Registering both would create a duplicate tool name.
        """
        top_k = max_search_results or self._default_search_results
        store: MemoryStore = self._scoped_store(
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=top_k,
            trace_source="memory_injection",
            session_id=session_id,
            trace_id=trace_id,
        )
        return MemoryManager(
            stores=[store],
            search_tool_config=False,
            add_tool_config=False,
            injection=(MemoryInjectionConfig(max_entries=top_k) if enable_injection else False),
        )

    @staticmethod
    def _meta_key(paper_id: str) -> str:
        return f"meta/{paper_id}.json"

    @staticmethod
    def _doc_key(paper_id: str) -> str:
        return f"doc/{paper_id}.json"

    @staticmethod
    def _raw_key(paper_id: str) -> str:
        return f"raw/{paper_id}"

    @staticmethod
    def _memkeys_key(paper_id: str) -> str:
        return f"memkeys/{paper_id}.json"

    @staticmethod
    def _lexical_key(paper_id: str) -> str:
        return f"{LEXICAL_PREFIX}{paper_id}.json"

    # --- BM25 lexical index (persisted in DynamoDBStorage, cached in-process) ---

    def _memory_key_for(self, content: str) -> str:
        return f"memory/{self.memory_store.name}/{_content_hash(content)}"

    def _lexical_documents_for(self, document: PaperDocument) -> list[LexicalDocument]:
        """Build the exact passages that are embedded, keyed like their vector entries."""
        meta = document.metadata
        base_meta = self._base_memory_metadata(document)
        profile_text = _build_paper_profile_text(document)
        profile_type = "multimodal_profile" if meta.has_raw_image else "profile"
        docs = [
            LexicalDocument(
                key=self._memory_key_for(profile_text),
                content=profile_text,
                metadata={**base_meta, "chunk_type": profile_type},
            )
        ]
        for idx, (page_num, chunk_text) in enumerate(_chunk_document_text(document)):
            passage = _format_passage(meta.paper_id, meta.title, page_num, chunk_text)
            docs.append(
                LexicalDocument(
                    key=self._memory_key_for(passage),
                    content=passage,
                    metadata={**base_meta, "chunk_type": "page", "page_number": page_num, "chunk_index": idx},
                )
            )
        return docs

    async def _write_lexical_documents(self, paper_id: str, docs: list[LexicalDocument]) -> None:
        payload = [{"key": d.key, "content": d.content, "metadata": d.metadata} for d in docs]
        await self.catalog_storage.write(self._lexical_key(paper_id), json.dumps(payload).encode("utf-8"))
        await self._bump_lexical_version()

    async def _bump_lexical_version(self) -> None:
        # Cross-process cache invalidation (AgentCore runtime + BFF share the table).
        await self.catalog_storage.write(LEXICAL_VERSION_KEY, uuid.uuid4().hex.encode("utf-8"))
        with self._bm25_lock:
            self._bm25_cache = None

    async def _load_bm25_index(self) -> BM25Index:
        version = await self.catalog_storage.read(LEXICAL_VERSION_KEY) or b""
        with self._bm25_lock:
            cached = self._bm25_cache
        if cached is not None and cached[0] == version:
            return cached[1]

        lexical_keys = await self.catalog_storage.list(LEXICAL_PREFIX)
        indexed_ids = {k[len(LEXICAL_PREFIX) : -len(".json")] for k in lexical_keys if k.endswith(".json")}
        payloads = await asyncio.gather(*(self.catalog_storage.read(k) for k in lexical_keys))
        documents: list[LexicalDocument] = []
        for raw in payloads:
            if not raw:
                continue
            try:
                items = json.loads(raw.decode("utf-8"))
            except Exception:
                continue
            for item in items if isinstance(items, list) else []:
                if isinstance(item, dict) and item.get("key") and item.get("content"):
                    documents.append(
                        LexicalDocument(
                            key=str(item["key"]),
                            content=str(item["content"]),
                            metadata=dict(item.get("metadata") or {}),
                        )
                    )

        # Backfill papers that were vector-indexed before BM25 was introduced.
        backfilled = False
        for meta_key in await self.catalog_storage.list("meta/"):
            paper_id = meta_key[len("meta/") : -len(".json")] if meta_key.endswith(".json") else ""
            if not paper_id or paper_id in indexed_ids:
                continue
            doc = await self.aget(paper_id)
            if doc is None:
                continue
            new_docs = self._lexical_documents_for(doc)
            payload = [{"key": d.key, "content": d.content, "metadata": d.metadata} for d in new_docs]
            await self.catalog_storage.write(
                self._lexical_key(paper_id), json.dumps(payload).encode("utf-8")
            )
            documents.extend(new_docs)
            backfilled = True
        if backfilled:
            version = uuid.uuid4().hex.encode("utf-8")
            await self.catalog_storage.write(LEXICAL_VERSION_KEY, version)

        index = BM25Index(documents)
        with self._bm25_lock:
            self._bm25_cache = (version, index)
        return index

    async def _lexical_search(
        self,
        query: str,
        top_k: int,
        allowed_paper_ids: set[str] | None,
    ) -> list[tuple[LexicalDocument, float]]:
        index = await self._load_bm25_index()
        return index.search(query, top_k=top_k, allowed_paper_ids=allowed_paper_ids)

    async def _lexical_search_explained(
        self,
        query: str,
        top_k: int,
        allowed_paper_ids: set[str] | None,
    ) -> tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]], float, float]:
        # Honor monkeypatched `_lexical_search` overrides in tests/callers.
        if getattr(self._lexical_search, "__func__", None) is not DynamoDBPaperStore._lexical_search:
            t_score = time.perf_counter()
            hits = await self._lexical_search(query, top_k, allowed_paper_ids)
            score_ms = round((time.perf_counter() - t_score) * 1000, 2)
            return {}, [(doc, score, {}) for doc, score in hits], 0.0, score_ms

        t_load = time.perf_counter()
        index = await self._load_bm25_index()
        load_ms = round((time.perf_counter() - t_load) * 1000, 2)

        t_score = time.perf_counter()
        query_analysis, explained = index.search_explained(
            query, top_k=top_k, allowed_paper_ids=allowed_paper_ids
        )
        score_ms = round((time.perf_counter() - t_score) * 1000, 2)
        return query_analysis, explained, load_ms, score_ms

    @staticmethod
    def _base_memory_metadata(document: PaperDocument) -> dict[str, Any]:
        meta = document.metadata
        return {
            "paper_id": meta.paper_id,
            "title": meta.title,
            "source_type": meta.source_type,
            "content_type": meta.content_type,
            "page_count": meta.page_count,
            "has_raw_pdf": meta.has_raw_pdf,
            "has_raw_image": meta.has_raw_image,
        }

    async def _delete_paper_memories(self, paper_id: str) -> None:
        raw_keys = await self.catalog_storage.read(self._memkeys_key(paper_id))
        if not raw_keys:
            return
        try:
            keys = json.loads(raw_keys.decode("utf-8"))
        except Exception:
            keys = []
        if isinstance(keys, list):
            for key in keys:
                if isinstance(key, str) and key:
                    with contextlib.suppress(Exception):
                        await self.memory_storage.delete(key)
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._memkeys_key(paper_id))
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._lexical_key(paper_id))
        with contextlib.suppress(Exception):
            await self._bump_lexical_version()

    async def _index_paper_vectors(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
    ) -> list[str]:
        """Embed and index a paper into DynamoDBMemoryStore (and multimodal vector if image)."""
        meta = document.metadata
        await self._delete_paper_memories(meta.paper_id)

        base_meta = self._base_memory_metadata(document)

        written_keys: list[str] = []
        profile_text = _build_paper_profile_text(document)

        # If the paper is an uploaded scientific figure/page image and the embedder supports
        # native multimodal image+text embedding (Nemotron-3.5-Embed-1B-BF16), index its
        # visual+text vector directly in the same DynamoDBMemoryStore key prefix!
        multimodal_fn = getattr(self.embedder, "embed_multimodal", None)
        if meta.has_raw_image and raw_bytes and callable(multimodal_fn):
            vector = await multimodal_fn(
                text=profile_text,
                image_bytes=raw_bytes,
                image_mime_type=meta.content_type,
                purpose="document",
            )
            payload = profile_text.encode("utf-8")
            key = f"memory/{self.memory_store.name}/{hashlib.sha256(payload).hexdigest()[:32]}"
            await self.memory_storage.write(
                key,
                payload,
                vector=vector,
                metadata={**base_meta, "chunk_type": "multimodal_profile"},
            )
            written_keys.append(key)
        else:
            profile_key = await self.memory_store.add(
                profile_text,
                {**base_meta, "chunk_type": "profile"},
            )
            written_keys.append(profile_key)

        for idx, (page_num, chunk_text) in enumerate(_chunk_document_text(document)):
            passage = _format_passage(meta.paper_id, meta.title, page_num, chunk_text)
            chunk_key = await self.memory_store.add(
                passage,
                {
                    **base_meta,
                    "chunk_type": "page",
                    "page_number": page_num,
                    "chunk_index": idx,
                },
            )
            if chunk_key not in written_keys:
                written_keys.append(chunk_key)

        await self.catalog_storage.write(
            self._memkeys_key(meta.paper_id),
            json.dumps(written_keys).encode("utf-8"),
        )
        # Persist the same passages for the BM25 half of hybrid retrieval.
        await self._write_lexical_documents(meta.paper_id, self._lexical_documents_for(document))
        return written_keys

    async def asave(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        meta = document.metadata
        meta.document_storage_key = f"{PAPERS_CATALOG_NAMESPACE}/{self._doc_key(meta.paper_id)}"

        if raw_bytes is not None:
            await self.catalog_storage.write(self._raw_key(meta.paper_id), raw_bytes)
            safe_suffix = Path(raw_filename).name if raw_filename else meta.paper_id
            meta.raw_storage_key = f"{PAPERS_CATALOG_NAMESPACE}/{self._raw_key(meta.paper_id)}/{safe_suffix}"

        await self.catalog_storage.write(
            self._doc_key(meta.paper_id),
            document.model_dump_json().encode("utf-8"),
        )
        await self.catalog_storage.write(
            self._meta_key(meta.paper_id),
            meta.model_dump_json().encode("utf-8"),
        )
        await self._index_paper_vectors(document, raw_bytes=raw_bytes)
        return document

    async def aget(self, paper_id: str) -> PaperDocument | None:
        raw = await self.catalog_storage.read(self._doc_key(paper_id))
        if raw is None:
            return None
        return PaperDocument.model_validate_json(raw.decode("utf-8"))

    async def aget_raw_bytes(self, paper_id: str) -> bytes | None:
        return await self.catalog_storage.read(self._raw_key(paper_id))

    async def alist_papers(self) -> list[PaperMetadata]:
        keys = await self.catalog_storage.list("meta/")
        if not keys:
            return []
        payloads = await asyncio.gather(*(self.catalog_storage.read(key) for key in keys))
        items: list[PaperMetadata] = []
        for raw in payloads:
            if raw is not None:
                items.append(PaperMetadata.model_validate_json(raw.decode("utf-8")))
        items.sort(key=lambda m: m.created_at_ms, reverse=True)
        return items

    async def aupdate_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        doc = await self.aget(paper_id)
        if doc is None:
            return None
        doc.metadata.analysis = analysis
        if analysis.title and analysis.title.strip():
            doc.metadata.title = analysis.title.strip()
        doc.metadata.status = "processed"
        raw_bytes = await self.aget_raw_bytes(paper_id) if doc.metadata.has_raw_image else None
        await self.catalog_storage.write(
            self._doc_key(paper_id),
            doc.model_dump_json().encode("utf-8"),
        )
        await self.catalog_storage.write(
            self._meta_key(paper_id),
            doc.metadata.model_dump_json().encode("utf-8"),
        )
        await self._index_paper_vectors(doc, raw_bytes=raw_bytes)
        return doc

    async def adelete(self, paper_id: str) -> bool:
        existing = await self.catalog_storage.read(self._meta_key(paper_id))
        if existing is None:
            return False
        await self._delete_paper_memories(paper_id)
        await self.catalog_storage.delete(self._meta_key(paper_id))
        await self.catalog_storage.delete(self._doc_key(paper_id))
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._raw_key(paper_id))
        return True

    async def asearch_memory(
        self,
        query: str,
        *,
        max_search_results: int | None = None,
        allowed_paper_ids: list[str] | None = None,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        record_trace: bool = True,
    ) -> list[MemoryEntry]:
        """Hybrid/semantic/keyword search with optional scoping, exclusion, and reranking."""
        entries, _ = await self.asearch_memory_with_trace(
            query,
            max_search_results=max_search_results,
            allowed_paper_ids=allowed_paper_ids,
            mode=mode,
            excluded_paper_ids=excluded_paper_ids,
            trace_source=trace_source,
            session_id=session_id,
            trace_id=trace_id,
            record_trace=record_trace,
        )
        return entries

    async def asearch_memory_with_trace(
        self,
        query: str,
        *,
        max_search_results: int | None = None,
        allowed_paper_ids: list[str] | None = None,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        record_trace: bool = True,
    ) -> tuple[list[MemoryEntry], RagSearchTrace]:
        """Run hybrid/semantic/keyword retrieval and return both hits and full ``RagSearchTrace``."""
        top_k = max_search_results or self._default_search_results
        scoped = self._scoped_store(
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=top_k,
            mode=mode,
            excluded_paper_ids=excluded_paper_ids,
            trace_source=trace_source,
            session_id=session_id,
            trace_id=trace_id,
            record_traces=record_trace,
        )
        return await scoped.search_with_trace(
            query,
            {"max_search_results": top_k},
            record_trace=record_trace,
        )

    async def alist_rag_searches(self, *, limit: int = 50) -> list[RagSearchTrace]:
        """List recent persisted RAG search evaluation traces, newest first."""
        return await self.rag_search_store.alist(limit=limit)

    async def aanalyze_bm25_query(self, text: str) -> dict[str, Any]:
        """Tokenize and score-inspect an arbitrary query against the live BM25 index."""
        t0 = time.perf_counter()
        index = await self._load_bm25_index()
        load_ms = round((time.perf_counter() - t0) * 1000, 2)
        t1 = time.perf_counter()
        analysis = index.analyze_query(text)
        analyze_ms = round((time.perf_counter() - t1) * 1000, 2)
        return {
            **analysis,
            "corpus_doc_count": len(index),
            "load_ms": load_ms,
            "analyze_ms": analyze_ms,
        }

    async def abuild_rag_evals_overview(
        self,
        *,
        paper_id: str | None = None,
        search_limit: int = 40,
    ) -> dict[str, Any]:
        """Return full live RAG evaluation snapshot (DB structure, docs, chunks, BM25, latencies, searches)."""
        return await build_rag_evals_overview(
            self,
            paper_id=paper_id,
            search_limit=search_limit,
        )

    async def asearch_papers(self, query: str, *, max_results: int = 10) -> list[dict[str, Any]]:
        """Search papers for UI/BFF using DynamoDBMemoryStore semantic search (plus empty-query list)."""
        cleaned = query.strip()
        papers = await self.alist_papers()
        if not cleaned:
            return [{"paper": p.model_dump(), "match_field": "", "snippet": ""} for p in papers]

        by_id = {p.paper_id: p for p in papers}
        entries = await self.asearch_memory(
            cleaned,
            max_search_results=max_results,
            trace_source="ui_search",
        )
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for entry in entries:
            meta_map = entry.metadata or {}
            pid = str(meta_map.get("paper_id") or "")
            paper = by_id.get(pid)
            if paper is None or pid in seen_ids:
                continue
            seen_ids.add(pid)
            snippet = " ".join(entry.content.split())[:220]
            if len(entry.content) > 220:
                snippet += "..."
            results.append(
                {
                    "paper": paper.model_dump(),
                    "match_field": str(meta_map.get("chunk_type") or "semantic_vector"),
                    "retrieval_sources": list(meta_map.get("_retrieval_sources") or ["vector"]),
                    "snippet": snippet,
                    "score": (
                        meta_map.get("_rerank_score")
                        if meta_map.get("_rerank_score") is not None
                        else meta_map.get("_score")
                    ),
                }
            )
        return results

    # --- Sync PaperStore contract wrappers ---

    def save(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        return _run_sync(
            self.asave(document, raw_bytes=raw_bytes, raw_filename=raw_filename)
        )

    def get(self, paper_id: str) -> PaperDocument | None:
        return _run_sync(self.aget(paper_id))

    def get_raw_bytes(self, paper_id: str) -> bytes | None:
        return _run_sync(self.aget_raw_bytes(paper_id))

    def list_papers(self) -> list[PaperMetadata]:
        return _run_sync(self.alist_papers())

    def update_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        return _run_sync(self.aupdate_analysis(paper_id, analysis))

    def delete(self, paper_id: str) -> bool:
        return _run_sync(self.adelete(paper_id))

    def search_papers(self, query: str) -> list[dict[str, Any]]:
        return _run_sync(self.asearch_papers(query))

    def list_rag_searches(self, *, limit: int = 50) -> list[RagSearchTrace]:
        return _run_sync(self.alist_rag_searches(limit=limit))

    def search_memory_with_trace(
        self,
        query: str,
        *,
        max_search_results: int | None = None,
        allowed_paper_ids: list[str] | None = None,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        trace_source: str = "rag_eval_playground",
        record_trace: bool = True,
    ) -> tuple[list[MemoryEntry], RagSearchTrace]:
        return _run_sync(
            self.asearch_memory_with_trace(
                query,
                max_search_results=max_search_results,
                allowed_paper_ids=allowed_paper_ids,
                mode=mode,
                excluded_paper_ids=excluded_paper_ids,
                trace_source=trace_source,
                record_trace=record_trace,
            )
        )

    def analyze_bm25_query(self, text: str) -> dict[str, Any]:
        return _run_sync(self.aanalyze_bm25_query(text))

    def build_rag_evals_overview(
        self,
        *,
        paper_id: str | None = None,
        search_limit: int = 40,
    ) -> dict[str, Any]:
        return _run_sync(
            self.abuild_rag_evals_overview(paper_id=paper_id, search_limit=search_limit)
        )

    # --- Presigned browser upload staging helpers (strictly for ingestion staging, never retrieval) ---

    @property
    def supports_staged_s3_upload(self) -> bool:
        return bool(self._s3_bucket)

    def _get_staging_s3(self) -> Any:
        if not self._s3_bucket:
            raise ValueError("PAPERS_S3_BUCKET is required for staged S3 uploads.")
        if self._staging_s3 is None:
            self._staging_s3 = boto3.client(
                "s3",
                region_name=self._region_name,
                endpoint_url=f"https://s3.{self._region_name}.amazonaws.com",
                config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "virtual"}),
            )
        return self._staging_s3

    def create_presigned_upload_url(
        self,
        *,
        s3_key: str,
        content_type: str = "application/pdf",
        expires_in: int = 900,
    ) -> str:
        return str(
            self._get_staging_s3().generate_presigned_url(
                ClientMethod="put_object",
                Params={
                    "Bucket": self._s3_bucket,
                    "Key": s3_key,
                    "ContentType": content_type,
                },
                ExpiresIn=expires_in,
            )
        )

    def get_staged_bytes(self, s3_key: str) -> bytes:
        obj = self._get_staging_s3().get_object(Bucket=self._s3_bucket, Key=s3_key)
        data = obj["Body"].read()
        return data if isinstance(data, bytes) else bytes(data)

    def delete_staged_object(self, s3_key: str) -> None:
        with contextlib.suppress(Exception):
            self._get_staging_s3().delete_object(Bucket=self._s3_bucket, Key=s3_key)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def create_aws_dynamodb_paper_store(
    *,
    table_name: str,
    s3_bucket: str,
    region_name: str = "us-east-1",
    embedder: Embedder | Any,
    reranker: Any | None = None,
    rerank_candidates: int = 20,
    retrieval_mode: str = "hybrid",
    bm25_candidates: int = 20,
    index_name: str = "vector_index",
    s3_prefix: str = "agent-storage/",
    default_search_results: int = 5,
    dynamodb_client: Any | None = None,
    s3_client: Any | None = None,
) -> DynamoDBPaperStore:
    """Create a production AWS ``DynamoDBPaperStore`` backed by real DynamoDB + S3 offload."""
    kwargs: dict[str, Any] = {
        "index_name": index_name,
        "compression": "gzip",
    }
    if dynamodb_client is not None:
        kwargs["client"] = dynamodb_client
    else:
        kwargs["region_name"] = region_name
    if s3_bucket:
        kwargs["s3_bucket"] = s3_bucket
        kwargs["s3_prefix"] = s3_prefix
    if s3_client is not None:
        kwargs["s3_client"] = s3_client

    storage = DynamoDBStorage(table_name, **kwargs)
    return DynamoDBPaperStore(
        storage=storage,
        embedder=embedder,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        retrieval_mode=retrieval_mode,
        bm25_candidates=bm25_candidates,
        s3_bucket=s3_bucket,
        region_name=region_name,
        staging_s3_client=s3_client,
        default_search_results=default_search_results,
    )


def create_local_dynamodb_paper_store(
    data_dir: str | Path | None = None,
    *,
    table_name: str = "paper-qa-local-agent-storage",
    embedder: Embedder | Any | None = None,
    reranker: Any | None = None,
    rerank_candidates: int = 20,
    retrieval_mode: str = "hybrid",
    bm25_candidates: int = 20,
    dimensions: int = DEFAULT_NEMOTRON_DIMENSIONS,
    index_name: str = "vector_index",
    default_search_results: int = 5,
) -> DynamoDBPaperStore:
    """Create a local offline ``DynamoDBPaperStore`` running real ``strands-dynamodb-storage``."""
    root = Path(data_dir) / "ddb_storage" if data_dir is not None else None
    ddb_client = LocalDynamoDBClient(persist_path=(root / "table.json") if root else None)
    s3_client = LocalS3Client(root_dir=(root / "s3_offload") if root else None)
    storage = DynamoDBStorage(
        table_name,
        client=ddb_client,
        s3_bucket="local-offload-bucket",
        s3_prefix="agent-storage/",
        s3_client=s3_client,
        compression="gzip",
        index_name=index_name,
        vector_search=make_local_vector_search_adapter(ddb_client),
    )
    resolved_embedder = embedder or LocalHashEmbedder(dimensions=dimensions)
    return DynamoDBPaperStore(
        storage=storage,
        embedder=resolved_embedder,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        retrieval_mode=retrieval_mode,
        bm25_candidates=bm25_candidates,
        s3_bucket="",
        default_search_results=default_search_results,
    )

"""Paper storage & scalable hybrid retrieval backed by strands-dynamodb-storage + optional Qdrant/OpenSearch.

Architecture:
- ``DynamoDBStorage`` (lowercase ``pk`` / ``sk`` + gzip + auto S3 offload >380 KB) stores paper
  catalog metadata, parsed documents, raw files, and Strands ``SnapshotSessionManager`` sessions.
- Hybrid retrieval supports TWO tiers behind one interface:
  1. **Production 100k+ docs / sub-100 ms**: Pluggable in-VPC ``HybridSearchEngine`` (Qdrant HNSW
     INT8 + IDF sparse, or Amazon OpenSearch hybrid) with single-RPC native pre-filtering.
  2. **Zero-extra-infra / dev**: ``DynamoDBMemoryStore`` (native ``SearchVectors``) + upgraded
     postings-list inverted-index Okapi ``BM25Index`` (off-event-loop) + RRF + budgeted reranker.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import gzip
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterable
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

from paper_core.bm25 import (
    BM25Index,
    LexicalDocument,
    reciprocal_rank_fusion,
    tokenize,
    tokenize_detailed,
)
from paper_core.chunker import (
    DEFAULT_CHUNK_CHARS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_MAX_CHUNKS_PER_PAPER,
    chunk_paper_document,
)
from paper_core.embedder import DEFAULT_NEMOTRON_DIMENSIONS, LocalHashEmbedder
from paper_core.local_adapters import (
    LocalDynamoDBClient,
    LocalS3Client,
    make_local_vector_search_adapter,
)
from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata, PaperVisualAsset
from paper_core.parser import extract_pdf_visual_assets
from paper_core.rag_evals import (
    RagEvalSearchStore,
    RagSearchHit,
    RagSearchLatency,
    RagSearchTrace,
    build_rag_evals_overview,
)
from paper_core.search_engine import HybridSearchEngine, RetrievalTelemetry, SearchChunk
from paper_core.store import PaperStore

logger = logging.getLogger(__name__)

PAPERS_CATALOG_NAMESPACE = "papers/catalog"
LEXICAL_PREFIX = "lexical/"
LEXICAL_VERSION_KEY = "lexical_version"
LEXICAL_SNAPSHOT_KEY = "lexical_snapshot.json.gz"
HASH_INDEX_PREFIX = "sha256/"
RETRIEVAL_MODES = ("hybrid", "vector")
# Per-search modes the agent can pick when refining a query.
SEARCH_MODES = ("hybrid", "semantic", "keyword")
PAPERS_MEMORY_NAMESPACE = "library/papers"
PAPERS_MEMORY_STORE_NAME = "papers"
MAX_TEXT_CHUNKS_PER_PAPER = DEFAULT_MAX_CHUNKS_PER_PAPER
TEXT_CHUNK_CHARS = DEFAULT_CHUNK_CHARS
TEXT_CHUNK_OVERLAP_CHARS = DEFAULT_CHUNK_OVERLAP_CHARS

DDB_FANOUT_CONCURRENCY = 20
DDB_MAX_POOL_CONNECTIONS = 50
TEXT_EMBED_BATCH_CONCURRENCY = 4
VISUAL_EMBED_CONCURRENCY = 6
SCOPED_FALLBACK_MAX_PAPERS = 5

_DOI_RE = re.compile(r"(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
_ARXIV_NEW_RE = re.compile(r"(?:arxiv[:/\s]+|arxiv\.org/(?:abs|pdf|html)/)(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_ARXIV_BARE_RE = re.compile(r"^(\d{4}\.\d{4,5})(?:v\d+)?$")


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    return default


async def _gather_bounded[T](
    coros: Iterable[Awaitable[T]],
    *,
    limit: int = DDB_FANOUT_CONCURRENCY,
) -> list[T]:
    """Execute awaitables with bounded concurrency (default Semaphore(20)) to protect connection pools."""
    items = list(coros)
    if not items:
        return []
    sem = asyncio.Semaphore(max(1, int(limit)))

    async def _run(awaitable: Awaitable[T]) -> T:
        async with sem:
            return await awaitable

    return list(await asyncio.gather(*(_run(c) for c in items)))


def _strip_internal_query_injections(query: str) -> str:
    """Strip internal orchestrator router/scope markers so they never pollute embeddings or BM25."""
    cleaned = query
    for marker in ("[Context from Gemini Decision 1 Router", "[User paper scope filter:"):
        if marker in cleaned:
            before, after = cleaned.split(marker, 1)
            if before.strip():
                cleaned = before.strip()
            else:
                end_bracket = after.find("]")
                if end_bracket != -1 and after[end_bracket + 1 :].strip():
                    cleaned = after[end_bracket + 1 :].strip()
    return cleaned.strip() or query


def normalize_doi(raw: str | None) -> str:
    """Normalize a DOI string or URL (e.g., 'https://doi.org/10.1145/1234' -> '10.1145/1234')."""
    text = (raw or "").strip()
    if not text:
        return ""
    match = _DOI_RE.search(text)
    if not match:
        return ""
    return match.group(1).rstrip(".,;:)").lower()


def extract_doi_from_text(text: str | None) -> str:
    """Extract the first canonical DOI from arbitrary text (e.g., page 1 of a paper)."""
    if not text:
        return ""
    return normalize_doi(text[:6000])


def normalize_arxiv_id(raw: str | None) -> str:
    """Extract a versionless canonical arXiv ID (e.g., '2605.13426') from a URL, DOI, or ID."""
    text = (raw or "").strip()
    if not text:
        return ""
    for pattern in (_ARXIV_DOI_RE, _ARXIV_NEW_RE, _ARXIV_BARE_RE):
        match = pattern.search(text)
        if match:
            return match.group(1).lower()
    return ""


def normalize_title(raw: str | None) -> str:
    """Normalize a paper title for exact duplicate comparison."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", (raw or "").lower()).strip()
    return cleaned


def _run_sync[T](coro: Coroutine[Any, Any, T]) -> T:
    """Safely execute a coroutine from synchronous code, even if an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ---------------------------------------------------------------------------
# Scoped hybrid retriever (in-VPC Qdrant/OpenSearch OR DynamoDBMemoryStore + BM25)
# with RRF, latency-budgeted reranking, RetrievalTelemetry, and RagSearchTrace.
# ---------------------------------------------------------------------------

LexicalSearchFn = Callable[
    [str, int, "set[str] | None", "set[str] | None"],
    Awaitable[list[tuple[LexicalDocument, float]]],
]
LexicalSearchExplainedFn = Callable[
    [str, int, "set[str] | None", "set[str] | None"],
    Awaitable[tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]], float, float]],
]
ScopedPaperFallbackFn = Callable[
    [str, list[str], int, set[str]],
    Awaitable[list[MemoryEntry]],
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
    """Read-only hybrid retriever with paper/tenant scoping, budgeted reranking, telemetry, and RAG tracing."""

    def __init__(
        self,
        inner: DynamoDBMemoryStore,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int = 5,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
        rerank_budget_ms: float = 0.0,
        rerank_skip_margin: float = 0.0,
        lexical_search: LexicalSearchFn | None = None,
        lexical_search_explained: LexicalSearchExplainedFn | None = None,
        scoped_paper_fallback: ScopedPaperFallbackFn | None = None,
        include_explanations: bool | None = None,
        bm25_candidates: int | None = None,
        rrf_k: int = 60,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
        search_engine: HybridSearchEngine | None = None,
        embedder: Any | None = None,
        telemetry_sink: Callable[[RetrievalTelemetry], None] | None = None,
        visual_hit_sink: Callable[[dict[str, Any]], None] | None = None,
        paper_hit_sink: Callable[[str], None] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        on_search_trace: SearchTraceHook | None = None,
        prefetched_query: str | None = None,
        prefetched_task: asyncio.Task[tuple[list[MemoryEntry], RetrievalTelemetry, RagSearchTrace]] | None = None,
    ) -> None:
        self.name = inner.name
        self.description = inner.description
        self.max_search_results = max_search_results
        self.writable = False
        self.extraction = None
        self._inner = inner
        self._allowed = set(allowed_paper_ids) if allowed_paper_ids else None
        self._allowed_list = list(allowed_paper_ids) if allowed_paper_ids else None
        self._reranker = reranker
        self._rerank_candidates = max(1, int(rerank_candidates))
        self._rerank_budget_ms = max(0.0, float(rerank_budget_ms))
        self._rerank_skip_margin = max(0.0, float(rerank_skip_margin))
        self._lexical_search = lexical_search
        self._lexical_search_explained = lexical_search_explained
        self._scoped_paper_fallback = scoped_paper_fallback
        self._include_explanations = (
            bool(include_explanations)
            if include_explanations is not None
            else (trace_source == "rag_eval_playground")
        )
        self._bm25_candidates = max(1, int(bm25_candidates or rerank_candidates))
        self._rrf_k = rrf_k
        self._excluded = set(excluded_paper_ids) if excluded_paper_ids else None
        self._excluded_list = list(excluded_paper_ids) if excluded_paper_ids else None
        self._tenant_id = tenant_id.strip() if tenant_id and tenant_id.strip() else None
        self._search_engine = search_engine
        self._embedder = embedder
        self._telemetry_sink = telemetry_sink
        self._visual_hit_sink = visual_hit_sink
        self._paper_hit_sink = paper_hit_sink
        self._trace_source = trace_source
        self._session_id = session_id
        self._trace_id = trace_id
        self._on_search_trace = on_search_trace
        self._prefetched_query = (prefetched_query or "").strip() or None
        self._prefetched_task = prefetched_task
        self.last_telemetry: RetrievalTelemetry | None = None

        has_lexical = (
            lexical_search is not None
            or lexical_search_explained is not None
            or search_engine is not None
        )
        default_mode = "hybrid" if has_lexical else "semantic"
        resolved = (mode or default_mode).strip().lower()
        if resolved not in SEARCH_MODES:
            raise ValueError(f"search mode must be one of {SEARCH_MODES}; got {mode!r}")
        if resolved in ("hybrid", "keyword") and not has_lexical:
            resolved = "semantic"
        self.mode = resolved

    def _passes(self, meta: dict[str, Any] | None) -> bool:
        m = meta or {}
        if self._tenant_id is not None:
            item_tenant = m.get("tenant_id")
            if item_tenant and item_tenant != self._tenant_id:
                return False
        pid = m.get("paper_id")
        if self._allowed is not None and pid not in self._allowed:
            return False
        return not (self._excluded is not None and pid in self._excluded)

    async def _vector_search(self, query: str, target: int) -> tuple[list[MemoryEntry], float]:
        t0 = time.perf_counter()
        try:
            if self._allowed is None and self._excluded is None and self._tenant_id is None:
                entries = await self._inner.search(query, {"max_search_results": min(100, target)})
                return entries, round((time.perf_counter() - t0) * 1000.0, 2)
            overfetch = min(100, max(target * 5, 25))
            entries = await self._inner.search(query, {"max_search_results": overfetch})
            filtered = [e for e in entries if self._passes(e.metadata)][:target]

            # Scoped fallback on DynamoDB mode: when filtering to <=5 papers and post-filtering
            # yields fewer than target hits, supplement directly from those papers' memkeys chunks.
            if (
                self._allowed is not None
                and 1 <= len(self._allowed) <= SCOPED_FALLBACK_MAX_PAPERS
                and len(filtered) < target
                and self._scoped_paper_fallback is not None
            ):
                seen_keys = {_entry_key(e) for e in filtered}
                try:
                    supplement = await self._scoped_paper_fallback(
                        query,
                        sorted(self._allowed),
                        target - len(filtered),
                        seen_keys,
                    )
                    for item in supplement:
                        if self._passes(item.metadata) and _entry_key(item) not in seen_keys:
                            seen_keys.add(_entry_key(item))
                            filtered.append(item)
                            if len(filtered) >= target:
                                break
                except Exception:
                    logger.warning("Scoped paper fallback failed; continuing with vector hits.", exc_info=True)

            return filtered, round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception:
            logger.warning("Vector search failed; continuing without dense hits.", exc_info=True)
            return [], round((time.perf_counter() - t0) * 1000.0, 2)

    async def _bm25_search_explained(
        self, query: str
    ) -> tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]], float, float, float]:
        t0 = time.perf_counter()
        # Only compute expensive per-term BM25 explanations in rag_eval_playground mode.
        if self._include_explanations and self._lexical_search_explained is not None:
            try:
                query_analysis, hits, load_ms, score_ms = await self._lexical_search_explained(
                    query,
                    self._bm25_candidates,
                    self._allowed,
                    self._excluded,
                )
                filtered = [
                    (d, sc, exp) for d, sc, exp in hits if self._passes(d.metadata)
                ][: self._bm25_candidates]
                return query_analysis, filtered, round((time.perf_counter() - t0) * 1000.0, 2), load_ms, score_ms
            except Exception:
                logger.warning("BM25 lexical search failed; continuing with vector results only.", exc_info=True)
                return {}, [], round((time.perf_counter() - t0) * 1000.0, 2), 0.0, 0.0
        if self._lexical_search is None:
            if self._lexical_search_explained is not None:
                try:
                    query_analysis, hits, load_ms, score_ms = await self._lexical_search_explained(
                        query,
                        self._bm25_candidates,
                        self._allowed,
                        self._excluded,
                    )
                    filtered = [
                        (d, sc, exp) for d, sc, exp in hits if self._passes(d.metadata)
                    ][: self._bm25_candidates]
                    return query_analysis, filtered, round((time.perf_counter() - t0) * 1000.0, 2), load_ms, score_ms
                except Exception:
                    logger.warning("BM25 lexical search failed; continuing with vector results only.", exc_info=True)
                    return {}, [], round((time.perf_counter() - t0) * 1000.0, 2), 0.0, 0.0
            return {}, [], 0.0, 0.0, 0.0
        try:
            try:
                hits_simple = await self._lexical_search(
                    query,
                    self._bm25_candidates,
                    self._allowed,
                    self._excluded,
                )
            except TypeError:
                hits_simple = await self._lexical_search(
                    query,
                    self._bm25_candidates,
                    self._allowed,
                )
            filtered_simple = [
                (d, sc, {}) for d, sc in hits_simple if self._passes(d.metadata)
            ][: self._bm25_candidates]
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return {}, filtered_simple, elapsed, 0.0, elapsed
        except Exception:
            logger.warning("BM25 lexical search failed; continuing with vector results only.", exc_info=True)
            return {}, [], round((time.perf_counter() - t0) * 1000.0, 2), 0.0, 0.0

    @staticmethod
    def _wants_references(query: str) -> bool:
        q_lower = query.lower()
        return any(
            kw in q_lower for kw in ("reference", "citation", "bibliography", "cited", "acknowledg")
        )

    @staticmethod
    def _wants_visuals(query: str) -> bool:
        q_lower = query.lower()
        return any(
            kw in q_lower
            for kw in ("figure", "fig.", "graph", "chart", "plot", "diagram", "curve", "image", "visual", "table")
        )

    @staticmethod
    def _apply_ranking_modifiers(
        score: float,
        meta: dict[str, Any],
        *,
        wants_refs: bool,
        wants_visuals: bool = False,
    ) -> float:
        adjusted = score
        if not wants_refs:
            sec = str(meta.get("section") or "").strip().lower()
            if meta.get("is_reference") is True or sec in (
                "references",
                "bibliography",
                "works cited",
                "acknowledgments",
                "acknowledgements",
            ):
                adjusted *= 0.35

        if not wants_visuals and meta.get("chunk_type") == "visual_figure":
            # Prevent unrequested figure captions from displacing body passages in text Q&A.
            adjusted *= 0.35

        if meta.get("chunk_type") == "verified_fact":
            status = str(meta.get("fact_status") or "active").lower()
            if status == "superseded":
                adjusted *= 0.1
            else:
                adjusted *= 1.18
        return adjusted

    def _fuse(
        self,
        vector_entries: list[MemoryEntry],
        lexical_hits: list[tuple[LexicalDocument, float]] | list[tuple[LexicalDocument, float, dict[str, Any]]],
        *,
        query: str = "",
    ) -> list[MemoryEntry]:
        """Union dense + sparse hits, dedupe by key, and order by RRF.

        Preserves raw pre-boost RRF scores in ``_pre_boost_rrf_score`` so ``RERANKER_SKIP_MARGIN``
        is never artificially triggered by the 1.18x ``verified_fact`` multiplier.
        """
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
        for item in lexical_hits:
            doc, score = item[0], item[1]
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

        raw_fused = reciprocal_rank_fusion([vector_keys, lexical_keys], k=self._rrf_k)
        wants_refs = self._wants_references(query)
        wants_visuals = self._wants_visuals(query)
        boosted_fused: dict[str, float] = {}
        for key, item in merged.items():
            raw_score = raw_fused.get(key, 0.0)
            item["metadata"]["_pre_boost_rrf_score"] = round(raw_score, 6)
            boosted_fused[key] = self._apply_ranking_modifiers(
                raw_score,
                item["metadata"],
                wants_refs=wants_refs,
                wants_visuals=wants_visuals,
            )

        ordered = sorted(merged, key=lambda key: boosted_fused.get(key, 0.0), reverse=True)
        results: list[MemoryEntry] = []
        for key in ordered:
            item = merged[key]
            item["metadata"]["_rrf_score"] = round(boosted_fused.get(key, 0.0), 6)
            results.append(
                MemoryEntry(content=item["content"], store_name=item["store_name"], metadata=item["metadata"])
            )
        return results

    async def _search_via_engine_stages(
        self,
        query: str,
        target: int,
        telemetry: RetrievalTelemetry,
    ) -> tuple[
        list[MemoryEntry],
        list[MemoryEntry],
        list[tuple[LexicalDocument, float, dict[str, Any]]],
        dict[str, Any],
        float,
    ]:
        assert self._search_engine is not None
        engine = self._search_engine
        telemetry.backend = engine.backend_name

        search_vector_fn = getattr(engine, "search_vector", None)
        search_bm25_fn = getattr(engine, "search_bm25", None)
        if callable(search_vector_fn) and callable(search_bm25_fn):
            wants_refs = self._wants_references(query)
            wants_visuals = self._wants_visuals(query)
            bm25_target = max(target, self._bm25_candidates)

            def _hit_to_vector_entry(hit: Any) -> MemoryEntry:
                meta = dict(hit.metadata or {})
                raw_score = round(float(hit.score), 6)
                meta["_key"] = hit.key
                meta["_score"] = raw_score
                meta["_vector_score"] = raw_score
                meta["_retrieval_sources"] = ["vector"]
                return MemoryEntry(content=hit.content, store_name=self.name, metadata=meta)

            def _hit_to_lexical(hit: Any) -> tuple[LexicalDocument, float, dict[str, Any]]:
                meta = dict(hit.metadata or {})
                meta["_key"] = hit.key
                return (
                    LexicalDocument(key=hit.key, content=hit.content, metadata=meta),
                    float(hit.score),
                    {},
                )

            def _query_tokens_summary() -> dict[str, Any]:
                details = tokenize_detailed(query)
                return {
                    "raw_query": query,
                    "tokens": details["tokens"],
                    "unique_tokens": details["unique_tokens"],
                    "removed_stopwords": details["removed_stopwords"],
                    "expanded_sub_tokens": details["expanded_sub_tokens"],
                }

            async def _run_vector_branch() -> list[MemoryEntry]:
                if self._embedder is None:
                    return []
                t_emb = time.perf_counter()
                qvec = await self._embedder.embed(query, purpose="query")
                telemetry.embed_ms = (time.perf_counter() - t_emb) * 1000.0
                telemetry.embed_cache_hit = bool(getattr(self._embedder, "last_cache_hit", False))
                vec_hits, knn_ms = await search_vector_fn(
                    query_vector=qvec,
                    top_k=target,
                    allowed_paper_ids=self._allowed_list,
                    excluded_paper_ids=self._excluded_list,
                    tenant_id=self._tenant_id,
                )
                telemetry.dense_ms = knn_ms
                return [_hit_to_vector_entry(h) for h in vec_hits]

            async def _run_bm25_branch() -> list[tuple[LexicalDocument, float, dict[str, Any]]]:
                bm25_hits, bm25_ms = await search_bm25_fn(
                    query=query,
                    top_k=bm25_target,
                    allowed_paper_ids=self._allowed_list,
                    excluded_paper_ids=self._excluded_list,
                    tenant_id=self._tenant_id,
                )
                telemetry.sparse_ms = bm25_ms
                return [_hit_to_lexical(h) for h in bm25_hits]

            if self.mode == "keyword":
                lexical_hits = await _run_bm25_branch()
                t_fuse = time.perf_counter()
                candidates = self._fuse([], lexical_hits, query=query)
                telemetry.fuse_ms = round((time.perf_counter() - t_fuse) * 1000.0, 2)
                return (
                    candidates,
                    [],
                    lexical_hits,
                    _query_tokens_summary(),
                    round(telemetry.sparse_ms, 2),
                )

            if self.mode == "semantic":
                vector_entries = await _run_vector_branch()
                scored_entries: list[tuple[float, MemoryEntry]] = []
                for entry in vector_entries:
                    meta = dict(entry.metadata or {})
                    raw_score = float(meta.get("_vector_score", meta.get("_score")) or 0.0)
                    boosted_score = self._apply_ranking_modifiers(
                        raw_score,
                        meta,
                        wants_refs=wants_refs,
                        wants_visuals=wants_visuals,
                    )
                    meta["_pre_boost_rrf_score"] = round(raw_score, 6)
                    meta["_rrf_score"] = round(boosted_score, 6)
                    scored_entries.append(
                        (
                            boosted_score,
                            MemoryEntry(content=entry.content, store_name=entry.store_name, metadata=meta),
                        )
                    )
                scored_entries.sort(key=lambda pair: pair[0], reverse=True)
                candidates = [entry for _, entry in scored_entries]
                return candidates, vector_entries, [], {}, 0.0

            # Hybrid mode: run query embedding + k-NN concurrently with Lucene BM25.
            vec_res, bm25_res = await asyncio.gather(
                _run_vector_branch(),
                _run_bm25_branch(),
                return_exceptions=True,
            )
            if isinstance(vec_res, BaseException) and isinstance(bm25_res, BaseException):
                raise vec_res
            if isinstance(vec_res, BaseException):
                logger.warning(
                    "Search engine vector branch failed (%s); degrading gracefully to BM25 hits.",
                    vec_res,
                )
                vector_entries = []
            else:
                vector_entries = vec_res
            if isinstance(bm25_res, BaseException):
                logger.warning(
                    "Search engine BM25 branch failed (%s); degrading gracefully to vector hits.",
                    bm25_res,
                )
                lexical_hits = []
            else:
                lexical_hits = bm25_res

            t_fuse = time.perf_counter()
            candidates = self._fuse(vector_entries, lexical_hits, query=query)
            telemetry.fuse_ms = round((time.perf_counter() - t_fuse) * 1000.0, 2)
            return (
                candidates,
                vector_entries,
                lexical_hits,
                _query_tokens_summary(),
                round(telemetry.sparse_ms, 2),
            )

        # Fallback for engines implementing only single-RPC ``search()`` (e.g. Qdrant / mocks).
        candidates = await self._search_via_engine(query, target, telemetry)
        if self.mode == "keyword":
            lexical_hits = [
                (
                    LexicalDocument(
                        key=_entry_key(entry),
                        content=entry.content,
                        metadata=dict(entry.metadata or {}),
                    ),
                    float((entry.metadata or {}).get("_score") or 0.0),
                    {},
                )
                for entry in candidates
            ]
            return candidates, [], lexical_hits, {}, round(telemetry.sparse_ms, 2)
        if self.mode == "semantic":
            return candidates, list(candidates), [], {}, 0.0
        vec_entries = [
            entry
            for entry in candidates
            if "vector" in ((entry.metadata or {}).get("_retrieval_sources") or ["vector"])
        ]
        lex_hits = [
            (
                LexicalDocument(
                    key=_entry_key(entry),
                    content=entry.content,
                    metadata=dict(entry.metadata or {}),
                ),
                float((entry.metadata or {}).get("_bm25_score", (entry.metadata or {}).get("_score")) or 0.0),
                {},
            )
            for entry in candidates
            if "bm25" in ((entry.metadata or {}).get("_retrieval_sources") or [])
        ]
        return candidates, vec_entries, lex_hits, {}, round(telemetry.sparse_ms, 2)

    async def _search_via_engine(
        self,
        query: str,
        target: int,
        telemetry: RetrievalTelemetry,
    ) -> list[MemoryEntry]:
        assert self._search_engine is not None
        telemetry.backend = self._search_engine.backend_name
        query_vec: list[float] | None = None
        if self.mode != "keyword" and self._embedder is not None:
            t_emb = time.perf_counter()
            query_vec = await self._embedder.embed(query, purpose="query")
            telemetry.embed_ms = (time.perf_counter() - t_emb) * 1000.0
            telemetry.embed_cache_hit = bool(getattr(self._embedder, "last_cache_hit", False))

        hits, engine_ms = await self._search_engine.search(
            query=query,
            query_vector=query_vec,
            top_k=target,
            mode=self.mode,
            allowed_paper_ids=self._allowed_list,
            excluded_paper_ids=self._excluded_list,
            tenant_id=self._tenant_id,
        )
        if self.mode == "keyword":
            telemetry.sparse_ms = engine_ms
        else:
            telemetry.dense_ms = engine_ms

        wants_refs = self._wants_references(query)
        wants_visuals = self._wants_visuals(query)
        scored_entries: list[tuple[float, MemoryEntry]] = []
        for hit in hits:
            meta = dict(hit.metadata)
            raw_score = float(hit.score)
            boosted_score = self._apply_ranking_modifiers(
                raw_score,
                meta,
                wants_refs=wants_refs,
                wants_visuals=wants_visuals,
            )
            meta["_key"] = hit.key
            meta["_score"] = round(raw_score, 6)
            if self.mode == "keyword":
                meta["_bm25_score"] = round(raw_score, 6)
            else:
                meta["_vector_score"] = round(raw_score, 6)
            meta["_pre_boost_rrf_score"] = round(raw_score, 6)
            meta["_rrf_score"] = round(boosted_score, 6)
            meta["_retrieval_sources"] = list(hit.retrieval_sources)
            scored_entries.append(
                (
                    boosted_score,
                    MemoryEntry(content=hit.content, store_name=self.name, metadata=meta),
                )
            )
        scored_entries.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored_entries]

    def _should_skip_rerank(self, candidates: list[MemoryEntry]) -> str:
        if self._reranker is None:
            return "disabled"
        if self.mode == "keyword":
            return "keyword_mode"
        if self._trace_source == "ui_search":
            return "ui_search"
        if len(candidates) <= 1:
            return "single_candidate"
        if self._rerank_skip_margin > 0.0 and len(candidates) >= 2:
            m0 = candidates[0].metadata or {}
            m1 = candidates[1].metadata or {}
            s0 = float(m0.get("_pre_boost_rrf_score", m0.get("_rrf_score")) or 0.0)
            s1 = float(m1.get("_pre_boost_rrf_score", m1.get("_rrf_score")) or 0.0)
            if s0 > 0.0 and s0 >= s1 and (s0 - s1) / s0 >= self._rerank_skip_margin:
                return "high_margin"
        return ""

    async def search_with_trace(
        self,
        query: str,
        options: SearchOptions | None = None,
        *,
        record_trace: bool = True,
    ) -> tuple[list[MemoryEntry], RagSearchTrace]:
        """Run retrieval and return both hits and a complete ``RagSearchTrace``."""
        t_start = time.perf_counter()
        # Strip internal router/scope instructions injected by the orchestrator so they don't pollute embeddings.
        query = _strip_internal_query_injections(query)

        if self._prefetched_task is not None:
            task = self._prefetched_task
            expected_query = self._prefetched_query
            self._prefetched_task = None
            self._prefetched_query = None
            if expected_query is None or query.strip() == expected_query:
                try:
                    final_entries, telemetry, trace = await task
                    self.last_telemetry = telemetry
                    if self._telemetry_sink is not None:
                        self._telemetry_sink(telemetry)
                    if self._paper_hit_sink is not None:
                        for entry in final_entries:
                            pid = str((entry.metadata or {}).get("paper_id") or "").strip()
                            if pid:
                                self._paper_hit_sink(pid)
                    if self._visual_hit_sink is not None:
                        for entry in final_entries:
                            meta = entry.metadata or {}
                            if (
                                (meta.get("chunk_type") == "visual_figure" and meta.get("asset_id"))
                                or (meta.get("chunk_type") == "multimodal_profile" and meta.get("paper_id"))
                            ):
                                self._visual_hit_sink(dict(meta))
                    if record_trace and self._on_search_trace is not None and query.strip():
                        try:
                            await self._on_search_trace(trace)
                        except Exception:
                            logger.warning("Failed to persist RAG search trace; continuing.", exc_info=True)
                    return final_entries, trace
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.debug("Prefetched RAG search failed; falling back to live search.", exc_info=True)
            elif not task.done():
                task.cancel()

        requested = int((options or {}).get("max_search_results") or self.max_search_results or 5)
        mode = self.mode
        telemetry = RetrievalTelemetry(
            backend=self._search_engine.backend_name if self._search_engine else "dynamodb",
            mode=mode,
        )

        vector_target = (
            max(requested, self._rerank_candidates)
            if (mode != "semantic" or self._reranker)
            else requested
        )

        vector_entries: list[MemoryEntry] = []
        lexical_hits: list[tuple[LexicalDocument, float, dict[str, Any]]] = []
        bm25_query_analysis: dict[str, Any] = {}
        bm25_load_ms = 0.0
        bm25_score_ms = 0.0

        if self._search_engine is not None:
            (
                candidates,
                vector_entries,
                lexical_hits,
                bm25_query_analysis,
                bm25_score_ms,
            ) = await self._search_via_engine_stages(query, vector_target, telemetry)
        elif mode == "hybrid":
            (vector_entries, dense_ms), (
                bm25_query_analysis,
                lexical_hits,
                sparse_ms,
                bm25_load_ms,
                bm25_score_ms,
            ) = await asyncio.gather(
                self._vector_search(query, vector_target),
                self._bm25_search_explained(query),
            )
            telemetry.dense_ms = dense_ms
            telemetry.sparse_ms = sparse_ms
            telemetry.embed_cache_hit = bool(getattr(self._embedder, "last_cache_hit", False))
            t_fuse = time.perf_counter()
            candidates = self._fuse(vector_entries, lexical_hits, query=query)
            telemetry.fuse_ms = round((time.perf_counter() - t_fuse) * 1000.0, 2)
        elif mode == "keyword":
            (
                bm25_query_analysis,
                lexical_hits,
                telemetry.sparse_ms,
                bm25_load_ms,
                bm25_score_ms,
            ) = await self._bm25_search_explained(query)
            t_fuse = time.perf_counter()
            candidates = self._fuse([], lexical_hits, query=query)
            telemetry.fuse_ms = round((time.perf_counter() - t_fuse) * 1000.0, 2)
        else:
            vector_entries, telemetry.dense_ms = await self._vector_search(query, vector_target)
            telemetry.embed_cache_hit = bool(getattr(self._embedder, "last_cache_hit", False))
            candidates = list(vector_entries)

        telemetry.candidate_count = len(candidates)

        if self._reranker is not None:
            telemetry.rerank_model = str(
                getattr(self._reranker, "model_id", type(self._reranker).__name__) or ""
            )

        skip_reason = self._should_skip_rerank(candidates)
        final_entries: list[MemoryEntry] = candidates[:requested]
        reranker_used = False
        if skip_reason:
            telemetry.rerank_skipped = True
            telemetry.rerank_skip_reason = skip_reason
            telemetry.rerank_active_model = telemetry.rerank_model
        elif self._reranker is not None:
            t_rr = time.perf_counter()
            try:
                coro = self._reranker.rerank(
                    query,
                    [entry.content for entry in candidates],
                    top_n=requested,
                )
                ranked = (
                    await asyncio.wait_for(coro, timeout=self._rerank_budget_ms / 1000.0)
                    if self._rerank_budget_ms > 0.0
                    else await coro
                )
                fallback_reason = str(
                    getattr(self._reranker, "last_fallback_reason", "") or ""
                ).strip()
                telemetry.rerank_active_model = str(
                    getattr(self._reranker, "active_model_id", None)
                    or telemetry.rerank_model
                )
                telemetry.rerank_fallback_used = bool(
                    getattr(self._reranker, "fallback_used", False)
                )
                telemetry.rerank_fallback_reason = fallback_reason
                if fallback_reason:
                    telemetry.rerank_skipped = True
                    telemetry.rerank_skip_reason = fallback_reason
                else:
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
                        final_entries = reranked_entries[:requested]
                        reranker_used = True
            except TimeoutError:
                telemetry.rerank_skipped = True
                telemetry.rerank_skip_reason = "budget_timeout"
                telemetry.rerank_fallback_reason = "budget_timeout"
                telemetry.rerank_active_model = telemetry.rerank_model
                logger.warning(
                    "Reranker exceeded %.1f ms latency budget; falling back to RRF order.",
                    self._rerank_budget_ms,
                )
            except Exception:
                telemetry.rerank_skipped = True
                telemetry.rerank_skip_reason = "error"
                telemetry.rerank_fallback_reason = "error"
                telemetry.rerank_active_model = telemetry.rerank_model
                logger.warning(
                    "Reranker raised an error; falling back to RRF/vector order.",
                    exc_info=True,
                )
            telemetry.rerank_ms = round((time.perf_counter() - t_rr) * 1000.0, 2)

        telemetry.result_count = len(final_entries)
        telemetry.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        self.last_telemetry = telemetry
        if self._telemetry_sink is not None:
            self._telemetry_sink(telemetry)
        if self._paper_hit_sink is not None:
            for entry in final_entries:
                pid = str((entry.metadata or {}).get("paper_id") or "").strip()
                if pid:
                    self._paper_hit_sink(pid)
        if self._visual_hit_sink is not None:
            for entry in final_entries:
                meta = entry.metadata or {}
                if (
                    (meta.get("chunk_type") == "visual_figure" and meta.get("asset_id"))
                    or (meta.get("chunk_type") == "multimodal_profile" and meta.get("paper_id"))
                ):
                    self._visual_hit_sink(dict(meta))

        # Build RagSearchTrace with per-stage hits and cross-stage rank attribution
        # DynamoDB SearchVectors returns cosine distance (smaller = closer); external search
        # engines (OpenSearch / Qdrant) return higher-is-better similarity/hybrid scores.
        is_engine_score = self._search_engine is not None
        vector_rank_by_key: dict[str, int] = {}
        vector_dist_by_key: dict[str, float | None] = {}
        vector_hits_out: list[RagSearchHit] = []
        for rank_idx, entry in enumerate(vector_entries, start=1):
            key = _entry_key(entry)
            if key in vector_rank_by_key:
                continue
            vector_rank_by_key[key] = rank_idx
            meta = entry.metadata or {}
            raw_vec_score = _opt_float(meta.get("_score"))
            vector_dist_by_key[key] = raw_vec_score
            vec_dist = None if is_engine_score else raw_vec_score
            vec_sim = raw_vec_score if is_engine_score else _cosine_similarity_from_distance(raw_vec_score)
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
                    vector_distance=vec_dist,
                    vector_similarity=vec_sim,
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
            norm_exp = explanation if explanation else None
            bm25_exp_by_key[doc.key] = norm_exp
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
                    bm25_explanation=norm_exp,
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
            raw_vec_score = _opt_float(meta.get("_vector_score"))
            if raw_vec_score is None and key in vector_rank_by_key:
                raw_vec_score = vector_dist_by_key.get(key)
            vec_dist = None if is_engine_score else raw_vec_score
            vec_sim = (
                raw_vec_score
                if is_engine_score
                else _cosine_similarity_from_distance(raw_vec_score)
            )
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
                    vector_distance=vec_dist,
                    vector_similarity=vec_sim,
                    bm25_score=_opt_float(meta.get("_bm25_score")) or bm25_score_by_key.get(key),
                    bm25_explanation=bm25_exp_by_key.get(key),
                    rrf_score=_opt_float(meta.get("_rrf_score")),
                    retrieval_sources=list(
                        meta.get("_retrieval_sources")
                        or (["vector"] if key in vector_rank_by_key else [])
                    ),
                    vector_rank=vector_rank_by_key.get(key),
                    bm25_rank=bm25_rank_by_key.get(key),
                    rrf_rank=rank_idx,
                )
            )

        reranked_hits_out: list[RagSearchHit] = []
        for rank_idx, entry in enumerate(final_entries, start=1):
            key = _entry_key(entry)
            meta = entry.metadata or {}
            raw_vec_score = _opt_float(meta.get("_vector_score"))
            if raw_vec_score is None and key in vector_rank_by_key:
                raw_vec_score = vector_dist_by_key.get(key)
            vec_dist = None if is_engine_score else raw_vec_score
            vec_sim = (
                raw_vec_score
                if is_engine_score
                else _cosine_similarity_from_distance(raw_vec_score)
            )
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
                    vector_distance=vec_dist,
                    vector_similarity=vec_sim,
                    bm25_score=_opt_float(meta.get("_bm25_score")) or bm25_score_by_key.get(key),
                    bm25_explanation=bm25_exp_by_key.get(key),
                    rrf_score=_opt_float(meta.get("_rrf_score")),
                    rerank_score=_opt_float(meta.get("_rerank_score")),
                    retrieval_sources=list(
                        meta.get("_retrieval_sources")
                        or (["vector"] if key in vector_rank_by_key else [])
                    ),
                    vector_rank=vector_rank_by_key.get(key),
                    bm25_rank=bm25_rank_by_key.get(key),
                    rrf_rank=prev_rrf,
                    rank_delta_from_rrf=(prev_rrf - rank_idx) if prev_rrf is not None else None,
                )
            )

        vec_key_set = set(vector_rank_by_key)
        bm25_key_set = set(bm25_rank_by_key)
        overlap_count = len(vec_key_set & bm25_key_set)
        embedder_obj = self._embedder or getattr(self._inner, "_embedder", None)

        trace = RagSearchTrace(
            source=self._trace_source,  # type: ignore[arg-type]
            query=query,
            mode=mode,
            top_k=requested,
            allowed_paper_ids=sorted(self._allowed) if self._allowed is not None else None,
            excluded_paper_ids=sorted(self._excluded) if self._excluded is not None else None,
            session_id=self._session_id,
            trace_id=self._trace_id,
            embedding_model=str(
                getattr(embedder_obj, "model_id", type(embedder_obj).__name__ if embedder_obj else "")
            ),
            embedding_dimensions=_opt_int(getattr(embedder_obj, "dimensions", None)),
            reranker_model=(
                str(
                    getattr(self._reranker, "active_model_id", None)
                    or getattr(self._reranker, "model_id", type(self._reranker).__name__)
                )
                if self._reranker is not None
                else ""
            ),
            reranker_used=reranker_used,
            rrf_k=self._rrf_k,
            bm25_query_analysis=bm25_query_analysis,
            latency=RagSearchLatency(
                vector_ms=round(telemetry.embed_ms + telemetry.dense_ms, 2),
                embed_ms=round(telemetry.embed_ms, 2),
                dense_ms=round(telemetry.dense_ms, 2),
                bm25_ms=round(telemetry.sparse_ms, 2),
                bm25_index_load_ms=bm25_load_ms,
                bm25_score_ms=bm25_score_ms,
                rrf_ms=round(telemetry.fuse_ms, 2),
                rerank_ms=round(telemetry.rerank_ms, 2),
                total_ms=round(telemetry.total_ms, 2),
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
# PaperStore backed by strands-dynamodb-storage + optional in-VPC hybrid search
# ---------------------------------------------------------------------------


def _build_paper_profile_text(doc: PaperDocument) -> str:
    """Build the semantic retrieval profile text indexed into vector & lexical search."""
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


class DynamoDBPaperStore(PaperStore):
    """Unified PaperStore backed by ``strands-dynamodb-storage`` + optional Qdrant/OpenSearch.

    - ``DynamoDBStorage`` (with gzip + S3 offload >380 KB) stores paper metadata, parsed documents,
      raw PDF/image bytes, and Strands ``SnapshotSessionManager`` sessions.
    - When ``search_engine`` is configured (Qdrant or OpenSearch), hybrid dense + sparse retrieval
      and native pre-filtering execute in a single sub-100 ms in-VPC RPC.
    - Otherwise, ``DynamoDBMemoryStore`` + inverted-index ``BM25Index`` serve local/small libraries.
    """

    def __init__(
        self,
        *,
        storage: DynamoDBStorage,
        embedder: Embedder | Any,
        reranker: Any | None = None,
        rerank_candidates: int = 20,
        rerank_budget_ms: float = 0.0,
        rerank_skip_margin: float = 0.0,
        retrieval_mode: str = "hybrid",
        bm25_candidates: int = 20,
        chunk_chars: int = DEFAULT_CHUNK_CHARS,
        chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
        max_chunks_per_paper: int = DEFAULT_MAX_CHUNKS_PER_PAPER,
        skip_reference_embeddings: bool | None = None,
        search_engine: HybridSearchEngine | None = None,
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
        self._chunk_chars = max(200, int(chunk_chars))
        self._chunk_overlap_chars = max(0, int(chunk_overlap_chars))
        self._max_chunks_per_paper = max(1, int(max_chunks_per_paper))
        self._skip_reference_embeddings = (
            bool(skip_reference_embeddings)
            if skip_reference_embeddings is not None
            else _parse_bool_env("SKIP_REFERENCE_EMBEDDINGS", True)
        )
        self.search_engine: HybridSearchEngine | None = search_engine
        self._bm25_cache: tuple[bytes, BM25Index] | None = None
        self._bm25_lock = threading.Lock()
        self.base_storage: DynamoDBStorage = storage
        self.catalog_storage: DynamoDBStorage = storage.namespace(PAPERS_CATALOG_NAMESPACE)
        self.memory_storage: DynamoDBStorage = storage.namespace(PAPERS_MEMORY_NAMESPACE)
        self.rag_search_store: RagEvalSearchStore = RagEvalSearchStore(storage)
        self.embedder = embedder
        self.reranker = reranker
        self._rerank_candidates = max(1, int(rerank_candidates))
        self._rerank_budget_ms = max(0.0, float(rerank_budget_ms))
        self._rerank_skip_margin = max(0.0, float(rerank_skip_margin))
        self.last_telemetry: RetrievalTelemetry | None = None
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

    def _record_telemetry(self, telemetry: RetrievalTelemetry) -> None:
        self.last_telemetry = telemetry

    async def _persist_search_trace(self, trace: RagSearchTrace) -> None:
        # Never let background fact_synthesis queries evict user Q&A traces in rag/searches.
        if trace.source == "fact_synthesis":
            return
        await self.rag_search_store.asave(trace)

    def _scoped_store(
        self,
        *,
        allowed_paper_ids: list[str] | None,
        max_search_results: int,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
        telemetry_sink: Callable[[RetrievalTelemetry], None] | None = None,
        visual_hit_sink: Callable[[dict[str, Any]], None] | None = None,
        paper_hit_sink: Callable[[str], None] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        record_traces: bool = True,
        include_explanations: bool | None = None,
        prefetched_query: str | None = None,
        prefetched_task: asyncio.Task[tuple[list[MemoryEntry], RetrievalTelemetry, RagSearchTrace]] | None = None,
    ) -> ScopedDynamoDBMemoryStore:
        def _sink(tel: RetrievalTelemetry) -> None:
            self._record_telemetry(tel)
            if telemetry_sink is not None:
                telemetry_sink(tel)

        use_local_lexical = self.retrieval_mode == "hybrid" and self.search_engine is None
        return ScopedDynamoDBMemoryStore(
            self.memory_store,
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=max_search_results,
            reranker=self.reranker,
            rerank_candidates=self._rerank_candidates,
            rerank_budget_ms=self._rerank_budget_ms,
            rerank_skip_margin=self._rerank_skip_margin,
            lexical_search=self._lexical_search if use_local_lexical else None,
            lexical_search_explained=self._lexical_search_explained if use_local_lexical else None,
            scoped_paper_fallback=self._scoped_paper_fallback if self.search_engine is None else None,
            include_explanations=include_explanations,
            bm25_candidates=self._bm25_candidates,
            mode=mode,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
            search_engine=self.search_engine,
            embedder=self.embedder,
            telemetry_sink=_sink,
            visual_hit_sink=visual_hit_sink,
            paper_hit_sink=paper_hit_sink,
            trace_source=trace_source,
            session_id=session_id,
            trace_id=trace_id,
            on_search_trace=self._persist_search_trace if record_traces else None,
            prefetched_query=prefetched_query,
            prefetched_task=prefetched_task,
        )

    def start_prefetch_search(
        self,
        query: str,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int | None = None,
        tenant_id: str | None = None,
        session_id: str = "",
        trace_id: str = "",
    ) -> asyncio.Task[tuple[list[MemoryEntry], RetrievalTelemetry, RagSearchTrace]]:
        """Start speculative hybrid retrieval in the background to overlap with QueryRouter."""
        top_k = max_search_results or self._default_search_results
        scoped = self._scoped_store(
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=top_k,
            tenant_id=tenant_id,
            trace_source="memory_injection",
            session_id=session_id,
            trace_id=trace_id,
            record_traces=False,
        )

        async def _run() -> tuple[list[MemoryEntry], RetrievalTelemetry, RagSearchTrace]:
            entries, trace = await scoped.search_with_trace(
                query,
                {"max_search_results": top_k},
                record_trace=False,
            )
            tel = scoped.last_telemetry or RetrievalTelemetry(
                backend=self.search_engine.backend_name if self.search_engine else "dynamodb",
                mode=scoped.mode,
                result_count=len(entries),
            )
            return entries, tel, trace

        return asyncio.create_task(_run())

    def build_memory_manager(
        self,
        *,
        allowed_paper_ids: list[str] | None = None,
        max_search_results: int | None = None,
        enable_injection: bool = True,
        tenant_id: str | None = None,
        telemetry_sink: Callable[[RetrievalTelemetry], None] | None = None,
        visual_hit_sink: Callable[[dict[str, Any]], None] | None = None,
        paper_hit_sink: Callable[[str], None] | None = None,
        session_id: str = "",
        trace_id: str = "",
        prefetched_query: str | None = None,
        prefetched_task: asyncio.Task[tuple[list[MemoryEntry], RetrievalTelemetry, RagSearchTrace]] | None = None,
    ) -> MemoryManager:
        """Build the Strands ``MemoryManager`` that pre-selects papers via automatic injection."""
        top_k = max_search_results or self._default_search_results
        store: MemoryStore = self._scoped_store(
            allowed_paper_ids=allowed_paper_ids,
            max_search_results=top_k,
            tenant_id=tenant_id,
            telemetry_sink=telemetry_sink,
            visual_hit_sink=visual_hit_sink,
            paper_hit_sink=paper_hit_sink,
            trace_source="memory_injection",
            session_id=session_id,
            trace_id=trace_id,
            prefetched_query=prefetched_query if enable_injection else None,
            prefetched_task=prefetched_task if enable_injection else None,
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

    @staticmethod
    def _hash_key(sha256_hex: str) -> str:
        return f"{HASH_INDEX_PREFIX}{sha256_hex}"

    @staticmethod
    def _doi_key(normalized_doi: str) -> str:
        digest = hashlib.sha256(normalized_doi.encode("utf-8")).hexdigest()
        return f"doi/{digest}"

    @staticmethod
    def _arxiv_key(normalized_arxiv_id: str) -> str:
        return f"arxiv/{normalized_arxiv_id}"

    # --- Inverted-index BM25 (used when search_engine is None) ---

    def _memory_key_for(self, content: str) -> str:
        return f"memory/{self.memory_store.name}/{_content_hash(content)}"

    def _build_index_passages(self, document: PaperDocument) -> list[tuple[str, str, dict[str, Any]]]:
        """Build ``(storage_key, text, metadata)`` entries for profile + structural overlapping chunks.

        When ``SKIP_REFERENCE_EMBEDDINGS`` is enabled (default ``True``), reference/bibliography
        chunks (``is_reference=True``) are omitted from dense vector embeddings while full pages
        remain intact in ``doc/{paper_id}.json`` for ``read_paper`` and reference extraction.
        """
        meta = document.metadata
        base_meta = self._base_memory_metadata(document)
        profile_text = _build_paper_profile_text(document)
        profile_type = "multimodal_profile" if meta.has_raw_image else "profile"
        entries: list[tuple[str, str, dict[str, Any]]] = [
            (
                self._memory_key_for(profile_text),
                profile_text,
                {**base_meta, "chunk_type": profile_type},
            )
        ]
        seen_keys = {entries[0][0]}
        chunks = chunk_paper_document(
            document,
            chunk_chars=self._chunk_chars,
            overlap_chars=self._chunk_overlap_chars,
            max_chunks=self._max_chunks_per_paper,
        )
        for chunk in chunks:
            if self._skip_reference_embeddings and chunk.is_reference:
                continue
            key = self._memory_key_for(chunk.formatted_text)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            chunk_meta = {
                **base_meta,
                "chunk_type": "page",
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            }
            if chunk.page_end and chunk.page_end > chunk.page_number:
                chunk_meta["page_end"] = chunk.page_end
            if chunk.section:
                chunk_meta["section"] = chunk.section
            if chunk.is_reference:
                chunk_meta["is_reference"] = True
            entries.append((key, chunk.formatted_text, chunk_meta))
        return entries

    def _lexical_documents_for(self, document: PaperDocument) -> list[LexicalDocument]:
        docs = [
            LexicalDocument(key=key, content=text, metadata=meta)
            for key, text, meta in self._build_index_passages(document)
        ]
        seen = {d.key for d in docs}
        base_meta = self._base_memory_metadata(document)
        for asset in document.visual_assets or []:
            vtext = self._visual_passage_text(document, asset)
            vkey = self._memory_key_for(vtext)
            if vkey in seen:
                continue
            seen.add(vkey)
            docs.append(
                LexicalDocument(
                    key=vkey,
                    content=vtext,
                    metadata={
                        **base_meta,
                        "chunk_type": "visual_figure",
                        "asset_id": asset.asset_id,
                        "page_number": asset.page_number,
                        "visual_kind": asset.kind,
                        "mime_type": asset.mime_type,
                        "caption": asset.caption,
                        "width": asset.width,
                        "height": asset.height,
                    },
                )
            )
        return docs

    @staticmethod
    def _parse_lexical_payload(raw: bytes | None) -> list[LexicalDocument]:
        if not raw:
            return []
        try:
            items = json.loads(raw.decode("utf-8"))
        except Exception:
            return []
        docs: list[LexicalDocument] = []
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and item.get("key") and item.get("content"):
                docs.append(
                    LexicalDocument(
                        key=str(item["key"]),
                        content=str(item["content"]),
                        metadata=dict(item.get("metadata") or {}),
                    )
                )
        return docs

    @staticmethod
    def _encode_lexical_snapshot(version: bytes, docs: list[LexicalDocument]) -> bytes:
        payload = {
            "version": version.decode("utf-8", errors="ignore"),
            "docs": [
                {"key": d.key, "content": d.content, "metadata": d.metadata}
                for d in docs
            ],
        }
        return gzip.compress(json.dumps(payload, separators=(",", ":")).encode("utf-8"), compresslevel=1)

    @staticmethod
    def _decode_lexical_snapshot(raw: bytes, expected_version: bytes) -> list[LexicalDocument] | None:
        try:
            data = json.loads(gzip.decompress(raw))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if str(data.get("version") or "") != expected_version.decode("utf-8", errors="ignore"):
            return None
        raw_docs = data.pop("docs", None)
        data.clear()
        if not isinstance(raw_docs, list):
            return None
        docs: list[LexicalDocument] = []
        for idx in range(len(raw_docs)):
            item = raw_docs[idx]
            raw_docs[idx] = None
            if isinstance(item, dict) and item.get("key") and item.get("content"):
                meta = item.get("metadata")
                docs.append(
                    LexicalDocument(
                        key=str(item["key"]),
                        content=str(item["content"]),
                        metadata=meta if isinstance(meta, dict) else {},
                    )
                )
        raw_docs.clear()
        return docs

    async def _persist_lexical_snapshot(self, version: bytes, docs: list[LexicalDocument]) -> None:
        if not version:
            return
        with contextlib.suppress(Exception):
            encoded = await asyncio.to_thread(self._encode_lexical_snapshot, version, docs)
            await self.catalog_storage.write(LEXICAL_SNAPSHOT_KEY, encoded)

    async def _write_lexical_documents(self, paper_id: str, docs: list[LexicalDocument]) -> None:
        payload = [{"key": d.key, "content": d.content, "metadata": d.metadata} for d in docs]
        await self.catalog_storage.write(self._lexical_key(paper_id), json.dumps(payload).encode("utf-8"))
        new_version = uuid.uuid4().hex.encode("utf-8")
        await self.catalog_storage.write(LEXICAL_VERSION_KEY, new_version)
        # Incrementally update in-process inverted index instead of forcing a full reload.
        snapshot_docs: list[LexicalDocument] | None = None
        with self._bm25_lock:
            if self._bm25_cache is not None:
                _, idx = self._bm25_cache
                idx.remove_paper(paper_id)
                idx.add_documents(docs)
                self._bm25_cache = (new_version, idx)
                snapshot_docs = idx.active_documents()
        if snapshot_docs is not None:
            await self._persist_lexical_snapshot(new_version, snapshot_docs)

    async def _write_fact_lexical_documents(
        self, paper_id: str, docs: list[LexicalDocument]
    ) -> None:
        payload = [{"key": d.key, "content": d.content, "metadata": d.metadata} for d in docs]
        await self.catalog_storage.write(
            self._fact_lexical_key(paper_id),
            json.dumps(payload).encode("utf-8"),
        )
        new_version = uuid.uuid4().hex.encode("utf-8")
        await self.catalog_storage.write(LEXICAL_VERSION_KEY, new_version)
        snapshot_docs: list[LexicalDocument] | None = None
        with self._bm25_lock:
            if self._bm25_cache is not None:
                _, idx = self._bm25_cache
                idx.remove_paper(paper_id, chunk_type="verified_fact")
                idx.add_documents(docs)
                self._bm25_cache = (new_version, idx)
                snapshot_docs = idx.active_documents()
        if snapshot_docs is not None:
            await self._persist_lexical_snapshot(new_version, snapshot_docs)

    async def _bump_lexical_version(
        self,
        *,
        removed_paper_id: str | None = None,
        removed_chunk_type: str | None = None,
    ) -> None:
        new_version = uuid.uuid4().hex.encode("utf-8")
        await self.catalog_storage.write(LEXICAL_VERSION_KEY, new_version)
        snapshot_docs: list[LexicalDocument] | None = None
        with self._bm25_lock:
            if removed_paper_id and self._bm25_cache is not None:
                _, idx = self._bm25_cache
                idx.remove_paper(removed_paper_id, chunk_type=removed_chunk_type)
                self._bm25_cache = (new_version, idx)
                snapshot_docs = idx.active_documents()
            else:
                self._bm25_cache = None
        if snapshot_docs is not None:
            await self._persist_lexical_snapshot(new_version, snapshot_docs)

    async def _load_bm25_index(self) -> BM25Index:
        version = await self.catalog_storage.read(LEXICAL_VERSION_KEY) or b""
        with self._bm25_lock:
            cached = self._bm25_cache
        if cached is not None and cached[0] == version:
            return cached[1]

        # Fast path: single consolidated gzip snapshot read instead of N per-paper reads + meta scan.
        if version:
            snap_raw = await self.catalog_storage.read(LEXICAL_SNAPSHOT_KEY)
            if snap_raw:
                snap_docs = await asyncio.to_thread(self._decode_lexical_snapshot, snap_raw, version)
                if snap_docs is not None:
                    index = await asyncio.to_thread(BM25Index, snap_docs)
                    with self._bm25_lock:
                        self._bm25_cache = (version, index)
                    return index

        lexical_keys = await self.catalog_storage.list(LEXICAL_PREFIX)
        indexed_ids = {k[len(LEXICAL_PREFIX) : -len(".json")] for k in lexical_keys if k.endswith(".json")}
        payloads = await _gather_bounded(
            (self.catalog_storage.read(k) for k in lexical_keys),
            limit=DDB_FANOUT_CONCURRENCY,
        )
        documents: list[LexicalDocument] = []
        for raw in payloads:
            documents.extend(self._parse_lexical_payload(raw))

        # Backfill legacy papers that were vector-indexed before BM25 existed.
        # Guard against concurrent ingestion races: re-read lexical/{pid}.json before writing so we
        # NEVER overwrite a concurrently saved lexical file or drop visual_figure chunks.
        backfilled = False
        for meta_key in await self.catalog_storage.list("meta/"):
            paper_id = meta_key[len("meta/") : -len(".json")] if meta_key.endswith(".json") else ""
            if not paper_id or paper_id in indexed_ids:
                continue
            existing_lex = await self.catalog_storage.read(self._lexical_key(paper_id))
            if existing_lex is not None:
                documents.extend(self._parse_lexical_payload(existing_lex))
                continue
            doc = await self.aget(paper_id)
            if doc is None:
                continue
            new_docs = self._lexical_documents_for(doc)
            payload = [{"key": d.key, "content": d.content, "metadata": d.metadata} for d in new_docs]
            # Final race check right before writing backfilled lexical entries.
            if await self.catalog_storage.read(self._lexical_key(paper_id)) is None:
                await self.catalog_storage.write(
                    self._lexical_key(paper_id), json.dumps(payload).encode("utf-8")
                )
            documents.extend(new_docs)
            backfilled = True
        if backfilled or (documents and not version):
            version = uuid.uuid4().hex.encode("utf-8")
            await self.catalog_storage.write(LEXICAL_VERSION_KEY, version)

        index = await asyncio.to_thread(BM25Index, documents)
        with self._bm25_lock:
            self._bm25_cache = (version, index)
        if version:
            await self._persist_lexical_snapshot(version, documents)
        return index

    async def _scoped_paper_fallback(
        self,
        query: str,
        paper_ids: list[str],
        needed: int,
        existing_keys: set[str],
    ) -> list[MemoryEntry]:
        """Supplement DynamoDB post-filter shortfall directly from scoped papers' memkeys chunks."""
        if needed <= 0 or not paper_ids or len(paper_ids) > SCOPED_FALLBACK_MAX_PAPERS:
            return []

        query_tokens = set(tokenize(query))
        candidates: list[tuple[float, MemoryEntry]] = []
        seen = set(existing_keys)

        async def _load_paper_chunks(pid: str) -> list[tuple[str, str, dict[str, Any]]]:
            lex_raw, fact_lex_raw, mem_raw, fact_mem_raw = await asyncio.gather(
                self.catalog_storage.read(self._lexical_key(pid)),
                self.catalog_storage.read(self._fact_lexical_key(pid)),
                self.catalog_storage.read(self._memkeys_key(pid)),
                self.catalog_storage.read(self._fact_memkeys_key(pid)),
            )
            by_key: dict[str, tuple[str, dict[str, Any]]] = {}
            for raw in (lex_raw, fact_lex_raw):
                for ldoc in self._parse_lexical_payload(raw):
                    by_key[ldoc.key] = (ldoc.content, dict(ldoc.metadata))

            manifest_keys: list[str] = []
            for raw in (mem_raw, fact_mem_raw):
                if not raw:
                    continue
                with contextlib.suppress(Exception):
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, list):
                        manifest_keys.extend(k for k in parsed if isinstance(k, str) and k)

            missing_keys = [k for k in manifest_keys if k not in by_key and k not in seen][:40]
            if missing_keys:
                raw_blobs = await _gather_bounded(
                    (self.memory_storage.read(k) for k in missing_keys),
                    limit=DDB_FANOUT_CONCURRENCY,
                )
                for k, blob in zip(missing_keys, raw_blobs, strict=True):
                    if blob:
                        by_key[k] = (
                            blob.decode("utf-8", errors="replace"),
                            {"paper_id": pid, "_key": k, "chunk_type": "page"},
                        )

            return [(k, text, meta) for k, (text, meta) in by_key.items()]

        per_paper = await _gather_bounded(
            (_load_paper_chunks(pid) for pid in paper_ids),
            limit=DDB_FANOUT_CONCURRENCY,
        )
        for chunk_list in per_paper:
            for key, content, meta in chunk_list:
                if key in seen or not content.strip():
                    continue
                seen.add(key)
                doc_tokens = set(tokenize(content))
                overlap = len(query_tokens & doc_tokens) / max(1, len(query_tokens)) if query_tokens else 0.0
                ctype = str(meta.get("chunk_type") or "")
                tie_break = 0.05 if ctype in ("profile", "multimodal_profile", "verified_fact") else 0.0
                score = overlap + tie_break
                entry_meta = dict(meta)
                entry_meta["_key"] = key
                entry_meta["_scoped_fallback"] = True
                candidates.append(
                    (
                        score,
                        MemoryEntry(
                            content=content,
                            store_name=self.memory_store.name,
                            metadata=entry_meta,
                        ),
                    )
                )

        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in candidates[:needed]]

    async def _lexical_search(
        self,
        query: str,
        top_k: int,
        allowed_paper_ids: set[str] | None,
        excluded_paper_ids: set[str] | None = None,
    ) -> list[tuple[LexicalDocument, float]]:
        index = await self._load_bm25_index()
        return await asyncio.to_thread(
            index.search,
            query,
            top_k=top_k,
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
        )

    async def _lexical_search_explained(
        self,
        query: str,
        top_k: int,
        allowed_paper_ids: set[str] | None,
        excluded_paper_ids: set[str] | None = None,
    ) -> tuple[dict[str, Any], list[tuple[LexicalDocument, float, dict[str, Any]]], float, float]:
        # Honor monkeypatched `_lexical_search` overrides in tests/callers.
        if getattr(self._lexical_search, "__func__", None) is not DynamoDBPaperStore._lexical_search:
            t_score = time.perf_counter()
            try:
                hits = await self._lexical_search(query, top_k, allowed_paper_ids, excluded_paper_ids)
            except TypeError:
                hits = await self._lexical_search(query, top_k, allowed_paper_ids)
            score_ms = round((time.perf_counter() - t_score) * 1000, 2)
            return {}, [(doc, score, {}) for doc, score in hits], 0.0, score_ms

        t_load = time.perf_counter()
        index = await self._load_bm25_index()
        load_ms = round((time.perf_counter() - t_load) * 1000, 2)

        t_score = time.perf_counter()
        query_analysis, explained = await asyncio.to_thread(
            index.search_explained,
            query,
            top_k=top_k,
            allowed_paper_ids=allowed_paper_ids,
            excluded_paper_ids=excluded_paper_ids,
        )
        score_ms = round((time.perf_counter() - t_score) * 1000, 2)
        return query_analysis, explained, load_ms, score_ms

    @staticmethod
    def _base_memory_metadata(document: PaperDocument) -> dict[str, Any]:
        meta = document.metadata
        return {
            "paper_id": meta.paper_id,
            "tenant_id": meta.tenant_id or "default",
            "title": meta.title,
            "source_type": meta.source_type,
            "content_type": meta.content_type,
            "page_count": meta.page_count,
            "has_raw_pdf": meta.has_raw_pdf,
            "has_raw_image": meta.has_raw_image,
        }

    async def _delete_paper_memories(self, paper_id: str) -> None:
        if self.search_engine is not None:
            with contextlib.suppress(Exception):
                await self.search_engine.delete_paper(paper_id)

        raw_keys = await self.catalog_storage.read(self._memkeys_key(paper_id))
        if raw_keys:
            try:
                keys = json.loads(raw_keys.decode("utf-8"))
            except Exception:
                keys = []
            valid_keys = [k for k in keys if isinstance(k, str) and k] if isinstance(keys, list) else []
            if valid_keys:
                async def _del_one(k: str) -> None:
                    with contextlib.suppress(Exception):
                        await self.memory_storage.delete(k)

                await _gather_bounded((_del_one(k) for k in valid_keys), limit=DDB_FANOUT_CONCURRENCY)
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._memkeys_key(paper_id))
        if self.search_engine is None:
            with contextlib.suppress(Exception):
                await self.catalog_storage.delete(self._lexical_key(paper_id))
            with contextlib.suppress(Exception):
                await self._bump_lexical_version(removed_paper_id=paper_id)
        await self._delete_fact_memories(paper_id)

    @staticmethod
    def _fact_memkeys_key(paper_id: str) -> str:
        return f"factmemkeys/{paper_id}.json"

    @staticmethod
    def _fact_lexical_key(paper_id: str) -> str:
        return f"{LEXICAL_PREFIX}facts_{paper_id}.json"

    async def _delete_fact_memories(self, paper_id: str) -> None:
        raw_keys = await self.catalog_storage.read(self._fact_memkeys_key(paper_id))
        valid_keys: list[str] = []
        if raw_keys:
            try:
                keys = json.loads(raw_keys.decode("utf-8"))
            except Exception:
                keys = []
            if isinstance(keys, list):
                valid_keys = [k for k in keys if isinstance(k, str) and k]

        if self.search_engine is not None and valid_keys:
            delete_keys_fn = getattr(self.search_engine, "delete_keys", None)
            if callable(delete_keys_fn):
                with contextlib.suppress(Exception):
                    await delete_keys_fn(valid_keys)

        if valid_keys:
            async def _del_one(k: str) -> None:
                with contextlib.suppress(Exception):
                    await self.memory_storage.delete(k)

            await _gather_bounded((_del_one(k) for k in valid_keys), limit=DDB_FANOUT_CONCURRENCY)
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._fact_memkeys_key(paper_id))
        if self.search_engine is None:
            with contextlib.suppress(Exception):
                await self.catalog_storage.delete(self._fact_lexical_key(paper_id))
            with contextlib.suppress(Exception):
                await self._bump_lexical_version(
                    removed_paper_id=paper_id,
                    removed_chunk_type="verified_fact",
                )

    async def aindex_facts_for_paper(self, paper_id: str, facts: list[Any]) -> int:
        """Embed active verified/unverified PaperFacts into OpenSearch or DynamoDB + BM25 retrieval.

        Indexed as ``chunk_type="verified_fact"`` so general user questions can retrieve
        distilled, citation-backed facts directly alongside source paper chunks.
        """
        await self._delete_fact_memories(paper_id)
        indexable = [
            f
            for f in (facts or [])
            if getattr(f, "verification_status", "") != "rejected"
            and getattr(f, "fact_status", "active") != "superseded"
            and str(getattr(f, "claim_text", "") or "").strip()
        ]
        if not indexable:
            return 0

        entries: list[tuple[str, str, dict[str, Any]]] = []
        seen_keys: set[str] = set()
        for fact in indexable:
            fact_id = str(getattr(fact, "fact_id", "") or "")
            title = str(getattr(fact, "paper_title", "") or "")
            citation = str(getattr(fact, "citation_short", "") or "")
            design_label = str(getattr(fact, "study_design_label", "") or "")
            rating = int(getattr(fact, "evidence_rating", 3) or 3)
            causal = bool(getattr(fact, "proves_causation", False))
            status = str(getattr(fact, "fact_status", "active") or "active")
            claim = str(getattr(fact, "claim_text", "") or "").strip()
            desc = str(getattr(fact, "plain_description", "") or "").strip()
            method_summary = str(getattr(fact, "methodology_summary", "") or "").strip()
            caveat = str(getattr(fact, "key_caveat", "") or "").strip()
            topics = [str(t) for t in (getattr(fact, "topics", None) or []) if t]
            supp_ids = [str(p) for p in (getattr(fact, "supporting_paper_ids", None) or [paper_id]) if p]

            lines = [
                f"Verified Fact | Citation: {citation} | Paper ID: {paper_id} | Title: {title} | "
                f"Design: {design_label} (Rating {rating}/5, Causation: {'yes' if causal else 'no'}) | Status: {status}",
                f"Claim: {claim}",
            ]
            if desc:
                lines.append(f"Implications: {desc}")
            if method_summary:
                lines.append(f"How the research was done: {method_summary}")
            if caveat:
                lines.append(f"Caveats: {caveat}")
            if topics:
                lines.append(f"Topics: {', '.join(topics)}")
            text = "\n".join(lines)
            key = self._memory_key_for(f"fact:{fact_id}:{text}")
            if key in seen_keys:
                continue
            seen_keys.add(key)
            meta: dict[str, Any] = {
                "paper_id": paper_id,
                "tenant_id": str(getattr(fact, "tenant_id", "") or "default"),
                "title": title[:240],
                "chunk_type": "verified_fact",
                "fact_id": fact_id,
                "citation_short": citation[:120],
                "study_design": str(getattr(fact, "study_design", "") or ""),
                "evidence_rating": rating,
                "verification_status": str(getattr(fact, "verification_status", "unverified") or "unverified"),
                "fact_status": status,
                "supporting_paper_ids": ",".join(supp_ids[:10]),
            }
            pages = getattr(fact, "citation_pages", None) or []
            if pages:
                meta["page_number"] = int(pages[0])
            entries.append((key, text, meta))

        if not entries:
            return 0

        try:
            vectors = await self._embed_passages([e[1] for e in entries])
        except Exception:
            logger.warning("Fact embedding failed for paper %s; facts remain stored in Feed table.", paper_id, exc_info=True)
            return 0

        if self.search_engine is not None:
            search_chunks = [
                SearchChunk(
                    key=key,
                    paper_id=paper_id,
                    content=text,
                    vector=vec,
                    metadata=meta,
                )
                for (key, text, meta), vec in zip(entries, vectors, strict=True)
            ]
            try:
                await self.search_engine.upsert_chunks(search_chunks)
                stored_keys = [c.key for c in search_chunks]
                await self.catalog_storage.write(
                    self._fact_memkeys_key(paper_id),
                    json.dumps(stored_keys).encode("utf-8"),
                )
                return len(stored_keys)
            except Exception:
                logger.warning(
                    "Failed syncing embedded facts for paper %s to search engine '%s'.",
                    paper_id,
                    self.search_engine.backend_name,
                    exc_info=True,
                )
                return 0

        stored_keys: list[str] = []
        lexical_docs: list[LexicalDocument] = []

        async def _write_fact(item: tuple[tuple[str, str, dict[str, Any]], list[float]]) -> tuple[str, LexicalDocument] | None:
            (key, text, meta), vec = item
            try:
                await self.memory_storage.write(
                    key,
                    text.encode("utf-8"),
                    vector=vec,
                    metadata=meta,
                )
                return key, LexicalDocument(key=key, content=text, metadata=meta)
            except Exception:
                logger.warning("Failed writing embedded fact %s for paper %s.", key, paper_id, exc_info=True)
                return None

        written = await _gather_bounded(
            (_write_fact(pair) for pair in zip(entries, vectors, strict=True)),
            limit=DDB_FANOUT_CONCURRENCY,
        )
        for res in written:
            if res is not None:
                stored_keys.append(res[0])
                lexical_docs.append(res[1])

        if stored_keys:
            await self.catalog_storage.write(
                self._fact_memkeys_key(paper_id),
                json.dumps(stored_keys).encode("utf-8"),
            )
            await self._write_fact_lexical_documents(paper_id, lexical_docs)
        return len(stored_keys)

    async def _embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        batch_fn = getattr(self.embedder, "embed_batch", None)
        if callable(batch_fn):
            try:
                return await batch_fn(
                    texts,
                    purpose="document",
                    batch_size=32,
                    max_concurrency=TEXT_EMBED_BATCH_CONCURRENCY,
                )
            except TypeError:
                return await batch_fn(texts, purpose="document")
        return await _gather_bounded(
            (self.embedder.embed(t, purpose="document") for t in texts),
            limit=TEXT_EMBED_BATCH_CONCURRENCY,
        )

    @staticmethod
    def _visual_key(paper_id: str, asset_id: str) -> str:
        return f"visual/{paper_id}/{asset_id}"

    @staticmethod
    def _visual_passage_text(document: PaperDocument, asset: PaperVisualAsset) -> str:
        meta = document.metadata
        cap = asset.caption.strip() or f"{asset.kind.replace('_', ' ')} on page {asset.page_number}"
        return (
            f"Paper ID: {meta.paper_id} | Title: {meta.title} | Page {asset.page_number} | "
            f"Visual ({asset.kind}, asset_id={asset.asset_id}): {cap}"
        )

    async def _persist_visual_assets(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
    ) -> dict[str, tuple[PaperVisualAsset, bytes]]:
        """Extract and store visual figures/graphs from PDFs or uploaded images."""
        meta = document.metadata
        extracted: list[tuple[PaperVisualAsset, bytes]] = []
        if meta.has_raw_pdf and raw_bytes:
            extracted = await asyncio.to_thread(
                extract_pdf_visual_assets,
                raw_bytes,
                paper_id=meta.paper_id,
                pages=document.pages,
            )
        elif meta.has_raw_image and raw_bytes:
            mime: str = "image/jpeg" if meta.content_type == "image/jpeg" else "image/png"
            digest = hashlib.sha256(raw_bytes).hexdigest()[:8]
            caption = (
                meta.analysis.summary[:240]
                if meta.analysis and meta.analysis.summary
                else f"Uploaded scientific image: {meta.title}"
            )
            asset = PaperVisualAsset(
                asset_id=f"img_{digest}",
                paper_id=meta.paper_id,
                page_number=1,
                kind="uploaded_image",
                mime_type="image/jpeg" if mime == "image/jpeg" else "image/png",
                caption=caption,
            )
            extracted = [(asset, raw_bytes)]

        stored_assets: list[PaperVisualAsset] = []
        by_id: dict[str, tuple[PaperVisualAsset, bytes]] = {}
        for asset, img_bytes in extracted:
            vkey = self._visual_key(meta.paper_id, asset.asset_id)
            asset.paper_id = meta.paper_id
            asset.storage_key = vkey
            await self.catalog_storage.write(vkey, img_bytes)
            stored_assets.append(asset)
            by_id[asset.asset_id] = (asset, img_bytes)

        if stored_assets:
            document.visual_assets = stored_assets
            meta.visual_asset_count = len(stored_assets)
        return by_id

    async def aget_visual_bytes(self, paper_id: str, asset_id: str) -> tuple[bytes, str] | None:
        """Retrieve raw PNG/JPEG bytes and MIME type for an extracted paper figure/graph."""
        data = await self.catalog_storage.read(self._visual_key(paper_id, asset_id))
        if not data:
            return None
        mime = "image/jpeg" if data.startswith(b"\xff\xd8\xff") else "image/png"
        return data, mime

    def get_visual_bytes(self, paper_id: str, asset_id: str) -> tuple[bytes, str] | None:
        return _run_sync(self.aget_visual_bytes(paper_id, asset_id))

    @staticmethod
    async def _notify_progress(
        on_progress: Callable[[str, str, int | None], Awaitable[None] | None] | None,
        stage: str,
        message: str,
        progress: int | None = None,
    ) -> None:
        if on_progress is None:
            return
        try:
            maybe_coro = on_progress(stage, message, progress)
            if maybe_coro is not None:
                await maybe_coro
        except Exception:
            logger.debug("Progress callback failed; ignoring.", exc_info=True)

    async def _index_paper_vectors(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        visual_bytes_by_id: dict[str, tuple[PaperVisualAsset, bytes]] | None = None,
        on_progress: Callable[[str, str, int | None], Awaitable[None] | None] | None = None,
        warnings_out: list[str] | None = None,
    ) -> list[str]:
        """Embed (in batches + parallel multimodal for figures/graphs) and index into search backend."""
        meta = document.metadata
        await self._delete_paper_memories(meta.paper_id)

        passages = self._build_index_passages(document)
        if not passages:
            return []

        profile_key, profile_text, profile_meta = passages[0]
        body_passages = passages[1:]

        multimodal_fn = getattr(self.embedder, "embed_multimodal", None)
        use_multimodal_profile = bool(meta.has_raw_image and raw_bytes and callable(multimodal_fn))
        multimodal_unavailable = False

        def _record_multimodal_warning() -> None:
            warn_msg = (
                "Multimodal image embedding is temporarily unavailable on the embedding provider; "
                "indexed using extracted text and visual analysis instead."
            )
            if warnings_out is not None and warn_msg not in warnings_out:
                warnings_out.append(warn_msg)

        vectors_by_key: dict[str, list[float]] = {}
        if use_multimodal_profile:
            assert multimodal_fn is not None
            await self._notify_progress(
                on_progress,
                "embedding",
                "Generating multimodal image + text embedding...",
                80,
            )
            try:
                vectors_by_key[profile_key] = await multimodal_fn(
                    text=profile_text,
                    image_bytes=raw_bytes,
                    image_mime_type=meta.content_type,
                    purpose="document",
                )
            except Exception:
                multimodal_unavailable = True
                logger.warning(
                    "Multimodal profile embedding failed for paper '%s'; falling back to text-only embedding.",
                    meta.paper_id,
                    exc_info=True,
                )
                _record_multimodal_warning()
                await self._notify_progress(
                    on_progress,
                    "embedding_fallback",
                    "Image embedding provider unavailable — falling back to text-only embedding...",
                    83,
                )
                vectors_by_key[profile_key] = await self.embedder.embed(
                    profile_text, purpose="document"
                )
            if body_passages:
                await self._notify_progress(
                    on_progress,
                    "embedding",
                    f"Embedding {len(body_passages)} text chunks...",
                    85,
                )
                body_vecs = await self._embed_passages([t for _, t, _ in body_passages])
                for (key, _, _), vec in zip(body_passages, body_vecs, strict=True):
                    vectors_by_key[key] = vec
        else:
            await self._notify_progress(
                on_progress,
                "embedding",
                f"Embedding {len(passages)} text {'passage' if len(passages) == 1 else 'passages'}...",
                82,
            )
            all_vecs = await self._embed_passages([t for _, t, _ in passages])
            for (key, _, _), vec in zip(passages, all_vecs, strict=True):
                vectors_by_key[key] = vec

        # Embed every extracted PDF figure/graph/chart (and uploaded image) via multimodal embeddings
        # with bounded concurrency (Semaphore(6)) after probing the first item for provider availability.
        base_meta = self._base_memory_metadata(document)
        visual_passages: list[tuple[str, str, dict[str, Any]]] = []
        visual_items: list[tuple[PaperVisualAsset, bytes | None]] = []
        if visual_bytes_by_id:
            visual_items = [(asset, img_bytes) for asset, img_bytes in visual_bytes_by_id.values()]
        elif document.visual_assets:
            loaded_list = await _gather_bounded(
                (self.aget_visual_bytes(meta.paper_id, asset.asset_id) for asset in document.visual_assets),
                limit=DDB_FANOUT_CONCURRENCY,
            )
            for asset, loaded in zip(document.visual_assets, loaded_list, strict=True):
                visual_items.append((asset, loaded[0] if loaded else None))

        seen_keys = {k for k, _, _ in passages}
        pending_visuals: list[tuple[str, str, dict[str, Any], PaperVisualAsset, bytes | None]] = []
        for asset, img_bytes in visual_items:
            vtext = self._visual_passage_text(document, asset)
            vkey = self._memory_key_for(vtext)
            if vkey in seen_keys:
                continue
            seen_keys.add(vkey)
            vmeta = {
                **base_meta,
                "chunk_type": "visual_figure",
                "asset_id": asset.asset_id,
                "page_number": asset.page_number,
                "visual_kind": asset.kind,
                "mime_type": asset.mime_type,
                "caption": asset.caption,
                "width": asset.width,
                "height": asset.height,
            }
            pending_visuals.append((vkey, vtext, vmeta, asset, img_bytes))

        if pending_visuals:
            await self._notify_progress(
                on_progress,
                "embedding",
                f"Embedding {len(pending_visuals)} visual {'asset' if len(pending_visuals) == 1 else 'assets'}...",
                88,
            )

            async def _embed_visual(
                entry: tuple[str, str, dict[str, Any], PaperVisualAsset, bytes | None],
            ) -> tuple[str, str, dict[str, Any], list[float]]:
                nonlocal multimodal_unavailable
                vkey, vtext, vmeta, asset, img_bytes = entry
                if img_bytes and callable(multimodal_fn) and not multimodal_unavailable:
                    try:
                        vec = await multimodal_fn(
                            text=vtext,
                            image_bytes=img_bytes,
                            image_mime_type=asset.mime_type,
                            purpose="document",
                        )
                    except Exception:
                        multimodal_unavailable = True
                        logger.warning(
                            "Multimodal embedding failed for visual '%s'; falling back to caption text.",
                            asset.asset_id,
                            exc_info=True,
                        )
                        _record_multimodal_warning()
                        vec = await self.embedder.embed(vtext, purpose="document")
                else:
                    vec = await self.embedder.embed(vtext, purpose="document")
                return vkey, vtext, vmeta, vec

            # Probe first visual item before parallel fan-out so multimodal outages fail in 1 call.
            first_result = await _embed_visual(pending_visuals[0])
            rest_results = (
                await _gather_bounded(
                    (_embed_visual(item) for item in pending_visuals[1:]),
                    limit=VISUAL_EMBED_CONCURRENCY,
                )
                if len(pending_visuals) > 1
                else []
            )
            for vkey, vtext, vmeta, vec in (first_result, *rest_results):
                vectors_by_key[vkey] = vec
                visual_passages.append((vkey, vtext, vmeta))

        all_indexed = [*passages, *visual_passages]
        written_keys: list[str] = [key for key, _, _ in all_indexed]

        await self._notify_progress(
            on_progress,
            "indexing",
            f"Writing {len(all_indexed)} indexed {'entry' if len(all_indexed) == 1 else 'entries'} to vector & keyword search...",
            93,
        )

        if self.search_engine is not None:
            search_chunks = [
                SearchChunk(
                    key=key,
                    paper_id=meta.paper_id,
                    content=text,
                    vector=vectors_by_key[key],
                    metadata=entry_meta,
                )
                for key, text, entry_meta in all_indexed
            ]
            await self.search_engine.upsert_chunks(search_chunks)
        else:
            await _gather_bounded(
                (
                    self.memory_storage.write(
                        key,
                        text.encode("utf-8"),
                        vector=vectors_by_key[key],
                        metadata=entry_meta,
                    )
                    for key, text, entry_meta in all_indexed
                ),
                limit=DDB_FANOUT_CONCURRENCY,
            )
            await self.catalog_storage.write(
                self._memkeys_key(meta.paper_id),
                json.dumps(written_keys).encode("utf-8"),
            )
            await self._write_lexical_documents(
                meta.paper_id,
                [
                    LexicalDocument(key=key, content=text, metadata=entry_meta)
                    for key, text, entry_meta in all_indexed
                ],
            )
        return written_keys

    async def afind_by_content_hash(self, content_sha256: str) -> PaperMetadata | None:
        """Check whether identical raw content has already been ingested (deduplication)."""
        cleaned = (content_sha256 or "").strip().lower()
        if not cleaned:
            return None
        raw_pid = await self.catalog_storage.read(self._hash_key(cleaned))
        if not raw_pid:
            return None
        pid = raw_pid.decode("utf-8", errors="ignore").strip()
        if not pid:
            return None
        return await self.aget_meta(pid)

    async def afind_by_doi(self, doi: str) -> PaperMetadata | None:
        """O(1) lookup of an already-ingested paper by normalized DOI."""
        norm = normalize_doi(doi)
        if not norm:
            return None
        raw_pid = await self.catalog_storage.read(self._doi_key(norm))
        if not raw_pid:
            return None
        pid = raw_pid.decode("utf-8", errors="ignore").strip()
        return await self.aget_meta(pid) if pid else None

    async def afind_by_arxiv_id(self, arxiv_ref: str) -> PaperMetadata | None:
        """O(1) lookup of an already-ingested paper by versionless arXiv ID."""
        norm = normalize_arxiv_id(arxiv_ref)
        if not norm:
            return None
        raw_pid = await self.catalog_storage.read(self._arxiv_key(norm))
        if not raw_pid:
            return None
        pid = raw_pid.decode("utf-8", errors="ignore").strip()
        return await self.aget_meta(pid) if pid else None

    async def afind_existing_paper(
        self,
        *,
        doi: str = "",
        url: str = "",
        title: str = "",
        content_sha256: str = "",
    ) -> PaperMetadata | None:
        """Check whether a paper already exists by SHA-256, DOI, arXiv ID, URL, or exact title."""
        if content_sha256:
            hit = await self.afind_by_content_hash(content_sha256)
            if hit is not None:
                return hit

        norm_doi = normalize_doi(doi) or normalize_doi(url)
        if norm_doi:
            hit = await self.afind_by_doi(norm_doi)
            if hit is not None:
                return hit

        norm_arxiv = normalize_arxiv_id(doi) or normalize_arxiv_id(url)
        if norm_arxiv:
            hit = await self.afind_by_arxiv_id(norm_arxiv)
            if hit is not None:
                return hit

        # Fallback scan of lightweight catalog metadata (catches papers ingested before DOI/arXiv indexes).
        norm_url = (url or "").strip().rstrip("/").lower()
        norm_title = normalize_title(title)
        if not (norm_doi or norm_arxiv or norm_url or len(norm_title) >= 12):
            return None

        existing_list = await self.alist_papers()
        for meta in existing_list:
            if norm_doi:
                meta_doi = normalize_doi(meta.doi) or normalize_doi(meta.source_ref)
                if meta_doi and meta_doi == norm_doi:
                    return meta
            if norm_arxiv:
                meta_arxiv = (
                    normalize_arxiv_id(meta.arxiv_id)
                    or normalize_arxiv_id(meta.doi)
                    or normalize_arxiv_id(meta.source_ref)
                )
                if meta_arxiv and meta_arxiv == norm_arxiv:
                    return meta
            if norm_url and (meta.source_ref or "").strip().rstrip("/").lower() == norm_url:
                return meta
            if len(norm_title) >= 12 and normalize_title(meta.title) == norm_title:
                return meta
        return None

    async def aadd_owner_if_missing(
        self,
        paper_id: str,
        user_id: str | None,
    ) -> PaperMetadata | None:
        """Record an additional uploader on an existing paper without re-uploading or re-embedding."""
        meta = await self.aget_meta(paper_id)
        if meta is None:
            return None
        uid = (user_id or "").strip()
        if uid and uid not in meta.added_by_user_ids:
            updated_owners = [*meta.added_by_user_ids, uid]
            meta = meta.model_copy(update={"added_by_user_ids": updated_owners})
            await self.catalog_storage.write(
                self._meta_key(paper_id),
                meta.model_dump_json().encode("utf-8"),
            )
        return meta

    async def aget_meta(self, paper_id: str) -> PaperMetadata | None:
        """Read ONLY lightweight metadata JSON (avoids loading full pages/text)."""
        raw = await self.catalog_storage.read(self._meta_key(paper_id))
        if raw is None:
            return None
        return PaperMetadata.model_validate_json(raw.decode("utf-8"))

    async def asave(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
        on_progress: Callable[[str, str, int | None], Awaitable[None] | None] | None = None,
        warnings_out: list[str] | None = None,
    ) -> PaperDocument:
        meta = document.metadata
        meta.document_storage_key = f"{PAPERS_CATALOG_NAMESPACE}/{self._doc_key(meta.paper_id)}"
        already_existed = await self.catalog_storage.read(self._meta_key(meta.paper_id)) is not None

        await self._notify_progress(
            on_progress,
            "saving",
            f"Storing '{meta.title}' & extracting visual assets...",
            76,
        )

        if raw_bytes is not None:
            if not meta.content_sha256:
                meta.content_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            await self.catalog_storage.write(self._raw_key(meta.paper_id), raw_bytes)
            safe_suffix = Path(raw_filename).name if raw_filename else meta.paper_id
            if self._s3_bucket:
                # Also mirror clean raw file object in S3 so PaperViewer streams via presigned GET URL.
                s3_raw_key = f"raw_files/{meta.paper_id}/{safe_suffix}"
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        self._get_staging_s3().put_object,
                        Bucket=self._s3_bucket,
                        Key=s3_raw_key,
                        Body=raw_bytes,
                        ContentType=meta.content_type or "application/pdf",
                    )
                    meta.raw_storage_key = s3_raw_key
            if not meta.raw_storage_key:
                meta.raw_storage_key = f"{PAPERS_CATALOG_NAMESPACE}/{self._raw_key(meta.paper_id)}/{safe_suffix}"

        visual_bytes_by_id = await self._persist_visual_assets(document, raw_bytes=raw_bytes)

        try:
            await self._index_paper_vectors(
                document,
                raw_bytes=raw_bytes,
                visual_bytes_by_id=visual_bytes_by_id,
                on_progress=on_progress,
                warnings_out=warnings_out,
            )
        except Exception:
            # Avoid leaving orphaned raw/visual blobs when indexing fails for a brand-new paper.
            if not already_existed:
                with contextlib.suppress(Exception):
                    await self.catalog_storage.delete(self._raw_key(meta.paper_id))
                for asset_id in visual_bytes_by_id:
                    with contextlib.suppress(Exception):
                        await self.catalog_storage.delete(self._visual_key(meta.paper_id, asset_id))
            raise

        if not meta.doi:
            first_page_text = document.pages[0].text if document.pages else document.full_text
            meta.doi = normalize_doi(meta.source_ref) or extract_doi_from_text(first_page_text)
        else:
            meta.doi = normalize_doi(meta.doi) or meta.doi.strip().lower()
        if not meta.arxiv_id:
            meta.arxiv_id = normalize_arxiv_id(meta.doi) or normalize_arxiv_id(meta.source_ref)
        else:
            meta.arxiv_id = normalize_arxiv_id(meta.arxiv_id) or meta.arxiv_id.strip().lower()

        await self.catalog_storage.write(
            self._doc_key(meta.paper_id),
            document.model_dump_json().encode("utf-8"),
        )
        await self.catalog_storage.write(
            self._meta_key(meta.paper_id),
            meta.model_dump_json().encode("utf-8"),
        )
        if meta.content_sha256:
            await self.catalog_storage.write(
                self._hash_key(meta.content_sha256),
                meta.paper_id.encode("utf-8"),
            )
        if meta.doi:
            await self.catalog_storage.write(
                self._doi_key(meta.doi),
                meta.paper_id.encode("utf-8"),
            )
        if meta.arxiv_id:
            await self.catalog_storage.write(
                self._arxiv_key(meta.arxiv_id),
                meta.paper_id.encode("utf-8"),
            )
        await self._notify_progress(
            on_progress,
            "indexed",
            f"Saved & indexed '{meta.title}'",
            96,
        )
        return document

    async def aget(self, paper_id: str) -> PaperDocument | None:
        raw = await self.catalog_storage.read(self._doc_key(paper_id))
        if raw is None:
            return None
        return PaperDocument.model_validate_json(raw.decode("utf-8"))

    async def aget_raw_bytes(self, paper_id: str) -> bytes | None:
        return await self.catalog_storage.read(self._raw_key(paper_id))

    async def alist_papers_page_with_total(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        tenant_id: str | None = None,
        added_by_user_id: str | None = None,
    ) -> tuple[list[PaperMetadata], str | None, int]:
        """Paginated paper catalog listing returning (items, next_cursor, total_catalog_keys)."""
        page_size = max(1, min(int(limit), 200))
        keys = await self.catalog_storage.list("meta/")
        if not keys:
            return [], None, 0

        keys = sorted(keys)
        total_keys = len(keys)
        start_idx = 0
        if cursor:
            with contextlib.suppress(ValueError):
                start_idx = max(0, int(cursor))

        items: list[PaperMetadata] = []
        idx = start_idx
        batch_size = min(page_size * 2, 100)
        while idx < total_keys and len(items) < page_size:
            batch_keys = keys[idx : idx + batch_size]
            payloads = await _gather_bounded(
                (self.catalog_storage.read(k) for k in batch_keys),
                limit=DDB_FANOUT_CONCURRENCY,
            )
            for raw in payloads:
                idx += 1
                if raw is None:
                    continue
                meta = PaperMetadata.model_validate_json(raw.decode("utf-8"))
                if tenant_id and meta.tenant_id and meta.tenant_id != tenant_id:
                    continue
                if added_by_user_id and added_by_user_id not in meta.added_by_user_ids:
                    continue
                items.append(meta)
                if len(items) >= page_size:
                    break

        items.sort(key=lambda m: m.created_at_ms, reverse=True)
        next_cursor = str(idx) if idx < total_keys else None
        return items, next_cursor, total_keys

    async def alist_papers_page(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        tenant_id: str | None = None,
        added_by_user_id: str | None = None,
    ) -> tuple[list[PaperMetadata], str | None]:
        """Paginated paper catalog listing (avoids unbounded reads at 100k+ scale)."""
        items, next_cursor, _ = await self.alist_papers_page_with_total(
            limit=limit,
            cursor=cursor,
            tenant_id=tenant_id,
            added_by_user_id=added_by_user_id,
        )
        return items, next_cursor

    async def alist_paper_ids(self) -> list[str]:
        """Return all stored paper IDs from catalog keys in a single listing call (no N+1 reads)."""
        keys = await self.catalog_storage.list("meta/")
        if not keys:
            return []
        ids: list[str] = []
        for key in keys:
            name = key[5:] if key.startswith("meta/") else key
            if name.endswith(".json"):
                name = name[:-5]
            if name:
                ids.append(name)
        return ids

    async def alist_papers(
        self,
        *,
        limit: int | None = None,
        tenant_id: str | None = None,
    ) -> list[PaperMetadata]:
        if limit is not None:
            items, _ = await self.alist_papers_page(limit=limit, tenant_id=tenant_id)
            return items
        keys = await self.catalog_storage.list("meta/")
        if not keys:
            return []
        payloads = await _gather_bounded(
            (self.catalog_storage.read(key) for key in keys),
            limit=DDB_FANOUT_CONCURRENCY,
        )
        items: list[PaperMetadata] = []
        for raw in payloads:
            if raw is not None:
                meta = PaperMetadata.model_validate_json(raw.decode("utf-8"))
                if tenant_id and meta.tenant_id and meta.tenant_id != tenant_id:
                    continue
                items.append(meta)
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
        existing_meta: PaperMetadata | None = None
        with contextlib.suppress(Exception):
            existing_meta = PaperMetadata.model_validate_json(existing.decode("utf-8"))

        await self._delete_paper_memories(paper_id)
        with contextlib.suppress(Exception):
            visual_keys = await self.catalog_storage.list(f"visual/{paper_id}/")
            for vkey in visual_keys:
                with contextlib.suppress(Exception):
                    await self.catalog_storage.delete(vkey)
        await self.catalog_storage.delete(self._meta_key(paper_id))
        await self.catalog_storage.delete(self._doc_key(paper_id))
        with contextlib.suppress(Exception):
            await self.catalog_storage.delete(self._raw_key(paper_id))
        if existing_meta is not None:
            if existing_meta.content_sha256:
                with contextlib.suppress(Exception):
                    await self.catalog_storage.delete(self._hash_key(existing_meta.content_sha256))
            if existing_meta.doi:
                with contextlib.suppress(Exception):
                    await self.catalog_storage.delete(self._doi_key(normalize_doi(existing_meta.doi) or existing_meta.doi))
            if existing_meta.arxiv_id:
                with contextlib.suppress(Exception):
                    await self.catalog_storage.delete(
                        self._arxiv_key(normalize_arxiv_id(existing_meta.arxiv_id) or existing_meta.arxiv_id)
                    )
            if (
                self._s3_bucket
                and existing_meta.raw_storage_key
                and existing_meta.raw_storage_key.startswith("raw_files/")
            ):
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        self._get_staging_s3().delete_object,
                        Bucket=self._s3_bucket,
                        Key=existing_meta.raw_storage_key,
                    )
        return True

    async def asearch_memory(
        self,
        query: str,
        *,
        max_search_results: int | None = None,
        allowed_paper_ids: list[str] | None = None,
        mode: str | None = None,
        excluded_paper_ids: list[str] | None = None,
        tenant_id: str | None = None,
        telemetry_sink: Callable[[RetrievalTelemetry], None] | None = None,
        trace_source: str = "direct",
        session_id: str = "",
        trace_id: str = "",
        record_trace: bool = True,
    ) -> list[MemoryEntry]:
        """Hybrid/semantic/keyword search with optional scoping, exclusion, reranking, and telemetry."""
        entries, _ = await self.asearch_memory_with_trace(
            query,
            max_search_results=max_search_results,
            allowed_paper_ids=allowed_paper_ids,
            mode=mode,
            excluded_paper_ids=excluded_paper_ids,
            tenant_id=tenant_id,
            telemetry_sink=telemetry_sink,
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
        tenant_id: str | None = None,
        telemetry_sink: Callable[[RetrievalTelemetry], None] | None = None,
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
            tenant_id=tenant_id,
            telemetry_sink=telemetry_sink,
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
        if self.search_engine is not None:
            analyze_fn = getattr(self.search_engine, "analyze_query", None)
            if callable(analyze_fn):
                return await analyze_fn(text)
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
        include_chunks: bool = True,
        chunk_limit: int | None = None,
        include_vectors: bool = False,
        compact_searches: bool = False,
    ) -> dict[str, Any]:
        """Return full live RAG evaluation snapshot (DB structure, docs, chunks, BM25, latencies, searches)."""
        return await build_rag_evals_overview(
            self,
            paper_id=paper_id,
            search_limit=search_limit,
            include_chunks=include_chunks,
            chunk_limit=chunk_limit,
            include_vectors=include_vectors,
            compact_searches=compact_searches,
        )

    async def asearch_papers(
        self,
        query: str,
        *,
        max_results: int = 10,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search papers for UI/BFF hydrating ONLY matched paper_ids (zero N+1 full catalog scan)."""
        cleaned = query.strip()
        if not cleaned:
            papers, _ = await self.alist_papers_page(limit=max_results, tenant_id=tenant_id)
            return [{"paper": p.model_dump(), "match_field": "", "snippet": ""} for p in papers]

        entries = await self.asearch_memory(
            cleaned,
            max_search_results=max_results,
            tenant_id=tenant_id,
            trace_source="ui_search",
            record_trace=False,
        )
        ordered_ids: list[str] = []
        seen_ids: set[str] = set()
        for entry in entries:
            pid = str((entry.metadata or {}).get("paper_id") or "")
            if pid and pid not in seen_ids:
                seen_ids.add(pid)
                ordered_ids.append(pid)

        if not ordered_ids:
            return []

        metas = await _gather_bounded(
            (self.aget_meta(pid) for pid in ordered_ids),
            limit=DDB_FANOUT_CONCURRENCY,
        )
        by_id = {m.paper_id: m for m in metas if m is not None}

        results: list[dict[str, Any]] = []
        emitted: set[str] = set()
        for entry in entries:
            meta_map = entry.metadata or {}
            pid = str(meta_map.get("paper_id") or "")
            paper = by_id.get(pid)
            if paper is None or pid in emitted:
                continue
            emitted.add(pid)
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
        include_chunks: bool = True,
        chunk_limit: int | None = None,
        include_vectors: bool = False,
        compact_searches: bool = False,
    ) -> dict[str, Any]:
        return _run_sync(
            self.abuild_rag_evals_overview(
                paper_id=paper_id,
                search_limit=search_limit,
                include_chunks=include_chunks,
                chunk_limit=chunk_limit,
                include_vectors=include_vectors,
                compact_searches=compact_searches,
            )
        )

    # --- Presigned S3 staging & direct download URL helpers ---

    @property
    def supports_staged_s3_upload(self) -> bool:
        return bool(self._s3_bucket)

    @property
    def supports_presigned_download(self) -> bool:
        return bool(self._s3_bucket)

    def _get_staging_s3(self) -> Any:
        if not self._s3_bucket:
            raise ValueError("PAPERS_S3_BUCKET is required for S3 presigned operations.")
        if self._staging_s3 is None:
            self._staging_s3 = boto3.client(
                "s3",
                region_name=self._region_name,
                endpoint_url=f"https://s3.{self._region_name}.amazonaws.com",
                config=BotoConfig(
                    signature_version="s3v4",
                    s3={"addressing_style": "virtual"},
                    max_pool_connections=DDB_MAX_POOL_CONNECTIONS,
                ),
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

    def create_presigned_download_url(
        self,
        *,
        s3_key: str,
        content_type: str = "application/pdf",
        filename: str = "paper.pdf",
        expires_in: int = 900,
    ) -> str:
        """Generate a short-lived S3 presigned GET URL for direct browser viewing."""
        if not s3_key.startswith("raw_files/"):
            raise ValueError("Only S3 raw_files/ objects support presigned download URLs.")
        safe_name = filename.replace('"', "").replace("\r", "").replace("\n", "")
        return str(
            self._get_staging_s3().generate_presigned_url(
                ClientMethod="get_object",
                Params={
                    "Bucket": self._s3_bucket,
                    "Key": s3_key,
                    "ResponseContentType": content_type,
                    "ResponseContentDisposition": f'inline; filename="{safe_name}"',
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
    rerank_budget_ms: float = 0.0,
    rerank_skip_margin: float = 0.0,
    retrieval_mode: str = "hybrid",
    bm25_candidates: int = 20,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    max_chunks_per_paper: int = DEFAULT_MAX_CHUNKS_PER_PAPER,
    skip_reference_embeddings: bool | None = None,
    search_engine: HybridSearchEngine | None = None,
    index_name: str = "vector_index",
    s3_prefix: str = "agent-storage/",
    default_search_results: int = 5,
    dynamodb_client: Any | None = None,
    s3_client: Any | None = None,
) -> DynamoDBPaperStore:
    """Create a production AWS ``DynamoDBPaperStore`` backed by DynamoDB + S3 + optional Qdrant/OpenSearch."""
    resolved_ddb_client = dynamodb_client or boto3.client(
        "dynamodb",
        region_name=region_name,
        config=BotoConfig(max_pool_connections=DDB_MAX_POOL_CONNECTIONS),
    )
    resolved_s3_client = s3_client
    if s3_bucket and resolved_s3_client is None:
        resolved_s3_client = boto3.client(
            "s3",
            region_name=region_name,
            endpoint_url=f"https://s3.{region_name}.amazonaws.com",
            config=BotoConfig(
                signature_version="s3v4",
                s3={"addressing_style": "virtual"},
                max_pool_connections=DDB_MAX_POOL_CONNECTIONS,
            ),
        )

    kwargs: dict[str, Any] = {
        "index_name": index_name,
        "compression": "gzip",
        "client": resolved_ddb_client,
    }
    if s3_bucket:
        kwargs["s3_bucket"] = s3_bucket
        kwargs["s3_prefix"] = s3_prefix
    if resolved_s3_client is not None:
        kwargs["s3_client"] = resolved_s3_client

    storage = DynamoDBStorage(table_name, **kwargs)
    return DynamoDBPaperStore(
        storage=storage,
        embedder=embedder,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
        rerank_budget_ms=rerank_budget_ms,
        rerank_skip_margin=rerank_skip_margin,
        retrieval_mode=retrieval_mode,
        bm25_candidates=bm25_candidates,
        chunk_chars=chunk_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        max_chunks_per_paper=max_chunks_per_paper,
        skip_reference_embeddings=skip_reference_embeddings,
        search_engine=search_engine,
        s3_bucket=s3_bucket,
        region_name=region_name,
        staging_s3_client=resolved_s3_client,
        default_search_results=default_search_results,
    )


def create_local_dynamodb_paper_store(
    data_dir: str | Path | None = None,
    *,
    table_name: str = "paper-qa-local-agent-storage",
    embedder: Embedder | Any | None = None,
    reranker: Any | None = None,
    rerank_candidates: int = 20,
    rerank_budget_ms: float = 0.0,
    rerank_skip_margin: float = 0.0,
    retrieval_mode: str = "hybrid",
    bm25_candidates: int = 20,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    chunk_overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    max_chunks_per_paper: int = DEFAULT_MAX_CHUNKS_PER_PAPER,
    skip_reference_embeddings: bool | None = None,
    search_engine: HybridSearchEngine | None = None,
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
        rerank_budget_ms=rerank_budget_ms,
        rerank_skip_margin=rerank_skip_margin,
        retrieval_mode=retrieval_mode,
        bm25_candidates=bm25_candidates,
        chunk_chars=chunk_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        max_chunks_per_paper=max_chunks_per_paper,
        skip_reference_embeddings=skip_reference_embeddings,
        search_engine=search_engine,
        s3_bucket="",
        default_search_results=default_search_results,
    )


__all__ = [
    "LEXICAL_PREFIX",
    "LEXICAL_VERSION_KEY",
    "MAX_TEXT_CHUNKS_PER_PAPER",
    "PAPERS_CATALOG_NAMESPACE",
    "PAPERS_MEMORY_NAMESPACE",
    "PAPERS_MEMORY_STORE_NAME",
    "RETRIEVAL_MODES",
    "SEARCH_MODES",
    "TEXT_CHUNK_CHARS",
    "TEXT_CHUNK_OVERLAP_CHARS",
    "DynamoDBPaperStore",
    "LocalDynamoDBClient",
    "LocalS3Client",
    "ScopedDynamoDBMemoryStore",
    "create_aws_dynamodb_paper_store",
    "create_local_dynamodb_paper_store",
    "make_local_vector_search_adapter",
]

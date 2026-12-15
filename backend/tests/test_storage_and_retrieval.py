"""Tests for DynamoDBPaperStore, OpenRouter embeddings, hybrid BM25+vector retrieval, reranking, and PDF visuals."""

from __future__ import annotations

import asyncio
import json
import math
import random
from pathlib import Path
from typing import Any

import httpx
import pymupdf
import pytest
from app.config import Settings
from app.main import create_app
from conftest import TINY_PNG_BYTES, build_minimal_pdf
from fastapi.testclient import TestClient
from paper_core.bm25 import BM25Index, LexicalDocument, reciprocal_rank_fusion, tokenize
from paper_core.dynamodb_store import LEXICAL_VERSION_KEY, create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder, NemotronEmbedder
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.reranker import OpenRouterReranker
from strands.types.exceptions import StorageError

DIMS = 2048
FAST_DIMS = 64


class _DistractorBiasedEmbedder:
    """Embedder that always prefers 'distractor' passages so BM25/reranker recovery is tested."""

    async def embed(self, text: str, purpose: str = "document") -> list[float]:
        vec = [0.0] * FAST_DIMS
        if purpose == "query" or "distractor" in text.lower():
            vec[0] = 1.0
        else:
            vec[1] = 1.0
        return vec


class _SpyMultimodalEmbedder(LocalHashEmbedder):
    def __init__(self, dimensions: int = 128) -> None:
        super().__init__(dimensions=dimensions)
        self.multimodal_calls: list[dict[str, Any]] = []

    async def embed_multimodal(
        self,
        *,
        text: str = "",
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: str = "document",
    ) -> list[float]:
        self.multimodal_calls.append(
            {"text": text, "image_len": len(image_bytes) if image_bytes else 0, "purpose": purpose}
        )
        return await self.embed(text or f"visual-{len(image_bytes or b'')}", purpose=purpose)


class _SafetyOutageMultimodalEmbedder:
    """Simulates provider outage: multimodal image embedding returns 503, text succeeds."""

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions
        self.model_id = "google/gemini-embedding-2"
        self.last_cache_hit = False
        self._hash = LocalHashEmbedder(dimensions=dimensions)
        self.multimodal_attempts = 0
        self.text_attempts = 0

    async def embed(self, text: str, purpose: str = "document") -> list[float]:
        self.text_attempts += 1
        return await self._hash.embed(text, purpose=purpose)  # type: ignore[arg-type]

    async def embed_batch(self, texts: list[str], *, purpose: str = "document") -> list[list[float]]:
        return [await self.embed(t, purpose=purpose) for t in texts]

    async def embed_multimodal(
        self,
        *,
        text: str | None = None,
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: str = "document",
    ) -> list[float]:
        if image_bytes is not None:
            self.multimodal_attempts += 1
            raise StorageError(
                'HTTP 503: {"error":{"message":"content safety screening is temporarily unavailable"}}'
            )
        assert text is not None
        return await self.embed(text, purpose=purpose)


class _AlwaysFailingEmbedder:
    dimensions = 128
    model_id = "broken"
    last_cache_hit = False

    async def embed(self, text: str, purpose: str = "document") -> list[float]:  # noqa: ARG002
        raise StorageError("Embedding service completely down (HTTP 503)")

    async def embed_batch(self, texts: list[str], *, purpose: str = "document") -> list[list[float]]:  # noqa: ARG002
        raise StorageError("Embedding service completely down (HTTP 503)")


def _make_png_bytes(width: int = 240, height: int = 160, shade: int = 220) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.clear_with(shade)
    return pix.tobytes("png")


def _build_pdf_with_figure_and_graph() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 60), "Neural Scaling Benchmarks\n\nAbstract: Sub-100ms retrieval.", fontsize=11)
    shape = p1.new_shape()
    shape.draw_line((80, 320), (460, 320))
    shape.draw_line((80, 140), (80, 320))
    for i in range(18):
        x0 = 90 + i * 20
        shape.draw_rect(pymupdf.Rect(x0, 300 - i * 8, x0 + 12, 320))
    shape.finish(color=(0.1, 0.3, 0.7), fill=(0.7, 0.85, 0.95), width=1.0)
    shape.commit()
    p1.insert_text((80, 345), "Figure 1: Latency scaling graph comparing HNSW INT8 vs flat scan.", fontsize=10)

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 60), "2. Architecture Overview", fontsize=12)
    p2.insert_image(pymupdf.Rect(80, 100, 420, 300), stream=_make_png_bytes(280, 180))
    p2.insert_text((80, 325), "Figure 2: Embedded raster system diagram of multimodal indexing.", fontsize=10)

    raw = doc.tobytes()
    doc.close()
    return raw


async def _save_text(store: Any, text: str, title: str) -> str:
    doc = parse_paper_bytes(text.encode("utf-8"), filename=f"{title}.txt")
    doc.metadata.title = title
    await store.asave(doc)
    return doc.metadata.paper_id


@pytest.mark.asyncio
async def test_openrouter_embedder_contract_retries_cache_batch_and_safety_fast_fail() -> None:
    captured: list[dict[str, Any]] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if attempts == 1:
            return httpx.Response(529, text='{"error":{"message":"provider overloaded"}}')
        inp = body["input"]
        count = len(inp) if isinstance(inp, list) else 1
        raw_dim = 3072 if count > 1 else 2048
        raw_vec = [2.0 if i % 2 == 0 else -1.0 for i in range(raw_dim)]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": raw_vec} for i in range(count)]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = NemotronEmbedder(
            api_key="sk-or-v1-test",
            retry_backoff_seconds=0.0,
            http_client=client,
        )
        assert embedder.model_id == "nvidia/nemotron-3.5-embed-1b"
        assert embedder.dimensions == 2048
        assert embedder.resolved_format == "openrouter"

        # Query embed retries transient 529, normalizes to unit L2, and hits LRU cache on repeat
        q1 = await embedder.embed("How does DIAMOND train a diffusion world model?", purpose="query")
        assert len(q1) == 2048
        assert abs(math.sqrt(sum(v * v for v in q1)) - 1.0) < 1e-5
        assert embedder.last_cache_hit is False

        calls_before_cache = attempts
        q2 = await embedder.embed("How does DIAMOND train a diffusion world model?", purpose="query")
        assert embedder.last_cache_hit is True
        assert q2 == q1
        assert attempts == calls_before_cache

        # Multimodal document embed
        mm = await embedder.embed_multimodal(
            text="Poster figure showing Atari rollout frames",
            image_bytes=TINY_PNG_BYTES,
            image_mime_type="image/webp",
            purpose="document",
        )
        assert len(mm) == 2048
        assert abs(math.sqrt(sum(v * v for v in mm)) - 1.0) < 1e-5

        # Batched document embed (single HTTP call + Matryoshka 3072 -> 2048 truncation)
        batch = await embedder.embed_batch(["chunk one", "chunk two"], purpose="document", batch_size=4)
        assert len(batch) == 2
        assert all(len(v) == 2048 for v in batch)

        assert captured[1]["body"]["model"] == "nvidia/nemotron-3.5-embed-1b"
        assert captured[1]["body"]["input_type"] == "query"
        assert captured[1]["body"]["provider"] == {"allow_fallbacks": True}
        mm_blocks = captured[2]["body"]["input"][0]["content"]
        assert mm_blocks[1]["image_url"]["url"].startswith("data:image/webp;base64,")
        assert captured[3]["body"]["input"] == ["chunk one", "chunk two"]

    # Image safety-screening 503 fails fast (at most 2 attempts even when max_retries=3)
    safety_calls = 0

    def safety_503(_request: httpx.Request) -> httpx.Response:
        nonlocal safety_calls
        safety_calls += 1
        return httpx.Response(503, text='{"error":{"message":"content safety screening is temporarily unavailable"}}')

    async with httpx.AsyncClient(transport=httpx.MockTransport(safety_503)) as client:
        emb = NemotronEmbedder(
            dimensions=128, api_key="sk-or-v1-test", max_retries=3, retry_backoff_seconds=0.0, http_client=client
        )
        with pytest.raises(StorageError, match="content safety screening is temporarily unavailable"):
            await emb.embed_multimodal(text="poster", image_bytes=TINY_PNG_BYTES, purpose="document")
        assert safety_calls == 2

    # OpenRouter batch 429 spending-cap fails fast (no redundant batch retries) and falls back
    # to single-item requests for both the failed batch and subsequent batches.
    batch_attempts = 0
    single_attempts = 0

    def batch_429_single_ok(request: httpx.Request) -> httpx.Response:
        nonlocal batch_attempts, single_attempts
        body = json.loads(request.content.decode("utf-8"))
        inp = body["input"]
        if isinstance(inp, list) and len(inp) > 1:
            batch_attempts += 1
            return httpx.Response(
                429,
                text='{"error":{"message":"HTTP 429: Your billing account has exceeded its monthly spending cap.","code":429}}',
            )
        single_attempts += 1
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] + [0.0] * 127}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(batch_429_single_ok)) as client:
        emb = NemotronEmbedder(
            model_id="google/gemini-embedding-2",
            dimensions=128,
            api_key="sk-or-v1-test",
            max_retries=2,
            retry_backoff_seconds=0.0,
            http_client=client,
        )
        vecs = await emb.embed_batch(["p1", "p2", "p3", "p4"], purpose="document", batch_size=2)
        assert len(vecs) == 4
        assert batch_attempts == 1  # failed fast on billing-cap 429, never re-attempted batch 2
        assert single_attempts == 4

    # Auth / credit errors (401/402) must NOT fan out into per-item fallback calls,
    # and error message must report the configured model_id.
    auth_calls = 0

    def auth_402(_request: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(402, text='{"error":{"message":"Insufficient credits","code":402}}')

    async with httpx.AsyncClient(transport=httpx.MockTransport(auth_402)) as client:
        emb = NemotronEmbedder(
            model_id="google/gemini-embedding-2",
            dimensions=128,
            api_key="sk-or-v1-test",
            max_retries=2,
            retry_backoff_seconds=0.0,
            http_client=client,
        )
        with pytest.raises(StorageError, match="google/gemini-embedding-2"):
            await emb.embed_batch(["p1", "p2"], purpose="document", batch_size=2)
        assert auth_calls == 1


@pytest.mark.asyncio
async def test_dynamodb_store_s3_offload_vector_scoping_and_delete(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=DIMS)

    # Incompressible >400 KB PDF triggers DynamoDBStorage S3 offload
    base_pdf = build_minimal_pdf("FlashAttention uses GPU SRAM tiling to reduce HBM traffic.")
    large_pdf = base_pdf + b"\n%" + random.Random(42).randbytes(410_000)
    doc_flash = parse_paper_bytes(large_pdf, filename="flash.pdf")
    doc_flash.metadata.title = "FlashAttention: IO-Aware Exact Attention"
    doc_flash.metadata.analysis = PaperAnalysis(
        title=doc_flash.metadata.title,
        authors=["Tri Dao"],
        summary="Uses GPU SRAM tiling to reduce HBM memory accesses.",
        key_findings=["3x faster than standard attention."],
        topics=["attention", "GPU", "SRAM"],
    )
    await store.asave(doc_flash, raw_bytes=large_pdf, raw_filename="flash.pdf")

    doc_sleep = parse_paper_bytes(
        b"Sleep consolidation improves declarative word memory in randomized controlled trials.",
        filename="sleep.txt",
    )
    doc_sleep.metadata.title = "Sleep and Memory Consolidation"
    await store.asave(doc_sleep)

    # Oversized PDF round-trips via S3 offload pointer (s3=True)
    assert await store.aget_raw_bytes(doc_flash.metadata.paper_id) == large_pdf
    raw_ddb_item = store.base_storage._client.get_item(  # type: ignore[attr-defined]
        TableName="paper-qa-local-agent-storage",
        Key={"pk": {"S": "papers/catalog"}, "sk": {"S": f"raw/{doc_flash.metadata.paper_id}"}},
    )["Item"]
    assert raw_ddb_item.get("s3", {}).get("BOOL") is True

    # Semantic search & allowed_paper_ids scoping
    hits = await store.asearch_memory("GPU SRAM tiling for HBM attention", max_search_results=2)
    assert hits and (hits[0].metadata or {})["paper_id"] == doc_flash.metadata.paper_id

    scoped = await store.asearch_memory(
        "GPU SRAM tiling", allowed_paper_ids=[doc_sleep.metadata.paper_id], max_search_results=5
    )
    assert all((h.metadata or {}).get("paper_id") == doc_sleep.metadata.paper_id for h in scoped)

    # Delete removes metadata, raw PDF, and vectors
    assert await store.adelete(doc_flash.metadata.paper_id) is True
    assert await store.aget(doc_flash.metadata.paper_id) is None
    assert await store.aget_raw_bytes(doc_flash.metadata.paper_id) is None
    remaining = await store.asearch_memory("GPU SRAM tiling", max_search_results=5)
    assert all((h.metadata or {}).get("paper_id") != doc_flash.metadata.paper_id for h in remaining)


@pytest.mark.asyncio
async def test_hybrid_bm25_vector_rrf_recovery_cache_invalidation_and_fail_open(tmp_path: Path) -> None:
    # 1. BM25 tokenizer + ranking + scoping + RRF fusion
    assert "covid-19" in tokenize("COVID-19 outcomes")
    assert "the" not in tokenize("the BRCA1 gene")
    bm25 = BM25Index(
        [
            LexicalDocument("k1", "BRCA1 mutations raise breast cancer risk", {"paper_id": "p1"}),
            LexicalDocument("k2", "Sleep improves memory consolidation", {"paper_id": "p2"}),
            LexicalDocument("k3", "BRCA1 BRCA1 repair pathways in ovarian tissue", {"paper_id": "p3"}),
        ]
    )
    assert [d.key for d, _ in bm25.search("BRCA1 cancer", top_k=5)][:1] == ["k1"]
    assert [d.key for d, _ in bm25.search("BRCA1", allowed_paper_ids={"p3"})] == ["k3"]
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert max(fused, key=fused.__getitem__) == "b"

    # 2. Hybrid recovers exact-term hit missed by vector-only search
    embedder = _DistractorBiasedEmbedder()
    hybrid = create_local_dynamodb_paper_store(
        tmp_path / "hybrid", embedder=embedder, dimensions=FAST_DIMS, rerank_candidates=2, bm25_candidates=2
    )
    vector_only = create_local_dynamodb_paper_store(
        tmp_path / "vector",
        embedder=embedder,
        dimensions=FAST_DIMS,
        rerank_candidates=2,
        bm25_candidates=2,
        retrieval_mode="vector",
    )
    for st in (hybrid, vector_only):
        await _save_text(st, "BRCA1 germline variants and PARP inhibitor response.", "BRCA1 Study")
        for i in range(4):
            await _save_text(st, f"Distractor passage {i} about general oncology.", f"Distractor {i}")

    assert all("BRCA1" not in h.content for h in await vector_only.asearch_memory("BRCA1 PARP", max_search_results=3))
    hybrid_hits = await hybrid.asearch_memory("BRCA1 PARP", max_search_results=3)
    brca_hits = [h for h in hybrid_hits if "BRCA1" in h.content]
    assert brca_hits and "bm25" in (brca_hits[0].metadata or {})["_retrieval_sources"]
    keys = [(h.metadata or {})["_key"] for h in hybrid_hits]
    assert len(keys) == len(set(keys))
    assert any("bm25" in r["retrieval_sources"] for r in await hybrid.asearch_papers("BRCA1 PARP", max_results=3))

    # 3. Cache invalidation, legacy lexical backfill, delete cleanup, and BM25 fail-open
    store = create_local_dynamodb_paper_store(tmp_path / "cache", dimensions=FAST_DIMS)
    first = await _save_text(store, "Transformers use multi-head self-attention.", "Attention")
    assert await store.asearch_memory("self-attention", max_search_results=3)
    second = await _save_text(store, "Zebrafish fin regeneration depends on Wnt signaling.", "Zebrafish")
    hits2 = await store.asearch_memory("zebrafish Wnt", max_search_results=3)
    assert (hits2[0].metadata or {})["paper_id"] == second

    await store.catalog_storage.delete(store._lexical_key(first))
    await store.catalog_storage.write(LEXICAL_VERSION_KEY, b"legacy")
    backfilled = await store.asearch_memory("multi-head self-attention", max_search_results=3)
    assert any("bm25" in (h.metadata or {})["_retrieval_sources"] for h in backfilled)
    assert await store.catalog_storage.read(store._lexical_key(first)) is not None

    assert await store.adelete(second) is True
    assert await store.catalog_storage.read(store._lexical_key(second)) is None

    async def broken_lexical(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise RuntimeError("boom")

    store._lexical_search = broken_lexical  # type: ignore[method-assign]
    fallback_hits = await store.asearch_memory("self-attention", max_search_results=3)
    assert fallback_hits and all((h.metadata or {})["_retrieval_sources"] == ["vector"] for h in fallback_hits)


@pytest.mark.asyncio
async def test_openrouter_reranker_reorders_union_and_fails_open_on_429_or_budget_timeout(
    tmp_path: Path,
) -> None:
    rerank_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rerank_requests.append(body)
        docs: list[str] = body["documents"]
        target_idx = next((i for i, d in enumerate(docs) if "BRCA1" in d), 0)
        other_idx = 0 if target_idx != 0 else min(1, len(docs) - 1)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "results": [
                    {"index": target_idx, "relevance_score": 0.97},
                    {"index": other_idx, "relevance_score": 0.12},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reranker = OpenRouterReranker(
            model_id="nvidia/nemotron-3.5-rerank-8b:free", api_key="sk-or-v1-test", http_client=client
        )
        store = create_local_dynamodb_paper_store(
            tmp_path / "rerank",
            embedder=_DistractorBiasedEmbedder(),
            dimensions=FAST_DIMS,
            reranker=reranker,
            rerank_candidates=2,
            bm25_candidates=2,
        )
        await _save_text(store, "BRCA1 germline variants and PARP inhibitor response.", "BRCA1 Study")
        for i in range(3):
            await _save_text(store, f"Distractor passage {i} about oncology.", f"Distractor {i}")

        hits = await store.asearch_memory("BRCA1 PARP", max_search_results=2)
        pool = rerank_requests[0]["documents"]
        assert any("BRCA1" in d for d in pool) and any("Distractor" in d for d in pool)
        assert "BRCA1" in hits[0].content
        assert (hits[0].metadata or {})["_rerank_score"] == pytest.approx(0.97)

    # 429 fail-open preserves original RRF order and surfaces skip telemetry
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(429, text="rate limited"))
    ) as err_client:
        failing = OpenRouterReranker(api_key="sk-or-v1-test", fail_open=True, http_client=err_client)
        assert [idx for idx, _ in await failing.rerank("q", ["d0", "d1", "d2"], top_n=2)] == [0, 1]
        assert failing.last_fallback_reason == "error"

        err_store = create_local_dynamodb_paper_store(
            tmp_path / "err_429",
            dimensions=FAST_DIMS,
            reranker=failing,
            retrieval_mode="hybrid",
        )
        await _save_text(err_store, "Magnesium L-threonate improves deep sleep duration.", "Magnesium")
        await _save_text(err_store, "Sleep hygiene and circadian rhythms.", "Hygiene")
        fb_entries = await err_store.asearch_memory("deep sleep magnesium", max_search_results=2)
        assert fb_entries and err_store.last_telemetry is not None
        assert err_store.last_telemetry.rerank_skipped is True
        assert err_store.last_telemetry.rerank_skip_reason == "error"
        assert "_rerank_score" not in (fb_entries[0].metadata or {})

    # Latency budget timeout fails open and records telemetry
    class SlowReranker:
        async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
            await asyncio.sleep(0.2)
            return [(0, 0.99)]

    slow_store = create_local_dynamodb_paper_store(
        tmp_path / "slow", dimensions=FAST_DIMS, reranker=SlowReranker(), rerank_budget_ms=15.0, retrieval_mode="hybrid"
    )
    await _save_text(slow_store, "Magnesium L-threonate improves deep sleep duration.", "Magnesium")
    await _save_text(slow_store, "Sleep hygiene and circadian rhythms.", "Hygiene")
    entries = await slow_store.asearch_memory("deep sleep magnesium", max_search_results=2)
    assert entries and slow_store.last_telemetry is not None
    assert slow_store.last_telemetry.rerank_skipped is True
    assert slow_store.last_telemetry.rerank_skip_reason == "budget_timeout"


@pytest.mark.asyncio
async def test_multimodal_503_falls_back_to_text_and_total_embed_failure_cleans_up(tmp_path: Path) -> None:
    embedder = _SafetyOutageMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path / "fallback", dimensions=128, embedder=embedder)

    doc = parse_paper_bytes(
        TINY_PNG_BYTES,
        filename="diamond_poster.png",
        source_type="upload",
        source_ref="diamond_poster.png",
        content_type="image/png",
    )
    doc.metadata.title = "DIAMOND: Diffusion for World Modeling"
    doc.metadata.analysis = PaperAnalysis(
        title=doc.metadata.title,
        authors=["Eloi Alonso"],
        summary="Diffusion world model for Atari 100k.",
        key_findings=["1.46 mean HNS on Atari 100k."],
        topics=["world models", "diffusion"],
    )
    doc.metadata.status = "processed"

    progress_events: list[tuple[str, str, int | None]] = []
    warnings: list[str] = []
    await store.asave(
        doc,
        raw_bytes=TINY_PNG_BYTES,
        raw_filename="diamond_poster.png",
        on_progress=lambda st, msg, pct: progress_events.append((st, msg, pct)),
        warnings_out=warnings,
    )
    assert embedder.multimodal_attempts == 1
    assert embedder.text_attempts >= 2
    assert any("temporarily unavailable" in w.lower() for w in warnings)
    assert any(st == "embedding_fallback" for st, _, _ in progress_events)
    assert await store.aget_raw_bytes(doc.metadata.paper_id) == TINY_PNG_BYTES
    hits = await store.asearch_memory("DIAMOND diffusion Atari", max_search_results=3)
    assert any((h.metadata or {}).get("paper_id") == doc.metadata.paper_id for h in hits)

    # When ALL embeddings fail, asave cleans up orphaned metadata and raw bytes
    broken_store = create_local_dynamodb_paper_store(
        tmp_path / "broken", dimensions=128, embedder=_AlwaysFailingEmbedder()
    )
    broken_doc = parse_paper_bytes(TINY_PNG_BYTES, filename="broken.png", content_type="image/png")
    with pytest.raises(StorageError, match="completely down"):
        await broken_store.asave(broken_doc, raw_bytes=TINY_PNG_BYTES, raw_filename="broken.png")
    assert await broken_store.alist_papers() == []
    assert await broken_store.aget_raw_bytes(broken_doc.metadata.paper_id) is None


@pytest.mark.asyncio
async def test_pdf_figures_and_graphs_embedded_retrieved_deduped_and_served(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf_with_figure_and_graph()
    embedder = _SpyMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, embedder=embedder, dimensions=128)

    doc = parse_paper_bytes(pdf_bytes, filename="scaling_benchmarks.pdf", content_type="application/pdf")
    saved = await store.asave(doc, raw_bytes=pdf_bytes, raw_filename="scaling_benchmarks.pdf")
    assert len(saved.visual_assets) >= 2
    assert {"figure_page", "embedded_image"} <= {a.kind for a in saved.visual_assets}
    assert len(embedder.multimodal_calls) == len(saved.visual_assets)
    assert all(c["image_len"] > 100 and c["purpose"] == "document" for c in embedder.multimodal_calls)

    hits = await store.asearch_memory("Figure 1 Latency scaling graph HNSW INT8", max_search_results=5, mode="hybrid")
    visual_hits = [h for h in hits if (h.metadata or {}).get("chunk_type") == "visual_figure"]
    assert visual_hits
    asset_id = str(visual_hits[0].metadata["asset_id"])

    resolved = await store.aget_visual_bytes(saved.metadata.paper_id, asset_id)
    assert resolved is not None
    visual_bytes, visual_mime = resolved
    assert visual_mime in {"image/png", "image/jpeg"}

    # Content-hash deduplication finds the already-saved paper
    dup = await store.afind_by_content_hash(saved.metadata.content_sha256)
    assert dup is not None and dup.paper_id == saved.metadata.paper_id

    # Agent endpoint serves the extracted visual asset
    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    client = TestClient(create_app(settings=cfg, paper_store=store))
    resp = client.get(f"/papers/{saved.metadata.paper_id}/visuals/{asset_id}")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/")
    assert len(resp.content) == len(visual_bytes)

"""Comprehensive tests for Amazon OpenSearch hybrid search, Bedrock->Embedding reranker chain,
slim BM25Index, DynamoDB retrieval P0/P1 fixes, rag_evals bounded overview, and backfill CLI.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from botocore.credentials import Credentials
from paper_core.bm25 import BM25Index, LexicalDocument
from paper_core.dynamodb_store import (
    LEXICAL_SNAPSHOT_KEY,
    create_local_dynamodb_paper_store,
)
from paper_core.embedder import LocalHashEmbedder, NemotronEmbedder
from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata, PaperPage
from paper_core.parser import parse_paper_bytes
from paper_core.reranker import (
    BedrockReranker,
    ChainedReranker,
    EmbeddingReranker,
    build_reranker,
    resolve_bedrock_rerank_region,
)
from paper_core.search_engine import (
    OpenSearchHybridSearchEngine,
    SearchChunk,
    build_search_engine,
)


@pytest.mark.asyncio
async def test_opensearch_sigv4_signing_es_and_aoss_and_bearer_mode() -> None:
    captured_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        return httpx.Response(200, json={"count": 42})

    creds = Credentials("AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")

    # 1. Managed OpenSearch domain (*.es.amazonaws.com) auto-signs with service="es"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        es_engine = OpenSearchHybridSearchEngine(
            url="https://search-paper-qa-prod-abc123.eu-north-1.es.amazonaws.com",
            index_name="paper_chunks",
            dimensions=2048,
            aws_region="eu-north-1",
            http_client=client,
            credentials=creds,
        )
        assert es_engine.sigv4_enabled is True
        assert await es_engine.count_documents() == 42

    auth_es = captured_headers[-1].get("authorization", "")
    assert auth_es.startswith("AWS4-HMAC-SHA256 ")
    assert "/eu-north-1/es/aws4_request" in auth_es
    assert "x-amz-date" in captured_headers[-1]
    assert "x-amz-content-sha256" in captured_headers[-1]

    # 2. Serverless OpenSearch (*.aoss.amazonaws.com) auto-signs with service="aoss"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        aoss_engine = OpenSearchHybridSearchEngine(
            url="https://abc123.eu-north-1.aoss.amazonaws.com",
            index_name="paper_chunks",
            dimensions=2048,
            aws_region="eu-north-1",
            http_client=client,
            credentials=creds,
        )
        assert aoss_engine.sigv4_enabled is True
        assert await aoss_engine.count_documents() == 42

    auth_aoss = captured_headers[-1].get("authorization", "")
    assert "/eu-north-1/aoss/aws4_request" in auth_aoss

    # 3. Local HTTP URL uses plain Bearer auth (no SigV4)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        local_engine = OpenSearchHybridSearchEngine(
            url="http://localhost:9200",
            index_name="paper_chunks",
            dimensions=2048,
            api_key="local-secret-token",
            aws_region="eu-north-1",
            http_client=client,
        )
        assert local_engine.sigv4_enabled is False
        assert await local_engine.count_documents() == 42

    assert captured_headers[-1].get("authorization") == "Bearer local-secret-token"


@pytest.mark.asyncio
async def test_opensearch_ensure_index_batched_bulk_errors_delete_and_stats() -> None:
    calls: list[tuple[str, str, Any]] = []
    index_exists = False
    fail_bulk = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal index_exists
        path = request.url.path
        if request.url.query:
            path = f"{path}?{request.url.query.decode('utf-8')}"
        raw_text = request.content.decode("utf-8") if request.content else ""
        calls.append((request.method, path, raw_text))

        if request.method == "HEAD" and request.url.path == "/paper_chunks":
            return httpx.Response(200 if index_exists else 404)
        if request.method == "PUT" and request.url.path == "/paper_chunks":
            index_exists = True
            return httpx.Response(200, json={"acknowledged": True})
        if request.method == "PUT" and request.url.path == "/_search/pipeline/paper-qa-hybrid-rrf":
            return httpx.Response(200, json={"acknowledged": True})
        if request.method == "POST" and request.url.path == "/_bulk":
            if fail_bulk:
                return httpx.Response(
                    200,
                    json={
                        "errors": True,
                        "items": [
                            {"index": {"_id": "k-bad", "status": 400, "error": {"type": "mapper_parsing_exception"}}}
                        ],
                    },
                )
            return httpx.Response(200, json={"errors": False, "items": []})
        if request.method == "POST" and request.url.path == "/paper_chunks/_delete_by_query":
            return httpx.Response(200, json={"deleted": 3})
        if request.method == "GET" and request.url.path == "/paper_chunks/_count":
            return httpx.Response(200, json={"count": 250})
        if request.method == "GET" and request.url.path == "/paper_chunks/_stats/docs,store":
            return httpx.Response(
                200,
                json={
                    "_all": {
                        "primaries": {
                            "docs": {"count": 250, "deleted": 2},
                            "store": {"size_in_bytes": 1_048_576},
                        }
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = build_search_engine(
            backend="opensearch",
            url="http://opensearch.local:9200",
            collection_name="paper_chunks",
            dimensions=8,
            aws_region="eu-north-1",
            http_client=client,
        )
        assert isinstance(engine, OpenSearchHybridSearchEngine)

        # Idempotent ensure_index creates index with FAISS HNSW + hybrid pipeline once
        await engine.ensure_index()
        await engine.ensure_index()
        put_index_calls = [c for c in calls if c[0] == "PUT" and c[1] == "/paper_chunks"]
        assert len(put_index_calls) == 1
        schema = json.loads(put_index_calls[0][2])
        assert schema["settings"]["index"]["knn"] is True
        vec_prop = schema["mappings"]["properties"]["vector"]
        assert vec_prop["type"] == "knn_vector"
        assert vec_prop["dimension"] == 8
        assert vec_prop["method"]["engine"] == "faiss"
        assert vec_prop["method"]["space_type"] == "innerproduct"
        assert schema["mappings"]["properties"]["content"]["analyzer"] == "english"
        assert schema["mappings"]["properties"]["is_reference"]["type"] == "boolean"
        assert schema["mappings"]["properties"]["page_number"]["type"] == "integer"

        # 250 chunks batched into 3 _bulk requests (100, 100, 50)
        chunks = [
            SearchChunk(
                key=f"memory/papers/k{i}",
                paper_id="p1",
                content=f"chunk {i}",
                vector=[0.1] * 8,
                metadata={"chunk_type": "page", "page_number": 1},
            )
            for i in range(250)
        ]
        await engine.upsert_chunks(chunks)
        bulk_calls = [c for c in calls if c[0] == "POST" and c[1].startswith("/_bulk")]
        assert len(bulk_calls) == 3
        assert len(bulk_calls[0][2].strip().splitlines()) == 200  # 100 action + 100 doc lines
        assert len(bulk_calls[2][2].strip().splitlines()) == 100  # 50 action + 50 doc lines

        # Bulk error raises clear RuntimeError
        fail_bulk = True
        with pytest.raises(RuntimeError, match="mapper_parsing_exception"):
            await engine.upsert_chunks(chunks[:1])
        fail_bulk = False

        # delete_paper, delete_keys, count_documents, index_stats
        await engine.delete_paper("p1")
        await engine.delete_keys(["memory/papers/k0", "memory/papers/k1"])
        assert await engine.count_documents() == 250
        stats = await engine.index_stats()
        assert stats["doc_count"] == 250
        assert stats["store_size_bytes"] == 1_048_576
        assert stats["hybrid_pipeline_active"] is True


@pytest.mark.asyncio
async def test_opensearch_hybrid_search_prefilter_and_client_side_rrf_fallback() -> None:
    search_requests: list[tuple[str, dict[str, Any]]] = []
    allow_pipeline = True

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200)
        if request.method == "PUT" and "/_search/pipeline/" in request.url.path:
            return httpx.Response(200 if allow_pipeline else 400, json={"acknowledged": allow_pipeline})
        if request.method == "POST" and request.url.path.endswith("/_search"):
            body = json.loads(request.content.decode("utf-8"))
            url_str = str(request.url)
            search_requests.append((url_str, body))
            if "hybrid" in body["query"]:
                return httpx.Response(
                    200,
                    json={
                        "hits": {
                            "hits": [
                                {
                                    "_id": "k1",
                                    "_score": 0.91,
                                    "_source": {
                                        "_key": "k1",
                                        "paper_id": "p1",
                                        "tenant_id": "t1",
                                        "content": "FlashAttention-3 FP8 kernels",
                                    },
                                }
                            ]
                        }
                    },
                )
            if "knn" in body["query"]:
                return httpx.Response(
                    200,
                    json={
                        "hits": {
                            "hits": [
                                {"_id": "k_vec", "_score": 0.92, "_source": {"_key": "k_vec", "paper_id": "p1", "content": "dense only"}},
                                {"_id": "k_both", "_score": 0.85, "_source": {"_key": "k_both", "paper_id": "p1", "content": "both hit"}},
                            ]
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "hits": [
                            {"_id": "k_both", "_score": 11.4, "_source": {"_key": "k_both", "paper_id": "p1", "content": "both hit"}},
                            {"_id": "k_bm25", "_score": 8.2, "_source": {"_key": "k_bm25", "paper_id": "p1", "content": "bm25 only"}},
                        ]
                    }
                },
            )
        return httpx.Response(404)

    # 1. Server-side hybrid pipeline + native pre-filter
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = OpenSearchHybridSearchEngine(
            url="http://opensearch.local:9200",
            index_name="paper_chunks",
            dimensions=4,
            http_client=client,
        )
        hits, _ = await engine.search(
            query="FlashAttention-3",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
            mode="hybrid",
            allowed_paper_ids=["p1"],
            excluded_paper_ids=["p2"],
            tenant_id="t1",
        )
        assert len(hits) == 1 and hits[0].key == "k1"
        url_used, dsl = search_requests[-1]
        assert "search_pipeline=paper-qa-hybrid-rrf" in url_used
        knn_filter = dsl["query"]["hybrid"]["queries"][1]["knn"]["vector"]["filter"]
        assert {"term": {"tenant_id": "t1"}} in knn_filter["bool"]["filter"]
        assert {"terms": {"paper_id": ["p1"]}} in knn_filter["bool"]["filter"]
        assert {"terms": {"paper_id": ["p2"]}} in knn_filter["bool"]["must_not"]

    # 2. Cluster without hybrid search pipeline -> clean parallel BM25 + k-NN client-side RRF fallback
    allow_pipeline = False
    search_requests.clear()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fallback_engine = OpenSearchHybridSearchEngine(
            url="http://opensearch.local:9200",
            index_name="paper_chunks",
            dimensions=4,
            http_client=client,
        )
        hits_rrf, _ = await fallback_engine.search(
            query="FlashAttention-3",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=3,
            mode="hybrid",
        )
        assert len(search_requests) == 2  # parallel knn + bm25
        assert hits_rrf[0].key == "k_both"  # ranked #1 by RRF because present in both lists
        assert set(hits_rrf[0].retrieval_sources) == {"vector", "bm25"}


@pytest.mark.asyncio
async def test_reranker_region_mapping_embedding_reranker_and_chained_fallback() -> None:
    # 1. Region auto-mapping for Bedrock Rerank
    assert resolve_bedrock_rerank_region("eu-north-1") == "eu-central-1"
    assert resolve_bedrock_rerank_region("eu-west-1") == "eu-central-1"
    assert resolve_bedrock_rerank_region("us-east-2") == "us-west-2"
    assert resolve_bedrock_rerank_region("ap-south-1") == "ap-northeast-1"
    assert resolve_bedrock_rerank_region("ca-west-1") == "ca-central-1"
    assert resolve_bedrock_rerank_region("eu-central-1") == "eu-central-1"
    assert resolve_bedrock_rerank_region("eu-north-1", "us-east-1") == "us-east-1"

    # 2. BedrockReranker uses resolved eu-central-1 ARN when aws_region="eu-north-1"
    seen_arns: list[str] = []
    should_fail_bedrock = False

    class _FakeBedrockAgent:
        def rerank(self, **kwargs: Any) -> dict[str, Any]:
            arn = kwargs["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"]
            seen_arns.append(arn)
            if should_fail_bedrock:
                raise RuntimeError("AccessDeniedException: Bedrock rerank throttled")
            return {
                "results": [
                    {"index": 1, "relevanceScore": 0.96},
                    {"index": 0, "relevanceScore": 0.21},
                ]
            }

    # Custom deterministic embedding space for Gemma/Gemini EmbeddingReranker
    class _SemanticTestEmbedder:
        model_id = "google/gemini-embedding-2"
        dimensions = 4

        async def embed(self, text: str, purpose: str = "document") -> list[float]:  # noqa: ARG002
            low = text.lower()
            if "brca1" in low:
                return [1.0, 0.0, 0.0, 0.0]
            if "sleep" in low:
                return [0.0, 1.0, 0.0, 0.0]
            return [0.0, 0.0, 1.0, 0.0]

        async def embed_batch(
            self, texts: list[str], *, purpose: str = "document", batch_size: int = 32  # noqa: ARG002
        ) -> list[list[float]]:
            return [await self.embed(t, purpose=purpose) for t in texts]

    chained = build_reranker(
        provider="bedrock",
        model_id="cohere.rerank-v3-5:0",
        aws_region="eu-north-1",
        fallback_embed_model="google/gemini-embedding-2",
        bedrock_agent_client=_FakeBedrockAgent(),
        fallback_embedder=_SemanticTestEmbedder(),
    )
    assert isinstance(chained, ChainedReranker)
    assert isinstance(chained.primary, BedrockReranker)
    assert isinstance(chained.fallback, EmbeddingReranker)
    assert chained.primary.rerank_region == "eu-central-1"

    docs = ["General unrelated note", "BRCA1 germline variants predict PARP response"]

    # Primary Cohere succeeds
    res1 = await chained.rerank("BRCA1 PARP", docs, top_n=2)
    assert res1[0][0] == 1 and res1[0][1] == pytest.approx(0.96)
    assert seen_arns[-1] == "arn:aws:bedrock:eu-central-1::foundation-model/cohere.rerank-v3-5:0"
    assert chained.fallback_used is False
    assert chained.active_model_id == "cohere.rerank-v3-5:0"
    assert chained.last_fallback_reason == ""

    # Primary Cohere fails -> transparently falls back to Gemma/Gemini EmbeddingReranker
    should_fail_bedrock = True
    res2 = await chained.rerank("BRCA1 PARP", docs, top_n=2)
    assert res2[0][0] == 1 and res2[0][1] == pytest.approx(1.0)
    assert chained.fallback_used is True
    assert chained.active_model_id == "google/gemini-embedding-2"
    assert chained.last_fallback_reason == ""

    # Direct provider="embedding" works cleanly with EmbeddingGemma
    gemma_rr = build_reranker(
        provider="embedding",
        model_id="google/embeddinggemma-300m",
        fallback_embedder=_SemanticTestEmbedder(),
    )
    assert isinstance(gemma_rr, EmbeddingReranker)
    assert gemma_rr.model_id == "google/embeddinggemma-300m"
    gemma_res = await gemma_rr.rerank("sleep study", ["unrelated", "sleep study findings"], top_n=2)
    assert gemma_res[0][0] == 1

    # RetrievalTelemetry surfaces ChainedReranker model + fallback fields for ExecutionStoryView
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        rr_store = create_local_dynamodb_paper_store(tmp, dimensions=64, reranker=chained)
        d1 = parse_paper_bytes(b"General unrelated oncology summary note.", filename="u.txt")
        d1.metadata.title = "Unrelated Note"
        d2 = parse_paper_bytes(b"BRCA1 germline variants predict PARP inhibitor response.", filename="b.txt")
        d2.metadata.title = "BRCA1 PARP Trial"
        await rr_store.asave(d1)
        await rr_store.asave(d2)

        # Primary Bedrock Cohere succeeds
        should_fail_bedrock = False
        await rr_store.asearch_memory("BRCA1 PARP", max_search_results=2, record_trace=False)
        assert rr_store.last_telemetry is not None
        tel_ok = rr_store.last_telemetry.to_dict()
        assert tel_ok["rerank_model"] == "cohere.rerank-v3-5:0"
        assert tel_ok["rerank_active_model"] == "cohere.rerank-v3-5:0"
        assert tel_ok["rerank_fallback_used"] is False
        assert tel_ok["rerank_fallback_reason"] == ""

        # Primary Bedrock Cohere fails -> Gemma/Gemini fallback succeeds & telemetry records it
        should_fail_bedrock = True
        await rr_store.asearch_memory("BRCA1 PARP", max_search_results=2, record_trace=False)
        assert rr_store.last_telemetry is not None
        tel_fb = rr_store.last_telemetry.to_dict()
        assert tel_fb["rerank_model"] == "cohere.rerank-v3-5:0"
        assert tel_fb["rerank_active_model"] == "google/gemini-embedding-2"
        assert tel_fb["rerank_fallback_used"] is True
        assert tel_fb["rerank_fallback_reason"] == ""
        assert tel_fb["rerank_skipped"] is False


def test_slim_bm25_index_drops_heavy_attributes_and_supports_chunk_type_removal() -> None:
    idx = BM25Index(
        [
            LexicalDocument("k1", "BRCA1 mutations raise breast cancer risk.", {"paper_id": "p1", "chunk_type": "page"}),
            LexicalDocument("k2", "Verified fact: BRCA1 increases risk.", {"paper_id": "p1", "chunk_type": "verified_fact"}),
            LexicalDocument("k3", "Sleep improves declarative memory.", {"paper_id": "p2", "chunk_type": "page"}),
        ]
    )
    assert not hasattr(idx, "_term_freqs")
    assert not hasattr(idx, "_term_papers")

    assert [d.key for d, _ in idx.search("BRCA1", top_k=5)]
    qa, explained = idx.search_explained("BRCA1", top_k=5)
    assert qa["matched_terms"] and len(explained) == 2

    diag = idx.inspect_document("k1")
    assert diag is not None and any(t["term"] == "brca1" for t in diag["top_terms"])
    summary = idx.inspect_index(top_terms_limit=20)
    brca_entry = next(t for t in summary["top_terms"] if t["term"] == "brca1")
    assert brca_entry["paper_ids"] == ["p1"]

    # Removing only verified_fact preserves page chunk for p1 and active_documents excludes tombstones
    removed = idx.remove_paper("p1", chunk_type="verified_fact")
    assert removed == 1
    assert [d.key for d in idx.active_documents()] == ["k1", "k3"]
    assert [d.key for d, _ in idx.search("BRCA1", top_k=5)] == ["k1"]


@pytest.mark.asyncio
async def test_dynamodb_store_p0_p1_fixes_and_opensearch_integration(tmp_path: Path) -> None:
    # 1. Embedder query cache key normalization (case + whitespace)
    embed_calls = 0

    def emb_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal embed_calls
        embed_calls += 1
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] + [0.0] * 127}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(emb_handler)) as client:
        emb = NemotronEmbedder(dimensions=128, api_key="sk-test", http_client=client)
        await emb.embed("LoRA  Weights", purpose="query")
        await emb.embed("  lora weights ", purpose="query")
        assert emb.last_cache_hit is True
        assert embed_calls == 1

    # 2. Production uses fast index.search() (not search_explained); rag_eval_playground uses search_explained
    store = create_local_dynamodb_paper_store(
        tmp_path / "fast_bm25",
        dimensions=64,
        rerank_skip_margin=0.12,
    )
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_refs",
            title="LoRA Low-Rank Adaptation",
            source_type="upload",
            source_ref="lora.pdf",
            content_type="application/pdf",
            page_count=2,
            char_count=500,
            status="processed",
            analysis=PaperAnalysis(title="LoRA Low-Rank Adaptation", summary="Low-rank adaptation."),
        ),
        pages=[
            PaperPage(
                page_number=1,
                text=(
                    "1 Introduction\n\n"
                    "LoRA injects trainable rank decomposition matrices into Transformer layers "
                    "and reduces trainable parameters by 10,000x without inference latency overhead."
                ),
            ),
            PaperPage(
                page_number=2,
                text=(
                    "References\n\n"
                    "[1] Vaswani et al. Attention Is All You Need. NeurIPS 2017. "
                    "UniqueCitationTokenXYZ999 referenced only in bibliography."
                ),
            ),
        ],
    )
    await store.asave(doc)

    # SKIP_REFERENCE_EMBEDDINGS=true skips bibliography from index while preserving doc/ pages
    reloaded_doc = await store.aget("p_refs")
    assert reloaded_doc is not None and "UniqueCitationTokenXYZ999" in reloaded_doc.full_text
    idx = await store._load_bm25_index()
    assert all("UniqueCitationTokenXYZ999" not in d.content for d in idx.active_documents())

    # Spy on search_explained vs search
    explained_calls = 0
    fast_calls = 0
    orig_search = idx.search
    orig_explained = idx.search_explained

    def spy_search(*args: Any, **kwargs: Any) -> Any:
        nonlocal fast_calls
        fast_calls += 1
        return orig_search(*args, **kwargs)

    def spy_explained(*args: Any, **kwargs: Any) -> Any:
        nonlocal explained_calls
        explained_calls += 1
        return orig_explained(*args, **kwargs)

    idx.search = spy_search  # type: ignore[method-assign]
    idx.search_explained = spy_explained  # type: ignore[method-assign]

    # Production query strips [Context from Gemini Decision 1 Router...] & uses fast search()
    _, prod_trace = await store.asearch_memory_with_trace(
        "LoRA trainable parameters\n\n[Context from Gemini Decision 1 Router (route=web_research): Use web search]",
        trace_source="memory_injection",
    )
    assert prod_trace.query == "LoRA trainable parameters"
    assert fast_calls == 1 and explained_calls == 0

    # Playground query uses search_explained()
    _, pg_trace = await store.asearch_memory_with_trace(
        "LoRA trainable parameters",
        trace_source="rag_eval_playground",
    )
    assert explained_calls == 1 and pg_trace.bm25_query_analysis

    # 3. Incremental BM25 + snapshot update on aindex_facts_for_paper (does NOT wipe _bm25_cache)
    cached_index_before = store._bm25_cache[1] if store._bm25_cache else None
    fact = SimpleNamespace(
        fact_id="f1",
        paper_title="LoRA Low-Rank Adaptation",
        citation_short="Hu et al. (2021)",
        study_design="empirical",
        study_design_label="Empirical Benchmark",
        evidence_rating=4,
        proves_causation=False,
        fact_status="active",
        verification_status="verified",
        claim_text="LoRA cuts trainable parameters by 10,000x while matching full fine-tuning quality.",
        plain_description="Reduces GPU memory requirements.",
        methodology_summary="Evaluated on GPT-3 175B.",
        key_caveat="Tested on NLP tasks.",
        topics=["LoRA", "LLM"],
        supporting_paper_ids=["p_refs"],
        citation_pages=[1],
    )
    indexed_facts = await store.aindex_facts_for_paper("p_refs", [fact])
    assert indexed_facts == 1
    assert store._bm25_cache is not None and store._bm25_cache[1] is cached_index_before
    assert await store.catalog_storage.read(LEXICAL_SNAPSHOT_KEY) is not None

    # 4. Pre-boost RERANKER_SKIP_MARGIN: verified_fact 1.18x boost does NOT skip reranker
    rerank_calls = 0

    class _CountingReranker:
        model_id = "cohere.rerank-v3-5:0"

        async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:  # noqa: ARG002
            nonlocal rerank_calls
            rerank_calls += 1
            return [(i, 0.9 - i * 0.05) for i in range(min(top_n, len(documents)))]

    store.reranker = _CountingReranker()
    scoped = store._scoped_store(allowed_paper_ids=None, max_search_results=2, trace_source="direct")
    from strands.memory import MemoryEntry

    # Both entries have identical rank/pre-boost score (1/61 vs 1/62 => margin ~1.6% < 12%),
    # but rank 0 is a verified_fact boosted 1.18x (boosted margin ~16.6% > 12%).
    fused_candidates = scoped._fuse(
        [
            MemoryEntry(content="fact entry", store_name="papers", metadata={"_key": "k_fact", "paper_id": "p_refs", "chunk_type": "verified_fact"}),
            MemoryEntry(content="page entry", store_name="papers", metadata={"_key": "k_page", "paper_id": "p_refs", "chunk_type": "page"}),
        ],
        [],
        query="LoRA",
    )
    assert scoped._should_skip_rerank(fused_candidates) == ""  # Must NOT skip!

    # 5. fact_synthesis traces are NOT persisted in rag/searches
    searches_before = len(await store.alist_rag_searches(limit=50))
    await store.asearch_memory("LoRA parameters", trace_source="fact_synthesis", record_trace=True)
    searches_after = len(await store.alist_rag_searches(limit=50))
    assert searches_after == searches_before

    # 6. Single-paper scoped fallback on DynamoDB when vector post-filter returns 0 hits
    class _ZeroVectorOverlapEmbedder:
        dimensions = 64

        async def embed(self, text: str, purpose: str = "document") -> list[float]:
            vec = [0.0] * 64
            if purpose == "query" or "distractor" in text.lower():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            return vec

    scoped_store = create_local_dynamodb_paper_store(
        tmp_path / "scoped_fb",
        embedder=_ZeroVectorOverlapEmbedder(),
        dimensions=64,
        retrieval_mode="vector",
    )
    target_doc = parse_paper_bytes(
        b"Unique target study about graphene superconducting bilayers at magic angle 1.1 degrees.",
        filename="graphene.txt",
    )
    target_doc.metadata.title = "Magic-Angle Graphene"
    await scoped_store.asave(target_doc)
    for i in range(30):
        d = parse_paper_bytes(f"Distractor text {i} filling top-K vector slots.".encode(), filename=f"d{i}.txt")
        d.metadata.title = f"Distractor {i}"
        await scoped_store.asave(d)

    # Even with vector-only mode & overfetch flooded by distractors, scoped fallback finds target_doc!
    scoped_hits = await scoped_store.asearch_memory(
        "graphene magic angle",
        allowed_paper_ids=[target_doc.metadata.paper_id],
        max_search_results=2,
        mode="semantic",
    )
    assert scoped_hits
    assert all((h.metadata or {}).get("paper_id") == target_doc.metadata.paper_id for h in scoped_hits)

    # 7. DynamoDBPaperStore with OpenSearch syncs asave, facts, adelete, and never loads BM25
    upserted: list[SearchChunk] = []
    deleted_papers: list[str] = []
    deleted_keys: list[str] = []

    class _FakeOpenSearch:
        backend_name = "opensearch"
        index_name = "paper_chunks"

        async def upsert_chunks(self, chunks: list[SearchChunk]) -> None:
            upserted.extend(chunks)

        async def delete_paper(self, paper_id: str) -> None:
            deleted_papers.append(paper_id)

        async def delete_keys(self, keys: list[str]) -> None:
            deleted_keys.extend(keys)

        async def index_stats(self) -> dict[str, Any]:
            return {
                "backend": "opensearch",
                "index_name": "paper_chunks",
                "doc_count": len(upserted),
                "deleted_count": 0,
                "store_size_bytes": 4096,
                "hybrid_pipeline": "paper-qa-hybrid-rrf",
                "hybrid_pipeline_active": True,
            }

        async def search(self, **_kwargs: Any) -> tuple[list[Any], float]:
            return [], 1.5

    os_store = create_local_dynamodb_paper_store(
        tmp_path / "os_store",
        embedder=LocalHashEmbedder(dimensions=64),
        dimensions=64,
        search_engine=_FakeOpenSearch(),  # type: ignore[arg-type]
    )

    async def _forbid_bm25() -> BM25Index:
        raise AssertionError("BM25Index must NOT be loaded when search_engine is active!")

    os_store._load_bm25_index = _forbid_bm25  # type: ignore[method-assign]
    p_os = parse_paper_bytes(b"OpenSearch hybrid retrieval paper body.", filename="os.txt")
    p_os.metadata.title = "OpenSearch Hybrid Paper"
    await os_store.asave(p_os)
    assert len(upserted) >= 2
    assert await os_store.aindex_facts_for_paper(p_os.metadata.paper_id, [fact]) == 1
    assert any(c.metadata.get("chunk_type") == "verified_fact" for c in upserted)

    ov = await os_store.abuild_rag_evals_overview(include_chunks=False)
    assert ov["database_structure"]["search_engine"]["backend"] == "opensearch"
    assert ov["bm25_index"]["managed_by"] == "opensearch"
    assert ov["bm25_index"]["corpus_stats"]["doc_count"] == len(upserted)

    await os_store.adelete(p_os.metadata.paper_id)
    assert p_os.metadata.paper_id in deleted_papers
    assert len(deleted_keys) == 1


@pytest.mark.asyncio
async def test_backfill_opensearch_script_dry_run_and_bulk_upsert() -> None:
    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import backfill_opensearch as bf

    def _ddb_item(sk: str, text: str, vec: list[float], *, is_ref: bool = False) -> dict[str, Any]:
        return {
            "pk": {"S": "library/papers"},
            "sk": {"S": sk},
            "k": {"S": f"library/papers/{sk}"},
            "z": {"BOOL": True},
            "s3": {"BOOL": False},
            "data": {"B": gzip.compress(text.encode("utf-8"))},
            "vector": {"L": [{"N": str(v)} for v in vec]},
            "meta": {
                "M": {
                    "paper_id": {"S": "p1"},
                    "chunk_type": {"S": "page"},
                    "page_number": {"N": "1"},
                    "is_reference": {"BOOL": is_ref},
                }
            },
        }

    fake_items = [
        _ddb_item("memory/papers/k1", "Body passage 1", [0.25, 0.5, 0.5, 0.5], is_ref=False),
        _ddb_item("memory/papers/k2", "Bibliography ref", [0.25, 0.5, 0.5, 0.5], is_ref=True),
        _ddb_item("memory/papers/k3", "Wrong dims", [1.0, 0.0], is_ref=False),
    ]

    class _FakeDDB:
        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": fake_items}

    dry_stats = await bf.backfill_opensearch(
        table_name="paper-qa-prod-agent-storage",
        dimensions=4,
        batch_size=10,
        dry_run=True,
        skip_references=True,
        dynamodb_client=_FakeDDB(),
    )
    assert dry_stats.scanned == 3
    assert dry_stats.indexed == 1
    assert dry_stats.skipped_reference == 1
    assert dry_stats.skipped_dim_mismatch == 1

    upserted_chunks: list[SearchChunk] = []

    class _MockEngine:
        async def ensure_index(self) -> None:
            return None

        async def upsert_chunks(self, chunks: list[SearchChunk], **_kwargs: Any) -> None:
            upserted_chunks.extend(chunks)

        async def count_documents(self) -> int:
            return len(upserted_chunks)

    live_stats = await bf.backfill_opensearch(
        table_name="paper-qa-prod-agent-storage",
        dimensions=4,
        batch_size=10,
        dry_run=False,
        skip_references=True,
        dynamodb_client=_FakeDDB(),
        search_engine=_MockEngine(),  # type: ignore[arg-type]
    )
    assert live_stats.indexed == 1
    assert live_stats.final_doc_count == 1
    assert upserted_chunks[0].key == "memory/papers/k1"
    assert upserted_chunks[0].vector == [0.25, 0.5, 0.5, 0.5]


@pytest.mark.asyncio
async def test_openrouter_nemotron_reranker_and_opensearch_trace_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify OpenRouter defaults to nvidia/nemotron-3.5-rerank-8b and OpenSearch traces do not invert scores or drop embed_ms."""
    from paper_core import dynamodb_store as ddb_mod
    from paper_core.reranker import OpenRouterReranker
    from paper_core.search_engine import SearchHit

    seen_payloads: list[dict[str, Any]] = []

    def _or_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "results": [
                    {"index": 1, "relevance_score": 0.91},
                    {"index": 0, "relevance_score": 0.14},
                ],
            },
        )

    rr = build_reranker(
        provider="openrouter",
        api_key="test-or-key",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_or_handler)),
    )
    assert isinstance(rr, OpenRouterReranker)
    assert rr.model_id == "nvidia/nemotron-3.5-rerank-8b"

    class _StubOpenSearch:
        backend_name = "opensearch"

        async def upsert_chunks(self, chunks: list[SearchChunk]) -> None:  # noqa: ARG002
            return None

        async def delete_paper(self, paper_id: str) -> None:  # noqa: ARG002
            return None

        async def search(self, **_kwargs: Any) -> tuple[list[SearchHit], float]:
            return (
                [
                    SearchHit(
                        key="k_online",
                        content="Online conformal prediction under distribution shift.",
                        score=0.8123,
                        metadata={"paper_id": "p_online", "title": "Online Conformal Prediction"},
                        retrieval_sources=["vector", "bm25"],
                    ),
                    SearchHit(
                        key="k_muscle",
                        content="Protein intake of 1.6-2.2 g/kg/day maximizes muscle hypertrophy.",
                        score=0.4210,
                        metadata={"paper_id": "p_muscle", "title": "Protein & Muscle Hypertrophy"},
                        retrieval_sources=["vector", "bm25"],
                    ),
                ],
                12.5,
            )

    now = [100.0]

    def _fake_perf_counter() -> float:
        return now[0]

    monkeypatch.setattr(ddb_mod.time, "perf_counter", _fake_perf_counter)

    class _TimedEmbedder:
        model_id = "nvidia/nemotron-3.5-embed-1b"
        dimensions = 4
        last_cache_hit = False

        async def embed(self, text: str, purpose: str = "query") -> list[float]:  # noqa: ARG002
            now[0] += 0.250  # Simulate 250 ms OpenRouter embedding latency without sleeping
            return [0.5, 0.5, 0.5, 0.5]

    store = create_local_dynamodb_paper_store(
        tmp_path,
        embedder=_TimedEmbedder(),
        search_engine=_StubOpenSearch(),  # type: ignore[arg-type]
        reranker=rr,
        rerank_skip_margin=0.0,
    )
    entries, trace = await store.asearch_memory_with_trace(
        "sports nutrition muscle hypertrophy protein",
        max_search_results=2,
        trace_source="search_papers_tool",
    )

    assert len(seen_payloads) == 1
    assert seen_payloads[0]["model"] == "nvidia/nemotron-3.5-rerank-8b"
    assert trace.reranker_used is True
    assert trace.reranker_model == "nvidia/nemotron-3.5-rerank-8b"
    assert entries[0].metadata["paper_id"] == "p_muscle"
    # OpenSearch score (0.8123) must be preserved as similarity, NOT inverted to 1 - 0.8123
    assert trace.vector_results[0].vector_similarity == pytest.approx(0.8123, abs=1e-4)
    assert trace.vector_results[0].vector_distance is None
    # vector_ms must include embed_ms (250ms) + dense_ms (12.5ms) = 262.5ms
    assert trace.latency.vector_ms == pytest.approx(262.5, abs=0.1)


@pytest.mark.asyncio
async def test_opensearch_parallel_vector_bm25_rrf_trace_and_modes(tmp_path: Path) -> None:
    """Verify real OpenSearch engine populates separate vector & BM25 lists, true cosine scores,
    RRF overlap/ranks, multi_match title+content BM25, and strict keyword/semantic mode isolation.
    """
    seen_queries: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200)
        if request.method == "PUT" and "/_search/pipeline/" in request.url.path:
            return httpx.Response(200, json={"acknowledged": True})
        if request.method == "POST" and request.url.path.endswith("/_search"):
            body = json.loads(request.content.decode("utf-8"))
            seen_queries.append(body)
            if "knn" in body["query"]:
                return httpx.Response(
                    200,
                    json={
                        "hits": {
                            "hits": [
                                {
                                    "_id": "k_vec_only",
                                    "_score": 1.62,  # FAISS innerproduct 1 + 0.62 -> cosine 0.62
                                    "_source": {
                                        "_key": "k_vec_only",
                                        "paper_id": "p1",
                                        "title": "Vector-Only Paper",
                                        "content": "Semantic match without exact keyword.",
                                    },
                                },
                                {
                                    "_id": "k_both",
                                    "_score": 1.48,  # FAISS innerproduct 1 + 0.48 -> cosine 0.48
                                    "_source": {
                                        "_key": "k_both",
                                        "paper_id": "p2",
                                        "title": "Self-Induced Livelock in Agent Loops",
                                        "content": "Agent loop detection and termination guarantees.",
                                    },
                                },
                            ]
                        }
                    },
                )
            # Lucene BM25 branch
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "hits": [
                            {
                                "_id": "k_both",
                                "_score": 14.25,
                                "_source": {
                                    "_key": "k_both",
                                    "paper_id": "p2",
                                    "title": "Self-Induced Livelock in Agent Loops",
                                    "content": "Agent loop detection and termination guarantees.",
                                },
                            },
                            {
                                "_id": "k_bm25_only",
                                "_score": 9.75,
                                "_source": {
                                    "_key": "k_bm25_only",
                                    "paper_id": "p3",
                                    "title": "Agent Loop Benchmark",
                                    "content": "Exact lexical hit on agent loop timeout.",
                                },
                            },
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = OpenSearchHybridSearchEngine(
            url="http://opensearch.local:9200",
            index_name="paper_chunks",
            dimensions=8,
            http_client=client,
        )
        store = create_local_dynamodb_paper_store(
            tmp_path / "os_parallel",
            embedder=LocalHashEmbedder(dimensions=8),
            dimensions=8,
            search_engine=engine,
        )

        # 1. Hybrid mode runs BOTH vector + BM25 branches in parallel and fuses via RRF
        _, hybrid_trace = await store.asearch_memory_with_trace(
            "agent loop",
            max_search_results=5,
            mode="hybrid",
            trace_source="rag_eval_playground",
        )
        assert hybrid_trace.counts["vector_hits"] == 2
        assert hybrid_trace.counts["bm25_hits"] == 2
        assert hybrid_trace.counts["overlap_count"] == 1
        assert hybrid_trace.counts["vector_only_count"] == 1
        assert hybrid_trace.counts["bm25_only_count"] == 1
        assert len(hybrid_trace.vector_results) == 2
        assert len(hybrid_trace.bm25_results) == 2
        # FAISS innerproduct 1.62 -> true cosine 0.62 (NOT 1.62!)
        assert hybrid_trace.vector_results[0].vector_similarity == pytest.approx(0.62, abs=1e-4)
        assert hybrid_trace.bm25_results[0].bm25_score == pytest.approx(14.25, abs=1e-4)
        # Overlap hit k_both wins RRF #1 with both sources & ranks attributed
        assert hybrid_trace.rrf_results[0].key == "k_both"
        assert set(hybrid_trace.rrf_results[0].retrieval_sources) == {"vector", "bm25"}
        assert hybrid_trace.rrf_results[0].vector_rank == 2
        assert hybrid_trace.rrf_results[0].bm25_rank == 1
        # BM25-only hit must NOT leak BM25 score into vector_similarity
        bm25_only_rrf = next(h for h in hybrid_trace.rrf_results if h.key == "k_bm25_only")
        assert bm25_only_rrf.vector_similarity is None
        assert bm25_only_rrf.bm25_score == pytest.approx(9.75, abs=1e-4)
        assert hybrid_trace.latency.bm25_ms >= 0.0
        assert hybrid_trace.latency.bm25_score_ms >= 0.0
        # Verify BM25 DSL uses multi_match over title^2.0 and content + AND/phrase should-boosts
        bm25_dsl = next(q for q in seen_queries if "bool" in q["query"])
        mm = bm25_dsl["query"]["bool"]["must"][0]["multi_match"]
        assert "title^2.0" in mm["fields"] and "content" in mm["fields"]
        should_clauses = bm25_dsl["query"]["bool"]["should"]
        assert any(
            c.get("multi_match", {}).get("operator") == "and"
            and c["multi_match"].get("type") == "cross_fields"
            for c in should_clauses
        )
        assert any("match_phrase" in c and "content" in c["match_phrase"] for c in should_clauses)
        assert any("match_phrase" in c and "title" in c["match_phrase"] for c in should_clauses)

        # 2. Keyword mode populates ONLY bm25_results (vector_results MUST be empty!)
        seen_queries.clear()
        _, kw_trace = await store.asearch_memory_with_trace(
            "agent loop",
            max_search_results=5,
            mode="keyword",
            trace_source="rag_eval_playground",
        )
        assert len(seen_queries) == 1
        assert kw_trace.counts["vector_hits"] == 0
        assert kw_trace.counts["bm25_hits"] == 2
        assert kw_trace.vector_results == []
        assert len(kw_trace.bm25_results) == 2
        assert kw_trace.rrf_results[0].vector_similarity is None
        assert kw_trace.rrf_results[0].bm25_score == pytest.approx(14.25, abs=1e-4)
        assert kw_trace.latency.vector_ms == 0.0

        # 3. Semantic mode populates ONLY vector_results (bm25_results MUST be empty!)
        seen_queries.clear()
        _, sem_trace = await store.asearch_memory_with_trace(
            "agent loop",
            max_search_results=5,
            mode="semantic",
            trace_source="rag_eval_playground",
        )
        assert len(seen_queries) == 1
        assert sem_trace.counts["vector_hits"] == 2
        assert sem_trace.counts["bm25_hits"] == 0
        assert sem_trace.bm25_results == []
        assert sem_trace.latency.bm25_ms == 0.0


@pytest.mark.asyncio
async def test_opensearch_transient_timeout_retry_and_hybrid_branch_degradation(
    tmp_path: Path,
) -> None:
    """Verify transient ReadTimeout retries once and persistent vector failure degrades to BM25."""
    knn_attempts = 0
    bm25_attempts = 0
    fail_knn_always = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal knn_attempts, bm25_attempts
        if request.method == "HEAD":
            return httpx.Response(200)
        if request.method == "PUT" and "/_search/pipeline/" in request.url.path:
            return httpx.Response(200, json={"acknowledged": True})
        if request.method == "POST" and request.url.path.endswith("/_search"):
            body = json.loads(request.content.decode("utf-8"))
            if "knn" in body["query"]:
                knn_attempts += 1
                if fail_knn_always or knn_attempts == 1:
                    raise httpx.ReadTimeout("simulated OpenSearch kNN timeout")
                return httpx.Response(
                    200,
                    json={
                        "hits": {
                            "hits": [
                                {
                                    "_id": "k_v",
                                    "_score": 1.5,
                                    "_source": {"_key": "k_v", "paper_id": "p1", "content": "vec"},
                                }
                            ]
                        }
                    },
                )
            bm25_attempts += 1
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "hits": [
                            {
                                "_id": "k_b",
                                "_score": 8.0,
                                "_source": {"_key": "k_b", "paper_id": "p2", "content": "bm25"},
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = OpenSearchHybridSearchEngine(
            url="http://opensearch.local:9200",
            index_name="paper_chunks",
            dimensions=8,
            http_client=client,
        )
        store = create_local_dynamodb_paper_store(
            tmp_path / "os_retry",
            embedder=LocalHashEmbedder(dimensions=8),
            dimensions=8,
            search_engine=engine,
        )

        # 1. Transient ReadTimeout on first kNN call retries once and returns both branches
        _, t1 = await store.asearch_memory_with_trace("retry test", mode="hybrid", record_trace=False)
        assert knn_attempts == 2
        assert t1.counts["vector_hits"] == 1
        assert t1.counts["bm25_hits"] == 1

        # 2. Persistent kNN failure degrades gracefully to BM25 hits without raising 500
        fail_knn_always = True
        _, t2 = await store.asearch_memory_with_trace("degrade test", mode="hybrid", record_trace=False)
        assert t2.counts["vector_hits"] == 0
        assert t2.counts["bm25_hits"] == 1
        assert t2.rrf_results[0].key == "k_b"


@pytest.mark.asyncio
async def test_opensearch_live_overview_chunks_analyzer_and_bff_timeout(tmp_path: Path) -> None:
    """Verify RAG evals overview uses live OpenSearch counts/chunks, truthful in_sync, complete
    Lucene BM25 parameters (no missing stopwords_sample), fast _analyze/_msearch tokenizer, and
    clean 504 response when OpenSearch times out.
    """
    from conftest import load_bff_create_app
    from fastapi.testclient import TestClient
    from paper_core.traces import LocalTraceStore

    create_bff_app = load_bff_create_app()

    timeout_mode = False

    def handler(request: httpx.Request) -> httpx.Response:
        if timeout_mode:
            raise httpx.ReadTimeout("simulated OpenSearch timeout")
        if request.method == "HEAD":
            return httpx.Response(200)
        if request.method == "PUT" and "/_search/pipeline/" in request.url.path:
            return httpx.Response(200, json={"acknowledged": True})
        if request.method == "POST" and request.url.path == "/_bulk":
            return httpx.Response(200, json={"errors": False, "items": []})
        if request.method == "POST" and request.url.path.endswith("/_delete_by_query"):
            return httpx.Response(200, json={"deleted": 0})
        if request.method == "GET" and request.url.path == "/paper_chunks/_stats/docs,store":
            return httpx.Response(
                200,
                json={
                    "_all": {
                        "primaries": {
                            "docs": {"count": 120, "deleted": 3},
                            "store": {"size_in_bytes": 524_288},
                        }
                    }
                },
            )
        if request.method == "GET" and request.url.path == "/paper_chunks/_count":
            return httpx.Response(200, json={"count": 120})
        if request.method == "POST" and request.url.path == "/paper_chunks/_analyze":
            return httpx.Response(
                200,
                json={
                    "tokens": [
                        {"token": "agent"},
                        {"token": "loop"},
                        {"token": "brca1"},
                    ]
                },
            )
        if request.method == "POST" and request.url.path == "/_msearch":
            return httpx.Response(
                200,
                json={
                    "responses": [
                        {"hits": {"total": {"value": 30}}},
                        {"hits": {"total": {"value": 5}}},
                        {"hits": {"total": {"value": 0}}},
                    ]
                },
            )
        if request.method == "POST" and request.url.path == "/paper_chunks/_search":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("size") == 0 and "aggs" in body:
                return httpx.Response(
                    200,
                    json={
                        "aggregations": {
                            "by_paper": {
                                "buckets": [
                                    {"key": "p_indexed", "doc_count": 12},
                                ]
                            }
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "total": {"value": 12},
                        "hits": [
                            {
                                "_id": "memory/papers/c1",
                                "_source": {
                                    "_key": "memory/papers/c1",
                                    "paper_id": "p_indexed",
                                    "title": "Indexed Paper",
                                    "chunk_type": "profile",
                                    "chunk_index": 0,
                                    "content": "Agent loop verification profile.",
                                },
                            }
                        ],
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        engine = OpenSearchHybridSearchEngine(
            url="http://opensearch.local:9200",
            index_name="paper_chunks",
            dimensions=8,
            http_client=client,
        )
        store = create_local_dynamodb_paper_store(
            tmp_path / "os_overview",
            embedder=LocalHashEmbedder(dimensions=8),
            dimensions=8,
            search_engine=engine,
        )
        # Save 2 papers: p_indexed has 12 chunks in OpenSearch; p_missing has 0
        for pid, title in [("p_indexed", "Indexed Paper"), ("p_missing", "Missing Paper")]:
            doc = parse_paper_bytes(f"Body text for {title}.".encode(), filename=f"{pid}.txt")
            doc.metadata.paper_id = pid
            doc.metadata.title = title
            doc.metadata.status = "processed"
            await store.asave(doc)

        async def _forbid_local_bm25() -> BM25Index:
            raise AssertionError("Must NOT load DynamoDB BM25 snapshot when OpenSearch is active!")

        store._load_bm25_index = _forbid_local_bm25  # type: ignore[method-assign]

        # 1. Overview uses live OpenSearch counts + chunks and complete BM25 parameters
        ov = await store.abuild_rag_evals_overview(include_chunks=True, chunk_limit=20)
        assert ov["total_chunks"] == 120
        assert ov["total_vector_chunks"] == 120
        assert ov["total_lexical_chunks"] == 120
        assert len(ov["chunks"]) == 1
        assert ov["chunks"][0]["vector_indexed"] is True
        assert ov["chunks"][0]["lexical_indexed"] is True
        docs_by_id = {d["paper_id"]: d for d in ov["documents"]}
        assert docs_by_id["p_indexed"]["vector_chunk_count"] == 12
        assert docs_by_id["p_indexed"]["lexical_chunk_count"] == 12
        assert docs_by_id["p_indexed"]["in_sync"] is True
        assert docs_by_id["p_missing"]["vector_chunk_count"] == 0
        assert docs_by_id["p_missing"]["in_sync"] is False
        # Tab 4 safety: stopwords_sample and Lucene parameters MUST always be present
        params = ov["bm25_index"]["parameters"]
        assert params["k1"] == 1.2 and params["b"] == 0.75
        assert isinstance(params["stopwords_sample"], list) and len(params["stopwords_sample"]) > 0

        # 2. aanalyze_bm25_query delegates to OpenSearch _analyze + _msearch without loading local BM25
        tok = await store.aanalyze_bm25_query("agent loops BRCA1")
        assert tok["analyzer"] == "english"
        assert tok["corpus_doc_count"] == 120
        assert [m["term"] for m in tok["matched_terms"]] == ["agent", "loop"]
        assert tok["oov_terms"] == ["brca1"]

        # 3. BFF /api/rag-evals/search returns clean 504 on OpenSearch ReadTimeout
        timeout_mode = True
        bff_client = TestClient(
            create_bff_app(
                aws_region="eu-north-1",
                agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
                require_auth=False,
                agentcore_client=type("D", (), {"invoke_agent_runtime": lambda self, **kw: {"response": b"{}"}})(),
                paper_store=store,
                trace_store=LocalTraceStore(tmp_path / "traces"),
            )
        )
        resp = bff_client.post(
            "/api/rag-evals/search",
            json={"query": "agent loop", "mode": "keyword", "top_k": 5, "record": False},
        )
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()




"""Tests for rag_evals: BM25 inspection, database/chunk overview, search traces, and API endpoints."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
from app.config import Settings
from app.main import create_app as create_agent_app
from fastapi.testclient import TestClient
from paper_core.bm25 import BM25Index, LexicalDocument, tokenize_detailed
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.traces import LocalTraceStore

BFF_MAIN_PATH = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
_spec = importlib.util.spec_from_file_location("bff_main_rag_evals", BFF_MAIN_PATH)
assert _spec is not None and _spec.loader is not None
_bff_mod = importlib.util.module_from_spec(_spec)
sys.modules["bff_main_rag_evals"] = _bff_mod
_spec.loader.exec_module(_bff_mod)
create_bff_app = _bff_mod.create_app

DIMS = 2048


class DistractorBiasedEmbedder:
    """Embedder that prefers distractor passages so BM25 and reranker differences are clearly visible."""

    model_id = "test/distractor-embed-2048"
    dimensions = DIMS

    async def embed(self, text: str, purpose: str = "document") -> list[float]:
        vec = [0.0] * DIMS
        if purpose == "query" or "distractor" in text.lower():
            vec[0] = 1.0
        else:
            vec[1] = 1.0
        return vec


class PromotingReranker:
    """Reranker that promotes chunks containing ``prefer`` to the top with deterministic scores."""

    model_id = "test/nemotron-rerank-8b"

    def __init__(self, prefer: str) -> None:
        self.prefer = prefer

    async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
        order = sorted(
            range(len(documents)),
            key=lambda i: (self.prefer.lower() not in documents[i].lower(), i),
        )
        return [(idx, round(0.98 - rank * 0.12, 4)) for rank, idx in enumerate(order[:top_n])]


class DummyAgentCoreClient:
    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        return {"response": b'{"response":"ok","session_id":"s"}'}


async def _ingest_sample(store: Any, *, text: str, title: str, topics: list[str]) -> str:
    doc = parse_paper_bytes(text.encode("utf-8"), filename=f"{title.lower().replace(' ', '_')}.txt")
    doc.metadata.title = title
    doc.metadata.analysis = PaperAnalysis(
        title=title,
        authors=["Ada Lovelace", "Alan Turing"],
        summary=f"Summary of {title}",
        topics=topics,
        study_type="Randomized Controlled Trial",
        sample_size="n=420",
        key_findings=[f"Key finding for {title}"],
    )
    doc.metadata.status = "processed"
    await store.asave(doc, raw_bytes=text.encode("utf-8"), raw_filename=f"{title}.txt")
    return doc.metadata.paper_id


def test_bm25_detailed_tokenization_and_index_inspection() -> None:
    tok = tokenize_detailed("The COVID-19 study showed BRCA1 p<0.05 effects")
    assert "the" in tok["removed_stopwords"]
    assert "covid-19" in tok["tokens"]
    assert {"covid", "19"} <= set(tok["expanded_sub_tokens"])
    assert "brca1" in tok["unique_tokens"]

    docs = [
        LexicalDocument("memory/papers/k1", "BRCA1 mutations raise breast cancer risk.", {"paper_id": "p1"}),
        LexicalDocument("memory/papers/k2", "Sleep improves declarative memory consolidation.", {"paper_id": "p2"}),
    ]
    index = BM25Index(docs)

    summary = index.inspect_index(top_terms_limit=20)
    assert summary["parameters"]["k1"] == 1.5
    assert summary["parameters"]["b"] == 0.75
    assert summary["corpus_stats"]["doc_count"] == 2
    assert summary["corpus_stats"]["vocab_size"] > 0

    query_analysis, hits = index.search_explained("BRCA1 mutations unknownterm", top_k=5)
    assert any(t["term"] == "brca1" for t in query_analysis["matched_terms"])
    assert "unknownterm" in query_analysis["oov_terms"]
    assert len(hits) == 1
    doc, score, exp = hits[0]
    assert doc.key == "memory/papers/k1"
    assert score > 0
    assert exp["doc_len"] > 0
    assert any(t["term"] == "brca1" and t["score"] > 0 for t in exp["matched_terms"])

    doc_diag = index.inspect_document("memory/papers/k1")
    assert doc_diag is not None
    assert doc_diag["doc_len"] > 0
    assert any(t["term"] == "brca1" for t in doc_diag["top_terms"])


@pytest.mark.asyncio
async def test_rag_search_trace_captures_vector_bm25_rrf_rerank_and_latencies(
    tmp_path: Path,
) -> None:
    store = create_local_dynamodb_paper_store(
        tmp_path,
        embedder=DistractorBiasedEmbedder(),
        reranker=PromotingReranker(prefer="BRCA1"),
        rerank_candidates=4,
        bm25_candidates=4,
    )
    brca_id = await _ingest_sample(
        store,
        text="BRCA1 germline variants predict PARP inhibitor response in ovarian tumors.",
        title="BRCA1 PARP Trial",
        topics=["BRCA1", "PARP"],
    )
    for i in range(3):
        await _ingest_sample(
            store,
            text=f"Distractor oncology note {i} discussing general clinical workflows.",
            title=f"Distractor Paper {i}",
            topics=["oncology"],
        )

    entries, trace = await store.asearch_memory_with_trace(
        "BRCA1 PARP",
        max_search_results=3,
        mode="hybrid",
        trace_source="rag_eval_playground",
    )

    assert len(entries) == 3
    assert trace.query == "BRCA1 PARP"
    assert trace.mode == "hybrid"
    assert trace.source == "rag_eval_playground"
    assert trace.reranker_used is True
    assert trace.reranker_model == "test/nemotron-rerank-8b"
    assert trace.embedding_model == "test/distractor-embed-2048"

    # Separate Embedding (vector) vs BM25 vs RRF vs Reranked lists are all recorded
    assert len(trace.vector_results) > 0
    assert all(h.vector_distance is not None and h.vector_similarity is not None for h in trace.vector_results)
    assert len(trace.bm25_results) > 0
    assert any(h.paper_id == brca_id for h in trace.bm25_results)
    assert all(h.bm25_score is not None and h.bm25_score > 0 for h in trace.bm25_results)
    assert trace.bm25_results[0].bm25_explanation is not None
    assert len(trace.rrf_results) >= len(trace.bm25_results)
    assert trace.reranked_results[0].paper_id == brca_id
    assert trace.reranked_results[0].rerank_score == pytest.approx(0.98)
    assert trace.reranked_results[0].metadata["paper_id"] == brca_id
    assert trace.reranked_results[0].metadata["title"] == "BRCA1 PARP Trial"

    # Latencies are measured and non-negative
    assert trace.latency.total_ms >= 0
    assert trace.latency.vector_ms >= 0
    assert trace.latency.bm25_ms >= 0
    assert trace.latency.rerank_ms >= 0

    # Persisted search history returns the trace newest-first
    history = await store.alist_rag_searches(limit=10)
    assert len(history) == 1
    assert history[0].search_id == trace.search_id

    # Overview includes documents, chunks with all metadata, database structure, BM25, latencies, searches
    overview = await store.abuild_rag_evals_overview()
    assert len(overview["documents"]) == 4
    brca_doc = next(d for d in overview["documents"] if d["paper_id"] == brca_id)
    assert brca_doc["vector_chunk_count"] >= 2  # profile + page chunk
    assert brca_doc["lexical_chunk_count"] == brca_doc["vector_chunk_count"]
    assert brca_doc["in_sync"] is True

    brca_chunks = [c for c in overview["chunks"] if c["paper_id"] == brca_id]
    assert len(brca_chunks) >= 2
    assert any(c["chunk_type"] == "profile" for c in brca_chunks)
    assert any(c["chunk_type"] == "page" for c in brca_chunks)
    for chunk in brca_chunks:
        assert chunk["vector_indexed"] is True
        assert chunk["vector_dimensions"] == DIMS
        assert chunk["lexical_indexed"] is True
        assert chunk["metadata"]["paper_id"] == brca_id
        assert chunk["metadata"]["title"] == "BRCA1 PARP Trial"
        assert chunk["bm25"] is not None
        assert chunk["bm25"]["doc_len"] > 0

    db_struct = overview["database_structure"]
    assert db_struct["vector_index"]["distance_function"] == "COSINE"
    assert db_struct["vector_index"]["dimensions"] == DIMS
    assert any(ns["prefix"] == "memory/papers/" and ns["item_count"] >= 8 for ns in db_struct["namespaces"])
    assert overview["search_latency_summary"]["total_searches"] == 1
    assert len(overview["recent_searches"]) == 1


def test_agent_and_bff_rag_evals_endpoints(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(
        tmp_path,
        embedder=DistractorBiasedEmbedder(),
        reranker=PromotingReranker(prefer="CRISPR"),
    )
    doc = parse_paper_bytes(
        b"CRISPR-Cas9 base editing achieved 92% efficiency in primary T cells.",
        filename="crispr.txt",
    )
    doc.metadata.title = "CRISPR Base Editing"
    doc.metadata.status = "processed"
    store.save(doc)

    # 1. Agent runtime endpoints
    agent_app = create_agent_app(
        settings=Settings(paper_store_backend="local", data_dir=str(tmp_path)),
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path),
    )
    agent_client = TestClient(agent_app)

    tok_res = agent_client.post(
        "/rag-evals/bm25/tokenize",
        json={"text": "CRISPR-Cas9 efficiency in cells"},
    )
    assert tok_res.status_code == 200
    tok_json = tok_res.json()
    assert "crispr-cas9" in tok_json["tokens"]
    assert "in" in tok_json["removed_stopwords"]
    assert any(m["term"] == "crispr" for m in tok_json["matched_terms"])

    search_res = agent_client.post(
        "/rag-evals/search",
        json={"query": "CRISPR-Cas9 base editing", "mode": "hybrid", "top_k": 5},
    )
    assert search_res.status_code == 200
    search_json = search_res.json()
    assert search_json["query"] == "CRISPR-Cas9 base editing"
    assert len(search_json["vector_results"]) >= 1
    assert len(search_json["bm25_results"]) >= 1
    assert len(search_json["reranked_results"]) >= 1

    ov_res = agent_client.get("/rag-evals/overview")
    assert ov_res.status_code == 200
    ov = ov_res.json()
    assert len(ov["documents"]) == 1
    assert len(ov["chunks"]) >= 2
    assert len(ov["recent_searches"]) == 1

    # 2. Edge BFF endpoints (with Bearer auth enforcement)
    bff_app = create_bff_app(
        aws_region="us-east-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/paper-qa",
        require_auth=True,
        agentcore_client=DummyAgentCoreClient(),
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path),
    )
    bff_client = TestClient(bff_app)

    assert bff_client.get("/api/rag-evals/overview").status_code == 401
    assert bff_client.get("/api/rag-evals/searches").status_code == 401
    assert bff_client.post("/api/rag-evals/search", json={"query": "CRISPR"}).status_code == 401
    assert bff_client.post("/api/rag-evals/bm25/tokenize", json={"text": "CRISPR"}).status_code == 401

    headers = {"Authorization": "Bearer test-jwt"}
    bff_ov = bff_client.get("/api/rag-evals/overview", headers=headers)
    assert bff_ov.status_code == 200
    assert len(bff_ov.json()["documents"]) == 1
    assert len(bff_ov.json()["chunks"]) >= 2

    bff_searches = bff_client.get("/api/rag-evals/searches", headers=headers)
    assert bff_searches.status_code == 200
    assert len(bff_searches.json()) == 1

    bff_run = bff_client.post(
        "/api/rag-evals/search",
        headers=headers,
        json={"query": "base editing", "mode": "keyword", "top_k": 3},
    )
    assert bff_run.status_code == 200
    assert bff_run.json()["mode"] == "keyword"
    assert len(bff_run.json()["bm25_results"]) >= 1

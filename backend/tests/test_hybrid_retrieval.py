"""Hybrid retrieval tests: BM25 keyword + DynamoDB vector search, merged by RRF and the reranker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from paper_core.bm25 import BM25Index, LexicalDocument, reciprocal_rank_fusion, tokenize
from paper_core.dynamodb_store import LEXICAL_VERSION_KEY, create_local_dynamodb_paper_store
from paper_core.parser import parse_paper_bytes

DIMS = 2048


class DistractorBiasedEmbedder:
    """Embedder whose vector space always prefers 'distractor' passages for any query.

    Simulates a dense model that misses exact-term matches (gene names, acronyms), which
    is precisely the failure mode BM25 compensates for in hybrid retrieval.
    """

    async def embed(self, text: str, purpose: str = "document") -> list[float]:
        vec = [0.0] * DIMS
        if purpose == "query" or "distractor" in text.lower():
            vec[0] = 1.0
        else:
            vec[1] = 1.0
        return vec


class RecordingReranker:
    """Reranker that records the merged pool and promotes documents containing ``prefer``."""

    def __init__(self, prefer: str) -> None:
        self.prefer = prefer
        self.calls: list[list[str]] = []

    async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
        self.calls.append(list(documents))
        order = sorted(
            range(len(documents)),
            key=lambda i: (self.prefer.lower() not in documents[i].lower(), i),
        )
        return [(i, 1.0 - rank * 0.1) for rank, i in enumerate(order[:top_n])]


async def _save(store: Any, text: str, title: str) -> str:
    doc = parse_paper_bytes(text.encode("utf-8"), filename=f"{title}.txt")
    doc.metadata.title = title
    await store.asave(doc)
    return doc.metadata.paper_id


def test_bm25_tokenizer_ranking_scoping_and_rrf() -> None:
    assert "covid-19" in tokenize("COVID-19 outcomes")
    assert {"covid", "19"} <= set(tokenize("COVID-19 outcomes"))
    assert "the" not in tokenize("the BRCA1 gene")

    docs = [
        LexicalDocument("k1", "BRCA1 mutations raise breast cancer risk", {"paper_id": "p1"}),
        LexicalDocument("k2", "Sleep improves memory consolidation", {"paper_id": "p2"}),
        LexicalDocument("k3", "BRCA1 BRCA1 repair pathways in ovarian tissue", {"paper_id": "p3"}),
    ]
    index = BM25Index(docs)
    hits = index.search("BRCA1 cancer", top_k=5)
    assert [d.key for d, _ in hits][:1] == ["k1"]
    assert {d.key for d, _ in hits} == {"k1", "k3"}
    assert all(score > 0 for _, score in hits)
    assert index.search("unrelated quantum chromodynamics") == []
    scoped = index.search("BRCA1", allowed_paper_ids={"p3"})
    assert [d.key for d, _ in scoped] == ["k3"]

    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert max(fused, key=fused.__getitem__) == "b"
    assert set(fused) == {"a", "b", "c"}


@pytest.mark.asyncio
async def test_hybrid_recovers_exact_term_hits_missed_by_vector_search(tmp_path: Path) -> None:
    embedder = DistractorBiasedEmbedder()
    hybrid = create_local_dynamodb_paper_store(
        tmp_path / "hybrid", embedder=embedder, rerank_candidates=2, bm25_candidates=2
    )
    vector_only = create_local_dynamodb_paper_store(
        tmp_path / "vector",
        embedder=embedder,
        rerank_candidates=2,
        bm25_candidates=2,
        retrieval_mode="vector",
    )
    for store in (hybrid, vector_only):
        target = await _save(store, "BRCA1 germline variants and PARP inhibitor response.", "BRCA1 Study")
        for i in range(4):
            await _save(store, f"Distractor passage number {i} about general oncology.", f"Distractor {i}")

    vector_hits = await vector_only.asearch_memory("BRCA1 PARP", max_search_results=3)
    assert all("BRCA1" not in h.content for h in vector_hits)

    hybrid_hits = await hybrid.asearch_memory("BRCA1 PARP", max_search_results=3)
    brca_hits = [h for h in hybrid_hits if "BRCA1" in h.content]
    assert brca_hits, "BM25 half of hybrid retrieval must surface the exact-term match"
    meta = brca_hits[0].metadata or {}
    assert "bm25" in meta["_retrieval_sources"]
    assert meta["_bm25_score"] > 0
    assert meta["_rrf_score"] > 0
    assert meta["paper_id"]
    # Keys are deduplicated across the two retrievers
    keys = [(h.metadata or {})["_key"] for h in hybrid_hits]
    assert len(keys) == len(set(keys))

    # BFF/UI search surfaces retrieval sources too
    ui = await hybrid.asearch_papers("BRCA1 PARP", max_results=3)
    assert any("bm25" in r["retrieval_sources"] for r in ui)
    assert target  # sanity


@pytest.mark.asyncio
async def test_reranker_merges_union_of_bm25_and_vector_candidates(tmp_path: Path) -> None:
    reranker = RecordingReranker(prefer="BRCA1")
    store = create_local_dynamodb_paper_store(
        tmp_path,
        embedder=DistractorBiasedEmbedder(),
        reranker=reranker,
        rerank_candidates=2,
        bm25_candidates=2,
    )
    await _save(store, "BRCA1 germline variants and PARP inhibitor response.", "BRCA1 Study")
    for i in range(3):
        await _save(store, f"Distractor passage number {i} about oncology.", f"Distractor {i}")

    hits = await store.asearch_memory("BRCA1 PARP", max_search_results=2)
    pool = reranker.calls[-1]
    # Merged pool contains both vector-only (distractor) and BM25 (BRCA1) candidates, no duplicates
    assert any("BRCA1" in d for d in pool)
    assert any("Distractor" in d for d in pool)
    assert len(pool) == len(set(pool))
    # Final order comes from the reranker
    assert "BRCA1" in hits[0].content
    assert (hits[0].metadata or {})["_rerank_score"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_bm25_cache_invalidation_backfill_delete_and_fail_open(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=DIMS)
    first = await _save(store, "Transformers use multi-head self-attention.", "Attention")
    assert await store.asearch_memory("self-attention", max_search_results=3)

    # New paper becomes BM25-searchable immediately (version marker invalidates cache)
    second = await _save(store, "Zebrafish fin regeneration depends on Wnt signaling.", "Zebrafish")
    hits = await store.asearch_memory("zebrafish Wnt", max_search_results=3)
    assert (hits[0].metadata or {})["paper_id"] == second
    assert "bm25" in (hits[0].metadata or {})["_retrieval_sources"]

    # Backfill: simulate a paper indexed before BM25 existed
    await store.catalog_storage.delete(store._lexical_key(first))
    await store.catalog_storage.write(LEXICAL_VERSION_KEY, b"legacy")
    assert await store.catalog_storage.read(store._lexical_key(first)) is None
    hits = await store.asearch_memory("multi-head self-attention", max_search_results=3)
    assert any("bm25" in (h.metadata or {})["_retrieval_sources"] for h in hits)
    assert await store.catalog_storage.read(store._lexical_key(first)) is not None

    # Delete removes lexical passages too
    assert await store.adelete(second) is True
    assert await store.catalog_storage.read(store._lexical_key(second)) is None
    hits = await store.asearch_memory("zebrafish Wnt", max_search_results=3)
    assert all((h.metadata or {}).get("paper_id") != second for h in hits)

    # BM25 failure falls back to vector results instead of breaking search
    async def broken(*_args: Any, **_kwargs: Any) -> list[Any]:
        raise RuntimeError("boom")

    store._lexical_search = broken  # type: ignore[method-assign]
    hits = await store.asearch_memory("self-attention", max_search_results=3)
    assert hits
    assert all((h.metadata or {})["_retrieval_sources"] == ["vector"] for h in hits)


def test_invalid_retrieval_mode_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        create_local_dynamodb_paper_store(tmp_path, retrieval_mode="keyword-only")

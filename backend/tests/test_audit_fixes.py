"""Regression tests for live production audit fixes: chunker, RAG evals, reranker, timeline, hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.loop.hooks import AgentLoopTracerPlugin, extract_session_state
from app.loop.working_memory import SharedWorkingMemory
from paper_core.chunker import (
    chunk_paper_document,
    clean_page_text,
    detect_section_heading,
    is_reference_section,
)
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from paper_core.timeline import _is_noisy_cloudwatch_line


def test_detect_section_heading_rejects_math_tables_gibberish_and_footnotes() -> None:
    # Real noisy labels observed in production chunks
    for noisy in [
        "Aaaa",
        "1 Data can be found at:",
        "A ≤",
        "∞> M}",
        "B −ˆB",
        "⩽L(I)",
        "A−1 =",
        "Table 1",
        "Table 2",
        "Figure 3",
        "MHSGD",
        "https://example.org/data",
    ]:
        assert detect_section_heading(noisy) is None, f"Should reject noisy heading: {noisy!r}"

    # Genuine headings still detected
    assert detect_section_heading("Abstract") == "Abstract"
    assert detect_section_heading("References") == "References"
    assert detect_section_heading("1 Introduction") == "1 Introduction"
    assert detect_section_heading("3.2 Experimental Setup") == "3.2 Experimental Setup"
    assert detect_section_heading("MATERIALS AND METHODS") == "Materials And Methods"
    assert detect_section_heading("## Results and Discussion") == "Results and Discussion"


def test_chunker_dehyphenates_flows_across_pages_drops_page_numbers_and_tags_refs() -> None:
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_audit",
            title="Postprandial Glucose Study",
            source_type="link",
            source_ref="https://arxiv.org/abs/0000.00001",
            content_type="application/pdf",
            page_count=3,
            char_count=600,
        ),
        pages=[
            PaperPage(
                page_number=1,
                text=(
                    "1 Introduction\n\n"
                    "Whey protein premeal reduces postpran-\ndial glucose spikes in adults with "
                    "type 2 diabetes across multiple randomized controlled trials. This sentence "
                    "continues smoothly across the page boundary"
                ),
            ),
            PaperPage(
                page_number=2,
                text=(
                    "44\n\n"
                    "and finishes cleanly on page two with detailed insulinemic measurements "
                    "and statistical confidence intervals.\n\n"
                    "References\n\n"
                    "[1] Smith et al. (2020) Prior nutrition study on dietary protein intake and "
                    "glycemic control in healthy volunteers."
                ),
            ),
            PaperPage(page_number=3, text="45"),
        ],
    )
    chunks = chunk_paper_document(doc, chunk_chars=1400, overlap_chars=100)
    assert len(chunks) >= 2
    # Hyphenated word merged cleanly
    assert "postprandial" in chunks[0].text
    assert "postpran-\ndial" not in chunks[0].text
    # Cross-page continuity (page 1 -> page 2 merged into first chunk)
    assert chunks[0].page_number == 1
    assert chunks[0].page_end == 2
    assert "Pages 1-2" in chunks[0].formatted_text
    assert chunks[0].is_reference is False
    # Page-3 bare "45" dropped
    assert all(c.text.strip() != "45" for c in chunks)
    # References section tagged
    ref_chunks = [c for c in chunks if c.is_reference]
    assert len(ref_chunks) == 1
    assert is_reference_section(ref_chunks[0].section)
    assert clean_page_text("foo-\nbar\n44\nbaz") == "foobar\nbaz"


class _ExplodingReranker:
    model_id = "broken/reranker"

    def __init__(self) -> None:
        self.calls = 0

    async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
        self.calls += 1
        raise RuntimeError("OpenRouter 503 Service Unavailable")


@pytest.mark.asyncio
async def test_rag_overview_lazy_chunks_and_reranker_fail_open(tmp_path: Path) -> None:
    embedder = LocalHashEmbedder(dimensions=16)
    reranker = _ExplodingReranker()
    store = create_local_dynamodb_paper_store(
        tmp_path,
        embedder=embedder,
        reranker=reranker,
    )
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_rag",
            title="RAG-Sequence vs RAG-Token",
            source_type="link",
            source_ref="https://arxiv.org/abs/2005.11401",
            content_type="application/pdf",
            page_count=1,
            char_count=300,
        ),
        pages=[
            PaperPage(
                page_number=1,
                text=(
                    "Methods\n\n"
                    "RAG-Sequence uses the same retrieved document to generate the complete "
                    "sequence, whereas RAG-Token can draw a different latent document per token."
                ),
            )
        ],
    )
    await store.asave(doc)

    # 1. Lazy overview (include_chunks=False) still reports total_chunks and skips chunk payload
    fast_ov = await store.abuild_rag_evals_overview(include_chunks=False, search_limit=5)
    assert fast_ov["chunks"] == []
    assert fast_ov["total_chunks"] >= 2
    assert fast_ov["documents"][0]["vector_chunk_count"] >= 2

    # 2. Full overview with chunk_limit caps returned chunks cleanly
    capped_ov = await store.abuild_rag_evals_overview(include_chunks=True, chunk_limit=1)
    assert len(capped_ov["chunks"]) == 1
    assert capped_ov["chunks_truncated"] is True

    # 3. Keyword mode skips reranker without even calling it
    kw_entries, kw_trace = await store.asearch_memory_with_trace(
        "RAG-Sequence vs RAG-Token",
        max_search_results=5,
        mode="keyword",
        record_trace=False,
    )
    assert len(kw_entries) >= 1
    assert kw_trace.reranker_used is False
    assert reranker.calls == 0

    # 4. Semantic & hybrid searches fail open gracefully when reranker raises RuntimeError
    for mode in ("semantic", "hybrid"):
        entries, trace = await store.asearch_memory_with_trace(
            "RAG-Sequence vs RAG-Token",
            max_search_results=5,
            mode=mode,
            record_trace=False,
        )
        assert len(entries) >= 1
        assert trace.reranker_used is False
    assert reranker.calls == 2


def test_timeline_filters_noisy_cloudwatch_lines() -> None:
    assert _is_noisy_cloudwatch_line("WARNING  No CORE API key provided. Searches may   core.py:40")
    assert _is_noisy_cloudwatch_line("be rate-limited or return limited")
    assert _is_noisy_cloudwatch_line("results.")
    assert _is_noisy_cloudwatch_line("2026-12-13 INFO: [agent] httpx2: HTTP Request: POST https://...")
    assert _is_noisy_cloudwatch_line('"GET /api/traces?limit=30 HTTP/1.1" 200 OK')
    assert not _is_noisy_cloudwatch_line("2026-12-13 INFO: [agent] app.agent: invocation_start action=ask")


def test_hooks_compact_session_state_and_tool_call_previews() -> None:
    class _DummyAgent:
        state = None
        messages: list[Any] = []
        conversation_manager = None

    inv_state = {
        "user_id": "u1",
        "messages": [{"role": "user", "content": [{"text": "x" * 5000}]}] * 10,
        "tool_config": {"tools": [{"toolSpec": {"name": "read_paper", "inputSchema": {"huge": "y" * 5000}}}]},
        "system_prompt": "z" * 5000,
        "working_memory": object(),
    }
    snap = extract_session_state(_DummyAgent(), inv_state)
    ctx = snap["invocation_context"]
    assert "messages" not in ctx
    assert "tool_config" not in ctx
    assert "system_prompt" not in ctx
    assert ctx["messages_summary"]["count"] == 10
    assert ctx["tool_config_summary"] == {"tool_count": 1, "tool_names": ["read_paper"]}

    # Verify tool input & result preview helpers
    wm = SharedWorkingMemory()
    plugin = AgentLoopTracerPlugin(agent_name="paper_agent", default_working_memory=wm)
    summarized_in = plugin._summarize_tool_input({"paper_id": "p1", "pages": "1-3", "long": "a" * 300})
    assert summarized_in is not None
    assert summarized_in["paper_id"] == "p1"
    assert str(summarized_in["long"]).endswith("...")
    summarized_out = plugin._summarize_tool_result({"content": [{"text": "Returned 4 matching papers."}]})
    assert summarized_out == "Returned 4 matching papers."


def test_chunker_handles_pymupdf_single_newlines_and_ignores_title_and_table_hashes() -> None:
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_lora",
            title="LoRA: Low-Rank Adaptation of Large Language Models",
            source_type="link",
            source_ref="https://arxiv.org/abs/2106.09685",
            content_type="application/pdf",
            page_count=2,
            char_count=900,
        ),
        pages=[
            PaperPage(
                page_number=1,
                text=(
                    "LORA: LOW-RANK ADAPTATION OF LARGE LAN-\n"
                    "GUAGE MODELS\n"
                    "Edward Hu\n"
                    "ABSTRACT\n"
                    "We propose Low-Rank Adaptation (LoRA), which freezes pretrained weights and "
                    "injects trainable rank decomposition matrices into each Transformer layer.\n"
                    "1 INTRODUCTION\n"
                    "Fine-tuning GPT-3 175B with Adam requires massive memory, whereas LoRA reduces "
                    "trainable parameters by 10,000 times and GPU memory by 3 times.\n"
                    "# Epochs\n"
                    "Training ran for 5 epochs with AdamW."
                ),
            ),
            PaperPage(
                page_number=2,
                text=(
                    "REFERENCES\n"
                    "[1] Brown et al. Language Models are Few-Shot Learners. NeurIPS 2020. "
                    "Scaling autoregressive language models to 175 billion parameters."
                ),
            ),
        ],
    )
    chunks = chunk_paper_document(doc, chunk_chars=1400, overlap_chars=100)
    sections = [c.section for c in chunks]
    assert all("Low-Rank Adaptation" not in s for s in sections)
    assert all(s != "Epochs" for s in sections)
    assert any(s == "References" and c.is_reference for c, s in zip(chunks, sections, strict=True))


def test_fact_extractor_excerpt_skips_appendix_fixes_year_causation_and_glossary() -> None:
    from app.agents.fact_extractor import (
        _build_paper_excerpt,
        _coerce_candidate_facts,
        _infer_publication_year,
    )

    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_rag2",
            title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            source_type="link",
            source_ref="https://arxiv.org/abs/2005.11401",
            content_type="application/pdf",
            page_count=6,
            char_count=3000,
        ),
        pages=[
            PaperPage(page_number=1, text="arXiv:2005.11401v4 [cs.CL] 12 Apr 2021\nAbstract\nRAG models combine dense retrieval with seq2seq generation."),
            PaperPage(page_number=2, text="1 Introduction\nLarge language models store factual knowledge in parameters."),
            PaperPage(page_number=3, text="2 Methods\nRAG-Sequence and RAG-Token marginalize over retrieved documents."),
            PaperPage(page_number=4, text="4 Experiments\nTable 1: Open-Domain QA Results. RAG-Sequence achieves 44.5 exact match on Natural Questions and 56.8 on TriviaQA."),
            PaperPage(page_number=5, text="References\n[1] Karpukhin et al. Dense Passage Retrieval for Open-Domain QA, 2020. Results table comparison."),
            PaperPage(page_number=6, text="Appendix A\nTable 9: Minor hyperparameter sensitivity results and findings."),
        ],
    )
    # Year should resolve to 2020 from arXiv ID (not 2021 from v4 revision stamp)
    assert _infer_publication_year(doc) == 2020

    # Excerpt must include Page 4 (Table 1 Results) and exclude Page 5 (References) and Page 6 (Appendix)
    excerpt = _build_paper_excerpt(doc, max_chars=20_000)
    assert "[Page 4]" in excerpt
    assert "[Page 5]" not in excerpt
    assert "[Page 6]" not in excerpt

    # Coercion must force proves_causation=False on benchmark_simulation and parse plain_description + glossary
    facts = _coerce_candidate_facts(
        doc,
        [
            {
                "framing": "In a benchmark evaluation on Natural Questions,",
                "claim_text": "In a benchmark evaluation on Natural Questions, RAG-Sequence achieved 44.5 exact match.",
                "highlight_phrase": "RAG-Sequence achieved 44.5 exact match",
                "plain_description": "This means retrieving relevant Wikipedia passages before generating an answer nearly doubles factual accuracy on open-ended trivia questions.",
                "glossary": [
                    {"term": "Exact Match (EM)", "plain_meaning": "Percentage of answers that match the ground-truth string word-for-word."}
                ],
                "study_design": "benchmark_simulation",
                "proves_causation": True,
                "citation_pages": [4],
                "topics": ["RAG"],
            }
        ],
    )
    assert len(facts) == 1
    assert facts[0].proves_causation is False
    assert "Wikipedia passages" in facts[0].plain_description
    glossary_terms = [g.term for g in facts[0].glossary]
    assert "Benchmark evaluation" in glossary_terms
    assert "Exact Match (EM)" in glossary_terms
    assert facts[0].supporting_paper_ids == ["p_rag2"]


@pytest.mark.asyncio
async def test_verified_facts_embedded_into_hybrid_rag_and_compact_overview(tmp_path: Path) -> None:
    from paper_core.feed import FactGlossaryTerm, PaperFact

    store = create_local_dynamodb_paper_store(
        tmp_path,
        embedder=LocalHashEmbedder(dimensions=16),
    )
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_whey",
            title="Whey Protein Premeal Meta-Analysis",
            source_type="link",
            source_ref="https://example.org/whey.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=300,
        ),
        pages=[
            PaperPage(
                page_number=1,
                text="Results\nWhey protein premeals lowered peak postprandial glucose by 1.4 mmol/L across 16 crossover trials.",
            )
        ],
    )
    await store.asave(doc)

    active_fact = PaperFact(
        paper_id="p_whey",
        paper_title="Whey Protein Premeal Meta-Analysis",
        claim_text="In a meta-analysis of 16 randomized crossover trials, whey protein premeals lowered peak postprandial glucose by 1.4 mmol/L.",
        plain_description="Drinking whey protein before a carbohydrate meal blunts the blood-sugar spike.",
        glossary=[FactGlossaryTerm(term="Postprandial", plain_meaning="Occurring after a meal.")],
        citation_short="SMEDEGAARD ET AL., AJCN, 2023",
        study_design="meta_analysis",
        evidence_rating=5,
        proves_causation=True,
        verification_status="verified",
        fact_status="active",
        topics=["Nutrition", "Blood Sugar"],
    ).ensure_defaults()
    superseded_fact = PaperFact(
        paper_id="p_whey",
        paper_title="Whey Protein Premeal Meta-Analysis",
        claim_text="Outdated superseded claim about whey protein.",
        verification_status="verified",
        fact_status="superseded",
    ).ensure_defaults()

    indexed = await store.aindex_facts_for_paper("p_whey", [active_fact, superseded_fact])
    assert indexed == 1  # superseded fact excluded from embedding

    hits, trace = await store.asearch_memory_with_trace(
        "whey protein premeal postprandial glucose 1.4 mmol/L",
        max_search_results=5,
        mode="hybrid",
        record_trace=True,
    )
    assert any((h.metadata or {}).get("chunk_type") == "verified_fact" for h in hits)

    # Fast memkeys overview (include_chunks=False, compact_searches=True)
    ov = await store.abuild_rag_evals_overview(
        include_chunks=False,
        search_limit=5,
        compact_searches=True,
    )
    assert ov["chunks"] == []
    assert ov["total_chunks"] >= 3  # profile + page + verified_fact
    assert ov["documents"][0]["vector_chunk_count"] >= 3


def test_fact_glossary_and_outcome_meaning_enrichment() -> None:
    from paper_core.feed import PaperFact

    fact = PaperFact(
        paper_id="p_whey_rct",
        paper_title="Whey Protein Preload Trial",
        framing="In a randomized crossover trial of 48 adults,",
        claim_text=(
            "In a randomized crossover trial of 48 adults, a whey protein preload "
            "reduced post-meal glucose peak by 25 mg/dL."
        ),
        study_design="causal_experiment",
    ).ensure_defaults()

    terms_by_name = {entry.term: entry.plain_meaning for entry in fact.glossary}
    assert "Randomized crossover trial" in terms_by_name
    assert "own control" in terms_by_name["Randomized crossover trial"].lower()
    assert "Post-meal glucose peak" in terms_by_name
    assert "blood sugar" in terms_by_name["Post-meal glucose peak"].lower()
    assert fact.plain_description
    assert "blood sugar rises more gradually" in fact.plain_description.lower()


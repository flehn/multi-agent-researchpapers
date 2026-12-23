"""Tests for switchable main models, verified PaperFacts, glossary/RAG indexing, user interests, and Knowledge Feed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from app.agents.decisions import ClaimVerificationItem, ClaimVerificationSummary
from app.agents.fact_extractor import (
    DEFAULT_PAPER_EXCERPT_MAX_CHARS,
    FACT_EXTRACTION_SYSTEM_PROMPT,
    _build_paper_excerpt,
    _coerce_candidate_facts,
    _infer_publication_year,
    extract_and_verify_paper_facts,
    synthesize_cross_paper_facts,
)
from app.agents.fact_matching import RelatedEvidence
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app as create_agent_app
from conftest import load_bff_create_app
from fastapi.testclient import TestClient
from paper_core.auth import AuthenticatedUser
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder
from paper_core.feed import (
    FactGlossaryTerm,
    LocalFactStore,
    LocalInterestStore,
    PaperFact,
    UserInterestProfile,
    extract_topics_from_chat_turn,
    extract_topics_from_paper,
    format_short_citation,
    rank_feed_facts,
)
from paper_core.models import (
    AVAILABLE_MAIN_MODELS,
    DEFAULT_MAIN_MODEL_ID,
    GEMINI_NEON_MODEL_ID,
    NEMOTRON_SUPER_VL_MODEL_ID,
    NEMOTRON_ULTRA_MODEL_ID,
    PaperAnalysis,
    PaperDocument,
    PaperMetadata,
    PaperPage,
    normalize_selectable_model_id,
)

create_bff_app = load_bff_create_app()


class _FakeDecisionVerifier:
    def __init__(self, reject_substring: str = "HALLUCINATED") -> None:
        self.reject_substring = reject_substring
        self.calls: list[list[str]] = []

    async def gate_ingestion(self, **_kwargs: Any) -> None:
        return None

    async def route_and_select_papers(self, **_kwargs: Any) -> None:
        return None

    async def verify_answer_claims(
        self, *, answer: str, evidence_docs: list[dict[str, Any]]
    ) -> ClaimVerificationSummary | None:
        return await self.verify_claims_list(
            claims=[ln.strip() for ln in answer.splitlines() if ln.strip()],
            evidence_docs=evidence_docs,
        )

    async def verify_claims_list(
        self, *, claims: list[str], evidence_docs: list[dict[str, Any]]
    ) -> ClaimVerificationSummary | None:
        self.calls.append(list(claims))
        items = [
            ClaimVerificationItem(
                claim=c,
                supported_probability=0.12 if self.reject_substring.lower() in c.lower() else 0.94,
                confidence=0.93,
                verdict="unsupported" if self.reject_substring.lower() in c.lower() else "supported",
            )
            for c in claims
        ]
        return ClaimVerificationSummary(
            claims=items,
            paper_ids=[str(d.get("paper_id") or "") for d in evidence_docs],
            latency_ms=42,
            model_id="gemini-decision-1",
        )


def _sample_nutrition_doc(paper_id: str = "nutr-001", user_id: str = "user-a") -> PaperDocument:
    meta = PaperMetadata(
        paper_id=paper_id,
        title="Protein Preload Before Meals and Postprandial Blood Sugar",
        source_type="link",
        source_ref="https://example.org/khalil-2023.pdf",
        content_type="application/pdf",
        page_count=10,
        char_count=4500,
        added_by_user_ids=[user_id],
        status="processed",
        analysis=PaperAnalysis(
            title="Protein Preload Before Meals and Postprandial Blood Sugar",
            authors=["Khalil M", "Smith R", "Patel A"],
            journal="Am J Clin Nutr",
            publication_year=2023,
            summary="Meta-analysis of randomized crossover trials showing whey protein preload blunts glucose spikes.",
            key_findings=[
                "A protein powder preload before meals reduced post-meal blood sugar peak by 25 mg/dL on average.",
                "Consuming 15-30g whey protein before carbohydrates slowed gastric emptying and increased GLP-1 by 40%.",
            ],
            topics=["Nutrition", "Blood Sugar", "Protein"],
            study_type="meta-analysis of randomized crossover trials",
            sample_size="n = 310 across 12 crossover trials",
        ),
    )
    pages = [
        PaperPage(
            page_number=1,
            text=(
                "Khalil et al., Am J Clin Nutr 2023. In a meta-analysis of 12 randomized crossover "
                "trials (n=310), a protein powder preload before meals reduced post-meal blood "
                "sugar peak by 25 mg/dL (p < 0.001) and increased GLP-1 secretion by 40%."
            ),
        )
    ]
    return PaperDocument(metadata=meta, pages=pages)


def test_selectable_model_normalization_and_provider_routing() -> None:
    cfg = Settings()
    assert cfg.model_provider == "openrouter"
    assert cfg.active_model_id == DEFAULT_MAIN_MODEL_ID == "meta/muse-ember-1.1"
    assert NEMOTRON_SUPER_VL_MODEL_ID == NEMOTRON_ULTRA_MODEL_ID == "nvidia/nemotron-3.5-super-vl"
    assert [m.id for m in AVAILABLE_MAIN_MODELS] == [
        DEFAULT_MAIN_MODEL_ID,
        NEMOTRON_SUPER_VL_MODEL_ID,
        GEMINI_NEON_MODEL_ID,
    ]
    assert normalize_selectable_model_id(None) is None
    assert normalize_selectable_model_id("meta/muse-ember-1.1:free") == "meta/muse-ember-1.1"
    assert normalize_selectable_model_id("https://openrouter.ai/meta/muse-ember-1.1:free") == "meta/muse-ember-1.1"
    assert normalize_selectable_model_id("nvidia/nemotron-3.5-super-vl") == "nvidia/nemotron-3.5-super-vl"
    assert normalize_selectable_model_id("nvidia/nemotron-3.5-super-vl:free") == "nvidia/nemotron-3.5-super-vl"
    assert normalize_selectable_model_id("nvidia/nemotron-3-ultra-550b-a55b") == "nvidia/nemotron-3.5-super-vl"
    assert normalize_selectable_model_id("https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free") == "nvidia/nemotron-3.5-super-vl"
    assert normalize_selectable_model_id("gemini-4-neon") == GEMINI_NEON_MODEL_ID
    with pytest.raises(ValueError, match="Unsupported model_id"):
        normalize_selectable_model_id("openai/gpt-99-unlisted")

    # Retired :free env/config overrides automatically canonicalize to the paid slug
    legacy_cfg = Settings(
        openrouter_model_id="meta/muse-ember-1.1:free",
        download_agent_model_id="meta/muse-ember-1.1:free",
        reference_crawler_model_id="meta/muse-ember-1.1:free",
    )
    assert legacy_cfg.openrouter_model_id == "meta/muse-ember-1.1"
    assert legacy_cfg.download_agent_model_id == "meta/muse-ember-1.1"
    assert legacy_cfg.reference_crawler_model_id == "meta/muse-ember-1.1"

    factory = ModelProviderFactory(cfg)
    assert factory.resolve_effective_model() == ("openrouter", DEFAULT_MAIN_MODEL_ID)
    assert factory.resolve_effective_model(model_id_override="meta/muse-ember-1.1:free") == (
        "openrouter",
        "meta/muse-ember-1.1",
    )
    assert factory.resolve_effective_model(
        model_id_override="nvidia/nemotron-3-ultra-550b-a55b:free"
    ) == ("openrouter", "nvidia/nemotron-3.5-super-vl")
    assert factory.supports_inline_pdf_blocks() is False
    assert factory.resolve_effective_model(model_id_override=GEMINI_NEON_MODEL_ID) == ("gemini", GEMINI_NEON_MODEL_ID)
    assert factory.supports_inline_pdf_blocks(GEMINI_NEON_MODEL_ID) is True


def test_fact_excerpt_year_causation_glossary_and_topic_extraction() -> None:
    doc = _sample_nutrition_doc()
    assert format_short_citation(
        authors=doc.metadata.analysis.authors if doc.metadata.analysis else [],
        journal="Am J Clin Nutr",
        publication_year=2023,
    ) == "KHALIL ET AL., AM J CLIN NUTR, 2023"
    assert {"Nutrition", "Blood Sugar"} <= set(extract_topics_from_paper(doc.metadata))
    assert {"Nutrition", "Sleep"} <= set(
        extract_topics_from_chat_turn("How does protein affect blood sugar and sleep?", cited_papers=[doc.metadata])
    )

    # ArXiv year inference, excerpt skipping References/Appendix, benchmark causation guard, glossary enrichment
    rag_doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_rag2",
            title="Retrieval-Augmented Generation",
            source_type="link",
            source_ref="https://arxiv.org/abs/2005.11401",
            content_type="application/pdf",
            page_count=6,
            char_count=3000,
        ),
        pages=[
            PaperPage(page_number=1, text="arXiv:2005.11401v4 [cs.CL] 12 Apr 2021\nAbstract\nRAG models."),
            PaperPage(page_number=4, text="4 Experiments\nTable 1: RAG-Sequence achieves 44.5 exact match on Natural Questions."),
            PaperPage(page_number=5, text="References\n[1] Karpukhin et al. 2020."),
            PaperPage(page_number=6, text="Appendix A\nTable 9: Minor hyperparameter sensitivity."),
        ],
    )
    assert _infer_publication_year(rag_doc) == 2020
    excerpt = _build_paper_excerpt(rag_doc, max_chars=20_000)
    assert "[Page 4]" in excerpt and "[Page 5]" not in excerpt and "[Page 6]" not in excerpt

    coerced = _coerce_candidate_facts(
        rag_doc,
        [
            {
                "framing": "In a benchmark evaluation on Natural Questions,",
                "claim_text": "In a benchmark evaluation on Natural Questions, RAG-Sequence achieved 44.5 exact match.",
                "highlight_phrase": "RAG-Sequence achieved 44.5 exact match",
                "plain_description": "Retrieving Wikipedia passages before answering nearly doubles trivia accuracy.",
                "glossary": [{"term": "Exact Match (EM)", "plain_meaning": "Percentage of word-for-word exact answers."}],
                "study_design": "benchmark_simulation",
                "proves_causation": True,
                "citation_pages": [4],
                "topics": ["RAG"],
            }
        ],
    )
    assert len(coerced) == 1 and coerced[0].proves_causation is False
    assert {"Benchmark evaluation", "Exact Match (EM)"} <= {g.term for g in coerced[0].glossary}

    # Automatic glossary + plain-English outcome enrichment
    enriched = PaperFact(
        paper_id="p_whey_rct",
        paper_title="Whey Protein Preload Trial",
        framing="In a randomized crossover trial of 48 adults,",
        claim_text="In a randomized crossover trial of 48 adults, a whey protein preload reduced post-meal glucose peak by 25 mg/dL.",
        study_design="causal_experiment",
    ).ensure_defaults()
    terms = {g.term: g.plain_meaning for g in enriched.glossary}
    assert "Randomized crossover trial" in terms and "Post-meal glucose peak" in terms
    assert "blood sugar" in enriched.plain_description.lower()


@pytest.mark.asyncio
async def test_fact_extraction_verification_backfill_and_hybrid_rag_indexing(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local")
    store = create_local_dynamodb_paper_store(tmp_path, embedder=LocalHashEmbedder(dimensions=16))
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    verifier = _FakeDecisionVerifier()

    doc = _sample_nutrition_doc()
    await store.asave(doc)

    extracted = await extract_and_verify_paper_facts(
        doc, settings=cfg, model_factory=ModelProviderFactory(cfg), decision_service=verifier, use_llm=False
    )
    assert 2 <= len(extracted) <= 5
    assert all(
        f.verification_status == "verified"
        and f.domains == ["other"]
        and f.visual_theme == "editorial"
        for f in extracted
    )
    assert verifier.calls

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        decision_service=verifier,
        paper_search_mcp_client=None,
    )
    first = await system.backfill_facts(use_llm=False)
    assert first.papers_processed == 1 and first.facts_verified == first.facts_created >= 2
    second = await system.backfill_facts(use_llm=False)
    assert second.papers_processed == 0 and second.papers_skipped_existing == 1

    # Verified active facts are embedded into hybrid RAG; superseded facts are excluded
    active_fact = PaperFact(
        paper_id=doc.metadata.paper_id,
        paper_title=doc.metadata.title,
        claim_text="Whey protein premeals lowered peak postprandial glucose by 1.4 mmol/L across 16 crossover trials.",
        glossary=[FactGlossaryTerm(term="Postprandial", plain_meaning="After a meal.")],
        verification_status="verified",
        fact_status="active",
    ).ensure_defaults()
    superseded = PaperFact(
        paper_id=doc.metadata.paper_id,
        paper_title=doc.metadata.title,
        claim_text="Outdated superseded claim.",
        verification_status="verified",
        fact_status="superseded",
    ).ensure_defaults()
    assert await store.aindex_facts_for_paper(doc.metadata.paper_id, [active_fact, superseded]) == 1

    hits, _ = await store.asearch_memory_with_trace(
        "whey protein premeal postprandial glucose 1.4 mmol/L", max_search_results=5, mode="hybrid", record_trace=True
    )
    assert any((h.metadata or {}).get("chunk_type") == "verified_fact" for h in hits)
    ov = await store.abuild_rag_evals_overview(include_chunks=False, search_limit=5, compact_searches=True)
    assert ov["chunks"] == [] and ov["total_chunks"] >= 3


def test_user_interest_isolation_and_feed_ranking(tmp_path: Path) -> None:
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)

    nutr = PaperFact(
        fact_id="f-nutr",
        created_at_ms=1000,
        paper_id="p-nutr",
        paper_title="Protein Preload",
        claim_text="Whey protein reduced blood sugar peak by 25 mg/dL.",
        study_design="meta_analysis",
        evidence_rating=5,
        proves_causation=True,
        topics=["Nutrition", "Blood Sugar"],
        domains=["nutrition"],
        verification_status="verified",
        verification_probability=0.95,
    )
    ai = PaperFact(
        fact_id="f-ai",
        created_at_ms=2000,
        paper_id="p-ai",
        paper_title="Sparse Attention",
        claim_text="Sparse attention reduced inference latency by 42%.",
        study_design="benchmark_simulation",
        evidence_rating=4,
        topics=["Large Language Models", "AI"],
        domains=["ai"],
        verification_status="verified",
        verification_probability=0.91,
    )
    rejected = PaperFact(
        fact_id="f-bad",
        paper_id="p-nutr",
        paper_title="Protein Preload",
        claim_text="Hallucinated claim.",
        topics=["Nutrition"],
        domains=["nutrition"],
        verification_status="rejected",
        verification_probability=0.1,
    )
    fact_store.save_facts_for_paper("p-nutr", [nutr, rejected])
    fact_store.save_facts_for_paper("p-ai", [ai])

    prof_a = interest_store.add_explicit_interest("user-a", "Nutrition", pinned=True)
    prof_b = interest_store.add_explicit_interest("user-b", "Large Language Models", pinned=True)
    all_facts = fact_store.list_facts()

    ranked_a = rank_feed_facts(all_facts, prof_a)
    ranked_b = rank_feed_facts(all_facts, prof_b)
    assert all(c.fact_id != "f-bad" for c in ranked_a)
    for timeline in (ranked_a, ranked_b):
        assert [c.fact_id for c in timeline] == ["f-ai", "f-nutr"]
        assert [c.category for c in timeline] == ["ai", "health"]
    assert ranked_a[1].relevance_score > ranked_b[1].relevance_score
    assert ranked_b[0].relevance_score > ranked_a[0].relevance_score

    prof_a = interest_store.record_fact_feedback("user-a", ai, "dismiss")
    prof_a = interest_store.record_fact_feedback("user-a", nutr, "save")
    after = rank_feed_facts(all_facts, prof_a)
    assert [c.fact_id for c in after] == ["f-nutr"] and after[0].saved is True


def test_feed_groups_saved_search_and_stable_timestamp_ties(tmp_path: Path) -> None:
    facts = [
        PaperFact(
            fact_id=f"f-{idx}",
            paper_id="paper",
            paper_title="Study",
            topics=[topic],
            domains=[domain],
            claim_text="Shared finding",
            verification_status="verified",
            created_at_ms=1000,
        )
        for idx, (topic, domain) in enumerate(
            [
                ("Medicine", "medicine"),
                ("Psychology", "psychology"),
                ("Brain", "neuroscience"),
                ("Physics", "physics"),
                ("AI", "ai"),
                ("Nutrition", "nutrition"),
            ]
        )
    ]
    profile = LocalInterestStore(tmp_path).get_profile("reader")
    profile.saved_fact_ids = ["f-0", "f-1", "f-2"]
    for group, expected in {
        "health": ["f-5", "f-1", "f-0"],
        "ai": ["f-4"],
        "neuroscience": ["f-2"],
        "others": ["f-3"],
    }.items():
        cards = rank_feed_facts(facts, profile, category=group)
        assert [card.fact_id for card in cards] == expected
        assert all(card.category == group for card in cards)
    cards = rank_feed_facts(facts, profile, category="health", saved_only=True, query="shared")
    assert [card.fact_id for card in cards] == ["f-1", "f-0"]
    assert [card.fact_id for card in rank_feed_facts(facts, profile, domain="nutrition")] == ["f-5"]


def test_agent_and_bff_feed_interests_and_model_switch_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _fake_extract_llm(*args: Any, **kwargs: Any) -> tuple[None, list[dict[str, Any]]]:
        return None, [
            {"claim_text": "Whey protein before a meal lowered peak blood sugar in 48 adults."},
            {"claim_text": "Stomach emptying was slower after whey protein in the same adults."},
        ]

    monkeypatch.setattr("app.agents.fact_extractor._call_llm_for_analysis_and_facts", _fake_extract_llm)
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local")
    store = create_local_dynamodb_paper_store(tmp_path)
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    verifier = _FakeDecisionVerifier()
    store.save(_sample_nutrition_doc())

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        decision_service=verifier,
        paper_search_mcp_client=None,
    )
    agent_client = TestClient(
        create_agent_app(
            settings=cfg, paper_store=store, fact_store=fact_store, interest_store=interest_store, agent_system=system
        )
    )

    cfg_resp = agent_client.get("/config").json()["model_and_agent"]
    assert cfg_resp["active_model_id"] == DEFAULT_MAIN_MODEL_ID and len(cfg_resp["available_models"]) == 3
    assert agent_client.post("/invocations", json={"prompt": "Hi", "model_id": "bad/model"}).status_code == 400

    bf = agent_client.post("/feed/backfill", json={"limit": 10})
    assert bf.status_code == 200 and bf.json()["facts_verified"] >= 2

    add_res = agent_client.post("/interests", json={"label": "Nutrition", "pinned": True})
    assert add_res.status_code == 200 and any(i["slug"] == "nutrition" for i in add_res.json()["interests"])
    patch_res = agent_client.patch("/interests/nutrition", json={"pinned": False})
    assert patch_res.status_code == 200 and any(
        i["slug"] == "nutrition" and not i["pinned"] for i in patch_res.json()["interests"]
    )
    del_res = agent_client.delete("/interests/nutrition")
    assert del_res.status_code == 200 and all(i["slug"] != "nutrition" for i in del_res.json()["interests"])
    assert agent_client.post("/interests", json={"label": "Nutrition", "pinned": True}).status_code == 200

    feed_data = agent_client.get("/feed").json()
    assert feed_data["total_verified_facts"] >= 2 and feed_data["papers_needing_backfill"] == 0
    assert feed_data["available_domains"] == [{"slug": "other", "label": "Other", "count": feed_data["total_verified_facts"]}]
    assert agent_client.get("/feed?domain=other").json()["items"][0]["domains"] == ["other"]
    assert agent_client.get("/feed?domain=ai").json()["items"] == []
    first_id = feed_data["items"][0]["fact_id"]
    assert first_id in agent_client.post(f"/feed/{first_id}/feedback", json={"action": "save"}).json()["saved_fact_ids"]

    # BFF model_id normalization & forwarding + feed/backfill endpoints
    captured_payloads: list[dict[str, Any]] = []

    class _FakeAgentCoreClient:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            captured_payloads.append(body)
            if body.get("action") == "backfill_facts":
                return {
                    "response": json.dumps(
                        {
                            "response": "Backfilled",
                            "backfill": {
                                "papers_scanned": 1,
                                "papers_processed": 1,
                                "papers_skipped_existing": 0,
                                "facts_created": 3,
                                "facts_verified": 3,
                                "facts_rejected": 0,
                                "errors": [],
                            },
                        }
                    ).encode()
                }
            return {
                "response": json.dumps(
                    {"response": "ok", "session_id": body["session_id"], "model_id": body.get("model_id") or DEFAULT_MAIN_MODEL_ID, "timestamp_ms": 1}
                ).encode()
            }

    class _StubVerifier:
        verifies_cryptographically = False

        def authenticate(self, _header: str | None) -> AuthenticatedUser:
            return AuthenticatedUser(user_id="user-bff-1", email="u@example.com")

    bff_client = TestClient(
        create_bff_app(
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
            require_auth=False,
            jwt_verifier=_StubVerifier(),  # type: ignore[arg-type]
            agentcore_client=_FakeAgentCoreClient(),
            paper_store=store,
            fact_store=fact_store,
            interest_store=interest_store,
        )
    )
    assert bff_client.get("/api/config").json()["model_and_agent"]["active_model_id"] == DEFAULT_MAIN_MODEL_ID
    inv = bff_client.post(
        "/api/invocations",
        json={"prompt": "Summarize", "model_id": "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free"},
    )
    assert inv.status_code == 200 and captured_payloads[-1]["model_id"] == NEMOTRON_ULTRA_MODEL_ID
    # One paper gives one card, which says how many more facts it has.
    [card] = bff_client.get("/api/feed").json()["items"]
    assert card["related_count"] >= 1
    assert bff_client.post("/api/feed/backfill", json={"limit": 5}).json()["facts_verified"] == 3


def test_bff_public_feed_access_and_protected_routes(tmp_path: Path) -> None:
    from fastapi import HTTPException

    store = create_local_dynamodb_paper_store(tmp_path)
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)

    doc = _sample_nutrition_doc()
    store.save(doc)
    fact_store.save_facts_for_paper(
        doc.metadata.paper_id,
        [
            PaperFact(
                fact_id="f-public-1",
                paper_id=doc.metadata.paper_id,
                paper_title=doc.metadata.title,
                framing="In a randomized crossover trial of 48 adults,",
                claim_text=(
                    "In a randomized crossover trial of 48 adults, a whey protein preload "
                    "reduced post-meal glucose peak by 25 mg/dL."
                ),
                study_design="causal_experiment",
                evidence_rating=5,
                proves_causation=True,
                topics=["Nutrition", "Blood Sugar"],
                verification_status="verified",
                verification_probability=0.96,
            )
        ],
    )
    interest_store.add_explicit_interest("signed-in-user", "Nutrition", pinned=True)

    class _StrictVerifier:
        verifies_cryptographically = True

        def authenticate(self, header: str | None) -> AuthenticatedUser:
            if header == "Bearer valid-user-token":
                return AuthenticatedUser(user_id="signed-in-user", email="u@example.com")
            raise HTTPException(status_code=401, detail="Missing Bearer access token.")

    class _DummyRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            return {"response": b"{}"}

    origin_secret = "cf-shared-secret-123"
    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=True,
        origin_verify_secret=origin_secret,
        jwt_verifier=_StrictVerifier(),  # type: ignore[arg-type]
        agentcore_client=_DummyRuntime(),
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
    )
    client = TestClient(bff_app)

    # 1. Origin secret is still enforced on public /api/feed
    assert client.get("/api/feed").status_code == 403

    # 2. Guest visitor with valid origin header gets 200 OK on /api/feed without Bearer token
    guest_res = client.get("/api/feed", headers={"X-Origin-Verify": origin_secret})
    assert guest_res.status_code == 200
    guest_data = guest_res.json()
    assert guest_data["total_verified_facts"] == 1
    assert [i["fact_id"] for i in guest_data["items"]] == ["f-public-1"]
    assert guest_data["profile"]["interests"] == []

    # 3. Topic filtering works for guests
    topic_res = client.get("/api/feed?topic=Nutrition", headers={"X-Origin-Verify": origin_secret})
    assert topic_res.status_code == 200 and len(topic_res.json()["items"]) == 1

    # 4. Signed-in user receives personalized interest profile on /api/feed
    authed_res = client.get(
        "/api/feed",
        headers={"X-Origin-Verify": origin_secret, "Authorization": "Bearer valid-user-token"},
    )
    assert authed_res.status_code == 200
    assert [i["label"] for i in authed_res.json()["profile"]["interests"]] == ["Nutrition"]

    # 5. Protected endpoints remain 401 without Bearer token
    for method, path, body in (
        ("POST", "/api/feed/backfill", {"limit": 5}),
        ("POST", "/api/feed/f-public-1/feedback", {"action": "save"}),
        ("GET", "/api/interests", None),
        ("GET", "/api/papers", None),
    ):
        resp = client.request(method, path, json=body, headers={"X-Origin-Verify": origin_secret})
        assert resp.status_code == 401, f"{method} {path} should require auth"


@pytest.mark.asyncio
async def test_plain_english_4_subsections_and_cross_paper_synthesis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Verify Qualia editorial phrasing is removed and default excerpt budget reads full paper bodies
    assert "qualia" not in FACT_EXTRACTION_SYSTEM_PROMPT.lower()
    assert DEFAULT_PAPER_EXCERPT_MAX_CHARS >= 80_000

    # Long paper excerpt includes Methods + Results + Limitations even under tight budget
    long_doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p_long",
            title="Long Study",
            source_type="link",
            source_ref="https://example.org/long.pdf",
            content_type="application/pdf",
            page_count=6,
            char_count=9000,
        ),
        pages=[
            PaperPage(page_number=1, text="Abstract: Whey protein timing study. " + "A" * 600),
            PaperPage(page_number=2, text="Methods: Participants were split into a randomized control group and placebo group using a questionnaire. " + "M" * 600),
            PaperPage(page_number=3, text="Background filler. " + "B" * 1800),
            PaperPage(page_number=4, text="Results Table 1: Blood sugar peak reduced by 22 mg/dL (p < 0.01). Limitations: small sample. " + "R" * 600),
            PaperPage(page_number=5, text="References\n[1] Doe 2020."),
        ],
    )
    tight_excerpt = _build_paper_excerpt(long_doc, max_chars=2400)
    assert "[Page 2]" in tight_excerpt and "[Page 4]" in tight_excerpt and "[Page 5]" not in tight_excerpt

    # Coercing candidate fact preserves all 4 subsections including methodology_summary
    coerced = _coerce_candidate_facts(
        long_doc,
        [
            {
                "framing": "In a 6-week controlled trial",
                "claim_text": "Taking whey protein before meals lowered post-meal blood sugar spikes by 22 mg/dL.",
                "highlight_phrase": "lowered post-meal blood sugar spikes by 22 mg/dL",
                "key_caveat": "Only 48 adults were followed for 6 weeks.",
                "plain_description": "Flatter blood sugar spikes can mean steadier energy and lower insulin demand.",
                "methodology_summary": "Researchers randomly split 48 adults into a protein group and a placebo control group.",
                "glossary": [{"term": "Placebo control group", "plain_meaning": "A comparison group given an inactive drink."}],
                "study_design": "causal_experiment",
                "proves_causation": True,
                "citation_pages": [4],
                "topics": ["Nutrition", "Blood Sugar"],
            }
        ],
    )
    assert len(coerced) == 1
    assert coerced[0].key_caveat.startswith("Only 48 adults")
    assert "steadier energy" in coerced[0].plain_description
    assert "placebo control group" in coerced[0].methodology_summary
    assert any(g.term == "Placebo control group" for g in coerced[0].glossary)

    # End-to-end cross-paper retrieval & synthesis across 2 papers
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local")
    store = create_local_dynamodb_paper_store(tmp_path, embedder=LocalHashEmbedder(dimensions=16))
    fact_store = LocalFactStore(tmp_path)
    verifier = _FakeDecisionVerifier()

    doc1 = _sample_nutrition_doc(paper_id="nutr-001")
    await store.asave(doc1)
    f1 = PaperFact(
        fact_id="f-nutr-1",
        paper_id="nutr-001",
        paper_title=doc1.metadata.title,
        claim_text="Taking whey protein before a meal lowered post-meal blood sugar spikes by 25 mg/dL.",
        plain_description="Smaller blood sugar spikes put less strain on insulin.",
        methodology_summary="Pooled data from 12 randomized crossover clinical trials.",
        key_caveat="Most trials only tested single meals in small groups.",
        citation_short="KHALIL ET AL., AM J CLIN NUTR, 2023",
        study_design="meta_analysis",
        evidence_rating=5,
        proves_causation=True,
        topics=["Nutrition", "Blood Sugar"],
        verification_status="verified",
        verification_probability=0.95,
    ).ensure_defaults()
    fact_store.save_facts_for_paper("nutr-001", [f1])
    await store.aindex_facts_for_paper("nutr-001", [f1])

    doc2 = PaperDocument(
        metadata=PaperMetadata(
            paper_id="nutr-002",
            title="Whey Protein Preload in Adults with Type 2 Diabetes",
            source_type="link",
            source_ref="https://example.org/smith-2024.pdf",
            content_type="application/pdf",
            page_count=4,
            char_count=2000,
            status="processed",
            analysis=PaperAnalysis(
                title="Whey Protein Preload in Adults with Type 2 Diabetes",
                authors=["Smith J", "Lee K"],
                journal="Diabetes Care",
                publication_year=2024,
                summary="Randomized controlled trial of 15g whey protein preload over 4 weeks in adults with type 2 diabetes.",
                key_findings=[
                    "A 15g whey protein drink before meals cut daily time spent in high blood sugar by 9% over 4 weeks."
                ],
                topics=["Nutrition", "Blood Sugar"],
                study_type="randomized controlled trial",
                sample_size="n = 64 adults with type 2 diabetes",
            ),
        ),
        pages=[
            PaperPage(
                page_number=1,
                text=(
                    "Smith et al., Diabetes Care 2024. In a 4-week randomized placebo-controlled trial "
                    "of 64 adults with type 2 diabetes, a 15g whey protein preload before meals cut daily "
                    "time spent in high blood sugar by 9% and lowered post-meal blood sugar spikes."
                ),
            )
        ],
    )
    await store.asave(doc2)
    f2 = PaperFact(
        fact_id="f-nutr-2",
        paper_id="nutr-002",
        paper_title=doc2.metadata.title,
        claim_text="In adults with type 2 diabetes, a 15g whey protein drink before meals cut high blood sugar time by 9% over 4 weeks.",
        plain_description="The benefit carries over from single lab meals into real daily life over several weeks.",
        methodology_summary="64 adults were randomly assigned to a 15g whey drink or a placebo drink before meals for 4 weeks.",
        key_caveat="Only ran for 4 weeks in 64 participants.",
        citation_short="SMITH ET AL., DIABETES CARE, 2024",
        study_design="causal_experiment",
        evidence_rating=4,
        proves_causation=True,
        topics=["Nutrition", "Blood Sugar"],
        verification_status="verified",
        verification_probability=0.93,
    ).ensure_defaults()
    fact_store.save_facts_for_paper("nutr-002", [f2])
    await store.aindex_facts_for_paper("nutr-002", [f2])

    # Mock the structured LLM call for cross-paper synthesis
    async def _fake_synthesis_llm(**_kwargs: Any) -> dict[str, Any]:
        return {
            "combined_facts": [
                {
                    "relationship": "corroborated",
                    "framing": "Across 2 studies",
                    "claim_text": (
                        "Drinking 15-30g of whey protein before meals lowers post-meal blood sugar spikes "
                        "by ~25 mg/dL in lab trials and cuts daily high blood sugar time by 9% over 4 weeks "
                        "in people with type 2 diabetes."
                    ),
                    "highlight_phrase": "lowers post-meal blood sugar spikes by ~25 mg/dL",
                    "key_caveat": "Most trials were short (single meals up to 4 weeks), so long-term effects over years remain unproven.",
                    "plain_description": "Having a small protein preload before carbohydrate-heavy meals consistently smooths blood sugar spikes both in lab tests and everyday life.",
                    "methodology_summary": "Combines a 12-trial pooled analysis of randomized crossover trials with a 4-week randomized placebo-controlled trial in 64 adults.",
                    "glossary": [
                        {"term": "Crossover trial", "plain_meaning": "Each person tries both the treatment and the control on separate days."}
                    ],
                    "supporting_paper_ids": ["nutr-002", "nutr-001"],
                    "contradicting_paper_ids": [],
                    "revision_note": "Smith et al. (2024) extends earlier single-meal lab trials into a 4-week real-world trial.",
                    "study_design": "meta_analysis",
                    "evidence_rating": 5,
                    "proves_causation": True,
                    "sample_size": "374 adults across 13 clinical trials",
                    "topics": ["Nutrition", "Blood Sugar"],
                }
            ]
        }

    monkeypatch.setattr("app.agents.fact_extractor._call_structured_json_llm", _fake_synthesis_llm)

    verified_evidence_paper_ids: list[list[str]] = []
    orig_verify = verifier.verify_claims_list

    async def _recording_verify(*, claims: list[str], evidence_docs: list[dict[str, Any]]) -> Any:
        verified_evidence_paper_ids.append([str(d.get("paper_id") or "") for d in evidence_docs])
        return await orig_verify(claims=claims, evidence_docs=evidence_docs)

    verifier.verify_claims_list = _recording_verify  # type: ignore[method-assign]

    async def _answer(
        *, state: list[str], questions: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        # The combined fact includes the older paper's finding, but not every detail of the new one.
        def _yes(name: str, text: str) -> bool:
            told = "STATEMENT A" in text and f1.claim_text in text.split("STATEMENT B")[1]
            good = any(part in text for part in ("same specific question", "one and the same", "own data", "any part of the STATEMENT", "lose a result"))
            return told or good or name.startswith(("unsupported", "reports_paper"))

        return {k: {"noul": 0.9 if _yes(k, q["instructions"]) else 0.05} for k, q in questions.items()}

    # If the claim uses nothing from the new paper, the earlier fact stays as it is.
    async def _new_paper_unused(
        *, state: list[str], questions: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        answers = await _answer(state=state, questions=questions, timeout_s=timeout_s)
        if state[0].startswith(f'PAPER "{doc2.metadata.title}"'):
            answers["reports"] = answers["needed"] = {"noul": 0.02}
        return answers

    verifier.answer_questions = _new_paper_unused  # type: ignore[attr-defined]
    nothing_new = await synthesize_cross_paper_facts(
        new_doc=doc2,
        new_facts=[f2],
        paper_store=store,
        fact_store=fact_store,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=verifier,
        use_llm=True,
    )
    assert nothing_new.combined_facts == []
    kept = fact_store.get_fact("f-nutr-1")
    assert kept is not None and kept.fact_status == "active"

    verifier.answer_questions = _answer  # type: ignore[attr-defined]
    synth = await synthesize_cross_paper_facts(
        new_doc=doc2,
        new_facts=[f2],
        paper_store=store,
        fact_store=fact_store,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=verifier,
        use_llm=True,
    )

    assert len(synth.combined_facts) == 1
    combined = synth.combined_facts[0]
    assert combined.supporting_paper_ids == ["nutr-002", "nutr-001"]
    assert len(combined.supporting_citations) == 2
    assert combined.fact_status == "updated"
    assert combined.version == 2
    assert combined.supersedes_fact_id == "f-nutr-1"
    assert combined.verification_status == "verified"
    assert "placebo-controlled" in combined.methodology_summary
    # Observability summaries capture other papers retrieved and auto-linked
    assert any(p["paper_id"] == "nutr-001" for p in synth.other_papers_considered)
    assert len(synth.combined_fact_summaries) == 1
    assert any(
        p["paper_id"] == "nutr-001" for p in synth.combined_fact_summaries[0]["added_other_papers"]
    )
    # Multi-paper verifier received BOTH contributing papers
    assert verified_evidence_paper_ids and set(verified_evidence_paper_ids[-1]) == {"nutr-001", "nutr-002"}

    # Earlier superseded fact is updated in place and hidden from ranked feed
    old_after = fact_store.get_fact("f-nutr-1")
    assert old_after is not None and old_after.fact_status == "superseded"
    assert old_after.superseded_by_fact_id == combined.fact_id

    ranked = rank_feed_facts(fact_store.list_facts(), LocalInterestStore(tmp_path).get_profile("u"))
    ranked_ids = [c.fact_id for c in ranked]
    assert combined.fact_id in ranked_ids
    assert "f-nutr-1" not in ranked_ids

    # Backfill persists an ExecutionTraceRecord with FactExtraction + CrossPaperFactSynthesis events
    from paper_core.traces import LocalTraceStore

    trace_store = LocalTraceStore(tmp_path)
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=LocalInterestStore(tmp_path),
        decision_service=verifier,
        paper_search_mcp_client=None,
    )
    await system.backfill_facts(paper_ids=["nutr-002"], force=True, use_llm=False)
    traces = trace_store.list_traces(limit=5)
    assert traces and traces[0].action == "backfill_facts"
    assert any(ev.get("event_name") == "FactExtraction" for ev in traces[0].events)


def test_fact_only_search_ranking_and_endpoints(tmp_path: Path) -> None:
    """Feed search matches verified fact content only (not paper-only title/citation metadata)."""
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)

    f1 = PaperFact(
        fact_id="f-search-1",
        paper_id="paper-alpha",
        paper_title="Beyer UniqueTitleOnly Monograph",
        citation_short="BEYERONLY ET AL., ARCHIVE, 2020",
        claim_text="Image classifiers improved far less when evaluated on fresh human labels.",
        highlight_phrase="far less when evaluated on fresh human labels",
        plain_description="Headline accuracy gains partly reflect quirks of the original test labels.",
        key_caveat="Only 19 models were tested on a single validation split.",
        methodology_summary="Human raters relabeled the validation set independently.",
        evidence_quote="Top models show smaller gains under Reassessed Labels.",
        glossary=[
            FactGlossaryTerm(
                term="ReaL labels",
                plain_meaning="Reassessed multi-label human annotations for ImageNet.",
            )
        ],
        topics=["Label Quality", "Benchmarks"],
        verification_status="verified",
        verification_probability=0.95,
    )
    f2 = PaperFact(
        fact_id="f-search-2",
        paper_id="paper-beta",
        paper_title="Whey Protein Timing Study",
        citation_short="KHALIL ET AL., AJCN, 2023",
        claim_text="A small whey protein preload before a meal lowered post-meal blood sugar spikes.",
        highlight_phrase="lowered post-meal blood sugar spikes",
        plain_description="Eating protein first slows digestion and softens glucose peaks.",
        key_caveat="Most trials were short-term single-meal crossovers.",
        topics=["Nutrition", "Blood Sugar"],
        verification_status="verified",
        verification_probability=0.92,
    )
    fact_store.save_facts_for_paper("paper-alpha", [f1])
    fact_store.save_facts_for_paper("paper-beta", [f2])

    profile = interest_store.get_profile("guest")
    all_facts = fact_store.list_facts()

    # Matches claim text
    hits_claim = rank_feed_facts(all_facts, profile, query="human labels")
    assert [c.fact_id for c in hits_claim] == ["f-search-1"]

    # Matches glossary term / plain meaning
    hits_glossary = rank_feed_facts(all_facts, profile, query="ReaL labels")
    assert [c.fact_id for c in hits_glossary] == ["f-search-1"]

    # Matches caveat / plain description
    hits_caveat = rank_feed_facts(all_facts, profile, query="single-meal crossovers")
    assert [c.fact_id for c in hits_caveat] == ["f-search-2"]

    # Does NOT match paper-only title or author citation absent from the fact itself
    assert rank_feed_facts(all_facts, profile, query="UniqueTitleOnly") == []
    assert rank_feed_facts(all_facts, profile, query="BEYERONLY") == []

    # Verify BFF GET /api/feed?q=... works for guests (facts only)
    store = create_local_dynamodb_paper_store(tmp_path / "store", embedder=LocalHashEmbedder())
    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test",
        require_auth=False,
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
    )
    client = TestClient(bff_app)
    res_match = client.get("/api/feed", params={"q": "blood sugar spikes"})
    assert res_match.status_code == 200
    assert [item["fact_id"] for item in res_match.json()["items"]] == ["f-search-2"]

    res_paper_only = client.get("/api/feed", params={"q": "UniqueTitleOnly"})
    assert res_paper_only.status_code == 200
    assert res_paper_only.json()["items"] == []


@pytest.mark.asyncio
async def test_cross_paper_check_runs_in_background_without_blocking_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cross-Paper Check never blocks fact extraction, runs detached or via SQS, and records its own trace."""
    import asyncio
    import json

    from app.agents.fact_extractor import CrossPaperSynthesisResult
    from app.main import create_app
    from paper_core.traces import LocalTraceStore

    store = create_local_dynamodb_paper_store(tmp_path / "store", embedder=LocalHashEmbedder())
    fact_store = LocalFactStore(tmp_path / "facts")
    trace_store = LocalTraceStore(tmp_path / "traces")
    interest_store = LocalInterestStore(tmp_path / "interests")

    text1 = "In a controlled trial of 80 adults, eight hours of sleep improved recall by 24%."
    text2 = "In a 140-adult replication study, eight hours of sleep boosted recall by 27%."
    doc1 = PaperDocument(
        metadata=PaperMetadata(
            paper_id="bg-paper-1",
            title="Prior Sleep Consolidation Trial",
            authors=["Alice Smith"],
            year=2023,
            source_type="link",
            source_ref="https://example.org/bg-paper-1.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=len(text1),
            topics=["Sleep", "Memory"],
            summary="Sleep improves memory retention.",
        ),
        full_text=text1,
    )
    doc2 = PaperDocument(
        metadata=PaperMetadata(
            paper_id="bg-paper-2",
            title="Follow-up Sleep Replication Study",
            authors=["Bob Jones"],
            year=2025,
            source_type="link",
            source_ref="https://example.org/bg-paper-2.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=len(text2),
            topics=["Sleep", "Memory"],
            summary="Replication confirms sleep recall gains.",
        ),
        full_text=text2,
    )
    await store.asave(doc1)
    await store.asave(doc2)

    gate = asyncio.Event()
    synth_started = asyncio.Event()
    synth_calls: list[str] = []

    async def _fake_extract(doc: PaperDocument, **_kwargs: Any) -> list[PaperFact]:
        return [
            PaperFact(
                fact_id=f"f-{doc.metadata.paper_id}",
                paper_id=doc.metadata.paper_id,
                paper_title=doc.metadata.title,
                claim_text="Eight hours of sleep boosted next-day memory recall by 27 percent.",
                highlight_phrase="boosted next-day memory recall by 27 percent",
                plain_description="Getting a full night of sleep consistently strengthens memory retention.",
                key_caveat="Tested only in healthy young adults on word-pair tasks.",
                methodology_summary="Randomized sleep vs. wake recall comparison across 140 participants.",
                evidence_quote="eight hours of sleep boosted recall by 27%",
                topics=["Sleep", "Memory"],
                verification_status="verified",
                verification_probability=0.95,
            )
        ]

    async def _slow_synthesize(**kwargs: Any) -> CrossPaperSynthesisResult:
        pid = kwargs["new_doc"].metadata.paper_id
        synth_calls.append(pid)
        synth_started.set()
        await gate.wait()
        combined = PaperFact(
            fact_id="f-combined-bg",
            paper_id=pid,
            paper_title=kwargs["new_doc"].metadata.title,
            claim_text="Across two controlled trials, getting eight hours of sleep boosted recall by roughly 25 percent.",
            highlight_phrase="boosted recall by roughly 25 percent",
            plain_description="Independent replication confirms sleep meaningfully strengthens memory.",
            key_caveat="Both trials focused on short-term verbal recall in healthy adults.",
            methodology_summary="Two randomized trials totaling 220 adults comparing sleep and wake groups.",
            supporting_paper_ids=[pid, "bg-paper-1"],
            supporting_citations=["JONES, 2025", "SMITH, 2023"],
            fact_status="updated",
            version=2,
            verification_status="verified",
            verification_probability=0.96,
        )
        fact_store.upsert_fact(combined)
        return CrossPaperSynthesisResult(
            combined_facts=[combined],
            retrieved_candidate_count=2,
            other_paper_ids_considered=["bg-paper-1"],
            other_papers_considered=[
                {"paper_id": "bg-paper-1", "title": doc1.metadata.title, "citation": "SMITH, 2023"}
            ],
            combined_fact_summaries=[
                {
                    "fact_id": combined.fact_id,
                    "fact_status": "updated",
                    "version": 2,
                    "claim_text": combined.claim_text,
                    "verification_status": "verified",
                    "verification_probability": 0.96,
                    "supporting_papers": [],
                    "added_other_papers": [],
                    "contradicting_paper_ids": [],
                    "superseded_fact_ids": [],
                }
            ],
            updated_paper_ids=[pid, "bg-paper-1"],
        )

    monkeypatch.setattr("app.agents.orchestrator.extract_and_verify_paper_facts", _fake_extract)
    monkeypatch.setattr("app.agents.orchestrator.synthesize_cross_paper_facts", _slow_synthesize)

    # 1. Local fallback mode (no SQS): extract_and_store_facts_for_paper returns immediately while gate is closed!
    cfg_local = Settings(data_dir=str(tmp_path), paper_store_backend="local", enable_decision_model=False)
    system_local = AgentSystemFactory(
        cfg_local,
        paper_store=store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=interest_store,
        paper_search_mcp_client=None,
    )
    from app.loop.working_memory import SharedWorkingMemory

    parent_wm = SharedWorkingMemory()
    saved = await asyncio.wait_for(
        system_local.extract_and_store_facts_for_paper(
            "bg-paper-2",
            force=True,
            use_llm=True,
            user_id="user-1",
            parent_trace_id="parent-trace-123",
            trigger="ingest_upload",
            wm=parent_wm,
        ),
        timeout=2.0,
    )
    assert len(saved) == 1
    assert saved[0].fact_id == "f-bg-paper-2"
    # Parent trace records only the instant scheduling handoff, NOT a blocking CrossPaperFactSynthesis span
    parent_event_names = [e.event_name for e in parent_wm.get_trace()]
    assert "FactExtraction" in parent_event_names
    assert "CrossPaperSynthesisScheduled" in parent_event_names
    assert "CrossPaperFactSynthesis" not in parent_event_names

    # Background task starts without blocking the user, then completes cleanly when gate opens
    await asyncio.wait_for(synth_started.wait(), timeout=2.0)
    assert synth_calls == ["bg-paper-2"]
    gate.set()
    await system_local.drain_background_tasks(timeout=5.0)

    assert fact_store.get_fact("f-combined-bg") is not None
    bg_traces = [t for t in trace_store.list_traces(limit=10) if t.action == "cross_paper_synthesis"]
    assert len(bg_traces) == 1
    assert bg_traces[0].primary_agent == "fact_synthesizer"
    assert bg_traces[0].metrics.get("parent_trace_id") == "parent-trace-123"
    assert any(ev.get("event_name") == "CrossPaperFactSynthesis" for ev in bg_traces[0].events)

    # 2. AWS SQS mode: enqueues durable SQS task instead of running in the user's microVM
    sent_sqs: list[dict[str, Any]] = []

    class _FakeSqs:
        def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            sent_sqs.append({"queue_url": QueueUrl, "body": json.loads(MessageBody)})
            return {"MessageId": "msg-xpaper-1"}

    synth_calls.clear()
    cfg_sqs = Settings(
        data_dir=str(tmp_path),
        paper_store_backend="local",
        enable_decision_model=False,
        ingestion_queue_url="https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-ingestion-queue",
    )
    system_sqs = AgentSystemFactory(
        cfg_sqs,
        paper_store=store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=interest_store,
        paper_search_mcp_client=None,
        sqs_client=_FakeSqs(),
    )
    sqs_wm = SharedWorkingMemory()
    saved_sqs = await system_sqs.extract_and_store_facts_for_paper(
        "bg-paper-2",
        force=True,
        use_llm=True,
        user_id="user-2",
        parent_trace_id="parent-trace-sqs",
        trigger="ingest_link",
        wm=sqs_wm,
    )
    assert len(saved_sqs) == 1
    assert synth_calls == []  # Never executed in-process when SQS is configured
    assert len(sent_sqs) == 1
    assert sent_sqs[0]["body"]["task_type"] == "cross_paper_synthesis"
    assert sent_sqs[0]["body"]["paper_id"] == "bg-paper-2"
    assert sent_sqs[0]["body"]["parent_trace_id"] == "parent-trace-sqs"
    sched_ev = next(e for e in sqs_wm.get_trace() if e.event_name == "CrossPaperSynthesisScheduled")
    assert sched_ev.details.get("mode") == "sqs"

    # 3. Direct /invocations action="cross_paper_synthesis" executes isolated check for SQS worker
    agent_app = create_app(
        settings=cfg_local,
        paper_store=store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=interest_store,
        agent_system=system_local,
    )
    agent_client = TestClient(agent_app)
    inv_resp = agent_client.post(
        "/invocations",
        json={
            "action": "cross_paper_synthesis",
            "paper_id": "bg-paper-2",
            "user_id": "user-2",
            "metadata": {"parent_trace_id": "parent-trace-sqs", "trigger": "ingest_link"},
        },
    )
    assert inv_resp.status_code == 200
    inv_data = inv_resp.json()
    assert inv_data["cross_paper_synthesis"]["paper_id"] == "bg-paper-2"
    assert inv_data["cross_paper_synthesis"]["combined_facts_created"] == 1

    # 4. Background failure never affects the user request (fail-open + error trace)
    async def _failing_synthesize(**_kwargs: Any) -> CrossPaperSynthesisResult:
        raise RuntimeError("simulated downstream LLM outage")

    monkeypatch.setattr("app.agents.orchestrator.synthesize_cross_paper_facts", _failing_synthesize)
    saved_after_err = await system_local.extract_and_store_facts_for_paper(
        "bg-paper-1",
        force=True,
        use_llm=True,
        user_id="user-3",
        parent_trace_id="parent-err-test",
    )
    assert len(saved_after_err) == 1
    await system_local.drain_background_tasks(timeout=5.0)
    err_traces = [
        t
        for t in trace_store.list_traces(limit=10)
        if t.action == "cross_paper_synthesis" and t.status == "error"
    ]
    assert err_traces and "simulated downstream LLM outage" in (err_traces[0].error or "")


@pytest.mark.asyncio
async def test_fact_quality_guards_truncation_glossary_pruning_and_synthesis_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify word-boundary truncation, non-empty distinct plain_description, unused glossary pruning, and synthesis cap."""
    from app.agents.fact_extractor import MAX_SYNTHESIS_VERIFICATION_TOTAL_CHARS
    from paper_core.feed import truncate_at_word_boundary

    # 1. Word-boundary truncation never cuts mid-word
    long_caveat = "This trial only tested healthy volunteers over four weeks. Results may not generalize widely."
    cut = truncate_at_word_boundary(long_caveat, 74)
    assert not cut.endswith("may n") and not cut.endswith("may n...")
    assert cut.endswith((".", "..."))
    assert len(cut) <= 74

    # 2. _coerce_candidate_facts strips dangling openers, fills empty/duplicate plain_description, and prunes unused glossary terms
    doc = _sample_nutrition_doc(paper_id="p-guard-1")
    coerced = _coerce_candidate_facts(
        doc,
        [
            {
                "framing": "In a randomized crossover trial",
                "claim_text": "Also, taking whey protein before meals lowered post-meal blood sugar spikes by 25 mg/dL.",
                "plain_description": "",  # Empty -> must be populated!
                "key_caveat": "Only 48 adults were studied across single test meals.",
                "methodology_summary": "Researchers randomly gave each adult a whey drink or water on separate days.",
                "glossary": [
                    {"term": "Crossover trial", "plain_meaning": "Each participant tries both treatments on different days."},
                    {"term": "HumanEval", "plain_meaning": "A coding benchmark that never appears in this nutrition card."},
                    {"term": "MBPP", "plain_meaning": "Another unused coding benchmark term."},
                ],
                "study_design": "causal_experiment",
                "proves_causation": True,
                "citation_pages": [1],
            },
            {
                "framing": "In a controlled trial",
                "claim_text": "This paper found that whey protein slowed stomach emptying by 30 minutes in healthy adults.",
                "plain_description": "Whey protein slowed stomach emptying by 30 minutes in healthy adults.",  # Near-duplicate!
                "key_caveat": "Measured only during lab test meals.",
                "methodology_summary": "Gastric emptying was tracked after standardized meals.",
                "glossary": [
                    {"term": "Gastric emptying", "plain_meaning": "How fast food leaves the stomach."},
                    {"term": "TPU", "plain_meaning": "Unused hardware accelerator acronym."},
                ],
                "study_design": "causal_experiment",
                "proves_causation": True,
                "citation_pages": [1],
            },
        ],
    )
    assert len(coerced) == 2
    first, second = coerced[0], coerced[1]
    assert not first.claim_text.lower().startswith("also,")
    assert first.claim_text.startswith("Taking whey protein")
    assert first.plain_description.strip() != ""
    assert first.plain_description.lower() != first.claim_text.lower()
    first_terms = {g.term for g in first.glossary}
    assert "HumanEval" not in first_terms and "MBPP" not in first_terms

    assert not second.claim_text.lower().startswith("this paper found that")
    assert second.plain_description.strip() != ""
    assert second.plain_description.lower() != second.claim_text.lower()
    second_terms = {g.term for g in second.glossary}
    assert "TPU" not in second_terms and any("gastric" in t.lower() for t in second_terms)

    # 3. Cross-paper synthesis verification caps total text chars <= MAX_SYNTHESIS_VERIFICATION_TOTAL_CHARS and avoids raw multi-PDF payloads
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local")
    store = create_local_dynamodb_paper_store(tmp_path, embedder=LocalHashEmbedder(dimensions=16))
    fact_store = LocalFactStore(tmp_path)
    verifier = _FakeDecisionVerifier()

    big_page = "Whey protein preload lowered post-meal blood sugar spikes by 24 mg/dL in adults. " * 1200
    doc_a = PaperDocument(
        metadata=PaperMetadata(
            paper_id="cap-a",
            title="Large Paper A",
            source_type="upload",
            source_ref="a.pdf",
            content_type="application/pdf",
            has_raw_pdf=True,
            page_count=2,
            char_count=len(big_page) * 2,
        ),
        pages=[PaperPage(page_number=1, text=big_page), PaperPage(page_number=2, text=big_page)],
    )
    doc_b = PaperDocument(
        metadata=PaperMetadata(
            paper_id="cap-b",
            title="Large Paper B",
            source_type="upload",
            source_ref="b.pdf",
            content_type="application/pdf",
            has_raw_pdf=True,
            page_count=2,
            char_count=len(big_page) * 2,
        ),
        pages=[PaperPage(page_number=1, text=big_page), PaperPage(page_number=2, text=big_page)],
    )
    await store.asave(doc_a, raw_bytes=b"%PDF-1.5\n" + b"A" * 5000, raw_filename="a.pdf")
    await store.asave(doc_b, raw_bytes=b"%PDF-1.5\n" + b"B" * 5000, raw_filename="b.pdf")

    fa = PaperFact(
        fact_id="f-cap-a",
        paper_id="cap-a",
        paper_title="Large Paper A",
        claim_text="Whey protein lowered post-meal blood sugar spikes by 24 mg/dL.",
        evidence_quote="Whey protein preload lowered post-meal blood sugar spikes by 24 mg/dL in adults.",
        verification_status="verified",
    ).ensure_defaults()
    fb = PaperFact(
        fact_id="f-cap-b",
        paper_id="cap-b",
        paper_title="Large Paper B",
        claim_text="Whey protein reduced blood sugar spikes in a second cohort.",
        evidence_quote="Whey protein preload lowered post-meal blood sugar spikes by 24 mg/dL in adults.",
        verification_status="verified",
    ).ensure_defaults()
    fact_store.save_facts_for_paper("cap-a", [fa])
    await store.aindex_facts_for_paper("cap-a", [fa])

    async def _fake_synth_llm(**_kwargs: Any) -> dict[str, Any]:
        return {
            "combined_facts": [
                {
                    "relationship": "corroborated",
                    "framing": "Across 2 trials",
                    "claim_text": "Whey protein before meals lowered post-meal blood sugar spikes across two trials.",
                    "plain_description": "",
                    "key_caveat": "Short follow-up duration.",
                    "methodology_summary": "Two controlled studies tested whey protein before meals.",
                    "glossary": [{"term": "UnusedAcronymXYZ", "plain_meaning": "Should be pruned."}],
                    "supporting_paper_ids": ["cap-b", "cap-a"],
                    "contradicting_paper_ids": [],
                    "revision_note": "Second trial confirmed the earlier blood sugar finding.",
                    "study_design": "causal_experiment",
                    "proves_causation": True,
                }
            ]
        }

    monkeypatch.setattr("app.agents.fact_extractor._call_structured_json_llm", _fake_synth_llm)
    captured_docs: list[list[dict[str, Any]]] = []
    orig_verify = verifier.verify_claims_list

    async def _capturing_verify(*, claims: list[str], evidence_docs: list[dict[str, Any]]) -> Any:
        captured_docs.append(evidence_docs)
        return await orig_verify(claims=claims, evidence_docs=evidence_docs)

    verifier.verify_claims_list = _capturing_verify  # type: ignore[method-assign]

    synth = await synthesize_cross_paper_facts(
        new_doc=doc_b,
        new_facts=[fb],
        paper_store=store,
        fact_store=fact_store,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=verifier,
        raw_pdf_bytes=b"%PDF-1.5\n" + b"B" * 5000,
        use_llm=True,
    )
    assert len(synth.combined_facts) == 1
    assert synth.combined_facts[0].plain_description.strip() != ""
    assert all(g.term != "UnusedAcronymXYZ" for g in synth.combined_facts[0].glossary)
    assert captured_docs
    total_chars = sum(len(str(d.get("text") or "")) for d in captured_docs[-1])
    assert total_chars <= MAX_SYNTHESIS_VERIFICATION_TOTAL_CHARS
    assert all("pdf_bytes" not in d for d in captured_docs[-1])

    # 4. Skipping already-extracted facts records FactExtractionSkipped trace event (never blank 0-event trace)
    from paper_core.traces import LocalTraceStore

    trace_store = LocalTraceStore(tmp_path)
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=LocalInterestStore(tmp_path),
        decision_service=verifier,
        paper_search_mcp_client=None,
    )
    await system.extract_facts_action(paper_id="cap-a", force=False, use_llm=False)
    skip_traces = [t for t in trace_store.list_traces(limit=5) if t.action == "extract_facts"]
    assert skip_traces and any(ev.get("event_name") == "FactExtractionSkipped" for ev in skip_traces[0].events)


@pytest.mark.asyncio
async def test_unified_full_paper_analysis_enrichment_upgrades_sparse_download_and_refreshes_profile_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sparse Page-1 downloaded papers get full-paper PaperAnalysis via extract_facts without re-embedding body chunks."""
    from app.agents.fact_extractor import merge_paper_analysis
    from app.agents.orchestrator import AgentSystemFactory
    from paper_core.feed import normalize_topic_list
    from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata, PaperPage
    from paper_core.traces import LocalTraceStore

    # 1. Shared topic normalization deduplicates slugs and preserves acronyms cleanly.
    assert normalize_topic_list(
        ["large language models", "Large-Language-Models", "rag", "RAG", "ai safety", "x"],
        max_items=8,
    ) == ["Large Language Models", "RAG", "AI Safety"]

    # 2. Simulate a sparse paper saved by paper_download_agent from Page 1 only.
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    sparse_doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="dl-sparse-1",
            title="2405.01234.pdf",
            source_type="link",
            source_ref="https://arxiv.org/pdf/2405.01234.pdf",
            content_type="application/pdf",
            page_count=4,
            char_count=1800,
            status="processed",
            added_by_user_ids=["user-dl"],
            analysis=PaperAnalysis(
                title="2405.01234.pdf",
                authors=["Jane Doe"],
                summary="Short page 1 abstract.",
                topics=[],
                key_findings=[],
                limitations=[],
                study_type="",
                sample_size="",
                main_approach="",
                sections=[],
            ),
        ),
        pages=[
            PaperPage(
                page_number=1,
                text="Adaptive Sleep Restriction in Shift Workers. Jane Doe, John Roe. Abstract: We study sleep hygiene.",
            ),
            PaperPage(
                page_number=2,
                text=(
                    "Methods: Across 240 rotating-shift nurses randomized over 12 weeks, participants followed "
                    "a structured circadian light and sleep protocol compared against usual sleep advice."
                ),
            ),
            PaperPage(
                page_number=3,
                text=(
                    "Results: The structured circadian light protocol reduced daytime fatigue scores by 31% "
                    "(p < 0.01) and improved reaction time by 48 ms compared to the control group."
                ),
            ),
            PaperPage(
                page_number=4,
                text="Limitations: Single hospital network and 12-week follow-up window without actigraphy beyond month 3.",
            ),
        ],
    )
    await store.asave(sparse_doc)
    before_keys = json.loads(
        (await store.catalog_storage.read(store._memkeys_key("dl-sparse-1"))).decode("utf-8")
    )
    before_body_keys = set(before_keys[1:])
    assert len(before_body_keys) >= 1

    # Count embedder calls during enrichment — only 1 profile embed + fact indexing (no full body re-embed).
    embed_calls: list[str] = []
    orig_embed = store.embedder.embed

    async def _counting_embed(text: str, *, purpose: str = "document") -> list[float]:
        embed_calls.append(text)
        return await orig_embed(text, purpose=purpose)

    monkeypatch.setattr(store.embedder, "embed", _counting_embed)
    monkeypatch.setattr(
        store,
        "_index_paper_vectors",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not full-reindex body chunks")),
    )

    async def _fake_analysis_and_facts_llm(**_kwargs: Any) -> dict[str, Any]:
        return {
            "paper_analysis": {
                "title": "Adaptive Sleep Restriction in Shift Workers",
                "authors": ["Jane Doe", "John Roe"],
                "journal": "Journal of Sleep Research",
                "publication_year": 2024,
                "summary": (
                    "In a 12-week randomized trial of 240 rotating-shift nurses, a structured circadian "
                    "light and sleep protocol lowered daytime fatigue by 31% and sped up reaction times by 48 ms."
                ),
                "key_findings": [
                    "Structured circadian light and sleep scheduling reduced daytime fatigue scores by 31% (p < 0.01).",
                    "Reaction time improved by 48 ms versus usual sleep advice over 12 weeks.",
                ],
                "topics": ["circadian rhythm", "Circadian-Rhythm", "sleep hygiene", "shift work"],
                "study_type": "Randomized Controlled Trial",
                "sample_size": "240 rotating-shift nurses",
                "main_approach": "12-week randomized controlled trial comparing structured circadian light + sleep scheduling against usual advice.",
                "limitations": [
                    "Conducted within a single hospital network.",
                    "Follow-up was limited to 12 weeks.",
                ],
                "sections": ["Abstract", "Methods", "Results", "Limitations"],
            },
            "facts": [
                {
                    "framing": "In a 12-week randomized trial of 240 nurses",
                    "claim_text": (
                        "A structured circadian light and sleep protocol reduced daytime fatigue scores "
                        "by 31% and improved reaction time by 48 ms in rotating-shift nurses."
                    ),
                    "highlight_phrase": "reduced daytime fatigue scores by 31%",
                    "plain_description": (
                        "Aligning light exposure and sleep timing helps shift workers recover alertness "
                        "between irregular hospital rotations."
                    ),
                    "key_caveat": "Tested in a single hospital network over 12 weeks only.",
                    "methodology_summary": "240 rotating-shift nurses were randomized for 12 weeks to the circadian protocol or usual sleep advice.",
                    "glossary": [],
                    "citation_short": "DOE ET AL., J SLEEP RES, 2024",
                    "study_design": "causal_experiment",
                    "evidence_rating": 4,
                    "proves_causation": True,
                    "sample_size": "240 rotating-shift nurses",
                    "evidence_quote": (
                        "The structured circadian light protocol reduced daytime fatigue scores by 31% "
                        "(p < 0.01) and improved reaction time by 48 ms compared to the control group."
                    ),
                    "citation_pages": [3],
                    "topics": ["sleep hygiene"],
                }
            ],
        }

    monkeypatch.setattr("app.agents.fact_extractor._call_structured_json_llm", _fake_analysis_and_facts_llm)

    cfg = Settings(
        data_dir=str(tmp_path),
        paper_store_backend="local",
        enable_decision_model=False,
        background_cross_paper_synthesis=False,
    )
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=interest_store,
        paper_search_mcp_client=None,
    )

    saved_facts = await system.extract_and_store_facts_for_paper(
        "dl-sparse-1",
        force=True,
        use_llm=True,
        enable_cross_paper_synthesis=False,
        user_id="user-dl",
    )
    assert len(saved_facts) >= 1
    # Fact cards inherit full-paper normalized topics from the merged analysis.
    assert "Circadian Rhythm" in saved_facts[0].topics
    assert "Sleep Hygiene" in saved_facts[0].topics

    # Persisted PaperDocument & PaperMetadata now have full-paper PaperAnalysis.
    enriched_doc = await store.aget("dl-sparse-1")
    assert enriched_doc is not None
    assert enriched_doc.metadata.title == "Adaptive Sleep Restriction in Shift Workers"
    analysis = enriched_doc.metadata.analysis
    assert analysis is not None
    assert analysis.authors == ["Jane Doe", "John Roe"]
    assert analysis.journal == "Journal of Sleep Research"
    assert analysis.publication_year == 2024
    assert "240 rotating-shift nurses" in analysis.summary
    assert len(analysis.key_findings) == 2
    assert analysis.topics == ["Circadian Rhythm", "Sleep Hygiene", "Shift Work"]
    assert analysis.study_type == "Randomized Controlled Trial"
    assert analysis.sample_size == "240 rotating-shift nurses"
    assert "12-week randomized controlled trial" in analysis.main_approach
    assert len(analysis.limitations) == 2
    assert analysis.sections == ["Abstract", "Methods", "Results", "Limitations"]

    # Profile vector was refreshed while existing body chunk keys remained intact.
    after_keys = json.loads(
        (await store.catalog_storage.read(store._memkeys_key("dl-sparse-1"))).decode("utf-8")
    )
    assert set(after_keys[1:]) == before_body_keys
    assert after_keys[0] != before_keys[0]
    assert any("Circadian Rhythm" in txt and "Randomized Controlled Trial" in txt for txt in embed_calls)

    # User's passive Feed interests received the newly discovered full-paper topics.
    profile = interest_store.get_profile("user-dl")
    interest_slugs = {i.slug for i in profile.interests}
    assert {"circadian-rhythm", "sleep-hygiene", "shift-work"} <= interest_slugs

    # 3. Fallback merge_paper_analysis preserves existing rich fields when LLM omits raw_analysis.
    preserved = merge_paper_analysis(enriched_doc, raw_analysis=None, facts=saved_facts)
    assert preserved.title == "Adaptive Sleep Restriction in Shift Workers"
    assert preserved.summary == analysis.summary
    assert preserved.key_findings == analysis.key_findings
    assert preserved.limitations == analysis.limitations


def test_truncate_at_word_boundary_skips_abbreviations_like_us_and_et_al() -> None:
    """Abbreviation periods (U.S., et al., e.g.) must not cause premature mid-sentence cuts."""
    from paper_core.feed import truncate_at_word_boundary

    claim = (
        "Lower magnesium status was consistently linked to poorer sleep in a cross-sectional "
        "study of 1,041 Saudi adults, where serum magnesium below 1.8 mg/dL meant 30-80% higher "
        "odds of poor sleep on the Pittsburgh Sleep Quality Index (PSQI), and in a NHANES "
        "analysis of 10,486 U.S. adults where higher dietary magnesium quartiles predicted lower "
        "odds of Circadian Syndrome."
    )
    cut = truncate_at_word_boundary(claim, 320)
    assert not cut.endswith("U.S.")
    assert "10,486 U.S. adults" in cut
    assert cut.endswith("...")

    # A longer combined claim fits cleanly under the 600-char synthesis cap without truncating.
    assert truncate_at_word_boundary(claim, 600) == claim


def test_extract_best_body_quote_splits_superscript_citations_and_prefers_results() -> None:
    """Fallback quote grounding must split '.32 ' citations and pick Results over Methods/license text."""
    from app.agents.fact_extractor import _validate_and_ground_evidence_quote
    from paper_core.models import PaperDocument, PaperMetadata, PaperPage

    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="mg-rct-1",
            title="Magnesium Bisglycinate Supplementation in Healthy Adults Reporting Poor Sleep",
            source_type="link",
            source_ref="https://example.org/mg.pdf",
            content_type="application/pdf",
            page_count=8,
            char_count=2000,
        ),
        pages=[
            PaperPage(page_number=1, text="Title page and abstract."),
            PaperPage(
                page_number=4,
                text=(
                    "The ISI was used under a non-commercial academic license from MAPI Research "
                    "Trust for non-funded academic research purposes.32 Secondary endpoints The "
                    "Regensburg Insomnia Scale (RIS) was used for initial screening at day 28.29 "
                    "Fatigue was evaluated using the Fatigue Severity Scale (FSS).34,35 The Epworth "
                    "Sleepiness Scale assessed daytime sleepiness.36 Perceived stress, mood, anxiety, "
                    "and depression were assessed with PSS, PANAS, and PHQ-4.37,38,39,40"
                ),
            ),
            PaperPage(
                page_number=8,
                text=(
                    "Secondary Endpoints\n"
                    "No statistically significant time x group interaction was observed for fatigue, "
                    "daytime sleepiness, perceived stress, mood, anxiety, or depression in both ITT "
                    "and PP analyses (Table 2)."
                ),
            ),
        ],
    )
    quote, pages = _validate_and_ground_evidence_quote(
        doc,
        claim_text=(
            "Daily magnesium bisglycinate for 4 weeks did not significantly improve fatigue, "
            "daytime sleepiness, perceived stress, mood, anxiety, or depression versus placebo."
        ),
        raw_quote="paraphrased quote that does not match verbatim",
        raw_pages=[8],
    )
    assert pages == [8]
    assert "MAPI Research Trust" not in quote
    assert "No statistically significant" in quote


@pytest.mark.asyncio
async def test_single_and_combined_fact_guards_causation_disjoint_ids_and_quote_paper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-causal RCT guards, disjoint contested paper IDs, and primary-paper quote pages."""
    from app.agents.fact_extractor import (
        _resolve_combined_evidence_quote,
        extract_and_verify_paper_facts,
        synthesize_cross_paper_facts,
    )
    from app.agents.models import ModelProviderFactory
    from paper_core.feed import LocalFactStore, PaperFact
    from paper_core.models import PaperDocument, PaperMetadata, PaperPage

    # 1. Single-paper RCT null/untested/AE claims must have proves_causation=False,
    # while a positive statistically tested RCT claim retains proves_causation=True.
    doc_a = PaperDocument(
        metadata=PaperMetadata(
            paper_id="rct-a",
            title="Magnesium Bisglycinate RCT",
            source_type="link",
            source_ref="https://example.org/a.pdf",
            content_type="application/pdf",
            page_count=4,
            char_count=1200,
        ),
        pages=[
            PaperPage(page_number=1, text="Abstract of Magnesium Bisglycinate RCT."),
            PaperPage(
                page_number=2,
                text=(
                    "The magnesium group showed a greater ISI reduction of -3.9 versus -2.3 with "
                    "placebo (p = 0.049). No statistically significant differences were observed "
                    "for fatigue, stress, mood, anxiety, or depression. In our study, 26 versus 15 "
                    "participants improved by at least 6 points (data not shown). There were no "
                    "serious adverse events reported in the trial."
                ),
            ),
        ],
    )

    raw_items = [
        {
            "framing": "In a 4-week randomized trial",
            "claim_text": "Magnesium bisglycinate lowered ISI scores by 3.9 points versus 2.3 with placebo (p = 0.049).",
            "plain_description": "A small extra drop in insomnia scores occurred in the supplement arm.",
            "methodology_summary": "Adults took magnesium bisglycinate or placebo for 4 weeks.",
            "study_design": "causal_experiment",
            "proves_causation": True,
            "key_caveat": "The effect size was small (d = 0.2) and self-reported.",
            "evidence_quote": "The magnesium group showed a greater ISI reduction of -3.9 versus -2.3 with placebo (p = 0.049).",
            "citation_pages": [2],
            "topics": ["Sleep Quality"],
        },
        {
            "framing": "In a 4-week randomized trial",
            "claim_text": "Daily magnesium bisglycinate did not significantly improve fatigue, stress, mood, anxiety, or depression versus placebo.",
            "plain_description": "No broad mood or fatigue advantage appeared over placebo.",
            "methodology_summary": "Secondary scales were analyzed over 4 weeks.",
            "study_design": "causal_experiment",
            "proves_causation": True,
            "key_caveat": "Baseline mood symptoms were relatively low.",
            "evidence_quote": "No statistically significant differences were observed for fatigue, stress, mood, anxiety, or depression.",
            "citation_pages": [2],
            "topics": ["Mood"],
        },
        {
            "framing": "In a 4-week randomized trial",
            "claim_text": "An improvement of at least 6 ISI points occurred in 26 magnesium versus 15 placebo participants.",
            "plain_description": "More supplement recipients crossed a 6-point threshold.",
            "methodology_summary": "Responders were counted descriptively at week 4.",
            "study_design": "causal_experiment",
            "proves_causation": True,
            "key_caveat": "Those responder counts were reported without a formal statistical test in the text.",
            "evidence_quote": "In our study, 26 versus 15 participants improved by at least 6 points (data not shown).",
            "citation_pages": [2],
            "topics": ["Insomnia"],
        },
    ]

    async def _fake_extract_llm(*args: Any, **kwargs: Any) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        return None, raw_items

    monkeypatch.setattr("app.agents.fact_extractor._call_llm_for_analysis_and_facts", _fake_extract_llm)
    cfg = Settings(paper_store_backend="local", search_engine_backend="dynamodb")
    model_factory = ModelProviderFactory(cfg)
    facts = await extract_and_verify_paper_facts(
        doc_a,
        settings=cfg,
        model_factory=model_factory,
        decision_service=_FakeDecisionVerifier(),
        use_llm=True,
    )
    assert len(facts) == 3
    assert facts[0].proves_causation is True
    assert facts[1].proves_causation is False  # null finding
    assert facts[2].proves_causation is False  # untested responder count

    # 2. _resolve_combined_evidence_quote must NOT attach another paper's page onto primary_paper_id.
    other_fact = PaperFact(
        paper_id="other-paper",
        paper_title="Other Sleep Trial",
        claim_text="No serious adverse events were observed in the other trial.",
        evidence_quote="There were no reports of any serious adverse events in the trial, although two participants in the placebo group withdrew.",
        citation_pages=[9],
    ).ensure_defaults()
    q_text, q_pages = _resolve_combined_evidence_quote(
        raw_quote=other_fact.evidence_quote,
        claim_text="Short-term trials showed no serious adverse events, though older-adult safety reporting was incomplete.",
        supporting_ids=["primary-meta", "other-paper"],
        eligible_new_facts=[],
        related_facts=[other_fact],
        related_passages=[],
        primary_paper_id="primary-meta",
    )
    assert "no reports of any serious adverse events" in q_text
    assert q_pages == []  # Never misattribute page 9 of other-paper to primary-meta

    # 3. Contested cross-paper synthesis keeps supporting_paper_ids and contradicting_paper_ids disjoint.
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    doc_b = PaperDocument(
        metadata=PaperMetadata(
            paper_id="rct-b",
            title="Crossover Pilot Mood Trial",
            source_type="link",
            source_ref="https://example.org/b.pdf",
            content_type="application/pdf",
            page_count=2,
            char_count=600,
        ),
        pages=[
            PaperPage(page_number=1, text="Abstract of Crossover Pilot Mood Trial."),
            PaperPage(
                page_number=2,
                text="Significant improvements for Tension, Anger, and Depression subscales on POMS were found versus placebo.",
            ),
        ],
    )
    await store.asave(doc_a)
    await store.asave(doc_b)
    fact_store = LocalFactStore(tmp_path)
    saved_a = fact_store.upsert_fact(facts[1])
    fact_b = PaperFact(
        paper_id="rct-b",
        paper_title="Crossover Pilot Mood Trial",
        claim_text="Upgraded Magnesium improved POMS tension, anger, and depression scores versus placebo.",
        evidence_quote="Significant improvements for Tension, Anger, and Depression subscales on POMS were found versus placebo.",
        citation_pages=[2],
        verification_status="verified",
    ).ensure_defaults()
    saved_b = fact_store.upsert_fact(fact_b)

    synth_payload = json.dumps(
        {
            "combined_facts": [
                {
                    "relationship": "contested",
                    "framing": "Across 2 randomized trials in adults with poor sleep",
                    "claim_text": "A 31-person crossover pilot reported lower tension, anger, and depression scores on POMS with Upgraded Magnesium, whereas a 155-person magnesium bisglycinate trial found no significant mood, anxiety, stress, or fatigue benefit over placebo.",
                    "plain_description": "Evidence on whether magnesium improves mood in poor sleepers is mixed across small and larger trials.",
                    "methodology_summary": "One trial used a 2-week crossover design in 31 adults; the other used a 4-week parallel RCT in 155 adults.",
                    "key_caveat": "Different formulations, doses, durations, and baseline mood levels limit direct comparison.",
                    "study_design": "causal_experiment",
                    "proves_causation": True,
                    "supporting_paper_ids": ["rct-b", "rct-a"],
                    "contradicting_paper_ids": ["rct-a"],
                    "revision_note": "The pilot challenges the larger trial's null mood finding.",
                    "evidence_quote": saved_b.evidence_quote,
                    "topics": ["Mood", "Sleep Quality"],
                }
            ]
        }
    )

    async def _fake_synth_llm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return json.loads(synth_payload)

    async def _fake_related(*args: Any, **kwargs: Any) -> RelatedEvidence:
        return RelatedEvidence(facts=[saved_a])

    monkeypatch.setattr("app.agents.fact_extractor._call_structured_json_llm", _fake_synth_llm)
    monkeypatch.setattr("app.agents.fact_extractor.find_related_evidence", _fake_related)

    synth = await synthesize_cross_paper_facts(
        new_doc=doc_b,
        new_facts=[saved_b],
        paper_store=store,
        fact_store=fact_store,
        settings=cfg,
        model_factory=model_factory,
        decision_service=_FakeDecisionVerifier(),
        use_llm=True,
    )
    assert len(synth.combined_facts) == 1
    cf = synth.combined_facts[0]
    assert cf.fact_status == "contested"
    assert cf.proves_causation is False
    assert cf.supporting_paper_ids == ["rct-b"]
    assert cf.contradicting_paper_ids == ["rct-a"]
    assert set(cf.supporting_paper_ids).isdisjoint(set(cf.contradicting_paper_ids))
    assert cf.citation_pages == [2]


def test_feed_orders_by_publication_year_then_date_added(tmp_path: Path) -> None:
    now = 1_798_000_000_000  # December 2026
    rows = [
        ("old-new", "LEE ET AL., NEURIPS 2024, 2019", [], now),
        ("combined", "KIM ET AL., 2015", ["KIM ET AL., 2015", "PARK ET AL., CELL, 2023"], now - 5),
        ("undated", "SCHULER ET AL., PREPRINT", [], now),
        ("this-year", "PARK ET AL., 2026", [], now - 1),
        ("under-review", "VARDI ET AL., ICLR, 2027", [], now - 2),
    ]
    facts = [
        PaperFact(
            fact_id=fid,
            paper_id=fid,
            paper_title="Title",
            framing="In a trial",
            claim_text="A finding.",
            citation_short=cite,
            supporting_citations=cites,
            verification_status="verified",
            created_at_ms=added,
        )
        for fid, cite, cites, added in rows
    ]
    cards = rank_feed_facts(facts, LocalInterestStore(tmp_path).get_profile("u"), now_ms=now)
    assert [(c.fact_id, c.published_year) for c in cards] == [
        ("this-year", 2026),
        ("under-review", 2026),
        ("combined", 2023),
        ("old-new", 2019),
        ("undated", 0),
    ]


def test_feed_shows_the_best_fact_of_each_paper(tmp_path: Path) -> None:
    def fact(fid: str, paper: str, rating: int, **extra: object) -> PaperFact:
        return PaperFact(
            fact_id=fid,
            paper_id=paper,
            paper_title="Title",
            framing="In a trial",
            claim_text=f"Finding {fid}.",
            evidence_rating=rating,
            created_at_ms=1_000,
            **{"verification_status": "verified", **extra},
        )

    facts = [
        fact("a-weak", "a", 2),
        fact("a-best", "a", 5),
        fact("a-hidden", "a", 3),
        fact("a-old", "a", 5, fact_status="superseded"),
        fact("a-bad", "a", 5, verification_status="rejected"),
        fact("b-only", "b", 3),
    ]
    profile = UserInterestProfile(dismissed_fact_ids=["a-hidden"])
    cards = rank_feed_facts(facts, profile, one_per_paper=True)
    assert {(c.fact_id, c.related_count) for c in cards} == {("a-best", 1), ("b-only", 0)}
    # A search shows the matching fact, even when the paper has a better one.
    hits = rank_feed_facts(facts, profile, one_per_paper=True, query="weak")
    assert [(c.fact_id, c.related_count) for c in hits] == [("a-weak", 1)]

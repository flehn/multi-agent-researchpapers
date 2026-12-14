"""Tests for switchable main models, user interest profiles, verified PaperFacts, and Knowledge Feed."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from app.agents.decisions import ClaimVerificationItem, ClaimVerificationSummary
from app.agents.fact_extractor import extract_and_verify_paper_facts
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app as create_agent_app
from fastapi.testclient import TestClient
from paper_core.auth import AuthenticatedUser
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import (
    LocalFactStore,
    LocalInterestStore,
    PaperFact,
    extract_topics_from_chat_turn,
    extract_topics_from_paper,
    format_short_citation,
    rank_feed_facts,
)
from paper_core.models import (
    AVAILABLE_MAIN_MODELS,
    DEFAULT_MAIN_MODEL_ID,
    GEMINI_NEON_MODEL_ID,
    NEMOTRON_ULTRA_MODEL_ID,
    PaperAnalysis,
    PaperDocument,
    PaperMetadata,
    PaperPage,
    normalize_selectable_model_id,
)

_BFF_MAIN_PATH = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
_bff_spec = importlib.util.spec_from_file_location("bff_main_feed_test", _BFF_MAIN_PATH)
assert _bff_spec is not None and _bff_spec.loader is not None
_bff_mod = importlib.util.module_from_spec(_bff_spec)
sys.modules["bff_main_feed_test"] = _bff_mod
_bff_spec.loader.exec_module(_bff_mod)
create_bff_app = _bff_mod.create_app


class _FakeDecisionVerifier:
    """Deterministic gemini-decision-1 stub for verifying PaperFact claims."""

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
        lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
        return await self.verify_claims_list(claims=lines, evidence_docs=evidence_docs)

    async def verify_claims_list(
        self, *, claims: list[str], evidence_docs: list[dict[str, Any]]
    ) -> ClaimVerificationSummary | None:
        self.calls.append(list(claims))
        items: list[ClaimVerificationItem] = []
        for claim in claims:
            if self.reject_substring.lower() in claim.lower():
                items.append(
                    ClaimVerificationItem(
                        claim=claim,
                        supported_probability=0.12,
                        confidence=0.95,
                        verdict="unsupported",
                    )
                )
            else:
                items.append(
                    ClaimVerificationItem(
                        claim=claim,
                        supported_probability=0.94,
                        confidence=0.91,
                        verdict="supported",
                    )
                )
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
            summary=(
                "A meta-analysis of randomized crossover trials found that a whey protein preload "
                "consumed 15-30 minutes before meals significantly blunts post-meal glucose spikes."
            ),
            key_findings=[
                "A protein powder preload before meals reduced post-meal blood sugar peak by 25 mg/dL on average across randomized crossover trials.",
                "Consuming 15 to 30 grams of whey protein before carbohydrates slowed gastric emptying and increased GLP-1 secretion by 40%.",
                "Effects were strongest in adults with impaired glucose tolerance and type 2 diabetes.",
            ],
            topics=["Nutrition", "Blood Sugar", "Protein", "Metabolic Health"],
            study_type="meta-analysis of randomized crossover trials",
            sample_size="n = 310 across 12 crossover trials",
            limitations=["Most included trials were acute single-meal studies rather than multi-year outcomes."],
        ),
    )
    pages = [
        PaperPage(
            page_number=1,
            text=(
                "Khalil et al., Am J Clin Nutr 2023. In a meta-analysis of 12 randomized crossover "
                "trials (n=310), a protein powder preload before meals reduced post-meal blood "
                "sugar peak by 25 mg/dL on average (p < 0.001). Preload doses of 15-30g slowed "
                "gastric emptying and increased GLP-1 secretion by 40%."
            ),
        )
    ]
    return PaperDocument(metadata=meta, pages=pages)


def test_default_model_and_selectable_model_normalization() -> None:
    cfg = Settings()
    assert cfg.model_provider == "openrouter"
    assert cfg.active_model_id == DEFAULT_MAIN_MODEL_ID == "meta/muse-ember-1.1:free"
    assert [m.id for m in AVAILABLE_MAIN_MODELS] == [
        DEFAULT_MAIN_MODEL_ID,
        NEMOTRON_ULTRA_MODEL_ID,
        GEMINI_NEON_MODEL_ID,
    ]

    assert normalize_selectable_model_id(None) is None
    assert normalize_selectable_model_id("meta/muse-ember-1.1:free") == DEFAULT_MAIN_MODEL_ID
    assert (
        normalize_selectable_model_id(
            "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free"
        )
        == NEMOTRON_ULTRA_MODEL_ID
    )
    assert normalize_selectable_model_id("gemini-4-neon") == GEMINI_NEON_MODEL_ID

    with pytest.raises(ValueError, match="Unsupported model_id"):
        normalize_selectable_model_id("openai/gpt-99-unlisted")

    factory = ModelProviderFactory(cfg)
    assert factory.resolve_effective_model() == ("openrouter", DEFAULT_MAIN_MODEL_ID)
    assert factory.supports_inline_pdf_blocks() is False
    assert factory.resolve_effective_model(model_id_override=NEMOTRON_ULTRA_MODEL_ID) == (
        "openrouter",
        NEMOTRON_ULTRA_MODEL_ID,
    )
    assert factory.supports_inline_pdf_blocks(NEMOTRON_ULTRA_MODEL_ID) is False
    assert factory.resolve_effective_model(model_id_override=GEMINI_NEON_MODEL_ID) == (
        "gemini",
        GEMINI_NEON_MODEL_ID,
    )
    assert factory.supports_inline_pdf_blocks(GEMINI_NEON_MODEL_ID) is True


def test_citation_and_passive_interest_extraction() -> None:
    doc = _sample_nutrition_doc()
    citation = format_short_citation(
        authors=doc.metadata.analysis.authors if doc.metadata.analysis else [],
        journal="Am J Clin Nutr",
        publication_year=2023,
    )
    assert citation == "KHALIL ET AL., AM J CLIN NUTR, 2023"

    paper_topics = extract_topics_from_paper(doc.metadata)
    assert "Nutrition" in paper_topics
    assert "Blood Sugar" in paper_topics

    chat_topics = extract_topics_from_chat_turn(
        "How does protein before meals affect blood sugar and sleep?",
        cited_papers=[doc.metadata],
    )
    assert "Nutrition" in chat_topics
    assert "Sleep" in chat_topics


@pytest.mark.asyncio
async def test_fact_extraction_decision_verification_and_backfill(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local", openrouter_api_key="")
    store = create_local_dynamodb_paper_store(tmp_path)
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    verifier = _FakeDecisionVerifier()

    doc = _sample_nutrition_doc()
    await store.asave(doc)

    # Extract & verify deterministically (use_llm=False) with gemini-decision-1 stub
    extracted = await extract_and_verify_paper_facts(
        doc,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=verifier,
        use_llm=False,
    )
    assert 2 <= len(extracted) <= 5
    assert all(f.verification_status == "verified" for f in extracted)
    assert all(f.citation_short == "KHALIL ET AL., AM J CLIN NUTR, 2023" for f in extracted)
    assert all(f.visual_theme == "nutrition" for f in extracted)
    assert verifier.calls, "gemini-decision-1 verifier must be invoked on extracted facts"

    # Now test backfill via AgentSystemFactory
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        decision_service=verifier,
        paper_search_mcp_client=None,
    )
    summary = await system.backfill_facts(use_llm=False)
    assert summary.papers_scanned == 1
    assert summary.papers_processed == 1
    assert summary.facts_created >= 2
    assert summary.facts_verified == summary.facts_created

    # Second backfill skips already-processed papers unless force=True
    second = await system.backfill_facts(use_llm=False)
    assert second.papers_processed == 0
    assert second.papers_skipped_existing == 1


def test_user_interest_isolation_and_feed_ranking(tmp_path: Path) -> None:
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)

    nutr_fact = PaperFact(
        fact_id="f-nutr",
        paper_id="p-nutr",
        paper_title="Protein Preload Meta-Analysis",
        claim_text="In a meta-analysis of randomized crossover trials, a protein powder preload reduced blood sugar peak by 25 mg/dL.",
        highlight_phrase="a protein powder preload reduced blood sugar peak by 25 mg/dL",
        citation_short="KHALIL ET AL., AM J CLIN NUTR, 2023",
        study_design="meta_analysis",
        evidence_rating=5,
        proves_causation=True,
        topics=["Nutrition", "Blood Sugar"],
        verification_status="verified",
        verification_probability=0.95,
    )
    ai_fact = PaperFact(
        fact_id="f-ai",
        paper_id="p-ai",
        paper_title="Sparse Attention Scaling",
        claim_text="In a benchmark evaluation, sparse attention reduced inference latency by 42%.",
        highlight_phrase="sparse attention reduced inference latency by 42%",
        citation_short="CHEN ET AL., NEURIPS, 2025",
        study_design="benchmark_simulation",
        evidence_rating=4,
        topics=["Large Language Models", "AI"],
        verification_status="verified",
        verification_probability=0.91,
    )
    rejected_fact = PaperFact(
        fact_id="f-bad",
        paper_id="p-nutr",
        paper_title="Protein Preload Meta-Analysis",
        claim_text="Hallucinated claim rejected by gemini-decision-1.",
        topics=["Nutrition"],
        verification_status="rejected",
        verification_probability=0.1,
    )
    fact_store.save_facts_for_paper("p-nutr", [nutr_fact, rejected_fact])
    fact_store.save_facts_for_paper("p-ai", [ai_fact])

    # User A follows Nutrition; User B follows AI
    profile_a = interest_store.add_explicit_interest("user-a", "Nutrition", pinned=True)
    profile_b = interest_store.add_explicit_interest("user-b", "Large Language Models", pinned=True)
    assert [i.label for i in profile_a.interests] == ["Nutrition"]
    assert [i.label for i in profile_b.interests] == ["Large Language Models"]

    all_facts = fact_store.list_facts()
    ranked_a = rank_feed_facts(all_facts, profile_a)
    ranked_b = rank_feed_facts(all_facts, profile_b)
    # Rejected facts never appear
    assert all(c.fact_id != "f-bad" for c in ranked_a)
    assert ranked_a[0].fact_id == "f-nutr"
    assert "Nutrition" in ranked_a[0].matched_interests
    assert ranked_b[0].fact_id == "f-ai"
    assert "Large Language Models" in ranked_b[0].matched_interests

    # Dismissing removes from feed; saving marks saved
    profile_a = interest_store.record_fact_feedback("user-a", ai_fact, "dismiss")
    profile_a = interest_store.record_fact_feedback("user-a", nutr_fact, "save")
    ranked_after = rank_feed_facts(all_facts, profile_a)
    assert [c.fact_id for c in ranked_after] == ["f-nutr"]
    assert ranked_after[0].saved is True


def test_agent_and_bff_feed_interests_and_model_switch_api(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local", openrouter_api_key="")
    store = create_local_dynamodb_paper_store(tmp_path)
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    verifier = _FakeDecisionVerifier()

    doc = _sample_nutrition_doc()
    store.save(doc)

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        decision_service=verifier,
        paper_search_mcp_client=None,
    )
    agent_app = create_agent_app(
        settings=cfg,
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        agent_system=system,
    )
    client = TestClient(agent_app)

    # /config exposes default OpenRouter model + 3 selectable models
    cfg_resp = client.get("/config")
    assert cfg_resp.status_code == 200
    model_cfg = cfg_resp.json()["model_and_agent"]
    assert model_cfg["active_model_id"] == DEFAULT_MAIN_MODEL_ID
    assert len(model_cfg["available_models"]) == 3

    # Unsupported model_id returns 400
    bad_model = client.post("/invocations", json={"prompt": "Hello", "model_id": "bad/model"})
    assert bad_model.status_code == 400

    # Backfill facts via /feed/backfill
    bf = client.post("/feed/backfill", json={"limit": 10})
    assert bf.status_code == 200
    bf_data = bf.json()
    assert bf_data["papers_processed"] == 1
    assert bf_data["facts_verified"] >= 2

    # Manage explicit interests + read /feed
    add_res = client.post("/interests", json={"label": "Nutrition", "pinned": True})
    assert add_res.status_code == 200
    assert any(i["slug"] == "nutrition" and i["pinned"] for i in add_res.json()["interests"])

    feed_res = client.get("/feed")
    assert feed_res.status_code == 200
    feed_data = feed_res.json()
    assert feed_data["total_verified_facts"] >= 2
    assert feed_data["papers_needing_backfill"] == 0
    assert len(feed_data["items"]) >= 2

    first_fact_id = feed_data["items"][0]["fact_id"]
    fb_res = client.post(f"/feed/{first_fact_id}/feedback", json={"action": "save"})
    assert fb_res.status_code == 200
    assert first_fact_id in fb_res.json()["saved_fact_ids"]

    # BFF test: forwards model_id and serves /api/feed + /api/feed/backfill + /api/config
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
                    ).encode("utf-8")
                }
            return {
                "response": json.dumps(
                    {
                        "response": "ok",
                        "session_id": body["session_id"],
                        "model_id": body.get("model_id") or DEFAULT_MAIN_MODEL_ID,
                        "timestamp_ms": 1,
                    }
                ).encode("utf-8")
            }

    class _StubVerifier:
        verifies_cryptographically = False

        def authenticate(self, _header: str | None) -> AuthenticatedUser:
            return AuthenticatedUser(user_id="user-bff-1", email="u@example.com")

    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test",
        require_auth=False,
        jwt_verifier=_StubVerifier(),  # type: ignore[arg-type]
        agentcore_client=_FakeAgentCoreClient(),
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
    )
    bff_client = TestClient(bff_app)

    bff_cfg = bff_client.get("/api/config")
    assert bff_cfg.status_code == 200
    assert bff_cfg.json()["model_and_agent"]["active_model_id"] == DEFAULT_MAIN_MODEL_ID

    inv = bff_client.post(
        "/api/invocations",
        json={
            "prompt": "Summarize protein preload trials",
            "model_id": "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free",
        },
    )
    assert inv.status_code == 200
    assert captured_payloads[-1]["model_id"] == NEMOTRON_ULTRA_MODEL_ID

    bff_feed = bff_client.get("/api/feed")
    assert bff_feed.status_code == 200
    assert len(bff_feed.json()["items"]) >= 2

    bff_bf = bff_client.post("/api/feed/backfill", json={"limit": 5})
    assert bff_bf.status_code == 200
    assert bff_bf.json()["facts_verified"] == 3


def test_bff_public_feed_access_and_protected_routes(tmp_path: Path) -> None:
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
            from fastapi import HTTPException

            if header == "Bearer valid-user-token":
                return AuthenticatedUser(user_id="signed-in-user", email="u@example.com")
            raise HTTPException(status_code=401, detail="Missing Bearer access token.")

    class _DummyRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            return {"response": b"{}"}

    origin_secret = "cf-shared-secret-123"
    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test",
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
    assert len(guest_data["items"]) == 1
    assert guest_data["items"][0]["fact_id"] == "f-public-1"
    assert guest_data["profile"]["interests"] == []

    # 3. Topic filtering works for guests
    topic_res = client.get(
        "/api/feed?topic=Nutrition", headers={"X-Origin-Verify": origin_secret}
    )
    assert topic_res.status_code == 200
    assert len(topic_res.json()["items"]) == 1

    # 4. Signed-in user still receives personalized interest profile on /api/feed
    authed_res = client.get(
        "/api/feed",
        headers={
            "X-Origin-Verify": origin_secret,
            "Authorization": "Bearer valid-user-token",
        },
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
        resp = client.request(
            method,
            path,
            json=body,
            headers={"X-Origin-Verify": origin_secret},
        )
        assert resp.status_code == 401, f"{method} {path} should require auth"


"""Offline unit and integration tests for the 5-stage + temporal adversarial fact-challenge workflow."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import pytest
from app.agents.decisions import (
    ChallengeCandidateScore,
    ChallengeScreeningSummary,
    ClaimVerificationItem,
    ClaimVerificationSummary,
    GeminiDecisionService,
)
from app.agents.fact_challenger import (
    build_adversarial_queries,
    challenge_existing_facts_with_new_paper,
    challenge_single_fact,
    check_fact_external_deltas,
)
from app.agents.fact_extractor import _coerce_candidate_facts
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.agents.registry import build_agents_overview
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient
from paper_core.batch_jobs import build_challenge_facts_payload_for_sqs
from paper_core.feed import (
    DynamoDBFactStore,
    FactWatchEntry,
    FalsifiabilityFrame,
    LocalFactStore,
    LocalInterestStore,
    PaperFact,
    rank_feed_facts,
)
from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata, PaperPage
from paper_core.traces import LocalTraceStore


class _FakePaperHit:
    def __init__(self, paper_id: str, title: str, text: str) -> None:
        self.metadata = {"paper_id": paper_id, "title": title}
        self.text = text


class _FakePaperStore:
    def __init__(self, docs: dict[str, PaperDocument], hits: list[_FakePaperHit] | None = None) -> None:
        self._docs = docs
        self._hits = hits or []

    async def aget(self, paper_id: str) -> PaperDocument | None:
        return self._docs.get(paper_id)

    async def aget_raw_bytes(self, _paper_id: str) -> bytes | None:
        return None

    async def asearch_memory(
        self,
        _query: str,
        *,
        max_search_results: int = 5,
        mode: str = "hybrid",
        excluded_paper_ids: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[_FakePaperHit]:
        excluded = set(excluded_paper_ids or [])
        return [h for h in self._hits if h.metadata["paper_id"] not in excluded][:max_search_results]


class _FakeDecisionService:
    def __init__(
        self,
        *,
        screen_scores: dict[str, float] | None = None,
        grounding_probs: dict[str, float] | None = None,
    ) -> None:
        self._screen_scores = screen_scores or {}
        self._grounding_probs = grounding_probs or {}

    async def screen_challenge_candidates(
        self,
        *,
        claim_text: str,
        scope_conditions: str = "",
        candidates: list[dict[str, Any]],
        min_tension_prob: float = 0.40,
    ) -> ChallengeScreeningSummary:
        scores: list[ChallengeCandidateScore] = []
        for cand in candidates:
            cid = str(cand["candidate_id"])
            prob = float(self._screen_scores.get(cid, 0.05))
            scores.append(
                ChallengeCandidateScore(
                    candidate_id=cid,
                    tension_probability=prob,
                    confidence=0.90,
                    shortlisted=prob >= min_tension_prob,
                )
            )
        return ChallengeScreeningSummary(scores=scores, latency_ms=12)

    async def verify_claims_list(
        self,
        *,
        claims: list[str],
        evidence_docs: list[dict[str, Any]],
    ) -> ClaimVerificationSummary:
        title = str((evidence_docs[0] if evidence_docs else {}).get("title") or "")
        prob = self._grounding_probs.get(title, 0.91)
        verdict = "supported" if prob >= 0.70 else ("uncertain" if prob >= 0.35 else "unsupported")
        return ClaimVerificationSummary(
            claims=[
                ClaimVerificationItem(
                    claim=c,
                    verdict=verdict,
                    supported_probability=prob,
                    confidence=0.92,
                )
                for c in claims
            ],
            latency_ms=8,
        )


def _make_morton_doc() -> PaperDocument:
    text = (
        "Protein supplementation beyond total intakes of 1.62 g/kg/day resulted in no further "
        "resistance training-induced gains in fat-free mass."
    )
    return PaperDocument(
        metadata=PaperMetadata(
            paper_id="morton-2018",
            title="A systematic review, meta-analysis and meta-regression of the effect of protein supplementation on resistance training-induced gains in muscle mass and strength in healthy adults",
            doi="10.1136/bjsports-2017-097608",
            source_type="link",
            source_ref="https://pmc.ncbi.nlm.nih.gov/articles/PMC5867436/",
            content_type="application/xml",
            page_count=1,
            char_count=len(text),
            analysis=PaperAnalysis(
                authors=["Robert W. Morton", "Stuart M. Phillips"],
                publication_year=2018,
                journal="British Journal of Sports Medicine",
                study_type="meta_analysis",
                sample_size="49 RCTs, 1,863 participants",
            ),
        ),
        pages=[PaperPage(page_number=1, text=text)],
    )


def _make_tagawa_doc() -> PaperDocument:
    text = (
        "In a multivariate spline model of 105 RCTs (5,402 subjects), lean body mass continued "
        "to increase from 0.5 to 3.5 g/kg/day with no hard plateau at 1.6 g/kg/day."
    )
    return PaperDocument(
        metadata=PaperMetadata(
            paper_id="tagawa-2020",
            title="Dose-response relationship between protein intake and muscle mass increase: a systematic review and meta-analysis of randomized controlled trials",
            doi="10.1093/nutrit/nuaa104",
            source_type="link",
            source_ref="https://academic.oup.com/nutritionreviews/article/79/1/66/5936522",
            content_type="application/pdf",
            page_count=1,
            char_count=len(text),
            analysis=PaperAnalysis(
                authors=["Ryoichi Tagawa", "Daiki Watanabe"],
                publication_year=2020,
                journal="Nutrition Reviews",
                study_type="meta_analysis",
                sample_size="105 RCTs, 5,402 participants",
            ),
        ),
        pages=[PaperPage(page_number=1, text=text)],
    )


def _make_morton_fact() -> PaperFact:
    return PaperFact(
        fact_id="fact-morton-plateau",
        paper_id="morton-2018",
        paper_title="Morton et al. (2018) Protein Meta-Analysis",
        citation_short="Morton et al. (2018)",
        source_doi="10.1136/bjsports-2017-097608",
        claim_text="Fat-free mass gains plateau at 1.62 g/kg/day of protein, with no further muscle gain above that threshold.",
        plain_description="Resistance-trained adults see muscle gains level off around 1.62 g/kg/day of protein.",
        key_caveat="Estimated using a two-phase breakpoint regression across 49 RCTs.",
        study_design="meta_analysis",
        evidence_rating=5,
        sample_size="49 RCTs, 1,863 participants",
        verification_status="verified",
        verification_probability=0.92,
        falsifiability=FalsifiabilityFrame(
            core_proposition="FFM gains plateau at 1.62 g/kg/day with zero benefit above",
            scope_conditions="healthy resistance-training adults; breakpoint regression; FFM",
            adversarial_queries=[
                "protein intake above 1.6 g/kg/day dose-response muscle mass meta-analysis",
                "high protein resistance training no plateau spline model",
            ],
            challenge_tier="high",
        ),
    ).ensure_defaults()


def test_stage1_falsifiability_frame_parsing_and_source_doi() -> None:
    """Stage 1 coercion parses falsifiability metadata and copies source_doi onto PaperFact."""
    doc = _make_morton_doc()
    raw_items = [
        {
            "headline": "Muscle gains plateau at 1.62 g/kg/day of protein",
            "claim_text": "Fat-free mass gains plateaued at 1.62 g/kg/day with no additional benefit beyond that intake.",
            "plain_description": "Eating more than about 1.6 g/kg/day of protein did not add extra muscle in this review.",
            "key_caveat": "Uses a two-phase breakpoint model across 49 trials.",
            "practical_implication": "Targeting 1.6 g/kg/day captures most strength-training muscle gains.",
            "study_design": "meta_analysis",
            "evidence_rating": 5,
            "topics": ["protein-intake", "hypertrophy"],
            "falsifiability": {
                "core_proposition": "FFM gains stop increasing above 1.62 g/kg/day",
                "scope_conditions": "healthy adults doing resistance training",
                "adversarial_queries": [
                    "protein intake > 1.6 g/kg/day lean body mass spline meta-analysis",
                    "high protein 2.2 3.4 g/kg/day resistance training body composition",
                ],
                "challenge_tier": "high",
            },
        }
    ]
    facts = _coerce_candidate_facts(doc, raw_items)
    assert len(facts) == 1
    f = facts[0]
    assert f.source_doi == "10.1136/bjsports-2017-097608"
    assert f.challenge_status == "unchallenged"
    assert f.falsifiability is not None
    assert f.falsifiability.challenge_tier == "high"
    assert len(f.falsifiability.adversarial_queries) == 2
    assert build_adversarial_queries(f)[0].startswith("protein intake > 1.6")


def test_fact_watchlist_schedule_list_due_and_remove(tmp_path: Path) -> None:
    """LocalFactStore and DynamoDBFactStore manage FACT_WATCH#DUE entries cleanly."""
    local_store = LocalFactStore(tmp_path)
    local_store.schedule_fact_watch(
        FactWatchEntry(
            fact_id="f-early",
            paper_id="p-1",
            due_at_ms=1000,
            challenge_tier="high",
            source_doi="10.1000/a",
        )
    )
    local_store.schedule_fact_watch(
        FactWatchEntry(
            fact_id="f-later",
            paper_id="p-2",
            due_at_ms=5000,
            challenge_tier="standard",
        )
    )
    due = local_store.list_due_fact_watches(now_ms=2000, limit=10)
    assert [w.fact_id for w in due] == ["f-early"]

    # Rescheduling updates due_at_ms without leaving duplicate entries
    local_store.schedule_fact_watch(
        FactWatchEntry(fact_id="f-early", paper_id="p-1", due_at_ms=9000, challenge_tier="high")
    )
    assert local_store.list_due_fact_watches(now_ms=2000, limit=10) == []
    assert [w.fact_id for w in local_store.list_due_fact_watches(now_ms=9999, limit=10)] == [
        "f-later",
        "f-early",
    ]
    local_store.remove_fact_watch("f-early")
    assert [w.fact_id for w in local_store.list_due_fact_watches(now_ms=9999, limit=10)] == ["f-later"]

    # DynamoDB single-table key layout check (mocked table)
    stored: list[dict[str, Any]] = []
    deleted: list[dict[str, Any]] = []

    class _FakeTable:
        def query(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("IndexName") == "GSI1":
                return {"Items": [it for it in stored if it.get("GSI1PK") == "FACT_WATCH_ID#f-ddb"]}
            return {"Items": list(stored)}

        def put_item(self, Item: dict[str, Any]) -> None:
            stored.append(Item)

        def delete_item(self, Key: dict[str, Any]) -> None:
            deleted.append(Key)

    ddb_store = DynamoDBFactStore.__new__(DynamoDBFactStore)
    ddb_store._table = _FakeTable()
    ddb_store.schedule_fact_watch(
        FactWatchEntry(fact_id="f-ddb", paper_id="p-ddb", due_at_ms=1700000000000, challenge_tier="high")
    )
    assert len(stored) == 1
    assert stored[0]["PK"] == "FACT_WATCH#DUE"
    assert stored[0]["SK"] == "DUE#1700000000000#f-ddb"
    assert stored[0]["GSI1PK"] == "FACT_WATCH_ID#f-ddb"
    ddb_due = ddb_store.list_due_fact_watches(now_ms=1800000000000, limit=10)
    assert len(ddb_due) == 1 and ddb_due[0].fact_id == "f-ddb"
    ddb_store.remove_fact_watch("f-ddb")
    assert deleted and deleted[0]["SK"] == "DUE#1700000000000#f-ddb"


@pytest.mark.asyncio
async def test_stages_3a_3c_4a_4b_contested_grounding_and_preprint_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full internal challenge flow, Stage 4B ungrounded filtering, and anti-overcorrection."""
    morton_doc = _make_morton_doc()
    tagawa_doc = _make_tagawa_doc()
    fact_store = LocalFactStore(tmp_path)
    morton_fact = fact_store.upsert_fact(_make_morton_fact())

    paper_store = _FakePaperStore(
        docs={"morton-2018": morton_doc, "tagawa-2020": tagawa_doc},
        hits=[
            _FakePaperHit(
                "tagawa-2020",
                tagawa_doc.metadata.title,
                tagawa_doc.pages[0].text,
            )
        ],
    )
    decision = _FakeDecisionService(
        screen_scores={
            "lib_tagawa-2020": 0.88,
            "ext_hallucinated": 0.65,
        },
        grounding_probs={
            tagawa_doc.metadata.title: 0.93,
            "Hallucinated Paper Title": 0.14,  # Dropped by Stage 4B!
        },
    )

    async def _fake_adjudicator(**_kwargs: Any) -> dict[str, Any]:
        return {
            "challenge_status": "contested",
            "reconciled_takeaway": (
                "~1.6 g/kg/day is a solid practical floor rather than a proven hard ceiling; "
                "larger spline models suggest smaller but nonzero gains at higher intakes."
            ),
            "challenges": [
                {
                    "candidate_id": "lib_tagawa-2020",
                    "challenge_type": "direct_contradiction",
                    "study_design": "meta_analysis",
                    "sample_size": "105 RCTs, 5,402 participants",
                    "relative_strength": "comparable",
                    "why_it_challenges": (
                        "Tagawa et al. (2020) modeled 105 RCTs with a multivariate spline and found "
                        "lean body mass kept rising up to 3.5 g/kg/day with no hard plateau at 1.6 g/kg/day."
                    ),
                    "why_they_differ": "Uses continuous spline modeling on 105 RCTs instead of a 2-phase breakpoint on 49 RCTs.",
                    "evidence_snippet": "lean body mass continued to increase from 0.5 to 3.5 g/kg/day",
                },
                {
                    "candidate_id": "ext_hallucinated",
                    "challenge_type": "direct_contradiction",
                    "study_design": "causal_experiment",
                    "relative_strength": "comparable",
                    "why_it_challenges": "Claims protein has zero effect on muscle mass in any human trial.",
                    "why_they_differ": "Fabricated claim.",
                },
            ],
        }

    monkeypatch.setattr("app.agents.fact_challenger._call_structured_json_llm", _fake_adjudicator)

    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local", enable_decision_model=False)
    res = await challenge_single_fact(
        fact=morton_fact,
        paper_store=paper_store,
        fact_store=fact_store,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=decision,  # type: ignore[arg-type]
        include_external=False,
        trigger="initial",
        extra_candidates=[
            {
                "candidate_id": "ext_hallucinated",
                "source_scope": "external_abstract",
                "title": "Hallucinated Paper Title",
                "text": "This paper actually studied vitamin D absorption in winter.",
            }
        ],
    )

    assert res.previous_status == "unchallenged"
    assert res.new_status == "contested"
    assert res.new_challenges_added == 1  # Hallucinated one dropped by Stage 4B!
    assert len(res.fact.challenges) == 1
    assert res.fact.challenges[0].paper_id == "tagawa-2020"
    assert res.fact.challenges[0].grounding_probability == pytest.approx(0.93)
    assert "tagawa-2020" in res.fact.contradicting_paper_ids
    assert "tagawa-2020" not in res.fact.supporting_paper_ids
    assert res.fact.fact_status == "contested"
    assert res.fact.challenge_version == 1
    assert "practical floor" in res.fact.reconciled_takeaway
    assert res.fact.next_challenge_after_ms is not None
    assert len(res.fact.challenge_history) == 1

    # Anti-overcorrection guard: a single weaker preprint proposing 'contested' stays 'nuanced'
    morton_fact2 = fact_store.upsert_fact(_make_morton_fact().model_copy(update={"fact_id": "fact-preprint-guard"}))

    async def _fake_weak_preprint_adjudicator(**_kwargs: Any) -> dict[str, Any]:
        return {
            "challenge_status": "contested",
            "reconciled_takeaway": "A small preprint suggests higher intakes may help trained lifters.",
            "challenges": [
                {
                    "candidate_id": "ext_small_preprint",
                    "challenge_type": "direct_contradiction",
                    "study_design": "correlational",
                    "relative_strength": "weaker",
                    "why_it_challenges": "Small preprint (n=18) reported higher LBM at 2.8 g/kg/day.",
                    "why_they_differ": "Unreviewed small sample.",
                }
            ],
        }

    monkeypatch.setattr("app.agents.fact_challenger._call_structured_json_llm", _fake_weak_preprint_adjudicator)
    res_preprint = await challenge_single_fact(
        fact=morton_fact2,
        paper_store=_FakePaperStore(docs={}),
        fact_store=fact_store,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=_FakeDecisionService(
            screen_scores={"ext_small_preprint": 0.80},
            grounding_probs={"Small Unreviewed Preprint": 0.88},
        ),  # type: ignore[arg-type]
        include_external=False,
        extra_candidates=[
            {
                "candidate_id": "ext_small_preprint",
                "source_scope": "external_abstract",
                "title": "Small Unreviewed Preprint",
                "is_preprint": True,
                "text": "In 18 lifters, 2.8 g/kg/day yielded slightly higher LBM.",
            }
        ],
    )
    assert res_preprint.new_status == "nuanced"


@pytest.mark.asyncio
async def test_stage3b_external_openalex_retraction_and_delta_filter(tmp_path: Path) -> None:
    """Stage 3B deterministic OpenAlex/EuropePMC lookup detects retractions and applies since_ms delta."""
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        url = unquote(str(request.url))
        seen_urls.append(url)
        if "api.openalex.org/works/https://doi.org/" in url:
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W2754987654",
                    "doi": "https://doi.org/10.1136/bjsports-2017-097608",
                    "is_retracted": True,
                },
            )
        if "api.openalex.org/works" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W3094123456",
                            "doi": "https://doi.org/10.1093/nutrit/nuaa104",
                            "title": "Dose-response relationship between protein intake and muscle mass increase",
                            "publication_year": 2020,
                            "type": "review",
                            "authorships": [{"author": {"display_name": "Ryoichi Tagawa"}}],
                            "abstract_inverted_index": {
                                "Lean": [0],
                                "body": [1],
                                "mass": [2],
                                "increased": [3],
                                "dose-dependently": [4],
                                "up": [5],
                                "to": [6],
                                "3.5": [7],
                                "g/kg/day.": [8],
                            },
                            "open_access": {"oa_url": "https://europepmc.org/articles/PMC7727026"},
                        }
                    ]
                },
            )
        if "ebi.ac.uk/europepmc" in url:
            return httpx.Response(200, json={"resultList": {"result": []}})
        return httpx.Response(404)

    fact = _make_morton_fact()
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        cands, meta = await check_fact_external_deltas(
            fact=fact,
            since_ms=1704067200000,  # 2024-01-01
            http_client=client,
        )
        assert meta["retraction_detected"] is True
        assert meta["source_openalex_id"] == "W2754987654"
        assert any(c.get("is_integrity_alert") for c in cands)
        assert any("Lean body mass increased" in c.get("text", "") for c in cands)
        assert any("from_publication_date:2024-01-01" in u for u in seen_urls)

        # Full single-fact challenge with retraction guarantees 'weakened' even with use_llm=False
        fact_store = LocalFactStore(tmp_path)
        stored_fact = fact_store.upsert_fact(fact)
        cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local", enable_decision_model=False)
        res = await challenge_single_fact(
            fact=stored_fact,
            paper_store=_FakePaperStore(docs={}),
            fact_store=fact_store,
            settings=cfg,
            model_factory=ModelProviderFactory(cfg),
            include_external=True,
            trigger="scheduled_delta",
            delta_only=True,
            http_client=client,
            use_llm=False,
        )
        assert res.retraction_detected is True
        assert res.new_status == "weakened"
        assert any(c.challenge_type == "integrity_alert" for c in res.fact.challenges)


@pytest.mark.asyncio
async def test_bidirectional_late_arrival_challenge_and_evidence_updated_badge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When Tagawa arrives later, Morton's saved fact gets challenged and shows evidence_updated=True."""
    fact_store = LocalFactStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    morton_fact = fact_store.upsert_fact(_make_morton_fact())

    # User saves Morton's fact at challenge_version=0
    profile = interest_store.record_fact_feedback(
        user_id="user-alice",
        fact=morton_fact,
        action="save",
    )
    assert profile.saved_fact_versions[morton_fact.fact_id] == 0
    cards_before = rank_feed_facts([morton_fact], profile, limit=5)
    assert cards_before[0].evidence_updated is False

    # Later, Tagawa arrives and challenges existing Morton fact
    tagawa_doc = _make_tagawa_doc()
    tagawa_fact = PaperFact(
        fact_id="fact-tagawa-spline",
        paper_id="tagawa-2020",
        paper_title=tagawa_doc.metadata.title,
        citation_short="Tagawa et al. (2020)",
        claim_text="Lean body mass continued to increase from 0.5 to 3.5 g/kg/day with no hard plateau at 1.6 g/kg/day.",
        verification_status="verified",
    ).ensure_defaults()
    paper_store = _FakePaperStore(
        docs={"morton-2018": _make_morton_doc(), "tagawa-2020": tagawa_doc},
        hits=[_FakePaperHit("morton-2018", "Morton et al. (2018)", "plateau at 1.62 g/kg/day")],
    )

    async def _fake_reverse_adjudicator(**_kwargs: Any) -> dict[str, Any]:
        return {
            "challenge_status": "contested",
            "reconciled_takeaway": "Newer 105-RCT spline analysis challenges the hard 1.62 g/kg/day plateau.",
            "challenges": [
                {
                    "candidate_id": "lib_tagawa-2020",
                    "challenge_type": "direct_contradiction",
                    "study_design": "meta_analysis",
                    "relative_strength": "stronger",
                    "why_it_challenges": "Larger 105-RCT spline analysis found continuous LBM gains up to 3.5 g/kg/day.",
                    "why_they_differ": "Continuous spline model vs. breakpoint regression.",
                }
            ],
        }

    monkeypatch.setattr("app.agents.fact_challenger._call_structured_json_llm", _fake_reverse_adjudicator)
    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local", enable_decision_model=False)
    reverse_results = await challenge_existing_facts_with_new_paper(
        new_doc=tagawa_doc,
        new_facts=[tagawa_fact],
        paper_store=paper_store,
        fact_store=fact_store,
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        decision_service=_FakeDecisionService(
            screen_scores={"lib_tagawa-2020": 0.91},
            grounding_probs={tagawa_doc.metadata.title: 0.94},
        ),  # type: ignore[arg-type]
    )
    assert len(reverse_results) == 1
    updated_morton = fact_store.get_fact(morton_fact.fact_id)
    assert updated_morton is not None
    assert updated_morton.challenge_status == "contested"
    assert updated_morton.challenge_version == 1
    assert updated_morton.challenges[0].trigger == "new_library_paper"

    # Saved user now sees evidence_updated=True on Morton's feed card!
    cards_after = rank_feed_facts([updated_morton], profile, limit=5)
    assert cards_after[0].evidence_updated is True


@pytest.mark.asyncio
async def test_decision_service_screen_challenge_candidates_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GeminiDecisionService.screen_challenge_candidates parses batched noul probabilities cleanly."""
    cfg = Settings(
        data_dir=str(tmp_path),
        paper_store_backend="local",
        enable_decision_model=True,
        gemini_api_key="test-key",
    )
    svc = GeminiDecisionService(cfg, ModelProviderFactory(cfg))

    from types import SimpleNamespace

    async def _fake_create_decision(
        *, input_payload: Any, questions: dict[str, Any], timeout_s: float
    ) -> tuple[dict[str, Any], int]:
        assert "tension_0" in questions and "tension_1" in questions
        return (
            {
                "tension_0": SimpleNamespace(noul=0.87, confidence=0.92),
                "tension_1": SimpleNamespace(noul=0.11, confidence=0.95),
            },
            42,
        )

    monkeypatch.setattr(svc, "_create_decision", _fake_create_decision)
    monkeypatch.setattr(svc, "_is_enabled", lambda: True)

    summary = await svc.screen_challenge_candidates(
        claim_text="Muscle gains plateau at 1.62 g/kg/day of protein.",
        candidates=[
            {"candidate_id": "tagawa", "title": "Tagawa 2020", "text": "No plateau; gains continue to 3.5 g/kg/day."},
            {"candidate_id": "corroborator", "title": "Corroborating Trial", "text": "Confirmed plateau at 1.6 g/kg/day."},
        ],
    )
    assert summary is not None
    assert summary.shortlisted_ids == ["tagawa"]
    by_id = {c.candidate_id: c for c in summary.scores}
    assert by_id["tagawa"].tension_probability == pytest.approx(0.87)
    assert by_id["corroborator"].shortlisted is False


def test_invocations_challenge_facts_worker_and_registry(tmp_path: Path) -> None:
    """Verify /invocations action=challenge_facts, SQS worker dispatch, and registry registration."""
    import importlib
    import sys

    from paper_core.dynamodb_store import create_local_dynamodb_paper_store
    from paper_core.embedder import LocalHashEmbedder

    cfg = Settings(data_dir=str(tmp_path), paper_store_backend="local", enable_decision_model=False)
    overview = build_agents_overview(cfg, paper_agent_system_prompt="test")
    assert any(a.agent_id == "fact_challenger" for a in overview.agents)

    paper_store = create_local_dynamodb_paper_store(tmp_path / "store", embedder=LocalHashEmbedder())
    fact_store = LocalFactStore(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)
    fact = fact_store.upsert_fact(_make_morton_fact())

    system = AgentSystemFactory(
        cfg,
        paper_store=paper_store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=interest_store,
        paper_search_mcp_client=None,
    )
    app = create_app(
        settings=cfg,
        paper_store=system.paper_store,
        trace_store=trace_store,
        fact_store=fact_store,
        interest_store=interest_store,
        agent_system=system,
    )
    client = TestClient(app)
    resp = client.post(
        "/invocations",
        json={
            "action": "challenge_facts",
            "fact_id": fact.fact_id,
            "user_id": "user-1",
            "metadata": {"include_external": False, "trigger": "user_requested"},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["challenge_facts"]["fact_id"] == fact.fact_id
    assert body["challenge_facts"]["facts_checked"] == 1
    assert body["challenge_facts"]["new_status"] == "robust"
    traces = [t for t in trace_store.list_traces(limit=10) if t.action == "challenge_facts"]
    assert len(traces) == 1 and traces[0].primary_agent == "fact_challenger"

    # Worker SQS dispatch + session stop
    worker_dir = str(Path(__file__).resolve().parents[1] / "worker")
    if worker_dir not in sys.path:
        sys.path.insert(0, worker_dir)
    worker = importlib.import_module("ingestion_worker")

    invocations: list[dict[str, Any]] = []
    stopped_sessions: list[str] = []

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            invocations.append({"session_id": kwargs["runtimeSessionId"], "payload": json.loads(kwargs["payload"])})
            return {
                "response": io.BytesIO(
                    json.dumps(
                        {
                            "challenge_facts": {
                                "facts_checked": 1,
                                "facts_updated": 1,
                                "new_challenges_added": 1,
                            }
                        }
                    ).encode("utf-8")
                )
            }

        def stop_runtime_session(self, **kwargs: Any) -> None:
            stopped_sessions.append(kwargs["runtimeSessionId"])

    sqs_body = build_challenge_facts_payload_for_sqs(
        fact_id=fact.fact_id,
        user_id="background",
        include_external=True,
        trigger="scheduled_delta",
        delta_only=True,
    )
    worker.process_record(
        {"body": sqs_body},
        table=None,
        agentcore_client=_FakeAgentCore(),
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
    )
    assert len(invocations) == 1
    assert invocations[0]["payload"]["action"] == "challenge_facts"
    assert invocations[0]["payload"]["fact_id"] == fact.fact_id
    assert invocations[0]["payload"]["metadata"]["delta_only"] is True
    assert len(stopped_sessions) == 1
    assert stopped_sessions[0] == invocations[0]["session_id"]


@pytest.mark.asyncio
async def test_stage3a_and_reverse_search_validate_with_real_dynamodb_paper_store(
    tmp_path: Path,
) -> None:
    """Regression test: real DynamoDBPaperStore.asearch_memory validates fact_challenge trace_source."""
    from app.agents.fact_challenger import _retrieve_internal_challenge_candidates
    from paper_core.dynamodb_store import create_local_dynamodb_paper_store
    from paper_core.embedder import LocalHashEmbedder

    paper_store = create_local_dynamodb_paper_store(tmp_path / "store", embedder=LocalHashEmbedder())
    fact_store = LocalFactStore(tmp_path / "facts")

    morton_doc = _make_morton_doc()
    tagawa_doc = _make_tagawa_doc()
    await paper_store.asave(morton_doc)
    await paper_store.asave(tagawa_doc)

    morton_fact = fact_store.upsert_fact(_make_morton_fact())
    tagawa_fact = fact_store.upsert_fact(
        PaperFact(
            fact_id="fact-tagawa-reg",
            paper_id="tagawa-2020",
            paper_title=tagawa_doc.metadata.title,
            citation_short="Tagawa et al. (2020)",
            claim_text="Lean body mass continued to increase up to 3.5 g/kg/day with no hard plateau at 1.6 g/kg/day.",
            verification_status="verified",
        ).ensure_defaults()
    )

    cands = await _retrieve_internal_challenge_candidates(
        fact=morton_fact,
        paper_store=paper_store,
        fact_store=fact_store,
    )
    assert any(c.get("paper_id") == "tagawa-2020" for c in cands)

    # Reverse trace_source="fact_challenge_reverse" must also validate cleanly
    rev_hits = await paper_store.asearch_memory(
        tagawa_fact.claim_text,
        max_search_results=4,
        mode="hybrid",
        excluded_paper_ids=["tagawa-2020"],
        trace_source="fact_challenge_reverse",
        record_trace=False,
    )
    assert any((getattr(h, "metadata", None) or {}).get("paper_id") == "morton-2018" for h in rev_hits)



@pytest.mark.asyncio
async def test_title_search_never_adopts_another_papers_doi_or_retraction() -> None:
    found = {"title": "Agentic Harness Engineering: Observability-Driven Evolution"}

    def _handler(request: httpx.Request) -> httpx.Response:
        if "api.openalex.org/works" in str(request.url):
            work = {
                "id": "https://openalex.org/W1",
                "ids": {"doi": "https://doi.org/10.48550/arxiv.2604.25850"},
                "is_retracted": True,
                **found,
            }
            return httpx.Response(200, json={"results": [work]})
        return httpx.Response(200, json={"resultList": {"result": []}})

    fact = _make_morton_fact().model_copy(
        update={
            "paper_title": "Effective Harnesses for Long-Running Agents",
            "source_doi": "",
            "source_openalex_id": "",
        }
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        _, meta = await check_fact_external_deltas(fact=fact, http_client=client)
        assert not meta["source_doi"] and not meta["source_openalex_id"]
        assert meta["retraction_detected"] is False

        found["title"] = "RETRACTED: Effective harnesses for long-running agents."
        _, meta = await check_fact_external_deltas(fact=fact, http_client=client)
        assert meta["source_doi"] == "10.48550/arxiv.2604.25850"
        assert meta["retraction_detected"] is True

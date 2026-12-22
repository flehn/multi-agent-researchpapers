"""Feedback loop for doubtful claims and their details."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.agents.decisions import GeminiDecisionService
from app.agents.fact_extractor import _rebuild_combined_fact, extract_and_verify_paper_facts
from app.agents.fact_repair import repair_doubtful_facts
from app.agents.models import ModelProviderFactory
from app.config import Settings
from paper_core.feed import PaperFact
from paper_core.models import PaperDocument, PaperMetadata, PaperPage

QUOTE = "In a survey of 48 adults, people who walked after dinner had 12% lower blood sugar."
PAPER_TEXT = f"{QUOTE} Nobody was assigned to walk. " * 4
CLAIM = "Walking after dinner reduces blood sugar by 12% in adults."
FIXED = "In a survey of 48 adults, walking after dinner was linked to 12% lower blood sugar."


def _raw(**extra: Any) -> dict[str, Any]:
    return {
        "claim_text": CLAIM,
        "study_design": "causal_experiment",
        "proves_causation": True,
        "evidence_rating": 5,
        "key_caveat": "Only a short survey.",
        "plain_description": "A short walk may be an easy habit to try.",
        "evidence_quote": QUOTE,
        **extra,
    }


class _Models:
    """Scripted OpenRouter: ``problems`` maps a claim to the questions it fails."""

    def __init__(self, problems: dict[str, set[str]], reply: Any) -> None:
        self.problems, self.reply = problems, reply
        self.rewrites: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/decisions"):
            return httpx.Response(200, json={"answers": self._answers(body["questions"])})
        self.rewrites.append(body["messages"][1]["content"])
        if isinstance(self.reply, int):
            return httpx.Response(self.reply)
        content = json.dumps({"facts": [{"id": "0", **self.reply}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def _answers(self, questions: dict[str, Any]) -> dict[str, Any]:
        claim = next((c for c in self.problems if c in json.dumps(questions)), "")
        answers = {}
        for key in questions:
            name = key.rpartition("_")[0]
            wrong = name in self.problems.get(claim, set())
            good_yes = name == "unsupported"  # asks whether the claim is supported
            answers[key] = {"noul": 0.95 if wrong != good_yes else 0.02}
        return answers


async def _run(
    monkeypatch: pytest.MonkeyPatch, models: _Models
) -> tuple[PaperFact, dict[str, Any]]:
    async def _extracted(*_: Any, **__: Any) -> tuple[None, list[dict]]:
        return None, [_raw()]

    async def _verified(facts: list[PaperFact], **_: Any) -> list[PaperFact]:
        return facts

    module = "app.agents.fact_extractor."
    monkeypatch.setattr(module + "_call_llm_for_analysis_and_facts", _extracted)
    monkeypatch.setattr(module + "_verify_facts_with_decision_model", _verified)
    cfg = Settings(
        openrouter_api_key="test-key",
        gemini_api_key="",
        paper_store_backend="local",
        enable_fact_intros=False,
    )
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p1",
            title="Walking after dinner",
            source_type="upload",
            source_ref="walking.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=len(PAPER_TEXT),
        ),
        pages=[PaperPage(page_number=1, text=PAPER_TEXT)],
    )
    traces: dict[str, dict] = {}
    wm = SimpleNamespace(record_trace=lambda _a, _k, name, **f: traces.__setitem__(name, f))
    async with httpx.AsyncClient(transport=httpx.MockTransport(models)) as client:
        factory = ModelProviderFactory(cfg)
        service = GeminiDecisionService(cfg, factory)
        service._openrouter_http_client = client
        [fact] = await extract_and_verify_paper_facts(
            doc,
            settings=cfg,
            model_factory=factory,
            decision_service=service,
            http_client=client,
            wm=wm,
        )
    return fact, traces["FactRepair"]


@pytest.mark.asyncio
async def test_objections_reach_the_writer_and_the_corrected_fact_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _Models(
        {CLAIM: {"causation_label", "study_type", "rating"}},
        {
            "claim_text": FIXED,
            "study_design": "correlational",
            "proves_causation": False,
            "evidence_rating": 2,
        },
    )
    fact, trace = await _run(monkeypatch, models)
    assert "Set proves_causation to false" in models.rewrites[0]
    assert "The evidence rating is too high" in models.rewrites[0]
    assert (fact.claim_text, fact.proves_causation, fact.evidence_rating) == (FIXED, False, 2)
    assert (fact.study_design, fact.study_design_label) == ("correlational", "Observational")
    assert fact.key_caveat == "Only a short survey."
    assert fact.falsifiability and fact.falsifiability.core_proposition == FIXED
    assert (trace["doubtful"], trace["improved"]) == (1, 1)
    assert trace["fixed_counts"] == {"causation_label": 1, "study_type": 1, "rating": 1}


@pytest.mark.asyncio
async def test_a_good_fact_is_not_rewritten(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _Models({}, {})
    fact, trace = await _run(monkeypatch, models)
    assert fact.claim_text == CLAIM and models.rewrites == []
    assert trace["doubtful"] == 0


@pytest.mark.asyncio
async def test_a_correction_that_makes_the_claim_wrong_is_not_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worse = "Walking after dinner raised blood sugar by 12% in 48 surveyed adults."
    models = _Models(
        {
            CLAIM: {"rating", "limits", "study_type", "meaning", "causation_label", "method"},
            worse: {"unsupported", "direction", "contradict", "scope", "condition"},
        },
        {"claim_text": worse},
    )
    fact, trace = await _run(monkeypatch, models)
    assert fact.claim_text == CLAIM
    assert trace["improved"] == 0


@pytest.mark.asyncio
async def test_doubtful_causation_label_is_removed_even_if_the_rewrite_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fact, trace = await _run(monkeypatch, _Models({CLAIM: {"causation_label"}}, 500))
    assert fact.claim_text == CLAIM and fact.proves_causation is False
    assert trace["causation_labels_removed"] == 1


@pytest.mark.asyncio
async def test_a_wrong_claim_names_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _Models(
        {CLAIM: {"unsupported", "scope", "condition", "contradict"}}, {"claim_text": FIXED}
    )
    fact, _ = await _run(monkeypatch, models)
    assert "The claim covers more than was tested." in models.rewrites[0]
    assert "wrong side" not in models.rewrites[0]
    assert fact.claim_text == FIXED


@pytest.mark.parametrize("drops_paper", [False, True])
@pytest.mark.asyncio
async def test_combined_fact_is_corrected_but_keeps_every_paper(drops_paper: bool) -> None:
    old = PaperFact(
        paper_id="p1",
        paper_title="Walking",
        claim_text="Walking after dinner reduces blood sugar in a survey and in a small trial.",
        highlight_phrase="reduces blood sugar in a survey and in a small trial",
        supporting_paper_ids=["p1", "p2"],
        study_design="causal_experiment",
        proves_causation=True,
        evidence_quote=QUOTE,
        fact_status="updated",
        version=3,
    )
    new_claim = "Walking after dinner was linked to lower blood sugar in a survey of 48 adults."
    asked: list[dict[str, Any]] = []

    async def _answer(*, state: list[str], questions: dict[str, Any], timeout_s: float) -> dict:
        asked.append(questions)
        repaired = new_claim in json.dumps(questions)
        answers = {}
        for key in questions:
            bad = key.startswith("causation_label") and not repaired
            good_yes = key.startswith(("unsupported", "reports_paper"))
            if key == "reports_paper1_0" and repaired and drops_paper:
                bad = True
            answers[key] = {"noul": 0.95 if bad != good_yes else 0.02}
        return answers

    async def _rewrite(_system: str, _user: str) -> dict:
        change = {"study_design": "correlational", "proves_causation": False}
        return {"facts": [{"id": "0", "claim_text": new_claim, "evidence_quote": "x", **change}]}

    [fact] = await repair_doubtful_facts(
        [old],
        paper_text=PAPER_TEXT,
        settings=Settings(paper_store_backend="local"),
        decision_service=SimpleNamespace(answer_questions=_answer),
        rewrite=_rewrite,
        rebuild=_rebuild_combined_fact,
        paper_titles=["Walking", "A small trial"],
    )
    assert "A small trial" in asked[0]["reports_paper1_0"]["instructions"]
    assert fact.proves_causation is False  # removed even when the new version is not kept
    assert fact.claim_text == (old.claim_text if drops_paper else new_claim)
    if not drops_paper:
        assert fact.study_design_label == "Observational"
        assert fact.highlight_phrase in fact.claim_text
    assert (fact.fact_id, fact.version, fact.evidence_quote) == (old.fact_id, 3, QUOTE)
    assert fact.supporting_paper_ids == ["p1", "p2"]


@pytest.mark.asyncio
async def test_text_that_would_be_cut_off_is_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    models = _Models({CLAIM: {"rating"}}, {"claim_text": FIXED + " And more detail." * 30})
    fact, _ = await _run(monkeypatch, models)
    assert fact.claim_text == CLAIM

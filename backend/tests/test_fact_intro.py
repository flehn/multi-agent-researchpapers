"""Plain openings of fact cards: written from the paper, checked, and dropped when unconfirmed."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from app.agents.fact_extractor import extract_and_verify_paper_facts
from app.agents.fact_intro import add_checked_intros
from app.agents.models import ModelProviderFactory
from app.config import Settings
from paper_core.feed import STUDY_DESIGN_LABELS, PaperFact
from paper_core.models import PaperDocument, PaperMetadata, PaperPage, _normalize_study_design

PAPER_TEXT = "[Page 1]\nIn 48 adults with diabetes, walking after dinner lowered blood sugar by 12%."
GOOD = {
    "question": "Can a walk after dinner lower blood sugar?",
    "background": "Blood sugar rises after a meal. Large rises are a concern for people with diabetes.",
    "finding": "In 48 adults with diabetes, blood sugar was 12% lower when they walked after dinner.",
}
ALL_CORRECT = {k: "correct" for k in ("claim", "question", "background", "finding")}


class _Models:
    """Scripted OpenRouter: one reply per call, separately for writer and checker."""

    def __init__(self, cfg: Settings, drafts: list[dict], checks: list[dict]) -> None:
        self.cfg, self.drafts, self.checks = cfg, drafts, checks
        self.writer_prompts: list[str] = []
        self.checker_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        prompt = body["messages"][1]["content"]
        assert PAPER_TEXT in prompt
        if body["model"] == self.cfg.fact_intro_checker_model_id:
            reply: dict[str, Any] = {"checks": [{"id": "f1", **self.checks[self.checker_calls]}]}
            self.checker_calls += 1
        else:
            reply = {"intros": [{"id": "f1", **self.drafts[len(self.writer_prompts)]}]}
            self.writer_prompts.append(prompt)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
        )


def _fact(**extra: Any) -> PaperFact:
    return PaperFact(
        fact_id="f1",
        paper_id="p1",
        paper_title="Walking after dinner",
        claim_text="Walking after dinner lowered blood sugar by 12% in 48 adults with diabetes.",
        **extra,
    )


async def _run(drafts: list[dict], checks: list[dict], fact: PaperFact | None = None):
    cfg = Settings(openrouter_api_key="test-key", paper_store_backend="local")
    models = _Models(cfg, drafts, checks)
    async with httpx.AsyncClient(transport=httpx.MockTransport(models)) as client:
        [result] = await add_checked_intros(
            [fact or _fact()],
            paper_text=PAPER_TEXT,
            settings=cfg,
            model_factory=ModelProviderFactory(cfg),
            http_client=client,
        )
    return result, models


@pytest.mark.asyncio
async def test_confirmed_opening_is_saved_with_the_fact() -> None:
    fact, models = await _run([GOOD], [ALL_CORRECT])
    assert (fact.intro_question, fact.intro_background, fact.simple_finding) == tuple(GOOD.values())
    assert fact.ensure_defaults().simple_finding == GOOD["finding"]
    assert models.checker_calls == 1


@pytest.mark.asyncio
async def test_rejected_opening_is_rewritten_once_with_the_objection() -> None:
    too_broad = {**GOOD, "finding": "Walking after dinner lowers everyone's blood sugar."}
    objection = {**ALL_CORRECT, "finding": "wrong", "problem": "Only adults with diabetes."}
    fact, models = await _run([too_broad, GOOD], [objection, ALL_CORRECT])
    assert fact.simple_finding == GOOD["finding"]
    assert "Only adults with diabetes." in models.writer_prompts[1]

    fact, models = await _run([too_broad, too_broad], [objection, objection])
    assert (fact.intro_question, fact.intro_background, fact.simple_finding) == ("", "", "")
    assert len(models.writer_prompts) == 2


@pytest.mark.asyncio
async def test_technical_wording_is_rewritten_and_dropped_if_it_stays() -> None:
    jargon = {**ALL_CORRECT, "unclear": ["postprandial", "glycemic"]}
    fact, models = await _run([GOOD, GOOD], [jargon, ALL_CORRECT])
    assert fact.simple_finding and "Too technical: postprandial" in models.writer_prompts[1]
    fact, _ = await _run([GOOD, GOOD], [jargon, jargon])
    assert fact.simple_finding == ""


@pytest.mark.asyncio
async def test_wrong_claim_is_rejected_but_a_missing_passage_is_not() -> None:
    fact, models = await _run([GOOD], [{**ALL_CORRECT, "claim": "wrong", "problem": "Not there."}])
    assert fact.simple_finding == "" and fact.verification_status == "rejected"
    assert len(models.writer_prompts) == 1

    fact, _ = await _run([GOOD], [{**ALL_CORRECT, "claim": "not_found"}])
    assert fact.simple_finding == "" and fact.verification_status == "unverified"


@pytest.mark.asyncio
async def test_invented_number_never_reaches_the_checker() -> None:
    invented = {**GOOD, "finding": "In 48 adults with diabetes, blood sugar was 35% lower."}
    fact, models = await _run([invented, invented], [])
    assert fact.simple_finding == ""
    assert models.checker_calls == 0
    assert "35 is not in the paper" in models.writer_prompts[1]


@pytest.mark.asyncio
async def test_provider_failure_keeps_the_fact_and_rejected_facts_cost_nothing() -> None:
    cfg = Settings(openrouter_api_key="test-key", paper_store_backend="local")
    calls: list[int] = []

    def _fail(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(402)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fail)) as client:
        for status, expected_calls in (("verified", 1), ("rejected", 1)):
            fact = _fact(verification_status=status)
            kwargs = {"settings": cfg, "model_factory": ModelProviderFactory(cfg)}
            assert await add_checked_intros(
                [fact], paper_text=PAPER_TEXT, http_client=client, **kwargs
            ) == [fact]
            assert len(calls) == expected_calls


@pytest.mark.asyncio
async def test_failed_extraction_publishes_no_template_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_result(*_: Any, **__: Any) -> tuple[None, list]:
        return None, []

    monkeypatch.setattr("app.agents.fact_extractor._call_llm_for_analysis_and_facts", _no_result)
    cfg = Settings(paper_store_backend="local")
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="p1",
            title="Walking after dinner",
            source_type="upload",
            source_ref="walking.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=400,
        ),
        pages=[PaperPage(page_number=1, text=f"{PAPER_TEXT} " * 5)],
    )
    kwargs = {"settings": cfg, "model_factory": ModelProviderFactory(cfg)}
    assert await extract_and_verify_paper_facts(doc, **kwargs) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Theoretical / computational framework with experimental validation", "benchmark_simulation"),
        ("Theoretical framework with experimental validation", "theoretical_review"),
        ("Randomized Controlled Trial", "causal_experiment"),
        ("Randomized simulation-based clinical trial", "causal_experiment"),
        ("Controlled experiment", "causal_experiment"),
        ("Real-world experiment", "real_world_experiment"),
        ("Mathematical proof", "mathematical_proof"),
        ("Systematic review", "meta_analysis"),
    ],
)
def test_study_design_labels(raw: str, expected: str) -> None:
    assert _normalize_study_design(raw) == expected
    assert expected in STUDY_DESIGN_LABELS

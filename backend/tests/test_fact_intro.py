"""Plain openings of fact cards: written from the paper, checked, and dropped when unconfirmed."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.agents.decisions import GeminiDecisionService
from app.agents.fact_extractor import extract_and_verify_paper_facts
from app.agents.fact_intro import MAX_ROUNDS, add_checked_intros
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


class _Models:
    """Scripted OpenRouter: one draft per writer call, one set of failed questions per opening check."""

    def __init__(self, drafts: list[dict], failed: list[set[str]], bad_claim: float) -> None:
        self.drafts, self.failed, self.bad_claim = drafts, failed, bad_claim
        self.writer_prompts: list[str] = []
        self.checked = self.worded = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/decisions"):
            assert body["model"] == "google/gemini-decision-2"
            assert (PAPER_TEXT in body["state"][0]) == ("vague" not in body["questions"])
            return httpx.Response(200, json={"answers": self._answers(body["questions"])})
        prompt = body["messages"][1]["content"]
        assert PAPER_TEXT in prompt
        reply = {"intros": [{"id": "f1", **self.drafts[len(self.writer_prompts)]}]}
        self.writer_prompts.append(prompt)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
        )

    def _answers(self, questions: dict[str, Any]) -> dict[str, Any]:
        if "unsupported_0" in questions:
            return {
                key: {"noul": 1 - self.bad_claim if key == "unsupported_0" else self.bad_claim}
                for key in questions
            }
        failed = self.failed[min(self.checked, len(self.failed) - 1)]
        if "vague" in questions:  # the wording check runs next to the accuracy check
            failed = self.failed[self.worded]
            self.worded += 1
        else:
            self.checked += 1
        inaccurate = bool(failed - {"jargon", "vague", "unclear_question", "oversimplified"})
        answers: dict[str, Any] = {
            key: {"noul": 0.95 if key in failed else 0.02} for key in questions
        }
        answers["worst_problem"] = {"probabilities": {"none": 0.1 if inaccurate else 0.9}}
        answers["faithfulness"] = {"score": 0.5 if inaccurate else 2.8}
        return answers


def _fact(**extra: Any) -> PaperFact:
    return PaperFact(
        fact_id="f1",
        paper_id="p1",
        paper_title="Walking after dinner",
        claim_text="Walking after dinner lowered blood sugar by 12% in 48 adults with diabetes.",
        **extra,
    )


def _paper(pages: list[str]) -> PaperDocument:
    return PaperDocument(
        metadata=PaperMetadata(
            paper_id="p1",
            title="Walking after dinner",
            source_type="upload",
            source_ref="walking.pdf",
            content_type="application/pdf",
            page_count=len(pages),
            char_count=sum(map(len, pages)),
            has_raw_pdf=True,
        ),
        pages=[PaperPage(page_number=i, text=text) for i, text in enumerate(pages, 1)],
    )


def _decisions(cfg: Settings, client: httpx.AsyncClient) -> GeminiDecisionService:
    service = GeminiDecisionService(cfg, ModelProviderFactory(cfg))
    service._openrouter_http_client = client
    return service


async def _run(drafts: list[dict], failed: list[set[str]], bad_claim: float = 0.05, wm=None):
    cfg = Settings(openrouter_api_key="test-key", paper_store_backend="local")
    models = _Models(drafts, failed, bad_claim)
    async with httpx.AsyncClient(transport=httpx.MockTransport(models)) as client:
        [result] = await add_checked_intros(
            [_fact()],
            paper_text=PAPER_TEXT,
            settings=cfg,
            model_factory=ModelProviderFactory(cfg),
            decision_service=_decisions(cfg, client),
            http_client=client,
            wm=wm,
        )
    return result, models


@pytest.mark.asyncio
async def test_confirmed_opening_is_saved_with_the_fact() -> None:
    fact, models = await _run([GOOD], [set()])
    assert (fact.intro_question, fact.intro_background, fact.simple_finding) == tuple(GOOD.values())
    assert fact.ensure_defaults().simple_finding == GOOD["finding"]
    assert models.checked == 1


@pytest.mark.asyncio
async def test_failed_questions_become_feedback_and_a_bad_opening_is_never_saved() -> None:
    too_broad = {**GOOD, "finding": "Walking after dinner lowers everyone's blood sugar."}
    fact, models = await _run([too_broad, GOOD], [{"scope", "overall"}, set()])
    assert fact.simple_finding == GOOD["finding"]
    assert "Say exactly who or what was tested." in models.writer_prompts[1]
    assert "gives away the result" not in models.writer_prompts[1]

    fact, models = await _run([too_broad] * MAX_ROUNDS, [{"scope", "overall"}] * MAX_ROUNDS)
    assert (fact.intro_question, fact.intro_background, fact.simple_finding) == ("", "", "")
    assert len(models.writer_prompts) == MAX_ROUNDS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("problem", "feedback"),
    [
        ("jargon", "Too technical"),
        ("vague", "Too vague"),
        ("oversimplified", "Use the usual name from the exact claim"),
        ("unclear_question", "does not make sense by itself"),
    ],
)
async def test_unclear_wording_is_rewritten(problem: str, feedback: str) -> None:
    fact, models = await _run([GOOD] * 2, [{problem}, set()])
    assert fact.simple_finding and feedback in models.writer_prompts[1]


@pytest.mark.asyncio
async def test_accurate_opening_survives_a_worse_rewrite() -> None:
    worse = {**GOOD, "finding": "Walking after dinner lowers everyone's blood sugar."}
    fact, _ = await _run([GOOD, worse, worse], [{"jargon"}, {"scope"}, {"scope"}])
    assert fact.simple_finding == GOOD["finding"]


@pytest.mark.asyncio
async def test_question_must_not_point_at_something_unnamed() -> None:
    pointing = {**GOOD, "question": "Does this habit lower blood sugar?"}
    fact, models = await _run([pointing, GOOD], [set()])
    assert fact.intro_question == GOOD["question"]
    assert "Name it." in models.writer_prompts[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("question", "How well does an AI program learn new picture types?"),
        ("background", "AI programs often forget what they learned first."),
        ("finding", "The AI coding program solved more tasks."),
    ],
)
async def test_empty_name_for_a_model_is_sent_back(key: str, text: str) -> None:
    fact, models = await _run([{**GOOD, key: text}, GOOD], [set()])
    assert fact.simple_finding == GOOD["finding"]
    assert f"The {key} says" in models.writer_prompts[1]
    assert "Say what kind it is" in models.writer_prompts[1]


@pytest.mark.asyncio
async def test_field_terms_that_are_explained_pass() -> None:
    """The wording of a card people from the field and newcomers can both follow."""
    explained = {
        "question": "Can a vision model keep learning new image categories by reusing one adapter?",
        "background": "Vision models tend to forget old categories when they learn new ones. "
        "An adapter is a small trainable module added to a model whose own weights stay frozen.",
        "finding": "On six image benchmarks, the method with one shared adapter had higher average "
        "and final accuracy than every method it was compared with.",
    }
    fact, models = await _run([explained], [set()])
    assert fact.intro_question == explained["question"] and len(models.writer_prompts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("bad_claim", "status"), [(0.8, "rejected"), (0.4, "unverified")])
async def test_doubtful_claim_gets_no_opening(bad_claim: float, status: str) -> None:
    fact, models = await _run([], [], bad_claim)
    assert fact.simple_finding == "" and fact.verification_status == status
    assert models.writer_prompts == []


@pytest.mark.asyncio
async def test_invented_number_never_reaches_the_check() -> None:
    invented = {**GOOD, "finding": "In 48 adults with diabetes, blood sugar was 35% lower."}
    fact, models = await _run([invented] * MAX_ROUNDS, [])
    assert fact.simple_finding == ""
    assert models.checked == 0
    assert "35 is not in the paper" in models.writer_prompts[1]


@pytest.mark.asyncio
async def test_without_the_primary_decision_model_facts_stay_unchanged() -> None:
    cfg = Settings(openrouter_api_key="test-key", paper_store_backend="local")
    models_called: list[str] = []

    def _fail(request: httpx.Request) -> httpx.Response:
        models_called.append(json.loads(request.content)["model"])
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fail)) as client:
        kwargs = {"settings": cfg, "model_factory": ModelProviderFactory(cfg)}
        for fact, service in (
            (_fact(verification_status="rejected"), _decisions(cfg, client)),
            (_fact(), None),
        ):
            assert await add_checked_intros(
                [fact],
                paper_text=PAPER_TEXT,
                decision_service=service,
                http_client=client,
                **kwargs,
            ) == [fact]
            assert models_called == []
        fact = _fact(verification_status="verified")
        assert await add_checked_intros(
            [fact],
            paper_text=PAPER_TEXT,
            decision_service=_decisions(cfg, client),
            http_client=client,
            **kwargs,
        ) == [fact]
    # One retry, and no fallback model: the cutoffs were tuned for this model only.
    assert models_called == ["google/gemini-decision-2"] * 2


@pytest.mark.asyncio
async def test_failed_extraction_publishes_no_template_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_result(*_: Any, **__: Any) -> tuple[None, list]:
        return None, []

    monkeypatch.setattr("app.agents.fact_extractor._call_llm_for_analysis_and_facts", _no_result)
    cfg = Settings(paper_store_backend="local")
    doc = _paper([f"{PAPER_TEXT} " * 5])
    kwargs = {"settings": cfg, "model_factory": ModelProviderFactory(cfg)}
    assert await extract_and_verify_paper_facts(doc, **kwargs) == []

@pytest.mark.asyncio
async def test_claim_check_reads_the_same_text_as_the_extractor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late_result = "Walking after dinner lowered blood sugar by 12%."
    pages = [f"{number} " + "Method details. " * 250 for number in range(18)] + [late_result]
    states: list[str] = []

    async def _extracted(*_: Any, **__: Any) -> tuple[None, list[dict]]:
        return None, [_fact().model_dump()]

    def _reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        states.append("\n".join(body["state"]))
        return httpx.Response(200, json={"answers": {k: {"noul": 0.9} for k in body["questions"]}})

    monkeypatch.setattr("app.agents.fact_extractor._call_llm_for_analysis_and_facts", _extracted)
    cfg = Settings(
        openrouter_api_key="test-key",
        paper_store_backend="local",
        enable_fact_intros=False,
        enable_fact_repair=False,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_reply)) as client:
        facts = await extract_and_verify_paper_facts(
            _paper(pages),
            settings=cfg,
            model_factory=ModelProviderFactory(cfg),
            decision_service=_decisions(cfg, client),
            raw_pdf_bytes=b"%PDF-1.4",
        )
    assert facts and len(states) == 1
    assert late_result in states[0]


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


@pytest.mark.asyncio
async def test_opening_has_no_em_dashes() -> None:
    dashed = {**GOOD, "background": GOOD["background"].rstrip(".") + " — people often ask."}
    fact, _ = await _run([dashed], [set()])
    assert fact.intro_background.endswith(", people often ask.")


@pytest.mark.asyncio
async def test_trace_counts_what_the_check_changed() -> None:
    traces: list[dict] = []
    wm = SimpleNamespace(record_trace=lambda *_args, **fields: traces.append(fields))
    too_broad = {**GOOD, "finding": "Walking after dinner lowers everyone's blood sugar."}
    await _run([too_broad, GOOD], [{"scope"}, set()], wm=wm)
    [trace] = traces
    assert [(r["written"], r["inaccurate"], r["passed"]) for r in trace["round_stats"]] == [
        (1, 1, 0),
        (1, 0, 1),
    ]
    assert trace["flag_counts"]["scope"] == 1
    assert (trace["accepted_first_draft"], trace["accepted_after_rewrite"]) == (0, 1)


@pytest.mark.asyncio
async def test_minor_wording_is_not_rewritten_after_the_second_round() -> None:
    fact, models = await _run([GOOD] * MAX_ROUNDS, [{"vague"}] * MAX_ROUNDS)
    assert fact.simple_finding and len(models.writer_prompts) == 2
    fact, models = await _run([GOOD] * MAX_ROUNDS, [{"unclear_question"}] * MAX_ROUNDS)
    assert fact.simple_finding and len(models.writer_prompts) == MAX_ROUNDS

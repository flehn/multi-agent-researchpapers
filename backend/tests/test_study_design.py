"""Study-design labels must reflect what a paper states, not the bare word "experiment"."""

from __future__ import annotations

from typing import Any

import pytest
from app.agents.fact_extractor import (
    _build_fallback_facts,
    _coerce_candidate_facts,
    merge_paper_analysis,
)
from paper_core.feed import PaperFact
from paper_core.models import (
    PaperAnalysis,
    PaperDocument,
    PaperMetadata,
    PaperPage,
    _normalize_study_design,
    states_random_assignment,
)

COMPUTATIONAL = "Theoretical / computational framework with experimental validation"
FINDINGS = [
    "The framework separates firing-rate fluctuations from spiking irregularity in cortical neurons.",
    "Spiking irregularity stayed nearly constant across visual areas while rate variability grew.",
]


def _doc(study_type: str, *, title: str = "Partitioning spiking variability") -> PaperDocument:
    return PaperDocument(
        metadata=PaperMetadata(
            paper_id="design-1",
            title=title,
            source_type="upload",
            source_ref="paper.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=200,
            status="processed",
            analysis=PaperAnalysis(
                title=title,
                summary="A framework for partitioning spiking variability.",
                key_findings=FINDINGS,
                study_type=study_type,
                main_approach="A renewal point-process model was fitted to recorded spike trains.",
            ),
        ),
        pages=[PaperPage(page_number=1, text=" ".join(FINDINGS))],
    )


def _llm_fact(**overrides: Any) -> dict[str, Any]:
    return {
        "claim_text": "Briefly silencing mouse frontal cortex made activity return to one of two endpoints.",
        "methodology_summary": "Researchers recorded neurons in mice during a random-delay licking task.",
        "study_design": "causal_experiment",
        "proves_causation": False,
        **overrides,
    }


@pytest.mark.parametrize(
    ("study_type", "expected"),
    [
        (COMPUTATIONAL, "benchmark_simulation"),
        ("Theoretical algorithm analysis with numerical experiments", "theoretical_review"),
        ("Empirical experimental study / ablation study", "benchmark_simulation"),
        ("Simulation study of randomized trials", "benchmark_simulation"),
        ("Theoretical analysis of randomized algorithms with experiments", "theoretical_review"),
        ("Animal experimental study", "unknown"),
        ("Experimental fMRI Study", "unknown"),
        ("Electrophysiological recordings in behaving mice", "unknown"),
        ("Empirical experimental machine learning research", "unknown"),
        ("Random forest classifier evaluation", "unknown"),
        ("Metabolic profiling", "unknown"),
        ("Uncontrolled trial", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
        ("Quasi-Experimental", "quasi_experimental"),
        ("Non-Randomized Crossover Trial", "quasi_experimental"),
        ("Observational Study", "correlational"),
        ("Randomized Controlled Trial", "causal_experiment"),
        ("RCT", "causal_experiment"),
        ("Randomised placebo-controlled crossover experimental study", "causal_experiment"),
        ("Placebo-controlled experimental study", "causal_experiment"),
        ("Meta-Analysis of Randomized Controlled Trials", "meta_analysis"),
        ("Benchmark / Simulation", "benchmark_simulation"),
        ("Review / Theory", "theoretical_review"),
        ("Case Study", "qualitative_case_study"),
    ],
)
def test_normalize_study_design(study_type: str | None, expected: str) -> None:
    assert _normalize_study_design(study_type) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("64 adults were randomly assigned to whey or placebo.", True),
        ("In an 8-week randomized study", True),
        ("Delay durations were randomly selected.", False),
        ("Participants were not randomly assigned.", False),
        ("A non-randomized controlled trial", False),
    ],
)
def test_states_random_assignment(text: str, expected: bool) -> None:
    assert states_random_assignment(text) is expected


@pytest.mark.parametrize(
    ("study_type", "design", "label"),
    [
        (COMPUTATIONAL, "benchmark_simulation", "Benchmark / Simulation"),
        ("Animal experimental study", "unknown", "Unknown Design"),
        ("", "unknown", "Unknown Design"),
        ("Randomized Controlled Trial", "causal_experiment", "Randomized Trial"),
    ],
)
def test_fallback_facts_never_claim_causation(study_type: str, design: str, label: str) -> None:
    facts = _build_fallback_facts(_doc(study_type))
    assert len(facts) == 2
    for fact in facts:
        assert (fact.study_design, fact.study_design_label) == (design, label)
        assert fact.proves_causation is False
        assert fact.evidence_rating == 3
        assert fact.methodology_summary.startswith("A renewal point-process model")
        if design != "causal_experiment":
            card = fact.model_dump_json().lower()
            assert "randomized" not in card
            assert "controlled experiment" not in card


def test_llm_trial_label_needs_support_from_the_paper() -> None:
    def coerce(study_type: str, **overrides: Any) -> PaperFact:
        return _coerce_candidate_facts(_doc(study_type), [_llm_fact(**overrides)])[0]

    # The paper itself says otherwise and nothing mentions random assignment.
    fact = coerce("Quasi-Experimental")
    assert (fact.study_design, fact.study_design_label) == (
        "quasi_experimental",
        "Quasi-Experimental",
    )
    fact = coerce(COMPUTATIONAL, proves_causation=True)
    assert (fact.study_design, fact.proves_causation) == ("benchmark_simulation", False)

    # A manipulation without stated randomization is an experiment, not a randomized trial.
    fact = coerce("Animal experimental study")
    assert fact.study_design_label == "Controlled Experiment"
    assert "Randomized" not in " ".join(g.term for g in fact.glossary)

    # Causation is never inferred from the design when the model did not state it.
    assert coerce("Randomized Controlled Trial", proves_causation=None).proves_causation is False

    fact = coerce(
        "Randomized Controlled Trial",
        methodology_summary="Adults were randomly assigned to two groups.",
        proves_causation=True,
    )
    assert (fact.study_design_label, fact.proves_causation) == ("Randomized Trial", True)

    assert coerce("", study_design="").study_design_label == "Unknown Design"


def test_generic_method_text_is_not_written_back_as_the_paper_approach() -> None:
    doc = _doc(COMPUTATIONAL)
    assert doc.metadata.analysis is not None
    doc.metadata.analysis.main_approach = ""
    facts = _build_fallback_facts(doc)
    assert facts[0].methodology_summary.startswith("Researchers evaluated systems")
    assert merge_paper_analysis(doc, facts=facts).main_approach == ""


def test_unknown_design_is_not_written_back_as_the_paper_study_type() -> None:
    doc = _doc("")
    merged = merge_paper_analysis(doc, facts=_build_fallback_facts(doc))
    assert merged.study_type == ""


def test_fact_without_a_design_is_unknown_and_stored_labels_are_kept() -> None:
    fact = PaperFact(paper_id="p", paper_title="T", claim_text="A claim.").ensure_defaults()
    assert (fact.study_design, fact.study_design_label) == ("unknown", "Unknown Design")
    assert fact.methodology_summary == ""

    stored = PaperFact(
        paper_id="p",
        paper_title="T",
        claim_text="A claim.",
        study_design="causal_experiment",
        study_design_label="Randomized Trial",
    ).ensure_defaults()
    assert stored.study_design_label == "Randomized Trial"

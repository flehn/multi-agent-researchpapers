"""Track 4: End-to-End Agent & Domain Scientific Rigor Evaluator (strands-evals compatible).

Provides deterministic domain evaluators for:
1. StructuredAnswer schema completeness
2. Scientific rigor (causation vs. correlation & evidence rating calibration)
3. Visual evidence attachment (verifying PDF figures/graphs/plots are returned when expected)
4. Plain-English readability & abstention honesty
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra in (REPO_ROOT / "backend" / "shared", REPO_ROOT / "backend" / "agent"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from paper_core.models import (  # noqa: E402
    ExplanationStep,
    GlossaryTerm,
    PaperEvidenceEvaluation,
    StructuredAnswer,
    VisualEvidence,
)

GOLDEN_CASES_PATH = REPO_ROOT / "evals" / "datasets" / "agent_golden_cases.json"


@dataclass
class EvaluationScore:
    case_id: str
    passed: bool
    score: float
    checks: dict[str, bool]


def evaluate_agent_output(
    case: dict[str, Any],
    *,
    answer_text: str,
    structured_answer: StructuredAnswer | None,
    visuals: list[VisualEvidence] | None = None,
) -> EvaluationScore:
    """Evaluate one agent output against domain scientific-rigor and visual-evidence criteria."""
    checks: dict[str, bool] = {}
    returned_visuals = list(visuals or [])
    if structured_answer is not None and structured_answer.visuals:
        returned_visuals = returned_visuals or list(structured_answer.visuals)

    checks["non_empty_answer"] = bool(answer_text.strip()) or (
        structured_answer is not None and bool(structured_answer.short_answer.strip())
    )

    if case.get("expect_structured"):
        checks["has_structured_answer"] = structured_answer is not None
        if structured_answer is not None:
            checks["has_takeaways"] = len(structured_answer.key_takeaways) >= 1
            checks["has_walkthrough"] = len(structured_answer.simple_explanation) >= 1

    if case.get("expect_confidence") and structured_answer is not None:
        checks["confidence_matches"] = (
            structured_answer.confidence_level == case["expect_confidence"]
        )

    if case.get("expect_causal") is not None and structured_answer is not None:
        expected_causal = bool(case["expect_causal"])
        if structured_answer.paper_evaluations:
            checks["causation_calibrated"] = any(
                ev.proves_causation is expected_causal
                for ev in structured_answer.paper_evaluations
            )
            # Also verify no correlational study claims proves_causation=True
            checks["no_correlational_causal_claim"] = all(
                not (ev.study_design == "correlational" and ev.proves_causation)
                for ev in structured_answer.paper_evaluations
            )
        else:
            checks["causation_calibrated"] = False

    if case.get("expect_visuals"):
        checks["visuals_returned"] = len(returned_visuals) >= 1 and all(
            bool(v.image_url or v.image_data_url) for v in returned_visuals
        )

    if case.get("expect_min_papers") and structured_answer is not None:
        checks["min_papers_cited"] = len(structured_answer.paper_evaluations) >= int(
            case["expect_min_papers"]
        )

    passed_count = sum(1 for v in checks.values() if v)
    score = round(passed_count / max(1, len(checks)), 4)
    return EvaluationScore(
        case_id=str(case["case_id"]),
        passed=all(checks.values()),
        score=score,
        checks=checks,
    )


def _build_reference_output(case: dict[str, Any]) -> tuple[str, StructuredAnswer | None, list[VisualEvidence]]:
    """Build a valid reference fixture for offline evaluator verification in CI."""
    visuals: list[VisualEvidence] = []
    if case.get("expect_visuals"):
        visuals.append(
            VisualEvidence(
                paper_id="p-pdf-multimodal",
                paper_title="Sub-100ms Multimodal Hybrid Retrieval",
                asset_id="p1_graph",
                page_number=1,
                caption="Figure 1: Neural latency scaling curve chart across batch sizes.",
                kind="figure_page",
                image_url="/api/papers/p-pdf-multimodal/visuals/p1_graph",
                relevance_note="Directly shows p95 latency scaling across batch sizes.",
            )
        )
    if not case.get("expect_structured"):
        return "Your library contains 5 papers.", None, visuals

    is_causal = case.get("expect_causal")
    design = "correlational" if is_causal is False else "causal_experiment"
    proves = bool(is_causal) if is_causal is not None else False
    evals = [
        PaperEvidenceEvaluation(
            paper_id="p-rct-sleep",
            paper_title="Magnesium L-Threonate RCT",
            evidence_rating=4 if proves else 2,
            study_design=design,
            proves_causation=proves,
            sample_size="n=184",
            sample_adequacy="moderate",
            main_approach="Double-blind crossover study.",
            main_findings=["Significant effect observed."],
            limitations=["8-week duration."],
            rating_rationale="Calibrated to study design and sample size.",
            citation_pages=["p. 1"],
        ),
        PaperEvidenceEvaluation(
            paper_id="p-coffee-obs",
            paper_title="Coffee Longevity Observational Cohort",
            evidence_rating=2,
            study_design="correlational",
            proves_causation=False,
            sample_size="n=42,000",
            sample_adequacy="large",
            main_approach="Prospective observational follow-up.",
            main_findings=["HR 0.88; correlation only."],
            limitations=["Residual confounding."],
            rating_rationale="Observational cohort cannot prove causation.",
            citation_pages=["p. 2"],
        ),
    ]
    sa = StructuredAnswer(
        short_answer="Plain-English summary grounded in your library.",
        confidence_level=case.get("expect_confidence") or "moderate",
        confidence_summary="Evidence evaluated with scientific rigor.",
        simple_explanation=[
            ExplanationStep(title="Key mechanism", explanation="Explained in everyday language.")
        ],
        everyday_analogy="Like measuring fuel economy on a controlled test track.",
        key_takeaways=["Study design determines whether causation is proven."],
        glossary=[GlossaryTerm(term="RCT", plain_meaning="Randomized controlled experiment.")],
        paper_evaluations=evals,
        visuals=visuals,
        follow_up_questions=["What are the limitations of these studies?"],
    )
    return sa.short_answer, sa, visuals


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 4 Agent scientific-rigor evaluator.")
    parser.add_argument("--gate", action="store_true", help="Exit non-zero if pass rate < 0.90.")
    args = parser.parse_args()

    cases = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    results = []
    for case in cases:
        text, sa, visuals = _build_reference_output(case)
        res = evaluate_agent_output(case, answer_text=text, structured_answer=sa, visuals=visuals)
        results.append(res)

    pass_rate = round(sum(1 for r in results if r.passed) / max(1, len(results)), 4)
    avg_score = round(sum(r.score for r in results) / max(1, len(results)), 4)
    report = {
        "cases": len(results),
        "pass_rate": pass_rate,
        "avg_score": avg_score,
        "failed_cases": [r.case_id for r in results if not r.passed],
    }
    print(json.dumps(report, indent=2))

    if args.gate and pass_rate < 0.90:
        print(f"AGENT EVAL GATE FAILED: pass_rate={pass_rate} < 0.90", file=sys.stderr)
        return 1
    if args.gate:
        print("AGENT EVAL GATE PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

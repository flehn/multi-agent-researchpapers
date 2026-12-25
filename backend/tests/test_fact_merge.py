"""Facts of one paper about the same comparison become one card."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest
from app.agents.fact_merge import MAX_CLAIM_CHARS, group_similar, merge_similar_facts
from paper_core.feed import FactGlossaryTerm, PaperFact

LEAN = "Four weeks of extra protein raised lean mass by 0.67 kg in trained adults."
WATER = "Four weeks of extra protein raised body water by 0.49 liters in trained adults."
FAT = "Four weeks of extra protein did not change fat mass in trained adults."
GENE = "FTO genotype did not predict how trained adults responded to extra protein."
MERGED = (
    "Four weeks of extra protein raised lean mass by 0.67 kg and body water by 0.49 liters in "
    "trained adults, but did not change fat mass."
)


def _fact(claim: str, **fields: Any) -> PaperFact:
    return PaperFact(paper_id="p1", paper_title="Protein", claim_text=claim, **fields)


def _decisions(same: float = 0.9, one: float = 0.4, error: Exception | None = None) -> Any:
    """Every pair without the gene fact scores ``same`` and ``one``."""

    async def answer_questions(
        *, state: list[str], questions: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        if error:
            raise error
        return {
            key: {
                "noul": 0.05
                if GENE in q["instructions"]
                else (same if key.startswith("same_comparison") else one)
            }
            for key, q in questions.items()
        }

    return SimpleNamespace(answer_questions=answer_questions)


async def _run(
    facts: list[PaperFact], decisions: Any, reply: Any
) -> tuple[list[PaperFact], list[str], dict[str, Any]]:
    prompts: list[str] = []
    traces: dict[str, Any] = {}

    async def _rewrite(_system: str, user: str) -> Any:
        prompts.append(user)
        return reply

    result = await merge_similar_facts(
        facts,
        decision_service=decisions,
        rewrite=_rewrite,
        rebuild=lambda fact, changes: PaperFact.model_validate({**fact.model_dump(), **changes}),
        wm=SimpleNamespace(record_trace=lambda _a, _k, name, **f: traces.__setitem__(name, f)),
    )
    return result, prompts, traces.get("FactMerge", {})


@pytest.mark.asyncio
async def test_outcomes_of_one_comparison_become_one_card() -> None:
    facts = [
        _fact(
            LEAN,
            evidence_rating=3,
            proves_causation=True,
            citation_pages=[5],
            glossary=[FactGlossaryTerm(term="Lean mass", plain_meaning="All but fat.")],
        ),
        _fact(GENE),
        _fact(WATER, evidence_rating=2, citation_pages=[6]),
        _fact(
            FAT,
            evidence_rating=3,
            citation_pages=[5],
            glossary=[FactGlossaryTerm(term="Fat mass", plain_meaning="Weight of body fat.")],
        ),
    ]
    reply = {"cards": [{"group": 0, "claim_text": MERGED, "key_caveat": "No control group."}]}
    result, prompts, trace = await _run(facts, _decisions(), reply)

    assert [f.claim_text for f in result] == [MERGED, GENE]
    merged = result[0]
    assert merged.fact_id == facts[0].fact_id and merged.key_caveat == "No control group."
    assert merged.evidence_rating == 2 and merged.proves_causation is False
    assert merged.citation_pages == [5, 6]
    assert {t.term for t in merged.glossary} == {"Lean mass", "Fat mass"}
    sent = json.loads(prompts[0].removeprefix("GROUPS: "))
    assert [c["claim_text"] for c in sent[0]["cards"]] == [LEAN, WATER, FAT]
    assert (trace["facts_before"], trace["facts_after"], trace["similar_groups"]) == (4, 2, [3])


@pytest.mark.asyncio
@pytest.mark.parametrize(("same", "one"), [(0.9, 0.2), (0.6, 0.9)])
async def test_different_findings_stay_apart(same: float, one: float) -> None:
    facts = [_fact(LEAN), _fact(FAT)]
    result, prompts, _ = await _run(facts, _decisions(same, one), None)
    assert result == facts and prompts == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "reply"),
    [
        (TimeoutError(), None),
        (None, None),
        (None, {"cards": [{"group": 0, "claim_text": ""}]}),
        (None, {"cards": [{"group": 0, "claim_text": "x" * (MAX_CLAIM_CHARS + 1)}]}),
    ],
)
async def test_a_failed_merge_keeps_every_fact(error: Exception | None, reply: Any) -> None:
    facts = [_fact(LEAN), _fact(FAT)]
    result, _, trace = await _run(facts, _decisions(error=error), reply)
    assert result == facts and trace["error"]


def test_a_fact_joins_a_group_only_if_it_is_similar_to_every_member() -> None:
    assert group_similar(4, {(0, 1), (1, 2), (0, 3), (1, 3)}) == [[0, 1, 3], [2]]

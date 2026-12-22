"""Choosing related facts for combined facts: relevance, fair shares and no repeats."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.agents.fact_matching import (
    MAX_RELATED_FACTS,
    find_loose_lists,
    find_related_evidence,
    find_repeats,
    find_replaced,
    find_source_problem,
    share_fairly,
)
from paper_core.feed import LocalFactStore, PaperFact
from paper_core.search_engine import QdrantHybridSearchEngine


def _fact(fid: str, paper: str, claim: str = "", papers: list[str] | None = None) -> PaperFact:
    return PaperFact(
        fact_id=fid,
        paper_id=paper,
        paper_title=f"Title {paper}",
        claim_text=claim or f"Claim of {fid} with a clear result.",
        supporting_paper_ids=papers or [paper],
        verification_status="verified",
    ).ensure_defaults()


def _decisions(score: Any) -> Any:
    """``score(state, question)`` answers every yes/no question; ``calls`` keeps the questions."""
    calls: list[dict[str, Any]] = []

    async def answer_questions(
        *, state: list[str], questions: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        calls.append(questions)
        return {
            k: {"noul": score(state[0], q["instructions"])} for k, q in questions.items()
        }

    return SimpleNamespace(answer_questions=answer_questions, calls=calls)


class _Store:
    def __init__(self, hits: dict[str, list[tuple[str, str]]]) -> None:
        self.hits, self.searches = hits, []

    async def asearch_memory(self, query: str, **options: Any) -> list[Any]:
        self.searches.append(options)
        if options["chunk_types"] != ["verified_fact"]:
            return [
                SimpleNamespace(
                    content="A passage about sleep.",
                    metadata={"paper_id": "px", "title": "Title px", "page_number": 4},
                )
            ]
        key = next(k for k in self.hits if k in query)
        return [
            SimpleNamespace(content="", metadata={"paper_id": p, "fact_id": f})
            for f, p in self.hits[key]
        ]


def test_every_new_fact_gets_its_best_matches_in_turn() -> None:
    scores = {
        "first": {f"a{i}": 0.9 - i / 100 for i in range(20)},
        "last": {"b0": 0.7, "b1": 0.6, "b2": 0.2},
        "nothing": {"c0": 0.1},
    }
    paper_of = {k: k for row in scores.values() for k in row}
    chosen = share_fairly(scores, limit=6, above=0.5, paper_of=paper_of, per_paper=3)
    assert chosen == ["a0", "b0", "a1", "b1", "a2", "a3"]

    one_paper = dict.fromkeys(paper_of, "same")
    assert share_fairly(scores, limit=6, above=0.5, paper_of=one_paper, per_paper=2) == ["a0", "b0"]


@pytest.mark.asyncio
async def test_related_facts_are_scored_and_outdated_ones_left_out(tmp_path: Path) -> None:
    facts = LocalFactStore(tmp_path)
    crowd = [_fact(f"crowd{i}", f"p{i}") for i in range(15)]
    for fact in [*crowd, _fact("late", "pl"), _fact("off", "po", "Off topic result here.")]:
        facts.upsert_fact(fact)
    facts.upsert_fact(_fact("old", "pz").model_copy(update={"fact_status": "superseded"}))
    # The new paper's own earlier combined fact: the search leaves its paper out.
    facts.upsert_fact(_fact("mine", "new", "Off topic, combined before.", ["new", "p1"]))
    first, second = _fact("n1", "new", "Alpha result."), _fact("n2", "new", "Omega result.")
    store = _Store(
        {
            "Alpha": [("off", "po"), ("old", "pz"), *((f.fact_id, f.paper_id) for f in crowd)],
            "Omega": [("late", "pl")],
        }
    )

    def _score(_state: str, question: str) -> float:
        return 0.1 if "Off topic" in question or "Passage" in question else 0.8

    async def _find(decisions: Any) -> Any:
        return await find_related_evidence(
            new_paper_id="new",
            new_facts=[first, second],
            paper_store=store,
            fact_store=facts,
            decision_service=decisions,
        )

    related = await _find(_decisions(_score))
    ids = [f.fact_id for f in related.facts]
    assert len(ids) == MAX_RELATED_FACTS and ids[1] == "late"
    assert not {"off", "old", "mine"} & set(ids)
    assert related.passages == []
    assert related.matches["late"] == ["n2"]
    assert [f.fact_id for f in related.combined_facts] == ["mine"]
    assert all(s["excluded_paper_ids"] == ["new"] for s in store.searches)

    # Without the decision model the search ranking decides, still shared fairly.
    ranked = await _find(None)
    assert [f.fact_id for f in ranked.facts][:2] == ["off", "late"]


def _same_finding(_state: str, question: str) -> float:
    a, b = re.findall(r'STATEMENT [AB]: "(\w+)', question)
    return 0.9 if a == b else 0.02


@pytest.mark.asyncio
async def test_repeats_are_dropped_and_older_versions_replaced() -> None:
    decisions = _decisions(_same_finding)
    old = _fact("old", "a", "Sleep improves memory in two trials.", ["a", "b"])
    same = _fact("same", "b", "Sleep improves memory, two trials say.", ["b", "a"])
    more = _fact("more", "c", "Sleep improves memory in three trials.", ["c", "a", "b"])
    other = _fact("other", "b", "Naps do not improve mood in two trials.", ["b", "a"])
    twin = _fact("twin", "b", "Naps leave mood unchanged in two trials.", ["b", "a"])

    # Same papers and same finding: a repeat. One more paper: an update. Of twins, one stays.
    assert await find_repeats([same, more, other, twin], [old], decisions) == {"same", "twin"}

    single = _fact("single", "b", "Naps do not improve mood.")
    unrelated = _fact("elsewhere", "z", "Naps do not improve mood.")
    replaced = await find_replaced([more, other], [single, unrelated], [old], decisions)
    assert replaced == {"more": ["old"], "other": ["single"]}
    # Fewer papers than the old one: replacing it would lose a paper.
    assert await find_replaced([same], [], [more], decisions) == {"same": []}

    # A failing model never drops or hides a fact.
    async def _fail(**_kwargs: Any) -> dict[str, Any]:
        raise TimeoutError

    broken: Any = SimpleNamespace(answer_questions=_fail)
    assert await find_repeats([same], [old], broken) == set()
    assert await find_replaced([more], [single], [old], broken) == {"more": []}
    assert await find_loose_lists([same], broken) == set()
    assert await find_source_problem("x", [{"title": "T", "text": "t"}], broken) == ""


@pytest.mark.asyncio
async def test_loose_lists_and_borrowed_or_wrong_sources_are_found() -> None:
    one, many = _fact("one", "a", "One comparison."), _fact("many", "a", "List of results.")
    decisions = _decisions(lambda _s, q: 0.05 if "List of" in q else 0.7)
    assert await find_loose_lists([one, many], decisions) == {"many"}

    docs = [{"title": t, "text": f"text of {t}"} for t in ("Trial", "Review")]

    def _sources(contradicts: float, review_has_own_result: float) -> Any:
        def _score(state: str, question: str) -> float:
            if "contradict" in question:
                return contradicts if "Trial" in state else 0.0
            return review_has_own_result if "Review" in state else 0.9

        return _decisions(_score)

    assert await find_source_problem("x", docs, _sources(0.1, 0.9)) == ""
    assert await find_source_problem("x", docs, _sources(0.8, 0.9)) == "contradicts_paper"
    assert await find_source_problem("x", docs, _sources(0.1, 0.05)) == "not_independent"
    # A scanned paper without text cannot be judged, so it is not held against the fact.
    scanned = [docs[0], {"title": "Scan", "text": ""}]
    assert await find_source_problem("x", scanned, _sources(0.1, 0.9)) == ""


def test_search_can_be_limited_to_facts() -> None:
    built = QdrantHybridSearchEngine._build_filter(
        allowed_paper_ids=None,
        excluded_paper_ids=["new"],
        tenant_id=None,
        chunk_types=["verified_fact"],
    )
    assert built == {
        "must": [{"key": "chunk_type", "match": {"any": ["verified_fact"]}}],
        "must_not": [{"key": "paper_id", "match": {"any": ["new"]}}],
    }

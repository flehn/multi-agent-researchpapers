"""Rules for replacing the stored facts of a paper with a new extraction."""

from __future__ import annotations

from paper_core.feed import FactStore, PaperFact

from app.agents.fact_matching import all_papers


def already_replaced(existing: list[PaperFact], requested_at_ms: int) -> bool:
    """True if facts from this paper alone are newer than the request.

    The queue can deliver a request twice, and each run costs model calls. Facts that combine papers
    do not count: adding another paper can write one at any time.
    """
    return requested_at_ms > 0 and any(
        fact.created_at_ms >= requested_at_ms and len(all_papers(fact)) == 1 for fact in existing
    )


def restore_replaced_facts(
    store: FactStore, paper_id: str, removed: list[PaperFact]
) -> dict[str, list[PaperFact]]:
    """Bring back facts of other papers that only a removed combined fact had replaced.

    Returns the current facts of every paper that changed, so that they can be indexed again.
    """
    removed_ids = {fact.fact_id for fact in removed}
    other_papers = {pid for fact in removed for pid in all_papers(fact)} - {paper_id, ""}
    changed: dict[str, list[PaperFact]] = {}
    for other in sorted(other_papers):
        hidden = [
            fact
            for fact in store.list_facts_for_paper(other)
            if fact.fact_status == "superseded" and fact.superseded_by_fact_id in removed_ids
        ]
        for fact in hidden:
            store.upsert_fact(
                fact.model_copy(update={"fact_status": "active", "superseded_by_fact_id": None})
            )
        if hidden:
            changed[other] = store.list_facts_for_paper(other)
    return changed

"""The chat agent can search the facts extracted from papers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.agents.fact_search_tool import build_fact_search_tool
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import PaperFact
from strands import ToolContext


def _fact(paper_id: str, claim: str) -> PaperFact:
    return PaperFact(
        fact_id=f"f-{paper_id}",
        paper_id=paper_id,
        paper_title=f"Study {paper_id}",
        claim_text=claim,
        key_caveat="Small sample.",
        citation_pages=[4],
        verification_status="verified",
    )


async def _search(tool: Any, query: str) -> dict[str, Any]:
    context = ToolContext(
        tool_use={"name": "search_facts", "toolUseId": "t", "input": {}},
        agent=None,
        invocation_state={},
    )
    return json.loads((await tool(tool_context=context, query=query))["content"][0]["text"])


async def test_search_facts_returns_the_claim_with_its_source(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    await store.aindex_facts_for_paper("p1", [_fact("p1", "Fear lowers curiosity in adults.")])

    facts = (await _search(build_fact_search_tool(store=store), "Fear lowers curiosity"))["facts"]

    assert facts[0]["claim"] == "Fear lowers curiosity in adults."
    assert facts[0]["paper_id"] == "p1"
    assert facts[0]["page_number"] == 4
    assert facts[0]["caveat"] == "Small sample."


async def test_search_facts_stays_inside_the_selected_papers(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    for paper_id in ("p1", "p2"):
        await store.aindex_facts_for_paper(paper_id, [_fact(paper_id, "Fear lowers curiosity.")])

    tool = build_fact_search_tool(store=store, allowed_paper_ids=["p2"])
    facts = (await _search(tool, "Fear lowers curiosity"))["facts"]

    assert {fact["paper_id"] for fact in facts} == {"p2"}

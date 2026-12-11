"""Agent-driven follow-up search (`search_papers`) and tool-name collision guard tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.agents.tool_names import (
    RESERVED_EXTERNAL_TOOL_NAMES,
    SEARCH_PAPERS_TOOL,
    assert_unique_tool_names,
    tool_name_of,
)
from app.agents.tools import build_paper_search_tools
from app.config import Settings
from conftest import StubModelFactory, latest_turn_prompt_and_results
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.parser import parse_paper_bytes
from strands import tool


async def _save(store: Any, text: str, title: str) -> str:
    doc = parse_paper_bytes(text.encode("utf-8"), filename=f"{title}.txt")
    doc.metadata.title = title
    await store.asave(doc)
    return doc.metadata.paper_id


async def _call(search_tool: Any, ctx: Any, **kwargs: Any) -> dict[str, Any]:
    result = await search_tool(ctx, **kwargs)
    return json.loads(result["content"][0]["text"])


@pytest.fixture
async def library(tmp_path: Path) -> tuple[Any, dict[str, str]]:
    store = create_local_dynamodb_paper_store(tmp_path)
    ids = {
        "brca": await _save(store, "BRCA1 germline variants predict PARP inhibitor response.", "BRCA1 Study"),
        "sleep": await _save(store, "Sleep consolidation improves declarative memory recall.", "Sleep Study"),
        "nap": await _save(store, "Short daytime naps also improve memory consolidation.", "Nap Study"),
    }
    return store, ids


@pytest.mark.asyncio
async def test_search_papers_refinement_modes_exclusion_dedupe_and_budget(library: Any) -> None:
    store, ids = library
    (search,) = build_paper_search_tools(store, max_searches=4)
    assert tool_name_of(search) == SEARCH_PAPERS_TOOL
    ctx = SimpleNamespace(invocation_state={})

    first = await _call(search, ctx, query="sleep memory consolidation", max_results=5)
    assert first["attempt"] == 1 and first["searches_remaining"] == 3
    found = {p["paper_id"] for p in first["papers"]}
    assert ids["sleep"] in found
    assert set(first["new_paper_ids"]) == found

    # Refine: exclude already-seen sleep paper to discover other memory papers
    second = await _call(
        search,
        ctx,
        query="nap memory consolidation",
        exclude_paper_ids=[ids["sleep"]],
        reason="Need additional studies beyond the overnight sleep paper.",
    )
    assert ids["sleep"] not in {p["paper_id"] for p in second["papers"]}
    assert ids["nap"] in {p["paper_id"] for p in second["papers"]}
    assert second["previous_queries"] == ["sleep memory consolidation"]

    # Keyword mode returns BM25-only hits for exact terms
    third = await _call(search, ctx, query="BRCA1 PARP", mode="keyword")
    assert third["results"] and all(r["found_by"] == ["bm25"] for r in third["results"])
    assert third["results"][0]["paper_id"] == ids["brca"]

    # Identical query + mode is not rerun
    dup = await _call(search, ctx, query="  BRCA1   PARP ", mode="keyword")
    assert dup["results"] == [] and "already ran" in dup["note"]

    # Budget (4) exhausted -> answer with what you have
    exhausted = await _call(search, ctx, query="anything else")
    assert exhausted["results"] == [] and "budget" in exhausted["note"].lower()


@pytest.mark.asyncio
async def test_search_papers_enforces_ui_scope(library: Any) -> None:
    store, ids = library
    (search,) = build_paper_search_tools(store, allowed_paper_ids=[ids["sleep"]])
    ctx = SimpleNamespace(invocation_state={})
    out = await _call(search, ctx, query="BRCA1 PARP inhibitor", mode="hybrid")
    assert all(p["paper_id"] == ids["sleep"] for p in out["papers"])


def test_tool_names_are_unique_and_never_clash_with_stash(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    store = create_local_dynamodb_paper_store(tmp_path)
    system = AgentSystemFactory(cfg, paper_store=store, model_factory=StubModelFactory(cfg))
    tools = system._build_qa_tools(paper_ids=None, http_client=None, active_sandbox=None)
    manager = store.build_memory_manager()

    # MemoryManager's generic search tool is disabled; our search_papers is the only search tool
    assert list(manager.tools) == []
    names = assert_unique_tool_names(tools, external_tools=manager.tools)
    assert names.count(SEARCH_PAPERS_TOOL) == 1
    assert not set(names) & RESERVED_EXTERNAL_TOOL_NAMES

    # Simulated Strands Stash tools (search/status/save_note) coexist without clashing
    @tool(name="search")
    def stash_search(query: str) -> str:
        """Stash search stub."""
        return query

    @tool(name="status")
    def stash_status() -> str:
        """Stash status stub."""
        return "ready"

    assert_unique_tool_names(tools, external_tools=[stash_search, stash_status])

    # A duplicate search_papers (e.g. MemoryManager default re-enabled) fails fast
    @tool(name=SEARCH_PAPERS_TOOL)
    def shadow(query: str) -> str:
        """Duplicate stub."""
        return query

    with pytest.raises(ValueError, match="Duplicate"):
        assert_unique_tool_names(tools, external_tools=[shadow])
    # First-party tools may never take a Stash-reserved name
    with pytest.raises(ValueError, match="reserved"):
        assert_unique_tool_names([*tools, stash_search])


@pytest.mark.asyncio
async def test_agent_reruns_search_with_refined_query(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    store = create_local_dynamodb_paper_store(tmp_path)
    brca_id = await _save(store, "BRCA1 germline variants predict PARP inhibitor response.", "BRCA1 Study")
    await _save(store, "Sleep consolidation improves declarative memory recall.", "Sleep Study")
    seen: dict[str, Any] = {}

    def responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        names = [spec["name"] for spec in tool_specs]
        seen["tool_names"] = names
        runs = results.get(SEARCH_PAPERS_TOOL, [])
        if len(runs) == 0:
            return {"tool_calls": [{"name": SEARCH_PAPERS_TOOL, "input": {"query": "cancer drug genes"}}]}
        if len(runs) == 1:
            # Not satisfied -> rerun with a rewritten, exact-term keyword query
            return {
                "tool_calls": [
                    {
                        "name": SEARCH_PAPERS_TOOL,
                        "input": {
                            "query": "BRCA1 PARP inhibitor",
                            "mode": "keyword",
                            "reason": "First results were too generic.",
                        },
                    }
                ]
            }
        seen["second"] = json.loads(runs[-1])
        return {"text": "Found the BRCA1 study after refining the query."}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
    )
    await system.invoke("Which genes predict response to cancer drugs?", user_id="u1", session_id="s1")

    assert seen["tool_names"].count(SEARCH_PAPERS_TOOL) == 1
    assert "search" not in seen["tool_names"] and "search_memory" not in seen["tool_names"]
    second = seen["second"]
    assert second["attempt"] == 2
    assert second["previous_queries"] == ["cancer drug genes"]
    assert second["results"][0]["paper_id"] == brca_id

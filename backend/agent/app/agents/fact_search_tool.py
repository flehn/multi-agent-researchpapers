"""Strands tool that searches the facts extracted from the library's papers."""

from __future__ import annotations

import json
from typing import Any

from strands import ToolContext, tool

from app.agents.tool_names import SEARCH_FACTS_TOOL
from app.loop.working_memory import get_or_create_working_memory

MAX_FACT_RESULTS = 15


def build_fact_search_tool(*, store: Any, allowed_paper_ids: list[str] | None = None) -> Any:
    """Build ``search_facts``. Facts are indexed next to the paper passages they came from."""

    @tool(name=SEARCH_FACTS_TOOL, context=True)
    async def search_facts(
        tool_context: ToolContext, query: str, max_results: int = 8
    ) -> dict[str, Any]:
        """Search the short findings already extracted from the library's papers.

        A quick way to see what the library's studies found. Each fact names its paper and page.
        Use `search_papers` or `read_paper` when you need the methods, the exact wording, or
        something no fact covers.

        Args:
            query: What you want to know, as a full question or statement.
            max_results: Number of facts to return (1-15).
        """
        cleaned = " ".join(str(query or "").split())
        if not cleaned:
            return _respond({"error": "query must not be empty."}, status="error")
        state = tool_context.invocation_state
        entries = await store.asearch_memory(
            cleaned,
            max_search_results=max(1, min(int(max_results), MAX_FACT_RESULTS)),
            allowed_paper_ids=allowed_paper_ids,
            chunk_types=["verified_fact"],
            trace_source="search_facts_tool",
            session_id=str(state.get("session_id") or ""),
            trace_id=str(state.get("request_id") or ""),
        )
        facts = [_fact_row(entry) for entry in entries]
        wm = get_or_create_working_memory(state)
        seen = list(wm.get("seen_paper_ids") or [])
        found = dict.fromkeys(fact["paper_id"] for fact in facts if fact["paper_id"] not in seen)
        wm.put("seen_paper_ids", [*seen, *found], author="paper_agent")
        wm.record_trace(
            "paper_agent",
            "tool",
            SEARCH_FACTS_TOOL,
            query=cleaned,
            result_count=len(facts),
            fact_ids=[fact["fact_id"] for fact in facts],
        )
        payload: dict[str, Any] = {"facts": facts}
        if not facts:
            payload["note"] = "No fact matches. The papers may still cover it: try `search_papers`."
        return _respond(payload)

    return search_facts


def _respond(payload: dict[str, Any], status: str = "success") -> dict[str, Any]:
    text = json.dumps(payload, ensure_ascii=False, default=str)
    return {"status": status, "content": [{"text": text}]}


def _fact_row(entry: Any) -> dict[str, Any]:
    """Build a short row from the indexed text (see ``aindex_facts_for_paper``)."""
    meta = entry.metadata or {}
    lines = entry.content.splitlines()

    def line(prefix: str) -> str:
        return next((x[len(prefix) :].strip() for x in lines if x.startswith(prefix)), "")

    row = {
        "fact_id": str(meta.get("fact_id") or ""),
        "paper_id": str(meta.get("paper_id") or ""),
        "title": meta.get("title"),
        "claim": line("Claim: "),
        "caveat": line("Caveats: "),
        "page_number": meta.get("page_number"),
        "study_design": meta.get("study_design"),
        "evidence_rating": meta.get("evidence_rating"),
        "check": meta.get("verification_status"),
    }
    return {key: value for key, value in row.items() if value not in (None, "")}

"""Dedicated ``get_library_overview`` Strands tool for on-demand library inspection.

Exposes compact, privacy-sanitized, TTL-cached library metadata (paper counts/statuses,
most recently added papers, fact counts/breakdown/recent facts, and top themes/topics)
so agents can inspect the state of the shared research library only when needed without
pre-injecting library catalogs into every turn's prompt context.
"""

from __future__ import annotations

import json
import time
from typing import Any

from paper_core.feed import FactStore
from paper_core.library_overview import (
    DEFAULT_RECENT_FACTS_LIMIT,
    DEFAULT_RECENT_PAPERS_LIMIT,
    LibraryOverviewCache,
    build_library_overview,
)
from strands import ToolContext, tool

from app.agents.tool_names import GET_LIBRARY_OVERVIEW_TOOL
from app.loop.working_memory import get_or_create_working_memory


def build_library_overview_tool(
    *,
    paper_store: Any,
    fact_store: FactStore | None = None,
    cache: LibraryOverviewCache | None = None,
    agent_name: str = "paper_agent",
    allowed_paper_ids: list[str] | None = None,
    default_user_id: str | None = None,
) -> Any:
    """Build the ``get_library_overview`` read-only Strands tool."""

    @tool(name=GET_LIBRARY_OVERVIEW_TOOL, context=True)
    async def get_library_overview(
        tool_context: ToolContext,
        recent_papers_limit: int = DEFAULT_RECENT_PAPERS_LIMIT,
        recent_facts_limit: int = DEFAULT_RECENT_FACTS_LIMIT,
        mine_only: bool = False,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Inspect high-level statistics and recent additions in the shared paper library.

        Library metadata is NOT pre-injected into your prompt. Call this tool whenever the
        user asks about library totals, recently added papers, how many facts have been
        extracted, what topics/themes the library covers, or before searching broadly.
        Never use this tool to read a paper's full content (use `search_papers` and
        `read_paper(paper_id)` for paper evidence).

        Args:
            recent_papers_limit: Number of most recently added papers to return (1-25, default 10).
            recent_facts_limit: Number of most recent non-superseded facts to return (0-15, default 5).
            mine_only: If true, restrict `recent_papers` to papers added by the current user
                (library totals still reflect the full shared library).
            force_refresh: Bypass the short in-memory TTL cache and re-read from storage.

        Returns:
            Compact JSON summary with `as_of`, `papers`, `recent_papers`, `facts`,
            `top_themes`, and `top_topics`.
        """
        started = time.perf_counter()
        wm = get_or_create_working_memory(tool_context.invocation_state)
        inv_user_id = str(
            tool_context.invocation_state.get("user_id") or default_user_id or ""
        ).strip()
        inv_scoped_ids = (
            allowed_paper_ids
            if allowed_paper_ids is not None
            else tool_context.invocation_state.get("paper_ids")
        )

        overview, cache_hit = await build_library_overview(
            paper_store=paper_store,
            fact_store=fact_store,
            cache=cache,
            user_id=inv_user_id or None,
            recent_papers_limit=recent_papers_limit,
            recent_facts_limit=recent_facts_limit,
            mine_only=bool(mine_only),
            scoped_paper_ids=list(inv_scoped_ids) if isinstance(inv_scoped_ids, list) else None,
            force_refresh=bool(force_refresh),
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        # Keep latest snapshot in request-scoped working memory (not pre-injected into prompt)
        wm.put("library_overview", overview, author=agent_name)
        wm.record_trace(
            agent_name,
            "tool",
            GET_LIBRARY_OVERVIEW_TOOL,
            total_papers=overview["papers"]["total"],
            added_by_me_count=overview["papers"]["added_by_me_count"],
            recent_papers_returned=len(overview["recent_papers"]),
            total_facts=overview["facts"]["total"],
            recent_facts_returned=len(overview["facts"]["recent_facts"]),
            mine_only=bool(mine_only),
            cache_hit=cache_hit,
            latency_ms=latency_ms,
        )
        return {
            "status": "success",
            "content": [{"text": json.dumps(overview, ensure_ascii=False, default=str)}],
        }

    return get_library_overview

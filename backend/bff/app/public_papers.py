"""Papers as anyone can see them, for the Python BFF (local development).

The link preview of a shared paper (``/paper/{id}``) is only built by the Rust BFF.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Response
from paper_core.fact_share import (
    list_related_facts_for_paper,
    sanitize_public_study,
)
from paper_core.models import PaperMetadata

MAX_QUERY_CHARS = 200
CACHE_CONTROL = "public, max-age=30, stale-while-revalidate=120"


def _fact_rows(paper_id: str, facts: list[Any]) -> list[dict[str, str]]:
    rows = []
    for fact in list_related_facts_for_paper(paper_id, facts):
        question = (fact.get("intro_question") or "").strip()
        claim = (fact.get("claim_text") or "").strip()
        answer = ((fact.get("simple_finding") or "").strip() or claim) if question else ""
        rows.append({"fact_id": fact["fact_id"], "headline": question or claim, "answer": answer})
    return rows


def register_public_paper_routes(
    app: FastAPI,
    *,
    verify_origin: Callable[[str | None], None],
    store: Any,
    facts: Any,
    feed_snapshot: Callable[[], Awaitable[tuple[list[str], list[Any], int]]],
) -> None:
    async def all_papers() -> list[PaperMetadata]:
        if hasattr(store, "alist_papers"):
            return await store.alist_papers()
        return await asyncio.to_thread(store.list_papers)

    @app.get("/api/public/papers/recent")
    async def recent_papers(
        response: Response,
        limit: int = 5,
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """The papers added last that have facts."""
        verify_origin(x_origin_verify)
        _, all_facts, _ = await feed_snapshot()
        items: list[dict[str, Any]] = []
        for paper in sorted(await all_papers(), key=lambda p: p.created_at_ms, reverse=True):
            if len(items) == max(1, min(limit, 20)):
                break
            own = [fact for fact in all_facts if fact.paper_id == paper.paper_id]
            if not _fact_rows(paper.paper_id, own):
                continue
            items.append(
                {
                    "paper": sanitize_public_study(paper, role="primary"),
                    "added_at_ms": paper.created_at_ms,
                    "facts": _fact_rows(paper.paper_id, all_facts),
                }
            )
        response.headers["Cache-Control"] = CACHE_CONTROL
        return {"items": items}

    @app.get("/api/public/papers/search")
    async def search_papers(
        q: str = "",
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Match words in titles, summaries and topics, without an AI call."""
        verify_origin(x_origin_verify)
        words = q.lower().split()
        if not words or len(q.strip()) > MAX_QUERY_CHARS:
            raise HTTPException(
                status_code=400,
                detail=f"The search text must have 1 to {MAX_QUERY_CHARS} characters.",
            )
        found = []
        for paper in await all_papers():
            study = sanitize_public_study(paper, role="primary")
            text = " ".join([study["title"], study["summary"], *study["topics"]]).lower()
            if all(word in text for word in words):
                found.append(study)
        return {"papers": found[:30]}

    @app.get("/api/public/papers/{paper_id}")
    async def public_paper(
        paper_id: str,
        response: Response,
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Summary and facts of one paper, without uploader ids or its full text."""
        verify_origin(x_origin_verify)
        paper = await store.aget_meta(paper_id)
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        stored = await asyncio.to_thread(facts.list_facts_for_paper, paper.paper_id)
        _, cached, _ = await feed_snapshot()
        stored_ids = {fact.fact_id for fact in stored}
        merged = [*stored, *(fact for fact in cached if fact.fact_id not in stored_ids)]
        response.headers["Cache-Control"] = CACHE_CONTROL
        return {
            "paper": sanitize_public_study(paper, role="primary"),
            "facts": _fact_rows(paper.paper_id, merged),
        }

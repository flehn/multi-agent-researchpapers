"""Live internet search tool backed by Gemini Google Search grounding.

Provides a provider-agnostic ``search_web`` tool for Main Agent (``paper_agent``)
so follow-up "Search Internet" turns work identically even when the active main model
is served via OpenRouter or Bedrock (where native Gemini ``google_search`` is absent).
Its returned text and URLs flow through ``ModelInputSafetyGuardHook`` on
``AfterToolCallEvent`` before entering the LLM context.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from strands import tool

from app.agents.models import ModelProviderFactory
from app.agents.tool_names import SEARCH_WEB_TOOL
from app.config import Settings

MAX_WEB_SEARCH_QUERY_CHARS = 1000
MAX_WEB_SEARCH_SUMMARY_CHARS = 12_000
MAX_WEB_SEARCH_SOURCES = 10


def _extract_grounding_payload(response: Any) -> tuple[str, list[dict[str, str]], list[str]]:
    """Extract grounded text, unique web sources, and executed queries from a Gemini response."""
    summary = str(getattr(response, "text", "") or "").strip()
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    search_queries: list[str] = []

    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        gm = getattr(cand, "grounding_metadata", None)
        if gm is None:
            continue
        for q in getattr(gm, "web_search_queries", None) or []:
            qs = str(q or "").strip()
            if qs and qs not in search_queries:
                search_queries.append(qs)
        for chunk in getattr(gm, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            if web is None:
                continue
            url = str(getattr(web, "uri", "") or "").strip()
            title = str(getattr(web, "title", "") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            sources.append({"title": title or url, "url": url})
            if len(sources) >= MAX_WEB_SEARCH_SOURCES:
                break

    return summary[:MAX_WEB_SEARCH_SUMMARY_CHARS], sources, search_queries[:6]


def build_web_search_tool(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
) -> Any:
    """Create the ``search_web`` Strands tool powered by Gemini Google Search grounding."""

    @tool(name=SEARCH_WEB_TOOL)
    async def search_web(query: str) -> str:
        """Search the live internet using Google Search and return a grounded summary with source URLs.

        Use this tool when the user asks to search the internet or needs up-to-date external
        web information that is not covered by the stored research paper library.

        Args:
            query: Clear search query or question to look up on the web.
        """
        cleaned = (query or "").strip()[:MAX_WEB_SEARCH_QUERY_CHARS]
        if not cleaned:
            return json.dumps({"error": "Search query must not be empty."})

        try:
            api_key = model_factory.resolve_gemini_api_key()
        except Exception as exc:
            return json.dumps(
                {
                    "error": (
                        f"Live internet search is unavailable because Gemini API credentials "
                        f"could not be resolved: {exc}"
                    )
                }
            )

        from google import genai

        client = genai.Client(api_key=api_key)
        timeout_s = min(float(settings.request_timeout_seconds), 45.0)
        prompt = (
            "Search the live web using Google Search to answer the query below accurately. "
            "Provide a concise, factual summary of the findings, note publication dates when "
            "relevant, and reference authoritative sources.\n\n"
            f"Query: {cleaned}"
        )
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=settings.gemini_model_id,
                    contents=prompt,
                    config=genai.types.GenerateContentConfig(
                        tools=[genai.types.Tool(google_search=genai.types.GoogleSearch())],
                        thinking_config=genai.types.ThinkingConfig(
                            thinking_level="low",
                            include_thoughts=False,
                        ),
                        temperature=0.1,
                    ),
                ),
                timeout=timeout_s,
            )
        except TimeoutError:
            return json.dumps(
                {"error": f"Live internet search timed out after {timeout_s:.0f}s."}
            )
        except Exception as exc:
            return json.dumps(
                {"error": f"Live internet search failed ({type(exc).__name__}): {exc}"}
            )

        summary, sources, search_queries = _extract_grounding_payload(response)
        if not summary and not sources:
            return json.dumps(
                {
                    "query": cleaned,
                    "summary": "",
                    "sources": [],
                    "error": "No web search results were returned.",
                }
            )
        return json.dumps(
            {
                "query": cleaned,
                "summary": summary,
                "sources": sources,
                "search_queries": search_queries,
            },
            ensure_ascii=False,
        )

    return search_web

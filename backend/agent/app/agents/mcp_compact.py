"""Strands hook that compacts oversized ``paper_search_*`` MCP tool results before they enter chat history.

External academic search MCP servers often return 15k+ tokens of full abstracts and verbose
JSON fields per search call, which permanently bloats multi-turn chat sessions and accelerates
token-budget exhaustion. This hook trims only oversized ``paper_search_*`` text payloads while
preserving every actionable field needed for citation or delegation to ``paper_download_agent``
(title, authors, year, DOI, arXiv/paper ID, PDF/landing URL, and a short abstract snippet).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookProvider, HookRegistry

from app.agents.mcp import (
    has_core_api_key,
    has_semantic_scholar_api_key,
    has_unpaywall_email,
)

logger = logging.getLogger("app.mcp_compact")

# Fast, reliable free keyword-search sources used when `sources="all"` or omitted.
# Excludes credential-gated sources (semantic, core, unpaywall), Anubis-blocked dblp,
# and bioRxiv/medRxiv (whose MCP endpoints filter by category slug rather than keywords).
DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES = (
    "openalex,arxiv,pubmed,crossref,europepmc"
)
_FALLBACK_FREE_SOURCES = "openalex,arxiv,pubmed,crossref"
_SEMANTIC_SOURCE_ALIASES = frozenset({"semantic", "semantic_scholar", "semanticscholar"})
_BROKEN_SOURCE_ALIASES = frozenset({"dblp"})

# Only compact extreme MCP discovery dumps that exceed this character threshold (~20k tokens).
MCP_RESULT_COMPACT_THRESHOLD_CHARS = 80_000
# Hard cap for compacted MCP search text added to conversation history.
MCP_RESULT_MAX_COMPACT_CHARS = 85_000
MCP_MAX_COMPACT_PAPERS = 50
MCP_ABSTRACT_SNIPPET_CHARS = 1_500

# The server returns `{}` both for an unknown DOI and when Crossref refuses the call (HTTP 429,
# which happens after about two lookups at once).
_DOI_LOOKUP_SUFFIX = "_get_crossref_paper_by_doi"
_EMPTY_DOI_LOOKUP_NOTE = json.dumps(
    {
        "found": False,
        "note": (
            "Crossref returned nothing. It often refuses several lookups at once, so this does "
            "not show that the DOI is wrong. Repeat a single lookup later, or search for the title."
        ),
    }
)

_KEEP_PAPER_FIELDS: tuple[str, ...] = (
    "title",
    "authors",
    "published",
    "published_date",
    "year",
    "publication_year",
    "doi",
    "arxiv_id",
    "pmid",
    "pmcid",
    "paper_id",
    "id",
    "pdf_url",
    "open_access_pdf",
    "open_access",
    "is_open_access",
    "url",
    "source",
    "venue",
    "journal",
    "publisher",
    "type",
    "citation_count",
    "cited_by_count",
    "categories",
    "keywords",
    "fields_of_study",
    "tldr",
)


def _blocked_sources_for_current_env() -> set[str]:
    blocked = set(_BROKEN_SOURCE_ALIASES)
    if not has_semantic_scholar_api_key():
        blocked |= _SEMANTIC_SOURCE_ALIASES
    if not has_core_api_key():
        blocked.add("core")
    if not has_unpaywall_email():
        blocked.add("unpaywall")
    return blocked


def sanitize_paper_search_sources(sources: str | None) -> str | None:
    """Strip unauthenticated or broken sources from ``paper_search_search_papers`` ``sources``.

    Unauthenticated Semantic Scholar and CORE calls stall on 429 rate limits,
    Unpaywall skips without an email, and DBLP currently returns an anti-bot HTML challenge.
    When ``sources`` is omitted or ``"all"``, expands to fast verified free sources
    (plus any configured authenticated sources).
    """
    blocked = _blocked_sources_for_current_env()
    raw = (sources or "").strip()
    if not raw or raw.lower() == "all":
        default_parts = DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES.split(",")
        if has_semantic_scholar_api_key():
            default_parts.append("semantic")
        if has_core_api_key():
            default_parts.append("core")
        return ",".join(default_parts)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    filtered = [p for p in parts if p.lower() not in blocked]
    if len(filtered) == len(parts):
        return sources
    return ",".join(filtered) if filtered else _FALLBACK_FREE_SOURCES


def _compact_paper_item(item: dict[str, Any]) -> dict[str, Any]:
    compact: dict[str, Any] = {}
    for key in _KEEP_PAPER_FIELDS:
        val = item.get(key)
        if val is None or val == "" or val == []:
            continue
        if key == "authors" and isinstance(val, list) and len(val) > 15:
            compact[key] = [*val[:15], f"+{len(val) - 15} more"]
        elif isinstance(val, str) and len(val) > 600:
            compact[key] = val[:597].rstrip() + "..."
        else:
            compact[key] = val
    abstract = item.get("abstract") or item.get("summary")
    if isinstance(abstract, str) and abstract.strip():
        cleaned = " ".join(abstract.split())
        if len(cleaned) > MCP_ABSTRACT_SNIPPET_CHARS:
            cleaned = cleaned[: MCP_ABSTRACT_SNIPPET_CHARS - 3].rstrip() + "..."
        compact["abstract"] = cleaned
    return compact or {k: str(v)[:300] for k, v in list(item.items())[:12]}


def compact_mcp_search_text(raw_text: str) -> str:
    """Compact only truly oversized ``paper_search_*`` payloads while preserving rich paper details."""
    if len(raw_text) <= MCP_RESULT_COMPACT_THRESHOLD_CHARS:
        return raw_text

    try:
        parsed = json.loads(raw_text)
    except Exception:
        # Handle concatenated JSON objects or plain-text listings cleanly.
        trimmed = raw_text[: MCP_RESULT_MAX_COMPACT_CHARS - 120].rstrip()
        return (
            f"{trimmed}\n\n"
            f"[Compacted from {len(raw_text)} chars to stay within tool-result safety cap. "
            "Use `acquire_paper` (1 paper) or `enqueue_paper_downloads` (2+ papers) to download.]"
        )

    compacted_obj: Any
    if isinstance(parsed, list):
        total = len(parsed)
        papers = [
            _compact_paper_item(x) if isinstance(x, dict) else str(x)[:400]
            for x in parsed[:MCP_MAX_COMPACT_PAPERS]
        ]
        compacted_obj = {
            "total_returned": total,
            "shown": len(papers),
            "compacted": True,
            "papers": papers,
        }
    elif isinstance(parsed, dict):
        compacted_obj = {}
        for k, v in parsed.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v[:3]):
                compacted_obj[k] = [
                    _compact_paper_item(x) if isinstance(x, dict) else str(x)[:400]
                    for x in v[:MCP_MAX_COMPACT_PAPERS]
                ]
                if len(v) > MCP_MAX_COMPACT_PAPERS:
                    compacted_obj[f"{k}_truncated_from"] = len(v)
            elif isinstance(v, str) and len(v) > 1_500:
                compacted_obj[k] = v[:1_497].rstrip() + "..."
            else:
                compacted_obj[k] = v
        compacted_obj["compacted"] = True
    else:
        return raw_text[:MCP_RESULT_MAX_COMPACT_CHARS]

    serialized = json.dumps(compacted_obj, ensure_ascii=False)
    if len(serialized) > MCP_RESULT_MAX_COMPACT_CHARS and isinstance(compacted_obj, dict):
        # Trim list entries cleanly so output remains valid JSON within budget.
        list_keys = [
            k for k, v in compacted_obj.items() if isinstance(v, list) and len(v) > 1
        ]
        while len(serialized) > MCP_RESULT_MAX_COMPACT_CHARS and list_keys:
            trimmed_any = False
            for k in list_keys:
                lst = compacted_obj[k]
                if isinstance(lst, list) and len(lst) > 1:
                    lst.pop()
                    compacted_obj["shown"] = len(lst)
                    trimmed_any = True
            if not trimmed_any:
                break
            serialized = json.dumps(compacted_obj, ensure_ascii=False)
    if len(serialized) > MCP_RESULT_MAX_COMPACT_CHARS:
        return json.dumps(
            {
                "compacted": True,
                "truncated_from_chars": len(raw_text),
                "preview": serialized[: MCP_RESULT_MAX_COMPACT_CHARS - 120],
            },
            ensure_ascii=False,
        )
    return serialized


class McpToolResultCompactorHook(HookProvider):
    """Strands hook that guards and compacts ``paper_search_*`` MCP calls."""

    _SEMANTIC_SKIPPED_NOTE = (
        "Semantic Scholar ('semantic') was intentionally omitted because "
        "SEMANTIC_SCHOLAR_API_KEY is not configured (unauthenticated calls stall on 429 rate "
        "limits). Do NOT retry with 'semantic'; proceed directly with the returned results."
    )

    def __init__(self) -> None:
        self._sanitized_tool_ids: set[str] = set()

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        del kwargs
        registry.add_callback(BeforeToolCallEvent, self._on_before_tool_call)
        registry.add_callback(AfterToolCallEvent, self._on_after_tool_call)

    def _on_before_tool_call(self, event: BeforeToolCallEvent) -> None:
        tool_use = event.tool_use
        if not isinstance(tool_use, dict):
            return
        tool_name = str(tool_use.get("name") or "")
        # Only rewrite external MCP unified search tools, never the local library `search_papers`.
        if not (tool_name.startswith("paper_search_") and tool_name.endswith("_search_papers")):
            return
        raw_input = tool_use.get("input")
        if not isinstance(raw_input, dict):
            return
        orig_sources = raw_input.get("sources")
        if orig_sources is not None and not isinstance(orig_sources, str):
            return
        sanitized = sanitize_paper_search_sources(orig_sources)
        if sanitized != orig_sources:
            tool_use["input"] = {**raw_input, "sources": sanitized}
            raw_parts = {
                p.strip().lower()
                for p in (orig_sources or "").split(",")
                if p.strip()
            }
            explicitly_requested_semantic = bool(
                (not has_semantic_scholar_api_key())
                and (raw_parts & _SEMANTIC_SOURCE_ALIASES)
            )
            tu_id = str(tool_use.get("toolUseId") or "")
            if tu_id and explicitly_requested_semantic:
                self._sanitized_tool_ids.add(tu_id)
            logger.info(
                "mcp_search_sources_sanitized tool=%s before=%s after=%s",
                tool_name,
                orig_sources or "(default)",
                sanitized,
            )

    def _attach_semantic_skipped_note(self, text: str) -> str:
        try:
            parsed = json.loads(text)
        except Exception:
            return f"{text}\n\n[Note: {self._SEMANTIC_SKIPPED_NOTE}]"
        if isinstance(parsed, dict):
            parsed["semantic_skipped_note"] = self._SEMANTIC_SKIPPED_NOTE
            return json.dumps(parsed, ensure_ascii=False)
        return f"{text}\n\n[Note: {self._SEMANTIC_SKIPPED_NOTE}]"

    def _on_after_tool_call(self, event: AfterToolCallEvent) -> None:
        tool_name = str(event.tool_use.get("name") or "")
        if not tool_name.startswith("paper_search_"):
            return
        result = event.result
        if not isinstance(result, dict):
            return
        content = result.get("content")
        if not isinstance(content, list):
            return

        tu_id = str(event.tool_use.get("toolUseId") or "")
        was_sanitized = bool(tu_id and tu_id in self._sanitized_tool_ids)
        if was_sanitized:
            self._sanitized_tool_ids.discard(tu_id)

        changed = False
        new_blocks: list[dict[str, Any]] = []
        original_chars = 0
        compacted_chars = 0
        annotated_once = False
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                text = block["text"]
                original_chars += len(text)
                compacted = compact_mcp_search_text(text)
                if tool_name.endswith(_DOI_LOOKUP_SUFFIX) and text.strip() == "{}":
                    compacted = _EMPTY_DOI_LOOKUP_NOTE
                if was_sanitized and not annotated_once:
                    compacted = self._attach_semantic_skipped_note(compacted)
                    annotated_once = True
                compacted_chars += len(compacted)
                if compacted != text:
                    changed = True
                    new_blocks.append({**block, "text": compacted})
                else:
                    new_blocks.append(block)
            else:
                new_blocks.append(block)

        if changed:
            event.result = {**result, "content": new_blocks}
            logger.info(
                "mcp_tool_result_compacted tool=%s before_chars=%d after_chars=%d",
                tool_name,
                original_chars,
                compacted_chars,
            )

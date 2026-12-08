"""Strands @tool builders for paper ingestion, catalog inspection, and direct paper reading."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from paper_core.models import PaperAnalysis
from paper_core.parser import fetch_and_parse_url, inspect_url_metadata, search_open_access_pdf
from paper_core.store import PaperStore
from strands import ToolContext, tool

from app.loop.working_memory import get_or_create_working_memory


def build_catalog_tools(
    store: PaperStore,
    *,
    allowed_paper_ids: list[str] | None = None,
) -> list[Any]:
    """Tools for inspecting the ingested paper catalog."""
    allowed_set = set(allowed_paper_ids) if allowed_paper_ids else None

    @tool(context=True)
    def list_papers(tool_context: ToolContext) -> str:
        """List available papers with their IDs, titles, page counts, and summaries."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        papers = store.list_papers()
        if allowed_set is not None:
            papers = [p for p in papers if p.paper_id in allowed_set]
        wm.record_trace("catalog", "tool", "list_papers", count=len(papers))
        payload = [
            {
                "paper_id": p.paper_id,
                "title": p.title,
                "source_type": p.source_type,
                "page_count": p.page_count,
                "status": p.status,
                "summary": p.analysis.summary if p.analysis else "",
                "topics": p.analysis.topics if p.analysis else [],
            }
            for p in papers
        ]
        return json.dumps({"papers": payload})

    return [list_papers]


def build_paper_reader_tools(
    store: PaperStore,
    *,
    allowed_paper_ids: list[str] | None = None,
) -> list[Any]:
    """Direct agentic paper reading tools (overview, page reader, exact grep)."""
    allowed_set = set(allowed_paper_ids) if allowed_paper_ids else None

    def _get_allowed_doc(paper_id: str):
        if allowed_set is not None and paper_id not in allowed_set:
            return None
        return store.get(paper_id)

    @tool(context=True)
    def get_paper_overview(tool_context: ToolContext, paper_id: str) -> str:
        """Return a paper's metadata, agent-generated summary, key findings, topics, and sections."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = _get_allowed_doc(paper_id)
        if doc is None:
            return json.dumps({"error": f"Paper '{paper_id}' not found."})
        wm.record_trace("paper_reader_agent", "tool", "get_paper_overview", paper_id=paper_id)
        return json.dumps(
            {
                "paper_id": doc.metadata.paper_id,
                "title": doc.metadata.title,
                "page_count": doc.metadata.page_count,
                "char_count": doc.metadata.char_count,
                "analysis": doc.metadata.analysis.model_dump() if doc.metadata.analysis else None,
            }
        )

    @tool(context=True)
    def read_paper_pages(
        tool_context: ToolContext,
        paper_id: str,
        start_page: int = 1,
        end_page: int = 3,
    ) -> str:
        """Read the full text of a contiguous page range directly from a paper.

        Args:
            paper_id: Identifier of the paper to read.
            start_page: 1-based starting page number.
            end_page: 1-based inclusive ending page number (max 5 pages per call).
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = _get_allowed_doc(paper_id)
        if doc is None:
            return json.dumps({"error": f"Paper '{paper_id}' not found."})

        start = max(1, start_page)
        end = min(max(start, end_page), start + 4)
        selected = [p for p in doc.pages if start <= p.page_number <= end]

        for page in selected:
            wm.add_source(
                {
                    "paper_id": doc.metadata.paper_id,
                    "paper_title": doc.metadata.title,
                    "page_number": page.page_number,
                    "excerpt": page.text[:240],
                }
            )
        wm.record_trace(
            "paper_reader_agent",
            "tool",
            "read_paper_pages",
            paper_id=paper_id,
            start_page=start,
            end_page=end,
            pages_read=len(selected),
        )
        return json.dumps(
            {
                "paper_id": doc.metadata.paper_id,
                "title": doc.metadata.title,
                "total_pages": doc.metadata.page_count,
                "pages": [{"page_number": p.page_number, "text": p.text} for p in selected],
            }
        )

    @tool(context=True)
    def grep_paper(
        tool_context: ToolContext,
        paper_id: str,
        pattern: str,
        max_matches: int = 10,
    ) -> str:
        """Search exact text or regex matches directly across a paper's pages."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = _get_allowed_doc(paper_id)
        if doc is None:
            return json.dumps({"error": f"Paper '{paper_id}' not found."})

        try:
            regex = re.compile(pattern, re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)

        matches: list[dict[str, Any]] = []
        limit = max(1, min(max_matches, 25))
        for page in doc.pages:
            for line in page.text.splitlines():
                if regex.search(line):
                    matches.append({"page_number": page.page_number, "line": line.strip()[:400]})
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        for m in matches[:3]:
            wm.add_source(
                {
                    "paper_id": doc.metadata.paper_id,
                    "paper_title": doc.metadata.title,
                    "page_number": m["page_number"],
                    "excerpt": m["line"][:240],
                }
            )
        wm.record_trace(
            "paper_reader_agent",
            "tool",
            "grep_paper",
            paper_id=paper_id,
            pattern=pattern,
            matches=len(matches),
        )
        return json.dumps({"paper_id": paper_id, "pattern": pattern, "matches": matches})

    return [get_paper_overview, read_paper_pages, grep_paper]


def build_ingestion_tools(
    store: PaperStore,
    *,
    original_url: str | None = None,
    staged_doc: Any | None = None,
    staged_raw: bytes | None = None,
    staged_filename: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> list[Any]:
    """Tools for the unified Paper Ingestion Agent (inspect, preview, validate, then save)."""
    pending: dict[str, Any] = {
        "doc": staged_doc,
        "raw_bytes": staged_raw,
        "filename": staged_filename,
        "resolved_url": original_url,
        "method": "upload" if staged_doc is not None else "",
    }

    @tool(context=True)
    async def inspect_webpage(tool_context: ToolContext, url: str) -> str:
        """Fetch a URL and inspect whether it is a PDF, research paper page, non-paper, or paywalled."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        try:
            info = await inspect_url_metadata(url, http_client=http_client)
        except Exception as exc:
            wm.record_trace("ingestion_agent", "tool", "inspect_webpage", url=url, error=str(exc))
            return json.dumps({"error": str(exc), "url": url})
        wm.record_trace(
            "ingestion_agent",
            "tool",
            "inspect_webpage",
            url=url,
            is_pdf=info.get("is_pdf"),
            paywall_detected=info.get("paywall_detected"),
            pdf_candidates=len(info.get("pdf_candidates", [])),
        )
        return json.dumps(info)

    @tool(context=True)
    async def lookup_open_access_pdf(
        tool_context: ToolContext,
        query: str = "",
        doi: str = "",
    ) -> str:
        """Search legitimate open-access repositories (OpenAlex, arXiv) for an open PDF URL."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        results = await search_open_access_pdf(
            query=query.strip() or None,
            doi=doi.strip() or None,
            http_client=http_client,
        )
        wm.record_trace(
            "ingestion_agent",
            "tool",
            "lookup_open_access_pdf",
            query=query,
            doi=doi,
            hits=len(results),
        )
        return json.dumps({"candidates": results})

    @tool(context=True)
    async def download_and_preview_paper(
        tool_context: ToolContext,
        url: str,
        title: str = "",
    ) -> str:
        """Download a PDF or HTML paper into memory and preview it WITHOUT saving to S3 yet."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        try:
            doc, raw_bytes, filename = await fetch_and_parse_url(
                url,
                source_ref=original_url or url,
                title_override=title.strip() or None,
                http_client=http_client,
            )
            pending["doc"] = doc
            pending["raw_bytes"] = raw_bytes
            pending["filename"] = filename
            pending["resolved_url"] = url
            pending["method"] = "pdf" if doc.metadata.has_raw_pdf else "html"
            wm.record_trace(
                "ingestion_agent",
                "tool",
                "download_and_preview_paper",
                url=url,
                method=pending["method"],
                pages=doc.metadata.page_count,
            )
            return json.dumps(
                {
                    "downloaded": True,
                    "method": pending["method"],
                    "title": doc.metadata.title,
                    "content_type": doc.metadata.content_type,
                    "page_count": doc.metadata.page_count,
                    "char_count": doc.metadata.char_count,
                    "has_raw_pdf": doc.metadata.has_raw_pdf,
                    "text_preview": doc.full_text[:8000],
                }
            )
        except Exception as exc:
            return json.dumps({"downloaded": False, "error": str(exc), "url": url})

    @tool(context=True)
    def save_paper(
        tool_context: ToolContext,
        title: str,
        summary: str,
        authors: list[str] | None = None,
        key_findings: list[str] | None = None,
        topics: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> str:
        """Persist the verified paper (raw file + parsed document) to S3 and DynamoDB META."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = pending.get("doc")
        if doc is None:
            return json.dumps(
                {"error": "No paper has been downloaded or staged yet. Call download_and_preview_paper first."}
            )

        analysis = PaperAnalysis(
            title=title.strip() or doc.metadata.title,
            authors=[str(a) for a in (authors or []) if str(a).strip()],
            summary=summary.strip(),
            key_findings=[str(f) for f in (key_findings or []) if str(f).strip()],
            topics=[str(t) for t in (topics or []) if str(t).strip()],
            sections=[str(s) for s in (sections or []) if str(s).strip()],
        )
        doc.metadata.analysis = analysis
        if analysis.title:
            doc.metadata.title = analysis.title
        doc.metadata.status = "processed"

        store.save(
            doc,
            raw_bytes=pending.get("raw_bytes"),
            raw_filename=pending.get("filename"),
        )

        wm.put("saved_paper_id", doc.metadata.paper_id, author="ingestion_agent")
        wm.put("resolved_url", pending.get("resolved_url"), author="ingestion_agent")
        wm.put("ingest_method", pending.get("method") or "upload", author="ingestion_agent")
        wm.record_trace(
            "ingestion_agent",
            "tool",
            "save_paper",
            paper_id=doc.metadata.paper_id,
            title=doc.metadata.title,
        )
        return json.dumps(
            {
                "saved": True,
                "paper_id": doc.metadata.paper_id,
                "title": doc.metadata.title,
                "raw_storage_key": doc.metadata.raw_storage_key,
                "document_storage_key": doc.metadata.document_storage_key,
            }
        )

    if original_url is not None:
        return [inspect_webpage, lookup_open_access_pdf, download_and_preview_paper, save_paper]
    return [save_paper]

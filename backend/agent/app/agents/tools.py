"""Strands @tool builders for paper ingestion and DynamoDBStorage-only paper retrieval."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import httpx
from paper_core.dynamodb_store import DynamoDBPaperStore, with_owner
from paper_core.feed import normalize_topic_list
from paper_core.models import (
    ExplanationStep,
    GlossaryTerm,
    PaperAnalysis,
    PaperEvidenceEvaluation,
    StructuredAnswer,
    VisualEvidence,
)
from paper_core.parser import (
    MAX_DOWNLOAD_BYTES,
    fetch_and_parse_url,
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
)
from paper_core.references import extract_reference_candidates
from strands import ToolContext, tool

from app.agents.open_access_status import note_download_error, note_open_access
from app.agents.tool_names import SEARCH_PAPERS_TOOL
from app.loop.working_memory import get_or_create_working_memory
from app.stash import StashWorkspace, write_paper_to_stash

MAX_FIRST_PAGE_PDF_BYTES = 2 * 1024 * 1024  # 2 MB cap for inline page-1 preview
MAX_PREVIEW_TEXT_CHARS = 4500


def _safe_doc_name(title: str, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", title)[:48] or fallback


def _extract_first_page_pdf(raw_bytes: bytes) -> bytes | None:
    """Slice only page 1 of a PDF so full multi-page PDFs stay in Stash, not in context."""
    if not raw_bytes or not raw_bytes[:1024].lstrip().startswith(b"%PDF"):
        return None
    try:
        import pymupdf
    except Exception:
        return None
    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as src:
            if src.page_count < 1:
                return None
            with pymupdf.open() as first_only:
                first_only.insert_pdf(src, from_page=0, to_page=0)
                sliced = first_only.tobytes()
                if sliced and len(sliced) <= MAX_FIRST_PAGE_PDF_BYTES:
                    return sliced
    except Exception:
        return None
    return None


def _parse_page_spec(spec: str, max_page: int) -> list[int]:
    """Parse a page range string like '1-3, 5' into sorted 1-based page numbers."""
    pages: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            pieces = token.split("-", 1)
            try:
                lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            except ValueError:
                continue
            for num in range(max(1, min(lo, hi)), min(max_page, max(lo, hi)) + 1):
                pages.add(num)
        else:
            try:
                num = int(token)
            except ValueError:
                continue
            if 1 <= num <= max_page:
                pages.add(num)
    return sorted(pages)


def build_paper_reader_tools(
    store: DynamoDBPaperStore,
    *,
    allowed_paper_ids: list[str] | None = None,
    inline_pdf_bytes: bool = True,
) -> list[Any]:
    """Direct multimodal paper reading tool backed exclusively by strands-dynamodb-storage.

    Supports:
    - ``read_paper(paper_id)``: full raw PDF/image/text hydrated to the VLM (plus figure asset index).
    - ``read_paper(paper_id, pages="2-4")``: targeted extracted page text (saves context tokens).
    - ``read_paper(paper_id, asset_id="p3_img1_...")``: direct visual inspection of a retrieved figure/graph.
    """
    if not isinstance(store, DynamoDBPaperStore):
        raise TypeError("Agent paper retrieval requires DynamoDBPaperStore (strands-dynamodb-storage).")

    allowed_set = set(allowed_paper_ids) if allowed_paper_ids else None

    async def _get_allowed_doc(paper_id: str):
        if allowed_set is not None and paper_id not in allowed_set:
            return None
        return await store.aget(paper_id)

    @tool(context=True)
    async def read_paper(
        tool_context: ToolContext,
        paper_id: str,
        reason: str = "",
        pages: str = "",
        asset_id: str = "",
    ) -> dict[str, Any]:
        """Load a stored paper, specific page range, or extracted figure/graph from DynamoDBStorage.

        You see the content once. Record what it showed with `note_paper` in your next step,
        together with your next tool calls; the content then leaves your context. You can open
        the paper again.

        Args:
            paper_id: Identifier of a paper discovered via `search_papers`.
            reason: One sentence on what you want to find out, e.g. "Check whether it tested fear
                and curiosity in the same people".
            pages: Optional page range (e.g. "2-4" or "1,5") to read extracted text without loading the whole PDF.
            asset_id: Optional visual asset_id (from search_papers or read_paper metadata) to inspect a specific figure/graph image directly.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = await _get_allowed_doc(paper_id)
        if doc is None:
            return {
                "status": "error",
                "content": [{"text": json.dumps({"error": f"Paper '{paper_id}' not found."})}],
            }

        # Mode 1: Direct inspection of a specific extracted figure/graph/chart image
        cleaned_asset = (asset_id or "").strip()
        if cleaned_asset:
            resolved_visual = await store.aget_visual_bytes(paper_id, cleaned_asset)
            if resolved_visual is None:
                return {
                    "status": "error",
                    "content": [
                        {
                            "text": json.dumps(
                                {
                                    "error": (
                                        f"Visual asset '{cleaned_asset}' not found for paper '{paper_id}'."
                                    )
                                }
                            )
                        }
                    ],
                }
            img_bytes, mime_type = resolved_visual
            img_fmt = "jpeg" if mime_type == "image/jpeg" else "png"
            matched_asset = next(
                (a for a in doc.visual_assets if a.asset_id == cleaned_asset),
                None,
            )
            caption = matched_asset.caption if matched_asset else ""
            page_num = matched_asset.page_number if matched_asset else 1
            kind = matched_asset.kind if matched_asset else "embedded_image"

            viewed = list(wm.get("viewed_visuals") or [])
            visual_entry = {
                "paper_id": doc.metadata.paper_id,
                "asset_id": cleaned_asset,
                "paper_title": doc.metadata.title,
                "page_number": page_num,
                "caption": caption,
                "kind": kind,
                "mime_type": mime_type,
                "image_url": f"/api/papers/{doc.metadata.paper_id}/visuals/{cleaned_asset}",
            }
            if not any(
                v.get("paper_id") == visual_entry["paper_id"]
                and v.get("asset_id") == visual_entry["asset_id"]
                for v in viewed
            ):
                viewed.append(visual_entry)
                wm.put("viewed_visuals", viewed, author="paper_agent")

            read_ids = list(wm.get("read_paper_ids") or [])
            if paper_id not in read_ids:
                read_ids.append(paper_id)
                wm.put("read_paper_ids", read_ids, author="paper_agent")

            wm.record_trace(
                "paper_agent",
                "tool",
                "read_paper",
                paper_id=paper_id,
                asset_id=cleaned_asset,
                mode="visual_asset",
                bytes=len(img_bytes),
            )
            content_blocks: list[dict[str, Any]] = [
                {
                    "text": json.dumps(
                        {
                            "paper_id": doc.metadata.paper_id,
                            "title": doc.metadata.title,
                            "asset_id": cleaned_asset,
                            "page_number": page_num,
                            "caption": caption,
                            "image_url": visual_entry["image_url"],
                            "mode": "visual_asset" if inline_pdf_bytes else "visual_asset_metadata",
                            "bytes": len(img_bytes),
                        }
                    )
                }
            ]
            if inline_pdf_bytes:
                content_blocks.append(
                    {
                        "image": {
                            "format": img_fmt,
                            "source": {"bytes": img_bytes},
                        }
                    }
                )
            return {
                "status": "success",
                "content": content_blocks,
            }

        # Mode 2: Targeted extracted page-range text read (keeps context lean for long papers)
        cleaned_pages = (pages or "").strip()
        if cleaned_pages and doc.pages:
            max_pg = max(p.page_number for p in doc.pages)
            wanted = set(_parse_page_spec(cleaned_pages, max_pg))
            selected_pages = [p for p in doc.pages if p.page_number in wanted]
            if selected_pages:
                read_ids = list(wm.get("read_paper_ids") or [])
                if paper_id not in read_ids:
                    read_ids.append(paper_id)
                    wm.put("read_paper_ids", read_ids, author="paper_agent")
                page_visuals = [
                    {
                        "asset_id": a.asset_id,
                        "page_number": a.page_number,
                        "kind": a.kind,
                        "caption": a.caption,
                        "image_url": f"/api/papers/{doc.metadata.paper_id}/visuals/{a.asset_id}",
                    }
                    for a in doc.visual_assets
                    if a.page_number in wanted
                ]
                text_body = "\n\n".join(f"[Page {p.page_number}]\n{p.text}" for p in selected_pages)
                wm.record_trace(
                    "paper_agent",
                    "tool",
                    "read_paper",
                    paper_id=paper_id,
                    pages=cleaned_pages,
                    mode="page_text",
                    chars=len(text_body),
                )
                return {
                    "status": "success",
                    "content": [
                        {
                            "text": json.dumps(
                                {
                                    "paper_id": doc.metadata.paper_id,
                                    "title": doc.metadata.title,
                                    "pages": [p.page_number for p in selected_pages],
                                    "mode": "page_text",
                                    "text": text_body,
                                    "visual_assets": page_visuals,
                                }
                            )
                        }
                    ],
                }

        visual_catalog = [
            {
                "asset_id": a.asset_id,
                "page_number": a.page_number,
                "kind": a.kind,
                "caption": a.caption,
                "image_url": f"/api/papers/{doc.metadata.paper_id}/visuals/{a.asset_id}",
            }
            for a in doc.visual_assets
        ]

        if inline_pdf_bytes and doc.metadata.has_raw_pdf:
            raw_bytes = await store.aget_raw_bytes(paper_id)
            if not raw_bytes:
                return {
                    "status": "error",
                    "content": [
                        {
                            "text": json.dumps(
                                {
                                    "error": (
                                        f"Raw PDF bytes for '{paper_id}' are missing in DynamoDBStorage."
                                    )
                                }
                            )
                        }
                    ],
                }
            read_ids = list(wm.get("read_paper_ids") or [])
            if paper_id not in read_ids:
                read_ids.append(paper_id)
                wm.put("read_paper_ids", read_ids, author="paper_agent")
            wm.record_trace(
                "paper_agent",
                "tool",
                "read_paper",
                paper_id=paper_id,
                storage="strands-dynamodb-storage",
                mode="raw_pdf_bytes",
                bytes=len(raw_bytes),
                visual_assets=len(visual_catalog),
            )
            return {
                "status": "success",
                "content": [
                    {
                        "text": json.dumps(
                            {
                                "paper_id": doc.metadata.paper_id,
                                "title": doc.metadata.title,
                                "page_count": doc.metadata.page_count,
                                "mode": "raw_pdf_bytes",
                                "bytes": len(raw_bytes),
                                "visual_assets": visual_catalog,
                            }
                        )
                    },
                    {
                        "document": {
                            "format": "pdf",
                            "name": _safe_doc_name(doc.metadata.title, doc.metadata.paper_id),
                            "source": {"bytes": raw_bytes},
                        }
                    },
                ],
            }

        if inline_pdf_bytes and doc.metadata.has_raw_image:
            raw_bytes = await store.aget_raw_bytes(paper_id)
            if not raw_bytes:
                return {
                    "status": "error",
                    "content": [
                        {
                            "text": json.dumps(
                                {
                                    "error": (
                                        f"Raw image bytes for '{paper_id}' are missing in DynamoDBStorage."
                                    )
                                }
                            )
                        }
                    ],
                }
            img_fmt = "png" if doc.metadata.content_type == "image/png" else "jpeg"
            read_ids = list(wm.get("read_paper_ids") or [])
            if paper_id not in read_ids:
                read_ids.append(paper_id)
                wm.put("read_paper_ids", read_ids, author="paper_agent")
            wm.record_trace(
                "paper_agent",
                "tool",
                "read_paper",
                paper_id=paper_id,
                storage="strands-dynamodb-storage",
                mode="raw_image_bytes",
                format=img_fmt,
                bytes=len(raw_bytes),
            )
            return {
                "status": "success",
                "content": [
                    {
                        "text": json.dumps(
                            {
                                "paper_id": doc.metadata.paper_id,
                                "title": doc.metadata.title,
                                "mode": "raw_image_bytes",
                                "format": img_fmt,
                                "bytes": len(raw_bytes),
                                "visual_assets": visual_catalog,
                            }
                        )
                    },
                    {
                        "image": {
                            "format": img_fmt,
                            "source": {"bytes": raw_bytes},
                        }
                    },
                ],
            }

        full_text = doc.full_text
        max_text_chars = 35_000
        truncated = len(full_text) > max_text_chars
        returned_text = full_text[:max_text_chars] if truncated else full_text
        read_ids = list(wm.get("read_paper_ids") or [])
        if paper_id not in read_ids:
            read_ids.append(paper_id)
            wm.put("read_paper_ids", read_ids, author="paper_agent")
        wm.record_trace(
            "paper_agent",
            "tool",
            "read_paper",
            paper_id=paper_id,
            storage="strands-dynamodb-storage",
            mode="text",
            chars=len(returned_text),
            truncated=truncated,
        )
        payload: dict[str, Any] = {
            "paper_id": doc.metadata.paper_id,
            "title": doc.metadata.title,
            "page_count": doc.metadata.page_count,
            "mode": "text",
            "truncated": truncated,
            "text": returned_text,
            "visual_assets": visual_catalog,
        }
        if truncated:
            payload["hint"] = (
                f"Text capped at {max_text_chars:,} chars ({len(full_text):,} total across "
                f"{doc.metadata.page_count} pages). Call read_paper(paper_id='{doc.metadata.paper_id}', "
                "pages='X-Y') to inspect specific later pages."
            )
        return {
            "status": "success",
            "content": [{"text": json.dumps(payload)}],
        }

    return [read_paper]


SearchMode = Literal["hybrid", "semantic", "keyword"]
_SNIPPET_CHARS = 2_400


def _round_or_none(value: Any) -> float | None:
    try:
        return None if value is None else round(float(value), 4)
    except (TypeError, ValueError):
        return None


def build_paper_search_tools(
    store: DynamoDBPaperStore,
    *,
    allowed_paper_ids: list[str] | None = None,
    max_searches: int = 6,
    default_max_results: int = 5,
) -> list[Any]:
    """Agent-driven library search (``search_papers``) over the paper library.

    Library retrieval is agentic and tool-driven (no automatic pre-turn injection): the agent
    first reasons over the full conversation context, constructs a self-contained augmented
    search query describing the topic and search goal, and invokes ``search_papers`` when
    searching the stored paper library is helpful. The UI scope (``allowed_paper_ids``) is
    always enforced, and a per-turn budget prevents search loops.
    """
    if not isinstance(store, DynamoDBPaperStore):
        raise TypeError("Agent paper search requires DynamoDBPaperStore (strands-dynamodb-storage).")
    budget = max(1, int(max_searches))

    @tool(name=SEARCH_PAPERS_TOOL, context=True)
    async def search_papers(
        tool_context: ToolContext,
        query: str,
        mode: SearchMode = "hybrid",
        max_results: int = default_max_results,
        exclude_paper_ids: list[str] | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Search the user's stored research paper library using hybrid (dense + sparse RRF) RAG.

        No library passages are pre-injected before your turn. Reason over the full conversation
        history first, then call this tool whenever evidence from the stored paper library helps
        answer the request. Skip this tool if the user only wants external/online paper discovery
        (`paper_search_*`) or pure meta-chat.

        Query augmentation rules:
        - ALWAYS write a self-contained, context-augmented `query` summarizing what you want to
          find, incorporating the topic, goal, technical terms, and key synonyms from prior turns.
          Never pass a bare follow-up like "find more", "tell me more", or "online".
        - Rephrase with synonyms, technical terms, or plain-English equivalents if needed.
        - Narrow (add a population, method, or outcome) or broaden (drop constraints).
        - Split a multi-part question into one focused search per sub-question.
        - Use mode="hybrid" (default: dense + IDF sparse fused via RRF), mode="keyword" for exact
          names (genes, drugs, acronyms, datasets, authors), or mode="semantic" for conceptual similarity.
        - Pass exclude_paper_ids with papers you already retrieved to discover new ones.
        Do not repeat an identical query. Each result has a `paper_id`; call
        `read_paper(paper_id)` for full text, figures, and tables.

        Args:
            query: Self-contained, context-augmented search query (topic + goal + key concepts).
            mode: "hybrid" (dense + sparse RRF), "semantic" (dense vector), or "keyword" (sparse lexical).
            max_results: Number of passages to return (1-20).
            exclude_paper_ids: Paper IDs to leave out, e.g. papers you have already seen.
            reason: One short sentence on what you are searching for and why.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        history: list[dict[str, Any]] = list(wm.get("paper_search_history") or [])
        cleaned = " ".join(str(query or "").split())
        attempt = len(history) + 1

        def _respond(payload: dict[str, Any], status: str = "success") -> dict[str, Any]:
            return {"status": status, "content": [{"text": json.dumps(payload, default=str)}]}

        if not cleaned:
            return _respond({"error": "query must not be empty."}, status="error")
        if mode not in ("hybrid", "semantic", "keyword"):
            mode = "hybrid"
        if len(history) >= budget:
            wm.record_trace("paper_agent", "tool", SEARCH_PAPERS_TOOL, query=cleaned, budget_exhausted=True)
            return _respond(
                {
                    "query": cleaned,
                    "results": [],
                    "note": (
                        f"Search budget reached ({budget} searches this turn). Answer with the "
                        "papers you have and state clearly what the library does not cover."
                    ),
                    "previous_queries": [h["query"] for h in history],
                }
            )
        if any(h["query"].lower() == cleaned.lower() and h["mode"] == mode for h in history):
            history.append({"query": cleaned, "mode": mode, "result_count": 0, "paper_ids": [], "duplicate": True})
            wm.put("paper_search_history", history, author="paper_agent")
            return _respond(
                {
                    "query": cleaned,
                    "mode": mode,
                    "attempt": attempt,
                    "results": [],
                    "note": (
                        "You already ran this exact search. Rephrase it (synonyms, broader or "
                        "narrower terms), switch mode, or exclude papers you have already seen."
                    ),
                    "previous_queries": [h["query"] for h in history[:-1]],
                }
            )

        limit = max(1, min(int(max_results or default_max_results), 20))
        excluded = [str(pid) for pid in (exclude_paper_ids or []) if str(pid).strip()]
        entries = await store.asearch_memory(
            cleaned,
            max_search_results=limit,
            allowed_paper_ids=allowed_paper_ids,
            mode=mode,
            excluded_paper_ids=excluded or None,
            trace_source="search_papers_tool",
            session_id=str(tool_context.invocation_state.get("session_id") or ""),
            trace_id=str(tool_context.invocation_state.get("request_id") or ""),
        )

        if store.last_telemetry is not None:
            tel_list = list(wm.get("retrieval_telemetry") or [])
            tel_list.append({"source": SEARCH_PAPERS_TOOL, "query": cleaned, **store.last_telemetry.to_dict()})
            wm.put("retrieval_telemetry", tel_list, author="paper_agent")

        seen: list[str] = list(wm.get("seen_paper_ids") or [])
        matched_visuals: list[dict[str, Any]] = list(wm.get("matched_visuals") or [])
        results: list[dict[str, Any]] = []
        papers: dict[str, str] = {}
        for entry in entries:
            meta = entry.metadata or {}
            pid = str(meta.get("paper_id") or "")
            if not pid:
                continue
            papers.setdefault(pid, str(meta.get("title") or ""))
            text = entry.content.strip()
            row: dict[str, Any] = {
                "paper_id": pid,
                "title": meta.get("title"),
                "chunk_type": meta.get("chunk_type"),
                "page_number": meta.get("page_number"),
                "section": meta.get("section"),
                "content": text[:_SNIPPET_CHARS] + ("..." if len(text) > _SNIPPET_CHARS else ""),
                "found_by": list(meta.get("_retrieval_sources") or ["vector"]),
                "rrf_score": _round_or_none(meta.get("_rrf_score")),
                "bm25_score": _round_or_none(meta.get("_bm25_score")),
            }
            asset_id = str(meta.get("asset_id") or "").strip()
            if asset_id:
                visual_url = f"/api/papers/{pid}/visuals/{asset_id}"
                row["asset_id"] = asset_id
                row["caption"] = meta.get("caption") or ""
                row["visual_kind"] = meta.get("visual_kind") or "embedded_image"
                row["visual_url"] = visual_url
                if not any(
                    v.get("paper_id") == pid and v.get("asset_id") == asset_id
                    for v in matched_visuals
                ):
                    matched_visuals.append(
                        {
                            "paper_id": pid,
                            "asset_id": asset_id,
                            "paper_title": str(meta.get("title") or ""),
                            "page_number": int(meta.get("page_number") or 1),
                            "caption": str(meta.get("caption") or ""),
                            "kind": str(meta.get("visual_kind") or "embedded_image"),
                            "mime_type": str(meta.get("mime_type") or "image/png"),
                            "image_url": visual_url,
                        }
                    )
            results.append(row)
        if matched_visuals:
            wm.put("matched_visuals", matched_visuals, author="paper_agent")
        new_ids = [pid for pid in papers if pid not in seen]
        wm.put("seen_paper_ids", [*seen, *new_ids], author="paper_agent")
        history.append(
            {"query": cleaned, "mode": mode, "result_count": len(results), "paper_ids": list(papers)}
        )
        wm.put("paper_search_history", history, author="paper_agent")
        trace_extra: dict[str, Any] = {}
        if store.last_telemetry is not None:
            trace_extra["retrieval_ms"] = round(store.last_telemetry.total_ms, 2)
            trace_extra["search_backend"] = store.last_telemetry.backend
        wm.record_trace(
            "paper_agent",
            "tool",
            SEARCH_PAPERS_TOOL,
            query=cleaned,
            mode=mode,
            attempt=attempt,
            reason=reason[:300],
            excluded=len(excluded),
            results=len(results),
            new_papers=len(new_ids),
            storage="strands-dynamodb-storage",
            **trace_extra,
        )

        payload: dict[str, Any] = {
            "query": cleaned,
            "mode": mode,
            "attempt": attempt,
            "searches_remaining": budget - attempt,
            "papers": [{"paper_id": pid, "title": title} for pid, title in papers.items()],
            "new_paper_ids": new_ids,
            "results": results,
            "previous_queries": [h["query"] for h in history[:-1]],
        }
        if not results:
            payload["note"] = (
                "No matches. Try broader or alternative terms, a different mode, or fewer "
                "excluded papers. If nothing fits, tell the user the library does not cover it."
            )
        elif not new_ids:
            payload["note"] = "No new papers beyond ones already seen. Rephrase or exclude them to find others."
        return _respond(payload)

    return [search_papers]


def build_ingestion_tools(
    store: DynamoDBPaperStore,
    *,
    original_url: str | None = None,
    staged_doc: Any | None = None,
    staged_raw: bytes | None = None,
    staged_filename: str | None = None,
    allow_url_tools: bool = False,
    http_client: httpx.AsyncClient | None = None,
    on_progress: Callable[[str, str, int | None], Any] | None = None,
    added_by_user_id: str | None = None,
    stash_workspace: StashWorkspace | None = None,
    inline_pdf_preview: bool = True,
) -> list[Any]:
    """Tools for the unified Paper Agent (inspect, download to Stash with Page-1 preview, then save)."""
    staged_papers: dict[str, dict[str, Any]] = {}
    staging_state: dict[str, str | None] = {"latest_key": None}

    if staged_doc is not None:
        initial_key = str(getattr(staged_doc.metadata, "paper_id", "") or "uploaded")
        staged_papers[initial_key] = {
            "doc": staged_doc,
            "raw_bytes": staged_raw,
            "filename": staged_filename,
            "resolved_url": original_url,
            "method": "upload",
            "stash_paths": None,
        }
        staging_state["latest_key"] = initial_key

    @tool(context=True)
    async def inspect_webpage(tool_context: ToolContext, url: str) -> str:
        """Fetch a URL and inspect whether it is a PDF, research paper page, non-paper, or paywalled."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        try:
            info = await inspect_url_metadata(url, http_client=http_client)
        except Exception as exc:
            wm.record_trace("paper_agent", "tool", "inspect_webpage", url=url, error=str(exc))
            return json.dumps({"error": str(exc), "url": url})
        wm.record_trace(
            "paper_agent",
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
        url: str = "",
    ) -> str:
        """Search legitimate open-access repositories and official scholarly APIs (OpenAlex, NCBI PMC, EuropePMC, ScienceDirect, medRxiv/bioRxiv, arXiv) for full-text PDF or XML."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        effective_url = url.strip() or original_url.strip() or None
        search_kwargs: dict[str, Any] = {
            "query": query.strip() or None,
            "doi": doi.strip() or None,
            "http_client": http_client,
        }
        if effective_url:
            search_kwargs["url"] = effective_url
        try:
            results = await search_open_access_pdf(**search_kwargs)
        except TypeError:
            # Backward compatibility for test monkeypatches that omit the `url` kwarg.
            search_kwargs.pop("url", None)
            results = await search_open_access_pdf(**search_kwargs)
        note_open_access(wm, results, query=query)
        wm.record_trace(
            "paper_agent",
            "tool",
            "lookup_open_access_pdf",
            query=query,
            doi=doi,
            hits=len(results),
        )
        payload: dict[str, Any] = {"candidates": results}
        if not wm.get("saved_paper_ids") and staging_state.get("latest_key"):
            latest_key = str(staging_state["latest_key"])
            staged = staged_papers.get(latest_key)
            if staged and (
                getattr(staged["doc"].metadata, "has_raw_pdf", False)
                or staged.get("method") == "xml"
            ):
                payload["reminder"] = (
                    f"A valid full-text paper is already downloaded and staged as paper_key='{latest_key}' "
                    f"('{staged['doc'].metadata.title}'). Stop searching and call "
                    f"save_paper(paper_key='{latest_key}', ...) immediately."
                )
        return json.dumps(payload)

    @tool(context=True)
    async def download_and_preview_paper(
        tool_context: ToolContext,
        url: str = "",
        title: str = "",
        doi: str = "",
        local_pdf_path: str = "",
    ) -> dict[str, Any]:
        """Download a paper URL (or stage a local PDF already downloaded into Stash) and return ONLY a Page-1 preview.

        Checks whether the paper already exists in the Knowledge Base (by DOI, arXiv ID,
        URL, or exact title) BEFORE downloading so existing papers are never re-added.
        Pass ``local_pdf_path`` (inside your Stash workspace directory) when another tool
        already wrote the PDF file to disk.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        owner_id = (
            added_by_user_id
            or str(tool_context.invocation_state.get("user_id") or "").strip()
            or None
        )
        cleaned_url = (url or "").strip()
        cleaned_local_path = (local_pdf_path or "").strip()
        try:
            existing = await store.afind_existing_paper(doi=doi, url=cleaned_url, title=title)
            if existing is not None:
                updated_meta = await store.aadd_owner_if_missing(existing.paper_id, owner_id) or existing
                backfilled_visuals = 0
                if updated_meta.content_type == "text/html" and updated_meta.visual_asset_count == 0:
                    backfill_fn = getattr(store, "abackfill_html_visuals", None)
                elif updated_meta.has_raw_pdf:
                    backfill_fn = getattr(store, "abackfill_pdf_visuals", None)
                else:
                    backfill_fn = None
                if callable(backfill_fn):
                    try:
                        backfilled_visuals = int(
                            await backfill_fn(updated_meta.paper_id, on_progress=on_progress)
                        )
                        if backfilled_visuals > 0:
                            updated_meta = await store.aget_meta(updated_meta.paper_id) or updated_meta
                    except Exception:
                        backfilled_visuals = 0
                saved_ids = list(wm.get("saved_paper_ids") or [])
                if updated_meta.paper_id not in saved_ids:
                    saved_ids.append(updated_meta.paper_id)
                    wm.put("saved_paper_ids", saved_ids, author="paper_agent")
                wm.put("saved_paper_id", updated_meta.paper_id, author="paper_agent")
                wm.record_trace(
                    "paper_agent",
                    "tool",
                    "download_and_preview_paper",
                    url=cleaned_url or cleaned_local_path,
                    doi=doi or updated_meta.doi,
                    already_exists=True,
                    paper_id=updated_meta.paper_id,
                    backfilled_visuals=backfilled_visuals,
                )
                return {
                    "status": "success",
                    "content": [
                        {
                            "text": json.dumps(
                                {
                                    "downloaded": False,
                                    "already_exists": True,
                                    "paper_id": updated_meta.paper_id,
                                    "title": updated_meta.title,
                                    "doi": updated_meta.doi,
                                    "arxiv_id": updated_meta.arxiv_id,
                                    "visual_asset_count": updated_meta.visual_asset_count,
                                    "backfilled_visuals": backfilled_visuals,
                                    "message": (
                                        f"Paper '{updated_meta.title}' ({updated_meta.paper_id}) is already in the "
                                        + (
                                            f"Knowledge Base; extracted & indexed {backfilled_visuals} embedded figures."
                                            if backfilled_visuals > 0
                                            else "Knowledge Base; skipped re-downloading and re-indexing."
                                        )
                                    ),
                                }
                            )
                        }
                    ],
                }

            if cleaned_local_path:
                candidate_path = Path(cleaned_local_path).resolve()
                if stash_workspace is None:
                    raise ValueError("local_pdf_path requires an active Stash workspace.")
                allowed_root = stash_workspace.mount_point.resolve()
                if not candidate_path.is_relative_to(allowed_root):
                    raise ValueError(
                        f"local_pdf_path must be inside your Stash workspace ({stash_workspace.papers_dir})."
                    )
                if not candidate_path.is_file():
                    raise ValueError(f"Local PDF file not found: {cleaned_local_path}")
                raw_bytes = candidate_path.read_bytes()
                if not raw_bytes:
                    raise ValueError(f"Local PDF file is empty: {cleaned_local_path}")
                if len(raw_bytes) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"Paper exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes)."
                    )
                filename = candidate_path.name or "paper.pdf"
                resolved_source_url = cleaned_url or original_url or f"local://{filename}"
                doc = parse_paper_bytes(
                    raw_bytes,
                    filename=filename,
                    source_type="link",
                    source_ref=resolved_source_url,
                    content_type="application/pdf",
                    title_override=title.strip() or None,
                )
                resolved_url = resolved_source_url
            else:
                if not cleaned_url:
                    raise ValueError("Provide either `url` or `local_pdf_path`.")
                doc, raw_bytes, filename = await fetch_and_parse_url(
                    cleaned_url,
                    source_ref=original_url or cleaned_url,
                    title_override=title.strip() or None,
                    http_client=http_client,
                )
                resolved_url = cleaned_url

            if doi.strip() and not doc.metadata.doi:
                doc.metadata.doi = doi.strip()
            paper_key = str(doc.metadata.paper_id)
            method = (
                "pdf"
                if doc.metadata.has_raw_pdf
                else ("xml" if doc.metadata.content_type == "application/xml" else "html")
            )
            stash_paths: dict[str, str] | None = None
            if stash_workspace is not None:
                try:
                    stash_paths = write_paper_to_stash(
                        stash_workspace,
                        paper_key=paper_key,
                        doc=doc,
                        raw_bytes=raw_bytes,
                        filename=filename,
                        resolved_url=resolved_url,
                    )
                except Exception as stash_exc:
                    wm.record_trace(
                        "paper_agent",
                        "tool",
                        "stash_write_error",
                        paper_key=paper_key,
                        error=str(stash_exc),
                    )

            staged_papers[paper_key] = {
                "doc": doc,
                "raw_bytes": raw_bytes,
                "filename": filename,
                "resolved_url": resolved_url,
                "method": method,
                "stash_paths": stash_paths,
            }
            staging_state["latest_key"] = paper_key

            wm.record_trace(
                "paper_agent",
                "tool",
                "download_and_preview_paper",
                paper_key=paper_key,
                url=resolved_url,
                method=method,
                bytes=len(raw_bytes),
                estimated_pages=doc.metadata.page_count,
                offloaded_to_stash=bool(stash_paths),
            )

            page_1_text = (
                doc.pages[0].text[:MAX_PREVIEW_TEXT_CHARS]
                if doc.pages
                else (doc.full_text or "")[:MAX_PREVIEW_TEXT_CHARS]
            )
            meta_info: dict[str, Any] = {
                "downloaded": True,
                "paper_key": paper_key,
                "method": method,
                "title": doc.metadata.title,
                "content_type": doc.metadata.content_type,
                "estimated_pages": doc.metadata.page_count,
                "bytes": len(raw_bytes),
                "has_raw_pdf": doc.metadata.has_raw_pdf,
                "resolved_url": resolved_url,
                "preview_scope": "first_page_only",
                "page_1_text": page_1_text,
            }
            if stash_paths:
                meta_info["stash_full_text_path"] = stash_paths["full_text_path"]
                meta_info["stash_metadata_path"] = stash_paths["metadata_path"]
                if stash_paths.get("pdf_path"):
                    meta_info["stash_pdf_path"] = stash_paths["pdf_path"]
                meta_info["inspection_hint"] = (
                    "Full paper is stored in Stash outside context. Only Page 1 is returned here. "
                    "If Page 1 confirms this is a valid research paper, call "
                    "save_paper(paper_key=..., title=..., summary=..., authors=...) IMMEDIATELY on "
                    "your next turn using Page 1/abstract — do NOT call `read` on stash_full_text_path "
                    "or call lookup_open_access_pdf to collect optional fields (sections, "
                    "limitations, sample_size). Only call `read` if Page 1 looks genuinely corrupted, "
                    "empty, or not like a research paper PDF."
                )
            else:
                meta_info["inspection_hint"] = (
                    "Only Page 1 is returned here to save context tokens. "
                    "Call save_paper(paper_key=..., title=..., summary=...) immediately on your next turn."
                )

            if doc.metadata.has_raw_pdf:
                content_blocks: list[dict[str, Any]] = [{"text": json.dumps(meta_info)}]
                if inline_pdf_preview:
                    first_page_pdf = _extract_first_page_pdf(raw_bytes)
                    if first_page_pdf is not None:
                        content_blocks.append(
                            {
                                "document": {
                                    "format": "pdf",
                                    "name": _safe_doc_name(
                                        f"{doc.metadata.title}_p1", f"{paper_key}_p1"
                                    ),
                                    "source": {"bytes": first_page_pdf},
                                }
                            }
                        )
                return {"status": "success", "content": content_blocks}

            return {"status": "success", "content": [{"text": json.dumps(meta_info)}]}
        except Exception as exc:
            note_download_error(wm, str(exc))
            return {
                "status": "error",
                "content": [
                    {"text": json.dumps({"downloaded": False, "error": str(exc), "url": url})}
                ],
            }

    @tool(context=True)
    async def save_paper(
        tool_context: ToolContext,
        title: str,
        summary: str,
        authors: list[str] | None = None,
        key_findings: list[str] | None = None,
        topics: list[str] | None = None,
        sections: list[str] | None = None,
        page_count: int | None = None,
        study_type: str = "",
        sample_size: str = "",
        main_approach: str = "",
        limitations: list[str] | None = None,
        journal: str = "",
        publication_year: int | None = None,
        paper_key: str = "",
        doi: str = "",
    ) -> str:
        """Persist a verified staged paper (full PDF + text chunks + multimodal figures) via DynamoDBStorage.

        Only ``paper_key``, ``title``, and a concise ``summary`` (from Page 1 / abstract) are
        required; all other metadata arguments are optional and should NOT delay saving.
        Pass ``paper_key`` (returned by ``download_and_preview_paper``) when saving from
        multiple concurrently downloaded papers. If omitted, saves the most recently staged paper.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        requested_key = (paper_key or "").strip()
        resolved_key = requested_key or staging_state.get("latest_key")
        entry = staged_papers.get(resolved_key) if resolved_key else None
        if entry is None:
            if requested_key and staged_papers:
                return json.dumps(
                    {
                        "error": f"Unknown paper_key '{requested_key}'.",
                        "available_paper_keys": list(staged_papers.keys()),
                    }
                )
            return json.dumps(
                {
                    "error": "No paper has been downloaded or staged yet. Call download_and_preview_paper first."
                }
            )

        doc = entry["doc"]
        if doi.strip() and not doc.metadata.doi:
            doc.metadata.doi = doi.strip()

        owner_id = (
            added_by_user_id
            or str(tool_context.invocation_state.get("user_id") or "").strip()
            or None
        )

        # The same paper may be saved twice at once, by one run or by two; the second one waits here
        # and then finds the first.
        async with store.aclaim_paper(
            doi=doc.metadata.doi,
            url=entry.get("resolved_url") or doc.metadata.source_ref,
            content_sha256=doc.metadata.content_sha256,
        ):
            # Deduplicate by SHA-256, DOI, arXiv ID, or URL — skip re-uploading & re-embedding if already present.
            existing = await store.afind_existing_paper(
                doi=doc.metadata.doi,
                url=entry.get("resolved_url") or doc.metadata.source_ref,
                content_sha256=doc.metadata.content_sha256,
            )
            if existing is not None:
                updated_meta = await store.aadd_owner_if_missing(existing.paper_id, owner_id) or existing
                backfilled_visuals = 0
                if (
                    updated_meta.content_type == "text/html"
                    and updated_meta.visual_asset_count == 0
                    and entry.get("raw_bytes")
                ):
                    backfill_fn = getattr(store, "abackfill_html_visuals", None)
                elif updated_meta.has_raw_pdf:
                    backfill_fn = getattr(store, "abackfill_pdf_visuals", None)
                else:
                    backfill_fn = None
                if callable(backfill_fn):
                    try:
                        backfilled_visuals = int(
                            await backfill_fn(
                                updated_meta.paper_id,
                                raw_bytes=entry.get("raw_bytes"),
                                on_progress=on_progress,
                            )
                        )
                        if backfilled_visuals > 0:
                            updated_meta = await store.aget_meta(updated_meta.paper_id) or updated_meta
                    except Exception:
                        backfilled_visuals = 0
                saved_ids = list(wm.get("saved_paper_ids") or [])
                if updated_meta.paper_id not in saved_ids:
                    saved_ids.append(updated_meta.paper_id)
                    wm.put("saved_paper_ids", saved_ids, author="paper_agent")
                wm.put("saved_paper_id", updated_meta.paper_id, author="paper_agent")
                wm.put("resolved_url", entry.get("resolved_url"), author="paper_agent")
                wm.put("ingest_method", entry.get("method") or "upload", author="paper_agent")
                wm.record_trace(
                    "paper_agent",
                    "tool",
                    "save_paper",
                    paper_id=updated_meta.paper_id,
                    paper_key=resolved_key,
                    title=updated_meta.title,
                    already_exists=True,
                    skipped_reindex=backfilled_visuals == 0,
                    visual_assets=updated_meta.visual_asset_count,
                    backfilled_visuals=backfilled_visuals,
                    storage="strands-dynamodb-storage",
                )
                return json.dumps(
                    {
                        "saved": True,
                        "already_exists": True,
                        "skipped_reindex": backfilled_visuals == 0,
                        "backfilled_visuals": backfilled_visuals,
                        "paper_key": resolved_key,
                        "paper_id": updated_meta.paper_id,
                        "title": updated_meta.title,
                        "doi": updated_meta.doi,
                        "page_count": updated_meta.page_count,
                        "visual_asset_count": updated_meta.visual_asset_count,
                    }
                )

            if owner_id:
                doc.metadata = with_owner(doc.metadata, owner_id)
            doc.metadata.reference_count = extract_reference_candidates(
                doc.full_text or "\n\n".join(p.text for p in doc.pages)
            ).total_detected

            analysis = PaperAnalysis(
                title=title.strip() or doc.metadata.title,
                authors=[str(a) for a in (authors or []) if str(a).strip()],
                journal=journal.strip(),
                publication_year=publication_year if (publication_year and 1900 <= publication_year <= 2100) else None,
                summary=summary.strip(),
                key_findings=[str(f) for f in (key_findings or []) if str(f).strip()],
                topics=normalize_topic_list([str(t) for t in (topics or [])], max_items=8),
                sections=[str(s) for s in (sections or []) if str(s).strip()],
                study_type=study_type.strip(),
                sample_size=sample_size.strip(),
                main_approach=main_approach.strip(),
                limitations=[str(item) for item in (limitations or []) if str(item).strip()],
            )
            doc.metadata.analysis = analysis
            if analysis.title:
                doc.metadata.title = analysis.title
            if page_count is not None and page_count > 0:
                doc.metadata.page_count = page_count
            doc.metadata.status = "processed"

            indexing_warnings: list[str] = []
            await store.asave(
                doc,
                raw_bytes=entry.get("raw_bytes"),
                raw_filename=entry.get("filename"),
                on_progress=on_progress,
                warnings_out=indexing_warnings,
            )

            if indexing_warnings:
                existing_warnings = list(wm.get("indexing_warnings") or [])
                for w in indexing_warnings:
                    if w not in existing_warnings:
                        existing_warnings.append(w)
                wm.put("indexing_warnings", existing_warnings, author="paper_agent")

            saved_ids = list(wm.get("saved_paper_ids") or [])
            if doc.metadata.paper_id not in saved_ids:
                saved_ids.append(doc.metadata.paper_id)
                wm.put("saved_paper_ids", saved_ids, author="paper_agent")
            wm.put("saved_paper_id", doc.metadata.paper_id, author="paper_agent")
            wm.put("resolved_url", entry.get("resolved_url"), author="paper_agent")
            wm.put("ingest_method", entry.get("method") or "upload", author="paper_agent")
            wm.record_trace(
                "paper_agent",
                "tool",
                "save_paper",
                paper_id=doc.metadata.paper_id,
                paper_key=resolved_key,
                title=doc.metadata.title,
                visual_assets=doc.metadata.visual_asset_count,
                warnings=len(indexing_warnings),
                storage="strands-dynamodb-storage",
            )
            result_payload: dict[str, Any] = {
                "saved": True,
                "paper_key": resolved_key,
                "paper_id": doc.metadata.paper_id,
                "title": doc.metadata.title,
                "page_count": doc.metadata.page_count,
                "visual_asset_count": doc.metadata.visual_asset_count,
                "raw_storage_key": doc.metadata.raw_storage_key,
                "document_storage_key": doc.metadata.document_storage_key,
            }
            if indexing_warnings:
                result_payload["warnings"] = indexing_warnings
            return json.dumps(result_payload)

    if original_url is not None or allow_url_tools:
        return [inspect_webpage, lookup_open_access_pdf, download_and_preview_paper, save_paper]
    return [save_paper]


def build_answer_tools() -> list[Any]:
    """Tools for rendering a focused plain-English summary with evidence score, caveats, and special terms."""

    @tool(context=True)
    def present_answer(
        tool_context: ToolContext,
        short_answer: str,
        confidence_level: str = "moderate",
        confidence_summary: str = "",
        caveats: list[str] | None = None,
        glossary: list[dict[str, str]] | None = None,
        paper_evaluations: list[dict[str, Any]] | None = None,
        simple_explanation: list[dict[str, str]] | None = None,
        everyday_analogy: str = "",
        key_takeaways: list[str] | None = None,
        visuals: list[dict[str, Any]] | None = None,
        follow_up_questions: list[str] | None = None,
    ) -> str:
        """Render the final answer as a concise, grounded UI summary card.

        Call this tool when answering a user's knowledge question. Keep the response focused and
        easy to read: return a clear plain-English summary (explaining any special or technical
        terms naturally), an honest evidence strength level, key caveats and limitations, a compact
        list of special terms explained, and ONLY the papers that directly support the answer.

        Args:
            short_answer: Clear, plain-English summary answering the user's question directly and
                explaining any special/technical terms in everyday language. May use brief markdown
                paragraphs, bullets, tables, or math. When discussing a paper that has a directly
                relevant figure, chart, or table from tool results (`read_paper` `visual_assets` /
                `visual_catalog` or `search_papers` `asset_id`), embed it natively right where you
                explain it using markdown image syntax on its own line:
                `![Short caption](paper-visual://<paper_id>/<asset_id>)` (ONLY use verified
                `paper_id` and `asset_id` values returned by tools this turn).
            confidence_level: Overall evidence strength across the backing papers:
                "strong", "moderate", "preliminary", "mixed", or "insufficient".
            confidence_summary: 1 plain-English sentence explaining WHY evidence strength is at
                this level (e.g., whether findings are causal vs. correlational, small-sample, or
                missing from the library).
            caveats: 1-4 concise, honest bullets covering the main caveats and limitations
                (e.g., observational/correlational design, small or narrow sample, short follow-up,
                or gaps in the library).
            glossary: Plain-English definitions for special, technical, or scientific terms used in
                the summary. Each item: {"term": "Special term", "plain_meaning": "Simple meaning"}.
            paper_evaluations: ONLY papers from this turn's search/read results that directly back
                your answer. Copy exact `paper_id` and `paper_title` verbatim from tool results
                (include `citation_pages` and a short verbatim `citation_quote` sentence from the
                cited page when available; optional: `study_design`, `proves_causation`, `limitations`).
                Never cite papers that were off-topic or not directly used; pass [] if the library
                does not cover the question.
            simple_explanation: Optional legacy field; omit for normal answers.
            everyday_analogy: Optional legacy field; omit for normal answers.
            key_takeaways: Optional legacy field; omit for normal answers.
            visuals: When discussing a paper that has relevant figures, charts, or tables in this
                turn's tool results, include the 1-3 most informative visuals (preferring cropped
                figures, charts, and tables over generic cover pages) with their exact `paper_id`,
                `asset_id`, `page_number`, `caption`, and `kind` so they display natively in the
                chat answer. Leave empty if no paper visuals are directly relevant.
            follow_up_questions: Leave empty (the UI does not display suggested follow-up queries).
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)

        steps: list[ExplanationStep] = []
        for item in simple_explanation or []:
            if not isinstance(item, dict):
                continue
            step_title = str(item.get("title") or "").strip()
            step_body = str(item.get("explanation") or "").strip()
            if step_title and step_body:
                steps.append(ExplanationStep(title=step_title, explanation=step_body))

        terms: list[GlossaryTerm] = []
        for item in glossary or []:
            if not isinstance(item, dict):
                continue
            term = str(item.get("term") or "").strip()
            meaning = str(item.get("plain_meaning") or "").strip()
            if term and meaning:
                terms.append(GlossaryTerm(term=term, plain_meaning=meaning))

        evaluations: list[PaperEvidenceEvaluation] = []
        for item in paper_evaluations or []:
            if not isinstance(item, dict):
                continue
            title_val = str(item.get("paper_title") or item.get("title") or "").strip()
            if not title_val:
                continue
            cleaned_item = dict(item)
            cleaned_item["paper_title"] = title_val
            for list_field in ("main_findings", "limitations", "citation_pages"):
                raw_list = cleaned_item.get(list_field)
                if isinstance(raw_list, str):
                    cleaned_item[list_field] = [raw_list.strip()] if raw_list.strip() else []
                elif isinstance(raw_list, list):
                    cleaned_item[list_field] = [str(x).strip() for x in raw_list if str(x).strip()]
                else:
                    cleaned_item[list_field] = []
            try:
                evaluations.append(PaperEvidenceEvaluation.model_validate(cleaned_item))
            except Exception as exc:
                return json.dumps(
                    {
                        "rendered": False,
                        "error": f"Invalid paper_evaluations entry for '{title_val}': {exc}",
                    }
                )

        visual_items: list[VisualEvidence] = []
        for item in visuals or []:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("paper_id") or "").strip()
            aid = str(item.get("asset_id") or "").strip()
            img_url = str(item.get("image_url") or "").strip()
            img_data = str(item.get("image_data_url") or "").strip()
            if not img_url and pid and aid:
                img_url = f"/api/papers/{pid}/visuals/{aid}"
            if not img_url and not img_data:
                continue
            try:
                visual_items.append(
                    VisualEvidence(
                        paper_id=pid,
                        asset_id=aid,
                        paper_title=str(item.get("paper_title") or item.get("title") or "").strip(),
                        page_number=max(1, int(item.get("page_number") or 1)),
                        caption=str(item.get("caption") or "").strip(),
                        kind=str(item.get("kind") or "embedded_image").strip(),
                        mime_type=str(item.get("mime_type") or "image/png").strip(),
                        image_url=img_url,
                        image_data_url=img_data,
                        relevance_note=str(item.get("relevance_note") or "").strip(),
                    )
                )
            except Exception:
                continue

        cleaned_caveats = [str(c).strip() for c in (caveats or []) if str(c).strip()]

        try:
            structured = StructuredAnswer(
                short_answer=short_answer.strip(),
                confidence_level=confidence_level,  # type: ignore[arg-type]
                confidence_summary=confidence_summary.strip(),
                caveats=cleaned_caveats,
                simple_explanation=steps,
                everyday_analogy=everyday_analogy.strip(),
                key_takeaways=[str(t).strip() for t in (key_takeaways or []) if str(t).strip()],
                glossary=terms,
                paper_evaluations=evaluations,
                visuals=visual_items,
                follow_up_questions=[
                    str(q).strip() for q in (follow_up_questions or []) if str(q).strip()
                ],
            )
        except Exception as exc:
            return json.dumps({"rendered": False, "error": f"Invalid structured answer: {exc}"})

        if not structured.short_answer:
            return json.dumps({"rendered": False, "error": "short_answer must not be empty."})

        wm.put("structured_answer", structured.model_dump(), author="paper_agent")
        wm.record_trace(
            "paper_agent",
            "tool",
            "present_answer",
            confidence_level=structured.confidence_level,
            caveats=len(structured.caveats),
            papers_evaluated=len(structured.paper_evaluations),
            visuals=len(structured.visuals),
            glossary_terms=len(structured.glossary),
        )
        return json.dumps(
            {
                "rendered": True,
                "confidence_level": structured.confidence_level,
                "caveats": len(structured.caveats),
                "papers_evaluated": len(structured.paper_evaluations),
                "visuals_attached": len(structured.visuals),
                "note": (
                    "The answer summary card is now populated and this turn is complete."
                ),
            }
        )

    return [present_answer]


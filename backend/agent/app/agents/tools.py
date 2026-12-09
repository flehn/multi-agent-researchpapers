"""Strands @tool builders for paper ingestion, catalog inspection, and direct paper reading."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
from paper_core.models import (
    ExplanationStep,
    GlossaryTerm,
    PaperAnalysis,
    PaperEvidenceEvaluation,
    StructuredAnswer,
)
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
        """List available papers with their IDs, titles, page counts, summaries, and study profiles."""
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
                "study_type": p.analysis.study_type if p.analysis else "",
                "sample_size": p.analysis.sample_size if p.analysis else "",
            }
            for p in papers
        ]
        return json.dumps({"papers": payload})

    return [list_papers]


def _safe_doc_name(title: str, fallback: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", title)[:48] or fallback


def build_paper_reader_tools(
    store: PaperStore,
    *,
    allowed_paper_ids: list[str] | None = None,
) -> list[Any]:
    """Direct multimodal paper reading tools (overview + raw PDF bytes / text reader)."""
    allowed_set = set(allowed_paper_ids) if allowed_paper_ids else None

    def _get_allowed_doc(paper_id: str):
        if allowed_set is not None and paper_id not in allowed_set:
            return None
        return store.get(paper_id)

    @tool(context=True)
    def get_paper_overview(tool_context: ToolContext, paper_id: str) -> str:
        """Return a paper's metadata and full-PDF analysis (summary, key findings, topics, sections)."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = _get_allowed_doc(paper_id)
        if doc is None:
            return json.dumps({"error": f"Paper '{paper_id}' not found."})
        wm.record_trace("paper_agent", "tool", "get_paper_overview", paper_id=paper_id)
        return json.dumps(
            {
                "paper_id": doc.metadata.paper_id,
                "title": doc.metadata.title,
                "page_count": doc.metadata.page_count,
                "has_raw_pdf": doc.metadata.has_raw_pdf,
                "raw_size_bytes": doc.metadata.raw_size_bytes,
                "analysis": doc.metadata.analysis.model_dump() if doc.metadata.analysis else None,
            }
        )

    @tool(context=True)
    def read_paper(tool_context: ToolContext, paper_id: str) -> dict[str, Any]:
        """Load a stored paper from S3 and return its raw PDF bytes (or full text) directly to the VLM.

        Args:
            paper_id: Identifier of the paper to read.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = _get_allowed_doc(paper_id)
        if doc is None:
            return {
                "status": "error",
                "content": [{"text": json.dumps({"error": f"Paper '{paper_id}' not found."})}],
            }

        if doc.metadata.has_raw_pdf:
            raw_bytes = store.get_raw_bytes(paper_id)
            if not raw_bytes:
                return {
                    "status": "error",
                    "content": [
                        {
                            "text": json.dumps(
                                {"error": f"Raw PDF bytes for '{paper_id}' are missing in storage."}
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
                mode="raw_pdf_bytes",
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
                                "page_count": doc.metadata.page_count,
                                "mode": "raw_pdf_bytes",
                                "bytes": len(raw_bytes),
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

        if doc.metadata.has_raw_image:
            raw_bytes = store.get_raw_bytes(paper_id)
            if not raw_bytes:
                return {
                    "status": "error",
                    "content": [
                        {
                            "text": json.dumps(
                                {"error": f"Raw image bytes for '{paper_id}' are missing in storage."}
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
        read_ids = list(wm.get("read_paper_ids") or [])
        if paper_id not in read_ids:
            read_ids.append(paper_id)
            wm.put("read_paper_ids", read_ids, author="paper_agent")
        wm.record_trace(
            "paper_agent",
            "tool",
            "read_paper",
            paper_id=paper_id,
            mode="text",
            chars=len(full_text),
        )
        return {
            "status": "success",
            "content": [
                {
                    "text": json.dumps(
                        {
                            "paper_id": doc.metadata.paper_id,
                            "title": doc.metadata.title,
                            "mode": "text",
                            "text": full_text,
                        }
                    )
                }
            ],
        }

    return [get_paper_overview, read_paper]


def build_ingestion_tools(
    store: PaperStore,
    *,
    original_url: str | None = None,
    staged_doc: Any | None = None,
    staged_raw: bytes | None = None,
    staged_filename: str | None = None,
    allow_url_tools: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> list[Any]:
    """Tools for the unified Paper Agent (inspect, download raw PDF directly to VLM, then save)."""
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
    ) -> str:
        """Search legitimate open-access repositories (OpenAlex, arXiv) for an open PDF URL."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        results = await search_open_access_pdf(
            query=query.strip() or None,
            doi=doi.strip() or None,
            http_client=http_client,
        )
        wm.record_trace(
            "paper_agent",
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
    ) -> dict[str, Any]:
        """Download a PDF or HTML paper into memory and pass raw PDF bytes directly to the VLM."""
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
                "paper_agent",
                "tool",
                "download_and_preview_paper",
                url=url,
                method=pending["method"],
                bytes=len(raw_bytes),
                estimated_pages=doc.metadata.page_count,
            )
            meta_info = {
                "downloaded": True,
                "method": pending["method"],
                "title": doc.metadata.title,
                "content_type": doc.metadata.content_type,
                "estimated_pages": doc.metadata.page_count,
                "bytes": len(raw_bytes),
                "has_raw_pdf": doc.metadata.has_raw_pdf,
            }
            if doc.metadata.has_raw_pdf:
                return {
                    "status": "success",
                    "content": [
                        {"text": json.dumps(meta_info)},
                        {
                            "document": {
                                "format": "pdf",
                                "name": _safe_doc_name(doc.metadata.title, doc.metadata.paper_id),
                                "source": {"bytes": raw_bytes},
                            }
                        },
                    ],
                }
            meta_info["text"] = doc.full_text[:48000]
            return {"status": "success", "content": [{"text": json.dumps(meta_info)}]}
        except Exception as exc:
            return {
                "status": "error",
                "content": [
                    {"text": json.dumps({"downloaded": False, "error": str(exc), "url": url})}
                ],
            }

    @tool(context=True)
    def save_paper(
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
    ) -> str:
        """Persist the verified paper (raw file + metadata + plain-English study profile) to S3 and DynamoDB."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = pending.get("doc")
        if doc is None:
            return json.dumps(
                {
                    "error": "No paper has been downloaded or staged yet. Call download_and_preview_paper first."
                }
            )

        analysis = PaperAnalysis(
            title=title.strip() or doc.metadata.title,
            authors=[str(a) for a in (authors or []) if str(a).strip()],
            summary=summary.strip(),
            key_findings=[str(f) for f in (key_findings or []) if str(f).strip()],
            topics=[str(t) for t in (topics or []) if str(t).strip()],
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

        store.save(
            doc,
            raw_bytes=pending.get("raw_bytes"),
            raw_filename=pending.get("filename"),
        )

        saved_ids = list(wm.get("saved_paper_ids") or [])
        if doc.metadata.paper_id not in saved_ids:
            saved_ids.append(doc.metadata.paper_id)
            wm.put("saved_paper_ids", saved_ids, author="paper_agent")
        wm.put("saved_paper_id", doc.metadata.paper_id, author="paper_agent")
        wm.put("resolved_url", pending.get("resolved_url"), author="paper_agent")
        wm.put("ingest_method", pending.get("method") or "upload", author="paper_agent")
        wm.record_trace(
            "paper_agent",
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
                "page_count": doc.metadata.page_count,
                "raw_storage_key": doc.metadata.raw_storage_key,
                "document_storage_key": doc.metadata.document_storage_key,
            }
        )

    if original_url is not None or allow_url_tools:
        return [inspect_webpage, lookup_open_access_pdf, download_and_preview_paper, save_paper]
    return [save_paper]


def build_answer_tools() -> list[Any]:
    """Tools for rendering structured, UI-first plain-English answers with evidence appraisals."""

    @tool(context=True)
    def present_answer(
        tool_context: ToolContext,
        short_answer: str,
        confidence_level: str = "moderate",
        confidence_summary: str = "",
        simple_explanation: list[dict[str, str]] | None = None,
        everyday_analogy: str = "",
        key_takeaways: list[str] | None = None,
        glossary: list[dict[str, str]] | None = None,
        paper_evaluations: list[dict[str, Any]] | None = None,
        follow_up_questions: list[str] | None = None,
    ) -> str:
        """Render the final answer as rich visual UI cards instead of a wall of plain text.

        ALWAYS call this tool when answering a user's knowledge question. Write every field in
        simple, everyday English assuming zero prior background knowledge.

        Args:
            short_answer: 1-2 crystal-clear sentences answering the user's question in plain English.
            confidence_level: Overall evidence strength across the papers:
                "strong", "moderate", "preliminary", "mixed", or "insufficient".
            confidence_summary: 1 plain-English sentence explaining WHY evidence strength is at this level.
            simple_explanation: 2-5 bite-sized step cards walking through the topic from scratch.
                Each item: {"title": "Short plain heading", "explanation": "Simple 1-3 sentence explanation"}.
            everyday_analogy: Optional relatable real-world analogy that makes the idea click.
            key_takeaways: 2-4 short, scannable bullet takeaways in plain English.
            glossary: Plain-English definitions for any technical/scientific terms mentioned.
                Each item: {"term": "Technical term", "plain_meaning": "Simple everyday meaning"}.
            paper_evaluations: Scientific quality appraisal for EACH paper backing the answer.
                Each item dict supports:
                - paper_id (str): Paper ID from list_papers (if available).
                - paper_title (str, required): Readable title of the paper.
                - authors_or_year (str): Short label like "Smith et al., 2023".
                - relevance_stance (str): "supports", "partially_supports", "contradicts", or "contextual".
                - evidence_rating (int, 1-5): How rigorously this paper analyzed this claim (5=strongest, 1=weakest).
                - evidence_rating_label (str): Short plain label like "Strong Causal Experiment" or "Correlational Only".
                - study_design (str): One of "causal_experiment", "quasi_experimental", "correlational",
                  "meta_analysis", "benchmark_simulation", "qualitative_case_study", "theoretical_review".
                - study_design_label (str): Plain-English study type (e.g., "Randomized Controlled Trial" or "Observational Survey").
                - proves_causation (bool): True ONLY if the study design can establish cause-and-effect; False for correlational/observational studies.
                - sample_size (str): Exact participants/data studied (e.g., "420 adults", "12 benchmarks", "Not reported").
                - sample_adequacy (str): "large", "moderate", "small", or "not_applicable".
                - sample_adequacy_note (str): Plain-English verdict on whether there were enough participants/data.
                - main_approach (str): Simple explanation of HOW the researchers tested or measured this.
                - main_findings (list[str]): Plain-English bullet list of what the paper found relevant to this question.
                - limitations (list[str]): Honest bullet list of caveats, weaknesses, or missing pieces.
                - rating_rationale (str): 1-2 plain-English sentences explaining why this paper got its 1-5 rating.
                - citation_pages (list[str]): Optional page/table references like ["p. 4", "Table 2"].
            follow_up_questions: 2-3 simple suggested next questions the user might want to explore.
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

        try:
            structured = StructuredAnswer(
                short_answer=short_answer.strip(),
                confidence_level=confidence_level,  # type: ignore[arg-type]
                confidence_summary=confidence_summary.strip(),
                simple_explanation=steps,
                everyday_analogy=everyday_analogy.strip(),
                key_takeaways=[str(t).strip() for t in (key_takeaways or []) if str(t).strip()],
                glossary=terms,
                paper_evaluations=evaluations,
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
            steps=len(structured.simple_explanation),
            papers_evaluated=len(structured.paper_evaluations),
            glossary_terms=len(structured.glossary),
        )
        return json.dumps(
            {
                "rendered": True,
                "confidence_level": structured.confidence_level,
                "papers_evaluated": len(structured.paper_evaluations),
                "note": (
                    "The interactive UI cards are now populated. Reply with a brief 1-sentence "
                    "plain-English closing line (do not repeat the whole structured breakdown in text)."
                ),
            }
        )

    return [present_answer]


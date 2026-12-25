"""Batch paper download tool that fans out multi-paper requests to ``paper_download_agent`` via SQS.

Only ``paper_download_agent`` is responsible for downloading papers (one paper per isolated
agent run). When ``paper_agent`` discovers or extracts multiple papers (in chat or from a
reading-list/schedule upload), it calls ``enqueue_paper_downloads`` once to:

1. Deduplicate candidates against the existing Knowledge Base.
2. Create a tracked ``BatchIngestionJob`` visible in the Papers -> Ingestion Jobs panel.
3. Enqueue one SQS ``acquire_paper`` task per new paper (or spawn bounded local background
   ``paper_download_agent`` tasks when SQS is not configured).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from paper_core.batch_jobs import (
    BatchIngestionJob,
    BatchJobStore,
    BatchPaperItem,
    build_batch_job_payload_for_sqs,
)
from paper_core.dynamodb_store import DynamoDBPaperStore, normalize_arxiv_id, normalize_doi
from paper_core.references import candidate_dedup_keys
from strands import ToolContext, tool

from app.agents.decisions import DecisionService
from app.agents.download_agent import run_paper_download_agent
from app.agents.models import ModelProviderFactory
from app.config import Settings
from app.loop.working_memory import get_or_create_working_memory

logger = logging.getLogger("app.batch_download")

# Guardrail cap so a single LLM tool call cannot enqueue an unbounded number of downloads.
MAX_BATCH_ENQUEUE_PAPERS = 50
# Bounded local fallback concurrency when SQS is not configured (e.g., local dev / unit tests).
LOCAL_BATCH_MAX_CONCURRENCY = 3


def _coerce_paper_list(raw_papers: Any) -> list[dict[str, Any]]:
    """Accept either a list of paper dicts or a JSON-encoded list string from the model."""
    if isinstance(raw_papers, str):
        stripped = raw_papers.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except Exception:
            return []
        raw_papers = parsed
    if not isinstance(raw_papers, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in raw_papers:
        if isinstance(entry, dict):
            out.append(entry)
        elif isinstance(entry, str) and entry.strip():
            val = entry.strip()
            if val.startswith(("http://", "https://")):
                out.append({"url": val})
            else:
                out.append({"title": val})
    return out


def _send_sqs_batch_items(
    sqs_client: Any,
    queue_url: str,
    job: BatchIngestionJob,
    queued_items: list[BatchPaperItem],
) -> None:
    """Publish one SQS acquire_paper message per queued paper (batched up to 10/call)."""
    for start in range(0, len(queued_items), 10):
        chunk = queued_items[start : start + 10]
        entries = [
            {
                "Id": f"item-{it.index}",
                "MessageBody": build_batch_job_payload_for_sqs(job, it),
            }
            for it in chunk
        ]
        if hasattr(sqs_client, "send_message_batch"):
            sqs_client.send_message_batch(QueueUrl=queue_url, Entries=entries)
        else:
            for entry in entries:
                sqs_client.send_message(QueueUrl=queue_url, MessageBody=entry["MessageBody"])


def build_enqueue_paper_downloads_tool(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    paper_store: DynamoDBPaperStore,
    batch_job_store: BatchJobStore,
    get_sqs_client: Callable[[], Any | None],
    track_background_task: Callable[[asyncio.Task[Any]], None] | None = None,
    http_client: httpx.AsyncClient | None = None,
    added_by_user_id: str | None = None,
    decision_service: DecisionService | None = None,
    default_source_label: str = "Paper download batch",
) -> Any:
    """Build the ``enqueue_paper_downloads`` tool for background multi-paper acquisition."""

    @tool(context=True)
    async def enqueue_paper_downloads(
        tool_context: ToolContext,
        papers: list[dict[str, Any]],
        source_label: str = "",
    ) -> str:
        """Queue multiple papers for background download — each paper runs on its own isolated `paper_download_agent`.

        Use this tool whenever you need to download **2 or more papers** (from online search results,
        a reading list, or an uploaded conference/bibliography image). Do NOT download papers one by
        one in chat context when there are multiple papers; pass the full list here once.

        Args:
            papers: List of paper objects. Each object should include as many known fields as
                available: `title`, `url` (direct PDF or landing page URL), `doi`, `arxiv_id`,
                `authors`, and `notes`.
            source_label: Short label for the Ingestion Jobs tracker (e.g., "Chat: JEPA papers"
                or the uploaded filename).
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        user_id = (
            added_by_user_id
            or str(tool_context.invocation_state.get("user_id") or "").strip()
            or "anonymous"
        )
        raw_entries = _coerce_paper_list(papers)
        if not raw_entries:
            return json.dumps(
                {
                    "status": "error",
                    "error": "No valid paper entries were provided. Pass a non-empty list of paper dicts with title/url/doi.",
                }
            )

        now_ms = int(time.time() * 1000)
        seen_keys: set[str] = set()
        items: list[BatchPaperItem] = []
        queued_items: list[BatchPaperItem] = []
        already_in_library: list[dict[str, str]] = []
        truncated_count = max(0, len(raw_entries) - MAX_BATCH_ENQUEUE_PAPERS)
        catalog = await paper_store.alist_papers()

        for entry in raw_entries[:MAX_BATCH_ENQUEUE_PAPERS]:
            title = str(entry.get("title") or "").strip()
            url = str(entry.get("url") or entry.get("pdf_url") or "").strip()
            doi = normalize_doi(str(entry.get("doi") or "").strip())
            arxiv_id = normalize_arxiv_id(
                str(entry.get("arxiv_id") or "").strip() or url
            )
            authors = str(entry.get("authors") or "").strip()
            notes_parts = [str(entry.get("notes") or "").strip()]
            if authors:
                notes_parts.insert(0, f"Authors: {authors}")
            notes = " | ".join(p for p in notes_parts if p)

            if not (title or url or doi or arxiv_id):
                continue

            if not url and arxiv_id:
                url = f"https://arxiv.org/pdf/{arxiv_id}"

            dedup_keys = candidate_dedup_keys(
                doi=doi, arxiv_id=arxiv_id, url=url, title=title
            )
            if dedup_keys and (dedup_keys & seen_keys):
                continue
            seen_keys |= dedup_keys

            existing = await paper_store.afind_existing_paper(
                doi=doi,
                url=url,
                title=title,
                catalog=catalog,
            )
            idx = len(items)
            if existing is not None:
                updated = await paper_store.aadd_owner_if_missing(existing.paper_id, user_id) or existing
                items.append(
                    BatchPaperItem(
                        index=idx,
                        url=url or updated.source_ref or "",
                        title=title or updated.title,
                        doi=doi or updated.doi,
                        arxiv_id=arxiv_id,
                        notes=notes,
                        status="duplicate",
                        paper_id=updated.paper_id,
                        saved_title=updated.title,
                        message="Already in paper library (skipped download).",
                        updated_at_ms=now_ms,
                    )
                )
                already_in_library.append(
                    {"paper_id": updated.paper_id, "title": updated.title}
                )
                parent_saved = list(wm.get("saved_paper_ids") or [])
                if updated.paper_id not in parent_saved:
                    parent_saved.append(updated.paper_id)
                    wm.put("saved_paper_ids", parent_saved, author="paper_agent")
            else:
                item = BatchPaperItem(
                    index=idx,
                    url=url,
                    title=title or url or doi or arxiv_id,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    notes=notes,
                    status="queued",
                    message="Queued for paper_download_agent...",
                    updated_at_ms=now_ms,
                )
                items.append(item)
                queued_items.append(item)

        if not items:
            return json.dumps(
                {
                    "status": "error",
                    "error": "No valid papers with title, url, doi, or arxiv_id were found in the list.",
                }
            )

        label = (
            (source_label or "").strip()
            or str(tool_context.invocation_state.get("filename") or "").strip()
            or default_source_label
        )
        job = await asyncio.to_thread(
            batch_job_store.create_job,
            BatchIngestionJob(
                user_id=user_id,
                filename=label[:160],
                max_concurrency=LOCAL_BATCH_MAX_CONCURRENCY,
                truncated_count=truncated_count,
                items=items,
            ),
        )

        queue_url = (settings.ingestion_queue_url or "").strip()
        sqs_client = get_sqs_client() if queue_url else None
        dispatch_mode = "none"

        if queued_items:
            if sqs_client is not None and queue_url:
                await asyncio.to_thread(
                    _send_sqs_batch_items,
                    sqs_client,
                    queue_url,
                    job,
                    queued_items,
                )
                dispatch_mode = "sqs"
                logger.info(
                    "chat_batch_downloads_enqueued_sqs job_id=%s total=%d queued=%d duplicates=%d",
                    job.job_id,
                    job.total_items,
                    len(queued_items),
                    job.duplicate_count,
                )
            else:
                dispatch_mode = "local_background"
                sem = asyncio.Semaphore(LOCAL_BATCH_MAX_CONCURRENCY)

                async def _run_local_batch() -> None:
                    async def _process_one(item: BatchPaperItem) -> None:
                        async with sem:
                            if await asyncio.to_thread(batch_job_store.is_job_cancelled, job.job_id):
                                await asyncio.to_thread(
                                    batch_job_store.update_item,
                                    job.job_id,
                                    item.item_id,
                                    index=item.index,
                                    status="cancelled",
                                    message="Cancelled before download started.",
                                )
                                return
                            await asyncio.to_thread(
                                batch_job_store.update_item,
                                job.job_id,
                                item.item_id,
                                index=item.index,
                                status="processing",
                                message="Downloading via paper_download_agent...",
                            )
                            try:
                                res = await run_paper_download_agent(
                                    settings=settings,
                                    model_factory=model_factory,
                                    paper_store=paper_store,
                                    url=item.url,
                                    title=item.title,
                                    doi=item.doi,
                                    notes=item.notes,
                                    user_id=user_id,
                                    http_client=http_client,
                                    decision_service=decision_service,
                                )
                                saved_pid = res.saved_paper_ids[0] if res.saved_paper_ids else ""
                                item_status = (
                                    res.status
                                    if res.status in {"saved", "paywalled", "rejected", "failed"}
                                    else "failed"
                                )
                                await asyncio.to_thread(
                                    batch_job_store.update_item,
                                    job.job_id,
                                    item.item_id,
                                    index=item.index,
                                    status=item_status,  # type: ignore[arg-type]
                                    paper_id=saved_pid or None,
                                    saved_title=item.title,
                                    message=res.message[:400],
                                )
                            except Exception as exc:
                                logger.warning(
                                    "local_batch_download_item_failed job_id=%s item=%s err=%s",
                                    job.job_id,
                                    item.item_id,
                                    exc,
                                )
                                await asyncio.to_thread(
                                    batch_job_store.update_item,
                                    job.job_id,
                                    item.item_id,
                                    index=item.index,
                                    status="failed",
                                    message=f"Download failed: {exc}"[:400],
                                )

                    await asyncio.gather(*(_process_one(it) for it in queued_items))

                task = asyncio.create_task(_run_local_batch())
                if track_background_task is not None:
                    track_background_task(task)
                logger.info(
                    "chat_batch_downloads_started_local job_id=%s total=%d queued=%d duplicates=%d",
                    job.job_id,
                    job.total_items,
                    len(queued_items),
                    job.duplicate_count,
                )

        enqueued_jobs = list(wm.get("enqueued_batch_jobs") or [])
        enqueued_jobs.append(job.model_dump(mode="json"))
        wm.put("enqueued_batch_jobs", enqueued_jobs, author="paper_agent")
        wm.record_trace(
            "paper_agent",
            "tool",
            "enqueue_paper_downloads",
            job_id=job.job_id,
            source_label=label[:120],
            total=job.total_items,
            queued=len(queued_items),
            duplicates=job.duplicate_count,
            dispatch_mode=dispatch_mode,
        )

        return json.dumps(
            {
                "status": "queued" if queued_items else "all_duplicates",
                "job_id": job.job_id,
                "dispatch_mode": dispatch_mode,
                "total": job.total_items,
                "queued_count": len(queued_items),
                "duplicate_count": len(already_in_library),
                "truncated_count": truncated_count,
                "queued_titles": [it.title[:120] for it in queued_items],
                "already_in_library": already_in_library,
                "message": (
                    f"Queued {len(queued_items)} paper(s) for isolated background download via "
                    f"paper_download_agent (job {job.job_id}; {len(already_in_library)} already in library). "
                    "Track live progress in Papers -> Ingestion Jobs. The downloads take minutes: do not "
                    "wait for them, search for the papers, or keep a to-do open for them."
                    if queued_items
                    else f"All {len(already_in_library)} paper(s) are already in your Knowledge Base."
                ),
            }
        )

    return enqueue_paper_downloads

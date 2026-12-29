"""Dedicated Paper Download Specialist Agent (OpenRouter: meta/muse-ember-1.1 + thinkingmachines/inkling-2-mini fallback).

This specialist agent focuses exclusively on paper discovery, website inspection,
open-access PDF acquisition into Strands Stash, Page-1 verification (reading deeper
from Stash only when Page 1 looks suspicious or non-paper), and saving via ``save_paper``.

It can be invoked in two ways:
1. **By the main orchestrator (`paper_agent`) as a tool (`acquire_paper`)** — enabling
   concurrent, isolated per-paper acquisition when an uploaded image/schedule lists
   many papers (so each paper gets its own fresh, tiny context window).
2. **Directly after a frontend upload or URL submission** — via ``build_paper_download_agent``
   and ``run_paper_download_agent`` (or streaming in ``ingest_link_stream`` / ``action="acquire_paper"``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from paper_core.dynamodb_store import DynamoDBPaperStore
from paper_core.feed import FactStore
from paper_core.library_overview import LibraryOverviewCache
from paper_core.open_access import resolve_doi_by_title
from strands import Agent, ToolContext, tool
from strands.types.agent import Limits
from strands.vended_tools import read as stash_read_tool
from strands.vended_tools.web_fetch import make_web_fetch

from app.agents.context_management import build_current_time_injector
from app.agents.decisions import DecisionService
from app.agents.library_overview_tool import build_library_overview_tool
from app.agents.models import ModelProviderFactory
from app.agents.open_access_status import (
    OPEN_ACCESS_BLOCKED,
    open_access_blocked_message,
    pass_message_to_parent,
)
from app.agents.tool_names import assert_unique_tool_names, tool_name_of
from app.agents.tools import build_ingestion_tools
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.safety_guard import ModelInputSafetyGuardHook
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    get_or_create_working_memory,
)
from app.stash import StashWorkspace, prepare_stash_workspace

logger = logging.getLogger("app.download_agent")

PAPER_DOWNLOAD_AGENT_NAME = "paper_download_agent"

PAPER_DOWNLOAD_SYSTEM_PROMPT = (
    "You are the Paper Download Specialist Agent — the sole agent responsible for downloading "
    "papers, handling **exactly one paper per invocation**. Your job is to locate, download, "
    "verify, and save that single genuine research/technical paper into the knowledge base.\n\n"
    "Workflow:\n"
    "1. **Find the actual full paper (open-access PDF or official PMC/JATS/ScienceDirect full-text XML)**:\n"
    "   - If the prompt already provides a direct PDF URL, ScienceDirect article URL (`sciencedirect.com/.../pii/...`), "
    "or open-access candidate, call `download_and_preview_paper(url=...)` directly — do NOT waste a turn re-calling `inspect_webpage`.\n"
    "   - If given a DOI, title, PubMed URL (`pubmed.ncbi.nlm.nih.gov`), or publisher DOI link "
    "(`doi.org/...`), call `lookup_open_access_pdf(doi=..., query=..., url=...)` FIRST — do NOT "
    "waste turns scraping PubMed/publisher HTML pages or guessing `europepmc.org`/`pmc.ncbi.nlm.nih.gov` "
    "web links (they often return browser challenges or 403s).\n"
    "   - `lookup_open_access_pdf` returns candidates already ranked by reliability: direct open "
    "repository/preprint PDFs first, official full-text XML API URLs (`eutils.ncbi.nlm.nih.gov/...&retmode=xml` "
    "and `api.elsevier.com/content/article/...`) second, and publisher PDFs last. Try candidates "
    "in order with `download_and_preview_paper(url=..., title=..., doi=...)`.\n"
    "   - Only use a DOI that the prompt or a tool result gave you. **NEVER** write a DOI from memory. "
    "Skip a candidate whose `title` names a different paper.\n"
    "   - Only call `inspect_webpage(url)` when given a non-DOI, non-PubMed, non-ScienceDirect webpage URL without a "
    "direct PDF candidate.\n"
    "   - If all ranked candidates from `lookup_open_access_pdf` fail (403, challenge page, or "
    "abstract-only) and no other open-access full text is listed, STOP immediately and report "
    "clearly that the paper is paywalled/inaccessible (or, when a candidate has `open_access: yes`, that it is "
    "open access but the download was blocked) — never loop guessing URLs until turn limits.\n"
    "2. **Download to Stash and verify Page 1**:\n"
    "   - Call `download_and_preview_paper(url=..., title=...)` (or `download_and_preview_paper(local_pdf_path=..., title=...)`). "
    "Both full-text PDFs (`method: 'pdf'`) and official PMC/JATS/ScienceDirect full-text XML articles "
    "(`method: 'xml'`) are parsed cleanly and stored in your Stash workspace outside context, and "
    "you receive **Page 1** plus `paper_key` and `stash_full_text_path`.\n"
    "   - Check Page 1 (`page_1_text`, `method`, `estimated_pages`). If Page 1 clearly confirms "
    "this is the full research paper matching the target, **proceed IMMEDIATELY to Step 3 on your "
    "very next turn**.\n"
    "   - **NEVER** call `read` on `stash_full_text_path` just to collect optional metadata fields "
    "(such as `sections`, `limitations`, `sample_size`, or extra `key_findings`) — downstream fact "
    "extraction analyzes the full paper after saving. **Only** call `read` if Page 1 looks genuinely "
    "suspicious, empty, corrupted, or not like a real research paper.\n"
    "   - **NEVER** call `lookup_open_access_pdf` or `inspect_webpage` again once "
    "`download_and_preview_paper` has already returned `downloaded: true` for a valid full-text "
    "PDF or XML paper.\n"
    "3. **Save verified paper immediately**:\n"
    "   - Call `save_paper(paper_key=..., title=..., summary=..., authors=...)` using Page 1 / the "
    "abstract. Only `paper_key`, `title`, and a concise `summary` are required; include other "
    "optional fields (`key_findings`, `topics`, `page_count`, `doi`, etc.) only if already visible "
    "on Page 1.\n"
    "   - Keep your final response concise: state whether the paper was saved (with title/paper_id), "
    "paywalled, rejected, or not found."
)


@dataclass(slots=True)
class DownloadAgentResult:
    """Outcome from running the dedicated paper_download_agent."""

    status: str  # "saved" | "paywalled" | "rejected" | "failed"
    message: str
    saved_paper_ids: list[str] = field(default_factory=list)
    resolved_url: str | None = None
    method: str = "none"
    model_used: str = ""
    warnings: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str = ""  # OPEN_ACCESS_BLOCKED when a free paper could not be downloaded


_DOWNLOAD_INFRA_ERROR_MARKERS: tuple[str, ...] = (
    "storageerror",
    "embedding request",
    "http 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "http 524",
    "http 529",
    "spending cap",
    "billing account",
    "infrastructure error",
    "storage backend",
    "dynamodb",
)


_LIMIT_STOP_REASONS = frozenset(
    {
        "limit_turns",
        "limit_max_turns",
        "limit_total_tokens",
        "max_tokens",
        "tool_quota_exceeded",
    }
)


def _extract_download_metrics(result: Any) -> dict[str, Any]:
    metrics = getattr(result, "metrics", None)
    if metrics is None or not hasattr(metrics, "get_summary"):
        return {}
    raw = metrics.get_summary()
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if k != "traces"}


def _last_tool_error_detail(wm: SharedWorkingMemory) -> str:
    for ev in reversed(wm.get_trace()):
        ev_dict = ev.to_dict() if hasattr(ev, "to_dict") else {}
        details = ev_dict.get("details") or {}
        if details.get("status") == "error" or details.get("has_exception") or details.get("error"):
            tool_name = str(details.get("tool_name") or ev_dict.get("event_name") or "tool")
            err = str(details.get("error") or details.get("exception") or "").strip()
            if err:
                return f"{tool_name}: {err[:300]}"
    return ""


def _classify_download_status(
    message: str,
    saved_ids: list[str],
    *,
    save_tool_failed: bool = False,
) -> str:
    if saved_ids:
        return "saved"
    if save_tool_failed:
        return "failed"
    lower = (message or "").lower()
    if any(marker in lower for marker in _DOWNLOAD_INFRA_ERROR_MARKERS):
        return "failed"
    if "paywall" in lower or "subscribe" in lower or "institutional access" in lower:
        return "paywalled"
    if "not a research paper" in lower or "not a paper" in lower or "reject" in lower:
        return "rejected"
    return "failed"


def build_paper_download_agent(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    paper_store: DynamoDBPaperStore,
    working_memory: SharedWorkingMemory,
    stash_workspace: StashWorkspace,
    original_url: str = "",
    http_client: httpx.AsyncClient | None = None,
    on_progress: Callable[[str, str, int | None], Any] | None = None,
    added_by_user_id: str | None = None,
    model_id_override: str | None = None,
    decision_service: DecisionService | None = None,
    fact_store: FactStore | None = None,
    library_overview_cache: LibraryOverviewCache | None = None,
) -> tuple[Agent, str]:
    """Build a lightweight, isolated ``paper_download_agent`` backed by OpenRouter + Stash."""
    # OpenRouter chat-completions models (meta/muse-ember-1.1, thinkingmachines/inkling-2-mini)
    # operate on clean JSON/text tool outputs rather than OpenAI binary `type: "file"` blocks.
    inline_pdf = settings.download_agent_provider != "openrouter"
    tools: list[Any] = build_ingestion_tools(
        paper_store,
        original_url=original_url,
        allow_url_tools=True,
        http_client=http_client,
        on_progress=on_progress,
        added_by_user_id=added_by_user_id,
        stash_workspace=stash_workspace,
        inline_pdf_preview=inline_pdf,
    )
    tools.append(
        build_library_overview_tool(
            paper_store=paper_store,
            fact_store=fact_store,
            cache=library_overview_cache,
            agent_name=PAPER_DOWNLOAD_AGENT_NAME,
            default_user_id=added_by_user_id,
        )
    )
    if settings.enable_web_fetch:
        tools.append(make_web_fetch())

    existing_names = {tool_name_of(t) for t in tools}
    if "read" not in existing_names:
        tools.append(stash_read_tool)

    system_prompt = (
        f"{PAPER_DOWNLOAD_SYSTEM_PROMPT}\n\n"
        f"Your Stash paper workspace directory is `{stash_workspace.papers_dir}`."
    )
    working_memory.set_system_prompt(system_prompt)

    build_kwargs: dict[str, Any] = {
        "role": "download_agent",
        "enable_web_search": False,
    }
    if model_id_override is not None:
        build_kwargs["model_id_override"] = model_id_override
    model = model_factory.build(**build_kwargs)
    model_used = (
        model_id_override
        or (
            settings.download_agent_model_id
            if settings.download_agent_provider == "openrouter"
            else settings.active_model_id
        )
    )

    external_tools = (
        list(getattr(stash_workspace.memory_manager, "tools", None) or [])
        if stash_workspace.memory_manager is not None
        else []
    )
    assert_unique_tool_names(tools, external_tools=external_tools)

    hooks: list[Any] = [
        ToolQuotaHook(
            agent_name=PAPER_DOWNLOAD_AGENT_NAME,
            max_tool_calls=settings.download_agent_max_tool_calls,
        )
    ]
    safety_guard: ModelInputSafetyGuardHook | None = None
    if decision_service is not None:
        safety_guard = ModelInputSafetyGuardHook(
            agent_name=PAPER_DOWNLOAD_AGENT_NAME,
            decision_service=decision_service,
            settings=settings,
            default_working_memory=working_memory,
        )
        hooks.append(safety_guard)

    agent = Agent(
        name=PAPER_DOWNLOAD_AGENT_NAME,
        model=model,
        system_prompt=system_prompt,
        tools=tools,
        memory_manager=stash_workspace.memory_manager,
        plugins=[
            AgentLoopTracerPlugin(
                agent_name=PAPER_DOWNLOAD_AGENT_NAME,
                default_working_memory=working_memory,
            ),
            build_current_time_injector(),
        ],
        hooks=hooks,
        callback_handler=None,
    )
    register_loop_middlewares(
        agent,
        agent_name=PAPER_DOWNLOAD_AGENT_NAME,
        working_memory=working_memory,
        safety_guard=safety_guard,
    )
    return agent, model_used


def build_download_prompt(
    *,
    url: str = "",
    title: str = "",
    authors: str = "",
    doi: str = "",
    oa_hint_url: str | None = None,
    notes: str = "",
) -> str:
    """Format a focused task prompt for ``paper_download_agent``."""
    lines: list[str] = (
        [f"Evaluate and ingest this URL if it is a valid research paper: {url.strip()}"]
        if url.strip()
        else ["Acquire, verify, and save the following research paper:"]
    )
    if title.strip():
        lines.append(f"- Title: {title.strip()}")
    if authors.strip():
        lines.append(f"- Authors: {authors.strip()}")
    if doi.strip():
        lines.append(f"- DOI / arXiv ID: {doi.strip()}")
    if oa_hint_url:
        lines.append(
            f"- Direct PDF candidate already discovered: {oa_hint_url} "
            "(call `download_and_preview_paper(url=...)` directly; skip `inspect_webpage`)"
        )
    if notes.strip():
        lines.append(f"- Additional context: {notes.strip()}")
    return "\n".join(lines)


async def run_paper_download_agent(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    paper_store: DynamoDBPaperStore,
    url: str = "",
    title: str = "",
    authors: str = "",
    doi: str = "",
    oa_hint_url: str | None = None,
    notes: str = "",
    user_id: str = "anonymous",
    http_client: httpx.AsyncClient | None = None,
    on_progress: Callable[[str, str, int | None], Any] | None = None,
    stash_workspace: StashWorkspace | None = None,
    parent_wm: SharedWorkingMemory | None = None,
    decision_service: DecisionService | None = None,
    fact_store: FactStore | None = None,
    library_overview_cache: LibraryOverviewCache | None = None,
) -> DownloadAgentResult:
    """Run ``paper_download_agent`` with automatic fallback from primary to secondary OpenRouter model."""
    existing = await paper_store.afind_existing_paper(
        doi=doi,
        url=url or (oa_hint_url or ""),
        title=title,
    )
    if existing is not None:
        updated_meta = await paper_store.aadd_owner_if_missing(existing.paper_id, user_id) or existing
        backfilled_visuals = 0
        if updated_meta.content_type == "text/html" and updated_meta.visual_asset_count == 0:
            backfill_fn = getattr(paper_store, "abackfill_html_visuals", None)
        elif updated_meta.has_raw_pdf:
            backfill_fn = getattr(paper_store, "abackfill_pdf_visuals", None)
        else:
            backfill_fn = None
        if callable(backfill_fn):
            try:
                backfilled_visuals = int(
                    await backfill_fn(updated_meta.paper_id, on_progress=on_progress)
                )
                if backfilled_visuals > 0:
                    updated_meta = await paper_store.aget_meta(updated_meta.paper_id) or updated_meta
            except Exception:
                backfilled_visuals = 0
        if parent_wm is not None:
            parent_saved = list(parent_wm.get("saved_paper_ids") or [])
            if updated_meta.paper_id not in parent_saved:
                parent_saved.append(updated_meta.paper_id)
                parent_wm.put("saved_paper_ids", parent_saved, author=PAPER_DOWNLOAD_AGENT_NAME)
            parent_wm.put("saved_paper_id", updated_meta.paper_id, author=PAPER_DOWNLOAD_AGENT_NAME)
            parent_wm.record_trace(
                PAPER_DOWNLOAD_AGENT_NAME,
                "subagent",
                "acquire_paper",
                title=updated_meta.title[:120],
                doi=updated_meta.doi,
                status="already_exists",
                paper_id=updated_meta.paper_id,
                backfilled_visuals=backfilled_visuals,
            )
        suffix = (
            f" — extracted & indexed {backfilled_visuals} embedded figures."
            if backfilled_visuals > 0
            else " — skipped re-downloading."
        )
        return DownloadAgentResult(
            status="saved",
            message=f"Already in library: '{updated_meta.title}' ({updated_meta.paper_id}){suffix}",
            saved_paper_ids=[updated_meta.paper_id],
            resolved_url=updated_meta.source_ref or url or None,
            method="existing",
            model_used="dedup-skip",
        )

    if title.strip() and not doi.strip() and not url.strip() and not oa_hint_url:
        # Without a DOI the agent only had a title search and guessed DOIs of other papers.
        doi = await resolve_doi_by_title(title, authors=authors, http_client=http_client)
        if parent_wm is not None:
            parent_wm.record_trace(
                PAPER_DOWNLOAD_AGENT_NAME, "tool", "DoiLookupByTitle", title=title[:120], doi=doi
            )

    owns_workspace = stash_workspace is None
    workspace = stash_workspace or await asyncio.to_thread(
        prepare_stash_workspace,
        settings,
        session_id=f"dl-{uuid.uuid4().hex[:12]}",
    )

    prompt = build_download_prompt(
        url=url,
        title=title,
        authors=authors,
        doi=doi,
        oa_hint_url=oa_hint_url,
        notes=notes,
    )
    limits: Limits = {
        "turns": settings.download_agent_max_turns,
        "total_tokens": settings.download_agent_max_total_tokens,
    }

    primary_model = settings.download_agent_model_id.strip()
    fallback_model = settings.download_agent_fallback_model_id.strip()
    candidate_overrides: list[str | None] = [None]
    if (
        settings.download_agent_provider == "openrouter"
        and fallback_model
        and fallback_model != primary_model
    ):
        candidate_overrides.append(fallback_model)

    last_error: Exception | None = None
    for idx, model_override in enumerate(candidate_overrides):
        local_wm = SharedWorkingMemory()
        agent: Agent | None = None
        merged_wm = False
        try:
            build_call_kwargs: dict[str, Any] = {
                "settings": settings,
                "model_factory": model_factory,
                "paper_store": paper_store,
                "working_memory": local_wm,
                "stash_workspace": workspace,
                "original_url": url,
                "http_client": http_client,
                "on_progress": on_progress,
                "added_by_user_id": user_id,
                "model_id_override": model_override,
                "decision_service": decision_service,
                "fact_store": fact_store,
                "library_overview_cache": library_overview_cache,
            }
            agent, model_used = build_paper_download_agent(**build_call_kwargs)
            result = await asyncio.wait_for(
                agent.invoke_async(
                    prompt,
                    invocation_state={
                        WORKING_MEMORY_STATE_KEY: local_wm,
                        "url": url,
                        "title": title,
                        "user_id": user_id,
                    },
                    limits=limits,
                ),
                timeout=settings.download_agent_timeout_seconds,
            )
            message = str(result).strip()
            stop_reason = str(getattr(result, "stop_reason", "") or "") or None
            run_metrics = _extract_download_metrics(result)
            if stop_reason:
                run_metrics["stop_reason"] = stop_reason
            saved_ids = list(local_wm.get("saved_paper_ids") or [])
            last_saved = local_wm.get("saved_paper_id")
            if last_saved and str(last_saved) not in saved_ids:
                saved_ids.append(str(last_saved))
            warnings = list(local_wm.get("indexing_warnings") or [])
            resolved_url = local_wm.get("resolved_url") or url or None
            method = str(local_wm.get("ingest_method") or ("pdf" if saved_ids else "none"))

            save_tool_failed = any(
                (ev.to_dict() if hasattr(ev, "to_dict") else {}).get("event_name") == "AfterToolCallEvent"
                and ((ev.to_dict() if hasattr(ev, "to_dict") else {}).get("details") or {}).get("tool_name")
                == "save_paper"
                and ((ev.to_dict() if hasattr(ev, "to_dict") else {}).get("details") or {}).get("status")
                == "error"
                for ev in local_wm.get_trace()
            )
            classified_status = _classify_download_status(
                message,
                saved_ids,
                save_tool_failed=save_tool_failed,
            )

            # Never return a blank error/message when the download agent failed or hit a limit.
            is_limit_stop = bool(
                stop_reason and (stop_reason in _LIMIT_STOP_REASONS or stop_reason.startswith("limit_"))
            )
            if not saved_ids and is_limit_stop and idx + 1 < len(candidate_overrides):
                logger.warning(
                    "download_agent_primary_limit_stop model=%s stop_reason=%s retrying_fallback=%s",
                    model_used,
                    stop_reason,
                    candidate_overrides[idx + 1],
                )
                continue
            if not saved_ids and (is_limit_stop or not message):
                last_err = _last_tool_error_detail(local_wm)
                if is_limit_stop:
                    reason_detail = f"Download agent reached budget limit ({stop_reason}) before saving the paper."
                elif save_tool_failed:
                    reason_detail = "Download agent encountered an error in save_paper."
                else:
                    reason_detail = (
                        f"Download agent finished ({stop_reason or 'no_output'}) without saving the paper."
                    )
                if last_err:
                    reason_detail = f"{reason_detail} Last error: {last_err}"
                if message and message not in reason_detail:
                    message = f"{reason_detail} ({message[:300]})"
                else:
                    message = reason_detail
                if is_limit_stop and classified_status != "saved":
                    classified_status = "failed"

            blocked_message = "" if saved_ids else open_access_blocked_message(local_wm, title=title)
            if blocked_message:
                classified_status, message = "failed", blocked_message

            if parent_wm is not None:
                if blocked_message:
                    pass_message_to_parent(parent_wm, blocked_message)
                parent_saved = list(parent_wm.get("saved_paper_ids") or [])
                for sid in saved_ids:
                    if sid not in parent_saved:
                        parent_saved.append(sid)
                if parent_saved:
                    parent_wm.put("saved_paper_ids", parent_saved, author=PAPER_DOWNLOAD_AGENT_NAME)
                    parent_wm.put("saved_paper_id", parent_saved[-1], author=PAPER_DOWNLOAD_AGENT_NAME)
                if warnings:
                    parent_warnings = list(parent_wm.get("indexing_warnings") or [])
                    for w in warnings:
                        if w not in parent_warnings:
                            parent_warnings.append(w)
                    parent_wm.put("indexing_warnings", parent_warnings, author=PAPER_DOWNLOAD_AGENT_NAME)
                parent_wm.merge_child_trace(local_wm)
                merged_wm = True
                parent_wm.record_trace(
                    PAPER_DOWNLOAD_AGENT_NAME,
                    "subagent",
                    "acquire_paper",
                    title=title[:120],
                    url=url[:160],
                    model_used=model_used,
                    status=classified_status,
                    saved_count=len(saved_ids),
                    stop_reason=stop_reason,
                    error=None if classified_status == "saved" else message[:300],
                )

            return DownloadAgentResult(
                status=classified_status,
                message=message,
                saved_paper_ids=saved_ids,
                resolved_url=str(resolved_url) if resolved_url else None,
                method=method,
                model_used=model_used,
                warnings=warnings,
                stop_reason=stop_reason,
                metrics=run_metrics,
                reason=OPEN_ACCESS_BLOCKED if blocked_message else "",
            )
        except Exception as exc:
            last_error = exc
            if idx + 1 < len(candidate_overrides):
                logger.warning(
                    "download_agent_primary_failed model=%s err=%s retrying_fallback=%s",
                    primary_model,
                    exc,
                    candidate_overrides[idx + 1],
                )
                continue
        finally:
            if parent_wm is not None and not merged_wm:
                parent_wm.merge_child_trace(local_wm)
            if owns_workspace:
                await workspace.flush_and_cleanup(agent)
            elif agent is not None and hasattr(agent, "cleanup"):
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(agent.cleanup)

    err_msg = (
        f"Paper download agent timed out after {settings.download_agent_timeout_seconds:.0f}s."
        if isinstance(last_error, TimeoutError)
        else f"Paper download agent failed ({type(last_error).__name__}): {last_error}"
    )
    stop_reason_err = "timeout" if isinstance(last_error, TimeoutError) else type(last_error).__name__
    if parent_wm is not None:
        parent_wm.record_trace(
            PAPER_DOWNLOAD_AGENT_NAME,
            "subagent",
            "acquire_paper_error",
            title=title[:120],
            url=url[:160],
            stop_reason=stop_reason_err,
            error=err_msg,
        )
    return DownloadAgentResult(
        status="failed",
        message=err_msg,
        model_used=fallback_model or primary_model,
        stop_reason=stop_reason_err,
        metrics={"stop_reason": stop_reason_err},
    )


def build_acquire_paper_tool(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    paper_store: DynamoDBPaperStore,
    stash_workspace: StashWorkspace | None = None,
    http_client: httpx.AsyncClient | None = None,
    on_progress: Callable[[str, str, int | None], Any] | None = None,
    added_by_user_id: str | None = None,
    decision_service: DecisionService | None = None,
    fact_store: FactStore | None = None,
    library_overview_cache: LibraryOverviewCache | None = None,
) -> Any:
    """Build the ``acquire_paper`` Agents-as-Tools wrapper around ``paper_download_agent``."""

    @tool(context=True)
    async def acquire_paper(
        tool_context: ToolContext,
        title: str = "",
        url: str = "",
        authors: str = "",
        doi: str = "",
        notes: str = "",
    ) -> str:
        """Delegate finding, downloading, verifying Page 1, and saving ONE paper to `paper_download_agent`.

        `paper_download_agent` is the sole agent responsible for downloading papers (one paper
        per isolated invocation). Use this tool when downloading **1 paper** (or at most 2); for
        **2+ / batch papers** from online search or reading lists, use `enqueue_paper_downloads`
        instead so each paper runs in its own background `paper_download_agent` worker.
        """
        parent_wm = get_or_create_working_memory(tool_context.invocation_state)
        owner = (
            added_by_user_id
            or str(tool_context.invocation_state.get("user_id") or "").strip()
            or "anonymous"
        )
        outcome = await run_paper_download_agent(
            settings=settings,
            model_factory=model_factory,
            paper_store=paper_store,
            url=url,
            title=title,
            authors=authors,
            doi=doi,
            notes=notes,
            user_id=owner,
            http_client=http_client,
            on_progress=on_progress,
            stash_workspace=stash_workspace,
            parent_wm=parent_wm,
            decision_service=decision_service,
            fact_store=fact_store,
            library_overview_cache=library_overview_cache,
        )
        return json.dumps(
            {
                "status": outcome.status,
                **({"reason": outcome.reason} if outcome.reason else {}),
                "saved_paper_ids": outcome.saved_paper_ids,
                "resolved_url": outcome.resolved_url,
                "method": outcome.method,
                "model_used": outcome.model_used,
                "message": outcome.message[:1000],
                "warnings": outcome.warnings,
            }
        )

    return acquire_paper

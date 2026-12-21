"""Dedicated Reference Crawler Specialist Agent (OpenRouter: meta/muse-ember-1.1 + Stash + Todos).

This specialist agent inspects an already-ingested paper's reference list, offloads
the raw references section and frontier metadata into **Strands Stash** (outside the
LLM context window), uses **Strands Todos** (`todo_write`) to systematically plan and
track resolution of citations into actionable open-access links / DOIs / arXiv IDs,
and returns structured ``ReferenceCandidate`` entries for durable multi-hop ingestion
(via DynamoDB + SQS in AWS or the background async worker locally).

Hybrid memory design:
- **Strands Stash** (`memory_manager` + `read` tool): holds per-session working memory,
  `references.md`, `references_candidates.json`, and `discovered_references.json` so
  large bibliographies never bloat the context window.
- **Strands Todos** (`Todos()` plugin): provides an explicit checklist (`todo_write`)
  so the agent works methodically through reference extraction and link resolution.
- **DynamoDB + SQS (`BatchJobStore` + `ingestion_worker`)**: owns the durable multi-hop
  crawl frontier, global library deduplication, cycle prevention, depth/paper caps
  (default depth <= 3, max 50 papers, max 20 refs/paper), and instant user cancellation.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from paper_core.dynamodb_store import (
    DynamoDBPaperStore,
    normalize_arxiv_id,
    normalize_doi,
)
from paper_core.feed import FactStore
from paper_core.library_overview import LibraryOverviewCache
from paper_core.parser import inspect_url_metadata, search_open_access_pdf
from paper_core.reading_list import _is_non_paper_url
from paper_core.references import (
    ReferenceCandidate,
    candidate_dedup_keys,
    extract_reference_candidates,
)
from strands import Agent, ToolContext, tool
from strands.types.agent import Limits
from strands.vended_plugins.todos import Todos
from strands.vended_tools import read as stash_read_tool
from strands.vended_tools.web_fetch import make_web_fetch

from app.agents.context_management import build_current_time_injector
from app.agents.decisions import DecisionService
from app.agents.download_agent import build_acquire_paper_tool
from app.agents.library_overview_tool import build_library_overview_tool
from app.agents.models import ModelProviderFactory
from app.agents.tool_names import assert_unique_tool_names, tool_name_of
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.safety_guard import ModelInputSafetyGuardHook
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    get_or_create_working_memory,
)
from app.stash import (
    StashWorkspace,
    prepare_stash_workspace,
    write_references_to_stash,
)

logger = logging.getLogger("app.reference_crawler")

REFERENCE_CRAWLER_AGENT_NAME = "reference_crawler_agent"

REFERENCE_CRAWLER_SYSTEM_PROMPT = (
    "You are the Reference Crawler Specialist Agent. Your job is to inspect the reference list "
    "of an ingested research paper, identify the most important cited research papers, resolve "
    "missing open-access links/DOIs/arXiv IDs, and record a clean, deduplicated list of paper "
    "candidates for recursive ingestion.\n\n"
    "Workflow:\n"
    "1. **Create a concise checklist with `todo_write`**:\n"
    "   - Plan your steps (load references from Stash -> inspect/verify citations -> resolve "
    "missing open-access links -> call `record_discovered_references`). Update your todo list as "
    "you progress.\n"
    "2. **Load & inspect references via Stash (keep context lean)**:\n"
    "   - Call `load_paper_references(paper_id=...)` to extract the paper's references section "
    "into your Stash workspace (`references.md` and `references_candidates.json`).\n"
    "   - Only if the preview looks incomplete or truncated, use `read` on `references_md_path` "
    "in Stash to inspect additional citations.\n"
    "3. **Resolve actionable links efficiently**:\n"
    "   - Prioritize genuine research papers (skip websites, blog posts, GitHub repos, datasets, "
    "software manuals, and non-paper URLs).\n"
    "   - For high-value citations that have a title/authors but no direct URL, DOI, or arXiv ID, "
    "call `lookup_open_access_pdf(query=..., doi=...)` to find an open-access PDF or canonical URL.\n"
    "   - Never attempt to bypass paywalls.\n"
    "4. **Record final curated candidates**:\n"
    "   - Call `record_discovered_references(references=[...])` with up to `max_refs` clean, "
    "deduplicated paper objects containing `title`, `authors`, `year`, `doi`, `arxiv_id`, `url`, "
    "and `raw_citation`.\n"
    "   - Mark your todos completed and return a concise summary of how many references were found "
    "and resolved."
)


@dataclass(slots=True)
class ReferenceCrawlerResult:
    """Outcome from running the dedicated reference_crawler_agent on one paper."""

    status: str  # "completed" | "no_references" | "not_found" | "failed"
    paper_id: str
    paper_title: str = ""
    depth: int = 0
    discovered_references: list[ReferenceCandidate] = field(default_factory=list)
    saved_paper_ids: list[str] = field(default_factory=list)
    message: str = ""
    model_used: str = ""
    stash_paths: dict[str, str] = field(default_factory=dict)
    stop_reason: str | None = None


def _normalize_candidate_dict(raw: dict[str, Any]) -> ReferenceCandidate | None:
    if not isinstance(raw, dict):
        return None
    url = str(raw.get("url") or "").strip()
    if url and _is_non_paper_url(url):
        url = ""
    doi = normalize_doi(str(raw.get("doi") or ""))
    arxiv_id = normalize_arxiv_id(str(raw.get("arxiv_id") or "") or url)
    title = str(raw.get("title") or "").strip()[:240]
    authors = str(raw.get("authors") or "").strip()[:160]
    year = str(raw.get("year") or "").strip()[:10]
    raw_citation = str(raw.get("raw_citation") or "").strip()[:600]

    if not url and arxiv_id:
        url = f"https://arxiv.org/abs/{arxiv_id}"
    elif not url and doi:
        url = f"https://doi.org/{doi}"

    if not (url or doi or arxiv_id or len(title) >= 12):
        return None

    return ReferenceCandidate(
        title=title,
        authors=authors,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        url=url,
        raw_citation=raw_citation,
    )


def _merge_and_dedup_candidates(
    primary: list[ReferenceCandidate],
    secondary: list[ReferenceCandidate],
    *,
    exclude_keys: set[str],
    max_refs: int,
) -> list[ReferenceCandidate]:
    """Merge agent-resolved candidates (primary) with deterministic candidates (secondary)."""
    seen: set[str] = set(exclude_keys)
    merged: list[ReferenceCandidate] = []
    cap = max(1, min(max_refs, 500))

    for cand in (*primary, *secondary):
        if len(merged) >= cap:
            break
        keys = candidate_dedup_keys(
            doi=cand.doi,
            arxiv_id=cand.arxiv_id,
            url=cand.url,
            title=cand.title,
        )
        if keys and (keys & seen):
            continue
        seen |= keys
        merged.append(cand)
    return merged


def build_reference_crawler_tools(
    *,
    paper_store: DynamoDBPaperStore,
    stash_workspace: StashWorkspace,
    max_refs_per_paper: int = 20,
    http_client: httpx.AsyncClient | None = None,
) -> list[Any]:
    """Build focused reference-extraction and link-resolution tools backed by Stash."""

    @tool(context=True)
    async def load_paper_references(
        tool_context: ToolContext,
        paper_id: str,
    ) -> str:
        """Load an ingested paper's references section into Stash and return a compact preview."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        doc = await paper_store.aget(paper_id)
        if doc is None:
            return json.dumps({"error": f"Paper '{paper_id}' not found in paper store."})

        full_text = doc.full_text or "\n\n".join(p.text for p in doc.pages)
        seed_keys = candidate_dedup_keys(
            doi=doc.metadata.doi,
            arxiv_id=doc.metadata.arxiv_id,
            url=doc.metadata.source_ref,
            title=doc.metadata.title,
        )
        extraction = extract_reference_candidates(
            full_text,
            max_refs=max_refs_per_paper,
            exclude_keys=seed_keys,
        )
        cand_dicts = [c.model_dump(mode="json") for c in extraction.candidates]
        stash_paths = write_references_to_stash(
            stash_workspace,
            paper_id=doc.metadata.paper_id,
            title=doc.metadata.title,
            references_text=extraction.references_section_text,
            candidates=cand_dicts,
        )
        wm.put("deterministic_references", cand_dicts, author=REFERENCE_CRAWLER_AGENT_NAME)
        wm.put("stash_ref_paths", stash_paths, author=REFERENCE_CRAWLER_AGENT_NAME)

        return json.dumps(
            {
                "paper_id": doc.metadata.paper_id,
                "title": doc.metadata.title,
                "total_detected": extraction.total_detected,
                "returned_count": len(cand_dicts),
                "truncated_count": extraction.truncated_count,
                "references_md_path": stash_paths["references_md_path"],
                "candidates_json_path": stash_paths["candidates_json_path"],
                # Keep tool-response preview compact (full list is persisted in candidates_json_path and merged deterministically).
                "candidates_preview": cand_dicts[: min(max_refs_per_paper, 25)],
                "references_text_preview": extraction.references_section_text[:3000],
            }
        )

    @tool(context=True)
    async def lookup_open_access_pdf(
        tool_context: ToolContext,
        query: str = "",
        doi: str = "",
    ) -> str:
        """Search arXiv and OpenAlex for an open-access PDF URL given a paper title or DOI."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        raw_res = await search_open_access_pdf(
            query=query or None,
            doi=doi or None,
            http_client=http_client,
        )
        candidates: list[dict[str, Any]] = (
            list(raw_res) if isinstance(raw_res, list) else ([raw_res] if isinstance(raw_res, dict) else [])
        )
        found = bool(candidates)
        wm.record_trace(
            REFERENCE_CRAWLER_AGENT_NAME,
            "tool",
            "lookup_open_access_pdf",
            query=query[:120],
            doi=doi[:80],
            found=found,
            count=len(candidates),
        )
        return json.dumps(
            {
                "found": found,
                "count": len(candidates),
                "candidates": candidates,
            }
        )

    @tool(context=True)
    async def inspect_webpage(
        tool_context: ToolContext,
        url: str,
    ) -> str:
        """Inspect a candidate paper URL to check for direct PDF links or paywall indicators."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        info = await inspect_url_metadata(url, http_client=http_client)
        wm.record_trace(
            REFERENCE_CRAWLER_AGENT_NAME,
            "tool",
            "inspect_webpage",
            url=url[:160],
            is_pdf=bool(info.get("is_pdf")),
        )
        return json.dumps(info)

    @tool(context=True)
    async def record_discovered_references(
        tool_context: ToolContext,
        references: list[dict[str, Any]],
    ) -> str:
        """Record the curated, deduplicated list of discovered reference papers for ingestion."""
        wm = get_or_create_working_memory(tool_context.invocation_state)
        existing = list(wm.get("discovered_references") or [])
        normalized_new: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in existing:
            if isinstance(item, dict):
                seen |= candidate_dedup_keys(
                    doi=str(item.get("doi") or ""),
                    arxiv_id=str(item.get("arxiv_id") or ""),
                    url=str(item.get("url") or ""),
                    title=str(item.get("title") or ""),
                )

        for raw in references or []:
            cand = _normalize_candidate_dict(raw)
            if cand is None:
                continue
            keys = candidate_dedup_keys(
                doi=cand.doi,
                arxiv_id=cand.arxiv_id,
                url=cand.url,
                title=cand.title,
            )
            if keys and (keys & seen):
                continue
            seen |= keys
            normalized_new.append(cand.model_dump(mode="json"))

        combined = (existing + normalized_new)[: max(1, min(max_refs_per_paper, 500))]
        wm.put("discovered_references", combined, author=REFERENCE_CRAWLER_AGENT_NAME)

        # Persist discovered references into Stash as durable per-session memory.
        out_path = Path(stash_workspace.papers_dir) / "discovered_references.json"
        with contextlib.suppress(OSError):
            out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")

        return json.dumps(
            {
                "recorded_count": len(normalized_new),
                "total_discovered": len(combined),
                "stash_path": str(out_path),
            }
        )

    return [
        load_paper_references,
        lookup_open_access_pdf,
        inspect_webpage,
        record_discovered_references,
    ]


def build_reference_crawler_agent(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    paper_store: DynamoDBPaperStore,
    working_memory: SharedWorkingMemory,
    stash_workspace: StashWorkspace,
    max_refs_per_paper: int | None = None,
    http_client: httpx.AsyncClient | None = None,
    on_progress: Callable[[str, str, int | None], Any] | None = None,
    added_by_user_id: str | None = None,
    allow_acquire: bool = False,
    model_id_override: str | None = None,
    decision_service: DecisionService | None = None,
    fact_store: FactStore | None = None,
    library_overview_cache: LibraryOverviewCache | None = None,
) -> tuple[Agent, str]:
    """Build the ``reference_crawler_agent`` backed by OpenRouter + Strands Stash + Todos."""
    ref_cap = max_refs_per_paper or settings.reference_crawler_max_refs_per_paper
    tools: list[Any] = build_reference_crawler_tools(
        paper_store=paper_store,
        stash_workspace=stash_workspace,
        max_refs_per_paper=ref_cap,
        http_client=http_client,
    )
    tools.append(
        build_library_overview_tool(
            paper_store=paper_store,
            fact_store=fact_store,
            cache=library_overview_cache,
            agent_name=REFERENCE_CRAWLER_AGENT_NAME,
            default_user_id=added_by_user_id,
        )
    )
    if allow_acquire and settings.enable_download_agent:
        acquire_kwargs: dict[str, Any] = {
            "settings": settings,
            "model_factory": model_factory,
            "paper_store": paper_store,
            "stash_workspace": stash_workspace,
            "http_client": http_client,
            "on_progress": on_progress,
            "added_by_user_id": added_by_user_id,
            "decision_service": decision_service,
            "fact_store": fact_store,
            "library_overview_cache": library_overview_cache,
        }
        tools.append(build_acquire_paper_tool(**acquire_kwargs))
    if settings.enable_web_fetch:
        tools.append(make_web_fetch())

    existing_names = {tool_name_of(t) for t in tools}
    if "read" not in existing_names:
        tools.append(stash_read_tool)

    system_prompt = (
        f"{REFERENCE_CRAWLER_SYSTEM_PROMPT}\n\n"
        f"- Maximum references to select for this paper: {ref_cap}.\n"
        f"- Your Stash workspace directory is `{stash_workspace.papers_dir}`."
    )
    working_memory.set_system_prompt(system_prompt)

    build_kwargs: dict[str, Any] = {
        "role": "reference_crawler",
        "enable_web_search": False,
    }
    if model_id_override is not None:
        build_kwargs["model_id_override"] = model_id_override
    model = model_factory.build(**build_kwargs)
    model_used = model_id_override or (
        settings.reference_crawler_model_id
        if settings.reference_crawler_provider == "openrouter"
        else settings.active_model_id
    )

    external_tools = (
        list(getattr(stash_workspace.memory_manager, "tools", None) or [])
        if stash_workspace.memory_manager is not None
        else []
    )
    assert_unique_tool_names(tools, external_tools=external_tools)

    plugins: list[Any] = [
        AgentLoopTracerPlugin(
            agent_name=REFERENCE_CRAWLER_AGENT_NAME,
            default_working_memory=working_memory,
        ),
        build_current_time_injector(),
    ]
    if settings.enable_todos:
        plugins.append(Todos())

    hooks: list[Any] = [
        ToolQuotaHook(
            agent_name=REFERENCE_CRAWLER_AGENT_NAME,
            max_tool_calls=settings.reference_crawler_max_tool_calls,
        )
    ]
    safety_guard: ModelInputSafetyGuardHook | None = None
    if decision_service is not None:
        safety_guard = ModelInputSafetyGuardHook(
            agent_name=REFERENCE_CRAWLER_AGENT_NAME,
            decision_service=decision_service,
            settings=settings,
            default_working_memory=working_memory,
        )
        hooks.append(safety_guard)

    agent = Agent(
        name=REFERENCE_CRAWLER_AGENT_NAME,
        model=model,
        system_prompt=system_prompt,
        tools=tools,
        memory_manager=stash_workspace.memory_manager,
        plugins=plugins,
        hooks=hooks,
        callback_handler=None,
    )
    register_loop_middlewares(
        agent,
        agent_name=REFERENCE_CRAWLER_AGENT_NAME,
        working_memory=working_memory,
        safety_guard=safety_guard,
    )
    return agent, model_used


async def run_reference_crawler_agent(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    paper_store: DynamoDBPaperStore,
    paper_id: str,
    depth: int = 0,
    max_refs_per_paper: int | None = None,
    user_id: str = "anonymous",
    http_client: httpx.AsyncClient | None = None,
    on_progress: Callable[[str, str, int | None], Any] | None = None,
    stash_workspace: StashWorkspace | None = None,
    allow_acquire: bool = False,
    parent_wm: SharedWorkingMemory | None = None,
    decision_service: DecisionService | None = None,
    fact_store: FactStore | None = None,
    library_overview_cache: LibraryOverviewCache | None = None,
) -> ReferenceCrawlerResult:
    """Run ``reference_crawler_agent`` for one paper with Stash memory, Todos, and fallback."""
    doc = await paper_store.aget(paper_id)
    if doc is None:
        return ReferenceCrawlerResult(
            status="not_found",
            paper_id=paper_id,
            depth=depth,
            message=f"Paper '{paper_id}' was not found in the paper library.",
        )

    ref_cap = max_refs_per_paper or settings.reference_crawler_max_refs_per_paper
    full_text = doc.full_text or "\n\n".join(p.text for p in doc.pages)
    seed_keys = candidate_dedup_keys(
        doi=doc.metadata.doi,
        arxiv_id=doc.metadata.arxiv_id,
        url=doc.metadata.source_ref,
        title=doc.metadata.title,
    )
    deterministic = extract_reference_candidates(
        full_text,
        max_refs=ref_cap,
        exclude_keys=seed_keys,
    )

    owns_workspace = stash_workspace is None
    workspace = stash_workspace or await asyncio.to_thread(
        prepare_stash_workspace,
        settings,
        session_id=f"refcrawl-{uuid.uuid4().hex[:12]}",
    )
    stash_paths = write_references_to_stash(
        workspace,
        paper_id=doc.metadata.paper_id,
        title=doc.metadata.title,
        references_text=deterministic.references_section_text,
        candidates=[c.model_dump(mode="json") for c in deterministic.candidates],
    )

    prompt = (
        f"Extract and resolve up to {ref_cap} cited research papers from the reference list of:\n"
        f"- paper_id: `{doc.metadata.paper_id}`\n"
        f"- title: {doc.metadata.title}\n"
        f"- crawl_depth: {depth}\n"
        f"- stashed references file: `{stash_paths['references_md_path']}`\n\n"
        "Start by creating a todo checklist with `todo_write`, call `load_paper_references`, "
        "resolve any high-value citations missing a URL/DOI/arXiv ID using `lookup_open_access_pdf`, "
        "and finish by calling `record_discovered_references`."
    )

    limits: Limits = {
        "turns": settings.reference_crawler_max_turns,
        "total_tokens": settings.reference_crawler_max_total_tokens,
    }

    primary_model = settings.reference_crawler_model_id.strip()
    fallback_model = settings.reference_crawler_fallback_model_id.strip()
    candidate_overrides: list[str | None] = [None]
    if (
        settings.reference_crawler_provider == "openrouter"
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
            agent, model_used = build_reference_crawler_agent(
                settings=settings,
                model_factory=model_factory,
                paper_store=paper_store,
                working_memory=local_wm,
                stash_workspace=workspace,
                max_refs_per_paper=ref_cap,
                http_client=http_client,
                on_progress=on_progress,
                added_by_user_id=user_id,
                allow_acquire=allow_acquire,
                model_id_override=model_override,
                decision_service=decision_service,
                fact_store=fact_store,
                library_overview_cache=library_overview_cache,
            )
            result = await asyncio.wait_for(
                agent.invoke_async(
                    prompt,
                    invocation_state={
                        WORKING_MEMORY_STATE_KEY: local_wm,
                        "paper_id": doc.metadata.paper_id,
                        "user_id": user_id,
                        "depth": depth,
                    },
                    limits=limits,
                ),
                timeout=settings.reference_crawler_timeout_seconds,
            )
            message = str(result).strip()
            stop_reason = str(getattr(result, "stop_reason", "") or "") or None
            raw_agent_refs = list(local_wm.get("discovered_references") or [])
            agent_candidates = [
                c for c in (_normalize_candidate_dict(r) for r in raw_agent_refs) if c is not None
            ]
            merged = _merge_and_dedup_candidates(
                agent_candidates,
                deterministic.candidates,
                exclude_keys=seed_keys,
                max_refs=ref_cap,
            )
            saved_ids = list(local_wm.get("saved_paper_ids") or [])
            if parent_wm is not None:
                parent_wm.merge_child_trace(local_wm)
                merged_wm = True
            return ReferenceCrawlerResult(
                status="completed" if merged else "no_references",
                paper_id=doc.metadata.paper_id,
                paper_title=doc.metadata.title,
                depth=depth,
                discovered_references=merged,
                saved_paper_ids=saved_ids,
                message=message or f"Discovered {len(merged)} reference candidate(s).",
                model_used=model_used,
                stash_paths=stash_paths,
                stop_reason=stop_reason,
            )
        except Exception as exc:
            last_error = exc
            if idx + 1 < len(candidate_overrides):
                logger.warning(
                    "reference_crawler_primary_failed model=%s err=%s retrying_fallback=%s",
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

    # Graceful fallback: even if the LLM fails, return deterministically extracted references.
    if deterministic.candidates:
        logger.warning(
            "reference_crawler_llm_failed_using_deterministic paper_id=%s count=%d err=%s",
            doc.metadata.paper_id,
            len(deterministic.candidates),
            last_error,
        )
        return ReferenceCrawlerResult(
            status="completed",
            paper_id=doc.metadata.paper_id,
            paper_title=doc.metadata.title,
            depth=depth,
            discovered_references=deterministic.candidates[:ref_cap],
            message=(
                f"Extracted {len(deterministic.candidates[:ref_cap])} deterministic reference(s) "
                f"(LLM fallback after {type(last_error).__name__})."
            ),
            model_used="deterministic-fallback",
            stash_paths=stash_paths,
        )

    return ReferenceCrawlerResult(
        status="failed",
        paper_id=doc.metadata.paper_id,
        paper_title=doc.metadata.title,
        depth=depth,
        message=f"Reference crawler agent failed ({type(last_error).__name__}): {last_error}",
        model_used=fallback_model or primary_model,
        stash_paths=stash_paths,
    )

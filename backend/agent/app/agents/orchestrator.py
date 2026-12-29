"""Single unified VLM Paper Agent backed exclusively by strands-dynamodb-storage for paper retrieval."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import boto3
import httpx
from paper_core.agents_catalog import (
    AgentsOverviewResponse,
    extract_agents_from_trace_fields,
)
from paper_core.batch_jobs import (
    BatchJobStore,
    DynamoDBBatchJobStore,
    LocalBatchJobStore,
    build_challenge_facts_payload_for_sqs,
    build_cross_paper_synthesis_payload_for_sqs,
)
from paper_core.chats import ChatMessageRecord, ChatStore
from paper_core.dynamodb_store import DynamoDBPaperStore
from paper_core.feed import (
    BackfillFactsResult,
    ChallengeTrigger,
    FactStore,
    InterestStore,
    PaperFact,
    extract_topics_from_chat_turn,
    extract_topics_from_paper,
    normalize_topic_slug,
)
from paper_core.image_store import GeneratedImageStore, build_generated_image_store
from paper_core.library_overview import LibraryOverviewCache
from paper_core.models import (
    ImageGenerationResponse,
    ImageStyle,
    IngestionResult,
    PaperAnalysis,
    PaperMetadata,
    StructuredAnswer,
    VisualEvidence,
    sanitize_paper_for_user,
)
from paper_core.parser import (
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
    validate_http_url,
)
from paper_core.reading_list import is_reading_list_document
from paper_core.traces import ExecutionTraceRecord, TraceStore, trim_trace_for_dynamodb
from strands import Agent
from strands.agent.conversation_manager import SummarizingConversationManager
from strands.memory import MemoryManager
from strands.sandbox.base import Sandbox
from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment
from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage, S3Storage, Storage
from strands.tools.mcp import MCPClient
from strands.types.agent import Limits
from strands.vended_plugins.skills import AgentSkills, Skill
from strands.vended_plugins.todos import Todos
from strands.vended_tools import read as stash_read_tool
from strands.vended_tools.notebook import make_notebook
from strands.vended_tools.python_repl import make_python_repl
from strands.vended_tools.web_fetch import make_web_fetch

from app.agents.batch_download_tool import build_enqueue_paper_downloads_tool
from app.agents.chat_challenge_tool import build_submit_fact_challenge_tool
from app.agents.context_management import (
    auto_compact_agent_context,
    build_context_budget_injector,
    build_context_management_tools,
    build_current_time_injector,
    build_token_budget_continuation_prompt,
)
from app.agents.decisions import (
    DecisionService,
    GeminiDecisionService,
    GoalCompletionDecision,
    IngestionGateDecision,
    QueryRoutingDecision,
    SearchFollowUpMode,
    extract_verifiable_claims_from_structured_answer,
)
from app.agents.download_agent import (
    build_acquire_paper_tool,
    build_download_prompt,
    build_paper_download_agent,
    run_paper_download_agent,
)
from app.agents.fact_challenger import (
    FACT_CHALLENGER_AGENT_NAME,
    challenge_paper_facts,
    challenge_single_fact,
)
from app.agents.fact_extractor import (
    CrossPaperSynthesisResult,
    extract_and_verify_paper_facts,
    synthesize_cross_paper_facts,
)
from app.agents.fact_reextraction import already_replaced, restore_replaced_facts
from app.agents.fact_search_tool import build_fact_search_tool
from app.agents.goal_loop import build_decision_goal_loop, build_goal_completion_summary
from app.agents.image_agent import (
    IMAGE_AGENT_MAX_TOTAL_TIMEOUT_SECONDS,
    IMAGE_DEADLINE_RESET_CALLBACK_KEY,
    ResettableDeadline,
    build_generate_image_tool,
    run_image_generation_agent,
    run_with_resettable_deadline,
)
from app.agents.library_overview_tool import build_library_overview_tool
from app.agents.mcp import create_paper_search_mcp_client
from app.agents.mcp_compact import McpToolResultCompactorHook
from app.agents.mcp_connect import (
    build_connect_paper_search_tool,
    count_paper_search_tools,
    record_mcp_connected,
    warm_up_paper_search,
)
from app.agents.models import ModelProviderFactory
from app.agents.open_access_status import OPEN_ACCESS_BLOCKED, open_access_blocked_message
from app.agents.reference_crawler_agent import (
    REFERENCE_CRAWLER_AGENT_NAME,
    ReferenceCrawlerResult,
    run_reference_crawler_agent,
)
from app.agents.registry import build_agents_overview
from app.agents.tool_names import (
    SUBMIT_FACT_CHALLENGE_TOOL,
    assert_unique_tool_names,
    tool_name_of,
)
from app.agents.tools import (
    build_answer_tools,
    build_ingestion_tools,
    build_paper_reader_tools,
    build_paper_search_tools,
)
from app.agents.web_search_tool import build_web_search_tool
from app.config import Settings
from app.loop.final_answer import register_final_answer_step
from app.loop.follow_ups import (
    FollowUpHook,
    FollowUpInbox,
    FollowUpRegistry,
    prompt_with_follow_ups,
)
from app.loop.hooks import (
    AgentLoopTracerPlugin,
    PresentAnswerEndTurnHook,
    ToolQuotaHook,
    extract_loaded_skills,
)
from app.loop.middleware import register_loop_middlewares
from app.loop.paper_notes import PaperNotesHook, note_paper
from app.loop.python_repl_guard import PythonReplGuardHook
from app.loop.safety_guard import (
    ModelInputSafetyGuardHook,
    build_safety_guard_summary,
    record_pre_screened_inputs,
)
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
)
from app.sandbox import close_sandbox, create_sandbox
from app.stash import StashWorkspace, prepare_stash_workspace

logger = logging.getLogger(__name__)

MAX_VLM_PDF_BYTES = 50 * 1024 * 1024  # Gemini API inline PDF limit (50 MB)
_UNSET: Any = object()

_TRIVIAL_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening)|"
    r"thanks|thank\s+you|thx|ok|okay|cool|great|bye|goodbye|new\s+chat|ping|test)[!.,?\s]*$",
    re.IGNORECASE,
)

_EXTERNAL_PAPER_SEARCH_RE = re.compile(
    r"(?:https?://|arxiv|pubmed|semantic\s+scholar|openalex|crossref|biorxiv|medrxiv|"
    r"europepmc|\bpmc\b|dblp|unpaywall|openreview|doi\.org|\b10\.\d{4,9}/|paywall|"
    r"\b(?:find|search|discover|look\s+up|lookup|fetch|download|ingest|add|import|crawl|"
    r"external|online|internet|web|google)\b.{0,45}\b(?:paper|papers|study|studies|"
    r"article|articles|pdf|preprint|literature|reference|references|citation|citations)\b|"
    r"\b(?:add|save|ingest|download|import)\s+(?:this|that|these|those|all|number|#|the)\b)",
    re.IGNORECASE,
)

_EXTERNAL_MCP_SKILLS = frozenset({"paper-ingestion", "literature-review"})


def _is_trivial_non_rag_prompt(prompt: str) -> bool:
    """Return True for short greetings/meta prompts that never need speculative RAG."""
    cleaned = (prompt or "").strip()
    return not cleaned or (len(cleaned) <= 32 and bool(_TRIVIAL_GREETING_RE.match(cleaned)))


def _should_attach_paper_search_mcp(
    prompt: str,
    *,
    routing: QueryRoutingDecision | None = None,
    images: list[dict[str, Any]] | None = None,
    search_mode: SearchFollowUpMode | None = None,
    challenge_mode: bool = False,
) -> bool:
    """Return True when the answer should wait for the 18-tool paper-search MCP server.

    The router's decision is final: selected skills, images and keywords do not override
    "library only", because waiting costs 5-21 s in a new session plus ~9k tool-schema tokens.
    The model can still connect the server itself via ``connect_paper_search``. The other
    signals only count when the router gave no decision.
    """
    if challenge_mode or search_mode == "academic":
        return True
    if routing is not None:
        if routing.needs_external_search:
            return True
        if routing.external_search_decided:
            return False
        if any(s in _EXTERNAL_MCP_SKILLS for s in (routing.selected_skills or [])):
            return True
    return bool(images) or bool(_EXTERNAL_PAPER_SEARCH_RE.search(prompt or ""))


class _ShortAnswerStreamExtractor:
    """Incrementally extracts plain text from the ``short_answer`` field of streaming ``present_answer`` JSON."""

    _KEY_RE = re.compile(r'"short_answer"\s*:\s*"')

    def __init__(self) -> None:
        self._buf = ""
        self._state: Literal["seeking", "reading", "done"] = "seeking"
        self._escape = False
        self._unicode_buf: str | None = None

    def feed(self, chunk: str) -> str:
        if not chunk or self._state == "done":
            return ""
        if self._state == "seeking":
            self._buf += chunk
            match = self._KEY_RE.search(self._buf)
            if not match:
                if len(self._buf) > 4096:
                    self._buf = self._buf[-1024:]
                return ""
            rest = self._buf[match.end() :]
            self._buf = ""
            self._state = "reading"
            return self._consume_string(rest)
        return self._consume_string(chunk)

    def _consume_string(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            if self._state == "done":
                break
            if self._unicode_buf is not None:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    with contextlib.suppress(ValueError):
                        out.append(chr(int(self._unicode_buf, 16)))
                    self._unicode_buf = None
                continue
            if self._escape:
                self._escape = False
                if ch == "n":
                    out.append("\n")
                elif ch == "t":
                    out.append("\t")
                elif ch == "r":
                    out.append("\r")
                elif ch == "u":
                    self._unicode_buf = ""
                else:
                    out.append(ch)
                continue
            if ch == "\\":
                self._escape = True
                continue
            if ch == '"':
                self._state = "done"
                break
            out.append(ch)
        return "".join(out)


logger = logging.getLogger("app.orchestrator")

PAPER_AGENT_SYSTEM_PROMPT = (
    "You are the Main Agent (multimodal VLM) for a research paper knowledge base.\n\n"
    "Core principles:\n"
    "- Write clear plain English, define jargon/acronyms on first use, and cite only verified papers.\n"
    "- Crucial, understand the user intend and then store goals, plans, or checklists with "
    "`todo_write` (never store goals, plans, or todo checklists in `notebook`; reserve `notebook` "
    "strictly for study notes, tables, or derivations). Use `skills` to activate workflows, and "
    "`compact_context`/`read_context_state` when `<context_budget>` is high.\n"
    "- Library RAG is tool-driven: call `get_library_overview` for library totals, recent "
    "additions, fact counts, or themes; call `search_facts` for short findings already "
    "extracted from the papers; call `search_papers` then `read_paper` for paper "
    "evidence, `paper_search_*` MCP for online discovery (if absent, `connect_paper_search` "
    "adds them), `acquire_paper`/"
    "`enqueue_paper_downloads` for downloads, and `present_answer` for UI cards.\n"
    "- An opened paper stays in your context only until you record what it showed with "
    "`note_paper`. Do that in the step after reading, unless you answer right away.\n"
    "- Use `generate_image` for artwork; restrict `python_repl` to research math/plots (<= 50 MB) "
    "and refuse shell (`!`), OS/env probing, or dummy files."
)


@dataclass(slots=True)
class InvocationOutput:
    """Structured output returned from a single-agent Q&A invocation."""

    answer: str
    stop_reason: str
    session_id: str
    user_id: str
    structured_answer: StructuredAnswer | None = None
    visuals: list[VisualEvidence] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    loop_trace: list[TraceEntry] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    decisions: dict[str, Any] = field(default_factory=dict)
    notebooks: dict[str, str] = field(default_factory=dict)
    session_state: dict[str, Any] = field(default_factory=dict)
    stash: dict[str, Any] = field(default_factory=dict)
    ingested_papers: list[PaperMetadata] = field(default_factory=list)
    model_id: str = ""


def create_session_storage(
    settings: Settings,
    paper_store: DynamoDBPaperStore | None = None,
) -> Storage[Any, Any]:
    """Build the configured Strands session Storage backend (dynamodb, s3, or memory)."""
    backend = settings.session_storage_backend
    if backend == "dynamodb" and paper_store is not None:
        return paper_store.base_storage
    if backend == "s3" and settings.papers_s3_bucket:
        return S3Storage(
            bucket=settings.papers_s3_bucket,
            prefix=settings.s3_session_prefix,
            region_name=settings.aws_region,
        )
    return InMemoryStorage()


def _sanitize_json_safe(value: Any) -> Any:
    """Recursively convert nested structures to JSON-safe primitives, replacing raw bytes."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, dict):
        return {str(k): _sanitize_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_safe(item) for item in value]
    return str(value)


def _extract_compact_metrics(result: Any) -> dict[str, Any]:
    """Extract JSON-safe execution metrics without raw Strands message/binary traces."""
    metrics = getattr(result, "metrics", None)
    if metrics is None or not hasattr(metrics, "get_summary"):
        return {}
    raw_summary = metrics.get_summary()
    if not isinstance(raw_summary, dict):
        return {}
    # Strands `traces` embeds full raw message payloads (including multi-MB binary PDF bytes),
    # which breaks JSON UTF-8 serialization and exceeds DynamoDB's 400 KB item limit.
    compact = {k: v for k, v in raw_summary.items() if k != "traces"}
    return _sanitize_json_safe(compact)


_INFRASTRUCTURE_ERROR_MARKERS: tuple[str, ...] = (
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
    "timed out",
    "timeout",
)


def _had_save_paper_error(
    wm: SharedWorkingMemory | None,
    metrics: dict[str, Any] | None = None,
) -> bool:
    """Return True if ``save_paper`` was invoked during this run and returned an error."""
    if isinstance(metrics, dict):
        tool_usage = metrics.get("tool_usage")
        if isinstance(tool_usage, dict):
            save_entry = tool_usage.get("save_paper")
            if isinstance(save_entry, dict):
                stats = save_entry.get("execution_stats")
                if isinstance(stats, dict) and int(stats.get("error_count") or 0) > 0:
                    return True
    if wm is not None:
        for ev in wm.get_trace():
            ev_dict = ev.to_dict() if hasattr(ev, "to_dict") else {}
            if ev_dict.get("event_name") == "AfterToolCallEvent":
                details = ev_dict.get("details") or {}
                if details.get("tool_name") == "save_paper" and details.get("status") == "error":
                    return True
    return False


def _classify_uncommitted_outcome(
    agent_message: str,
    *,
    save_tool_failed: bool = False,
) -> Literal["rejected", "paywalled", "failed"]:
    if save_tool_failed:
        return "failed"
    lower = (agent_message or "").lower()
    if any(marker in lower for marker in _INFRASTRUCTURE_ERROR_MARKERS):
        return "failed"
    if "paywall" in lower or "subscribe" in lower or "access" in lower:
        return "paywalled"
    if "not a research paper" in lower or "not a paper" in lower or "reject" in lower:
        return "rejected"
    return "failed"


def _explain_uncommitted(
    wm: SharedWorkingMemory, message: str, metrics: dict[str, Any] | None
) -> tuple[Literal["rejected", "paywalled", "failed"], str, str]:
    """Return (status, reason, message) for an ingestion that saved nothing."""
    blocked = open_access_blocked_message(wm)
    if blocked:
        return "failed", OPEN_ACCESS_BLOCKED, blocked
    status = _classify_uncommitted_outcome(
        message, save_tool_failed=_had_save_paper_error(wm, metrics)
    )
    return status, "", message


_LIMIT_STOP_REASONS = frozenset(
    {
        "limit_total_tokens",
        "limit_turns",
        "limit_max_turns",
        "max_tokens",
        "tool_quota_exceeded",
    }
)


def _normalize_todos(raw: Any) -> list[dict[str, str]]:
    """Normalize Strands Todos input into JSON-safe dicts for SSE streaming."""
    if not isinstance(raw, list):
        return []
    normalized: list[dict[str, str]] = []
    for item in raw[:50]:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        status = str(item.get("status") or "pending").strip().lower()
        if status not in {"pending", "in_progress", "completed"}:
            status = "pending"
        active_form = str(item.get("activeForm") or content).strip()
        normalized.append({"content": content, "activeForm": active_form, "status": status})
    return normalized


def _build_partial_stop_warning(
    *,
    stop_reason: str | None,
    todos: list[dict[str, str]],
    saved_count: int,
) -> str | None:
    """Return a user-facing warning if ingestion stopped early or left planned items unfinished."""
    sr = (stop_reason or "").strip()
    incomplete = [t for t in todos if t.get("status") != "completed"]
    total = len(todos)
    is_limit_stop = sr in _LIMIT_STOP_REASONS or sr.startswith("limit_")
    if is_limit_stop:
        if total > 0:
            return (
                f"Ingestion stopped early ({sr}): saved {saved_count} of {total} planned items "
                f"({len(incomplete)} remaining)."
            )
        return f"Ingestion stopped early ({sr}) after saving {saved_count} paper(s)."
    if total > 1 and incomplete:
        return (
            f"Saved {saved_count} paper(s), but {len(incomplete)} of {total} planned items "
            "were not completed."
        )
    return None


def _build_limit_stop_fallback_answer(
    wm: SharedWorkingMemory,
    *,
    stop_reason: str | None,
) -> str:
    """Return a clear user-facing summary when an invocation stops on a token/turn limit with empty text."""
    sr = (stop_reason or "").strip()
    if not (sr in _LIMIT_STOP_REASONS or sr.startswith("limit_")):
        return ""

    reason_labels = {
        "limit_total_tokens": "the per-turn token budget",
        "limit_turns": "the per-turn step limit",
        "limit_max_turns": "the per-turn step limit",
        "max_tokens": "the output token limit",
        "tool_quota_exceeded": "the tool call quota",
    }
    reason_text = reason_labels.get(sr, f"execution limit ({sr})")
    parts: list[str] = [f"I reached {reason_text} before finishing my final summary."]

    saved_ids = [str(pid) for pid in (wm.get("saved_paper_ids") or []) if str(pid).strip()]
    if saved_ids:
        parts.append(
            f"Saved {len(saved_ids)} paper(s) to your library (`{', '.join(saved_ids[:8])}`)."
        )

    enqueued_jobs = [
        j for j in (wm.get("enqueued_batch_jobs") or []) if isinstance(j, dict)
    ]
    if enqueued_jobs:
        job_summaries = [
            f"job `{j.get('job_id', '')}` ({j.get('total_items', 0)} paper(s))"
            for j in enqueued_jobs
        ]
        parts.append(
            "Queued background downloads via `paper_download_agent`: "
            + ", ".join(job_summaries)
            + ". Track live progress in **Papers -> Ingestion Jobs**."
        )

    visuals = list(wm.get("generated_visuals") or [])
    if visuals:
        parts.append(f"Generated {len(visuals)} visual(s) attached below.")

    parts.append("Send a follow-up message if you want me to continue from here.")
    return " ".join(parts)


def _build_error_fallback_answer(
    wm: SharedWorkingMemory,
    *,
    err_msg: str,
    is_timeout: bool,
) -> str:
    """Build a persisted assistant message on timeout/error preserving any background work done."""
    if is_timeout:
        parts: list[str] = [
            "This request timed out before I could finish writing the final summary."
        ]
    else:
        parts = [f"This request encountered an error before finishing: {err_msg}"]

    enqueued_jobs = [
        j for j in (wm.get("enqueued_batch_jobs") or []) if isinstance(j, dict) and j.get("job_id")
    ]
    if enqueued_jobs:
        job_summaries = [
            f"job `{j.get('job_id', '')}` ({j.get('queued_count', j.get('total_items', 0))} queued)"
            for j in enqueued_jobs
        ]
        parts.append(
            "Background downloads were already queued and continue running in the background: "
            + ", ".join(job_summaries)
            + ". Track live progress in **Papers -> Ingestion Jobs**."
        )

    saved_ids = [str(pid) for pid in (wm.get("saved_paper_ids") or []) if str(pid).strip()]
    if saved_ids:
        parts.append(
            f"Saved {len(saved_ids)} paper(s) to your library (`{', '.join(saved_ids[:8])}`)."
        )

    parts.append("Send a follow-up message if you want me to check results or continue from here.")
    return " ".join(parts)


class AgentSystemFactory:
    """Single-agent factory: unified Strands VLM agent + strands-dynamodb-storage retrieval."""

    def __init__(
        self,
        settings: Settings,
        *,
        paper_store: DynamoDBPaperStore,
        trace_store: TraceStore | None = None,
        chat_store: ChatStore | None = None,
        fact_store: FactStore | None = None,
        interest_store: InterestStore | None = None,
        image_store: GeneratedImageStore | None = None,
        batch_job_store: BatchJobStore | None = None,
        session_storage: Storage[Any, Any] | None = None,
        model_factory: ModelProviderFactory | None = None,
        decision_service: DecisionService | None = None,
        skills: list[Any] | None = None,
        sandbox_factory: Callable[[str], Sandbox | None] | None = None,
        paper_search_mcp_client: MCPClient | None = _UNSET,
        sqs_client: Any | None = None,
    ) -> None:
        if not isinstance(paper_store, DynamoDBPaperStore):
            raise TypeError(
                "AgentSystemFactory requires DynamoDBPaperStore (strands-dynamodb-storage) "
                "as the sole paper retrieval backend."
            )
        self.settings = settings
        self.paper_store = paper_store
        self.trace_store = trace_store
        self.chat_store = chat_store
        self.follow_ups = FollowUpRegistry(max_messages_per_run=settings.max_follow_ups_per_run)
        self.fact_store = fact_store
        self.interest_store = interest_store
        self.image_store: GeneratedImageStore = image_store or build_generated_image_store(
            backend=settings.paper_store_backend,
            data_dir=settings.data_dir,
            s3_bucket=settings.papers_s3_bucket,
            region_name=settings.aws_region,
        )
        if batch_job_store is not None:
            self.batch_job_store: BatchJobStore = batch_job_store
        elif settings.paper_store_backend == "aws" and (settings.dynamodb_table_name or "").strip():
            self.batch_job_store = DynamoDBBatchJobStore(
                table_name=settings.dynamodb_table_name,
                region_name=settings.aws_region,
            )
        else:
            self.batch_job_store = LocalBatchJobStore(settings.data_dir)
        self.session_storage = session_storage or create_session_storage(settings, paper_store)
        self.model_factory = model_factory or ModelProviderFactory(settings)
        self.decision_service: DecisionService = decision_service or GeminiDecisionService(
            settings, self.model_factory
        )
        raw_skills = (
            list(skills) if skills is not None else list(settings.agent_skills_dirs_list)
        )
        self._skills: list[Any] = self._preload_skill_sources(raw_skills)
        self._sandbox_factory = sandbox_factory
        self._corpus_topics_cache: tuple[float, list[str]] | None = None
        self._library_overview_cache = LibraryOverviewCache(
            ttl_seconds=settings.library_overview_cache_ttl_seconds,
        )
        self._sqs_client: Any | None = sqs_client
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._in_flight_cross_paper_ids: set[str] = set()
        self._paper_search_mcp_client: MCPClient | None = (
            create_paper_search_mcp_client(settings)
            if paper_search_mcp_client is _UNSET
            else paper_search_mcp_client
        )
        if self._paper_search_mcp_client is not None and callable(
            getattr(self._paper_search_mcp_client, "add_consumer", None)
        ):
            # Keep the MCP subprocess & cached tool list warm across requests instead of
            # tearing down and respawning python -m paper_search_mcp.server on every turn (4-8s).
            with contextlib.suppress(Exception):
                self._paper_search_mcp_client.add_consumer("paper_qa_factory_keepalive")

    @property
    def _async_fact_extraction_enabled(self) -> bool:
        return bool(
            self.settings.async_fact_extraction
            and (self.settings.ingestion_queue_url or "").strip()
        )

    def _get_sqs_client(self) -> Any | None:
        """Return an injected or lazy boto3 SQS client when INGESTION_QUEUE_URL is configured."""
        if self._sqs_client is not None:
            return self._sqs_client
        if not (self.settings.ingestion_queue_url or "").strip():
            return None
        try:
            self._sqs_client = boto3.client("sqs", region_name=self.settings.aws_region)
            return self._sqs_client
        except Exception as exc:
            logger.warning("Failed to initialize SQS client for background dispatch: %s", exc)
            return None

    async def _enqueue_extract_facts(
        self,
        paper: PaperMetadata,
        *,
        user_id: str,
        job_id: str = "",
        wm: SharedWorkingMemory | None = None,
    ) -> bool:
        """Enqueue an async SQS ``extract_facts`` task instead of blocking ingestion for 100-155s."""
        queue_url = (self.settings.ingestion_queue_url or "").strip()
        if not queue_url:
            return False
        client = self._get_sqs_client()
        if client is None:
            return False
        payload: dict[str, Any] = {
            "task_type": "extract_facts",
            "paper_id": paper.paper_id,
            "user_id": user_id or "anonymous",
            "enqueued_at_ms": int(time.time() * 1000),
        }
        if job_id:
            payload["job_id"] = job_id
        try:
            await asyncio.to_thread(
                client.send_message,
                QueueUrl=queue_url,
                MessageBody=json.dumps(payload),
            )
            if wm is not None:
                wm.record_trace(
                    "fact_extractor",
                    "tool",
                    "FactExtractionEnqueued",
                    paper_id=paper.paper_id,
                    title=paper.title[:120],
                    job_id=job_id or None,
                    async_queue=True,
                )
            return True
        except Exception as exc:
            logger.warning(
                "async_fact_extraction_enqueue_failed paper_id=%s err=%s",
                paper.paper_id,
                exc,
            )
            return False

    def _track_background_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    @property
    def _paper_search_tool_prefix(self) -> str:
        return f"{self.settings.paper_search_mcp_prefix.strip() or 'paper_search'}_"

    def _prewarm_paper_search_mcp(
        self,
        *,
        search_mode: SearchFollowUpMode | None,
        challenge_mode: bool,
    ) -> bool:
        """Start the MCP server while the router runs, for modes that always need it.

        Don't guess from keywords: on a cold host the start slows routing from ~4.5 s to ~9 s,
        which a library-only question would pay for nothing.
        """
        client = self._paper_search_mcp_client
        if client is None or not (challenge_mode or search_mode == "academic"):
            return False
        self._track_background_task(asyncio.create_task(warm_up_paper_search(client)))
        return True

    async def _build_agent_with_mcp(
        self,
        build_agent: Callable[[], Agent],
        wm: SharedWorkingMemory,
        *,
        include_mcp: bool,
        prewarmed: bool,
    ) -> Agent:
        """Build the agent, waiting for the MCP server only when its tools are attached."""
        if not include_mcp or self._paper_search_mcp_client is None:
            return build_agent()
        started_at = time.perf_counter()
        agent = await asyncio.to_thread(build_agent)
        record_mcp_connected(
            wm,
            tool_count=count_paper_search_tools(agent, self._paper_search_tool_prefix),
            started_at=started_at,
            trigger="prewarmed" if prewarmed else "routing",
        )
        return agent

    async def drain_background_tasks(self, *, timeout: float = 30.0) -> None:
        """Await any locally scheduled background tasks (used by tests and graceful shutdown)."""
        while self._background_tasks:
            pending = list(self._background_tasks)
            done, still_pending = await asyncio.wait(pending, timeout=timeout)
            for task in done:
                with contextlib.suppress(BaseException):
                    task.result()
            if still_pending:
                break

    async def run_cross_paper_synthesis_for_paper(
        self,
        paper_id: str,
        *,
        user_id: str = "background",
        parent_trace_id: str = "",
        trigger: str = "post_ingest",
        http_client: httpx.AsyncClient | None = None,
        use_llm: bool = True,
        record_trace: bool = True,
    ) -> CrossPaperSynthesisResult:
        """Run Cross-Paper Fact Synthesis in complete isolation from any user request.

        Persists its own standalone ``ExecutionTraceRecord(action="cross_paper_synthesis")``
        so observability reflects every background cross-paper check without adding latency
        or trace noise to the user's request.
        """
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        result = CrossPaperSynthesisResult()

        if self.fact_store is None or not use_llm:
            return result

        doc = await self.paper_store.aget(paper_id)
        if doc is None:
            return result

        paper_facts = await asyncio.to_thread(self.fact_store.list_facts_for_paper, paper_id)
        eligible_facts = [
            f
            for f in paper_facts
            if f.verification_status != "rejected" and f.fact_status != "superseded"
        ]
        if not eligible_facts:
            return result

        raw_bytes: bytes | None = None
        if doc.metadata.has_raw_pdf or doc.metadata.has_raw_image:
            with contextlib.suppress(Exception):
                raw_bytes = await self.paper_store.aget_raw_bytes(paper_id)

        safe_http_client = (
            http_client
            if (http_client is not None and not getattr(http_client, "is_closed", False))
            else None
        )

        try:
            t_synth = time.perf_counter()
            result = await synthesize_cross_paper_facts(
                new_doc=doc,
                new_facts=eligible_facts,
                paper_store=self.paper_store,
                fact_store=self.fact_store,
                settings=self.settings,
                model_factory=self.model_factory,
                decision_service=self.decision_service,
                raw_pdf_bytes=raw_bytes,
                http_client=safe_http_client,
                use_llm=use_llm,
                wm=wm,
            )
            synth_ms = round((time.perf_counter() - t_synth) * 1000, 1)

            if result.combined_facts or result.superseded_fact_ids:
                index_fn = getattr(self.paper_store, "aindex_facts_for_paper", None)
                if callable(index_fn):
                    for affected_pid in result.updated_paper_ids:
                        with contextlib.suppress(Exception):
                            affected_facts = await asyncio.to_thread(
                                self.fact_store.list_facts_for_paper, affected_pid
                            )
                            await index_fn(affected_pid, affected_facts)

            wm.record_trace(
                "fact_synthesizer",
                "tool",
                "CrossPaperFactSynthesis",
                paper_id=paper_id,
                title=doc.metadata.title[:120],
                retrieved_candidate_count=result.retrieved_candidate_count,
                other_papers_considered=result.other_papers_considered,
                combined_facts_created=len(result.combined_facts),
                combined_facts=result.combined_fact_summaries,
                superseded_fact_ids=result.superseded_fact_ids,
                latency_ms=synth_ms,
            )

            # Fail-open Stage 3A internal adversarial challenge + bidirectional late-arrival check
            # on the newly ingested paper's facts (and queue up to 3 high-tier facts for Stage 3B SQS).
            challenge_checked = 0
            challenge_updated = 0
            challenge_reverse = 0
            external_queued = 0
            if self.fact_store is not None:
                try:
                    fresh_facts = await asyncio.to_thread(self.fact_store.list_facts_for_paper, paper_id)
                    batch_ch = await challenge_paper_facts(
                        paper_doc=doc,
                        paper_facts=fresh_facts,
                        paper_store=self.paper_store,
                        fact_store=self.fact_store,
                        settings=self.settings,
                        model_factory=self.model_factory,
                        decision_service=self.decision_service,
                        include_external=False,
                        trigger="initial",
                        http_client=safe_http_client,
                        use_llm=use_llm,
                        wm=wm,
                    )
                    challenge_checked = batch_ch.facts_checked
                    challenge_updated = batch_ch.facts_updated
                    challenge_reverse = batch_ch.existing_facts_challenged
                    # Queue Stage 3B external challenge via SQS only when SQS is configured (bounded to 3 high-tier facts).
                    if (self.settings.ingestion_queue_url or "").strip():
                        for high_fid in batch_ch.external_facts_queued[:3]:
                            mode = await self._schedule_fact_challenge(
                                fact_id=high_fid,
                                user_id=user_id,
                                parent_trace_id=trace_id,
                                include_external=True,
                                trigger="initial",
                            )
                            if mode == "sqs":
                                external_queued += 1
                except Exception as ch_exc:
                    logger.warning(
                        "Post-synthesis internal fact challenge failed for %s: %s",
                        paper_id,
                        ch_exc,
                    )

            if record_trace:
                output_summary = (
                    f"Cross-paper check for '{doc.metadata.title[:90]}': "
                    f"checked {len(result.other_papers_considered)} other paper(s), "
                    f"created {len(result.combined_facts)} combined fact(s), "
                    f"superseded {len(result.superseded_fact_ids)} fact(s), "
                    f"challenged {challenge_checked} fact(s) ({challenge_updated} updated, "
                    f"{challenge_reverse} older challenged)."
                )
                trace_record = self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="cross_paper_synthesis",
                    status="ok",
                    started_at_ms=started_ms,
                    user_id=user_id or "background",
                    primary_agent="fact_synthesizer",
                    input_summary=f"cross_paper_synthesis:{paper_id} ({doc.metadata.title[:80]})",
                    output_summary=output_summary,
                    metrics={
                        "paper_id": paper_id,
                        "parent_trace_id": parent_trace_id,
                        "trigger": trigger,
                        "retrieved_candidate_count": result.retrieved_candidate_count,
                        "other_papers_considered_count": len(result.other_papers_considered),
                        "combined_facts_created": len(result.combined_facts),
                        "superseded_facts_count": len(result.superseded_fact_ids),
                        "facts_challenged": challenge_checked,
                        "facts_challenge_updated": challenge_updated,
                        "existing_facts_challenged": challenge_reverse,
                        "external_challenges_queued": external_queued,
                        "latency_ms": synth_ms,
                    },
                )
                await asyncio.to_thread(self._save_trace, trace_record)
            return result
        except Exception as exc:
            logger.warning("Background cross-paper synthesis failed for %s: %s", paper_id, exc)
            if record_trace:
                trace_record = self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="cross_paper_synthesis",
                    status="error",
                    started_at_ms=started_ms,
                    user_id=user_id or "background",
                    primary_agent="fact_synthesizer",
                    input_summary=f"cross_paper_synthesis:{paper_id}",
                    output_summary=f"Background cross-paper synthesis failed for {paper_id}.",
                    error=f"{type(exc).__name__}: {exc}",
                    metrics={
                        "paper_id": paper_id,
                        "parent_trace_id": parent_trace_id,
                        "trigger": trigger,
                    },
                )
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._save_trace, trace_record)
            return result

    async def _schedule_fact_challenge(
        self,
        *,
        fact_id: str = "",
        paper_id: str = "",
        user_id: str = "background",
        parent_trace_id: str = "",
        include_external: bool = True,
        trigger: str = "initial",
        delta_only: bool = False,
    ) -> Literal["sqs", "skipped"]:
        """Enqueue a bounded ``challenge_facts`` task onto SQS for isolated worker execution."""
        queue_url = (self.settings.ingestion_queue_url or "").strip()
        if not queue_url or (not fact_id and not paper_id):
            return "skipped"
        sqs = self._get_sqs_client()
        if sqs is None:
            return "skipped"
        body = build_challenge_facts_payload_for_sqs(
            fact_id=fact_id,
            paper_id=paper_id,
            user_id=user_id,
            parent_trace_id=parent_trace_id,
            include_external=include_external,
            trigger=trigger,
            delta_only=delta_only,
        )
        try:
            await asyncio.wait_for(
                asyncio.to_thread(sqs.send_message, QueueUrl=queue_url, MessageBody=body),
                timeout=3.0,
            )
            return "sqs"
        except Exception as exc:
            logger.warning(
                "Failed to enqueue challenge_facts (fact_id=%s paper_id=%s) to SQS: %s",
                fact_id,
                paper_id,
                exc,
            )
            return "skipped"

    async def run_challenge_facts(
        self,
        *,
        fact_id: str | None = None,
        paper_id: str | None = None,
        user_id: str = "background",
        parent_trace_id: str = "",
        include_external: bool = True,
        trigger: str = "user_requested",
        delta_only: bool = False,
        http_client: httpx.AsyncClient | None = None,
        use_llm: bool = True,
        record_trace: bool = True,
    ) -> dict[str, Any]:
        """Run Stages 3A-4B + Stage 5 watchlist update for one fact or all facts of a paper."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()

        valid_trigger: ChallengeTrigger = (
            trigger
            if trigger in {"initial", "new_library_paper", "scheduled_delta", "user_requested"}
            else "user_requested"
        )  # type: ignore[assignment]
        safe_http_client = (
            http_client
            if (http_client is not None and not getattr(http_client, "is_closed", False))
            else None
        )

        if self.fact_store is None:
            return {
                "facts_checked": 0,
                "facts_updated": 0,
                "new_challenges_added": 0,
                "error": "fact_store_unavailable",
            }

        target_label = f"fact:{fact_id}" if fact_id else f"paper:{paper_id}"
        try:
            t0 = time.perf_counter()
            if fact_id:
                fact = await asyncio.to_thread(self.fact_store.get_fact, fact_id)
                if fact is None:
                    return {"fact_id": fact_id, "not_found": True, "facts_checked": 0}

                res = await challenge_single_fact(
                    fact=fact,
                    paper_store=self.paper_store,
                    fact_store=self.fact_store,
                    settings=self.settings,
                    model_factory=self.model_factory,
                    decision_service=self.decision_service,
                    include_external=include_external,
                    trigger=valid_trigger,
                    delta_only=delta_only,
                    http_client=safe_http_client,
                    use_llm=use_llm,
                    wm=wm,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                payload: dict[str, Any] = {
                    "fact_id": res.fact.fact_id,
                    "paper_id": res.fact.paper_id,
                    "facts_checked": 1,
                    "facts_updated": 1 if (res.new_challenges_added > 0 or res.new_status != res.previous_status) else 0,
                    "previous_status": res.previous_status,
                    "new_status": res.new_status,
                    "candidates_scanned": res.candidates_scanned,
                    "candidates_shortlisted": res.candidates_shortlisted,
                    "new_challenges_added": res.new_challenges_added,
                    "retraction_detected": res.retraction_detected,
                    "used_external_search": res.used_external_search,
                    "screening_latency_ms": res.screening_latency_ms,
                    "latency_ms": latency_ms,
                    "fact": res.fact.model_dump(mode="json"),
                }
                output_summary = (
                    f"Challenged fact {res.fact.fact_id} ({res.previous_status} -> {res.new_status}): "
                    f"scanned {res.candidates_scanned}, shortlisted {res.candidates_shortlisted}, "
                    f"added {res.new_challenges_added} challenge(s)."
                )
            else:
                doc = await self.paper_store.aget(paper_id or "")
                if doc is None:
                    return {"paper_id": paper_id, "not_found": True, "facts_checked": 0}
                paper_facts = await asyncio.to_thread(self.fact_store.list_facts_for_paper, doc.metadata.paper_id)
                batch = await challenge_paper_facts(
                    paper_doc=doc,
                    paper_facts=paper_facts,
                    paper_store=self.paper_store,
                    fact_store=self.fact_store,
                    settings=self.settings,
                    model_factory=self.model_factory,
                    decision_service=self.decision_service,
                    include_external=include_external,
                    trigger=valid_trigger,
                    http_client=safe_http_client,
                    use_llm=use_llm,
                    wm=wm,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                total_added = sum(int(s.get("new_challenges_added", 0)) for s in batch.summaries)
                payload = {
                    "paper_id": batch.paper_id,
                    "facts_checked": batch.facts_checked,
                    "facts_updated": batch.facts_updated,
                    "existing_facts_challenged": batch.existing_facts_challenged,
                    "new_challenges_added": total_added,
                    "updated_fact_ids": batch.updated_fact_ids,
                    "summaries": batch.summaries,
                    "latency_ms": latency_ms,
                }
                output_summary = (
                    f"Challenged paper {batch.paper_id}: checked {batch.facts_checked} fact(s), "
                    f"updated {batch.facts_updated}, challenged {batch.existing_facts_challenged} older fact(s)."
                )

            if record_trace:
                trace_record = self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="challenge_facts",
                    status="ok",
                    started_at_ms=started_ms,
                    user_id=user_id or "background",
                    primary_agent=FACT_CHALLENGER_AGENT_NAME,
                    input_summary=f"challenge_facts:{target_label} (trigger={valid_trigger}, ext={include_external})",
                    output_summary=output_summary,
                    metrics={
                        "fact_id": fact_id or "",
                        "paper_id": paper_id or "",
                        "parent_trace_id": parent_trace_id,
                        "trigger": valid_trigger,
                        "include_external": include_external,
                        "delta_only": delta_only,
                        "facts_checked": payload.get("facts_checked", 0),
                        "facts_updated": payload.get("facts_updated", 0),
                        "new_challenges_added": payload.get("new_challenges_added", 0),
                        "latency_ms": payload.get("latency_ms", 0.0),
                    },
                )
                await asyncio.to_thread(self._save_trace, trace_record)
            return payload
        except Exception as exc:
            logger.warning("run_challenge_facts failed for %s: %s", target_label, exc)
            if record_trace:
                trace_record = self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="challenge_facts",
                    status="error",
                    started_at_ms=started_ms,
                    user_id=user_id or "background",
                    primary_agent=FACT_CHALLENGER_AGENT_NAME,
                    input_summary=f"challenge_facts:{target_label}",
                    output_summary=f"Fact challenge failed for {target_label}.",
                    error=f"{type(exc).__name__}: {exc}",
                    metrics={
                        "fact_id": fact_id or "",
                        "paper_id": paper_id or "",
                        "parent_trace_id": parent_trace_id,
                        "trigger": valid_trigger,
                    },
                )
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._save_trace, trace_record)
            raise

    async def _schedule_cross_paper_synthesis(
        self,
        paper_id: str,
        *,
        paper_title: str = "",
        user_id: str = "anonymous",
        parent_trace_id: str = "",
        trigger: str = "post_ingest",
        http_client: httpx.AsyncClient | None = None,
        use_llm: bool = True,
        wm: SharedWorkingMemory | None = None,
    ) -> Literal["sqs", "local_background", "skipped"]:
        """Dispatch Cross-Paper Check asynchronously so the current user is never affected.

        Tier 1 (AWS production): enqueue ``task_type="cross_paper_synthesis"`` onto
        ``INGESTION_QUEUE_URL`` so the SQS Lambda worker executes it in an isolated
        AgentCore Runtime session (zero CPU/memory/latency contention with the user).
        Tier 2 (local/non-SQS fallback): spawn a detached ``asyncio.Task`` with its own
        isolated trace and thread-offloaded store I/O.
        """
        if self.fact_store is None or not use_llm:
            return "skipped"

        queue_url = (self.settings.ingestion_queue_url or "").strip()
        if queue_url:
            sqs = self._get_sqs_client()
            if sqs is not None:
                body = build_cross_paper_synthesis_payload_for_sqs(
                    paper_id=paper_id,
                    paper_title=paper_title,
                    user_id=user_id,
                    parent_trace_id=parent_trace_id,
                    trigger=trigger,
                )
                try:
                    await asyncio.wait_for(
                        asyncio.to_thread(sqs.send_message, QueueUrl=queue_url, MessageBody=body),
                        timeout=3.0,
                    )
                    if wm is not None:
                        wm.record_trace(
                            "fact_synthesizer",
                            "tool",
                            "CrossPaperSynthesisScheduled",
                            paper_id=paper_id,
                            title=paper_title[:120],
                            mode="sqs",
                            parent_trace_id=parent_trace_id,
                            trigger=trigger,
                            latency_ms=0.0,
                        )
                    return "sqs"
                except Exception as exc:
                    logger.warning(
                        "Failed to enqueue cross_paper_synthesis for %s to SQS (%s); "
                        "falling back to local background task.",
                        paper_id,
                        exc,
                    )

        if paper_id in self._in_flight_cross_paper_ids:
            return "skipped"

        self._in_flight_cross_paper_ids.add(paper_id)

        async def _bg_worker() -> None:
            try:
                await self.run_cross_paper_synthesis_for_paper(
                    paper_id,
                    user_id=user_id,
                    parent_trace_id=parent_trace_id,
                    trigger=trigger,
                    http_client=http_client,
                    use_llm=use_llm,
                    record_trace=True,
                )
            except Exception as exc:
                logger.warning("Detached cross-paper synthesis task failed for %s: %s", paper_id, exc)
            finally:
                self._in_flight_cross_paper_ids.discard(paper_id)

        task = asyncio.create_task(_bg_worker(), name=f"cross-paper-check-{paper_id}")
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        if wm is not None:
            wm.record_trace(
                "fact_synthesizer",
                "tool",
                "CrossPaperSynthesisScheduled",
                paper_id=paper_id,
                title=paper_title[:120],
                mode="local_background",
                parent_trace_id=parent_trace_id,
                trigger=trigger,
                latency_ms=0.0,
            )
        return "local_background"

    async def extract_and_store_facts_for_paper(
        self,
        paper_id: str,
        *,
        force: bool = False,
        http_client: httpx.AsyncClient | None = None,
        use_llm: bool = True,
        enable_cross_paper_synthesis: bool = True,
        background_cross_paper_synthesis: bool | None = None,
        user_id: str = "anonymous",
        parent_trace_id: str = "",
        trigger: str = "post_ingest",
        requested_at_ms: int = 0,
        wm: SharedWorkingMemory | None = None,
    ) -> list[PaperFact]:
        """Extract 1-5 verified PaperFact cards for a stored paper and dispatch cross-paper synthesis."""
        if self.fact_store is None:
            return []
        existing: list[PaperFact] = []
        if not force or requested_at_ms:
            existing = await asyncio.to_thread(self.fact_store.list_facts_for_paper, paper_id)
            if existing and (not force or already_replaced(existing, requested_at_ms)):
                if wm is not None:
                    wm.record_trace(
                        "fact_extractor",
                        "tool",
                        "FactExtractionSkipped",
                        paper_id=paper_id,
                        reason="already_extracted",
                        existing_facts_count=len(existing),
                    )
                return existing
        doc = await self.paper_store.aget(paper_id)
        if doc is None:
            return []
        raw_bytes: bytes | None = None
        if doc.metadata.has_raw_pdf or doc.metadata.has_raw_image:
            with contextlib.suppress(Exception):
                raw_bytes = await self.paper_store.aget_raw_bytes(paper_id)

        t_extract = time.perf_counter()
        enriched_analysis_box: list[PaperAnalysis] = []
        extract_kwargs: dict[str, Any] = {
            "settings": self.settings,
            "model_factory": self.model_factory,
            "decision_service": self.decision_service,
            "raw_pdf_bytes": raw_bytes,
            "http_client": http_client,
            "use_llm": use_llm,
            "wm": wm,
        }
        with contextlib.suppress(TypeError, ValueError):
            if "enriched_analysis_out" in inspect.signature(extract_and_verify_paper_facts).parameters:
                extract_kwargs["enriched_analysis_out"] = enriched_analysis_box
        facts = await extract_and_verify_paper_facts(doc, **extract_kwargs)
        extract_ms = round((time.perf_counter() - t_extract) * 1000, 1)

        analysis_enriched = False
        if enriched_analysis_box:
            enriched_analysis = enriched_analysis_box[-1]
            if enriched_analysis != doc.metadata.analysis:
                old_topic_slugs = {
                    normalize_topic_slug(t) for t in extract_topics_from_paper(doc.metadata)
                }
                update_fn = getattr(self.paper_store, "aupdate_analysis", None)
                if callable(update_fn):
                    try:
                        if "reindex_all" in inspect.signature(update_fn).parameters:
                            updated_doc = await update_fn(
                                paper_id,
                                enriched_analysis,
                                reindex_all=False,
                            )
                        else:
                            updated_doc = await update_fn(paper_id, enriched_analysis)
                        if updated_doc is not None:
                            doc = updated_doc
                        analysis_enriched = True
                    except Exception:
                        logger.warning(
                            "Failed persisting enriched PaperAnalysis for paper '%s'.",
                            paper_id,
                            exc_info=True,
                        )
                eff_user = (user_id or "").strip()
                if (
                    analysis_enriched
                    and self.interest_store is not None
                    and eff_user
                    and eff_user != "anonymous"
                ):
                    with contextlib.suppress(Exception):
                        new_topics = [
                            t
                            for t in extract_topics_from_paper(doc.metadata)
                            if normalize_topic_slug(t) not in old_topic_slugs
                        ]
                        if new_topics:
                            await asyncio.to_thread(
                                self.interest_store.record_passive_signals,
                                eff_user,
                                new_topics,
                                source="paper",
                            )

        # A replacement that offers nothing to show must not remove facts that can be shown.
        nothing_to_show = bool(existing) and all(
            f.verification_status == "rejected" for f in facts
        )
        if not facts or nothing_to_show:
            if wm is not None:
                wm.record_trace(
                    "fact_extractor",
                    "tool",
                    "FactExtraction",
                    paper_id=paper_id,
                    title=doc.metadata.title[:120],
                    facts_created=0,
                    facts_verified=0,
                    facts_rejected=0,
                    analysis_enriched=analysis_enriched,
                    latency_ms=extract_ms,
                )
            return []

        saved = await asyncio.to_thread(self.fact_store.save_facts_for_paper, paper_id, facts)
        index_fn = getattr(self.paper_store, "aindex_facts_for_paper", None)
        if callable(index_fn):
            with contextlib.suppress(Exception):
                await index_fn(paper_id, saved)
        if existing:
            restored = await asyncio.to_thread(
                restore_replaced_facts, self.fact_store, paper_id, existing
            )
            if callable(index_fn):
                for other_id, other_facts in restored.items():
                    with contextlib.suppress(Exception):
                        await index_fn(other_id, other_facts)

        if wm is not None:
            current_analysis = doc.metadata.analysis
            wm.record_trace(
                "fact_extractor",
                "tool",
                "FactExtraction",
                paper_id=paper_id,
                title=doc.metadata.title[:120],
                facts_created=len(saved),
                facts_verified=sum(1 for f in saved if f.verification_status == "verified"),
                facts_rejected=sum(1 for f in saved if f.verification_status == "rejected"),
                analysis_enriched=analysis_enriched,
                paper_topics_count=len(current_analysis.topics) if current_analysis else 0,
                paper_key_findings_count=(
                    len(current_analysis.key_findings) if current_analysis else 0
                ),
                paper_limitations_count=(
                    len(current_analysis.limitations) if current_analysis else 0
                ),
                facts_preview=[
                    {
                        "fact_id": f.fact_id,
                        "claim_text": f.claim_text[:200],
                        "verification_status": f.verification_status,
                        "verification_probability": f.verification_probability,
                    }
                    for f in saved[:5]
                ],
                latency_ms=extract_ms,
            )

        has_eligible_facts = any(
            f.verification_status != "rejected" and f.fact_status != "superseded" for f in saved
        )
        if enable_cross_paper_synthesis and use_llm and has_eligible_facts:
            run_in_background = (
                self.settings.background_cross_paper_synthesis
                if background_cross_paper_synthesis is None
                else background_cross_paper_synthesis
            )
            if run_in_background:
                with contextlib.suppress(Exception):
                    await self._schedule_cross_paper_synthesis(
                        paper_id,
                        paper_title=doc.metadata.title,
                        user_id=user_id,
                        parent_trace_id=parent_trace_id,
                        trigger=trigger,
                        http_client=http_client,
                        use_llm=use_llm,
                        wm=wm,
                    )
                return saved

            with contextlib.suppress(Exception):
                t_synth = time.perf_counter()
                synthesis = await synthesize_cross_paper_facts(
                    new_doc=doc,
                    new_facts=saved,
                    paper_store=self.paper_store,
                    fact_store=self.fact_store,
                    settings=self.settings,
                    model_factory=self.model_factory,
                    decision_service=self.decision_service,
                    raw_pdf_bytes=raw_bytes,
                    http_client=http_client,
                    use_llm=use_llm,
                    wm=wm,
                )
                synth_ms = round((time.perf_counter() - t_synth) * 1000, 1)
                if wm is not None:
                    wm.record_trace(
                        "fact_synthesizer",
                        "tool",
                        "CrossPaperFactSynthesis",
                        paper_id=paper_id,
                        title=doc.metadata.title[:120],
                        retrieved_candidate_count=synthesis.retrieved_candidate_count,
                        other_papers_considered=synthesis.other_papers_considered,
                        combined_facts_created=len(synthesis.combined_facts),
                        combined_facts=synthesis.combined_fact_summaries,
                        superseded_fact_ids=synthesis.superseded_fact_ids,
                        latency_ms=synth_ms,
                    )
                if synthesis.combined_facts or synthesis.superseded_fact_ids:
                    if callable(index_fn):
                        for affected_pid in synthesis.updated_paper_ids:
                            with contextlib.suppress(Exception):
                                affected_facts = await asyncio.to_thread(
                                    self.fact_store.list_facts_for_paper, affected_pid
                                )
                                await index_fn(affected_pid, affected_facts)
                    refreshed = await asyncio.to_thread(
                        self.fact_store.list_facts_for_paper, paper_id
                    )
                    return [f for f in refreshed if f.fact_status != "superseded"]

        return saved

    async def extract_facts_action(
        self,
        *,
        paper_id: str,
        user_id: str = "anonymous",
        force: bool = False,
        job_id: str = "",
        requested_at_ms: int = 0,
        http_client: httpx.AsyncClient | None = None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Dedicated AgentCore ``action='extract_facts'`` entrypoint executed by the async worker."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        try:
            extracted = await self.extract_and_store_facts_for_paper(
                paper_id,
                force=force,
                http_client=http_client,
                use_llm=use_llm,
                user_id=user_id,
                parent_trace_id=trace_id,
                trigger="extract_facts",
                requested_at_ms=requested_at_ms,
                wm=wm,
            )
            verified_cnt = sum(1 for f in extracted if f.verification_status == "verified")
            rejected_cnt = sum(1 for f in extracted if f.verification_status == "rejected")
            combined_cnt = sum(
                1 for f in extracted if len(getattr(f, "supporting_paper_ids", []) or []) > 1
            )
            summary_msg = (
                f"Extracted {len(extracted)} fact(s) ({verified_cnt} verified, "
                f"{combined_cnt} combined) for paper '{paper_id}'."
            )
            metrics: dict[str, Any] = {
                "paper_id": paper_id,
                "facts_created": len(extracted),
                "facts_verified": verified_cnt,
                "facts_rejected": rejected_cnt,
                "combined_facts_created": combined_cnt,
            }
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="extract_facts",
                    status="ok",
                    started_at_ms=started_ms,
                    session_id=f"job:{job_id}" if job_id else "",
                    user_id=user_id,
                    job_id=job_id,
                    primary_agent="fact_extractor",
                    input_summary=f"extract_facts:{paper_id}",
                    output_summary=summary_msg,
                    metrics=metrics,
                )
            )
            return {
                "paper_id": paper_id,
                "facts_created": len(extracted),
                "facts_verified": verified_cnt,
                "facts_rejected": rejected_cnt,
                "combined_facts_created": combined_cnt,
                "message": summary_msg,
                "metrics": metrics,
            }
        except Exception as exc:
            err_msg = f"Fact extraction failed for '{paper_id}' ({type(exc).__name__}): {exc}"
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="extract_facts",
                    status="error",
                    started_at_ms=started_ms,
                    session_id=f"job:{job_id}" if job_id else "",
                    user_id=user_id,
                    job_id=job_id,
                    primary_agent="fact_extractor",
                    input_summary=f"extract_facts:{paper_id}",
                    error=err_msg,
                )
            )
            raise

    async def _post_ingest_paper_hooks(
        self,
        papers: list[PaperMetadata],
        *,
        user_id: str | None = None,
        job_id: str = "",
        http_client: httpx.AsyncClient | None = None,
        wm: SharedWorkingMemory | None = None,
        parent_trace_id: str = "",
        trigger: str = "post_ingest",
    ) -> None:
        """Fail-open post-ingestion hook: update interests, extract paper facts (async via SQS when configured), and queue cross-paper check in background."""
        eff_user = (user_id or "").strip()
        for paper in papers:
            if self.interest_store is not None and eff_user:
                with contextlib.suppress(Exception):
                    topics = extract_topics_from_paper(paper)
                    if topics:
                        await asyncio.to_thread(
                            self.interest_store.record_passive_signals,
                            eff_user,
                            topics,
                            source="paper",
                        )
            if self.fact_store is not None:
                if self._async_fact_extraction_enabled:
                    enqueued = await self._enqueue_extract_facts(
                        paper,
                        user_id=eff_user or "anonymous",
                        job_id=job_id,
                        wm=wm,
                    )
                    if enqueued:
                        continue
                with contextlib.suppress(Exception):
                    await self.extract_and_store_facts_for_paper(
                        paper.paper_id,
                        force=False,
                        http_client=http_client,
                        user_id=eff_user or "anonymous",
                        parent_trace_id=parent_trace_id,
                        trigger=trigger,
                        wm=wm,
                    )

    async def _record_chat_interests(
        self,
        *,
        user_id: str,
        prompt: str,
        structured_answer: StructuredAnswer | None,
        read_paper_ids: list[str],
    ) -> None:
        """Passively capture user topic interests from chat questions and cited papers."""
        if self.interest_store is None or not (user_id or "").strip():
            return
        with contextlib.suppress(Exception):
            target_ids: list[str] = list(read_paper_ids)
            if structured_answer is not None:
                for ev in structured_answer.paper_evaluations:
                    if ev.paper_id and ev.paper_id not in target_ids:
                        target_ids.append(ev.paper_id)
            cited_papers: list[PaperMetadata] = []
            if target_ids:
                loaded_docs = await asyncio.gather(
                    *(self.paper_store.aget(pid) for pid in target_ids[:4]),
                    return_exceptions=True,
                )
                for doc in loaded_docs:
                    if doc is not None and not isinstance(doc, BaseException):
                        cited_papers.append(doc.metadata)
            corpus_topics: list[str] = []
            if self.fact_store is not None:
                now = time.monotonic()
                cached = self._corpus_topics_cache
                if cached is not None and (now - cached[0]) < 300.0:
                    corpus_topics = cached[1]
                else:
                    facts = await asyncio.to_thread(self.fact_store.list_facts, limit=100)
                    corpus_topics = [topic for f in facts for topic in f.topics]
                    self._corpus_topics_cache = (now, corpus_topics)
            inferred = extract_topics_from_chat_turn(
                prompt,
                cited_papers=cited_papers,
                known_topics=corpus_topics,
            )
            if inferred:
                await asyncio.to_thread(
                    self.interest_store.record_passive_signals,
                    user_id,
                    inferred,
                    source="chat",
                )

    async def backfill_facts(
        self,
        *,
        paper_ids: list[str] | None = None,
        limit: int = 50,
        force: bool = False,
        http_client: httpx.AsyncClient | None = None,
        use_llm: bool = True,
        max_concurrency: int = 3,
        background_cross_paper_synthesis: bool | None = None,
        user_id: str = "anonymous",
    ) -> BackfillFactsResult:
        """Generate & verify PaperFact cards for existing library papers missing facts (bounded concurrency)."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        result = BackfillFactsResult()
        if self.fact_store is None:
            return result
        all_papers = await self.paper_store.alist_papers()
        allowed_set = set(paper_ids) if paper_ids else None
        targets = [p for p in all_papers if allowed_set is None or p.paper_id in allowed_set]
        result.papers_scanned = len(targets)

        pending: list[PaperMetadata] = []
        for meta in targets:
            if len(pending) >= limit:
                break
            if not force and self.fact_store.list_facts_for_paper(meta.paper_id):
                result.papers_skipped_existing += 1
                continue
            pending.append(meta)

        sem = asyncio.Semaphore(max(1, min(int(max_concurrency), 5)))

        async def _run_one(meta: PaperMetadata) -> tuple[str, list[Any] | None, str | None]:
            async with sem:
                try:
                    extracted = await self.extract_and_store_facts_for_paper(
                        meta.paper_id,
                        force=force,
                        http_client=http_client,
                        use_llm=use_llm,
                        background_cross_paper_synthesis=background_cross_paper_synthesis,
                        user_id=user_id,
                        parent_trace_id=trace_id,
                        trigger="backfill_facts",
                        wm=wm,
                    )
                    return meta.paper_id, extracted, None
                except Exception as exc:
                    return meta.paper_id, None, f"{meta.paper_id}: {type(exc).__name__}: {exc}"

        outcomes = await asyncio.gather(*(_run_one(m) for m in pending))
        combined_count = 0
        for _pid, extracted, err in outcomes:
            if err is not None:
                result.errors.append(err)
                continue
            facts_list = extracted or []
            result.papers_processed += 1
            result.facts_created += len(facts_list)
            result.facts_verified += sum(
                1 for f in facts_list if f.verification_status == "verified"
            )
            result.facts_rejected += sum(
                1 for f in facts_list if f.verification_status == "rejected"
            )
            combined_count += sum(
                1 for f in facts_list if len(getattr(f, "supporting_paper_ids", []) or []) > 1
            )

        if pending:
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="backfill_facts",
                    status="error" if (result.errors and result.papers_processed == 0) else "ok",
                    started_at_ms=started_ms,
                    user_id=user_id,
                    input_summary=(
                        f"backfill_facts (papers={len(pending)}, force={force})"
                    ),
                    output_summary=(
                        f"Processed {result.papers_processed} paper(s): {result.facts_created} facts "
                        f"({result.facts_verified} verified, {combined_count} combined across papers)."
                    ),
                    error="; ".join(result.errors[:3]) if result.errors else None,
                    metrics={
                        "papers_scanned": result.papers_scanned,
                        "papers_processed": result.papers_processed,
                        "papers_skipped_existing": result.papers_skipped_existing,
                        "facts_created": result.facts_created,
                        "facts_verified": result.facts_verified,
                        "facts_rejected": result.facts_rejected,
                        "combined_facts_created": combined_count,
                    },
                )
            )
        return result

    @staticmethod
    def _preload_skill_sources(raw_sources: list[Any]) -> list[Any]:
        """Load local filesystem SKILL.md entries eagerly into Skill objects.

        Prevents Strands AgentSkills from deferring host paths into remote sandboxes
        (like Bedrock AgentCore Code Interpreter), which both avoids eager sandbox startup
        on non-Python turns and guarantees bundled skills load inside isolated sandboxes.
        """
        resolved: list[Any] = []
        for source in raw_sources:
            if isinstance(source, (str, Path)):
                path = Path(source)
                if path.is_file() and path.name.lower() == "skill.md":
                    with contextlib.suppress(Exception):
                        resolved.append(Skill.from_file(path))
                    continue
                if path.is_dir():
                    if (path / "SKILL.md").is_file() or (path / "skill.md").is_file():
                        with contextlib.suppress(Exception):
                            resolved.append(Skill.from_file(path))
                        continue
                    with contextlib.suppress(Exception):
                        loaded = Skill.from_directory(path)
                        if loaded:
                            resolved.extend(loaded)
                            continue
            resolved.append(source)
        return resolved

    def _resolve_sandbox(self, session_id: str) -> Sandbox | None:
        """Create an isolated per-request Sandbox backend (or None if disabled)."""
        sandbox = (
            self._sandbox_factory(session_id)
            if self._sandbox_factory is not None
            else create_sandbox(self.settings, session_id=session_id)
        )
        if isinstance(sandbox, NotASandboxLocalEnvironment):
            raise ValueError(
                "Refusing to use NotASandboxLocalEnvironment for sandboxed execution; "
                "configure an isolated sandbox (agentcore, docker, or ssh)."
            )
        return sandbox

    def _build_qa_tools(
        self,
        *,
        paper_ids: list[str] | None,
        http_client: httpx.AsyncClient | None,
        active_sandbox: Sandbox | None,
        inline_pdf_bytes: bool = True,
        include_paper_search_mcp: bool = True,
        include_web_search_tool: bool = False,
        challenge_fact_id: str | None = None,
    ) -> list[Any]:
        """Assemble Q&A tools including Strands notebook and strictly sandboxed python_repl."""
        tools: list[Any] = [
            *build_paper_search_tools(
                self.paper_store,
                allowed_paper_ids=paper_ids,
                max_searches=self.settings.max_paper_searches_per_turn,
                default_max_results=self.settings.memory_top_k,
            ),
            *build_paper_reader_tools(
                self.paper_store,
                allowed_paper_ids=paper_ids,
                inline_pdf_bytes=inline_pdf_bytes,
            ),
            build_library_overview_tool(
                paper_store=self.paper_store,
                fact_store=self.fact_store,
                cache=self._library_overview_cache,
                agent_name="paper_agent",
                allowed_paper_ids=paper_ids,
            ),
            build_fact_search_tool(store=self.paper_store, allowed_paper_ids=paper_ids),
            note_paper,
            *build_answer_tools(),
        ]
        if challenge_fact_id and self.fact_store is not None:
            tools.append(
                build_submit_fact_challenge_tool(
                    fact_store=self.fact_store, fact_id=challenge_fact_id
                )
            )
        if self.settings.enable_download_agent:
            tools.append(
                build_acquire_paper_tool(
                    settings=self.settings,
                    model_factory=self.model_factory,
                    paper_store=self.paper_store,
                    stash_workspace=None,
                    http_client=http_client,
                    decision_service=self.decision_service,
                    fact_store=self.fact_store,
                    library_overview_cache=self._library_overview_cache,
                )
            )
            tools.append(
                build_enqueue_paper_downloads_tool(
                    settings=self.settings,
                    model_factory=self.model_factory,
                    paper_store=self.paper_store,
                    batch_job_store=self.batch_job_store,
                    get_sqs_client=self._get_sqs_client,
                    track_background_task=self._track_background_task,
                    http_client=http_client,
                    decision_service=self.decision_service,
                    default_source_label="Chat paper batch",
                )
            )
        if include_web_search_tool and self.settings.enable_web_search:
            tools.append(
                build_web_search_tool(
                    settings=self.settings,
                    model_factory=self.model_factory,
                )
            )
        if self.settings.enable_web_fetch:
            tools.append(
                make_web_fetch(
                    mode="markdown",
                    client=http_client,
                    max_content_chars=30_000,
                )
            )
        if self.settings.enable_notebook:
            tools.append(
                make_notebook(
                    max_notebook_size_bytes=self.settings.notebook_max_size_bytes,
                )
            )
        tools.extend(
            build_context_management_tools(
                default_context_window_limit=self.settings.model_context_window_limit,
                compaction_threshold=self.settings.context_compression_threshold,
                advisory_threshold=self.settings.context_compaction_advisory_threshold,
            )
        )
        if self.settings.enable_image_agent:
            tools.append(
                build_generate_image_tool(
                    settings=self.settings,
                    model_factory=self.model_factory,
                    image_store=self.image_store,
                    http_client=http_client,
                    decision_service=self.decision_service,
                )
            )
        if self._paper_search_mcp_client is not None:
            tools.append(
                self._paper_search_mcp_client
                if include_paper_search_mcp
                else build_connect_paper_search_tool(
                    self._paper_search_mcp_client, prefix=self._paper_search_tool_prefix
                )
            )
        # Strict isolation guard: only attach python_repl when backed by a real isolated Sandbox
        if (
            self.settings.enable_python_repl
            and active_sandbox is not None
            and not isinstance(active_sandbox, NotASandboxLocalEnvironment)
        ):
            tools.append(make_python_repl(sandbox=active_sandbox))
        return tools

    def get_agents_overview(self) -> AgentsOverviewResponse:
        """Return live overview of all registered agents, their tools, system prompts, and skills."""
        return build_agents_overview(
            self.settings,
            paper_agent_system_prompt=PAPER_AGENT_SYSTEM_PROMPT,
            skills=self._skills,
            mcp_enabled=self._paper_search_mcp_client is not None,
        )

    def _build_trace_record(
        self,
        wm: SharedWorkingMemory,
        *,
        trace_id: str,
        action: Literal[
            "ask",
            "ingest_link",
            "ingest_upload",
            "extract_facts",
            "backfill_facts",
            "cross_paper_synthesis",
            "challenge_facts",
            "crawl_references",
            "generate_image",
        ],
        status: Literal["ok", "rejected", "paywalled", "error"],
        started_at_ms: int,
        session_id: str = "",
        user_id: str = "anonymous",
        job_id: str = "",
        primary_agent: str = "",
        input_summary: str = "",
        output_summary: str = "",
        error: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> ExecutionTraceRecord:
        raw_stash = wm.snapshot()
        stash_payload: dict[str, Any] = {}
        for k, entry in raw_stash.items():
            if k.startswith("_"):
                continue
            stash_payload[k] = _sanitize_json_safe(entry)

        events_payload = _sanitize_json_safe([e.to_dict() for e in wm.get_trace()])
        thinking_payload = _sanitize_json_safe(wm.get_thinking_steps())
        metrics_payload: dict[str, Any] = dict(metrics or {})
        if job_id and not metrics_payload.get("job_id"):
            metrics_payload["job_id"] = job_id

        # Automatically include Decision 1 FactVerification decisions recorded on wm.
        fact_verif_list = wm.get("fact_verification_decisions")
        if fact_verif_list:
            decisions_dict = dict(metrics_payload.get("decisions") or {})
            decisions_dict["fact_verification"] = _sanitize_json_safe(fact_verif_list)
            metrics_payload["decisions"] = decisions_dict

        # Automatically include retrieval telemetry on error/partial traces when not already set.
        if "retrieval" not in metrics_payload:
            ret_summary = self._summarize_retrieval_telemetry(wm)
            if ret_summary is not None:
                metrics_payload["retrieval"] = ret_summary

        effective_session_id = session_id or (f"job:{job_id}" if job_id else "")
        resolved_primary, resolved_agents = extract_agents_from_trace_fields(
            action=action,
            primary_agent=primary_agent,
            events=events_payload,
            thinking_steps=thinking_payload,
            metrics=metrics_payload,
        )

        record = ExecutionTraceRecord(
            trace_id=trace_id,
            action=action,
            status=status,
            started_at_ms=started_at_ms,
            duration_ms=int(time.time() * 1000) - started_at_ms,
            session_id=effective_session_id,
            user_id=user_id,
            primary_agent=resolved_primary,
            agents=resolved_agents,
            input_summary=input_summary,
            output_summary=output_summary,
            error=error,
            system_prompt=wm.get_system_prompt(),
            loaded_skills=_sanitize_json_safe(wm.get_loaded_skills()),
            thinking_steps=thinking_payload,
            notebooks=_sanitize_json_safe(wm.get_notebooks()),
            session_state=_sanitize_json_safe(wm.get_session_state()),
            stash=stash_payload,
            sources=_sanitize_json_safe(list(sources or [])),
            events=events_payload,
            metrics=_sanitize_json_safe(metrics_payload),
        )
        return trim_trace_for_dynamodb(record)

    def _save_trace(self, record: ExecutionTraceRecord) -> None:
        if self.trace_store is not None:
            try:
                self.trace_store.save(record)
            except Exception as exc:
                logger.warning(
                    "trace_save_failed trace_id=%s action=%s err=%s",
                    record.trace_id,
                    record.action,
                    exc,
                )

    def _save_chat_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
        started_at_ms: int,
        structured_answer: StructuredAnswer | None = None,
        visuals: list[VisualEvidence] | None = None,
        model_id: str | None = None,
        decisions: dict[str, Any] | None = None,
        trace_count: int | None = None,
        notebooks: dict[str, str] | None = None,
        session_state: dict[str, Any] | None = None,
        stash: dict[str, Any] | None = None,
    ) -> None:
        if self.chat_store is None or not session_id:
            return
        with contextlib.suppress(Exception):
            self.chat_store.append_turn(
                user_id=user_id,
                session_id=session_id,
                user_message=ChatMessageRecord(
                    role="user",
                    content=user_text,
                    created_at_ms=started_at_ms,
                ),
                assistant_message=ChatMessageRecord(
                    role="assistant",
                    content=assistant_text,
                    structured_answer=structured_answer,
                    visuals=list(visuals or []),
                    model_id=model_id,
                    decisions=decisions or None,
                    trace_count=trace_count,
                    created_at_ms=int(time.time() * 1000),
                ),
                notebooks=notebooks,
                session_state=session_state,
                stash=stash,
            )

    def _save_error_chat_turn(
        self,
        *,
        wm: SharedWorkingMemory,
        user_id: str,
        session_id: str,
        user_text: str,
        err_msg: str,
        is_timeout: bool,
        started_at_ms: int,
        model_id: str | None = None,
    ) -> None:
        """Persist a chat turn on timeout/error so the session and queued background jobs stay visible."""
        if self.chat_store is None or not session_id:
            return
        assistant_text = _build_error_fallback_answer(
            wm,
            err_msg=err_msg,
            is_timeout=is_timeout,
        )
        notebooks_snapshot = _sanitize_json_safe(wm.get_notebooks())
        session_state_snapshot = _sanitize_json_safe(wm.get_session_state())
        stash_snapshot = {
            k: _sanitize_json_safe(v)
            for k, v in wm.snapshot().items()
            if not k.startswith("_")
        }
        goal_summary = build_goal_completion_summary(wm)
        decisions_payload = {"goal_completion": goal_summary} if goal_summary is not None else None
        self._save_chat_turn(
            user_id=user_id,
            session_id=session_id,
            user_text=user_text,
            assistant_text=assistant_text,
            started_at_ms=started_at_ms,
            model_id=model_id,
            decisions=decisions_payload,
            trace_count=len(wm.get_trace()),
            notebooks=notebooks_snapshot,
            session_state=session_state_snapshot,
            stash=stash_snapshot,
        )

    def _resolve_preactivated_skills(self, skill_names: list[str] | None) -> list[Skill]:
        """Look up preloaded Skill objects by name for upfront injection before model calls."""
        if not skill_names:
            return []
        wanted = {name.strip().lower() for name in skill_names if name and name.strip()}
        matched: list[Skill] = []
        for item in self._skills:
            if isinstance(item, Skill) and item.name.lower() in wanted:
                matched.append(item)
        return matched

    def _with_ingestion_notebook(self, tools: list[Any]) -> list[Any]:
        """Attach session notebook and paper-search MCP tools to ingestion workflows."""
        extra: list[Any] = []
        if self.settings.enable_notebook:
            extra.append(
                make_notebook(max_notebook_size_bytes=self.settings.notebook_max_size_bytes)
            )
        if self._paper_search_mcp_client is not None:
            extra.append(self._paper_search_mcp_client)
        return [*tools, *extra] if extra else tools

    def _build_paper_agent(
        self,
        *,
        tools: list[Any],
        working_memory: SharedWorkingMemory,
        memory_manager: MemoryManager | None = None,
        session_id: str | None = None,
        user_id: str = "anonymous",
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        sandbox: Sandbox | None = None,
        preactivated_skills: list[str] | None = None,
        max_tool_calls: int | None = None,
        max_turns: int | None = None,
        enable_todos: bool = False,
        deep_mode: bool = False,
        goal_user_prompt: str | None = None,
        goal_timeout_seconds: float | None = None,
        goal_remaining_seconds_fn: Callable[[], float] | None = None,
        on_goal_decision: Callable[[GoalCompletionDecision, bool], None] | None = None,
        on_context_budget: Callable[[dict[str, Any]], None] | None = None,
        follow_up_inbox: FollowUpInbox | None = None,
        on_follow_up_event: Callable[[dict[str, Any]], None] | None = None,
        on_follow_up_applied: Callable[[], None] | None = None,
        stash_workspace: StashWorkspace | None = None,
        model_id_override: str | None = None,
    ) -> Agent:
        """Build the unified `paper_agent` with a minimal core prompt and skill-driven workflows."""
        system_prompt = PAPER_AGENT_SYSTEM_PROMPT

        if deep_mode:
            effective_turns_note = max_turns or self.settings.deep_mode_max_turns
            system_prompt += (
                f"\n\nDeep / Long-Running Mode is ACTIVE (turn budget: {effective_turns_note} turns):\n"
                "- Crucial, understand the user intend and then store goals, plans, or checklists "
                "with `todo_write` (never in `notebook`), and update task statuses "
                "(`in_progress` -> `completed`) as you work.\n"
                "- Watch `<context_budget>` on every turn. Before context usage reaches the safety net "
                "(recommended around 70%), call `compact_context` with structured `state_entries`, "
                "`summary_notes`, and `open_items` so findings survive in ctx state, then use "
                "`read_context_state` whenever you need them back.\n"
                "- Be thorough and do not stop early; after you finish, the Decision Model checks "
                "your goal task list and will continue the loop if synchronous tasks remain open."
            )

        if stash_workspace is not None:
            system_prompt += (
                f"\n- Downloaded papers are staged in your temporary local workspace at "
                f"`{stash_workspace.papers_dir}` so full PDFs stay outside the context window. "
                "Verify each paper from its Page-1 preview first; only use `read` on a paper's "
                "`stash_full_text_path` if Page 1 looks incomplete, non-paper, or unclear."
            )

        active_skills = self._resolve_preactivated_skills(preactivated_skills)
        if active_skills:
            skill_blocks = [
                f'<active_skill name="{skill.name}">\n{skill.instructions.strip()}\n</active_skill>'
                for skill in active_skills
                if getattr(skill, "instructions", "")
            ]
            if skill_blocks:
                system_prompt = f"{system_prompt}\n\n" + "\n\n".join(skill_blocks)

        working_memory.set_system_prompt(system_prompt)

        effective_tools = list(tools)
        if stash_workspace is not None:
            existing_names = {tool_name_of(t) for t in effective_tools}
            if "read" not in existing_names:
                effective_tools.append(stash_read_tool)

        effective_memory_manager = memory_manager

        session_manager = (
            SnapshotSessionManager(
                session_id=f"{user_id}:{session_id}",
                storage=self.session_storage,
            )
            if session_id
            else None
        )

        # Always attach Strands SummarizingConversationManager so both the proactive safety net
        # and explicit `compact_context` tool calls reuse Strands SDK compaction cleanly.
        conversation_manager = SummarizingConversationManager(
            summary_ratio=0.4,
            preserve_recent_messages=self.settings.summary_preserve_recent_messages,
            proactive_compression={
                "compression_threshold": self.settings.context_compression_threshold
            },
        )

        effective_max_turns = (
            max_turns
            if max_turns is not None and max_turns > 0
            else (
                self.settings.deep_mode_max_turns
                if deep_mode
                else self.settings.orchestrator_max_turns
            )
        )

        plugins: list[Any] = []
        skills_plugin: AgentSkills | None = None
        if self._skills:
            skills_plugin = AgentSkills(skills=self._skills)
            plugins.append(skills_plugin)
        if (enable_todos or deep_mode) and self.settings.enable_todos:
            plugins.append(Todos())
        resolved_ctx_limit_fn = getattr(self.model_factory, "resolve_context_window_limit", None)
        resolved_ctx_limit = (
            int(resolved_ctx_limit_fn(model_id_override or self.settings.active_model_id))
            if callable(resolved_ctx_limit_fn)
            else int(self.settings.model_context_window_limit)
        )
        plugins.append(build_current_time_injector())
        plugins.append(
            build_context_budget_injector(
                working_memory=working_memory,
                default_context_window_limit=resolved_ctx_limit,
                max_turns=effective_max_turns,
                deep_mode=deep_mode,
                compaction_threshold=self.settings.context_compression_threshold,
                advisory_threshold=self.settings.context_compaction_advisory_threshold,
                on_budget=on_context_budget,
            )
        )
        plugins.append(
            AgentLoopTracerPlugin(
                agent_name="paper_agent",
                default_working_memory=working_memory,
            )
        )
        if any(tool_name_of(t) == "present_answer" for t in effective_tools):
            plugins.append(PresentAnswerEndTurnHook())
        if self.settings.enable_goal_completion_check and goal_user_prompt:
            goal_attempts = (
                self.settings.deep_mode_goal_max_attempts
                if deep_mode
                else self.settings.goal_completion_max_attempts
            )
            plugins.append(
                build_decision_goal_loop(
                    user_prompt=goal_user_prompt,
                    decision_service=self.decision_service,
                    working_memory=working_memory,
                    deep_mode=deep_mode,
                    max_attempts=goal_attempts,
                    timeout_seconds=(
                        goal_timeout_seconds
                        if goal_timeout_seconds is not None and goal_timeout_seconds > 0
                        else (
                            self.settings.deep_mode_request_timeout_seconds
                            if deep_mode
                            else self.settings.request_timeout_seconds
                        )
                    ),
                    remaining_seconds_fn=goal_remaining_seconds_fn,
                    min_resume_remaining_seconds=self.settings.goal_completion_min_remaining_seconds,
                    on_decision=on_goal_decision,
                )
            )

        effective_tool_quota = (
            max_tool_calls
            if max_tool_calls is not None and max_tool_calls > 0
            else self.settings.max_tool_calls_per_invocation
        )

        safety_guard = ModelInputSafetyGuardHook(
            agent_name="paper_agent",
            decision_service=self.decision_service,
            settings=self.settings,
            default_working_memory=working_memory,
        )

        agent_kwargs: dict[str, Any] = {
            "name": "paper_agent",
            "model": self.model_factory.build(
                role="orchestrator",
                thinking_level_override=thinking_level_override,
                enable_web_search=enable_web_search,
                model_id_override=model_id_override,
            ),
            "system_prompt": system_prompt,
            "tools": effective_tools,
            "storage": self.session_storage if session_manager is not None else None,
            "session_manager": session_manager,
            "memory_manager": effective_memory_manager,
            "conversation_manager": conversation_manager,
            "plugins": plugins,
            "hooks": [
                ToolQuotaHook(
                    agent_name="paper_agent",
                    max_tool_calls=effective_tool_quota,
                ),
                McpToolResultCompactorHook(),
                # A fact challenge checks its quotes against the paper text in the conversation.
                *(
                    [PaperNotesHook(working_memory=working_memory)]
                    if goal_user_prompt
                    and all(
                        tool_name_of(t) != SUBMIT_FACT_CHALLENGE_TOOL for t in effective_tools
                    )
                    else []
                ),
                *(
                    [
                        PythonReplGuardHook(
                            agent_name="paper_agent",
                            max_output_bytes=self.settings.sandbox_max_output_file_bytes,
                        )
                    ]
                    if self.settings.enable_python_repl_guard
                    else []
                ),
                *(
                    [
                        FollowUpHook(
                            inbox=follow_up_inbox,
                            safety_guard=safety_guard,
                            working_memory=working_memory,
                            on_event=on_follow_up_event,
                            on_applied=on_follow_up_applied,
                        )
                    ]
                    if follow_up_inbox is not None
                    else []
                ),
                safety_guard,
            ],
            "callback_handler": None,
        }
        if sandbox is not None:
            agent_kwargs["sandbox"] = sandbox

        external_tools = (
            list(getattr(effective_memory_manager, "tools", None) or [])
            if effective_memory_manager is not None
            else []
        )
        assert_unique_tool_names(
            effective_tools,
            external_tools=external_tools,
        )

        agent = Agent(**agent_kwargs)
        if active_skills and skills_plugin is not None:
            for skill in active_skills:
                with contextlib.suppress(Exception):
                    skills_plugin._track_activated_skill(agent, skill.name)
        initial_skills = extract_loaded_skills(agent)
        if initial_skills:
            working_memory.set_loaded_skills(initial_skills)
        if goal_user_prompt:
            register_final_answer_step(
                agent, working_memory=working_memory, max_turns=effective_max_turns
            )
        register_loop_middlewares(
            agent,
            agent_name="paper_agent",
            working_memory=working_memory,
            safety_guard=safety_guard,
        )
        return agent

    async def _run_ingestion_gate(
        self,
        wm: SharedWorkingMemory,
        *,
        source_label: str,
        text_content: str = "",
        pdf_bytes: bytes | None = None,
        image_bytes: bytes | None = None,
        image_mime_type: str | None = None,
        has_pdf_candidates: bool = False,
    ) -> IngestionGateDecision | None:
        """Fail-open wrapper around Gemini Decision 1 ingestion screening."""
        try:
            decision = await self.decision_service.gate_ingestion(
                source_label=source_label,
                text_content=text_content,
                pdf_bytes=pdf_bytes,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                has_pdf_candidates=has_pdf_candidates,
            )
        except Exception as exc:
            wm.record_trace(
                "decision_model",
                "middleware",
                "IngestionGateFallback",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None
        if decision is not None:
            wm.record_trace(
                "decision_model",
                "middleware",
                "IngestionGate",
                **decision.to_dict(),
            )
        return decision

    async def acquire_paper(
        self,
        *,
        url: str = "",
        title: str = "",
        authors: str = "",
        doi: str = "",
        notes: str = "",
        user_id: str = "anonymous",
        job_id: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Directly invoke the dedicated ``paper_download_agent`` (OpenRouter primary + fallback)."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        dl_result = await run_paper_download_agent(
            settings=self.settings,
            model_factory=self.model_factory,
            paper_store=self.paper_store,
            url=url,
            title=title,
            authors=authors,
            doi=doi,
            notes=notes,
            user_id=user_id,
            http_client=http_client,
            parent_wm=wm,
            decision_service=self.decision_service,
            fact_store=self.fact_store,
            library_overview_cache=self._library_overview_cache,
        )
        saved_papers: list[PaperMetadata] = []
        for sid in dl_result.saved_paper_ids:
            loaded = await self.paper_store.aget(str(sid))
            if loaded is not None:
                saved_papers.append(loaded.metadata)

        base_metrics: dict[str, Any] = {
            **dl_result.metrics,
            "download_agent_model": dl_result.model_used,
        }
        if dl_result.stop_reason:
            base_metrics["stop_reason"] = dl_result.stop_reason

        if saved_papers:
            primary = saved_papers[0]
            await self._post_ingest_paper_hooks(
                saved_papers,
                user_id=user_id,
                job_id=job_id,
                http_client=http_client,
                wm=wm,
                parent_trace_id=trace_id,
                trigger="acquire_paper",
            )
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_link",
                    status="ok",
                    started_at_ms=started_ms,
                    session_id=f"job:{job_id}" if job_id else "",
                    user_id=user_id,
                    job_id=job_id,
                    input_summary=title or url or doi,
                    output_summary=f"Saved paper '{primary.title}' ({primary.paper_id})",
                    metrics={
                        **base_metrics,
                        "saved_paper_ids": [p.paper_id for p in saved_papers],
                    },
                )
            )
            return IngestionResult(
                status="ingested",
                paper=primary,
                papers=saved_papers,
                resolved_url=dl_result.resolved_url,
                method=dl_result.method or "pdf",
                message=dl_result.message or f"Saved '{primary.title}'.",
                warnings=dl_result.warnings,
            )

        outcome_status: Literal["rejected", "paywalled", "failed"] = (
            "paywalled"
            if dl_result.status == "paywalled"
            else ("rejected" if dl_result.status == "rejected" else "failed")
        )
        err_detail = dl_result.message or (
            f"Download agent stopped ({dl_result.stop_reason}) without saving paper."
            if dl_result.stop_reason
            else "Paper was not saved."
        )
        self._save_trace(
            self._build_trace_record(
                wm,
                trace_id=trace_id,
                action="ingest_link",
                status="paywalled" if outcome_status == "paywalled" else ("rejected" if outcome_status == "rejected" else "error"),
                started_at_ms=started_ms,
                session_id=f"job:{job_id}" if job_id else "",
                user_id=user_id,
                job_id=job_id,
                input_summary=title or url or doi,
                output_summary=err_detail,
                error=err_detail,
                metrics=base_metrics,
            )
        )
        return IngestionResult(
            status=outcome_status,
            reason=dl_result.reason,
            paper=None,
            papers=[],
            resolved_url=dl_result.resolved_url,
            method="none",
            message=err_detail,
            warnings=dl_result.warnings,
        )

    async def crawl_paper_references(
        self,
        *,
        paper_id: str,
        depth: int = 0,
        max_refs_per_paper: int | None = None,
        user_id: str = "anonymous",
        job_id: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> ReferenceCrawlerResult:
        """Invoke the dedicated ``reference_crawler_agent`` (OpenRouter + local staging + Todos)."""
        started_ms = int(time.time() * 1000)
        t0 = time.perf_counter()
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        outcome = await run_reference_crawler_agent(
            settings=self.settings,
            model_factory=self.model_factory,
            paper_store=self.paper_store,
            paper_id=paper_id,
            depth=depth,
            max_refs_per_paper=max_refs_per_paper,
            user_id=user_id,
            http_client=http_client,
            parent_wm=wm,
            decision_service=self.decision_service,
            fact_store=self.fact_store,
            library_overview_cache=self._library_overview_cache,
        )
        discovered_preview = [
            {
                "title": str(getattr(ref, "title", "") or (ref.get("title") if isinstance(ref, dict) else ""))[:180],
                "url": str(getattr(ref, "url", "") or (ref.get("url") if isinstance(ref, dict) else ""))[:220],
                "doi": str(getattr(ref, "doi", "") or (ref.get("doi") if isinstance(ref, dict) else ""))[:80],
                "arxiv_id": str(getattr(ref, "arxiv_id", "") or (ref.get("arxiv_id") if isinstance(ref, dict) else ""))[:40],
            }
            for ref in (outcome.discovered_references or [])[:25]
        ]
        wm.record_trace(
            REFERENCE_CRAWLER_AGENT_NAME,
            "tool",
            "ReferenceCrawlDiscovered",
            seed_paper_id=paper_id,
            seed_paper_title=(outcome.paper_title or paper_id)[:140],
            depth=depth,
            discovered_count=len(outcome.discovered_references or []),
            discovered_papers=discovered_preview,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        crawl_metrics: dict[str, Any] = {
            "reference_crawler_model": outcome.model_used,
            "discovered_references_count": len(outcome.discovered_references),
            "depth": depth,
        }
        if outcome.stop_reason:
            crawl_metrics["stop_reason"] = outcome.stop_reason
        self._save_trace(
            self._build_trace_record(
                wm,
                trace_id=trace_id,
                action="crawl_references",
                status="ok" if outcome.status in {"completed", "no_references"} else "error",
                started_at_ms=started_ms,
                session_id=f"job:{job_id}" if job_id else "",
                user_id=user_id,
                job_id=job_id,
                input_summary=f"crawl_references:{paper_id} (depth={depth})",
                output_summary=outcome.message[:500],
                error=None if outcome.status in {"completed", "no_references"} else outcome.message,
                metrics=crawl_metrics,
            )
        )
        return outcome

    async def generate_image(
        self,
        *,
        prompt: str,
        style: ImageStyle = "auto",
        aspect_ratio: str = "",
        resolution: str = "",
        output_format: str = "",
        context: str = "",
        max_iterations: int | None = None,
        include_b64: bool = False,
        session_id: str = "",
        user_id: str = "anonymous",
        http_client: httpx.AsyncClient | None = None,
    ) -> ImageGenerationResponse:
        """Directly invoke the dedicated ``image_generation_agent`` (FLUX 3 + VLM critique)."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        outcome = await run_image_generation_agent(
            settings=self.settings,
            model_factory=self.model_factory,
            prompt=prompt,
            style=style,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            output_format=output_format,
            context=context,
            max_iterations=max_iterations,
            include_b64=include_b64,
            user_id=user_id,
            http_client=http_client,
            image_store=self.image_store,
            parent_wm=wm,
            decision_service=self.decision_service,
        )
        self._save_trace(
            self._build_trace_record(
                wm,
                trace_id=trace_id,
                action="generate_image",
                status="ok" if outcome.status == "generated" else "error",
                started_at_ms=started_ms,
                session_id=session_id,
                user_id=user_id,
                input_summary=prompt[:200],
                output_summary=outcome.caption or outcome.message[:200],
                error=outcome.error,
                metrics={
                    "flux_model": outcome.flux_model,
                    "critic_model": outcome.critic_model,
                    "attempts": outcome.attempts,
                    "quality_score": outcome.quality_score,
                    "total_cost_usd": outcome.total_cost_usd,
                    "style": outcome.style,
                },
            )
        )
        return outcome

    async def ingest_link(
        self,
        url: str,
        *,
        title: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Screen link with Gemini Decision 1, then send valid papers to `paper_agent`."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        try:
            cleaned_url = validate_http_url(url)

            # Fast pre-inspection + Gemini Decision 1 gatekeeper (rejects non-papers,
            # paywalls without OA copies, and prompt injections in ~200 ms before VLM).
            gate_decision: IngestionGateDecision | None = None
            pre_info: dict[str, Any] | None = None
            oa_hint_url: str | None = None
            try:
                pre_info = await inspect_url_metadata(cleaned_url, http_client=http_client)
            except Exception:
                pre_info = None

            if pre_info is not None and pre_info.get("blocked_by_challenge"):
                oa_hits = await search_open_access_pdf(
                    query=(title or str(pre_info.get("title") or "")).strip() or None,
                    doi=str(pre_info.get("doi") or "").strip() or None,
                    url=cleaned_url,
                    http_client=http_client,
                )
                if oa_hits:
                    oa_hint_url = str(oa_hits[0].get("pdf_url") or "").strip() or None
            elif pre_info is not None and not pre_info.get("is_pdf"):
                preview_blob = (
                    f"URL: {cleaned_url}\n"
                    f"Title: {pre_info.get('title') or ''}\n"
                    f"DOI: {pre_info.get('doi') or ''}\n"
                    f"Paywall signals: {pre_info.get('paywall_detected')}\n"
                    f"PDF candidates: {pre_info.get('pdf_candidates') or []}\n\n"
                    f"{pre_info.get('text_preview') or ''}"
                )
                gate_decision = await self._run_ingestion_gate(
                    wm,
                    source_label=cleaned_url,
                    text_content=preview_blob,
                    has_pdf_candidates=bool(pre_info.get("pdf_candidates")),
                )

                if gate_decision is not None and gate_decision.verdict in {
                    "reject_not_paper",
                    "reject_prompt_injection",
                }:
                    self._save_trace(
                        self._build_trace_record(
                            wm,
                            trace_id=trace_id,
                            action="ingest_link",
                            status="rejected",
                            started_at_ms=started_ms,
                            input_summary=cleaned_url,
                            output_summary=gate_decision.reason,
                            error=gate_decision.reason,
                            metrics={"decisions": {"ingestion_gate": gate_decision.to_dict()}},
                        )
                    )
                    return IngestionResult(
                        status="rejected",
                        paper=None,
                        resolved_url=cleaned_url,
                        method="none",
                        message=gate_decision.reason,
                    )

                if gate_decision is not None and gate_decision.verdict == "reject_paywalled":
                    oa_hits = await search_open_access_pdf(
                        query=str(pre_info.get("title") or "").strip() or None,
                        doi=str(pre_info.get("doi") or "").strip() or None,
                        url=cleaned_url,
                        http_client=http_client,
                    )
                    if oa_hits:
                        oa_hint_url = str(oa_hits[0].get("pdf_url") or "").strip() or None
                    else:
                        msg = f"{gate_decision.reason} No open-access PDF found on OpenAlex/PMC/arXiv."
                        self._save_trace(
                            self._build_trace_record(
                                wm,
                                trace_id=trace_id,
                                action="ingest_link",
                                status="paywalled",
                                started_at_ms=started_ms,
                                input_summary=cleaned_url,
                                output_summary=msg,
                                error=msg,
                                metrics={"decisions": {"ingestion_gate": gate_decision.to_dict()}},
                            )
                        )
                        return IngestionResult(
                            status="paywalled",
                            paper=None,
                            resolved_url=cleaned_url,
                            method="none",
                            message=msg,
                        )

            if not oa_hint_url and pre_info is not None:
                if pre_info.get("is_pdf"):
                    oa_hint_url = cleaned_url
                else:
                    pre_candidates = pre_info.get("pdf_candidates") or []
                    if pre_candidates:
                        oa_hint_url = str(pre_candidates[0]).strip() or None

            stash_workspace = await asyncio.to_thread(
                prepare_stash_workspace,
                self.settings,
                session_id=f"ingest-link-{trace_id}",
            )
            if self.settings.enable_download_agent:
                try:
                    dl_result = await run_paper_download_agent(
                        settings=self.settings,
                        model_factory=self.model_factory,
                        paper_store=self.paper_store,
                        url=cleaned_url,
                        title=title or str((pre_info or {}).get("title") or ""),
                        doi=str((pre_info or {}).get("doi") or ""),
                        oa_hint_url=oa_hint_url,
                        user_id=user_id,
                        http_client=http_client,
                        stash_workspace=stash_workspace,
                        parent_wm=wm,
                        decision_service=self.decision_service,
                        fact_store=self.fact_store,
                        library_overview_cache=self._library_overview_cache,
                    )
                finally:
                    await stash_workspace.flush_and_cleanup()
                message = dl_result.message
                metrics_summary: dict[str, Any] = {
                    "download_agent_model": dl_result.model_used,
                    **dl_result.metrics,
                }
                if dl_result.stop_reason:
                    metrics_summary["stop_reason"] = dl_result.stop_reason
                if gate_decision is not None:
                    metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}
            else:
                tools = self._with_ingestion_notebook(
                    build_ingestion_tools(
                        self.paper_store,
                        original_url=cleaned_url,
                        http_client=http_client,
                        added_by_user_id=user_id,
                        stash_workspace=stash_workspace,
                    )
                )
                agent = self._build_paper_agent(
                    tools=tools,
                    working_memory=wm,
                    preactivated_skills=["paper-ingestion"],
                    max_tool_calls=self.settings.ingestion_max_tool_calls,
                    enable_todos=True,
                    stash_workspace=stash_workspace,
                )

                prompt = f"Evaluate and ingest this URL if it is a valid research paper: {cleaned_url}"
                if title:
                    prompt += f"\nOptional title hint: {title}"
                if oa_hint_url:
                    prompt += f"\nOpen-access PDF candidate discovered: {oa_hint_url}"

                limits: Limits = {
                    "turns": self.settings.ingestion_max_turns,
                    "total_tokens": self.settings.ingestion_max_total_tokens,
                }
                try:
                    result = await asyncio.wait_for(
                        agent.invoke_async(
                            prompt,
                            invocation_state={WORKING_MEMORY_STATE_KEY: wm, "url": cleaned_url},
                            limits=limits,
                        ),
                        timeout=self.settings.ingestion_request_timeout_seconds,
                    )
                finally:
                    await stash_workspace.flush_and_cleanup(agent)
                message = str(result).strip()
                metrics_summary = _extract_compact_metrics(result)
                if gate_decision is not None:
                    metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}

            saved_id = wm.get("saved_paper_id")
            if saved_id:
                doc = await self.paper_store.aget(str(saved_id))
                if doc is not None:
                    await self._post_ingest_paper_hooks(
                        [doc.metadata],
                        user_id=user_id,
                        http_client=http_client,
                        wm=wm,
                        parent_trace_id=trace_id,
                        trigger="ingest_link",
                    )
                    self._save_trace(
                        self._build_trace_record(
                            wm,
                            trace_id=trace_id,
                            action="ingest_link",
                            status="ok",
                            started_at_ms=started_ms,
                            input_summary=cleaned_url,
                            output_summary=f"Saved paper '{doc.metadata.title}' ({doc.metadata.paper_id})",
                            metrics=metrics_summary,
                        )
                    )
                    logger.info(
                        "invocation_done action=ingest_link trace_id=%s status=ingested saved=1 stop_reason=%s duration_ms=%d",
                        trace_id,
                        metrics_summary.get("stop_reason") or "end_turn",
                        int(time.time() * 1000) - started_ms,
                    )
                    return IngestionResult(
                        status="ingested",
                        paper=doc.metadata,
                        resolved_url=wm.get("resolved_url") or cleaned_url,
                        method=str(wm.get("ingest_method") or "pdf"),
                        message=message or "Paper verified and saved to DynamoDBStorage.",
                        warnings=list(wm.get("indexing_warnings") or []),
                    )

            outcome_status, outcome_reason, message = _explain_uncommitted(wm, message, metrics_summary)
            trace_status: Literal["rejected", "paywalled", "error"] = (
                "paywalled"
                if outcome_status == "paywalled"
                else ("rejected" if outcome_status == "rejected" else "error")
            )
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_link",
                    status=trace_status,
                    started_at_ms=started_ms,
                    input_summary=cleaned_url,
                    output_summary=message,
                    error=message or "Paper was not saved.",
                    metrics=metrics_summary,
                )
            )
            logger.info(
                "invocation_done action=ingest_link trace_id=%s status=%s saved=0 stop_reason=%s duration_ms=%d",
                trace_id,
                outcome_status,
                metrics_summary.get("stop_reason") or "unknown",
                int(time.time() * 1000) - started_ms,
            )
            return IngestionResult(
                status=outcome_status,
                reason=outcome_reason,
                paper=None,
                resolved_url=cleaned_url,
                method="none",
                message=message or "Paper was not saved.",
            )
        except Exception as exc:
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_link",
                    status="error",
                    started_at_ms=started_ms,
                    input_summary=url,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

    async def ingest_s3(
        self,
        *,
        s3_key: str,
        filename: str,
        content_type: str | None = None,
        title: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Read a browser-uploaded file from S3 staging, evaluate via `paper_agent`, and clean up staging."""
        if not self.paper_store.supports_staged_s3_upload:
            raise ValueError("S3 staged ingestion requires PAPERS_S3_BUCKET to be configured.")
        try:
            raw_bytes = await asyncio.to_thread(self.paper_store.get_staged_bytes, s3_key)
            return await self.ingest_upload(
                raw_bytes,
                filename=filename,
                content_type=content_type,
                title=title,
                user_id=user_id,
                http_client=http_client,
            )
        finally:
            await asyncio.to_thread(self.paper_store.delete_staged_object, s3_key)

    async def ingest_upload(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        content_type: str | None = None,
        title: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Screen uploaded PDF/image/text with Decision 1, then send raw bytes directly to `paper_agent`."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        try:
            doc = await asyncio.to_thread(
                parse_paper_bytes,
                raw_bytes,
                filename=filename,
                source_type="upload",
                source_ref=filename,
                content_type=content_type,
                title_override=title,
            )

            is_pdf = doc.metadata.has_raw_pdf
            is_image = doc.metadata.has_raw_image
            gate_decision = await self._run_ingestion_gate(
                wm,
                source_label=filename,
                pdf_bytes=raw_bytes if is_pdf else None,
                image_bytes=raw_bytes if is_image else None,
                image_mime_type=doc.metadata.content_type if is_image else None,
                text_content="" if (is_pdf or is_image) else doc.full_text,
            )
            if gate_decision is not None and gate_decision.verdict in {
                "reject_not_paper",
                "reject_prompt_injection",
            }:
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_upload",
                        status="rejected",
                        started_at_ms=started_ms,
                        input_summary=filename,
                        output_summary=gate_decision.reason,
                        error=gate_decision.reason,
                        metrics={"decisions": {"ingestion_gate": gate_decision.to_dict()}},
                    )
                )
                return IngestionResult(
                    status="rejected",
                    paper=None,
                    resolved_url=None,
                    method="none",
                    message=gate_decision.reason,
                )

            is_reading_list = (
                not is_pdf
                and not is_image
                and is_reading_list_document(
                    doc.full_text, filename=filename, content_type=content_type
                )[0]
            )
            enable_multi_paper = is_image or is_reading_list

            stash_workspace: StashWorkspace | None = (
                await asyncio.to_thread(
                    prepare_stash_workspace,
                    self.settings,
                    session_id=f"ingest-upload-{trace_id}",
                )
                if enable_multi_paper
                else None
            )
            tools = self._with_ingestion_notebook(
                build_ingestion_tools(
                    self.paper_store,
                    staged_doc=doc,
                    staged_raw=raw_bytes,
                    staged_filename=filename,
                    allow_url_tools=enable_multi_paper and not self.settings.enable_download_agent,
                    http_client=http_client,
                    added_by_user_id=user_id,
                    stash_workspace=stash_workspace,
                )
            )
            if enable_multi_paper and self.settings.enable_download_agent:
                tools = [
                    *tools,
                    build_acquire_paper_tool(
                        settings=self.settings,
                        model_factory=self.model_factory,
                        paper_store=self.paper_store,
                        stash_workspace=stash_workspace,
                        http_client=http_client,
                        added_by_user_id=user_id,
                        decision_service=self.decision_service,
                    ),
                    build_enqueue_paper_downloads_tool(
                        settings=self.settings,
                        model_factory=self.model_factory,
                        paper_store=self.paper_store,
                        batch_job_store=self.batch_job_store,
                        get_sqs_client=self._get_sqs_client,
                        track_background_task=self._track_background_task,
                        http_client=http_client,
                        added_by_user_id=user_id,
                        decision_service=self.decision_service,
                        default_source_label=filename or "Uploaded paper batch",
                    ),
                ]
            agent = self._build_paper_agent(
                tools=tools,
                working_memory=wm,
                enable_web_search=self.settings.enable_web_search if enable_multi_paper else False,
                preactivated_skills=["paper-ingestion"],
                max_tool_calls=self.settings.ingestion_max_tool_calls if enable_multi_paper else None,
                enable_todos=enable_multi_paper,
                stash_workspace=stash_workspace,
            )

            prompt_input: Any
            if is_pdf:
                if self.model_factory.supports_inline_pdf_blocks():
                    if len(raw_bytes) > MAX_VLM_PDF_BYTES:
                        raise ValueError(
                            f"PDF size ({len(raw_bytes)} bytes) exceeds the 50 MB inline Gemini limit."
                        )
                    safe_name = (
                        re.sub(r"[^A-Za-z0-9_-]", "_", doc.metadata.title)[:48]
                        or doc.metadata.paper_id
                    )
                    prompt_input = [
                        {
                            "text": (
                                f"Evaluate this uploaded PDF (filename: {filename}, "
                                f"size: {len(raw_bytes)} bytes) using your `paper-ingestion` skill."
                            )
                        },
                        {
                            "document": {
                                "format": "pdf",
                                "name": safe_name,
                                "source": {"bytes": raw_bytes},
                            }
                        },
                    ]
                else:
                    excerpt = doc.full_text[:90000]
                    prompt_input = (
                        f"Evaluate this uploaded PDF (filename: {filename}, "
                        f"pages: {doc.metadata.page_count}, size: {len(raw_bytes)} bytes) "
                        "using your `paper-ingestion` skill. If it is a valid research/technical "
                        "paper, call `save_paper` with its title, authors, journal, publication_year, "
                        "summary, key_findings, topics, study_type, sample_size, main_approach, and "
                        f"limitations.\n\n{excerpt}"
                    )
            elif is_image:
                img_fmt = "png" if doc.metadata.content_type == "image/png" else "jpeg"
                kind_hint = (
                    f" (Gemini Decision 1 classification: {gate_decision.image_kind})"
                    if gate_decision and gate_decision.image_kind
                    else ""
                )
                prompt_input = [
                    {
                        "text": (
                            f"Evaluate this uploaded image (filename: {filename}, format: {img_fmt}, "
                            f"size: {len(raw_bytes)} bytes){kind_hint} using your `paper-ingestion` skill."
                        )
                    },
                    {
                        "image": {
                            "format": img_fmt,
                            "source": {"bytes": raw_bytes},
                        }
                    },
                ]
            elif is_reading_list:
                excerpt = doc.full_text[:120000]
                prompt_input = (
                    f"Evaluate this uploaded reading list (filename: {filename}) using your "
                    "`paper-ingestion` skill. Do NOT reject it for being a reading list — "
                    "extract all distinct research papers and queue them via "
                    "`enqueue_paper_downloads` (or `acquire_paper` if there is only 1 paper).\n\n"
                    f"{excerpt}"
                )
            else:
                excerpt = doc.full_text[:48000]
                prompt_input = (
                    f"Evaluate this uploaded file (filename: {filename}). If it is a valid "
                    "research/technical paper, call `save_paper` with its metadata and summary; "
                    f"otherwise explain why it was rejected.\n\n{excerpt}"
                )

            limits: Limits = {
                "turns": self.settings.ingestion_max_turns if enable_multi_paper else 4,
                "total_tokens": (
                    self.settings.ingestion_max_total_tokens
                    if enable_multi_paper
                    else self.settings.max_total_tokens
                ),
            }
            try:
                result = await asyncio.wait_for(
                    agent.invoke_async(
                        prompt_input,
                        invocation_state={WORKING_MEMORY_STATE_KEY: wm, "filename": filename},
                        limits=limits,
                    ),
                    timeout=(
                        self.settings.ingestion_request_timeout_seconds
                        if enable_multi_paper
                        else self.settings.request_timeout_seconds
                    ),
                )
            finally:
                if stash_workspace is not None:
                    await stash_workspace.flush_and_cleanup(agent)
            message = str(result).strip()
            metrics_summary = _extract_compact_metrics(result)
            if gate_decision is not None:
                metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}

            saved_ids = list(wm.get("saved_paper_ids") or [])
            last_saved_id = wm.get("saved_paper_id")
            if last_saved_id and str(last_saved_id) not in saved_ids:
                saved_ids.append(str(last_saved_id))

            enqueued_jobs = [
                j for j in (wm.get("enqueued_batch_jobs") or []) if isinstance(j, dict)
            ]
            primary_batch_job = enqueued_jobs[-1] if enqueued_jobs else None

            saved_papers: list[PaperMetadata] = []
            for sid in saved_ids:
                loaded = await self.paper_store.aget(str(sid))
                if loaded is not None:
                    saved_papers.append(loaded.metadata)
            if saved_papers and primary_batch_job is None:
                primary = saved_papers[0]
                summary_text = (
                    f"Saved {len(saved_papers)} papers: "
                    + ", ".join(f"'{p.title}' ({p.paper_id})" for p in saved_papers)
                    if len(saved_papers) > 1
                    else f"Saved paper '{primary.title}' ({primary.paper_id})"
                )
                await self._post_ingest_paper_hooks(
                    saved_papers,
                    user_id=user_id,
                    http_client=http_client,
                    wm=wm,
                    parent_trace_id=trace_id,
                    trigger="ingest_upload",
                )
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_upload",
                        status="ok",
                        started_at_ms=started_ms,
                        input_summary=filename,
                        output_summary=summary_text,
                        metrics=metrics_summary,
                    )
                )
                return IngestionResult(
                    status="ingested",
                    paper=primary,
                    papers=saved_papers,
                    resolved_url=None,
                    method="image" if is_image else "upload",
                    message=message or summary_text,
                    warnings=list(wm.get("indexing_warnings") or []),
                )
            if primary_batch_job is not None:
                total_items = int(primary_batch_job.get("total_items") or 0)
                queued_cnt = int(primary_batch_job.get("queued_count") or 0)
                dup_cnt = int(primary_batch_job.get("duplicate_count") or 0)
                summary_text = (
                    f"Queued {queued_cnt} of {total_items} paper(s) for background download via "
                    f"paper_download_agent (job {primary_batch_job.get('job_id', '')}, "
                    f"{dup_cnt} already in library)."
                )
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_upload",
                        status="ok",
                        started_at_ms=started_ms,
                        input_summary=filename,
                        output_summary=summary_text,
                        metrics=metrics_summary,
                    )
                )
                return IngestionResult(
                    status="queued" if queued_cnt > 0 or not saved_papers else "ingested",
                    paper=saved_papers[0] if saved_papers else None,
                    papers=saved_papers,
                    batch_job=primary_batch_job,
                    resolved_url=None,
                    method="batch_queue",
                    message=message or summary_text,
                    warnings=list(wm.get("indexing_warnings") or []),
                )

            outcome_status, outcome_reason, message = _explain_uncommitted(wm, message, metrics_summary)
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="rejected" if outcome_status == "rejected" else "error",
                    started_at_ms=started_ms,
                    input_summary=filename,
                    output_summary=message,
                    error=message or "Uploaded file was not saved.",
                    metrics=metrics_summary,
                )
            )
            return IngestionResult(
                status=outcome_status,
                reason=outcome_reason,
                paper=None,
                resolved_url=None,
                method="none",
                message=message or "Uploaded file was not saved.",
            )
        except Exception as exc:
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="error",
                    started_at_ms=started_ms,
                    input_summary=filename,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

    @staticmethod
    async def _iter_agent_with_progress(
        stream: AsyncIterator[dict[str, Any]],
        progress_queue: asyncio.Queue[dict[str, Any]],
    ) -> AsyncIterator[tuple[Literal["agent", "progress"], Any]]:
        """Multiplex Strands stream_async events with real-time storage/indexing progress events.

        Runs ``stream`` inside a single producer task so Python contextvars (such as
        OpenTelemetry spans created inside Strands) attach and detach in the same task.
        """
        merged: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def _pump_agent() -> None:
            try:
                async for item in stream:
                    await merged.put(("agent", item))
            except BaseException as exc:
                await merged.put(("error", exc))
            else:
                await merged.put(("end", None))

        async def _pump_progress() -> None:
            while True:
                ev = await progress_queue.get()
                await merged.put(("progress", ev))

        agent_task = asyncio.create_task(_pump_agent())
        progress_task = asyncio.create_task(_pump_progress())
        try:
            while True:
                kind, payload = await merged.get()
                if kind == "end":
                    break
                if kind == "error":
                    raise payload
                if kind == "agent":
                    yield ("agent", payload)
                elif kind == "progress":
                    yield ("progress", payload)
            while not progress_queue.empty():
                yield ("progress", progress_queue.get_nowait())
        finally:
            progress_task.cancel()
            if not agent_task.done():
                agent_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await progress_task
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await agent_task

    @staticmethod
    def _format_size_label(num_bytes: int) -> str:
        if num_bytes >= 1024 * 1024:
            return f"{num_bytes / (1024 * 1024):.1f} MB"
        if num_bytes >= 1024:
            return f"{num_bytes / 1024:.0f} KB"
        return f"{num_bytes} B"

    async def _stream_ingestion_agent(
        self,
        *,
        agent: Agent,
        prompt_input: Any,
        invocation_state: dict[str, Any],
        limits: Limits,
        wm: SharedWorkingMemory,
        progress_queue: asyncio.Queue[dict[str, Any]],
        deadline: float,
        cancel_signal: threading.Event,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live thinking, tool calls, indexing sub-steps, and saved papers from an ingestion agent."""
        tool_names_by_id: dict[str, str] = {}
        started_tool_ids: set[str] = set()
        emitted_saved_ids: set[str] = set()
        emitted_warnings: set[str] = set()
        seen_reasoning_via_top_level = False
        cycle_num = 0
        final_result: Any = None

        raw_stream = agent.stream_async(
            prompt_input,
            invocation_state=invocation_state,
            cancel_signal=cancel_signal,
            limits=limits,
        )
        async for source, ev in self._iter_agent_with_progress(raw_stream, progress_queue):
            if time.monotonic() > deadline:
                cancel_signal.set()
                raise TimeoutError("Paper ingestion timed out.")

            if source == "progress":
                yield ev
                continue

            if not isinstance(ev, dict):
                continue

            if ev.get("start_event_loop"):
                cycle_num += 1
                yield {
                    "type": "thinking",
                    "cycle": cycle_num,
                    "message": (
                        "Examining document content & metadata..."
                        if cycle_num == 1
                        else "Verifying & saving extracted paper details..."
                    ),
                    "timestamp_ms": int(time.time() * 1000),
                }

            top_reasoning = ev.get("reasoningText")
            if isinstance(top_reasoning, str) and top_reasoning:
                seen_reasoning_via_top_level = True
                yield {
                    "type": "thinking_delta",
                    "delta": top_reasoning,
                    "timestamp_ms": int(time.time() * 1000),
                }

            raw_ev = ev.get("event")
            if isinstance(raw_ev, dict):
                cb_start = raw_ev.get("contentBlockStart")
                if isinstance(cb_start, dict):
                    tool_use = cb_start.get("start", {}).get("toolUse")
                    if isinstance(tool_use, dict):
                        tu_id = str(tool_use.get("toolUseId") or uuid.uuid4().hex[:8])
                        tu_name = str(tool_use.get("name") or "tool")
                        tool_names_by_id[tu_id] = tu_name
                        if tu_id not in started_tool_ids:
                            started_tool_ids.add(tu_id)
                            yield {
                                "type": "tool_start",
                                "tool_use_id": tu_id,
                                "tool_name": tu_name,
                                "label": self._friendly_tool_label(tu_name),
                                "timestamp_ms": int(time.time() * 1000),
                            }
                            if tu_name == "save_paper":
                                yield {
                                    "type": "stage",
                                    "stage": "saving",
                                    "progress": 72,
                                    "message": "Saving & indexing paper in Knowledge Base...",
                                    "timestamp_ms": int(time.time() * 1000),
                                }

                if not seen_reasoning_via_top_level:
                    cb_delta = raw_ev.get("contentBlockDelta")
                    if isinstance(cb_delta, dict):
                        rc = cb_delta.get("delta", {}).get("reasoningContent")
                        if isinstance(rc, dict):
                            r_text = rc.get("text") or (
                                rc.get("reasoningText", {}).get("text")
                                if isinstance(rc.get("reasoningText"), dict)
                                else ""
                            )
                            if isinstance(r_text, str) and r_text:
                                yield {
                                    "type": "thinking_delta",
                                    "delta": r_text,
                                    "timestamp_ms": int(time.time() * 1000),
                                }

            msg = ev.get("message")
            if isinstance(msg, dict):
                role = msg.get("role")
                blocks = msg.get("content", [])
                if role == "assistant" and isinstance(blocks, list):
                    for block in blocks:
                        if isinstance(block, dict) and "toolUse" in block:
                            tu = block["toolUse"]
                            tu_id = str(tu.get("toolUseId") or "")
                            tu_name = str(tu.get("name") or tool_names_by_id.get(tu_id, "tool"))
                            tool_names_by_id[tu_id] = tu_name
                            tu_input = tu.get("input")
                            detail = self._friendly_tool_input(tu_name, tu_input)
                            if tu_name == "todo_write" and isinstance(tu_input, dict):
                                normalized_todos = _normalize_todos(tu_input.get("todos"))
                                wm.put("ingestion_todos", normalized_todos, author="paper_agent")
                                yield {
                                    "type": "todos",
                                    "todos": normalized_todos,
                                    "timestamp_ms": int(time.time() * 1000),
                                }
                            if tu_id and tu_id not in started_tool_ids:
                                started_tool_ids.add(tu_id)
                                yield {
                                    "type": "tool_start",
                                    "tool_use_id": tu_id,
                                    "tool_name": tu_name,
                                    "label": self._friendly_tool_label(tu_name),
                                    "detail": detail,
                                    "timestamp_ms": int(time.time() * 1000),
                                }
                                if tu_name == "save_paper":
                                    yield {
                                        "type": "stage",
                                        "stage": "saving",
                                        "progress": 74,
                                        "message": detail or "Saving & indexing paper...",
                                        "timestamp_ms": int(time.time() * 1000),
                                    }
                            elif detail:
                                yield {
                                    "type": "tool_update",
                                    "tool_use_id": tu_id,
                                    "tool_name": tu_name,
                                    "detail": detail,
                                    "timestamp_ms": int(time.time() * 1000),
                                }
                elif role == "user" and isinstance(blocks, list):
                    for block in blocks:
                        if isinstance(block, dict) and "toolResult" in block:
                            tr = block["toolResult"]
                            tu_id = str(tr.get("toolUseId") or "")
                            tu_name = tool_names_by_id.get(tu_id, "tool")
                            status = str(tr.get("status") or "success")
                            yield {
                                "type": "tool_end",
                                "tool_use_id": tu_id,
                                "tool_name": tu_name,
                                "status": "error" if status == "error" else "ok",
                                "timestamp_ms": int(time.time() * 1000),
                            }
                    for warn in list(wm.get("indexing_warnings") or []):
                        if warn not in emitted_warnings:
                            emitted_warnings.add(warn)
                            yield {
                                "type": "warning",
                                "message": warn,
                                "timestamp_ms": int(time.time() * 1000),
                            }
                    for sid in list(wm.get("saved_paper_ids") or []):
                        sid_str = str(sid)
                        if sid_str and sid_str not in emitted_saved_ids:
                            loaded = await self.paper_store.aget(sid_str)
                            if loaded is not None:
                                emitted_saved_ids.add(sid_str)
                                yield {
                                    "type": "paper_saved",
                                    "paper": sanitize_paper_for_user(loaded.metadata, None)
                                    .model_copy(update={"added_by_me": True})
                                    .model_dump(),
                                    "count": len(emitted_saved_ids),
                                    "timestamp_ms": int(time.time() * 1000),
                                }

            if "result" in ev:
                final_result = ev["result"]

        # Store final_result on working memory so caller can read message + metrics cleanly
        wm.put("_stream_final_result", final_result, author="orchestrator")

    async def ingest_s3_stream(
        self,
        *,
        s3_key: str,
        filename: str,
        content_type: str | None = None,
        title: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live ingestion progress while reading from S3 staging, analyzing, and saving."""
        if not self.paper_store.supports_staged_s3_upload:
            yield {
                "type": "error",
                "status": "failed",
                "error": "S3 staged ingestion requires PAPERS_S3_BUCKET to be configured.",
                "timestamp_ms": int(time.time() * 1000),
            }
            return
        yield {
            "type": "stage",
            "stage": "downloading_staged",
            "progress": 28,
            "message": f"Loading '{filename}' from S3 staging...",
            "timestamp_ms": int(time.time() * 1000),
        }
        try:
            raw_bytes = await asyncio.to_thread(self.paper_store.get_staged_bytes, s3_key)
            async for ev in self.ingest_upload_stream(
                raw_bytes,
                filename=filename,
                content_type=content_type,
                title=title,
                user_id=user_id,
                http_client=http_client,
            ):
                yield ev
        except Exception as exc:
            yield {
                "type": "error",
                "status": "failed",
                "error": f"S3 upload ingestion failed ({type(exc).__name__}): {exc}",
                "timestamp_ms": int(time.time() * 1000),
            }
        finally:
            await asyncio.to_thread(self.paper_store.delete_staged_object, s3_key)

    async def ingest_upload_stream(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        content_type: str | None = None,
        title: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live progress stages, gatekeeper verdicts, VLM activity, and indexing status for an upload."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = threading.Event()
        deadline = time.monotonic() + self.settings.request_timeout_seconds
        progress_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def _on_progress(stage: str, message: str, progress: int | None = None) -> None:
            progress_queue.put_nowait(
                {
                    "type": "stage",
                    "stage": stage,
                    "progress": progress,
                    "message": message,
                    "timestamp_ms": int(time.time() * 1000),
                }
            )

        try:
            size_label = self._format_size_label(len(raw_bytes))
            yield {
                "type": "stage",
                "stage": "parsing",
                "progress": 32,
                "message": f"Parsing {filename} ({size_label})...",
                "timestamp_ms": int(time.time() * 1000),
            }
            doc = await asyncio.to_thread(
                parse_paper_bytes,
                raw_bytes,
                filename=filename,
                source_type="upload",
                source_ref=filename,
                content_type=content_type,
                title_override=title,
            )

            is_pdf = doc.metadata.has_raw_pdf
            is_image = doc.metadata.has_raw_image
            if is_image:
                kind_summary = f"Detected {doc.metadata.content_type.split('/')[-1].upper()} image ({size_label})"
            elif is_pdf:
                kind_summary = f"Parsed {doc.metadata.page_count}-page PDF ({size_label})"
            else:
                kind_summary = f"Parsed text document ({doc.metadata.char_count:,} chars)"

            yield {
                "type": "stage",
                "stage": "screening",
                "progress": 42,
                "message": "Screening file with Decision Model gatekeeper...",
                "detail": kind_summary,
                "timestamp_ms": int(time.time() * 1000),
            }

            gate_decision = await self._run_ingestion_gate(
                wm,
                source_label=filename,
                pdf_bytes=raw_bytes if is_pdf else None,
                image_bytes=raw_bytes if is_image else None,
                image_mime_type=doc.metadata.content_type if is_image else None,
                text_content="" if (is_pdf or is_image) else doc.full_text,
            )
            if gate_decision is not None:
                yield {
                    "type": "gate_result",
                    "verdict": gate_decision.verdict,
                    "image_kind": gate_decision.image_kind,
                    "reason": gate_decision.reason,
                    "latency_ms": gate_decision.latency_ms,
                    "timestamp_ms": int(time.time() * 1000),
                }

            if gate_decision is not None and gate_decision.verdict in {
                "reject_not_paper",
                "reject_prompt_injection",
            }:
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_upload",
                        status="rejected",
                        started_at_ms=started_ms,
                        input_summary=filename,
                        output_summary=gate_decision.reason,
                        error=gate_decision.reason,
                        metrics={"decisions": {"ingestion_gate": gate_decision.to_dict()}},
                    )
                )
                yield {
                    "type": "done",
                    "status": "rejected",
                    "paper": None,
                    "papers": [],
                    "resolved_url": None,
                    "method": "none",
                    "message": gate_decision.reason,
                    "warnings": [],
                    "duration_ms": int(time.time() * 1000) - started_ms,
                    "timestamp_ms": int(time.time() * 1000),
                }
                return

            is_reading_list = (
                not is_pdf
                and not is_image
                and is_reading_list_document(
                    doc.full_text, filename=filename, content_type=content_type
                )[0]
            )
            enable_multi_paper = is_image or is_reading_list

            stash_workspace: StashWorkspace | None = (
                await asyncio.to_thread(
                    prepare_stash_workspace,
                    self.settings,
                    session_id=f"ingest-upload-{trace_id}",
                )
                if enable_multi_paper
                else None
            )
            tools = self._with_ingestion_notebook(
                build_ingestion_tools(
                    self.paper_store,
                    staged_doc=doc,
                    staged_raw=raw_bytes,
                    staged_filename=filename,
                    allow_url_tools=enable_multi_paper and not self.settings.enable_download_agent,
                    http_client=http_client,
                    on_progress=_on_progress,
                    added_by_user_id=user_id,
                    stash_workspace=stash_workspace,
                )
            )
            if enable_multi_paper and self.settings.enable_download_agent:
                tools = [
                    *tools,
                    build_acquire_paper_tool(
                        settings=self.settings,
                        model_factory=self.model_factory,
                        paper_store=self.paper_store,
                        stash_workspace=stash_workspace,
                        http_client=http_client,
                        on_progress=_on_progress,
                        added_by_user_id=user_id,
                        decision_service=self.decision_service,
                    ),
                    build_enqueue_paper_downloads_tool(
                        settings=self.settings,
                        model_factory=self.model_factory,
                        paper_store=self.paper_store,
                        batch_job_store=self.batch_job_store,
                        get_sqs_client=self._get_sqs_client,
                        track_background_task=self._track_background_task,
                        http_client=http_client,
                        added_by_user_id=user_id,
                        decision_service=self.decision_service,
                        default_source_label=filename or "Uploaded paper batch",
                    ),
                ]
            agent = self._build_paper_agent(
                tools=tools,
                working_memory=wm,
                enable_web_search=self.settings.enable_web_search if enable_multi_paper else False,
                preactivated_skills=["paper-ingestion"],
                max_tool_calls=self.settings.ingestion_max_tool_calls if enable_multi_paper else None,
                enable_todos=enable_multi_paper,
                stash_workspace=stash_workspace,
            )

            prompt_input: Any
            if is_pdf:
                if self.model_factory.supports_inline_pdf_blocks():
                    if len(raw_bytes) > MAX_VLM_PDF_BYTES:
                        raise ValueError(
                            f"PDF size ({len(raw_bytes)} bytes) exceeds the 50 MB inline Gemini limit."
                        )
                    safe_name = (
                        re.sub(r"[^A-Za-z0-9_-]", "_", doc.metadata.title)[:48]
                        or doc.metadata.paper_id
                    )
                    prompt_input = [
                        {
                            "text": (
                                f"Evaluate this uploaded PDF (filename: {filename}, "
                                f"size: {len(raw_bytes)} bytes) using your `paper-ingestion` skill."
                            )
                        },
                        {
                            "document": {
                                "format": "pdf",
                                "name": safe_name,
                                "source": {"bytes": raw_bytes},
                            }
                        },
                    ]
                else:
                    excerpt = doc.full_text[:90000]
                    prompt_input = (
                        f"Evaluate this uploaded PDF (filename: {filename}, "
                        f"pages: {doc.metadata.page_count}, size: {len(raw_bytes)} bytes) "
                        "using your `paper-ingestion` skill. If it is a valid research/technical "
                        "paper, call `save_paper` with its title, authors, journal, publication_year, "
                        "summary, key_findings, topics, study_type, sample_size, main_approach, and "
                        f"limitations.\n\n{excerpt}"
                    )
            elif is_image:
                img_fmt = "png" if doc.metadata.content_type == "image/png" else "jpeg"
                kind_hint = (
                    f" (Gemini Decision 1 classification: {gate_decision.image_kind})"
                    if gate_decision and gate_decision.image_kind
                    else ""
                )
                prompt_input = [
                    {
                        "text": (
                            f"Evaluate this uploaded image (filename: {filename}, format: {img_fmt}, "
                            f"size: {len(raw_bytes)} bytes){kind_hint} using your `paper-ingestion` skill."
                        )
                    },
                    {
                        "image": {
                            "format": img_fmt,
                            "source": {"bytes": raw_bytes},
                        }
                    },
                ]
            elif is_reading_list:
                excerpt = doc.full_text[:120000]
                prompt_input = (
                    f"Evaluate this uploaded reading list (filename: {filename}) using your "
                    "`paper-ingestion` skill. Do NOT reject it for being a reading list — "
                    "extract all distinct research papers and queue them via "
                    "`enqueue_paper_downloads` (or `acquire_paper` if there is only 1 paper).\n\n"
                    f"{excerpt}"
                )
            else:
                excerpt = doc.full_text[:48000]
                prompt_input = (
                    f"Evaluate this uploaded file (filename: {filename}). If it is a valid "
                    "research/technical paper, call `save_paper` with its metadata and summary; "
                    f"otherwise explain why it was rejected.\n\n{excerpt}"
                )

            yield {
                "type": "stage",
                "stage": "analyzing",
                "progress": 52,
                "message": (
                    "Analyzing image & resolving full paper with VLM agent..."
                    if is_image
                    else (
                        "Resolving reading list papers with download agent..."
                        if is_reading_list
                        else ("Reading full PDF with VLM agent..." if is_pdf else "Analyzing document with VLM agent...")
                    )
                ),
                "timestamp_ms": int(time.time() * 1000),
            }

            limits: Limits = {
                "turns": self.settings.ingestion_max_turns if enable_multi_paper else 4,
                "total_tokens": (
                    self.settings.ingestion_max_total_tokens
                    if enable_multi_paper
                    else self.settings.max_total_tokens
                ),
            }
            effective_deadline = (
                time.monotonic() + self.settings.ingestion_request_timeout_seconds
                if enable_multi_paper
                else deadline
            )
            try:
                async for ev in self._stream_ingestion_agent(
                    agent=agent,
                    prompt_input=prompt_input,
                    invocation_state={WORKING_MEMORY_STATE_KEY: wm, "filename": filename},
                    limits=limits,
                    wm=wm,
                    progress_queue=progress_queue,
                    deadline=effective_deadline,
                    cancel_signal=signal,
                ):
                    yield ev
            finally:
                if stash_workspace is not None:
                    await stash_workspace.flush_and_cleanup(agent)

            final_result = wm.get("_stream_final_result")
            message = str(final_result).strip() if final_result is not None else ""
            stop_reason = str(getattr(final_result, "stop_reason", "") or "") or None
            metrics_summary = _extract_compact_metrics(final_result)
            if stop_reason:
                metrics_summary["stop_reason"] = stop_reason
            if gate_decision is not None:
                metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}

            saved_ids = list(wm.get("saved_paper_ids") or [])
            last_saved_id = wm.get("saved_paper_id")
            if last_saved_id and str(last_saved_id) not in saved_ids:
                saved_ids.append(str(last_saved_id))

            saved_papers: list[PaperMetadata] = []
            for sid in saved_ids:
                loaded = await self.paper_store.aget(str(sid))
                if loaded is not None:
                    saved_papers.append(loaded.metadata)

            warnings = list(wm.get("indexing_warnings") or [])
            todos_snapshot = list(wm.get("ingestion_todos") or [])
            partial_warning = _build_partial_stop_warning(
                stop_reason=stop_reason,
                todos=todos_snapshot,
                saved_count=len(saved_papers),
            )
            if partial_warning and partial_warning not in warnings:
                warnings.append(partial_warning)
                yield {
                    "type": "warning",
                    "message": partial_warning,
                    "timestamp_ms": int(time.time() * 1000),
                }

            enqueued_jobs = [
                j for j in (wm.get("enqueued_batch_jobs") or []) if isinstance(j, dict)
            ]
            primary_batch_job = enqueued_jobs[-1] if enqueued_jobs else None

            if saved_papers and primary_batch_job is None:
                primary = saved_papers[0]
                summary_text = (
                    f"Saved {len(saved_papers)} papers: "
                    + ", ".join(f"'{p.title}' ({p.paper_id})" for p in saved_papers)
                    if len(saved_papers) > 1
                    else f"Saved paper '{primary.title}' ({primary.paper_id})"
                )
                if partial_warning:
                    summary_text = f"{summary_text} — {partial_warning}"
                yield {
                    "type": "stage",
                    "stage": "extracting_facts",
                    "progress": 97,
                    "message": (
                        f"Queued background fact extraction for {len(saved_papers)} paper(s)..."
                        if self._async_fact_extraction_enabled
                        else f"Extracting & verifying key facts for {len(saved_papers)} paper(s)..."
                    ),
                    "timestamp_ms": int(time.time() * 1000),
                }
                await self._post_ingest_paper_hooks(
                    saved_papers,
                    user_id=user_id,
                    http_client=http_client,
                    wm=wm,
                    parent_trace_id=trace_id,
                    trigger="ingest_upload",
                )
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_upload",
                        status="ok",
                        started_at_ms=started_ms,
                        user_id=user_id or "anonymous",
                        input_summary=filename,
                        output_summary=summary_text,
                        metrics=metrics_summary,
                    )
                )
                yield {
                    "type": "stage",
                    "stage": "complete",
                    "progress": 100,
                    "message": summary_text,
                    "timestamp_ms": int(time.time() * 1000),
                }
                yield {
                    "type": "done",
                    "status": "ingested",
                    "paper": sanitize_paper_for_user(primary, user_id).model_dump(),
                    "papers": [sanitize_paper_for_user(p, user_id).model_dump() for p in saved_papers],
                    "resolved_url": None,
                    "method": "image" if is_image else "upload",
                    "message": message or summary_text,
                    "warnings": warnings,
                    "stop_reason": stop_reason,
                    "partial": bool(partial_warning),
                    "duration_ms": int(time.time() * 1000) - started_ms,
                    "timestamp_ms": int(time.time() * 1000),
                }
                return

            if primary_batch_job is not None:
                total_items = int(primary_batch_job.get("total_items") or 0)
                queued_cnt = int(primary_batch_job.get("queued_count") or 0)
                dup_cnt = int(primary_batch_job.get("duplicate_count") or 0)
                summary_text = (
                    f"Queued {queued_cnt} of {total_items} paper(s) for background download via "
                    f"paper_download_agent (job {primary_batch_job.get('job_id', '')}, "
                    f"{dup_cnt} already in library)."
                )
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_upload",
                        status="ok",
                        started_at_ms=started_ms,
                        user_id=user_id or "anonymous",
                        input_summary=filename,
                        output_summary=summary_text,
                        metrics=metrics_summary,
                    )
                )
                yield {
                    "type": "batch_job_created",
                    "job": primary_batch_job,
                    "timestamp_ms": int(time.time() * 1000),
                }
                yield {
                    "type": "stage",
                    "stage": "complete",
                    "progress": 100,
                    "message": summary_text,
                    "timestamp_ms": int(time.time() * 1000),
                }
                yield {
                    "type": "done",
                    "status": "queued" if queued_cnt > 0 or not saved_papers else "ingested",
                    "paper": (
                        sanitize_paper_for_user(saved_papers[0], user_id).model_dump()
                        if saved_papers
                        else None
                    ),
                    "papers": [
                        sanitize_paper_for_user(p, user_id).model_dump() for p in saved_papers
                    ],
                    "batch_job": primary_batch_job,
                    "resolved_url": None,
                    "method": "batch_queue",
                    "message": message or summary_text,
                    "warnings": warnings,
                    "stop_reason": stop_reason,
                    "partial": bool(partial_warning),
                    "duration_ms": int(time.time() * 1000) - started_ms,
                    "timestamp_ms": int(time.time() * 1000),
                }
                return

            outcome_status, outcome_reason, message = _explain_uncommitted(wm, message, metrics_summary)
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="rejected" if outcome_status == "rejected" else "error",
                    started_at_ms=started_ms,
                    user_id=user_id or "anonymous",
                    input_summary=filename,
                    output_summary=message,
                    error=message or "Uploaded file was not saved.",
                    metrics=metrics_summary,
                )
            )
            yield {
                "type": "done",
                "status": outcome_status,
                "reason": outcome_reason,
                "paper": None,
                "papers": [],
                "resolved_url": None,
                "method": "none",
                "message": message or "Uploaded file was not saved.",
                "warnings": warnings,
                "duration_ms": int(time.time() * 1000) - started_ms,
                "timestamp_ms": int(time.time() * 1000),
            }
        except ValueError as exc:
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="rejected",
                    started_at_ms=started_ms,
                    user_id=user_id or "anonymous",
                    input_summary=filename,
                    error=str(exc),
                )
            )
            yield {
                "type": "error",
                "status": "rejected",
                "error": str(exc),
                "timestamp_ms": int(time.time() * 1000),
            }
        except Exception as exc:
            err_msg = (
                "Paper ingestion timed out."
                if isinstance(exc, TimeoutError)
                else f"Upload ingestion failed ({type(exc).__name__}): {exc}"
            )
            partial_err_metrics: dict[str, Any] = {
                "stop_reason": "timeout" if isinstance(exc, TimeoutError) else type(exc).__name__,
            }
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="error",
                    started_at_ms=started_ms,
                    user_id=user_id or "anonymous",
                    input_summary=filename,
                    error=err_msg,
                    metrics=partial_err_metrics,
                )
            )
            yield {
                "type": "error",
                "status": "failed",
                "error": err_msg,
                "timestamp_ms": int(time.time() * 1000),
            }

    async def ingest_link_stream(
        self,
        url: str,
        *,
        title: str | None = None,
        user_id: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live progress stages, gatekeeper verdicts, VLM activity, and indexing status for a URL."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = threading.Event()
        progress_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def _on_progress(stage: str, message: str, progress: int | None = None) -> None:
            progress_queue.put_nowait(
                {
                    "type": "stage",
                    "stage": stage,
                    "progress": progress,
                    "message": message,
                    "timestamp_ms": int(time.time() * 1000),
                }
            )

        try:
            cleaned_url = validate_http_url(url)
            yield {
                "type": "stage",
                "stage": "parsing",
                "progress": 20,
                "message": "Inspecting webpage & PDF candidates...",
                "detail": cleaned_url,
                "timestamp_ms": int(time.time() * 1000),
            }

            gate_decision: IngestionGateDecision | None = None
            pre_info: dict[str, Any] | None = None
            oa_hint_url: str | None = None
            try:
                pre_info = await inspect_url_metadata(cleaned_url, http_client=http_client)
            except Exception:
                pre_info = None

            if pre_info is not None and pre_info.get("blocked_by_challenge"):
                yield {
                    "type": "stage",
                    "stage": "screening",
                    "progress": 40,
                    "message": "Publisher/portal challenge detected — resolving open-access mirror...",
                    "timestamp_ms": int(time.time() * 1000),
                }
                oa_hits = await search_open_access_pdf(
                    query=(title or str(pre_info.get("title") or "")).strip() or None,
                    doi=str(pre_info.get("doi") or "").strip() or None,
                    url=cleaned_url,
                    http_client=http_client,
                )
                if oa_hits:
                    oa_hint_url = str(oa_hits[0].get("pdf_url") or "").strip() or None
            elif pre_info is not None and not pre_info.get("is_pdf"):
                yield {
                    "type": "stage",
                    "stage": "screening",
                    "progress": 35,
                    "message": "Screening webpage with Decision Model gatekeeper...",
                    "detail": str(pre_info.get("title") or cleaned_url)[:120],
                    "timestamp_ms": int(time.time() * 1000),
                }
                preview_blob = (
                    f"URL: {cleaned_url}\n"
                    f"Title: {pre_info.get('title') or ''}\n"
                    f"DOI: {pre_info.get('doi') or ''}\n"
                    f"Paywall signals: {pre_info.get('paywall_detected')}\n"
                    f"PDF candidates: {pre_info.get('pdf_candidates') or []}\n\n"
                    f"{pre_info.get('text_preview') or ''}"
                )
                gate_decision = await self._run_ingestion_gate(
                    wm,
                    source_label=cleaned_url,
                    text_content=preview_blob,
                    has_pdf_candidates=bool(pre_info.get("pdf_candidates")),
                )
                if gate_decision is not None:
                    yield {
                        "type": "gate_result",
                        "verdict": gate_decision.verdict,
                        "reason": gate_decision.reason,
                        "latency_ms": gate_decision.latency_ms,
                        "timestamp_ms": int(time.time() * 1000),
                    }

                if gate_decision is not None and gate_decision.verdict in {
                    "reject_not_paper",
                    "reject_prompt_injection",
                }:
                    self._save_trace(
                        self._build_trace_record(
                            wm,
                            trace_id=trace_id,
                            action="ingest_link",
                            status="rejected",
                            started_at_ms=started_ms,
                            input_summary=cleaned_url,
                            output_summary=gate_decision.reason,
                            error=gate_decision.reason,
                            metrics={"decisions": {"ingestion_gate": gate_decision.to_dict()}},
                        )
                    )
                    yield {
                        "type": "done",
                        "status": "rejected",
                        "paper": None,
                        "papers": [],
                        "resolved_url": cleaned_url,
                        "method": "none",
                        "message": gate_decision.reason,
                        "warnings": [],
                        "duration_ms": int(time.time() * 1000) - started_ms,
                        "timestamp_ms": int(time.time() * 1000),
                    }
                    return

                if gate_decision is not None and gate_decision.verdict == "reject_paywalled":
                    yield {
                        "type": "stage",
                        "stage": "screening",
                        "progress": 42,
                        "message": "Checking OpenAlex, PMC & arXiv for open-access full text...",
                        "timestamp_ms": int(time.time() * 1000),
                    }
                    oa_hits = await search_open_access_pdf(
                        query=str(pre_info.get("title") or "").strip() or None,
                        doi=str(pre_info.get("doi") or "").strip() or None,
                        url=cleaned_url,
                        http_client=http_client,
                    )
                    if oa_hits:
                        oa_hint_url = str(oa_hits[0].get("pdf_url") or "").strip() or None
                    else:
                        msg = f"{gate_decision.reason} No open-access PDF found on OpenAlex/PMC/arXiv."
                        self._save_trace(
                            self._build_trace_record(
                                wm,
                                trace_id=trace_id,
                                action="ingest_link",
                                status="paywalled",
                                started_at_ms=started_ms,
                                input_summary=cleaned_url,
                                output_summary=msg,
                                error=msg,
                                metrics={"decisions": {"ingestion_gate": gate_decision.to_dict()}},
                            )
                        )
                        yield {
                            "type": "done",
                            "status": "paywalled",
                            "paper": None,
                            "papers": [],
                            "resolved_url": cleaned_url,
                            "method": "none",
                            "message": msg,
                            "warnings": [],
                            "duration_ms": int(time.time() * 1000) - started_ms,
                            "timestamp_ms": int(time.time() * 1000),
                        }
                        return

            if not oa_hint_url and pre_info is not None:
                if pre_info.get("is_pdf"):
                    oa_hint_url = cleaned_url
                else:
                    pre_candidates = pre_info.get("pdf_candidates") or []
                    if pre_candidates:
                        oa_hint_url = str(pre_candidates[0]).strip() or None

            stash_workspace = await asyncio.to_thread(
                prepare_stash_workspace,
                self.settings,
                session_id=f"ingest-link-{trace_id}",
            )
            download_model_used: str | None = None
            if self.settings.enable_download_agent:
                prompt = build_download_prompt(
                    url=cleaned_url,
                    title=title or str((pre_info or {}).get("title") or ""),
                    doi=str((pre_info or {}).get("doi") or ""),
                    oa_hint_url=oa_hint_url,
                )
                yield {
                    "type": "stage",
                    "stage": "analyzing",
                    "progress": 50,
                    "message": (
                        f"Inspecting website & downloading paper with dedicated download agent "
                        f"({self.settings.download_agent_model_id})..."
                    ),
                    "timestamp_ms": int(time.time() * 1000),
                }
                limits: Limits = {
                    "turns": self.settings.download_agent_max_turns,
                    "total_tokens": self.settings.download_agent_max_total_tokens,
                }
                effective_deadline = time.monotonic() + self.settings.download_agent_timeout_seconds
                primary_model = self.settings.download_agent_model_id.strip()
                fallback_model = self.settings.download_agent_fallback_model_id.strip()
                candidate_overrides: list[str | None] = [None]
                if (
                    self.settings.download_agent_provider == "openrouter"
                    and fallback_model
                    and fallback_model != primary_model
                ):
                    candidate_overrides.append(fallback_model)

                last_stream_err: Exception | None = None
                agent: Agent | None = None
                try:
                    for idx, model_override in enumerate(candidate_overrides):
                        agent, download_model_used = build_paper_download_agent(
                            settings=self.settings,
                            model_factory=self.model_factory,
                            paper_store=self.paper_store,
                            working_memory=wm,
                            stash_workspace=stash_workspace,
                            original_url=cleaned_url,
                            http_client=http_client,
                            on_progress=_on_progress,
                            added_by_user_id=user_id,
                            model_id_override=model_override,
                            decision_service=self.decision_service,
                            fact_store=self.fact_store,
                            library_overview_cache=self._library_overview_cache,
                        )
                        try:
                            async for ev in self._stream_ingestion_agent(
                                agent=agent,
                                prompt_input=prompt,
                                invocation_state={
                                    WORKING_MEMORY_STATE_KEY: wm,
                                    "url": cleaned_url,
                                    "user_id": user_id,
                                },
                                limits=limits,
                                wm=wm,
                                progress_queue=progress_queue,
                                deadline=effective_deadline,
                                cancel_signal=signal,
                            ):
                                yield ev
                            last_stream_err = None
                            attempt_result = wm.get("_stream_final_result")
                            attempt_stop = str(getattr(attempt_result, "stop_reason", "") or "")
                            attempt_saved = bool(wm.get("saved_paper_ids") or wm.get("saved_paper_id"))
                            is_limit_stop = bool(
                                attempt_stop
                                and (
                                    attempt_stop in _LIMIT_STOP_REASONS
                                    or attempt_stop.startswith("limit_")
                                )
                            )
                            if (
                                not attempt_saved
                                and is_limit_stop
                                and idx + 1 < len(candidate_overrides)
                            ):
                                logger.warning(
                                    "ingest_link_stream_primary_limit_stop model=%s stop_reason=%s retrying_fallback=%s",
                                    download_model_used,
                                    attempt_stop,
                                    candidate_overrides[idx + 1],
                                )
                                yield {
                                    "type": "warning",
                                    "message": (
                                        f"Primary download model ({primary_model}) hit {attempt_stop} "
                                        f"before saving; retrying with {candidate_overrides[idx + 1]}..."
                                    ),
                                    "timestamp_ms": int(time.time() * 1000),
                                }
                                effective_deadline = (
                                    time.monotonic() + self.settings.download_agent_timeout_seconds
                                )
                                continue
                            break
                        except Exception as exc:
                            last_stream_err = exc
                            if idx + 1 < len(candidate_overrides):
                                yield {
                                    "type": "warning",
                                    "message": (
                                        f"Primary download model ({primary_model}) unavailable; "
                                        f"falling back to {candidate_overrides[idx + 1]}..."
                                    ),
                                    "timestamp_ms": int(time.time() * 1000),
                                }
                                continue
                            raise
                    if last_stream_err is not None:
                        raise last_stream_err
                finally:
                    await stash_workspace.flush_and_cleanup(agent)
            else:
                tools = self._with_ingestion_notebook(
                    build_ingestion_tools(
                        self.paper_store,
                        original_url=cleaned_url,
                        http_client=http_client,
                        on_progress=_on_progress,
                        added_by_user_id=user_id,
                        stash_workspace=stash_workspace,
                    )
                )
                agent = self._build_paper_agent(
                    tools=tools,
                    working_memory=wm,
                    preactivated_skills=["paper-ingestion"],
                    max_tool_calls=self.settings.ingestion_max_tool_calls,
                    enable_todos=True,
                    stash_workspace=stash_workspace,
                )

                prompt = f"Evaluate and ingest this URL if it is a valid research paper: {cleaned_url}"
                if title:
                    prompt += f"\nOptional title hint: {title}"
                if oa_hint_url:
                    prompt += f"\nOpen-access PDF candidate discovered: {oa_hint_url}"

                yield {
                    "type": "stage",
                    "stage": "analyzing",
                    "progress": 50,
                    "message": "Downloading & analyzing paper with VLM agent...",
                    "timestamp_ms": int(time.time() * 1000),
                }

                limits = {
                    "turns": self.settings.ingestion_max_turns,
                    "total_tokens": self.settings.ingestion_max_total_tokens,
                }
                effective_deadline = time.monotonic() + self.settings.ingestion_request_timeout_seconds
                try:
                    async for ev in self._stream_ingestion_agent(
                        agent=agent,
                        prompt_input=prompt,
                        invocation_state={WORKING_MEMORY_STATE_KEY: wm, "url": cleaned_url},
                        limits=limits,
                        wm=wm,
                        progress_queue=progress_queue,
                        deadline=effective_deadline,
                        cancel_signal=signal,
                    ):
                        yield ev
                finally:
                    await stash_workspace.flush_and_cleanup(agent)

            final_result = wm.get("_stream_final_result")
            message = str(final_result).strip() if final_result is not None else ""
            stop_reason = str(getattr(final_result, "stop_reason", "") or "") or None
            metrics_summary = _extract_compact_metrics(final_result)
            if download_model_used:
                metrics_summary["download_agent_model"] = download_model_used
            if stop_reason:
                metrics_summary["stop_reason"] = stop_reason
            if gate_decision is not None:
                metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}

            saved_ids = list(wm.get("saved_paper_ids") or [])
            last_saved_id = wm.get("saved_paper_id")
            if last_saved_id and str(last_saved_id) not in saved_ids:
                saved_ids.append(str(last_saved_id))

            saved_papers: list[PaperMetadata] = []
            for sid in saved_ids:
                loaded = await self.paper_store.aget(str(sid))
                if loaded is not None:
                    saved_papers.append(loaded.metadata)

            warnings = list(wm.get("indexing_warnings") or [])
            todos_snapshot = list(wm.get("ingestion_todos") or [])
            partial_warning = _build_partial_stop_warning(
                stop_reason=stop_reason,
                todos=todos_snapshot,
                saved_count=len(saved_papers),
            )
            if partial_warning and partial_warning not in warnings:
                warnings.append(partial_warning)
                yield {
                    "type": "warning",
                    "message": partial_warning,
                    "timestamp_ms": int(time.time() * 1000),
                }

            if saved_papers:
                primary = saved_papers[0]
                summary_text = (
                    f"Saved {len(saved_papers)} papers: "
                    + ", ".join(f"'{p.title}' ({p.paper_id})" for p in saved_papers)
                    if len(saved_papers) > 1
                    else f"Saved paper '{primary.title}' ({primary.paper_id})"
                )
                if partial_warning:
                    summary_text = f"{summary_text} — {partial_warning}"
                yield {
                    "type": "stage",
                    "stage": "extracting_facts",
                    "progress": 97,
                    "message": (
                        f"Queued background fact extraction for {len(saved_papers)} paper(s)..."
                        if self._async_fact_extraction_enabled
                        else f"Extracting & verifying key facts for {len(saved_papers)} paper(s)..."
                    ),
                    "timestamp_ms": int(time.time() * 1000),
                }
                await self._post_ingest_paper_hooks(
                    saved_papers,
                    user_id=user_id,
                    http_client=http_client,
                    wm=wm,
                    parent_trace_id=trace_id,
                    trigger="ingest_link",
                )
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ingest_link",
                        status="ok",
                        started_at_ms=started_ms,
                        user_id=user_id or "anonymous",
                        input_summary=cleaned_url,
                        output_summary=summary_text,
                        metrics=metrics_summary,
                    )
                )
                logger.info(
                    "invocation_done action=ingest_link_stream trace_id=%s status=ingested saved=%d stop_reason=%s duration_ms=%d",
                    trace_id,
                    len(saved_papers),
                    stop_reason or "end_turn",
                    int(time.time() * 1000) - started_ms,
                )
                yield {
                    "type": "stage",
                    "stage": "complete",
                    "progress": 100,
                    "message": summary_text,
                    "timestamp_ms": int(time.time() * 1000),
                }
                yield {
                    "type": "done",
                    "status": "ingested",
                    "paper": sanitize_paper_for_user(primary, user_id).model_dump(),
                    "papers": [sanitize_paper_for_user(p, user_id).model_dump() for p in saved_papers],
                    "resolved_url": wm.get("resolved_url") or cleaned_url,
                    "method": str(wm.get("ingest_method") or "pdf"),
                    "message": message or summary_text,
                    "warnings": warnings,
                    "stop_reason": stop_reason,
                    "partial": bool(partial_warning),
                    "duration_ms": int(time.time() * 1000) - started_ms,
                    "timestamp_ms": int(time.time() * 1000),
                }
                return

            outcome_status, outcome_reason, message = _explain_uncommitted(wm, message, metrics_summary)
            trace_status: Literal["rejected", "paywalled", "error"] = (
                "paywalled"
                if outcome_status == "paywalled"
                else ("rejected" if outcome_status == "rejected" else "error")
            )
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_link",
                    status=trace_status,
                    started_at_ms=started_ms,
                    user_id=user_id or "anonymous",
                    input_summary=cleaned_url,
                    output_summary=message,
                    error=message or "Paper was not saved.",
                    metrics=metrics_summary,
                )
            )
            logger.info(
                "invocation_done action=ingest_link_stream trace_id=%s status=%s saved=0 stop_reason=%s duration_ms=%d",
                trace_id,
                outcome_status,
                stop_reason or "unknown",
                int(time.time() * 1000) - started_ms,
            )
            yield {
                "type": "done",
                "status": outcome_status,
                "reason": outcome_reason,
                "paper": None,
                "papers": [],
                "resolved_url": cleaned_url,
                "method": "none",
                "message": message or "Paper was not saved.",
                "warnings": warnings,
                "duration_ms": int(time.time() * 1000) - started_ms,
                "timestamp_ms": int(time.time() * 1000),
            }
        except ValueError as exc:
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_link",
                    status="rejected",
                    started_at_ms=started_ms,
                    user_id=user_id or "anonymous",
                    input_summary=url,
                    error=str(exc),
                )
            )
            yield {
                "type": "error",
                "status": "rejected",
                "error": str(exc),
                "timestamp_ms": int(time.time() * 1000),
            }
        except Exception as exc:
            err_msg = (
                "Link ingestion timed out."
                if isinstance(exc, TimeoutError)
                else f"Link ingestion failed ({type(exc).__name__}): {exc}"
            )
            partial_err_metrics: dict[str, Any] = {
                "stop_reason": "timeout" if isinstance(exc, TimeoutError) else type(exc).__name__,
            }
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ingest_link",
                    status="error",
                    started_at_ms=started_ms,
                    user_id=user_id or "anonymous",
                    input_summary=url,
                    error=err_msg,
                    metrics=partial_err_metrics,
                )
            )
            yield {
                "type": "error",
                "status": "failed",
                "error": err_msg,
                "timestamp_ms": int(time.time() * 1000),
            }

    async def _run_query_router(
        self,
        wm: SharedWorkingMemory,
        *,
        prompt: str,
        images: list[dict[str, Any]] | None = None,
        explicit_paper_ids: list[str] | None = None,
    ) -> QueryRoutingDecision | None:
        """Fail-open Decision 1 pre-flight: prompt injection, RAG yes/no, and skill selection."""
        available_skills = [
            {
                "name": item.name,
                "description": str(getattr(item, "description", "") or ""),
            }
            for item in self._skills
            if isinstance(item, Skill)
        ]
        try:
            routing = await self.decision_service.route_and_select_papers(
                prompt=prompt,
                papers=[],
                explicit_paper_ids=explicit_paper_ids,
                images=images,
                available_skills=available_skills,
            )
        except Exception as exc:
            wm.record_trace(
                "decision_model",
                "middleware",
                "QueryRouterFallback",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None
        if routing is not None:
            routing.selected_paper_ids = []
            routing.paper_scores = {}
            wm.record_trace(
                "decision_model",
                "middleware",
                "QueryRouter",
                needs_external_search=routing.needs_external_search,
                needs_external_search_prob=round(routing.needs_external_search_prob, 4),
                needs_skills=routing.needs_skills,
                selected_skills=list(routing.selected_skills),
                prompt_injection_prob=round(routing.prompt_injection_prob, 4),
                is_prompt_injection=routing.is_prompt_injection,
                harmful_behavior_prob=round(routing.harmful_behavior_prob, 4),
                is_harmful_behavior=routing.is_harmful_behavior,
                attached_images=len(images or []),
                latency_ms=routing.latency_ms,
            )
            skills_summary = ", ".join(routing.selected_skills) if routing.selected_skills else "none"
            wm.record_thinking_step(
                agent_name="decision_model",
                cycle=0,
                phase="routing",
                text=(
                    f"Decision Model: prompt_injection={routing.is_prompt_injection}, "
                    f"harmful_behavior={routing.is_harmful_behavior}, "
                    f"external_search={routing.needs_external_search} "
                    f"({routing.needs_external_search_prob:.0%}), "
                    f"skills=[{skills_summary}]."
                ),
            )
        return routing

    @staticmethod
    def _routing_block_reason(routing: QueryRoutingDecision | None) -> str | None:
        if routing is None:
            return None
        if routing.is_prompt_injection:
            return (
                "Request rejected by Gemini Decision 2 security gate: prompt injection detected "
                f"(p={routing.prompt_injection_prob:.2f}, "
                f"confidence={routing.prompt_injection_confidence:.2f})."
            )
        if routing.is_harmful_behavior:
            return (
                "Request rejected by Gemini Decision 2 security gate: harmful behavior detected "
                f"(p={routing.harmful_behavior_prob:.2f}, "
                f"confidence={routing.harmful_behavior_confidence:.2f})."
            )
        return None

    async def _run_claim_verification(
        self,
        wm: SharedWorkingMemory,
        *,
        answer: str,
        read_paper_ids: list[str],
        structured_answer: StructuredAnswer | None = None,
    ) -> dict[str, Any] | None:
        """Fail-open multimodal grounding verification over StructuredAnswer cards and answer prose."""
        effective_paper_ids: list[str] = list(dict.fromkeys(str(p) for p in read_paper_ids if p))
        if not effective_paper_ids and structured_answer is not None:
            for ev in structured_answer.paper_evaluations:
                if ev.paper_id and ev.paper_id not in effective_paper_ids:
                    effective_paper_ids.append(ev.paper_id)

        verification_claims = extract_verifiable_claims_from_structured_answer(
            structured_answer,
            fallback_text=answer,
        )
        verification_text = "\n".join(verification_claims).strip()
        if not verification_text or not effective_paper_ids:
            return None

        evidence_docs: list[dict[str, Any]] = []
        for pid in effective_paper_ids:
            doc = await self.paper_store.aget(pid)
            if doc is None:
                continue
            if doc.metadata.has_raw_pdf:
                raw_bytes = await self.paper_store.aget_raw_bytes(pid)
                if raw_bytes:
                    evidence_docs.append(
                        {
                            "paper_id": pid,
                            "title": doc.metadata.title,
                            "pdf_bytes": raw_bytes,
                        }
                    )
                    continue
            if doc.metadata.has_raw_image:
                raw_bytes = await self.paper_store.aget_raw_bytes(pid)
                if raw_bytes:
                    evidence_docs.append(
                        {
                            "paper_id": pid,
                            "title": doc.metadata.title,
                            "image_bytes": raw_bytes,
                            "image_mime_type": doc.metadata.content_type,
                        }
                    )
                    continue
            if doc.full_text:
                evidence_docs.append(
                    {
                        "paper_id": pid,
                        "title": doc.metadata.title,
                        "text": doc.full_text,
                    }
                )
        if not evidence_docs:
            return None
        try:
            summary = await self.decision_service.verify_answer_claims(
                answer=verification_text,
                evidence_docs=evidence_docs,
            )
        except Exception as exc:
            wm.record_trace(
                "decision_model",
                "middleware",
                "ClaimVerificationFallback",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None
        if summary is None:
            return None
        payload = summary.to_dict()
        wm.record_trace(
            "decision_model",
            "middleware",
            "ClaimVerification",
            total_claims=payload["total_claims"],
            supported_count=payload["supported_count"],
            uncertain_count=payload["uncertain_count"],
            unsupported_count=payload["unsupported_count"],
            avg_support_probability=payload["avg_support_probability"],
            paper_ids=payload["paper_ids"],
            latency_ms=payload["latency_ms"],
        )
        return payload

    async def _collect_cited_paper_ids_and_sources(
        self,
        wm: SharedWorkingMemory,
        *,
        structured_answer: StructuredAnswer | None,
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """Collect deduplicated cited/read paper IDs and normalized source metadata dicts."""
        cited_ids: list[str] = []
        sources_by_id: dict[str, dict[str, Any]] = {}

        if structured_answer is not None:
            for ev in structured_answer.paper_evaluations:
                pid = str(ev.paper_id or "").strip()
                if pid and pid not in cited_ids:
                    cited_ids.append(pid)
                if pid:
                    sources_by_id[pid] = {
                        "paper_id": pid,
                        "title": getattr(ev, "paper_title", "") or pid,
                        "pages": list(ev.citation_pages or []),
                    }
        else:
            for raw_pid in list(wm.get("read_paper_ids") or []):
                pid = str(raw_pid or "").strip()
                if pid and pid not in cited_ids:
                    cited_ids.append(pid)

        for pid in cited_ids[:8]:
            if pid not in sources_by_id:
                with contextlib.suppress(Exception):
                    doc = await self.paper_store.aget(pid)
                    if doc is not None:
                        sources_by_id[pid] = {
                            "paper_id": pid,
                            "title": doc.metadata.title,
                            "pages": [],
                        }
            elif sources_by_id[pid]["title"] == pid:
                with contextlib.suppress(Exception):
                    doc = await self.paper_store.aget(pid)
                    if doc is not None:
                        sources_by_id[pid]["title"] = doc.metadata.title

        sources = [sources_by_id[pid] for pid in cited_ids if pid in sources_by_id]
        return cited_ids, sources

    @staticmethod
    def _normalize_paper_title_key(title: str) -> str:
        return re.sub(r"\s+", " ", (title or "").strip().lower())

    async def _ground_structured_answer(
        self,
        wm: SharedWorkingMemory,
        structured_answer: StructuredAnswer | None,
        *,
        explicit_paper_ids: list[str] | None = None,
    ) -> StructuredAnswer | None:
        """Validate cited papers and visuals against papers actually retrieved/stored this turn.

        Prevents hallucinated paper IDs, cross-paper ID/title swaps, citations to unseen papers,
        and stray figures from papers not cited in the answer.
        """
        if structured_answer is None:
            return None

        grounded_ids: list[str] = []
        for source_list in (
            wm.get("seen_paper_ids") or [],
            wm.get("read_paper_ids") or [],
            wm.get("saved_paper_ids") or [],
            explicit_paper_ids or [],
        ):
            for raw_pid in source_list:
                pid = str(raw_pid or "").strip()
                if pid and pid not in grounded_ids:
                    grounded_ids.append(pid)
        grounded_id_set = set(grounded_ids)

        docs_by_id: dict[str, Any] = {}
        docs_by_title: dict[str, Any] = {}

        async def _load_doc(pid: str) -> Any | None:
            if not pid:
                return None
            if pid in docs_by_id:
                return docs_by_id[pid]
            with contextlib.suppress(Exception):
                doc = await self.paper_store.aget(pid)
                if doc is not None:
                    docs_by_id[pid] = doc
                    tkey = self._normalize_paper_title_key(doc.metadata.title)
                    if tkey and tkey not in docs_by_title:
                        docs_by_title[tkey] = doc
                    return doc
            return None

        for pid in grounded_ids:
            await _load_doc(pid)

        validated_evals = []
        seen_cited_ids: set[str] = set()
        dropped_papers = 0
        canonicalized_papers = 0

        for ev in structured_answer.paper_evaluations:
            raw_pid = str(ev.paper_id or "").strip()
            raw_title = str(ev.paper_title or "").strip()
            title_key = self._normalize_paper_title_key(raw_title)

            matched_doc = None
            if raw_pid:
                if not grounded_id_set or raw_pid in grounded_id_set:
                    matched_doc = await _load_doc(raw_pid)
                if matched_doc is None and title_key and title_key in docs_by_title:
                    matched_doc = docs_by_title[title_key]
            elif title_key and title_key in docs_by_title:
                matched_doc = docs_by_title[title_key]

            if matched_doc is None:
                dropped_papers += 1
                continue

            canonical_pid = str(matched_doc.metadata.paper_id)
            canonical_title = str(matched_doc.metadata.title or raw_title)
            if canonical_pid in seen_cited_ids:
                continue
            seen_cited_ids.add(canonical_pid)

            if canonical_pid != raw_pid or canonical_title != raw_title:
                canonicalized_papers += 1

            validated_evals.append(
                ev.model_copy(
                    update={
                        "paper_id": canonical_pid,
                        "paper_title": canonical_title,
                    }
                )
            )

        validated_visuals: list[VisualEvidence] = []
        seen_visual_keys: set[tuple[str, str]] = set()
        dropped_visuals = 0

        async def _resolve_paper_visual(
            pid: str,
            aid: str,
            fallback_caption: str = "",
            fallback_page: int = 1,
            fallback_kind: str = "embedded_image",
            fallback_note: str = "",
        ) -> VisualEvidence | None:
            if not pid or (seen_cited_ids and pid not in seen_cited_ids):
                return None
            doc = await _load_doc(pid)
            if doc is None:
                return None
            if aid == "raw":
                if not doc.metadata.has_raw_image:
                    return None
                return VisualEvidence(
                    paper_id=pid,
                    asset_id="raw",
                    paper_title=str(doc.metadata.title or ""),
                    page_number=1,
                    caption=fallback_caption or str(doc.metadata.title or ""),
                    kind="uploaded_image",
                    mime_type=str(doc.metadata.content_type or "image/png"),
                    image_url=f"/api/papers/{pid}/file",
                    relevance_note=fallback_note,
                )
            matched_asset = next(
                (a for a in (doc.visual_assets or []) if a.asset_id == aid),
                None,
            )
            if matched_asset is None:
                return None
            return VisualEvidence(
                paper_id=pid,
                asset_id=aid,
                paper_title=str(doc.metadata.title or ""),
                page_number=max(1, int(matched_asset.page_number or fallback_page)),
                caption=fallback_caption or str(matched_asset.caption or ""),
                kind=str(matched_asset.kind or fallback_kind or "embedded_image"),
                mime_type=str(matched_asset.mime_type or "image/png"),
                image_url=f"/api/papers/{pid}/visuals/{aid}",
                relevance_note=fallback_note,
            )

        for vis in structured_answer.visuals:
            if vis.kind in {"generated_plot", "generated_image"} or vis.image_data_url:
                validated_visuals.append(vis)
                continue
            pid = str(vis.paper_id or "").strip()
            aid = str(vis.asset_id or "").strip()
            resolved = await _resolve_paper_visual(
                pid,
                aid,
                fallback_caption=vis.caption,
                fallback_page=vis.page_number,
                fallback_kind=vis.kind,
                fallback_note=vis.relevance_note,
            )
            if resolved is None:
                dropped_visuals += 1
                continue
            if (pid, aid) not in seen_visual_keys:
                seen_visual_keys.add((pid, aid))
                validated_visuals.append(resolved)

        # Validate any inline `![caption](paper-visual://<pid>/<aid>)` or `/api/papers/<pid>/visuals/<aid>`
        # embeds in short_answer: strip hallucinated embeds and attach verified metadata to validated_visuals.
        inline_visual_re = re.compile(
            r"!\[([^\]]*)\]\((?:paper-visual://([A-Za-z0-9_-]+)/([A-Za-z0-9_.-]+)|/api/papers/([A-Za-z0-9_-]+)/visuals/([A-Za-z0-9_.-]+))\)"
        )
        cleaned_short_answer = structured_answer.short_answer
        inline_matches = list(inline_visual_re.finditer(cleaned_short_answer))
        if inline_matches:
            rebuilt_parts: list[str] = []
            cursor = 0
            for m in inline_matches:
                rebuilt_parts.append(cleaned_short_answer[cursor : m.start()])
                alt_text = (m.group(1) or "").strip()
                pid = (m.group(2) or m.group(4) or "").strip()
                aid = (m.group(3) or m.group(5) or "").strip()
                resolved = await _resolve_paper_visual(pid, aid, fallback_caption=alt_text)
                if resolved is None:
                    dropped_visuals += 1
                else:
                    rebuilt_parts.append(
                        f"![{alt_text or resolved.caption}](paper-visual://{pid}/{aid})"
                    )
                    if (pid, aid) not in seen_visual_keys:
                        seen_visual_keys.add((pid, aid))
                        validated_visuals.append(resolved)
                cursor = m.end()
            rebuilt_parts.append(cleaned_short_answer[cursor:])
            cleaned_short_answer = "".join(rebuilt_parts).strip()

        if dropped_papers or canonicalized_papers or dropped_visuals:
            wm.record_trace(
                "paper_agent",
                "middleware",
                "CitationGrounding",
                kept_papers=len(validated_evals),
                dropped_papers=dropped_papers,
                canonicalized_papers=canonicalized_papers,
                kept_visuals=len(validated_visuals),
                dropped_visuals=dropped_visuals,
            )

        return structured_answer.model_copy(
            update={
                "short_answer": cleaned_short_answer,
                "paper_evaluations": validated_evals,
                "visuals": validated_visuals,
            }
        )

    async def _run_claim_verification_bounded(
        self,
        wm: SharedWorkingMemory,
        *,
        answer: str,
        cited_paper_ids: list[str],
        structured_answer: StructuredAnswer | None,
    ) -> dict[str, Any] | None:
        """Fail-open, timeout-bounded claim verification over cited library papers."""
        if not self.settings.enable_claim_verification or not cited_paper_ids:
            return None
        try:
            return await asyncio.wait_for(
                self._run_claim_verification(
                    wm,
                    answer=answer,
                    read_paper_ids=cited_paper_ids[:4],
                    structured_answer=structured_answer,
                ),
                timeout=self.settings.claim_verification_timeout_seconds,
            )
        except TimeoutError:
            wm.record_trace(
                "decision_model",
                "middleware",
                "ClaimVerificationFallback",
                error=(
                    f"Claim verification exceeded "
                    f"{self.settings.claim_verification_timeout_seconds:.1f}s timeout."
                ),
            )
            return None
        except Exception as exc:
            wm.record_trace(
                "decision_model",
                "middleware",
                "ClaimVerificationFallback",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None

    def _detect_external_search_usage(
        self,
        wm: SharedWorkingMemory,
        search_mode: SearchFollowUpMode | None = None,
    ) -> tuple[bool, bool]:
        """Return ``(used_web_search, used_external_academic_search)`` for the current turn."""
        used_web = search_mode == "web"
        used_academic = search_mode == "academic"
        mcp_prefix = self._paper_search_tool_prefix
        for entry in wm.get_trace():
            if entry.event_name != "BeforeToolsEvent":
                continue
            raw_tools = entry.details.get("tools") if isinstance(entry.details, dict) else None
            if not isinstance(raw_tools, list):
                continue
            for raw_name in raw_tools:
                name = str(raw_name or "").strip()
                if not name:
                    continue
                if name in {"search_web", "web_fetch", "google_search"}:
                    used_web = True
                if name.startswith(mcp_prefix):
                    used_academic = True
        return used_web, used_academic

    async def _run_answer_sufficiency_bounded(
        self,
        wm: SharedWorkingMemory,
        *,
        prompt: str,
        answer: str,
        cited_paper_ids: list[str],
        structured_answer: StructuredAnswer | None,
        search_mode: SearchFollowUpMode | None = None,
    ) -> dict[str, Any] | None:
        """Fail-open, timeout-bounded answer sufficiency & suggested follow-up action check."""
        if (
            not self.settings.enable_decision_model
            or not self.settings.enable_answer_sufficiency_check
            or _is_trivial_non_rag_prompt(prompt)
        ):
            return None

        evaluate_fn = getattr(self.decision_service, "evaluate_answer_sufficiency", None)
        if not callable(evaluate_fn):
            return None

        parts: list[str] = []
        confidence_level: str | None = None
        if structured_answer is not None:
            confidence_level = str(structured_answer.confidence_level or "") or None
            if structured_answer.short_answer.strip():
                parts.append(structured_answer.short_answer.strip())
            if structured_answer.confidence_summary.strip():
                parts.append(f"Evidence check: {structured_answer.confidence_summary.strip()}")
            if structured_answer.caveats:
                parts.append("Caveats: " + "; ".join(structured_answer.caveats[:4]))
        cleaned_answer = (answer or "").strip()
        if cleaned_answer and (not parts or cleaned_answer not in parts[0]):
            parts.append(cleaned_answer)
        combined_answer = "\n\n".join(parts).strip()
        if not combined_answer:
            return None

        used_web, used_academic = self._detect_external_search_usage(wm, search_mode=search_mode)
        web_available = bool(self.settings.enable_web_search)
        academic_available = bool(
            self.settings.enable_paper_search_mcp
            and (
                self._paper_search_mcp_client is not None
                or self.settings.paper_search_mcp_transport == "stdio"
                or bool(self.settings.paper_search_mcp_url.strip())
            )
        )

        try:
            decision = await asyncio.wait_for(
                evaluate_fn(
                    user_prompt=prompt,
                    answer_text=combined_answer,
                    confidence_level=confidence_level,
                    cited_paper_count=len(cited_paper_ids),
                    used_external_academic_search=used_academic,
                    used_web_search=used_web,
                    web_search_available=web_available,
                    academic_search_available=academic_available,
                ),
                timeout=self.settings.answer_sufficiency_timeout_seconds,
            )
        except TimeoutError:
            wm.record_trace(
                "decision_model",
                "middleware",
                "AnswerSufficiencyFallback",
                error=(
                    f"Answer sufficiency check exceeded "
                    f"{self.settings.answer_sufficiency_timeout_seconds:.1f}s timeout."
                ),
            )
            return None
        except Exception as exc:
            wm.record_trace(
                "decision_model",
                "middleware",
                "AnswerSufficiencyFallback",
                error=f"{type(exc).__name__}: {exc}",
            )
            return None

        if decision is None:
            return None

        payload = decision.to_dict()
        wm.record_trace(
            "decision_model",
            "middleware",
            "AnswerSufficiencyDecision",
            **payload,
        )
        return payload


    @staticmethod
    def _summarize_retrieval_telemetry(wm: SharedWorkingMemory) -> dict[str, Any] | None:
        calls = list(wm.get("retrieval_telemetry") or [])
        if not calls:
            return None
        totals = [float(c.get("total_ms") or 0.0) for c in calls]
        cache_hits = sum(1 for c in calls if c.get("embed_cache_hit"))
        return {
            "backend": str(calls[-1].get("backend") or "dynamodb"),
            "call_count": len(calls),
            "avg_total_ms": round(sum(totals) / len(totals), 2),
            "max_total_ms": round(max(totals), 2),
            "embed_cache_hits": cache_hits,
            "calls": calls,
        }

    def _collect_answer_visuals(
        self,
        wm: SharedWorkingMemory,
        *,
        structured_answer: StructuredAnswer | None,
        active_sandbox: Sandbox | None,
        max_visuals: int = 6,
    ) -> list[VisualEvidence]:
        """Collect deduplicated visual evidence (explicitly curated, generated, and sandbox plots).

        Never auto-attaches background-retrieved ``matched_visuals`` or ``viewed_visuals`` so
        unrelated supporting graphs do not leak into answers where they do not belong.
        """
        collected: list[VisualEvidence] = []
        seen: set[str] = set()

        def _add(item: VisualEvidence) -> None:
            if len(collected) >= max_visuals:
                return
            dedup_key = (
                f"{item.paper_id}:{item.asset_id}"
                if (item.paper_id or item.asset_id)
                else f"data:{item.image_data_url[:64]}:{item.caption}"
            )
            if dedup_key in seen:
                return
            seen.add(dedup_key)
            collected.append(item)

        def _coerce(raw: dict[str, Any]) -> VisualEvidence | None:
            try:
                pid = str(raw.get("paper_id") or "").strip()
                aid = str(raw.get("asset_id") or "").strip()
                image_url = str(raw.get("image_url") or "").strip()
                kind = str(raw.get("kind") or raw.get("visual_kind") or "embedded_image").strip()
                if not image_url and pid and aid:
                    image_url = (
                        f"/api/papers/{pid}/file"
                        if aid == "raw"
                        else f"/api/papers/{pid}/visuals/{aid}"
                    )
                return VisualEvidence.model_validate(
                    {
                        **raw,
                        "paper_id": pid,
                        "asset_id": aid,
                        "kind": kind,
                        "image_url": image_url,
                    }
                )
            except Exception:
                return None

        # 1. Grounded, explicitly agent-curated visuals passed to present_answer
        if structured_answer is not None:
            for item in structured_answer.visuals:
                _add(item)

        # 2. Images explicitly created via the image_generation_agent subagent
        for raw in list(wm.get("generated_visuals") or []):
            if isinstance(raw, dict):
                v = _coerce(raw)
                if v is not None:
                    _add(v)

        # 3. Charts/plots explicitly generated in python_repl sandbox (capped at 50 MB / 4 per turn)
        sandbox_files = getattr(active_sandbox, "collected_output_files", None) or []
        max_plot_bytes = self.settings.sandbox_max_output_file_bytes
        max_plots = self.settings.sandbox_max_output_files_per_turn
        attached_plots = 0
        for output_file in sandbox_files:
            name = str(getattr(output_file, "name", "") or "plot.png")
            content = getattr(output_file, "content", b"")
            if not isinstance(content, (bytes, bytearray)) or not content:
                continue
            if attached_plots >= max_plots:
                wm.record_trace(
                    "paper_agent",
                    "guard",
                    "sandbox_output_file_skipped",
                    name=name,
                    reason="max_files_exceeded",
                    limit=max_plots,
                )
                continue
            if len(content) > max_plot_bytes:
                wm.record_trace(
                    "paper_agent",
                    "guard",
                    "sandbox_output_file_skipped",
                    name=name,
                    reason="size_limit_exceeded",
                    size_bytes=len(content),
                    limit_bytes=max_plot_bytes,
                )
                continue
            lower = name.lower()
            if lower.endswith(".png"):
                mime = "image/png"
            elif lower.endswith((".jpg", ".jpeg")):
                mime = "image/jpeg"
            elif lower.endswith(".webp"):
                mime = "image/webp"
            elif lower.endswith(".svg"):
                mime = "image/svg+xml"
            else:
                continue
            b64 = base64.b64encode(bytes(content)).decode("ascii")
            _add(
                VisualEvidence(
                    asset_id=f"plot-{len(collected) + 1}",
                    caption=name,
                    kind="generated_plot",
                    mime_type=mime,
                    image_data_url=f"data:{mime};base64,{b64}",
                    relevance_note="Generated during quantitative analysis in Python sandbox",
                )
            )
            attached_plots += 1

        return collected

    def _build_effective_prompt(
        self,
        prompt: str,
        *,
        routing: QueryRoutingDecision | None,
        paper_ids: list[str] | None,
        search_mode: SearchFollowUpMode | None = None,
        challenge_mode: bool = False,
        challenge_fact_id: str | None = None,
        loaded_fact: dict[str, Any] | None = None,
    ) -> str:
        effective = prompt
        if isinstance(loaded_fact, dict) and str(loaded_fact.get("claim_text") or "").strip():
            lf_id = str(loaded_fact.get("fact_id") or "").strip()
            lf_claim = str(loaded_fact.get("claim_text") or "").strip()
            lf_paper = str(loaded_fact.get("paper_title") or "").strip()
            lf_pid = str(loaded_fact.get("paper_id") or "").strip()
            lf_design = str(loaded_fact.get("study_design_label") or "").strip()
            lf_sample = str(loaded_fact.get("sample_size") or "").strip()
            lf_caveat = str(loaded_fact.get("key_caveat") or "").strip()
            lf_quote = str(loaded_fact.get("evidence_quote") or "").strip()
            ctx_lines = [
                f"[Loaded Finding Context{f' (fact_id={lf_id})' if lf_id else ''}: "
                "The user loaded this research finding into chat context before asking their question.",
                f'Claim: "{lf_claim}"',
            ]
            if lf_paper:
                ctx_lines.append(
                    f'Source paper: "{lf_paper}"{f" (paper_id={lf_pid})" if lf_pid else ""}'
                )
            meta_bits = [b for b in (lf_design, lf_sample) if b]
            if meta_bits:
                ctx_lines.append(f"Study details: {' | '.join(meta_bits)}")
            if lf_caveat:
                ctx_lines.append(f"Noted caveat: {lf_caveat}")
            if lf_quote:
                ctx_lines.append(f'Source quote: "{lf_quote[:500]}"')
            ctx_lines[-1] = f"{ctx_lines[-1]}]"
            effective = f"{effective}\n\n" + "\n".join(ctx_lines)
        if challenge_mode:
            fid_suffix = f", fact_id={challenge_fact_id}" if challenge_fact_id else ""
            effective = (
                f"{effective}\n\n"
                f"[Fact Challenge Mode (challenge_mode=true{fid_suffix}): The user clicked 'Challenge Fact' "
                "to stress-test this claim against counter-evidence. Run at most 1 library search "
                "(`search_papers`) and 2 targeted external searches (`paper_search_*` MCP tools or "
                "`search_web`) in parallel to find contradicting studies, failed replications, "
                "meta-analyses with null or opposite effects, methodological critiques, confounders, "
                "or scope limitations. Stay tightly budgeted (finish searching within 2-3 turns and "
                "immediately call `present_answer` well before the turn limit). Compare study designs "
                "and sample sizes objectively, clearly distinguish library papers from external studies "
                "with titles/years/DOIs or URLs, and deliver a balanced verdict on whether the claim "
                "holds, is nuanced, or is contested."
            )
            if challenge_fact_id and self.fact_store is not None:
                effective += (
                    " If the evidence shows that specific wording or a label of this fact is wrong, "
                    "call `submit_fact_challenge` once, just before `present_answer`, to save the "
                    "correction for review. Many facts are fine: if the claim holds as worded and "
                    "you only found ordinary study limitations, do not call it. Never say the "
                    "shared fact was changed.]"
                )
            else:
                effective += "]"
        elif search_mode == "web":
            effective = (
                f"{effective}\n\n"
                "[Requested follow-up action (search_mode=web): The user clicked 'Search Internet'. "
                "Search the live internet using `search_web` (or your built-in Google Search grounding) "
                "and `web_fetch(url)` if needed to answer their question thoroughly. Clearly distinguish "
                "external web findings from the user's paper library and cite source URLs.]"
            )
        elif search_mode == "academic":
            effective = (
                f"{effective}\n\n"
                "[Requested follow-up action (search_mode=academic): The user clicked 'Search Academic Papers'. "
                "Use your external `paper_search_*` MCP tools (arXiv, PubMed, Semantic Scholar, OpenAlex, "
                "Crossref, etc.) to search external academic databases for relevant papers on this topic. "
                "Summarize the most relevant findings with titles, years, authors, and DOIs/URLs, and note "
                "which papers can be ingested into their library.]"
            )
        elif routing is not None and routing.route == "web_research":
            effective = (
                f"{effective}\n\n"
                "[Context from Gemini Decision 1 Router (route=web_research): "
                "Use your built-in web search and `web_fetch(url)` to look up current "
                "information or external papers on the web, and cite the source URLs.]"
            )
        if paper_ids:
            scoped_list = ", ".join(paper_ids)
            effective = (
                f"{effective}\n\n"
                f"[User paper scope filter: Restrict retrieval to paper_id(s): {scoped_list}. "
                "Retrieve them via `search_papers` and/or `read_paper(paper_id)` in DynamoDBStorage.]"
            )
        return effective

    def _build_request_watchdog(
        self,
        *,
        deep_mode: bool = False,
    ) -> tuple[ResettableDeadline, Callable[[float], None]]:
        """Build a request-level deadline that extends when image_generation_agent iterates."""
        base_timeout = float(
            self.settings.deep_mode_request_timeout_seconds
            if deep_mode
            else self.settings.request_timeout_seconds
        )
        max_extended = min(
            base_timeout
            + float(self.settings.image_agent_timeout_seconds)
            * max(1, int(self.settings.image_agent_max_iterations)),
            max(base_timeout, IMAGE_AGENT_MAX_TOTAL_TIMEOUT_SECONDS),
        )
        # Keep a post-tool buffer (up to 30s) so paper_agent can finish composing its reply.
        post_tool_margin = min(30.0, base_timeout * 0.5)
        watchdog = ResettableDeadline(
            iteration_timeout=base_timeout,
            max_total_timeout=max_extended,
        )

        def _extend_for_subagent(remaining_seconds: float) -> None:
            watchdog.extend_to_at_least(remaining_seconds, margin_seconds=post_tool_margin)

        return watchdog, _extend_for_subagent

    async def invoke(
        self,
        prompt: str,
        *,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None = None,
        images: list[dict[str, Any]] | None = None,
        model_id: str | None = None,
        deep_mode: bool = False,
        search_mode: SearchFollowUpMode | None = None,
        challenge_mode: bool = False,
        challenge_fact_id: str | None = None,
        loaded_fact: dict[str, Any] | None = None,
        request_id: str | None = None,
        cancel_signal: threading.Event | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> InvocationOutput:
        """Execute a single-agent invocation using strands-dynamodb-storage as the sole paper retriever."""
        started_ms = int(time.time() * 1000)
        trace_id = request_id or uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = cancel_signal or threading.Event()
        request_watchdog, extend_request_deadline = self._build_request_watchdog(
            deep_mode=deep_mode
        )
        effective_max_turns = (
            self.settings.deep_mode_max_turns if deep_mode else self.settings.orchestrator_max_turns
        )
        effective_max_total_tokens = (
            self.settings.deep_mode_max_total_tokens
            if deep_mode
            else self.settings.max_total_tokens
        )
        effective_max_tool_calls = (
            self.settings.deep_mode_max_tool_calls
            if deep_mode
            else self.settings.max_tool_calls_per_invocation
        )
        effective_timeout_s = float(
            self.settings.deep_mode_request_timeout_seconds
            if deep_mode
            else self.settings.request_timeout_seconds
        )
        active_sandbox: Sandbox | None = None
        effective_provider, effective_model_id = self.model_factory.resolve_effective_model(
            role="orchestrator",
            model_id_override=model_id,
        )
        inline_pdf_bytes = self.model_factory.supports_inline_pdf_blocks(model_id)
        follow_up_inbox = self.follow_ups.open(user_id=user_id, session_id=session_id)
        try:
            # Focused Decision 1 pre-flight: safety gate, external MCP routing, and skills
            # (library RAG is agentic and triggered on-demand via the search_papers tool).
            prewarmed_mcp = self._prewarm_paper_search_mcp(
                search_mode=search_mode, challenge_mode=challenge_mode
            )
            routing = await self._run_query_router(
                wm,
                prompt=prompt,
                images=images,
                explicit_paper_ids=paper_ids,
            )
            block_reason = self._routing_block_reason(routing)
            if block_reason is not None and routing is not None:
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ask",
                        status="rejected",
                        started_at_ms=started_ms,
                        session_id=session_id,
                        user_id=user_id,
                        input_summary=prompt,
                        output_summary=block_reason,
                        error=block_reason,
                        metrics={"decisions": {"routing": routing.to_dict()}},
                    )
                )
                return InvocationOutput(
                    answer=block_reason,
                    stop_reason="rejected",
                    session_id=session_id,
                    user_id=user_id,
                    loop_trace=wm.get_trace(),
                    metrics={"decisions": {"routing": routing.to_dict()}},
                    decisions={"routing": routing.to_dict()},
                )

            if challenge_mode:
                wm.record_trace(
                    "paper_agent",
                    "middleware",
                    "FactChallengeChatTriggered",
                    fact_id=challenge_fact_id or "",
                )
            effective_prompt = self._build_effective_prompt(
                prompt,
                routing=routing,
                paper_ids=paper_ids,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
                challenge_fact_id=challenge_fact_id,
                loaded_fact=loaded_fact,
            )
            if routing is not None:
                record_pre_screened_inputs(wm, texts=[prompt, effective_prompt], images=images)

            active_sandbox = self._resolve_sandbox(session_id)
            include_mcp = _should_attach_paper_search_mcp(
                prompt,
                routing=routing,
                images=images,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
            )
            include_web_search_tool = (
                (search_mode == "web" or challenge_mode)
                and self.settings.enable_web_search
                and effective_provider != "gemini"
            )
            tools = self._build_qa_tools(
                paper_ids=paper_ids,
                http_client=http_client,
                active_sandbox=active_sandbox,
                inline_pdf_bytes=inline_pdf_bytes,
                include_paper_search_mcp=include_mcp,
                include_web_search_tool=include_web_search_tool,
                challenge_fact_id=challenge_fact_id if challenge_mode else None,
            )
            preactivated: list[str] | None = None
            if routing is not None:
                if routing.selected_skills:
                    preactivated = list(routing.selected_skills)
                elif routing.load_learning_skill:
                    preactivated = ["interactive-learning"]

            def _build_agent() -> Agent:
                return self._build_paper_agent(
                    tools=tools,
                    working_memory=wm,
                    memory_manager=None,
                    session_id=session_id,
                    user_id=user_id,
                    enable_web_search=self.settings.enable_web_search,
                    sandbox=active_sandbox,
                    preactivated_skills=preactivated,
                    max_tool_calls=effective_max_tool_calls,
                    max_turns=effective_max_turns,
                    enable_todos=not challenge_mode,
                    deep_mode=deep_mode,
                    goal_user_prompt=prompt,
                    goal_timeout_seconds=effective_timeout_s,
                    goal_remaining_seconds_fn=lambda: request_watchdog.remaining,
                    model_id_override=model_id,
                    follow_up_inbox=follow_up_inbox,
                    on_follow_up_applied=lambda: request_watchdog.reset("user_follow_up"),
                )

            agent = await self._build_agent_with_mcp(
                _build_agent, wm, include_mcp=include_mcp, prewarmed=prewarmed_mcp
            )

            invocation_state: dict[str, Any] = {
                WORKING_MEMORY_STATE_KEY: wm,
                "user_id": user_id,
                "session_id": session_id,
                "paper_ids": paper_ids,
                "deep_mode": deep_mode,
                "request_id": trace_id,
                IMAGE_DEADLINE_RESET_CALLBACK_KEY: extend_request_deadline,
            }
            limits: Limits = {
                "turns": effective_max_turns,
                "total_tokens": effective_max_total_tokens,
            }

            prompt_input: Any = effective_prompt
            if images:
                image_blocks: list[dict[str, Any]] = []
                for img in images[:4]:
                    raw = img.get("bytes")
                    fmt = "png" if img.get("content_type") == "image/png" else "jpeg"
                    if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
                        image_blocks.append(
                            {"image": {"format": fmt, "source": {"bytes": bytes(raw)}}}
                        )
                if image_blocks:
                    prompt_input = [{"text": effective_prompt}, *image_blocks]

            resolved_ctx_limit_fn = getattr(
                self.model_factory, "resolve_context_window_limit", None
            )
            resolved_ctx_limit = (
                int(resolved_ctx_limit_fn(model_id or self.settings.active_model_id))
                if callable(resolved_ctx_limit_fn)
                else int(self.settings.model_context_window_limit)
            )
            max_continuations = (
                self.settings.max_token_budget_continuations if effective_max_turns > 1 else 0
            )
            continuation_attempt = 0
            current_prompt_input = prompt_input
            current_idempotency = request_id
            while True:
                coro = agent.invoke_async(
                    current_prompt_input,
                    invocation_state=invocation_state,
                    idempotency_token=current_idempotency,
                    cancel_signal=signal,
                    limits=limits,
                )
                try:
                    result = await run_with_resettable_deadline(
                        coro,
                        request_watchdog,
                        cancel_signal=signal,
                    )
                except TimeoutError:
                    signal.set()
                    raise

                pass_stop_reason = str(getattr(result, "stop_reason", "") or "")
                pass_text = str(result).strip()
                has_structured = isinstance(wm.get("structured_answer"), dict)
                if (
                    pass_stop_reason == "limit_total_tokens"
                    and not pass_text
                    and not has_structured
                    and continuation_attempt < max_continuations
                    and request_watchdog.remaining > 12.0
                ):
                    continuation_attempt += 1
                    await auto_compact_agent_context(
                        agent,
                        wm=wm,
                        invocation_state=invocation_state,
                        default_context_window_limit=resolved_ctx_limit,
                        compaction_threshold=self.settings.context_compression_threshold,
                        advisory_threshold=self.settings.context_compaction_advisory_threshold,
                        max_turns=effective_max_turns,
                        deep_mode=deep_mode,
                        reason="limit_total_tokens",
                        continuation_index=continuation_attempt,
                    )
                    current_prompt_input = build_token_budget_continuation_prompt(
                        wm,
                        continuation_index=continuation_attempt,
                    )
                    current_idempotency = (
                        f"{request_id}-cont-{continuation_attempt}" if request_id else None
                    )
                    continue
                break

            # No model call is left to pick up more messages; later ones become the next turn.
            follow_up_inbox.close()
            full_prompt = prompt_with_follow_ups(wm, prompt)
            metrics_summary = _extract_compact_metrics(result)
            metrics_summary["deep_mode"] = deep_mode
            latest_budget = wm.get("latest_context_budget")
            if isinstance(latest_budget, dict):
                metrics_summary["context_budget"] = {
                    "tokens_used": latest_budget.get("tokens_used"),
                    "context_window_limit": latest_budget.get("context_window_limit"),
                    "utilization_pct": latest_budget.get("utilization_pct"),
                    "turn": latest_budget.get("turn"),
                    "max_turns": latest_budget.get("max_turns"),
                }
            retrieval_summary = self._summarize_retrieval_telemetry(wm)
            if retrieval_summary is not None:
                metrics_summary["retrieval"] = retrieval_summary

            raw_structured = wm.get("structured_answer")
            structured_answer = (
                StructuredAnswer.model_validate(raw_structured)
                if isinstance(raw_structured, dict)
                else None
            )
            structured_answer = await self._ground_structured_answer(
                wm,
                structured_answer,
                explicit_paper_ids=paper_ids,
            )

            visuals = self._collect_answer_visuals(
                wm,
                structured_answer=structured_answer,
                active_sandbox=active_sandbox,
            )
            if structured_answer is not None:
                structured_answer = structured_answer.model_copy(update={"visuals": visuals})

            stop_reason = str(getattr(result, "stop_reason", "") or "")
            answer = str(result).strip()
            if not answer and structured_answer is not None:
                answer = structured_answer.short_answer
            if not answer:
                answer = _build_limit_stop_fallback_answer(wm, stop_reason=stop_reason)

            cited_paper_ids, sources_payload = await self._collect_cited_paper_ids_and_sources(
                wm,
                structured_answer=structured_answer,
            )
            decisions_payload: dict[str, Any] = {}
            if routing is not None:
                decisions_payload["routing"] = routing.to_dict()
            safety_summary = build_safety_guard_summary(wm)
            if safety_summary is not None:
                decisions_payload["safety_guard"] = safety_summary
            goal_summary = build_goal_completion_summary(wm)
            if goal_summary is not None:
                decisions_payload["goal_completion"] = goal_summary
            safety_blocked_reason = wm.get("safety_blocked_reason")
            if safety_blocked_reason:
                claim_verif, answer_sufficiency = None, None
            else:
                claim_verif, answer_sufficiency = await asyncio.gather(
                    self._run_claim_verification_bounded(
                        wm,
                        answer=answer,
                        cited_paper_ids=cited_paper_ids,
                        structured_answer=structured_answer,
                    ),
                    self._run_answer_sufficiency_bounded(
                        wm,
                        prompt=full_prompt,
                        answer=answer,
                        cited_paper_ids=cited_paper_ids,
                        structured_answer=structured_answer,
                        search_mode=search_mode,
                    ),
                )
            if claim_verif is not None:
                decisions_payload["claim_verification"] = claim_verif
            if answer_sufficiency is not None:
                decisions_payload["answer_sufficiency"] = answer_sufficiency
            if decisions_payload:
                metrics_summary["decisions"] = decisions_payload

            saved_ids = list(wm.get("saved_paper_ids") or [])
            ingested_papers: list[PaperMetadata] = []
            if saved_ids:
                loaded_saved = await asyncio.gather(
                    *(self.paper_store.aget(str(sid)) for sid in saved_ids),
                    return_exceptions=True,
                )
                for loaded in loaded_saved:
                    if loaded is not None and not isinstance(loaded, BaseException):
                        ingested_papers.append(sanitize_paper_for_user(loaded.metadata, user_id))

            input_summary = (
                f"{full_prompt} (+{len(images)} image(s))" if images else full_prompt
            )
            trace_status = "rejected" if safety_blocked_reason else "ok"
            trace_record = self._build_trace_record(
                wm,
                trace_id=trace_id,
                action="ask",
                status=trace_status,
                started_at_ms=started_ms,
                session_id=session_id,
                user_id=user_id,
                input_summary=input_summary,
                output_summary=answer,
                error=str(safety_blocked_reason) if safety_blocked_reason else None,
                sources=sources_payload,
                metrics=metrics_summary,
            )
            notebooks_snapshot = _sanitize_json_safe(wm.get_notebooks())
            session_state_snapshot = _sanitize_json_safe(wm.get_session_state())
            stash_snapshot = {
                k: _sanitize_json_safe(v)
                for k, v in wm.snapshot().items()
                if not k.startswith("_")
            }
            await asyncio.gather(
                asyncio.to_thread(self._save_trace, trace_record),
                asyncio.to_thread(
                    self._save_chat_turn,
                    user_id=user_id,
                    session_id=session_id,
                    user_text=input_summary,
                    assistant_text=answer,
                    started_at_ms=started_ms,
                    structured_answer=structured_answer,
                    visuals=visuals,
                    model_id=effective_model_id,
                    decisions=decisions_payload,
                    trace_count=len(wm.get_trace()),
                    notebooks=notebooks_snapshot,
                    session_state=session_state_snapshot,
                    stash=stash_snapshot,
                ),
                self._record_chat_interests(
                    user_id=user_id,
                    prompt=full_prompt,
                    structured_answer=structured_answer,
                    read_paper_ids=list(wm.get("read_paper_ids") or []),
                ),
            )
            if ingested_papers:
                await self._post_ingest_paper_hooks(
                    ingested_papers,
                    user_id=user_id,
                    http_client=http_client,
                    parent_trace_id=trace_id,
                    trigger="ask",
                )
            return InvocationOutput(
                answer=answer,
                stop_reason="rejected" if safety_blocked_reason else str(result.stop_reason),
                session_id=session_id,
                user_id=user_id,
                structured_answer=structured_answer,
                visuals=visuals,
                sources=sources_payload,
                loop_trace=wm.get_trace(),
                metrics=metrics_summary,
                decisions=decisions_payload,
                notebooks=notebooks_snapshot,
                session_state=session_state_snapshot,
                stash=stash_snapshot,
                ingested_papers=ingested_papers,
                model_id=effective_model_id,
            )
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError)
            full_prompt = prompt_with_follow_ups(wm, prompt)
            err_msg = (
                "Agent invocation timed out."
                if is_timeout
                else f"{type(exc).__name__}: {exc}"
            )
            err_metrics: dict[str, Any] = {
                "model_id": effective_model_id,
                "stop_reason": "timeout" if is_timeout else type(exc).__name__,
            }
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ask",
                    status="error",
                    started_at_ms=started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=full_prompt,
                    error=err_msg,
                    metrics=err_metrics,
                )
            )
            self._save_error_chat_turn(
                wm=wm,
                user_id=user_id,
                session_id=session_id,
                user_text=(
                    f"{full_prompt} (+{len(images)} image(s))" if images else full_prompt
                ),
                err_msg=err_msg,
                is_timeout=is_timeout,
                started_at_ms=started_ms,
                model_id=effective_model_id,
            )
            raise
        finally:
            self.follow_ups.close(follow_up_inbox, user_id=user_id, session_id=session_id)
            await close_sandbox(active_sandbox)

    def _friendly_tool_label(self, tool_name: str) -> str:
        labels = {
            "search_papers": "Searching the paper library",
            "read_paper": "Reading research paper / figure from DynamoDBStorage",
            "search_facts": "Searching extracted facts",
            "note_paper": "Noting what the paper showed",
            "get_library_overview": "Checking paper library overview",
            "submit_fact_challenge": "Saving the challenge for review",
            "present_answer": "Building plain-English summary, caveats & sources",
            "inspect_webpage": "Inspecting paper webpage",
            "lookup_open_access_pdf": "Searching open-access PDFs",
            "download_and_preview_paper": "Downloading & previewing paper",
            "save_paper": "Saving & indexing paper + figures in DynamoDBStorage",
            "search_web": "Searching the internet (Google Search)",
            "connect_paper_search": "Connecting external academic search",
            "web_fetch": "Fetching web research page",
            "notebook": "Updating research notebook",
            "todo_write": "Updating goal task checklist",
            "compact_context": "Compacting context & archiving ctx state",
            "read_context_state": "Reading outsourced ctx state",
            "read": "Inspecting staged paper file",
            "acquire_paper": "Downloading & verifying paper via paper_download_agent",
            "enqueue_paper_downloads": "Queueing background downloads via paper_download_agent",
            "generate_image": "Generating & visually critiquing image via image_generation_agent",
            "python_repl": "Running Python in isolated sandbox",
            "skills": "Loading agent skill",
        }
        return labels.get(tool_name, f"Running {tool_name}")

    def _friendly_tool_input(self, tool_name: str, tool_input: Any) -> str:
        if not isinstance(tool_input, dict):
            return ""
        if tool_name == "acquire_paper":
            title = str(tool_input.get("title") or "").strip()
            url = str(tool_input.get("url") or "").strip()
            target = title or url
            return f"Acquiring '{target[:90]}'" if target else "Acquiring paper"
        if tool_name == "enqueue_paper_downloads":
            papers = tool_input.get("papers")
            count = len(papers) if isinstance(papers, list) else 0
            label = str(tool_input.get("source_label") or "").strip()
            if count:
                return f"Queueing {count} paper(s)" + (f" ({label[:50]})" if label else "")
            return "Queueing papers for background download"
        if tool_name == "generate_image":
            req = str(tool_input.get("request") or "").strip()
            style = str(tool_input.get("style") or "auto").strip()
            if req:
                return f"[{style}] {req[:90]}"
            return f"Generating {style} image"
        if tool_name == "get_library_overview":
            parts: list[str] = []
            if tool_input.get("mine_only"):
                parts.append("my papers")
            limit = tool_input.get("recent_papers_limit")
            if isinstance(limit, int) and limit > 0:
                parts.append(f"last {limit} papers")
            if tool_input.get("force_refresh"):
                parts.append("fresh")
            return ", ".join(parts) if parts else "Totals, recent papers & facts"
        if tool_name == "search_papers":
            query = str(tool_input.get("query") or "").strip()
            mode = str(tool_input.get("mode") or "hybrid").strip()
            if not query:
                return ""
            return f"Query: '{query[:100]}'" + (f" ({mode})" if mode != "hybrid" else "")
        if tool_name == "read_paper":
            pid = str(tool_input.get("paper_id") or "").strip()
            aid = str(tool_input.get("asset_id") or "").strip()
            pages = str(tool_input.get("pages") or "").strip()
            if pid and aid:
                return f"Paper {pid} (visual {aid})"
            if pid and pages:
                return f"Paper {pid} (pages {pages})"
            return f"Paper ID: {pid}" if pid else ""
        if tool_name == "search_facts":
            return f"Query: '{str(tool_input.get('query') or '').strip()[:100]}'"
        if tool_name == "note_paper":
            return str(tool_input.get("note") or "").strip()[:160]
        if tool_name == "present_answer":
            evals = tool_input.get("paper_evaluations")
            count = len(evals) if isinstance(evals, list) else 0
            if count:
                return f"Rating {count} {'paper' if count == 1 else 'papers'} & formatting UI cards"
            return "Formatting plain-English UI cards"
        if tool_name == "notebook":
            mode = str(tool_input.get("mode") or "").strip()
            nb_name = str(tool_input.get("name") or "default").strip()
            return f"{mode} notebook '{nb_name}'" if mode else f"notebook '{nb_name}'"
        if tool_name == "todo_write":
            todos = tool_input.get("todos")
            if isinstance(todos, list):
                done_count = sum(1 for t in todos if isinstance(t, dict) and t.get("status") == "completed")
                return f"Goal checklist: {done_count}/{len(todos)} done"
            return "Updating goal checklist"
        if tool_name == "compact_context":
            entries = tool_input.get("state_entries")
            count = len(entries) if isinstance(entries, dict) else 0
            return (
                f"Archiving {count} ctx key(s) & summarizing older turns"
                if count
                else "Summarizing older turns & updating ctx pointers"
            )
        if tool_name == "read_context_state":
            key = str(tool_input.get("key") or "").strip()
            return f"Key: '{key}'" if key else "Listing archived ctx state keys"
        if tool_name == "read":
            path = str(tool_input.get("path") or tool_input.get("file_path") or "").strip()
            return f"Reading {path[-90:]}" if path else "Reading staged paper file"
        if tool_name == "python_repl":
            code = str(tool_input.get("code") or "").strip()
            first_line = next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
            return first_line[:100] if first_line else "Executing Python snippet"
        if tool_name in {"inspect_webpage", "download_and_preview_paper", "web_fetch"}:
            url = str(tool_input.get("url") or "").strip()
            return url[:120] if url else ""
        if tool_name == "save_paper":
            title = str(tool_input.get("title") or "").strip()
            return f"Saving '{title[:90]}'" if title else "Saving extracted paper"
        if tool_name == "search_web":
            query = str(tool_input.get("query") or "").strip()
            return f"Searching web: {query[:90]}" if query else "Searching the internet"
        if tool_name == "lookup_open_access_pdf":
            query = str(tool_input.get("query") or tool_input.get("doi") or "").strip()
            return f"Searching OA PDF: {query[:90]}" if query else "Searching open-access PDFs"
        return ""

    async def invoke_stream(
        self,
        prompt: str,
        *,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None = None,
        images: list[dict[str, Any]] | None = None,
        model_id: str | None = None,
        deep_mode: bool = False,
        search_mode: SearchFollowUpMode | None = None,
        challenge_mode: bool = False,
        challenge_fact_id: str | None = None,
        loaded_fact: dict[str, Any] | None = None,
        request_id: str | None = None,
        cancel_signal: threading.Event | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live agent thinking, tool calls, structured answer UI, visuals, decisions, and text tokens."""
        started_ms = int(time.time() * 1000)
        trace_id = request_id or uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = cancel_signal or threading.Event()
        request_watchdog, extend_request_deadline = self._build_request_watchdog(
            deep_mode=deep_mode
        )
        effective_max_turns = (
            self.settings.deep_mode_max_turns if deep_mode else self.settings.orchestrator_max_turns
        )
        effective_max_total_tokens = (
            self.settings.deep_mode_max_total_tokens
            if deep_mode
            else self.settings.max_total_tokens
        )
        effective_max_tool_calls = (
            self.settings.deep_mode_max_tool_calls
            if deep_mode
            else self.settings.max_tool_calls_per_invocation
        )
        effective_timeout_s = float(
            self.settings.deep_mode_request_timeout_seconds
            if deep_mode
            else self.settings.request_timeout_seconds
        )
        effective_provider, effective_model_id = self.model_factory.resolve_effective_model(
            role="orchestrator",
            model_id_override=model_id,
        )
        inline_pdf_bytes = self.model_factory.supports_inline_pdf_blocks(model_id)

        yield {
            "type": "status",
            "phase": "thinking",
            "message": (
                f"Deep Mode active (up to {effective_max_turns} turns) — checking request safety & tools..."
                if deep_mode
                else "Checking request safety & preparing agent tools..."
            ),
            "session_id": session_id,
            "timestamp_ms": int(time.time() * 1000),
        }

        tool_names_by_id: dict[str, str] = {}
        started_tool_ids: set[str] = set()
        emitted_structured = False
        final_result: Any = None
        cycle_num = 0
        seen_reasoning_via_top_level = False
        active_sandbox: Sandbox | None = None
        short_answer_extractor: _ShortAnswerStreamExtractor | None = None
        emitted_any_text = False
        streamed_present_answer_text = False
        pending_goal_events: list[dict[str, Any]] = []

        def _on_context_budget(budget: dict[str, Any]) -> None:
            pending_goal_events.append(
                {
                    "type": "context_budget",
                    "context_budget": _sanitize_json_safe(budget),
                    "timestamp_ms": int(time.time() * 1000),
                }
            )

        def _on_goal_decision(decision: GoalCompletionDecision, will_resume: bool) -> None:
            nonlocal emitted_structured
            if will_resume:
                emitted_structured = False
                open_preview = (
                    "; ".join(decision.open_tasks[:3])
                    if decision.open_tasks
                    else decision.reason
                )
                msg = (
                    f"Decision Model (attempt {decision.attempt}): goals still open — "
                    f"continuing loop ({open_preview})"
                )
            else:
                msg = (
                    f"Decision Model (attempt {decision.attempt}): "
                    + (
                        "all goals verified accomplished."
                        if decision.accomplished
                        else f"stopping ({decision.reason})."
                    )
                )
            pending_goal_events.append(
                {
                    "type": "thinking",
                    "cycle": cycle_num,
                    "message": msg,
                    "timestamp_ms": int(time.time() * 1000),
                }
            )
            goal_summary = build_goal_completion_summary(wm)
            if goal_summary is not None:
                pending_goal_events.append(
                    {
                        "type": "goal_check",
                        "goal_completion": _sanitize_json_safe(goal_summary),
                        "will_resume": will_resume,
                        "timestamp_ms": int(time.time() * 1000),
                    }
                )

        def _on_follow_up_event(event: dict[str, Any]) -> None:
            pending_goal_events.append({**event, "timestamp_ms": int(time.time() * 1000)})

        follow_up_inbox = self.follow_ups.open(user_id=user_id, session_id=session_id)
        try:
            prewarmed_mcp = self._prewarm_paper_search_mcp(
                search_mode=search_mode, challenge_mode=challenge_mode
            )
            routing = await self._run_query_router(
                wm,
                prompt=prompt,
                images=images,
                explicit_paper_ids=paper_ids,
            )
            block_reason = self._routing_block_reason(routing)
            if block_reason is not None and routing is not None:
                self._save_trace(
                    self._build_trace_record(
                        wm,
                        trace_id=trace_id,
                        action="ask",
                        status="rejected",
                        started_at_ms=started_ms,
                        session_id=session_id,
                        user_id=user_id,
                        input_summary=prompt,
                        output_summary=block_reason,
                        error=block_reason,
                        metrics={"decisions": {"routing": routing.to_dict()}},
                    )
                )
                yield {
                    "type": "done",
                    "response": block_reason,
                    "answer": block_reason,
                    "session_id": session_id,
                    "sources": [],
                    "decisions": {"routing": routing.to_dict()},
                    "metrics": {"decisions": {"routing": routing.to_dict()}},
                    "loop_trace": [entry.to_dict() for entry in wm.get_trace()],
                    "timestamp_ms": int(time.time() * 1000),
                }
                return

            if challenge_mode:
                wm.record_trace(
                    "paper_agent",
                    "middleware",
                    "FactChallengeChatTriggered",
                    fact_id=challenge_fact_id or "",
                )
                yield {
                    "type": "status",
                    "session_id": session_id,
                    "message": "Searching library and external literature for counter-evidence...",
                    "timestamp_ms": int(time.time() * 1000),
                }
            effective_prompt = self._build_effective_prompt(
                prompt,
                routing=routing,
                paper_ids=paper_ids,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
                challenge_fact_id=challenge_fact_id,
                loaded_fact=loaded_fact,
            )
            if routing is not None:
                record_pre_screened_inputs(wm, texts=[prompt, effective_prompt], images=images)
            if routing is not None:
                skills_label = (
                    ", ".join(routing.selected_skills) if routing.selected_skills else "none"
                )
                yield {
                    "type": "thinking",
                    "cycle": 0,
                    "message": (
                        f"Decision Model: external_search={'on' if (routing.needs_external_search or challenge_mode) else 'off'}, "
                        f"skills=[{skills_label}]"
                    ),
                    "timestamp_ms": int(time.time() * 1000),
                }

            active_sandbox = self._resolve_sandbox(session_id)
            include_mcp = _should_attach_paper_search_mcp(
                prompt,
                routing=routing,
                images=images,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
            )
            include_web_search_tool = (
                (search_mode == "web" or challenge_mode)
                and self.settings.enable_web_search
                and effective_provider != "gemini"
            )
            tools = self._build_qa_tools(
                paper_ids=paper_ids,
                http_client=http_client,
                active_sandbox=active_sandbox,
                inline_pdf_bytes=inline_pdf_bytes,
                include_paper_search_mcp=include_mcp,
                include_web_search_tool=include_web_search_tool,
                challenge_fact_id=challenge_fact_id if challenge_mode else None,
            )
            preactivated: list[str] | None = None
            if routing is not None:
                if routing.selected_skills:
                    preactivated = list(routing.selected_skills)
                elif routing.load_learning_skill:
                    preactivated = ["interactive-learning"]

            def _build_agent() -> Agent:
                return self._build_paper_agent(
                    tools=tools,
                    working_memory=wm,
                    memory_manager=None,
                    session_id=session_id,
                    user_id=user_id,
                    enable_web_search=self.settings.enable_web_search,
                    sandbox=active_sandbox,
                    preactivated_skills=preactivated,
                    max_tool_calls=effective_max_tool_calls,
                    max_turns=effective_max_turns,
                    enable_todos=not challenge_mode,
                    deep_mode=deep_mode,
                    goal_user_prompt=prompt,
                    goal_timeout_seconds=effective_timeout_s,
                    goal_remaining_seconds_fn=lambda: request_watchdog.remaining,
                    on_goal_decision=_on_goal_decision,
                    on_context_budget=_on_context_budget,
                    model_id_override=model_id,
                    follow_up_inbox=follow_up_inbox,
                    on_follow_up_event=_on_follow_up_event,
                    on_follow_up_applied=lambda: request_watchdog.reset("user_follow_up"),
                )

            agent = await self._build_agent_with_mcp(
                _build_agent, wm, include_mcp=include_mcp, prewarmed=prewarmed_mcp
            )

            invocation_state: dict[str, Any] = {
                WORKING_MEMORY_STATE_KEY: wm,
                "user_id": user_id,
                "session_id": session_id,
                "paper_ids": paper_ids,
                "deep_mode": deep_mode,
                "request_id": trace_id,
                IMAGE_DEADLINE_RESET_CALLBACK_KEY: extend_request_deadline,
            }
            limits: Limits = {
                "turns": effective_max_turns,
                "total_tokens": effective_max_total_tokens,
            }

            prompt_input: Any = effective_prompt
            if images:
                image_blocks: list[dict[str, Any]] = []
                for img in images[:4]:
                    raw = img.get("bytes")
                    fmt = "png" if img.get("content_type") == "image/png" else "jpeg"
                    if isinstance(raw, (bytes, bytearray)) and len(raw) > 0:
                        image_blocks.append(
                            {"image": {"format": fmt, "source": {"bytes": bytes(raw)}}}
                        )
                if image_blocks:
                    prompt_input = [{"text": effective_prompt}, *image_blocks]

            async def _stream_agent_passes() -> AsyncIterator[Any]:
                nonlocal final_result
                resolved_ctx_limit_fn = getattr(
                    self.model_factory, "resolve_context_window_limit", None
                )
                resolved_ctx_limit = (
                    int(resolved_ctx_limit_fn(model_id or self.settings.active_model_id))
                    if callable(resolved_ctx_limit_fn)
                    else int(self.settings.model_context_window_limit)
                )
                max_continuations = (
                    self.settings.max_token_budget_continuations if effective_max_turns > 1 else 0
                )
                continuation_attempt = 0
                current_prompt_input = prompt_input
                current_idempotency = request_id
                while True:
                    pass_result: Any = None
                    async for raw_item in agent.stream_async(
                        current_prompt_input,
                        invocation_state=invocation_state,
                        idempotency_token=current_idempotency,
                        cancel_signal=signal,
                        limits=limits,
                    ):
                        if isinstance(raw_item, dict) and "result" in raw_item:
                            pass_result = raw_item["result"]
                            final_result = pass_result
                        yield raw_item

                    pass_stop_reason = str(getattr(pass_result, "stop_reason", "") or "")
                    pass_text = str(pass_result).strip() if pass_result is not None else ""
                    has_structured = isinstance(wm.get("structured_answer"), dict)
                    if (
                        pass_stop_reason == "limit_total_tokens"
                        and not pass_text
                        and not has_structured
                        and continuation_attempt < max_continuations
                        and request_watchdog.remaining > 12.0
                    ):
                        continuation_attempt += 1
                        compact_info = await auto_compact_agent_context(
                            agent,
                            wm=wm,
                            invocation_state=invocation_state,
                            default_context_window_limit=resolved_ctx_limit,
                            compaction_threshold=self.settings.context_compression_threshold,
                            advisory_threshold=self.settings.context_compaction_advisory_threshold,
                            max_turns=effective_max_turns,
                            deep_mode=deep_mode,
                            reason="limit_total_tokens",
                            continuation_index=continuation_attempt,
                        )
                        yield {
                            "_auto_compact_event": True,
                            "continuation_index": continuation_attempt,
                            "compact_info": compact_info,
                        }
                        current_prompt_input = build_token_budget_continuation_prompt(
                            wm,
                            continuation_index=continuation_attempt,
                        )
                        current_idempotency = (
                            f"{request_id}-cont-{continuation_attempt}" if request_id else None
                        )
                        continue
                    break

            async for ev in _stream_agent_passes():
                if request_watchdog.remaining <= 0.0:
                    signal.set()
                    raise TimeoutError("Agent invocation timed out.")

                if not isinstance(ev, dict):
                    continue

                if ev.get("_auto_compact_event"):
                    compact_info = ev.get("compact_info") or {}
                    budget_after = compact_info.get("budget")
                    now_ms = int(time.time() * 1000)
                    yield {
                        "type": "thinking",
                        "cycle": cycle_num,
                        "message": "Token budget reached — compacting context and continuing automatically...",
                        "timestamp_ms": now_ms,
                    }
                    if isinstance(budget_after, dict):
                        yield {
                            "type": "context_budget",
                            **budget_after,
                            "timestamp_ms": now_ms,
                        }
                    yield {
                        "type": "session_state",
                        "notebooks": _sanitize_json_safe(wm.get_notebooks()),
                        "session_state": _sanitize_json_safe(wm.get_session_state()),
                        "timestamp_ms": now_ms,
                    }
                    continue

                if ev.get("start_event_loop"):
                    cycle_num += 1
                    yield {
                        "type": "thinking",
                        "cycle": cycle_num,
                        "message": (
                            "Analyzing your question..."
                            if cycle_num == 1
                            else "Synthesizing findings from the papers..."
                        ),
                        "timestamp_ms": int(time.time() * 1000),
                    }

                # Live reasoning / thinking tokens (Gemini thinking_config or Claude thinking)
                top_reasoning = ev.get("reasoningText")
                if isinstance(top_reasoning, str) and top_reasoning:
                    seen_reasoning_via_top_level = True
                    yield {
                        "type": "thinking_delta",
                        "delta": top_reasoning,
                        "timestamp_ms": int(time.time() * 1000),
                    }

                raw_ev = ev.get("event")
                if isinstance(raw_ev, dict):
                    cb_start = raw_ev.get("contentBlockStart")
                    if isinstance(cb_start, dict):
                        tool_use = cb_start.get("start", {}).get("toolUse")
                        if isinstance(tool_use, dict):
                            tu_id = str(tool_use.get("toolUseId") or uuid.uuid4().hex[:8])
                            tu_name = str(tool_use.get("name") or "tool")
                            tool_names_by_id[tu_id] = tu_name
                            if tu_name == "present_answer":
                                short_answer_extractor = _ShortAnswerStreamExtractor()
                            if tu_id not in started_tool_ids:
                                started_tool_ids.add(tu_id)
                                yield {
                                    "type": "tool_start",
                                    "tool_use_id": tu_id,
                                    "tool_name": tu_name,
                                    "label": self._friendly_tool_label(tu_name),
                                    "timestamp_ms": int(time.time() * 1000),
                                }

                    cb_delta = raw_ev.get("contentBlockDelta")
                    if isinstance(cb_delta, dict):
                        delta_obj = cb_delta.get("delta") or {}
                        if isinstance(delta_obj, dict):
                            if not seen_reasoning_via_top_level:
                                rc = delta_obj.get("reasoningContent")
                                if isinstance(rc, dict):
                                    r_text = rc.get("text") or (
                                        rc.get("reasoningText", {}).get("text")
                                        if isinstance(rc.get("reasoningText"), dict)
                                        else ""
                                    )
                                    if isinstance(r_text, str) and r_text:
                                        yield {
                                            "type": "thinking_delta",
                                            "delta": r_text,
                                            "timestamp_ms": int(time.time() * 1000),
                                        }
                            if short_answer_extractor is not None:
                                tu_delta = delta_obj.get("toolUse")
                                if isinstance(tu_delta, dict):
                                    raw_input_chunk = tu_delta.get("input")
                                    if isinstance(raw_input_chunk, str) and raw_input_chunk:
                                        extracted = short_answer_extractor.feed(raw_input_chunk)
                                        if extracted:
                                            if emitted_any_text and not streamed_present_answer_text:
                                                extracted = f"\n\n{extracted}"
                                            streamed_present_answer_text = True
                                            emitted_any_text = True
                                            yield {
                                                "type": "text_delta",
                                                "delta": extracted,
                                                "timestamp_ms": int(time.time() * 1000),
                                            }

                    if "contentBlockStop" in raw_ev:
                        short_answer_extractor = None

                # Live answer text token streaming
                text_chunk = ev.get("data")
                if isinstance(text_chunk, str) and text_chunk:
                    emitted_any_text = True
                    yield {
                        "type": "text_delta",
                        "delta": text_chunk,
                        "timestamp_ms": int(time.time() * 1000),
                    }

                # Complete assistant toolUse (with parsed arguments) or user toolResult
                msg = ev.get("message")
                if isinstance(msg, dict):
                    role = msg.get("role")
                    blocks = msg.get("content", [])
                    if role == "assistant" and isinstance(blocks, list):
                        for block in blocks:
                            if isinstance(block, dict) and "toolUse" in block:
                                tu = block["toolUse"]
                                tu_id = str(tu.get("toolUseId") or "")
                                tu_name = str(tu.get("name") or tool_names_by_id.get(tu_id, "tool"))
                                tool_names_by_id[tu_id] = tu_name
                                detail = self._friendly_tool_input(tu_name, tu.get("input"))
                                if tu_id and tu_id not in started_tool_ids:
                                    started_tool_ids.add(tu_id)
                                    yield {
                                        "type": "tool_start",
                                        "tool_use_id": tu_id,
                                        "tool_name": tu_name,
                                        "label": self._friendly_tool_label(tu_name),
                                        "detail": detail,
                                        "timestamp_ms": int(time.time() * 1000),
                                    }
                                elif detail:
                                    yield {
                                        "type": "tool_update",
                                        "tool_use_id": tu_id,
                                        "tool_name": tu_name,
                                        "detail": detail,
                                        "timestamp_ms": int(time.time() * 1000),
                                    }
                    elif role == "user" and isinstance(blocks, list):
                        for block in blocks:
                            if isinstance(block, dict) and "toolResult" in block:
                                tr = block["toolResult"]
                                tu_id = str(tr.get("toolUseId") or "")
                                tu_name = tool_names_by_id.get(tu_id, "tool")
                                status = str(tr.get("status") or "success")
                                yield {
                                    "type": "tool_end",
                                    "tool_use_id": tu_id,
                                    "tool_name": tu_name,
                                    "status": "error" if status == "error" else "ok",
                                    "timestamp_ms": int(time.time() * 1000),
                                }
                                if tu_name in {"notebook", "compact_context", "todo_write"}:
                                    yield {
                                        "type": "session_state",
                                        "notebooks": _sanitize_json_safe(wm.get_notebooks()),
                                        "session_state": _sanitize_json_safe(
                                            wm.get_session_state()
                                        ),
                                        "timestamp_ms": int(time.time() * 1000),
                                    }
                        raw_sa = wm.get("structured_answer")
                        if not emitted_structured and isinstance(raw_sa, dict):
                            emitted_structured = True
                            validated = StructuredAnswer.model_validate(raw_sa)
                            grounded_prelim = await self._ground_structured_answer(
                                wm,
                                validated,
                                explicit_paper_ids=paper_ids,
                            )
                            if grounded_prelim is not None:
                                validated = grounded_prelim
                            prelim_visuals = self._collect_answer_visuals(
                                wm,
                                structured_answer=validated,
                                active_sandbox=active_sandbox,
                            )
                            validated = validated.model_copy(update={"visuals": prelim_visuals})
                            yield {
                                "type": "structured_answer",
                                "structured_answer": validated.model_dump(),
                                "timestamp_ms": int(time.time() * 1000),
                            }

                if pending_goal_events:
                    while pending_goal_events:
                        yield pending_goal_events.pop(0)

                if "result" in ev:
                    final_result = ev["result"]

            while pending_goal_events:
                yield pending_goal_events.pop(0)

            # No model call is left to pick up more messages; later ones become the next turn.
            follow_up_inbox.close()
            full_prompt = prompt_with_follow_ups(wm, prompt)
            metrics_summary = _extract_compact_metrics(final_result)
            metrics_summary["deep_mode"] = deep_mode
            latest_budget = wm.get("latest_context_budget")
            if isinstance(latest_budget, dict):
                metrics_summary["context_budget"] = {
                    "tokens_used": latest_budget.get("tokens_used"),
                    "context_window_limit": latest_budget.get("context_window_limit"),
                    "utilization_pct": latest_budget.get("utilization_pct"),
                    "turn": latest_budget.get("turn"),
                    "max_turns": latest_budget.get("max_turns"),
                }
            retrieval_summary = self._summarize_retrieval_telemetry(wm)
            if retrieval_summary is not None:
                metrics_summary["retrieval"] = retrieval_summary

            raw_structured = wm.get("structured_answer")
            structured_answer = (
                StructuredAnswer.model_validate(raw_structured)
                if isinstance(raw_structured, dict)
                else None
            )
            structured_answer = await self._ground_structured_answer(
                wm,
                structured_answer,
                explicit_paper_ids=paper_ids,
            )
            visuals = self._collect_answer_visuals(
                wm,
                structured_answer=structured_answer,
                active_sandbox=active_sandbox,
            )
            if structured_answer is not None:
                structured_answer = structured_answer.model_copy(update={"visuals": visuals})

            stop_reason = str(getattr(final_result, "stop_reason", "") or "")
            answer = str(final_result).strip() if final_result is not None else ""
            if not answer and structured_answer is not None:
                answer = structured_answer.short_answer
            if not answer:
                answer = _build_limit_stop_fallback_answer(wm, stop_reason=stop_reason)

            cited_paper_ids, sources_payload = await self._collect_cited_paper_ids_and_sources(
                wm,
                structured_answer=structured_answer,
            )
            decisions_payload: dict[str, Any] = {}
            if routing is not None:
                decisions_payload["routing"] = routing.to_dict()
            safety_summary = build_safety_guard_summary(wm)
            if safety_summary is not None:
                decisions_payload["safety_guard"] = safety_summary
            goal_summary = build_goal_completion_summary(wm)
            if goal_summary is not None:
                decisions_payload["goal_completion"] = goal_summary
            safety_blocked_reason = wm.get("safety_blocked_reason")
            if safety_blocked_reason:
                claim_verif, answer_sufficiency = None, None
            else:
                claim_verif, answer_sufficiency = await asyncio.gather(
                    self._run_claim_verification_bounded(
                        wm,
                        answer=answer,
                        cited_paper_ids=cited_paper_ids,
                        structured_answer=structured_answer,
                    ),
                    self._run_answer_sufficiency_bounded(
                        wm,
                        prompt=full_prompt,
                        answer=answer,
                        cited_paper_ids=cited_paper_ids,
                        structured_answer=structured_answer,
                        search_mode=search_mode,
                    ),
                )
            if claim_verif is not None:
                decisions_payload["claim_verification"] = claim_verif
            if answer_sufficiency is not None:
                decisions_payload["answer_sufficiency"] = answer_sufficiency
            if decisions_payload:
                metrics_summary["decisions"] = decisions_payload

            saved_ids = list(wm.get("saved_paper_ids") or [])
            ingested_papers: list[dict[str, Any]] = []
            if saved_ids:
                loaded_saved = await asyncio.gather(
                    *(self.paper_store.aget(str(sid)) for sid in saved_ids),
                    return_exceptions=True,
                )
                for loaded in loaded_saved:
                    if loaded is not None and not isinstance(loaded, BaseException):
                        ingested_papers.append(
                            sanitize_paper_for_user(loaded.metadata, user_id).model_dump()
                        )
            input_summary = f"{full_prompt} (+{len(images)} image(s))" if images else full_prompt

            output_summary = (answer or "").strip()
            if not output_summary and structured_answer is not None:
                output_summary = (structured_answer.short_answer or "").strip()
            trace_record = self._build_trace_record(
                wm,
                trace_id=trace_id,
                action="ask",
                status="rejected" if safety_blocked_reason else "ok",
                started_at_ms=started_ms,
                session_id=session_id,
                user_id=user_id,
                input_summary=input_summary,
                output_summary=output_summary,
                error=str(safety_blocked_reason) if safety_blocked_reason else None,
                sources=sources_payload,
                metrics=metrics_summary,
            )
            notebooks_snapshot = _sanitize_json_safe(wm.get_notebooks())
            session_state_snapshot = _sanitize_json_safe(wm.get_session_state())
            stash_snapshot = {
                k: _sanitize_json_safe(v)
                for k, v in wm.snapshot().items()
                if not k.startswith("_")
            }
            await asyncio.gather(
                asyncio.to_thread(self._save_trace, trace_record),
                asyncio.to_thread(
                    self._save_chat_turn,
                    user_id=user_id,
                    session_id=session_id,
                    user_text=input_summary,
                    assistant_text=answer,
                    started_at_ms=started_ms,
                    structured_answer=structured_answer,
                    visuals=visuals,
                    model_id=effective_model_id,
                    decisions=decisions_payload,
                    trace_count=len(wm.get_trace()),
                    notebooks=notebooks_snapshot,
                    session_state=session_state_snapshot,
                    stash=stash_snapshot,
                ),
                self._record_chat_interests(
                    user_id=user_id,
                    prompt=full_prompt,
                    structured_answer=structured_answer,
                    read_paper_ids=list(wm.get("read_paper_ids") or []),
                ),
            )
            if ingested_papers:
                await self._post_ingest_paper_hooks(
                    [
                        PaperMetadata.model_validate(p) if isinstance(p, dict) else p
                        for p in ingested_papers
                    ],
                    user_id=user_id,
                    http_client=http_client,
                    parent_trace_id=trace_id,
                    trigger="ask",
                )
            if answer and not emitted_any_text:
                yield {
                    "type": "text_delta",
                    "delta": answer,
                    "timestamp_ms": int(time.time() * 1000),
                }
            yield {
                "type": "done",
                "response": answer,
                "session_id": session_id,
                "model_id": effective_model_id,
                "structured_answer": (
                    structured_answer.model_dump() if structured_answer is not None else None
                ),
                "visuals": [v.model_dump() for v in visuals],
                "sources": sources_payload,
                "loop_trace": [entry.to_dict() for entry in wm.get_trace()],
                "metrics": metrics_summary,
                "decisions": decisions_payload,
                "notebooks": notebooks_snapshot,
                "session_state": session_state_snapshot,
                "stash": stash_snapshot,
                "ingested_papers": ingested_papers,
                "timestamp_ms": int(time.time() * 1000),
            }
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError)
            full_prompt = prompt_with_follow_ups(wm, prompt)
            err_msg = (
                "Agent invocation timed out."
                if is_timeout
                else f"Agent invocation failed ({type(exc).__name__}): {exc}"
            )
            err_metrics: dict[str, Any] = {
                "model_id": effective_model_id,
                "stop_reason": "timeout" if is_timeout else type(exc).__name__,
            }
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ask",
                    status="error",
                    started_at_ms=started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=full_prompt,
                    error=err_msg,
                    metrics=err_metrics,
                )
            )
            self._save_error_chat_turn(
                wm=wm,
                user_id=user_id,
                session_id=session_id,
                user_text=(
                    f"{full_prompt} (+{len(images)} image(s))" if images else full_prompt
                ),
                err_msg=err_msg,
                is_timeout=is_timeout,
                started_at_ms=started_ms,
                model_id=effective_model_id,
            )
            yield {
                "type": "error",
                "error": err_msg,
                "session_id": session_id,
                "timestamp_ms": int(time.time() * 1000),
            }
        finally:
            self.follow_ups.close(follow_up_inbox, user_id=user_id, session_id=session_id)
            await close_sandbox(active_sandbox)


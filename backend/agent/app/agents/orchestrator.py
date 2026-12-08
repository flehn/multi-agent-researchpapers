"""Main Orchestrator and unified VLM Paper Ingestion Agent factory."""

from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import httpx
from paper_core.models import IngestionResult
from paper_core.parser import parse_paper_bytes, validate_http_url
from paper_core.store import PaperStore
from paper_core.traces import ExecutionTraceRecord, TraceStore
from strands import Agent
from strands.plugins import Plugin
from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage, S3Storage, Storage
from strands.types.agent import Limits

from app.agents.models import ModelProviderFactory
from app.agents.registry import SubagentBuildContext, SubagentRegistry
from app.agents.specialists import create_default_registry
from app.agents.tools import build_ingestion_tools
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
    read_working_memory,
    write_working_memory,
)

MAX_VLM_PDF_BYTES = 4_500_000  # Bedrock Converse document block limit (~4.5 MB)


@dataclass(slots=True)
class InvocationOutput:
    """Structured output returned from a multi-agent Q&A invocation."""

    answer: str
    stop_reason: str
    session_id: str
    user_id: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    loop_trace: list[TraceEntry] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def create_session_storage(settings: Settings) -> Storage[Any, Any]:
    """Build the configured Strands session Storage backend."""
    backend = settings.session_storage_backend
    if backend == "memory":
        return InMemoryStorage()
    if backend == "dynamodb":
        from strands_dynamodb_storage import DynamoDBStorage

        kwargs: dict[str, Any] = {"region_name": settings.aws_region}
        if settings.papers_s3_bucket:
            kwargs["s3_bucket"] = settings.papers_s3_bucket
            kwargs["s3_prefix"] = settings.s3_session_prefix
        return cast(Storage[Any, Any], DynamoDBStorage(settings.dynamodb_table_name, **kwargs))
    if backend == "s3":
        if not settings.papers_s3_bucket:
            raise ValueError("PAPERS_S3_BUCKET is required when SESSION_STORAGE_BACKEND=s3.")
        return S3Storage(
            bucket=settings.papers_s3_bucket,
            prefix=settings.s3_session_prefix,
            region_name=settings.aws_region,
        )
    raise ValueError(f"Unsupported session_storage_backend: {backend}")


def _classify_uncommitted_outcome(agent_message: str) -> Literal["rejected", "paywalled", "failed"]:
    lower = agent_message.lower()
    if "paywall" in lower or "subscribe" in lower or "access" in lower:
        return "paywalled"
    if "not a research paper" in lower or "not a paper" in lower or "reject" in lower:
        return "rejected"
    return "failed"


class AgentSystemFactory:
    """Thread-safe factory for the Q&A orchestrator and unified Paper Ingestion Agent."""

    def __init__(
        self,
        settings: Settings,
        *,
        paper_store: PaperStore,
        trace_store: TraceStore | None = None,
        session_storage: Storage[Any, Any] | None = None,
        registry: SubagentRegistry | None = None,
        model_factory: ModelProviderFactory | None = None,
    ) -> None:
        self.settings = settings
        self.paper_store = paper_store
        self.trace_store = trace_store
        self.session_storage = session_storage or create_session_storage(settings)
        self.registry = registry or create_default_registry()
        self.model_factory = model_factory or ModelProviderFactory(settings)

    def _save_trace(self, record: ExecutionTraceRecord) -> None:
        if self.trace_store is not None:
            with contextlib.suppress(Exception):
                self.trace_store.save(record)

    def _build_ingestion_agent(
        self,
        *,
        tools: list[Any],
        working_memory: SharedWorkingMemory,
    ) -> Agent:
        agent = Agent(
            name="ingestion_agent",
            model=self.model_factory.build(role="specialist"),
            system_prompt=(
                "You are the Paper Ingestion Agent (multimodal VLM). You are the first touchpoint "
                "for every URL or uploaded document. Reason carefully before saving anything to S3.\n"
                "Rules:\n"
                "1. For a URL: call `inspect_webpage(url)` first. Decide if this is actually a "
                "research/technical paper (or landing page for one). If it is NOT a paper (e.g. "
                "a marketing page, news homepage, login page, or broken link), do NOT save it—reply "
                "clearly explaining why it was rejected.\n"
                "2. Prefer downloading the paper as a PDF via `download_and_preview_paper(url)` "
                "(using `citation_pdf_url` or PDF links). If paywalled or abstract-only, call "
                "`lookup_open_access_pdf(query, doi)` to check legitimate open-access copies "
                "(OpenAlex, arXiv). Never attempt to bypass paywalls.\n"
                "3. If no PDF exists but the webpage itself contains the full readable paper, "
                "preview it with `download_and_preview_paper(url)`.\n"
                "4. Once you have previewed the paper (or received an uploaded file/native PDF "
                "directly) and verified it is a valid research/technical paper, call `save_paper` "
                "with extracted `title`, `authors`, `summary`, `key_findings`, `topics`, and "
                "`sections` to persist it to S3 and DynamoDB.\n"
                "5. If anything is wrong (not a paper, paywalled with no OA copy, unreadable), "
                "do NOT call `save_paper` and explain clearly what went wrong."
            ),
            tools=tools,
            plugins=[
                AgentLoopTracerPlugin(
                    agent_name="ingestion_agent",
                    default_working_memory=working_memory,
                )
            ],
            hooks=[
                ToolQuotaHook(
                    agent_name="ingestion_agent",
                    max_tool_calls=10,
                )
            ],
            callback_handler=None,
        )
        register_loop_middlewares(agent, agent_name="ingestion_agent", working_memory=working_memory)
        return agent

    async def ingest_link(
        self,
        url: str,
        *,
        title: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Send a user-provided link directly to the unified ingestion agent to reason & save."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        try:
            cleaned_url = validate_http_url(url)
            tools = build_ingestion_tools(
                self.paper_store,
                original_url=cleaned_url,
                http_client=http_client,
            )
            agent = self._build_ingestion_agent(tools=tools, working_memory=wm)

            prompt = f"Evaluate and ingest this URL if it is a valid research paper: {cleaned_url}"
            if title:
                prompt += f"\nOptional title hint: {title}"

            limits: Limits = {
                "turns": self.settings.subagent_max_turns,
                "total_tokens": self.settings.max_total_tokens,
            }
            result = await asyncio.wait_for(
                agent.invoke_async(
                    prompt,
                    invocation_state={WORKING_MEMORY_STATE_KEY: wm, "url": cleaned_url},
                    limits=limits,
                ),
                timeout=self.settings.request_timeout_seconds,
            )
            message = str(result).strip()

            saved_id = wm.get("saved_paper_id")
            if saved_id:
                doc = self.paper_store.get(str(saved_id))
                if doc is not None:
                    self._save_trace(
                        ExecutionTraceRecord(
                            trace_id=trace_id,
                            action="ingest_link",
                            status="ok",
                            started_at_ms=started_ms,
                            duration_ms=int(time.time() * 1000) - started_ms,
                            input_summary=cleaned_url,
                            output_summary=f"Saved paper '{doc.metadata.title}' ({doc.metadata.paper_id})",
                            events=[e.to_dict() for e in wm.get_trace()],
                        )
                    )
                    return IngestionResult(
                        status="ingested",
                        paper=doc.metadata,
                        resolved_url=wm.get("resolved_url") or cleaned_url,
                        method=str(wm.get("ingest_method") or "pdf"),
                        message=message or "Paper verified and saved to S3.",
                    )

            outcome_status = _classify_uncommitted_outcome(message)
            trace_status: Literal["rejected", "paywalled", "error"] = (
                "paywalled"
                if outcome_status == "paywalled"
                else ("rejected" if outcome_status == "rejected" else "error")
            )
            self._save_trace(
                ExecutionTraceRecord(
                    trace_id=trace_id,
                    action="ingest_link",
                    status=trace_status,
                    started_at_ms=started_ms,
                    duration_ms=int(time.time() * 1000) - started_ms,
                    input_summary=cleaned_url,
                    output_summary=message,
                    error=message or "Paper was not saved.",
                    events=[e.to_dict() for e in wm.get_trace()],
                )
            )
            return IngestionResult(
                status=outcome_status,
                paper=None,
                resolved_url=cleaned_url,
                method="none",
                message=message or "Paper was not saved.",
            )
        except Exception as exc:
            self._save_trace(
                ExecutionTraceRecord(
                    trace_id=trace_id,
                    action="ingest_link",
                    status="error",
                    started_at_ms=started_ms,
                    duration_ms=int(time.time() * 1000) - started_ms,
                    input_summary=url,
                    error=f"{type(exc).__name__}: {exc}",
                    events=[e.to_dict() for e in wm.get_trace()],
                )
            )
            raise

    async def ingest_upload(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        content_type: str | None = None,
        title: str | None = None,
    ) -> IngestionResult:
        """Send an uploaded file to the unified VLM ingestion agent to verify, analyze & save."""
        started_ms = int(time.time() * 1000)
        trace_id = uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        try:
            doc = parse_paper_bytes(
                raw_bytes,
                filename=filename,
                source_type="upload",
                source_ref=filename,
                content_type=content_type,
                title_override=title,
            )

            tools = build_ingestion_tools(
                self.paper_store,
                staged_doc=doc,
                staged_raw=raw_bytes,
                staged_filename=filename,
            )
            agent = self._build_ingestion_agent(tools=tools, working_memory=wm)

            excerpt = doc.full_text[:24000]
            prompt_input: Any
            if doc.metadata.has_raw_pdf and len(excerpt.strip()) < 200 and len(raw_bytes) <= MAX_VLM_PDF_BYTES:
                safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", doc.metadata.title)[:48] or doc.metadata.paper_id
                prompt_input = [
                    {
                        "text": (
                            f"Evaluate this uploaded PDF (filename: {filename}, {doc.metadata.page_count} "
                            "pages) directly with your vision/document understanding. If it is a valid "
                            "research/technical paper, call `save_paper` with its metadata and summary; "
                            "otherwise explain why it was rejected."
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
                prompt_input = (
                    f"Evaluate this uploaded file (filename: {filename}, {doc.metadata.page_count} "
                    "pages). If it is a valid research/technical paper, call `save_paper` with its "
                    f"metadata and summary; otherwise explain why it was rejected.\n\n{excerpt}"
                )

            limits: Limits = {
                "turns": 4,
                "total_tokens": self.settings.max_total_tokens,
            }
            result = await asyncio.wait_for(
                agent.invoke_async(
                    prompt_input,
                    invocation_state={WORKING_MEMORY_STATE_KEY: wm, "filename": filename},
                    limits=limits,
                ),
                timeout=self.settings.request_timeout_seconds,
            )
            message = str(result).strip()

            saved_id = wm.get("saved_paper_id")
            if saved_id:
                saved_doc = self.paper_store.get(str(saved_id))
                if saved_doc is not None:
                    self._save_trace(
                        ExecutionTraceRecord(
                            trace_id=trace_id,
                            action="ingest_upload",
                            status="ok",
                            started_at_ms=started_ms,
                            duration_ms=int(time.time() * 1000) - started_ms,
                            input_summary=filename,
                            output_summary=f"Saved paper '{saved_doc.metadata.title}' ({saved_doc.metadata.paper_id})",
                            events=[e.to_dict() for e in wm.get_trace()],
                        )
                    )
                    return IngestionResult(
                        status="ingested",
                        paper=saved_doc.metadata,
                        resolved_url=None,
                        method="upload",
                        message=message or "Uploaded paper verified and saved to S3.",
                    )

            outcome_status = _classify_uncommitted_outcome(message)
            self._save_trace(
                ExecutionTraceRecord(
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="rejected" if outcome_status == "rejected" else "error",
                    started_at_ms=started_ms,
                    duration_ms=int(time.time() * 1000) - started_ms,
                    input_summary=filename,
                    output_summary=message,
                    error=message or "Uploaded file was not saved.",
                    events=[e.to_dict() for e in wm.get_trace()],
                )
            )
            return IngestionResult(
                status=outcome_status,
                paper=None,
                resolved_url=None,
                method="none",
                message=message or "Uploaded file was not saved.",
            )
        except Exception as exc:
            self._save_trace(
                ExecutionTraceRecord(
                    trace_id=trace_id,
                    action="ingest_upload",
                    status="error",
                    started_at_ms=started_ms,
                    duration_ms=int(time.time() * 1000) - started_ms,
                    input_summary=filename,
                    error=f"{type(exc).__name__}: {exc}",
                    events=[e.to_dict() for e in wm.get_trace()],
                )
            )
            raise

    def build_orchestrator(
        self,
        *,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None = None,
        working_memory: SharedWorkingMemory | None = None,
    ) -> Agent:
        """Assemble a fresh per-request Main Orchestrator with the paper reader specialist."""
        wm = working_memory or SharedWorkingMemory()

        ctx = SubagentBuildContext(
            settings=self.settings,
            model_factory=self.model_factory,
            paper_store=self.paper_store,
            user_id=user_id,
            session_id=session_id,
            working_memory=wm,
            paper_ids=paper_ids,
        )
        specialist_tools = self.registry.build_tools(ctx)
        active_specs = self.registry.list_specs()
        routing_lines = "\n".join(f"- {s.name}: {s.routing_hint}" for s in active_specs)

        system_prompt = (
            "You are the Main Orchestrator for a research paper Q&A system.\n"
            "Delegate paper questions to `paper_reader_agent` and synthesize a clear, accurate "
            "answer preserving citations [Paper Title, p. X].\n\n"
            f"Available specialist:\n{routing_lines}"
        )

        scoped_session_id = f"{user_id}:{session_id}"
        session_manager = SnapshotSessionManager(
            session_id=scoped_session_id,
            storage=self.session_storage,
        )
        plugins: list[Plugin] = [
            AgentLoopTracerPlugin(agent_name="main_orchestrator", default_working_memory=wm)
        ]

        orchestrator = Agent(
            name="main_orchestrator",
            model=self.model_factory.build(role="orchestrator"),
            system_prompt=system_prompt,
            tools=[*specialist_tools, read_working_memory, write_working_memory],
            storage=self.session_storage,
            session_manager=session_manager,
            plugins=plugins,
            hooks=[
                ToolQuotaHook(
                    agent_name="main_orchestrator",
                    max_tool_calls=self.settings.max_tool_calls_per_invocation,
                )
            ],
            callback_handler=None,
        )
        register_loop_middlewares(orchestrator, agent_name="main_orchestrator", working_memory=wm)
        return orchestrator

    async def invoke(
        self,
        prompt: str,
        *,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None = None,
        request_id: str | None = None,
        cancel_signal: threading.Event | None = None,
    ) -> InvocationOutput:
        """Execute an isolated multi-agent paper Q&A invocation."""
        started_ms = int(time.time() * 1000)
        trace_id = request_id or uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = cancel_signal or threading.Event()
        try:
            orchestrator = self.build_orchestrator(
                user_id=user_id,
                session_id=session_id,
                paper_ids=paper_ids,
                working_memory=wm,
            )

            invocation_state: dict[str, Any] = {
                WORKING_MEMORY_STATE_KEY: wm,
                "user_id": user_id,
                "session_id": session_id,
                "paper_ids": paper_ids,
                "request_id": trace_id,
            }
            limits: Limits = {
                "turns": self.settings.orchestrator_max_turns,
                "total_tokens": self.settings.max_total_tokens,
            }

            coro = orchestrator.invoke_async(
                prompt,
                invocation_state=invocation_state,
                idempotency_token=request_id,
                cancel_signal=signal,
                limits=limits,
            )
            try:
                result = await asyncio.wait_for(coro, timeout=self.settings.request_timeout_seconds)
            except TimeoutError:
                signal.set()
                raise

            metrics_summary: dict[str, Any] = {}
            if getattr(result, "metrics", None) is not None and hasattr(result.metrics, "get_summary"):
                metrics_summary = result.metrics.get_summary()

            answer = str(result).strip()
            self._save_trace(
                ExecutionTraceRecord(
                    trace_id=trace_id,
                    action="ask",
                    status="ok",
                    started_at_ms=started_ms,
                    duration_ms=int(time.time() * 1000) - started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=prompt,
                    output_summary=answer,
                    sources=wm.get_sources(),
                    events=[e.to_dict() for e in wm.get_trace()],
                    metrics=metrics_summary,
                )
            )
            return InvocationOutput(
                answer=answer,
                stop_reason=str(result.stop_reason),
                session_id=session_id,
                user_id=user_id,
                sources=wm.get_sources(),
                loop_trace=wm.get_trace(),
                metrics=metrics_summary,
            )
        except Exception as exc:
            self._save_trace(
                ExecutionTraceRecord(
                    trace_id=trace_id,
                    action="ask",
                    status="error",
                    started_at_ms=started_ms,
                    duration_ms=int(time.time() * 1000) - started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=prompt,
                    error=f"{type(exc).__name__}: {exc}",
                    sources=wm.get_sources(),
                    events=[e.to_dict() for e in wm.get_trace()],
                )
            )
            raise

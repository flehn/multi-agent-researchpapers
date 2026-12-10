"""Single unified VLM Paper Agent handling links, file uploads (S3), and Q&A."""

from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from paper_core.models import IngestionResult, PaperMetadata, StructuredAnswer
from paper_core.parser import (
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
    validate_http_url,
)
from paper_core.store import AwsPaperStore, PaperStore
from paper_core.traces import ExecutionTraceRecord, TraceStore
from strands import Agent
from strands.agent.conversation_manager import SummarizingConversationManager
from strands.sandbox.base import Sandbox
from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment
from strands.session import SnapshotSessionManager
from strands.storage import InMemoryStorage, S3Storage, Storage
from strands.types.agent import Limits
from strands.vended_plugins.skills import AgentSkills
from strands.vended_tools.notebook import make_notebook
from strands.vended_tools.python_repl import make_python_repl
from strands.vended_tools.web_fetch import make_web_fetch

from app.agents.decisions import (
    DecisionService,
    GeminiDecisionService,
    IngestionGateDecision,
    QueryRoutingDecision,
)
from app.agents.models import ModelProviderFactory
from app.agents.tools import (
    build_answer_tools,
    build_catalog_tools,
    build_ingestion_tools,
    build_paper_reader_tools,
)
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook, extract_loaded_skills
from app.loop.middleware import register_loop_middlewares
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
)
from app.sandbox import close_sandbox, create_sandbox

MAX_VLM_PDF_BYTES = 50 * 1024 * 1024  # Gemini API inline PDF limit (50 MB)


@dataclass(slots=True)
class InvocationOutput:
    """Structured output returned from a single-agent Q&A invocation."""

    answer: str
    stop_reason: str
    session_id: str
    user_id: str
    structured_answer: StructuredAnswer | None = None
    loop_trace: list[TraceEntry] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    decisions: dict[str, Any] = field(default_factory=dict)
    ingested_papers: list[PaperMetadata] = field(default_factory=list)


def create_session_storage(settings: Settings) -> Storage[Any, Any]:
    """Build the configured Strands session Storage backend (s3 or memory)."""
    backend = settings.session_storage_backend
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


def _classify_uncommitted_outcome(agent_message: str) -> Literal["rejected", "paywalled", "failed"]:
    lower = agent_message.lower()
    if "paywall" in lower or "subscribe" in lower or "access" in lower:
        return "paywalled"
    if "not a research paper" in lower or "not a paper" in lower or "reject" in lower:
        return "rejected"
    return "failed"


class AgentSystemFactory:
    """Single-agent factory: one unified Strands VLM agent (`paper_agent`) + Gemini Decision 1."""

    def __init__(
        self,
        settings: Settings,
        *,
        paper_store: PaperStore,
        trace_store: TraceStore | None = None,
        session_storage: Storage[Any, Any] | None = None,
        model_factory: ModelProviderFactory | None = None,
        decision_service: DecisionService | None = None,
        skills: list[Any] | None = None,
        sandbox_factory: Callable[[str], Sandbox | None] | None = None,
    ) -> None:
        self.settings = settings
        self.paper_store = paper_store
        self.trace_store = trace_store
        self.session_storage = session_storage or create_session_storage(settings)
        self.model_factory = model_factory or ModelProviderFactory(settings)
        self.decision_service: DecisionService = decision_service or GeminiDecisionService(
            settings, self.model_factory
        )
        self._skills: list[Any] = (
            list(skills) if skills is not None else list(settings.agent_skills_dirs_list)
        )
        self._sandbox_factory = sandbox_factory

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
    ) -> list[Any]:
        """Assemble Q&A tools including Strands notebook and strictly sandboxed python_repl."""
        tools: list[Any] = [
            *build_catalog_tools(self.paper_store, allowed_paper_ids=paper_ids),
            *build_paper_reader_tools(self.paper_store, allowed_paper_ids=paper_ids),
            *build_answer_tools(),
            *build_ingestion_tools(
                self.paper_store,
                original_url="",
                http_client=http_client,
            ),
        ]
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
        # Strict isolation guard: only attach python_repl when backed by a real isolated Sandbox
        if (
            self.settings.enable_python_repl
            and active_sandbox is not None
            and not isinstance(active_sandbox, NotASandboxLocalEnvironment)
        ):
            tools.append(make_python_repl(sandbox=active_sandbox))
        return tools

    def _build_trace_record(
        self,
        wm: SharedWorkingMemory,
        *,
        trace_id: str,
        action: Literal["ask", "ingest_link", "ingest_upload"],
        status: Literal["ok", "rejected", "paywalled", "error"],
        started_at_ms: int,
        session_id: str = "",
        user_id: str = "anonymous",
        input_summary: str = "",
        output_summary: str = "",
        error: str | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> ExecutionTraceRecord:
        return ExecutionTraceRecord(
            trace_id=trace_id,
            action=action,
            status=status,
            started_at_ms=started_at_ms,
            duration_ms=int(time.time() * 1000) - started_at_ms,
            session_id=session_id,
            user_id=user_id,
            input_summary=input_summary,
            output_summary=output_summary,
            error=error,
            system_prompt=wm.get_system_prompt(),
            loaded_skills=_sanitize_json_safe(wm.get_loaded_skills()),
            thinking_steps=_sanitize_json_safe(wm.get_thinking_steps()),
            events=_sanitize_json_safe([e.to_dict() for e in wm.get_trace()]),
            metrics=metrics or {},
        )

    def _save_trace(self, record: ExecutionTraceRecord) -> None:
        if self.trace_store is not None:
            with contextlib.suppress(Exception):
                self.trace_store.save(record)

    def _build_paper_agent(
        self,
        *,
        tools: list[Any],
        working_memory: SharedWorkingMemory,
        session_id: str | None = None,
        user_id: str = "anonymous",
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        sandbox: Sandbox | None = None,
    ) -> Agent:
        """Build the single unified `paper_agent` with Strands auto-summary context compaction."""
        system_prompt = (
            "You are the Paper Research Agent (multimodal VLM) for a plain-English science and "
            "research paper knowledge base. You handle evaluating & ingesting URLs/uploads, "
            "answering user knowledge questions backed by the papers in this library, and "
            "searching the web for related research.\n\n"
            "=== WHEN EVALUATING A URL OR UPLOADED DOCUMENT ===\n"
            "1. For a URL: call `inspect_webpage(url)` first. Decide if it is genuinely a "
            "research/technical paper (or landing page for one). If it is NOT a paper (shopping, "
            "news, login page, broken link), do NOT save it—explain clearly why it was rejected.\n"
            "2. Prefer downloading the paper as PDF via `download_and_preview_paper(url)` using "
            "`citation_pdf_url` or PDF links. You will receive the full raw PDF directly (including "
            "figures, tables, and equations). If paywalled or abstract-only, call "
            "`lookup_open_access_pdf(query, doi)` to check OpenAlex/arXiv. Never bypass paywalls.\n"
            "3. Only after verifying the document is a valid paper, call `save_paper` with "
            "`title`, `authors`, `summary` (in plain English), `key_findings`, `topics`, `sections`, "
            "`page_count`, plus `study_type` (e.g., Randomized Controlled Trial, Correlational Study, "
            "Meta-Analysis, Empirical Benchmark), `sample_size`, `main_approach`, and `limitations` "
            "covering the ENTIRE paper to persist it to S3 and DynamoDB.\n\n"
            "=== WHEN ANSWERING USER KNOWLEDGE QUESTIONS ===\n"
            "1. For stored papers: if pre-selected paper IDs or catalog metadata are already "
            "provided in the prompt context, use them directly (skip `list_papers`) and call "
            "`read_paper(paper_id)` directly when you need full raw PDF details. Otherwise call "
            "`list_papers` first, then read relevant papers with `read_paper(paper_id)` (and "
            "`get_paper_overview` if helpful). For external facts or explicit web research "
            "requests, use your built-in web search and `web_fetch(url)` and clearly distinguish "
            "between stored papers and web sources. If the library does not cover the question, "
            "say so clearly (set `confidence_level='insufficient'`).\n"
            "2. SIMPLE, CRYSTAL-CLEAR ENGLISH IS EXTREMELY IMPORTANT:\n"
            "   - Your #1 priority is that the user genuinely understands the topic on the first read.\n"
            "   - NEVER assume previous background knowledge, scientific training, or statistics knowledge.\n"
            "   - Write in warm, plain, everyday English. Break ideas into short, digestible steps.\n"
            "   - Avoid academic jargon whenever possible; whenever a technical term is necessary, "
            "explain it immediately in plain words AND add it to `glossary`.\n"
            "   - Include an `everyday_analogy` whenever a real-world comparison makes the concept click.\n"
            "3. SCIENTIFIC RIGOR & STUDY-QUALITY RATING FOR EVERY BACKING PAPER:\n"
            "   In addition to answering simply, rigorously and honestly rate how well EACH paper "
            "actually analyzed the claim:\n"
            "   - Study Design & Causation: Was it a true causal experiment (e.g., randomized controlled "
            "trial / controlled intervention), quasi-experimental, meta-analysis, computational "
            "benchmark/simulation, or ONLY a correlational/observational study, case study, or "
            "theoretical review? Set `proves_causation=True` ONLY when the design can genuinely "
            "establish cause-and-effect; set `proves_causation=False` for correlational/observational work.\n"
            "   - Participants / Sample Adequacy: Report the actual sample size (participants, trials, "
            "or datasets) and honestly judge whether there were enough participants/data "
            "(`sample_adequacy`: 'large', 'moderate', 'small', or 'not_applicable') with a plain-English note.\n"
            "   - Main Approach: Explain HOW the researchers studied or tested the claim in simple terms.\n"
            "   - Main Findings: List the key results relevant to the user's question in plain English.\n"
            "   - Limitations: Honestly list key caveats/weaknesses (e.g., correlation only, small or "
            "narrow sample, self-reported data, short duration, lab-only setting, missing control group).\n"
            "   - Evidence Rating (1-5): 5 = strong causal experiment/meta-analysis with large sample; "
            "4 = solid causal/quasi-experimental or thorough benchmark with minor caveats; "
            "3 = useful moderate evidence (e.g., large correlational study or small/caveated experiment); "
            "2 = weak/preliminary (small sample, confounded correlation, pilot); "
            "1 = very weak/theoretical/tangential. Always explain why in `rating_rationale`.\n"
            "4. PLANNING NOTEBOOK & SANDBOXED PYTHON COMPUTATION:\n"
            "   - For multi-step research synthesis or cross-paper comparisons, you may use `notebook` "
            "(a session-persisted scratchpad) to outline steps, compare numbers across papers, and track progress.\n"
            "   - When `python_repl` is available (running in an isolated sandbox), use it to double-check "
            "numerical calculations, effect sizes, percentages, confidence intervals, or unit conversions "
            "rather than doing arithmetic mentally.\n"
            "5. ALWAYS RENDER USING UI ELEMENTS (`present_answer`):\n"
            "   - Before finishing your reply to any knowledge question, ALWAYS call `present_answer(...)` "
            "with the complete structured fields (`short_answer`, `confidence_level`, `confidence_summary`, "
            "`simple_explanation`, `everyday_analogy`, `key_takeaways`, `glossary`, `paper_evaluations`, "
            "and `follow_up_questions`).\n"
            "   - After `present_answer` succeeds, keep your final text message to a single concise "
            "plain-English sentence summarizing the answer, since the UI displays all cards directly."
        )
        working_memory.set_system_prompt(system_prompt)

        session_manager = (
            SnapshotSessionManager(
                session_id=f"{user_id}:{session_id}",
                storage=self.session_storage,
            )
            if session_id
            else None
        )

        conversation_manager = (
            SummarizingConversationManager(
                summary_ratio=0.4,
                preserve_recent_messages=self.settings.summary_preserve_recent_messages,
                proactive_compression={
                    "compression_threshold": self.settings.context_compression_threshold
                },
            )
            if session_id
            else None
        )

        plugins: list[Any] = []
        if self._skills:
            plugins.append(AgentSkills(skills=self._skills))
        plugins.append(
            AgentLoopTracerPlugin(
                agent_name="paper_agent",
                default_working_memory=working_memory,
            )
        )

        agent_kwargs: dict[str, Any] = {
            "name": "paper_agent",
            "model": self.model_factory.build(
                role="orchestrator",
                thinking_level_override=thinking_level_override,
                enable_web_search=enable_web_search,
            ),
            "system_prompt": system_prompt,
            "tools": tools,
            "storage": self.session_storage if session_manager is not None else None,
            "session_manager": session_manager,
            "conversation_manager": conversation_manager,
            "plugins": plugins,
            "hooks": [
                ToolQuotaHook(
                    agent_name="paper_agent",
                    max_tool_calls=self.settings.max_tool_calls_per_invocation,
                )
            ],
            "callback_handler": None,
        }
        if sandbox is not None:
            agent_kwargs["sandbox"] = sandbox

        agent = Agent(**agent_kwargs)
        initial_skills = extract_loaded_skills(agent)
        if initial_skills:
            working_memory.set_loaded_skills(initial_skills)
        register_loop_middlewares(agent, agent_name="paper_agent", working_memory=working_memory)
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

    async def ingest_link(
        self,
        url: str,
        *,
        title: str | None = None,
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

            if pre_info is not None and not pre_info.get("is_pdf"):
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
                        http_client=http_client,
                    )
                    if not oa_hits:
                        msg = f"{gate_decision.reason} No open-access PDF found on OpenAlex/arXiv."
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
                    oa_hint_url = str(oa_hits[0].get("pdf_url") or "").strip() or None

            tools = build_ingestion_tools(
                self.paper_store,
                original_url=cleaned_url,
                http_client=http_client,
            )
            agent = self._build_paper_agent(tools=tools, working_memory=wm)

            prompt = f"Evaluate and ingest this URL if it is a valid research paper: {cleaned_url}"
            if title:
                prompt += f"\nOptional title hint: {title}"
            if oa_hint_url:
                prompt += f"\nOpen-access PDF candidate discovered: {oa_hint_url}"

            limits: Limits = {
                "turns": self.settings.orchestrator_max_turns,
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
            metrics_summary = _extract_compact_metrics(result)
            if gate_decision is not None:
                metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}

            saved_id = wm.get("saved_paper_id")
            if saved_id:
                doc = self.paper_store.get(str(saved_id))
                if doc is not None:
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
            return IngestionResult(
                status=outcome_status,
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
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Read a browser-uploaded file from S3 staging, evaluate via `paper_agent`, and clean up staging."""
        if not isinstance(self.paper_store, AwsPaperStore):
            raise ValueError("S3 staged ingestion requires AwsPaperStore.")
        try:
            raw_bytes = self.paper_store.get_object_bytes(s3_key)
            return await self.ingest_upload(
                raw_bytes,
                filename=filename,
                content_type=content_type,
                title=title,
                http_client=http_client,
            )
        finally:
            self.paper_store.delete_object(s3_key)

    async def ingest_upload(
        self,
        raw_bytes: bytes,
        *,
        filename: str,
        content_type: str | None = None,
        title: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> IngestionResult:
        """Screen uploaded PDF/image/text with Decision 1, then send raw bytes directly to `paper_agent`."""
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

            tools = build_ingestion_tools(
                self.paper_store,
                staged_doc=doc,
                staged_raw=raw_bytes,
                staged_filename=filename,
                allow_url_tools=is_image,
                http_client=http_client,
            )
            agent = self._build_paper_agent(
                tools=tools,
                working_memory=wm,
                enable_web_search=self.settings.enable_web_search if is_image else False,
            )

            prompt_input: Any
            if is_pdf:
                if len(raw_bytes) > MAX_VLM_PDF_BYTES:
                    raise ValueError(
                        f"PDF size ({len(raw_bytes)} bytes) exceeds the 50 MB inline Gemini limit."
                    )
                safe_name = (
                    re.sub(r"[^A-Za-z0-9_-]", "_", doc.metadata.title)[:48] or doc.metadata.paper_id
                )
                prompt_input = [
                    {
                        "text": (
                            f"Evaluate this uploaded PDF (filename: {filename}, "
                            f"size: {len(raw_bytes)} bytes) directly with your native document "
                            "understanding. If it is a valid research/technical paper, call "
                            "`save_paper` with its title, authors, summary, key_findings, topics, "
                            "sections, and page_count covering the full paper; otherwise explain "
                            "why it was rejected."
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
                            f"size: {len(raw_bytes)} bytes){kind_hint}.\n"
                            "- If the image shows one or more research paper URLs, arXiv IDs, DOIs, "
                            "or paper titles/reading lists: extract EACH distinct paper (up to 8), "
                            "resolve/download its full PDF via `inspect_webpage` / "
                            "`lookup_open_access_pdf` / `download_and_preview_paper`, and call "
                            "`save_paper` for EACH valid research paper.\n"
                            "- If the image itself is a single research paper page, scientific "
                            "figure, table, or poster (not a list of external URLs): call "
                            "`save_paper` directly with its title, summary, key_findings, and topics.\n"
                            "- If the image is NOT a research paper or paper reference list: do NOT "
                            "save it and explain why it was rejected."
                        )
                    },
                    {
                        "image": {
                            "format": img_fmt,
                            "source": {"bytes": raw_bytes},
                        }
                    },
                ]
            else:
                excerpt = doc.full_text[:48000]
                prompt_input = (
                    f"Evaluate this uploaded file (filename: {filename}). If it is a valid "
                    "research/technical paper, call `save_paper` with its metadata and summary; "
                    f"otherwise explain why it was rejected.\n\n{excerpt}"
                )

            limits: Limits = {
                "turns": self.settings.orchestrator_max_turns if is_image else 4,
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
            metrics_summary = _extract_compact_metrics(result)
            if gate_decision is not None:
                metrics_summary["decisions"] = {"ingestion_gate": gate_decision.to_dict()}

            saved_ids = list(wm.get("saved_paper_ids") or [])
            last_saved_id = wm.get("saved_paper_id")
            if last_saved_id and str(last_saved_id) not in saved_ids:
                saved_ids.append(str(last_saved_id))

            saved_papers = [
                loaded.metadata
                for sid in saved_ids
                if (loaded := self.paper_store.get(str(sid))) is not None
            ]
            if saved_papers:
                primary = saved_papers[0]
                summary_text = (
                    f"Saved {len(saved_papers)} papers: "
                    + ", ".join(f"'{p.title}' ({p.paper_id})" for p in saved_papers)
                    if len(saved_papers) > 1
                    else f"Saved paper '{primary.title}' ({primary.paper_id})"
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
                )

            outcome_status = _classify_uncommitted_outcome(message)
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

    async def _run_query_router(
        self,
        wm: SharedWorkingMemory,
        *,
        prompt: str,
        papers: list[Any],
        explicit_paper_ids: list[str] | None,
        images: list[dict[str, Any]] | None = None,
    ) -> QueryRoutingDecision | None:
        """Fail-open wrapper for Gemini Decision 1 dynamic query routing + instant paper selection."""
        try:
            routing = await self.decision_service.route_and_select_papers(
                prompt=prompt,
                papers=papers,
                explicit_paper_ids=explicit_paper_ids,
                images=images,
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
            wm.record_trace(
                "decision_model",
                "middleware",
                "QueryRouter",
                route=routing.route,
                route_confidence=round(routing.route_confidence, 4),
                thinking_level=routing.thinking_level,
                selected_paper_ids=routing.selected_paper_ids,
                attached_images=len(images or []),
                latency_ms=routing.latency_ms,
            )
            selected_summary = (
                f"; pre-selected papers: {', '.join(routing.selected_paper_ids)}"
                if routing.selected_paper_ids
                else ""
            )
            wm.record_thinking_step(
                agent_name="decision_model",
                cycle=0,
                phase="routing",
                text=(
                    f"Selected route '{routing.route}' "
                    f"(confidence {routing.route_confidence:.0%}, "
                    f"thinking_level={routing.thinking_level})"
                    f"{selected_summary}."
                ),
            )
        return routing

    async def _run_claim_verification(
        self,
        wm: SharedWorkingMemory,
        *,
        answer: str,
        read_paper_ids: list[str],
    ) -> dict[str, Any] | None:
        """Fail-open multimodal grounding verification of answer claims against the read PDFs/images."""
        if not answer or not read_paper_ids:
            return None
        evidence_docs: list[dict[str, Any]] = []
        for pid in read_paper_ids:
            doc = self.paper_store.get(pid)
            if doc is None:
                continue
            if doc.metadata.has_raw_pdf:
                raw_bytes = self.paper_store.get_raw_bytes(pid)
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
                raw_bytes = self.paper_store.get_raw_bytes(pid)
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
                answer=answer,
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

    async def invoke(
        self,
        prompt: str,
        *,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None = None,
        images: list[dict[str, Any]] | None = None,
        request_id: str | None = None,
        cancel_signal: threading.Event | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> InvocationOutput:
        """Execute a single-agent invocation with Decision 1 routing, multimodal inputs, and claim verification."""
        started_ms = int(time.time() * 1000)
        trace_id = request_id or uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = cancel_signal or threading.Event()
        active_sandbox: Sandbox | None = None
        try:
            all_papers = self.paper_store.list_papers()
            allowed_set = set(paper_ids) if paper_ids else None
            scoped_papers = (
                [p for p in all_papers if p.paper_id in allowed_set]
                if allowed_set is not None
                else all_papers
            )

            # Use Cases #2 & #4: Dynamic Query Router + Instant Paper Selection in ONE forward pass
            routing = await self._run_query_router(
                wm,
                prompt=prompt,
                papers=scoped_papers,
                explicit_paper_ids=paper_ids,
                images=images,
            )

            thinking_override = routing.thinking_level if routing is not None else None
            effective_prompt = prompt
            if routing is not None:
                if routing.route == "web_research":
                    effective_prompt = (
                        f"{prompt}\n\n"
                        "[Context from Gemini Decision 1 Router (route=web_research): "
                        "Use your built-in web search and `web_fetch(url)` to look up current "
                        "information or external papers on the web, and cite the source URLs.]"
                    )
                elif scoped_papers:
                    by_id = {p.paper_id: p for p in scoped_papers}
                    if routing.route == "metadata_only":
                        catalog_brief = "\n".join(
                            f"- {p.paper_id} | {p.title} ({p.page_count} pages, {p.source_type}): "
                            f"{(p.analysis.summary if p.analysis else '')[:350]}"
                            for p in scoped_papers[:30]
                        )
                        effective_prompt = (
                            f"{prompt}\n\n"
                            "[Context from Gemini Decision 1 Router (route=metadata_only): "
                            "Answer directly from the catalog below without opening raw PDFs unless "
                            f"full-text verification is genuinely needed.\n{catalog_brief}]"
                        )
                    elif routing.selected_paper_ids:
                        selected_lines = [
                            f"- paper_id={pid} | title={by_id[pid].title}"
                            for pid in routing.selected_paper_ids
                            if pid in by_id
                        ]
                        if selected_lines:
                            effective_prompt = (
                                f"{prompt}\n\n"
                                f"[Context from Gemini Decision 1 Router (route={routing.route}, "
                                f"thinking={routing.thinking_level}): Pre-selected relevant paper(s):\n"
                                + "\n".join(selected_lines)
                                + "\nYou may call `read_paper(paper_id)` directly without calling "
                                "`list_papers` first unless you need other papers.]"
                            )

            active_sandbox = self._resolve_sandbox(session_id)
            tools = self._build_qa_tools(
                paper_ids=paper_ids,
                http_client=http_client,
                active_sandbox=active_sandbox,
            )
            agent = self._build_paper_agent(
                tools=tools,
                working_memory=wm,
                session_id=session_id,
                user_id=user_id,
                thinking_level_override=thinking_override,
                enable_web_search=self.settings.enable_web_search,
                sandbox=active_sandbox,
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

            coro = agent.invoke_async(
                prompt_input,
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

            metrics_summary = _extract_compact_metrics(result)

            raw_structured = wm.get("structured_answer")
            structured_answer = (
                StructuredAnswer.model_validate(raw_structured)
                if isinstance(raw_structured, dict)
                else None
            )

            answer = str(result).strip()
            if not answer and structured_answer is not None:
                answer = structured_answer.short_answer

            # Use Case #3: Real Multimodal Claim Verification over the exact read PDF(s)/images
            read_paper_ids = list(wm.get("read_paper_ids") or [])
            claim_verification = await self._run_claim_verification(
                wm,
                answer=answer,
                read_paper_ids=read_paper_ids,
            )

            decisions_payload: dict[str, Any] = {}
            if routing is not None:
                decisions_payload["routing"] = routing.to_dict()
            if claim_verification is not None:
                decisions_payload["claim_verification"] = claim_verification
            if decisions_payload:
                metrics_summary["decisions"] = decisions_payload

            saved_ids = list(wm.get("saved_paper_ids") or [])
            ingested_papers = [
                loaded.metadata
                for sid in saved_ids
                if (loaded := self.paper_store.get(str(sid))) is not None
            ]

            input_summary = (
                f"{prompt} (+{len(images)} image(s))" if images else prompt
            )
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ask",
                    status="ok",
                    started_at_ms=started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=input_summary,
                    output_summary=answer,
                    metrics=metrics_summary,
                )
            )
            return InvocationOutput(
                answer=answer,
                stop_reason=str(result.stop_reason),
                session_id=session_id,
                user_id=user_id,
                structured_answer=structured_answer,
                loop_trace=wm.get_trace(),
                metrics=metrics_summary,
                decisions=decisions_payload,
                ingested_papers=ingested_papers,
            )
        except Exception as exc:
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ask",
                    status="error",
                    started_at_ms=started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=prompt,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise
        finally:
            await close_sandbox(active_sandbox)

    def _friendly_tool_label(self, tool_name: str) -> str:
        labels = {
            "list_papers": "Checking paper library",
            "get_paper_overview": "Inspecting paper overview",
            "read_paper": "Reading full research paper",
            "present_answer": "Building plain-English UI & evidence ratings",
            "inspect_webpage": "Inspecting paper webpage",
            "lookup_open_access_pdf": "Searching open-access PDFs",
            "download_and_preview_paper": "Downloading & previewing paper",
            "save_paper": "Saving paper to library",
            "web_fetch": "Fetching web research page",
            "notebook": "Updating research notebook",
            "python_repl": "Running Python in isolated sandbox",
            "skills": "Loading agent skill",
        }
        return labels.get(tool_name, f"Running {tool_name}")

    def _friendly_tool_input(self, tool_name: str, tool_input: Any) -> str:
        if not isinstance(tool_input, dict):
            return ""
        if tool_name in {"read_paper", "get_paper_overview"}:
            pid = str(tool_input.get("paper_id") or "").strip()
            if pid:
                doc = self.paper_store.get(pid)
                if doc is not None:
                    return f"Reading '{doc.metadata.title}'"
                return f"Paper ID: {pid}"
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
        if tool_name == "python_repl":
            code = str(tool_input.get("code") or "").strip()
            first_line = next((ln.strip() for ln in code.splitlines() if ln.strip()), "")
            return first_line[:100] if first_line else "Executing Python snippet"
        if tool_name in {"inspect_webpage", "download_and_preview_paper", "web_fetch"}:
            url = str(tool_input.get("url") or "").strip()
            return url[:120] if url else ""
        return ""

    async def invoke_stream(
        self,
        prompt: str,
        *,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None = None,
        images: list[dict[str, Any]] | None = None,
        request_id: str | None = None,
        cancel_signal: threading.Event | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream live agent thinking, tool calls, structured answer UI, decisions, and text tokens."""
        started_ms = int(time.time() * 1000)
        trace_id = request_id or uuid.uuid4().hex[:12]
        wm = SharedWorkingMemory()
        signal = cancel_signal or threading.Event()
        deadline = time.monotonic() + self.settings.request_timeout_seconds

        yield {
            "type": "status",
            "phase": "thinking",
            "message": "Routing question & checking paper library...",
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

        try:
            all_papers = self.paper_store.list_papers()
            allowed_set = set(paper_ids) if paper_ids else None
            scoped_papers = (
                [p for p in all_papers if p.paper_id in allowed_set]
                if allowed_set is not None
                else all_papers
            )

            routing = await self._run_query_router(
                wm,
                prompt=prompt,
                papers=scoped_papers,
                explicit_paper_ids=paper_ids,
                images=images,
            )

            thinking_override = routing.thinking_level if routing is not None else None
            effective_prompt = prompt
            if routing is not None:
                yield {
                    "type": "thinking",
                    "cycle": 0,
                    "message": (
                        f"Selected route: {routing.route.replace('_', ' ')} "
                        f"({len(routing.selected_paper_ids)} pre-selected papers)"
                        if routing.selected_paper_ids
                        else f"Selected route: {routing.route.replace('_', ' ')}"
                    ),
                    "timestamp_ms": int(time.time() * 1000),
                }
                if routing.route == "web_research":
                    effective_prompt = (
                        f"{prompt}\n\n"
                        "[Context from Gemini Decision 1 Router (route=web_research): "
                        "Use your built-in web search and `web_fetch(url)` to look up current "
                        "information or external papers on the web, and cite the source URLs.]"
                    )
                elif scoped_papers:
                    by_id = {p.paper_id: p for p in scoped_papers}
                    if routing.route == "metadata_only":
                        catalog_brief = "\n".join(
                            f"- {p.paper_id} | {p.title} ({p.page_count} pages, {p.source_type}): "
                            f"{(p.analysis.summary if p.analysis else '')[:350]}"
                            for p in scoped_papers[:30]
                        )
                        effective_prompt = (
                            f"{prompt}\n\n"
                            "[Context from Gemini Decision 1 Router (route=metadata_only): "
                            "Answer directly from the catalog below without opening raw PDFs unless "
                            f"full-text verification is genuinely needed.\n{catalog_brief}]"
                        )
                    elif routing.selected_paper_ids:
                        selected_lines = [
                            f"- paper_id={pid} | title={by_id[pid].title}"
                            for pid in routing.selected_paper_ids
                            if pid in by_id
                        ]
                        if selected_lines:
                            effective_prompt = (
                                f"{prompt}\n\n"
                                f"[Context from Gemini Decision 1 Router (route={routing.route}, "
                                f"thinking={routing.thinking_level}): Pre-selected relevant paper(s):\n"
                                + "\n".join(selected_lines)
                                + "\nYou may call `read_paper(paper_id)` directly without calling "
                                "`list_papers` first unless you need other papers.]"
                            )

            active_sandbox = self._resolve_sandbox(session_id)
            tools = self._build_qa_tools(
                paper_ids=paper_ids,
                http_client=http_client,
                active_sandbox=active_sandbox,
            )
            agent = self._build_paper_agent(
                tools=tools,
                working_memory=wm,
                session_id=session_id,
                user_id=user_id,
                thinking_level_override=thinking_override,
                enable_web_search=self.settings.enable_web_search,
                sandbox=active_sandbox,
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

            async for ev in agent.stream_async(
                prompt_input,
                invocation_state=invocation_state,
                idempotency_token=request_id,
                cancel_signal=signal,
                limits=limits,
            ):
                if time.monotonic() > deadline:
                    signal.set()
                    raise TimeoutError("Agent invocation timed out.")

                if not isinstance(ev, dict):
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
                            if tu_id not in started_tool_ids:
                                started_tool_ids.add(tu_id)
                                yield {
                                    "type": "tool_start",
                                    "tool_use_id": tu_id,
                                    "tool_name": tu_name,
                                    "label": self._friendly_tool_label(tu_name),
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

                # Live answer text token streaming
                text_chunk = ev.get("data")
                if isinstance(text_chunk, str) and text_chunk:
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
                        raw_sa = wm.get("structured_answer")
                        if not emitted_structured and isinstance(raw_sa, dict):
                            emitted_structured = True
                            validated = StructuredAnswer.model_validate(raw_sa)
                            yield {
                                "type": "structured_answer",
                                "structured_answer": validated.model_dump(),
                                "timestamp_ms": int(time.time() * 1000),
                            }

                if "result" in ev:
                    final_result = ev["result"]

            metrics_summary = _extract_compact_metrics(final_result)
            raw_structured = wm.get("structured_answer")
            structured_answer = (
                StructuredAnswer.model_validate(raw_structured)
                if isinstance(raw_structured, dict)
                else None
            )
            answer = str(final_result).strip() if final_result is not None else ""
            if not answer and structured_answer is not None:
                answer = structured_answer.short_answer

            read_paper_ids = list(wm.get("read_paper_ids") or [])
            if read_paper_ids:
                yield {
                    "type": "status",
                    "phase": "thinking",
                    "message": "Verifying claims against paper documents...",
                    "session_id": session_id,
                    "timestamp_ms": int(time.time() * 1000),
                }
            claim_verification = await self._run_claim_verification(
                wm,
                answer=answer,
                read_paper_ids=read_paper_ids,
            )

            decisions_payload: dict[str, Any] = {}
            if routing is not None:
                decisions_payload["routing"] = routing.to_dict()
            if claim_verification is not None:
                decisions_payload["claim_verification"] = claim_verification
            if decisions_payload:
                metrics_summary["decisions"] = decisions_payload

            saved_ids = list(wm.get("saved_paper_ids") or [])
            ingested_papers = [
                loaded.metadata.model_dump()
                for sid in saved_ids
                if (loaded := self.paper_store.get(str(sid))) is not None
            ]
            input_summary = f"{prompt} (+{len(images)} image(s))" if images else prompt

            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ask",
                    status="ok",
                    started_at_ms=started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=input_summary,
                    output_summary=answer,
                    metrics=metrics_summary,
                )
            )
            yield {
                "type": "done",
                "response": answer,
                "session_id": session_id,
                "model_id": self.settings.active_model_id,
                "structured_answer": (
                    structured_answer.model_dump() if structured_answer is not None else None
                ),
                "sources": [],
                "loop_trace": [entry.to_dict() for entry in wm.get_trace()],
                "metrics": metrics_summary,
                "decisions": decisions_payload,
                "ingested_papers": ingested_papers,
                "timestamp_ms": int(time.time() * 1000),
            }
        except Exception as exc:
            err_msg = (
                "Agent invocation timed out."
                if isinstance(exc, TimeoutError)
                else f"Agent invocation failed ({type(exc).__name__}): {exc}"
            )
            self._save_trace(
                self._build_trace_record(
                    wm,
                    trace_id=trace_id,
                    action="ask",
                    status="error",
                    started_at_ms=started_ms,
                    session_id=session_id,
                    user_id=user_id,
                    input_summary=prompt,
                    error=err_msg,
                )
            )
            yield {
                "type": "error",
                "error": err_msg,
                "session_id": session_id,
                "timestamp_ms": int(time.time() * 1000),
            }
        finally:
            await close_sandbox(active_sandbox)


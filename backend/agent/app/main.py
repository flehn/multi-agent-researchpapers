"""FastAPI AgentCore Runtime + Unified Agentic Paper Ingestion & Paper Q&A API."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from paper_core.agents_catalog import AgentsOverviewResponse
from paper_core.chats import (
    ChatDetail,
    ChatStore,
    ChatSummary,
    DynamoDBChatStore,
    LocalChatStore,
)
from paper_core.dynamodb_store import (
    DynamoDBPaperStore,
    create_aws_dynamodb_paper_store,
    create_local_dynamodb_paper_store,
)
from paper_core.embedder import build_embedder
from paper_core.feed import (
    BackfillFactsResult,
    DynamoDBFactStore,
    DynamoDBInterestStore,
    FactStore,
    FeedCategory,
    FeedResponse,
    InterestStore,
    LocalFactStore,
    LocalInterestStore,
    UserInterestProfile,
    compute_available_domains,
    extract_topics_from_paper,
    rank_feed_facts,
)
from paper_core.image_store import GeneratedImageStore, build_generated_image_store
from paper_core.logging_config import configure_service_logging
from paper_core.models import (
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageStyle,
    IngestionResult,
    PaperMetadata,
    StructuredAnswer,
    VisualEvidence,
    normalize_selectable_model_id,
    sanitize_paper_for_user,
)
from paper_core.rag_evals import RagSearchTrace
from paper_core.search_engine import build_search_engine
from paper_core.store import (
    abuild_document_view_payload,
    aresolve_paper_file_bytes,
)
from paper_core.traces import (
    DynamoDBTraceStore,
    ExecutionTraceRecord,
    LocalTraceStore,
    TraceStore,
)
from pydantic import BaseModel, Field

from app.agents.orchestrator import AgentSystemFactory
from app.agents.paper_merge import merge_papers_action
from app.busy_tracker import BusyTracker, BusyTrackingMiddleware
from app.config import Settings
from app.loop.follow_ups import FollowUp

MAX_CHAT_IMAGES = 4
MAX_CHAT_IMAGE_BYTES = 6 * 1024 * 1024  # 6 MB decoded per inline chat image


class ChatImageAttachment(BaseModel):
    filename: str = Field(default="image.png", max_length=255)
    content_type: Literal["image/png", "image/jpeg"] = "image/png"
    data_b64: str = Field(..., min_length=4)


class InvocationRequest(BaseModel):
    action: Literal[
        "ask",
        "ingest_link",
        "ingest_upload",
        "ingest_s3",
        "acquire_paper",
        "extract_facts",
        "merge_papers",
        "backfill_facts",
        "backfill_visuals",
        "cross_paper_synthesis",
        "challenge_facts",
        "crawl_references",
        "generate_image",
        "list_agents",
        "add_follow_up",
    ] = "ask"
    prompt: str | None = Field(default=None, max_length=32000)
    stream: bool = False
    model_id: str | None = Field(default=None, max_length=256)
    deep_mode: bool = False
    url: str | None = None
    title: str | None = None
    authors: str | None = None
    doi: str | None = None
    paper_id: str | None = None
    fact_id: str | None = None
    follow_up_id: str | None = Field(default=None, min_length=1, max_length=64)
    job_id: str | None = None
    depth: int = Field(default=0, ge=0, le=10)
    max_refs_per_paper: int | None = Field(default=None, ge=1, le=500)
    filename: str | None = None
    content_type: str | None = None
    file_b64: str | None = None
    s3_key: str | None = None
    style: ImageStyle = "auto"
    aspect_ratio: str | None = None
    resolution: str | None = None
    output_format: Literal["webp", "png", "jpeg"] | None = None
    context: str | None = None
    max_iterations: int | None = Field(default=None, ge=1, le=6)
    include_b64: bool = False
    session_id: str | None = None
    user_id: str | None = None
    paper_ids: list[str] | None = None
    images: list[ChatImageAttachment] = Field(default_factory=list, max_length=MAX_CHAT_IMAGES)
    metadata: dict[str, Any] = Field(default_factory=dict)


class InvocationResponse(BaseModel):
    response: str
    session_id: str
    model_id: str
    structured_answer: StructuredAnswer | None = None
    visuals: list[VisualEvidence] = Field(default_factory=list)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    loop_trace: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    decisions: dict[str, Any] = Field(default_factory=dict)
    notebooks: dict[str, str] = Field(default_factory=dict)
    session_state: dict[str, Any] = Field(default_factory=dict)
    stash: dict[str, Any] = Field(default_factory=dict)
    paper: PaperMetadata | None = None
    ingested_papers: list[PaperMetadata] = Field(default_factory=list)
    ingestion: IngestionResult | None = None
    backfill: BackfillFactsResult | None = None
    visual_backfill: dict[str, Any] | None = None
    cross_paper_synthesis: dict[str, Any] | None = None
    challenge_facts: dict[str, Any] | None = None
    crawl_result: dict[str, Any] | None = None
    generated_image: ImageGenerationResponse | None = None
    agents_overview: AgentsOverviewResponse | None = None
    follow_up_accepted: bool | None = None
    error: str | None = None
    timestamp_ms: int


class PaperLinkRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    title: str | None = Field(default=None, max_length=300)


class RagEvalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    top_k: int = Field(default=8, ge=1, le=30)
    paper_ids: list[str] | None = None
    excluded_paper_ids: list[str] | None = None
    record: bool = True


class Bm25TokenizeRequest(BaseModel):
    text: str = Field(default="", max_length=8000)


class AddInterestRequest(BaseModel):
    label: str = Field(..., min_length=2, max_length=64)
    pinned: bool = False


class UpdateInterestRequest(BaseModel):
    pinned: bool | None = None
    muted: bool | None = None


class FactFeedbackRequest(BaseModel):
    action: Literal["save", "unsave", "like", "unlike", "dismiss"]


class BackfillFactsRequest(BaseModel):
    paper_ids: list[str] | None = None
    limit: int = Field(default=25, ge=1, le=200)
    force: bool = False


class PingResponse(BaseModel):
    status: str
    time_of_last_update: int


def _filter_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pass only kwargs accepted by ``fn`` (safe across parallel contract updates)."""
    import inspect

    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _build_paper_store(cfg: Settings) -> DynamoDBPaperStore:
    is_aws = cfg.paper_store_backend == "aws"
    api_key = cfg.openrouter_api_key or cfg.nemotron_api_key
    embedder = build_embedder(
        provider=cfg.embedding_provider,
        dimensions=cfg.embedding_dimensions,
        aws_region=cfg.aws_region,
        nemotron_url=cfg.nemotron_embed_url,
        nemotron_model=cfg.nemotron_embed_model,
        nemotron_api_key=api_key,
        nemotron_api_key_secret_arn=cfg.nemotron_api_key_secret_arn,
        nemotron_sagemaker_endpoint=cfg.nemotron_sagemaker_endpoint,
        allow_local_fallback=not is_aws,
    )
    search_engine_kwargs = _filter_supported_kwargs(
        build_search_engine,
        {
            "backend": cfg.search_engine_backend,
            "url": cfg.search_engine_url,
            "collection_name": cfg.search_engine_collection,
            "api_key": cfg.search_engine_api_key,
            "api_key_secret_arn": cfg.search_engine_api_key_secret_arn,
            "dimensions": cfg.embedding_dimensions,
            "aws_region": cfg.aws_region,
        },
    )
    search_engine = build_search_engine(**search_engine_kwargs)
    if is_aws:
        return create_aws_dynamodb_paper_store(
            table_name=cfg.agent_storage_table_name,
            s3_bucket=cfg.papers_s3_bucket,
            region_name=cfg.aws_region,
            embedder=embedder,
            retrieval_mode=cfg.retrieval_mode,
            bm25_candidates=cfg.bm25_candidates,
            chunk_chars=cfg.chunk_chars,
            chunk_overlap_chars=cfg.chunk_overlap_chars,
            max_chunks_per_paper=cfg.max_chunks_per_paper,
            search_engine=search_engine,
            index_name=cfg.vector_index_name,
            default_search_results=cfg.memory_top_k,
        )
    return create_local_dynamodb_paper_store(
        cfg.data_dir,
        table_name=cfg.agent_storage_table_name,
        embedder=embedder,
        retrieval_mode=cfg.retrieval_mode,
        bm25_candidates=cfg.bm25_candidates,
        chunk_chars=cfg.chunk_chars,
        chunk_overlap_chars=cfg.chunk_overlap_chars,
        max_chunks_per_paper=cfg.max_chunks_per_paper,
        search_engine=search_engine,
        dimensions=cfg.embedding_dimensions,
        index_name=cfg.vector_index_name,
        default_search_results=cfg.memory_top_k,
    )


def _build_trace_store(cfg: Settings) -> TraceStore:
    if cfg.paper_store_backend == "aws":
        return DynamoDBTraceStore(
            table_name=cfg.dynamodb_table_name,
            region_name=cfg.aws_region,
        )
    return LocalTraceStore(cfg.data_dir)


def _build_chat_store(cfg: Settings) -> ChatStore:
    if cfg.paper_store_backend == "aws":
        return DynamoDBChatStore(
            table_name=cfg.dynamodb_table_name,
            region_name=cfg.aws_region,
        )
    return LocalChatStore(cfg.data_dir)


def _build_fact_store(cfg: Settings) -> FactStore:
    if cfg.paper_store_backend == "aws":
        return DynamoDBFactStore(
            table_name=cfg.dynamodb_table_name,
            region_name=cfg.aws_region,
        )
    return LocalFactStore(cfg.data_dir)


def _build_interest_store(cfg: Settings) -> InterestStore:
    if cfg.paper_store_backend == "aws":
        return DynamoDBInterestStore(
            table_name=cfg.dynamodb_table_name,
            region_name=cfg.aws_region,
        )
    return LocalInterestStore(cfg.data_dir)


def create_app(
    *,
    settings: Settings | None = None,
    paper_store: DynamoDBPaperStore | None = None,
    trace_store: TraceStore | None = None,
    chat_store: ChatStore | None = None,
    fact_store: FactStore | None = None,
    interest_store: InterestStore | None = None,
    image_store: GeneratedImageStore | None = None,
    agent_system: AgentSystemFactory | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    logger = configure_service_logging("agent")
    cfg = settings or Settings()
    store = paper_store or _build_paper_store(cfg)
    traces = trace_store or _build_trace_store(cfg)
    chats = chat_store or _build_chat_store(cfg)
    facts = fact_store or _build_fact_store(cfg)
    interests = interest_store or _build_interest_store(cfg)
    images = image_store or (
        agent_system.image_store
        if agent_system is not None
        else build_generated_image_store(
            backend=cfg.paper_store_backend,
            data_dir=cfg.data_dir,
            s3_bucket=cfg.papers_s3_bucket,
            region_name=cfg.aws_region,
        )
    )
    system = agent_system or AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        chat_store=chats,
        fact_store=facts,
        interest_store=interests,
        image_store=images,
    )

    app = FastAPI(
        title="Paper Q&A AgentCore Runtime",
        version="1.0.0",
        description=(
            "Amazon Bedrock AgentCore Runtime + single Strands VLM agent for paper ingestion "
            "and direct paper Q&A."
        ),
    )

    if cfg.cors_origins_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins_list,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
            expose_headers=["X-Next-Cursor", "X-Total-Count"],
        )

    busy_tracker = BusyTracker()
    app.add_middleware(BusyTrackingMiddleware, tracker=busy_tracker)

    @app.get("/ping", response_model=PingResponse)
    async def ping() -> PingResponse:
        """Required Bedrock AgentCore Runtime health check endpoint."""
        return PingResponse(
            status=busy_tracker.status, time_of_last_update=busy_tracker.changed_at
        )

    def _decode_chat_images(items: list[ChatImageAttachment]) -> list[dict[str, Any]]:
        decoded: list[dict[str, Any]] = []
        for idx, img in enumerate(items[:MAX_CHAT_IMAGES]):
            try:
                img_bytes = base64.b64decode(img.data_b64)
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid base64 image at index {idx}."
                ) from exc
            if not img_bytes:
                raise HTTPException(status_code=400, detail=f"Image at index {idx} is empty.")
            if len(img_bytes) > MAX_CHAT_IMAGE_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image '{img.filename}' exceeds the 6 MB inline chat image limit.",
                )
            decoded.append(
                {
                    "filename": img.filename,
                    "content_type": img.content_type,
                    "bytes": img_bytes,
                }
            )
        return decoded

    def _sse_from_event_stream(stream: AsyncIterator[dict[str, Any]]) -> StreamingResponse:
        async def event_generator() -> AsyncIterator[bytes]:
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            async def _pump() -> None:
                try:
                    async for ev in stream:
                        await queue.put(("event", ev))
                except BaseException as exc:
                    await queue.put(("error", exc))
                else:
                    await queue.put(("end", None))

            pump_task = asyncio.create_task(_pump())
            try:
                while True:
                    try:
                        kind, item = await asyncio.wait_for(queue.get(), timeout=12.0)
                    except TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    if kind == "end":
                        break
                    if kind == "error":
                        raise item
                    ev_type = str(item.get("type") or "message")
                    frame = f"event: {ev_type}\ndata: {json.dumps(item, default=str)}\n\n"
                    yield frame.encode("utf-8")
            finally:
                if not pump_task.done():
                    pump_task.cancel()
                with contextlib.suppress(BaseException):
                    await pump_task

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    def _sse_stream_response(
        *,
        prompt: str,
        user_id: str,
        session_id: str,
        paper_ids: list[str] | None,
        images: list[dict[str, Any]] | None = None,
        model_id: str | None = None,
        deep_mode: bool = False,
        search_mode: Literal["web", "academic"] | None = None,
        challenge_mode: bool = False,
        challenge_fact_id: str | None = None,
        loaded_fact: dict[str, Any] | None = None,
    ) -> StreamingResponse:
        return _sse_from_event_stream(
            system.invoke_stream(
                prompt,
                user_id=user_id,
                session_id=session_id,
                paper_ids=paper_ids,
                images=images,
                model_id=model_id,
                deep_mode=deep_mode,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
                challenge_fact_id=challenge_fact_id,
                loaded_fact=loaded_fact,
                request_id=str(uuid.uuid4()),
                http_client=http_client,
            )
        )

    def _offer_follow_up(payload: InvocationRequest, *, session_id: str) -> bool:
        text = (payload.prompt or "").strip()
        if not text or not payload.follow_up_id:
            raise HTTPException(status_code=400, detail="prompt and follow_up_id are required.")
        return system.follow_ups.offer(
            FollowUp(id=payload.follow_up_id, text=text),
            user_id=payload.user_id or "anonymous",
            session_id=session_id,
        )

    @app.post("/invocations", response_model=None)
    async def invocations(
        payload: InvocationRequest,
        x_amzn_bedrock_agentcore_runtime_session_id: str | None = Header(default=None),
        accept: str | None = Header(default=None),
    ) -> InvocationResponse | StreamingResponse:
        """Required Bedrock AgentCore Runtime invocation endpoint (JSON or SSE stream)."""
        session_id = (
            payload.session_id
            or x_amzn_bedrock_agentcore_runtime_session_id
            or str(uuid.uuid4())
        )
        user_id = payload.user_id or "anonymous"
        wants_stream = payload.stream or bool(accept and "text/event-stream" in accept.lower())
        logger.info(
            "invocation_start action=%s session_id=%s user_id=%s stream=%s papers=%d images=%d",
            payload.action,
            session_id,
            user_id,
            wants_stream,
            len(payload.paper_ids or []),
            len(payload.images),
        )

        if payload.action == "list_agents":
            overview = system.get_agents_overview()
            return InvocationResponse(
                response=f"Returned {len(overview.agents)} registered agent(s).",
                session_id=session_id,
                model_id=cfg.active_model_id,
                agents_overview=overview,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "add_follow_up":
            return InvocationResponse(
                response="",
                session_id=session_id,
                model_id=cfg.active_model_id,
                follow_up_accepted=_offer_follow_up(payload, session_id=session_id),
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "backfill_facts":
            limit = int(payload.metadata.get("limit") or 25)
            force = bool(payload.metadata.get("force") or False)
            summary = await system.backfill_facts(
                paper_ids=payload.paper_ids,
                limit=max(1, min(limit, 200)),
                force=force,
                user_id=user_id,
                http_client=http_client,
            )
            return InvocationResponse(
                response=(
                    f"Backfilled {summary.facts_created} fact(s) "
                    f"({summary.facts_verified} verified) across {summary.papers_processed} paper(s)."
                ),
                session_id=session_id,
                model_id=cfg.active_model_id,
                backfill=summary,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "backfill_visuals":
            visual_summary = await system.paper_store.abackfill_pdf_visuals_batch(
                paper_ids=payload.paper_ids,
                after_paper_id=str(payload.metadata.get("cursor") or ""),
                limit=max(1, min(int(payload.metadata.get("limit") or 5), 20)),
                dry_run=bool(payload.metadata.get("dry_run", False)),
            )
            return InvocationResponse(
                response=(
                    f"Upgraded visuals for {visual_summary['papers_upgraded']} of "
                    f"{visual_summary['papers_outdated']} outdated paper(s)."
                ),
                session_id=session_id,
                model_id=cfg.active_model_id,
                visual_backfill=visual_summary,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "cross_paper_synthesis":
            if not payload.paper_id:
                raise HTTPException(
                    status_code=400,
                    detail="paper_id is required for cross_paper_synthesis.",
                )
            parent_trace_id = str(payload.metadata.get("parent_trace_id") or "")
            trigger = str(payload.metadata.get("trigger") or "background_worker")
            synthesis = await system.run_cross_paper_synthesis_for_paper(
                payload.paper_id,
                user_id=user_id,
                parent_trace_id=parent_trace_id,
                trigger=trigger,
                http_client=http_client,
            )
            synth_payload = {
                "paper_id": payload.paper_id,
                "retrieved_candidate_count": synthesis.retrieved_candidate_count,
                "other_papers_considered": synthesis.other_papers_considered,
                "combined_facts_created": len(synthesis.combined_facts),
                "combined_facts": synthesis.combined_fact_summaries,
                "superseded_fact_ids": synthesis.superseded_fact_ids,
                "updated_paper_ids": synthesis.updated_paper_ids,
            }
            return InvocationResponse(
                response=(
                    f"Cross-paper check complete for {payload.paper_id}: "
                    f"{len(synthesis.combined_facts)} combined fact(s), "
                    f"{len(synthesis.superseded_fact_ids)} superseded."
                ),
                session_id=session_id,
                model_id=cfg.active_model_id,
                cross_paper_synthesis=synth_payload,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "challenge_facts":
            target_fact_id = (
                (payload.fact_id or "").strip()
                or str(payload.metadata.get("fact_id") or "").strip()
            )
            target_paper_id = (payload.paper_id or "").strip()
            if not target_fact_id and not target_paper_id:
                raise HTTPException(
                    status_code=400,
                    detail="fact_id or paper_id is required for challenge_facts.",
                )
            include_external = bool(payload.metadata.get("include_external", True))
            delta_only = bool(payload.metadata.get("delta_only", False))
            parent_trace_id = str(payload.metadata.get("parent_trace_id") or "")
            raw_trigger = str(payload.metadata.get("trigger") or "user_requested").strip()
            challenge_res = await system.run_challenge_facts(
                fact_id=target_fact_id or None,
                paper_id=target_paper_id or None,
                user_id=user_id,
                parent_trace_id=parent_trace_id,
                include_external=include_external,
                trigger=raw_trigger,
                delta_only=delta_only,
                http_client=http_client,
            )
            if target_fact_id and challenge_res.get("not_found"):
                raise HTTPException(status_code=404, detail=f"Fact not found: {target_fact_id}")
            return InvocationResponse(
                response=(
                    f"Adversarial fact challenge complete: checked {challenge_res.get('facts_checked', 0)} fact(s), "
                    f"added {challenge_res.get('new_challenges_added', 0)} challenge(s)."
                ),
                session_id=session_id,
                model_id=cfg.active_model_id,
                challenge_facts=challenge_res,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "ingest_link":
            if not payload.url:
                raise HTTPException(status_code=400, detail="url is required for ingest_link.")
            if wants_stream:
                return _sse_from_event_stream(
                    system.ingest_link_stream(
                        payload.url,
                        title=payload.title,
                        user_id=user_id,
                        http_client=http_client,
                    )
                )
            try:
                outcome = await system.ingest_link(
                    payload.url,
                    title=payload.title,
                    user_id=user_id,
                    http_client=http_client,
                )
            except ValueError as exc:
                outcome = IngestionResult(
                    status="rejected",
                    paper=None,
                    resolved_url=payload.url,
                    method="none",
                    message=str(exc),
                )
            except Exception as exc:
                err_msg = f"Link ingestion failed ({type(exc).__name__}): {exc}"
                outcome = IngestionResult(
                    status="failed",
                    paper=None,
                    resolved_url=payload.url,
                    method="none",
                    message=err_msg,
                )

            return InvocationResponse(
                response=outcome.message,
                session_id=session_id,
                model_id=cfg.active_model_id,
                paper=sanitize_paper_for_user(outcome.paper, user_id) if outcome.paper else None,
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        job_id = (payload.job_id or str(payload.metadata.get("job_id") or "")).strip()

        if payload.action == "extract_facts":
            if not payload.paper_id:
                raise HTTPException(
                    status_code=400,
                    detail="paper_id is required for extract_facts.",
                )
            extract_res = await system.extract_facts_action(
                paper_id=payload.paper_id,
                user_id=user_id,
                force=bool(payload.metadata.get("force", False)),
                requested_at_ms=int(payload.metadata.get("requested_at_ms") or 0),
                job_id=job_id,
                http_client=http_client,
            )
            return InvocationResponse(
                response=str(extract_res.get("message") or ""),
                session_id=session_id,
                model_id=cfg.active_model_id,
                metrics=dict(extract_res.get("metrics") or {}),
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "merge_papers":
            return InvocationResponse(
                response=await merge_papers_action(
                    cfg,
                    store,
                    facts,
                    keep_id=payload.paper_id or "",
                    extra_id=str(payload.metadata.get("extra_paper_id") or ""),
                ),
                session_id=session_id,
                model_id="",
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "acquire_paper":
            if not (payload.url or payload.title or payload.doi):
                raise HTTPException(
                    status_code=400,
                    detail="At least one of url, title, or doi is required for acquire_paper.",
                )
            outcome = await system.acquire_paper(
                url=payload.url or "",
                title=payload.title or "",
                authors=payload.authors or "",
                doi=payload.doi or "",
                notes=payload.prompt or "",
                user_id=user_id,
                job_id=job_id,
                http_client=http_client,
            )
            return InvocationResponse(
                response=outcome.message,
                session_id=session_id,
                model_id=cfg.download_agent_model_id,
                paper=sanitize_paper_for_user(outcome.paper, user_id) if outcome.paper else None,
                ingested_papers=[
                    sanitize_paper_for_user(p, user_id) for p in outcome.papers
                ],
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "crawl_references":
            if not payload.paper_id:
                raise HTTPException(
                    status_code=400,
                    detail="paper_id is required for crawl_references.",
                )
            crawl = await system.crawl_paper_references(
                paper_id=payload.paper_id,
                depth=payload.depth,
                max_refs_per_paper=payload.max_refs_per_paper,
                user_id=user_id,
                job_id=job_id,
                http_client=http_client,
            )
            crawl_payload = {
                "status": crawl.status,
                "paper_id": crawl.paper_id,
                "paper_title": crawl.paper_title,
                "depth": crawl.depth,
                "model_used": crawl.model_used,
                "message": crawl.message,
                "discovered_references": [
                    ref.model_dump(mode="json") for ref in crawl.discovered_references
                ],
                "saved_paper_ids": crawl.saved_paper_ids,
                "stash_paths": crawl.stash_paths,
                "stop_reason": crawl.stop_reason,
            }
            return InvocationResponse(
                response=crawl.message,
                session_id=session_id,
                model_id=crawl.model_used or cfg.reference_crawler_model_id,
                crawl_result=crawl_payload,
                error=None if crawl.status in {"completed", "no_references"} else crawl.message,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "generate_image":
            img_prompt = (payload.prompt or "").strip()
            if not img_prompt:
                raise HTTPException(
                    status_code=400,
                    detail="prompt is required for generate_image.",
                )
            outcome = await system.generate_image(
                prompt=img_prompt,
                style=payload.style,
                aspect_ratio=payload.aspect_ratio or "",
                resolution=payload.resolution or "",
                output_format=payload.output_format or "",
                context=payload.context or "",
                max_iterations=payload.max_iterations,
                include_b64=payload.include_b64,
                session_id=session_id,
                user_id=user_id,
                http_client=http_client,
            )
            generated_visuals: list[VisualEvidence] = []
            if outcome.status == "generated" and (outcome.image_url or outcome.image_data_url):
                generated_visuals.append(
                    VisualEvidence(
                        asset_id=outcome.image_id,
                        caption=outcome.caption,
                        kind="generated_image",
                        mime_type=outcome.mime_type,
                        image_url=outcome.image_url,
                        image_data_url=outcome.image_data_url if not outcome.image_url else "",
                        relevance_note=(
                            f"Generated by image_generation_agent ({outcome.style}, "
                            f"{outcome.attempts} attempt(s))"
                        ),
                    )
                )
            return InvocationResponse(
                response=outcome.message,
                session_id=session_id,
                model_id=outcome.flux_model,
                visuals=generated_visuals,
                generated_image=outcome,
                metrics={
                    "flux_model": outcome.flux_model,
                    "critic_model": outcome.critic_model,
                    "attempts": outcome.attempts,
                    "quality_score": outcome.quality_score,
                    "total_cost_usd": outcome.total_cost_usd,
                },
                error=outcome.error,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "ingest_s3":
            if not payload.s3_key:
                raise HTTPException(status_code=400, detail="s3_key is required for ingest_s3.")
            if wants_stream:
                return _sse_from_event_stream(
                    system.ingest_s3_stream(
                        s3_key=payload.s3_key,
                        filename=payload.filename or "paper.pdf",
                        content_type=payload.content_type,
                        title=payload.title,
                        user_id=user_id,
                        http_client=http_client,
                    )
                )
            try:
                outcome = await system.ingest_s3(
                    s3_key=payload.s3_key,
                    filename=payload.filename or "paper.pdf",
                    content_type=payload.content_type,
                    title=payload.title,
                    user_id=user_id,
                    http_client=http_client,
                )
            except ValueError as exc:
                outcome = IngestionResult(
                    status="rejected",
                    paper=None,
                    resolved_url=None,
                    method="none",
                    message=str(exc),
                )
            except Exception as exc:
                err_msg = f"S3 upload ingestion failed ({type(exc).__name__}): {exc}"
                outcome = IngestionResult(
                    status="failed",
                    paper=None,
                    resolved_url=None,
                    method="none",
                    message=err_msg,
                )

            return InvocationResponse(
                response=outcome.message,
                session_id=session_id,
                model_id=cfg.active_model_id,
                paper=sanitize_paper_for_user(outcome.paper, user_id) if outcome.paper else None,
                ingested_papers=[sanitize_paper_for_user(p, user_id) for p in outcome.papers],
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "ingest_upload":
            if not payload.file_b64:
                raise HTTPException(status_code=400, detail="file_b64 is required for ingest_upload.")
            if wants_stream:
                try:
                    raw_bytes = base64.b64decode(payload.file_b64)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail="Invalid base64 file_b64.") from exc
                return _sse_from_event_stream(
                    system.ingest_upload_stream(
                        raw_bytes,
                        filename=payload.filename or "paper.pdf",
                        content_type=payload.content_type,
                        title=payload.title,
                        user_id=user_id,
                        http_client=http_client,
                    )
                )
            try:
                raw_bytes = base64.b64decode(payload.file_b64)
                outcome = await system.ingest_upload(
                    raw_bytes,
                    filename=payload.filename or "paper.pdf",
                    content_type=payload.content_type,
                    title=payload.title,
                    user_id=user_id,
                    http_client=http_client,
                )
            except ValueError as exc:
                outcome = IngestionResult(
                    status="rejected",
                    paper=None,
                    resolved_url=None,
                    method="none",
                    message=str(exc),
                )
            except Exception as exc:
                err_msg = f"Upload ingestion failed ({type(exc).__name__}): {exc}"
                outcome = IngestionResult(
                    status="failed",
                    paper=None,
                    resolved_url=None,
                    method="none",
                    message=err_msg,
                )

            return InvocationResponse(
                response=outcome.message,
                session_id=session_id,
                model_id=cfg.active_model_id,
                paper=sanitize_paper_for_user(outcome.paper, user_id) if outcome.paper else None,
                ingested_papers=[sanitize_paper_for_user(p, user_id) for p in outcome.papers],
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        decoded_images = _decode_chat_images(payload.images)

        prompt = (payload.prompt or "").strip()
        if not prompt and decoded_images:
            prompt = (
                "Analyze the attached image(s). If they contain research paper URLs, arXiv IDs, "
                "or references, list them clearly (and ingest them if appropriate)."
            )
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt or image attachment is required.")

        paper_ids = payload.paper_ids or payload.metadata.get("paper_ids")
        try:
            selected_model_id = normalize_selectable_model_id(
                payload.model_id or payload.metadata.get("model_id")
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _, resolved_model_id = cfg.resolve_model(selected_model_id)

        deep_mode = bool(payload.deep_mode or payload.metadata.get("deep_mode"))
        raw_search_mode = str(payload.metadata.get("search_mode") or "").strip().lower()
        search_mode: Literal["web", "academic"] | None = (
            raw_search_mode if raw_search_mode in {"web", "academic"} else None
        )
        challenge_mode = bool(payload.metadata.get("challenge_mode"))
        challenge_fact_id = (
            str(payload.metadata.get("challenge_fact_id") or payload.fact_id or "").strip() or None
        )
        raw_loaded_fact = payload.metadata.get("loaded_fact")
        loaded_fact = raw_loaded_fact if isinstance(raw_loaded_fact, dict) else None
        if wants_stream:
            return _sse_stream_response(
                prompt=prompt,
                user_id=user_id,
                session_id=session_id,
                paper_ids=paper_ids,
                images=decoded_images or None,
                model_id=selected_model_id,
                deep_mode=deep_mode,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
                challenge_fact_id=challenge_fact_id,
                loaded_fact=loaded_fact,
            )

        try:
            output = await system.invoke(
                prompt,
                user_id=user_id,
                session_id=session_id,
                paper_ids=paper_ids,
                images=decoded_images or None,
                model_id=selected_model_id,
                deep_mode=deep_mode,
                search_mode=search_mode,
                challenge_mode=challenge_mode,
                challenge_fact_id=challenge_fact_id,
                loaded_fact=loaded_fact,
                request_id=str(uuid.uuid4()),
                http_client=http_client,
            )
        except TimeoutError:
            return InvocationResponse(
                response="",
                session_id=session_id,
                model_id=resolved_model_id,
                error="Agent invocation timed out.",
                timestamp_ms=int(time.time() * 1000),
            )
        except Exception as exc:
            return InvocationResponse(
                response="",
                session_id=session_id,
                model_id=resolved_model_id,
                error=f"Agent invocation failed ({type(exc).__name__}): {exc}",
                timestamp_ms=int(time.time() * 1000),
            )

        return InvocationResponse(
            response=output.answer,
            session_id=output.session_id,
            model_id=output.model_id or resolved_model_id,
            structured_answer=output.structured_answer,
            visuals=output.visuals,
            sources=output.sources,
            loop_trace=[entry.to_dict() for entry in output.loop_trace],
            metrics=output.metrics,
            decisions=output.decisions,
            notebooks=output.notebooks,
            session_state=output.session_state,
            stash=output.stash,
            ingested_papers=output.ingested_papers,
            timestamp_ms=int(time.time() * 1000),
        )

    @app.post("/invocations/follow-up")
    async def add_follow_up(payload: InvocationRequest) -> dict[str, bool]:
        """Same contract as the BFF route, for the SPA talking to the agent in local dev."""
        return {"accepted": _offer_follow_up(payload, session_id=payload.session_id or "")}

    @app.post("/invocations/stream")
    async def invocations_stream(
        payload: InvocationRequest,
        x_amzn_bedrock_agentcore_runtime_session_id: str | None = Header(default=None),
    ) -> StreamingResponse:
        """Stream live agent thinking, tool calls, structured UI answer, and text tokens via SSE."""
        decoded_images = _decode_chat_images(payload.images)
        prompt = (payload.prompt or "").strip()
        if not prompt and decoded_images:
            prompt = (
                "Analyze the attached image(s). If they contain research paper URLs, arXiv IDs, "
                "or references, list them clearly (and ingest them if appropriate)."
            )
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt or image attachment is required.")
        session_id = (
            payload.session_id
            or x_amzn_bedrock_agentcore_runtime_session_id
            or str(uuid.uuid4())
        )
        user_id = payload.user_id or "anonymous"
        paper_ids = payload.paper_ids or payload.metadata.get("paper_ids")
        try:
            selected_model_id = normalize_selectable_model_id(
                payload.model_id or payload.metadata.get("model_id")
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        deep_mode = bool(payload.deep_mode or payload.metadata.get("deep_mode"))
        raw_search_mode = str(payload.metadata.get("search_mode") or "").strip().lower()
        search_mode: Literal["web", "academic"] | None = (
            raw_search_mode if raw_search_mode in {"web", "academic"} else None
        )
        challenge_mode = bool(payload.metadata.get("challenge_mode"))
        challenge_fact_id = (
            str(payload.metadata.get("challenge_fact_id") or payload.fact_id or "").strip() or None
        )
        raw_loaded_fact = payload.metadata.get("loaded_fact")
        loaded_fact = raw_loaded_fact if isinstance(raw_loaded_fact, dict) else None
        return _sse_stream_response(
            prompt=prompt,
            user_id=user_id,
            session_id=session_id,
            paper_ids=paper_ids,
            images=decoded_images or None,
            model_id=selected_model_id,
            deep_mode=deep_mode,
            search_mode=search_mode,
            challenge_mode=challenge_mode,
            challenge_fact_id=challenge_fact_id,
            loaded_fact=loaded_fact,
        )

    @app.get("/config")
    async def get_config() -> dict[str, dict[str, Any]]:
        """Return non-secret runtime and infrastructure variables."""
        return cfg.public_config()

    @app.post("/images/generate", response_model=ImageGenerationResponse)
    async def generate_image_endpoint(
        payload: ImageGenerationRequest,
    ) -> ImageGenerationResponse:
        """Direct REST endpoint for other services to invoke image_generation_agent."""
        outcome = await system.generate_image(
            prompt=payload.prompt,
            style=payload.style,
            aspect_ratio=payload.aspect_ratio,
            resolution=payload.resolution,
            output_format=payload.output_format,
            context=payload.context,
            max_iterations=payload.max_iterations,
            include_b64=payload.include_b64,
            session_id=payload.session_id or str(uuid.uuid4()),
            user_id=payload.user_id or "service",
            http_client=http_client,
        )
        if outcome.status != "generated":
            raise HTTPException(
                status_code=502,
                detail=outcome.error or outcome.message or "Image generation failed.",
            )
        return outcome

    @app.get("/images/{image_id}")
    @app.get("/api/images/{image_id}")
    async def get_generated_image(image_id: str) -> Response:
        """Serve a persisted generated image with immutable cache headers."""
        found = await images.aget(image_id)
        if found is None:
            raise HTTPException(status_code=404, detail=f"Generated image '{image_id}' not found.")
        raw_bytes, media_type = found
        return Response(
            content=raw_bytes,
            media_type=media_type,
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.post("/papers/upload", response_model=PaperMetadata)
    async def upload_paper(
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Form()] = None,
    ) -> PaperMetadata:
        """Hand an uploaded file (PDF, PNG/JPEG image, or text) directly to the ingestion agent."""
        raw_bytes = await file.read()
        filename = file.filename or "paper.txt"
        try:
            outcome = await system.ingest_upload(
                raw_bytes,
                filename=filename,
                content_type=file.content_type,
                title=title,
                http_client=http_client,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Upload ingestion agent failed: {exc}") from exc

        if outcome.status != "ingested" or outcome.paper is None:
            raise HTTPException(status_code=422, detail=outcome.message)
        return outcome.paper

    @app.post("/papers/upload/stream")
    async def upload_paper_stream(
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Form()] = None,
    ) -> StreamingResponse:
        """Stream live ingestion stages, VLM activity, and indexing updates for an uploaded file."""
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded paper content is empty.")
        filename = file.filename or "paper.txt"
        return _sse_from_event_stream(
            system.ingest_upload_stream(
                raw_bytes,
                filename=filename,
                content_type=file.content_type,
                title=title,
                http_client=http_client,
            )
        )

    @app.post("/papers/link", response_model=PaperMetadata)
    async def add_paper_link(payload: PaperLinkRequest) -> PaperMetadata:
        """Hand a URL directly to the ingestion agent to inspect, validate, download, and save."""
        try:
            outcome = await system.ingest_link(
                payload.url,
                title=payload.title,
                http_client=http_client,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Link ingestion agent failed: {exc}") from exc

        if outcome.status != "ingested" or outcome.paper is None:
            raise HTTPException(status_code=422, detail=outcome.message)
        return outcome.paper

    @app.post("/papers/link/stream")
    async def add_paper_link_stream(payload: PaperLinkRequest) -> StreamingResponse:
        """Stream live ingestion stages, VLM activity, and indexing updates for a paper URL."""
        return _sse_from_event_stream(
            system.ingest_link_stream(
                payload.url,
                title=payload.title,
                http_client=http_client,
            )
        )

    @app.get("/papers", response_model=list[PaperMetadata])
    async def list_papers(
        response: Response,
        limit: int | None = None,
        cursor: str | None = None,
        scope: Literal["all", "mine"] = "all",
    ) -> list[PaperMetadata]:
        """List verified papers stored in strands-dynamodb-storage (supports cursor pagination)."""
        user_id = "anonymous"
        if limit is not None or cursor is not None:
            items, next_cursor, total_count = await store.alist_papers_page_with_total(
                limit=limit or 50,
                cursor=cursor,
                added_by_user_id=user_id if scope == "mine" else None,
            )
            if next_cursor:
                response.headers["X-Next-Cursor"] = next_cursor
            if scope == "all":
                response.headers["X-Total-Count"] = str(total_count)
        else:
            items = await store.alist_papers()
            if scope == "mine":
                items = [p for p in items if user_id in p.added_by_user_ids]
            response.headers["X-Total-Count"] = str(len(items))
        return [sanitize_paper_for_user(p, user_id) for p in items]

    @app.get("/papers/search")
    async def search_papers(
        q: str = "",
        scope: Literal["all", "mine"] = "all",
    ) -> list[dict[str, Any]]:
        """Search the paper library using the configured retrieval backend."""
        user_id = "anonymous"
        hits = await store.asearch_papers(q)
        sanitized: list[dict[str, Any]] = []
        for hit in hits:
            raw_paper = hit.get("paper")
            paper_obj = (
                raw_paper
                if isinstance(raw_paper, PaperMetadata)
                else PaperMetadata.model_validate(raw_paper)
                if isinstance(raw_paper, dict)
                else None
            )
            if paper_obj is None:
                continue
            if scope == "mine" and user_id not in paper_obj.added_by_user_ids:
                continue
            sanitized.append(
                {
                    **hit,
                    "paper": sanitize_paper_for_user(paper_obj, user_id).model_dump(),
                }
            )
        return sanitized

    @app.get("/chats", response_model=list[ChatSummary])
    async def list_chats(limit: int = 50) -> list[ChatSummary]:
        """List saved chats for the local user."""
        return chats.list_chats("anonymous", limit=max(1, min(limit, 100)))

    @app.get("/chats/{session_id}", response_model=ChatDetail)
    async def get_chat(session_id: str) -> ChatDetail:
        """Load a saved chat session for the local user."""
        chat = chats.get_chat("anonymous", session_id)
        if chat is None:
            raise HTTPException(status_code=404, detail=f"Chat '{session_id}' not found.")
        return chat

    @app.delete("/chats/{session_id}")
    async def delete_chat(session_id: str) -> dict[str, Any]:
        """Delete a saved chat session for the local user."""
        if not chats.delete_chat("anonymous", session_id):
            raise HTTPException(status_code=404, detail=f"Chat '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}

    @app.get("/papers/{paper_id}/document")
    async def get_paper_document(paper_id: str) -> dict[str, Any]:
        """Return complete paper metadata, parsed pages/text, and inline view URL if available."""
        payload = await abuild_document_view_payload(store, paper_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        return payload

    @app.get("/papers/{paper_id}/file")
    async def get_paper_file(paper_id: str) -> Response:
        """Serve the actual stored PDF or text document inline from DynamoDBStorage."""
        resolved = await aresolve_paper_file_bytes(store, paper_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        data, media_type, filename = resolved
        safe_name = filename.replace('"', "").replace("\r", "").replace("\n", "")
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Content-Disposition": f'inline; filename="{safe_name}"',
                "Cache-Control": "private, max-age=300",
            },
        )

    @app.get("/papers/{paper_id}/visuals/{asset_id}")
    async def get_paper_visual(paper_id: str, asset_id: str) -> Response:
        """Serve an extracted PDF figure/graph image asset inline."""
        doc = await store.aget(paper_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        resolved = await store.aget_visual_bytes(paper_id, asset_id)
        if resolved is None:
            raise HTTPException(
                status_code=404, detail=f"Visual asset '{asset_id}' not found for paper '{paper_id}'."
            )
        data, media_type = resolved
        ext = "jpg" if media_type == "image/jpeg" else "png"
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Content-Disposition": f'inline; filename="{paper_id}-{asset_id}.{ext}"',
                "Cache-Control": "private, max-age=600",
            },
        )

    @app.get("/papers/{paper_id}")
    async def get_paper(paper_id: str) -> dict[str, Any]:
        """Return paper metadata, agent analysis, page summary, and extracted visual assets."""
        doc = await store.aget(paper_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        return {
            "metadata": doc.metadata.model_dump(),
            "pages": [{"page_number": p.page_number, "char_count": len(p.text)} for p in doc.pages],
            "visual_assets": [a.model_dump() for a in doc.visual_assets],
        }

    @app.delete("/papers/{paper_id}")
    async def delete_paper(paper_id: str) -> dict[str, Any]:
        """Delete a paper (and its vector index entries + offloaded S3 object) from DynamoDBStorage."""
        deleted = await store.adelete(paper_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        with contextlib.suppress(Exception):
            facts.delete_facts_for_paper(paper_id)
        return {"deleted": True, "paper_id": paper_id}

    def _encode_feed_cursor(offset: int) -> str:
        payload = json.dumps({"offset": max(0, int(offset))}, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(payload).decode("ascii")

    def _decode_feed_cursor(cursor: str | None) -> int:
        raw = (cursor or "").strip()
        if not raw:
            return 0
        if raw.isdigit():
            return int(raw)
        try:
            padded = raw + "=" * (-len(raw) % 4)
            decoded = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
            if isinstance(decoded, dict) and isinstance(decoded.get("offset"), int) and decoded["offset"] >= 0:
                return int(decoded["offset"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid feed cursor.") from exc
        raise HTTPException(status_code=400, detail="Invalid feed cursor.")

    @app.get("/feed", response_model=FeedResponse)
    async def get_feed(
        topic: str | None = None,
        theme: str | None = None,
        domain: str | None = None,
        category: FeedCategory | None = None,
        q: str | None = None,
        saved_only: bool = False,
        include_unverified: bool | None = None,
        include_superseded: bool = False,
        limit: int = 40,
        cursor: str | None = None,
        user_id: str = "anonymous",
    ) -> FeedResponse:
        """Return personalized Qualia-style paper-backed knowledge feed with cursor pagination."""
        profile = interests.get_profile(user_id)
        all_papers = await store.alist_papers()
        if not profile.interests and all_papers:
            seed_topics: list[str] = []
            for p in all_papers[:12]:
                if user_id == "anonymous" or user_id in p.added_by_user_ids:
                    seed_topics.extend(extract_topics_from_paper(p))
            if seed_topics:
                profile = interests.record_passive_signals(
                    user_id,
                    list(dict.fromkeys(seed_topics))[:10],
                    source="paper",
                )
        all_facts = facts.list_all_facts()
        verified_count = sum(
            1
            for f in all_facts
            if f.verification_status == "verified"
            and (include_superseded or getattr(f, "fact_status", "active") != "superseded")
        )
        papers_with_facts_ids = {f.paper_id for f in all_facts}
        papers_with_facts = sum(1 for p in all_papers if p.paper_id in papers_with_facts_ids)
        effective_include_unverified = (
            include_unverified if include_unverified is not None else (verified_count == 0)
        )
        available_domains = compute_available_domains(
            all_facts,
            include_unverified=effective_include_unverified,
            include_superseded=include_superseded,
        )

        candidate_facts = all_facts
        cleaned_theme = (theme or "").strip().lower()
        if cleaned_theme and cleaned_theme != "all":
            candidate_facts = [
                f for f in all_facts if f.ensure_defaults().visual_theme.lower() == cleaned_theme
            ]

        page_size = max(1, min(limit, 100))
        offset = _decode_feed_cursor(cursor)
        ranked = rank_feed_facts(
            candidate_facts,
            profile,
            domain=domain,
            category=category,
            topic_filter=topic,
            query=q,
            saved_only=saved_only,
            include_unverified=effective_include_unverified,
            include_superseded=include_superseded,
            one_per_paper=not saved_only,
            limit=offset + page_size + 1,
        )
        page_items = ranked[offset : offset + page_size]
        has_more = len(ranked) > offset + page_size
        next_cursor = _encode_feed_cursor(offset + page_size) if has_more else None
        return FeedResponse(
            items=page_items,
            profile=profile,
            available_domains=available_domains,
            total_verified_facts=verified_count,
            papers_total=len(all_papers),
            papers_with_facts=papers_with_facts,
            papers_needing_backfill=max(0, len(all_papers) - papers_with_facts),
            next_cursor=next_cursor,
            has_more=has_more,
        )

    @app.post("/feed/backfill", response_model=BackfillFactsResult)
    async def backfill_feed_facts(payload: BackfillFactsRequest | None = None) -> BackfillFactsResult:
        """Extract & verify 1-5 PaperFacts for existing library papers missing facts."""
        req = payload or BackfillFactsRequest()
        return await system.backfill_facts(
            paper_ids=req.paper_ids,
            limit=req.limit,
            force=req.force,
            http_client=http_client,
        )

    @app.post("/feed/{fact_id}/feedback", response_model=UserInterestProfile)
    async def feed_fact_feedback(
        fact_id: str,
        payload: FactFeedbackRequest,
        user_id: str = "anonymous",
    ) -> UserInterestProfile:
        """Save, like, or dismiss a fact card and reinforce/dampen its topics in user interests."""
        fact = facts.get_fact(fact_id)
        if fact is None:
            raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found.")
        return interests.record_fact_feedback(user_id, fact, payload.action)

    @app.get("/interests", response_model=UserInterestProfile)
    async def get_interests(user_id: str = "anonymous") -> UserInterestProfile:
        """Return the user's explicit and passively inferred interest profile."""
        return interests.get_profile(user_id)

    @app.post("/interests", response_model=UserInterestProfile)
    async def add_interest(
        payload: AddInterestRequest,
        user_id: str = "anonymous",
    ) -> UserInterestProfile:
        """Add or boost an explicit user area of interest."""
        return interests.add_explicit_interest(user_id, payload.label, pinned=payload.pinned)

    @app.patch("/interests/{slug}", response_model=UserInterestProfile)
    async def update_interest(
        slug: str,
        payload: UpdateInterestRequest,
        user_id: str = "anonymous",
    ) -> UserInterestProfile:
        """Pin, unpin, mute, or unmute a user interest."""
        return interests.update_interest(
            user_id,
            slug,
            pinned=payload.pinned,
            muted=payload.muted,
        )

    @app.delete("/interests/{slug}", response_model=UserInterestProfile)
    async def delete_interest(slug: str, user_id: str = "anonymous") -> UserInterestProfile:
        """Remove a topic from the user's interest profile."""
        return interests.remove_interest(user_id, slug)

    @app.get("/agents", response_model=AgentsOverviewResponse)
    @app.get("/api/agents", response_model=AgentsOverviewResponse)
    async def get_agents_overview() -> AgentsOverviewResponse:
        """Return live overview of all registered agents, their tools, system prompts, and skills."""
        return system.get_agents_overview()

    @app.get("/traces", response_model=list[ExecutionTraceRecord])
    async def list_traces(
        limit: int = 50,
        agent: str | None = None,
        action: str | None = None,
        status: str | None = None,
        job_id: str | None = None,
    ) -> list[ExecutionTraceRecord]:
        """List recent agent execution traces with server-side agent/action/status/job filtering."""
        capped = max(1, min(limit, 100))
        return traces.list_traces(
            limit=capped,
            agent=agent,
            action=action,
            status=status,
            job_id=job_id,
        )

    @app.get("/traces/{trace_id}", response_model=ExecutionTraceRecord)
    async def get_trace(trace_id: str) -> ExecutionTraceRecord:
        """Return a single persisted agent execution trace."""
        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        return record

    @app.get("/traces/{trace_id}/timeline")
    async def get_trace_timeline(
        trace_id: str,
        include_cloudwatch: bool = True,
    ) -> dict[str, Any]:
        """Return a unified End-to-End Timeline for a trace."""
        import os

        from paper_core.timeline import build_trace_timeline

        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        timeline = build_trace_timeline(
            record,
            region_name=os.getenv("AWS_REGION", "us-east-1"),
            bff_log_group=os.getenv("BFF_LOG_GROUP_NAME", ""),
            agentcore_log_group_prefix=os.getenv("AGENTCORE_LOG_GROUP_PREFIX", ""),
            batch_worker_log_group=(
                os.getenv("BATCH_WORKER_LOG_GROUP_NAME", "") or cfg.batch_worker_log_group_name
            ),
            agent_runtime_arn=os.getenv("AGENT_RUNTIME_ARN", ""),
            include_cloudwatch=include_cloudwatch,
        )
        return timeline.model_dump()

    @app.get("/rag-evals/overview")
    async def get_rag_evals_overview(
        paper_id: str | None = None,
        search_limit: int = 40,
        include_chunks: bool = True,
        chunk_limit: int | None = None,
        include_vectors: bool = False,
        compact_searches: bool = False,
    ) -> dict[str, Any]:
        """Return database structure, documents, chunks, search index statistics, latency and recent searches."""
        capped_chunk_limit = max(1, min(chunk_limit, 2000)) if chunk_limit is not None else None
        return await store.abuild_rag_evals_overview(
            paper_id=paper_id.strip() if paper_id and paper_id.strip() else None,
            search_limit=max(1, min(search_limit, 100)),
            include_chunks=include_chunks,
            chunk_limit=capped_chunk_limit,
            include_vectors=include_vectors,
            compact_searches=compact_searches,
        )

    @app.get("/rag-evals/searches", response_model=list[RagSearchTrace])
    async def list_rag_eval_searches(limit: int = 50) -> list[RagSearchTrace]:
        """List recent RAG searches with dense, sparse, fused and reranked results."""
        return await store.alist_rag_searches(limit=max(1, min(limit, 100)))

    @app.post("/rag-evals/search", response_model=RagSearchTrace)
    async def run_rag_eval_search(payload: RagEvalSearchRequest) -> RagSearchTrace:
        """Run a live RAG search and return ranked results and stage latencies."""
        cleaned = payload.query.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="query must not be empty.")
        try:
            _, trace = await store.asearch_memory_with_trace(
                cleaned,
                max_search_results=payload.top_k,
                allowed_paper_ids=payload.paper_ids or None,
                excluded_paper_ids=payload.excluded_paper_ids or None,
                mode=payload.mode,
                trace_source="rag_eval_playground",
                record_trace=payload.record,
            )
        except httpx.TimeoutException as exc:
            raise HTTPException(
                status_code=504,
                detail="Search backend timed out while running the RAG query. Please retry.",
            ) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Search backend request failed: {type(exc).__name__}",
            ) from exc
        return trace

    @app.post("/rag-evals/bm25/tokenize")
    async def tokenize_bm25_query(payload: Bm25TokenizeRequest) -> dict[str, Any]:
        """Inspect query tokens, removed stopwords and expanded sub-tokens."""
        return await store.aanalyze_bm25_query(payload.text)

    return app

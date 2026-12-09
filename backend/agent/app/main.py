"""FastAPI AgentCore Runtime + Unified Agentic Paper Ingestion & Paper Q&A API."""

from __future__ import annotations

import base64
import time
import uuid
from typing import Annotated, Any, Literal

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from paper_core.models import IngestionResult, PaperMetadata
from paper_core.store import AwsPaperStore, LocalPaperStore, PaperStore
from paper_core.traces import (
    DynamoDBTraceStore,
    ExecutionTraceRecord,
    LocalTraceStore,
    TraceStore,
)
from pydantic import BaseModel, Field

from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings


class InvocationRequest(BaseModel):
    action: Literal["ask", "ingest_link", "ingest_upload", "ingest_s3"] = "ask"
    prompt: str | None = Field(default=None, max_length=32000)
    url: str | None = None
    title: str | None = None
    filename: str | None = None
    content_type: str | None = None
    file_b64: str | None = None
    s3_key: str | None = None
    session_id: str | None = None
    user_id: str | None = None
    paper_ids: list[str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class InvocationResponse(BaseModel):
    response: str
    session_id: str
    model_id: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    loop_trace: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    decisions: dict[str, Any] = Field(default_factory=dict)
    paper: PaperMetadata | None = None
    ingestion: IngestionResult | None = None
    error: str | None = None
    timestamp_ms: int


class PaperLinkRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    title: str | None = Field(default=None, max_length=300)


class PingResponse(BaseModel):
    status: str
    time_of_last_update: int


def _build_paper_store(cfg: Settings) -> PaperStore:
    if cfg.paper_store_backend == "aws":
        return AwsPaperStore(
            table_name=cfg.dynamodb_table_name,
            bucket_name=cfg.papers_s3_bucket,
            region_name=cfg.aws_region,
        )
    return LocalPaperStore(cfg.data_dir)


def _build_trace_store(cfg: Settings) -> TraceStore:
    if cfg.paper_store_backend == "aws":
        return DynamoDBTraceStore(
            table_name=cfg.dynamodb_table_name,
            region_name=cfg.aws_region,
        )
    return LocalTraceStore(cfg.data_dir)


def create_app(
    *,
    settings: Settings | None = None,
    paper_store: PaperStore | None = None,
    trace_store: TraceStore | None = None,
    agent_system: AgentSystemFactory | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    store = paper_store or _build_paper_store(cfg)
    traces = trace_store or _build_trace_store(cfg)
    system = agent_system or AgentSystemFactory(cfg, paper_store=store, trace_store=traces)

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
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.get("/ping", response_model=PingResponse)
    async def ping() -> PingResponse:
        """Required Bedrock AgentCore Runtime health check endpoint."""
        return PingResponse(status="Healthy", time_of_last_update=int(time.time()))

    @app.post("/invocations", response_model=InvocationResponse)
    async def invocations(
        payload: InvocationRequest,
        x_amzn_bedrock_agentcore_runtime_session_id: str | None = Header(default=None),
    ) -> InvocationResponse:
        """Required Bedrock AgentCore Runtime invocation endpoint."""
        session_id = (
            payload.session_id
            or x_amzn_bedrock_agentcore_runtime_session_id
            or str(uuid.uuid4())
        )
        user_id = payload.user_id or "anonymous"

        if payload.action == "ingest_link":
            if not payload.url:
                raise HTTPException(status_code=400, detail="url is required for ingest_link.")
            try:
                outcome = await system.ingest_link(
                    payload.url,
                    title=payload.title,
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
                paper=outcome.paper,
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "ingest_s3":
            if not payload.s3_key:
                raise HTTPException(status_code=400, detail="s3_key is required for ingest_s3.")
            try:
                outcome = await system.ingest_s3(
                    s3_key=payload.s3_key,
                    filename=payload.filename or "paper.pdf",
                    content_type=payload.content_type,
                    title=payload.title,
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
                paper=outcome.paper,
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        if payload.action == "ingest_upload":
            if not payload.file_b64:
                raise HTTPException(status_code=400, detail="file_b64 is required for ingest_upload.")
            try:
                raw_bytes = base64.b64decode(payload.file_b64)
                outcome = await system.ingest_upload(
                    raw_bytes,
                    filename=payload.filename or "paper.pdf",
                    content_type=payload.content_type,
                    title=payload.title,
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
                paper=outcome.paper,
                ingestion=outcome,
                error=None if outcome.status == "ingested" else outcome.message,
                timestamp_ms=int(time.time() * 1000),
            )

        prompt = (payload.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required.")

        paper_ids = payload.paper_ids or payload.metadata.get("paper_ids")

        try:
            output = await system.invoke(
                prompt,
                user_id=user_id,
                session_id=session_id,
                paper_ids=paper_ids,
                request_id=str(uuid.uuid4()),
                http_client=http_client,
            )
        except TimeoutError:
            return InvocationResponse(
                response="",
                session_id=session_id,
                model_id=cfg.active_model_id,
                error="Agent invocation timed out.",
                timestamp_ms=int(time.time() * 1000),
            )
        except Exception as exc:
            return InvocationResponse(
                response="",
                session_id=session_id,
                model_id=cfg.active_model_id,
                error=f"Agent invocation failed ({type(exc).__name__}): {exc}",
                timestamp_ms=int(time.time() * 1000),
            )

        return InvocationResponse(
            response=output.answer,
            session_id=output.session_id,
            model_id=cfg.active_model_id,
            loop_trace=[entry.to_dict() for entry in output.loop_trace],
            metrics=output.metrics,
            decisions=output.decisions,
            timestamp_ms=int(time.time() * 1000),
        )

    @app.get("/config")
    async def get_config() -> dict[str, dict[str, Any]]:
        """Return non-secret runtime and infrastructure variables."""
        return cfg.public_config()

    @app.post("/papers/upload", response_model=PaperMetadata)
    async def upload_paper(
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Form()] = None,
    ) -> PaperMetadata:
        """Hand an uploaded file directly to the ingestion agent to verify, analyze, and save."""
        raw_bytes = await file.read()
        filename = file.filename or "paper.txt"
        try:
            outcome = await system.ingest_upload(
                raw_bytes,
                filename=filename,
                content_type=file.content_type,
                title=title,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Upload ingestion agent failed: {exc}") from exc

        if outcome.status != "ingested" or outcome.paper is None:
            raise HTTPException(status_code=422, detail=outcome.message)
        return outcome.paper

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

    @app.get("/papers", response_model=list[PaperMetadata])
    async def list_papers() -> list[PaperMetadata]:
        """List all verified papers stored in S3/DynamoDB."""
        return store.list_papers()

    @app.get("/papers/{paper_id}")
    async def get_paper(paper_id: str) -> dict[str, Any]:
        """Return paper metadata, agent analysis, and page summary."""
        doc = store.get(paper_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        return {
            "metadata": doc.metadata.model_dump(),
            "pages": [{"page_number": p.page_number, "char_count": len(p.text)} for p in doc.pages],
        }

    @app.delete("/papers/{paper_id}")
    async def delete_paper(paper_id: str) -> dict[str, Any]:
        """Delete a paper from S3 and DynamoDB."""
        deleted = store.delete(paper_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        return {"deleted": True, "paper_id": paper_id}

    @app.get("/traces", response_model=list[ExecutionTraceRecord])
    async def list_traces(limit: int = 50) -> list[ExecutionTraceRecord]:
        """List recent agent execution traces, loop events, and errors."""
        return traces.list_traces(limit=max(1, min(limit, 100)))

    @app.get("/traces/{trace_id}", response_model=ExecutionTraceRecord)
    async def get_trace(trace_id: str) -> ExecutionTraceRecord:
        """Return a single persisted agent execution trace."""
        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        return record

    return app

"""Edge BFF service: handles auth, S3 presigned uploads, and Bedrock AgentCore Runtime invocation."""

from __future__ import annotations

import base64
import json
import os
import re
import time
import uuid
from typing import Annotated, Any, Protocol

import boto3
from botocore.config import Config as BotoConfig
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from paper_core.models import PaperMetadata
from paper_core.store import AwsPaperStore, LocalPaperStore, PaperStore
from paper_core.traces import (
    DynamoDBTraceStore,
    ExecutionTraceRecord,
    LocalTraceStore,
    TraceStore,
)
from pydantic import BaseModel, Field


class AgentCoreClient(Protocol):
    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]: ...


class ChatImageAttachment(BaseModel):
    filename: str = Field(default="image.png", max_length=255)
    content_type: str = Field(default="image/png", max_length=64)
    data_b64: str = Field(..., min_length=4)


class BffInvocationRequest(BaseModel):
    prompt: str = Field(default="", max_length=32000)
    session_id: str | None = None
    paper_ids: list[str] | None = None
    images: list[ChatImageAttachment] = Field(default_factory=list, max_length=4)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BffPaperLinkRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    title: str | None = Field(default=None, max_length=300)


class PresignedUploadRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: str = Field(default="application/pdf", max_length=120)


class PresignedUploadResponse(BaseModel):
    upload_url: str
    s3_key: str
    content_type: str


class IngestStagedRequest(BaseModel):
    s3_key: str = Field(..., min_length=3, max_length=512)
    filename: str = Field(..., min_length=1, max_length=255)
    content_type: str | None = Field(default=None, max_length=120)
    title: str | None = Field(default=None, max_length=300)


def _normalize_runtime_session_id(session_id: str | None) -> str:
    """Bedrock AgentCore requires runtimeSessionId length between 33 and 256 characters."""
    sid = (session_id or "").strip()
    if len(sid) >= 33:
        return sid[:256]
    if sid:
        padded = f"{sid}-{uuid.uuid4()}"
        return padded[:256]
    return str(uuid.uuid4())  # 36 chars


def _decode_runtime_response(raw_response: Any) -> dict[str, Any]:
    if hasattr(raw_response, "read"):
        raw_bytes = raw_response.read()
        text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else str(raw_bytes)
        return json.loads(text)
    if isinstance(raw_response, (bytes, bytearray)):
        return json.loads(raw_response.decode("utf-8"))
    if isinstance(raw_response, str):
        return json.loads(raw_response)
    if isinstance(raw_response, dict):
        return raw_response
    return {"response": str(raw_response)}


def create_app(
    *,
    aws_region: str | None = None,
    agent_runtime_arn: str | None = None,
    require_auth: bool | None = None,
    agentcore_client: AgentCoreClient | None = None,
    paper_store: PaperStore | None = None,
    trace_store: TraceStore | None = None,
) -> FastAPI:
    region = aws_region or os.getenv("AWS_REGION", "us-east-1")
    runtime_arn = (
        agent_runtime_arn
        if agent_runtime_arn is not None
        else os.getenv("AGENT_RUNTIME_ARN", "")
    )
    enforce_auth = (
        require_auth
        if require_auth is not None
        else os.getenv("REQUIRE_AUTH_HEADER", "true").lower() == "true"
    )
    if not runtime_arn:
        raise ValueError("AGENT_RUNTIME_ARN must be configured for the Edge BFF service.")

    client: AgentCoreClient = agentcore_client or boto3.client(
        "bedrock-agentcore",
        region_name=region,
        config=BotoConfig(read_timeout=180, connect_timeout=10),
    )

    if paper_store is not None:
        store = paper_store
    elif os.getenv("PAPERS_S3_BUCKET") and os.getenv("DYNAMODB_TABLE_NAME"):
        store = AwsPaperStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            bucket_name=os.environ["PAPERS_S3_BUCKET"],
            region_name=region,
        )
    else:
        store = LocalPaperStore(os.getenv("DATA_DIR", "./data"))

    if trace_store is not None:
        traces = trace_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        traces = DynamoDBTraceStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        traces = LocalTraceStore(os.getenv("DATA_DIR", "./data"))

    app = FastAPI(
        title="Paper Q&A Edge BFF",
        version="1.0.0",
        description="Authenticated API edge for paper ingestion and Bedrock AgentCore invocation.",
    )

    def _check_auth(authorization: str | None) -> None:
        if enforce_auth and (not authorization or not authorization.startswith("Bearer ")):
            raise HTTPException(status_code=401, detail="Missing Bearer access token.")

    def _invoke_runtime(payload_dict: dict[str, Any], session_id: str | None = None) -> dict[str, Any]:
        runtime_session_id = _normalize_runtime_session_id(session_id)
        try:
            result = client.invoke_agent_runtime(
                agentRuntimeArn=runtime_arn,
                runtimeSessionId=runtime_session_id,
                contentType="application/json",
                accept="application/json",
                payload=json.dumps(payload_dict).encode("utf-8"),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"AgentCore Runtime invocation failed: {exc}"
            ) from exc
        return _decode_runtime_response(result.get("response", result))

    @app.get("/ping")
    def ping() -> dict[str, Any]:
        return {"status": "Healthy", "time_of_last_update": int(time.time())}

    @app.post("/api/invocations")
    @app.post("/invocations")
    def invoke_agent(
        payload: BffInvocationRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(authorization)
        if not payload.prompt.strip() and not payload.images:
            raise HTTPException(
                status_code=400, detail="Either prompt or at least one image attachment is required."
            )
        normalized_images: list[dict[str, str]] = []
        for img in payload.images:
            ct = img.content_type.split(";")[0].strip().lower()
            if ct == "image/jpg":
                ct = "image/jpeg"
            if ct not in {"image/png", "image/jpeg"}:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported image type '{img.content_type}'. Allowed: image/png, image/jpeg.",
                )
            normalized_images.append(
                {
                    "filename": img.filename,
                    "content_type": ct,
                    "data_b64": img.data_b64,
                }
            )
        session_id = _normalize_runtime_session_id(payload.session_id)
        resp = _invoke_runtime(
            {
                "action": "ask",
                "prompt": payload.prompt,
                "session_id": session_id,
                "paper_ids": payload.paper_ids,
                "images": normalized_images,
                "metadata": payload.metadata,
            },
            session_id=session_id,
        )
        if resp.get("error"):
            raise HTTPException(status_code=502, detail=str(resp["error"]))
        return resp

    @app.post("/api/papers/upload-url", response_model=PresignedUploadResponse)
    @app.post("/papers/upload-url", response_model=PresignedUploadResponse)
    def create_upload_url(
        payload: PresignedUploadRequest,
        authorization: str | None = Header(default=None),
    ) -> PresignedUploadResponse:
        """Issue a presigned S3 PUT URL so large PDFs upload directly to S3 bypassing WAF/ALB."""
        _check_auth(authorization)
        if not isinstance(store, AwsPaperStore):
            raise HTTPException(
                status_code=501,
                detail="Direct S3 presigned upload is only enabled on AWS storage.",
            )
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", payload.filename.rsplit("/", 1)[-1]) or "paper.pdf"
        s3_key = f"staging/{uuid.uuid4().hex}/{safe_name}"
        content_type = payload.content_type or "application/pdf"
        upload_url = store.create_presigned_upload_url(s3_key=s3_key, content_type=content_type)
        return PresignedUploadResponse(
            upload_url=upload_url,
            s3_key=s3_key,
            content_type=content_type,
        )

    @app.post("/api/papers/ingest-staged", response_model=PaperMetadata)
    @app.post("/papers/ingest-staged", response_model=PaperMetadata)
    def ingest_staged_paper(
        payload: IngestStagedRequest,
        authorization: str | None = Header(default=None),
    ) -> PaperMetadata:
        """Tell AgentCore Runtime to read a staged S3 upload, verify via VLM agent, and save."""
        _check_auth(authorization)
        if not payload.s3_key.startswith("staging/"):
            raise HTTPException(status_code=400, detail="Invalid staged S3 key.")
        resp = _invoke_runtime(
            {
                "action": "ingest_s3",
                "s3_key": payload.s3_key,
                "filename": payload.filename,
                "content_type": payload.content_type,
                "title": payload.title,
            },
            session_id=f"ingest-{uuid.uuid4()}",
        )
        ingestion = resp.get("ingestion") or {}
        if ingestion.get("status") != "ingested" or not resp.get("paper"):
            detail = ingestion.get("message") or resp.get("response") or "Upload ingestion failed."
            raise HTTPException(status_code=422, detail=detail)
        return PaperMetadata.model_validate(resp["paper"])

    @app.post("/api/papers/upload", response_model=PaperMetadata)
    @app.post("/papers/upload", response_model=PaperMetadata)
    async def upload_paper(
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Form()] = None,
        authorization: Annotated[str | None, Header()] = None,
    ) -> PaperMetadata:
        _check_auth(authorization)
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded paper content is empty.")
        resp = _invoke_runtime(
            {
                "action": "ingest_upload",
                "filename": file.filename or "paper.pdf",
                "content_type": file.content_type,
                "title": title,
                "file_b64": base64.b64encode(raw_bytes).decode("ascii"),
            },
            session_id=f"upload-{uuid.uuid4()}",
        )
        ingestion = resp.get("ingestion") or {}
        if ingestion.get("status") != "ingested" or not resp.get("paper"):
            detail = ingestion.get("message") or resp.get("response") or "Upload ingestion failed."
            raise HTTPException(status_code=422, detail=detail)
        return PaperMetadata.model_validate(resp["paper"])

    @app.post("/api/papers/link", response_model=PaperMetadata)
    @app.post("/papers/link", response_model=PaperMetadata)
    async def add_paper_link(
        payload: BffPaperLinkRequest,
        authorization: str | None = Header(default=None),
    ) -> PaperMetadata:
        _check_auth(authorization)
        resp = _invoke_runtime(
            {
                "action": "ingest_link",
                "url": payload.url,
                "title": payload.title,
            },
            session_id=f"link-{uuid.uuid4()}",
        )
        ingestion = resp.get("ingestion") or {}
        if ingestion.get("status") != "ingested" or not resp.get("paper"):
            detail = ingestion.get("message") or resp.get("response") or "Link ingestion failed."
            raise HTTPException(status_code=422, detail=detail)
        return PaperMetadata.model_validate(resp["paper"])

    @app.get("/api/papers", response_model=list[PaperMetadata])
    @app.get("/papers", response_model=list[PaperMetadata])
    def list_papers(authorization: str | None = Header(default=None)) -> list[PaperMetadata]:
        _check_auth(authorization)
        return store.list_papers()

    @app.delete("/api/papers/{paper_id}")
    @app.delete("/papers/{paper_id}")
    def delete_paper(
        paper_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _check_auth(authorization)
        if not store.delete(paper_id):
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        return {"deleted": True, "paper_id": paper_id}

    @app.get("/api/traces", response_model=list[ExecutionTraceRecord])
    @app.get("/traces", response_model=list[ExecutionTraceRecord])
    def list_traces(
        limit: int = 50,
        authorization: str | None = Header(default=None),
    ) -> list[ExecutionTraceRecord]:
        _check_auth(authorization)
        return traces.list_traces(limit=max(1, min(limit, 100)))

    @app.get("/api/traces/{trace_id}", response_model=ExecutionTraceRecord)
    @app.get("/traces/{trace_id}", response_model=ExecutionTraceRecord)
    def get_trace(
        trace_id: str,
        authorization: str | None = Header(default=None),
    ) -> ExecutionTraceRecord:
        _check_auth(authorization)
        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        return record

    @app.get("/api/config")
    @app.get("/config")
    def get_runtime_config(
        authorization: str | None = Header(default=None),
    ) -> dict[str, dict[str, Any]]:
        """Return all non-secret infrastructure and runtime variables for observability."""
        _check_auth(authorization)
        provider = os.getenv("MODEL_PROVIDER", "gemini")
        gemini_model = os.getenv("GEMINI_MODEL_ID", "gemini-4-neon")
        bedrock_model = os.getenv("BEDROCK_MODEL_ID", "eu.anthropic.claude-sonnet-4-6")
        active_model = gemini_model if provider == "gemini" else bedrock_model
        return {
            "model_and_agent": {
                "model_provider": provider,
                "active_model_id": active_model,
                "gemini_model_id": gemini_model,
                "gemini_thinking_level": os.getenv("GEMINI_THINKING_LEVEL", "low (dynamic: low/high)"),
                "gemini_decision_model_id": os.getenv("GEMINI_DECISION_MODEL_ID", "gemini-decision-1"),
                "decision_model_enabled": os.getenv("ENABLE_DECISION_MODEL", "true"),
                "decision_capabilities": "ingestion_gatekeeper, query_router, paper_selector, multimodal_claim_verifier",
                "web_search": (
                    "native Strands GeminiModel GoogleSearch"
                    if os.getenv("ENABLE_WEB_SEARCH", "true").lower() == "true"
                    else "disabled"
                ),
                "web_fetch": (
                    "native Strands vended_tools.web_fetch (markdown)"
                    if os.getenv("ENABLE_WEB_FETCH", "true").lower() == "true"
                    else "disabled"
                ),
                "gemini_api_key_secret": os.getenv("GEMINI_API_KEY_SECRET_NAME", "(not set)"),
                "bedrock_model_id": bedrock_model,
                "agent_architecture": "single-agent (paper_agent) + gemini-decision-1 control plane",
                "pdf_ingestion_mode": "raw-bytes-direct-vlm (no pypdf)",
                "conversation_manager": "SummarizingConversationManager (proactive_threshold=0.15, preserve_recent=6)",
                "agent_runtime_arn": runtime_arn,
            },
            "aws_infrastructure": {
                "environment": os.getenv("ENVIRONMENT", "dev"),
                "aws_region": region,
                "agentcore_network_mode": os.getenv("AGENTCORE_NETWORK_MODE", "VPC"),
                "enable_waf": os.getenv("ENABLE_WAF", "true"),
                "enable_frontend": os.getenv("ENABLE_FRONTEND", "true"),
                "enable_agentcore_memory": os.getenv("ENABLE_AGENTCORE_MEMORY", "true"),
                "bff_read_timeout_s": 180,
                "alb_idle_timeout_s": 300,
                "cloudfront_read_timeout_s": 60,
            },
            "storage_and_sessions": {
                "paper_store_backend": os.getenv(
                    "PAPER_STORE_BACKEND",
                    "aws" if isinstance(store, AwsPaperStore) else "local",
                ),
                "papers_s3_bucket": os.getenv("PAPERS_S3_BUCKET", "(local)"),
                "dynamodb_table_name": os.getenv("DYNAMODB_TABLE_NAME", "(local)"),
                "session_storage_backend": os.getenv("SESSION_STORAGE_BACKEND", "s3"),
                "s3_session_prefix": os.getenv("S3_SESSION_PREFIX", "sessions/"),
            },
            "auth_and_edge": {
                "require_auth_header": enforce_auth,
                "cognito_user_pool_id": os.getenv("COGNITO_USER_POOL_ID", "(frontend-configured)"),
                "cognito_client_id": os.getenv("COGNITO_CLIENT_ID", "(frontend-configured)"),
                "cognito_domain": os.getenv("COGNITO_DOMAIN", "(frontend-configured)"),
            },
        }

    return app

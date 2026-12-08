"""Edge BFF service: handles auth, paper upload/link ingestion, and AgentCore Runtime invocation."""

from __future__ import annotations

import base64
import json
import os
import time
import uuid
from typing import Annotated, Any, Protocol

import boto3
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


class BffInvocationRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000)
    session_id: str | None = None
    paper_ids: list[str] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BffPaperLinkRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    title: str | None = Field(default=None, max_length=300)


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
        "bedrock-agentcore", region_name=region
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

    def _invoke_runtime(payload_dict: dict[str, Any], session_id: str) -> dict[str, Any]:
        try:
            result = client.invoke_agent_runtime(
                agentRuntimeArn=runtime_arn,
                runtimeSessionId=session_id,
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
        session_id = payload.session_id or str(uuid.uuid4())
        return _invoke_runtime(
            {
                "action": "ask",
                "prompt": payload.prompt,
                "session_id": session_id,
                "paper_ids": payload.paper_ids,
                "metadata": payload.metadata,
            },
            session_id=session_id,
        )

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
            session_id=f"upload-{uuid.uuid4().hex[:10]}",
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
            session_id=f"link-{uuid.uuid4().hex[:10]}",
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

    return app

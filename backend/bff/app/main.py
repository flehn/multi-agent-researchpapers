"""Edge BFF service: handles auth, S3 presigned uploads, and Bedrock AgentCore Runtime invocation."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol
from urllib.parse import urlsplit, urlunsplit

import boto3
import httpx
from botocore.config import Config as BotoConfig
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from paper_core.admins import (
    DEFAULT_ADMIN_GROUP_NAME,
    AdminService,
    AdminStore,
    DynamoDBAdminStore,
    LocalAdminStore,
)
from paper_core.agents_catalog import AgentsOverviewResponse
from paper_core.auth import AuthenticatedUser, CognitoJwtVerifier, verify_origin_secret
from paper_core.batch_jobs import (
    BatchIngestionJob,
    BatchJobStore,
    BatchPaperItem,
    DynamoDBBatchJobStore,
    LocalBatchJobStore,
    build_batch_job_payload_for_sqs,
    build_crawl_references_payload_for_sqs,
)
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
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)
from paper_core.embedder import (
    DEFAULT_NEMOTRON_DIMENSIONS,
    DEFAULT_NEMOTRON_MODEL,
    DEFAULT_NEMOTRON_URL,
    build_embedder,
)
from paper_core.fact_share import (
    SpaHtmlCache,
    build_fact_card,
    collect_study_refs,
    list_related_facts_for_paper,
    render_fact_og_png,
    render_fact_share_html,
    resolve_public_origin,
    sanitize_public_study,
)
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
    PaperFact,
    UserInterestProfile,
    compute_available_domains,
    extract_topics_from_paper,
    rank_feed_facts,
)
from paper_core.image_store import GeneratedImageStore, build_generated_image_store
from paper_core.logging_config import configure_service_logging
from paper_core.models import (
    AVAILABLE_MAIN_MODELS,
    DEFAULT_MAIN_MODEL_ID,
    ImageGenerationRequest,
    ImageGenerationResponse,
    PaperMetadata,
    canonicalize_model_id,
    normalize_selectable_model_id,
    sanitize_paper_for_user,
)
from paper_core.projects import DynamoDBProjectStore, LocalProjectStore, ProjectStore
from paper_core.rag_evals import RagSearchTrace
from paper_core.rate_limit import install_unauthenticated_rate_limit_middleware
from paper_core.reading_list import (
    extract_reading_list_candidates,
    is_reading_list_document,
    is_text_reading_list_file,
)
from paper_core.search_engine import build_search_engine
from paper_core.store import (
    PaperStore,
    abuild_document_view_payload,
    aresolve_paper_file_bytes,
    safe_download_filename,
)
from paper_core.timeline import TraceTimelineResponse, build_trace_timeline
from paper_core.traces import (
    DynamoDBTraceStore,
    ExecutionTraceRecord,
    LocalTraceStore,
    TraceStore,
)
from paper_core.workspace import (
    DynamoDBWorkspaceStore,
    LocalWorkspaceStore,
    WorkspaceStore,
    present_paper,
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
    model_id: str | None = Field(default=None, max_length=256)
    deep_mode: bool = False
    images: list[ChatImageAttachment] = Field(default_factory=list, max_length=4)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BffFollowUpRequest(BaseModel):
    # Must be the running session's exact AgentCore id: padding a short one starts a new session.
    session_id: str = Field(..., min_length=33, max_length=256)
    follow_up_id: str = Field(..., min_length=1, max_length=64)
    prompt: str = Field(..., max_length=32000)


class BffPaperLinkRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    title: str | None = Field(default=None, max_length=300)
    auto_crawl: bool | None = None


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
    auto_crawl: bool | None = None


class AsyncIngestRequest(BaseModel):
    s3_key: str | None = Field(default=None, max_length=512)
    url: str | None = Field(default=None, max_length=2048)
    filename: str = Field(default="paper.pdf", max_length=255)
    content_type: str | None = Field(default=None, max_length=120)
    title: str | None = Field(default=None, max_length=300)
    auto_crawl: bool | None = None


class PaginatedFeedResponse(FeedResponse):
    """FeedResponse extended with cursor pagination metadata."""

    next_cursor: str | None = None
    has_more: bool = False


class BatchIngestRequest(BaseModel):
    s3_key: str | None = Field(default=None, max_length=512)
    text: str | None = Field(default=None, max_length=2_000_000)
    filename: str = Field(default="reading-list.md", max_length=255)
    content_type: str | None = Field(default="text/markdown", max_length=120)
    max_items: int = Field(default=500, ge=1, le=500)


class ReferenceCrawlRequest(BaseModel):
    max_depth: int | None = Field(default=None, ge=1, le=6)
    max_papers: int | None = Field(default=None, ge=1, le=500)
    max_refs_per_paper: int | None = Field(default=None, ge=1, le=500)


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


def _iter_unbuffered_stream(raw_stream: Any) -> Iterator[bytes]:
    """Yield SSE chunks from a botocore StreamingBody without waiting for a 1 KB buffer.

    botocore's ``StreamingBody.iter_chunks(chunk_size=1024)`` delegates to ``read(1024)``,
    which blocks until 1,024 bytes accumulate across HTTP chunks. For SSE streams whose
    initial status/thinking frames are ~150-300 bytes, that stalls the UI until enough
    LLM tokens arrive. Reading directly from urllib3's ``read_chunked(amt=None)`` (or
    ``read1``) flushes each HTTP chunk immediately as AgentCore writes it.
    """
    try:
        raw_http = getattr(raw_stream, "_raw_stream", None)
        supports_chunked = getattr(raw_http, "supports_chunked_reads", None)
        if (
            raw_http is not None
            and getattr(raw_http, "chunked", False)
            and (supports_chunked is None or supports_chunked())
            and callable(getattr(raw_http, "read_chunked", None))
        ):
            for chunk in raw_http.read_chunked(amt=None, decode_content=True):
                if chunk:
                    yield chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
            return

        if raw_http is not None and callable(getattr(raw_http, "read1", None)):
            while True:
                chunk = raw_http.read1(1024)
                if not chunk:
                    break
                yield chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
            return

        if callable(getattr(raw_stream, "iter_chunks", None)):
            for chunk in raw_stream.iter_chunks(chunk_size=64):
                if chunk:
                    yield chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8")
            return
    finally:
        close_fn = getattr(raw_stream, "close", None)
        if callable(close_fn):
            close_fn()



def _filter_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return only keyword arguments accepted by ``fn`` (or all if it accepts ``**kwargs``)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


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


def _parse_optional_bool(raw: Any) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in {"true", "1", "yes", "on"}:
        return True
    if text in {"false", "0", "no", "off"}:
        return False
    return None


def _extract_trace_job_id(record: ExecutionTraceRecord) -> str:
    metrics_jid = str((record.metrics or {}).get("job_id") or "").strip()
    if metrics_jid:
        return metrics_jid
    state_jid = str((record.session_state or {}).get("job_id") or "").strip()
    if state_jid:
        return state_jid
    sid = (record.session_id or "").strip()
    if sid.startswith("job:"):
        rest = sid[4:].strip()
        candidate = rest.split(":", 1)[0].strip() if ":" in rest else rest
        if candidate and candidate != "single":
            return candidate
    for prefix in ("crawl-", "batch-", "facts-"):
        if sid.startswith(prefix):
            rest = sid[len(prefix) :]
            if "-" in rest:
                candidate = rest.split("-", 1)[0].strip()
                if candidate and candidate != "single":
                    return candidate
    return ""


def _trace_matches_job_id(record: ExecutionTraceRecord, wanted_job_id: str) -> bool:
    jid = wanted_job_id.strip()
    if not jid:
        return True
    if _extract_trace_job_id(record) == jid:
        return True
    sid = (record.session_id or "").strip()
    return sid == f"job:{jid}" or sid.startswith(
        (
            f"job:{jid}:",
            f"job:{jid}-",
            f"crawl-{jid}-",
            f"batch-{jid}-",
            f"facts-{jid}-",
        )
    )


def _sanitize_url_for_config(raw_url: str) -> str:
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return "(not set)"
    try:
        parts = urlsplit(cleaned)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", "")) if host else "(configured)"
    except Exception:
        return "(configured)"


def create_app(
    *,
    aws_region: str | None = None,
    agent_runtime_arn: str | None = None,
    require_auth: bool | None = None,
    cognito_user_pool_id: str | None = None,
    cognito_client_id: str | None = None,
    origin_verify_secret: str | None = None,
    jwt_verifier: CognitoJwtVerifier | None = None,
    agentcore_client: AgentCoreClient | None = None,
    paper_store: PaperStore | None = None,
    trace_store: TraceStore | None = None,
    chat_store: ChatStore | None = None,
    batch_job_store: BatchJobStore | None = None,
    fact_store: FactStore | None = None,
    interest_store: InterestStore | None = None,
    workspace_store: WorkspaceStore | None = None,
    project_store: ProjectStore | None = None,
    image_store: GeneratedImageStore | None = None,
    admin_store: AdminStore | None = None,
    admin_service: AdminService | None = None,
    cognito_client: Any | None = None,
    bootstrap_admin_emails: set[str] | None = None,
    bootstrap_admin_user_ids: set[str] | None = None,
    sqs_client: Any | None = None,
    logs_client: Any | None = None,
    auto_crawl_references: bool | None = None,
    sse_keepalive_interval_seconds: float | None = None,
    feed_cache_ttl_seconds: float | None = None,
    unauth_rate_limit_per_min: int | None = None,
    trusted_proxy_hops: int | None = None,
) -> FastAPI:
    logger = configure_service_logging("bff")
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
    expected_origin_secret = (
        origin_verify_secret
        if origin_verify_secret is not None
        else os.getenv("ORIGIN_VERIFY_SECRET", "")
    )
    unauth_rate_limit = (
        unauth_rate_limit_per_min
        if unauth_rate_limit_per_min is not None
        else int(os.getenv("UNAUTH_RATE_LIMIT_PER_MIN", "100"))
    )
    waf_auth_rate_limit = int(os.getenv("WAF_AUTHENTICATED_RATE_LIMIT", "2000"))
    proxy_hops = (
        trusted_proxy_hops
        if trusted_proxy_hops is not None
        else int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
    )
    enable_auto_crawl = (
        auto_crawl_references
        if auto_crawl_references is not None
        else os.getenv("AUTO_CRAWL_REFERENCES", "false").lower() == "true"
    )
    default_crawl_max_depth = max(1, min(int(os.getenv("CRAWL_MAX_DEPTH", "1")), 6))
    default_crawl_max_papers = max(1, min(int(os.getenv("CRAWL_MAX_PAPERS", "200")), 500))
    default_crawl_max_refs = max(1, min(int(os.getenv("CRAWL_MAX_REFS_PER_PAPER", "200")), 500))
    # 0 = unlimited pending crawl jobs (dedicated SQS queue drained by bounded workers).
    crawl_max_active_per_user = max(0, int(os.getenv("CRAWL_MAX_ACTIVE_JOBS", "0")))
    raw_crawl_global = os.getenv("CRAWL_MAX_ACTIVE_JOBS_GLOBAL")
    if raw_crawl_global is not None and raw_crawl_global.strip():
        parsed_crawl_global = max(0, int(raw_crawl_global.strip()))
        crawl_max_active_global = (
            max(crawl_max_active_per_user, parsed_crawl_global)
            if crawl_max_active_per_user > 0 and parsed_crawl_global > 0
            else parsed_crawl_global
        )
    elif crawl_max_active_per_user == 0:
        crawl_max_active_global = 0
    else:
        crawl_max_active_global = max(3, crawl_max_active_per_user + 1)
    crawl_worker_max_concurrency = max(
        2, min(int(os.getenv("CRAWL_WORKER_MAX_CONCURRENCY", "2")), 50)
    )
    bff_read_timeout_s = max(30, int(os.getenv("BFF_READ_TIMEOUT_SECONDS", "300")))
    keepalive_interval_s = (
        sse_keepalive_interval_seconds
        if sse_keepalive_interval_seconds is not None
        else float(os.getenv("SSE_KEEPALIVE_INTERVAL_SECONDS", "20"))
    )
    keepalive_interval_s = max(0.01, keepalive_interval_s)
    feed_cache_ttl_s = (
        feed_cache_ttl_seconds
        if feed_cache_ttl_seconds is not None
        else float(os.getenv("FEED_CACHE_TTL_SECONDS", "60"))
    )
    feed_cache_ttl_s = max(0.0, feed_cache_ttl_s)
    feed_cache_stale_ttl_s = max(feed_cache_ttl_s * 5.0, 300.0) if feed_cache_ttl_s > 0.0 else 0.0

    search_engine_backend = (os.getenv("SEARCH_ENGINE_BACKEND", "dynamodb") or "dynamodb").strip()
    search_engine_url = os.getenv("SEARCH_ENGINE_URL", "").strip()
    search_engine_collection = (
        os.getenv("SEARCH_ENGINE_COLLECTION", "paper_chunks").strip() or "paper_chunks"
    )
    batch_worker_log_group = os.getenv("BATCH_WORKER_LOG_GROUP_NAME", "").strip()

    verifier = jwt_verifier or CognitoJwtVerifier(
        region=region,
        user_pool_id=(
            cognito_user_pool_id
            if cognito_user_pool_id is not None
            else os.getenv("COGNITO_USER_POOL_ID", "")
        ),
        client_id=(
            cognito_client_id
            if cognito_client_id is not None
            else os.getenv("COGNITO_CLIENT_ID", "")
        ),
        enforce_auth=enforce_auth,
    )
    if not runtime_arn:
        raise ValueError("AGENT_RUNTIME_ARN must be configured for the Edge BFF service.")

    client: AgentCoreClient = agentcore_client or boto3.client(
        "bedrock-agentcore",
        region_name=region,
        config=BotoConfig(read_timeout=bff_read_timeout_s, connect_timeout=10),
    )
    ingestion_queue_url = os.getenv("INGESTION_QUEUE_URL", "").strip()
    reference_crawl_queue_url = os.getenv("REFERENCE_CRAWL_QUEUE_URL", "").strip()
    sqs = sqs_client or (
        boto3.client("sqs", region_name=region)
        if (ingestion_queue_url or reference_crawl_queue_url)
        else None
    )

    if paper_store is not None:
        store = paper_store
    elif os.getenv("AGENT_STORAGE_TABLE_NAME") and os.getenv("PAPERS_S3_BUCKET"):
        dims = int(os.getenv("EMBEDDING_DIMENSIONS", str(DEFAULT_NEMOTRON_DIMENSIONS)))
        api_key = os.getenv("OPENROUTER_API_KEY", "") or os.getenv("NEMOTRON_API_KEY", "")
        secret_arn = os.getenv("NEMOTRON_API_KEY_SECRET_ARN", "")
        embedder = build_embedder(
            provider=os.getenv("EMBEDDING_PROVIDER", "nemotron"),
            dimensions=dims,
            aws_region=region,
            nemotron_url=os.getenv("NEMOTRON_EMBED_URL", DEFAULT_NEMOTRON_URL),
            nemotron_model=os.getenv("NEMOTRON_EMBED_MODEL", DEFAULT_NEMOTRON_MODEL),
            nemotron_api_key=api_key,
            nemotron_api_key_secret_arn=secret_arn,
            nemotron_sagemaker_endpoint=os.getenv("NEMOTRON_SAGEMAKER_ENDPOINT", ""),
            allow_local_fallback=False,
        )
        search_engine_kwargs = _filter_supported_kwargs(
            build_search_engine,
            {
                "backend": search_engine_backend,
                "url": search_engine_url,
                "collection_name": search_engine_collection,
                "dimensions": dims,
                "api_key": os.getenv("SEARCH_ENGINE_API_KEY", ""),
                "api_key_secret_arn": os.getenv("SEARCH_ENGINE_API_KEY_SECRET_ARN", ""),
                "aws_region": region,
            },
        )
        search_engine = build_search_engine(**search_engine_kwargs)
        store = create_aws_dynamodb_paper_store(
            table_name=os.environ["AGENT_STORAGE_TABLE_NAME"],
            s3_bucket=os.environ["PAPERS_S3_BUCKET"],
            region_name=region,
            embedder=embedder,
            retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
            bm25_candidates=int(os.getenv("BM25_CANDIDATES", "20")),
            search_engine=search_engine,
            index_name=os.getenv("VECTOR_INDEX_NAME", "vector_index"),
        )
    else:
        store = create_local_dynamodb_paper_store(
            os.getenv("DATA_DIR", "./data"),
            retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
            bm25_candidates=int(os.getenv("BM25_CANDIDATES", "20")),
        )

    if trace_store is not None:
        traces = trace_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        traces = DynamoDBTraceStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        traces = LocalTraceStore(os.getenv("DATA_DIR", "./data"))

    if chat_store is not None:
        chats = chat_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        chats = DynamoDBChatStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        chats = LocalChatStore(os.getenv("DATA_DIR", "./data"))

    images: GeneratedImageStore = image_store or build_generated_image_store(
        backend="aws" if os.getenv("PAPERS_S3_BUCKET", "").strip() else "local",
        data_dir=os.getenv("DATA_DIR", "./data"),
        s3_bucket=os.getenv("PAPERS_S3_BUCKET", ""),
        region_name=region,
    )

    if batch_job_store is not None:
        batch_jobs = batch_job_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        batch_jobs = DynamoDBBatchJobStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        batch_jobs = LocalBatchJobStore(os.getenv("DATA_DIR", "./data"))

    if fact_store is not None:
        facts = fact_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        facts = DynamoDBFactStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        facts = LocalFactStore(os.getenv("DATA_DIR", "./data"))

    if interest_store is not None:
        interests = interest_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        interests = DynamoDBInterestStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        interests = LocalInterestStore(os.getenv("DATA_DIR", "./data"))

    if workspace_store is not None:
        workspace = workspace_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        workspace = DynamoDBWorkspaceStore(os.environ["DYNAMODB_TABLE_NAME"], region_name=region)
    else:
        workspace = LocalWorkspaceStore(os.getenv("DATA_DIR", "./data"))

    if project_store is not None:
        projects = project_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        projects = DynamoDBProjectStore(os.environ["DYNAMODB_TABLE_NAME"], region_name=region)
    else:
        projects = LocalProjectStore(os.getenv("DATA_DIR", "./data"))

    if admin_store is not None:
        admins_store: AdminStore = admin_store
    elif os.getenv("DYNAMODB_TABLE_NAME"):
        admins_store = DynamoDBAdminStore(
            table_name=os.environ["DYNAMODB_TABLE_NAME"],
            region_name=region,
        )
    else:
        admins_store = LocalAdminStore(os.getenv("DATA_DIR", "./data"))

    admins_svc = admin_service or AdminService(
        store=admins_store,
        enforce_auth=enforce_auth,
        cognito_user_pool_id=str(getattr(verifier, "user_pool_id", "") or ""),
        admin_group_name=os.getenv("ADMIN_GROUP_NAME", DEFAULT_ADMIN_GROUP_NAME),
        bootstrap_admin_emails=bootstrap_admin_emails,
        bootstrap_admin_user_ids=bootstrap_admin_user_ids,
        cognito_client=cognito_client,
        region_name=region,
    )
    ingestion_dlq_url = os.getenv("INGESTION_DLQ_URL", "").strip()

    batch_max_concurrency = max(
        1, min(50, int(os.getenv("ASYNC_INGESTION_MAX_CONCURRENCY", "10")))
    )
    background_tasks_registry: set[asyncio.Task[Any]] = set()
    feed_cache_lock = threading.RLock()
    feed_async_lock = asyncio.Lock()
    feed_cache: dict[str, Any] = {
        "expires_at": 0.0,
        "stale_until": 0.0,
        "fetched_at_ms": 0,
        "paper_ids": None,
        "facts": None,
        "version": 0,
        "refreshing": False,
    }

    def _invalidate_feed_cache() -> None:
        with feed_cache_lock:
            feed_cache["version"] = int(feed_cache["version"]) + 1
            feed_cache["expires_at"] = 0.0
            feed_cache["stale_until"] = 0.0
            feed_cache["paper_ids"] = None
            feed_cache["facts"] = None

    def _fetch_all_facts() -> list[Any]:
        list_all_fn = getattr(facts, "list_all_facts", None)
        if callable(list_all_fn):
            return list(list_all_fn())
        return list(facts.list_facts(limit=100_000))

    async def _fetch_all_paper_ids() -> list[str]:
        if isinstance(store, DynamoDBPaperStore):
            return await store.alist_paper_ids()
        papers = await asyncio.to_thread(store.list_papers)
        return [p.paper_id for p in papers]

    async def _refresh_feed_snapshot_locked() -> tuple[list[str], list[Any], int]:
        with feed_cache_lock:
            version = int(feed_cache["version"])
        all_paper_ids, all_facts = await asyncio.gather(
            _fetch_all_paper_ids(),
            asyncio.to_thread(_fetch_all_facts),
        )
        fetched_at_ms = int(time.time() * 1000)
        if feed_cache_ttl_s > 0.0:
            now_mono = time.monotonic()
            with feed_cache_lock:
                if int(feed_cache["version"]) == version:
                    feed_cache["paper_ids"] = list(all_paper_ids)
                    feed_cache["facts"] = list(all_facts)
                    feed_cache["fetched_at_ms"] = fetched_at_ms
                    feed_cache["expires_at"] = now_mono + feed_cache_ttl_s
                    feed_cache["stale_until"] = now_mono + feed_cache_stale_ttl_s
        return all_paper_ids, all_facts, fetched_at_ms

    def _schedule_background_feed_refresh() -> None:
        with feed_cache_lock:
            if feed_cache["refreshing"]:
                return
            feed_cache["refreshing"] = True

        async def _bg() -> None:
            try:
                async with feed_async_lock:
                    await _refresh_feed_snapshot_locked()
            except Exception:
                pass
            finally:
                with feed_cache_lock:
                    feed_cache["refreshing"] = False

        task = asyncio.create_task(_bg())
        background_tasks_registry.add(task)
        task.add_done_callback(background_tasks_registry.discard)

    async def _aget_feed_snapshot(
        *, force_refresh: bool = False
    ) -> tuple[list[str], list[Any], int]:
        if not force_refresh and feed_cache_ttl_s > 0.0:
            now_mono = time.monotonic()
            with feed_cache_lock:
                has_cached = (
                    feed_cache["paper_ids"] is not None
                    and feed_cache["facts"] is not None
                )
                if has_cached and now_mono < float(feed_cache["expires_at"]):
                    return (
                        list(feed_cache["paper_ids"]),
                        list(feed_cache["facts"]),
                        int(feed_cache["fetched_at_ms"]),
                    )
                if has_cached and now_mono < float(feed_cache["stale_until"]):
                    cached = (
                        list(feed_cache["paper_ids"]),
                        list(feed_cache["facts"]),
                        int(feed_cache["fetched_at_ms"]),
                    )
                    _schedule_background_feed_refresh()
                    return cached
        async with feed_async_lock:
            if not force_refresh and feed_cache_ttl_s > 0.0:
                now_mono = time.monotonic()
                with feed_cache_lock:
                    if (
                        feed_cache["paper_ids"] is not None
                        and feed_cache["facts"] is not None
                        and now_mono < float(feed_cache["expires_at"])
                    ):
                        return (
                            list(feed_cache["paper_ids"]),
                            list(feed_cache["facts"]),
                            int(feed_cache["fetched_at_ms"]),
                        )
            return await _refresh_feed_snapshot_locked()

    app = FastAPI(
        title="Paper Q&A Edge BFF",
        version="1.0.0",
        description="Authenticated API edge for paper ingestion and Bedrock AgentCore invocation.",
    )
    install_unauthenticated_rate_limit_middleware(
        app,
        limit_per_min=unauth_rate_limit,
        trusted_proxy_hops=proxy_hops,
    )

    def _authenticate(
        authorization: str | None,
        x_origin_verify: str | None = None,
    ) -> AuthenticatedUser:
        verify_origin_secret(x_origin_verify, expected_origin_secret)
        return verifier.authenticate(authorization)

    def _authenticate_optional(
        authorization: str | None,
        x_origin_verify: str | None = None,
    ) -> AuthenticatedUser | None:
        """Enforce CloudFront origin secret, authenticating Bearer JWT only when provided."""
        verify_origin_secret(x_origin_verify, expected_origin_secret)
        if not authorization or not authorization.strip():
            return None
        return verifier.authenticate(authorization)

    def _require_admin(
        authorization: str | None,
        x_origin_verify: str | None = None,
    ) -> AuthenticatedUser:
        """Enforce admin access; returns 404 to non-admins so internal ops routes stay invisible."""
        user = _authenticate(authorization, x_origin_verify)
        if not admins_svc.is_admin(user):
            raise HTTPException(status_code=404, detail="Not found.")
        return user

    def _invoke_runtime(payload_dict: dict[str, Any], session_id: str | None = None) -> dict[str, Any]:
        runtime_session_id = _normalize_runtime_session_id(session_id)
        action = str(payload_dict.get("action") or "ask")
        t0 = time.perf_counter()
        try:
            result = client.invoke_agent_runtime(
                agentRuntimeArn=runtime_arn,
                runtimeSessionId=runtime_session_id,
                contentType="application/json",
                accept="application/json",
                payload=json.dumps(payload_dict).encode("utf-8"),
            )
        except Exception as exc:
            logger.error(
                "agentcore_invoke_failed action=%s session_id=%s duration_ms=%.1f error=%s",
                action,
                runtime_session_id,
                (time.perf_counter() - t0) * 1000.0,
                exc,
            )
            raise HTTPException(
                status_code=502, detail=f"AgentCore Runtime invocation failed: {exc}"
            ) from exc
        decoded = _decode_runtime_response(result.get("response", result))
        logger.info(
            "agentcore_invoke_ok action=%s session_id=%s duration_ms=%.1f",
            action,
            runtime_session_id,
            (time.perf_counter() - t0) * 1000.0,
        )
        return decoded

    @app.get("/ping")
    def ping() -> dict[str, Any]:
        return {"status": "Healthy", "time_of_last_update": int(time.time())}

    @app.post("/api/invocations")
    @app.post("/invocations")
    def invoke_agent(
        payload: BffInvocationRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _authenticate(authorization, x_origin_verify)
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
        try:
            selected_model_id = normalize_selectable_model_id(
                payload.model_id or payload.metadata.get("model_id")
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        session_id = _normalize_runtime_session_id(payload.session_id)
        deep_mode = bool(payload.deep_mode or payload.metadata.get("deep_mode"))
        resp = _invoke_runtime(
            {
                "action": "ask",
                "prompt": payload.prompt,
                "user_id": user.user_id,
                "session_id": session_id,
                "paper_ids": payload.paper_ids,
                "model_id": selected_model_id,
                "deep_mode": deep_mode,
                "images": normalized_images,
                "metadata": payload.metadata,
            },
            session_id=session_id,
        )
        if resp.get("error"):
            raise HTTPException(status_code=502, detail=str(resp["error"]))
        return resp

    def _invoke_runtime_stream(
        payload_dict: dict[str, Any],
        session_id: str | None = None,
    ) -> StreamingResponse:
        runtime_session_id = _normalize_runtime_session_id(session_id)
        request_body = json.dumps({**payload_dict, "stream": True}).encode("utf-8")

        def _iter_runtime_chunks() -> Iterator[bytes]:
            try:
                result = client.invoke_agent_runtime(
                    agentRuntimeArn=runtime_arn,
                    runtimeSessionId=runtime_session_id,
                    contentType="application/json",
                    accept="text/event-stream",
                    payload=request_body,
                )
            except Exception as exc:
                err = {
                    "type": "error",
                    "error": f"AgentCore Runtime streaming failed: {exc}",
                    "session_id": runtime_session_id,
                    "timestamp_ms": int(time.time() * 1000),
                }
                yield f"event: error\ndata: {json.dumps(err)}\n\n".encode()
                return

            content_type = str(result.get("contentType") or "").lower()
            raw_stream = result.get("response", result)

            if hasattr(raw_stream, "iter_chunks"):
                if "application/json" in content_type and "text/event-stream" not in content_type:
                    decoded = _decode_runtime_response(raw_stream)
                    ev = {"type": "done", **decoded}
                    yield f"event: done\ndata: {json.dumps(ev, default=str)}\n\n".encode()
                    return
                yield from _iter_unbuffered_stream(raw_stream)
                return

            if hasattr(raw_stream, "read"):
                raw_bytes = raw_stream.read()
                data = raw_bytes if isinstance(raw_bytes, bytes) else str(raw_bytes).encode("utf-8")
            elif isinstance(raw_stream, (bytes, bytearray)):
                data = bytes(raw_stream)
            elif isinstance(raw_stream, str):
                data = raw_stream.encode("utf-8")
            else:
                ev = {"type": "done", **_decode_runtime_response(raw_stream)}
                yield f"event: done\ndata: {json.dumps(ev, default=str)}\n\n".encode()
                return

            stripped = data.lstrip()
            if (
                "text/event-stream" in content_type
                or stripped.startswith((b"data:", b"event:", b":"))
            ):
                yield data
            else:
                try:
                    decoded = json.loads(data.decode("utf-8"))
                except Exception:
                    decoded = {"response": data.decode("utf-8", errors="replace")}
                ev = {"type": "done", **decoded}
                yield f"event: done\ndata: {json.dumps(ev, default=str)}\n\n".encode()

        async def _async_stream_gen() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, bytes | None]] = asyncio.Queue()
            stop_event = threading.Event()

            def _put(item: tuple[str, bytes | None]) -> None:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(queue.put_nowait, item)

            def _producer() -> None:
                gen = _iter_runtime_chunks()
                try:
                    for chunk in gen:
                        if stop_event.is_set():
                            break
                        if chunk:
                            _put(("chunk", chunk))
                except Exception as exc:
                    err = {
                        "type": "error",
                        "error": f"AgentCore Runtime stream interrupted: {exc}",
                        "session_id": runtime_session_id,
                        "timestamp_ms": int(time.time() * 1000),
                    }
                    _put(("chunk", f"event: error\ndata: {json.dumps(err)}\n\n".encode()))
                finally:
                    with contextlib.suppress(Exception):
                        gen.close()
                    _put(("done", None))

            worker = threading.Thread(target=_producer, daemon=True)
            worker.start()
            try:
                while True:
                    try:
                        kind, chunk = await asyncio.wait_for(
                            queue.get(),
                            timeout=keepalive_interval_s,
                        )
                    except TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    if kind == "chunk" and chunk is not None:
                        yield chunk
                    elif kind == "done":
                        break
            finally:
                stop_event.set()

        return StreamingResponse(
            _async_stream_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/invocations/follow-up")
    @app.post("/invocations/follow-up")
    def add_follow_up(
        payload: BffFollowUpRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, bool]:
        """Hand a message to the answer that is still running in this user's chat session."""
        user = _authenticate(authorization, x_origin_verify)
        prompt = payload.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is required.")
        resp = _invoke_runtime(
            {
                "action": "add_follow_up",
                "prompt": prompt,
                "follow_up_id": payload.follow_up_id,
                "user_id": user.user_id,
                "session_id": payload.session_id,
            },
            session_id=payload.session_id,
        )
        return {"accepted": resp.get("follow_up_accepted") is True}

    @app.post("/api/invocations/stream")
    @app.post("/invocations/stream")
    def invoke_agent_stream(
        payload: BffInvocationRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> StreamingResponse:
        """Stream live agent thinking, tool calls, structured UI answer, and text tokens via SSE."""
        user = _authenticate(authorization, x_origin_verify)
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
        try:
            selected_model_id = normalize_selectable_model_id(
                payload.model_id or payload.metadata.get("model_id")
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        session_id = _normalize_runtime_session_id(payload.session_id)
        deep_mode = bool(payload.deep_mode or payload.metadata.get("deep_mode"))
        return _invoke_runtime_stream(
            {
                "action": "ask",
                "prompt": payload.prompt,
                "user_id": user.user_id,
                "session_id": session_id,
                "paper_ids": payload.paper_ids,
                "model_id": selected_model_id,
                "deep_mode": deep_mode,
                "images": normalized_images,
                "metadata": payload.metadata,
            },
            session_id=session_id,
        )

    @app.post("/api/papers/upload-url", response_model=PresignedUploadResponse)
    @app.post("/papers/upload-url", response_model=PresignedUploadResponse)
    def create_upload_url(
        payload: PresignedUploadRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> PresignedUploadResponse:
        """Issue a presigned S3 PUT URL so large PDFs upload directly to S3 bypassing WAF/ALB."""
        _authenticate(authorization, x_origin_verify)
        can_stage = isinstance(store, DynamoDBPaperStore) and store.supports_staged_s3_upload
        if not can_stage:
            raise HTTPException(
                status_code=501,
                detail="Direct S3 presigned upload is only enabled on AWS storage.",
            )
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", payload.filename.rsplit("/", 1)[-1]) or "paper.pdf"
        s3_key = f"staging/{uuid.uuid4().hex}/{safe_name}"
        content_type = payload.content_type or "application/pdf"
        upload_url = store.create_presigned_upload_url(s3_key=s3_key, content_type=content_type)  # type: ignore[union-attr]
        return PresignedUploadResponse(
            upload_url=upload_url,
            s3_key=s3_key,
            content_type=content_type,
        )

    @app.post("/api/papers/ingest-async", status_code=202)
    @app.post("/papers/ingest-async", status_code=202)
    def enqueue_async_ingestion(
        payload: AsyncIngestRequest,
        auto_crawl: bool | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Enqueue a staged S3 paper or URL to SQS for high-throughput async ingestion (100k+ scale)."""
        user = _authenticate(authorization, x_origin_verify)
        if not payload.s3_key and not payload.url:
            raise HTTPException(status_code=400, detail="Either s3_key or url is required.")
        if sqs is None or not ingestion_queue_url:
            raise HTTPException(
                status_code=501,
                detail="Async ingestion queue (INGESTION_QUEUE_URL) is not enabled in this environment.",
            )
        job_id = uuid.uuid4().hex
        effective_auto_crawl = _crawl_after_ingest(user, auto_crawl, payload.auto_crawl)
        message_body = json.dumps(
            {
                "job_id": job_id,
                "user_id": user.user_id,
                "s3_key": payload.s3_key,
                "url": payload.url,
                "filename": payload.filename,
                "content_type": payload.content_type,
                "title": payload.title,
                "auto_crawl": effective_auto_crawl,
                "enqueued_at_ms": int(time.time() * 1000),
            }
        )
        sqs.send_message(QueueUrl=ingestion_queue_url, MessageBody=message_body)
        return {"status": "queued", "job_id": job_id}

    async def _find_existing_match_map() -> tuple[
        dict[str, PaperMetadata],
        dict[str, PaperMetadata],
        dict[str, PaperMetadata],
        dict[str, PaperMetadata],
    ]:
        by_doi: dict[str, PaperMetadata] = {}
        by_arxiv: dict[str, PaperMetadata] = {}
        by_url: dict[str, PaperMetadata] = {}
        by_title: dict[str, PaperMetadata] = {}
        try:
            existing = (
                await store.alist_papers()
                if isinstance(store, DynamoDBPaperStore)
                else await asyncio.to_thread(store.list_papers)
            )
        except Exception:
            existing = []
        for meta in existing:
            meta_doi = normalize_doi(meta.doi) or normalize_doi(meta.source_ref)
            if meta_doi:
                by_doi.setdefault(meta_doi, meta)
            meta_arxiv = (
                normalize_arxiv_id(meta.arxiv_id)
                or normalize_arxiv_id(meta.doi)
                or normalize_arxiv_id(meta.source_ref)
            )
            if meta_arxiv:
                by_arxiv.setdefault(meta_arxiv, meta)
            norm_src = (meta.source_ref or "").strip().rstrip("/").lower()
            if norm_src:
                by_url.setdefault(norm_src, meta)
            norm_t = normalize_title(meta.title)
            if len(norm_t) >= 12:
                by_title.setdefault(norm_t, meta)
        return by_doi, by_arxiv, by_url, by_title

    def _schedule_local_batch_worker(job: BatchIngestionJob, queued_items: list[BatchPaperItem]) -> None:
        """Local/dev fallback when SQS is not configured: process up to `batch_max_concurrency` concurrently."""
        if not queued_items:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _run_batch() -> None:
            sem = asyncio.Semaphore(batch_max_concurrency)

            async def _process_one(item: BatchPaperItem) -> None:
                async with sem:
                    batch_jobs.update_item(
                        job.job_id,
                        item.item_id,
                        index=item.index,
                        status="processing",
                        message="Downloading and verifying paper...",
                    )
                    try:
                        resp = await asyncio.to_thread(
                            _invoke_runtime,
                            {
                                "action": "acquire_paper",
                                "user_id": job.user_id,
                                "url": item.url,
                                "title": item.title,
                                "doi": item.doi,
                                "prompt": item.notes,
                            },
                            f"batch-{job.job_id}-{item.item_id}",
                        )
                        ingestion = resp.get("ingestion") or {}
                        paper = resp.get("paper") or {}
                        if not paper and isinstance(resp.get("ingested_papers"), list) and resp["ingested_papers"]:
                            paper = resp["ingested_papers"][0] or {}
                        paper_id = str(paper.get("paper_id") or "") or None
                        saved_title = str(paper.get("title") or "") or None
                        msg = str(
                            ingestion.get("message") or resp.get("response") or resp.get("error") or ""
                        ).strip()
                        ing_status = str(ingestion.get("status") or "").lower().strip()
                        if ing_status == "ingested" or paper_id:
                            lower_msg = msg.lower()
                            final_status: Literal["saved", "duplicate", "paywalled", "rejected", "failed"] = (
                                "duplicate"
                                if ("already exists" in lower_msg or "duplicate" in lower_msg)
                                else "saved"
                            )
                        elif ing_status == "paywalled":
                            final_status = "paywalled"
                        elif ing_status == "rejected":
                            final_status = "rejected"
                        else:
                            final_status = "failed"
                        batch_jobs.update_item(
                            job.job_id,
                            item.item_id,
                            index=item.index,
                            status=final_status,
                            message=msg or f"Finished with status: {final_status}",
                            paper_id=paper_id,
                            saved_title=saved_title,
                        )
                    except Exception as exc:
                        batch_jobs.update_item(
                            job.job_id,
                            item.item_id,
                            index=item.index,
                            status="failed",
                            message=f"Acquisition error ({type(exc).__name__}): {exc}",
                        )

            await asyncio.gather(*(_process_one(it) for it in queued_items))

        task = loop.create_task(_run_batch())
        background_tasks_registry.add(task)
        task.add_done_callback(background_tasks_registry.discard)

    async def _create_and_enqueue_batch_job(
        *,
        text: str,
        filename: str,
        user_id: str,
        max_items: int = 500,
    ) -> BatchIngestionJob:
        extraction = extract_reading_list_candidates(text, max_items=max_items)
        if not extraction.candidates:
            raise HTTPException(
                status_code=422,
                detail="No research paper links, DOIs, or arXiv IDs were found in this document.",
            )

        by_doi, by_arxiv, by_url, by_title = await _find_existing_match_map()
        now_ms = int(time.time() * 1000)
        items: list[BatchPaperItem] = []
        queued_items: list[BatchPaperItem] = []

        for idx, cand in enumerate(extraction.candidates):
            existing: PaperMetadata | None = None
            if cand.doi and cand.doi in by_doi:
                existing = by_doi[cand.doi]
            elif cand.arxiv_id and cand.arxiv_id in by_arxiv:
                existing = by_arxiv[cand.arxiv_id]
            elif cand.url and cand.url.strip().rstrip("/").lower() in by_url:
                existing = by_url[cand.url.strip().rstrip("/").lower()]
            elif cand.title and len(normalize_title(cand.title)) >= 12:
                existing = by_title.get(normalize_title(cand.title))

            if existing is not None:
                items.append(
                    BatchPaperItem(
                        index=idx,
                        url=cand.url,
                        title=cand.title or existing.title,
                        doi=cand.doi,
                        arxiv_id=cand.arxiv_id,
                        notes=cand.notes,
                        status="duplicate",
                        paper_id=existing.paper_id,
                        saved_title=existing.title,
                        message="Already in paper library (skipped download).",
                        updated_at_ms=now_ms,
                    )
                )
            else:
                item = BatchPaperItem(
                    index=idx,
                    url=cand.url,
                    title=cand.title,
                    doi=cand.doi,
                    arxiv_id=cand.arxiv_id,
                    notes=cand.notes,
                    status="queued",
                    message="Queued for download...",
                    updated_at_ms=now_ms,
                )
                items.append(item)
                queued_items.append(item)

        job = batch_jobs.create_job(
            BatchIngestionJob(
                user_id=user_id,
                filename=filename,
                max_concurrency=batch_max_concurrency,
                skipped_non_paper_count=extraction.skipped_non_paper_count,
                truncated_count=extraction.truncated_count,
                items=items,
            )
        )

        if queued_items:
            if sqs is not None and ingestion_queue_url:
                # SQS send_message_batch accepts up to 10 entries per API call.
                for start in range(0, len(queued_items), 10):
                    chunk = queued_items[start : start + 10]
                    entries = [
                        {
                            "Id": f"item-{it.index}",
                            "MessageBody": build_batch_job_payload_for_sqs(job, it),
                        }
                        for it in chunk
                    ]
                    if hasattr(sqs, "send_message_batch"):
                        sqs.send_message_batch(QueueUrl=ingestion_queue_url, Entries=entries)
                    else:
                        for entry in entries:
                            sqs.send_message(
                                QueueUrl=ingestion_queue_url,
                                MessageBody=entry["MessageBody"],
                            )
                logger.info(
                    "batch_job_enqueued_sqs job_id=%s total=%d queued=%d duplicates=%d",
                    job.job_id,
                    job.total_items,
                    len(queued_items),
                    job.duplicate_count,
                )
            else:
                _schedule_local_batch_worker(job, queued_items)
                logger.info(
                    "batch_job_started_local job_id=%s total=%d queued=%d duplicates=%d concurrency=%d",
                    job.job_id,
                    job.total_items,
                    len(queued_items),
                    job.duplicate_count,
                    batch_max_concurrency,
                )
        return job

    def _batch_job_sse_response(job: BatchIngestionJob) -> StreamingResponse:
        now_ms = int(time.time() * 1000)
        summary_msg = (
            f"Queued {job.queued_count} paper(s) from {job.filename} "
            f"(max {job.max_concurrency} concurrent workers"
            + (f", {job.duplicate_count} already in library" if job.duplicate_count else "")
            + (
                f", {job.skipped_non_paper_count} non-paper link(s) skipped"
                if job.skipped_non_paper_count
                else ""
            )
            + ")."
        )
        events = [
            {
                "type": "stage",
                "stage": "complete",
                "progress": 100,
                "message": summary_msg,
                "timestamp_ms": now_ms,
            },
            {
                "type": "batch_job_created",
                "job": job.model_dump(mode="json"),
                "timestamp_ms": now_ms,
            },
            {
                "type": "done",
                "status": "queued",
                "paper": None,
                "papers": [],
                "batch_job": job.model_dump(mode="json"),
                "resolved_url": None,
                "method": "batch_queue",
                "message": summary_msg,
                "warnings": [],
                "duration_ms": 0,
                "timestamp_ms": now_ms,
            },
        ]

        def _gen() -> Iterator[bytes]:
            for ev in events:
                yield f"data: {json.dumps(ev)}\n\n".encode()

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/papers/ingest-batch", response_model=BatchIngestionJob, status_code=202)
    @app.post("/papers/ingest-batch", response_model=BatchIngestionJob, status_code=202)
    async def ingest_batch_reading_list(
        payload: BatchIngestRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> BatchIngestionJob:
        """Extract all paper links from a markdown/text reading list and enqueue them for concurrent processing."""
        user = _authenticate(authorization, x_origin_verify)
        text = payload.text or ""
        if not text and payload.s3_key:
            if not payload.s3_key.startswith("staging/"):
                raise HTTPException(status_code=400, detail="Invalid staged S3 key.")
            if not isinstance(store, DynamoDBPaperStore) or not store.supports_staged_s3_upload:
                raise HTTPException(status_code=501, detail="Staged S3 reads are not enabled.")
            try:
                raw_bytes = await asyncio.to_thread(store.get_staged_bytes, payload.s3_key)
                text = raw_bytes.decode("utf-8", errors="replace")
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(store.delete_staged_object, payload.s3_key)
        if not text.strip():
            raise HTTPException(status_code=400, detail="Either text or a valid staged s3_key is required.")
        return await _create_and_enqueue_batch_job(
            text=text,
            filename=payload.filename,
            user_id=user.user_id,
            max_items=payload.max_items,
        )

    @app.post("/api/papers/upload-batch", response_model=BatchIngestionJob, status_code=202)
    @app.post("/papers/upload-batch", response_model=BatchIngestionJob, status_code=202)
    async def upload_batch_reading_list(
        file: Annotated[UploadFile, File(...)],
        max_items: Annotated[int, Form()] = 500,
        authorization: Annotated[str | None, Header()] = None,
        x_origin_verify: Annotated[str | None, Header()] = None,
    ) -> BatchIngestionJob:
        """Upload a markdown/text reading list directly and enqueue all paper links."""
        user = _authenticate(authorization, x_origin_verify)
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        text = raw_bytes.decode("utf-8", errors="replace")
        return await _create_and_enqueue_batch_job(
            text=text,
            filename=file.filename or "reading-list.md",
            user_id=user.user_id,
            max_items=max(1, min(max_items, 500)),
        )

    def _schedule_local_reference_crawl_worker(
        job: BatchIngestionJob,
        *,
        paper_id: str,
        paper_title: str = "",
        depth: int = 0,
        extra_seed_papers: list[tuple[str, str]] | None = None,
    ) -> None:
        """Local/dev fallback when SQS is not configured: recursive multi-hop reference crawler."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _run_crawl() -> None:
            sem = asyncio.Semaphore(batch_max_concurrency)
            frontier: asyncio.Queue[tuple[str, str, int]] = asyncio.Queue()
            await frontier.put((paper_id, paper_title, depth))
            for extra_pid, extra_title in extra_seed_papers or []:
                if extra_pid and extra_pid != paper_id:
                    await frontier.put((extra_pid, extra_title, depth))
            visited_papers: set[str] = set()

            while not frontier.empty():
                if batch_jobs.is_job_cancelled(job.job_id):
                    break
                cur_pid, cur_title, cur_depth = await frontier.get()
                if not cur_pid or cur_pid in visited_papers or cur_depth >= job.max_depth:
                    continue
                visited_papers.add(cur_pid)

                try:
                    crawl_resp = await asyncio.to_thread(
                        _invoke_runtime,
                        {
                            "action": "crawl_references",
                            "user_id": job.user_id,
                            "paper_id": cur_pid,
                            "depth": cur_depth,
                            "max_refs_per_paper": job.max_refs_per_paper,
                        },
                        f"crawl-{job.job_id}-{cur_pid}",
                    )
                except Exception as exc:
                    logger.warning(
                        "local_reference_crawl_failed job_id=%s paper_id=%s err=%s",
                        job.job_id,
                        cur_pid,
                        exc,
                    )
                    batch_jobs.mark_paper_crawled(job.job_id, cur_pid)
                    continue

                crawl_res = crawl_resp.get("crawl_result") or {}
                discovered = list(crawl_res.get("discovered_references") or [])
                resolved_title = str(crawl_res.get("paper_title") or cur_title or "")

                by_doi, by_arxiv, by_url, by_title = await _find_existing_match_map()
                candidates: list[BatchPaperItem] = []
                now_ms = int(time.time() * 1000)
                for raw in discovered:
                    if not isinstance(raw, dict):
                        continue
                    c_url = str(raw.get("url") or "").strip()
                    c_title = str(raw.get("title") or "").strip()[:240]
                    c_doi = normalize_doi(str(raw.get("doi") or ""))
                    c_arxiv = normalize_arxiv_id(str(raw.get("arxiv_id") or "") or c_url)
                    if not (c_url or c_doi or c_arxiv or len(c_title) >= 12):
                        continue

                    existing: PaperMetadata | None = None
                    if c_doi and c_doi in by_doi:
                        existing = by_doi[c_doi]
                    elif c_arxiv and c_arxiv in by_arxiv:
                        existing = by_arxiv[c_arxiv]
                    elif c_url and c_url.rstrip("/").lower() in by_url:
                        existing = by_url[c_url.rstrip("/").lower()]
                    elif c_title and len(normalize_title(c_title)) >= 12:
                        existing = by_title.get(normalize_title(c_title))

                    notes = (
                        f"Cited by: {resolved_title}"
                        if resolved_title
                        else f"Depth {cur_depth + 1} reference"
                    )
                    if existing is not None:
                        candidates.append(
                            BatchPaperItem(
                                index=0,
                                url=c_url,
                                title=c_title or existing.title,
                                doi=c_doi,
                                arxiv_id=c_arxiv,
                                notes=notes[:300],
                                depth=cur_depth + 1,
                                parent_paper_id=cur_pid,
                                parent_title=resolved_title[:240],
                                status="duplicate",
                                paper_id=existing.paper_id,
                                saved_title=existing.title,
                                message="Already in paper library (skipped download).",
                                updated_at_ms=now_ms,
                            )
                        )
                    else:
                        candidates.append(
                            BatchPaperItem(
                                index=0,
                                url=c_url,
                                title=c_title,
                                doi=c_doi,
                                arxiv_id=c_arxiv,
                                notes=notes[:300],
                                depth=cur_depth + 1,
                                parent_paper_id=cur_pid,
                                parent_title=resolved_title[:240],
                                status="queued",
                                message=f"Queued from depth-{cur_depth} references...",
                                updated_at_ms=now_ms,
                            )
                        )

                appended = batch_jobs.append_items(
                    job.job_id,
                    candidates,
                    crawled_paper_id=cur_pid,
                )
                to_download = [it for it in appended if it.status == "queued"]
                if not to_download:
                    continue

                async def _acquire_one(item: BatchPaperItem) -> tuple[str | None, str, int]:
                    async with sem:
                        if batch_jobs.is_job_cancelled(job.job_id):
                            batch_jobs.update_item(
                                job.job_id,
                                item.item_id,
                                index=item.index,
                                status="cancelled",
                                message="Crawl stopped by user.",
                            )
                            return None, "", item.depth
                        batch_jobs.update_item(
                            job.job_id,
                            item.item_id,
                            index=item.index,
                            status="processing",
                            message="Downloading and verifying paper...",
                        )
                        try:
                            resp = await asyncio.to_thread(
                                _invoke_runtime,
                                {
                                    "action": "acquire_paper",
                                    "user_id": job.user_id,
                                    "url": item.url,
                                    "title": item.title,
                                    "doi": item.doi,
                                    "prompt": item.notes,
                                },
                                f"crawl-{job.job_id}-{item.item_id}",
                            )
                            ingestion = resp.get("ingestion") or {}
                            paper = resp.get("paper") or {}
                            if (
                                not paper
                                and isinstance(resp.get("ingested_papers"), list)
                                and resp["ingested_papers"]
                            ):
                                paper = resp["ingested_papers"][0] or {}
                            saved_pid = str(paper.get("paper_id") or "") or None
                            saved_title = str(paper.get("title") or "") or None
                            msg = str(
                                ingestion.get("message")
                                or resp.get("response")
                                or resp.get("error")
                                or ""
                            ).strip()
                            ing_status = str(ingestion.get("status") or "").lower().strip()
                            if ing_status == "ingested" or saved_pid:
                                lower_msg = msg.lower()
                                final_st: Literal[
                                    "saved", "duplicate", "paywalled", "rejected", "failed"
                                ] = (
                                    "duplicate"
                                    if (
                                        "already exists" in lower_msg
                                        or "duplicate" in lower_msg
                                        or "already in library" in lower_msg
                                    )
                                    else "saved"
                                )
                            elif ing_status == "paywalled":
                                final_st = "paywalled"
                            elif ing_status == "rejected":
                                final_st = "rejected"
                            else:
                                final_st = "failed"
                            batch_jobs.update_item(
                                job.job_id,
                                item.item_id,
                                index=item.index,
                                status=final_st,
                                message=msg or f"Finished with status: {final_st}",
                                paper_id=saved_pid,
                                saved_title=saved_title,
                            )
                            if final_st == "saved" and saved_pid:
                                return saved_pid, saved_title or item.title, item.depth
                            return None, "", item.depth
                        except Exception as exc:
                            batch_jobs.update_item(
                                job.job_id,
                                item.item_id,
                                index=item.index,
                                status="failed",
                                message=f"Acquisition error ({type(exc).__name__}): {exc}",
                            )
                            return None, "", item.depth

                results = await asyncio.gather(*(_acquire_one(it) for it in to_download))
                for saved_pid, saved_title, item_depth in results:
                    if (
                        saved_pid
                        and item_depth < job.max_depth
                        and not batch_jobs.is_job_cancelled(job.job_id)
                    ):
                        await frontier.put((saved_pid, saved_title, item_depth))

        task = loop.create_task(_run_crawl())
        background_tasks_registry.add(task)
        task.add_done_callback(background_tasks_registry.discard)

    def _extract_crawlable_papers(payload_obj: dict[str, Any]) -> list[tuple[str, str]]:
        """Collect all non-image saved papers from a runtime response or SSE done frame."""
        raw_candidates: list[dict[str, Any]] = []
        for list_key in ("papers", "ingested_papers"):
            val = payload_obj.get(list_key)
            if isinstance(val, list):
                raw_candidates.extend(p for p in val if isinstance(p, dict))
        single = payload_obj.get("paper")
        if isinstance(single, dict):
            raw_candidates.append(single)

        seen_ids: set[str] = set()
        seeds: list[tuple[str, str]] = []
        for p in raw_candidates:
            pid = str(p.get("paper_id") or "").strip()
            if not pid or pid in seen_ids:
                continue
            if str(p.get("content_type") or "").lower().startswith("image/"):
                continue
            seen_ids.add(pid)
            seeds.append((pid, str(p.get("title") or "").strip()))
        return seeds

    def _crawl_after_ingest(
        user: AuthenticatedUser,
        query_override: bool | None = None,
        body_override: bool | None = None,
    ) -> bool:
        """Reading a paper's references costs a model run per paper: only an admin can ask for it.

        Anyone else gets the server's setting; their own paper is still added.
        """
        asked = body_override if query_override is None else query_override
        if asked is None:
            return enable_auto_crawl
        return asked and (enable_auto_crawl or admins_svc.is_admin(user))

    def _assert_job_owner(job: BatchIngestionJob, user: AuthenticatedUser) -> None:
        if not enforce_auth:
            return
        job_owner = (job.user_id or "").strip()
        if job_owner and job_owner != user.user_id:
            raise HTTPException(
                status_code=403,
                detail="Forbidden: you do not have access to this ingestion job.",
            )

    def _start_reference_crawl_job(
        *,
        paper_id: str,
        paper_title: str,
        user_id: str,
        max_depth: int | None = None,
        max_papers: int | None = None,
        max_refs_per_paper: int | None = None,
        extra_seed_papers: list[tuple[str, str]] | None = None,
        raise_on_cap: bool = False,
    ) -> BatchIngestionJob | None:
        """Create a durable recursive reference-crawl job and dispatch hop 0 to SQS or local worker."""
        if crawl_max_active_per_user > 0 or crawl_max_active_global > 0:
            active_user = (
                batch_jobs.count_active_jobs(user_id=user_id, job_type="reference_crawl")
                if crawl_max_active_per_user > 0
                else 0
            )
            active_global = (
                batch_jobs.count_active_jobs(job_type="reference_crawl")
                if crawl_max_active_global > 0
                else 0
            )
            if (crawl_max_active_per_user > 0 and active_user >= crawl_max_active_per_user) or (
                crawl_max_active_global > 0 and active_global >= crawl_max_active_global
            ):
                logger.warning(
                    "reference_crawl_skipped_active_cap user_id=%s paper_id=%s "
                    "active_user=%d cap_user=%d active_global=%d cap_global=%d",
                    user_id,
                    paper_id,
                    active_user,
                    crawl_max_active_per_user,
                    active_global,
                    crawl_max_active_global,
                )
                if raise_on_cap:
                    raise HTTPException(
                        status_code=429,
                        detail=(
                            f"Active reference crawl limit reached "
                            f"({active_user}/{crawl_max_active_per_user} for user, "
                            f"{active_global}/{crawl_max_active_global} global). "
                            f"Cancel or wait for an active crawl to finish."
                        ),
                    )
                return None

        eff_depth = max_depth if max_depth is not None else default_crawl_max_depth
        eff_papers = max_papers if max_papers is not None else default_crawl_max_papers
        eff_refs = max_refs_per_paper if max_refs_per_paper is not None else default_crawl_max_refs

        seeds: list[tuple[str, str]] = []
        seen_seed_ids: set[str] = set()
        for sid, stitle in [(paper_id, paper_title), *(extra_seed_papers or [])]:
            clean_id = str(sid or "").strip()
            if clean_id and clean_id not in seen_seed_ids:
                seen_seed_ids.add(clean_id)
                seeds.append((clean_id, str(stitle or "").strip()))

        primary_id, primary_title = seeds[0] if seeds else (paper_id, paper_title)
        if len(seeds) > 1:
            base_label = primary_title[:75] if primary_title else primary_id
            label = f"References: {base_label} (+{len(seeds) - 1} more)"
        else:
            label = f"References: {primary_title[:90]}" if primary_title else f"References: {primary_id}"

        job = batch_jobs.create_job(
            BatchIngestionJob(
                user_id=user_id,
                filename=label,
                job_type="reference_crawl",
                seed_paper_id=primary_id,
                seed_paper_title=primary_title,
                max_depth=eff_depth,
                max_papers=eff_papers,
                max_refs_per_paper=eff_refs,
                max_concurrency=crawl_worker_max_concurrency,
                status="running",
            )
        )
        target_crawl_queue_url = reference_crawl_queue_url or ingestion_queue_url
        if sqs is not None and target_crawl_queue_url:
            msg_bodies = [
                build_crawl_references_payload_for_sqs(
                    job,
                    paper_id=sid,
                    paper_title=stitle,
                    depth=0,
                )
                for sid, stitle in seeds
            ]
            if len(msg_bodies) == 1:
                sqs.send_message(QueueUrl=target_crawl_queue_url, MessageBody=msg_bodies[0])
            else:
                for start in range(0, len(msg_bodies), 10):
                    chunk = msg_bodies[start : start + 10]
                    if hasattr(sqs, "send_message_batch"):
                        entries = [
                            {"Id": f"seed-{start + offset}", "MessageBody": body}
                            for offset, body in enumerate(chunk)
                        ]
                        resp = sqs.send_message_batch(QueueUrl=target_crawl_queue_url, Entries=entries)
                        failed = (resp or {}).get("Failed") if isinstance(resp, dict) else None
                        if failed:
                            failed_ids = {str(f.get("Id")) for f in failed}
                            for entry in entries:
                                if entry["Id"] in failed_ids:
                                    sqs.send_message(
                                        QueueUrl=target_crawl_queue_url,
                                        MessageBody=entry["MessageBody"],
                                    )
                    else:
                        for body in chunk:
                            sqs.send_message(QueueUrl=target_crawl_queue_url, MessageBody=body)
            logger.info(
                "reference_crawl_enqueued_sqs job_id=%s seed_paper=%s seeds=%d max_depth=%d max_papers=%d dedicated_crawl_queue=%s",
                job.job_id,
                primary_id,
                len(seeds),
                eff_depth,
                eff_papers,
                bool(reference_crawl_queue_url),
            )
        else:
            _schedule_local_reference_crawl_worker(
                job,
                paper_id=primary_id,
                paper_title=primary_title,
                depth=0,
                extra_seed_papers=seeds[1:],
            )
            logger.info(
                "reference_crawl_started_local job_id=%s seed_paper=%s seeds=%d max_depth=%d max_papers=%d",
                job.job_id,
                primary_id,
                len(seeds),
                eff_depth,
                eff_papers,
            )
        return job

    def _invoke_upload_stream_with_auto_crawl(
        payload_dict: dict[str, Any],
        *,
        session_id: str,
        user_id: str,
        auto_crawl: bool | None = None,
    ) -> StreamingResponse:
        """Proxy an upload/link SSE stream and auto-trigger a background reference crawl when saved."""
        base_response = _invoke_runtime_stream(payload_dict, session_id=session_id)
        should_crawl = enable_auto_crawl if auto_crawl is None else auto_crawl

        async def _tapped_stream() -> AsyncIterator[bytes]:
            buffer = ""
            crawl_handled = False
            async for raw_chunk in base_response.body_iterator:
                chunk_bytes = (
                    raw_chunk if isinstance(raw_chunk, bytes) else str(raw_chunk).encode("utf-8")
                )
                text = chunk_bytes.decode("utf-8", errors="replace")
                buffer += text
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    if not frame.strip():
                        continue
                    data_lines = [
                        ln[5:].lstrip()
                        for ln in frame.splitlines()
                        if ln.startswith("data:")
                    ]
                    emitted_modified = False
                    if data_lines and not crawl_handled:
                        try:
                            parsed = json.loads("\n".join(data_lines))
                        except Exception:
                            parsed = None
                        if (
                            isinstance(parsed, dict)
                            and parsed.get("type") == "done"
                            and parsed.get("status") == "ingested"
                        ):
                            _invalidate_feed_cache()
                            crawl_handled = True
                            seeds = _extract_crawlable_papers(parsed) if should_crawl else []
                            if seeds:
                                primary_id, primary_title = seeds[0]
                                try:
                                    crawl_job = _start_reference_crawl_job(
                                        paper_id=primary_id,
                                        paper_title=primary_title,
                                        user_id=user_id,
                                        extra_seed_papers=seeds[1:],
                                        raise_on_cap=False,
                                    )
                                    now_ms = int(time.time() * 1000)
                                    if crawl_job is not None:
                                        created_ev = {
                                            "type": "batch_job_created",
                                            "job": crawl_job.model_dump(mode="json"),
                                            "timestamp_ms": now_ms,
                                        }
                                        yield (
                                            f"event: batch_job_created\n"
                                            f"data: {json.dumps(created_ev)}\n\n"
                                        ).encode()
                                        parsed["batch_job"] = crawl_job.model_dump(mode="json")
                                        yield (
                                            f"event: done\n"
                                            f"data: {json.dumps(parsed)}\n\n"
                                        ).encode()
                                        emitted_modified = True
                                    else:
                                        notice_msg = (
                                            f"Background reference crawl skipped: maximum active crawl "
                                            f"limit ({crawl_max_active_per_user} per user / "
                                            f"{crawl_max_active_global} global) reached."
                                        )
                                        notice_ev = {
                                            "type": "crawl_skipped",
                                            "reason": "max_active_jobs_reached",
                                            "message": notice_msg,
                                            "max_active_per_user": crawl_max_active_per_user,
                                            "max_active_global": crawl_max_active_global,
                                            "timestamp_ms": now_ms,
                                        }
                                        yield (
                                            f"event: crawl_skipped\n"
                                            f"data: {json.dumps(notice_ev)}\n\n"
                                        ).encode()
                                        warnings_list = list(parsed.get("warnings") or [])
                                        warnings_list.append(notice_msg)
                                        parsed["warnings"] = warnings_list
                                        yield (
                                            f"event: done\n"
                                            f"data: {json.dumps(parsed)}\n\n"
                                        ).encode()
                                        emitted_modified = True
                                except Exception as exc:
                                    logger.warning(
                                        "auto_reference_crawl_trigger_failed paper_id=%s err=%s",
                                        primary_id,
                                        exc,
                                    )
                    if not emitted_modified:
                        yield f"{frame}\n\n".encode()
            if buffer.strip():
                yield buffer.encode("utf-8")

        return StreamingResponse(
            _tapped_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/ingestion-jobs", response_model=list[BatchIngestionJob])
    @app.get("/ingestion-jobs", response_model=list[BatchIngestionJob])
    def list_ingestion_jobs(
        limit: int = 10,
        include_all: bool = False,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[BatchIngestionJob]:
        """List recent batch reading-list & reference-crawl jobs scoped to the current user."""
        user = _authenticate(authorization, x_origin_verify)
        capped = max(1, min(limit, 50))
        if not enforce_auth:
            return batch_jobs.list_jobs(
                **_filter_supported_kwargs(
                    batch_jobs.list_jobs,
                    {
                        "user_id": None if include_all else user.user_id,
                        "limit": capped,
                        "include_anonymous": True,
                    },
                )
            )
        return batch_jobs.list_jobs(
            **_filter_supported_kwargs(
                batch_jobs.list_jobs,
                {
                    "user_id": user.user_id,
                    "limit": capped,
                    "include_anonymous": False,
                },
            )
        )

    @app.get("/api/ingestion-jobs/{job_id}", response_model=BatchIngestionJob)
    @app.get("/ingestion-jobs/{job_id}", response_model=BatchIngestionJob)
    def get_ingestion_job(
        job_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> BatchIngestionJob:
        """Return live per-paper progress for a batch ingestion or reference-crawl job."""
        user = _authenticate(authorization, x_origin_verify)
        job = batch_jobs.get_job(job_id, include_items=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
        _assert_job_owner(job, user)
        return job

    @app.post("/api/ingestion-jobs/{job_id}/cancel", response_model=BatchIngestionJob)
    @app.post("/ingestion-jobs/{job_id}/cancel", response_model=BatchIngestionJob)
    def cancel_ingestion_job(
        job_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> BatchIngestionJob:
        """Stop/cancel a running batch ingestion or recursive reference-crawl job."""
        user = _authenticate(authorization, x_origin_verify)
        existing = batch_jobs.get_job(job_id, include_items=False)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
        _assert_job_owner(existing, user)
        job = batch_jobs.cancel_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Ingestion job '{job_id}' not found.")
        return job

    @app.post("/api/papers/{paper_id}/crawl-references", response_model=BatchIngestionJob)
    @app.post("/papers/{paper_id}/crawl-references", response_model=BatchIngestionJob)
    async def trigger_paper_reference_crawl(
        paper_id: str,
        payload: ReferenceCrawlRequest | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> BatchIngestionJob:
        """Start a recursive background reference crawl from an existing library paper (admins only)."""
        user = _require_admin(authorization, x_origin_verify)
        doc = (
            await store.aget(paper_id)
            if isinstance(store, DynamoDBPaperStore)
            else await asyncio.to_thread(store.get, paper_id)
        )
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        req = payload or ReferenceCrawlRequest()
        job = _start_reference_crawl_job(
            paper_id=doc.metadata.paper_id,
            paper_title=doc.metadata.title,
            user_id=user.user_id,
            max_depth=req.max_depth,
            max_papers=req.max_papers,
            max_refs_per_paper=req.max_refs_per_paper,
            raise_on_cap=True,
        )
        assert job is not None
        return job

    @app.post("/api/papers/ingest-staged", response_model=PaperMetadata)
    @app.post("/papers/ingest-staged", response_model=PaperMetadata)
    def ingest_staged_paper(
        payload: IngestStagedRequest,
        auto_crawl: bool | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> PaperMetadata:
        """Tell AgentCore Runtime to read a staged S3 upload, verify via VLM agent, and save."""
        user = _authenticate(authorization, x_origin_verify)
        if not payload.s3_key.startswith("staging/"):
            raise HTTPException(status_code=400, detail="Invalid staged S3 key.")
        resp = _invoke_runtime(
            {
                "action": "ingest_s3",
                "user_id": user.user_id,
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
        _invalidate_feed_cache()
        saved_meta = sanitize_paper_for_user(PaperMetadata.model_validate(resp["paper"]), user.user_id)
        if _crawl_after_ingest(user, auto_crawl, payload.auto_crawl):
            seeds = _extract_crawlable_papers(resp)
            if seeds:
                with contextlib.suppress(Exception):
                    _start_reference_crawl_job(
                        paper_id=seeds[0][0],
                        paper_title=seeds[0][1],
                        user_id=user.user_id,
                        extra_seed_papers=seeds[1:],
                        raise_on_cap=False,
                    )
        return saved_meta

    @app.post("/api/papers/ingest-staged/stream")
    @app.post("/papers/ingest-staged/stream")
    async def ingest_staged_paper_stream(
        payload: IngestStagedRequest,
        auto_crawl: bool | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> StreamingResponse:
        """Stream live ingestion progress for a staged S3 upload via SSE."""
        user = _authenticate(authorization, x_origin_verify)
        if not payload.s3_key.startswith("staging/"):
            raise HTTPException(status_code=400, detail="Invalid staged S3 key.")
        # Automatically route markdown/text reading lists (2+ paper links) into the batch queue
        # so 100+ link files are never rejected or timed out by AgentCore/ALB limits.
        if (
            is_text_reading_list_file(payload.filename, payload.content_type)
            and isinstance(store, DynamoDBPaperStore)
            and store.supports_staged_s3_upload
        ):
            try:
                raw_bytes = await asyncio.to_thread(store.get_staged_bytes, payload.s3_key)
                decoded = raw_bytes.decode("utf-8", errors="replace")
                is_list, _ = is_reading_list_document(
                    decoded, filename=payload.filename, content_type=payload.content_type
                )
                if is_list:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(store.delete_staged_object, payload.s3_key)
                    job = await _create_and_enqueue_batch_job(
                        text=decoded,
                        filename=payload.filename,
                        user_id=user.user_id,
                    )
                    return _batch_job_sse_response(job)
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Failed staged reading-list precheck (%s); falling back to runtime", exc)

        return _invoke_upload_stream_with_auto_crawl(
            {
                "action": "ingest_s3",
                "user_id": user.user_id,
                "s3_key": payload.s3_key,
                "filename": payload.filename,
                "content_type": payload.content_type,
                "title": payload.title,
            },
            session_id=f"ingest-{uuid.uuid4()}",
            user_id=user.user_id,
            auto_crawl=_crawl_after_ingest(user, auto_crawl, payload.auto_crawl),
        )

    @app.post("/api/papers/upload", response_model=PaperMetadata)
    @app.post("/papers/upload", response_model=PaperMetadata)
    async def upload_paper(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Form()] = None,
        auto_crawl: bool | None = None,
        authorization: Annotated[str | None, Header()] = None,
        x_origin_verify: Annotated[str | None, Header()] = None,
    ) -> PaperMetadata:
        user = _authenticate(authorization, x_origin_verify)
        form_auto_crawl: bool | None = None
        if auto_crawl is None:
            with contextlib.suppress(Exception):
                form_data = await request.form()
                form_auto_crawl = _parse_optional_bool(form_data.get("auto_crawl"))
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded paper content is empty.")
        resp = await asyncio.to_thread(
            _invoke_runtime,
            {
                "action": "ingest_upload",
                "user_id": user.user_id,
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
        _invalidate_feed_cache()
        saved_meta = sanitize_paper_for_user(PaperMetadata.model_validate(resp["paper"]), user.user_id)
        if _crawl_after_ingest(user, auto_crawl, form_auto_crawl):
            seeds = _extract_crawlable_papers(resp)
            if seeds:
                with contextlib.suppress(Exception):
                    _start_reference_crawl_job(
                        paper_id=seeds[0][0],
                        paper_title=seeds[0][1],
                        user_id=user.user_id,
                        extra_seed_papers=seeds[1:],
                        raise_on_cap=False,
                    )
        return saved_meta

    @app.post("/api/papers/upload/stream")
    @app.post("/papers/upload/stream")
    async def upload_paper_stream(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        title: Annotated[str | None, Form()] = None,
        auto_crawl: bool | None = None,
        authorization: Annotated[str | None, Header()] = None,
        x_origin_verify: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """Stream live ingestion progress for a multipart uploaded file via SSE."""
        user = _authenticate(authorization, x_origin_verify)
        form_auto_crawl: bool | None = None
        if auto_crawl is None:
            with contextlib.suppress(Exception):
                form_data = await request.form()
                form_auto_crawl = _parse_optional_bool(form_data.get("auto_crawl"))
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded paper content is empty.")
        filename = file.filename or "paper.pdf"
        if is_text_reading_list_file(filename, file.content_type):
            decoded = raw_bytes.decode("utf-8", errors="replace")
            is_list, _ = is_reading_list_document(
                decoded, filename=filename, content_type=file.content_type
            )
            if is_list:
                job = await _create_and_enqueue_batch_job(
                    text=decoded,
                    filename=filename,
                    user_id=user.user_id,
                )
                return _batch_job_sse_response(job)
        return _invoke_upload_stream_with_auto_crawl(
            {
                "action": "ingest_upload",
                "user_id": user.user_id,
                "filename": filename,
                "content_type": file.content_type,
                "title": title,
                "file_b64": base64.b64encode(raw_bytes).decode("ascii"),
            },
            session_id=f"upload-{uuid.uuid4()}",
            user_id=user.user_id,
            auto_crawl=_crawl_after_ingest(user, auto_crawl, form_auto_crawl),
        )

    @app.post("/api/papers/link", response_model=PaperMetadata)
    @app.post("/papers/link", response_model=PaperMetadata)
    async def add_paper_link(
        payload: BffPaperLinkRequest,
        auto_crawl: bool | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> PaperMetadata:
        user = _authenticate(authorization, x_origin_verify)
        resp = await asyncio.to_thread(
            _invoke_runtime,
            {
                "action": "ingest_link",
                "user_id": user.user_id,
                "url": payload.url,
                "title": payload.title,
            },
            session_id=f"link-{uuid.uuid4()}",
        )
        ingestion = resp.get("ingestion") or {}
        if ingestion.get("status") != "ingested" or not resp.get("paper"):
            detail = ingestion.get("message") or resp.get("response") or "Link ingestion failed."
            raise HTTPException(status_code=422, detail=detail)
        _invalidate_feed_cache()
        saved_meta = sanitize_paper_for_user(PaperMetadata.model_validate(resp["paper"]), user.user_id)
        if _crawl_after_ingest(user, auto_crawl, payload.auto_crawl):
            seeds = _extract_crawlable_papers(resp)
            if seeds:
                with contextlib.suppress(Exception):
                    _start_reference_crawl_job(
                        paper_id=seeds[0][0],
                        paper_title=seeds[0][1],
                        user_id=user.user_id,
                        extra_seed_papers=seeds[1:],
                        raise_on_cap=False,
                    )
        return saved_meta

    @app.post("/api/papers/link/stream")
    @app.post("/papers/link/stream")
    def add_paper_link_stream(
        payload: BffPaperLinkRequest,
        auto_crawl: bool | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> StreamingResponse:
        """Stream live ingestion progress for a paper URL via SSE and auto-crawl references."""
        user = _authenticate(authorization, x_origin_verify)
        return _invoke_upload_stream_with_auto_crawl(
            {
                "action": "ingest_link",
                "user_id": user.user_id,
                "url": payload.url,
                "title": payload.title,
            },
            session_id=f"link-{uuid.uuid4()}",
            user_id=user.user_id,
            auto_crawl=_crawl_after_ingest(user, auto_crawl, payload.auto_crawl),
        )

    @app.post("/api/images/generate", response_model=ImageGenerationResponse)
    @app.post("/images/generate", response_model=ImageGenerationResponse)
    async def generate_image_endpoint(
        payload: ImageGenerationRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> ImageGenerationResponse:
        """Generate an explanatory visual or knowledge-card background via image_generation_agent."""
        user = _authenticate(authorization, x_origin_verify)
        session_id = payload.session_id or f"img-{uuid.uuid4()}"
        resp = _invoke_runtime(
            {
                "action": "generate_image",
                "user_id": payload.user_id or user.user_id,
                "session_id": session_id,
                "prompt": payload.prompt,
                "style": payload.style,
                "aspect_ratio": payload.aspect_ratio,
                "resolution": payload.resolution,
                "output_format": payload.output_format,
                "context": payload.context,
                "max_iterations": payload.max_iterations,
                "include_b64": payload.include_b64,
            },
            session_id=session_id,
        )
        generated = resp.get("generated_image")
        if not isinstance(generated, dict):
            detail = resp.get("error") or resp.get("response") or "Image generation failed."
            raise HTTPException(status_code=502, detail=str(detail))
        outcome = ImageGenerationResponse.model_validate(generated)
        if outcome.status != "generated":
            raise HTTPException(
                status_code=502,
                detail=outcome.error or outcome.message or "Image generation failed.",
            )
        return outcome

    @app.get("/api/images/{image_id}")
    @app.get("/images/{image_id}")
    def get_generated_image(
        image_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> Response:
        """Serve a persisted generated image from S3/local storage with immutable caching."""
        _authenticate(authorization, x_origin_verify)
        found = images.get(image_id)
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

    @app.get("/api/papers", response_model=list[PaperMetadata])
    @app.get("/papers", response_model=list[PaperMetadata])
    async def list_papers(
        response: Response,
        limit: int = 100,
        cursor: str | None = None,
        scope: Literal["all", "mine"] = "all",
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[PaperMetadata]:
        user = _authenticate(authorization, x_origin_verify)
        if isinstance(store, DynamoDBPaperStore):
            items, next_cursor, total_count = await store.alist_papers_page_with_total(
                limit=limit,
                cursor=cursor,
                added_by_user_id=user.user_id if scope == "mine" else None,
            )
            if next_cursor:
                response.headers["X-Next-Cursor"] = next_cursor
            if scope == "all":
                response.headers["X-Total-Count"] = str(total_count)
        else:
            items = store.list_papers()
            if scope == "mine":
                items = [p for p in items if user.user_id in p.added_by_user_ids]
            response.headers["X-Total-Count"] = str(len(items))
        choices = workspace.list_choices(user.user_id)
        return [present_paper(p, user.user_id, choices) for p in items]

    @app.get("/api/papers/search")
    @app.get("/papers/search")
    async def search_papers(
        q: str = "",
        limit: int = 10,
        scope: Literal["all", "mine"] = "all",
        exclude_paper_id: str = "",
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """Search the paper library and hydrate metadata only for matched papers."""
        user = _authenticate(authorization, x_origin_verify)
        if isinstance(store, DynamoDBPaperStore):
            hits = await store.asearch_papers(
                q,
                max_results=max(1, min(limit, 50)),
                excluded_paper_ids=[exclude_paper_id] if exclude_paper_id else None,
            )
        else:
            hits = store.search_papers(q)
        choices = workspace.list_choices(user.user_id)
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
            if scope == "mine" and user.user_id not in paper_obj.added_by_user_ids:
                continue
            sanitized.append(
                {
                    **hit,
                    "paper": present_paper(paper_obj, user.user_id, choices).model_dump(),
                }
            )
        return sanitized

    @app.get("/api/papers/{paper_id}/document")
    @app.get("/papers/{paper_id}/document")
    async def get_paper_document(
        paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return paper metadata, parsed pages/text, and short-lived presigned inline view URL."""
        user = _authenticate(authorization, x_origin_verify)
        payload = await abuild_document_view_payload(store, paper_id)
        if payload is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        for meta_key in ("metadata", "paper"):
            raw_paper = payload.get(meta_key)
            if isinstance(raw_paper, dict):
                payload[meta_key] = sanitize_paper_for_user(
                    PaperMetadata.model_validate(raw_paper), user.user_id
                ).model_dump()
            elif isinstance(raw_paper, PaperMetadata):
                payload[meta_key] = sanitize_paper_for_user(raw_paper, user.user_id).model_dump()
        return payload

    @app.get("/api/chats", response_model=list[ChatSummary])
    @app.get("/chats", response_model=list[ChatSummary])
    def list_chats(
        limit: int = 50,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[ChatSummary]:
        """List saved chats strictly scoped to the authenticated user."""
        user = _authenticate(authorization, x_origin_verify)
        return chats.list_chats(user.user_id, limit=max(1, min(limit, 100)))

    @app.get("/api/chats/{session_id}", response_model=ChatDetail)
    @app.get("/chats/{session_id}", response_model=ChatDetail)
    def get_chat(
        session_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> ChatDetail:
        """Load a saved chat session strictly scoped to the authenticated user."""
        user = _authenticate(authorization, x_origin_verify)
        chat = chats.get_chat(user.user_id, session_id)
        if chat is None:
            raise HTTPException(status_code=404, detail=f"Chat '{session_id}' not found.")
        return chat

    @app.delete("/api/chats/{session_id}")
    @app.delete("/chats/{session_id}")
    def delete_chat(
        session_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Delete a saved chat session strictly scoped to the authenticated user."""
        user = _authenticate(authorization, x_origin_verify)
        if not chats.delete_chat(user.user_id, session_id):
            raise HTTPException(status_code=404, detail=f"Chat '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}

    @app.get("/api/papers/{paper_id}/file")
    @app.get("/papers/{paper_id}/file")
    async def get_paper_file(
        paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> Response:
        """Serve the stored PDF/document without buffering multi-MB blobs in BFF RAM."""
        _authenticate(authorization, x_origin_verify)
        doc = (
            await store.aget(paper_id)
            if isinstance(store, DynamoDBPaperStore)
            else await asyncio.to_thread(store.get, paper_id)
        )
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        meta = doc.metadata
        filename = safe_download_filename(meta)
        safe_name = filename.replace('"', "").replace("\r", "").replace("\n", "")
        media_type = meta.content_type or (
            "application/pdf" if meta.has_raw_pdf else "text/plain; charset=utf-8"
        )

        # Prefer redirecting directly to a short-lived presigned S3 GET URL when S3-backed
        # so multi-MB PDFs bypass BFF memory completely.
        if (
            meta.raw_storage_key
            and getattr(store, "supports_presigned_download", False)
            and callable(getattr(store, "create_presigned_download_url", None))
        ):
            try:
                presigned_url = await asyncio.to_thread(
                    store.create_presigned_download_url,  # type: ignore[union-attr]
                    s3_key=meta.raw_storage_key,
                    content_type=media_type,
                    filename=safe_name,
                    expires_in=300,
                )
                return RedirectResponse(
                    url=str(presigned_url),
                    status_code=307,
                    headers={"Cache-Control": "private, no-store"},
                )
            except Exception as exc:
                logger.warning(
                    "presigned_file_redirect_failed paper_id=%s err=%s; falling back to streaming",
                    paper_id,
                    exc,
                )

        # Local disk streaming path (avoids buffering large local PDFs into one bytes object)
        if meta.raw_storage_key:
            local_path = Path(meta.raw_storage_key)
            if local_path.is_file():

                def _stream_local_file() -> Iterator[bytes]:
                    with local_path.open("rb") as fh:
                        while True:
                            chunk = fh.read(65_536)
                            if not chunk:
                                break
                            yield chunk

                return StreamingResponse(
                    _stream_local_file(),
                    media_type=media_type,
                    headers={
                        "Content-Disposition": f'inline; filename="{safe_name}"',
                        "Cache-Control": "private, max-age=300",
                    },
                )

        resolved = await aresolve_paper_file_bytes(store, paper_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        data, resolved_media_type, resolved_name = resolved
        resolved_safe_name = resolved_name.replace('"', "").replace("\r", "").replace("\n", "")

        def _stream_bytes() -> Iterator[bytes]:
            chunk_size = 65_536
            for idx in range(0, len(data), chunk_size):
                yield data[idx : idx + chunk_size]

        return StreamingResponse(
            _stream_bytes(),
            media_type=resolved_media_type,
            headers={
                "Content-Disposition": f'inline; filename="{resolved_safe_name}"',
                "Cache-Control": "private, max-age=300",
                "Content-Length": str(len(data)),
            },
        )

    @app.get("/api/papers/{paper_id}/visuals/{asset_id}")
    @app.get("/papers/{paper_id}/visuals/{asset_id}")
    async def get_paper_visual(
        paper_id: str,
        asset_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> Response:
        """Serve an extracted PDF figure, graph, chart, or uploaded image inline."""
        _authenticate(authorization, x_origin_verify)
        if not isinstance(store, DynamoDBPaperStore):
            raise HTTPException(status_code=404, detail="Visual asset not found.")
        resolved = await store.aget_visual_bytes(paper_id, asset_id)
        if resolved is None:
            raise HTTPException(
                status_code=404,
                detail=f"Visual asset '{asset_id}' for paper '{paper_id}' not found.",
            )
        img_bytes, mime_type = resolved
        return Response(
            content=img_bytes,
            media_type=mime_type,
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.delete("/api/papers/{paper_id}")
    @app.delete("/papers/{paper_id}")
    def delete_paper(
        paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _authenticate(authorization, x_origin_verify)
        doc = store.get(paper_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        if enforce_auth:
            meta = doc.metadata
            owners: set[str] = {
                uid.strip()
                for uid in (meta.added_by_user_ids or [])
                if isinstance(uid, str) and uid.strip()
            }
            for attr in ("uploaded_by", "user_id"):
                val = getattr(meta, attr, None)
                if isinstance(val, str) and val.strip():
                    owners.add(val.strip())
            if owners and user.user_id not in owners:
                raise HTTPException(
                    status_code=403,
                    detail="Forbidden: only the user who added this paper can delete it.",
                )
        if not store.delete(paper_id):
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        with contextlib.suppress(Exception):
            facts.delete_facts_for_paper(paper_id)
        _invalidate_feed_cache()
        return {"deleted": True, "paper_id": paper_id}

    @app.get("/api/feed", response_model=PaginatedFeedResponse)
    @app.get("/feed", response_model=PaginatedFeedResponse)
    async def get_feed(
        response: Response,
        topic: str | None = None,
        theme: str | None = None,
        domain: str | None = None,
        category: FeedCategory | None = None,
        q: str | None = None,
        saved_only: bool = False,
        include_unverified: bool | None = None,
        include_superseded: bool = False,
        limit: int = 20,
        cursor: str | None = None,
        refresh: bool = False,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> PaginatedFeedResponse:
        """Return public or personalized paper-backed knowledge feed with full corpus counts & cursor pagination."""
        user = _authenticate_optional(authorization, x_origin_verify)
        all_paper_ids, all_facts, fetched_at_ms = await _aget_feed_snapshot(force_refresh=refresh)
        if user is not None:
            response.headers["Cache-Control"] = "private, no-store"
            profile = await asyncio.to_thread(interests.get_profile, user.user_id)
            if not profile.interests and all_paper_ids:
                seed_papers = (
                    await store.alist_papers(limit=12)
                    if isinstance(store, DynamoDBPaperStore)
                    else (await asyncio.to_thread(store.list_papers))[:12]
                )
                seed_topics: list[str] = []
                for p in seed_papers:
                    if user.user_id in p.added_by_user_ids:
                        seed_topics.extend(extract_topics_from_paper(p))
                if seed_topics:
                    profile = await asyncio.to_thread(
                        interests.record_passive_signals,
                        user.user_id,
                        list(dict.fromkeys(seed_topics))[:10],
                        source="paper",
                    )
        else:
            response.headers["Cache-Control"] = "public, max-age=15, stale-while-revalidate=60"
            profile = UserInterestProfile()

        verified_count = sum(
            1
            for f in all_facts
            if f.verification_status == "verified"
            and (include_superseded or getattr(f, "fact_status", "active") != "superseded")
        )
        papers_with_facts_ids = {f.paper_id for f in all_facts}
        papers_with_facts = sum(1 for pid in all_paper_ids if pid in papers_with_facts_ids)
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
        ranked_all = rank_feed_facts(
            candidate_facts,
            profile,
            domain=domain,
            category=category,
            topic_filter=topic,
            query=q,
            saved_only=saved_only if user is not None else False,
            include_unverified=effective_include_unverified,
            include_superseded=include_superseded,
            one_per_paper=not (saved_only and user is not None),
            limit=offset + page_size + 1,
            now_ms=fetched_at_ms,
        )
        has_more = len(ranked_all) > offset + page_size
        page_items = ranked_all[offset : offset + page_size]
        next_cursor = _encode_feed_cursor(offset + page_size) if has_more else None

        return PaginatedFeedResponse(
            items=page_items,
            profile=profile,
            available_domains=available_domains,
            total_verified_facts=verified_count,
            papers_total=len(all_paper_ids),
            papers_with_facts=papers_with_facts,
            papers_needing_backfill=max(0, len(all_paper_ids) - papers_with_facts),
            next_cursor=next_cursor,
            has_more=has_more,
        )

    @app.post("/api/feed/backfill", response_model=BackfillFactsResult)
    @app.post("/feed/backfill", response_model=BackfillFactsResult)
    def backfill_feed_facts(
        payload: BackfillFactsRequest | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> BackfillFactsResult:
        """Trigger AgentCore Runtime to extract & verify PaperFact cards for existing papers."""
        req = payload or BackfillFactsRequest()
        # Overwriting facts that everyone sees is for admins only.
        check = _require_admin if req.force else _authenticate
        user = check(authorization, x_origin_verify)
        session_id = _normalize_runtime_session_id(f"backfill-{uuid.uuid4().hex[:12]}")
        resp = _invoke_runtime(
            {
                "action": "backfill_facts",
                "user_id": user.user_id,
                "session_id": session_id,
                "paper_ids": req.paper_ids,
                "metadata": {"limit": req.limit, "force": req.force},
            },
            session_id=session_id,
        )
        if resp.get("error"):
            raise HTTPException(status_code=502, detail=str(resp["error"]))
        _invalidate_feed_cache()
        raw_backfill = resp.get("backfill")
        if isinstance(raw_backfill, dict):
            return BackfillFactsResult.model_validate(raw_backfill)
        return BackfillFactsResult()

    spa_html_cache = SpaHtmlCache()

    def _find_public_fact(fact_id: str) -> PaperFact | None:
        cleaned = (fact_id or "").strip()
        if not cleaned or len(cleaned) > 128:
            return None
        fact = facts.get_fact(cleaned)
        if fact is None or fact.verification_status == "rejected":
            return None
        return fact.ensure_defaults()

    def _load_public_studies(fact: PaperFact) -> list[dict[str, Any]]:
        studies: list[dict[str, Any]] = []
        for pid, role, pages in collect_study_refs(fact):
            doc = store.get(pid)
            if doc is not None:
                studies.append(sanitize_public_study(doc.metadata, role=role, citation_pages=pages))
        return studies

    @app.get("/api/feed/{fact_id}")
    @app.get("/feed/{fact_id}")
    def get_feed_fact(
        fact_id: str,
        response: Response,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return one public shareable fact card with sanitized corresponding studies."""
        user = _authenticate_optional(authorization, x_origin_verify)
        fact = _find_public_fact(fact_id)
        if fact is None:
            raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found.")
        profile = interests.get_profile(user.user_id) if user is not None else None
        response.headers["Cache-Control"] = (
            "private, no-store"
            if user is not None
            else "public, max-age=30, stale-while-revalidate=120"
        )
        card = build_fact_card(fact, profile)
        studies = _load_public_studies(fact)
        return {
            "fact": card.model_dump(),
            "studies": studies,
            "share_path": f"/facts/{fact.fact_id}",
            "og_image_path": f"/api/feed/{fact.fact_id}/og-image.png",
        }

    @app.get("/api/papers/{paper_id}/facts")
    @app.get("/papers/{paper_id}/facts")
    async def get_paper_facts(
        paper_id: str,
        response: Response,
        limit: int = 50,
        refresh: bool = False,
        live: bool = False,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return verified facts associated with a paper (primary, supporting, or contradicting).

        ``live`` (signed-in users) also reads the paper's own stored facts, bypassing the feed cache.
        ``stored_fact_count`` then includes rejected facts: above zero means extraction has finished.
        """
        cleaned = (paper_id or "").strip()
        if not cleaned or len(cleaned) > 128:
            raise HTTPException(status_code=400, detail="Invalid paper_id.")
        user = _authenticate_optional(authorization, x_origin_verify)
        _, all_facts, _ = await _aget_feed_snapshot(force_refresh=refresh)
        stored_fact_count: int | None = None
        if live and user is not None:
            stored = await asyncio.to_thread(facts.list_facts_for_paper, cleaned)
            stored_fact_count = len(stored)
            stored_ids = {fact.fact_id for fact in stored}
            all_facts = [*stored, *(f for f in all_facts if f.fact_id not in stored_ids)]
        profile = interests.get_profile(user.user_id) if user is not None else None
        response.headers["Cache-Control"] = (
            "private, no-store"
            if user is not None
            else "public, max-age=15, stale-while-revalidate=60"
        )
        items = list_related_facts_for_paper(cleaned, all_facts, profile, limit=limit)
        return {
            "paper_id": cleaned,
            "total": len(items),
            "items": items,
            "stored_fact_count": stored_fact_count,
        }

    @app.get("/api/feed/{fact_id}/og-image.png")
    @app.get("/feed/{fact_id}/og-image.png")
    def get_fact_og_image(
        fact_id: str,
        x_origin_verify: str | None = Header(default=None),
    ) -> Response:
        """Render a 1200x630 Open Graph PNG preview card for a shareable fact."""
        verify_origin_secret(x_origin_verify, expected_origin_secret)
        fact = _find_public_fact(fact_id)
        if fact is None:
            raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found.")
        study_count = max(1, len(collect_study_refs(fact)))
        png_bytes = render_fact_og_png(fact, study_count)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=300, stale-while-revalidate=3600"},
        )

    @app.get("/facts/{fact_id}", response_class=HTMLResponse)
    def get_fact_share_page(
        fact_id: str,
        request: Request,
        x_origin_verify: str | None = Header(default=None),
    ) -> HTMLResponse:
        """Serve SPA HTML with injected Open Graph / Twitter Card metadata for shared facts."""
        verify_origin_secret(x_origin_verify, expected_origin_secret)
        origin = resolve_public_origin(dict(request.headers))
        spa_template = spa_html_cache.get(os.getenv("FRONTEND_S3_BUCKET", ""))
        fact = _find_public_fact(fact_id)
        studies = _load_public_studies(fact) if fact is not None else []
        html = render_fact_share_html(
            spa_template=spa_template,
            fact=fact,
            studies=studies,
            fact_id=fact_id,
            public_origin=origin,
        )
        return HTMLResponse(
            content=html,
            status_code=200 if fact is not None else 404,
            headers={
                "Cache-Control": (
                    "public, max-age=60, stale-while-revalidate=300"
                    if fact is not None
                    else "no-store"
                )
            },
        )

    @app.post("/api/feed/{fact_id}/feedback", response_model=UserInterestProfile)
    @app.post("/feed/{fact_id}/feedback", response_model=UserInterestProfile)
    def feed_fact_feedback(
        fact_id: str,
        payload: FactFeedbackRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> UserInterestProfile:
        """Save, like, or dismiss a fact card and update user interest weights."""
        user = _authenticate(authorization, x_origin_verify)
        fact = facts.get_fact(fact_id)
        if fact is None:
            raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found.")
        _invalidate_feed_cache()
        return interests.record_fact_feedback(user.user_id, fact, payload.action)

    @app.post("/api/feed/{fact_id}/challenge")
    @app.post("/feed/{fact_id}/challenge")
    def challenge_feed_fact(
        fact_id: str,
        payload: dict[str, Any] | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Run on-demand adversarial challenge check (internal + external) on one fact."""
        user = _authenticate(authorization, x_origin_verify)
        fact = facts.get_fact(fact_id)
        if fact is None:
            raise HTTPException(status_code=404, detail=f"Fact '{fact_id}' not found.")
        include_external = bool((payload or {}).get("include_external", True))
        session_id = _normalize_runtime_session_id(f"challenge-{fact_id[:12]}-{uuid.uuid4().hex[:8]}")
        resp = _invoke_runtime(
            {
                "action": "challenge_facts",
                "fact_id": fact_id,
                "user_id": user.user_id,
                "session_id": session_id,
                "metadata": {
                    "include_external": include_external,
                    "trigger": "user_requested",
                },
            },
            session_id=session_id,
        )
        if resp.get("error"):
            raise HTTPException(status_code=502, detail=str(resp["error"]))
        _invalidate_feed_cache()
        raw_ch = resp.get("challenge_facts")
        if isinstance(raw_ch, dict):
            return raw_ch
        return {
            "fact_id": fact_id,
            "facts_checked": 0,
            "facts_updated": 0,
            "new_challenges_added": 0,
        }

    @app.get("/api/interests", response_model=UserInterestProfile)
    @app.get("/interests", response_model=UserInterestProfile)
    def get_interests(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> UserInterestProfile:
        """Return the signed-in user's explicit and passively inferred interest profile."""
        user = _authenticate(authorization, x_origin_verify)
        return interests.get_profile(user.user_id)

    @app.post("/api/interests", response_model=UserInterestProfile)
    @app.post("/interests", response_model=UserInterestProfile)
    def add_interest(
        payload: AddInterestRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> UserInterestProfile:
        """Add an explicit topic to the signed-in user's interest profile."""
        user = _authenticate(authorization, x_origin_verify)
        return interests.add_explicit_interest(user.user_id, payload.label, pinned=payload.pinned)

    @app.patch("/api/interests/{slug}", response_model=UserInterestProfile)
    @app.patch("/interests/{slug}", response_model=UserInterestProfile)
    def update_interest(
        slug: str,
        payload: UpdateInterestRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> UserInterestProfile:
        """Pin, unpin, mute, or unmute a topic in the signed-in user's interest profile."""
        user = _authenticate(authorization, x_origin_verify)
        return interests.update_interest(
            user.user_id,
            slug,
            pinned=payload.pinned,
            muted=payload.muted,
        )

    @app.delete("/api/interests/{slug}", response_model=UserInterestProfile)
    @app.delete("/interests/{slug}", response_model=UserInterestProfile)
    def delete_interest(
        slug: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> UserInterestProfile:
        """Remove a topic from the signed-in user's interest profile."""
        user = _authenticate(authorization, x_origin_verify)
        return interests.remove_interest(user.user_id, slug)

    agents_overview_cache: dict[str, Any] = {"expires_at": 0.0, "data": None}

    @app.get("/api/agents", response_model=AgentsOverviewResponse)
    @app.get("/agents", response_model=AgentsOverviewResponse)
    def get_agents_overview(
        refresh: bool = False,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> AgentsOverviewResponse:
        """Return live catalog of registered agents, tools, system prompts, and skills from AgentCore Runtime."""
        user = _require_admin(authorization, x_origin_verify)
        now = time.monotonic()
        cached = agents_overview_cache.get("data")
        if not refresh and isinstance(cached, AgentsOverviewResponse) and now < float(
            agents_overview_cache.get("expires_at") or 0.0
        ):
            return cached
        session_id = _normalize_runtime_session_id(f"agents-catalog-{uuid.uuid4().hex[:12]}")
        resp = _invoke_runtime(
            {
                "action": "list_agents",
                "user_id": user.user_id,
                "session_id": session_id,
            },
            session_id=session_id,
        )
        raw_overview = resp.get("agents_overview")
        if raw_overview is None and isinstance(resp.get("agents"), list):
            raw_overview = resp
        if not isinstance(raw_overview, dict):
            raise HTTPException(
                status_code=502,
                detail="AgentCore Runtime did not return an agents overview payload.",
            )
        overview = AgentsOverviewResponse.model_validate(raw_overview)
        agents_overview_cache["data"] = overview
        agents_overview_cache["expires_at"] = now + 60.0
        return overview

    @app.get("/api/traces", response_model=list[ExecutionTraceRecord])
    @app.get("/traces", response_model=list[ExecutionTraceRecord])
    def list_traces(
        limit: int = 50,
        agent: str | None = None,
        action: str | None = None,
        status: str | None = None,
        job_id: str | None = None,
        user_id: str | None = None,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[ExecutionTraceRecord]:
        _require_admin(authorization, x_origin_verify)
        capped = max(1, min(limit, 100))
        cleaned_agent = (agent or "").strip()
        if cleaned_agent.lower() == "all":
            cleaned_agent = ""
        cleaned_action = (action or "").strip()
        if cleaned_action.lower() == "all":
            cleaned_action = ""
        cleaned_status = (status or "").strip()
        if cleaned_status.lower() == "all":
            cleaned_status = ""
        cleaned_job_id = (job_id or "").strip()
        cleaned_user_id = (user_id or "").strip()
        if cleaned_user_id.lower() == "all":
            cleaned_user_id = ""

        raw_kwargs: dict[str, Any] = {
            "limit": capped,
            "agent": cleaned_agent or None,
            "action": cleaned_action or None,
            "status": cleaned_status or None,
            "job_id": cleaned_job_id or None,
            "user_id": cleaned_user_id or None,
        }

        supported_kwargs = _filter_supported_kwargs(traces.list_traces, raw_kwargs)
        needs_post_filter = (
            (bool(cleaned_agent) and "agent" not in supported_kwargs)
            or (bool(cleaned_action) and "action" not in supported_kwargs)
            or (bool(cleaned_status) and "status" not in supported_kwargs)
            or (bool(cleaned_job_id) and "job_id" not in supported_kwargs)
            or (bool(cleaned_user_id) and "user_id" not in supported_kwargs)
        )
        if needs_post_filter:
            supported_kwargs["limit"] = max(capped * 2, 100)

        items = traces.list_traces(**supported_kwargs)
        filtered: list[ExecutionTraceRecord] = []
        for record in items:
            if not record.matches_filters(
                action=cleaned_action or None,
                agent=cleaned_agent or None,
                status=cleaned_status or None,
                user_id=cleaned_user_id or None,
            ):
                continue
            if cleaned_job_id and not (
                _trace_matches_job_id(record, cleaned_job_id)
                or record.matches_filters(job_id=cleaned_job_id)
            ):
                continue
            filtered.append(record)
            if len(filtered) >= capped:
                break
        return filtered

    @app.get("/api/traces/{trace_id}", response_model=ExecutionTraceRecord)
    @app.get("/traces/{trace_id}", response_model=ExecutionTraceRecord)
    def get_trace(
        trace_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> ExecutionTraceRecord:
        _require_admin(authorization, x_origin_verify)
        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        return record

    @app.get("/api/traces/{trace_id}/timeline", response_model=TraceTimelineResponse)
    @app.get("/traces/{trace_id}/timeline", response_model=TraceTimelineResponse)
    def get_trace_timeline(
        trace_id: str,
        include_cloudwatch: bool = True,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> TraceTimelineResponse:
        _require_admin(authorization, x_origin_verify)
        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        timeline_kwargs = _filter_supported_kwargs(
            build_trace_timeline,
            {
                "logs_client": logs_client,
                "region_name": region,
                "bff_log_group": os.getenv("BFF_LOG_GROUP_NAME", ""),
                "agentcore_log_group_prefix": os.getenv("AGENTCORE_LOG_GROUP_PREFIX", ""),
                "batch_worker_log_group": os.getenv(
                    "BATCH_WORKER_LOG_GROUP_NAME", batch_worker_log_group
                ),
                "worker_log_group": os.getenv(
                    "BATCH_WORKER_LOG_GROUP_NAME", batch_worker_log_group
                ),
                "agent_runtime_arn": runtime_arn,
                "include_cloudwatch": include_cloudwatch,
            },
        )
        return build_trace_timeline(record, **timeline_kwargs)

    def _require_dynamodb_store() -> DynamoDBPaperStore:
        if not isinstance(store, DynamoDBPaperStore):
            raise HTTPException(
                status_code=501,
                detail="RAG evals inspection requires DynamoDBPaperStore (strands-dynamodb-storage).",
            )
        return store

    @app.get("/api/rag-evals/overview")
    @app.get("/rag-evals/overview")
    async def get_rag_evals_overview(
        paper_id: str | None = None,
        search_limit: int = 40,
        include_chunks: bool = True,
        chunk_limit: int | None = None,
        include_vectors: bool = False,
        compact_searches: bool = False,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return database structure, documents, chunks, search index statistics, latency and recent searches."""
        _require_admin(authorization, x_origin_verify)
        ddb_store = _require_dynamodb_store()
        capped_chunk_limit = max(1, min(chunk_limit, 2000)) if chunk_limit is not None else None
        return await ddb_store.abuild_rag_evals_overview(
            paper_id=paper_id.strip() if paper_id and paper_id.strip() else None,
            search_limit=max(1, min(search_limit, 100)),
            include_chunks=include_chunks,
            chunk_limit=capped_chunk_limit,
            include_vectors=include_vectors,
            compact_searches=compact_searches,
        )

    @app.get("/api/rag-evals/searches", response_model=list[RagSearchTrace])
    @app.get("/rag-evals/searches", response_model=list[RagSearchTrace])
    async def list_rag_eval_searches(
        limit: int = 50,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[RagSearchTrace]:
        """List recent RAG searches with dense, sparse, fused and reranked results."""
        _require_admin(authorization, x_origin_verify)
        ddb_store = _require_dynamodb_store()
        return await ddb_store.alist_rag_searches(limit=max(1, min(limit, 100)))

    @app.post("/api/rag-evals/search", response_model=RagSearchTrace)
    @app.post("/rag-evals/search", response_model=RagSearchTrace)
    async def run_rag_eval_search(
        payload: RagEvalSearchRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> RagSearchTrace:
        """Run a live RAG search and return ranked results and stage latencies."""
        _require_admin(authorization, x_origin_verify)
        ddb_store = _require_dynamodb_store()
        cleaned = payload.query.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="query must not be empty.")
        try:
            _, trace = await ddb_store.asearch_memory_with_trace(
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

    @app.post("/api/rag-evals/bm25/tokenize")
    @app.post("/rag-evals/bm25/tokenize")
    async def tokenize_bm25_query(
        payload: Bm25TokenizeRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Inspect query tokens, removed stopwords and expanded sub-tokens."""
        _require_admin(authorization, x_origin_verify)
        ddb_store = _require_dynamodb_store()
        return await ddb_store.aanalyze_bm25_query(payload.text)

    @app.get("/api/config")
    @app.get("/config")
    @app.get("/api/observability/config")
    @app.get("/observability/config")
    def get_runtime_config(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, dict[str, Any]]:
        """Return all non-secret infrastructure and runtime variables for observability."""
        _require_admin(authorization, x_origin_verify)
        provider = os.getenv("MODEL_PROVIDER", "openrouter").lower()
        openrouter_model = canonicalize_model_id(
            os.getenv("OPENROUTER_MODEL_ID", DEFAULT_MAIN_MODEL_ID)
        ) or DEFAULT_MAIN_MODEL_ID
        gemini_model = os.getenv("GEMINI_MODEL_ID", "gemini-4-neon")
        bedrock_model = os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-6")
        if provider == "openrouter":
            active_model = openrouter_model
        elif provider == "gemini":
            active_model = gemini_model
        else:
            active_model = bedrock_model
        live_search_backend = (
            os.getenv("SEARCH_ENGINE_BACKEND", search_engine_backend) or "dynamodb"
        ).strip()
        live_search_url = os.getenv("SEARCH_ENGINE_URL", search_engine_url).strip()
        live_search_collection = (
            os.getenv("SEARCH_ENGINE_COLLECTION", search_engine_collection).strip() or "paper_chunks"
        )
        live_worker_lg = os.getenv("BATCH_WORKER_LOG_GROUP_NAME", batch_worker_log_group).strip()
        return {
            "model_and_agent": {
                "model_provider": provider,
                "active_model_id": active_model,
                "openrouter_model_id": openrouter_model,
                "gemini_model_id": gemini_model,
                "available_models": [opt.model_dump() for opt in AVAILABLE_MAIN_MODELS],
                "gemini_thinking_level": os.getenv("GEMINI_THINKING_LEVEL", "low (dynamic: low/high)"),
                "gemini_decision_model_id": os.getenv("GEMINI_DECISION_MODEL_ID", "gemini-decision-2"),
                "decision_model_enabled": os.getenv("ENABLE_DECISION_MODEL", "true"),
                "decision_capabilities": "ingestion_gatekeeper, query_router, multimodal_claim_verifier",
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
                "notebook": (
                    "native Strands vended_tools.notebook (session-persisted)"
                    if os.getenv("ENABLE_NOTEBOOK", "true").lower() == "true"
                    else "disabled"
                ),
                "python_repl": (
                    f"native Strands vended_tools.python_repl (sandbox={os.getenv('SANDBOX_BACKEND', 'agentcore')})"
                    if os.getenv("ENABLE_PYTHON_REPL", "true").lower() == "true"
                    and os.getenv("SANDBOX_BACKEND", "agentcore").lower() != "none"
                    else "disabled"
                ),
                "sandbox_backend": os.getenv("SANDBOX_BACKEND", "agentcore"),
                "agent_skills_dirs": os.getenv("AGENT_SKILLS_DIRS", "") or "(bundled default)",
                "gemini_api_key_secret": os.getenv("GEMINI_API_KEY_SECRET_NAME", "(not set)"),
                "bedrock_model_id": bedrock_model,
                "agent_architecture": "single-agent (paper_agent) + bundled AgentSkills + hybrid retrieval + gemini-decision-2",
                "paper_retrieval": f"search_engine={live_search_backend} + DynamoDBStorage S3 offload",
                "pdf_ingestion_mode": "pymupdf-text-chunks + raw-bytes-direct-vlm",
                "conversation_manager": "SummarizingConversationManager (proactive_threshold=0.15, preserve_recent=6)",
                "agent_runtime_arn": runtime_arn,
            },
            "aws_infrastructure": {
                "environment": os.getenv("ENVIRONMENT", "dev"),
                "aws_region": region,
                "agentcore_network_mode": os.getenv("AGENTCORE_NETWORK_MODE", "VPC"),
                "enable_waf": os.getenv("ENABLE_WAF", "true"),
                "enable_frontend": os.getenv("ENABLE_FRONTEND", "true"),
                "async_ingestion_queue": "enabled" if ingestion_queue_url else "disabled",
                "reference_crawl_queue": "enabled" if reference_crawl_queue_url else "disabled",
                "batch_worker_log_group_name": live_worker_lg or "(not set)",
                "bff_read_timeout_s": bff_read_timeout_s,
                "sse_keepalive_interval_s": keepalive_interval_s,
                "alb_idle_timeout_s": 300,
                "cloudfront_read_timeout_s": 60,
                "auto_crawl_references": enable_auto_crawl,
                "auto_crawl_defaults": {
                    "enabled": enable_auto_crawl,
                    "max_depth": default_crawl_max_depth,
                    "max_papers": default_crawl_max_papers,
                    "max_refs_per_paper": default_crawl_max_refs,
                    "max_active_jobs_per_user": crawl_max_active_per_user,
                    "max_active_jobs_global": crawl_max_active_global,
                    "worker_max_concurrency": crawl_worker_max_concurrency,
                    "unlimited_pending_jobs": (
                        crawl_max_active_per_user == 0 and crawl_max_active_global == 0
                    ),
                },
            },
            "storage_and_sessions": {
                "paper_store_backend": os.getenv("PAPER_STORE_BACKEND", "aws"),
                "search_engine_backend": live_search_backend,
                "search_engine_url": _sanitize_url_for_config(live_search_url),
                "search_engine_collection": live_search_collection,
                "agent_storage_table_name": os.getenv("AGENT_STORAGE_TABLE_NAME", "(local)"),
                "vector_index_name": os.getenv("VECTOR_INDEX_NAME", "vector_index"),
                "embedding_provider": os.getenv("EMBEDDING_PROVIDER", "nemotron"),
                "embedding_model": os.getenv("NEMOTRON_EMBED_MODEL", DEFAULT_NEMOTRON_MODEL),
                "embedding_dimensions": int(
                    os.getenv("EMBEDDING_DIMENSIONS", str(DEFAULT_NEMOTRON_DIMENSIONS))
                ),
                "nemotron_endpoint": os.getenv("NEMOTRON_SAGEMAKER_ENDPOINT")
                or os.getenv("NEMOTRON_EMBED_URL", DEFAULT_NEMOTRON_URL),
                "retrieval_mode": os.getenv("RETRIEVAL_MODE", "hybrid"),
                "papers_s3_bucket": os.getenv("PAPERS_S3_BUCKET", "(local)"),
                "traces_dynamodb_table_name": os.getenv("DYNAMODB_TABLE_NAME", "(local)"),
                "session_storage_backend": os.getenv("SESSION_STORAGE_BACKEND", "dynamodb"),
            },
            "auth_and_edge": {
                "bff_compute_mode": os.getenv("BFF_COMPUTE_MODE", "ecs"),
                "require_auth_header": enforce_auth,
                "jwt_cryptographic_verification": verifier.verifies_cryptographically,
                "origin_header_verification": bool(expected_origin_secret),
                "unauthenticated_rate_limit_per_min": unauth_rate_limit,
                "authenticated_rate_limit_default": waf_auth_rate_limit,
                "cognito_user_pool_id": os.getenv("COGNITO_USER_POOL_ID", "(frontend-configured)"),
                "cognito_client_id": os.getenv("COGNITO_CLIENT_ID", "(frontend-configured)"),
                "cognito_domain": os.getenv("COGNITO_DOMAIN", "(frontend-configured)"),
            },
        }

    try:
        from .account_routes import register_account_routes
        from .admin_routes import register_admin_routes
        from .fact_reextraction import register_fact_reextraction_route
        from .paper_merge import register_paper_merge_route
        from .project_routes import register_project_routes
        from .public_papers import register_public_paper_routes
        from .workspace_routes import register_workspace_routes
    except ImportError:
        import sys as _sys

        _bff_dir = str(Path(__file__).resolve().parent)
        if _bff_dir not in _sys.path:
            _sys.path.insert(0, _bff_dir)
        from account_routes import register_account_routes  # type: ignore[no-redef]
        from admin_routes import register_admin_routes  # type: ignore[no-redef]
        from fact_reextraction import (  # type: ignore[no-redef]
            register_fact_reextraction_route,
        )
        from paper_merge import register_paper_merge_route  # type: ignore[no-redef]
        from project_routes import register_project_routes  # type: ignore[no-redef]
        from public_papers import register_public_paper_routes  # type: ignore[no-redef]
        from workspace_routes import register_workspace_routes  # type: ignore[no-redef]

    register_account_routes(
        app,
        authenticate=_authenticate,
        chats=chats,
        interests=interests,
        workspace=workspace,
        projects=projects,
    )
    register_workspace_routes(
        app,
        authenticate=_authenticate,
        store=store,
        workspace=workspace,
        projects=projects,
        feed_snapshot=_aget_feed_snapshot,
    )
    register_public_paper_routes(
        app,
        verify_origin=lambda header: verify_origin_secret(header, expected_origin_secret),
        store=store,
        facts=facts,
        feed_snapshot=_aget_feed_snapshot,
    )
    register_project_routes(
        app,
        authenticate=_authenticate,
        store=store,
        workspace=workspace,
        projects=projects,
        chats=chats,
    )
    register_admin_routes(
        app,
        authenticate=_authenticate,
        require_admin=_require_admin,
        admin_service=admins_svc,
        traces=traces,
        batch_jobs=batch_jobs,
        sqs_client=sqs,
        environment=os.getenv("ENVIRONMENT", "dev"),
        aws_region=region,
        ingestion_queue_url=ingestion_queue_url,
        ingestion_dlq_url=ingestion_dlq_url,
        reference_crawl_queue_url=reference_crawl_queue_url,
        max_concurrency=batch_max_concurrency,
        crawl_max_concurrency=crawl_worker_max_concurrency,
    )
    register_fact_reextraction_route(
        app,
        require_admin=_require_admin,
        store=store,
        sqs_client=sqs,
        queue_url=ingestion_queue_url,
    )
    register_paper_merge_route(
        app, require_admin=_require_admin, sqs_client=sqs, queue_url=ingestion_queue_url
    )

    return app

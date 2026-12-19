"""Admin Console and stealth session-capability routes for the Edge BFF.

Security model:
- ``GET /api/account/me`` returns only ``{user_id, email}`` for regular users (zero fields
  hinting at admin features). Only verified admins receive ``capabilities: ["admin_console"]``.
- Every ``/api/admin/*`` route enforces ``require_admin`` and returns HTTP 404 (not 403) to
  non-admin users so regular users cannot discover or enumerate admin endpoints.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from paper_core.admins import AdminService, AdminUserRecord
from paper_core.agent_loop import TraceAgentLoopsResponse, build_trace_agent_loops
from paper_core.auth import AuthenticatedUser
from paper_core.batch_jobs import BatchJobStore
from paper_core.migrate_search import migrate_opensearch_to_qdrant
from paper_core.queues import MessageQueuesOverviewResponse, build_message_queues_overview
from paper_core.search_engine import (
    DEFAULT_OPENSEARCH_INDEX,
    OpenSearchHybridSearchEngine,
    QdrantHybridSearchEngine,
)
from paper_core.traces import TraceStore
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class GrantAdminByEmailRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)


class MigrateToQdrantRequest(BaseModel):
    target_url: str = Field(..., min_length=8, max_length=512)
    collection_name: str = Field(default=DEFAULT_OPENSEARCH_INDEX, min_length=1, max_length=128)
    batch_size: int = Field(default=48, ge=8, le=128)
    include_dynamodb_fallback: bool = True
    skip_references: bool = False
    dry_run: bool = False


def register_admin_routes(
    app: FastAPI,
    *,
    authenticate: Callable[[str | None, str | None], AuthenticatedUser],
    require_admin: Callable[[str | None, str | None], AuthenticatedUser],
    admin_service: AdminService,
    traces: TraceStore,
    batch_jobs: BatchJobStore,
    sqs_client: Any | None,
    environment: str,
    aws_region: str,
    ingestion_queue_url: str,
    ingestion_dlq_url: str,
    max_concurrency: int,
    get_dynamodb_store: Callable[[], Any] | None = None,
) -> None:
    """Register session capability check and admin-only console endpoints on the BFF app."""

    qdrant_migration_state: dict[str, Any] = {
        "status": "idle",
        "phase": "idle",
        "stats": None,
        "error": None,
        "task": None,
    }

    @app.get("/api/account/me")
    @app.get("/account/me")
    def get_account_me(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return signed-in user identity. Admin capabilities are omitted entirely for normal users."""
        user = authenticate(authorization, x_origin_verify)
        email, _ = admin_service.resolve_user_identity(user)
        payload: dict[str, Any] = {
            "user_id": user.user_id,
            "email": email,
        }
        if admin_service.is_admin(user):
            payload["capabilities"] = ["admin_console"]
        return payload

    @app.get("/api/admin/users", response_model=list[AdminUserRecord])
    @app.get("/admin/users", response_model=list[AdminUserRecord])
    def list_admin_users(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> list[AdminUserRecord]:
        admin = require_admin(authorization, x_origin_verify)
        return admin_service.list_users(current_user_id=admin.user_id)

    @app.post("/api/admin/users/{user_id}/promote", response_model=AdminUserRecord)
    @app.post("/admin/users/{user_id}/promote", response_model=AdminUserRecord)
    def promote_user_to_admin(
        user_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> AdminUserRecord:
        admin = require_admin(authorization, x_origin_verify)
        try:
            return admin_service.promote_user(target_user_id=user_id, actor=admin)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/admin/users/{user_id}/demote")
    @app.post("/admin/users/{user_id}/demote")
    def demote_admin_user(
        user_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        admin = require_admin(authorization, x_origin_verify)
        try:
            updated = admin_service.demote_user(target_user_id=user_id, actor=admin)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "revoked": True,
            "user": updated.model_dump() if updated is not None else None,
        }

    @app.post("/api/admin/users/grant-by-email", response_model=AdminUserRecord)
    @app.post("/admin/users/grant-by-email", response_model=AdminUserRecord)
    def grant_admin_by_email(
        payload: GrantAdminByEmailRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> AdminUserRecord:
        admin = require_admin(authorization, x_origin_verify)
        cleaned = payload.email.strip().lower()
        if "@" not in cleaned or "." not in cleaned.split("@", 1)[-1]:
            raise HTTPException(status_code=400, detail="Please enter a valid email address.")
        try:
            return admin_service.promote_user(target_email=cleaned, actor=admin)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/admin/queues", response_model=MessageQueuesOverviewResponse)
    @app.get("/admin/queues", response_model=MessageQueuesOverviewResponse)
    def get_admin_queues(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> MessageQueuesOverviewResponse:
        require_admin(authorization, x_origin_verify)
        return build_message_queues_overview(
            environment=environment,
            aws_region=aws_region,
            ingestion_queue_url=ingestion_queue_url,
            ingestion_dlq_url=ingestion_dlq_url,
            max_concurrency=max_concurrency,
            sqs_client=sqs_client,
            batch_jobs=batch_jobs,
        )

    @app.get("/api/admin/traces/{trace_id}/loop", response_model=TraceAgentLoopsResponse)
    @app.get("/admin/traces/{trace_id}/loop", response_model=TraceAgentLoopsResponse)
    def get_admin_trace_agent_loop(
        trace_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> TraceAgentLoopsResponse:
        require_admin(authorization, x_origin_verify)
        record = traces.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' not found.")
        return build_trace_agent_loops(record)

    @app.post("/api/admin/search/migrate-qdrant")
    @app.post("/admin/search/migrate-qdrant")
    async def trigger_qdrant_migration(
        payload: MigrateToQdrantRequest,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Start an idempotent background OpenSearch (+ DynamoDB) -> Qdrant vector migration."""
        require_admin(authorization, x_origin_verify)
        target_url = payload.target_url.strip()
        if not target_url.startswith(("https://", "http://")):
            raise HTTPException(status_code=400, detail="target_url must start with https:// or http://")

        existing_task = qdrant_migration_state.get("task")
        if existing_task is not None and not existing_task.done():
            return {
                "status": "running",
                "phase": qdrant_migration_state.get("phase"),
                "stats": qdrant_migration_state.get("stats"),
                "error": None,
            }

        ddb_store = get_dynamodb_store() if callable(get_dynamodb_store) else None
        active_engine = (
            getattr(ddb_store, "search_engine", None) or getattr(ddb_store, "_search_engine", None)
            if ddb_store is not None
            else None
        )
        source_opensearch = (
            active_engine if isinstance(active_engine, OpenSearchHybridSearchEngine) else None
        )
        dimensions = int(
            getattr(source_opensearch, "dimensions", None)
            or os.getenv("EMBEDDING_DIMENSIONS", "2048")
        )
        table_name = os.getenv("AGENT_STORAGE_TABLE_NAME", "")
        s3_bucket = os.getenv("PAPERS_S3_BUCKET", "")
        secret_arn = os.getenv("SEARCH_ENGINE_API_KEY_SECRET_ARN", "").strip()
        direct_key = os.getenv("SEARCH_ENGINE_API_KEY", "").strip()

        qdrant_migration_state.update(
            {"status": "running", "phase": "starting", "stats": None, "error": None}
        )

        async def _run_migration() -> None:
            target = QdrantHybridSearchEngine(
                url=target_url,
                collection_name=payload.collection_name.strip() or DEFAULT_OPENSEARCH_INDEX,
                dimensions=dimensions,
                api_key=direct_key,
                api_key_secret_arn=secret_arn,
                aws_region=aws_region,
                timeout_seconds=30.0,
            )
            try:
                stats = await migrate_opensearch_to_qdrant(
                    target_qdrant=target,
                    source_opensearch=source_opensearch,
                    dynamodb_table_name=table_name,
                    aws_region=aws_region,
                    s3_bucket=s3_bucket,
                    batch_size=payload.batch_size,
                    include_dynamodb_fallback=payload.include_dynamodb_fallback,
                    skip_references=payload.skip_references,
                    dry_run=payload.dry_run,
                    progress_out=qdrant_migration_state,
                )
                qdrant_migration_state["stats"] = stats.to_dict()
                qdrant_migration_state["status"] = (
                    "completed" if stats.errors == 0 else "completed_with_errors"
                )
            except Exception as exc:
                logger.exception("OpenSearch-to-Qdrant migration task failed")
                qdrant_migration_state["status"] = "failed"
                qdrant_migration_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                await target.aclose()

        qdrant_migration_state["task"] = asyncio.create_task(_run_migration())
        return {
            "status": "started",
            "phase": qdrant_migration_state.get("phase"),
            "stats": qdrant_migration_state.get("stats"),
            "error": None,
        }

    @app.get("/api/admin/search/migrate-qdrant")
    @app.get("/admin/search/migrate-qdrant")
    async def get_qdrant_migration_status(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Return live status and progress counters for the OpenSearch-to-Qdrant migration."""
        require_admin(authorization, x_origin_verify)
        return {
            "status": qdrant_migration_state.get("status", "idle"),
            "phase": qdrant_migration_state.get("phase", "idle"),
            "stats": qdrant_migration_state.get("stats"),
            "error": qdrant_migration_state.get("error"),
        }

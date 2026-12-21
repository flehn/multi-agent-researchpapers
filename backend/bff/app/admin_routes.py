"""Admin Console and stealth session-capability routes for the Edge BFF.

Security model:
- ``GET /api/account/me`` returns only ``{user_id, email}`` for regular users (zero fields
  hinting at admin features). Only verified admins receive ``capabilities: ["admin_console"]``.
- Every ``/api/admin/*`` route enforces ``require_admin`` and returns HTTP 404 (not 403) to
  non-admin users so regular users cannot discover or enumerate admin endpoints.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from paper_core.admins import AdminService, AdminUserRecord
from paper_core.agent_loop import TraceAgentLoopsResponse, build_trace_agent_loops
from paper_core.auth import AuthenticatedUser
from paper_core.batch_jobs import BatchJobStore
from paper_core.queues import MessageQueuesOverviewResponse, build_message_queues_overview
from paper_core.traces import TraceStore
from pydantic import BaseModel, Field


class GrantAdminByEmailRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)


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
    reference_crawl_queue_url: str = "",
    crawl_max_concurrency: int = 2,
) -> None:
    """Register session capability check and admin-only console endpoints on the BFF app."""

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
            reference_crawl_queue_url=reference_crawl_queue_url,
            max_concurrency=max_concurrency,
            crawl_max_concurrency=crawl_max_concurrency,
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

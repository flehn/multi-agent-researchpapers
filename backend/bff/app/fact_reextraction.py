"""Admin route that queues a new fact extraction for one paper."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from paper_core.auth import AuthenticatedUser
from paper_core.store import PaperStore


def register_fact_reextraction_route(
    app: FastAPI,
    *,
    require_admin: Callable[[str | None, str | None], AuthenticatedUser],
    store: PaperStore,
    sqs_client: Any | None,
    queue_url: str,
) -> None:
    @app.post("/api/admin/papers/{paper_id}/reextract-facts", status_code=202)
    @app.post("/admin/papers/{paper_id}/reextract-facts", status_code=202)
    def reextract_paper_facts(
        paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Queue it: an extraction takes longer than a request may."""
        user = require_admin(authorization, x_origin_verify)
        if store.get(paper_id) is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        if sqs_client is None or not queue_url:
            raise HTTPException(
                status_code=501, detail="The ingestion queue is not enabled in this environment."
            )
        requested_at_ms = int(time.time() * 1000)
        sqs_client.send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps(
                {
                    "task_type": "extract_facts",
                    "paper_id": paper_id,
                    "user_id": user.user_id,
                    "force": True,
                    "requested_at_ms": requested_at_ms,
                }
            ),
        )
        return {"status": "queued", "paper_id": paper_id, "requested_at_ms": requested_at_ms}

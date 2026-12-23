"""Admin route that queues the merge of two stored copies of one paper."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from paper_core.auth import AuthenticatedUser


def register_paper_merge_route(
    app: FastAPI,
    *,
    require_admin: Callable[[str | None, str | None], AuthenticatedUser],
    sqs_client: Any | None,
    queue_url: str,
) -> None:
    @app.post("/api/admin/papers/{paper_id}/merge/{extra_paper_id}", status_code=202)
    @app.post("/admin/papers/{paper_id}/merge/{extra_paper_id}", status_code=202)
    def merge_papers(
        paper_id: str,
        extra_paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """The agent checks that both are the same paper; it holds the rules and the index."""
        user = require_admin(authorization, x_origin_verify)
        if sqs_client is None or not queue_url:
            raise HTTPException(
                status_code=501, detail="The ingestion queue is not enabled in this environment."
            )
        ids = {"paper_id": paper_id, "extra_paper_id": extra_paper_id}
        sqs_client.send_message(
            QueueUrl=queue_url,
            MessageBody=json.dumps({"task_type": "merge_papers", **ids, "user_id": user.user_id}),
        )
        return {"status": "queued", **ids}

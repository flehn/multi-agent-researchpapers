"""The "My papers" workspace endpoints of the Python BFF (local development)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from paper_core.auth import AuthenticatedUser
from paper_core.dynamodb_store import DynamoDBPaperStore
from paper_core.projects import ProjectStore, remove_paper_from_projects
from paper_core.workspace import WorkspaceStore, build_workspace


def register_workspace_routes(
    app: FastAPI,
    *,
    authenticate: Callable[[str | None, str | None], AuthenticatedUser],
    store: DynamoDBPaperStore,
    workspace: WorkspaceStore,
    projects: ProjectStore,
    feed_snapshot: Callable[[], Awaitable[tuple[list[str], list[Any], int]]],
) -> None:
    @app.get("/api/workspace")
    @app.get("/workspace")
    async def get_workspace(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = authenticate(authorization, x_origin_verify)
        papers = await store.alist_papers()
        _, facts, _ = await feed_snapshot()
        choices = workspace.list_choices(user.user_id)
        return build_workspace(papers, facts, user.user_id, choices)

    async def set_choice(user: AuthenticatedUser, paper_id: str, included: bool) -> dict[str, Any]:
        if await store.aget_meta(paper_id) is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        workspace.set_choice(user.user_id, paper_id, included)
        if not included:
            remove_paper_from_projects(projects, user.user_id, paper_id)
        return {"paper_id": paper_id, "in_my_papers": included}

    @app.post("/api/workspace/papers/{paper_id}")
    @app.post("/workspace/papers/{paper_id}")
    async def add_workspace_paper(
        paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return await set_choice(authenticate(authorization, x_origin_verify), paper_id, True)

    @app.delete("/api/workspace/papers/{paper_id}")
    @app.delete("/workspace/papers/{paper_id}")
    async def remove_workspace_paper(
        paper_id: str,
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return await set_choice(authenticate(authorization, x_origin_verify), paper_id, False)

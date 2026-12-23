"""The project endpoints of the Python BFF (local development)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from paper_core.auth import AuthenticatedUser
from paper_core.chats import ChatStore
from paper_core.dynamodb_store import DynamoDBPaperStore
from paper_core.projects import (
    MAX_NAME_CHARS,
    MAX_PROJECTS,
    MEMBER_LIMITS,
    Member,
    Project,
    ProjectStore,
    clean_name,
)
from paper_core.workspace import WorkspaceStore
from pydantic import BaseModel


class ProjectBody(BaseModel):
    name: str


def register_project_routes(
    app: FastAPI,
    *,
    authenticate: Callable[[str | None, str | None], AuthenticatedUser],
    store: DynamoDBPaperStore,
    workspace: WorkspaceStore,
    projects: ProjectStore,
    chats: ChatStore,
) -> None:
    def user_id(
        authorization: str | None = Header(default=None),
        x_origin_verify: str | None = Header(default=None),
    ) -> str:
        return authenticate(authorization, x_origin_verify).user_id

    current_user = Depends(user_id)

    def found(project: Project | None) -> Project:
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        return project

    def get(uid: str, project_id: str) -> Project:
        return found(
            next((p for p in projects.list_projects(uid) if p.project_id == project_id), None)
        )

    def checked_name(body: ProjectBody) -> str:
        name = clean_name(body.name)
        if name is None:
            raise HTTPException(
                status_code=422, detail=f"A project name has 1 to {MAX_NAME_CHARS} characters."
            )
        return name

    def add_member(uid: str, project_id: str, member: Member, value: str) -> Project:
        ids: list[str] = getattr(get(uid, project_id), member)
        limit = MEMBER_LIMITS[member]
        if value not in ids and len(ids) >= limit:
            raise HTTPException(
                status_code=409, detail=f"This project is full: it holds at most {limit}."
            )
        return found(projects.change_member(uid, project_id, member, value, True))

    @app.get("/api/projects")
    @app.get("/projects")
    def list_projects(uid: str = current_user) -> list[Project]:
        return projects.list_projects(uid)

    @app.post("/api/projects")
    @app.post("/projects")
    def create_project(body: ProjectBody, uid: str = current_user) -> Project:
        name = checked_name(body)
        if len(projects.list_projects(uid)) >= MAX_PROJECTS:
            raise HTTPException(
                status_code=409, detail=f"You can have at most {MAX_PROJECTS} projects."
            )
        return projects.create(uid, name)

    @app.patch("/api/projects/{project_id}")
    @app.patch("/projects/{project_id}")
    def rename_project(project_id: str, body: ProjectBody, uid: str = current_user) -> Project:
        return found(projects.rename(uid, project_id, checked_name(body)))

    @app.delete("/api/projects/{project_id}")
    @app.delete("/projects/{project_id}")
    def delete_project(project_id: str, uid: str = current_user) -> dict[str, Any]:
        projects.delete(uid, project_id)
        return {"deleted": True, "project_id": project_id}

    @app.post("/api/projects/{project_id}/papers/{paper_id}")
    @app.post("/projects/{project_id}/papers/{paper_id}")
    async def add_project_paper(project_id: str, paper_id: str, uid: str = current_user) -> Project:
        if await store.aget_meta(paper_id) is None:
            raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")
        project = add_member(uid, project_id, "paper_ids", paper_id)
        workspace.set_choice(uid, paper_id, True)
        return project

    @app.delete("/api/projects/{project_id}/papers/{paper_id}")
    @app.delete("/projects/{project_id}/papers/{paper_id}")
    def remove_project_paper(project_id: str, paper_id: str, uid: str = current_user) -> Project:
        return found(projects.change_member(uid, project_id, "paper_ids", paper_id, False))

    @app.get("/api/projects/{project_id}/chats")
    @app.get("/projects/{project_id}/chats")
    def list_project_chats(project_id: str, uid: str = current_user) -> list[dict[str, Any]]:
        rows = [chats.get_chat(uid, session) for session in get(uid, project_id).session_ids]
        fields = {"session_id", "title", "message_count", "created_at_ms", "updated_at_ms"}
        return [
            row.model_dump(include=fields | {"last_message_preview"})
            for row in sorted(filter(None, rows), key=lambda c: -c.updated_at_ms)
        ]

    @app.post("/api/projects/{project_id}/chats/{session_id}")
    @app.post("/projects/{project_id}/chats/{session_id}")
    def add_project_chat(project_id: str, session_id: str, uid: str = current_user) -> Project:
        if len(session_id) > 128:
            raise HTTPException(status_code=422, detail="The chat id is too long.")
        return add_member(uid, project_id, "session_ids", session_id)

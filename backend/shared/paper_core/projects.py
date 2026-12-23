"""A user's projects. Mirrors ``backend/bff-rs/src/routes/projects.rs``.

A project is a named set of papers from "My papers", with the chats held about them.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Protocol

import boto3
from boto3.dynamodb.conditions import Attr, Key
from botocore.exceptions import ClientError
from pydantic import BaseModel, Field

PROJECT_PREFIX = "PROJECT#"
MAX_NAME_CHARS = 80
MAX_PROJECTS = 100
Member = Literal["paper_ids", "session_ids"]
# Every paper id of a project goes into the prompt of each question, so the number is bounded.
MEMBER_LIMITS: dict[Member, int] = {"paper_ids": 200, "session_ids": 500}


class Project(BaseModel):
    project_id: str
    name: str
    created_at_ms: int = 0
    paper_ids: list[str] = Field(default_factory=list)
    session_ids: list[str] = Field(default_factory=list)


def clean_name(name: str) -> str | None:
    """Collapse white space; None when the name is empty or too long."""
    cleaned = " ".join(name.split())
    return cleaned if 0 < len(cleaned) <= MAX_NAME_CHARS else None


def new_project(name: str) -> Project:
    return Project(project_id=uuid.uuid4().hex, name=name, created_at_ms=int(time.time() * 1000))


class ProjectStore(Protocol):
    """Every method only reaches the given user's projects."""

    def list_projects(self, user_id: str) -> list[Project]: ...

    def create(self, user_id: str, name: str) -> Project: ...

    def rename(self, user_id: str, project_id: str, name: str) -> Project | None: ...

    def change_member(
        self, user_id: str, project_id: str, member: Member, value: str, included: bool
    ) -> Project | None: ...

    def delete(self, user_id: str, project_id: str) -> None: ...


def remove_paper_from_projects(store: ProjectStore, user_id: str, paper_id: str) -> None:
    """Projects only hold papers of "My papers", so a paper taken out there leaves them too."""
    for project in store.list_projects(user_id):
        if paper_id in project.paper_ids:
            store.change_member(user_id, project.project_id, "paper_ids", paper_id, False)


def delete_all_projects(store: ProjectStore, user_id: str) -> None:
    for project in store.list_projects(user_id):
        store.delete(user_id, project.project_id)


class LocalProjectStore:
    """Filesystem-backed store for local development."""

    def __init__(self, data_dir: str | Path) -> None:
        self._path = Path(data_dir) / "projects.json"
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict[str, Any]]:
        return json.loads(self._path.read_text("utf-8")) if self._path.is_file() else {}

    def _save(self, data: dict[str, dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data), "utf-8")

    def list_projects(self, user_id: str) -> list[Project]:
        with self._lock:
            rows = [Project(**row) for row in self._load().get(user_id, {}).values()]
        return sorted(rows, key=lambda p: -p.created_at_ms)

    def create(self, user_id: str, name: str) -> Project:
        project = new_project(name)
        with self._lock:
            data = self._load()
            data.setdefault(user_id, {})[project.project_id] = project.model_dump()
            self._save(data)
        return project

    def rename(self, user_id: str, project_id: str, name: str) -> Project | None:
        with self._lock:
            data = self._load()
            row = data.get(user_id, {}).get(project_id)
            if row is None:
                return None
            row["name"] = name
            self._save(data)
            return Project(**row)

    def change_member(
        self, user_id: str, project_id: str, member: Member, value: str, included: bool
    ) -> Project | None:
        with self._lock:
            data = self._load()
            row = data.get(user_id, {}).get(project_id)
            if row is None:
                return None
            kept = set(row[member]) - {value}
            row[member] = sorted(kept | {value} if included else kept)
            self._save(data)
            return Project(**row)

    def delete(self, user_id: str, project_id: str) -> None:
        with self._lock:
            data = self._load()
            data.get(user_id, {}).pop(project_id, None)
            self._save(data)


class DynamoDBProjectStore:
    """One item per project in the sessions table. Papers and chats are string sets, so parallel
    additions cannot overwrite each other."""

    def __init__(self, table_name: str, *, region_name: str) -> None:
        self._table = boto3.resource("dynamodb", region_name=region_name).Table(table_name)

    @staticmethod
    def _key(user_id: str, project_id: str) -> dict[str, str]:
        return {"PK": f"USER#{user_id}", "SK": f"{PROJECT_PREFIX}{project_id}"}

    @staticmethod
    def _project(item: dict[str, Any]) -> Project:
        return Project(
            project_id=item["SK"].removeprefix(PROJECT_PREFIX),
            name=item["name"],
            created_at_ms=int(item["created_at_ms"]),
            # DynamoDB drops a set when its last value is removed.
            paper_ids=sorted(item.get("paper_ids", ())),
            session_ids=sorted(item.get("session_ids", ())),
        )

    def list_projects(self, user_id: str) -> list[Project]:
        query: dict[str, Any] = {
            "KeyConditionExpression": Key("PK").eq(f"USER#{user_id}")
            & Key("SK").begins_with(PROJECT_PREFIX),
            "ConsistentRead": True,
        }
        projects: list[Project] = []
        while True:
            page = self._table.query(**query)
            projects += [self._project(item) for item in page["Items"]]
            if "LastEvaluatedKey" not in page:
                return sorted(projects, key=lambda p: -p.created_at_ms)
            query["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    def create(self, user_id: str, name: str) -> Project:
        project = new_project(name)
        self._table.put_item(
            Item={
                **self._key(user_id, project.project_id),
                "name": name,
                "created_at_ms": project.created_at_ms,
            }
        )
        return project

    def _update(
        self, user_id: str, project_id: str, expression: str, field: str, value: Any
    ) -> Project | None:
        try:
            out = self._table.update_item(
                Key=self._key(user_id, project_id),
                # A deleted project is never brought back.
                ConditionExpression=Attr("PK").exists(),
                UpdateExpression=expression,
                ExpressionAttributeNames={"#f": field},
                ExpressionAttributeValues={":v": value},
                ReturnValues="ALL_NEW",
            )
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "ConditionalCheckFailedException":
                return None
            raise
        return self._project(out["Attributes"])

    def rename(self, user_id: str, project_id: str, name: str) -> Project | None:
        return self._update(user_id, project_id, "SET #f = :v", "name", name)

    def change_member(
        self, user_id: str, project_id: str, member: Member, value: str, included: bool
    ) -> Project | None:
        expression = "ADD #f :v" if included else "DELETE #f :v"
        return self._update(user_id, project_id, expression, member, {value})

    def delete(self, user_id: str, project_id: str) -> None:
        self._table.delete_item(Key=self._key(user_id, project_id))

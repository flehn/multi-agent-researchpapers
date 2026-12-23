from __future__ import annotations

from pathlib import Path

import pytest
from conftest import load_bff_create_app
from fastapi import HTTPException
from fastapi.testclient import TestClient
from paper_core import projects as projects_module
from paper_core.auth import AuthenticatedUser, CognitoJwtVerifier
from paper_core.chats import ChatMessageRecord, LocalChatStore
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.parser import parse_paper_bytes
from paper_core.projects import LocalProjectStore, clean_name
from paper_core.workspace import LocalWorkspaceStore

create_bff_app = load_bff_create_app()
ALICE, BOB = ({"Authorization": f"Bearer {name}"} for name in ("alice", "bob"))


class ByToken(CognitoJwtVerifier):
    def authenticate(self, authorization: str | None) -> AuthenticatedUser:
        if not authorization:
            raise HTTPException(status_code=401, detail="Unauthorized")
        return AuthenticatedUser(user_id=authorization.removeprefix("Bearer "))


class NoAgent:
    def invoke_agent_runtime(self, **kwargs: object) -> dict[str, object]:
        raise AssertionError("projects never call the agent")


@pytest.fixture
def app(tmp_path: Path) -> tuple[TestClient, list[str], LocalChatStore]:
    store = create_local_dynamodb_paper_store(tmp_path)
    papers = []
    for title in ("Sauna", "Sleep"):
        doc = parse_paper_bytes(f"# {title}\n\nPaper about {title}.".encode(), filename="p.md")
        doc.metadata.title = title
        doc.metadata.added_by_user_ids = ["bob"]
        store.save(doc)
        papers.append(doc.metadata.paper_id)
    chats = LocalChatStore(tmp_path)
    client = TestClient(
        create_bff_app(
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
            require_auth=True,
            jwt_verifier=ByToken(region="eu-north-1"),
            agentcore_client=NoAgent(),
            paper_store=store,
            chat_store=chats,
            workspace_store=LocalWorkspaceStore(tmp_path),
            project_store=LocalProjectStore(tmp_path),
        )
    )
    return client, papers, chats


def test_project_papers_follow_my_papers(app: tuple[TestClient, list[str], LocalChatStore]) -> None:
    client, (sauna, _), _ = app
    project = client.post("/api/projects", json={"name": "  My \n health "}, headers=ALICE).json()
    assert project["name"] == "My health"
    url = f"/api/projects/{project['project_id']}"

    def my_papers() -> list[str]:
        papers = client.get("/api/workspace", headers=ALICE).json()["papers"]
        return [p["paper_id"] for p in papers]

    def in_project() -> list[str]:
        return client.get("/api/projects", headers=ALICE).json()[0]["paper_ids"]

    # Adding a library paper to a project also puts it into "My papers"; leaving it does not undo that.
    assert my_papers() == []
    assert client.post(f"{url}/papers/unknown", headers=ALICE).status_code == 404
    assert client.post(f"{url}/papers/{sauna}", headers=ALICE).json()["paper_ids"] == [sauna]
    assert my_papers() == in_project() == [sauna]
    client.delete(f"{url}/papers/{sauna}", headers=ALICE)
    assert (my_papers(), in_project()) == ([sauna], [])

    # A paper that leaves "My papers" leaves every project.
    client.post(f"{url}/papers/{sauna}", headers=ALICE)
    client.delete(f"/api/workspace/papers/{sauna}", headers=ALICE)
    assert my_papers() == in_project() == []

    assert client.patch(url, json={"name": "Sauna"}, headers=ALICE).json()["name"] == "Sauna"
    assert client.patch(url, json={"name": " "}, headers=ALICE).status_code == 422
    client.delete(url, headers=ALICE)
    assert client.get("/api/projects", headers=ALICE).json() == []


def test_projects_are_private(app: tuple[TestClient, list[str], LocalChatStore]) -> None:
    client, (sauna, _), _ = app
    project = client.post("/api/projects", json={"name": "Health"}, headers=ALICE).json()
    url = f"/api/projects/{project['project_id']}"
    assert client.get("/api/projects").status_code == 401
    assert client.get("/api/projects", headers=BOB).json() == []
    assert client.patch(url, json={"name": "Mine"}, headers=BOB).status_code == 404
    assert client.post(f"{url}/papers/{sauna}", headers=BOB).status_code == 404
    assert client.post(f"{url}/chats/s1", headers=BOB).status_code == 404
    assert client.get(f"{url}/chats", headers=BOB).status_code == 404
    client.delete(url, headers=BOB)
    assert client.get("/api/projects", headers=ALICE).json() == [project]


def test_project_chats_skip_deleted_and_foreign_ones(
    app: tuple[TestClient, list[str], LocalChatStore],
) -> None:
    client, _, chats = app
    project = client.post("/api/projects", json={"name": "Health"}, headers=ALICE).json()
    url = f"/api/projects/{project['project_id']}/chats"
    for user, session in (("alice", "mine"), ("bob", "foreign")):
        chats.append_turn(
            user_id=user,
            session_id=session,
            user_message=ChatMessageRecord(id="1", role="user", content="How often?"),
            assistant_message=ChatMessageRecord(id="2", role="assistant", content="Often."),
        )
    for session in ("mine", "foreign", "never-saved"):
        assert client.post(f"{url}/{session}", headers=ALICE).status_code == 200
    rows = client.get(url, headers=ALICE).json()
    assert [row["session_id"] for row in rows] == ["mine"]
    assert "messages" not in rows[0]


def test_projects_are_bounded(
    app: tuple[TestClient, list[str], LocalChatStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, (sauna, sleep), _ = app
    monkeypatch.setitem(projects_module.MEMBER_LIMITS, "paper_ids", 1)
    project = client.post("/api/projects", json={"name": "Health"}, headers=ALICE).json()
    url = f"/api/projects/{project['project_id']}/papers"
    assert client.post(f"{url}/{sauna}", headers=ALICE).status_code == 200
    assert client.post(f"{url}/{sauna}", headers=ALICE).status_code == 200
    assert client.post(f"{url}/{sleep}", headers=ALICE).status_code == 409
    # The refused paper was not added to "My papers" either.
    papers = client.get("/api/workspace", headers=ALICE).json()["papers"]
    assert [p["paper_id"] for p in papers] == [sauna]
    assert clean_name("x" * 80) and clean_name("x" * 81) is None

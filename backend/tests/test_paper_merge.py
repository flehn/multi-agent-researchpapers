"""Merging two copies of a paper keeps what users and other papers' facts attached to either."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from app.agents.paper_merge import merge_papers
from conftest import load_worker_module
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import DynamoDBPaperStore, create_local_dynamodb_paper_store
from paper_core.feed import LocalFactStore, PaperFact
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from test_admin_panel_queues_and_loops import (
    _FakeCognitoClient,
    _MultiRoleVerifier,
    create_bff_app,
)

DOI = "10.1145/3589334.3645568"


async def _store(tmp_path: Path) -> DynamoDBPaperStore:
    store = create_local_dynamodb_paper_store(tmp_path)
    for paper_id, title, extra in (
        ("keep", "Agent Harness", {"added_by_user_ids": ["u1"], "doi": DOI}),
        ("copy", "Agent harness", {"added_by_user_ids": ["u1", "u2"], "doi": DOI}),
        ("other", "Tool Use", {"added_by_user_ids": ["u1"]}),
    ):
        meta = PaperMetadata(
            paper_id=paper_id,
            title=title,
            source_type="link",
            source_ref=f"https://example.org/{paper_id}",
            content_type="text/plain",
            page_count=1,
            char_count=5,
            **extra,
        )
        await store.asave(
            PaperDocument(metadata=meta, pages=[PaperPage(page_number=1, text="Notes.")])
        )
    return store


def _fact(fact_id: str, paper_id: str, supporting: tuple[str, ...] = (), **extra: Any) -> PaperFact:
    return PaperFact(
        fact_id=fact_id,
        paper_id=paper_id,
        paper_title="Agent Harness",
        claim_text=f"Claim of {fact_id}.",
        supporting_paper_ids=list(supporting) or [paper_id],
        verification_status="verified",
        **extra,
    )


class _SessionsTable:
    """Holds rows by key and knows the few requests the merge makes."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = {(r["PK"], r["SK"]): r for r in rows}
        self._lock = threading.Lock()

    def scan(self, *, Segment: int, **_: Any) -> dict[str, Any]:
        def hit(row: dict[str, Any]) -> bool:
            return row["SK"].endswith("PAPER#copy") or "copy" in row.get("paper_ids", ())

        return {"Items": [dict(r) for r in self.rows.values() if hit(r)] if Segment == 0 else []}

    def put_item(self, *, Item: dict[str, Any]) -> None:
        self.rows[(Item["PK"], Item["SK"])] = Item

    def delete_item(self, *, Key: dict[str, str]) -> None:
        del self.rows[(Key["PK"], Key["SK"])]

    def update_item(
        self, *, Key: dict[str, str], UpdateExpression: str, ExpressionAttributeValues: Any, **_: Any
    ) -> None:
        row = self.rows[(Key["PK"], Key["SK"])]
        change = ExpressionAttributeValues[":p"]
        adding = UpdateExpression.startswith("ADD")
        row["paper_ids"] = row["paper_ids"] | change if adding else row["paper_ids"] - change


@pytest.mark.asyncio
async def test_a_merge_moves_owners_lists_facts_and_links(tmp_path: Path) -> None:
    store = await _store(tmp_path / "papers")
    facts = LocalFactStore(tmp_path / "facts")
    for fact in (
        _fact("k1", "keep", fact_status="superseded", superseded_by_fact_id="both"),
        _fact("c1", "copy"),
        _fact("both", "copy", ("copy", "keep")),
        _fact("real", "copy", ("copy", "other")),
        _fact("o1", "other"),
    ):
        facts.upsert_fact(fact)
    table = _SessionsTable(
        [
            {"PK": "USER#u3", "SK": "PROJECT#a", "paper_ids": {"copy", "other"}},
            {"PK": "USER#u3", "SK": "WORKSPACE#PAPER#copy", "included": True},
            {"PK": "USER#u1", "SK": "WORKSPACE#PAPER#copy", "included": False},
            {"PK": "USER#u1", "SK": "PROJECT#b", "paper_ids": {"other"}},
        ]
    )

    result = await merge_papers(store, facts, table, keep_id="keep", extra_id="copy")

    assert result["merged"] is True
    assert {p.paper_id for p in await store.alist_papers()} == {"keep", "other"}
    kept = await store.aget_meta("copy")  # An old link leads to the kept paper.
    assert kept is not None and kept.paper_id == "keep"
    assert kept.added_by_user_ids == ["u1", "u2"]
    document = await store.aget("copy")
    assert document is not None and document.metadata.paper_id == "keep"
    found = await store.afind_by_doi(DOI)
    assert found is not None and found.paper_id == "keep"

    assert table.rows == {
        ("USER#u3", "PROJECT#a"): {
            "PK": "USER#u3",
            "SK": "PROJECT#a",
            "paper_ids": {"keep", "other"},
        },
        ("USER#u3", "WORKSPACE#PAPER#keep"): {
            "PK": "USER#u3",
            "SK": "WORKSPACE#PAPER#keep",
            "included": True,
        },
        ("USER#u1", "PROJECT#b"): {"PK": "USER#u1", "SK": "PROJECT#b", "paper_ids": {"other"}},
    }

    left = {f.fact_id: f for f in facts.list_all_facts()}
    assert set(left) == {"k1", "both", "real", "o1"}
    # Two copies of one paper are not two studies that agree, so the single fact is shown again.
    assert left["both"].fact_status == "superseded"
    assert (left["k1"].fact_status, left["k1"].superseded_by_fact_id) == ("active", None)
    assert left["real"].paper_id == "keep" and left["real"].fact_status == "active"
    assert set(left["real"].supporting_paper_ids) == {"keep", "other"}

    # The queue can deliver the request again.
    again = await merge_papers(store, facts, table, keep_id="keep", extra_id="copy")
    assert again["merged"] is False
    assert await store.aget_meta("keep") is not None


@pytest.mark.asyncio
async def test_different_papers_are_never_merged(tmp_path: Path) -> None:
    store = await _store(tmp_path / "papers")
    facts = LocalFactStore(tmp_path / "facts")
    for keep_id, extra_id in (("keep", "other"), ("keep", "keep")):
        with pytest.raises(ValueError):
            await merge_papers(store, facts, _SessionsTable([]), keep_id=keep_id, extra_id=extra_id)
    assert len(await store.alist_papers()) == 3


def test_only_admins_can_queue_a_merge_and_the_worker_passes_it_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.example/queue")
    sent: list[str] = []

    class _Sqs:
        def send_message(self, *, MessageBody: str, **_: Any) -> None:
            sent.append(MessageBody)

    invoked: list[dict[str, Any]] = []

    class _Runtime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            invoked.append(json.loads(kwargs["payload"]))
            return {"response": io.BytesIO(b'{"response": "{}"}')}

        def stop_runtime_session(self, **_: Any) -> None: ...

    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=True,
        jwt_verifier=_MultiRoleVerifier(),  # type: ignore[arg-type]
        agentcore_client=_Runtime(),
        paper_store=create_local_dynamodb_paper_store(tmp_path),
        cognito_client=_FakeCognitoClient(),
        sqs_client=_Sqs(),
    )
    client = TestClient(app)
    path = "/api/admin/papers/keep/merge/copy"
    assert client.post(path, headers={"Authorization": "Bearer token-alice"}).status_code == 404
    assert sent == []
    assert client.post(path, headers={"Authorization": "Bearer token-admin"}).status_code == 202

    load_worker_module().process_record(
        {"body": sent[0]}, table=None, agentcore_client=_Runtime(), agent_runtime_arn="arn"
    )
    assert invoked[0]["action"] == "merge_papers"
    assert invoked[0]["paper_id"] == "keep"
    assert invoked[0]["metadata"] == {"extra_paper_id": "copy"}

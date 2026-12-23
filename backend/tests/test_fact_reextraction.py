"""An admin replaces a paper's facts: who may ask, what is queued, what stays and what goes."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from conftest import load_worker_module
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import LocalFactStore, PaperFact
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from paper_core.traces import LocalTraceStore
from test_admin_panel_queues_and_loops import (
    _FakeCognitoClient,
    _MultiRoleVerifier,
    create_bff_app,
)

REQUESTED_AT = 1_000_000


def _paper(paper_id: str) -> PaperDocument:
    return PaperDocument(
        metadata=PaperMetadata(
            paper_id=paper_id,
            title="Walking after dinner",
            source_type="upload",
            source_ref="walk.txt",
            content_type="text/plain",
            page_count=1,
            char_count=37,
        ),
        pages=[PaperPage(page_number=1, text="Walking lowered glucose in 48 adults.")],
    )


def _fact(fact_id: str, *, paper_id: str = "p-1", created_at_ms: int = 1, **extra: Any) -> PaperFact:
    return PaperFact(
        fact_id=fact_id,
        paper_id=paper_id,
        paper_title="Walking after dinner",
        claim_text=f"Claim of {fact_id}.",
        verification_status=extra.pop("verification_status", "verified"),
        created_at_ms=created_at_ms,
        **extra,
    )


class _Sqs:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send_message(self, **kwargs: Any) -> dict[str, Any]:
        self.sent.append(json.loads(kwargs["MessageBody"]))
        return {"MessageId": "m"}


def _bff(tmp_path: Path, sqs: _Sqs) -> tuple[TestClient, list[Any]]:
    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    store.save(_paper("p-1"))
    invoked: list[Any] = []

    class _Runtime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            invoked.append(json.loads(kwargs["payload"]))
            return {"response": io.BytesIO(b"{}")}

    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=True,
        jwt_verifier=_MultiRoleVerifier(),  # type: ignore[arg-type]
        agentcore_client=_Runtime(),
        paper_store=store,
        cognito_client=_FakeCognitoClient(),
        sqs_client=sqs,
    )
    return TestClient(app), invoked


ADMIN = {"Authorization": "Bearer token-admin"}
ALICE = {"Authorization": "Bearer token-alice"}


def test_only_an_admin_can_queue_a_new_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.example/queue")
    sqs = _Sqs()
    client, _ = _bff(tmp_path, sqs)
    url = "/api/admin/papers/p-1/reextract-facts"

    assert client.post(url, headers=ALICE).status_code == 404
    assert client.post(url.replace("p-1", "p-9"), headers=ADMIN).status_code == 404
    assert sqs.sent == []

    queued = client.post(url, headers=ADMIN)
    assert queued.status_code == 202
    assert sqs.sent == [
        {
            "task_type": "extract_facts",
            "paper_id": "p-1",
            "user_id": "user-admin",
            "force": True,
            "requested_at_ms": queued.json()["requested_at_ms"],
        }
    ]


def test_only_an_admin_can_overwrite_facts_through_the_feed(tmp_path: Path) -> None:
    client, invoked = _bff(tmp_path, _Sqs())
    forced = {"paper_ids": ["p-1"], "force": True}
    assert client.post("/api/feed/backfill", json=forced, headers=ALICE).status_code == 404
    assert invoked == []
    assert client.post("/api/feed/backfill", json={}, headers=ALICE).status_code == 200


def test_the_worker_passes_the_request_time_on() -> None:
    sent: list[dict[str, Any]] = []

    class _AgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            sent.append(json.loads(kwargs["payload"].decode("utf-8")))
            return {"response": io.BytesIO(b'{"response": "ok"}')}

    body = {
        "task_type": "extract_facts",
        "paper_id": "p-1",
        "user_id": "user-admin",
        "force": True,
        "requested_at_ms": REQUESTED_AT,
    }
    load_worker_module().process_record(
        {"body": json.dumps(body)},
        table=None,
        agentcore_client=_AgentCore(),
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
    )
    assert sent[0]["metadata"] == {"force": True, "requested_at_ms": REQUESTED_AT}


async def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stored: list[PaperFact],
    extracted: list[PaperFact],
) -> tuple[LocalFactStore, int]:
    """Replace the stored facts of p-1; returns the store and how often the models were asked."""
    papers = create_local_dynamodb_paper_store(tmp_path / "papers")
    await papers.asave(_paper("p-1"))
    facts = LocalFactStore(tmp_path / "facts")
    for fact in stored:
        facts.upsert_fact(fact)
    calls = 0

    async def _extract(*_args: Any, **_kwargs: Any) -> list[PaperFact]:
        nonlocal calls
        calls += 1
        return extracted

    monkeypatch.setattr("app.agents.orchestrator.extract_and_verify_paper_facts", _extract)
    system = AgentSystemFactory(
        Settings(data_dir=str(tmp_path), paper_store_backend="local", enable_decision_model=False),
        paper_store=papers,
        trace_store=LocalTraceStore(tmp_path / "traces"),
        fact_store=facts,
        paper_search_mcp_client=None,
    )
    await system.extract_facts_action(
        paper_id="p-1", force=True, requested_at_ms=REQUESTED_AT, use_llm=False
    )
    return facts, calls


def _ids(store: LocalFactStore, paper_id: str = "p-1") -> set[str]:
    return {fact.fact_id for fact in store.list_facts_for_paper(paper_id)}


async def test_new_facts_overwrite_the_old_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new = _fact("new", created_at_ms=REQUESTED_AT + 5)
    store, _ = await _run(tmp_path, monkeypatch, [_fact("old-1"), _fact("old-2")], [new])
    assert _ids(store) == {"new"}


@pytest.mark.parametrize("rejected", [False, True])
async def test_old_facts_stay_when_there_is_nothing_new_to_show(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rejected: bool
) -> None:
    extracted = [_fact("bad", verification_status="rejected")] if rejected else []
    store, calls = await _run(tmp_path, monkeypatch, [_fact("old")], extracted)
    assert calls == 1
    assert _ids(store) == {"old"}


async def test_a_request_delivered_twice_runs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = _fact("done", created_at_ms=REQUESTED_AT + 5)
    store, calls = await _run(tmp_path, monkeypatch, [done], [_fact("again")])
    assert calls == 0
    assert _ids(store) == {"done"}


async def test_a_newer_combined_fact_does_not_count_as_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    combined = _fact(
        "combined", created_at_ms=REQUESTED_AT + 5, supporting_paper_ids=["p-1", "p-2"]
    )
    new = _fact("new", created_at_ms=REQUESTED_AT + 9)
    store, calls = await _run(tmp_path, monkeypatch, [combined], [new])
    assert calls == 1
    assert _ids(store) == {"new"}


async def test_facts_hidden_by_a_removed_combined_fact_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    combined = _fact("combined", supporting_paper_ids=["p-1", "p-2"])
    hidden = _fact(
        "hidden", paper_id="p-2", fact_status="superseded", superseded_by_fact_id="combined"
    )
    other = _fact(
        "other", paper_id="p-2", fact_status="superseded", superseded_by_fact_id="elsewhere"
    )
    new = _fact("new", created_at_ms=REQUESTED_AT + 5)
    store, _ = await _run(tmp_path, monkeypatch, [combined, hidden, other], [new])
    back, still_hidden = store.get_fact("hidden"), store.get_fact("other")
    assert back is not None and back.fact_status == "active"
    assert back.superseded_by_fact_id is None
    assert still_hidden is not None and still_hidden.fact_status == "superseded"


def test_only_an_admin_can_add_the_references_of_a_paper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.example/queue")
    sqs = _Sqs()
    client, _ = _bff(tmp_path, sqs)
    url = "/api/papers/p-1/crawl-references"
    assert client.post(url, headers=ALICE).status_code == 404
    assert sqs.sent == []
    assert client.post(url, headers=ADMIN).status_code == 200
    assert [message["task_type"] for message in sqs.sent] == ["crawl_references"]


def test_an_upload_adds_references_only_when_an_admin_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.example/queue")
    sqs = _Sqs()
    client, _ = _bff(tmp_path, sqs)
    url = "/api/papers/ingest-async?auto_crawl=true"
    for user in (ALICE, ADMIN):
        paper = {"url": "https://arxiv.org/abs/2401.10001"}
        assert client.post(url, json=paper, headers=user).status_code == 202
    assert [message["auto_crawl"] for message in sqs.sent] == [False, True]

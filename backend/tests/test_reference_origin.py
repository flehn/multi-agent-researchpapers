"""Papers pulled in through references stay distinguishable from papers a user added directly."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from conftest import StubModelFactory, latest_turn_prompt_and_results, load_worker_module
from paper_core.dynamodb_store import (
    REFERENCE_PARENT_ID,
    create_local_dynamodb_paper_store,
    with_owner,
)
from paper_core.models import PaperMetadata, sanitize_paper_for_user

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from mark_reference_papers import plan_marks  # noqa: E402

REFERENCES = """# Attention

Scaling laws for attention.

## References

[1] Vaswani, A. (2017). Attention is all you need. arXiv:1706.03762
[2] Dao, T. (2022). FlashAttention: fast and memory-efficient exact attention. arXiv:2205.14135
"""


def _meta(paper_id: str = "p1", **overrides: Any) -> PaperMetadata:
    return PaperMetadata(
        paper_id=paper_id,
        title="Paper",
        source_type="link",
        source_ref="https://example.org/p",
        content_type="application/pdf",
        page_count=1,
        char_count=10,
        **overrides,
    )


def test_direct_addition_wins_over_the_reference_mark() -> None:
    token = REFERENCE_PARENT_ID.set("seed")
    try:
        crawled = with_owner(_meta(), "u1")
        assert crawled.reference_parent_by_user == {"u1": "seed"}
        # Someone who already added the paper themselves keeps it as their own.
        own = _meta(added_by_user_ids=["u1"])
        assert with_owner(own, "u1") is own
        assert with_owner(_meta("seed"), "u1").reference_parent_by_user == {}
    finally:
        REFERENCE_PARENT_ID.reset(token)

    assert with_owner(crawled, "u2").reference_parent_by_user == {"u1": "seed"}
    direct = with_owner(crawled, "u1")
    assert direct.added_by_user_ids == ["u1"] and direct.reference_parent_by_user == {}


def test_other_users_never_see_who_pulled_a_paper_in() -> None:
    meta = _meta(added_by_user_ids=["u1", "u2"], reference_parent_by_user={"u1": "seed"})
    mine = sanitize_paper_for_user(meta, "u1")
    assert mine.reference_parent_id == "seed" and mine.reference_parent_by_user == {}
    assert sanitize_paper_for_user(meta, "u2").reference_parent_id == ""
    assert "u1" not in sanitize_paper_for_user(meta, None).model_dump_json()


@pytest.mark.asyncio
async def test_acquired_reference_is_marked_and_its_references_are_counted(tmp_path: Path) -> None:
    def responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        _, results = latest_turn_prompt_and_results(messages)
        url = "https://venue.example/attention.md"
        if "download_and_preview_paper" not in results:
            return {"tool_calls": [{"name": "download_and_preview_paper", "input": {"url": url}}]}
        if "save_paper" not in results:
            return {
                "tool_calls": [
                    {"name": "save_paper", "input": {"title": "Attention", "summary": "Notes."}}
                ]
            }
        return {"text": "Saved."}

    cfg = Settings(data_dir=str(tmp_path), model_provider="gemini")
    store = create_local_dynamodb_paper_store(tmp_path)
    factory = StubModelFactory(cfg, orchestrator_responder=responder)
    system = AgentSystemFactory(cfg, paper_store=store, model_factory=factory)
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, content=REFERENCES.encode(), headers={"content-type": "text/markdown"}
            )
        )
    )
    url = "https://venue.example/attention.md"
    outcome = await system.acquire_paper(
        url=url, user_id="u1", reference_parent_id="seed", http_client=client
    )
    assert outcome.status == "ingested" and outcome.paper is not None
    meta = await store.aget_meta(outcome.paper.paper_id)
    assert meta is not None
    assert meta.reference_parent_by_user == {"u1": "seed"}
    assert meta.reference_count == 2
    assert REFERENCE_PARENT_ID.get() == ""

    # The same user adds it by hand later: it becomes their own paper.
    await system.acquire_paper(url=url, user_id="u1", http_client=client)
    again = await store.aget_meta(outcome.paper.paper_id)
    assert again is not None and again.reference_parent_by_user == {}


def test_worker_passes_the_parent_only_for_reference_crawls() -> None:
    worker = load_worker_module()

    sent: list[dict[str, Any]] = []

    class FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            sent.append(json.loads(kwargs["payload"]))
            body = {"ingestion": {"status": "ingested", "message": "Saved"}, "paper": None}
            return {"response": io.BytesIO(json.dumps(body).encode())}

    class FakeTable:
        def get_item(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

        def update_item(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": []}

    for job_type in ("reference_crawl", "reading_list"):
        record = {
            "task_type": "acquire_paper",
            "job_type": job_type,
            "job_id": "j1",
            "item_id": "i1",
            "url": "https://ex/1",
            "parent_paper_id": "seed",
            "depth": 1,
            "max_depth": 1,
        }
        worker.process_record(
            {"body": json.dumps(record)},
            table=FakeTable(),
            agentcore_client=FakeAgentCore(),
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123:runtime/r",
        )
    assert sent[0]["metadata"] == {"job_id": "j1", "reference_parent_id": "seed"}
    assert sent[1]["metadata"] == {"job_id": "j1"}


def test_existing_papers_are_marked_only_when_a_crawl_clearly_brought_them_in() -> None:
    crawl = {
        "user_id": "u1",
        "seed_paper_id": "seed",
        "created_at_ms": 1_000,
        "items": [
            {"paper_id": pid, "parent_paper_id": "seed"}
            for pid in ("new", "older-own", "older-shared", "listed", "seed")
        ],
    }
    reading_list = {"user_id": "u1", "created_at_ms": 500, "items": [{"paper_id": "listed"}]}
    papers = {
        "new": _meta("new", added_by_user_ids=["u1"], created_at_ms=2_000),
        "older-own": _meta("older-own", added_by_user_ids=["u1"], created_at_ms=10),
        "older-shared": _meta("older-shared", added_by_user_ids=["u2", "u1"], created_at_ms=10),
        "listed": _meta("listed", added_by_user_ids=["u1"], created_at_ms=2_000),
        "seed": _meta("seed", added_by_user_ids=["u1"], created_at_ms=2_000),
    }
    marks = plan_marks(papers, [crawl], [reading_list])
    assert marks == {"new": {"u1": "seed"}, "older-shared": {"u1": "seed"}}

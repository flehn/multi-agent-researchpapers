"""Papers the automatic crawl brought in stay distinguishable from papers a user asked for."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from conftest import StubModelFactory, latest_turn_prompt_and_results
from paper_core.dynamodb_store import create_local_dynamodb_paper_store, with_owner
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


def test_asking_for_a_paper_removes_only_the_own_automatic_mark() -> None:
    marked = _meta(added_by_user_ids=["u1", "u2"], reference_parent_by_user={"u1": "s", "u2": "s"})
    asked = with_owner(marked, "u1")
    assert asked.added_by_user_ids == ["u1", "u2"]
    assert asked.reference_parent_by_user == {"u2": "s"}
    assert with_owner(asked, "u1") is asked
    assert with_owner(asked, "u3").added_by_user_ids == ["u1", "u2", "u3"]


def test_clients_never_see_who_pulled_a_paper_in() -> None:
    meta = _meta(added_by_user_ids=["u1"], reference_parent_by_user={"u1": "seed"})
    for viewer in ("u1", "u2", None):
        assert "u1" not in sanitize_paper_for_user(meta, viewer).model_dump_json()


@pytest.mark.asyncio
async def test_references_of_a_saved_paper_are_counted(tmp_path: Path) -> None:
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
    outcome = await system.acquire_paper(url=url, user_id="u1", http_client=client)
    assert outcome.status == "ingested" and outcome.paper is not None
    meta = await store.aget_meta(outcome.paper.paper_id)
    assert meta is not None and meta.added_by_user_ids == ["u1"]
    assert meta.reference_count == 2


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

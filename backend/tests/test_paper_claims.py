"""Saving the same paper twice at the same time stores it once."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.agents.tools import build_ingestion_tools
from app.loop.working_memory import WORKING_MEMORY_STATE_KEY, SharedWorkingMemory
from botocore.exceptions import ClientError
from conftest import build_multipage_pdf
from paper_core import paper_claims
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.local_adapters import LocalDynamoDBClient
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from paper_core.paper_claims import PaperClaims


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paper_claims, "POLL_SECONDS", 0.01)


@pytest.mark.asyncio
async def test_two_downloads_at_once_store_one_paper(tmp_path: Path) -> None:
    pdf = build_multipage_pdf("Agent Harness\nDOI: 10.1145/3589334.3645568", num_pages=2)
    store = create_local_dynamodb_paper_store(tmp_path)
    real_save = store.asave

    async def slow_save(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.1)
        return await real_save(*args, **kwargs)

    store.asave = slow_save  # type: ignore[method-assign]

    async def download(client: httpx.AsyncClient, user_id: str) -> dict[str, Any]:
        state = {WORKING_MEMORY_STATE_KEY: SharedWorkingMemory(), "user_id": user_id}
        ctx = SimpleNamespace(invocation_state=state)
        tools = {
            t.tool_name: t._tool_func
            for t in build_ingestion_tools(
                store,
                original_url="",
                allow_url_tools=True,
                http_client=client,
                added_by_user_id=user_id,
            )
        }
        await tools["download_and_preview_paper"](ctx, url="https://arxiv.org/pdf/2609.01437v1.pdf")
        return json.loads(await tools["save_paper"](ctx, title="Agent Harness", summary="Notes."))

    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"})
    )
    async with httpx.AsyncClient(transport=transport) as client:
        first, second = await asyncio.gather(download(client, "u1"), download(client, "u2"))

    papers = await store.alist_papers()
    assert len(papers) == 1
    assert first["paper_id"] == second["paper_id"] == papers[0].paper_id
    assert set(papers[0].added_by_user_ids) == {"u1", "u2"}


@pytest.mark.asyncio
async def test_a_claim_is_taken_over_when_its_holder_crashed() -> None:
    client = LocalDynamoDBClient()
    crashed = PaperClaims(client, "t")
    assert crashed._take("doi/x", "crashed")
    assert not crashed._take("doi/x", "other")
    for row in client._tables["t"].values():
        row["claimed_until"] = {"N": str(time.time() - 1)}
    async with PaperClaims(client, "t").hold(["doi/x"]):
        crashed._give_back("doi/x", "crashed")  # Too late: it must not free the new holder's claim.
        assert not crashed._take("doi/x", "third")
    assert crashed._take("doi/x", "third")


@pytest.mark.asyncio
async def test_a_save_goes_on_when_claims_are_not_available() -> None:
    class _Denied:
        def put_item(self, **_: Any) -> None:
            raise ClientError({"Error": {"Code": "AccessDeniedException"}}, "PutItem")

    saved = False
    async with PaperClaims(_Denied(), "t").hold(["doi/x"]):
        saved = True
    assert saved


@pytest.mark.asyncio
async def test_deleting_one_copy_keeps_the_other_findable(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path)
    for paper_id in ("old", "new"):
        await store.asave(
            PaperDocument(
                metadata=PaperMetadata(
                    paper_id=paper_id,
                    title="Agent Harness",
                    source_type="link",
                    source_ref="https://example.org/p",
                    content_type="text/plain",
                    page_count=1,
                    char_count=5,
                    doi="10.1145/3589334.3645568",
                    content_sha256="ab" * 32,
                ),
                pages=[PaperPage(page_number=1, text="Notes.")],
            )
        )
    assert await store.adelete("old")
    for found in (
        await store.afind_by_doi("10.1145/3589334.3645568"),
        await store.afind_by_content_hash("ab" * 32),
    ):
        assert found is not None and found.paper_id == "new"

"""Tests for Strands Stash paper offloading, Page-1-only PDF previews, keyed concurrent staging, and partial-stop warnings."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
from app.agents.orchestrator import _build_partial_stop_warning, _normalize_todos
from app.agents.tools import _extract_first_page_pdf, build_ingestion_tools
from app.config import Settings
from app.loop.working_memory import WORKING_MEMORY_STATE_KEY, SharedWorkingMemory
from app.stash import prepare_stash_workspace
from paper_core.dynamodb_store import create_local_dynamodb_paper_store


def _make_multipage_pdf(title: str, num_pages: int = 3) -> bytes:
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"{title}\nPage {idx + 1} of {num_pages}\nAbstract and experimental results on page {idx + 1}.",
        )
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_first_page_pdf_slices_single_page() -> None:
    pdf_bytes = _make_multipage_pdf("Geometric Definability", num_pages=4)
    sliced = _extract_first_page_pdf(pdf_bytes)
    assert sliced is not None
    assert len(sliced) < len(pdf_bytes)
    with pymupdf.open(stream=sliced, filetype="pdf") as opened:
        assert opened.page_count == 1
        assert "Page 1 of 4" in opened.load_page(0).get_text()


@pytest.mark.asyncio
async def test_concurrent_downloads_offload_to_stash_and_save_by_paper_key(tmp_path: Path) -> None:
    pdf_a = _make_multipage_pdf("Paper Alpha: Sparse Attention", num_pages=3)
    pdf_b = _make_multipage_pdf("Paper Beta: Diffusion Distillation", num_pages=4)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/alpha.pdf"):
            return httpx.Response(200, content=pdf_a, headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/beta.pdf"):
            return httpx.Response(200, content=pdf_b, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    settings = Settings(enable_stash=False, stash_storage_prefix=str(tmp_path / "stash"))
    workspace = prepare_stash_workspace(settings, session_id="ingest-test-session")
    assert workspace.is_stash_managed is False
    assert workspace.mount_point.is_dir()

    store = create_local_dynamodb_paper_store(tmp_path / "store")
    wm = SharedWorkingMemory()
    tool_ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: wm, "user_id": "u-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        tools = build_ingestion_tools(
            store,
            original_url="",
            allow_url_tools=True,
            http_client=client,
            stash_workspace=workspace,
        )
        by_name = {t.tool_name: t for t in tools}
        download_fn = by_name["download_and_preview_paper"]._tool_func
        save_fn = by_name["save_paper"]._tool_func

        res_a, res_b = await asyncio.gather(
            download_fn(tool_ctx, url="https://arxiv.org/pdf/alpha.pdf", title="Paper Alpha"),
            download_fn(tool_ctx, url="https://arxiv.org/pdf/beta.pdf", title="Paper Beta"),
        )

        assert res_a["status"] == "success"
        assert res_b["status"] == "success"
        meta_a = json.loads(res_a["content"][0]["text"])
        meta_b = json.loads(res_b["content"][0]["text"])

        assert meta_a["preview_scope"] == "first_page_only"
        assert meta_b["preview_scope"] == "first_page_only"
        assert meta_a["paper_key"] != meta_b["paper_key"]
        assert Path(meta_a["stash_full_text_path"]).is_file()
        assert Path(meta_b["stash_full_text_path"]).is_file()
        assert Path(meta_a["stash_pdf_path"]).read_bytes() == pdf_a
        assert Path(meta_b["stash_pdf_path"]).read_bytes() == pdf_b

        # Verify inline document blocks contain ONLY 1 page (not full 3 or 4 pages)
        doc_a_bytes = res_a["content"][1]["document"]["source"]["bytes"]
        doc_b_bytes = res_b["content"][1]["document"]["source"]["bytes"]
        with pymupdf.open(stream=doc_a_bytes, filetype="pdf") as opened_a:
            assert opened_a.page_count == 1
        with pymupdf.open(stream=doc_b_bytes, filetype="pdf") as opened_b:
            assert opened_b.page_count == 1

        # Save BOTH papers concurrently using their distinct paper_keys
        save_a_raw, save_b_raw = await asyncio.gather(
            save_fn(
                tool_ctx,
                title="Paper Alpha: Sparse Attention",
                summary="Sparse attention summary.",
                paper_key=meta_a["paper_key"],
            ),
            save_fn(
                tool_ctx,
                title="Paper Beta: Diffusion Distillation",
                summary="Diffusion distillation summary.",
                paper_key=meta_b["paper_key"],
            ),
        )
        save_a = json.loads(save_a_raw)
        save_b = json.loads(save_b_raw)
        assert save_a["saved"] is True
        assert save_b["saved"] is True
        assert save_a["paper_id"] != save_b["paper_id"]
        assert len(wm.get("saved_paper_ids") or []) == 2

        # Stored full PDFs retain all pages
        loaded_a = await store.aget(save_a["paper_id"])
        loaded_b = await store.aget(save_b["paper_id"])
        assert loaded_a is not None and loaded_a.metadata.page_count == 3
        assert loaded_b is not None and loaded_b.metadata.page_count == 4


def test_normalize_todos_and_partial_stop_warning() -> None:
    todos = _normalize_todos(
        [
            {"content": "Paper 1", "activeForm": "Saving Paper 1", "status": "completed"},
            {"content": "Paper 2", "activeForm": "Downloading Paper 2", "status": "in_progress"},
            {"content": "Paper 3", "activeForm": "Pending Paper 3", "status": "pending"},
        ]
    )
    assert len(todos) == 3
    warn = _build_partial_stop_warning(
        stop_reason="limit_total_tokens",
        todos=todos,
        saved_count=1,
    )
    assert warn is not None
    assert "limit_total_tokens" in warn
    assert "1 of 3" in warn

    complete_todos = [{**t, "status": "completed"} for t in todos]
    assert (
        _build_partial_stop_warning(
            stop_reason="end_turn",
            todos=complete_todos,
            saved_count=3,
        )
        is None
    )

"""Tests for the dedicated Paper Download Specialist Agent (OpenRouter primary + fallback, Stash, and acquire_paper tool)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest
from app.agents.download_agent import build_acquire_paper_tool, run_paper_download_agent
from app.agents.models import ModelProviderFactory
from app.config import Settings
from app.loop.working_memory import WORKING_MEMORY_STATE_KEY, SharedWorkingMemory
from app.stash import prepare_stash_workspace
from conftest import SequenceStubModel
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from strands.models.openai import OpenAIModel


def _make_pdf(title: str, pages: int = 3) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{title}\nPage {i + 1} of {pages}\nAbstract and methods.")
    data = doc.tobytes()
    doc.close()
    return data


def test_model_factory_builds_openrouter_openai_model_with_fallback() -> None:
    cfg = Settings(
        openrouter_api_key="or-test-key-1234567890",
        download_agent_provider="openrouter",
        download_agent_model_id="meta/muse-ember-1.1:free",
        download_agent_fallback_model_id="thinkingmachines/inkling-2-mini",
    )
    factory = ModelProviderFactory(cfg)

    primary = factory.build(role="download_agent")
    assert isinstance(primary, OpenAIModel)
    p_cfg = primary.get_config()
    assert p_cfg["model_id"] == "meta/muse-ember-1.1:free"
    assert p_cfg["params"]["extra_body"] == {
        "models": ["meta/muse-ember-1.1:free", "thinkingmachines/inkling-2-mini"],
        "route": "fallback",
    }

    fallback = factory.build(
        role="download_agent",
        model_id_override="thinkingmachines/inkling-2-mini",
    )
    assert isinstance(fallback, OpenAIModel)
    f_cfg = fallback.get_config()
    assert f_cfg["model_id"] == "thinkingmachines/inkling-2-mini"
    assert "extra_body" not in (f_cfg.get("params") or {})


class _FailingThenFallbackModelFactory(ModelProviderFactory):
    """Fails on primary OpenRouter model and succeeds on fallback model."""

    def __init__(self, settings: Settings, fallback_steps: list[dict[str, Any]]) -> None:
        super().__init__(settings)
        self.calls: list[str | None] = []
        self._fallback_steps = fallback_steps

    def build(
        self,
        role: str = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        model_id_override: str | None = None,
    ) -> Any:
        del role, thinking_level_override, enable_web_search
        self.calls.append(model_id_override)
        if model_id_override is None:
            class _FailingModel(SequenceStubModel):
                async def stream(self, *args: Any, **kwargs: Any):  # type: ignore[override]
                    raise RuntimeError("429 Too Many Requests on meta/muse-ember-1.1:free")
                    yield {}  # pragma: no cover

            return _FailingModel()
        return SequenceStubModel(steps=self._fallback_steps)


@pytest.mark.asyncio
async def test_download_agent_falls_back_to_inkling_and_saves_paper(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf("Fallback Paper on Diffusion", pages=3)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/2606.99999.pdf"):
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    cfg = Settings(
        enable_stash=False,
        stash_storage_prefix=str(tmp_path / "stash"),
        download_agent_provider="openrouter",
        download_agent_model_id="meta/muse-ember-1.1:free",
        download_agent_fallback_model_id="thinkingmachines/inkling-2-mini",
    )
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    parent_wm = SharedWorkingMemory()

    fallback_steps = [
        {
            "tool_calls": [
                {
                    "name": "download_and_preview_paper",
                    "input": {
                        "url": "https://arxiv.org/pdf/2606.99999.pdf",
                        "title": "Fallback Paper on Diffusion",
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "name": "save_paper",
                    "input": {
                        "title": "Fallback Paper on Diffusion",
                        "summary": "Verified from Page 1 and saved via fallback model.",
                    },
                }
            ]
        },
        {"text": "Saved 'Fallback Paper on Diffusion'."},
    ]
    factory = _FailingThenFallbackModelFactory(cfg, fallback_steps)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        outcome = await run_paper_download_agent(
            settings=cfg,
            model_factory=factory,
            paper_store=store,
            url="https://arxiv.org/pdf/2606.99999.pdf",
            title="Fallback Paper on Diffusion",
            user_id="user-42",
            http_client=client,
            parent_wm=parent_wm,
        )

    assert factory.calls == [None, "thinkingmachines/inkling-2-mini"]
    assert outcome.status == "saved"
    assert outcome.model_used == "thinkingmachines/inkling-2-mini"
    assert len(outcome.saved_paper_ids) == 1
    assert parent_wm.get("saved_paper_ids") == outcome.saved_paper_ids


@pytest.mark.asyncio
async def test_acquire_paper_tool_runs_concurrently_for_multiple_papers(tmp_path: Path) -> None:
    pdf_1 = _make_pdf("Paper One", pages=2)
    pdf_2 = _make_pdf("Paper Two", pages=3)

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/p1.pdf"):
            return httpx.Response(200, content=pdf_1, headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/p2.pdf"):
            return httpx.Response(200, content=pdf_2, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    class _PerPaperFactory(ModelProviderFactory):
        def build(self, role: str = "orchestrator", **kwargs: Any) -> Any:
            del role, kwargs

            def _responder(messages: Any, _tools: Any, _system: Any) -> dict[str, Any]:
                all_text = str(messages)
                if '"saved": true' in all_text:
                    return {"text": "Saved paper."}
                if '"downloaded": true' in all_text:
                    title = "Paper One" if "p1.pdf" in all_text else "Paper Two"
                    return {
                        "tool_calls": [
                            {
                                "name": "save_paper",
                                "input": {"title": title, "summary": f"Summary of {title}."},
                            }
                        ]
                    }
                url = (
                    "https://arxiv.org/pdf/p1.pdf"
                    if "p1.pdf" in all_text
                    else "https://arxiv.org/pdf/p2.pdf"
                )
                return {
                    "tool_calls": [
                        {"name": "download_and_preview_paper", "input": {"url": url}}
                    ]
                }

            return SequenceStubModel(responder=_responder)

    cfg = Settings(
        enable_stash=False,
        stash_storage_prefix=str(tmp_path / "stash"),
        download_agent_provider="openrouter",
    )
    workspace = prepare_stash_workspace(cfg, session_id="concurrent-acquire-test")
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    parent_wm = SharedWorkingMemory()
    tool_ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: parent_wm, "user_id": "u-9"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        acquire_tool = build_acquire_paper_tool(
            settings=cfg,
            model_factory=_PerPaperFactory(cfg),
            paper_store=store,
            stash_workspace=workspace,
            http_client=client,
            added_by_user_id="u-9",
        )
        fn = acquire_tool._tool_func
        out1_raw, out2_raw = await asyncio.gather(
            fn(tool_ctx, title="Paper One", url="https://arxiv.org/pdf/p1.pdf"),
            fn(tool_ctx, title="Paper Two", url="https://arxiv.org/pdf/p2.pdf"),
        )

    out1 = json.loads(out1_raw)
    out2 = json.loads(out2_raw)
    assert out1["status"] == "saved"
    assert out2["status"] == "saved"
    assert len(parent_wm.get("saved_paper_ids") or []) == 2


@pytest.mark.asyncio
async def test_doi_and_arxiv_dedup_skips_redownload_and_llm(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf("Strategic PAC Learnability via Geometric Definability\nDOI: 10.1145/3589334.3645568", pages=2)
    download_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal download_calls
        download_calls += 1
        if request.url.path.endswith("/2605.13426v1.pdf"):
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    cfg = Settings(
        enable_stash=False,
        stash_storage_prefix=str(tmp_path / "stash"),
        download_agent_provider="openrouter",
    )
    store = create_local_dynamodb_paper_store(tmp_path / "store")

    # Initial save via download_and_preview_paper + save_paper
    from app.agents.tools import build_ingestion_tools

    wm = SharedWorkingMemory()
    ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: wm, "user_id": "user-1"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        tools = {t.tool_name: t for t in build_ingestion_tools(store, original_url="", allow_url_tools=True, http_client=client, added_by_user_id="user-1")}
        dl = await tools["download_and_preview_paper"]._tool_func(
            ctx,
            url="https://arxiv.org/pdf/2605.13426v1.pdf",
            title="Strategic PAC Learnability via Geometric Definability",
        )
        assert dl["status"] == "success"
        saved = json.loads(
            await tools["save_paper"]._tool_func(
                ctx,
                title="Strategic PAC Learnability via Geometric Definability",
                summary="PAC learnability characterization.",
            )
        )
        assert saved["saved"] is True
        paper_id = saved["paper_id"]
        assert download_calls == 1

        # 1. Re-requesting via DOI URL short-circuits run_paper_download_agent with 0 LLM calls and 0 HTTP calls
        class _NeverCalledFactory(ModelProviderFactory):
            def build(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("LLM should not be invoked for already-ingested DOI!")

        parent_wm = SharedWorkingMemory()
        dedup_by_doi = await run_paper_download_agent(
            settings=cfg,
            model_factory=_NeverCalledFactory(cfg),
            paper_store=store,
            doi="https://doi.org/10.1145/3589334.3645568",
            user_id="user-2",
            http_client=client,
            parent_wm=parent_wm,
        )
        assert dedup_by_doi.status == "saved"
        assert dedup_by_doi.model_used == "dedup-skip"
        assert dedup_by_doi.saved_paper_ids == [paper_id]
        assert download_calls == 1

        # 2. Re-requesting via arXiv DOI (10.48550/arXiv.2605.13426) also short-circuits
        dedup_by_arxiv_doi = await run_paper_download_agent(
            settings=cfg,
            model_factory=_NeverCalledFactory(cfg),
            paper_store=store,
            doi="10.48550/arXiv.2605.13426",
            user_id="user-3",
            http_client=client,
        )
        assert dedup_by_arxiv_doi.model_used == "dedup-skip"
        assert dedup_by_arxiv_doi.saved_paper_ids == [paper_id]
        assert download_calls == 1

        # 3. Owners were merged without re-indexing
        meta = await store.aget_meta(paper_id)
        assert meta is not None
        assert set(meta.added_by_user_ids) >= {"user-1", "user-2", "user-3"}


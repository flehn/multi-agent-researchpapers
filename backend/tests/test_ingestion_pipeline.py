"""Tests for paper ingestion pipeline: Stash + Page-1 previews, download specialist fallback, dedup, and SSE streaming."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest
from app.agents.download_agent import build_acquire_paper_tool, run_paper_download_agent
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import (
    AgentSystemFactory,
    _build_partial_stop_warning,
    _normalize_todos,
)
from app.agents.tools import build_ingestion_tools
from app.config import Settings
from app.loop.working_memory import WORKING_MEMORY_STATE_KEY, SharedWorkingMemory
from app.main import create_app
from app.stash import prepare_stash_workspace
from conftest import (
    TINY_PNG_BYTES,
    SequenceStubModel,
    StubModelFactory,
    build_multipage_pdf,
    latest_turn_prompt_and_results,
    parse_sse_events,
)
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder
from paper_core.traces import LocalTraceStore
from strands.models.openai import OpenAIModel
from strands.types.exceptions import StorageError


@pytest.mark.asyncio
async def test_concurrent_stash_offload_page1_preview_and_keyed_save(tmp_path: Path) -> None:
    pdf_a = build_multipage_pdf("Paper Alpha: Sparse Attention", num_pages=3)
    pdf_b = build_multipage_pdf("Paper Beta: Diffusion Distillation", num_pages=4)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/alpha.pdf"):
            return httpx.Response(200, content=pdf_a, headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/beta.pdf"):
            return httpx.Response(200, content=pdf_b, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    settings = Settings(enable_stash=False, stash_storage_prefix=str(tmp_path / "stash"))
    workspace = prepare_stash_workspace(settings, session_id="ingest-test-session")
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    wm = SharedWorkingMemory()
    ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: wm, "user_id": "u-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tools = {
            t.tool_name: t
            for t in build_ingestion_tools(
                store, original_url="", allow_url_tools=True, http_client=client, stash_workspace=workspace
            )
        }
        download_fn = tools["download_and_preview_paper"]._tool_func
        save_fn = tools["save_paper"]._tool_func

        res_a, res_b = await asyncio.gather(
            download_fn(ctx, url="https://arxiv.org/pdf/alpha.pdf", title="Paper Alpha"),
            download_fn(ctx, url="https://arxiv.org/pdf/beta.pdf", title="Paper Beta"),
        )
        meta_a = json.loads(res_a["content"][0]["text"])
        meta_b = json.loads(res_b["content"][0]["text"])
        assert meta_a["preview_scope"] == "first_page_only" and meta_a["paper_key"] != meta_b["paper_key"]
        assert Path(meta_a["stash_pdf_path"]).read_bytes() == pdf_a
        assert Path(meta_b["stash_pdf_path"]).read_bytes() == pdf_b

        # Inline preview blocks contain ONLY page 1 (not full multi-page PDFs)
        for res in (res_a, res_b):
            with pymupdf.open(stream=res["content"][1]["document"]["source"]["bytes"], filetype="pdf") as opened:
                assert opened.page_count == 1

        # Save both concurrently using distinct paper_keys -> stored PDFs retain all pages
        save_a, save_b = [
            json.loads(r)
            for r in await asyncio.gather(
                save_fn(ctx, title="Paper Alpha", summary="Sparse attention.", paper_key=meta_a["paper_key"]),
                save_fn(ctx, title="Paper Beta", summary="Diffusion.", paper_key=meta_b["paper_key"]),
            )
        ]
        assert save_a["saved"] is True and save_b["saved"] is True and save_a["paper_id"] != save_b["paper_id"]
        assert (await store.aget(save_a["paper_id"])).metadata.page_count == 3  # type: ignore[union-attr]
        assert (await store.aget(save_b["paper_id"])).metadata.page_count == 4  # type: ignore[union-attr]

    # Todos normalization & partial-stop warning
    todos = _normalize_todos(
        [
            {"content": "Paper 1", "activeForm": "Saving 1", "status": "completed"},
            {"content": "Paper 2", "activeForm": "Downloading 2", "status": "in_progress"},
        ]
    )
    warn = _build_partial_stop_warning(stop_reason="limit_total_tokens", todos=todos, saved_count=1)
    assert warn is not None and "1 of 2" in warn
    assert _build_partial_stop_warning(stop_reason="end_turn", todos=[{**t, "status": "completed"} for t in todos], saved_count=2) is None


@pytest.mark.asyncio
async def test_download_agent_openrouter_fallback_and_concurrent_acquire(tmp_path: Path) -> None:
    # 1. Verify OpenRouter fallback routing config
    cfg = Settings(
        openrouter_api_key="or-test-key",
        enable_stash=False,
        stash_storage_prefix=str(tmp_path / "stash"),
        download_agent_provider="openrouter",
        download_agent_model_id="meta/muse-ember-1.1:free",
        download_agent_fallback_model_id="thinkingmachines/inkling-2-mini",
    )
    real_factory = ModelProviderFactory(cfg)
    primary = real_factory.build(role="download_agent")
    assert isinstance(primary, OpenAIModel)
    assert primary.get_config()["params"]["extra_body"]["route"] == "fallback"
    override = real_factory.build(role="download_agent", model_id_override="thinkingmachines/inkling-2-mini")
    assert "extra_body" not in (override.get_config().get("params") or {})

    # 2. Primary 429 falls back to inkling-2-mini and saves paper
    pdf_fb = build_multipage_pdf("Fallback Paper on Diffusion", num_pages=3)
    pdf_1 = build_multipage_pdf("Paper One", num_pages=2)
    pdf_2 = build_multipage_pdf("Paper Two", num_pages=3)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/fb.pdf"):
            return httpx.Response(200, content=pdf_fb, headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/p1.pdf"):
            return httpx.Response(200, content=pdf_1, headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/p2.pdf"):
            return httpx.Response(200, content=pdf_2, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    class _FailingThenFallbackFactory(ModelProviderFactory):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.calls: list[str | None] = []

        def build(self, role: str = "orchestrator", *, model_id_override: str | None = None, **kwargs: Any) -> Any:
            del role, kwargs
            self.calls.append(model_id_override)
            if model_id_override is None:
                class _FailingModel(SequenceStubModel):
                    async def stream(self, *args: Any, **kwargs: Any):  # type: ignore[override]
                        raise RuntimeError("429 Too Many Requests")
                        yield {}  # pragma: no cover

                return _FailingModel()
            return SequenceStubModel(
                steps=[
                    {"tool_calls": [{"name": "download_and_preview_paper", "input": {"url": "https://arxiv.org/pdf/fb.pdf"}}]},
                    {"tool_calls": [{"name": "save_paper", "input": {"title": "Fallback Paper", "summary": "Saved."}}]},
                    {"text": "Saved."},
                ]
            )

    store = create_local_dynamodb_paper_store(tmp_path / "store")
    parent_wm = SharedWorkingMemory()
    fb_factory = _FailingThenFallbackFactory(cfg)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        outcome = await run_paper_download_agent(
            settings=cfg,
            model_factory=fb_factory,
            paper_store=store,
            url="https://arxiv.org/pdf/fb.pdf",
            title="Fallback Paper",
            user_id="user-42",
            http_client=client,
            parent_wm=parent_wm,
        )
        assert fb_factory.calls == [None, "thinkingmachines/inkling-2-mini"]
        assert outcome.status == "saved" and outcome.model_used == "thinkingmachines/inkling-2-mini"
        assert parent_wm.get("saved_paper_ids") == outcome.saved_paper_ids

        # 3. Concurrent acquire_paper tool saves 2 papers in parallel
        class _PerPaperFactory(ModelProviderFactory):
            def build(self, role: str = "orchestrator", **kwargs: Any) -> Any:
                del role, kwargs

                def _resp(messages: Any, _t: Any, _s: Any) -> dict[str, Any]:
                    blob = str(messages)
                    if '"saved": true' in blob:
                        return {"text": "Saved."}
                    if '"downloaded": true' in blob:
                        title = "Paper One" if "p1.pdf" in blob else "Paper Two"
                        return {"tool_calls": [{"name": "save_paper", "input": {"title": title, "summary": title}}]}
                    url = "https://arxiv.org/pdf/p1.pdf" if "p1.pdf" in blob else "https://arxiv.org/pdf/p2.pdf"
                    return {"tool_calls": [{"name": "download_and_preview_paper", "input": {"url": url}}]}

                return SequenceStubModel(responder=_resp)

        conc_wm = SharedWorkingMemory()
        ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: conc_wm, "user_id": "u-9"})
        acquire_tool = build_acquire_paper_tool(
            settings=cfg,
            model_factory=_PerPaperFactory(cfg),
            paper_store=store,
            stash_workspace=prepare_stash_workspace(cfg, session_id="conc"),
            http_client=client,
            added_by_user_id="u-9",
        )
        o1, o2 = [
            json.loads(r)
            for r in await asyncio.gather(
                acquire_tool._tool_func(ctx, title="Paper One", url="https://arxiv.org/pdf/p1.pdf"),
                acquire_tool._tool_func(ctx, title="Paper Two", url="https://arxiv.org/pdf/p2.pdf"),
            )
        ]
        assert o1["status"] == "saved" and o2["status"] == "saved"
        assert len(conc_wm.get("saved_paper_ids") or []) == 2


@pytest.mark.asyncio
async def test_doi_and_arxiv_dedup_short_circuits_download_and_merges_owners(tmp_path: Path) -> None:
    pdf_bytes = build_multipage_pdf("Strategic PAC Learnability\nDOI: 10.1145/3589334.3645568", num_pages=2)
    download_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal download_calls
        download_calls += 1
        if request.url.path.endswith("/2605.13426v1.pdf"):
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    cfg = Settings(enable_stash=False, stash_storage_prefix=str(tmp_path / "stash"), download_agent_provider="openrouter")
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    wm = SharedWorkingMemory()
    ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: wm, "user_id": "user-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tools = {
            t.tool_name: t
            for t in build_ingestion_tools(store, original_url="", allow_url_tools=True, http_client=client, added_by_user_id="user-1")
        }
        await tools["download_and_preview_paper"]._tool_func(ctx, url="https://arxiv.org/pdf/2605.13426v1.pdf")
        saved = json.loads(await tools["save_paper"]._tool_func(ctx, title="Strategic PAC Learnability", summary="PAC."))
        paper_id = saved["paper_id"]
        assert download_calls == 1

        class _NeverCalledFactory(ModelProviderFactory):
            def build(self, *args: Any, **kwargs: Any) -> Any:
                raise AssertionError("LLM must not be invoked for already-ingested paper")

        for doi, uid in (("https://doi.org/10.1145/3589334.3645568", "user-2"), ("10.48550/arXiv.2605.13426", "user-3")):
            dedup = await run_paper_download_agent(
                settings=cfg,
                model_factory=_NeverCalledFactory(cfg),
                paper_store=store,
                doi=doi,
                user_id=uid,
                http_client=client,
            )
            assert dedup.status == "saved" and dedup.model_used == "dedup-skip" and dedup.saved_paper_ids == [paper_id]
        assert download_calls == 1

        meta = await store.aget_meta(paper_id)
        assert meta is not None and {"user-1", "user-2", "user-3"} <= set(meta.added_by_user_ids)


def test_agent_streaming_upload_emits_progress_and_multimodal_fallback_warning(tmp_path: Path) -> None:
    class _OutageEmbedder:
        dimensions = 128
        model_id = "google/gemini-embedding-2"
        last_cache_hit = False

        def __init__(self) -> None:
            self._hash = LocalHashEmbedder(dimensions=128)

        async def embed(self, text: str, purpose: str = "document") -> list[float]:
            return await self._hash.embed(text, purpose=purpose)  # type: ignore[arg-type]

        async def embed_batch(self, texts: list[str], *, purpose: str = "document") -> list[list[float]]:
            return [await self.embed(t, purpose=purpose) for t in texts]

        async def embed_multimodal(self, *, text: str | None = None, image_bytes: bytes | None = None, **_: Any) -> list[float]:
            if image_bytes is not None:
                raise StorageError('HTTP 503: {"error":{"message":"content safety screening is temporarily unavailable"}}')
            return await self.embed(text or "", purpose="document")

    store = create_local_dynamodb_paper_store(tmp_path, dimensions=128, embedder=_OutageEmbedder())
    traces = LocalTraceStore(tmp_path)
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False, embedding_provider="local")

    def responder(messages: Any, _tools: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if prompt.startswith("Evaluate this uploaded image") and "save_paper" not in results:
            return {"tool_calls": [{"name": "save_paper", "input": {"title": "DIAMOND", "summary": "Diffusion world model."}}]}
        return {"text": "Saved."}

    system = AgentSystemFactory(
        cfg, paper_store=store, trace_store=traces, model_factory=StubModelFactory(cfg, orchestrator_responder=responder)
    )
    client = TestClient(create_app(settings=cfg, paper_store=store, trace_store=traces, agent_system=system))

    with client.stream("POST", "/papers/upload/stream", files={"file": ("diamond.png", TINY_PNG_BYTES, "image/png")}) as res:
        assert res.status_code == 200
        events = parse_sse_events("".join(res.iter_text()))
    ev_types = [e["type"] for e in events]
    assert {"stage", "tool_start", "tool_end", "warning", "paper_saved"} <= set(ev_types)
    assert ev_types[-1] == "done" and events[-1]["status"] == "ingested" and len(events[-1]["warnings"]) >= 1

    with client.stream(
        "POST",
        "/invocations",
        json={
            "action": "ingest_upload",
            "stream": True,
            "filename": "diamond.png",
            "content_type": "image/png",
            "file_b64": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
        },
    ) as inv_res:
        assert inv_res.status_code == 200
        inv_events = parse_sse_events("".join(inv_res.iter_text()))
    assert inv_events[-1]["type"] == "done" and inv_events[-1]["status"] == "ingested"


def test_uncommitted_outcome_classification_separates_infra_errors_from_rejections() -> None:
    from app.agents.download_agent import _classify_download_status
    from app.agents.orchestrator import _classify_uncommitted_outcome, _had_save_paper_error

    # Exact wording from trace fe6c7aa32c2d: agent said "storage backend rejected the save"
    # after a StorageError HTTP 429 -> must be "failed", never "rejected".
    storage_msg = (
        "Verified as a complete research paper and attempted ingestion via `save_paper`, "
        "but the storage backend rejected the save: StorageError - Embedding request failed (HTTP 429): "
        "billing account exceeded its monthly spending cap."
    )
    assert _classify_uncommitted_outcome(storage_msg) == "failed"
    assert _classify_uncommitted_outcome("The save was rejected.", save_tool_failed=True) == "failed"
    assert _classify_download_status(storage_msg, []) == "failed"
    assert _classify_download_status("The paper was rejected.", [], save_tool_failed=True) == "failed"

    # Real content rejections and paywalls remain accurately classified.
    assert _classify_uncommitted_outcome("Rejected: this is a shopping page, not a research paper.") == "rejected"
    assert _classify_uncommitted_outcome("Article is behind a publisher paywall.") == "paywalled"
    assert _classify_download_status("This is not a research paper.", []) == "rejected"
    assert _classify_download_status("Requires institutional access / paywall.", []) == "paywalled"

    # _had_save_paper_error detects both metrics_summary error_count and WorkingMemory trace events.
    wm_clean = SharedWorkingMemory()
    assert _had_save_paper_error(wm_clean, {"tool_usage": {"save_paper": {"execution_stats": {"error_count": 0}}}}) is False
    assert _had_save_paper_error(wm_clean, {"tool_usage": {"save_paper": {"execution_stats": {"error_count": 1}}}}) is True

    wm_err = SharedWorkingMemory()
    wm_err.record_trace("paper_agent", "hook", "AfterToolCallEvent", tool_name="save_paper", status="error")
    assert _had_save_paper_error(wm_err, {}) is True


@pytest.mark.asyncio
async def test_download_and_preview_paper_stages_local_pdf_from_stash_and_rejects_escape(
    tmp_path: Path,
) -> None:
    cfg = Settings(enable_stash=False, stash_storage_prefix=str(tmp_path / "stash"))
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    workspace = prepare_stash_workspace(cfg, session_id="scihub-local")
    wm = SharedWorkingMemory()
    ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: wm, "user_id": "user-1"})

    try:
        pdf_bytes = build_multipage_pdf("Sci-Hub Retrieved Paper on Quantum Error Correction", num_pages=2)
        local_pdf = workspace.papers_dir / "scihub_qec.pdf"
        local_pdf.write_bytes(pdf_bytes)

        outside_pdf = tmp_path / "outside.pdf"
        outside_pdf.write_bytes(pdf_bytes)

        tools = {
            t.tool_name: t
            for t in build_ingestion_tools(
                store,
                original_url="https://publisher.example/paywalled/qec",
                allow_url_tools=True,
                added_by_user_id="user-1",
                stash_workspace=workspace,
                inline_pdf_preview=False,
            )
        }

        # Rejects paths outside the ephemeral Stash workspace
        escaped = await tools["download_and_preview_paper"]._tool_func(
            ctx, local_pdf_path=str(outside_pdf), title="Outside"
        )
        assert escaped["status"] == "error"
        assert "stash workspace" in escaped["content"][0]["text"].lower()

        # Stages a Sci-Hub-downloaded PDF inside Stash and saves it via save_paper
        preview = await tools["download_and_preview_paper"]._tool_func(
            ctx,
            local_pdf_path=str(local_pdf),
            title="Quantum Error Correction",
            doi="10.1038/s41586-024-00001-x",
        )
        assert preview["status"] == "success"
        preview_payload = json.loads(preview["content"][0]["text"])
        assert preview_payload["downloaded"] is True
        assert preview_payload["has_raw_pdf"] is True
        paper_key = preview_payload["paper_key"]

        saved = json.loads(
            await tools["save_paper"]._tool_func(
                ctx,
                paper_key=paper_key,
                title="Quantum Error Correction",
                summary="Retrieved via Sci-Hub fallback and staged cleanly.",
                doi="10.1038/s41586-024-00001-x",
            )
        )
        assert saved["saved"] is True
        stored_doc = await store.aget(saved["paper_id"])
        assert stored_doc is not None
        assert stored_doc.metadata.doi == "10.1038/s41586-024-00001-x"
    finally:
        await workspace.flush_and_cleanup()


@pytest.mark.asyncio
async def test_ingest_link_paywalled_paper_delegates_to_download_agent_when_scihub_mcp_enabled(
    tmp_path: Path,
) -> None:
    from app.agents.decisions import IngestionGateDecision

    pdf_bytes = build_multipage_pdf("Paywalled Paper Recovered via Fallback", num_pages=2)
    seen_prompts: list[str] = []

    class _PaywallGate:
        async def gate_ingestion(self, **_kwargs: Any) -> IngestionGateDecision:
            return IngestionGateDecision(
                verdict="reject_paywalled",
                is_research_paper_prob=0.95,
                is_research_paper_confidence=0.95,
                is_paywalled_prob=0.96,
                is_paywalled_confidence=0.96,
                prompt_injection_prob=0.01,
                prompt_injection_confidence=0.99,
                primary_field="cs_ai",
                reason="Paywall detected by gatekeeper.",
                latency_ms=50,
            )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "publisher.example/locked" in url:
            return httpx.Response(
                200,
                text=(
                    "<html><head><title>Locked Study</title>"
                    "<meta name='citation_doi' content='10.1038/locked123'></head>"
                    "<body>Subscribe to read this article. Institutional access required.</body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        if "scihub.mirror.example/locked123.pdf" in url:
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    def download_responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        blob = str(messages)
        seen_prompts.append(blob)
        if '"saved": true' in blob:
            return {"text": "Saved via Sci-Hub fallback."}
        if '"downloaded": true' in blob:
            return {
                "tool_calls": [
                    {
                        "name": "save_paper",
                        "input": {"title": "Locked Study", "summary": "Recovered via Sci-Hub fallback."},
                    }
                ]
            }
        return {
            "tool_calls": [
                {
                    "name": "download_and_preview_paper",
                    "input": {
                        "url": "https://scihub.mirror.example/locked123.pdf",
                        "title": "Locked Study",
                        "doi": "10.1038/locked123",
                    },
                }
            ]
        }

    class _DummyMCP:
        """Minimal ToolProvider stub standing in for an enabled Sci-Hub MCP client."""

        def add_consumer(self, _consumer_id: Any) -> None:
            return None

        def remove_consumer(self, _consumer_id: Any, **_kwargs: Any) -> None:
            return None

        async def load_tools(self, **_kwargs: Any) -> list[Any]:
            return []

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=True,
        enable_download_agent=True,
        download_agent_provider="default",
        enable_paper_search_mcp=False,
        enable_scihub_mcp=True,
    )
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=download_responder),
        decision_service=_PaywallGate(),  # type: ignore[arg-type]
        paper_search_mcp_client=None,
        scihub_mcp_client=_DummyMCP(),  # type: ignore[arg-type]
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await system.ingest_link(
            "https://publisher.example/locked",
            user_id="user-1",
            http_client=client,
        )

    assert result.status == "ingested"
    assert result.paper is not None
    assert any("behind a paywall or not accessible" in p.lower() for p in seen_prompts)



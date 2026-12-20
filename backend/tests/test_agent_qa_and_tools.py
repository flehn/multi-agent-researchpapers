"""End-to-end tests for the unified Paper Agent: Q&A, structured answers, visuals, search refinement, and MCP."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pymupdf
import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.agents.tool_names import (
    RESERVED_EXTERNAL_TOOL_NAMES,
    SEARCH_PAPERS_TOOL,
    assert_unique_tool_names,
    tool_name_of,
)
from app.agents.tools import build_paper_search_tools
from app.config import Settings
from app.main import create_app
from conftest import (
    StubModelFactory,
    build_minimal_pdf,
    extract_paper_id_from_search_result,
    latest_turn_prompt_and_results,
    parse_sse_events,
)
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.models import PaperAnalysis, StructuredAnswer
from paper_core.parser import parse_paper_bytes
from paper_core.traces import LocalTraceStore
from strands import tool
from strands.tools.mcp import MCPClient


async def _save_text(store: Any, text: str, title: str) -> str:
    doc = parse_paper_bytes(text.encode("utf-8"), filename=f"{title}.txt")
    doc.metadata.title = title
    await store.asave(doc)
    return doc.metadata.paper_id


def _single_agent_responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
    prompt, results = latest_turn_prompt_and_results(messages)
    tool_names = {spec["name"] for spec in tool_specs}

    if prompt.startswith("Evaluate and ingest this URL"):
        if "inspect_webpage" not in results:
            url = prompt.split("paper: ", 1)[1].splitlines()[0].strip()
            return {"tool_calls": [{"name": "inspect_webpage", "input": {"url": url}}]}

        info = json.loads(results["inspect_webpage"][-1])
        if "sneakers" in (info.get("text_preview") or "").lower():
            return {"text": "Rejected: this URL is a shopping page, not a research paper."}
        if info.get("paywall_detected"):
            if "lookup_open_access_pdf" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "lookup_open_access_pdf",
                            "input": {"query": info.get("title") or "", "doi": info.get("doi") or ""},
                        }
                    ]
                }
            return {"text": "Paper is behind a paywall and no open-access PDF was found."}
        if "download_and_preview_paper" not in results and info.get("pdf_candidates"):
            return {"tool_calls": [{"name": "download_and_preview_paper", "input": {"url": info["pdf_candidates"][0]}}]}
        if "download_and_preview_paper" in results and "save_paper" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "save_paper",
                        "input": {
                            "title": "FlashAttention Paper",
                            "authors": ["Tri Dao"],
                            "summary": "IO-aware exact attention using SRAM tiling.",
                            "key_findings": ["Avoids materializing N x N matrix in HBM."],
                            "topics": ["attention", "GPU", "SRAM"],
                            "sections": ["Introduction", "Algorithm"],
                        },
                    }
                ]
            }
        return {"text": "Verified research paper and saved."}

    if prompt.startswith("Evaluate this uploaded"):
        if "save_paper" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "save_paper",
                        "input": {
                            "title": "Uploaded Attention Note",
                            "summary": "Notes on attention scaling.",
                            "topics": ["attention"],
                        },
                    }
                ]
            }
        return {"text": "Uploaded paper verified and saved."}

    # Direct Q&A uses search_papers + read_paper + download delegation tools (never direct download_and_preview_paper/save_paper)
    assert {"search_papers", "read_paper", "web_fetch", "acquire_paper", "enqueue_paper_downloads"} <= tool_names
    assert not (
        {
            "list_papers",
            "get_paper_overview",
            "read_paper_pages",
            "grep_paper",
            "download_and_preview_paper",
            "inspect_webpage",
            "lookup_open_access_pdf",
            "save_paper",
        }
        & tool_names
    )
    if "search_papers" not in results:
        return {"tool_calls": [{"name": "search_papers", "input": {"query": "FlashAttention SRAM tiling"}}]}
    pid = extract_paper_id_from_search_result(results["search_papers"][-1])
    if "read_paper" not in results:
        return {"tool_calls": [{"name": "read_paper", "input": {"paper_id": pid}}]}

    has_pdf_doc = any(
        isinstance(item, dict)
        and "document" in item
        and item["document"].get("format") == "pdf"
        and item["document"].get("source", {}).get("bytes", b"").startswith(b"%PDF")
        for msg in messages
        for block in msg.get("content", [])
        if isinstance(block, dict) and "toolResult" in block
        for item in block["toolResult"].get("content", [])
    )
    assert has_pdf_doc, "Expected raw PDF bytes document block in read_paper toolResult"
    meta_payload = json.loads(results["read_paper"][-1])
    return {"text": f"[Answer] Read raw PDF '{meta_payload['title']}' ({meta_payload['bytes']} bytes) via VLM."}


def test_single_agent_ingestion_and_paper_qa(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), model_provider="gemini")
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=_single_agent_responder),
    )

    sample_pdf = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n" + build_minimal_pdf("FlashAttention uses SRAM tiling.")[9:]

    def link_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://venue.example/paper/flash":
            return httpx.Response(
                200,
                content=(
                    b'<html><head><title>FlashAttention</title><meta name="citation_pdf_url" '
                    b'content="/pdfs/flash.pdf" /></head><body>Landing page</body></html>'
                ),
                headers={"content-type": "text/html"},
            )
        if url == "https://venue.example/pdfs/flash.pdf":
            return httpx.Response(200, content=sample_pdf, headers={"content-type": "application/pdf"})
        if url == "https://shop.example/shoes":
            return httpx.Response(200, content=b"<html><body>Best sneakers on sale!</body></html>", headers={"content-type": "text/html"})
        if url == "https://publisher.example/locked":
            return httpx.Response(200, content=b"<html><body>Subscribe to read.</body></html>", headers={"content-type": "text/html"})
        return httpx.Response(404)

    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=trace_store,
        agent_system=system,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(link_handler)),
    )
    client = TestClient(app)

    assert client.post("/papers/link", json={"url": "https://shop.example/shoes"}).status_code == 422
    assert client.post("/papers/link", json={"url": "https://publisher.example/locked"}).status_code == 422
    assert store.list_papers() == []

    valid = client.post("/papers/link", json={"url": "https://venue.example/paper/flash"})
    assert valid.status_code == 200
    meta = valid.json()
    assert meta["status"] == "processed" and meta["has_raw_pdf"] is True and meta["title"] == "FlashAttention Paper"
    paper_id = meta["paper_id"]

    upload = client.post(
        "/papers/upload",
        files={"file": ("note.md", b"# Attention\n\nScaling laws for attention.", "text/markdown")},
    )
    assert upload.status_code == 200 and len(store.list_papers()) == 2

    res = client.post(
        "/invocations",
        json={"prompt": "How does FlashAttention reduce HBM?", "session_id": "sess-binary-pdf", "paper_ids": [paper_id]},
    )
    assert res.status_code == 200 and "raw PDF" in res.json()["response"]
    assert "traces" not in res.json()["metrics"]

    # Follow-up turn reloads session snapshot containing binary PDF bytes cleanly
    res2 = client.post(
        "/invocations",
        json={"prompt": "Follow up on SRAM tiling.", "session_id": "sess-binary-pdf", "paper_ids": [paper_id]},
    )
    assert res2.status_code == 200 and "[Answer]" in res2.json()["response"]

    traces = client.get("/traces").json()
    assert len(traces) == 6 and {"ok", "rejected", "paywalled"} <= {t["status"] for t in traces}
    assert client.delete(f"/papers/{paper_id}").status_code == 200


def test_structured_ui_answer_paper_endpoints_and_sse_streaming(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path))
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    def responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if prompt.startswith("Evaluate this uploaded"):
            if "save_paper" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "save_paper",
                            "input": {
                                "title": "Sleep and Memory Consolidation",
                                "authors": ["A. Researcher"],
                                "summary": "Tested whether sleep improves word recall.",
                                "key_findings": ["Sleep group recalled 22% more words."],
                                "topics": ["sleep", "memory"],
                                "study_type": "Randomized Controlled Trial",
                                "sample_size": "180 healthy adults",
                                "limitations": ["Only tested young adults over 24 hours."],
                            },
                        }
                    ]
                }
            return {"text": "Saved study."}

        assert "present_answer" in {s["name"] for s in tool_specs}
        if "search_papers" not in results:
            return {"tool_calls": [{"name": "search_papers", "input": {"query": "sleep memory"}}]}
        pid = extract_paper_id_from_search_result(results["search_papers"][-1])
        if "read_paper" not in results:
            return {"tool_calls": [{"name": "read_paper", "input": {"paper_id": pid}}]}
        if "present_answer" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "present_answer",
                        "input": {
                            "short_answer": "Yes — sleep helps lock in new memories.",
                            "confidence_level": "Strong",
                            "confidence_summary": "Backed by an RCT.",
                            "simple_explanation": [{"title": "Replay", "explanation": "Your brain replays memories."}],
                            "everyday_analogy": "Clicking Save on a document.",
                            "key_takeaways": ["22% better recall."],
                            "glossary": [{"term": "RCT", "plain_meaning": "Fair random-group experiment."}],
                            "paper_evaluations": [
                                {
                                    "paper_id": pid,
                                    "paper_title": "Sleep and Memory Consolidation",
                                    "authors_or_year": "Researcher",
                                    "relevance_stance": "supports",
                                    "evidence_rating": 4,
                                    "evidence_rating_label": "Strong Causal Experiment",
                                    "study_design": "RCT",
                                    "study_design_label": "Randomized Controlled Trial",
                                    "proves_causation": True,
                                    "sample_size": "180 healthy adults",
                                    "sample_adequacy": "moderate",
                                    "sample_adequacy_note": "Adequate short-term sample.",
                                    "main_approach": "Randomly assigned to sleep vs awake.",
                                    "main_findings": ["22% more words recalled."],
                                    "limitations": ["Only young adults.", "24-hour window."],
                                    "rating_rationale": "Causal RCT with short timeframe.",
                                    "citation_pages": ["p. 1"],
                                }
                            ],
                            "follow_up_questions": ["Does a nap help too?"],
                        },
                    }
                ]
            }
        return {"text": "Yes — sleep helps lock in new memories."}

    system = AgentSystemFactory(
        cfg, paper_store=store, trace_store=trace_store, model_factory=StubModelFactory(cfg, orchestrator_responder=responder)
    )
    client = TestClient(create_app(settings=cfg, paper_store=store, trace_store=trace_store, agent_system=system))

    upload = client.post(
        "/papers/upload",
        files={"file": ("sleep_rct.txt", b"Randomized trial of 180 adults showing 22% better word recall after sleep.", "text/plain")},
    )
    assert upload.status_code == 200
    pid = upload.json()["paper_id"]
    assert upload.json()["analysis"]["study_type"] == "Randomized Controlled Trial"

    ask = client.post("/invocations", json={"prompt": "Does sleep help memory?", "session_id": "sess-ui"})
    assert ask.status_code == 200
    sa = ask.json()["structured_answer"]
    assert sa["confidence_level"] == "strong"
    assert sa["paper_evaluations"][0]["study_design"] == "causal_experiment"
    assert sa["paper_evaluations"][0]["proves_causation"] is True

    # Paper search, document view, and inline raw file serving
    assert client.get("/papers/search", params={"q": "22% better word recall"}).json()[0]["paper"]["paper_id"] == pid
    assert "22% better word recall" in client.get(f"/papers/{pid}/document").json()["full_text"]
    file_res = client.get(f"/papers/{pid}/file")
    assert file_res.status_code == 200 and "inline;" in file_res.headers.get("content-disposition", "")

    # SSE streaming (/invocations/stream and /invocations with stream=True)
    for endpoint, req_body in (
        ("/invocations/stream", {"prompt": "Does sleep help?", "session_id": "sess-sse-1"}),
        ("/invocations", {"prompt": "Does sleep help?", "session_id": "sess-sse-2", "stream": True}),
    ):
        with client.stream("POST", endpoint, json=req_body) as s:
            assert s.status_code == 200 and "text/event-stream" in s.headers.get("content-type", "")
            events = parse_sse_events("".join(s.iter_text()))
        types = [e["type"] for e in events]
        assert {"status", "thinking", "tool_start", "tool_end", "structured_answer", "text_delta"} <= set(types)
        assert types[-1] == "done" and events[-1]["structured_answer"]["confidence_level"] == "strong"


def test_agent_returns_embedded_figures_and_sandbox_plots_in_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 140), False)
    pix.clear_with(210)
    png_bytes = pix.tobytes("png")

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(80, 100, 380, 280), stream=png_bytes)
    page.insert_text((80, 310), "Figure 1: Latency scaling curve.", fontsize=10)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    store = create_local_dynamodb_paper_store(tmp_path, dimensions=128)
    doc = parse_paper_bytes(pdf_bytes, filename="charts.pdf", content_type="application/pdf")
    doc.metadata.analysis = PaperAnalysis(title="Scaling Benchmarks", summary="Shows latency scaling.")
    doc.metadata.status = "processed"
    saved = store.save(doc, raw_bytes=pdf_bytes, raw_filename="charts.pdf")
    first_asset = saved.visual_assets[0]

    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    factory = AgentSystemFactory(cfg, paper_store=store)

    fake_sandbox = SimpleNamespace(collected_output_files=[SimpleNamespace(name="latency_plot.png", content=png_bytes)])
    monkeypatch.setattr(factory, "_resolve_sandbox", lambda _sid: fake_sandbox)

    class FakeAgent:
        def __init__(self, *, working_memory: Any, **_: Any) -> None:
            self.wm = working_memory

        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            self.wm.put("seen_paper_ids", [saved.metadata.paper_id], author="memory_manager")
            self.wm.put(
                "structured_answer",
                StructuredAnswer(
                    short_answer="Figure 1 shows sub-45ms latency.",
                    confidence_level="strong",
                    confidence_summary="Direct curve in Figure 1.",
                    caveats=["Measured on a single synthetic benchmark."],
                    paper_evaluations=[
                        {
                            "paper_id": saved.metadata.paper_id,
                            "paper_title": saved.metadata.title,
                        }
                    ],
                    visuals=[
                        {
                            "paper_id": saved.metadata.paper_id,
                            "paper_title": saved.metadata.title,
                            "asset_id": first_asset.asset_id,
                            "page_number": first_asset.page_number,
                            "caption": first_asset.caption,
                            "kind": first_asset.kind,
                            "image_url": f"/api/papers/{saved.metadata.paper_id}/visuals/{first_asset.asset_id}",
                            "relevance_note": "Explicitly curated Figure 1",
                        }
                    ],
                ).model_dump(),
                author="present_answer",
            )
            return SimpleNamespace(stop_reason="end_turn", metrics=None, __str__=lambda self: "Figure 1 shows sub-45ms.")

    monkeypatch.setattr(factory, "_build_paper_agent", lambda **kw: FakeAgent(working_memory=kw["working_memory"]))
    client = TestClient(create_app(settings=cfg, paper_store=store, agent_system=factory))
    body = client.post("/invocations", json={"prompt": "Show Figure 1"}).json()

    assert len(body["visuals"]) == 2 and len(body["structured_answer"]["visuals"]) == 2
    assert {first_asset.kind, "generated_plot"} == {v["kind"] for v in body["visuals"]}
    assert body["structured_answer"]["caveats"] == ["Measured on a single synthetic benchmark."]
    plot = next(v for v in body["visuals"] if v["kind"] == "generated_plot")
    assert plot["image_data_url"].startswith("data:image/png;base64,")


def test_stray_matched_visuals_and_wrong_paper_citations_are_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 140), False)
    pix.clear_with(180)
    png_bytes = pix.tobytes("png")

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(80, 100, 380, 280), stream=png_bytes)
    page.insert_text((80, 310), "Figure 1: Unrelated mouse maze chart.", fontsize=10)
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    store = create_local_dynamodb_paper_store(tmp_path, dimensions=128)
    cited_doc = parse_paper_bytes(
        b"Magnesium L-threonate improved sleep quality in 100 adults.",
        filename="sleep.txt",
        content_type="text/plain",
        title_override="Magnesium Sleep Study",
    )
    cited_doc.metadata.status = "processed"
    cited_saved = store.save(cited_doc)

    unrelated_doc = parse_paper_bytes(pdf_bytes, filename="mice.pdf", content_type="application/pdf")
    unrelated_doc.metadata.analysis = PaperAnalysis(title="Mouse Maze Study", summary="Unrelated study.")
    unrelated_doc.metadata.title = "Mouse Maze Study"
    unrelated_doc.metadata.status = "processed"
    unrelated_saved = store.save(unrelated_doc, raw_bytes=pdf_bytes, raw_filename="mice.pdf")
    unrelated_asset = unrelated_saved.visual_assets[0]

    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    factory = AgentSystemFactory(cfg, paper_store=store)

    class FakeAgent:
        def __init__(self, *, working_memory: Any, **_: Any) -> None:
            self.wm = working_memory

        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            # Only cited_saved was seen/retrieved this turn; unrelated_saved leaked via matched_visuals
            self.wm.put("seen_paper_ids", [cited_saved.metadata.paper_id], author="memory_manager")
            self.wm.put("read_paper_ids", [cited_saved.metadata.paper_id, unrelated_saved.metadata.paper_id], author="read_paper")
            self.wm.put(
                "matched_visuals",
                [
                    {
                        "paper_id": unrelated_saved.metadata.paper_id,
                        "paper_title": unrelated_saved.metadata.title,
                        "asset_id": unrelated_asset.asset_id,
                        "page_number": 1,
                        "caption": "Figure 1: Unrelated mouse maze chart.",
                        "kind": unrelated_asset.kind,
                        "image_url": f"/api/papers/{unrelated_saved.metadata.paper_id}/visuals/{unrelated_asset.asset_id}",
                    }
                ],
                author="memory_manager",
            )
            self.wm.put(
                "viewed_visuals",
                [
                    {
                        "paper_id": unrelated_saved.metadata.paper_id,
                        "paper_title": unrelated_saved.metadata.title,
                        "asset_id": unrelated_asset.asset_id,
                        "page_number": 1,
                        "caption": "Figure 1: Unrelated mouse maze chart.",
                        "kind": unrelated_asset.kind,
                        "image_url": f"/api/papers/{unrelated_saved.metadata.paper_id}/visuals/{unrelated_asset.asset_id}",
                    }
                ],
                author="read_paper",
            )
            self.wm.put(
                "structured_answer",
                StructuredAnswer(
                    short_answer="Magnesium L-threonate showed modest sleep gains.",
                    confidence_level="preliminary",
                    confidence_summary="Single small study.",
                    caveats=["Small sample of 100 adults; needs replication."],
                    paper_evaluations=[
                        # Valid paper_id with wrong/mismatched title -> should be canonicalized
                        {
                            "paper_id": cited_saved.metadata.paper_id,
                            "paper_title": "Wrong Hallucinated Title",
                        },
                        # Hallucinated paper_id not in store -> should be dropped
                        {
                            "paper_id": "nonexistent-paper-999",
                            "paper_title": "Fabricated Paper",
                        },
                    ],
                    # Stray visual pointing to uncited paper -> should be dropped
                    visuals=[
                        {
                            "paper_id": unrelated_saved.metadata.paper_id,
                            "paper_title": unrelated_saved.metadata.title,
                            "asset_id": unrelated_asset.asset_id,
                            "page_number": 1,
                            "caption": "Unrelated chart",
                            "kind": unrelated_asset.kind,
                            "image_url": f"/api/papers/{unrelated_saved.metadata.paper_id}/visuals/{unrelated_asset.asset_id}",
                        }
                    ],
                ).model_dump(),
                author="present_answer",
            )
            return SimpleNamespace(stop_reason="end_turn", metrics=None, __str__=lambda self: "Summary.")

    monkeypatch.setattr(factory, "_build_paper_agent", lambda **kw: FakeAgent(working_memory=kw["working_memory"]))
    client = TestClient(create_app(settings=cfg, paper_store=store, agent_system=factory))
    body = client.post("/invocations", json={"prompt": "Does magnesium help sleep?"}).json()

    sa = body["structured_answer"]
    assert body["visuals"] == []
    assert sa["visuals"] == []
    assert len(sa["paper_evaluations"]) == 1
    assert sa["paper_evaluations"][0]["paper_id"] == cited_saved.metadata.paper_id
    assert sa["paper_evaluations"][0]["paper_title"] == "Magnesium Sleep Study"
    # Discarded read_paper_ids should not leak into sources when structured_answer is present
    assert [s["paper_id"] for s in body["sources"]] == [cited_saved.metadata.paper_id]


@pytest.mark.asyncio
async def test_search_papers_refinement_scope_budget_and_tool_name_guards(tmp_path: Path) -> None:
    from evals.harnesses.in_memory_qdrant import InMemoryQdrantHybridEngine

    store = create_local_dynamodb_paper_store(tmp_path, search_engine=InMemoryQdrantHybridEngine())
    brca = await _save_text(store, "BRCA1 germline variants predict PARP inhibitor response.", "BRCA1 Study")
    sleep = await _save_text(store, "Sleep consolidation improves declarative memory recall.", "Sleep Study")
    nap = await _save_text(store, "Short daytime naps also improve memory consolidation.", "Nap Study")

    (search,) = build_paper_search_tools(store, max_searches=4)
    assert tool_name_of(search) == SEARCH_PAPERS_TOOL
    ctx = SimpleNamespace(invocation_state={})

    async def _call(tool_fn: Any, **kwargs: Any) -> dict[str, Any]:
        return json.loads((await tool_fn(ctx, **kwargs))["content"][0]["text"])

    first = await _call(search, query="sleep memory consolidation", max_results=5)
    assert first["attempt"] == 1 and sleep in {p["paper_id"] for p in first["papers"]}

    second = await _call(search, query="nap memory consolidation", exclude_paper_ids=[sleep])
    assert sleep not in {p["paper_id"] for p in second["papers"]} and nap in {p["paper_id"] for p in second["papers"]}

    third = await _call(search, query="BRCA1 PARP", mode="keyword")
    assert third["results"][0]["paper_id"] == brca and third["results"][0]["found_by"] == ["bm25"]

    dup = await _call(search, query="  BRCA1   PARP ", mode="keyword")
    assert dup["results"] == [] and "already ran" in dup["note"]

    exhausted = await _call(search, query="anything else")
    assert exhausted["results"] == [] and "budget" in exhausted["note"].lower()

    # UI scope enforcement
    (scoped_search,) = build_paper_search_tools(store, allowed_paper_ids=[sleep])
    scoped_out = await _call(scoped_search, query="BRCA1 PARP inhibitor", mode="hybrid")
    assert all(p["paper_id"] == sleep for p in scoped_out["papers"])

    # Tool-name collision guard against Stash reserved names and duplicates
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    system = AgentSystemFactory(cfg, paper_store=store, model_factory=StubModelFactory(cfg))
    qa_tools = system._build_qa_tools(paper_ids=None, http_client=None, active_sandbox=None)
    assert list(store.build_memory_manager().tools) == []
    names = assert_unique_tool_names(qa_tools)
    assert names.count(SEARCH_PAPERS_TOOL) == 1 and not (set(names) & RESERVED_EXTERNAL_TOOL_NAMES)

    @tool(name="search")
    def stash_search(query: str) -> str:
        """Stash search stub."""
        return query

    @tool(name=SEARCH_PAPERS_TOOL)
    def shadow(query: str) -> str:
        """Duplicate stub."""
        return query

    assert_unique_tool_names(qa_tools, external_tools=[stash_search])
    with pytest.raises(ValueError, match="Duplicate"):
        assert_unique_tool_names(qa_tools, external_tools=[shadow])
    with pytest.raises(ValueError, match="reserved"):
        assert_unique_tool_names([*qa_tools, stash_search])


@pytest.mark.asyncio
async def test_agent_reruns_search_with_refined_query(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    store = create_local_dynamodb_paper_store(tmp_path)
    brca_id = await _save_text(store, "BRCA1 germline variants predict PARP inhibitor response.", "BRCA1 Study")
    await _save_text(store, "Sleep consolidation improves declarative memory recall.", "Sleep Study")
    seen: dict[str, Any] = {}

    def responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        seen["tool_names"] = [s["name"] for s in tool_specs]
        runs = results.get(SEARCH_PAPERS_TOOL, [])
        if len(runs) == 0:
            return {"tool_calls": [{"name": SEARCH_PAPERS_TOOL, "input": {"query": "cancer drug genes"}}]}
        if len(runs) == 1:
            return {"tool_calls": [{"name": SEARCH_PAPERS_TOOL, "input": {"query": "BRCA1 PARP inhibitor", "mode": "keyword"}}]}
        seen["second"] = json.loads(runs[-1])
        return {"text": "Found BRCA1 study."}

    system = AgentSystemFactory(cfg, paper_store=store, model_factory=StubModelFactory(cfg, orchestrator_responder=responder))
    await system.invoke("Which genes predict cancer drug response?", user_id="u1", session_id="s1")

    assert seen["tool_names"].count(SEARCH_PAPERS_TOOL) == 1
    assert seen["second"]["attempt"] == 2 and seen["second"]["results"][0]["paper_id"] == brca_id


@pytest.mark.asyncio
async def test_paper_search_mcp_attaches_prefixed_filtered_tools_without_scihub(tmp_path: Path) -> None:
    """Single focused integration check for openags/paper-search-mcp stdio server & tool filtering."""
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    seen_tool_names: list[str] = []

    def responder(_messages: Any, specs: list[Any], _sys: str) -> dict[str, Any]:
        seen_tool_names.extend(str(s.get("name") or "") for s in specs)
        return {"text": "Found papers."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=True,
    )
    factory = AgentSystemFactory(
        cfg, paper_store=store, model_factory=StubModelFactory(cfg, orchestrator_responder=responder)
    )
    try:
        qa_tools = factory._build_qa_tools(paper_ids=None, http_client=None, active_sandbox=None)
        assert any(isinstance(t, MCPClient) for t in qa_tools)
        assert_unique_tool_names(qa_tools)

        out = await factory.invoke("Find arXiv papers on quantization", user_id="u1", session_id="s1")
        assert out.answer == "Found papers."
        assert SEARCH_PAPERS_TOOL in seen_tool_names
        assert {"paper_search_search_papers", "paper_search_search_arxiv", "paper_search_search_pubmed"} <= set(seen_tool_names)
        assert not any(n.startswith("paper_search_download_") for n in seen_tool_names)
        assert "paper_search_download_scihub" not in seen_tool_names
    finally:
        mcp = factory._paper_search_mcp_client
        if mcp is not None and callable(getattr(mcp, "remove_consumer", None)):
            mcp.remove_consumer("paper_qa_factory_keepalive")


@pytest.mark.asyncio
async def test_scihub_mcp_attaches_to_download_agent_with_paywall_fallback_descriptions(
    tmp_path: Path,
) -> None:
    """Integration check for flehn/sci-hub-mcp-server stdio tools, fallback descriptions, and registry."""
    from app.agents.download_agent import run_paper_download_agent
    from app.agents.mcp import create_scihub_mcp_client

    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    seen_specs: dict[str, str] = {}

    def responder(_messages: Any, specs: list[Any], _sys: str) -> dict[str, Any]:
        for spec in specs:
            name = str(spec.get("name") or "")
            if name:
                seen_specs[name] = str(spec.get("description") or "")
        return {"text": "Paper is behind a paywall and not available on Sci-Hub."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        enable_scihub_mcp=True,
        download_agent_provider="default",
    )
    scihub_mcp = create_scihub_mcp_client(cfg)
    assert scihub_mcp is not None
    try:
        outcome = await run_paper_download_agent(
            settings=cfg,
            model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
            paper_store=store,
            url="https://publisher.example/paywalled/nature09492",
            title="Paywalled Paper",
            doi="10.1038/nature09492",
            scihub_mcp_client=scihub_mcp,
        )
        assert outcome.status == "paywalled"

        expected_scihub_tools = {
            "scihub_search_scihub_by_doi",
            "scihub_search_scihub_by_title",
            "scihub_search_scihub_by_keyword",
            "scihub_download_scihub_pdf",
            "scihub_get_paper_metadata",
        }
        assert expected_scihub_tools <= set(seen_specs.keys())
        for tool_name in expected_scihub_tools:
            desc_lower = seen_specs[tool_name].lower()
            assert "paywall" in desc_lower, f"Missing paywall guidance on {tool_name}: {seen_specs[tool_name]}"
            assert "not accessible" in desc_lower, f"Missing inaccessible guidance on {tool_name}: {seen_specs[tool_name]}"

        # Verify Agents Overview registry reports Sci-Hub MCP tools on paper_download_agent & paper_agent.
        factory = AgentSystemFactory(
            cfg,
            paper_store=store,
            model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
            paper_search_mcp_client=None,
            scihub_mcp_client=scihub_mcp,
        )
        try:
            overview = factory.get_agents_overview()
            agents_by_id = {a.agent_id: a for a in overview.agents}
            dl_tools = {t.name: t for t in agents_by_id["paper_download_agent"].tools}
            assert expected_scihub_tools <= set(dl_tools.keys())
            assert dl_tools["scihub_search_scihub_by_doi"].enabled is True
            assert dl_tools["scihub_search_scihub_by_doi"].source == "flehn/sci-hub-mcp-server"
            assert "paywall" in dl_tools["scihub_search_scihub_by_doi"].description.lower()
            assert "not accessible" in dl_tools["scihub_search_scihub_by_doi"].description.lower()
        finally:
            if callable(getattr(scihub_mcp, "remove_consumer", None)):
                scihub_mcp.remove_consumer("paper_qa_factory_keepalive")
    finally:
        if callable(getattr(scihub_mcp, "stop", None)):
            scihub_mcp.stop(None, None, None)


def test_scihub_search_mirror_failover_html_extraction_and_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify active mirror failover, modern HTML PDF extraction, live not-found handling, and PDF download."""
    from types import SimpleNamespace

    from app.mcp_servers.scihub import sci_hub_search as sh

    monkeypatch.setattr(sh, "_LAST_WORKING_MIRROR", None)
    monkeypatch.setenv("SCIHUB_MIRRORS", "sci-hub.se, https://sci-hub.st/")
    assert sh.get_scihub_mirrors() == ["https://sci-hub.se", "https://sci-hub.st"]

    # 1. HTML extraction across <embed>, <iframe>, <object>, <button onclick>, and <a href>
    assert (
        sh.extract_pdf_url_from_html(
            '<embed type="application/pdf" src="//moscow.sci-hub.se/1234/paper.pdf#view=FitH">',
            "https://sci-hub.se/10.1038/nature09492",
        )
        == "https://moscow.sci-hub.se/1234/paper.pdf"
    )
    assert (
        sh.extract_pdf_url_from_html(
            '<iframe id="pdf" src="/downloads/2020/study.pdf#navpanes=0"></iframe>',
            "https://sci-hub.st/10.1000/xyz",
        )
        == "https://sci-hub.st/downloads/2020/study.pdf"
    )
    assert (
        sh.extract_pdf_url_from_html(
            '<button onclick="location.href=\'/downloads/btn_paper.pdf?download=true\'">save</button>',
            "https://sci-hub.ru/10.1000/abc",
        )
        == "https://sci-hub.ru/downloads/btn_paper.pdf?download=true"
    )

    # 2. Mirror failover: first mirror times out, second returns CAPTCHA, third returns <embed> PDF
    pdf_bytes = build_minimal_pdf("Sci-Hub Modern Mirror PDF")
    calls: list[str] = []

    class _FakeSession:
        def get(self, url: str, **_kwargs: Any) -> Any:
            calls.append(url)
            if "dead.example" in url:
                raise ConnectionError("connect timeout")
            if "captcha.example" in url:
                return SimpleNamespace(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "text/html"},
                    content=b"<form id='captcha'>Please solve captcha</form>",
                    text="<form id='captcha'>Please solve captcha</form>",
                    raise_for_status=lambda: None,
                )
            if "live.example/10.1038/nature09492" in url:
                html = (
                    "<html><head><title>Sci-Hub | Breakthrough Paper</title></head>"
                    "<body><div id='citation'>Doe, J. (2010). Breakthrough Paper.</div>"
                    "<embed type='application/pdf' src='/downloads/nature09492.pdf#view=FitH'></body></html>"
                )
                return SimpleNamespace(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "text/html"},
                    content=html.encode(),
                    text=html,
                    raise_for_status=lambda: None,
                )
            if "live.example/downloads/nature09492.pdf" in url:
                return SimpleNamespace(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/pdf"},
                    content=pdf_bytes,
                    text="",
                    raise_for_status=lambda: None,
                )
            if "loop.example/10.1037/emo0001769" in url:
                return SimpleNamespace(
                    status_code=302,
                    url=url,
                    headers={"Location": url, "Content-Type": "text/html"},
                    content=b"",
                    text="",
                    raise_for_status=lambda: None,
                )
            if "live.example/10.1037/emo0001769" in url:
                html = "<html><body>Unfortunately, Sci-Hub doesn't have the requested document</body></html>"
                return SimpleNamespace(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "text/html"},
                    content=html.encode(),
                    text=html,
                    raise_for_status=lambda: None,
                )
            raise AssertionError(f"Unexpected URL: {url}")

        def close(self) -> None:
            return None

    # Default mirror list puts verified PDF-serving mirrors first.
    assert sh.DEFAULT_SCIHUB_MIRRORS[:2] == ("https://sci-hub.ren", "https://sci-hub.al")

    fake_sess = _FakeSession()
    res = sh.search_paper_by_doi(
        "https://doi.org/10.1038/nature09492",
        session=fake_sess,  # type: ignore[arg-type]
        mirrors=["https://dead.example", "https://captcha.example", "https://live.example"],
    )
    assert res["status"] == "success"
    assert res["pdf_url"] == "https://live.example/downloads/nature09492.pdf"
    assert res["title"] == "Breakthrough Paper"
    assert res["author"] == "Doe, J."
    assert res["year"] == "2010"

    # 3. Direct PDF download verifies PDF bytes and writes file
    out_pdf = tmp_path / "downloaded.pdf"
    assert sh.download_paper(res["pdf_url"], str(out_pdf), session=fake_sess) is True  # type: ignore[arg-type]
    assert out_pdf.read_bytes().startswith(b"%PDF")

    # 4. Live mirror not-found returns clear archive message and stops immediately
    nf = sh.search_paper_by_doi(
        "10.1037/emo0001769",
        session=fake_sess,  # type: ignore[arg-type]
        mirrors=["https://live.example", "https://dead.example"],
    )
    assert nf["status"] == "not_found"
    assert "not indexed in sci-hub's archive" in nf["error"].lower()
    assert nf["checked_mirrors"] == ["https://live.example"]

    # 5. 302 self-redirect loop fails fast on hop 1 without looping 30 times
    calls_before = len(calls)
    loop_nf = sh.search_paper_by_doi(
        "10.1037/emo0001769",
        session=fake_sess,  # type: ignore[arg-type]
        mirrors=["https://loop.example", "https://dead.example"],
    )
    assert loop_nf["status"] == "not_found"
    assert "redirect loop" in loop_nf["error"].lower()
    assert len(calls) - calls_before == 1


def test_scihub_search_by_title_rejects_unrelated_crossref_match() -> None:
    """CrossRef fuzzy title lookups must reject unrelated papers instead of querying Sci-Hub."""
    from types import SimpleNamespace

    from app.mcp_servers.scihub import sci_hub_search as sh

    mirror_calls: list[str] = []

    class _FakeCrossRefSession:
        def get(self, url: str, **_kwargs: Any) -> Any:
            if "api.crossref.org" in url:
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "message": {
                            "items": [
                                {
                                    "DOI": "10.18653/2026.findings-aacl.112",
                                    "title": [
                                        "NEXUS: Structured Runtime Safety for Tool-Using LLM Agent"
                                    ],
                                }
                            ]
                        }
                    },
                )
            mirror_calls.append(url)
            raise AssertionError(f"Should not query Sci-Hub mirror for mismatched title: {url}")

        def close(self) -> None:
            return None

    res = sh.search_paper_by_title(
        "AnchorOpt: Structured Runtime Optimization in Agent Harnesses",
        session=_FakeCrossRefSession(),  # type: ignore[arg-type]
        mirrors=["https://live.example"],
    )
    assert res["status"] == "not_found"
    assert "no matching paper" in res["error"].lower()
    assert "NEXUS" in res["error"]
    assert mirror_calls == []

    # Genuine title match passes _titles_match
    assert sh._titles_match(
        "AnchorOpt: Structured Runtime Optimization in Agent Harnesses",
        "AnchorOpt: Structured Runtime Optimization in Agent Harness",
    )
    assert not sh._titles_match(
        "AnchorOpt: Structured Runtime Optimization in Agent Harnesses",
        "NEXUS: Structured Runtime Safety for Tool-Using LLM Agent",
    )


def test_inline_paper_visual_embeds_validated_enriched_and_hallucinations_stripped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid inline paper-visual:// embeds are preserved & enriched; hallucinated ones are stripped."""
    import pymupdf
    from app.agents.orchestrator import AgentSystemFactory
    from paper_core.models import StructuredAnswer
    from paper_core.parser import parse_paper_bytes

    pdf = pymupdf.open()
    page = pdf.new_page(width=612, height=792)
    page.insert_text((60, 70), "Table 1 Sleep Outcomes", fontsize=12)
    x_cols = [60, 220, 380]
    y_rows = [95, 130, 165]
    for y in y_rows:
        page.draw_line((x_cols[0], y), (x_cols[-1], y), color=(0, 0, 0), width=1.0)
    for x in x_cols:
        page.draw_line((x, y_rows[0]), (x, y_rows[-1]), color=(0, 0, 0), width=1.0)
    page.insert_text((68, 118), "Group", fontsize=10)
    page.insert_text((228, 118), "ISI Change", fontsize=10)
    page.insert_text((68, 152), "Magnesium", fontsize=10)
    page.insert_text((228, 152), "-3.9 (p=0.049)", fontsize=10)
    pdf_bytes = pdf.tobytes()
    pdf.close()

    store = create_local_dynamodb_paper_store(tmp_path, dimensions=128)
    doc = parse_paper_bytes(pdf_bytes, filename="sleep_trial.pdf", content_type="application/pdf")
    saved = store.save(doc, raw_bytes=pdf_bytes, raw_filename="sleep_trial.pdf")
    assert saved.visual_assets
    real_asset = saved.visual_assets[0]

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
    )
    factory = AgentSystemFactory(cfg, paper_store=store)

    class FakeAgent:
        def __init__(self, *, working_memory: Any, **_: Any) -> None:
            self.wm = working_memory

        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            self.wm.put("seen_paper_ids", [saved.metadata.paper_id], author="search_papers")
            self.wm.put(
                "structured_answer",
                StructuredAnswer(
                    short_answer=(
                        "Magnesium lowered ISI scores by 3.9 points.\n\n"
                        f"![Table 1](paper-visual://{saved.metadata.paper_id}/{real_asset.asset_id})\n\n"
                        f"![Fake](paper-visual://{saved.metadata.paper_id}/does_not_exist)"
                    ),
                    confidence_level="moderate",
                    confidence_summary="Single randomized trial.",
                    caveats=["Short 4-week follow-up."],
                    paper_evaluations=[
                        {
                            "paper_id": saved.metadata.paper_id,
                            "paper_title": saved.metadata.title,
                            "citation_pages": ["p. 1"],
                            "citation_quote": "Magnesium lowered ISI scores by 3.9 points.",
                        }
                    ],
                ).model_dump(),
                author="present_answer",
            )
            return SimpleNamespace(stop_reason="end_turn", metrics=None, __str__=lambda self: "Summary.")

    monkeypatch.setattr(factory, "_build_paper_agent", lambda **kw: FakeAgent(working_memory=kw["working_memory"]))
    client = TestClient(create_app(settings=cfg, paper_store=store, agent_system=factory))
    body = client.post("/invocations", json={"prompt": "Show me the sleep outcomes table."}).json()

    sa = body["structured_answer"]
    assert f"paper-visual://{saved.metadata.paper_id}/{real_asset.asset_id}" in sa["short_answer"]
    assert "does_not_exist" not in sa["short_answer"]
    assert len(sa["visuals"]) == 1
    assert sa["visuals"][0]["asset_id"] == real_asset.asset_id
    assert sa["visuals"][0]["kind"] == real_asset.kind
    assert sa["visuals"][0]["image_url"] == f"/api/papers/{saved.metadata.paper_id}/visuals/{real_asset.asset_id}"
    assert sa["paper_evaluations"][0]["citation_quote"] == "Magnesium lowered ISI scores by 3.9 points."


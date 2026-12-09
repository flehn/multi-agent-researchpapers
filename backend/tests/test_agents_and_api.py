"""End-to-end tests for the single unified Paper Agent (links, rejections, uploads, Q&A, traces)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from conftest import StubModelFactory, latest_turn_prompt_and_results
from fastapi.testclient import TestClient
from paper_core.store import LocalPaperStore
from paper_core.traces import LocalTraceStore
from test_parser_and_store import _build_minimal_pdf


def _single_agent_responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
    prompt, results = latest_turn_prompt_and_results(messages)
    tool_names = {spec["name"] for spec in tool_specs}

    # Link ingestion flow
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
            return {
                "tool_calls": [
                    {
                        "name": "download_and_preview_paper",
                        "input": {"url": info["pdf_candidates"][0]},
                    }
                ]
            }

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
        return {"text": "Verified research paper and saved to S3."}

    # Uploaded file flow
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

    # Direct Q&A flow (single agent has raw-PDF read_paper + native Strands web_fetch + ingestion tools)
    assert "list_papers" in tool_names and "read_paper" in tool_names
    assert "web_fetch" in tool_names
    assert "read_paper_pages" not in tool_names and "grep_paper" not in tool_names
    assert "inspect_webpage" in tool_names
    if "list_papers" not in results:
        return {"tool_calls": [{"name": "list_papers", "input": {}}]}
    papers = json.loads(results["list_papers"][-1])["papers"]
    pid = papers[0]["paper_id"]
    if "read_paper" not in results:
        return {
            "tool_calls": [
                {
                    "name": "read_paper",
                    "input": {"paper_id": pid},
                }
            ]
        }
    # Verify the raw PDF document block was actually attached in the toolResult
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
    return {
        "text": f"[Answer] Read raw PDF '{meta_payload['title']}' ({meta_payload['bytes']} bytes) directly via VLM."
    }


def test_single_agent_ingestion_and_paper_qa(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path))
    store = LocalPaperStore(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(
            cfg,
            orchestrator_responder=_single_agent_responder,
        ),
    )

    # Include standard PDF binary header comment (non-UTF8 bytes) to catch JSON serialization bugs
    sample_pdf = (
        b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"
        + _build_minimal_pdf("FlashAttention uses SRAM tiling to reduce HBM accesses.")[9:]
    )

    def link_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://venue.example/paper/flash":
            return httpx.Response(
                200,
                content=(
                    b"<html><head><title>FlashAttention</title>"
                    b'<meta name="citation_pdf_url" content="/pdfs/flash.pdf" /></head>'
                    b"<body>Research paper landing page</body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        if url == "https://venue.example/pdfs/flash.pdf":
            return httpx.Response(200, content=sample_pdf, headers={"content-type": "application/pdf"})
        if url == "https://shop.example/shoes":
            return httpx.Response(
                200,
                content=b"<html><head><title>Buy Sneakers</title></head><body>Best sneakers on sale!</body></html>",
                headers={"content-type": "text/html"},
            )
        if url == "https://publisher.example/locked":
            return httpx.Response(
                200,
                content=b"<html><head><title>Locked Paper</title></head><body>Subscribe to read.</body></html>",
                headers={"content-type": "text/html"},
            )
        return httpx.Response(404)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(link_handler))
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=trace_store,
        agent_system=system,
        http_client=http_client,
    )
    client = TestClient(app)

    # 1. Non-paper link is rejected and NOT saved
    non_paper = client.post("/papers/link", json={"url": "https://shop.example/shoes"})
    assert non_paper.status_code == 422
    assert "not a research paper" in non_paper.json()["detail"].lower()
    assert store.list_papers() == []

    # 2. Paywalled link with no OA copy is rejected and NOT saved
    locked = client.post("/papers/link", json={"url": "https://publisher.example/locked"})
    assert locked.status_code == 422
    assert "paywall" in locked.json()["detail"].lower()
    assert store.list_papers() == []

    # 3. Valid paper link -> single agent receives raw binary PDF bytes directly and calls save_paper
    valid = client.post("/papers/link", json={"url": "https://venue.example/paper/flash"})
    assert valid.status_code == 200
    meta = valid.json()
    assert meta["status"] == "processed"
    assert meta["has_raw_pdf"] is True
    assert meta["raw_size_bytes"] == len(sample_pdf)
    assert meta["title"] == "FlashAttention Paper"
    paper_id = meta["paper_id"]

    # 4. Upload goes through the same single agent
    upload = client.post(
        "/papers/upload",
        files={"file": ("note.md", b"# Attention\n\nScaling laws for attention.", "text/markdown")},
    )
    assert upload.status_code == 200
    assert upload.json()["title"] == "Uploaded Attention Note"
    assert len(store.list_papers()) == 2

    # 5. Ask question via the same single agent (raw binary PDF bytes + Strands auto-summary)
    res = client.post(
        "/invocations",
        json={
            "prompt": "How does FlashAttention reduce HBM?",
            "session_id": "sess-binary-pdf",
            "paper_ids": [paper_id],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert "[Answer]" in body["response"]
    assert "raw PDF" in body["response"]
    assert body["sources"] == []
    assert len(body["loop_trace"]) > 0
    assert "traces" not in body["metrics"]
    assert body["metrics"].get("total_cycles", 0) >= 1

    # 5b. Follow-up turn in same session reloads snapshot containing binary PDF bytes cleanly
    res2 = client.post(
        "/invocations",
        json={
            "prompt": "Follow up on SRAM tiling.",
            "session_id": "sess-binary-pdf",
            "paper_ids": [paper_id],
        },
    )
    assert res2.status_code == 200
    assert "[Answer]" in res2.json()["response"]

    # 6. Observability /traces captures all 6 runs including ask traces with compact metrics
    traces_res = client.get("/traces")
    assert traces_res.status_code == 200
    traces = traces_res.json()
    assert len(traces) == 6
    assert {"ok", "rejected", "paywalled"}.issubset({t["status"] for t in traces})
    ask_traces = [t for t in traces if t["action"] == "ask"]
    assert len(ask_traces) == 2
    assert all(t["status"] == "ok" and "traces" not in t["metrics"] for t in ask_traces)

    assert client.delete(f"/papers/{paper_id}").status_code == 200

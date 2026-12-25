"""Regression tests for single-responsibility paper downloading, SQS batch fan-out, MCP compaction, and limit-stop replies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agents.batch_download_tool import build_enqueue_paper_downloads_tool
from app.agents.mcp_compact import (
    MCP_RESULT_MAX_COMPACT_CHARS,
    McpToolResultCompactorHook,
    compact_mcp_search_text,
)
from app.agents.orchestrator import AgentSystemFactory, _build_limit_stop_fallback_answer
from app.config import Settings
from app.loop.working_memory import SharedWorkingMemory
from conftest import StubModelFactory, build_minimal_pdf, latest_turn_prompt_and_results
from paper_core.batch_jobs import LocalBatchJobStore
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.parser import parse_paper_bytes
from paper_core.traces import LocalTraceStore
from strands import ToolContext
from strands.hooks import AfterToolCallEvent


class _FakeSqsClient:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send_message_batch(self, *, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
        for entry in Entries:
            self.sent.append({"queue_url": QueueUrl, "body": json.loads(entry["MessageBody"])})
        return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}


@pytest.mark.asyncio
async def test_chat_only_delegates_downloads_to_paper_download_agent(tmp_path: Path) -> None:
    """Chat paper_agent exposes acquire_paper + enqueue_paper_downloads, never direct download tools."""
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    traces = LocalTraceStore(tmp_path / "traces")
    jobs = LocalBatchJobStore(tmp_path / "jobs")
    pdf_bytes = build_minimal_pdf("I-JEPA Self-Supervised Learning")

    seen_chat_tools: set[str] = set()
    download_agent_calls = 0

    def responder(messages: Any, specs: list[Any], sys_prompt: str) -> dict[str, Any]:
        nonlocal download_agent_calls
        prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {s["name"] for s in specs}

        if "Paper Download Specialist Agent" in sys_prompt:
            download_agent_calls += 1
            assert {"download_and_preview_paper", "save_paper"} <= tool_names
            if "download_and_preview_paper" not in results:
                return {
                    "tool_calls": [
                        {"name": "download_and_preview_paper", "input": {"url": "https://arxiv.org/pdf/2301.08243.pdf"}}
                    ]
                }
            if "save_paper" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "save_paper",
                            "input": {"title": "I-JEPA", "summary": "Joint-Embedding Predictive Architecture."},
                        }
                    ]
                }
            return {"text": "Saved I-JEPA."}

        seen_chat_tools.update(tool_names)
        if "acquire_paper" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "acquire_paper",
                        "input": {"title": "I-JEPA", "url": "https://arxiv.org/pdf/2301.08243.pdf"},
                    }
                ]
            }
        return {"text": "Downloaded I-JEPA via paper_download_agent."}

    def http_handler(request: httpx.Request) -> httpx.Response:
        if "2301.08243" in str(request.url):
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        download_agent_provider="default",
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        batch_job_store=jobs,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(http_handler)) as client:
        out = await system.invoke(
            "Download the I-JEPA paper https://arxiv.org/pdf/2301.08243.pdf",
            user_id="u1",
            session_id="s-chat-dl",
            http_client=client,
        )

    assert {"acquire_paper", "enqueue_paper_downloads"} <= seen_chat_tools
    assert not (
        {"download_and_preview_paper", "inspect_webpage", "lookup_open_access_pdf", "save_paper"}
        & seen_chat_tools
    )
    assert download_agent_calls >= 1
    assert len(out.ingested_papers) == 1
    assert out.ingested_papers[0].title == "I-JEPA"


@pytest.mark.asyncio
async def test_enqueue_paper_downloads_sqs_fanout_and_dedup(tmp_path: Path) -> None:
    """enqueue_paper_downloads dedups stored papers and emits 1 SQS acquire_paper task per new paper."""
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    traces = LocalTraceStore(tmp_path / "traces")
    jobs = LocalBatchJobStore(tmp_path / "jobs")
    sqs = _FakeSqsClient()

    # Pre-seed I-JEPA so dedup skips it
    existing_pdf = build_minimal_pdf("I-JEPA Existing Paper")
    existing_doc = parse_paper_bytes(
        existing_pdf,
        filename="ijepa.pdf",
        content_type="application/pdf",
        source_type="url",
        source_ref="https://arxiv.org/pdf/2301.08243",
    )
    existing_doc.metadata.title = "I-JEPA"
    existing_doc.metadata.doi = "10.48550/arXiv.2301.08243"
    await store.asave(existing_doc, raw_bytes=existing_pdf)

    def responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        if "enqueue_paper_downloads" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "enqueue_paper_downloads",
                        "input": {
                            "source_label": "Chat: JEPA papers",
                            "papers": [
                                {"title": "I-JEPA", "url": "https://arxiv.org/pdf/2301.08243", "doi": "10.48550/arXiv.2301.08243"},
                                {"title": "MC-JEPA", "url": "https://arxiv.org/pdf/2307.12698"},
                                {"title": "V-JEPA", "arxiv_id": "2402.00001"},
                                # Duplicate of MC-JEPA within the same call should be deduped
                                {"title": "MC-JEPA", "url": "https://arxiv.org/pdf/2307.12698"},
                            ],
                        },
                    }
                ]
            }
        payload = json.loads(results["enqueue_paper_downloads"][-1])
        return {"text": f"Queued {payload['queued_count']} new papers in job {payload['job_id']}."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        ingestion_queue_url="https://sqs.eu-north-1.amazonaws.com/123456789012/test-q",
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        batch_job_store=jobs,
        sqs_client=sqs,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )
    out = await system.invoke("Download all JEPA papers", user_id="u1", session_id="s-jepa")

    assert len(sqs.sent) == 2
    assert all(msg["body"]["task_type"] == "acquire_paper" for msg in sqs.sent)
    assert {msg["body"]["title"] for msg in sqs.sent} == {"MC-JEPA", "V-JEPA"}
    job_id = sqs.sent[0]["body"]["job_id"]
    stored_job = jobs.get_job(job_id, include_items=True)
    assert stored_job is not None
    assert stored_job.total_items == 3
    assert stored_job.duplicate_count == 1
    assert stored_job.queued_count == 2
    assert job_id in out.answer


@pytest.mark.asyncio
async def test_enqueue_paper_downloads_local_background_fallback(tmp_path: Path) -> None:
    """Without SQS configured, enqueue_paper_downloads runs bounded local paper_download_agent tasks."""
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    traces = LocalTraceStore(tmp_path / "traces")
    jobs = LocalBatchJobStore(tmp_path / "jobs")
    pdf_a = build_minimal_pdf("Local Batch Paper Alpha")
    pdf_b = build_minimal_pdf("Local Batch Paper Beta")

    def responder(messages: Any, _specs: list[Any], sys_prompt: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if "Paper Download Specialist Agent" in sys_prompt:
            url = "https://papers.example/a.pdf" if "a.pdf" in prompt else "https://papers.example/b.pdf"
            title = "Local Batch Paper Alpha" if "a.pdf" in prompt else "Local Batch Paper Beta"
            if "download_and_preview_paper" not in results:
                return {"tool_calls": [{"name": "download_and_preview_paper", "input": {"url": url}}]}
            if "save_paper" not in results:
                return {"tool_calls": [{"name": "save_paper", "input": {"title": title, "summary": "Saved locally."}}]}
            return {"text": f"Saved {title}."}

        if "enqueue_paper_downloads" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "enqueue_paper_downloads",
                        "input": {
                            "papers": [
                                {"title": "Local Batch Paper Alpha", "url": "https://papers.example/a.pdf"},
                                {"title": "Local Batch Paper Beta", "url": "https://papers.example/b.pdf"},
                            ]
                        },
                    }
                ]
            }
        return {"text": "Queued local downloads."}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://papers.example/a.pdf":
            return httpx.Response(200, content=pdf_a, headers={"content-type": "application/pdf"})
        if str(request.url) == "https://papers.example/b.pdf":
            return httpx.Response(200, content=pdf_b, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        download_agent_provider="default",
        ingestion_queue_url="",
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        batch_job_store=jobs,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await system.invoke("Download alpha and beta", user_id="u1", session_id="s-local", http_client=client)
        await system.drain_background_tasks(timeout=15.0)

    assert {p.title for p in (await store.alist_papers())} == {"Local Batch Paper Alpha", "Local Batch Paper Beta"}
    all_jobs = jobs.list_jobs(user_id="u1")
    assert len(all_jobs) == 1
    full_job = jobs.get_job(all_jobs[0].job_id, include_items=True)
    assert full_job is not None and full_job.saved_count == 2


@pytest.mark.asyncio
async def test_reading_list_upload_queues_batch_in_sync_and_stream_parity(tmp_path: Path) -> None:
    """Multi-paper image uploads calling enqueue_paper_downloads return status='queued' + batch_job in both sync and stream paths."""
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    traces = LocalTraceStore(tmp_path / "traces")
    jobs = LocalBatchJobStore(tmp_path / "jobs")
    sqs = _FakeSqsClient()
    fake_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01reading-list"

    def responder(messages: Any, specs: list[Any], _sys: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {s["name"] for s in specs}
        assert "download_and_preview_paper" not in tool_names
        assert {"acquire_paper", "enqueue_paper_downloads", "save_paper"} <= tool_names
        if "enqueue_paper_downloads" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "enqueue_paper_downloads",
                        "input": {
                            "source_label": "IMG_5312.jpeg",
                            "papers": [
                                {"title": "Paper One", "url": "https://arxiv.org/pdf/2501.00001"},
                                {"title": "Paper Two", "url": "https://arxiv.org/pdf/2501.00002"},
                                {"title": "Paper Three", "url": "https://arxiv.org/pdf/2501.00003"},
                            ],
                        },
                    }
                ]
            }
        return {"text": "Queued 3 papers from IMG_5312.jpeg."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        ingestion_queue_url="https://sqs.eu-north-1.amazonaws.com/123456789012/test-q",
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        batch_job_store=jobs,
        sqs_client=sqs,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )

    sync_res = await system.ingest_upload(
        fake_jpg, filename="IMG_5312.jpeg", content_type="image/jpeg", user_id="u1"
    )
    assert sync_res.status == "queued"
    assert sync_res.batch_job is not None
    assert sync_res.batch_job["queued_count"] == 3

    stream_events = [
        ev
        async for ev in system.ingest_upload_stream(
            fake_jpg, filename="IMG_5312.jpeg", content_type="image/jpeg", user_id="u1"
        )
    ]
    batch_evs = [ev for ev in stream_events if ev.get("type") == "batch_job_created"]
    done_evs = [ev for ev in stream_events if ev.get("type") == "done"]
    assert len(batch_evs) == 1
    assert len(done_evs) == 1
    assert done_evs[0]["status"] == "queued"
    assert done_evs[0]["batch_job"]["queued_count"] == 3
    assert len(sqs.sent) == 6


def test_mcp_tool_result_compactor_trims_oversized_search_payloads() -> None:
    """McpToolResultCompactorHook preserves normal multi-paper searches untouched and only trims >80KB dumps."""
    # Normal 20-paper search (~25KB) passes through completely uncompressed.
    normal_papers = [
        {
            "title": f"JEPA Study {i}",
            "authors": [f"Author {j}" for j in range(6)],
            "year": 2026,
            "doi": f"10.48550/arXiv.2601.000{i:02d}",
            "pdf_url": f"https://arxiv.org/pdf/2601.000{i:02d}",
            "abstract": "Detailed abstract findings. " * 25,
        }
        for i in range(20)
    ]
    normal_json = json.dumps({"query": "JEPA", "papers": normal_papers})
    assert 10_000 < len(normal_json) < 80_000
    assert compact_mcp_search_text(normal_json) == normal_json

    # Pathological >80KB dump is lightly compacted while keeping up to 50 papers and rich abstracts.
    huge_papers = [
        {
            "title": f"JEPA Study {i}",
            "authors": [f"Author {j}" for j in range(18)],
            "year": 2026,
            "doi": f"10.48550/arXiv.2601.000{i:02d}",
            "pdf_url": f"https://arxiv.org/pdf/2601.000{i:02d}",
            "pmid": f"40000{i:02d}",
            "abstract": "Very long abstract text. " * 80,
            "extra_noise": "x" * 1200,
        }
        for i in range(60)
    ]
    raw_json = json.dumps({"query": "JEPA", "papers": huge_papers})
    assert len(raw_json) > 100_000

    compacted = compact_mcp_search_text(raw_json)
    assert len(compacted) <= MCP_RESULT_MAX_COMPACT_CHARS
    parsed = json.loads(compacted)
    assert parsed["compacted"] is True
    assert 20 <= len(parsed["papers"]) <= 50
    assert parsed["papers"][0]["title"] == "JEPA Study 0"
    assert parsed["papers"][0]["pdf_url"] == "https://arxiv.org/pdf/2601.00000"
    assert parsed["papers"][0]["pmid"] == "4000000"
    assert len(parsed["papers"][0]["abstract"]) > 800
    assert "extra_noise" not in parsed["papers"][0]

    # Hook mutates >80KB paper_search_* result and ignores non-MCP tools
    hook = McpToolResultCompactorHook()
    ev_mcp = AfterToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={"name": "paper_search_search_papers", "toolUseId": "t1", "input": {}},
        invocation_state={},
        result={"toolUseId": "t1", "status": "success", "content": [{"text": raw_json}]},
    )
    hook._on_after_tool_call(ev_mcp)
    assert len(ev_mcp.result["content"][0]["text"]) <= MCP_RESULT_MAX_COMPACT_CHARS

    ev_other = AfterToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={"name": "read_paper", "toolUseId": "t2", "input": {}},
        invocation_state={},
        result={"toolUseId": "t2", "status": "success", "content": [{"text": raw_json}]},
    )
    hook._on_after_tool_call(ev_other)
    assert len(ev_other.result["content"][0]["text"]) == len(raw_json)


def test_unauthenticated_semantic_scholar_filtered_and_sanitized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip unauthenticated/broken MCP sources unless credentials are configured."""
    from app.agents.mcp import build_paper_search_tool_filters
    from app.agents.mcp_compact import (
        DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES,
        sanitize_paper_search_sources,
    )
    from app.agents.registry import build_agents_overview
    from strands.hooks import BeforeToolCallEvent

    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.delenv("CORE_API_KEY", raising=False)
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)
    monkeypatch.delenv("PAPER_SEARCH_MCP_UNPAYWALL_EMAIL", raising=False)

    # 1. Tool filter excludes key-/email-gated tools without credentials
    filters_no_key = build_paper_search_tool_filters(
        ["search_papers", "search_semantic", "search_core", "search_unpaywall", "search_openalex"]
    )
    for gated in ("search_semantic", "search_core", "search_unpaywall"):
        assert gated in filters_no_key["rejected"]
        assert gated not in filters_no_key["allowed"]
    assert "search_openalex" in filters_no_key["allowed"]

    # 2. Source sanitizer strips unauthenticated/broken sources and expands "all"/empty
    assert sanitize_paper_search_sources("arxiv,semantic,core,unpaywall,dblp,crossref,openalex") == (
        "arxiv,crossref,openalex"
    )
    assert sanitize_paper_search_sources("semantic") == "openalex,arxiv,pubmed,crossref"
    assert sanitize_paper_search_sources("all") == DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES
    assert sanitize_paper_search_sources(None) == DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES
    assert DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES == "openalex,arxiv,pubmed,crossref,europepmc"

    # 3. AgentsOverview truthfully marks key-gated tools disabled when credentials are unset
    overview = build_agents_overview(
        Settings(enable_paper_search_mcp=True),
        paper_agent_system_prompt="test",
        mcp_enabled=True,
    )
    paper_tools = {t.name: t for t in overview.agents[0].tools}
    assert paper_tools["paper_search_search_openalex"].enabled is True
    assert paper_tools["paper_search_search_semantic"].enabled is False
    assert "SEMANTIC_SCHOLAR_API_KEY" in paper_tools["paper_search_search_semantic"].disabled_reason
    assert paper_tools["paper_search_search_core"].enabled is False
    assert "CORE_API_KEY" in paper_tools["paper_search_search_core"].disabled_reason
    assert paper_tools["paper_search_search_unpaywall"].enabled is False
    assert "UNPAYWALL_EMAIL" in paper_tools["paper_search_search_unpaywall"].disabled_reason

    # 4. BeforeToolCallEvent rewrites paper_search_search_papers but never local search_papers
    hook = McpToolResultCompactorHook()
    ev_mcp = BeforeToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={
            "name": "paper_search_search_papers",
            "toolUseId": "t-mcp",
            "input": {"query": "behavioural science", "sources": "arxiv,semantic,openalex"},
        },
        invocation_state={},
    )
    hook._on_before_tool_call(ev_mcp)
    assert ev_mcp.tool_use["input"]["sources"] == "arxiv,openalex"

    # AfterToolCallEvent attaches semantic_skipped_note when semantic was explicitly requested
    ev_mcp_after = AfterToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use=ev_mcp.tool_use,
        invocation_state={},
        result={
            "toolUseId": "t-mcp",
            "status": "success",
            "content": [{"text": json.dumps({"sources_used": ["arxiv", "openalex"], "papers": []})}],
        },
    )
    hook._on_after_tool_call(ev_mcp_after)
    after_payload = json.loads(ev_mcp_after.result["content"][0]["text"])
    assert "Do NOT retry with 'semantic'" in after_payload["semantic_skipped_note"]

    # Default sources="all" expands quietly without attaching a noisy semantic_skipped_note
    ev_default = BeforeToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={
            "name": "paper_search_search_papers",
            "toolUseId": "t-mcp-default",
            "input": {"query": "behavioural science", "sources": "all"},
        },
        invocation_state={},
    )
    hook._on_before_tool_call(ev_default)
    assert ev_default.tool_use["input"]["sources"] == DEFAULT_UNAUTHENTICATED_PAPER_SEARCH_SOURCES
    ev_default_after = AfterToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use=ev_default.tool_use,
        invocation_state={},
        result={
            "toolUseId": "t-mcp-default",
            "status": "success",
            "content": [{"text": json.dumps({"sources_used": ["openalex"], "papers": []})}],
        },
    )
    hook._on_after_tool_call(ev_default_after)
    assert "semantic_skipped_note" not in json.loads(ev_default_after.result["content"][0]["text"])

    ev_local = BeforeToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={
            "name": "search_papers",
            "toolUseId": "t-local",
            "input": {"query": "behavioural science", "mode": "semantic"},
        },
        invocation_state={},
    )
    hook._on_before_tool_call(ev_local)
    assert ev_local.tool_use["input"] == {"query": "behavioural science", "mode": "semantic"}

    # 5. With credentials set, semantic/core/unpaywall unlock cleanly
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "test-s2-key")
    monkeypatch.setenv("CORE_API_KEY", "test-core-key")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "researcher@university.edu")
    filters_with_key = build_paper_search_tool_filters(
        ["search_papers", "search_semantic", "search_core", "search_unpaywall"]
    )
    for gated in ("search_semantic", "search_core", "search_unpaywall"):
        assert gated not in filters_with_key["rejected"]
        assert gated in filters_with_key["allowed"]
    assert sanitize_paper_search_sources("arxiv,semantic,core,openalex") == (
        "arxiv,semantic,core,openalex"
    )


@pytest.mark.asyncio
async def test_limit_total_tokens_emits_clear_fallback_in_invoke_and_stream(tmp_path: Path) -> None:
    """When a turn terminates on limit_total_tokens with empty text, invoke() and invoke_stream() emit a helpful summary."""
    wm = SharedWorkingMemory()
    wm.put("saved_paper_ids", ["abc123456789"], author="paper_download_agent")
    wm.put("enqueued_batch_jobs", [{"job_id": "job-42", "total_items": 5}], author="paper_agent")
    fallback = _build_limit_stop_fallback_answer(wm, stop_reason="limit_total_tokens")
    assert "token budget" in fallback.lower()
    assert "abc123456789" in fallback
    assert "job-42" in fallback

    # End-to-end check with tiny max_total_tokens so Strands hits limit_total_tokens mid-tool-loop
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    traces = LocalTraceStore(tmp_path / "traces")
    jobs = LocalBatchJobStore(tmp_path / "jobs")
    sqs = _FakeSqsClient()

    def loop_responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        del messages
        return {
            "tool_calls": [
                {
                    "name": "enqueue_paper_downloads",
                    "input": {
                        "papers": [{"title": "Limit Test Paper", "url": "https://arxiv.org/pdf/2501.99999"}]
                    },
                }
            ]
        }

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        max_total_tokens=256,
        orchestrator_max_turns=1,
        ingestion_queue_url="https://sqs.eu-north-1.amazonaws.com/123456789012/test-q",
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        batch_job_store=jobs,
        sqs_client=sqs,
        model_factory=StubModelFactory(cfg, orchestrator_responder=loop_responder),
        paper_search_mcp_client=None,
    )

    out_sync = await system.invoke("Queue papers", user_id="u1", session_id="s-limit-sync")
    assert out_sync.answer.strip() != ""
    assert "limit" in out_sync.answer.lower() or "budget" in out_sync.answer.lower()
    assert "Ingestion Jobs" in out_sync.answer

    events = [
        ev
        async for ev in system.invoke_stream("Queue papers", user_id="u1", session_id="s-limit-stream")
    ]
    text_deltas = [ev["delta"] for ev in events if ev.get("type") == "text_delta"]
    done_ev = next(ev for ev in events if ev.get("type") == "done")
    assert done_ev["response"].strip() != ""
    assert "".join(text_deltas).strip() != ""
    assert "Ingestion Jobs" in done_ev["response"]


def test_empty_doi_lookup_is_not_reported_as_unknown_doi() -> None:
    """The paper-search server returns {} when Crossref answers 429."""
    event = AfterToolCallEvent(
        agent=None,  # type: ignore[arg-type]
        selected_tool=None,
        tool_use={"name": "paper_search_get_crossref_paper_by_doi", "toolUseId": "t", "input": {}},
        invocation_state={},
        result={"toolUseId": "t", "status": "success", "content": [{"text": "{}"}]},
    )
    McpToolResultCompactorHook()._on_after_tool_call(event)

    assert "does not show that the DOI is wrong" in event.result["content"][0]["text"]


async def test_enqueue_reads_the_catalog_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    reads = 0
    original = store.alist_papers

    async def counted(**kwargs: Any) -> Any:
        nonlocal reads
        reads += 1
        return await original(**kwargs)

    monkeypatch.setattr(store, "alist_papers", counted)
    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        ingestion_queue_url="https://sqs.eu-north-1.amazonaws.com/123456789012/test-q",
    )
    sqs = _FakeSqsClient()
    enqueue = build_enqueue_paper_downloads_tool(
        settings=cfg,
        paper_store=store,
        batch_job_store=LocalBatchJobStore(tmp_path / "jobs"),
        model_factory=StubModelFactory(cfg),
        get_sqs_client=lambda: sqs,
    )
    papers = [{"title": f"A new study on curiosity {i}", "doi": f"10.1/{i}"} for i in range(5)]
    context = ToolContext(
        tool_use={"name": "enqueue_paper_downloads", "toolUseId": "t", "input": {}},
        agent=None,
        invocation_state={},
    )
    result = json.loads(await enqueue(tool_context=context, papers=papers))

    assert result["queued_count"] == 5
    assert reads == 1

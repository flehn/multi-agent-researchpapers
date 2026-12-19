"""Unit & integration tests for Q&A latency optimizations."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from app.agents.decisions import QueryRoutingDecision
from app.agents.orchestrator import (
    AgentSystemFactory,
    _is_trivial_non_rag_prompt,
    _ShortAnswerStreamExtractor,
    _should_attach_paper_search_mcp,
)
from app.config import Settings
from conftest import StubModelFactory, latest_turn_prompt_and_results
from paper_core.dynamodb_store import (
    LEXICAL_SNAPSHOT_KEY,
    create_local_dynamodb_paper_store,
)
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes


def test_latency_config_defaults() -> None:
    cfg = Settings(paper_store_backend="local")
    assert cfg.context_compression_threshold == 0.85
    assert cfg.context_compaction_advisory_threshold == 0.70
    assert cfg.max_total_tokens == 320000
    assert cfg.reranker_budget_ms == 2000.0
    assert cfg.reranker_skip_margin == 0.0


def test_mcp_gating_and_trivial_prompt_heuristics() -> None:
    assert _is_trivial_non_rag_prompt("hello") is True
    assert _is_trivial_non_rag_prompt("Hi!") is True
    assert _is_trivial_non_rag_prompt("What is LoRA?") is False

    # Normal library Q&A and greetings should NOT attach the 18-tool MCP server
    assert _should_attach_paper_search_mcp("hello") is False
    assert _should_attach_paper_search_mcp("What is the main idea of LoRA?") is False
    assert _should_attach_paper_search_mcp(
        "Explain Figure 2 in the paper",
        routing=QueryRoutingDecision(needs_rag=True, needs_external_search=False, selected_skills=["interactive-learning"]),
    ) is False

    # External discovery, URLs, DOIs, follow-up adds, and router-flagged requests DO attach MCP
    assert _should_attach_paper_search_mcp("Find arXiv papers on quantization") is True
    assert _should_attach_paper_search_mcp("Search PubMed for creatine studies") is True
    assert _should_attach_paper_search_mcp("yes add number 2") is True
    assert _should_attach_paper_search_mcp("https://arxiv.org/abs/2106.09685") is True
    assert _should_attach_paper_search_mcp(
        "Any related recent work?",
        routing=QueryRoutingDecision(needs_rag=True, needs_external_search=True),
    ) is True
    assert _should_attach_paper_search_mcp(
        "Synthesize recent literature",
        routing=QueryRoutingDecision(needs_rag=True, selected_skills=["literature-review"]),
    ) is True


def test_short_answer_stream_extractor_handles_chunked_json_and_escapes() -> None:
    extractor = _ShortAnswerStreamExtractor()
    chunks = [
        '{"confidence_level": "strong", ',
        '"short_an',
        'swer": "LoRA freezes ',
        'the base \\"weights\\" \\u2014 ',
        'line2\\nend", "key_takeaways": ["fast"]}',
    ]
    emitted = "".join(extractor.feed(c) for c in chunks)
    assert emitted == 'LoRA freezes the base "weights" \u2014 line2\nend'
    # Subsequent chunks after closing quote emit nothing
    assert extractor.feed(', "extra": "ignored"') == ""


@pytest.mark.asyncio
async def test_present_answer_ends_turn_immediately_without_extra_llm_call(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    model_calls = 0

    def responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        nonlocal model_calls
        model_calls += 1
        _prompt, results = latest_turn_prompt_and_results(messages)
        if "present_answer" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "present_answer",
                        "input": {
                            "short_answer": "LoRA trains small low-rank matrices while keeping base weights frozen.",
                            "confidence_level": "strong",
                        },
                    }
                ]
            }
        raise AssertionError("Model should NOT be called again after present_answer succeeds!")

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )
    out = await system.invoke("How does LoRA work?", user_id="u1", session_id="s-early-stop")
    assert model_calls == 1
    assert out.stop_reason == "end_turn"
    assert out.answer == "LoRA trains small low-rank matrices while keeping base weights frozen."
    assert out.structured_answer is not None
    assert out.structured_answer.short_answer == out.answer
    after_tools_events = [e for e in out.loop_trace if e.event_name == "AfterToolsEvent"]
    assert after_tools_events and after_tools_events[-1].details.get("end_turn") is True


@pytest.mark.asyncio
async def test_bm25_consolidated_snapshot_and_prefetch_search(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    doc = parse_paper_bytes(
        b"LoRA freezes pretrained weights and injects trainable low-rank decomposition matrices.",
        filename="lora.txt",
        source_type="upload",
        source_ref="lora.txt",
    )
    doc.metadata.title = "LoRA: Low-Rank Adaptation"
    doc.metadata.analysis = PaperAnalysis(title=doc.metadata.title, summary="Low-rank adaptation.")
    await store.asave(doc)

    # First load builds and persists the consolidated gzip snapshot
    idx1 = await store._load_bm25_index()
    assert len(idx1.documents) >= 1
    snap_raw = await store.catalog_storage.read(LEXICAL_SNAPSHOT_KEY)
    assert snap_raw is not None and len(snap_raw) > 0

    # Clear in-memory cache and spy on catalog_storage.list to prove fast snapshot path skips listing
    store._bm25_cache = None
    orig_list = store.catalog_storage.list
    list_calls = 0

    async def counting_list(prefix: str = "") -> list[str]:
        nonlocal list_calls
        list_calls += 1
        return await orig_list(prefix)

    store.catalog_storage.list = counting_list  # type: ignore[method-assign]
    idx2 = await store._load_bm25_index()
    assert list_calls == 0
    assert len(idx2.documents) == len(idx1.documents)

    # Verify speculative prefetch task is consumed cleanly by ScopedDynamoDBMemoryStore
    task = store.start_prefetch_search("LoRA low-rank matrices", max_search_results=3)
    await asyncio.sleep(0)
    tel_seen: list[Any] = []
    mm = store.build_memory_manager(
        max_search_results=3,
        enable_injection=True,
        telemetry_sink=tel_seen.append,
        prefetched_query="LoRA low-rank matrices",
        prefetched_task=task,
    )
    entries = await mm._stores[0].search("LoRA low-rank matrices [User paper scope filter: all]")
    assert len(entries) >= 1
    assert len(tel_seen) == 1

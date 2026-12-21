"""Offline unit and integration tests for `get_library_overview` and `paper_core.library_overview`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from app.agents.download_agent import PAPER_DOWNLOAD_AGENT_NAME, build_paper_download_agent
from app.agents.orchestrator import AgentSystemFactory
from app.agents.reference_crawler_agent import (
    REFERENCE_CRAWLER_AGENT_NAME,
    build_reference_crawler_agent,
)
from app.agents.tool_names import GET_LIBRARY_OVERVIEW_TOOL, tool_name_of
from app.config import Settings
from app.loop.working_memory import SharedWorkingMemory
from app.stash import prepare_stash_workspace
from conftest import StubModelFactory, latest_turn_prompt_and_results
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import DynamoDBFactStore, LocalFactStore, PaperFact
from paper_core.library_overview import LibraryOverviewCache, build_library_overview
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes


async def _add_paper(
    store: Any,
    *,
    title: str,
    text: str,
    created_at_ms: int,
    status: str = "processed",
    source_type: str = "link",
    added_by_user_ids: list[str] | None = None,
    topics: list[str] | None = None,
    summary: str = "",
) -> str:
    doc = parse_paper_bytes(text.encode("utf-8"), filename=f"{title[:24]}.txt")
    doc.metadata.title = title
    doc.metadata.created_at_ms = created_at_ms
    doc.metadata.status = status  # type: ignore[assignment]
    doc.metadata.source_type = source_type  # type: ignore[assignment]
    doc.metadata.added_by_user_ids = list(added_by_user_ids or [])
    if topics is not None or summary:
        doc.metadata.analysis = PaperAnalysis(
            title=title,
            summary=summary,
            topics=list(topics or []),
        )
    await store.asave(doc)
    return doc.metadata.paper_id


@pytest.mark.asyncio
async def test_library_overview_payload_shape_privacy_and_cache_invalidation(
    tmp_path: Path,
) -> None:
    store = create_local_dynamodb_paper_store(data_dir=tmp_path)
    fact_store = LocalFactStore(tmp_path)
    cache = LibraryOverviewCache(ttl_seconds=60.0)

    p1 = await _add_paper(
        store,
        title="Attention Is All You Need",
        text="Transformer self-attention architecture for sequence modeling.",
        created_at_ms=1_700_000_000_000,
        status="processed",
        source_type="link",
        added_by_user_ids=["user-alice", "user-secret-other"],
        topics=["Transformers", "Self-Attention"],
        summary="Introduces the Transformer neural network architecture.",
    )
    p2 = await _add_paper(
        store,
        title="Sleep Spindles and Memory Consolidation",
        text="Electroencephalography study of hippocampal memory replay during slow-wave sleep.",
        created_at_ms=1_700_000_500_000,
        status="parsed",
        source_type="upload",
        added_by_user_ids=["user-bob"],
        topics=["Sleep", "Memory Consolidation"],
        summary="Neuroscience study of sleep spindles and memory.",
    )
    p3 = await _add_paper(
        store,
        title="Failed Parse Draft",
        text="Partial text.",
        created_at_ms=1_700_000_100_000,
        status="failed",
        source_type="link",
        added_by_user_ids=["user-alice"],
        topics=["Transformers"],
    )

    fact_store.save_facts_for_paper(
        p1,
        [
            PaperFact(
                fact_id="f-verified",
                paper_id=p1,
                paper_title="Attention Is All You Need",
                claim_text="Self-attention replaces recurrence for parallel sequence training.",
                topics=["Transformers"],
                verification_status="verified",
                challenge_status="robust",
                created_at_ms=1_700_000_600_000,
            ),
            PaperFact(
                fact_id="f-superseded",
                paper_id=p1,
                paper_title="Attention Is All You Need",
                claim_text="Older superseded version of attention claim.",
                topics=["Transformers"],
                verification_status="verified",
                fact_status="superseded",
                created_at_ms=1_700_000_400_000,
            ),
        ],
    )
    fact_store.save_facts_for_paper(
        p2,
        [
            PaperFact(
                fact_id="f-synth",
                paper_id=p2,
                paper_title="Sleep Spindles and Memory Consolidation",
                claim_text="Cross-paper synthesis linking sleep spindles to memory retention.",
                supporting_paper_ids=[p2, p1],
                topics=["Sleep"],
                verification_status="verified",
                challenge_status="unchallenged",
                created_at_ms=1_700_000_700_000,
            ),
        ],
    )

    # First call for Alice populates cache
    overview_alice, hit1 = await build_library_overview(
        paper_store=store,
        fact_store=fact_store,
        cache=cache,
        user_id="user-alice",
        recent_papers_limit=10,
        recent_facts_limit=5,
    )
    assert hit1 is False
    serialized_alice = json.dumps(overview_alice)
    assert "user-alice" not in serialized_alice
    assert "user-bob" not in serialized_alice
    assert "user-secret-other" not in serialized_alice
    assert "added_by_user_ids" not in serialized_alice

    assert overview_alice["as_of"].endswith("Z")
    assert overview_alice["papers"] == {
        "total": 3,
        "processed": 1,
        "parsed": 1,
        "failed": 1,
        "added_by_me_count": 2,
    }
    # Ordered newest-first: p2 -> p3 -> p1
    assert [p["paper_id"] for p in overview_alice["recent_papers"]] == [p2, p3, p1]
    assert overview_alice["recent_papers"][0]["added_by_me"] is False
    assert overview_alice["recent_papers"][1]["added_by_me"] is True
    assert overview_alice["recent_papers"][2]["added_by_me"] is True
    assert set(overview_alice["recent_papers"][0].keys()) == {
        "paper_id",
        "title",
        "created_at",
        "source_type",
        "page_count",
        "theme",
        "added_by_me",
    }

    facts = overview_alice["facts"]
    assert facts["total"] == 3
    assert facts["verified"] == 2  # excludes superseded
    assert facts["challenged"] == 1
    assert facts["cross_paper_synthesis"] == 1
    assert facts["superseded"] == 1
    assert facts["breakdown_scope"] == "exact"
    assert [f["fact_id"] for f in facts["recent_facts"]] == ["f-synth", "f-verified"]

    assert overview_alice["top_themes"]
    assert overview_alice["top_topics"][0]["paper_count"] == 2

    # Second call for Bob hits the same cache, computes Bob's added_by_me accurately, never leaks Alice
    overview_bob, hit2 = await build_library_overview(
        paper_store=store,
        fact_store=fact_store,
        cache=cache,
        user_id="user-bob",
        mine_only=True,
    )
    assert hit2 is True
    assert overview_bob["papers"]["total"] == 3
    assert overview_bob["papers"]["added_by_me_count"] == 1
    assert overview_bob["filter"] == "mine_only"
    assert [p["paper_id"] for p in overview_bob["recent_papers"]] == [p2]
    assert overview_bob["recent_papers"][0]["added_by_me"] is True

    # Saving a new paper automatically invalidates the cache via store mutation version
    p4 = await _add_paper(
        store,
        title="FlashAttention-2",
        text="Faster attention with better parallelism and work partitioning.",
        created_at_ms=1_700_001_000_000,
        added_by_user_ids=["user-bob"],
        topics=["Transformers"],
    )
    overview_after_save, hit3 = await build_library_overview(
        paper_store=store,
        fact_store=fact_store,
        cache=cache,
        user_id="user-bob",
    )
    assert hit3 is False
    assert overview_after_save["papers"]["total"] == 4
    assert overview_after_save["recent_papers"][0]["paper_id"] == p4


@pytest.mark.asyncio
async def test_library_overview_handles_empty_store_and_missing_fact_store(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(data_dir=tmp_path)
    overview, cache_hit = await build_library_overview(
        paper_store=store,
        fact_store=None,
        user_id="user-a",
    )
    assert cache_hit is False
    assert overview["papers"] == {
        "total": 0,
        "processed": 0,
        "parsed": 0,
        "failed": 0,
        "added_by_me_count": 0,
    }
    assert overview["recent_papers"] == []
    assert overview["facts"] == {"total": 0, "available": False, "recent_facts": []}
    assert overview["top_themes"] == []
    assert overview["top_topics"] == []


def test_dynamodb_fact_store_count_facts_uses_select_count_pagination() -> None:
    queries: list[dict[str, Any]] = []

    class _FakeTable:
        def query(self, **kwargs: Any) -> dict[str, Any]:
            queries.append(dict(kwargs))
            if "ExclusiveStartKey" not in kwargs:
                return {"Count": 120, "LastEvaluatedKey": {"PK": "FACT#GLOBAL", "SK": "FACT#120"}}
            return {"Count": 37}

    class _FakeResource:
        def Table(self, _name: str) -> _FakeTable:
            return _FakeTable()

    store = DynamoDBFactStore("test-sessions", dynamodb_resource=_FakeResource())
    assert store.count_facts() == 157
    assert len(queries) == 2
    assert all(q.get("Select") == "COUNT" for q in queries)
    assert all("ProjectionExpression" not in q for q in queries)


@pytest.mark.asyncio
async def test_agent_calls_get_library_overview_on_demand_without_prompt_injection(
    tmp_path: Path,
) -> None:
    store = create_local_dynamodb_paper_store(data_dir=tmp_path)
    fact_store = LocalFactStore(tmp_path)
    pid = await _add_paper(
        store,
        title="Ring Attention with Blockwise Transformers",
        text="Near-infinite context length with blockwise ring attention across devices.",
        created_at_ms=1_700_002_000_000,
        added_by_user_ids=["user-tester"],
        topics=["Long Context", "Transformers"],
        summary="Distributed blockwise attention for very long sequences.",
    )
    fact_store.save_facts_for_paper(
        pid,
        [
            PaperFact(
                fact_id="f-ring-1",
                paper_id=pid,
                paper_title="Ring Attention with Blockwise Transformers",
                claim_text="Ring Attention overlaps key-value communication with attention compute.",
                topics=["Long Context"],
                verification_status="verified",
                created_at_ms=1_700_002_100_000,
            )
        ],
    )

    seen_initial_system_prompts: list[str] = []
    seen_initial_messages: list[str] = []
    seen_overview_payloads: list[dict[str, Any]] = []

    def _responder(messages: Any, tool_specs: list[Any], sys_prompt: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {spec["name"] for spec in tool_specs}
        assert GET_LIBRARY_OVERVIEW_TOOL in tool_names

        if GET_LIBRARY_OVERVIEW_TOOL not in results:
            seen_initial_system_prompts.append(sys_prompt)
            seen_initial_messages.append(json.dumps(messages, default=str))
            return {
                "tool_calls": [
                    {
                        "name": GET_LIBRARY_OVERVIEW_TOOL,
                        "input": {"recent_papers_limit": 5, "recent_facts_limit": 3},
                    }
                ]
            }

        payload = json.loads(results[GET_LIBRARY_OVERVIEW_TOOL][-1])
        seen_overview_payloads.append(payload)
        return {
            "text": (
                f"You have {payload['papers']['total']} paper and "
                f"{payload['facts']['total']} fact. Most recent: "
                f"{payload['recent_papers'][0]['title']}."
            )
        }

    settings = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        session_storage_backend="memory",
        enable_decision_model=False,
        enable_goal_completion_check=False,
        enable_claim_verification=False,
        enable_python_repl=False,
        enable_image_agent=False,
    )
    factory = AgentSystemFactory(
        settings,
        paper_store=store,
        fact_store=fact_store,
        model_factory=StubModelFactory(
            settings,
            orchestrator_responder=_responder,
            specialist_responder=_responder,
        ),
        skills=[],
        paper_search_mcp_client=None,
    )

    # Non-streaming invoke
    output = await factory.invoke(
        prompt="How many papers and facts do we have, and what was the last paper added?",
        session_id="sess-overview-1",
        user_id="user-tester",
    )
    assert "1 paper" in output.answer
    assert "Ring Attention with Blockwise Transformers" in output.answer

    # Verify library metadata was NOT pre-injected into system prompt or initial messages
    assert seen_initial_system_prompts
    assert "Ring Attention with Blockwise Transformers" not in seen_initial_system_prompts[0]
    assert "Ring Attention with Blockwise Transformers" not in seen_initial_messages[0]
    assert seen_overview_payloads[0]["papers"]["total"] == 1
    assert seen_overview_payloads[0]["papers"]["added_by_me_count"] == 1
    assert seen_overview_payloads[0]["facts"]["total"] == 1

    # Trace recorded for Observability
    assert any(
        ev.event_name == GET_LIBRARY_OVERVIEW_TOOL and ev.details.get("total_papers") == 1
        for ev in output.loop_trace
    )

    # Streaming invoke_stream parity check
    stream_events: list[dict[str, Any]] = []
    async for ev in factory.invoke_stream(
        prompt="Check the library overview again.",
        session_id="sess-overview-stream",
        user_id="user-tester",
    ):
        stream_events.append(ev)
    assert any(ev.get("type") == "done" for ev in stream_events)
    assert any(
        ev.get("type") == "tool_start"
        and ev.get("tool_name") == GET_LIBRARY_OVERVIEW_TOOL
        and ev.get("label") == "Checking paper library overview"
        for ev in stream_events
    )

    # Registry & specialist agents expose get_library_overview
    agents_overview = factory.get_agents_overview()
    agent_map = {a.agent_id: {t.name for t in a.tools} for a in agents_overview.agents}
    assert GET_LIBRARY_OVERVIEW_TOOL in agent_map["paper_agent"]
    assert GET_LIBRARY_OVERVIEW_TOOL in agent_map[PAPER_DOWNLOAD_AGENT_NAME]
    assert GET_LIBRARY_OVERVIEW_TOOL in agent_map[REFERENCE_CRAWLER_AGENT_NAME]

    # Specialist builders actually attach the tool
    ws = prepare_stash_workspace(settings, session_id="test-spec-overview")
    try:
        dl_agent, _ = build_paper_download_agent(
            settings=settings,
            model_factory=StubModelFactory(settings, specialist_responder=_responder),
            paper_store=store,
            working_memory=SharedWorkingMemory(),
            stash_workspace=ws,
            fact_store=fact_store,
        )
        assert GET_LIBRARY_OVERVIEW_TOOL in {
            tool_name_of(t) for t in dl_agent.tool_registry.registry.values()
        }

        crawler_agent, _ = build_reference_crawler_agent(
            settings=settings,
            model_factory=StubModelFactory(settings, specialist_responder=_responder),
            paper_store=store,
            working_memory=SharedWorkingMemory(),
            stash_workspace=ws,
            fact_store=fact_store,
        )
        assert GET_LIBRARY_OVERVIEW_TOOL in {
            tool_name_of(t) for t in crawler_agent.tool_registry.registry.values()
        }
    finally:
        await ws.flush_and_cleanup()

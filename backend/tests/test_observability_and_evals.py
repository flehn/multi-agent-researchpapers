"""Tests for Observability (traces, compact session state, CloudWatch timeline) and RAG Evals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, extract_session_state
from app.loop.working_memory import SharedWorkingMemory
from app.main import create_app as create_agent_app
from conftest import StubModelFactory, latest_turn_prompt_and_results, load_bff_create_app
from fastapi.testclient import TestClient
from paper_core.bm25 import BM25Index, LexicalDocument, tokenize_detailed
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.timeline import _is_noisy_cloudwatch_line, build_trace_timeline
from paper_core.traces import DynamoDBTraceStore, ExecutionTraceRecord, LocalTraceStore
from strands.vended_plugins.skills import Skill

create_bff_app = load_bff_create_app()

DIMS = 2048


class _DistractorEmbedder:
    model_id = "test/distractor-embed-2048"
    dimensions = DIMS

    async def embed(self, text: str, purpose: str = "document") -> list[float]:
        vec = [0.0] * DIMS
        vec[0 if (purpose == "query" or "distractor" in text.lower()) else 1] = 1.0
        return vec


class _PromotingReranker:
    model_id = "test/nemotron-rerank-8b"

    def __init__(self, prefer: str) -> None:
        self.prefer = prefer

    async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
        order = sorted(range(len(documents)), key=lambda i: (self.prefer.lower() not in documents[i].lower(), i))
        return [(idx, round(0.98 - rank * 0.12, 4)) for rank, idx in enumerate(order[:top_n])]


class _FakeLogsClient:
    def __init__(self, events_by_group: dict[str, list[dict[str, Any]]]) -> None:
        self._events_by_group = events_by_group

    def describe_log_groups(self, **kwargs: Any) -> dict[str, Any]:
        prefix = kwargs.get("logGroupNamePrefix", "")
        return {"logGroups": [{"logGroupName": n} for n in self._events_by_group if n.startswith(prefix)]}

    def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
        return {"events": list(self._events_by_group.get(kwargs["logGroupName"], []))}


def test_traces_capture_skills_thinking_compact_session_state_and_ddb_roundtrip(tmp_path: Path) -> None:
    import logging

    from paper_core.logging_config import PingAccessLogFilter, configure_service_logging

    # 1. ModelProviderFactory configures explicit context_window_limit (prevents proactive compression fallback warning)
    #    and GeminiModel enables include_thoughts=True
    gemini_cfg = Settings(
        data_dir=str(tmp_path),
        model_provider="gemini",
        gemini_api_key="test-key",
        gemini_thinking_level="low",
        model_context_window_limit=128_000,
    )
    gemini_model_cfg = ModelProviderFactory(gemini_cfg).build(role="orchestrator").get_config()
    assert gemini_model_cfg["params"]["thinking_config"] == {"thinking_level": "low", "include_thoughts": True}
    assert gemini_model_cfg["context_window_limit"] == 128_000

    or_cfg = Settings(
        data_dir=str(tmp_path),
        model_provider="openrouter",
        openrouter_api_key="or-test-key",
        model_context_window_limit=96_000,
    )
    or_model_cfg = ModelProviderFactory(or_cfg).build(role="orchestrator").get_config()
    assert or_model_cfg["context_window_limit"] == 96_000

    # 1b. PingAccessLogFilter drops healthy GET/HEAD /ping 200 and keeps non-200 or app routes
    ping_filter = PingAccessLogFilter()
    for noisy_msg in (
        '10.0.0.90:54646 - "GET /ping HTTP/1.1" 200 OK',
        '10.0.0.90:54646 - "HEAD /ping HTTP/1.1" 200 OK',
        '10.0.0.90:54646 - "GET /ping?check=1 HTTP/1.1" 200 OK',
    ):
        rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, noisy_msg, (), None)
        assert not ping_filter.filter(rec)
    for kept_msg in (
        '10.0.0.90:54646 - "GET /ping HTTP/1.1" 503',
        '10.0.0.90:54646 - "GET /ping-status HTTP/1.1" 200 OK',
        '10.0.1.247:35358 - "POST /api/invocations/stream HTTP/1.1" 200 OK',
    ):
        rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, kept_msg, (), None)
        assert ping_filter.filter(rec)
    configure_service_logging("agent", level="INFO")
    assert logging.getLogger("httpx2").level == logging.WARNING
    assert logging.getLogger("openai").level == logging.WARNING

    # 2. Compact session state strips huge messages/tool_config/system_prompt blobs (prevents DynamoDB 400KB overflow)
    class _DummyAgent:
        state = None
        messages: list[Any] = []
        conversation_manager = None

    snap = extract_session_state(
        _DummyAgent(),
        {
            "user_id": "u1",
            "messages": [{"role": "user", "content": [{"text": "x" * 5000}]}] * 10,
            "tool_config": {"tools": [{"toolSpec": {"name": "read_paper", "inputSchema": {"huge": "y" * 5000}}}]},
            "system_prompt": "z" * 5000,
            "working_memory": object(),
        },
    )
    ctx = snap["invocation_context"]
    assert not ({"messages", "tool_config", "system_prompt"} & set(ctx))
    assert ctx["messages_summary"]["count"] == 10 and ctx["tool_config_summary"] == {"tool_count": 1, "tool_names": ["read_paper"]}

    plugin = AgentLoopTracerPlugin(agent_name="paper_agent", default_working_memory=SharedWorkingMemory())
    assert str(plugin._summarize_tool_input({"long": "a" * 300})["long"]).endswith("...")  # type: ignore[index]
    assert plugin._summarize_tool_result({"content": [{"text": "Returned 4 papers."}]}) == "Returned 4 papers."

    # 3. End-to-end trace capture: system_prompt, skills activation, thinking_steps, SSE thinking_delta, DDB roundtrip
    skill_dir = tmp_path / "skills" / "study-rigor"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: study-rigor\ndescription: Audit randomization.\n---\n# Study Rigor\nCheck causal design.\n",
        encoding="utf-8",
    )
    inline_skill = Skill(name="plain-english-glossary", description="Translate jargon.", instructions="Define terms simply.")

    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    def responder(messages: Any, tool_specs: list[Any], sys_prompt: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        assert "skills" in {s["name"] for s in tool_specs} and "<available_skills>" in sys_prompt
        if "skills" not in results:
            return {"thinking": "Step 1: Activate study-rigor.", "tool_calls": [{"name": "skills", "input": {"skill_name": "study-rigor"}}]}
        return {"thinking": "Step 2: Synthesize answer.", "text": "Checked study rigor."}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        skills=[str(tmp_path / "skills"), inline_skill],
    )
    client = TestClient(create_agent_app(settings=cfg, paper_store=store, trace_store=trace_store, agent_system=system))

    assert client.post("/invocations", json={"prompt": "Is this causal?", "session_id": "sess-tr-1"}).status_code == 200
    with client.stream("POST", "/invocations/stream", json={"prompt": "Is this causal?", "session_id": "sess-tr-2"}) as s:
        assert '"type": "thinking_delta"' in "".join(s.iter_text())

    traces = client.get("/traces").json()
    assert len(traces) == 2
    for tr in traces:
        skills_by_name = {s["name"]: s for s in tr["loaded_skills"]}
        assert skills_by_name["study-rigor"]["status"] == "activated"
        assert skills_by_name["plain-english-glossary"]["status"] == "available"
        assert len(tr["thinking_steps"]) == 2 and tr["thinking_steps"][0]["next_tools"] == ["skills"]
        assert "invocation_context" in tr["session_state"]

    # DynamoDBTraceStore round-trip preserves all observability fields
    saved_items: dict[str, dict[str, Any]] = {}

    class _FakeTable:
        def put_item(self, Item: dict[str, Any]) -> None:
            saved_items[Item["PK"]] = Item

        def get_item(self, Key: dict[str, Any]) -> dict[str, Any]:
            item = saved_items.get(Key["PK"])
            return {"Item": item} if item is not None else {}

    ddb_store = DynamoDBTraceStore(table_name="t", dynamodb_resource=type("D", (), {"Table": lambda self, _: _FakeTable()})())
    rec = ExecutionTraceRecord.model_validate(traces[0]).model_copy(
        update={"notebooks": {"plan": "- Compare RCTs"}, "stash": {"k": {"value": 1, "author": "paper_agent"}}}
    )
    ddb_store.save(rec)
    reloaded = ddb_store.get(rec.trace_id)
    assert reloaded is not None and reloaded.notebooks == rec.notebooks and reloaded.thinking_steps == rec.thinking_steps


def test_trace_timeline_merges_cloudwatch_filters_noise_and_serves_bff_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Noisy CloudWatch log filtering
    assert _is_noisy_cloudwatch_line("WARNING  No CORE API key provided. Searches may   core.py:40")
    assert _is_noisy_cloudwatch_line("2026-12-13 INFO: [agent] httpx2: HTTP Request: POST https://...")
    assert _is_noisy_cloudwatch_line('"GET /api/traces?limit=30 HTTP/1.1" 200 OK')
    assert not _is_noisy_cloudwatch_line("2026-12-13 INFO: [agent] app.agent: invocation_start action=ask")

    trace = ExecutionTraceRecord(
        trace_id="c2cc4696029a",
        action="ingest_upload",
        status="ok",
        started_at_ms=1_797_014_037_909,
        duration_ms=35_815,
        input_summary="poster.png",
        output_summary="Saved paper",
        events=[
            {"timestamp_ms": 6024.5, "agent_name": "decision_model", "layer": "middleware", "event_name": "IngestionGate", "details": {"verdict": "allow"}},
            {"timestamp_ms": 31369.9, "agent_name": "paper_agent", "layer": "tool", "event_name": "save_paper", "details": {"paper_id": "6b3053ce77ae"}},
        ],
    )
    base = trace.started_at_ms
    fake_logs = _FakeLogsClient(
        {
            "/aws/ecs/paper-qa-prod-bff": [
                {"timestamp": base - 5000, "message": 'INFO:     10.0.0.90:1234 - "GET /ping HTTP/1.1" 200 OK'},
                {"timestamp": base - 5000, "message": 'INFO:     10.0.0.90:30196 - "POST /api/papers/upload-url HTTP/1.1" 200 OK'},
                {"timestamp": base + 25800, "message": "INFO:     Shutting down"},
            ],
            "/aws/bedrock-agentcore/runtimes/paper_qa_prod_runtime-abc-DEFAULT": [
                {"timestamp": base + 30800, "message": "Traceback (most recent call last):"},
                {"timestamp": base + 30800, "message": '  File "/app/embedder.py", line 501, in _post_json'},
                {"timestamp": base + 30800, "message": "StorageError: HTTP 503: content safety screening is temporarily unavailable"},
            ],
        }
    )

    resp = build_trace_timeline(
        trace,
        logs_client=fake_logs,
        bff_log_group="/aws/ecs/paper-qa-prod-bff",
        agentcore_log_group_prefix="/aws/bedrock-agentcore/runtimes/",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper_qa_prod_runtime-abc",
    )
    assert resp.cloudwatch_enabled is True and len(resp.cloudwatch_log_groups) == 2
    assert not any("/ping" in e.event for e in resp.entries)
    assert resp.entries[0].source == "BFF ECS" and resp.entries[0].offset_ms == -5000
    assert any(e.level == "warn" and "Shutting down" in e.event for e in resp.entries)
    tb = [e for e in resp.entries if "StorageError: HTTP 503" in e.event]
    assert len(tb) == 1 and tb[0].details is not None and "Traceback" in tb[0].details

    # BFF endpoint returns merged timeline (200) and 404 for unknown trace
    trace_store = LocalTraceStore(tmp_path)
    trace_store.save(trace)
    monkeypatch.setenv("BFF_LOG_GROUP_NAME", "/aws/ecs/paper-qa-prod-bff")
    monkeypatch.delenv("AGENTCORE_LOG_GROUP_PREFIX", raising=False)
    bff_client = TestClient(
        create_bff_app(
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper_qa_prod_runtime-abc",
            require_auth=False,
            paper_store=create_local_dynamodb_paper_store(tmp_path),
            trace_store=trace_store,
            logs_client=fake_logs,
        )
    )
    body = bff_client.get(f"/api/traces/{trace.trace_id}/timeline").json()
    assert any(e["source"] == "BFF ECS" and "upload-url" in e["event"] for e in body["entries"])
    assert any(e["source"] == "Decision 1" for e in body["entries"])
    assert bff_client.get("/api/traces/nonexistent/timeline").status_code == 404


def test_bm25_detailed_tokenization_and_index_inspection() -> None:
    tok = tokenize_detailed("The COVID-19 study showed BRCA1 p<0.05 effects")
    assert "the" in tok["removed_stopwords"] and "covid-19" in tok["tokens"]
    assert {"covid", "19"} <= set(tok["expanded_sub_tokens"])

    index = BM25Index(
        [
            LexicalDocument("memory/papers/k1", "BRCA1 mutations raise breast cancer risk.", {"paper_id": "p1"}),
            LexicalDocument("memory/papers/k2", "Sleep improves declarative memory consolidation.", {"paper_id": "p2"}),
        ]
    )
    summary = index.inspect_index(top_terms_limit=20)
    assert summary["corpus_stats"]["doc_count"] == 2 and summary["corpus_stats"]["vocab_size"] > 0

    qa, hits = index.search_explained("BRCA1 mutations unknownterm", top_k=5)
    assert any(t["term"] == "brca1" for t in qa["matched_terms"]) and "unknownterm" in qa["oov_terms"]
    assert len(hits) == 1 and hits[0][0].key == "memory/papers/k1" and hits[0][1] > 0
    doc_diag = index.inspect_document("memory/papers/k1")
    assert doc_diag is not None and any(t["term"] == "brca1" for t in doc_diag["top_terms"])


@pytest.mark.asyncio
async def test_rag_evals_search_trace_lazy_overview_and_reranker_fail_open(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(
        tmp_path / "full",
        embedder=_DistractorEmbedder(),
        reranker=_PromotingReranker(prefer="BRCA1"),
        rerank_candidates=4,
        bm25_candidates=4,
    )
    doc = parse_paper_bytes(b"BRCA1 germline variants predict PARP inhibitor response.", filename="brca1.txt")
    doc.metadata.title = "BRCA1 PARP Trial"
    doc.metadata.analysis = PaperAnalysis(title="BRCA1 PARP Trial", summary="BRCA1 trial.", topics=["BRCA1"])
    doc.metadata.status = "processed"
    await store.asave(doc)
    brca_id = doc.metadata.paper_id
    for i in range(3):
        d = parse_paper_bytes(f"Distractor oncology note {i}.".encode(), filename=f"d{i}.txt")
        d.metadata.title = f"Distractor {i}"
        await store.asave(d)

    entries, trace = await store.asearch_memory_with_trace(
        "BRCA1 PARP", max_search_results=3, mode="hybrid", trace_source="rag_eval_playground"
    )
    assert len(entries) == 3 and trace.reranker_used is True and trace.reranked_results[0].paper_id == brca_id
    assert len(trace.vector_results) > 0 and len(trace.bm25_results) > 0 and trace.latency.total_ms >= 0
    assert (await store.alist_rag_searches(limit=5))[0].search_id == trace.search_id

    # Lazy overview (include_chunks=False) vs capped overview (chunk_limit=1) vs full overview
    fast_ov = await store.abuild_rag_evals_overview(include_chunks=False, search_limit=5)
    assert fast_ov["chunks"] == [] and fast_ov["total_chunks"] >= 8
    capped_ov = await store.abuild_rag_evals_overview(include_chunks=True, chunk_limit=1)
    assert len(capped_ov["chunks"]) == 1 and capped_ov["chunks_truncated"] is True
    full_ov = await store.abuild_rag_evals_overview()
    brca_doc = next(d for d in full_ov["documents"] if d["paper_id"] == brca_id)
    assert brca_doc["in_sync"] is True and full_ov["database_structure"]["vector_index"]["dimensions"] == DIMS

    # Keyword mode skips reranker completely; semantic/hybrid fail open on reranker crash
    class _ExplodingReranker:
        model_id = "broken/reranker"
        calls = 0

        async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
            self.calls += 1
            raise RuntimeError("OpenRouter 503")

    err_rr = _ExplodingReranker()
    err_store = create_local_dynamodb_paper_store(tmp_path / "err", embedder=LocalHashEmbedder(dimensions=16), reranker=err_rr)
    await err_store.asave(parse_paper_bytes(b"RAG-Sequence vs RAG-Token retrieval.", filename="rag.txt"))

    _, kw_trace = await err_store.asearch_memory_with_trace("RAG-Sequence", max_search_results=5, mode="keyword", record_trace=False)
    assert kw_trace.reranker_used is False and err_rr.calls == 0
    for mode in ("semantic", "hybrid"):
        res_entries, res_trace = await err_store.asearch_memory_with_trace("RAG-Sequence", max_search_results=5, mode=mode, record_trace=False)
        assert len(res_entries) >= 1 and res_trace.reranker_used is False
    assert err_rr.calls == 2


def test_bff_rag_evals_endpoints_and_auth(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(
        tmp_path, embedder=_DistractorEmbedder(), reranker=_PromotingReranker(prefer="CRISPR")
    )
    doc = parse_paper_bytes(b"CRISPR-Cas9 base editing achieved 92% efficiency in T cells.", filename="crispr.txt")
    doc.metadata.title = "CRISPR Base Editing"
    doc.metadata.status = "processed"
    store.save(doc)

    class _RoleVerifier:
        verifies_cryptographically = True

        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer admin-jwt":
                return AuthenticatedUser(user_id="admin-1", email="admin@example.com")
            if authorization == "Bearer user-jwt":
                return AuthenticatedUser(user_id="user-1", email="user@example.com")
            raise HTTPException(status_code=401, detail="Unauthorized")

    from fastapi import HTTPException
    from paper_core.auth import AuthenticatedUser

    bff_client = TestClient(
        create_bff_app(
            aws_region="eu-north-1",
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
            require_auth=True,
            jwt_verifier=_RoleVerifier(),  # type: ignore[arg-type]
            bootstrap_admin_user_ids={"admin-1"},
            agentcore_client=type("D", (), {"invoke_agent_runtime": lambda self, **kw: {"response": b"{}"}})(),
            paper_store=store,
            trace_store=LocalTraceStore(tmp_path),
        )
    )

    assert bff_client.get("/api/rag-evals/overview").status_code == 401
    assert bff_client.get("/api/rag-evals/searches").status_code == 401
    assert bff_client.post("/api/rag-evals/search", json={"query": "CRISPR"}).status_code == 401
    assert bff_client.post("/api/rag-evals/bm25/tokenize", json={"text": "CRISPR"}).status_code == 401

    # Regular signed-in user receives 404 (admin endpoints stay invisible)
    user_headers = {"Authorization": "Bearer user-jwt"}
    assert bff_client.get("/api/rag-evals/overview", headers=user_headers).status_code == 404
    assert bff_client.post("/api/rag-evals/bm25/tokenize", headers=user_headers, json={"text": "CRISPR"}).status_code == 404

    headers = {"Authorization": "Bearer admin-jwt"}
    tok = bff_client.post("/api/rag-evals/bm25/tokenize", headers=headers, json={"text": "CRISPR-Cas9 in cells"}).json()
    assert "crispr-cas9" in tok["tokens"] and "in" in tok["removed_stopwords"]

    run = bff_client.post("/api/rag-evals/search", headers=headers, json={"query": "CRISPR-Cas9", "mode": "hybrid", "top_k": 3}).json()
    assert len(run["vector_results"]) >= 1 and len(run["bm25_results"]) >= 1 and len(run["reranked_results"]) >= 1

    ov = bff_client.get("/api/rag-evals/overview", headers=headers).json()
    assert len(ov["documents"]) == 1 and len(ov["chunks"]) >= 2
    assert len(bff_client.get("/api/rag-evals/searches", headers=headers).json()) == 1


def test_agents_overview_catalog_and_trace_agent_filtering(tmp_path: Path) -> None:
    import json

    custom_skill = Skill(
        name="custom-audit",
        description="Audit paper reproducibility.",
        instructions="# Reproducibility Audit\nCheck code links and seeds.",
    )
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_download_agent=False,
        enable_paper_search_mcp=False,
        sandbox_backend="none",
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(
            cfg,
            orchestrator_responder=lambda _m, _t, _p: {"text": "Done."},
        ),
        skills=[*cfg.agent_skills_dirs_list, custom_skill],
        paper_search_mcp_client=None,
    )
    client = TestClient(
        create_agent_app(settings=cfg, paper_store=store, trace_store=trace_store, agent_system=system)
    )

    # 1. GET /agents returns full catalog of all 7 agents, live prompts, tools, and loaded skills
    resp = client.get("/agents")
    assert resp.status_code == 200
    overview = resp.json()
    agents_by_id = {a["agent_id"]: a for a in overview["agents"]}
    expected_ids = {
        "paper_agent",
        "paper_download_agent",
        "reference_crawler_agent",
        "image_generation_agent",
        "fact_extractor",
        "fact_synthesizer",
        "decision_model",
    }
    assert expected_ids <= set(agents_by_id.keys())

    # Reflects live feature flags and prompts
    paper_agent = agents_by_id["paper_agent"]
    assert paper_agent["display_name"] == "Main Agent"
    assert "Main Agent" in paper_agent["system_prompt"]
    assert "Paper Research Agent" not in paper_agent["system_prompt"]
    tools_by_name = {t["name"]: t for t in paper_agent["tools"]}
    assert tools_by_name["search_papers"]["enabled"] is True
    assert tools_by_name["acquire_paper"]["enabled"] is False
    assert tools_by_name["acquire_paper"]["delegates_to_agent"] == "paper_download_agent"
    assert tools_by_name["python_repl"]["enabled"] is False
    assert agents_by_id["paper_download_agent"]["enabled"] is False
    assert agents_by_id["decision_model"]["enabled"] is False

    # Bundled + custom skills included with instructions
    skills_by_name = {s["name"]: s for s in overview["skills"]}
    assert "custom-audit" in skills_by_name
    assert "Check code links and seeds." in skills_by_name["custom-audit"]["instructions"]
    assert "custom-audit" in paper_agent["skill_names"]
    assert "interactive-learning" in skills_by_name

    # 2. POST /invocations action="list_agents" returns the same catalog for BFF/AgentCore proxy
    inv_resp = client.post("/invocations", json={"action": "list_agents"})
    assert inv_resp.status_code == 200
    assert len(inv_resp.json()["agents_overview"]["agents"]) == len(overview["agents"])

    # 3. Saved traces populate primary_agent + agents and support ?agent= filtering (including legacy aliases)
    assert client.post("/invocations", json={"prompt": "Hello!", "session_id": "s-agent-filter"}).status_code == 200
    trace_store.save(
        ExecutionTraceRecord(
            trace_id="legacy-crawl-1",
            action="crawl_references",
            status="ok",
            input_summary="crawl_references:p1",
            events=[
                {
                    "timestamp_ms": 120.0,
                    "agent_name": "reference_crawler",
                    "layer": "tool",
                    "event_name": "ReferenceCrawlDiscovered",
                    "details": {"discovered_count": 3},
                }
            ],
        )
    )
    trace_store.save(
        ExecutionTraceRecord(
            trace_id="img-trace-1",
            action="generate_image",
            status="ok",
            primary_agent="image_generation_agent",
            agents=["image_generation_agent"],
            input_summary="draw diagram",
        )
    )

    all_traces = client.get("/traces").json()
    assert len(all_traces) == 3
    ask_trace = next(t for t in all_traces if t["action"] == "ask")
    assert ask_trace["primary_agent"] == "paper_agent"
    assert "paper_agent" in ask_trace["agents"]

    crawler_traces = client.get("/traces?agent=reference_crawler_agent").json()
    assert [t["trace_id"] for t in crawler_traces] == ["legacy-crawl-1"]

    img_traces = client.get("/traces?agent=image_generation_agent").json()
    assert [t["trace_id"] for t in img_traces] == ["img-trace-1"]

    # 4. SharedWorkingMemory.merge_child_trace merges specialist prompt, events, and thinking steps
    parent_wm = SharedWorkingMemory()
    child_wm = SharedWorkingMemory()
    child_wm.set_system_prompt("Specialist system prompt")
    child_wm.record_trace("image_generation_agent", "tool", "generate_flux_image", attempt=1)
    child_wm.record_thinking_step(agent_name="image_generation_agent", text="Checking lighting.")
    parent_wm.merge_child_trace(child_wm)
    assert parent_wm.get_system_prompt() == "Specialist system prompt"
    assert any(e.agent_name == "image_generation_agent" for e in parent_wm.get_trace())
    assert len(parent_wm.get_thinking_steps()) == 1

    # 5. BFF /api/agents proxies action="list_agents", caches result, enforces auth, and filters /api/traces?agent=
    runtime_calls: list[dict[str, Any]] = []

    class _AgentsFakeRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            runtime_calls.append(payload)
            return {
                "response": json.dumps(
                    {"agents_overview": overview}
                ).encode("utf-8")
            }

    from fastapi import HTTPException
    from paper_core.auth import AuthenticatedUser

    class _AgentsRoleVerifier:
        verifies_cryptographically = True

        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer admin-jwt":
                return AuthenticatedUser(user_id="admin-1", email="admin@example.com")
            if authorization == "Bearer user-jwt":
                return AuthenticatedUser(user_id="user-1", email="user@example.com")
            raise HTTPException(status_code=401, detail="Unauthorized")

    bff_client = TestClient(
        create_bff_app(
            aws_region="eu-north-1",
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
            require_auth=True,
            jwt_verifier=_AgentsRoleVerifier(),  # type: ignore[arg-type]
            bootstrap_admin_user_ids={"admin-1"},
            agentcore_client=_AgentsFakeRuntime(),
            paper_store=store,
            trace_store=trace_store,
        )
    )
    assert bff_client.get("/api/agents").status_code == 401
    assert bff_client.get("/api/agents", headers={"Authorization": "Bearer user-jwt"}).status_code == 404
    headers = {"Authorization": "Bearer admin-jwt"}

    first = bff_client.get("/api/agents", headers=headers)
    assert first.status_code == 200
    assert len(first.json()["agents"]) == len(overview["agents"])
    assert len(runtime_calls) == 1 and runtime_calls[0]["action"] == "list_agents"

    # Second call uses BFF 60s cache; ?refresh=true bypasses cache
    assert bff_client.get("/api/agents", headers=headers).status_code == 200
    assert len(runtime_calls) == 1
    assert bff_client.get("/api/agents?refresh=true", headers=headers).status_code == 200
    assert len(runtime_calls) == 2

    bff_filtered = bff_client.get("/api/traces?agent=reference_crawler_agent", headers=headers)
    assert bff_filtered.status_code == 200
    assert [t["trace_id"] for t in bff_filtered.json()] == ["legacy-crawl-1"]


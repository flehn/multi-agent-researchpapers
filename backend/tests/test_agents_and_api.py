"""End-to-end tests for the single unified Paper Agent (links, rejections, uploads, Q&A, traces)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import httpx
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from conftest import StubModelFactory, latest_turn_prompt_and_results
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.traces import LocalTraceStore
from test_parser_and_store import _build_minimal_pdf


def _extract_paper_id_from_search_result(raw_text: str) -> str:
    """Extract paper_id from Strands MemoryManager search_papers toolResult text."""
    try:
        parsed = json.loads(raw_text)
    except Exception:
        parsed = ast.literal_eval(raw_text)
    if isinstance(parsed, list) and parsed:
        first = parsed[0]
        if isinstance(first, dict):
            meta = first.get("metadata") or {}
            if meta.get("paper_id"):
                return str(meta["paper_id"])
    match = re.search(r"Paper ID:\s*([A-Za-z0-9_-]+)", raw_text)
    assert match is not None, f"Could not extract paper_id from search_papers result: {raw_text}"
    return match.group(1)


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
        return {"text": "Verified research paper and saved to DynamoDBStorage."}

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

    # Direct Q&A flow: ONLY strands-dynamodb-storage retrieval (search_papers + read_paper)
    assert "search_papers" in tool_names and "read_paper" in tool_names
    assert "list_papers" not in tool_names and "get_paper_overview" not in tool_names
    assert "web_fetch" in tool_names
    assert "read_paper_pages" not in tool_names and "grep_paper" not in tool_names
    assert "inspect_webpage" in tool_names
    if "search_papers" not in results:
        return {
            "tool_calls": [
                {"name": "search_papers", "input": {"query": "FlashAttention SRAM tiling HBM"}}
            ]
        }
    pid = _extract_paper_id_from_search_result(results["search_papers"][-1])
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
    cfg = Settings(data_dir=str(tmp_path), model_provider="gemini")
    store = create_local_dynamodb_paper_store(tmp_path)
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


def test_structured_ui_answer_and_study_quality_rating(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path))
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    def structured_responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {spec["name"] for spec in tool_specs}

        if prompt.startswith("Evaluate this uploaded"):
            if "save_paper" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "save_paper",
                            "input": {
                                "title": "Sleep and Memory Consolidation",
                                "authors": ["A. Researcher", "B. Scientist"],
                                "summary": "Tested whether a full night of sleep improves word recall.",
                                "key_findings": ["Participants who slept recalled 22% more words."],
                                "topics": ["sleep", "memory"],
                                "study_type": "Randomized Controlled Trial",
                                "sample_size": "180 healthy adults",
                                "main_approach": "Randomly split volunteers into sleep vs. awake groups.",
                                "limitations": ["Only tested young adults over 24 hours."],
                            },
                        }
                    ]
                }
            return {"text": "Saved study."}

        assert "present_answer" in tool_names
        assert "search_papers" in tool_names and "list_papers" not in tool_names
        if "search_papers" not in results:
            return {
                "tool_calls": [
                    {"name": "search_papers", "input": {"query": "sleep memory consolidation"}}
                ]
            }
        pid = _extract_paper_id_from_search_result(results["search_papers"][-1])
        if "read_paper" not in results:
            return {"tool_calls": [{"name": "read_paper", "input": {"paper_id": pid}}]}
        if "present_answer" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "present_answer",
                        "input": {
                            "short_answer": "Yes — getting a full night of sleep helps your brain lock in new memories.",
                            "confidence_level": "Strong",
                            "confidence_summary": "Backed by a randomized controlled experiment, though it only lasted 24 hours.",
                            "simple_explanation": [
                                {
                                    "title": "Your brain replays what you learned",
                                    "explanation": "While you sleep, your brain practices new information so it sticks better the next morning.",
                                }
                            ],
                            "everyday_analogy": "Think of sleep like clicking 'Save' on a document after typing it.",
                            "key_takeaways": [
                                "People who slept remembered 22% more words than people who stayed awake."
                            ],
                            "glossary": [
                                {
                                    "term": "Randomized Controlled Trial",
                                    "plain_meaning": "A fair test where people are split into groups by chance so we can see true cause and effect.",
                                }
                            ],
                            "paper_evaluations": [
                                {
                                    "paper_id": pid,
                                    "paper_title": "Sleep and Memory Consolidation",
                                    "authors_or_year": "Researcher & Scientist",
                                    "relevance_stance": "supports",
                                    "evidence_rating": 4,
                                    "evidence_rating_label": "Strong Causal Experiment",
                                    "study_design": "RCT",
                                    "study_design_label": "Randomized Controlled Trial",
                                    "proves_causation": True,
                                    "sample_size": "180 healthy adults",
                                    "sample_adequacy": "moderate",
                                    "sample_adequacy_note": "Large enough for clear short-term differences, though only young adults were tested.",
                                    "main_approach": "Volunteers learned word pairs and were randomly assigned to sleep or stay awake before a recall test.",
                                    "main_findings": ["Sleep group recalled 22% more words after 24 hours."],
                                    "limitations": [
                                        "Only tested young healthy adults.",
                                        "Did not measure memory beyond 24 hours.",
                                    ],
                                    "rating_rationale": "Random assignment establishes cause and effect, but the short timeframe keeps it at 4/5.",
                                    "citation_pages": ["p. 1"],
                                }
                            ],
                            "follow_up_questions": ["Does a short nap give the same benefit as a full night?"],
                        },
                    }
                ]
            }
        return {"text": "Yes — a full night of sleep helps your brain lock in new memories."}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=structured_responder),
    )
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=trace_store,
        agent_system=system,
    )
    client = TestClient(app)

    upload = client.post(
        "/papers/upload",
        files={
            "file": (
                "sleep_rct.txt",
                b"Randomized trial of 180 adults showing 22% better word recall after sleep.",
                "text/plain",
            )
        },
    )
    assert upload.status_code == 200
    paper_meta = upload.json()
    assert paper_meta["analysis"]["study_type"] == "Randomized Controlled Trial"
    assert paper_meta["analysis"]["sample_size"] == "180 healthy adults"
    assert paper_meta["analysis"]["limitations"] == ["Only tested young adults over 24 hours."]

    ask = client.post(
        "/invocations",
        json={"prompt": "Does sleep actually help me remember what I study?", "session_id": "sess-ui"},
    )
    assert ask.status_code == 200
    body = ask.json()
    sa = body["structured_answer"]
    assert sa is not None
    assert sa["confidence_level"] == "strong"
    assert sa["short_answer"].startswith("Yes")
    assert len(sa["simple_explanation"]) == 1
    assert sa["everyday_analogy"].startswith("Think of sleep")
    assert len(sa["glossary"]) == 1
    assert len(sa["paper_evaluations"]) == 1
    ev = sa["paper_evaluations"][0]
    assert ev["study_design"] == "causal_experiment"
    assert ev["proves_causation"] is True
    assert ev["evidence_rating"] == 4
    assert ev["sample_adequacy"] == "moderate"
    assert len(ev["limitations"]) == 2

    # Paper text search matches both title/metadata and full-text body with snippet
    pid = paper_meta["paper_id"]
    search_title = client.get("/papers/search", params={"q": "Memory Consolidation"})
    assert search_title.status_code == 200
    assert len(search_title.json()) == 1
    assert search_title.json()[0]["paper"]["paper_id"] == pid

    search_body = client.get("/papers/search", params={"q": "22% better word recall"})
    assert search_body.status_code == 200
    assert len(search_body.json()) == 1
    assert search_body.json()[0]["paper"]["paper_id"] == pid
    assert "word recall" in search_body.json()[0]["snippet"].lower()

    # Paper document view + inline raw file serving
    doc_res = client.get(f"/papers/{pid}/document")
    assert doc_res.status_code == 200
    doc_payload = doc_res.json()
    assert doc_payload["metadata"]["paper_id"] == pid
    assert "22% better word recall" in doc_payload["full_text"]

    file_res = client.get(f"/papers/{pid}/file")
    assert file_res.status_code == 200
    assert "inline;" in file_res.headers.get("content-disposition", "")
    assert b"22% better word recall" in file_res.content

    # SSE streaming (/invocations/stream and /invocations with stream=True)
    for endpoint, req_body in [
        ("/invocations/stream", {"prompt": "Does sleep help?", "session_id": "sess-sse-1"}),
        ("/invocations", {"prompt": "Does sleep help?", "session_id": "sess-sse-2", "stream": True}),
    ]:
        with client.stream("POST", endpoint, json=req_body) as stream_res:
            assert stream_res.status_code == 200
            assert "text/event-stream" in stream_res.headers.get("content-type", "")
            raw_sse = "".join(stream_res.iter_text())

        events = []
        for frame in raw_sse.split("\n\n"):
            for line in frame.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        event_types = [e["type"] for e in events]
        assert "status" in event_types
        assert "thinking" in event_types
        assert "tool_start" in event_types
        assert "tool_end" in event_types
        assert "structured_answer" in event_types
        assert "text_delta" in event_types
        assert event_types[-1] == "done"
        done_ev = events[-1]
        assert done_ev["structured_answer"]["confidence_level"] == "strong"


def test_traces_capture_system_prompt_loaded_skills_and_thinking_steps(tmp_path: Path) -> None:
    from app.agents.models import ModelProviderFactory
    from paper_core.traces import DynamoDBTraceStore, ExecutionTraceRecord
    from strands.vended_plugins.skills import Skill

    # 1. Verify GeminiModel enables include_thoughts=True so thought summaries are returned
    gemini_cfg = Settings(
        data_dir=str(tmp_path),
        model_provider="gemini",
        gemini_api_key="test-key-123",
        gemini_thinking_level="low",
    )
    gemini_model = ModelProviderFactory(gemini_cfg).build(role="orchestrator")
    thinking_cfg = gemini_model.get_config()["params"]["thinking_config"]
    assert thinking_cfg == {"thinking_level": "low", "include_thoughts": True}

    # 2. Configure two skills (one filesystem SKILL.md, one inline Skill)
    skill_dir = tmp_path / "skills" / "study-rigor"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: study-rigor\n"
        "description: Audit study design, randomization, and sample adequacy.\n"
        "---\n"
        "# Study Rigor\n"
        "Always distinguish randomized experiments from observational correlations.\n",
        encoding="utf-8",
    )
    inline_skill = Skill(
        name="plain-english-glossary",
        description="Translate technical jargon into everyday vocabulary.",
        instructions="Define every statistical or domain term in simple words.",
    )

    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    def thinking_and_skills_responder(
        messages: Any, tool_specs: list[Any], sys_prompt: str
    ) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {spec["name"] for spec in tool_specs}
        assert "skills" in tool_names
        assert "<available_skills>" in sys_prompt
        if "skills" not in results:
            return {
                "thinking": "Step 1: Activate the study-rigor skill before evaluating the claim.",
                "tool_calls": [{"name": "skills", "input": {"skill_name": "study-rigor"}}],
            }
        return {
            "thinking": "Step 2: Now that study-rigor is active, synthesize a concise plain-English answer.",
            "text": "Checked study rigor using the loaded skill.",
        }

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=thinking_and_skills_responder),
        skills=[str(tmp_path / "skills"), inline_skill],
    )
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=trace_store,
        agent_system=system,
    )
    client = TestClient(app)

    # Non-streaming invocation
    res = client.post(
        "/invocations",
        json={"prompt": "Is this study causal?", "session_id": "sess-trace-fields-1"},
    )
    assert res.status_code == 200

    # Streaming invocation
    with client.stream(
        "POST",
        "/invocations/stream",
        json={"prompt": "Is this study causal?", "session_id": "sess-trace-fields-2"},
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_sse = "".join(stream_res.iter_text())
    assert '"type": "thinking_delta"' in raw_sse

    traces_res = client.get("/traces")
    assert traces_res.status_code == 200
    traces = traces_res.json()
    assert len(traces) == 2

    for trace in traces:
        # System prompt includes both base instructions and AgentSkills XML
        assert "Paper Research Agent" in trace["system_prompt"]
        assert "<available_skills>" in trace["system_prompt"]
        assert "study-rigor" in trace["system_prompt"]

        # Loaded skills reflect both skills, with study-rigor marked activated
        skills_by_name = {s["name"]: s for s in trace["loaded_skills"]}
        assert set(skills_by_name.keys()) == {"study-rigor", "plain-english-glossary"}
        assert skills_by_name["study-rigor"]["status"] == "activated"
        assert "randomization" in skills_by_name["study-rigor"]["description"].lower()
        assert "observational correlations" in skills_by_name["study-rigor"]["instructions"]
        assert skills_by_name["plain-english-glossary"]["status"] == "available"

        # Thinking steps capture both cycles in order with tool decisions
        steps = trace["thinking_steps"]
        assert len(steps) == 2
        assert steps[0]["step"] == 1
        assert steps[0]["cycle"] == 1
        assert steps[0]["phase"] == "model_reasoning"
        assert "Activate the study-rigor skill" in steps[0]["text"]
        assert steps[0]["next_tools"] == ["skills"]
        assert steps[0]["stop_reason"] == "tool_use"
        assert steps[1]["step"] == 2
        assert steps[1]["cycle"] == 2
        assert "synthesize a concise" in steps[1]["text"]
        assert steps[1]["next_tools"] == []
        assert steps[1]["stop_reason"] == "end_turn"

        # Chronological events also include ThinkingStep entries
        thinking_events = [e for e in trace["events"] if e["event_name"] == "ThinkingStep"]
        assert len(thinking_events) == 2
        assert all(e["layer"] == "thinking" for e in thinking_events)

        # Session state (ctx + conversation + agent_state) is captured on every trace
        session_state = trace["session_state"]
        assert "invocation_context" in session_state
        assert session_state["invocation_context"]["session_id"] == trace["session_id"]
        assert "conversation" in session_state
        assert session_state["conversation"]["message_count"] >= 2
        assert isinstance(trace["notebooks"], dict)
        assert isinstance(trace["stash"], dict)

    # 3. Verify DynamoDBTraceStore preserves and caps the new trace fields
    saved_items: dict[str, dict[str, Any]] = {}

    class FakeTable:
        def put_item(self, Item: dict[str, Any]) -> None:
            saved_items[Item["PK"]] = Item

        def get_item(self, Key: dict[str, Any]) -> dict[str, Any]:
            item = saved_items.get(Key["PK"])
            return {"Item": item} if item is not None else {}

    class FakeDDB:
        def Table(self, _name: str) -> FakeTable:
            return FakeTable()

    ddb_store = DynamoDBTraceStore(table_name="test-table", dynamodb_resource=FakeDDB())
    raw_record = ExecutionTraceRecord.model_validate(traces[0]).model_copy(
        update={
            "notebooks": {"research_plan": "- Compare RCTs\n- Check sample size"},
            "stash": {"custom_var": {"value": {"k": 1}, "author": "paper_agent"}},
        }
    )
    ddb_store.save(raw_record)
    reloaded = ddb_store.get(raw_record.trace_id)
    assert reloaded is not None
    assert reloaded.system_prompt == raw_record.system_prompt
    assert reloaded.loaded_skills == raw_record.loaded_skills
    assert reloaded.thinking_steps == raw_record.thinking_steps
    assert reloaded.notebooks == {"research_plan": "- Compare RCTs\n- Check sample size"}
    assert reloaded.session_state == raw_record.session_state
    assert reloaded.stash == {"custom_var": {"value": {"k": 1}, "author": "paper_agent"}}





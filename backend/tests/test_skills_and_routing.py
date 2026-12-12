"""Tests for minimal system prompt, bundled skills, and Decision 1 skill pre-activation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.agents.decisions import QueryRoutingDecision
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from conftest import StubModelFactory
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.traces import LocalTraceStore


class _StubDecisionService:
    def __init__(self, *, load_learning_skill: bool) -> None:
        self._load_learning_skill = load_learning_skill

    async def route_and_select_papers(self, **kwargs: Any) -> QueryRoutingDecision:
        return QueryRoutingDecision(
            route="single_paper_low_thinking",
            route_confidence=0.92,
            thinking_level="low",
            load_learning_skill=self._load_learning_skill,
            learning_skill_prob=0.91 if self._load_learning_skill else 0.12,
            latency_ms=42,
        )

    async def verify_answer_claims(self, **kwargs: Any) -> None:
        return None


def _make_system(
    tmp_path: Path,
    *,
    responder: Any,
    decision_service: Any | None = None,
) -> tuple[AgentSystemFactory, LocalTraceStore]:
    store = create_local_dynamodb_paper_store(tmp_path)
    traces = LocalTraceStore(tmp_path)
    settings = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=decision_service is not None,
        enable_web_search=False,
        enable_sandbox=False,
    )
    system = AgentSystemFactory(
        settings=settings,
        paper_store=store,
        trace_store=traces,
        model_factory=StubModelFactory(settings, orchestrator_responder=responder),
        decision_service=decision_service,
    )
    return system, traces


def test_bundled_skills_include_paper_ingestion_and_interactive_learning(tmp_path: Path) -> None:
    system, _ = _make_system(tmp_path, responder=lambda m, s, sp: {"text": "ok"})
    names = {getattr(s, "name", "") for s in system._skills}
    assert {
        "paper-ingestion",
        "interactive-learning",
        "literature-review",
        "structured-extraction",
        "quantitative-analysis",
    } <= names


@pytest.mark.asyncio
async def test_ask_preactivates_interactive_learning_when_decision_requests_it(
    tmp_path: Path,
) -> None:
    captured_prompt: dict[str, str] = {}

    def responder(messages: list[Any], specs: list[Any], system_prompt: str) -> dict[str, Any]:
        captured_prompt["sp"] = system_prompt
        return {"text": "Here is a simple explanation."}

    system, traces = _make_system(
        tmp_path,
        responder=responder,
        decision_service=_StubDecisionService(load_learning_skill=True),
    )

    await system.invoke(
        "Teach me how diffusion world models work from scratch.",
        session_id="s-learn",
        user_id="u1",
    )
    trace = traces.list_traces(limit=1)[0]

    assert '<active_skill name="interactive-learning">' in captured_prompt["sp"]
    assert "notebook" in captured_prompt["sp"].lower()
    assert "user interests" in captured_prompt["sp"].lower()
    skills_by_name = {s["name"]: s for s in trace.loaded_skills}
    assert skills_by_name["interactive-learning"]["status"] == "activated"
    assert trace.metrics["decisions"]["routing"]["load_learning_skill"] is True


@pytest.mark.asyncio
async def test_ask_does_not_preactivate_learning_skill_when_decision_is_false(
    tmp_path: Path,
) -> None:
    captured_prompt: dict[str, str] = {}

    def responder(messages: list[Any], specs: list[Any], system_prompt: str) -> dict[str, Any]:
        captured_prompt["sp"] = system_prompt
        return {"text": "Listed papers."}

    system, traces = _make_system(
        tmp_path,
        responder=responder,
        decision_service=_StubDecisionService(load_learning_skill=False),
    )

    await system.invoke(
        "Export all stored papers as BibTeX.",
        session_id="s-bib",
        user_id="u1",
    )
    trace = traces.list_traces(limit=1)[0]

    assert '<active_skill name="interactive-learning">' not in captured_prompt["sp"]
    # Core prompt stays lean (well below the old ~7,500 char monolithic prompt)
    assert len(captured_prompt["sp"]) < 3000
    skills_by_name = {s["name"]: s for s in trace.loaded_skills}
    assert skills_by_name["interactive-learning"]["status"] == "available"


@pytest.mark.asyncio
async def test_ingest_upload_preactivates_paper_ingestion_and_attaches_notebook(
    tmp_path: Path,
) -> None:
    import base64

    captured: dict[str, Any] = {}

    def responder(messages: list[Any], specs: list[Any], system_prompt: str) -> dict[str, Any]:
        captured["sp"] = system_prompt
        captured["tools"] = [spec["name"] for spec in specs]
        return {"text": "Poster alone is not enough; full PDF could not be retrieved."}

    system, traces = _make_system(tmp_path, responder=responder)
    tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    await system.ingest_upload(
        raw_bytes=tiny_png,
        filename="diamond_poster.png",
        content_type="image/png",
    )
    trace = traces.list_traces(limit=1)[0]

    assert "sp" in captured, f"Model was not called; trace.error={trace.error}"
    assert '<active_skill name="paper-ingestion">' in captured["sp"]
    assert "notebook" in captured["tools"]
    skills_by_name = {s["name"]: s for s in trace.loaded_skills}
    assert skills_by_name["paper-ingestion"]["status"] == "activated"

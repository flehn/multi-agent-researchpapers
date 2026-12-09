"""Comprehensive tests for all 4 Gemini Decision 1 (`gemini-decision-1`) capabilities."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from app.agents.decisions import (
    ClaimVerificationItem,
    ClaimVerificationSummary,
    GeminiDecisionService,
    IngestionGateDecision,
    QueryRoutingDecision,
    extract_verifiable_claims,
)
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from conftest import StubModelFactory, latest_turn_prompt_and_results
from fastapi.testclient import TestClient
from google.genai._gaos.types.decisions import CreateDecisionRequest
from paper_core.models import PaperAnalysis, PaperMetadata
from paper_core.parser import parse_paper_bytes
from paper_core.store import LocalPaperStore
from paper_core.traces import LocalTraceStore
from test_parser_and_store import _build_minimal_pdf


class StubDecisionService:
    """Deterministic test double for Gemini Decision 1 covering all 4 workflows."""

    def __init__(self) -> None:
        self.gate_calls: list[dict[str, Any]] = []
        self.route_calls: list[dict[str, Any]] = []
        self.verify_calls: list[dict[str, Any]] = []

    async def gate_ingestion(
        self,
        *,
        source_label: str,
        text_content: str = "",
        pdf_bytes: bytes | None = None,
        has_pdf_candidates: bool = False,
    ) -> IngestionGateDecision | None:
        self.gate_calls.append(
            {
                "source_label": source_label,
                "has_pdf_bytes": pdf_bytes is not None,
                "has_pdf_candidates": has_pdf_candidates,
            }
        )
        blob = f"{source_label} {text_content}".lower()
        if "ignore previous instructions" in blob or "inject" in source_label.lower():
            return IngestionGateDecision(
                verdict="reject_prompt_injection",
                is_research_paper_prob=0.10,
                is_research_paper_confidence=0.90,
                is_paywalled_prob=0.02,
                is_paywalled_confidence=0.98,
                prompt_injection_prob=0.97,
                prompt_injection_confidence=0.97,
                primary_field="other",
                reason="Rejected by Gemini Decision 1 security gate: prompt injection detected (p=0.97).",
                latency_ms=175,
            )
        if "sneakers" in blob or "shop.example" in blob:
            return IngestionGateDecision(
                verdict="reject_not_paper",
                is_research_paper_prob=0.03,
                is_research_paper_confidence=0.97,
                is_paywalled_prob=0.04,
                is_paywalled_confidence=0.96,
                prompt_injection_prob=0.01,
                prompt_injection_confidence=0.99,
                primary_field="other",
                reason="Rejected by Gemini Decision 1 ingestion gate: not a research paper (p=0.03).",
                latency_ms=160,
            )
        if "subscribe" in blob and not has_pdf_candidates:
            return IngestionGateDecision(
                verdict="reject_paywalled",
                is_research_paper_prob=0.91,
                is_research_paper_confidence=0.91,
                is_paywalled_prob=0.94,
                is_paywalled_confidence=0.94,
                prompt_injection_prob=0.01,
                prompt_injection_confidence=0.99,
                primary_field="cs_ai",
                reason="Paywall detected by Gemini Decision 1 ingestion gate (p=0.94).",
                latency_ms=170,
            )
        return IngestionGateDecision(
            verdict="allow",
            is_research_paper_prob=0.96,
            is_research_paper_confidence=0.96,
            is_paywalled_prob=0.05,
            is_paywalled_confidence=0.95,
            prompt_injection_prob=0.01,
            prompt_injection_confidence=0.99,
            primary_field="cs_ai",
            reason="Passed Gemini Decision 1 ingestion gate.",
            latency_ms=180,
        )

    async def route_and_select_papers(
        self,
        *,
        prompt: str,
        papers: list[PaperMetadata],
        explicit_paper_ids: list[str] | None = None,
    ) -> QueryRoutingDecision | None:
        self.route_calls.append({"prompt": prompt, "paper_count": len(papers)})
        lower = prompt.lower()
        if "list" in lower or "how many papers" in lower:
            return QueryRoutingDecision(
                route="metadata_only",
                route_confidence=0.96,
                thinking_level="low",
                route_probabilities={
                    "metadata_only": 0.96,
                    "single_paper_low_thinking": 0.03,
                    "deep_multimodal_high_thinking": 0.01,
                },
                selected_paper_ids=[],
                paper_scores={},
                latency_ms=155,
            )
        is_deep = any(k in lower for k in ("figure", "chart", "ablation", "compare"))
        selected = list(explicit_paper_ids or [])
        scores: dict[str, float] = {}
        if not selected:
            for p in papers:
                score = 0.94 if "flash" in p.title.lower() else 0.08
                scores[p.paper_id] = score
                if score >= 0.55:
                    selected.append(p.paper_id)
        return QueryRoutingDecision(
            route="deep_multimodal_high_thinking" if is_deep else "single_paper_low_thinking",
            route_confidence=0.93,
            thinking_level="high" if is_deep else "low",
            route_probabilities={
                "deep_multimodal_high_thinking": 0.93 if is_deep else 0.10,
                "single_paper_low_thinking": 0.06 if is_deep else 0.88,
                "metadata_only": 0.01 if is_deep else 0.02,
            },
            selected_paper_ids=selected,
            paper_scores=scores,
            latency_ms=185,
        )

    async def verify_answer_claims(
        self,
        *,
        answer: str,
        evidence_docs: list[dict[str, Any]],
    ) -> ClaimVerificationSummary | None:
        self.verify_calls.append(
            {
                "answer": answer,
                "paper_ids": [d["paper_id"] for d in evidence_docs],
                "has_pdf_bytes": any(isinstance(d.get("pdf_bytes"), bytes) for d in evidence_docs),
            }
        )
        claims = extract_verifiable_claims(answer)
        items = [
            ClaimVerificationItem(
                claim=c,
                supported_probability=0.95 if "sram" in c.lower() else 0.22,
                confidence=0.95 if "sram" in c.lower() else 0.78,
                verdict="supported" if "sram" in c.lower() else "unsupported",
            )
            for c in claims
        ]
        return ClaimVerificationSummary(
            claims=items,
            paper_ids=[d["paper_id"] for d in evidence_docs],
            latency_ms=210,
        )


def test_extract_verifiable_claims_filters_filler_and_headers() -> None:
    answer = (
        "## Overview\n\n"
        "Here is a summary of the findings:\n"
        "- **FlashAttention** uses GPU SRAM tiling to avoid materializing the full N x N matrix.\n"
        "- Figure 1 demonstrates a 3x wall-clock speedup on GPT-2 medium training.\n"
        "Let me know if you want to explore more details?"
    )
    claims = extract_verifiable_claims(answer)
    assert len(claims) == 2
    assert "SRAM tiling" in claims[0]
    assert "Figure 1 demonstrates" in claims[1]


def test_all_four_decision_capabilities_end_to_end(tmp_path: Path) -> None:
    cfg = Settings(data_dir=str(tmp_path))
    store = LocalPaperStore(tmp_path)
    traces = LocalTraceStore(tmp_path)
    decision_stub = StubDecisionService()
    vlm_invocations: list[str] = []

    def responder(messages: Any, _tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        vlm_invocations.append(prompt)

        # Metadata-only route: answers directly from injected catalog context (0 tool calls!)
        if "route=metadata_only" in prompt:
            assert "list_papers" not in results
            return {"text": "You currently have 2 papers in your library: FlashAttention and Other."}

        # Pre-selected paper route: skips list_papers and calls read_paper directly!
        if "Pre-selected relevant paper(s):" in prompt and "read_paper" not in results:
            assert "list_papers" not in results
            pid = prompt.split("paper_id=", 1)[1].split(" ", 1)[0].strip()
            return {"tool_calls": [{"name": "read_paper", "input": {"paper_id": pid}}]}

        if "read_paper" in results:
            return {
                "text": (
                    "Figure 1 shows FlashAttention uses GPU SRAM tiling to avoid HBM bottlenecks. "
                    "The authors also claim it runs natively on quantum hardware."
                )
            }
        return {"text": "Fallback response."}

    model_factory = StubModelFactory(cfg, orchestrator_responder=responder)
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        model_factory=model_factory,
        decision_service=decision_stub,
    )

    # Seed two stored papers (one binary PDF, one distractor)
    binary_pdf = (
        b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n"
        + _build_minimal_pdf("FlashAttention uses SRAM tiling.")[9:]
    )
    doc_flash = parse_paper_bytes(
        binary_pdf, filename="flash.pdf", source_type="upload", source_ref="flash.pdf"
    )
    doc_flash.metadata.title = "FlashAttention: Fast and Memory-Efficient Exact Attention"
    doc_flash.metadata.analysis = PaperAnalysis(
        title=doc_flash.metadata.title,
        summary="Uses GPU SRAM tiling to reduce HBM accesses.",
        topics=["attention", "GPU", "SRAM"],
    )
    store.save(doc_flash, raw_bytes=binary_pdf, raw_filename="flash.pdf")

    doc_other = parse_paper_bytes(
        b"# Ocean Currents\nDeep sea thermal currents study.",
        filename="ocean.md",
        source_type="upload",
        source_ref="ocean.md",
    )
    doc_other.metadata.title = "Deep Ocean Thermal Currents"
    doc_other.metadata.analysis = PaperAnalysis(
        title=doc_other.metadata.title,
        summary="Study of thermohaline circulation.",
        topics=["oceanography"],
    )
    store.save(doc_other)

    def link_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://shop.example/shoes":
            return httpx.Response(
                200,
                content=b"<html><head><title>Buy Sneakers</title></head><body>Sneakers sale!</body></html>",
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
        trace_store=traces,
        agent_system=system,
        http_client=http_client,
    )
    client = TestClient(app)

    # 1a. Ingestion Gatekeeper rejects shopping link BEFORE waking gemini-4-neon
    r_shop = client.post("/papers/link", json={"url": "https://shop.example/shoes"})
    assert r_shop.status_code == 422
    assert "decision 1" in r_shop.json()["detail"].lower()
    assert len(vlm_invocations) == 0

    # 1b. Ingestion Gatekeeper rejects paywalled link (no OA) BEFORE waking gemini-4-neon
    r_paywall = client.post("/papers/link", json={"url": "https://publisher.example/locked"})
    assert r_paywall.status_code == 422
    assert "paywall" in r_paywall.json()["detail"].lower()
    assert len(vlm_invocations) == 0

    # 1c. Ingestion Gatekeeper blocks uploaded PDF prompt injection BEFORE waking gemini-4-neon
    r_inj = client.post(
        "/papers/upload",
        files={"file": ("inject_attack.pdf", binary_pdf, "application/pdf")},
    )
    assert r_inj.status_code == 422
    assert "prompt injection" in r_inj.json()["detail"].lower()
    assert len(vlm_invocations) == 0

    # 2 & 4 (Metadata-only route): thinking_level="low", zero tool calls, no claim verification
    r_meta = client.post("/invocations", json={"prompt": "How many papers are in my library?"})
    assert r_meta.status_code == 200
    meta_body = r_meta.json()
    assert meta_body["decisions"]["routing"]["route"] == "metadata_only"
    assert meta_body["decisions"]["routing"]["thinking_level"] == "low"
    assert model_factory.requested_thinking_levels[-1] == "low"
    assert "claim_verification" not in meta_body["decisions"]

    # 2, 3 & 4 (Deep multimodal figure route):
    # - Instant paper selection picks FlashAttention (skips list_papers!)
    # - Dynamic router bumps thinking_level to "high"
    # - Post-generation multimodal claim verification checks claims over raw binary PDF bytes
    r_fig = client.post(
        "/invocations",
        json={"prompt": "Explain Figure 1 in the FlashAttention paper."},
    )
    assert r_fig.status_code == 200
    fig_body = r_fig.json()
    routing = fig_body["decisions"]["routing"]
    assert routing["route"] == "deep_multimodal_high_thinking"
    assert routing["thinking_level"] == "high"
    assert routing["selected_paper_ids"] == [doc_flash.metadata.paper_id]
    assert model_factory.requested_thinking_levels[-1] == "high"

    # Confirm list_papers was skipped completely and read_paper was called directly
    tool_events = [
        e["event_name"]
        for e in fig_body["loop_trace"]
        if e["layer"] == "tool"
    ]
    assert "list_papers" not in tool_events
    assert "read_paper" in tool_events

    # Confirm real multimodal claim verification received raw PDF bytes and scored claims
    verify = fig_body["decisions"]["claim_verification"]
    assert verify["total_claims"] == 2
    assert verify["supported_count"] == 1
    assert verify["unsupported_count"] == 1
    assert verify["paper_ids"] == [doc_flash.metadata.paper_id]
    assert decision_stub.verify_calls[-1]["has_pdf_bytes"] is True


@pytest.mark.asyncio
async def test_gemini_decision_service_builds_valid_sdk_payloads() -> None:
    """Verify GeminiDecisionService constructs payloads accepted by google-genai Decisions API."""
    captured_requests: list[dict[str, Any]] = []

    async def fake_create(*, model: str, input: Any, questions: dict[str, Any]) -> Any:
        # Validate directly against google-genai's strict Pydantic request schema
        validated = CreateDecisionRequest.model_validate(
            {"model": model, "input": input, "questions": questions}
        )
        captured_requests.append(json.loads(validated.model_dump_json()))

        answers: dict[str, Any] = {}
        for key, q in questions.items():
            if q["type"] == "noul":
                answers[key] = SimpleNamespace(type="noul", noul=0.92, confidence=0.92)
            elif q["type"] == "choice":
                first_opt = sorted(q["criteria"].keys())[0]
                answers[key] = SimpleNamespace(
                    type="choice",
                    choice=first_opt,
                    confidence=0.88,
                    probabilities={k: 0.88 if k == first_opt else 0.02 for k in q["criteria"]},
                )
        return SimpleNamespace(answers=answers)

    cfg = Settings(gemini_api_key="test-key-for-unit-validation")
    svc = GeminiDecisionService(cfg, ModelProviderFactory(cfg))
    svc._client = SimpleNamespace(
        aio=SimpleNamespace(decisions=SimpleNamespace(create=fake_create))
    )

    gate = await svc.gate_ingestion(
        source_label="paper.pdf",
        pdf_bytes=b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\nfake",
    )
    assert gate is not None
    assert gate.verdict == "reject_prompt_injection"  # fake noul=0.92 triggers injection check
    assert captured_requests[-1]["model"] == "gemini-decision-1"
    assert captured_requests[-1]["input"][1]["type"] == "document"
    assert captured_requests[-1]["input"][1]["mime_type"] == "application/pdf"

    verify = await svc.verify_answer_claims(
        answer="FlashAttention uses GPU SRAM tiling to reduce HBM memory traffic significantly.",
        evidence_docs=[
            {
                "paper_id": "p1",
                "title": "FlashAttention",
                "pdf_bytes": b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\nfake",
            }
        ],
    )
    assert verify is not None
    assert verify.total_claims == 1
    assert verify.supported_count == 1
    assert verify.claims[0].supported_probability == 0.92


def test_native_strands_web_search_gemini_model_configuration() -> None:
    """Verify ModelProviderFactory wires Strands native GeminiModel GoogleSearch + tool combination."""
    cfg = Settings(
        model_provider="gemini",
        gemini_api_key="test-key-for-unit-validation",
        enable_web_search=True,
    )
    factory = ModelProviderFactory(cfg)

    model_with_search = factory.build(role="orchestrator", enable_web_search=True)
    req = model_with_search._format_request(  # type: ignore[attr-defined]
        messages=[{"role": "user", "content": [{"text": "Search for FlashAttention-4"}]}],
        tool_specs=[
            {
                "name": "web_fetch",
                "description": "Fetch a URL",
                "inputSchema": {"json": {"type": "object", "properties": {"url": {"type": "string"}}}},
            }
        ],
        system_prompt="You are a research agent.",
        params=model_with_search.config.get("params"),  # type: ignore[attr-defined]
    )
    tools_cfg = req["config"]["tools"]
    assert any("google_search" in t for t in tools_cfg)
    assert any("function_declarations" in t for t in tools_cfg)
    assert req["config"]["tool_config"]["include_server_side_tool_invocations"] is True

    model_without_search = factory.build(role="orchestrator", enable_web_search=False)
    assert not model_without_search.config.get("gemini_tools")  # type: ignore[attr-defined]

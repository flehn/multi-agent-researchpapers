"""Unit tests for the agents-pipeline upgrades:
- LocalStagingWorkspace cleanup (Strands Stash removal)
- Reference crawler lookup_open_access_pdf list handling & noisy regex filtering
- Fact extractor verbatim quote grounding, clean truncation, hit.content fix, Decision 1 FactVerification traces
- Feed visual theme word boundaries, corporate citations, glossary dedup, paginated get_fact past 500
- Async SQS fact extraction decoupling, worker extract_facts & title/URL pre-dedup, job_id correlation
- Download/image agent failure signaling & trace merging
- Orchestrator claim verification wiring, paginated trace filtering, <350KB DynamoDB cap, and timeline formatters
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from app.agents.decisions import (
    ClaimVerificationItem,
    ClaimVerificationSummary,
    QueryRoutingDecision,
)
from app.agents.download_agent import run_paper_download_agent
from app.agents.fact_extractor import (
    _clean_truncate,
    _coerce_candidate_facts,
    _retrieve_similar_other_paper_content,
    _validate_and_ground_evidence_quote,
    extract_and_verify_paper_facts,
    synthesize_cross_paper_facts,
)
from app.agents.image_agent import build_generate_image_tool
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.agents.reference_crawler_agent import build_reference_crawler_tools
from app.config import Settings
from app.loop.working_memory import WORKING_MEMORY_STATE_KEY, SharedWorkingMemory
from app.main import create_app
from app.stash import prepare_staging_workspace, write_paper_to_staging
from conftest import StubModelFactory, load_worker_module
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import (
    DynamoDBFactStore,
    FactGlossaryTerm,
    LocalFactStore,
    PaperFact,
    _enrich_fact_glossary,
    format_short_citation,
    infer_visual_theme,
)
from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata, PaperPage
from paper_core.references import extract_reference_candidates
from paper_core.timeline import build_trace_timeline
from paper_core.traces import (
    MAX_TRACE_JSON_BYTES,
    DynamoDBTraceStore,
    ExecutionTraceRecord,
    LocalTraceStore,
    trim_trace_for_dynamodb,
)


def _sample_multipage_doc(paper_id: str = "paper-body-1") -> PaperDocument:
    p1 = (
        "Preprint. Under review. arXiv:2501.01234\n"
        "EfficientNet-V2: Compound Scaling for Convolutional Neural Networks\n"
        "Alice Smith, Bob Jones — correspondence to alice@example.edu\n"
        "Copyright 2025 All rights reserved.\n"
    )
    p2 = (
        "Section 2: Experimental Results.\n"
        "Across ImageNet validation benchmarks, EfficientNet-V2 achieves 84.3% top-1 accuracy "
        "while training 4.1x faster than ResNet-152 on TPUv3 hardware.\n"
        "In ablation experiments, progressive image resizing reduced peak memory usage by 38% "
        "without degrading final classification accuracy.\n"
    )
    p3 = "References\n[1] He et al. Deep Residual Learning for Image Recognition. CVPR 2016.\n"
    return PaperDocument(
        metadata=PaperMetadata(
            paper_id=paper_id,
            title="EfficientNet-V2: Compound Scaling for Convolutional Neural Networks",
            source_type="upload",
            source_ref="efficientnet_v2.pdf",
            content_type="application/pdf",
            page_count=3,
            char_count=len(p1) + len(p2) + len(p3),
            analysis=PaperAnalysis(
                authors=["Gemma Team"],
                journal="ICML (v2",
                publication_year=2025,
                study_type="benchmark_simulation",
                sample_size="1.28M ImageNet validation images across 1,000 classes",
                summary="Evaluates compound scaling and progressive resizing on ImageNet.",
                topics=["convolutional neural networks", "computer vision"],
            ),
        ),
        full_text=f"{p1}\n\n{p2}\n\n{p3}",
        pages=[
            PaperPage(page_number=1, text=p1),
            PaperPage(page_number=2, text=p2),
            PaperPage(page_number=3, text=p3),
        ],
    )


@pytest.mark.asyncio
async def test_local_staging_workspace_cleans_up_temp_files(tmp_path: Path) -> None:
    cfg = Settings(stash_storage_prefix=str(tmp_path / "stage-root"))
    ws = prepare_staging_workspace(cfg, session_id="sess-clean-1")
    assert ws.memory_manager is None
    assert ws.is_stash_managed is False
    assert ws.mount_point.exists()

    doc = _sample_multipage_doc()
    paths = write_paper_to_staging(
        ws,
        paper_key="paper-body-1",
        doc=doc,
        raw_bytes=b"%PDF-1.4 mock",
        filename="efficientnet.pdf",
    )
    assert Path(paths["full_text_path"]).is_file()

    await ws.flush_and_cleanup()
    assert not ws.mount_point.exists()
    assert not Path(paths["full_text_path"]).exists()


@pytest.mark.asyncio
async def test_reference_crawler_lookup_open_access_pdf_handles_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(data_dir=str(tmp_path), stash_storage_prefix=str(tmp_path / "stage"))
    store = create_local_dynamodb_paper_store(tmp_path)
    ws = prepare_staging_workspace(cfg, session_id="oa-list-test")

    async def _fake_search_oa(**_kwargs: Any) -> list[dict[str, str]]:
        return [
            {"source": "arxiv", "pdf_url": "https://arxiv.org/pdf/1706.03762.pdf", "title": "Attention Is All You Need"},
            {"source": "openalex", "pdf_url": "https://example.org/attention.pdf", "title": "Attention Is All You Need"},
        ]

    monkeypatch.setattr("app.agents.reference_crawler_agent.search_open_access_pdf", _fake_search_oa)

    tools = build_reference_crawler_tools(
        paper_store=store,
        stash_workspace=ws,
        max_refs_per_paper=10,
    )
    lookup_tool = next(t for t in tools if getattr(t, "tool_name", getattr(t, "__name__", "")) == "lookup_open_access_pdf")

    class _FakeCtx:
        def __init__(self) -> None:
            self.invocation_state = {WORKING_MEMORY_STATE_KEY: SharedWorkingMemory()}

    ctx = _FakeCtx()
    raw_out = await lookup_tool._tool_func(tool_context=ctx, query="Attention Is All You Need", doi="")
    parsed = json.loads(raw_out)
    assert parsed["found"] is True
    assert parsed["count"] == 2
    assert len(parsed["candidates"]) == 2
    await ws.flush_and_cleanup()


def test_references_extraction_repairs_hyphens_and_filters_noise() -> None:
    raw_text = """
    Main Body
    We evaluate language models.

    References
    [1] Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. NeurIPS 2017. arXiv:1706.03762
    [2] Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., & Choi, Y. (2019). HellaSwag: Can a Machine Really Finish Your Sen- tence on Com- monsense Ques- tion Answering? ACL 2019.
    - Removing images from the dataset reduces overfitting during training
    • Using the default learning rate schedule stabilizes optimization across batches
    Fu, Stefano Ermon, Atri Rudra, and Christo
    [3] Removing noisy samples from the training split improves convergence speed.
    """
    res = extract_reference_candidates(raw_text, max_refs=20)
    titles = [c.title for c in res.candidates]
    raw_cits = [c.raw_citation for c in res.candidates]

    assert len(res.candidates) == 2
    assert any(c.arxiv_id == "1706.03762" for c in res.candidates)
    assert any("Commonsense Question Answering" in t for t in titles)
    assert all("Com- monsense" not in rc and "Ques- tion" not in rc for rc in raw_cits)
    assert all("Removing images" not in rc and "Removing noisy" not in rc for rc in raw_cits)
    assert all("Fu, Stefano Ermon" not in t for t in titles)


def test_clean_truncate_and_verbatim_evidence_quote_validation() -> None:
    long_text = (
        "EfficientNet-V2 achieves 84.3% top-1 accuracy on ImageNet while training 4.1x faster "
        "than ResNet-152. Progressive image resizing also lowers GPU memory consumption during "
        "early training epochs without harming validation scores."
    )
    truncated = _clean_truncate(long_text, 120)
    assert len(truncated) <= 120
    assert truncated.endswith(".")
    assert not truncated.endswith("ResNet-15")

    word_cut = _clean_truncate("alpha beta gamma delta epsilon zeta eta theta iota kappa", 30)
    assert len(word_cut) <= 30
    assert word_cut.endswith("...")
    assert "epsil..." not in word_cut

    doc = _sample_multipage_doc()
    # Cover-page boilerplate quote should be rejected and replaced with grounded body quote on page 2.
    quote, pages = _validate_and_ground_evidence_quote(
        doc,
        claim_text="EfficientNet-V2 reaches 84.3% top-1 accuracy on ImageNet and trains 4.1x faster than ResNet-152.",
        raw_quote="Preprint. Under review. arXiv:2501.01234 Copyright 2025 All rights reserved.",
        raw_pages=[1],
    )
    assert "84.3%" in quote
    assert "Preprint" not in quote
    assert pages == [2]

    # Coercing candidate facts validates evidence_quote and derives citation_pages automatically.
    coerced = _coerce_candidate_facts(
        doc,
        [
            {
                "claim_text": "Progressive image resizing in EfficientNet-V2 reduces peak memory usage by 38% without hurting classification accuracy.",
                "evidence_quote": "Fabricated quote not actually present in the paper text at all.",
                "citation_pages": [1],
                "plain_description": "Lower peak memory makes training large vision networks more accessible.",
                "key_caveat": "Evaluated primarily on ImageNet classification benchmarks.",
            }
        ],
    )
    assert len(coerced) == 1
    assert "38%" in coerced[0].evidence_quote
    assert coerced[0].citation_pages == [2]


@pytest.mark.asyncio
async def test_fact_extractor_hit_content_fix_paper_scoped_lookup_and_verification_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc_new = _sample_multipage_doc("paper-new")
    doc_old = _sample_multipage_doc("paper-old")
    fact_store = LocalFactStore(tmp_path)
    old_fact = PaperFact(
        fact_id="old-fact-450",
        paper_id="paper-old",
        paper_title=doc_old.metadata.title,
        claim_text="ResNet-152 trains slower on ImageNet than compound-scaled convolutional architectures.",
        evidence_quote="Across ImageNet validation benchmarks, EfficientNet-V2 achieves 84.3% top-1 accuracy while training 4.1x faster than ResNet-152 on TPUv3 hardware.",
        citation_pages=[2],
        verification_status="verified",
    ).ensure_defaults()
    fact_store.save_facts_for_paper("paper-old", [old_fact])

    @dataclass
    class _MemoryHitWithContentOnly:
        # Matches real strands MemorySearchHit: exposes `.content`, NOT `.text`.
        content: str
        metadata: dict[str, Any] = field(default_factory=dict)

    class _FakePaperStore:
        async def asearch_memory(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return [
                _MemoryHitWithContentOnly(
                    content="Compound scaling improves ImageNet accuracy and reduces training wall-clock time by 4.1x.",
                    metadata={"paper_id": "paper-old", "title": "Old Scaling Paper", "page_number": 4},
                ),
                _MemoryHitWithContentOnly(
                    content="Verified fact chunk",
                    metadata={"paper_id": "paper-old", "chunk_type": "verified_fact", "fact_id": "old-fact-450"},
                ),
            ]

        async def aget(self, pid: str) -> PaperDocument | None:
            return doc_old if pid == "paper-old" else doc_new

    new_fact = PaperFact(
        fact_id="new-fact-1",
        paper_id="paper-new",
        paper_title=doc_new.metadata.title,
        claim_text="EfficientNet-V2 reaches 84.3% top-1 accuracy on ImageNet while training 4.1x faster.",
        evidence_quote="Across ImageNet validation benchmarks, EfficientNet-V2 achieves 84.3% top-1 accuracy while training 4.1x faster than ResNet-152 on TPUv3 hardware.",
        citation_pages=[2],
        verification_status="verified",
    ).ensure_defaults()

    related_facts, related_passages, other_ids = await _retrieve_similar_other_paper_content(
        new_doc=doc_new,
        new_facts=[new_fact],
        paper_store=_FakePaperStore(),
        fact_store=fact_store,
    )
    assert "paper-old" in other_ids
    assert any(f.fact_id == "old-fact-450" for f in related_facts)
    assert len(related_passages) == 1
    assert "Compound scaling improves ImageNet accuracy" in related_passages[0]["text"]

    # Also verify FactVerification trace event & real quote fallback in synthesize_cross_paper_facts
    class _FakeDecisionService:
        async def verify_claims_list(self, *, claims: list[str], evidence_docs: list[dict[str, Any]]) -> ClaimVerificationSummary:
            return ClaimVerificationSummary(
                claims=[
                    ClaimVerificationItem(claim=c, supported_probability=0.92, confidence=0.95, verdict="supported")
                    for c in claims
                ],
                paper_ids=[str(d.get("paper_id") or "") for d in evidence_docs],
                latency_ms=120,
            )

    wm = SharedWorkingMemory()
    cfg = Settings(data_dir=str(tmp_path))
    factory = ModelProviderFactory(cfg)

    verified = await extract_and_verify_paper_facts(
        doc_new,
        settings=cfg,
        model_factory=factory,
        decision_service=_FakeDecisionService(),  # type: ignore[arg-type]
        use_llm=False,
        wm=wm,
    )
    assert verified
    assert any(ev.event_name == "FactVerification" for ev in wm.get_trace())
    assert wm.get("fact_verification_decisions")

    # Mock synthesis LLM echoing claim_text as evidence_quote -> must be replaced by real verbatim source quote.
    async def _fake_synth_llm(**_kwargs: Any) -> dict[str, Any]:
        claim = "Across two ImageNet benchmarks, EfficientNet-V2 compound scaling trains 4.1x faster than ResNet-152."
        return {
            "combined_facts": [
                {
                    "relationship": "corroborated",
                    "framing": "Across 2 benchmark studies",
                    "claim_text": claim,
                    "highlight_phrase": "EfficientNet-V2 compound scaling trains 4.1x faster",
                    "evidence_quote": claim,  # echoed claim_text!
                    "supporting_paper_ids": ["paper-new", "paper-old"],
                    "plain_description": "Compound scaling speeds up training across architectures.",
                    "key_caveat": "Tested on ImageNet benchmarks.",
                    "methodology_summary": "Compared convolutional scaling baselines on TPUv3.",
                    "revision_note": "New benchmark corroborates earlier scaling results.",
                }
            ]
        }

    monkeypatch.setattr("app.agents.fact_extractor._call_structured_json_llm", _fake_synth_llm)
    synth = await synthesize_cross_paper_facts(
        new_doc=doc_new,
        new_facts=[new_fact],
        paper_store=_FakePaperStore(),
        fact_store=fact_store,
        settings=cfg,
        model_factory=factory,
        decision_service=_FakeDecisionService(),  # type: ignore[arg-type]
        use_llm=True,
        wm=wm,
    )
    assert len(synth.combined_facts) == 1
    assert synth.combined_facts[0].evidence_quote != synth.combined_facts[0].claim_text
    assert "84.3%" in synth.combined_facts[0].evidence_quote or "Compound scaling" in synth.combined_facts[0].evidence_quote


def test_feed_visual_theme_citations_glossary_and_paginated_get_fact() -> None:
    # Word-boundary visual themes: avoid false substring matches & ML->neuroscience mislabels
    assert infer_visual_theme([], "Maintaining general storage rules across daily tables") == "editorial"
    assert (
        infer_visual_theme(
            ["Convolutional Neural Networks"],
            "EfficientNet and WaveNet deep neural network audio generation with GPU memory savings",
        )
        == "ai"
    )
    assert infer_visual_theme(["Neuroscience"], "Hippocampal synaptic plasticity during sleep in human brain cortex") == "neuroscience"

    # Regression: VLA/robotics findings with "Behavior Cloning" or "Working Memory" must classify as
    # AI (not psychology/health or neuroscience) and override stale stored visual_theme values.
    vla_context_fact = PaperFact(
        fact_id="f-vla-context",
        paper_id="p-vla-1",
        paper_title="ContextVLA: Vision-Language-Action Model with Amortized Multi-Frame Context",
        claim_text=(
            "On Simpler-WidowX, pi0 with ContextVLA scored 56.2% when keeping the compressed "
            "context token versus 49.0% when discarding it, with compression at VLM block 2."
        ),
        topics=["Ablation Studies", "Vision Language Action Models", "Robotics", "Behavior Cloning"],
        visual_theme="psychology",
        verification_status="verified",
    ).ensure_defaults()
    assert vla_context_fact.visual_theme == "ai"

    vla_memory_fact = PaperFact(
        fact_id="f-vla-memory",
        paper_id="p-vla-2",
        paper_title="Resolving State Ambiguity in Robot Manipulation via Adaptive Working Memory Recoding",
        claim_text=(
            "Across PAM and VLM4VLA tests, weakening the vision encoder sharply lowered robot "
            "success: PAM fell from 0.91 with ViT-Base to 0.72 with ViT-Small DINOv2."
        ),
        topics=["Robot Manipulation", "Vision Encoder", "Vision Language Action Models", "Working Memory"],
        visual_theme="neuroscience",
        verification_status="verified",
    ).ensure_defaults()
    assert vla_memory_fact.visual_theme == "ai"

    # Real neuroscience & psychology findings stay in their domains (e.g. brain glutathione, drift diffusion anxiety)
    assert (
        infer_visual_theme(
            ["Multiple Sclerosis", "Neurodegeneration", "Magnetic Resonance Spectroscopy"],
            "Glutathione to creatine ratio declined in cortical gray matter.",
            title="Lower levels of glutathione in the brains of secondary progressive multiple sclerosis patients",
        )
        == "neuroscience"
    )
    assert (
        infer_visual_theme(
            ["Computational Psychiatry", "Drift Diffusion Models", "Anxiety"],
            "Anxious participants showed lower confidence under drift diffusion modeling.",
            title="Gender and anxiety reveal distinct computational sources of underconfidence",
        )
        == "psychology"
    )

    from paper_core.feed import UserInterestProfile, rank_feed_facts

    profile = UserInterestProfile()
    assert rank_feed_facts([vla_context_fact, vla_memory_fact], profile, category="health") == []
    assert rank_feed_facts([vla_context_fact, vla_memory_fact], profile, category="neuroscience") == []
    ai_ranked = rank_feed_facts([vla_context_fact, vla_memory_fact], profile, category="ai")
    assert {card.fact_id for card in ai_ranked} == {"f-vla-context", "f-vla-memory"}
    assert all(card.category == "ai" for card in ai_ranked)

    # Corporate/team authors & clean truncation without unclosed parens
    assert format_short_citation(authors=["Gemma Team"], journal="arXiv (v2", publication_year=2025) == "GEMMA TEAM, ARXIV, 2025"
    assert format_short_citation(authors=["Google DeepMind", "Jane Doe"], publication_year=2024) == "GOOGLE DEEPMIND ET AL., 2024"

    # Glossary deduplication for overlapping study-design terms
    enriched = _enrich_fact_glossary(
        [
            FactGlossaryTerm(
                term="Randomized field experiment",
                plain_meaning="An experiment randomly assigning participants in real-world workplaces.",
            )
        ],
        claim_text="In a randomized controlled trial across 27 firms, AI tools raised output.",
        framing="In a randomized controlled trial",
        study_design="causal_experiment",
    )
    terms = [g.term.lower() for g in enriched]
    assert "randomized field experiment" in terms
    assert not any("randomized controlled trial" in t for t in terms)

    # Paginated DynamoDBFactStore.get_fact past 500 items
    all_items = [
        {
            "PK": "FACT#GLOBAL",
            "SK": f"FACT#{1000000 - i:013d}#fact-{i}",
            "fact_id": f"fact-{i}",
            "payload": PaperFact(
                fact_id=f"fact-{i}",
                paper_id=f"p-{i // 3}",
                paper_title=f"Paper {i}",
                claim_text=f"Empirical finding number {i} demonstrates measurable improvement.",
                verification_status="verified",
            ).model_dump_json(),
        }
        for i in range(650)
    ]

    class _PagedTable:
        def query(self, **kwargs: Any) -> dict[str, Any]:
            start = int(kwargs.get("ExclusiveStartKey", {}).get("offset", 0))
            lim = int(kwargs.get("Limit", 200))
            chunk = all_items[start : start + lim]
            out: dict[str, Any] = {"Items": chunk}
            if start + lim < len(all_items):
                out["LastEvaluatedKey"] = {"offset": start + lim}
            return out

    class _FakeDdb:
        def Table(self, _name: str) -> _PagedTable:
            return _PagedTable()

    ddb_facts = DynamoDBFactStore("test-table", dynamodb_resource=_FakeDdb())
    found = ddb_facts.get_fact("fact-620")
    assert found is not None and found.fact_id == "fact-620"
    assert len(ddb_facts.list_all_facts()) == 650


@pytest.mark.asyncio
async def test_async_fact_extraction_sqs_worker_and_title_url_pre_dedup(tmp_path: Path) -> None:
    sent_messages: list[dict[str, Any]] = []

    class _FakeSQS:
        def send_message(self, **kwargs: Any) -> dict[str, Any]:
            sent_messages.append(kwargs)
            return {"MessageId": "msg-1"}

    cfg = Settings(
        data_dir=str(tmp_path),
        async_fact_extraction=True,
        ingestion_queue_url="https://sqs.eu-north-1.amazonaws.com/123456789012/test-q",
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    fact_store = LocalFactStore(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    doc = _sample_multipage_doc("paper-async-1")
    await store.asave(doc)

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        fact_store=fact_store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg),
        sqs_client=_FakeSQS(),
    )
    wm = SharedWorkingMemory()
    await system._post_ingest_paper_hooks([doc.metadata], user_id="u-1", job_id="job-99", wm=wm)
    assert len(sent_messages) == 1
    body = json.loads(sent_messages[0]["MessageBody"])
    assert body["task_type"] == "extract_facts"
    assert body["paper_id"] == "paper-async-1"
    assert body["job_id"] == "job-99"
    assert any(ev.event_name == "FactExtractionEnqueued" for ev in wm.get_trace())

    # Test ingestion_worker handling task_type="extract_facts" and passing job_id
    worker = load_worker_module()
    invoked_payloads: list[dict[str, Any]] = []

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            invoked_payloads.append(json.loads(kwargs["payload"].decode("utf-8")))
            return {"response": io.BytesIO(json.dumps({"response": "Extracted 3 facts"}).encode("utf-8"))}

    worker.process_record(
        {"body": json.dumps(body)},
        table=None,
        agentcore_client=_FakeAgentCore(),
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
    )
    assert len(invoked_payloads) == 1
    assert invoked_payloads[0]["action"] == "extract_facts"
    assert invoked_payloads[0]["paper_id"] == "paper-async-1"
    assert invoked_payloads[0]["job_id"] == "job-99"

    # Test title & URL pre-dedup in ingestion_worker._is_in_global_library
    class _FakeCatalogTable:
        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "Items": [
                    {
                        "pk": "papers/catalog",
                        "sk": "meta/existing-1.json",
                        "data": json.dumps(
                            {
                                "paper_id": "existing-1",
                                "title": "EfficientNet-V2: Compound Scaling for Convolutional Neural Networks",
                                "source_ref": "https://proceedings.mlr.press/v139/tan21a.html",
                            }
                        ),
                    }
                ]
            }

        def get_item(self, **_kwargs: Any) -> dict[str, Any]:
            return {}

    cat_keys = worker._load_catalog_title_url_keys(_FakeCatalogTable())
    assert worker._is_in_global_library(
        _FakeCatalogTable(),
        title="EfficientNet-V2: Compound Scaling for Convolutional Neural Networks",
        catalog_keys=cat_keys,
    )
    assert worker._is_in_global_library(
        _FakeCatalogTable(),
        url="https://proceedings.mlr.press/v139/tan21a.html/",
        catalog_keys=cat_keys,
    )
    assert not worker._is_in_global_library(
        _FakeCatalogTable(),
        title="Completely Unrelated Quantum Gravity Paper Title",
        catalog_keys=cat_keys,
    )

    # Test POST /invocations with action="extract_facts" records trace with job_id
    app = create_app(settings=cfg, paper_store=store, trace_store=trace_store, fact_store=fact_store, agent_system=system)
    client = TestClient(app)
    resp = client.post(
        "/invocations",
        json={"action": "extract_facts", "paper_id": "paper-async-1", "job_id": "job-99"},
    )
    assert resp.status_code == 200
    traces = trace_store.list_traces(action="extract_facts", job_id="job-99")
    assert len(traces) == 1
    assert traces[0].action == "extract_facts"
    assert traces[0].metrics.get("job_id") == "job-99"


@pytest.mark.asyncio
async def test_download_limit_error_and_image_tool_error_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(
        data_dir=str(tmp_path),
        openrouter_api_key="",
        download_agent_provider="default",
        image_agent_timeout_seconds=90.0,
    )
    assert cfg.image_agent_timeout_seconds == 90.0
    store = create_local_dynamodb_paper_store(tmp_path)
    factory = StubModelFactory(cfg)

    class _LimitResult:
        stop_reason = "limit_turns"

        def __str__(self) -> str:
            return ""

    class _LimitAgent:
        async def invoke_async(self, *_args: Any, **kwargs: Any) -> Any:
            wm = kwargs["invocation_state"][WORKING_MEMORY_STATE_KEY]
            wm.record_trace("paper_download_agent", "tool", "inspect_webpage", url="https://example.org/p")
            return _LimitResult()

    monkeypatch.setattr(
        "app.agents.download_agent.build_paper_download_agent",
        lambda **_kw: (_LimitAgent(), "test-dl-model"),
    )
    parent_wm = SharedWorkingMemory()
    dl_res = await run_paper_download_agent(
        settings=cfg,
        model_factory=factory,
        paper_store=store,
        url="https://example.org/paper",
        parent_wm=parent_wm,
    )
    assert dl_res.status == "failed"
    assert "limit_turns" in dl_res.message
    assert dl_res.metrics.get("stop_reason") == "limit_turns"
    assert any(ev.event_name == "inspect_webpage" for ev in parent_wm.get_trace())

    # Image tool returns explicit status="error" when OPENROUTER_API_KEY is missing
    img_tool = build_generate_image_tool(settings=cfg, model_factory=factory)

    class _FakeCtx:
        def __init__(self) -> None:
            self.invocation_state = {WORKING_MEMORY_STATE_KEY: SharedWorkingMemory(), "user_id": "u-1"}

    out = await img_tool._tool_func(tool_context=_FakeCtx(), request="Diagram of attention mechanism")
    assert isinstance(out, dict)
    assert out["status"] == "error"
    body = json.loads(out["content"][0]["text"])
    assert body["status"] == "error"
    assert "Do NOT repeatedly call generate_image" in body["instruction"]


@pytest.mark.asyncio
async def test_orchestrator_claim_verification_and_sources_wiring(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_claim_verification=True,
        claim_verification_timeout_seconds=5.0,
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    doc = _sample_multipage_doc("paper-cv-1")
    await store.asave(doc)

    class _FakeDecisionService:
        async def route_and_select_papers(self, **_kwargs: Any) -> QueryRoutingDecision:
            return QueryRoutingDecision(needs_rag=False)

        async def verify_answer_claims(
            self, *, answer: str, evidence_docs: list[dict[str, Any]]
        ) -> ClaimVerificationSummary:
            return ClaimVerificationSummary(
                claims=[
                    ClaimVerificationItem(
                        claim="EfficientNet-V2 achieves 84.3% accuracy on ImageNet.",
                        supported_probability=0.96,
                        confidence=0.94,
                        verdict="supported",
                    )
                ],
                paper_ids=[str(d["paper_id"]) for d in evidence_docs],
                latency_ms=85,
            )

    def _responder(messages: Any, _tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        has_tool_result = any(
            isinstance(m, dict)
            and m.get("role") == "user"
            and any(isinstance(b, dict) and "toolResult" in b for b in m.get("content", []))
            for m in messages
        )
        if not has_tool_result:
            return {
                "tool_calls": [
                    {
                        "name": "present_answer",
                        "input": {
                            "short_answer": "EfficientNet-V2 achieves 84.3% top-1 accuracy on ImageNet.",
                            "confidence_level": "strong",
                            "confidence_summary": "Verified from paper results.",
                            "paper_evaluations": [
                                {
                                    "paper_id": "paper-cv-1",
                                    "paper_title": doc.metadata.title,
                                    "authors_or_year": "Gemma Team, 2025",
                                    "relevance_stance": "supports",
                                    "evidence_rating": 4,
                                    "study_design": "benchmark_simulation",
                                    "proves_causation": False,
                                    "citation_pages": [2],
                                }
                            ],
                        },
                    }
                ]
            }
        return {"text": "EfficientNet-V2 achieves 84.3% top-1 accuracy on ImageNet."}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=_responder),
        decision_service=_FakeDecisionService(),  # type: ignore[arg-type]
    )
    out = await system.invoke(
        "What accuracy does EfficientNet-V2 achieve?",
        user_id="u-cv",
        session_id="sess-cv",
    )
    assert "claim_verification" in out.decisions
    assert out.decisions["claim_verification"]["supported_count"] == 1
    assert out.sources and out.sources[0]["paper_id"] == "paper-cv-1"
    saved_trace = trace_store.list_traces(action="ask")[0]
    assert saved_trace.sources and saved_trace.sources[0]["paper_id"] == "paper-cv-1"
    assert saved_trace.metrics["decisions"]["claim_verification"]["supported_count"] == 1


def test_dynamodb_trace_paginated_filters_size_cap_and_timeline_formatters() -> None:
    # Build 120 crawler traces + 2 ask traces buried behind them -> paginated filter must find ask traces.
    stored_items: list[dict[str, Any]] = []
    for i in range(120):
        rec = ExecutionTraceRecord(
            trace_id=f"crawl-{i}",
            action="ingest_link",
            status="ok",
            started_at_ms=2_000_000 - i,
            session_id="job:job-crawl-7",
            metrics={"job_id": "job-crawl-7"},
        )
        stored_items.append({"trace_json": rec.model_dump_json()})
    for j in range(2):
        rec = ExecutionTraceRecord(
            trace_id=f"ask-{j}",
            action="ask",
            status="ok",
            started_at_ms=1_000_000 - j,
            user_id="alice",
        )
        stored_items.append({"trace_json": rec.model_dump_json()})

    class _PagedTraceTable:
        def __init__(self) -> None:
            self.saved_items: list[dict[str, Any]] = []

        def put_item(self, Item: dict[str, Any]) -> None:  # noqa: N803
            self.saved_items.append(Item)

        def query(self, **kwargs: Any) -> dict[str, Any]:
            start = int(kwargs.get("ExclusiveStartKey", {}).get("offset", 0))
            lim = int(kwargs.get("Limit", 100))
            chunk = stored_items[start : start + lim]
            out: dict[str, Any] = {"Items": chunk}
            if start + lim < len(stored_items):
                out["LastEvaluatedKey"] = {"offset": start + lim}
            return out

    table = _PagedTraceTable()

    class _FakeDdb:
        def Table(self, _name: str) -> _PagedTraceTable:
            return table

    store = DynamoDBTraceStore(table_name="traces", dynamodb_resource=_FakeDdb())
    ask_traces = store.list_traces(limit=10, action="ask")
    assert [t.trace_id for t in ask_traces] == ["ask-0", "ask-1"]

    job_traces = store.list_traces(limit=5, job_id="job-crawl-7")
    assert len(job_traces) == 5

    # Huge trace payload must be capped safely under 350 KB
    huge_rec = ExecutionTraceRecord(
        trace_id="huge-1",
        action="ask",
        status="ok",
        stash={f"k{i}": "x" * 10_000 for i in range(60)},
        session_state={"blob": "y" * 100_000},
        system_prompt="z" * 100_000,
    )
    trimmed = trim_trace_for_dynamodb(huge_rec)
    assert len(trimmed.model_dump_json().encode("utf-8")) <= MAX_TRACE_JSON_BYTES

    # Timeline formatting & Batch Worker CloudWatch integration
    trace_with_events = ExecutionTraceRecord(
        trace_id="tl-1",
        action="extract_facts",
        status="ok",
        started_at_ms=1_700_000_000_000,
        duration_ms=4_000,
        events=[
            {
                "timestamp_ms": 100,
                "agent_name": "decision_model",
                "layer": "middleware",
                "event_name": "FactVerification",
                "details": {"model_id": "gemini-decision-1", "verified_count": 3, "total_claims": 4, "avg_support_probability": 0.91, "latency_ms": 420},
            },
            {
                "timestamp_ms": 200,
                "agent_name": "fact_extractor",
                "layer": "tool",
                "event_name": "FactExtraction",
                "details": {"title": "EfficientNet-V2", "facts_created": 4, "facts_verified": 3, "facts_rejected": 1, "latency_ms": 1500},
            },
            {
                "timestamp_ms": 300,
                "agent_name": "fact_synthesizer",
                "layer": "tool",
                "event_name": "CrossPaperFactSynthesis",
                "details": {"combined_facts_created": 1, "other_papers_considered": [{"paper_id": "p2"}], "superseded_fact_ids": ["f1"], "latency_ms": 900},
            },
            {
                "timestamp_ms": 400,
                "agent_name": "reference_crawler_agent",
                "layer": "tool",
                "event_name": "ReferenceCrawlDiscovered",
                "details": {"seed_paper_title": "EfficientNet-V2", "discovered_count": 8, "depth": 1, "latency_ms": 1100},
            },
        ],
    )

    class _FakeLogsClient:
        def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "events": [
                    {
                        "timestamp": 1_700_000_000_500,
                        "message": "extract_facts completed paper_id=p1 job_id=job-1",
                    }
                ]
            }

    tl = build_trace_timeline(
        trace_with_events,
        logs_client=_FakeLogsClient(),
        batch_worker_log_group="/aws/lambda/paper-qa-prod-batch-ingestion-worker",
        include_cloudwatch=True,
    )
    assert tl.cloudwatch_enabled is True
    assert "/aws/lambda/paper-qa-prod-batch-ingestion-worker" in tl.cloudwatch_log_groups
    assert any(e.source == "Batch Worker" and "extract_facts completed" in e.event for e in tl.entries)
    assert any(e.source == "Decision 1" and "3/4 verified" in e.event for e in tl.entries)
    assert any("4 fact(s) extracted" in e.event for e in tl.entries)
    assert any("1 combined fact(s)" in e.event for e in tl.entries)
    assert any("8 reference(s) found" in e.event for e in tl.entries)


def test_retrieval_telemetry_summary_and_agent_feed_pagination(tmp_path: Path) -> None:
    wm = SharedWorkingMemory()
    wm.put(
        "retrieval_telemetry",
        [
            {
                "backend": "qdrant",
                "total_ms": 42.5,
                "embed_cache_hit": True,
            }
        ],
        author="memory_manager",
    )
    summary = AgentSystemFactory._summarize_retrieval_telemetry(wm)
    assert summary is not None
    assert summary["backend"] == "qdrant"
    assert summary["embed_cache_hits"] == 1
    assert "reranker_model_id" not in summary

    cfg = Settings(data_dir=str(tmp_path))
    store = create_local_dynamodb_paper_store(tmp_path)
    fact_store = LocalFactStore(tmp_path)
    fact_store.save_facts_for_paper(
        "p-feed-1",
        [
            PaperFact(
                fact_id="f-ai-1",
                paper_id="p-feed-1",
                paper_title="AI Paper 1",
                claim_text="Transformer attention improves machine learning benchmarks significantly.",
                topics=["AI"],
                visual_theme="ai",
                verification_status="verified",
                created_at_ms=3000,
            ),
            PaperFact(
                fact_id="f-ai-2",
                paper_id="p-feed-1",
                paper_title="AI Paper 1",
                claim_text="Sparse mixture of experts lowers language model inference latency.",
                topics=["AI"],
                visual_theme="ai",
                verification_status="verified",
                created_at_ms=2000,
            ),
            PaperFact(
                fact_id="f-ai-sup",
                paper_id="p-feed-1",
                paper_title="AI Paper 1",
                claim_text="Older superseded transformer benchmark finding replaced by newer run.",
                topics=["AI"],
                visual_theme="ai",
                verification_status="verified",
                fact_status="superseded",
                created_at_ms=1000,
            ),
            PaperFact(
                fact_id="f-neuro-1",
                paper_id="p-feed-1",
                paper_title="Neuro Paper",
                claim_text="Sleep consolidates hippocampal episodic memory in human brain cortex.",
                topics=["Neuroscience"],
                visual_theme="neuroscience",
                verification_status="verified",
                created_at_ms=4000,
            ),
        ],
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        fact_store=fact_store,
        model_factory=StubModelFactory(cfg),
    )
    app = create_app(settings=cfg, paper_store=store, fact_store=fact_store, agent_system=system)
    client = TestClient(app)

    page1 = client.get("/feed", params={"theme": "ai", "limit": 1}).json()
    assert len(page1["items"]) == 1
    assert page1["has_more"] is True
    assert page1["next_cursor"]
    assert page1["total_verified_facts"] == 3  # excludes superseded by default

    page2 = client.get("/feed", params={"theme": "ai", "limit": 1, "cursor": page1["next_cursor"]}).json()
    assert len(page2["items"]) == 1
    assert page2["items"][0]["fact_id"] != page1["items"][0]["fact_id"]
    assert page2["has_more"] is False
    assert page2["next_cursor"] is None

    with_sup = client.get("/feed", params={"theme": "ai", "include_superseded": "true", "limit": 10}).json()
    assert len(with_sup["items"]) == 3
    assert with_sup["total_verified_facts"] == 4


@pytest.mark.asyncio
async def test_download_agent_retries_fallback_on_limit_turns_and_ingest_link_passes_pdf_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary limit_turns retry + pre-discovered PDF candidate passthrough in ingest_link & stream."""
    cfg = Settings(
        data_dir=str(tmp_path),
        openrouter_api_key="test-key",
        download_agent_provider="openrouter",
        download_agent_model_id="primary/free-model",
        download_agent_fallback_model_id="fallback/mini-model",
        enable_decision_model=False,
        async_fact_extraction=False,
        background_cross_paper_synthesis=False,
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    factory = StubModelFactory(cfg)

    seen_models: list[str] = []

    class _LimitResult:
        stop_reason = "limit_turns"

        def __str__(self) -> str:
            return ""

    class _SavedResult:
        stop_reason = "end_turn"

        def __str__(self) -> str:
            return "Saved AnchorOpt."

    class _PerModelAgent:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        async def invoke_async(self, *_args: Any, **kwargs: Any) -> Any:
            wm = kwargs["invocation_state"][WORKING_MEMORY_STATE_KEY]
            if self.model_name == "primary/free-model":
                return _LimitResult()
            wm.put("saved_paper_ids", ["p-anchor"], author="paper_download_agent")
            wm.put("saved_paper_id", "p-anchor", author="paper_download_agent")
            return _SavedResult()

    def _fake_build(**kw: Any) -> tuple[Any, str]:
        chosen = kw.get("model_id_override") or cfg.download_agent_model_id
        seen_models.append(chosen)
        return _PerModelAgent(chosen), chosen

    monkeypatch.setattr("app.agents.download_agent.build_paper_download_agent", _fake_build)
    dl_res = await run_paper_download_agent(
        settings=cfg,
        model_factory=factory,
        paper_store=store,
        url="https://arxiv.org/abs/2612.25069",
        title="AnchorOpt",
    )
    assert seen_models == ["primary/free-model", "fallback/mini-model"]
    assert dl_res.status == "saved"
    assert dl_res.saved_paper_ids == ["p-anchor"]
    assert dl_res.model_used == "fallback/mini-model"

    # Verify both ingest_link and ingest_link_stream forward pre-discovered PDF candidates
    # into build_download_prompt / run_paper_download_agent (oa_hint_url).
    captured_hints: list[str | None] = []

    async def _fake_inspect(_url: str, **_kw: Any) -> dict[str, Any]:
        return {
            "url": "https://arxiv.org/abs/2612.25069",
            "status_code": 200,
            "content_type": "text/html",
            "is_pdf": False,
            "title": "AnchorOpt: Structured Runtime Optimization in Agent Harnesses",
            "doi": None,
            "citation_pdf_url": "https://arxiv.org/pdf/2612.25069",
            "pdf_candidates": ["https://arxiv.org/pdf/2612.25069"],
            "paywall_detected": False,
            "paywall_signals": [],
            "text_preview": "Abstract...",
        }

    async def _fake_run_dl(**kw: Any) -> Any:
        from app.agents.download_agent import DownloadAgentResult

        captured_hints.append(kw.get("oa_hint_url"))
        return DownloadAgentResult(status="failed", message="stub stop", model_used="stub")

    monkeypatch.setattr("app.agents.orchestrator.inspect_url_metadata", _fake_inspect)
    monkeypatch.setattr("app.agents.orchestrator.run_paper_download_agent", _fake_run_dl)

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path),
        model_factory=factory,
    )
    await system.ingest_link("https://arxiv.org/abs/2612.25069")
    assert captured_hints == ["https://arxiv.org/pdf/2612.25069"]

    # Streaming parity check: prompt built for ingest_link_stream contains the discovered PDF candidate
    captured_stream_prompts: list[str] = []

    async def _fake_stream_agent(**kw: Any):
        captured_stream_prompts.append(str(kw.get("prompt_input") or ""))
        if False:
            yield {}

    monkeypatch.setattr(system, "_stream_ingestion_agent", _fake_stream_agent)
    monkeypatch.setattr("app.agents.orchestrator.build_paper_download_agent", _fake_build)
    stream_events = [
        ev async for ev in system.ingest_link_stream("https://arxiv.org/abs/2612.25069")
    ]
    assert stream_events[-1]["type"] == "done"
    assert captured_stream_prompts
    assert "https://arxiv.org/pdf/2612.25069" in captured_stream_prompts[0]
    assert "skip `inspect_webpage`" in captured_stream_prompts[0]


@pytest.mark.asyncio
async def test_lookup_open_access_pdf_reminds_agent_when_pdf_already_staged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a valid PDF is already staged and unsaved, lookup_open_access_pdf nudges save_paper."""
    from types import SimpleNamespace

    from app.agents.tools import build_ingestion_tools
    from paper_core.models import PaperDocument, PaperMetadata, PaperPage

    store = create_local_dynamodb_paper_store(tmp_path)
    staged_doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="staged123456",
            title="AnchorOpt: Structured Runtime Optimization in Agent Harnesses",
            source_type="link",
            source_ref="https://arxiv.org/pdf/2612.25069",
            content_type="application/pdf",
            page_count=28,
            char_count=1000,
            has_raw_pdf=True,
        ),
        pages=[PaperPage(page_number=1, text="AnchorOpt abstract")],
    )

    async def _fake_search(**_kw: Any) -> list[dict[str, str]]:
        return [{"source": "arxiv", "title": "AnchorOpt", "pdf_url": "https://arxiv.org/pdf/2612.25069"}]

    monkeypatch.setattr("app.agents.tools.search_open_access_pdf", _fake_search)
    tools = {
        t.__name__ if callable(t) else getattr(t, "tool_name", ""): t
        for t in build_ingestion_tools(
            store,
            original_url="https://arxiv.org/abs/2612.25069",
            staged_doc=staged_doc,
            staged_raw=b"%PDF-1.4 test",
            staged_filename="2612.25069.pdf",
            allow_url_tools=True,
        )
    }
    lookup_tool = next(t for t in tools.values() if getattr(t, "tool_name", "") == "lookup_open_access_pdf")
    ctx = SimpleNamespace(invocation_state={WORKING_MEMORY_STATE_KEY: SharedWorkingMemory()})
    raw_out = await lookup_tool._tool_func(tool_context=ctx, query="AnchorOpt")
    parsed = json.loads(raw_out)
    assert "reminder" in parsed
    assert "staged123456" in parsed["reminder"]
    assert "save_paper" in parsed["reminder"]


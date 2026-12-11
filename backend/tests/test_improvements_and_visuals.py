"""Comprehensive tests for multimodal PDF figure/graph embedding & answer return,
structural overlapping chunking, Qdrant/OpenSearch hybrid search, embedder caching,
latency-budgeted reranking, Cognito RS256 JWT auth, pagination, SQS async ingestion,
structured-answer claim verification, and bundled research skills.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import jwt
import pymupdf
import pytest
from app.agents.decisions import extract_verifiable_claims_from_structured_answer
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from paper_core.auth import CognitoJwtVerifier, verify_origin_secret
from paper_core.chunker import chunk_paper_document
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder, NemotronEmbedder
from paper_core.models import (
    PaperAnalysis,
    PaperDocument,
    PaperEvidenceEvaluation,
    PaperMetadata,
    PaperPage,
    StructuredAnswer,
)
from paper_core.parser import parse_paper_bytes
from paper_core.search_engine import (
    OpenSearchHybridSearchEngine,
    QdrantHybridSearchEngine,
    SearchChunk,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_png_bytes(width: int = 240, height: int = 160, shade: int = 220) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.clear_with(shade)
    return pix.tobytes("png")


def _build_pdf_with_figure_and_graph() -> bytes:
    """Build a 2-page PDF with a vector-drawn chart (page 1) and embedded raster PNG (page 2)."""
    doc = pymupdf.open()

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (50, 60),
        "Neural Scaling Benchmarks\n\nAbstract: Evaluation of sub-100ms retrieval systems.",
        fontsize=11,
    )
    shape = p1.new_shape()
    shape.draw_line((80, 320), (460, 320))
    shape.draw_line((80, 140), (80, 320))
    for i in range(18):
        x0 = 90 + i * 20
        shape.draw_rect(pymupdf.Rect(x0, 300 - i * 8, x0 + 12, 320))
    shape.finish(color=(0.1, 0.3, 0.7), fill=(0.7, 0.85, 0.95), width=1.0)
    shape.commit()
    p1.insert_text(
        (80, 345),
        "Figure 1: Latency scaling graph comparing HNSW INT8 vs flat scan.",
        fontsize=10,
    )

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 60), "2. Architecture Overview", fontsize=12)
    p2.insert_image(pymupdf.Rect(80, 100, 420, 300), stream=_make_png_bytes(280, 180))
    p2.insert_text(
        (80, 325),
        "Figure 2: Embedded raster system diagram of multimodal indexing.",
        fontsize=10,
    )

    raw = doc.tobytes()
    doc.close()
    return raw


class SpyMultimodalEmbedder(LocalHashEmbedder):
    """Records every embed_multimodal call while returning deterministic local vectors."""

    def __init__(self, dimensions: int = 128) -> None:
        super().__init__(dimensions=dimensions)
        self.multimodal_calls: list[dict[str, Any]] = []

    async def embed_multimodal(
        self,
        *,
        text: str = "",
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: str = "document",
    ) -> list[float]:
        self.multimodal_calls.append(
            {
                "text": text,
                "image_len": len(image_bytes) if image_bytes else 0,
                "mime": image_mime_type,
                "purpose": purpose,
            }
        )
        return await self.embed(text or f"visual-{len(image_bytes or b'')}", purpose=purpose)


# ---------------------------------------------------------------------------
# 1. Multimodal PDF Figure & Graph Extraction, Embedding, Retrieval & Answer Return
# ---------------------------------------------------------------------------


async def test_pdf_figures_and_graphs_embedded_retrieved_and_served(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf_with_figure_and_graph()
    embedder = SpyMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, embedder=embedder, dimensions=128)

    doc = parse_paper_bytes(
        pdf_bytes,
        filename="scaling_benchmarks.pdf",
        content_type="application/pdf",
    )
    assert len(doc.pages) == 2
    assert doc.metadata.content_sha256

    saved = await store.asave(doc, raw_bytes=pdf_bytes, raw_filename="scaling_benchmarks.pdf")
    assert len(saved.visual_assets) >= 2
    kinds = {a.kind for a in saved.visual_assets}
    assert "figure_page" in kinds
    assert "embedded_image" in kinds
    assert saved.metadata.visual_asset_count == len(saved.visual_assets)

    # Every extracted figure/graph must be embedded via embed_multimodal with real image bytes!
    assert len(embedder.multimodal_calls) == len(saved.visual_assets)
    for call in embedder.multimodal_calls:
        assert call["image_len"] > 100
        assert call["purpose"] == "document"

    # Searching for a figure/graph retrieves the visual_figure chunk with asset_id & caption
    hits = await store.asearch_memory(
        "Figure 1 Latency scaling graph HNSW INT8",
        max_search_results=5,
        mode="hybrid",
    )
    visual_hits = [h for h in hits if (h.metadata or {}).get("chunk_type") == "visual_figure"]
    assert visual_hits, f"Expected visual_figure hit, got {[h.metadata for h in hits]}"
    asset_id = str(visual_hits[0].metadata["asset_id"])

    # Stored visual bytes are retrievable and match PNG/JPEG magic bytes
    resolved_visual = await store.aget_visual_bytes(saved.metadata.paper_id, asset_id)
    assert resolved_visual is not None
    visual_bytes, visual_mime = resolved_visual
    assert visual_mime in {"image/png", "image/jpeg"}
    assert visual_bytes.startswith(b"\x89PNG") or visual_bytes.startswith(b"\xff\xd8\xff")

    # Content-hash deduplication finds the already-saved paper
    dup = await store.afind_by_content_hash(saved.metadata.content_sha256)
    assert dup is not None
    assert dup.paper_id == saved.metadata.paper_id

    # Agent FastAPI endpoint GET /papers/{id}/visuals/{asset_id} serves the image
    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    app = create_app(settings=cfg, paper_store=store)
    client = TestClient(app)
    resp = client.get(f"/papers/{saved.metadata.paper_id}/visuals/{asset_id}")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/")
    assert len(resp.content) == len(visual_bytes)


def test_agent_returns_embedded_figures_and_sandbox_plots_in_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify InvocationResponse.visuals and StructuredAnswer.visuals return both PDF figures and sandbox plots."""
    pdf_bytes = _build_pdf_with_figure_and_graph()
    embedder = SpyMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, embedder=embedder, dimensions=128)
    doc = parse_paper_bytes(pdf_bytes, filename="charts.pdf", content_type="application/pdf")
    doc.metadata.analysis = PaperAnalysis(
        title="Neural Scaling Benchmarks",
        summary="Shows latency scaling curves.",
        key_findings=["p95 under 45 ms."],
    )
    doc.metadata.status = "processed"
    saved = store.save(doc, raw_bytes=pdf_bytes, raw_filename="charts.pdf")
    first_asset = saved.visual_assets[0]

    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    factory = AgentSystemFactory(cfg, paper_store=store)

    class FakeSandbox:
        def __init__(self) -> None:
            self.collected_output_files = [
                SimpleNamespace(name="latency_plot.png", content=_make_png_bytes(120, 80, 180))
            ]

    fake_sandbox = FakeSandbox()
    monkeypatch.setattr(factory, "_resolve_sandbox", lambda _sid: fake_sandbox)

    class FakeAgent:
        def __init__(self, *, working_memory: Any, **_: Any) -> None:
            self.wm = working_memory

        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            # Simulate agent matching/viewing PDF figure and calling present_answer
            self.wm.put(
                "viewed_visuals",
                [
                    {
                        "paper_id": saved.metadata.paper_id,
                        "paper_title": saved.metadata.title,
                        "asset_id": first_asset.asset_id,
                        "page_number": first_asset.page_number,
                        "caption": first_asset.caption,
                        "kind": first_asset.kind,
                        "image_url": f"/api/papers/{saved.metadata.paper_id}/visuals/{first_asset.asset_id}",
                        "relevance_note": "Inspected directly via read_paper",
                    }
                ],
                author="read_paper",
            )
            self.wm.put(
                "structured_answer",
                StructuredAnswer(
                    short_answer="Figure 1 shows sub-45ms latency scaling.",
                    confidence_level="strong",
                    confidence_summary="Direct benchmark curve in Figure 1.",
                ).model_dump(),
                author="present_answer",
            )
            return SimpleNamespace(
                stop_reason="end_turn",
                metrics=None,
                __str__=lambda self: "Figure 1 shows sub-45ms latency scaling.",
            )

    monkeypatch.setattr(
        factory,
        "_build_paper_agent",
        lambda **kwargs: FakeAgent(working_memory=kwargs["working_memory"]),
    )

    app = create_app(settings=cfg, paper_store=store, agent_system=factory)
    client = TestClient(app)
    resp = client.post("/invocations", json={"prompt": "Show Figure 1 scaling curve"})
    assert resp.status_code == 200
    body = resp.json()

    assert len(body["visuals"]) == 2
    kinds = {v["kind"] for v in body["visuals"]}
    assert first_asset.kind in kinds
    assert "generated_plot" in kinds
    # Also mirrored inside structured_answer.visuals
    assert len(body["structured_answer"]["visuals"]) == 2
    plot = next(v for v in body["visuals"] if v["kind"] == "generated_plot")
    assert plot["image_data_url"].startswith("data:image/png;base64,")


# ---------------------------------------------------------------------------
# 2. Structural Overlapping Chunker (No 16-chunk cap, section-aware, overlap)
# ---------------------------------------------------------------------------


def test_structural_chunker_preserves_sections_overlap_and_exceeds_old_cap() -> None:
    pages = [
        PaperPage(
            page_number=p,
            text=(
                f"{p}. Section {p} Results\n\n"
                + "\n\n".join(
                    f"Paragraph {p}.{j}: The experimental protocol evaluated metric alpha-{p}-{j} "
                    "across multiple independent runs with consistent variance estimates."
                    for j in range(10)
                )
            ),
        )
        for p in range(1, 8)
    ]
    total_chars = sum(len(p.text) for p in pages)
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="long-paper-1",
            title="Long Scientific Paper",
            source_type="upload",
            source_ref="long.pdf",
            content_type="text/plain",
            page_count=len(pages),
            char_count=total_chars,
        ),
        pages=pages,
    )
    chunks = chunk_paper_document(doc, chunk_chars=700, overlap_chars=140, max_chunks=200)
    assert len(chunks) > 16  # Exceeds previous hardcoded 16-chunk limit
    assert any("Section 7 Results" in c.section for c in chunks)
    # Adjacent chunks on the same page share overlapping tail words
    same_page_pairs = [
        (chunks[i], chunks[i + 1])
        for i in range(len(chunks) - 1)
        if chunks[i].page_number == chunks[i + 1].page_number
        and chunks[i].section == chunks[i + 1].section
    ]
    assert same_page_pairs
    overlap_found = any(
        len(set(a.text.split()[-12:]) & set(b.text.split()[:30])) >= 3
        for a, b in same_page_pairs
    )
    assert overlap_found


# ---------------------------------------------------------------------------
# 3. Dedicated Hybrid Search Engines (Qdrant & OpenSearch single-RPC pre-filter)
# ---------------------------------------------------------------------------


async def test_qdrant_and_opensearch_hybrid_search_engines_pre_filter() -> None:
    recorded_qdrant: list[dict[str, Any]] = []

    def qdrant_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded_qdrant.append({"method": request.method, "path": request.url.path, "body": body})
        if request.url.path.endswith("/points/query"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "id": "pt-1",
                                "score": 0.91,
                                "payload": {
                                    "_key": "chunk-1",
                                    "content": "FlashAttention-3 FP8 throughput",
                                    "paper_id": "p-1",
                                    "tenant_id": "tenant-a",
                                    "chunk_type": "text_chunk",
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, json={"result": {"status": "ok"}})

    qdrant = QdrantHybridSearchEngine(
        url="http://qdrant.internal:6333",
        collection_name="papers",
        dimensions=4,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(qdrant_handler)),
    )
    await qdrant.upsert_chunks(
        [
            SearchChunk(
                key="chunk-1",
                paper_id="p-1",
                content="FlashAttention-3 FP8 throughput",
                vector=[0.1, 0.2, 0.3, 0.4],
                metadata={"paper_id": "p-1", "tenant_id": "tenant-a"},
            )
        ]
    )
    hits, elapsed = await qdrant.search(
        query="FlashAttention-3",
        query_vector=[0.1, 0.2, 0.3, 0.4],
        top_k=5,
        mode="hybrid",
        allowed_paper_ids=["p-1"],
        excluded_paper_ids=["p-9"],
        tenant_id="tenant-a",
    )
    assert len(hits) == 1
    assert hits[0].metadata["paper_id"] == "p-1"
    assert elapsed >= 0.0
    query_req = next(r for r in recorded_qdrant if r["path"].endswith("/points/query"))
    assert len(query_req["body"]["prefetch"]) == 2  # dense + sparse in single RPC
    assert query_req["body"]["filter"]["must_not"][0]["match"]["any"] == ["p-9"]

    # OpenSearch hybrid engine
    recorded_os: list[dict[str, Any]] = []

    def os_handler(request: httpx.Request) -> httpx.Response:
        body = (
            json.loads(request.content.decode("utf-8"))
            if request.content and not request.url.path.endswith("/_bulk")
            else {}
        )
        recorded_os.append({"method": request.method, "path": request.url.path, "body": body})
        if request.url.path.endswith("/_search"):
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "hits": [
                            {
                                "_id": "chunk-2",
                                "_score": 4.2,
                                "_source": {
                                    "key": "chunk-2",
                                    "paper_id": "p-2",
                                    "content": "Magnesium L-threonate RCT",
                                    "metadata": {"paper_id": "p-2", "chunk_type": "text_chunk"},
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(200, json={"acknowledged": True})

    os_engine = OpenSearchHybridSearchEngine(
        url="http://opensearch.internal:9200",
        index_name="papers",
        dimensions=4,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(os_handler)),
    )
    os_hits, _ = await os_engine.search(
        query="Magnesium RCT",
        query_vector=[0.2, 0.3, 0.4, 0.5],
        top_k=5,
        mode="hybrid",
        allowed_paper_ids=["p-2"],
        excluded_paper_ids=["p-bad"],
    )
    assert len(os_hits) == 1
    assert os_hits[0].metadata["paper_id"] == "p-2"
    os_search = next(r for r in recorded_os if r["path"].endswith("/_search"))
    hybrid_queries = os_search["body"]["query"]["hybrid"]["queries"]
    assert len(hybrid_queries) == 2
    pre_filter = hybrid_queries[0]["bool"]["filter"][0]
    assert pre_filter["bool"]["must_not"][0]["terms"]["paper_id"] == ["p-bad"]


# ---------------------------------------------------------------------------
# 4. Embedder LRU+TTL Query Cache & Batched Passage Embedding
# ---------------------------------------------------------------------------


async def test_nemotron_embedder_query_cache_and_batching() -> None:
    call_count = 0
    unit_vec = [1.0] + [0.0] * 127

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        payload = json.loads(request.content.decode("utf-8"))
        inp = payload["input"]
        count = len(inp) if isinstance(inp, list) else 1
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": unit_vec} for i in range(count)]},
        )

    embedder = NemotronEmbedder(
        endpoint_url="https://embed.internal/v1/embeddings",
        api_key="test-key",
        dimensions=128,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    v1 = await embedder.embed("repeat query", purpose="query")
    assert embedder.last_cache_hit is False
    v2 = await embedder.embed("repeat query", purpose="query")
    assert embedder.last_cache_hit is True
    assert v1 == v2
    assert call_count == 1  # Cache prevented second HTTP round-trip!

    batch_vecs = await embedder.embed_batch(["p1", "p2", "p3", "p4"], purpose="document", batch_size=4)
    assert len(batch_vecs) == 4
    assert call_count == 2  # All 4 passages sent in 1 batched HTTP call!


# ---------------------------------------------------------------------------
# 5. Latency-Budgeted Reranking Timeout Fail-Open & High-Margin Skip
# ---------------------------------------------------------------------------


async def test_reranker_budget_timeout_fails_open_with_telemetry(tmp_path: Path) -> None:
    class SlowReranker:
        async def rerank(self, query: str, documents: list[str], *, top_n: int) -> list[tuple[int, float]]:
            await asyncio.sleep(0.2)
            return [(0, 0.99)]

    store = create_local_dynamodb_paper_store(
        tmp_path,
        reranker=SlowReranker(),
        rerank_budget_ms=15.0,
        retrieval_mode="hybrid",
    )
    for pid, text in [
        ("p-a", "Magnesium L-threonate improves deep sleep duration."),
        ("p-b", "Sleep hygiene and circadian rhythms in shift workers."),
    ]:
        doc = parse_paper_bytes(text.encode(), filename=f"{pid}.txt")
        doc.metadata.paper_id = pid
        await store.asave(doc)

    entries = await store.asearch_memory("deep sleep magnesium", max_search_results=2)
    assert len(entries) >= 1
    assert store.last_telemetry is not None
    assert store.last_telemetry.rerank_skipped is True
    assert store.last_telemetry.rerank_skip_reason == "budget_timeout"


# ---------------------------------------------------------------------------
# 6. Cognito RS256 JWKS Verification, Origin Secret, Pagination & SQS Async
# ---------------------------------------------------------------------------


def test_cognito_rs256_jwt_verifier_and_origin_secret() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    pool_id = "us-east-1_TestPool123"
    client_id = "test-client-abc"
    issuer = f"https://cognito-idp.us-east-1.amazonaws.com/{pool_id}"

    class FakeJwkClient:
        def get_signing_key_from_jwt(self, _token: str) -> Any:
            return SimpleNamespace(key=public_key)

    verifier = CognitoJwtVerifier(
        region="us-east-1",
        user_pool_id=pool_id,
        client_id=client_id,
        enforce_auth=True,
        jwk_client=FakeJwkClient(),
    )
    assert verifier.verifies_cryptographically is True

    valid_tok = jwt.encode(
        {
            "sub": "user-uuid-42",
            "email": "alice@example.edu",
            "token_use": "access",
            "client_id": client_id,
            "iss": issuer,
            "exp": int(time.time()) + 3600,
        },
        private_key,
        algorithm="RS256",
    )
    user = verifier.authenticate(f"Bearer {valid_tok}")
    assert user.user_id == "user-uuid-42"
    assert user.email == "alice@example.edu"

    # Expired token must be rejected with 401
    expired_tok = jwt.encode(
        {
            "sub": "user-uuid-42",
            "token_use": "access",
            "client_id": client_id,
            "iss": issuer,
            "exp": int(time.time()) - 60,
        },
        private_key,
        algorithm="RS256",
    )
    with pytest.raises(Exception) as exc_exp:
        verifier.authenticate(f"Bearer {expired_tok}")
    assert getattr(exc_exp.value, "status_code", None) == 401

    # Wrong client_id must be rejected with 401
    wrong_client_tok = jwt.encode(
        {
            "sub": "user-uuid-42",
            "token_use": "access",
            "client_id": "other-app",
            "iss": issuer,
            "exp": int(time.time()) + 3600,
        },
        private_key,
        algorithm="RS256",
    )
    with pytest.raises(Exception) as exc_cli:
        verifier.authenticate(f"Bearer {wrong_client_tok}")
    assert getattr(exc_cli.value, "status_code", None) == 401

    # Origin secret enforcement
    verify_origin_secret("top-secret-header", "top-secret-header")
    with pytest.raises(Exception) as exc_orig:
        verify_origin_secret("wrong-secret", "top-secret-header")
    assert getattr(exc_orig.value, "status_code", None) == 403


def test_bff_pagination_visuals_and_async_sqs_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bff_path = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("bff_main_improvements_test", bff_path)
    assert spec and spec.loader
    bff_mod = importlib.util.module_from_spec(spec)
    sys.modules["bff_main_improvements_test"] = bff_mod
    spec.loader.exec_module(bff_mod)

    store = create_local_dynamodb_paper_store(tmp_path)
    for i in range(4):
        doc = parse_paper_bytes(f"Research paper {i} content.".encode(), filename=f"p{i}.txt")
        doc.metadata.paper_id = f"paper-{i}"
        store.save(doc)

    sent_messages: list[dict[str, Any]] = []

    class FakeSqsClient:
        def send_message(self, **kwargs: Any) -> dict[str, str]:
            sent_messages.append(kwargs)
            return {"MessageId": "sqs-msg-1"}

    class DummyRuntime:
        def invoke_agent_runtime(self, **_kwargs: Any) -> dict[str, Any]:
            return {"response": []}

    monkeypatch.setenv(
        "INGESTION_QUEUE_URL",
        "https://sqs.us-east-1.amazonaws.com/123456789012/paper-qa-ingest",
    )
    app = bff_mod.create_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test",
        paper_store=store,
        agentcore_client=DummyRuntime(),
        require_auth=False,
        sqs_client=FakeSqsClient(),
    )
    client = TestClient(app)

    # Cursor pagination on GET /api/papers
    p1 = client.get("/api/papers?limit=2")
    assert p1.status_code == 200
    assert len(p1.json()) == 2
    cursor = p1.headers.get("X-Next-Cursor")
    assert cursor
    p2 = client.get(f"/api/papers?limit=2&cursor={cursor}")
    assert p2.status_code == 200
    assert len(p2.json()) == 2

    # Async SQS ingestion
    q_resp = client.post(
        "/api/papers/ingest-async",
        json={"action": "ingest_link", "url": "https://arxiv.org/abs/1706.03762"},
    )
    assert q_resp.status_code == 202
    assert q_resp.json()["status"] == "queued"
    assert len(sent_messages) == 1


# ---------------------------------------------------------------------------
# 7. Structured-Answer Claim Verification & Bundled Research Skills
# ---------------------------------------------------------------------------


def test_claim_verification_extracts_structured_answer_claims_and_default_skills_load(
    tmp_path: Path,
) -> None:
    sa = StructuredAnswer(
        short_answer="Magnesium L-threonate increased deep sleep by 22 minutes.",
        confidence_level="strong",
        confidence_summary="Supported by double-blind RCT.",
        key_takeaways=["Slow-wave sleep rose by +22 min (p=0.003)."],
        paper_evaluations=[
            PaperEvidenceEvaluation(
                paper_id="p-rct",
                paper_title="Magnesium Sleep RCT",
                evidence_rating=5,
                study_design="causal_experiment",
                proves_causation=True,
                sample_size="n=184",
                sample_adequacy="moderate",
                main_approach="Double-blind crossover trial.",
                main_findings=["Primary endpoint met at week 8."],
                limitations=["Short 8-week follow-up."],
                rating_rationale="Well-controlled causal design.",
            )
        ],
    )
    extracted = extract_verifiable_claims_from_structured_answer(
        sa,
        fallback_text="I have presented the structured answer above.",
    )
    joined = "\n".join(extracted)
    assert "22 minutes" in joined
    assert "Slow-wave sleep rose by +22 min" in joined
    assert "Primary endpoint met at week 8." in joined

    # Bundled research skills load by default
    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path), enable_decision_model=False)
    skill_dirs = cfg.agent_skills_dirs_list
    assert len(skill_dirs) >= 1
    skill_names = {p.name for p in Path(skill_dirs[0]).iterdir() if (p / "SKILL.md").is_file()}
    assert {"literature-review", "structured-extraction", "quantitative-analysis"} <= skill_names


def test_agent_and_bff_prod_startup_smoke_without_injected_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure Agent and BFF factories boot cleanly and pass /ping without mocked paper_store."""
    # 1. Agent with local store factory
    local_cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        embedding_provider="local",
        reranker_provider="none",
        search_engine_backend="dynamodb",
        search_engine_collection="research_papers",
    )
    local_app = create_app(settings=local_cfg)
    assert TestClient(local_app).get("/ping").status_code == 200

    # 2. Agent with AWS prod store factory (matches infra/stacks/agentcore_stack.py runtime_env)
    aws_cfg = Settings(
        aws_region="eu-north-1",
        environment="prod",
        paper_store_backend="aws",
        session_storage_backend="dynamodb",
        agent_storage_table_name="paper-qa-prod-agent-storage",
        dynamodb_table_name="paper-qa-prod-sessions",
        papers_s3_bucket="paper-qa-prod-papers",
        embedding_provider="nemotron",
        embedding_dimensions=2048,
        nemotron_api_key_secret_arn="prod_openrouter_api_key_research_papers",
        reranker_provider="openrouter",
        retrieval_mode="hybrid",
        search_engine_backend="dynamodb",
        search_engine_collection="research_papers",
        gemini_api_key_secret_arn="prod_gemini_api_key_research_papers",
        sandbox_backend="agentcore",
    )
    aws_app = create_app(settings=aws_cfg)
    ping_resp = TestClient(aws_app).get("/ping")
    assert ping_resp.status_code == 200
    assert ping_resp.json()["status"] == "Healthy"

    # 3. BFF with AWS prod env vars (matches infra/stacks/edge_stack.py bff_env)
    bff_path = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("bff_main_prod_startup_test", bff_path)
    assert spec and spec.loader
    bff_mod = importlib.util.module_from_spec(spec)
    sys.modules["bff_main_prod_startup_test"] = bff_mod
    spec.loader.exec_module(bff_mod)
    monkeypatch.setenv("AWS_REGION", "eu-north-1")
    monkeypatch.setenv("AGENT_STORAGE_TABLE_NAME", "paper-qa-prod-agent-storage")
    monkeypatch.setenv("DYNAMODB_TABLE_NAME", "paper-qa-prod-sessions")
    monkeypatch.setenv("PAPERS_S3_BUCKET", "paper-qa-prod-papers")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "nemotron")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "2048")
    monkeypatch.setenv("NEMOTRON_API_KEY_SECRET_ARN", "prod_openrouter_api_key_research_papers")
    monkeypatch.setenv("RERANKER_PROVIDER", "openrouter")
    monkeypatch.setenv("SEARCH_ENGINE_BACKEND", "dynamodb")
    monkeypatch.setenv("SEARCH_ENGINE_COLLECTION", "research_papers")
    bff_app = bff_mod.create_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/prod",
        cognito_user_pool_id="eu-north-1_TESTPOOL",
        cognito_client_id="testclientid",
        require_auth=True,
    )
    bff_ping = TestClient(bff_app).get("/ping")
    assert bff_ping.status_code == 200
    assert bff_ping.json()["status"] == "Healthy"


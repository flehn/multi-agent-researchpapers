"""Tests for strands-dynamodb-storage exclusive paper retrieval and Nemotron-3.5-Embed-1B-BF16 embedder."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.agents.tools import build_paper_reader_tools
from app.config import Settings
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import NemotronEmbedder
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.reranker import BedrockReranker, OpenRouterReranker
from paper_core.store import LocalPaperStore
from test_parser_and_store import _build_minimal_pdf


@pytest.mark.asyncio
async def test_nemotron_embedder_openrouter_nim_vllm_sagemaker_and_matryoshka() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        # Return native 2048-d vector
        raw_vec = [0.5 if i % 2 == 0 else -0.25 for i in range(2048)]
        if str(request.url).endswith("/v2/embed"):
            return httpx.Response(200, json={"embeddings": {"float": [raw_vec]}})
        return httpx.Response(200, json={"data": [{"embedding": raw_vec}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # 0. OpenRouter default endpoint (text + multimodal image+text)
        openrouter = NemotronEmbedder(
            endpoint_url="https://openrouter.ai/api/v1/embeddings",
            model_id="nvidia/nemotron-3.5-embed-1b:free",
            dimensions=2048,
            api_key="sk-or-v1-test-key",
            http_client=client,
        )
        assert openrouter.resolved_format == "openrouter"
        or_q = await openrouter.embed("What is FlashAttention?", purpose="query")
        or_mm = await openrouter.embed_multimodal(
            text="Architecture figure",
            image_bytes=b"\x89PNG\r\n\x1a\nfake",
            image_mime_type="image/png",
            purpose="document",
        )
        assert len(or_q) == 2048
        assert len(or_mm) == 2048
        assert captured[0]["headers"]["authorization"] == "Bearer sk-or-v1-test-key"
        assert captured[0]["body"]["model"] == "nvidia/nemotron-3.5-embed-1b:free"
        assert captured[0]["body"]["input_type"] == "query"
        assert "truncate" not in captured[0]["body"]
        assert "modality" not in captured[0]["body"]
        or_blocks = captured[1]["body"]["input"][0]["content"]
        assert or_blocks[0] == {"type": "text", "text": "Architecture figure"}
        assert or_blocks[1]["type"] == "image_url"
        assert or_blocks[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert captured[1]["body"]["input_type"] == "document"

        # 1. Direct NVIDIA Hosted NIM /v1/embeddings (native 2048 dims, query vs passage)
        nim = NemotronEmbedder(
            endpoint_url="https://integrate.api.nvidia.com/v1/embeddings",
            model_id="nvidia/nemotron-3.5-embed-1b",
            dimensions=2048,
            api_key="nvapi-test-key",
            http_client=client,
        )
        doc_vec = await nim.embed("FlashAttention uses SRAM tiling.", purpose="document")
        qry_vec = await nim.embed("How does SRAM tiling work?", purpose="query")
        assert len(doc_vec) == 2048
        assert len(qry_vec) == 2048
        assert captured[2]["body"]["input_type"] == "passage"
        assert captured[2]["body"]["truncate"] == "END"
        assert captured[2]["body"]["dimensions"] == 2048
        assert captured[2]["headers"]["authorization"] == "Bearer nvapi-test-key"
        assert captured[3]["body"]["input_type"] == "query"

        # 2. Self-hosted vLLM /v2/embed (multimodal image + text + Matryoshka 1024-d truncation)
        vllm = NemotronEmbedder(
            endpoint_url="http://vllm-internal.local:8000/v2/embed",
            model_id="nvidia/Nemotron-3.5-Embed-1B-BF16",
            dimensions=1024,
            http_client=client,
        )
        mm_vec = await vllm.embed_multimodal(
            text="Figure 1 architecture chart",
            image_bytes=b"\x89PNG\r\n\x1a\nfake",
            image_mime_type="image/png",
            purpose="document",
        )
        assert len(mm_vec) == 1024
        # Matryoshka truncated vector must be L2-normalized
        norm = math.sqrt(sum(v * v for v in mm_vec))
        assert abs(norm - 1.0) < 1e-5
        assert captured[4]["body"]["input_type"] == "document"
        content_blocks = captured[4]["body"]["inputs"][0]["content"]
        assert content_blocks[0]["type"] == "image_url"
        assert content_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert content_blocks[1] == {"type": "text", "text": "Figure 1 architecture chart"}

    # 3. Self-hosted Amazon SageMaker endpoint
    sagemaker_calls: list[dict[str, Any]] = []

    class FakeSageMakerRuntime:
        def invoke_endpoint(self, **kwargs: Any) -> dict[str, Any]:
            sagemaker_calls.append(kwargs)
            vec = [0.1] * 2048
            return {"Body": io.BytesIO(json.dumps({"embeddings": {"float": [vec]}}).encode("utf-8"))}

    sm_embedder = NemotronEmbedder(
        sagemaker_endpoint="nemotron-embed-1b-prod",
        dimensions=2048,
        sagemaker_client=FakeSageMakerRuntime(),
    )
    sm_vec = await sm_embedder.embed("Quantum error correction", purpose="query")
    assert len(sm_vec) == 2048
    assert sagemaker_calls[0]["EndpointName"] == "nemotron-embed-1b-prod"
    sm_body = json.loads(sagemaker_calls[0]["Body"].decode("utf-8"))
    assert sm_body["input_type"] == "query"


@pytest.mark.asyncio
async def test_gemini_embedding_2_openrouter_default_contract() -> None:
    captured: list[dict[str, Any]] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        # Simulate transient OpenRouter 529 overload on first call to verify retry
        if attempts == 1:
            return httpx.Response(529, text='{"error":{"message":"provider overloaded"}}')
        inp = body["input"]
        count = len(inp) if isinstance(inp, list) else 1
        # Return unnormalized 2048-d vector (and 3072-d on batch) to verify Matryoshka truncation + L2 norm
        raw_dim = 3072 if count > 1 else 2048
        raw_vec = [2.0 if i % 2 == 0 else -1.0 for i in range(raw_dim)]
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": raw_vec} for i in range(count)]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        embedder = NemotronEmbedder(
            api_key="sk-or-v1-gemini-test",
            retry_backoff_seconds=0.0,
            http_client=client,
        )
        assert embedder.model_id == "google/gemini-embedding-2"
        assert embedder.dimensions == 2048
        assert embedder.resolved_format == "openrouter"

        q_vec = await embedder.embed("How does DIAMOND train a diffusion world model?", purpose="query")
        assert len(q_vec) == 2048
        assert abs(math.sqrt(sum(v * v for v in q_vec)) - 1.0) < 1e-5

        mm_vec = await embedder.embed_multimodal(
            text="Poster figure showing Atari rollout frames",
            image_bytes=b"\x89PNG\r\n\x1a\nfake",
            image_mime_type="image/webp",
            purpose="document",
        )
        assert len(mm_vec) == 2048
        assert abs(math.sqrt(sum(v * v for v in mm_vec)) - 1.0) < 1e-5

        batch_vecs = await embedder.embed_batch(["chunk one", "chunk two"], purpose="document")
        assert len(batch_vecs) == 2
        for vec in batch_vecs:
            assert len(vec) == 2048
            assert abs(math.sqrt(sum(v * v for v in vec)) - 1.0) < 1e-5

        # First query call failed with 529 then succeeded on retry -> index 1 is successful query payload
        assert captured[0]["body"]["model"] == "google/gemini-embedding-2"
        assert captured[1]["body"]["input_type"] == "search_query"
        assert captured[1]["body"]["dimensions"] == 2048
        assert captured[1]["body"]["provider"] == {"allow_fallbacks": True}

        # Multimodal document call
        assert captured[2]["body"]["input_type"] == "search_document"
        assert captured[2]["body"]["provider"] == {"allow_fallbacks": True}
        mm_blocks = captured[2]["body"]["input"][0]["content"]
        assert mm_blocks[0] == {"type": "text", "text": "Poster figure showing Atari rollout frames"}
        assert mm_blocks[1]["image_url"]["url"].startswith("data:image/webp;base64,")

        # Batched document call
        assert captured[3]["body"]["input_type"] == "search_document"
        assert captured[3]["body"]["input"] == ["chunk one", "chunk two"]
        assert captured[3]["body"]["provider"] == {"allow_fallbacks": True}


@pytest.mark.asyncio
async def test_openrouter_and_bedrock_rerankers_reorder_dynamodb_results(tmp_path: Path) -> None:
    rerank_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        rerank_requests.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        docs: list[str] = body["documents"]
        # Deliberately rank whichever document mentions "Sleep" first to prove reranker controls final order
        sleep_idx = next((i for i, d in enumerate(docs) if "Sleep" in d), 0)
        other_idx = 0 if sleep_idx != 0 else min(1, len(docs) - 1)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "results": [
                    {"index": sleep_idx, "relevance_score": 0.97},
                    {"index": other_idx, "relevance_score": 0.12},
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        reranker = OpenRouterReranker(
            model_id="nvidia/nemotron-3.5-rerank-8b:free",
            api_key="sk-or-v1-test-key",
            http_client=client,
        )
        store = create_local_dynamodb_paper_store(tmp_path, dimensions=2048, reranker=reranker)

        doc_flash = parse_paper_bytes(b"GPU SRAM tiling for FlashAttention.", filename="flash.txt")
        doc_flash.metadata.title = "FlashAttention Paper"
        await store.asave(doc_flash)

        doc_sleep = parse_paper_bytes(b"Sleep consolidation boosts declarative memory.", filename="sleep.txt")
        doc_sleep.metadata.title = "Sleep Paper"
        await store.asave(doc_sleep)

        hits = await store.asearch_memory("GPU SRAM tiling", max_search_results=2)
        assert len(hits) == 2
        assert (hits[0].metadata or {}).get("paper_id") == doc_sleep.metadata.paper_id
        assert (hits[0].metadata or {}).get("_rerank_score") == pytest.approx(0.97)
        assert rerank_requests[0]["url"] == "https://openrouter.ai/api/v1/rerank"
        assert rerank_requests[0]["headers"]["authorization"] == "Bearer sk-or-v1-test-key"
        assert rerank_requests[0]["body"]["model"] == "nvidia/nemotron-3.5-rerank-8b:free"

    # Verify fail-open fallback when OpenRouter returns 429
    def error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as err_client:
        failing_reranker = OpenRouterReranker(
            api_key="sk-or-v1-test-key",
            fail_open=True,
            http_client=err_client,
        )
        fallback_ranked = await failing_reranker.rerank("query", ["doc0", "doc1", "doc2"], top_n=2)
        assert [idx for idx, _ in fallback_ranked] == [0, 1]

    # Verify optional BedrockReranker wrapper
    class FakeBedrockAgentRuntime:
        def rerank(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["queries"][0]["textQuery"]["text"] == "q"
            return {"results": [{"index": 1, "relevanceScore": 0.91}, {"index": 0, "relevanceScore": 0.22}]}

    bedrock_reranker = BedrockReranker(bedrock_agent_client=FakeBedrockAgentRuntime())
    br_ranked = await bedrock_reranker.rerank("q", ["first", "second"], top_n=2)
    assert br_ranked == [(1, 0.91), (0, 0.22)]


@pytest.mark.asyncio
async def test_dynamodb_paper_store_s3_offload_vector_search_scoping_and_delete(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=2048)

    # Create an incompressible (>400 KB post-gzip) PDF so DynamoDBStorage triggers S3 offload
    import random

    base_pdf = _build_minimal_pdf("FlashAttention uses GPU SRAM tiling to reduce HBM traffic.")
    large_pdf = base_pdf + b"\n%" + random.Random(42).randbytes(410_000)
    doc_flash = parse_paper_bytes(large_pdf, filename="flash.pdf")
    doc_flash.metadata.title = "FlashAttention: IO-Aware Exact Attention"
    doc_flash.metadata.analysis = PaperAnalysis(
        title=doc_flash.metadata.title,
        authors=["Tri Dao"],
        summary="Uses GPU SRAM tiling to reduce HBM memory accesses.",
        key_findings=["3x faster than standard attention."],
        topics=["attention", "GPU", "SRAM"],
    )
    await store.asave(doc_flash, raw_bytes=large_pdf, raw_filename="flash.pdf")

    doc_sleep = parse_paper_bytes(
        b"Sleep consolidation improves declarative word memory in randomized controlled trials.",
        filename="sleep.txt",
    )
    doc_sleep.metadata.title = "Sleep and Memory Consolidation"
    doc_sleep.metadata.analysis = PaperAnalysis(
        title=doc_sleep.metadata.title,
        summary="Full night of sleep improves word recall.",
        topics=["sleep", "memory"],
    )
    await store.asave(doc_sleep)

    # 1. Oversized PDF (>380 KB) round-trips identically through DynamoDBStorage S3 offload
    loaded_bytes = await store.aget_raw_bytes(doc_flash.metadata.paper_id)
    assert loaded_bytes == large_pdf
    # Confirm pointer item in DynamoDB has s3=True flag (offloaded, not stored inline)
    raw_ddb_item = store.base_storage._client.get_item(  # type: ignore[attr-defined]
        TableName="paper-qa-local-agent-storage",
        Key={
            "pk": {"S": "papers/catalog"},
            "sk": {"S": f"raw/{doc_flash.metadata.paper_id}"},
        },
    )["Item"]
    assert raw_ddb_item.get("s3", {}).get("BOOL") is True

    # 2. Semantic search via DynamoDBMemoryStore ranks the matching paper first
    hits = await store.asearch_memory("GPU SRAM tiling for HBM attention", max_search_results=2)
    assert hits
    assert hits[0].metadata is not None
    assert hits[0].metadata["paper_id"] == doc_flash.metadata.paper_id

    # 3. Scoped memory search respects allowed_paper_ids
    scoped_hits = await store.asearch_memory(
        "GPU SRAM tiling",
        allowed_paper_ids=[doc_sleep.metadata.paper_id],
        max_search_results=5,
    )
    assert all((h.metadata or {}).get("paper_id") == doc_sleep.metadata.paper_id for h in scoped_hits)

    # 4. Delete removes metadata, raw offloaded PDF, AND DynamoDBMemoryStore vectors
    assert await store.adelete(doc_flash.metadata.paper_id) is True
    assert await store.aget(doc_flash.metadata.paper_id) is None
    assert await store.aget_raw_bytes(doc_flash.metadata.paper_id) is None
    remaining_hits = await store.asearch_memory("GPU SRAM tiling", max_search_results=5)
    assert all((h.metadata or {}).get("paper_id") != doc_flash.metadata.paper_id for h in remaining_hits)


def test_agent_rejects_non_dynamodb_paper_store(tmp_path: Path) -> None:
    legacy_store = LocalPaperStore(tmp_path)
    cfg = Settings(data_dir=str(tmp_path))

    with pytest.raises(TypeError, match="DynamoDBPaperStore"):
        AgentSystemFactory(cfg, paper_store=legacy_store)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="DynamoDBPaperStore"):
        build_paper_reader_tools(legacy_store)  # type: ignore[arg-type]

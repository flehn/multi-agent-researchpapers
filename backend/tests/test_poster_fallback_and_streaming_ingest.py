"""Tests for multimodal 503 text fallback, embedder retries, and live SSE ingestion streams."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from conftest import StubModelFactory, latest_turn_prompt_and_results
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder, NemotronEmbedder
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.traces import LocalTraceStore
from strands.types.exceptions import StorageError

# Minimal valid 1x1 PNG bytes
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2S0AAAAASUVORK5CYII="
)


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for frame in raw_text.replace("\r\n", "\n").split("\n\n"):
        data_lines = [
            line[5:].lstrip()
            for line in frame.splitlines()
            if line.startswith("data:")
        ]
        if not data_lines:
            continue
        events.append(json.loads("\n".join(data_lines)))
    return events


@pytest.mark.asyncio
async def test_nemotron_embedder_retries_transient_503_and_fast_fails_image_safety_503() -> None:
    text_calls = 0

    def flaky_text_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal text_calls
        text_calls += 1
        if text_calls == 1:
            return httpx.Response(503, text='{"error":{"message":"upstream busy"}}')
        vec = [0.25] * 128
        return httpx.Response(200, json={"data": [{"embedding": vec}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky_text_handler)) as client:
        embedder = NemotronEmbedder(
            endpoint_url="https://openrouter.ai/api/v1/embeddings",
            model_id="nvidia/nemotron-3.5-embed-1b:free",
            dimensions=128,
            api_key="sk-or-v1-test",
            max_retries=2,
            retry_backoff_seconds=0.0,
            http_client=client,
        )
        vec = await embedder.embed("DIAMOND diffusion world model", purpose="document")
        assert len(vec) == 128
        assert text_calls == 2

    # Image request hitting NVIDIA NIM content-safety 503 fails fast (max 1 retry = 2 calls)
    image_calls = 0

    def safety_503_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal image_calls
        image_calls += 1
        return httpx.Response(
            503,
            text='{"error":{"message":"content safety screening is temporarily unavailable"}}',
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(safety_503_handler)) as client:
        embedder = NemotronEmbedder(
            endpoint_url="https://openrouter.ai/api/v1/embeddings",
            model_id="nvidia/nemotron-3.5-embed-1b:free",
            dimensions=128,
            api_key="sk-or-v1-test",
            max_retries=3,
            retry_backoff_seconds=0.0,
            http_client=client,
        )
        with pytest.raises(StorageError, match="content safety screening is temporarily unavailable"):
            await embedder.embed_multimodal(
                text="DIAMOND poster",
                image_bytes=_TINY_PNG,
                image_mime_type="image/png",
                purpose="document",
            )
        assert image_calls == 2


class _SafetyOutageMultimodalEmbedder:
    """Simulates NVIDIA NIM outage: image multimodal calls return 503, text calls succeed."""

    def __init__(self, dimensions: int = 128) -> None:
        self.dimensions = dimensions
        self.model_id = "nvidia/nemotron-3.5-embed-1b:free"
        self.last_cache_hit = False
        self._hash = LocalHashEmbedder(dimensions=dimensions)
        self.multimodal_attempts = 0
        self.text_attempts = 0

    async def embed(self, text: str, purpose: str = "document") -> list[float]:
        self.text_attempts += 1
        return await self._hash.embed(text, purpose=purpose)  # type: ignore[arg-type]

    async def embed_batch(self, texts: list[str], *, purpose: str = "document") -> list[list[float]]:
        return [await self.embed(t, purpose=purpose) for t in texts]

    async def embed_multimodal(
        self,
        *,
        text: str | None = None,
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: str = "document",
    ) -> list[float]:
        if image_bytes is not None:
            self.multimodal_attempts += 1
            raise StorageError(
                "Nemotron embedding request failed (HTTP 503): "
                '{"error":{"message":"content safety screening is temporarily unavailable"}}'
            )
        assert text is not None
        return await self.embed(text, purpose=purpose)


class _AlwaysFailingEmbedder:
    dimensions = 128
    model_id = "broken"
    last_cache_hit = False

    async def embed(self, text: str, purpose: str = "document") -> list[float]:  # noqa: ARG002
        raise StorageError("Embedding service completely down (HTTP 503)")

    async def embed_batch(self, texts: list[str], *, purpose: str = "document") -> list[list[float]]:  # noqa: ARG002
        raise StorageError("Embedding service completely down (HTTP 503)")


@pytest.mark.asyncio
async def test_poster_upload_falls_back_to_text_embedding_on_multimodal_503(tmp_path: Path) -> None:
    embedder = _SafetyOutageMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=128, embedder=embedder)

    doc = parse_paper_bytes(
        _TINY_PNG,
        filename="diamond_neurips_poster.png",
        source_type="upload",
        source_ref="diamond_neurips_poster.png",
        content_type="image/png",
    )
    doc.metadata.title = "DIAMOND: Diffusion for World Modeling"
    doc.metadata.analysis = PaperAnalysis(
        title="DIAMOND: Diffusion for World Modeling",
        authors=["Eloi Alonso", "Adam Jelley"],
        summary="Diffusion-based world model for reinforcement learning achieving 1.46 HNS on Atari 100k.",
        key_findings=["EDM diffusion objective prevents drift in Atari 100k."],
        topics=["world models", "diffusion", "Atari"],
    )
    doc.metadata.status = "processed"

    progress_events: list[tuple[str, str, int | None]] = []
    warnings: list[str] = []

    await store.asave(
        doc,
        raw_bytes=_TINY_PNG,
        raw_filename="diamond_neurips_poster.png",
        on_progress=lambda st, msg, pct: progress_events.append((st, msg, pct)),
        warnings_out=warnings,
    )

    # Multimodal failed once on profile and was short-circuited for the duplicate visual asset!
    assert embedder.multimodal_attempts == 1
    assert embedder.text_attempts >= 2
    assert any("temporarily unavailable" in w.lower() for w in warnings)
    assert any(st == "embedding_fallback" for st, _, _ in progress_events)

    # Poster is saved, has raw bytes + visual asset, and is searchable!
    loaded = await store.aget(doc.metadata.paper_id)
    assert loaded is not None
    assert loaded.metadata.title == "DIAMOND: Diffusion for World Modeling"
    assert await store.aget_raw_bytes(doc.metadata.paper_id) == _TINY_PNG
    hits = await store.asearch_memory("DIAMOND diffusion Atari world model", max_search_results=3)
    assert any((h.metadata or {}).get("paper_id") == doc.metadata.paper_id for h in hits)


@pytest.mark.asyncio
async def test_asave_cleans_up_new_paper_when_all_embeddings_fail(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(
        tmp_path, dimensions=128, embedder=_AlwaysFailingEmbedder()
    )
    doc = parse_paper_bytes(
        _TINY_PNG,
        filename="broken_poster.png",
        source_type="upload",
        source_ref="broken_poster.png",
        content_type="image/png",
    )
    with pytest.raises(StorageError, match="completely down"):
        await store.asave(doc, raw_bytes=_TINY_PNG, raw_filename="broken_poster.png")

    # No orphaned metadata or raw blob should remain in catalog storage
    assert await store.aget(doc.metadata.paper_id) is None
    assert await store.aget_raw_bytes(doc.metadata.paper_id) is None
    assert await store.alist_papers() == []


def test_agent_upload_and_link_streaming_endpoints_emit_live_progress(tmp_path: Path) -> None:
    embedder = _SafetyOutageMultimodalEmbedder(dimensions=128)
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=128, embedder=embedder)
    traces = LocalTraceStore(tmp_path)
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False, embedding_provider="local")

    def responder(messages: Any, _tools: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        if prompt.startswith("Evaluate this uploaded image"):
            if "save_paper" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "save_paper",
                            "input": {
                                "title": "DIAMOND: Diffusion for World Modeling",
                                "authors": ["Eloi Alonso"],
                                "summary": "Diffusion world model preserving fine visual details in Atari.",
                                "key_findings": ["1.46 mean HNS on Atari 100k"],
                                "topics": ["diffusion", "reinforcement learning"],
                            },
                        }
                    ]
                }
            return {"text": "Saved the DIAMOND NeurIPS poster to your library."}
        return {"text": "Done."}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
    )
    app = create_app(settings=cfg, paper_store=store, trace_store=traces, agent_system=system)
    client = TestClient(app)

    # 1. Direct multipart SSE stream (/papers/upload/stream)
    with client.stream(
        "POST",
        "/papers/upload/stream",
        files={"file": ("diamond_poster.png", _TINY_PNG, "image/png")},
    ) as res:
        assert res.status_code == 200
        assert "text/event-stream" in res.headers.get("content-type", "")
        raw_sse = "".join(res.iter_text())

    events = _parse_sse_events(raw_sse)
    ev_types = [e["type"] for e in events]
    assert "stage" in ev_types
    assert "tool_start" in ev_types
    assert "tool_end" in ev_types
    assert "warning" in ev_types
    assert "paper_saved" in ev_types
    assert ev_types[-1] == "done"

    done_ev = events[-1]
    assert done_ev["status"] == "ingested"
    assert done_ev["paper"]["title"] == "DIAMOND: Diffusion for World Modeling"
    assert len(done_ev["warnings"]) >= 1

    # 2. AgentCore Runtime /invocations with action=ingest_upload & stream=True
    with client.stream(
        "POST",
        "/invocations",
        json={
            "action": "ingest_upload",
            "stream": True,
            "filename": "diamond_poster.png",
            "content_type": "image/png",
            "file_b64": base64.b64encode(_TINY_PNG).decode("ascii"),
        },
    ) as inv_res:
        assert inv_res.status_code == 200
        assert "text/event-stream" in inv_res.headers.get("content-type", "")
        inv_events = _parse_sse_events("".join(inv_res.iter_text()))

    assert inv_events[-1]["type"] == "done"
    assert inv_events[-1]["status"] == "ingested"


def test_bff_streaming_ingestion_endpoints_forward_sse(tmp_path: Path) -> None:
    bff_path = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("bff_main_stream_test", bff_path)
    assert spec is not None and spec.loader is not None
    bff_mod = importlib.util.module_from_spec(spec)
    sys.modules["bff_main_stream_test"] = bff_mod
    spec.loader.exec_module(bff_mod)

    captured_payloads: list[dict[str, Any]] = []

    class FakeStreamingRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            captured_payloads.append(body)
            assert body.get("stream") is True
            assert kwargs.get("accept") == "text/event-stream"
            sse = (
                b'event: stage\ndata: {"type":"stage","stage":"analyzing","progress":55,"message":"Analyzing poster..."}\n\n'
                b'event: done\ndata: {"type":"done","status":"ingested","paper":{"paper_id":"p1","title":"DIAMOND","source_type":"upload","source_ref":"poster.png","content_type":"image/png","page_count":1,"char_count":0,"status":"processed","created_at_ms":1}}\n\n'
            )
            return {"contentType": "text/event-stream", "response": sse}

    store = create_local_dynamodb_paper_store(tmp_path)
    app = bff_mod.create_app(
        aws_region="us-east-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=FakeStreamingRuntime(),
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path),
    )
    client = TestClient(app)

    # /api/papers/ingest-staged/stream
    with client.stream(
        "POST",
        "/api/papers/ingest-staged/stream",
        json={"s3_key": "staging/abc/poster.png", "filename": "poster.png", "content_type": "image/png"},
    ) as res:
        assert res.status_code == 200
        assert "text/event-stream" in res.headers.get("content-type", "")
        events = _parse_sse_events("".join(res.iter_text()))
    assert captured_payloads[-1]["action"] == "ingest_s3"
    assert events[0]["stage"] == "analyzing"
    assert events[-1]["type"] == "done"

    # /api/papers/upload/stream
    with client.stream(
        "POST",
        "/api/papers/upload/stream",
        files={"file": ("poster.png", _TINY_PNG, "image/png")},
    ) as res2:
        assert res2.status_code == 200
        events2 = _parse_sse_events("".join(res2.iter_text()))
    assert captured_payloads[-1]["action"] == "ingest_upload"
    assert events2[-1]["status"] == "ingested"

    # /api/papers/link/stream
    with client.stream(
        "POST",
        "/api/papers/link/stream",
        json={"url": "https://arxiv.org/abs/2405.12399"},
    ) as res3:
        assert res3.status_code == 200
        events3 = _parse_sse_events("".join(res3.iter_text()))
    assert captured_payloads[-1]["action"] == "ingest_link"
    assert events3[-1]["type"] == "done"

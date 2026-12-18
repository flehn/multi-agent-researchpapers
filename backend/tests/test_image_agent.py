"""Tests for the Image Generation Specialist Agent (OpenRouter FLUX 3 + VLM critique loop, storage, and APIs)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.agents.image_agent import (
    DEFAULT_FLUX_MODEL_ID,
    call_openrouter_flux_image,
    run_image_generation_agent,
)
from app.agents.models import ModelProviderFactory
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from conftest import TINY_PNG_BYTES, SequenceStubModel, load_bff_create_app
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.image_store import LocalGeneratedImageStore, S3GeneratedImageStore
from paper_core.traces import LocalTraceStore

create_bff_app = load_bff_create_app()


class _RoleRoutingModelFactory(ModelProviderFactory):
    def __init__(
        self,
        settings: Settings,
        *,
        orchestrator_model: SequenceStubModel | None = None,
        image_agent_model: SequenceStubModel | None = None,
    ) -> None:
        super().__init__(settings)
        self._orchestrator_model = orchestrator_model
        self._image_agent_model = image_agent_model
        self.roles_built: list[str] = []

    def build(self, role: str = "orchestrator", **kwargs: Any) -> Any:
        del kwargs
        self.roles_built.append(role)
        if role == "image_agent" and self._image_agent_model is not None:
            return self._image_agent_model
        return self._orchestrator_model or SequenceStubModel(steps=[{"text": "done"}])


def _extract_image_ids(messages: Any) -> list[str]:
    ids: list[str] = []
    for msg in messages:
        for block in msg.get("content", []):
            tr = block.get("toolResult")
            if not isinstance(tr, dict):
                continue
            for item in tr.get("content", []):
                if "text" in item:
                    try:
                        parsed = json.loads(item["text"])
                        if "image_id" in parsed and parsed["image_id"] not in ids:
                            ids.append(parsed["image_id"])
                    except Exception:
                        pass
    return ids


def _flux_ok_handler(request: httpx.Request) -> httpx.Response:
    if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
        return httpx.Response(
            200,
            json={
                "data": [{"b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"), "media_type": "image/png"}],
                "usage": {"cost": 0.041},
            },
        )
    return httpx.Response(404)


@pytest.mark.asyncio
async def test_flux_client_critique_iteration_and_max_iterations_cap() -> None:
    captured: list[dict[str, Any]] = []
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
            call_count += 1
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            assert request.headers["authorization"] == "Bearer or-test-key"
            if call_count == 2:
                return httpx.Response(
                    200,
                    json={"data": [{"url": "https://cdn.example.test/gen.png", "media_type": "image/png"}], "usage": {"cost": 0.042}},
                )
            return httpx.Response(
                200,
                json={"data": [{"b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"), "media_type": "image/png"}], "usage": {"cost": 0.041}},
            )
        if request.method == "GET" and str(request.url) == "https://cdn.example.test/gen.png":
            return httpx.Response(200, content=TINY_PNG_BYTES, headers={"content-type": "image/png"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        # 1. Direct FLUX client: b64_json + signed URL fallback + input_references (and no output_format on FLUX 3)
        raw1, mime1, cost1 = await call_openrouter_flux_image(
            prompt="Minimalist waves", api_key="or-test-key", aspect_ratio="16:9", resolution="1K", output_format="webp", http_client=client
        )
        assert raw1 == TINY_PNG_BYTES and mime1 == "image/png" and cost1 == pytest.approx(0.041)
        assert captured[0]["model"] == DEFAULT_FLUX_MODEL_ID and "input_references" not in captured[0]
        assert "output_format" not in captured[0]

        raw2, _, cost2 = await call_openrouter_flux_image(
            prompt="Refined contrast", api_key="or-test-key", reference_images=[("image/png", TINY_PNG_BYTES)], http_client=client
        )
        assert raw2 == TINY_PNG_BYTES and cost2 == pytest.approx(0.042)
        assert captured[1]["input_references"][0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert "output_format" not in captured[1]

        # 2. VLM critic loop inspects rendered image bytes, iterates with reference_image_id, and selects best
        seen_image_blocks = 0
        turn = 0

        def critic(messages: Any, _specs: Any, system_prompt: str) -> dict[str, Any]:
            nonlocal turn, seen_image_blocks
            assert DEFAULT_FLUX_MODEL_ID in system_prompt
            for msg in messages:
                for b in msg.get("content", []):
                    tr = b.get("toolResult")
                    if isinstance(tr, dict):
                        seen_image_blocks += sum(1 for item in tr.get("content", []) if "image" in item)
            ids = _extract_image_ids(messages)
            turn += 1
            if turn == 1:
                return {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "Self-attention v1", "aspect_ratio": "16:9"}}]}
            if turn == 2:
                return {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "Self-attention v2", "aspect_ratio": "16:9", "reference_image_id": ids[0]}}]}
            if turn == 3:
                return {"tool_calls": [{"name": "select_final_image", "input": {"image_id": ids[-1], "quality_score": 5, "critique": "Clean.", "caption": "Attention arcs", "style_used": "explanatory"}}]}
            return {"text": "Selected attempt 2."}

        cfg = Settings(openrouter_api_key="or-test-key", image_agent_max_iterations=3)
        factory = _RoleRoutingModelFactory(cfg, image_agent_model=SequenceStubModel(responder=critic))
        res = await run_image_generation_agent(
            settings=cfg, model_factory=factory, prompt="Explain self-attention", style="explanatory", aspect_ratio="16:9", http_client=client
        )
        assert res.status == "generated" and res.attempts == 2 and res.quality_score == 5
        assert seen_image_blocks >= 2 and "input_references" in captured[-1]
        assert res.total_cost_usd == pytest.approx(0.082) and factory.roles_built == ["image_agent"]

        # 3. Max-iterations cap stops extra FLUX calls and falls back to last image
        before_cap = call_count
        cap_stub = SequenceStubModel(
            steps=[
                {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "v1"}}]},
                {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "v2"}}]},
                {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "v3 (blocked)"}}]},
                {"text": "Done."},
            ]
        )
        cap_res = await run_image_generation_agent(
            settings=Settings(openrouter_api_key="or-test-key", image_agent_max_iterations=2),
            model_factory=_RoleRoutingModelFactory(cfg, image_agent_model=cap_stub),
            prompt="Abstract card",
            style="knowledge_card",
            max_iterations=2,
            http_client=client,
        )
        assert call_count - before_cap == 2 and cap_res.attempts == 2 and cap_res.prompt_used == "v2"


@pytest.mark.asyncio
async def test_main_agent_delegation_and_rest_endpoints(tmp_path: Path) -> None:
    def one_shot_critic(messages: Any, _specs: Any, _sp: str) -> dict[str, Any]:
        ids = _extract_image_ids(messages)
        if not ids:
            return {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "Minimalist sleep artwork"}}]}
        if any('"selected"' in str(msg) for msg in messages):
            return {"text": "Ready."}
        return {
            "tool_calls": [
                {
                    "name": "select_final_image",
                    "input": {"image_id": ids[-1], "quality_score": 5, "critique": "Crisp.", "caption": "Sleep-memory card", "style_used": "knowledge_card"},
                }
            ]
        }

    cfg = Settings(openrouter_api_key="or-test-key", data_dir=str(tmp_path / "data"), enable_decision_model=False, enable_image_agent=True)
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    traces = LocalTraceStore(tmp_path / "traces")
    orch_stub = SequenceStubModel(
        steps=[
            {"tool_calls": [{"name": "generate_image", "input": {"request": "Sleep card", "style": "knowledge_card", "aspect_ratio": "4:3"}}]},
            {"text": "Here is your generated artwork."},
        ]
    )
    factory = _RoleRoutingModelFactory(
        cfg, orchestrator_model=orch_stub, image_agent_model=SequenceStubModel(responder=one_shot_critic)
    )
    system = AgentSystemFactory(cfg, paper_store=store, trace_store=traces, model_factory=factory, paper_search_mcp_client=None)

    # 1. Subagent delegation from main orchestrator returns VisualEvidence with URL (no inline b64 bloat)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_flux_ok_handler)) as client:
        out = await system.invoke("Create artwork for sleep card", user_id="u1", session_id="s1", http_client=client)
    assert len(out.visuals) == 1 and out.visuals[0].kind == "generated_image"
    assert out.visuals[0].image_url.startswith("/api/images/") and out.visuals[0].image_data_url == ""

    # 2. /invocations action=generate_image, /images/generate (include_b64=True), and GET /api/images/{id}
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=traces,
        agent_system=system,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_flux_ok_handler)),
    )
    with TestClient(app) as client:
        inv = client.post("/invocations", json={"action": "generate_image", "prompt": "Photosynthesis", "style": "explanatory"}).json()
        gen = inv["generated_image"]
        assert gen["status"] == "generated" and gen["image_b64"] == "" and gen["image_url"].startswith("/api/images/")
        fetched = client.get(gen["image_url"])
        assert fetched.status_code == 200 and fetched.content == TINY_PNG_BYTES and "immutable" in fetched.headers["cache-control"]

        rest = client.post("/images/generate", json={"prompt": "Quantum card", "include_b64": True}).json()
        assert rest["image_b64"] == base64.b64encode(TINY_PNG_BYTES).decode("ascii")


def test_bff_image_store_path_safety_and_serve_endpoints(tmp_path: Path) -> None:
    img_store = LocalGeneratedImageStore(tmp_path / "bff-data")
    storage_key, image_url = img_store.save("img-1-abc123", TINY_PNG_BYTES, "image/png")
    assert storage_key == "generated-images/img-1-abc123.png" and image_url == "/api/images/img-1-abc123.png"
    assert img_store.get("../etc/passwd") is None

    # S3GeneratedImageStore round-trip with immutable CacheControl
    s3_objects: dict[str, tuple[bytes, str]] = {}

    class _FakeS3:
        def put_object(self, **kwargs: Any) -> dict[str, Any]:
            assert "immutable" in kwargs["CacheControl"]
            s3_objects[kwargs["Key"]] = (kwargs["Body"], kwargs["ContentType"])
            return {}

        def get_object(self, **kwargs: Any) -> dict[str, Any]:
            body, ctype = s3_objects[kwargs["Key"]]
            return {"Body": io.BytesIO(body), "ContentType": ctype}

    s3_store = S3GeneratedImageStore("test-bucket", s3_client=_FakeS3())
    assert s3_store.save("img-2-def456", TINY_PNG_BYTES, "image/webp")[1] == "/api/images/img-2-def456.webp"
    assert s3_store.get("img-2-def456") == (TINY_PNG_BYTES, "image/webp")

    captured_calls: list[dict[str, Any]] = []

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            captured_calls.append(body)
            payload = {
                "response": "Generated.",
                "session_id": body["session_id"],
                "model_id": DEFAULT_FLUX_MODEL_ID,
                "generated_image": {
                    "status": "generated",
                    "image_id": "img-1-abc123",
                    "mime_type": "image/png",
                    "storage_key": storage_key,
                    "image_url": image_url,
                    "image_b64": "",
                    "image_data_url": "",
                    "caption": "Card background",
                    "prompt_used": "Minimalist gradient",
                    "style": "knowledge_card",
                    "aspect_ratio": "16:9",
                    "resolution": "1K",
                    "attempts": 1,
                    "quality_score": 5,
                    "critique": "Clean.",
                    "message": "Done.",
                    "flux_model": DEFAULT_FLUX_MODEL_ID,
                    "critic_model": "gemini-4-neon",
                    "total_cost_usd": 0.041,
                    "history": [],
                },
                "timestamp_ms": 1,
            }
            return {"response": io.BytesIO(json.dumps(payload).encode("utf-8"))}

    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        agentcore_client=_FakeAgentCore(),
        paper_store=create_local_dynamodb_paper_store(tmp_path / "bff-store"),
        image_store=img_store,
        require_auth=False,
    )
    with TestClient(bff_app) as client:
        data = client.post("/api/images/generate", json={"prompt": "Black hole card", "style": "knowledge_card"}).json()
        assert data["image_url"] == image_url and captured_calls[0]["action"] == "generate_image" and captured_calls[0]["include_b64"] is False
        served = client.get(data["image_url"])
        assert served.status_code == 200 and served.content == TINY_PNG_BYTES and "immutable" in served.headers["cache-control"]


@pytest.mark.asyncio
async def test_flux_api_errors_capped_by_max_iterations() -> None:
    """Repeated OpenRouter HTTP errors count toward max_iterations so the critic cannot retry endlessly."""
    http_calls = 0

    def failing_handler(request: httpx.Request) -> httpx.Response:  # noqa: ARG001
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            400,
            json={"error": {"message": "Upstream error", "code": 400}},
        )

    stub = SequenceStubModel(
        steps=[
            {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "attempt 1"}}]},
            {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "attempt 2"}}]},
            {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "attempt 3 (capped)"}}]},
            {"text": "Image generation failed."},
        ]
    )
    cfg = Settings(openrouter_api_key="or-test-key", image_agent_max_iterations=2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
        res = await run_image_generation_agent(
            settings=cfg,
            model_factory=_RoleRoutingModelFactory(cfg, image_agent_model=stub),
            prompt="Diagram",
            max_iterations=2,
            http_client=client,
        )
    assert res.status == "failed"
    assert http_calls == 2


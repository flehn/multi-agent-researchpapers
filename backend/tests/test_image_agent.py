"""Tests for the dedicated Image Generation Specialist Agent (OpenRouter FLUX 3 + VLM critique loop)."""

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
from conftest import SequenceStubModel
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.traces import LocalTraceStore

# Valid 1x1 PNG bytes for deterministic multimodal image tests.
TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


class _RoleRoutingModelFactory(ModelProviderFactory):
    """Test factory routing 'orchestrator' vs 'image_agent' to dedicated stub models."""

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

    def build(
        self,
        role: str = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        model_id_override: str | None = None,
    ) -> Any:
        del thinking_level_override, enable_web_search, model_id_override
        self.roles_built.append(role)
        if role == "image_agent" and self._image_agent_model is not None:
            return self._image_agent_model
        if self._orchestrator_model is not None:
            return self._orchestrator_model
        return SequenceStubModel(steps=[{"text": "done"}])


@pytest.mark.asyncio
async def test_call_openrouter_flux_image_payload_and_url_fallback() -> None:
    captured_payloads: list[dict[str, Any]] = []
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
            call_count += 1
            body = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(body)
            assert request.headers["authorization"] == "Bearer or-test-key"
            if call_count == 1:
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                                "media_type": "image/png",
                            }
                        ],
                        "usage": {"cost": 0.041},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "url": "https://cdn.example.test/generated-2.png",
                            "media_type": "image/png",
                        }
                    ],
                    "usage": {"cost": 0.042},
                },
            )
        if request.method == "GET" and str(request.url) == "https://cdn.example.test/generated-2.png":
            return httpx.Response(
                200,
                content=TINY_PNG_BYTES,
                headers={"content-type": "image/png"},
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        # 1. Inline b64_json response
        raw1, mime1, cost1 = await call_openrouter_flux_image(
            prompt="Minimalist abstract waves in slate blue and warm sand, no text",
            api_key="or-test-key",
            aspect_ratio="16:9",
            resolution="1K",
            output_format="png",
            http_client=client,
        )
        assert raw1 == TINY_PNG_BYTES
        assert mime1 == "image/png"
        assert cost1 == pytest.approx(0.041)
        assert captured_payloads[0]["model"] == DEFAULT_FLUX_MODEL_ID
        assert captured_payloads[0]["aspect_ratio"] == "16:9"
        assert captured_payloads[0]["resolution"] == "1K"
        assert captured_payloads[0]["response_format"] == "b64_json"
        assert "input_references" not in captured_payloads[0]

        # 2. Signed URL fallback + input_references image-to-image refinement
        raw2, mime2, cost2 = await call_openrouter_flux_image(
            prompt="Softer contrast with more negative space on the left",
            api_key="or-test-key",
            reference_images=[("image/png", TINY_PNG_BYTES)],
            http_client=client,
        )
        assert raw2 == TINY_PNG_BYTES
        assert mime2 == "image/png"
        assert cost2 == pytest.approx(0.042)
        refs = captured_payloads[1]["input_references"]
        assert len(refs) == 1
        assert refs[0]["type"] == "image_url"
        assert refs[0]["image_url"]["url"].startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_image_agent_iterates_after_visual_inspection_and_selects_best() -> None:
    flux_requests: list[dict[str, Any]] = []
    seen_image_blocks_in_critic: int = 0
    captured_image_ids: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
            flux_requests.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                            "media_type": "image/png",
                        }
                    ],
                    "usage": {"cost": 0.041},
                },
            )
        return httpx.Response(404)

    turn = 0

    def _critic_responder(messages: Any, specs: Any, system_prompt: str) -> dict[str, Any]:
        nonlocal turn, seen_image_blocks_in_critic
        del specs
        assert "black-forest-labs/flux-3-image" in system_prompt
        # Inspect toolResult blocks to verify the VLM actually receives the rendered image bytes.
        for msg in messages:
            for block in msg.get("content", []):
                tr = block.get("toolResult")
                if not isinstance(tr, dict):
                    continue
                for tr_block in tr.get("content", []):
                    if "image" in tr_block:
                        img = tr_block["image"]
                        assert img["format"] == "png"
                        assert img["source"]["bytes"] == TINY_PNG_BYTES
                        seen_image_blocks_in_critic += 1
                    if "text" in tr_block:
                        try:
                            parsed = json.loads(tr_block["text"])
                            if "image_id" in parsed and parsed["image_id"] not in captured_image_ids:
                                captured_image_ids.append(parsed["image_id"])
                        except Exception:
                            pass

        turn += 1
        if turn == 1:
            return {
                "tool_calls": [
                    {
                        "name": "generate_flux_image",
                        "input": {
                            "prompt": "Diagram showing how transformers attend to tokens, clean vector style",
                            "aspect_ratio": "16:9",
                        },
                    }
                ]
            }
        if turn == 2:
            # Critic inspects attempt 1, decides it needs cleaner spacing, and refines prompt!
            return {
                "tool_calls": [
                    {
                        "name": "generate_flux_image",
                        "input": {
                            "prompt": (
                                "Minimalist editorial scientific illustration of self-attention: "
                                "glowing arcs linking related words across a calm off-white canvas, "
                                "generous whitespace, zero garbled text"
                            ),
                            "aspect_ratio": "16:9",
                            "reference_image_id": captured_image_ids[0],
                        },
                    }
                ]
            }
        if turn == 3:
            # Critic inspects attempt 2, approves it with 5/5!
            return {
                "tool_calls": [
                    {
                        "name": "select_final_image",
                        "input": {
                            "image_id": captured_image_ids[-1],
                            "quality_score": 5,
                            "critique": "Attempt 2 resolved crowding and clearly illustrates attention arcs.",
                            "caption": "Visual explanation of self-attention connections across tokens",
                            "style_used": "explanatory",
                        },
                    }
                ]
            }
        return {"text": "Selected attempt 2 after refining spacing and visual clarity."}

    cfg = Settings(
        openrouter_api_key="or-test-key",
        image_agent_max_iterations=3,
    )
    factory = _RoleRoutingModelFactory(
        cfg,
        image_agent_model=SequenceStubModel(responder=_critic_responder),
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await run_image_generation_agent(
            settings=cfg,
            model_factory=factory,
            prompt="Explain self-attention in transformers visually",
            style="explanatory",
            aspect_ratio="16:9",
            http_client=client,
        )

    assert res.status == "generated"
    assert res.attempts == 2
    assert len(flux_requests) == 2
    assert "input_references" in flux_requests[1]
    assert seen_image_blocks_in_critic >= 2
    assert res.image_id == captured_image_ids[-1]
    assert res.quality_score == 5
    assert res.style == "explanatory"
    assert res.flux_model == DEFAULT_FLUX_MODEL_ID
    assert res.image_data_url.startswith("data:image/png;base64,")
    assert res.total_cost_usd == pytest.approx(0.082)
    assert len(res.history) == 2
    assert factory.roles_built == ["image_agent"]


@pytest.mark.asyncio
async def test_image_agent_enforces_max_iterations_and_falls_back_to_last_image() -> None:
    flux_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal flux_calls
        if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
            flux_calls += 1
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                            "media_type": "image/png",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    # Agent tries to call generate_flux_image 3 times when max_iterations=2 and never calls select_final_image.
    stub = SequenceStubModel(
        steps=[
            {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "Abstract card v1"}}]},
            {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "Abstract card v2"}}]},
            {"tool_calls": [{"name": "generate_flux_image", "input": {"prompt": "Abstract card v3 (blocked)"}}]},
            {"text": "Finished with v2."},
        ]
    )
    cfg = Settings(openrouter_api_key="or-test-key", image_agent_max_iterations=2)
    factory = _RoleRoutingModelFactory(cfg, image_agent_model=stub)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await run_image_generation_agent(
            settings=cfg,
            model_factory=factory,
            prompt="Modern abstract gradient for a neuroscience knowledge card",
            style="knowledge_card",
            max_iterations=2,
            http_client=client,
        )

    assert flux_calls == 2
    assert res.status == "generated"
    assert res.attempts == 2
    assert res.prompt_used == "Abstract card v2"
    assert res.style == "knowledge_card"


@pytest.mark.asyncio
async def test_main_agent_delegates_to_generate_image_subagent_and_returns_visuals(
    tmp_path: Path,
) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                            "media_type": "image/png",
                        }
                    ],
                    "usage": {"cost": 0.041},
                },
            )
        return httpx.Response(404)

    img_turn = 0
    seen_img_id = ""

    def _image_critic(messages: Any, specs: Any, system_prompt: str) -> dict[str, Any]:
        nonlocal img_turn, seen_img_id
        del specs, system_prompt
        for msg in messages:
            for block in msg.get("content", []):
                tr = block.get("toolResult")
                if isinstance(tr, dict):
                    for tr_block in tr.get("content", []):
                        if "text" in tr_block:
                            try:
                                parsed = json.loads(tr_block["text"])
                                if "image_id" in parsed:
                                    seen_img_id = parsed["image_id"]
                            except Exception:
                                pass
        img_turn += 1
        if img_turn == 1:
            return {
                "tool_calls": [
                    {
                        "name": "generate_flux_image",
                        "input": {
                            "prompt": "Modern abstract sculptural glass ripples in indigo and ivory, no text",
                            "aspect_ratio": "4:3",
                        },
                    }
                ]
            }
        if img_turn == 2:
            return {
                "tool_calls": [
                    {
                        "name": "select_final_image",
                        "input": {
                            "image_id": seen_img_id,
                            "quality_score": 5,
                            "critique": "Clean negative space and refined modern palette.",
                            "caption": "Abstract background card for sleep-memory consolidation fact",
                            "style_used": "knowledge_card",
                        },
                    }
                ]
            }
        return {"text": "Created modern abstract knowledge-card background."}

    orchestrator_stub = SequenceStubModel(
        steps=[
            {
                "tool_calls": [
                    {
                        "name": "generate_image",
                        "input": {
                            "request": "Modern abstract background card for a fact about sleep and memory",
                            "style": "knowledge_card",
                            "aspect_ratio": "4:3",
                            "context": "Slow-wave sleep replays hippocampal memories into the neocortex.",
                        },
                    }
                ]
            },
            {"text": "Here is your modern abstract background artwork for the knowledge card."},
        ]
    )

    cfg = Settings(
        openrouter_api_key="or-test-key",
        data_dir=str(tmp_path / "data"),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        enable_image_agent=True,
    )
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    traces = LocalTraceStore(tmp_path / "traces")
    factory = _RoleRoutingModelFactory(
        cfg,
        orchestrator_model=orchestrator_stub,
        image_agent_model=SequenceStubModel(responder=_image_critic),
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        model_factory=factory,
        paper_search_mcp_client=None,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        output = await system.invoke(
            "Create a modern abstract background image for a knowledge card about sleep and memory.",
            user_id="u-1",
            session_id="sess-img-1",
            http_client=client,
        )

    assert "abstract background" in output.answer.lower()
    assert len(output.visuals) == 1
    assert output.visuals[0].kind == "generated_image"
    assert output.visuals[0].image_url.startswith("/api/images/")
    assert output.visuals[0].image_data_url == ""
    assert "sleep-memory" in output.visuals[0].caption.lower()
    assert "orchestrator" in factory.roles_built
    assert "image_agent" in factory.roles_built


def test_agent_invocations_and_rest_endpoint_for_other_services(tmp_path: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/images":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "b64_json": base64.b64encode(TINY_PNG_BYTES).decode("ascii"),
                            "media_type": "image/png",
                        }
                    ],
                    "usage": {"cost": 0.041},
                },
            )
        return httpx.Response(404)

    def _make_stub_responder() -> Any:
        def _responder(messages: Any, specs: Any, system_prompt: str) -> dict[str, Any]:
            del specs, system_prompt
            found_id = ""
            for msg in messages:
                for block in msg.get("content", []):
                    tr = block.get("toolResult")
                    if isinstance(tr, dict):
                        for tr_block in tr.get("content", []):
                            if "text" in tr_block:
                                try:
                                    parsed = json.loads(tr_block["text"])
                                    if "image_id" in parsed:
                                        found_id = parsed["image_id"]
                                except Exception:
                                    pass
            if not found_id:
                return {
                    "tool_calls": [
                        {
                            "name": "generate_flux_image",
                            "input": {"prompt": "Clean visual explanation of photosynthesis"},
                        }
                    ]
                }
            # If already selected, finish
            for msg in messages:
                for block in msg.get("content", []):
                    tr = block.get("toolResult")
                    if isinstance(tr, dict):
                        for tr_block in tr.get("content", []):
                            if "text" in tr_block and '"selected"' in tr_block["text"]:
                                return {"text": "Ready."}
            return {
                "tool_calls": [
                    {
                        "name": "select_final_image",
                        "input": {
                            "image_id": found_id,
                            "quality_score": 5,
                            "critique": "Crisp and accurate.",
                            "caption": "Photosynthesis visual diagram",
                            "style_used": "explanatory",
                        },
                    }
                ]
            }

        return _responder

    cfg = Settings(
        openrouter_api_key="or-test-key",
        data_dir=str(tmp_path / "data"),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        enable_image_agent=True,
    )
    store = create_local_dynamodb_paper_store(tmp_path / "store")
    traces = LocalTraceStore(tmp_path / "traces")
    factory = _RoleRoutingModelFactory(
        cfg,
        image_agent_model=SequenceStubModel(responder=_make_stub_responder()),
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        model_factory=factory,
        paper_search_mcp_client=None,
    )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=traces,
        agent_system=system,
        http_client=mock_http,
    )

    with TestClient(app) as client:
        # 1. AgentCore /invocations contract returns URL + storage_key without bloated base64 by default
        inv_resp = client.post(
            "/invocations",
            json={
                "action": "generate_image",
                "prompt": "Explain photosynthesis visually",
                "style": "explanatory",
                "aspect_ratio": "16:9",
                "user_id": "service-cards",
            },
        )
        assert inv_resp.status_code == 200
        inv_data = inv_resp.json()
        assert inv_data["error"] is None
        gen_img = inv_data["generated_image"]
        assert gen_img["status"] == "generated"
        assert gen_img["flux_model"] == DEFAULT_FLUX_MODEL_ID
        assert gen_img["storage_key"].startswith("generated-images/")
        assert gen_img["image_url"].startswith("/api/images/")
        assert gen_img["image_b64"] == ""
        assert len(inv_data["visuals"]) == 1
        assert inv_data["visuals"][0]["kind"] == "generated_image"
        assert inv_data["visuals"][0]["image_url"] == gen_img["image_url"]
        assert inv_data["visuals"][0]["image_data_url"] == ""

        # Serving the persisted image returns bytes + immutable Cache-Control
        fetched = client.get(gen_img["image_url"])
        assert fetched.status_code == 200
        assert fetched.content == TINY_PNG_BYTES
        assert "immutable" in fetched.headers["cache-control"]

        # 2. Dedicated REST endpoint /images/generate with include_b64=True opt-in
        rest_resp = client.post(
            "/images/generate",
            json={
                "prompt": "Modern abstract card background for quantum entanglement fact",
                "style": "knowledge_card",
                "aspect_ratio": "3:4",
                "resolution": "1K",
                "include_b64": True,
            },
        )
        assert rest_resp.status_code == 200
        rest_data = rest_resp.json()
        assert rest_data["status"] == "generated"
        assert rest_data["image_url"].startswith("/api/images/")
        assert rest_data["image_b64"] == base64.b64encode(TINY_PNG_BYTES).decode("ascii")
        assert rest_data["image_data_url"].startswith("data:image/png;base64,")


def test_bff_images_generate_and_serve_endpoints(tmp_path: Path) -> None:
    import importlib.util
    import sys

    from paper_core.image_store import LocalGeneratedImageStore, S3GeneratedImageStore

    bff_main_path = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("bff_main_image_test", bff_main_path)
    assert spec is not None and spec.loader is not None
    bff_mod = importlib.util.module_from_spec(spec)
    sys.modules["bff_main_image_test"] = bff_mod
    spec.loader.exec_module(bff_mod)
    create_bff_app = bff_mod.create_app

    img_store = LocalGeneratedImageStore(tmp_path / "bff-data")
    storage_key, image_url = img_store.save("img-1-abc123", TINY_PNG_BYTES, "image/png")
    assert storage_key == "generated-images/img-1-abc123.png"
    assert image_url == "/api/images/img-1-abc123.png"
    assert img_store.get("../etc/passwd") is None

    # Verify S3GeneratedImageStore writes immutable CacheControl and reads back cleanly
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
    s3_key, s3_url = s3_store.save("img-2-def456", TINY_PNG_BYTES, "image/webp")
    assert s3_key == "generated-images/img-2-def456.webp"
    assert s3_url == "/api/images/img-2-def456.webp"
    assert s3_store.get("img-2-def456") == (TINY_PNG_BYTES, "image/webp")

    captured_runtime_calls: list[dict[str, Any]] = []

    class _FakeAgentCoreClient:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            captured_runtime_calls.append(body)
            response_payload = {
                "response": "Generated knowledge card background.",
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
                    "caption": "Abstract card background",
                    "prompt_used": "Minimalist amber and navy gradient",
                    "style": "knowledge_card",
                    "aspect_ratio": "16:9",
                    "resolution": "1K",
                    "attempts": 2,
                    "quality_score": 5,
                    "critique": "Clean negative space.",
                    "message": "Done.",
                    "flux_model": DEFAULT_FLUX_MODEL_ID,
                    "critic_model": "gemini-4-neon",
                    "total_cost_usd": 0.082,
                    "history": [],
                },
                "timestamp_ms": 1234567890,
            }
            return {"response": io.BytesIO(json.dumps(response_payload).encode("utf-8"))}

    store = create_local_dynamodb_paper_store(tmp_path / "bff-store")
    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test",
        agentcore_client=_FakeAgentCoreClient(),
        paper_store=store,
        image_store=img_store,
        require_auth=False,
    )

    with TestClient(bff_app) as client:
        resp = client.post(
            "/api/images/generate",
            json={
                "prompt": "Abstract modern background for a knowledge fact about black holes",
                "style": "knowledge_card",
                "aspect_ratio": "16:9",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "generated"
        assert data["flux_model"] == DEFAULT_FLUX_MODEL_ID
        assert data["storage_key"] == storage_key
        assert data["image_url"] == image_url
        assert data["image_b64"] == ""
        assert captured_runtime_calls[0]["action"] == "generate_image"
        assert captured_runtime_calls[0]["output_format"] == "webp"
        assert captured_runtime_calls[0]["include_b64"] is False

        served = client.get(data["image_url"])
        assert served.status_code == 200
        assert served.content == TINY_PNG_BYTES
        assert "immutable" in served.headers["cache-control"]


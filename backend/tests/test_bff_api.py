"""Tests for Edge BFF authentication, unified ingestion forwarding, and AgentCore invocation."""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from paper_core.dynamodb_store import DynamoDBPaperStore, create_local_dynamodb_paper_store
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes

BFF_MAIN_PATH = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
_spec = importlib.util.spec_from_file_location("bff_main", BFF_MAIN_PATH)
assert _spec is not None and _spec.loader is not None
_bff_mod = importlib.util.module_from_spec(_spec)
sys.modules["bff_main"] = _bff_mod
_spec.loader.exec_module(_bff_mod)
create_bff_app = _bff_mod.create_app


class FakeAgentCoreClient:
    def __init__(self, store: DynamoDBPaperStore) -> None:
        self.store = store
        self.calls: list[dict[str, Any]] = []

    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        assert len(kwargs["runtimeSessionId"]) >= 33
        self.calls.append(kwargs)
        payload = json.loads(kwargs["payload"].decode("utf-8"))
        if payload.get("action") == "ingest_upload":
            raw = base64.b64decode(payload["file_b64"])
            doc = parse_paper_bytes(raw, filename=payload["filename"])
            doc.metadata.analysis = PaperAnalysis(title="Verified Upload", summary="Verified.")
            doc.metadata.title = "Verified Upload"
            doc.metadata.status = "processed"
            self.store.save(doc, raw_bytes=raw, raw_filename=payload["filename"])
            return {
                "response": json.dumps(
                    {
                        "ingestion": {"status": "ingested", "message": "ok"},
                        "paper": doc.metadata.model_dump(),
                    }
                ).encode("utf-8")
            }
        if payload.get("stream"):
            done_payload = json.dumps(
                {
                    "type": "done",
                    "response": f"Streamed: {payload['prompt']}",
                    "session_id": payload["session_id"],
                }
            )
            sse_bytes = (
                b'event: thinking\ndata: {"type":"thinking","message":"Analyzing..."}\n\n'
                b'event: tool_start\ndata: {"type":"tool_start","tool_use_id":"t1","tool_name":"read_paper","label":"Reading paper"}\n\n'
                + f"event: done\ndata: {done_payload}\n\n".encode()
            )
            return {
                "contentType": "text/event-stream",
                "response": sse_bytes,
            }
        return {
            "response": json.dumps(
                {
                    "response": f"Answered: {payload['prompt']}",
                    "session_id": payload["session_id"],
                }
            ).encode("utf-8")
        }


def test_bff_auth_and_endpoints(tmp_path: Path) -> None:
    from paper_core.traces import ExecutionTraceRecord, LocalTraceStore

    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    trace_store.save(
        ExecutionTraceRecord(
            trace_id="t-1",
            action="ask",
            status="ok",
            input_summary="test prompt",
            output_summary="test answer",
        )
    )
    fake_runtime = FakeAgentCoreClient(store)
    app = create_bff_app(
        aws_region="us-east-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/paper-qa",
        require_auth=True,
        agentcore_client=fake_runtime,
        paper_store=store,
        trace_store=trace_store,
    )
    client = TestClient(app)

    assert client.get("/ping").status_code == 200
    assert client.post("/api/invocations", json={"prompt": "hi"}).status_code == 401
    assert client.post("/api/invocations/stream", json={"prompt": "hi"}).status_code == 401
    assert client.get("/api/papers/search?q=transformers").status_code == 401

    headers = {"Authorization": "Bearer valid-jwt"}
    upload = client.post(
        "/api/papers/upload",
        headers=headers,
        files={"file": ("test.txt", b"Paper body about transformers.", "text/plain")},
    )
    assert upload.status_code == 200
    assert upload.json()["title"] == "Verified Upload"
    assert upload.json()["status"] == "processed"
    pid = upload.json()["paper_id"]

    # Search, document view, and raw file serving through BFF
    search = client.get("/api/papers/search?q=transformers", headers=headers)
    assert search.status_code == 200
    assert len(search.json()) == 1
    assert search.json()[0]["paper"]["paper_id"] == pid

    doc = client.get(f"/api/papers/{pid}/document", headers=headers)
    assert doc.status_code == 200
    assert "transformers" in doc.json()["full_text"]

    raw_file = client.get(f"/api/papers/{pid}/file", headers=headers)
    assert raw_file.status_code == 200
    assert b"Paper body about transformers." in raw_file.content

    ask = client.post(
        "/api/invocations",
        headers=headers,
        json={"prompt": "What is this paper about?"},
    )
    assert ask.status_code == 200
    assert ask.json()["response"] == "Answered: What is this paper about?"

    # SSE stream through BFF
    with client.stream(
        "POST",
        "/api/invocations/stream",
        headers=headers,
        json={"prompt": "Stream this!"},
    ) as sse_res:
        assert sse_res.status_code == 200
        assert "text/event-stream" in sse_res.headers.get("content-type", "")
        sse_text = "".join(sse_res.iter_text())
    assert '"type":"thinking"' in sse_text
    assert '"type":"tool_start"' in sse_text
    assert "Streamed: Stream this!" in sse_text

    assert len(client.get("/api/papers", headers=headers).json()) == 1
    assert len(client.get("/api/traces", headers=headers).json()) == 1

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


def test_bff_unbuffered_sse_streaming(tmp_path: Path) -> None:
    """Verify small SSE frames (<1 KB) flush immediately via urllib3 read_chunked without 1 KB buffering."""
    from paper_core.traces import LocalTraceStore

    class FakeChunkedHttpResponse:
        chunked = True

        def __init__(self, frames: list[bytes]) -> None:
            self._frames = frames
            self.read_chunked_calls: list[tuple[Any, Any]] = []

        def read_chunked(self, amt: int | None = None, decode_content: bool = True):
            self.read_chunked_calls.append((amt, decode_content))
            yield from self._frames

    class FakeStreamingBody:
        def __init__(self, raw_http: Any) -> None:
            self._raw_stream = raw_http
            self.closed = False
            self.iter_chunks_called = False

        def iter_chunks(self, chunk_size: int = 1024):
            self.iter_chunks_called = True
            raise AssertionError("Should not buffer via iter_chunks when read_chunked is available")

        def close(self) -> None:
            self.closed = True

    frames = [
        b'event: status\ndata: {"type":"status","message":"Routing question..."}\n\n',
        b'event: thinking\ndata: {"type":"thinking","message":"Decision 1: RAG=on"}\n\n',
        b'event: done\ndata: {"type":"done","response":"Quick answer","session_id":"s-1"}\n\n',
    ]
    assert sum(len(f) for f in frames) < 1024

    raw_http = FakeChunkedHttpResponse(frames)
    streaming_body = FakeStreamingBody(raw_http)

    class StreamingAgentCoreClient:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "contentType": "text/event-stream",
                "response": streaming_body,
            }

    store = create_local_dynamodb_paper_store(tmp_path)
    app = create_bff_app(
        aws_region="us-east-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=StreamingAgentCoreClient(),
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path),
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/invocations/stream",
        json={"prompt": "Fast stream test"},
    ) as sse_res:
        assert sse_res.status_code == 200
        received = "".join(sse_res.iter_text())

    assert '"message":"Routing question..."' in received
    assert '"message":"Decision 1: RAG=on"' in received
    assert '"response":"Quick answer"' in received
    assert raw_http.read_chunked_calls == [(None, True)]
    assert streaming_body.iter_chunks_called is False
    assert streaming_body.closed is True


def test_bff_chat_isolation_and_anonymous_shared_papers(tmp_path: Path) -> None:
    """Verify per-user chat isolation and shared papers with anonymous added_by_me tracking."""
    from paper_core.auth import AuthenticatedUser
    from paper_core.chats import ChatMessageRecord, LocalChatStore
    from paper_core.traces import LocalTraceStore

    class MultiUserVerifier:
        verifies_cryptographically = True

        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer token-alice":
                return AuthenticatedUser(user_id="user-alice")
            if authorization == "Bearer token-bob":
                return AuthenticatedUser(user_id="user-bob")
            from fastapi import HTTPException

            raise HTTPException(status_code=401, detail="Unauthorized")

    store = create_local_dynamodb_paper_store(tmp_path)
    chat_store = LocalChatStore(tmp_path)

    # Seed one paper added by Alice and one paper added by Bob
    doc_alice = parse_paper_bytes(b"Quantum error correction paper body.", filename="alice.txt")
    doc_alice.metadata.title = "Quantum Error Correction"
    doc_alice.metadata.added_by_user_ids = ["user-alice"]
    doc_alice.metadata.status = "processed"
    store.save(doc_alice, raw_bytes=b"Quantum error correction paper body.", raw_filename="alice.txt")

    doc_bob = parse_paper_bytes(b"Transformer attention scaling paper body.", filename="bob.txt")
    doc_bob.metadata.title = "Transformer Scaling Laws"
    doc_bob.metadata.added_by_user_ids = ["user-bob"]
    doc_bob.metadata.status = "processed"
    store.save(doc_bob, raw_bytes=b"Transformer attention scaling paper body.", raw_filename="bob.txt")

    # Seed one private chat for Alice and one private chat for Bob
    chat_store.append_turn(
        user_id="user-alice",
        session_id="sess-alice-111111111111111111111111111",
        user_message=ChatMessageRecord(role="user", content="Alice private question"),
        assistant_message=ChatMessageRecord(role="assistant", content="Alice private answer"),
    )
    chat_store.append_turn(
        user_id="user-bob",
        session_id="sess-bob-22222222222222222222222222222",
        user_message=ChatMessageRecord(role="user", content="Bob private question"),
        assistant_message=ChatMessageRecord(role="assistant", content="Bob private answer"),
    )

    app = create_bff_app(
        aws_region="us-east-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/paper-qa",
        require_auth=True,
        jwt_verifier=MultiUserVerifier(),  # type: ignore[arg-type]
        agentcore_client=FakeAgentCoreClient(store),
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path),
        chat_store=chat_store,
    )
    client = TestClient(app)

    alice_h = {"Authorization": "Bearer token-alice"}
    bob_h = {"Authorization": "Bearer token-bob"}

    # 1. Chat isolation: Alice only sees Alice's chat, cannot access or delete Bob's chat
    alice_chats = client.get("/api/chats", headers=alice_h)
    assert alice_chats.status_code == 200
    assert [c["session_id"] for c in alice_chats.json()] == [
        "sess-alice-111111111111111111111111111"
    ]
    assert "user-alice" not in alice_chats.text
    assert "user-bob" not in alice_chats.text

    bob_chat_as_alice = client.get(
        "/api/chats/sess-bob-22222222222222222222222222222", headers=alice_h
    )
    assert bob_chat_as_alice.status_code == 404

    del_bob_as_alice = client.delete(
        "/api/chats/sess-bob-22222222222222222222222222222", headers=alice_h
    )
    assert del_bob_as_alice.status_code == 404

    # Alice can load and delete her own chat
    alice_detail = client.get(
        "/api/chats/sess-alice-111111111111111111111111111", headers=alice_h
    )
    assert alice_detail.status_code == 200
    assert len(alice_detail.json()["messages"]) == 2
    assert alice_detail.json()["messages"][0]["content"] == "Alice private question"

    # 2. Shared papers + anonymous ownership
    all_for_alice = client.get("/api/papers?scope=all", headers=alice_h)
    assert all_for_alice.status_code == 200
    assert len(all_for_alice.json()) == 2
    # Never leak uploader user IDs
    assert "user-alice" not in all_for_alice.text
    assert "user-bob" not in all_for_alice.text
    by_title_alice = {p["title"]: p for p in all_for_alice.json()}
    assert by_title_alice["Quantum Error Correction"]["added_by_me"] is True
    assert by_title_alice["Transformer Scaling Laws"]["added_by_me"] is False

    mine_for_alice = client.get("/api/papers?scope=mine", headers=alice_h)
    assert mine_for_alice.status_code == 200
    assert [p["title"] for p in mine_for_alice.json()] == ["Quantum Error Correction"]

    mine_for_bob = client.get("/api/papers?scope=mine", headers=bob_h)
    assert mine_for_bob.status_code == 200
    assert [p["title"] for p in mine_for_bob.json()] == ["Transformer Scaling Laws"]

    # Search scoped to mine vs all (hybrid vector+BM25 search must never include Bob's paper under scope=mine)
    search_mine_alice = client.get("/api/papers/search?q=transformer&scope=mine", headers=alice_h)
    assert search_mine_alice.status_code == 200
    mine_titles = [h["paper"]["title"] for h in search_mine_alice.json()]
    assert "Transformer Scaling Laws" not in mine_titles
    assert all(h["paper"]["added_by_me"] is True for h in search_mine_alice.json())
    assert "user-alice" not in search_mine_alice.text
    assert "user-bob" not in search_mine_alice.text

    search_all_alice = client.get("/api/papers/search?q=transformer&scope=all", headers=alice_h)
    assert search_all_alice.status_code == 200
    all_by_title = {h["paper"]["title"]: h["paper"] for h in search_all_alice.json()}
    assert "Transformer Scaling Laws" in all_by_title
    assert all_by_title["Transformer Scaling Laws"]["added_by_me"] is False
    assert "user-bob" not in search_all_alice.text



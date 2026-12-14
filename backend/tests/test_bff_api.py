"""Tests for Edge BFF authentication, isolation, streaming, pagination, SQS ingestion, and prod startup."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from app.config import Settings
from app.main import create_app as create_agent_app
from conftest import TINY_PNG_BYTES, load_bff_create_app, parse_sse_events
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.testclient import TestClient
from paper_core.auth import AuthenticatedUser, CognitoJwtVerifier, verify_origin_secret
from paper_core.chats import ChatMessageRecord, LocalChatStore
from paper_core.dynamodb_store import DynamoDBPaperStore, create_local_dynamodb_paper_store
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.traces import ExecutionTraceRecord, LocalTraceStore

create_bff_app = load_bff_create_app()


class FakeAgentCoreClient:
    def __init__(self, store: DynamoDBPaperStore) -> None:
        self.store = store
        self.calls: list[dict[str, Any]] = []

    def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
        # Bedrock AgentCore strictly enforces 33..256 char runtimeSessionId
        assert 33 <= len(kwargs["runtimeSessionId"]) <= 256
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
            return {"contentType": "text/event-stream", "response": sse_bytes}
        return {
            "response": json.dumps(
                {"response": f"Answered: {payload['prompt']}", "session_id": payload["session_id"]}
            ).encode("utf-8")
        }


def test_cognito_rs256_jwt_verifier_and_origin_secret() -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    pool_id = "eu-north-1_TestPool123"
    client_id = "test-client-abc"
    issuer = f"https://cognito-idp.eu-north-1.amazonaws.com/{pool_id}"

    class FakeJwkClient:
        def get_signing_key_from_jwt(self, _token: str) -> Any:
            return SimpleNamespace(key=public_key)

    verifier = CognitoJwtVerifier(
        region="eu-north-1",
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
    assert user.user_id == "user-uuid-42" and user.email == "alice@example.edu"

    # Expired token & wrong client_id rejected with 401
    for claims in (
        {"sub": "u", "token_use": "access", "client_id": client_id, "iss": issuer, "exp": int(time.time()) - 60},
        {"sub": "u", "token_use": "access", "client_id": "other-app", "iss": issuer, "exp": int(time.time()) + 3600},
    ):
        bad_tok = jwt.encode(claims, private_key, algorithm="RS256")
        with pytest.raises(HTTPException) as exc:
            verifier.authenticate(f"Bearer {bad_tok}")
        assert exc.value.status_code == 401

    verify_origin_secret("top-secret-header", "top-secret-header")
    with pytest.raises(HTTPException) as exc_orig:
        verify_origin_secret("wrong-secret", "top-secret-header")
    assert exc_orig.value.status_code == 403


def test_bff_auth_endpoints_and_session_id_padding(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    trace_store.save(
        ExecutionTraceRecord(trace_id="t-1", action="ask", status="ok", input_summary="q", output_summary="a")
    )
    fake_runtime = FakeAgentCoreClient(store)
    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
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
    pid = upload.json()["paper_id"]
    assert upload.json()["title"] == "Verified Upload"

    search = client.get("/api/papers/search?q=transformers", headers=headers)
    assert search.status_code == 200 and search.json()[0]["paper"]["paper_id"] == pid

    doc = client.get(f"/api/papers/{pid}/document", headers=headers)
    assert doc.status_code == 200 and "transformers" in doc.json()["full_text"]

    raw_file = client.get(f"/api/papers/{pid}/file", headers=headers)
    assert raw_file.status_code == 200 and b"Paper body about transformers." in raw_file.content

    # Short session_id (<33 chars) is automatically padded for AgentCore Runtime
    ask = client.post(
        "/api/invocations",
        headers=headers,
        json={"prompt": "What is this paper about?", "session_id": "short-sid"},
    )
    assert ask.status_code == 200
    assert ask.json()["response"] == "Answered: What is this paper about?"
    assert len(fake_runtime.calls[-1]["runtimeSessionId"]) >= 33

    with client.stream(
        "POST", "/api/invocations/stream", headers=headers, json={"prompt": "Stream this!"}
    ) as sse_res:
        assert sse_res.status_code == 200
        assert "text/event-stream" in sse_res.headers.get("content-type", "")
        sse_text = "".join(sse_res.iter_text())
    assert '"type":"thinking"' in sse_text and "Streamed: Stream this!" in sse_text
    assert len(client.get("/api/papers", headers=headers).json()) == 1
    assert len(client.get("/api/traces", headers=headers).json()) == 1


def test_bff_unbuffered_sse_and_streaming_ingestion_forwarding(tmp_path: Path) -> None:
    """Verify small SSE frames flush via read_chunked without 1 KB buffering and ingestion SSE endpoints forward."""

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

        def iter_chunks(self, chunk_size: int = 1024):
            raise AssertionError("Should not buffer via iter_chunks when read_chunked is available")

        def close(self) -> None:
            self.closed = True

    frames = [
        b'event: status\ndata: {"type":"status","message":"Routing question..."}\n\n',
        b'event: done\ndata: {"type":"done","response":"Quick answer","session_id":"s-1"}\n\n',
    ]
    assert sum(len(f) for f in frames) < 1024
    raw_http = FakeChunkedHttpResponse(frames)
    streaming_body = FakeStreamingBody(raw_http)
    captured_payloads: list[dict[str, Any]] = []

    class StreamingRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            captured_payloads.append(body)
            assert body.get("stream") is True and kwargs.get("accept") == "text/event-stream"
            if body.get("action") in ("ingest_s3", "ingest_upload", "ingest_link"):
                sse = (
                    b'event: stage\ndata: {"type":"stage","stage":"analyzing","progress":55,"message":"Analyzing..."}\n\n'
                    b'event: done\ndata: {"type":"done","status":"ingested","paper":{"paper_id":"p1","title":"DIAMOND","source_type":"upload","source_ref":"poster.png","content_type":"image/png","page_count":1,"char_count":0,"status":"processed","created_at_ms":1}}\n\n'
                )
                return {"contentType": "text/event-stream", "response": sse}
            return {"contentType": "text/event-stream", "response": streaming_body}

    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=StreamingRuntime(),
        paper_store=create_local_dynamodb_paper_store(tmp_path),
        trace_store=LocalTraceStore(tmp_path),
    )
    client = TestClient(app)

    # Unbuffered read_chunked streaming for Q&A
    with client.stream("POST", "/api/invocations/stream", json={"prompt": "Fast stream"}) as res:
        assert res.status_code == 200
        received = "".join(res.iter_text())
    assert '"response":"Quick answer"' in received
    assert raw_http.read_chunked_calls == [(None, True)]
    assert streaming_body.closed is True

    # Streaming ingestion forwarding (staged S3, multipart upload, link)
    with client.stream(
        "POST",
        "/api/papers/ingest-staged/stream",
        json={"s3_key": "staging/abc/poster.png", "filename": "poster.png", "content_type": "image/png"},
    ) as r1:
        assert r1.status_code == 200
        ev1 = parse_sse_events("".join(r1.iter_text()))
    assert captured_payloads[-1]["action"] == "ingest_s3" and ev1[-1]["status"] == "ingested"

    with client.stream(
        "POST", "/api/papers/upload/stream", files={"file": ("poster.png", TINY_PNG_BYTES, "image/png")}
    ) as r2:
        assert r2.status_code == 200
        ev2 = parse_sse_events("".join(r2.iter_text()))
    assert captured_payloads[-1]["action"] == "ingest_upload" and ev2[-1]["status"] == "ingested"

    with client.stream("POST", "/api/papers/link/stream", json={"url": "https://arxiv.org/abs/2405.12399"}) as r3:
        assert r3.status_code == 200
        ev3 = parse_sse_events("".join(r3.iter_text()))
    assert captured_payloads[-1]["action"] == "ingest_link" and ev3[-1]["type"] == "done"


def test_bff_chat_isolation_and_anonymous_shared_papers(tmp_path: Path) -> None:
    """Verify per-user chat isolation and shared papers with anonymous added_by_me tracking."""

    class MultiUserVerifier:
        verifies_cryptographically = True

        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer token-alice":
                return AuthenticatedUser(user_id="user-alice")
            if authorization == "Bearer token-bob":
                return AuthenticatedUser(user_id="user-bob")
            raise HTTPException(status_code=401, detail="Unauthorized")

    store = create_local_dynamodb_paper_store(tmp_path)
    chat_store = LocalChatStore(tmp_path)

    for uid, fname, title, body in (
        ("user-alice", "alice.txt", "Quantum Error Correction", b"Quantum error correction paper body."),
        ("user-bob", "bob.txt", "Transformer Scaling Laws", b"Transformer attention scaling paper body."),
    ):
        doc = parse_paper_bytes(body, filename=fname)
        doc.metadata.title = title
        doc.metadata.added_by_user_ids = [uid]
        doc.metadata.status = "processed"
        store.save(doc, raw_bytes=body, raw_filename=fname)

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
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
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

    # Chat isolation
    alice_chats = client.get("/api/chats", headers=alice_h)
    assert [c["session_id"] for c in alice_chats.json()] == ["sess-alice-111111111111111111111111111"]
    assert "user-alice" not in alice_chats.text and "user-bob" not in alice_chats.text
    assert client.get("/api/chats/sess-bob-22222222222222222222222222222", headers=alice_h).status_code == 404
    assert client.delete("/api/chats/sess-bob-22222222222222222222222222222", headers=alice_h).status_code == 404

    alice_detail = client.get("/api/chats/sess-alice-111111111111111111111111111", headers=alice_h)
    assert alice_detail.status_code == 200 and len(alice_detail.json()["messages"]) == 2

    # Shared papers + anonymous ownership (never leak uploader user IDs)
    all_alice = client.get("/api/papers?scope=all", headers=alice_h)
    assert len(all_alice.json()) == 2
    assert "user-alice" not in all_alice.text and "user-bob" not in all_alice.text
    by_title = {p["title"]: p for p in all_alice.json()}
    assert by_title["Quantum Error Correction"]["added_by_me"] is True
    assert by_title["Transformer Scaling Laws"]["added_by_me"] is False

    assert [p["title"] for p in client.get("/api/papers?scope=mine", headers=alice_h).json()] == [
        "Quantum Error Correction"
    ]
    assert [p["title"] for p in client.get("/api/papers?scope=mine", headers=bob_h).json()] == [
        "Transformer Scaling Laws"
    ]

    # Scoped hybrid search enforces mine vs all
    search_mine = client.get("/api/papers/search?q=transformer&scope=mine", headers=alice_h)
    assert "Transformer Scaling Laws" not in [h["paper"]["title"] for h in search_mine.json()]
    assert all(h["paper"]["added_by_me"] is True for h in search_mine.json())

    search_all = client.get("/api/papers/search?q=transformer&scope=all", headers=alice_h)
    assert any(h["paper"]["title"] == "Transformer Scaling Laws" for h in search_all.json())


def test_bff_cursor_pagination_and_async_sqs_ingestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123/paper-qa-ingest")
    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        paper_store=store,
        agentcore_client=FakeAgentCoreClient(store),
        require_auth=False,
        sqs_client=FakeSqsClient(),
    )
    client = TestClient(app)

    p1 = client.get("/api/papers?limit=2")
    assert p1.status_code == 200 and len(p1.json()) == 2
    cursor = p1.headers.get("X-Next-Cursor")
    assert cursor
    p2 = client.get(f"/api/papers?limit=2&cursor={cursor}")
    assert p2.status_code == 200 and len(p2.json()) == 2

    q_resp = client.post(
        "/api/papers/ingest-async",
        json={"action": "ingest_link", "url": "https://arxiv.org/abs/1706.03762"},
    )
    assert q_resp.status_code == 202 and q_resp.json()["status"] == "queued"
    assert len(sent_messages) == 1


def test_agent_and_bff_prod_startup_smoke_without_injected_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensure Agent and BFF boot cleanly with production AWS config without mocked stores."""
    local_app = create_agent_app(
        settings=Settings(paper_store_backend="local", data_dir=str(tmp_path), embedding_provider="local", reranker_provider="none")
    )
    assert TestClient(local_app).get("/ping").status_code == 200

    aws_app = create_agent_app(
        settings=Settings(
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
            gemini_api_key_secret_arn="prod_gemini_api_key_research_papers",
            sandbox_backend="agentcore",
        )
    )
    ping = TestClient(aws_app).get("/ping")
    assert ping.status_code == 200 and ping.json()["status"] == "Healthy"

    for k, v in (
        ("AWS_REGION", "eu-north-1"),
        ("AGENT_STORAGE_TABLE_NAME", "paper-qa-prod-agent-storage"),
        ("DYNAMODB_TABLE_NAME", "paper-qa-prod-sessions"),
        ("PAPERS_S3_BUCKET", "paper-qa-prod-papers"),
        ("EMBEDDING_PROVIDER", "nemotron"),
        ("EMBEDDING_DIMENSIONS", "2048"),
        ("NEMOTRON_API_KEY_SECRET_ARN", "prod_openrouter_api_key_research_papers"),
        ("RERANKER_PROVIDER", "openrouter"),
        ("SEARCH_ENGINE_BACKEND", "dynamodb"),
    ):
        monkeypatch.setenv(k, v)
    bff_app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/prod",
        cognito_user_pool_id="eu-north-1_TESTPOOL",
        cognito_client_id="testclientid",
        require_auth=True,
    )
    bff_ping = TestClient(bff_app).get("/ping")
    assert bff_ping.status_code == 200 and bff_ping.json()["status"] == "Healthy"

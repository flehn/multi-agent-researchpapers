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
from paper_core.batch_jobs import (
    BatchIngestionJob,
    BatchPaperItem,
    DynamoDBBatchJobStore,
    LocalBatchJobStore,
)
from paper_core.chats import ChatMessageRecord, LocalChatStore
from paper_core.dynamodb_store import DynamoDBPaperStore, create_local_dynamodb_paper_store
from paper_core.feed import LocalFactStore, LocalInterestStore, PaperFact, UserInterestProfile
from paper_core.models import PaperAnalysis
from paper_core.parser import parse_paper_bytes
from paper_core.projects import LocalProjectStore
from paper_core.traces import ExecutionTraceRecord, LocalTraceStore
from paper_core.workspace import LocalWorkspaceStore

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


@pytest.mark.parametrize("required", [True, False])
def test_bearer_auth_requires_a_configured_pool(required: bool) -> None:
    verifier = CognitoJwtVerifier(region="eu-north-1", enforce_auth=required)
    with pytest.raises(HTTPException) as exc:
        verifier.authenticate("Bearer token")
    assert exc.value.status_code == 401
    if not required:
        assert verifier.authenticate(None).user_id == "anonymous"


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
    class TestVerifier(CognitoJwtVerifier):
        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer valid-jwt":
                return AuthenticatedUser(user_id="test-reader")
            return super().authenticate(authorization)

    fake_runtime = FakeAgentCoreClient(store)
    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=True,
        jwt_verifier=TestVerifier(region="eu-north-1"),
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

    related = client.get(
        f"/api/papers/search?q=transformers&exclude_paper_id={pid}", headers=headers
    )
    assert related.status_code == 200 and related.json() == []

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
    # Non-admin / anonymous bearer tokens cannot see admin-only traces (returns 404 stealthily)
    assert client.get("/api/traces", headers=headers).status_code == 404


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
    assert p1.headers.get("X-Total-Count") == "4"
    cursor = p1.headers.get("X-Next-Cursor")
    assert cursor
    p2 = client.get(f"/api/papers?limit=2&cursor={cursor}")
    assert p2.status_code == 200 and len(p2.json()) == 2
    assert p2.headers.get("X-Total-Count") == "4"
    assert p2.headers.get("X-Next-Cursor") is None
    assert {p["paper_id"] for p in p1.json() + p2.json()} == {f"paper-{i}" for i in range(4)}

    # Scope=mine must filter inside pagination and emit X-Next-Cursor across pages
    for i in range(5):
        doc = parse_paper_bytes(f"Scoped paper {i} content.".encode(), filename=f"scoped-{i}.txt")
        doc.metadata.paper_id = f"z-scoped-{i}"
        doc.metadata.added_by_user_ids = ["anonymous"] if i in (0, 2, 4) else ["other-user"]
        store.save(doc)

    mine_ids: list[str] = []
    mine_cursor: str | None = None
    pages_fetched = 0
    while True:
        url = "/api/papers?limit=2&scope=mine" + (f"&cursor={mine_cursor}" if mine_cursor else "")
        resp = client.get(url)
        assert resp.status_code == 200
        mine_ids.extend(p["paper_id"] for p in resp.json())
        pages_fetched += 1
        mine_cursor = resp.headers.get("X-Next-Cursor")
        if not mine_cursor:
            break
    assert pages_fetched >= 2
    assert set(mine_ids) == {"z-scoped-0", "z-scoped-2", "z-scoped-4"}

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


def test_bff_idor_protection_jobs_delete_and_traces(tmp_path: Path) -> None:
    """Verify strict 403 cross-user IDOR protection on ingestion jobs, paper deletes, and traces."""

    class MultiUserVerifier:
        verifies_cryptographically = True

        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer token-alice":
                return AuthenticatedUser(user_id="user-alice")
            if authorization == "Bearer token-bob":
                return AuthenticatedUser(user_id="user-bob")
            raise HTTPException(status_code=401, detail="Unauthorized")

    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    job_store = LocalBatchJobStore(tmp_path / "jobs")
    trace_store = LocalTraceStore(tmp_path / "traces")
    fact_store = LocalFactStore(tmp_path / "facts")

    # Seed papers owned by Alice and Bob
    doc_alice = parse_paper_bytes(b"Alice paper content.", filename="alice.txt")
    doc_alice.metadata.paper_id = "paper-alice"
    doc_alice.metadata.added_by_user_ids = ["user-alice"]
    store.save(doc_alice)

    doc_bob = parse_paper_bytes(b"Bob paper content.", filename="bob.txt")
    doc_bob.metadata.paper_id = "paper-bob"
    doc_bob.metadata.added_by_user_ids = ["user-bob"]
    store.save(doc_bob)

    # Seed ingestion jobs owned by Alice, Bob, and anonymous
    job_alice = job_store.create_job(
        BatchIngestionJob(
            job_id="jobalice01",
            user_id="user-alice",
            job_type="reference_crawl",
            seed_paper_id="paper-alice",
            seed_paper_title="Alice Seed Paper",
            status="running",
            items=[BatchPaperItem(index=0, url="https://arxiv.org/abs/2401.00001", title="Ref A")],
        )
    )
    job_bob = job_store.create_job(
        BatchIngestionJob(
            job_id="jobbob0001",
            user_id="user-bob",
            job_type="reference_crawl",
            seed_paper_id="paper-bob",
            seed_paper_title="Bob Seed Paper",
            status="running",
            items=[BatchPaperItem(index=0, url="https://arxiv.org/abs/2401.00002", title="Ref B")],
        )
    )
    job_store.create_job(
        BatchIngestionJob(
            job_id="jobanon001",
            user_id="anonymous",
            job_type="reference_crawl",
            seed_paper_id="paper-anon",
            seed_paper_title="Anon Seed",
            status="running",
        )
    )

    # Seed traces: Alice ask, Bob ask, anonymous crawler trace for Alice's job, anonymous crawler trace for Bob's job, unowned anonymous trace
    trace_store.save(
        ExecutionTraceRecord(trace_id="tr-alice", action="ask", status="ok", user_id="user-alice")
    )
    trace_store.save(
        ExecutionTraceRecord(trace_id="tr-bob", action="ask", status="ok", user_id="user-bob")
    )
    trace_store.save(
        ExecutionTraceRecord(
            trace_id="tr-crawl-alice",
            action="crawl_references",
            status="ok",
            user_id="anonymous",
            session_id=f"crawl-{job_alice.job_id}-paper-alice",
        )
    )
    trace_store.save(
        ExecutionTraceRecord(
            trace_id="tr-crawl-bob",
            action="crawl_references",
            status="ok",
            user_id="anonymous",
            session_id=f"crawl-{job_bob.job_id}-paper-bob",
        )
    )
    trace_store.save(
        ExecutionTraceRecord(
            trace_id="tr-anon-orphan",
            action="ask",
            status="ok",
            user_id="anonymous",
            session_id="orphan-session",
        )
    )

    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=True,
        jwt_verifier=MultiUserVerifier(),  # type: ignore[arg-type]
        agentcore_client=FakeAgentCoreClient(store),
        paper_store=store,
        trace_store=trace_store,
        batch_job_store=job_store,
        fact_store=fact_store,
    )
    client = TestClient(app)
    alice_h = {"Authorization": "Bearer token-alice"}

    # 1. Ingestion jobs list & single-job IDOR protection + observability contract aliases
    alice_jobs = client.get("/api/ingestion-jobs", headers=alice_h)
    assert alice_jobs.status_code == 200
    jobs_payload = alice_jobs.json()
    assert [j["job_id"] for j in jobs_payload] == ["jobalice01"]
    assert jobs_payload[0]["seed_title"] == "Alice Seed Paper"
    assert jobs_payload[0]["total_dispatched"] == 1
    assert jobs_payload[0]["created_at"] == jobs_payload[0]["created_at_ms"]
    assert jobs_payload[0]["updated_at"] == jobs_payload[0]["updated_at_ms"]

    assert client.get(f"/api/ingestion-jobs/{job_bob.job_id}", headers=alice_h).status_code == 403
    assert client.post(f"/api/ingestion-jobs/{job_bob.job_id}/cancel", headers=alice_h).status_code == 403
    assert job_store.get_job(job_bob.job_id).cancelled is False  # type: ignore[union-attr]

    assert client.get(f"/api/ingestion-jobs/{job_alice.job_id}", headers=alice_h).status_code == 200
    cancel_own = client.post(f"/api/ingestion-jobs/{job_alice.job_id}/cancel", headers=alice_h)
    assert cancel_own.status_code == 200 and cancel_own.json()["status"] == "cancelled"

    # 2. Paper DELETE IDOR protection
    assert client.delete("/api/papers/paper-bob", headers=alice_h).status_code == 403
    assert store.get("paper-bob") is not None
    del_own = client.delete("/api/papers/paper-alice", headers=alice_h)
    assert del_own.status_code == 200 and del_own.json()["deleted"] is True
    assert store.get("paper-alice") is None

    # 3. Trace list, detail, timeline, and job_id filter are admin-only (stealth 404 for normal users)
    assert client.get("/api/traces", headers=alice_h).status_code == 404
    assert client.get("/api/traces/tr-bob", headers=alice_h).status_code == 404
    assert client.get("/api/traces/tr-bob/timeline?include_cloudwatch=false", headers=alice_h).status_code == 404
    assert client.get("/api/traces/tr-crawl-bob", headers=alice_h).status_code == 404
    assert client.get("/api/traces/tr-anon-orphan", headers=alice_h).status_code == 404
    assert client.get(f"/api/traces?job_id={job_bob.job_id}", headers=alice_h).status_code == 404
    assert client.get("/api/traces/tr-crawl-alice", headers=alice_h).status_code == 404
    assert client.get("/api/traces/tr-crawl-alice/timeline?include_cloudwatch=false", headers=alice_h).status_code == 404


def test_bff_feed_full_counts_cursor_pagination_theme_superseded_and_cache(tmp_path: Path) -> None:
    """Verify full-corpus fact counts (>400), cursor pagination, theme/superseded filters, and TTL cache invalidation."""
    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    fact_store = LocalFactStore(tmp_path / "facts")
    interest_store = LocalInterestStore(tmp_path / "interests")

    # 5 papers: 4 with facts (450 total verified active + 1 superseded), 1 needing backfill
    for p_idx in range(5):
        doc = parse_paper_bytes(f"Paper {p_idx} body text.".encode(), filename=f"p{p_idx}.txt")
        doc.metadata.paper_id = f"paper-{p_idx}"
        doc.metadata.title = f"Research Study {p_idx}"
        store.save(doc)

    now_ms = int(time.time() * 1000)
    for p_idx in range(4):
        paper_facts: list[PaperFact] = []
        count_for_paper = 113 if p_idx < 2 else 112  # 113 + 113 + 112 + 112 = 450
        for f_idx in range(count_for_paper):
            is_nutrition = p_idx == 0 and f_idx < 5
            paper_facts.append(
                PaperFact(
                    fact_id=f"fact-p{p_idx}-{f_idx:03d}",
                    paper_id=f"paper-{p_idx}",
                    paper_title=f"Research Study {p_idx}",
                    claim_text=(
                        f"Whey protein trial {f_idx} lowered post-meal glucose by {10 + f_idx} mg/dL."
                        if is_nutrition
                        else f"Transformer scaling study p{p_idx} finding {f_idx} improved benchmark accuracy."
                    ),
                    visual_theme="nutrition" if is_nutrition else "ai",
                    topics=["Nutrition"] if is_nutrition else ["AI"],
                    verification_status="verified",
                    verification_probability=0.95,
                    created_at_ms=now_ms - (p_idx * 1000 + f_idx),
                )
            )
        if p_idx == 0:
            paper_facts.append(
                PaperFact(
                    fact_id="fact-superseded-1",
                    paper_id="paper-0",
                    paper_title="Research Study 0",
                    claim_text="Earlier superseded estimate of glucose reduction.",
                    visual_theme="nutrition",
                    topics=["Nutrition"],
                    verification_status="verified",
                    fact_status="superseded",
                    created_at_ms=now_ms - 500_000,
                )
            )
        fact_store.save_facts_for_paper(f"paper-{p_idx}", paper_facts)

    # Wrap list_all_facts / list_facts to verify 15s TTL caching & mutation invalidation
    fetch_calls = 0
    orig_list_all = getattr(fact_store, "list_all_facts", None)
    orig_list = fact_store.list_facts

    if callable(orig_list_all):

        def _counting_list_all(*args: Any, **kwargs: Any) -> Any:
            nonlocal fetch_calls
            fetch_calls += 1
            return orig_list_all(*args, **kwargs)

        fact_store.list_all_facts = _counting_list_all  # type: ignore[method-assign]
    else:

        def _counting_list(*args: Any, **kwargs: Any) -> Any:
            nonlocal fetch_calls
            fetch_calls += 1
            return orig_list(*args, **kwargs)

        fact_store.list_facts = _counting_list  # type: ignore[method-assign]

    class _Verifier:
        verifies_cryptographically = False

        def authenticate(self, _header: str | None) -> AuthenticatedUser:
            return AuthenticatedUser(user_id="anonymous", email="u@example.com")

    app = create_bff_app(
        jwt_verifier=_Verifier(),  # type: ignore[arg-type]
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=FakeAgentCoreClient(store),
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        feed_cache_ttl_seconds=15.0,
    )
    client = TestClient(app)

    # The feed shows one fact per paper, the saved list every saved fact.
    grouped = client.get("/api/feed?limit=100").json()["items"]
    assert sorted(card["paper_id"] for card in grouped) == [f"paper-{i}" for i in range(4)]
    assert sum(card["related_count"] for card in grouped) == 446

    all_ids = [f.fact_id for f in orig_list(limit=None) if f.fact_status != "superseded"]
    interest_store.save_profile("anonymous", UserInterestProfile(saved_fact_ids=all_ids))
    client.headers["Authorization"] = "Bearer local"

    # Page through ALL 450 verified active facts in pages of 100
    seen_ids: list[str] = []
    cursor: str | None = None
    pages_fetched = 0
    while True:
        params: dict[str, Any] = {"limit": 100, "saved_only": True}
        if cursor:
            params["cursor"] = cursor
        res = client.get("/api/feed", params=params)
        assert res.status_code == 200
        body = res.json()
        assert body["total_verified_facts"] == 450
        assert body["papers_total"] == 5
        assert body["papers_with_facts"] == 4
        assert body["papers_needing_backfill"] == 1
        seen_ids.extend(item["fact_id"] for item in body["items"])
        pages_fetched += 1
        if not body["has_more"]:
            assert body["next_cursor"] is None
            break
        cursor = body["next_cursor"]
        assert cursor is not None

    assert pages_fetched == 5
    assert len(seen_ids) == 450
    assert len(set(seen_ids)) == 450
    assert seen_ids == sorted(seen_ids)  # Fixture timestamps descend across paper boundaries.

    # Filter the complete snapshot before pagination. Newest five belong to Health.
    first = client.get("/api/feed?category=ai&limit=2&saved_only=true").json()
    assert [card["fact_id"] for card in first["items"]] == seen_ids[5:7]
    assert all(card["category"] == "ai" for card in first["items"])
    second = client.get(
        "/api/feed", params={"category": "ai", "limit": 2, "saved_only": True, "cursor": first["next_cursor"]}
    ).json()
    assert [card["fact_id"] for card in second["items"]] == seen_ids[7:9]
    assert client.get("/api/feed?category=health&topic=AI").json()["items"] == []
    assert client.get("/api/feed?category=unknown").status_code == 422
    assert "fact-superseded-1" not in seen_ids
    # All 5 page requests hit the single cached snapshot!
    assert fetch_calls == 1

    # Theme filter works while preserving full corpus counts
    nut_res = client.get("/api/feed", params={"theme": "nutrition", "limit": 20, "saved_only": True})
    assert nut_res.status_code == 200
    nut_body = nut_res.json()
    assert len(nut_body["items"]) == 5
    assert all(item["visual_theme"] == "nutrition" for item in nut_body["items"])
    assert nut_body["total_verified_facts"] == 450

    # include_superseded=true surfaces superseded fact
    interest_store.save_profile(
        "anonymous", UserInterestProfile(saved_fact_ids=["fact-superseded-1"])
    )
    sup_res = client.get(
        "/api/feed",
        params={"theme": "nutrition", "include_superseded": "true", "saved_only": True},
    )
    assert sup_res.status_code == 200
    assert "fact-superseded-1" in [item["fact_id"] for item in sup_res.json()["items"]]

    # Invalid cursor returns 400
    assert client.get("/api/feed", params={"cursor": "!!!not-valid-base64!!!"}).status_code == 400

    # Feedback invalidates feed cache
    assert fetch_calls == 1
    fb = client.post("/api/feed/fact-p0-000/feedback", json={"action": "save"})
    assert fb.status_code == 200
    calls_after_feedback = fetch_calls
    client.get("/api/feed", params={"limit": 10})
    assert fetch_calls == calls_after_feedback + 1


def test_bff_feed_uses_fast_paper_ids_without_full_paper_scan(tmp_path: Path) -> None:
    """GET /api/feed must list paper IDs via alist_paper_ids() rather than reading all meta JSON blobs."""
    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    fact_store = LocalFactStore(tmp_path / "facts")
    interest_store = LocalInterestStore(tmp_path / "interests")

    for p_idx in range(3):
        doc = parse_paper_bytes(f"Study {p_idx} content.".encode(), filename=f"s{p_idx}.txt")
        doc.metadata.paper_id = f"p-{p_idx}"
        doc.metadata.title = f"Study {p_idx}"
        store.save(doc)

    fact_store.save_facts_for_paper(
        "p-0",
        [
            PaperFact(
                fact_id="f-fast-1",
                paper_id="p-0",
                paper_title="Study 0",
                claim_text="Sleep improves recall in controlled trials.",
                verification_status="verified",
                verification_probability=0.95,
            )
        ],
    )
    interest_store.add_explicit_interest("anonymous", "Sleep")

    full_scan_calls = 0
    orig_alist_papers = store.alist_papers

    async def _guard_alist_papers(*args: Any, **kwargs: Any) -> Any:
        nonlocal full_scan_calls
        full_scan_calls += 1
        return await orig_alist_papers(*args, **kwargs)

    store.alist_papers = _guard_alist_papers  # type: ignore[method-assign]

    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=FakeAgentCoreClient(store),
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
        feed_cache_ttl_seconds=60.0,
    )
    client = TestClient(app)

    res = client.get("/api/feed", params={"limit": 16})
    assert res.status_code == 200
    body = res.json()
    assert body["papers_total"] == 3
    assert body["papers_with_facts"] == 1
    assert body["papers_needing_backfill"] == 2
    assert len(body["items"]) == 1
    assert full_scan_calls == 0
    assert "public" in res.headers.get("cache-control", "")
    assert "stale-while-revalidate" in res.headers.get("cache-control", "")


def test_bff_traces_server_side_filter_params(tmp_path: Path) -> None:
    """Verify GET /api/traces forwards limit, agent, action, status, and job_id and supports action aliases & job prefixes."""
    recorded_calls: list[dict[str, Any]] = []
    sample_records = [
        ExecutionTraceRecord(
            trace_id="t-ask-ok",
            action="ask",
            status="ok",
            primary_agent="paper_agent",
            agents=["paper_agent"],
            session_id="sess-1",
            user_id="user-1",
        ),
        ExecutionTraceRecord(
            trace_id="t-ingest-link",
            action="ingest_link",
            status="ok",
            primary_agent="ingestion_agent",
            agents=["ingestion_agent"],
            session_id="job:job777",
            user_id="user-1",
        ),
        ExecutionTraceRecord(
            trace_id="t-ingest-upload",
            action="ingest_upload",
            status="ok",
            primary_agent="ingestion_agent",
            agents=["ingestion_agent"],
            session_id="facts-job777-paper2",
            user_id="user-1",
        ),
        ExecutionTraceRecord(
            trace_id="t-crawl-err",
            action="crawl_references",
            status="error",
            primary_agent="reference_crawler_agent",
            agents=["reference_crawler_agent"],
            session_id="crawl-job999-paper1",
            metrics={"job_id": "job999"},
            user_id="user-1",
        ),
    ]

    class SpyTraceStore(LocalTraceStore):
        def list_traces(
            self,
            limit: int = 50,
            *,
            agent: str | None = None,
            action: str | None = None,
            status: str | None = None,
            job_id: str | None = None,
            user_id: str | None = None,
        ) -> list[ExecutionTraceRecord]:
            recorded_calls.append(
                {
                    "limit": limit,
                    "agent": agent,
                    "action": action,
                    "status": status,
                    "job_id": job_id,
                    "user_id": user_id,
                }
            )
            return list(sample_records)

    spy_store = SpyTraceStore(tmp_path / "traces")
    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=FakeAgentCoreClient(create_local_dynamodb_paper_store(tmp_path / "papers")),
        paper_store=create_local_dynamodb_paper_store(tmp_path / "papers"),
        trace_store=spy_store,
    )
    client = TestClient(app)

    resp = client.get(
        "/api/traces",
        params={
            "limit": 15,
            "agent": "reference_crawler_agent",
            "action": "crawl_references",
            "status": "error",
            "job_id": "job999",
        },
    )
    assert resp.status_code == 200
    assert [t["trace_id"] for t in resp.json()] == ["t-crawl-err"]
    assert recorded_calls[-1] == {
        "limit": 15,
        "agent": "reference_crawler_agent",
        "action": "crawl_references",
        "status": "error",
        "job_id": "job999",
        "user_id": None,
    }

    # action=ingestion alias matches both ingest_link and ingest_upload
    ing_resp = client.get("/api/traces", params={"action": "ingestion"})
    assert ing_resp.status_code == 200
    assert {t["trace_id"] for t in ing_resp.json()} == {"t-ingest-link", "t-ingest-upload"}

    # Comma-separated actions match union
    combo_resp = client.get("/api/traces", params={"action": "ask,crawl_references"})
    assert combo_resp.status_code == 200
    assert {t["trace_id"] for t in combo_resp.json()} == {"t-ask-ok", "t-crawl-err"}

    # job_id matches both job:<id> and facts-<id>-... session_id prefixes
    job777_resp = client.get("/api/traces", params={"job_id": "job777"})
    assert job777_resp.status_code == 200
    assert {t["trace_id"] for t in job777_resp.json()} == {"t-ingest-link", "t-ingest-upload"}


def test_bff_active_crawl_cap_defaults_auto_crawl_override_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify count_active_jobs, CRAWL_MAX_ACTIVE_JOBS cap with SSE notice, auto_crawl overrides, and /api/config."""
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/q")
    monkeypatch.setenv("CRAWL_MAX_ACTIVE_JOBS", "2")
    monkeypatch.setenv("SEARCH_ENGINE_BACKEND", "qdrant")
    monkeypatch.setenv("SEARCH_ENGINE_URL", "https://example.eu-central-1-0.aws.cloud.qdrant.io")
    monkeypatch.setenv("RERANKER_PROVIDER", "openrouter")
    monkeypatch.setenv("RERANKER_MODEL_ID", "nvidia/nemotron-3.5-rerank-8b")
    monkeypatch.setenv("RERANKER_FALLBACK_EMBED_MODEL", "")
    monkeypatch.setenv("BATCH_WORKER_LOG_GROUP_NAME", "/aws/lambda/paper-qa-prod-batch-ingestion-worker")

    # Test count_active_jobs on LocalBatchJobStore & DynamoDBBatchJobStore
    local_jobs = LocalBatchJobStore(tmp_path / "jobs")
    j_done = local_jobs.create_job(
        BatchIngestionJob(
            job_id="done-1",
            user_id="u-count",
            job_type="reference_crawl",
            status="completed",
            crawled_paper_ids=["p0"],
        )
    )
    assert j_done.status == "completed"
    j_active = local_jobs.create_job(
        BatchIngestionJob(job_id="act-1", user_id="u-count", job_type="reference_crawl", status="running")
    )
    assert local_jobs.count_active_jobs(user_id="u-count", job_type="reference_crawl") == 1
    local_jobs.cancel_job(j_active.job_id)
    assert local_jobs.count_active_jobs(user_id="u-count", job_type="reference_crawl") == 0

    class _FakeDdbTable:
        def __init__(self) -> None:
            self.rows: list[dict[str, Any]] = []

        def batch_writer(self) -> Any:
            table = self

            class _W:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *_a: Any) -> None:
                    return None

                def put_item(self, Item: dict[str, Any]) -> None:
                    table.rows.append(dict(Item))

            return _W()

        def query(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("IndexName") == "GSI1":
                return {"Items": [r for r in self.rows if r.get("GSI1PK") == "BATCHJOBS"]}
            return {"Items": list(self.rows)}

    fake_table = _FakeDdbTable()
    ddb_jobs = DynamoDBBatchJobStore(
        table_name="sessions",
        dynamodb_resource=SimpleNamespace(Table=lambda _name: fake_table),
    )
    ddb_jobs.create_job(
        BatchIngestionJob(job_id="ddb-run", user_id="u1", job_type="reference_crawl", status="running")
    )
    assert ddb_jobs.count_active_jobs(user_id="u1", job_type="reference_crawl") == 1
    assert ddb_jobs.count_active_jobs(user_id="u2", job_type="reference_crawl") == 0

    # Test BFF cap enforcement + auto_crawl override + /api/config
    sent_sqs: list[dict[str, Any]] = []

    class FakeSqs:
        def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            sent_sqs.append(json.loads(MessageBody))
            return {"MessageId": f"m-{len(sent_sqs)}"}

    counter = {"n": 0}

    class FakeLinkRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            counter["n"] += 1
            pid = f"p-cap-{counter['n']}"
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            paper_obj = {
                "paper_id": pid,
                "title": f"Paper {counter['n']}",
                "source_type": "link",
                "source_ref": payload.get("url", "https://arxiv.org/abs/2401.00001"),
                "content_type": "application/pdf",
                "page_count": 6,
                "char_count": 3000,
            }
            if payload.get("stream"):
                done_ev = {"type": "done", "status": "ingested", "paper": paper_obj, "papers": [paper_obj]}
                return {
                    "contentType": "text/event-stream",
                    "response": f"event: done\ndata: {json.dumps(done_ev)}\n\n".encode(),
                }
            return {
                "contentType": "application/json",
                "response": json.dumps(
                    {"response": "ok", "ingestion": {"status": "ingested", "message": "Saved."}, "paper": paper_obj}
                ).encode(),
            }

    paper_store = create_local_dynamodb_paper_store(tmp_path / "papers")
    doc_seed = parse_paper_bytes(b"Manual crawl seed.", filename="seed.txt")
    doc_seed.metadata.paper_id = "manual-seed"
    paper_store.save(doc_seed)

    bff_jobs = LocalBatchJobStore(tmp_path / "bff_jobs")
    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=False,
        agentcore_client=FakeLinkRuntime(),
        paper_store=paper_store,
        batch_job_store=bff_jobs,
        sqs_client=FakeSqs(),
        auto_crawl_references=True,
    )
    client = TestClient(app)

    # Check /api/config & /api/observability/config expose updated defaults & contracts
    for path in ("/api/config", "/api/observability/config"):
        cfg = client.get(path).json()
        assert cfg["aws_infrastructure"]["bff_read_timeout_s"] == 300
        assert cfg["aws_infrastructure"]["sse_keepalive_interval_s"] == 20.0
        assert cfg["aws_infrastructure"]["batch_worker_log_group_name"] == "/aws/lambda/paper-qa-prod-batch-ingestion-worker"
        assert cfg["aws_infrastructure"]["auto_crawl_defaults"] == {
            "enabled": True,
            "max_depth": 1,
            "max_papers": 200,
            "max_refs_per_paper": 200,
            "max_active_jobs_per_user": 2,
            "max_active_jobs_global": 3,
            "worker_max_concurrency": 2,
            "unlimited_pending_jobs": False,
        }
        assert cfg["storage_and_sessions"]["search_engine_backend"] == "qdrant"
        assert "reranker_provider" not in cfg["storage_and_sessions"]
        assert "reranker_model_id" not in cfg["storage_and_sessions"]

    # 1. Link with auto_crawl=false (body override) skips spawning crawl
    r_disabled = client.post(
        "/api/papers/link",
        json={"url": "https://arxiv.org/abs/2401.10000", "auto_crawl": False},
    )
    assert r_disabled.status_code == 200
    assert len(sent_sqs) == 0

    # 2. First two active crawls succeed with default limits (depth=1, max_papers=200, max_refs=200)
    r1 = client.post("/api/papers/link", json={"url": "https://arxiv.org/abs/2401.10001"})
    assert r1.status_code == 200
    assert len(sent_sqs) == 1
    assert sent_sqs[0]["max_depth"] == 1
    assert sent_sqs[0]["max_papers"] == 200
    assert sent_sqs[0]["max_refs_per_paper"] == 200

    r2 = client.post("/api/papers/link", json={"url": "https://arxiv.org/abs/2401.10002"})
    assert r2.status_code == 200
    assert len(sent_sqs) == 2

    # 3. Third link stream hits CRAWL_MAX_ACTIVE_JOBS=2 -> skipped with SSE crawl_skipped notice
    with client.stream(
        "POST", "/api/papers/link/stream", json={"url": "https://arxiv.org/abs/2401.10003"}
    ) as r3:
        assert r3.status_code == 200
        events = parse_sse_events("".join(r3.iter_text()))
    assert len(sent_sqs) == 2
    assert any(ev.get("type") == "crawl_skipped" and ev.get("reason") == "max_active_jobs_reached" for ev in events)
    done_ev = next(ev for ev in events if ev.get("type") == "done")
    assert any("maximum active crawl limit" in w for w in done_ev.get("warnings", []))

    # 4. Manual crawl trigger while at cap returns 429; cancelling one job unblocks it
    assert client.post("/api/papers/manual-seed/crawl-references").status_code == 429
    active_job_id = bff_jobs.list_jobs()[0].job_id
    bff_jobs.cancel_job(active_job_id)
    unblocked = client.post("/api/papers/manual-seed/crawl-references")
    assert unblocked.status_code == 200 and len(sent_sqs) == 3


def test_bff_sse_keepalive_and_presigned_file_redirect(tmp_path: Path) -> None:
    """Verify SSE emits `: keepalive` during slow streams and /file redirects to presigned S3 URL without RAM buffering."""

    class SlowStreamingRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            class _SlowBody:
                def iter_chunks(self, chunk_size: int = 64):
                    time.sleep(0.14)
                    yield b'event: done\ndata: {"type":"done","response":"Finished slowly","session_id":"s1"}\n\n'

            return {"contentType": "text/event-stream", "response": _SlowBody()}

    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    doc = parse_paper_bytes(b"%PDF-1.4 large body", filename="big.pdf")
    doc.metadata.paper_id = "paper-s3-1"
    doc.metadata.raw_storage_key = "papers/raw/paper-s3-1_big.pdf"
    doc.metadata.has_raw_pdf = True
    doc.metadata.content_type = "application/pdf"
    store.save(doc)

    # Simulate S3-backed presigned download support without loading raw bytes into RAM
    class PresignedS3StoreWrapper:
        supports_presigned_download = True

        def __init__(self, inner: DynamoDBPaperStore) -> None:
            self._inner = inner
            self.raw_bytes_called = False

        def get(self, paper_id: str) -> Any:
            return self._inner.get(paper_id)

        def get_raw_bytes(self, paper_id: str) -> bytes | None:
            self.raw_bytes_called = True
            return self._inner.get_raw_bytes(paper_id)

        def create_presigned_download_url(
            self, *, s3_key: str, content_type: str = "application/pdf", filename: str = "paper.pdf", expires_in: int = 300
        ) -> str:
            return f"https://s3.eu-north-1.amazonaws.com/bucket/{s3_key}?X-Amz-Expires={expires_in}"

        def list_papers(self) -> list[Any]:
            return self._inner.list_papers()

    wrapped_store = PresignedS3StoreWrapper(store)
    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=False,
        agentcore_client=SlowStreamingRuntime(),
        paper_store=wrapped_store,  # type: ignore[arg-type]
        sse_keepalive_interval_seconds=0.05,
    )
    client = TestClient(app)

    # 1. Slow SSE stream emits `: keepalive\n\n` comments before `done`
    with client.stream("POST", "/api/invocations/stream", json={"prompt": "Take a while"}) as res:
        assert res.status_code == 200
        raw_text = "".join(res.iter_text())
    assert ": keepalive\n\n" in raw_text
    assert '"response":"Finished slowly"' in raw_text

    # 2. /api/papers/{id}/file redirects via 307 to presigned S3 URL without reading raw PDF bytes into BFF RAM
    file_resp = client.get("/api/papers/paper-s3-1/file", follow_redirects=False)
    assert file_resp.status_code == 307
    assert file_resp.headers["location"].startswith(
        "https://s3.eu-north-1.amazonaws.com/bucket/papers/raw/paper-s3-1_big.pdf"
    )
    assert wrapped_store.raw_bytes_called is False


def test_bff_delete_account_data_is_strictly_user_scoped(tmp_path: Path) -> None:
    """DELETE /api/account/data deletes only the caller's private chats and interests."""
    store = create_local_dynamodb_paper_store(tmp_path)
    chat_store = LocalChatStore(tmp_path)
    interest_store = LocalInterestStore(tmp_path)

    # Seed private chats & interests for two separate users
    for uid, sess_prefix in (("user-alice", "alice"), ("user-bob", "bob")):
        chat_store.append_turn(
            user_id=uid,
            session_id=f"{sess_prefix}-s1",
            user_message=ChatMessageRecord(role="user", content="Question 1"),
            assistant_message=ChatMessageRecord(role="assistant", content="Answer 1"),
        )
        chat_store.append_turn(
            user_id=uid,
            session_id=f"{sess_prefix}-s2",
            user_message=ChatMessageRecord(role="user", content="Question 2"),
            assistant_message=ChatMessageRecord(role="assistant", content="Answer 2"),
        )
        interest_store.add_explicit_interest(uid, f"{sess_prefix} topic", pinned=True)

    class TokenMapVerifier(CognitoJwtVerifier):
        def __init__(self) -> None:
            super().__init__(region="eu-north-1", user_pool_id="", client_id="", enforce_auth=True)

        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if authorization == "Bearer tok-alice":
                return AuthenticatedUser(user_id="user-alice")
            if authorization == "Bearer tok-bob":
                return AuthenticatedUser(user_id="user-bob")
            raise HTTPException(status_code=401, detail="Unauthorized")

    workspace_store = LocalWorkspaceStore(tmp_path)
    project_store = LocalProjectStore(tmp_path)
    for uid in ("user-alice", "user-bob"):
        workspace_store.set_choice(uid, "p1", True)
        project_store.create(uid, "Sauna")

    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=True,
        jwt_verifier=TokenMapVerifier(),
        agentcore_client=FakeAgentCoreClient(store),
        paper_store=store,
        chat_store=chat_store,
        interest_store=interest_store,
        workspace_store=workspace_store,
        project_store=project_store,
    )
    client = TestClient(app)

    # Unauthenticated request must fail closed (401)
    assert client.delete("/api/account/data").status_code == 401

    # Alice deletes her own account data
    res = client.delete("/api/account/data", headers={"Authorization": "Bearer tok-alice"})
    assert res.status_code == 200
    body = res.json()
    assert body["deleted"] is True
    assert body["deleted_chats"] == 2
    assert body["deleted_interests"] is True

    # Alice's chats & interests are gone; Bob's remain completely untouched
    assert chat_store.list_chats("user-alice") == []
    assert interest_store.get_profile("user-alice").interests == []
    assert workspace_store.list_choices("user-alice") == {}
    assert workspace_store.list_choices("user-bob") == {"p1": True}
    assert project_store.list_projects("user-alice") == []
    assert len(project_store.list_projects("user-bob")) == 1
    assert len(chat_store.list_chats("user-bob")) == 2
    assert len(interest_store.get_profile("user-bob").interests) == 1


def test_bff_forwards_deep_mode_on_invoke_and_stream(tmp_path: Path) -> None:
    """Verify BFF forwards deep_mode=True/False cleanly on both non-streaming and SSE endpoints."""
    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    fake_runtime = FakeAgentCoreClient(store)
    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=fake_runtime,
        paper_store=store,
    )
    client = TestClient(app)

    r1 = client.post("/api/invocations", json={"prompt": "Deep research", "deep_mode": True})
    assert r1.status_code == 200
    assert json.loads(fake_runtime.calls[-1]["payload"])["deep_mode"] is True

    r2 = client.post("/api/invocations", json={"prompt": "Quick question"})
    assert r2.status_code == 200
    assert json.loads(fake_runtime.calls[-1]["payload"])["deep_mode"] is False

    with client.stream(
        "POST",
        "/api/invocations/stream",
        json={"prompt": "Deep stream", "deep_mode": True},
    ) as r3:
        assert r3.status_code == 200
        _ = "".join(r3.iter_text())
    assert json.loads(fake_runtime.calls[-1]["payload"])["deep_mode"] is True


def test_bff_shareable_fact_detail_og_html_and_png(tmp_path: Path) -> None:
    """Verify public shareable fact JSON, sanitized studies, OG HTML preview, and 1200x630 PNG."""
    from paper_core.feed import LocalFactStore, LocalInterestStore, PaperFact
    from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata, PaperPage

    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    fact_store = LocalFactStore(tmp_path / "facts")
    interest_store = LocalInterestStore(tmp_path / "interests")

    primary_doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="paper-primary",
            title="High-Protein Breakfast Randomized Trial",
            source_type="link",
            source_ref="https://example.org/protein-trial",
            content_type="application/pdf",
            doi="10.1000/protein.2025",
            page_count=10,
            char_count=200,
            added_by_user_ids=["private-uploader-99"],
            analysis=PaperAnalysis(
                title="High-Protein Breakfast Randomized Trial",
                authors=["Jane Doe", "John Smith"],
                journal="Clinical Nutrition",
                publication_year=2025,
                summary="Randomized trial testing 35g vs 15g breakfast protein.",
                study_type="Randomized Controlled Trial",
                sample_size="n=120 adults",
                key_findings=["Reduced afternoon glucose area under the curve by 22%"],
                limitations=["8-week follow-up"],
                topics=["Nutrition", "Glucose"],
            ),
        ),
        pages=[PaperPage(page_number=1, text="Body text")],
    )
    supporting_doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="paper-support",
            title="Metabolic Replication Study",
            source_type="link",
            source_ref="https://example.org/replication",
            content_type="application/pdf",
            page_count=8,
            char_count=150,
            added_by_user_ids=["other-user-42"],
        ),
        pages=[PaperPage(page_number=1, text="Replication text")],
    )
    store.save(primary_doc)
    store.save(supporting_doc)

    verified_fact = PaperFact(
        fact_id="fact-share-1",
        paper_id="paper-primary",
        paper_title="High-Protein Breakfast Randomized Trial",
        claim_text="Eating 35g of protein at breakfast lowers midday glucose spikes by 22%.",
        plain_description="Higher breakfast protein blunts afternoon blood sugar swings.",
        study_design="causal_experiment",
        study_design_label="Randomized Trial",
        evidence_rating=5,
        proves_causation=True,
        sample_size="n=120 adults",
        key_caveat="Tested in healthy adults over 8 weeks.",
        citation_pages=[3],
        supporting_paper_ids=["paper-support"],
        verification_status="verified",
    )
    rejected_fact = PaperFact(
        fact_id="fact-rejected-1",
        paper_id="paper-primary",
        paper_title="High-Protein Breakfast Randomized Trial",
        claim_text="Unverified claim",
        verification_status="rejected",
    )
    fact_store.upsert_fact(verified_fact)
    fact_store.upsert_fact(rejected_fact)

    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=True,
        origin_verify_secret="edge-secret",
        agentcore_client=FakeAgentCoreClient(store),
        paper_store=store,
        fact_store=fact_store,
        interest_store=interest_store,
    )
    client = TestClient(app)
    edge_headers = {"X-Origin-Verify": "edge-secret", "X-Forwarded-Host": "papers.example.com"}

    # Missing origin secret is rejected (fail closed)
    assert client.get("/api/feed/fact-share-1").status_code == 403
    assert client.get("/facts/fact-share-1").status_code == 403

    # Guest access succeeds for verified fact and strips private uploader fields
    detail_res = client.get("/api/feed/fact-share-1", headers=edge_headers)
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["fact"]["fact_id"] == "fact-share-1"
    assert detail["share_path"] == "/facts/fact-share-1"
    assert detail["og_image_path"] == "/api/feed/fact-share-1/og-image.png"
    assert [s["paper_id"] for s in detail["studies"]] == ["paper-primary", "paper-support"]
    assert [s["role"] for s in detail["studies"]] == ["primary", "supporting"]
    assert detail["studies"][0]["citation_pages"] == [3]
    assert "added_by_user_ids" not in detail["studies"][0]
    assert detail["studies"][0]["doi"] == "10.1000/protein.2025"

    # Papers are public with their shown facts, without uploader ids; the text is not.
    fact_row = {
        "fact_id": "fact-share-1",
        "headline": "Eating 35g of protein at breakfast lowers midday glucose spikes by 22%.",
        "answer": "",
    }
    assert client.get("/api/public/papers/recent").status_code == 403
    recent = client.get("/api/public/papers/recent", headers=edge_headers).json()["items"]
    assert [item["paper"]["paper_id"] for item in recent] == ["paper-primary"]
    assert recent[0]["facts"] == [fact_row]
    shared = client.get("/api/public/papers/paper-support", headers=edge_headers)
    assert shared.json()["facts"] == [fact_row]
    found = client.get("/api/public/papers/search?q=breakfast trial", headers=edge_headers)
    assert [paper["paper_id"] for paper in found.json()["papers"]] == ["paper-primary"]
    assert "private-uploader-99" not in found.text + shared.text + json.dumps(recent)
    assert client.get("/api/public/papers/none", headers=edge_headers).status_code == 404
    assert client.get("/api/public/papers/search?q=", headers=edge_headers).status_code == 400
    assert client.get("/api/papers/paper-primary/document", headers=edge_headers).status_code == 401

    # Rejected or missing facts return 404
    assert client.get("/api/feed/fact-rejected-1", headers=edge_headers).status_code == 404
    assert client.get("/api/feed/does-not-exist", headers=edge_headers).status_code == 404

    # SSR HTML page includes full Open Graph + Twitter Card metadata using X-Forwarded-Host
    html_res = client.get("/facts/fact-share-1", headers=edge_headers)
    assert html_res.status_code == 200
    assert "text/html" in html_res.headers.get("content-type", "")
    assert 'property="og:url" content="https://papers.example.com/facts/fact-share-1"' in html_res.text
    assert (
        'property="og:image" content="https://papers.example.com/api/feed/fact-share-1/og-image.png"'
        in html_res.text
    )
    assert 'name="twitter:card" content="summary_large_image"' in html_res.text
    assert "Strong Evidence" in html_res.text

    # OG image returns a valid 1200x630 PNG
    png_res = client.get("/api/feed/fact-share-1/og-image.png", headers=edge_headers)
    assert png_res.status_code == 200
    assert png_res.headers.get("content-type") == "image/png"
    assert png_res.content[:8] == b"\x89PNG\r\n\x1a\n"
    width = int.from_bytes(png_res.content[16:20], "big")
    height = int.from_bytes(png_res.content[20:24], "big")
    assert (width, height) == (1200, 630)

    # GET /api/papers/{paper_id}/facts returns verified primary & supporting facts with roles
    primary_facts_res = client.get("/api/papers/paper-primary/facts", headers=edge_headers)
    assert primary_facts_res.status_code == 200
    primary_payload = primary_facts_res.json()
    assert primary_payload["paper_id"] == "paper-primary"
    assert primary_payload["total"] == 1
    assert primary_payload["items"][0]["fact_id"] == "fact-share-1"
    assert primary_payload["items"][0]["paper_role"] == "primary"

    support_facts_res = client.get("/api/papers/paper-support/facts", headers=edge_headers)
    assert support_facts_res.status_code == 200
    support_payload = support_facts_res.json()
    assert support_payload["total"] == 1
    assert support_payload["items"][0]["fact_id"] == "fact-share-1"
    assert support_payload["items"][0]["paper_role"] == "supporting"

    empty_facts_res = client.get("/api/papers/paper-without-facts/facts", headers=edge_headers)
    assert empty_facts_res.status_code == 200
    assert empty_facts_res.json() == {
        "paper_id": "paper-without-facts",
        "total": 0,
        "items": [],
        "stored_fact_count": None,
    }
    # Only signed-in users may bypass the cache.
    guest_live = client.get("/api/papers/paper-primary/facts?live=true", headers=edge_headers)
    assert guest_live.json()["stored_fact_count"] is None







def test_live_paper_facts_skip_the_feed_cache_and_count_rejected_ones(tmp_path: Path) -> None:
    class SignedIn(CognitoJwtVerifier):
        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            return AuthenticatedUser(user_id="test-reader")

    fact_store = LocalFactStore(tmp_path)
    client = TestClient(
        create_bff_app(
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
            require_auth=True,
            jwt_verifier=SignedIn(region="eu-north-1"),
            agentcore_client=FakeAgentCoreClient(create_local_dynamodb_paper_store(tmp_path)),
            paper_store=create_local_dynamodb_paper_store(tmp_path),
            fact_store=fact_store,
            interest_store=LocalInterestStore(tmp_path),
        ),
        headers={"Authorization": "Bearer valid-jwt"},
    )
    url = "/api/papers/p-new/facts"
    assert client.get(url).json()["total"] == 0  # Fills the feed cache.

    def add(fact_id: str, status: str) -> None:
        fact_store.upsert_fact(
            PaperFact(
                fact_id=fact_id,
                paper_id="p-new",
                paper_title="New paper",
                claim_text=f"Claim {fact_id}",
                verification_status=status,
            )
        )

    add("rejected", "rejected")
    waiting_over = client.get(f"{url}?live=true").json()
    assert (waiting_over["total"], waiting_over["stored_fact_count"]) == (0, 1)
    add("good", "verified")
    live = client.get(f"{url}?live=true").json()
    assert [f["fact_id"] for f in live["items"]] == ["good"] and live["stored_fact_count"] == 2


def test_workspace_lists_only_the_users_papers_and_never_grants_ownership(tmp_path: Path) -> None:
    class ByToken(CognitoJwtVerifier):
        def authenticate(self, authorization: str | None) -> AuthenticatedUser:
            if not authorization:
                raise HTTPException(status_code=401, detail="Unauthorized")
            return AuthenticatedUser(user_id=authorization.removeprefix("Bearer "))

    store = create_local_dynamodb_paper_store(tmp_path)
    doc = parse_paper_bytes(b"# Sleep\n\nPaper body about sleep.", filename="sleep.md")
    doc.metadata.title = "Sleep"
    doc.metadata.added_by_user_ids = ["bob"]
    store.save(doc)
    paper = doc.metadata.paper_id
    fact_store = LocalFactStore(tmp_path)
    for fact_id, status in (("good", "verified"), ("bad", "rejected")):
        fact_store.upsert_fact(
            PaperFact(
                fact_id=fact_id,
                paper_id=paper,
                paper_title="Sleep",
                claim_text="Claim",
                domains=["neuroscience"],
                verification_status=status,
            )
        )
    client = TestClient(
        create_bff_app(
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
            require_auth=True,
            jwt_verifier=ByToken(region="eu-north-1"),
            agentcore_client=FakeAgentCoreClient(store),
            paper_store=store,
            fact_store=fact_store,
            interest_store=LocalInterestStore(tmp_path),
            workspace_store=LocalWorkspaceStore(tmp_path),
        )
    )
    alice, bob = ({"Authorization": f"Bearer {name}"} for name in ("alice", "bob"))
    url = f"/api/workspace/papers/{paper}"

    def shown(headers: dict[str, str]) -> tuple[list[Any], list[str]]:
        data = client.get("/api/workspace", headers=headers).json()
        return (
            [(p["title"], p["topic"], p["added_by_me"]) for p in data["papers"]],
            [f["fact_id"] for f in data["facts"]],
        )

    assert client.get("/api/workspace").status_code == 401
    assert client.post(url).status_code == 401
    assert client.post("/api/workspace/papers/unknown", headers=alice).status_code == 404
    assert shown(bob) == ([("Sleep", "neuroscience", True)], ["good"])
    assert shown(alice) == ([], [])

    assert client.post(url, headers=alice).json() == {"paper_id": paper, "in_my_papers": True}
    assert shown(alice) == ([("Sleep", "neuroscience", False)], ["good"])
    assert client.get("/api/papers", headers=alice).json()[0]["in_my_papers"] is True
    assert client.delete(f"/api/papers/{paper}", headers=alice).status_code == 403

    client.delete(url, headers=alice)
    client.delete(url, headers=bob)
    assert shown(alice) == shown(bob) == ([], [])
    assert store.get(paper) is not None

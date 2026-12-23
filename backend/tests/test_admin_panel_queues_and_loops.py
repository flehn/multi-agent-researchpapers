"""Tests for stealth Admin Panel auth, user promotion/demotion, live SQS queues overview, and Agent Loop analyzer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from conftest import load_bff_create_app
from fastapi import HTTPException
from fastapi.testclient import TestClient
from paper_core.admins import LocalAdminStore
from paper_core.agent_loop import build_trace_agent_loops, describe_tool_lineage
from paper_core.auth import AuthenticatedUser
from paper_core.batch_jobs import BatchIngestionJob, LocalBatchJobStore
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.queues import build_message_queues_overview
from paper_core.traces import ExecutionTraceRecord, LocalTraceStore

create_bff_app = load_bff_create_app()


class _FakeCognitoClient:
    """In-memory stand-in for boto3 cognito-idp client."""

    def __init__(self) -> None:
        self.users: list[dict[str, Any]] = [
            {
                "Username": "admin-uname",
                "UserStatus": "CONFIRMED",
                "Enabled": True,
                "Attributes": [
                    {"Name": "sub", "Value": "user-admin"},
                    {"Name": "email", "Value": "admin@example.com"},
                ],
            },
            {
                "Username": "alice-uname",
                "UserStatus": "CONFIRMED",
                "Enabled": True,
                "Attributes": [
                    {"Name": "sub", "Value": "user-alice"},
                    {"Name": "email", "Value": "alice@example.com"},
                ],
            },
            {
                "Username": "bob-uname",
                "UserStatus": "CONFIRMED",
                "Enabled": True,
                "Attributes": [
                    {"Name": "sub", "Value": "user-bob"},
                    {"Name": "email", "Value": "bob@example.com"},
                ],
            },
        ]
        self.admin_group: set[str] = {"admin-uname"}

    def list_users(self, **_kwargs: Any) -> dict[str, Any]:
        return {"Users": list(self.users)}

    def list_users_in_group(self, **_kwargs: Any) -> dict[str, Any]:
        return {"Users": [u for u in self.users if u["Username"] in self.admin_group]}

    def admin_get_user(self, *, Username: str, **_kwargs: Any) -> dict[str, Any]:
        for u in self.users:
            if u["Username"] == Username:
                return {"Username": Username, "UserAttributes": u["Attributes"]}
        raise RuntimeError("UserNotFoundException")

    def admin_list_groups_for_user(self, *, Username: str, **_kwargs: Any) -> dict[str, Any]:
        if Username in self.admin_group:
            return {"Groups": [{"GroupName": "admin"}]}
        return {"Groups": []}

    def admin_add_user_to_group(self, *, Username: str, **_kwargs: Any) -> dict[str, Any]:
        self.admin_group.add(Username)
        return {}

    def admin_remove_user_from_group(self, *, Username: str, **_kwargs: Any) -> dict[str, Any]:
        self.admin_group.discard(Username)
        return {}


class _FakeSqsClient:
    def get_queue_attributes(self, *, QueueUrl: str, **_kwargs: Any) -> dict[str, Any]:
        if QueueUrl.endswith("-dlq"):
            return {
                "Attributes": {
                    "ApproximateNumberOfMessages": "1",
                    "ApproximateNumberOfMessagesNotVisible": "0",
                    "ApproximateNumberOfMessagesDelayed": "0",
                    "MessageRetentionPeriod": "1209600",
                    "QueueArn": "arn:aws:sqs:eu-north-1:123456789012:paper-qa-prod-ingestion-dlq",
                }
            }
        if QueueUrl.endswith("-reference-crawl-queue"):
            return {
                "Attributes": {
                    "ApproximateNumberOfMessages": "125",
                    "ApproximateNumberOfMessagesNotVisible": "2",
                    "ApproximateNumberOfMessagesDelayed": "14",
                    "VisibilityTimeout": "360",
                    "MessageRetentionPeriod": "1209600",
                    "RedrivePolicy": json.dumps(
                        {
                            "deadLetterTargetArn": "arn:aws:sqs:eu-north-1:123456789012:paper-qa-prod-ingestion-dlq",
                            "maxReceiveCount": 3,
                        }
                    ),
                    "QueueArn": "arn:aws:sqs:eu-north-1:123456789012:paper-qa-prod-reference-crawl-queue",
                }
            }
        return {
            "Attributes": {
                "ApproximateNumberOfMessages": "4",
                "ApproximateNumberOfMessagesNotVisible": "2",
                "ApproximateNumberOfMessagesDelayed": "3",
                "VisibilityTimeout": "360",
                "MessageRetentionPeriod": "345600",
                "RedrivePolicy": json.dumps(
                    {
                        "deadLetterTargetArn": "arn:aws:sqs:eu-north-1:123456789012:paper-qa-prod-ingestion-dlq",
                        "maxReceiveCount": 3,
                    }
                ),
                "QueueArn": "arn:aws:sqs:eu-north-1:123456789012:paper-qa-prod-ingestion-queue",
            }
        }


class _MultiRoleVerifier:
    verifies_cryptographically = True
    user_pool_id = "eu-north-1_TestPool"

    def authenticate(self, authorization: str | None) -> AuthenticatedUser:
        if authorization == "Bearer token-admin":
            return AuthenticatedUser(
                user_id="user-admin",
                email="",  # Simulates Cognito access token (no email claim; resolved via Cognito)
                claims={"sub": "user-admin", "username": "admin-uname", "cognito:groups": ["admin"]},
            )
        if authorization == "Bearer token-alice":
            return AuthenticatedUser(
                user_id="user-alice",
                email="",
                claims={"sub": "user-alice", "username": "alice-uname"},
            )
        if authorization == "Bearer token-bob":
            return AuthenticatedUser(
                user_id="user-bob",
                email="bob@example.com",
                claims={"sub": "user-bob", "username": "bob-uname"},
            )
        raise HTTPException(status_code=401, detail="Unauthorized")


def _sample_multi_iteration_trace() -> ExecutionTraceRecord:
    return ExecutionTraceRecord(
        trace_id="trace-loop-001",
        action="ask",
        status="ok",
        duration_ms=4200,
        session_id="sess-loop-1",
        user_id="user-alice",
        primary_agent="paper_agent",
        agents=["paper_agent", "paper_download_agent", "decision_model"],
        input_summary="Compare FlashAttention-2 and RingAttention memory scaling.",
        output_summary="FlashAttention-2 tiles SRAM on one GPU; RingAttention distributes KV blocks across devices.",
        system_prompt="You are Main Agent, a research paper synthesis specialist.",
        loaded_skills=[{"name": "literature-review", "status": "activated"}],
        notebooks={"comparison": "FA2: O(N) HBM, RingAttention: O(N/P) per device"},
        session_state={
            "agent_state": {
                "ctx_archive": {"fa2_metrics": {"summary": "2x speedup over FA1"}},
                "todos": [{"content": "Compare memory scaling", "status": "completed"}],
            }
        },
        sources=[{"paper_id": "p-fa2", "title": "FlashAttention-2"}],
        events=[
            {
                "timestamp_ms": 10.0,
                "agent_name": "decision_model",
                "layer": "tool",
                "event_name": "QueryRouter",
                "details": {"route": "library_rag", "latency_ms": 140},
            },
            {
                "timestamp_ms": 30.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "BeforeInvocationEvent",
                "details": {"initial_messages": 1, "system_prompt_chars": 58, "sandbox": "AgentCoreSandbox"},
            },
            {
                "timestamp_ms": 40.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "MessageAddedEvent",
                "details": {
                    "role": "user",
                    "blocks": ["text"],
                    "content_preview": "Compare FlashAttention-2 and RingAttention memory scaling.",
                },
            },
            {
                "timestamp_ms": 50.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "ContextBudgetInjected",
                "details": {
                    "turn": 1,
                    "max_turns": 8,
                    "tokens_used": 4200,
                    "context_window_limit": 128000,
                    "utilization_pct": 3.3,
                    "remaining_tokens": 123800,
                    "message_count": 1,
                },
            },
            {
                "timestamp_ms": 60.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.Start",
                "details": {
                    "cycle": 1,
                    "model_id": "meta/muse-ember-1.1",
                    "message_count": 1,
                    "tool_count": 5,
                    "available_tools": ["search_papers", "read_paper", "acquire_paper", "python_repl", "present_answer"],
                    "system_prompt_chars": 58,
                    "tokens_used": 4200,
                    "context_window_limit": 128000,
                    "utilization_pct": 3.3,
                    "messages_preview": [
                        {"role": "user", "blocks": ["text"], "chars": 58, "preview": "Compare FlashAttention-2 and RingAttention"}
                    ],
                    "ctx_snapshot": {"todos": [{"content": "Compare memory scaling", "status": "in_progress"}]},
                    "working_memory_snapshot": {"latest_context_budget": {"author": "context_budget_injector", "preview": "4200/128000"}},
                },
            },
            {
                "timestamp_ms": 1100.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.End",
                "details": {"cycle": 1, "duration_ms": 1040.0},
            },
            {
                "timestamp_ms": 1110.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterModelCallEvent",
                "details": {
                    "cycle": 1,
                    "stop_reason": "tool_use",
                    "has_exception": False,
                    "has_thinking": False,
                    "output_text_preview": "I will search the library for FlashAttention-2.",
                    "tool_uses": [{"tool_use_id": "call_1", "name": "search_papers", "input": {"query": "FlashAttention-2"}}],
                },
            },
            {
                "timestamp_ms": 1120.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "BeforeToolCallEvent",
                "details": {
                    "cycle": 1,
                    "tool_name": "search_papers",
                    "tool_use_id": "call_1",
                    "tool_input": {"query": "FlashAttention-2"},
                },
            },
            {
                "timestamp_ms": 1520.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterToolCallEvent",
                "details": {
                    "cycle": 1,
                    "tool_name": "search_papers",
                    "tool_use_id": "call_1",
                    "status": "success",
                    "duration_s": 0.4,
                    "result_preview": "Found 3 matching chunks from FlashAttention-2.",
                },
            },
            {
                "timestamp_ms": 1530.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterToolsEvent",
                "details": {"end_turn": False},
            },
            {
                "timestamp_ms": 1600.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "ContextBudgetInjected",
                "details": {
                    "turn": 2,
                    "max_turns": 8,
                    "tokens_used": 9800,
                    "context_window_limit": 128000,
                    "utilization_pct": 7.7,
                    "remaining_tokens": 118200,
                    "message_count": 3,
                },
            },
            {
                "timestamp_ms": 1610.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.Start",
                "details": {
                    "cycle": 2,
                    "model_id": "meta/muse-ember-1.1",
                    "message_count": 3,
                    "tool_count": 5,
                    "available_tools": ["search_papers", "read_paper", "acquire_paper", "python_repl", "present_answer"],
                    "tokens_used": 9800,
                    "context_window_limit": 128000,
                    "utilization_pct": 7.7,
                },
            },
            {
                "timestamp_ms": 2800.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.End",
                "details": {"cycle": 2, "duration_ms": 1190.0},
            },
            {
                "timestamp_ms": 2810.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterModelCallEvent",
                "details": {
                    "cycle": 2,
                    "stop_reason": "end_turn",
                    "has_exception": False,
                    "output_text_preview": "FlashAttention-2 tiles SRAM on one GPU.",
                },
            },
            {
                "timestamp_ms": 2820.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterInvocationEvent",
                "details": {"stop_reason": "end_turn"},
            },
        ],
    )


def test_admin_stealth_and_user_promotion_flow(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-ingestion-queue")
    monkeypatch.setenv("INGESTION_DLQ_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-ingestion-dlq")
    monkeypatch.setenv("REFERENCE_CRAWL_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-reference-crawl-queue")
    monkeypatch.setenv("ENVIRONMENT", "prod")

    store = create_local_dynamodb_paper_store(tmp_path / "papers")
    trace_store = LocalTraceStore(tmp_path / "traces")
    trace_store.save(_sample_multi_iteration_trace())
    job_store = LocalBatchJobStore(tmp_path / "jobs")
    job_store.create_job(
        BatchIngestionJob(
            job_id="job-q-1",
            job_type="reference_crawl",
            user_id="user-alice",
            seed_paper_title="FlashAttention-2",
            total_items=12,
            queued_count=4,
            processing_count=2,
            saved_count=6,
            failed_count=0,
            status="running",
        )
    )
    fake_cognito = _FakeCognitoClient()
    admin_store = LocalAdminStore(tmp_path / "admins")

    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=True,
        jwt_verifier=_MultiRoleVerifier(),  # type: ignore[arg-type]
        agentcore_client=type("R", (), {"invoke_agent_runtime": lambda self, **kw: {"response": b"{}"}})(),
        paper_store=store,
        trace_store=trace_store,
        batch_job_store=job_store,
        admin_store=admin_store,
        cognito_client=fake_cognito,
        sqs_client=_FakeSqsClient(),
    )
    client = TestClient(app)

    admin_h = {"Authorization": "Bearer token-admin"}
    alice_h = {"Authorization": "Bearer token-alice"}

    # 1. Stealth /api/account/me: normal user sees NO capabilities / admin keys at all
    alice_me = client.get("/api/account/me", headers=alice_h)
    assert alice_me.status_code == 200
    alice_body = alice_me.json()
    assert alice_body == {"user_id": "user-alice", "email": "alice@example.com"}
    assert "capabilities" not in alice_body and "admin" not in alice_me.text.lower()

    # Admin receives admin_console capability
    admin_me = client.get("/api/account/me", headers=admin_h)
    assert admin_me.status_code == 200
    assert admin_me.json()["capabilities"] == ["admin_console"]

    # 2. Non-admin gets stealth 404 on ALL admin/observability/eval/queue/loop routes
    for path in (
        "/api/admin/users",
        "/api/admin/queues",
        "/api/admin/traces/trace-loop-001/loop",
        "/api/traces",
        "/api/traces/trace-loop-001",
        "/api/agents",
        "/api/rag-evals/overview",
        "/api/config",
        "/api/observability/config",
    ):
        assert client.get(path, headers=alice_h).status_code == 404, f"{path} should return 404 to non-admin"

    # 3. Admin lists directory from Cognito and promotes Alice -> immediate effect!
    users_res = client.get("/api/admin/users", headers=admin_h)
    assert users_res.status_code == 200
    by_id = {u["user_id"]: u for u in users_res.json()}
    assert by_id["user-admin"]["is_admin"] is True
    assert by_id["user-alice"]["is_admin"] is False
    assert by_id["user-bob"]["is_admin"] is False

    promoted = client.post("/api/admin/users/user-alice/promote", headers=admin_h)
    assert promoted.status_code == 200
    assert promoted.json()["is_admin"] is True
    assert "alice-uname" in fake_cognito.admin_group

    # Alice immediately has admin_console capability and access to admin APIs without re-login!
    assert client.get("/api/account/me", headers=alice_h).json()["capabilities"] == ["admin_console"]
    assert client.get("/api/admin/queues", headers=alice_h).status_code == 200

    # Admin cannot self-demote
    assert client.post("/api/admin/users/user-admin/demote", headers=admin_h).status_code == 400

    # Admin can demote Alice -> immediately loses access back to stealth 404
    demoted = client.post("/api/admin/users/user-alice/demote", headers=admin_h)
    assert demoted.status_code == 200 and demoted.json()["revoked"] is True
    assert "alice-uname" not in fake_cognito.admin_group
    assert "capabilities" not in client.get("/api/account/me", headers=alice_h).json()
    assert client.get("/api/admin/queues", headers=alice_h).status_code == 404

    # 4. Pre-grant by email works cleanly
    pre = client.post(
        "/api/admin/users/grant-by-email",
        headers=admin_h,
        json={"email": "newlead@example.com"},
    )
    assert pre.status_code == 200 and pre.json()["is_admin"] is True

    # 5. Live SQS queues overview returns real attributes, event schemas, SNS/EventBridge audit, and jobs
    q_resp = client.get("/api/admin/queues", headers=admin_h)
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["async_mode"] == "sqs_lambda"
    queues_by_id = {q["queue_id"]: q for q in q_data["queues"]}
    assert queues_by_id["ingestion_queue"]["live_metrics"]["messages_visible"] == 4
    assert queues_by_id["ingestion_queue"]["live_metrics"]["messages_in_flight"] == 2
    assert queues_by_id["ingestion_queue"]["live_metrics"]["messages_delayed"] == 3
    assert queues_by_id["reference_crawl_queue"]["status"] == "active"
    assert queues_by_id["reference_crawl_queue"]["live_metrics"]["messages_visible"] == 125
    assert queues_by_id["reference_crawl_queue"]["live_metrics"]["messages_in_flight"] == 2
    assert queues_by_id["reference_crawl_queue"]["live_metrics"]["retention_period_s"] == 1209600
    assert queues_by_id["ingestion_dlq"]["live_metrics"]["messages_visible"] == 1
    assert {ev["task_type"] for ev in queues_by_id["ingestion_queue"]["event_types"]} == {
        "acquire_paper",
        "merge_papers",
        "extract_facts",
        "cross_paper_synthesis",
        "challenge_facts",
    }
    assert {ev["task_type"] for ev in queues_by_id["reference_crawl_queue"]["event_types"]} == {
        "crawl_references",
        "acquire_paper",
    }
    assert queues_by_id["sns_topics"]["status"] == "not_provisioned"
    assert len(q_data["timeout_chain"]) == 4
    assert len(q_data["recent_jobs"]) == 1

    # 6. Agent Loop endpoint returns per-agent cycles, context deltas, ctx, memory options, and tool lineage
    loop_resp = client.get("/api/admin/traces/trace-loop-001/loop", headers=admin_h)
    assert loop_resp.status_code == 200
    loop_json = loop_resp.json()
    agents_by_id = {a["agent_id"]: a for a in loop_json["agents"]}
    assert "paper_agent" in agents_by_id and "decision_model" in agents_by_id
    pa = agents_by_id["paper_agent"]
    assert len(pa["iterations"]) == 2
    c1, c2 = pa["iterations"]
    assert c1["context_size"]["tokens_used"] == 4200
    assert c2["context_size"]["tokens_used"] == 9800
    assert c2["context_size"]["delta_tokens"] == 5600
    assert c1["has_tool_use"] is True
    assert c1["loop_decision"] == "continue_loop"
    assert c2["loop_decision"] == "final_answer"
    assert len(c1["tools_called"]) == 1
    assert "Qdrant" in c1["tools_called"][0]["execution_location"]
    assert len(c1["tools_called"][0]["response_storage"]) >= 2
    mem_ids = {m["memory_id"] for m in pa["memory_options"]}
    assert {"active_context_window", "shared_working_memory", "ctx_archive", "notebooks", "long_term_dynamodb"} <= mem_ids


def test_agent_loop_analyzer_and_queues_local_fallback() -> None:
    lineage_py = describe_tool_lineage("python_repl", sandbox_name="AgentCoreCodeInterpreterSandbox")
    assert lineage_py.execution_category == "sandbox_code_interpreter"
    assert "AgentCoreCodeInterpreterSandbox" in lineage_py.execution_location

    lineage_sub = describe_tool_lineage("acquire_paper")
    assert lineage_sub.execution_category == "subagent_isolated_loop"

    loops = build_trace_agent_loops(_sample_multi_iteration_trace())
    assert loops.primary_agent == "paper_agent"

    local_queues = build_message_queues_overview(
        environment="dev",
        aws_region="eu-north-1",
        ingestion_queue_url="",
    )
    assert local_queues.async_mode == "local_background_tasks"
    assert any(q.queue_id == "ingestion_queue" and q.status == "local_fallback" for q in local_queues.queues)

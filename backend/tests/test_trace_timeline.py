"""Tests for unified End-to-End Timeline (Trace + CloudWatch Logs) and BFF timeline endpoint."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from paper_core.store import LocalPaperStore
from paper_core.timeline import build_trace_timeline
from paper_core.traces import ExecutionTraceRecord, LocalTraceStore

BFF_MAIN_PATH = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
_spec = importlib.util.spec_from_file_location("bff_main_timeline", BFF_MAIN_PATH)
assert _spec is not None and _spec.loader is not None
_bff_mod = importlib.util.module_from_spec(_spec)
sys.modules["bff_main_timeline"] = _bff_mod
_spec.loader.exec_module(_bff_mod)
create_bff_app = _bff_mod.create_app


class _FakeLogsClient:
    def __init__(self, events_by_group: dict[str, list[dict[str, Any]]]) -> None:
        self._events_by_group = events_by_group

    def describe_log_groups(self, **kwargs: Any) -> dict[str, Any]:
        prefix = kwargs.get("logGroupNamePrefix", "")
        return {
            "logGroups": [
                {"logGroupName": name}
                for name in self._events_by_group
                if name.startswith(prefix)
            ]
        }

    def filter_log_events(self, **kwargs: Any) -> dict[str, Any]:
        lg = kwargs["logGroupName"]
        return {"events": list(self._events_by_group.get(lg, []))}


def _sample_trace() -> ExecutionTraceRecord:
    return ExecutionTraceRecord(
        trace_id="c2cc4696029a",
        action="ingest_upload",
        status="ok",
        started_at_ms=1_797_014_037_909,
        duration_ms=35_815,
        input_summary="poster.png",
        output_summary="Saved paper",
        events=[
            {
                "timestamp_ms": 6024.5,
                "agent_name": "decision_model",
                "layer": "middleware",
                "event_name": "IngestionGate",
                "details": {
                    "verdict": "allow",
                    "is_research_paper_prob": 0.96,
                    "is_paywalled_prob": 0.07,
                    "prompt_injection_prob": 0.02,
                    "latency_ms": 3166,
                    "model_id": "gemini-decision-1",
                },
            },
            {
                "timestamp_ms": 6534.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.Start",
                "details": {"tool_count": 5, "system_prompt_chars": 7474},
            },
            {
                "timestamp_ms": 20306.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.End",
                "details": {"duration_ms": 13771.9},
            },
            {
                "timestamp_ms": 31369.9,
                "agent_name": "paper_agent",
                "layer": "tool",
                "event_name": "save_paper",
                "details": {"paper_id": "6b3053ce77ae", "visual_assets": 1, "warnings": 1},
            },
            {
                "timestamp_ms": 35808.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterInvocationEvent",
                "details": {"stop_reason": "end_turn"},
            },
        ],
    )


def test_build_trace_timeline_merges_cloudwatch_and_groups_tracebacks() -> None:
    trace = _sample_trace()
    base = trace.started_at_ms
    fake_logs = _FakeLogsClient(
        {
            "/aws/ecs/paper-qa-prod-bff": [
                {"timestamp": base - 5000, "message": 'INFO:     10.0.0.90:1234 - "GET /ping HTTP/1.1" 200 OK'},
                {"timestamp": base - 5000, "message": 'INFO:     10.0.0.90:30196 - "POST /api/papers/ingest-staged/stream HTTP/1.1" 200 OK'},
                {"timestamp": base + 25800, "message": "INFO:     Shutting down"},
            ],
            "/aws/bedrock-agentcore/runtimes/paper_qa_prod_runtime-abc-DEFAULT": [
                {"timestamp": base + 30800, "message": "Multimodal profile embedding failed; falling back to text-only embedding."},
                {"timestamp": base + 30800, "message": "Traceback (most recent call last):"},
                {"timestamp": base + 30800, "message": '  File "/app/embedder.py", line 501, in _post_json'},
                {"timestamp": base + 30800, "message": "StorageError: HTTP 503: content safety screening is temporarily unavailable"},
            ],
        }
    )

    resp = build_trace_timeline(
        trace,
        logs_client=fake_logs,
        bff_log_group="/aws/ecs/paper-qa-prod-bff",
        agentcore_log_group_prefix="/aws/bedrock-agentcore/runtimes/",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper_qa_prod_runtime-abc",
    )

    assert resp.cloudwatch_enabled is True
    assert len(resp.cloudwatch_log_groups) == 2
    # Ping healthchecks should be filtered out
    assert not any("/ping" in e.event for e in resp.entries)
    # Chronological ordering: pre-trace BFF call comes first (negative offset)
    assert resp.entries[0].source == "BFF ECS"
    assert resp.entries[0].offset_ms == -5000
    # Shutdown warning and grouped traceback warning are surfaced
    assert any(e.source == "BFF ECS" and e.level == "warn" and "Shutting down" in e.event for e in resp.entries)
    fb_entries = [e for e in resp.entries if "StorageError: HTTP 503" in e.event]
    assert len(fb_entries) == 1
    assert fb_entries[0].details is not None and "Traceback" in fb_entries[0].details


def test_bff_timeline_endpoint_returns_merged_entries(tmp_path: Path, monkeypatch: Any) -> None:
    trace_store = LocalTraceStore(tmp_path)
    trace = _sample_trace()
    trace_store.save(trace)
    paper_store = LocalPaperStore(tmp_path)
    monkeypatch.setenv("BFF_LOG_GROUP_NAME", "/aws/ecs/paper-qa-dev-bff")
    monkeypatch.delenv("AGENTCORE_LOG_GROUP_PREFIX", raising=False)

    fake_logs = _FakeLogsClient(
        {
            "/aws/ecs/paper-qa-dev-bff": [
                {
                    "timestamp": trace.started_at_ms - 2000,
                    "message": 'INFO:     10.0.0.1:4444 - "POST /api/papers/upload-url HTTP/1.1" 200 OK',
                }
            ]
        }
    )
    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper_qa_dev_runtime-abc",
        require_auth=False,
        paper_store=paper_store,
        trace_store=trace_store,
        logs_client=fake_logs,
    )
    client = TestClient(app)

    r = client.get(f"/api/traces/{trace.trace_id}/timeline")
    assert r.status_code == 200
    body = r.json()
    assert body["trace_id"] == trace.trace_id
    assert body["cloudwatch_enabled"] is True
    assert any(e["source"] == "BFF ECS" and "upload-url" in e["event"] for e in body["entries"])
    assert any(e["source"] == "Decision 1" for e in body["entries"])

    r404 = client.get("/api/traces/nonexistent/timeline")
    assert r404.status_code == 404

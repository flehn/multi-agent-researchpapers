"""Execution trace persistence for agent runs, tool events, metrics, and error messages."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import boto3
from boto3.dynamodb.conditions import Key
from pydantic import BaseModel, Field

from paper_core.agents_catalog import canonicalize_agent_name, extract_agents_from_trace_fields


class ExecutionTraceRecord(BaseModel):
    """Complete trace of a single agent action (ask, ingest_link, ingest_upload, backfill_facts, cross_paper_synthesis, crawl_references, generate_image)."""

    trace_id: str
    action: Literal[
        "ask",
        "ingest_link",
        "ingest_upload",
        "backfill_facts",
        "cross_paper_synthesis",
        "crawl_references",
        "generate_image",
    ]
    status: Literal["ok", "rejected", "paywalled", "error"]
    started_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    duration_ms: int = 0
    session_id: str = ""
    user_id: str = "anonymous"
    primary_agent: str = ""
    agents: list[str] = Field(default_factory=list)
    input_summary: str = ""
    output_summary: str = ""
    error: str | None = None
    system_prompt: str = ""
    loaded_skills: list[dict[str, Any]] = Field(default_factory=list)
    thinking_steps: list[dict[str, Any]] = Field(default_factory=list)
    notebooks: dict[str, str] = Field(default_factory=dict)
    session_state: dict[str, Any] = Field(default_factory=dict)
    stash: dict[str, Any] = Field(default_factory=dict)
    sources: list[dict[str, Any]] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)

    def resolved_agents(self) -> tuple[str, list[str]]:
        """Return ``(primary_agent, participating_agents)`` including legacy traces."""
        return extract_agents_from_trace_fields(
            action=self.action,
            primary_agent=self.primary_agent,
            agents=self.agents,
            events=self.events,
            thinking_steps=self.thinking_steps,
            metrics=self.metrics,
        )

    def matches_agent(self, agent_filter: str) -> bool:
        """Return True if the canonicalized agent_filter participated in this trace."""
        wanted = canonicalize_agent_name(agent_filter)
        if not wanted:
            return True
        primary, participating = self.resolved_agents()
        return wanted == primary or wanted in participating


class TraceStore(ABC):
    """Persistence contract for agent execution traces."""

    @abstractmethod
    def save(self, record: ExecutionTraceRecord) -> ExecutionTraceRecord:
        raise NotImplementedError

    @abstractmethod
    def list_traces(self, limit: int = 50) -> list[ExecutionTraceRecord]:
        raise NotImplementedError

    @abstractmethod
    def get(self, trace_id: str) -> ExecutionTraceRecord | None:
        raise NotImplementedError


class LocalTraceStore(TraceStore):
    """Filesystem-backed TraceStore for local development and tests."""

    def __init__(self, data_dir: str | Path) -> None:
        self._dir = Path(data_dir) / "traces"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, trace_id: str) -> Path:
        safe = "".join(ch for ch in trace_id if ch.isalnum() or ch in ("-", "_"))
        return self._dir / f"{safe}.json"

    def save(self, record: ExecutionTraceRecord) -> ExecutionTraceRecord:
        with self._lock:
            self._path(record.trace_id).write_text(record.model_dump_json(indent=2), encoding="utf-8")
            return record

    def list_traces(self, limit: int = 50) -> list[ExecutionTraceRecord]:
        with self._lock:
            items: list[ExecutionTraceRecord] = []
            for path in self._dir.glob("*.json"):
                items.append(ExecutionTraceRecord.model_validate_json(path.read_text(encoding="utf-8")))
            items.sort(key=lambda r: r.started_at_ms, reverse=True)
            return items[:limit]

    def get(self, trace_id: str) -> ExecutionTraceRecord | None:
        with self._lock:
            path = self._path(trace_id)
            if not path.exists():
                return None
            return ExecutionTraceRecord.model_validate_json(path.read_text(encoding="utf-8"))


class DynamoDBTraceStore(TraceStore):
    """DynamoDB-backed TraceStore reusing the single-table GSI1 and TTL."""

    def __init__(
        self,
        *,
        table_name: str,
        region_name: str = "us-east-1",
        ttl_days: int = 14,
        dynamodb_resource: Any | None = None,
    ) -> None:
        self._ddb = dynamodb_resource or boto3.resource("dynamodb", region_name=region_name)
        self._table = self._ddb.Table(table_name)
        self._ttl_days = ttl_days

    def save(self, record: ExecutionTraceRecord) -> ExecutionTraceRecord:
        # Cap serialized payload size safely well below DynamoDB's 400 KB limit
        trimmed_thinking = [
            {
                **step,
                "text": str(step.get("text", ""))[:8000],
            }
            for step in record.thinking_steps[:50]
        ]
        trimmed_skills = [
            {
                **skill,
                "instructions": str(skill.get("instructions", ""))[:4000],
            }
            for skill in record.loaded_skills[:50]
        ]
        trimmed_notebooks = {
            str(k)[:120]: str(v)[:16000] for k, v in list(record.notebooks.items())[:20]
        }
        trimmed = record.model_copy(
            update={
                "events": record.events[:200],
                "output_summary": record.output_summary[:4000],
                "input_summary": record.input_summary[:2000],
                "system_prompt": record.system_prompt[:24000],
                "loaded_skills": trimmed_skills,
                "thinking_steps": trimmed_thinking,
                "notebooks": trimmed_notebooks,
            }
        )
        expires_at = int(time.time()) + self._ttl_days * 86400
        self._table.put_item(
            Item={
                "PK": f"TRACE#{trimmed.trace_id}",
                "SK": "META",
                "GSI1PK": "TRACES",
                "GSI1SK": f"TS#{trimmed.started_at_ms:013d}#{trimmed.trace_id}",
                "trace_id": trimmed.trace_id,
                "expires_at": expires_at,
                "trace_json": trimmed.model_dump_json(),
            }
        )
        return trimmed

    def list_traces(self, limit: int = 50) -> list[ExecutionTraceRecord]:
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq("TRACES"),
            ScanIndexForward=False,
            Limit=max(1, min(limit, 100)),
        )
        results: list[ExecutionTraceRecord] = []
        for item in resp.get("Items", []):
            raw = item.get("trace_json")
            if raw:
                results.append(ExecutionTraceRecord.model_validate_json(raw))
        return results

    def get(self, trace_id: str) -> ExecutionTraceRecord | None:
        item = self._table.get_item(Key={"PK": f"TRACE#{trace_id}", "SK": "META"}).get("Item")
        if not item or "trace_json" not in item:
            return None
        return ExecutionTraceRecord.model_validate_json(item["trace_json"])

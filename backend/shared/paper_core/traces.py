"""Execution trace persistence for agent runs, tool events, metrics, and error messages."""

from __future__ import annotations

import json
import logging
import threading
import time
import zlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import boto3
from boto3.dynamodb.conditions import Key
from pydantic import BaseModel, Field

from paper_core.agents_catalog import canonicalize_agent_name, extract_agents_from_trace_fields

logger = logging.getLogger(__name__)

# Safely below DynamoDB's 400 KB per-item limit (leaves room for PK/SK/GSI attributes).
MAX_TRACE_JSON_BYTES = 340_000
MAX_LIST_TRACES_SCAN_ITEMS = 1_200
MAX_LIST_TRACES_PAGES = 15

# Traces are written on every request. A single constant GSI1 partition key caps write
# throughput at one DynamoDB partition, so writes are spread over TRACE_GSI_SHARDS keys
# (TRACES#0..N-1) and readers merge the shards. The Rust BFF must use the same scheme
# (backend/bff-rs/src/ddb_storage.rs::list_traces).
TRACE_GSI_SHARDS = 4
# Items written before sharding (TTL 14 days) still live under the bare key.
LEGACY_TRACE_GSI_PK = "TRACES"


def trace_gsi_shard_pk(trace_id: str) -> str:
    """Deterministic shard key for a trace (stable across processes, unlike hash())."""
    shard = zlib.crc32(trace_id.encode("utf-8")) % TRACE_GSI_SHARDS
    return f"TRACES#{shard}"


def trace_gsi_read_pks() -> list[str]:
    return [f"TRACES#{i}" for i in range(TRACE_GSI_SHARDS)] + [LEGACY_TRACE_GSI_PK]


def _cap_json_structure(value: Any, *, max_bytes: int) -> Any:
    """Cap an arbitrary JSON-serializable dict/list so its encoded UTF-8 size stays under ``max_bytes``."""
    try:
        encoded = json.dumps(value, default=str).encode("utf-8")
    except Exception:
        return {}
    if len(encoded) <= max_bytes:
        return value
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        used = 2
        for k, v in value.items():
            try:
                piece = json.dumps({str(k): v}, default=str).encode("utf-8")
            except Exception:
                continue
            if used + len(piece) <= max_bytes:
                out[str(k)] = v
                used += len(piece)
            elif len(out) == 0:
                out[str(k)] = str(v)[: max(128, max_bytes - 128)] + "..."
                break
            else:
                out["_truncated"] = True
                break
        return out
    if isinstance(value, list):
        out_list: list[Any] = []
        used = 2
        for item in value:
            try:
                piece = json.dumps(item, default=str).encode("utf-8")
            except Exception:
                continue
            if used + len(piece) + 1 <= max_bytes:
                out_list.append(item)
                used += len(piece) + 1
            else:
                break
        return out_list
    return str(value)[:max_bytes]


class ExecutionTraceRecord(BaseModel):
    """Complete trace of a single agent action (ask, ingest_link, ingest_upload, extract_facts, backfill_facts, cross_paper_synthesis, crawl_references, generate_image)."""

    trace_id: str
    action: Literal[
        "ask",
        "ingest_link",
        "ingest_upload",
        "extract_facts",
        "backfill_facts",
        "cross_paper_synthesis",
        "challenge_facts",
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

    def matches_filters(
        self,
        *,
        action: str | None = None,
        agent: str | None = None,
        status: str | None = None,
        job_id: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Return True if this trace matches all non-empty filter criteria."""
        if action and action.strip() and action.strip().lower() != "all":
            raw_actions = [a.strip().lower() for a in action.split(",") if a.strip()]
            allowed: set[str] = set()
            for a in raw_actions:
                if a == "ingestion":
                    allowed.update({"ingest_link", "ingest_upload"})
                else:
                    allowed.add(a)
            if self.action.lower() not in allowed:
                return False

        if (
            agent
            and agent.strip()
            and agent.strip().lower() != "all"
            and not self.matches_agent(agent.strip())
        ):
            return False

        if (
            status
            and status.strip()
            and status.strip().lower() != "all"
            and self.status.lower() != status.strip().lower()
        ):
            return False

        if job_id and job_id.strip():
            target_job = job_id.strip()
            metric_job = str((self.metrics or {}).get("job_id") or "").strip()
            if (
                metric_job != target_job
                and target_job not in (self.session_id or "")
                and target_job not in (self.input_summary or "")
            ):
                return False

        return not (user_id and user_id.strip() and (self.user_id or "") != user_id.strip())


def trim_trace_for_dynamodb(record: ExecutionTraceRecord) -> ExecutionTraceRecord:
    """Cap serialized trace fields so DynamoDB ``put_item`` stays safely under 350 KB."""
    trimmed_thinking = [
        {
            **step,
            "text": str(step.get("text", ""))[:6000],
        }
        for step in record.thinking_steps[:40]
    ]
    trimmed_skills = [
        {
            **skill,
            "instructions": str(skill.get("instructions", ""))[:3000],
        }
        for skill in record.loaded_skills[:30]
    ]
    trimmed_notebooks = {
        str(k)[:120]: str(v)[:12000] for k, v in list(record.notebooks.items())[:15]
    }
    trimmed_stash = _cap_json_structure(record.stash, max_bytes=32_000)
    trimmed_session_state = _cap_json_structure(record.session_state, max_bytes=24_000)
    trimmed_sources = _cap_json_structure(record.sources[:40], max_bytes=24_000)
    trimmed_events = _cap_json_structure(record.events[:200], max_bytes=120_000)

    trimmed = record.model_copy(
        update={
            "events": trimmed_events if isinstance(trimmed_events, list) else record.events[:100],
            "output_summary": record.output_summary[:4000],
            "input_summary": record.input_summary[:2000],
            "system_prompt": record.system_prompt[:20000],
            "loaded_skills": trimmed_skills,
            "thinking_steps": trimmed_thinking,
            "notebooks": trimmed_notebooks,
            "stash": trimmed_stash if isinstance(trimmed_stash, dict) else {},
            "session_state": (
                trimmed_session_state if isinstance(trimmed_session_state, dict) else {}
            ),
            "sources": trimmed_sources if isinstance(trimmed_sources, list) else [],
        }
    )

    payload_bytes = len(trimmed.model_dump_json().encode("utf-8"))
    if payload_bytes <= MAX_TRACE_JSON_BYTES:
        return trimmed

    # Progressive fallback trimming if metrics/events/prompt still exceed 340 KB.
    logger.warning(
        "trace_payload_trimmed trace_id=%s bytes=%d limit=%d",
        record.trace_id,
        payload_bytes,
        MAX_TRACE_JSON_BYTES,
    )
    trimmed = trimmed.model_copy(
        update={
            "system_prompt": trimmed.system_prompt[:6000],
            "thinking_steps": [
                {**s, "text": str(s.get("text", ""))[:1500]} for s in trimmed.thinking_steps[:20]
            ],
            "stash": _cap_json_structure(trimmed.stash, max_bytes=8_000),
            "session_state": _cap_json_structure(trimmed.session_state, max_bytes=8_000),
            "sources": _cap_json_structure(trimmed.sources, max_bytes=8_000),
            "events": _cap_json_structure(trimmed.events[:120], max_bytes=80_000),
            "notebooks": {k: v[:2000] for k, v in list(trimmed.notebooks.items())[:5]},
        }
    )
    if len(trimmed.model_dump_json().encode("utf-8")) > MAX_TRACE_JSON_BYTES:
        trimmed = trimmed.model_copy(
            update={
                "system_prompt": trimmed.system_prompt[:2000],
                "loaded_skills": [],
                "thinking_steps": trimmed.thinking_steps[:10],
                "stash": {"_truncated": True},
                "session_state": {},
                "events": trimmed.events[:60],
                "metrics": _cap_json_structure(trimmed.metrics, max_bytes=32_000),
            }
        )
    return trimmed


class TraceStore(ABC):
    """Persistence contract for agent execution traces."""

    @abstractmethod
    def save(self, record: ExecutionTraceRecord) -> ExecutionTraceRecord:
        raise NotImplementedError

    @abstractmethod
    def list_traces(
        self,
        limit: int = 50,
        *,
        action: str | None = None,
        agent: str | None = None,
        status: str | None = None,
        job_id: str | None = None,
        user_id: str | None = None,
    ) -> list[ExecutionTraceRecord]:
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

    def list_traces(
        self,
        limit: int = 50,
        *,
        action: str | None = None,
        agent: str | None = None,
        status: str | None = None,
        job_id: str | None = None,
        user_id: str | None = None,
    ) -> list[ExecutionTraceRecord]:
        with self._lock:
            items: list[ExecutionTraceRecord] = []
            for path in self._dir.glob("*.json"):
                try:
                    rec = ExecutionTraceRecord.model_validate_json(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if rec.matches_filters(
                    action=action,
                    agent=agent,
                    status=status,
                    job_id=job_id,
                    user_id=user_id,
                ):
                    items.append(rec)
            items.sort(key=lambda r: r.started_at_ms, reverse=True)
            return items[: max(1, limit)]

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
        trimmed = trim_trace_for_dynamodb(record)
        expires_at = int(time.time()) + self._ttl_days * 86400
        self._table.put_item(
            Item={
                "PK": f"TRACE#{trimmed.trace_id}",
                "SK": "META",
                "GSI1PK": trace_gsi_shard_pk(trimmed.trace_id),
                "GSI1SK": f"TS#{trimmed.started_at_ms:013d}#{trimmed.trace_id}",
                "trace_id": trimmed.trace_id,
                "action": trimmed.action,
                "status": trimmed.status,
                "user_id": trimmed.user_id,
                "job_id": str((trimmed.metrics or {}).get("job_id") or ""),
                "expires_at": expires_at,
                "trace_json": trimmed.model_dump_json(),
            }
        )
        return trimmed

    def list_traces(
        self,
        limit: int = 50,
        *,
        action: str | None = None,
        agent: str | None = None,
        status: str | None = None,
        job_id: str | None = None,
        user_id: str | None = None,
    ) -> list[ExecutionTraceRecord]:
        target_limit = max(1, min(limit, 100))
        has_filters = any(
            v and v.strip() and v.strip().lower() != "all"
            for v in (action, agent, status, job_id, user_id)
        )
        page_limit = 100 if has_filters else target_limit
        partitions = trace_gsi_read_pks()
        # Keep the total read budget the same as before sharding.
        max_scan = max(page_limit, MAX_LIST_TRACES_SCAN_ITEMS // len(partitions))
        max_pages = max(2, MAX_LIST_TRACES_PAGES // len(partitions))

        merged: list[tuple[str, ExecutionTraceRecord]] = []
        for gsi_pk in partitions:
            merged.extend(
                self._query_partition(
                    gsi_pk,
                    target_limit=target_limit,
                    page_limit=page_limit,
                    max_scan=max_scan,
                    max_pages=max_pages,
                    action=action,
                    agent=agent,
                    status=status,
                    job_id=job_id,
                    user_id=user_id,
                )
            )
        merged.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in merged[:target_limit]]

    def _query_partition(
        self,
        gsi_pk: str,
        *,
        target_limit: int,
        page_limit: int,
        max_scan: int,
        max_pages: int,
        action: str | None,
        agent: str | None,
        status: str | None,
        job_id: str | None,
        user_id: str | None,
    ) -> list[tuple[str, ExecutionTraceRecord]]:
        """Newest-first matches from one GSI1 partition, as (GSI1SK, record) pairs."""
        results: list[tuple[str, ExecutionTraceRecord]] = []
        last_key = None
        scanned = 0
        pages = 0
        while len(results) < target_limit and scanned < max_scan and pages < max_pages:
            query_kwargs: dict[str, Any] = {
                "IndexName": "GSI1",
                "KeyConditionExpression": Key("GSI1PK").eq(gsi_pk),
                "ScanIndexForward": False,
                "Limit": page_limit,
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key

            resp = self._table.query(**query_kwargs)
            pages += 1
            items = resp.get("Items", [])
            scanned += len(items)

            for item in items:
                raw = item.get("trace_json")
                if not raw:
                    continue
                try:
                    rec = ExecutionTraceRecord.model_validate_json(raw)
                except Exception:
                    continue
                if rec.matches_filters(
                    action=action,
                    agent=agent,
                    status=status,
                    job_id=job_id,
                    user_id=user_id,
                ):
                    results.append((str(item.get("GSI1SK") or ""), rec))
                    if len(results) >= target_limit:
                        break

            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return results

    def get(self, trace_id: str) -> ExecutionTraceRecord | None:
        item = self._table.get_item(Key={"PK": f"TRACE#{trace_id}", "SK": "META"}).get("Item")
        if not item or "trace_json" not in item:
            return None
        return ExecutionTraceRecord.model_validate_json(item["trace_json"])

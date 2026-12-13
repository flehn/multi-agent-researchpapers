"""Durable batch ingestion job persistence (Local JSON + DynamoDB single-table)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import boto3
from boto3.dynamodb.conditions import Key
from pydantic import BaseModel, Field

BatchPaperItemStatus = Literal[
    "queued",
    "processing",
    "saved",
    "duplicate",
    "paywalled",
    "rejected",
    "failed",
]

BatchJobStatus = Literal[
    "queued",
    "running",
    "completed",
    "completed_with_errors",
    "failed",
]

TERMINAL_ITEM_STATUSES: frozenset[str] = frozenset(
    {"saved", "duplicate", "paywalled", "rejected", "failed"}
)


class BatchPaperItem(BaseModel):
    """Single paper entry inside a batch reading-list ingestion job."""

    item_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    index: int
    url: str = ""
    title: str = ""
    doi: str = ""
    arxiv_id: str = ""
    notes: str = ""
    status: BatchPaperItemStatus = "queued"
    paper_id: str | None = None
    saved_title: str | None = None
    message: str = ""
    updated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class BatchIngestionJob(BaseModel):
    """Top-level batch ingestion job tracking up to hundreds of queued research papers."""

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    user_id: str = "anonymous"
    filename: str = "reading-list.md"
    status: BatchJobStatus = "queued"
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    updated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    max_concurrency: int = 10
    total_items: int = 0
    queued_count: int = 0
    processing_count: int = 0
    saved_count: int = 0
    duplicate_count: int = 0
    paywalled_count: int = 0
    rejected_count: int = 0
    failed_count: int = 0
    skipped_non_paper_count: int = 0
    truncated_count: int = 0
    items: list[BatchPaperItem] = Field(default_factory=list)


def recompute_job_summary(job: BatchIngestionJob) -> BatchIngestionJob:
    """Recompute aggregate counters and overall job status from item states."""
    items = sorted(job.items, key=lambda it: it.index)
    counts = {
        "queued": 0,
        "processing": 0,
        "saved": 0,
        "duplicate": 0,
        "paywalled": 0,
        "rejected": 0,
        "failed": 0,
    }
    latest_ms = job.created_at_ms
    for it in items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.updated_at_ms > latest_ms:
            latest_ms = it.updated_at_ms

    total = len(items)
    in_flight = counts["queued"] + counts["processing"]
    if total == 0:
        status: BatchJobStatus = "completed"
    elif in_flight > 0:
        status = "running" if (counts["processing"] > 0 or in_flight < total) else "queued"
    elif counts["failed"] > 0:
        if counts["saved"] == 0 and counts["duplicate"] == 0 and counts["paywalled"] == 0:
            status = "failed"
        else:
            status = "completed_with_errors"
    else:
        status = "completed"

    return job.model_copy(
        update={
            "status": status,
            "updated_at_ms": latest_ms,
            "total_items": total,
            "queued_count": counts["queued"],
            "processing_count": counts["processing"],
            "saved_count": counts["saved"],
            "duplicate_count": counts["duplicate"],
            "paywalled_count": counts["paywalled"],
            "rejected_count": counts["rejected"],
            "failed_count": counts["failed"],
            "items": items,
        }
    )


class BatchJobStore(ABC):
    """Persistence contract for batch ingestion jobs and per-paper item states."""

    @abstractmethod
    def create_job(self, job: BatchIngestionJob) -> BatchIngestionJob:
        raise NotImplementedError

    @abstractmethod
    def get_job(self, job_id: str, *, include_items: bool = True) -> BatchIngestionJob | None:
        raise NotImplementedError

    @abstractmethod
    def list_jobs(self, *, user_id: str | None = None, limit: int = 20) -> list[BatchIngestionJob]:
        raise NotImplementedError

    @abstractmethod
    def update_item(
        self,
        job_id: str,
        item_id: str,
        *,
        index: int | None = None,
        status: BatchPaperItemStatus,
        message: str = "",
        paper_id: str | None = None,
        saved_title: str | None = None,
    ) -> None:
        raise NotImplementedError


class LocalBatchJobStore(BatchJobStore):
    """Filesystem-backed BatchJobStore for local development and tests."""

    def __init__(self, data_dir: str | Path) -> None:
        self._dir = Path(data_dir) / "batch_jobs"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, job_id: str) -> Path:
        safe = "".join(ch for ch in job_id if ch.isalnum() or ch in ("-", "_"))
        return self._dir / f"{safe}.json"

    def create_job(self, job: BatchIngestionJob) -> BatchIngestionJob:
        with self._lock:
            normalized = recompute_job_summary(job)
            self._path(normalized.job_id).write_text(
                normalized.model_dump_json(indent=2), encoding="utf-8"
            )
            return normalized

    def get_job(self, job_id: str, *, include_items: bool = True) -> BatchIngestionJob | None:
        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return None
            job = recompute_job_summary(
                BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
            )
            if not include_items:
                return job.model_copy(update={"items": []})
            return job

    def list_jobs(self, *, user_id: str | None = None, limit: int = 20) -> list[BatchIngestionJob]:
        with self._lock:
            jobs: list[BatchIngestionJob] = []
            for path in self._dir.glob("*.json"):
                try:
                    job = recompute_job_summary(
                        BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
                    )
                except Exception:
                    continue
                if user_id and job.user_id not in {user_id, "anonymous"}:
                    continue
                jobs.append(job)
            jobs.sort(key=lambda j: j.created_at_ms, reverse=True)
            return jobs[: max(1, min(limit, 50))]

    def update_item(
        self,
        job_id: str,
        item_id: str,
        *,
        index: int | None = None,
        status: BatchPaperItemStatus,
        message: str = "",
        paper_id: str | None = None,
        saved_title: str | None = None,
    ) -> None:
        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return
            job = BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
            now_ms = int(time.time() * 1000)
            updated_items: list[BatchPaperItem] = []
            for it in job.items:
                if it.item_id == item_id or (index is not None and it.index == index):
                    updated_items.append(
                        it.model_copy(
                            update={
                                "status": status,
                                "message": message[:1000],
                                "paper_id": paper_id if paper_id is not None else it.paper_id,
                                "saved_title": saved_title if saved_title is not None else it.saved_title,
                                "updated_at_ms": now_ms,
                            }
                        )
                    )
                else:
                    updated_items.append(it)
            job = recompute_job_summary(job.model_copy(update={"items": updated_items}))
            path.write_text(job.model_dump_json(indent=2), encoding="utf-8")


class DynamoDBBatchJobStore(BatchJobStore):
    """DynamoDB-backed BatchJobStore reusing the sessions single-table (PK/SK + GSI1 + TTL).

    Each paper item is stored as its own DynamoDB row (``SK = ITEM#<index:05d>#<item_id>``)
    so 10 concurrent Lambda workers never contend on a single record or hit the 400 KB item cap.
    """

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

    @staticmethod
    def job_pk(job_id: str) -> str:
        return f"BATCHJOB#{job_id}"

    @staticmethod
    def item_sk(index: int, item_id: str) -> str:
        return f"ITEM#{index:05d}#{item_id}"

    def create_job(self, job: BatchIngestionJob) -> BatchIngestionJob:
        normalized = recompute_job_summary(job)
        expires_at = int(time.time()) + self._ttl_days * 86400
        meta_payload = normalized.model_copy(update={"items": []}).model_dump_json()

        with self._table.batch_writer() as writer:
            writer.put_item(
                Item={
                    "PK": self.job_pk(normalized.job_id),
                    "SK": "META",
                    "GSI1PK": "BATCHJOBS",
                    "GSI1SK": f"TS#{normalized.created_at_ms:013d}#{normalized.job_id}",
                    "job_id": normalized.job_id,
                    "user_id": normalized.user_id,
                    "expires_at": expires_at,
                    "job_meta_json": meta_payload,
                }
            )
            for item in normalized.items:
                writer.put_item(
                    Item={
                        "PK": self.job_pk(normalized.job_id),
                        "SK": self.item_sk(item.index, item.item_id),
                        "job_id": normalized.job_id,
                        "item_id": item.item_id,
                        "index": item.index,
                        "status": item.status,
                        "expires_at": expires_at,
                        "item_json": item.model_dump_json(),
                    }
                )
        return normalized

    def get_job(self, job_id: str, *, include_items: bool = True) -> BatchIngestionJob | None:
        pk = self.job_pk(job_id)
        meta_job: BatchIngestionJob | None = None
        items: list[BatchPaperItem] = []

        query_kwargs: dict[str, Any] = {
            "KeyConditionExpression": Key("PK").eq(pk),
        }
        while True:
            resp = self._table.query(**query_kwargs)
            for row in resp.get("Items", []):
                sk = str(row.get("SK", ""))
                if sk == "META" and row.get("job_meta_json"):
                    meta_job = BatchIngestionJob.model_validate_json(row["job_meta_json"])
                elif sk.startswith("ITEM#") and row.get("item_json"):
                    parsed = BatchPaperItem.model_validate_json(row["item_json"])
                    # Overlay top-level updated fields if updated via UpdateItem
                    overlay: dict[str, Any] = {}
                    if "status" in row and row["status"]:
                        overlay["status"] = str(row["status"])
                    if "message" in row and row["message"] is not None:
                        overlay["message"] = str(row["message"])
                    if "paper_id" in row and row["paper_id"]:
                        overlay["paper_id"] = str(row["paper_id"])
                    if "saved_title" in row and row["saved_title"]:
                        overlay["saved_title"] = str(row["saved_title"])
                    if "updated_at_ms" in row and row["updated_at_ms"] is not None:
                        overlay["updated_at_ms"] = int(row["updated_at_ms"])
                    items.append(parsed.model_copy(update=overlay) if overlay else parsed)
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key

        if meta_job is None:
            return None
        full_job = recompute_job_summary(meta_job.model_copy(update={"items": items}))
        if not include_items:
            return full_job.model_copy(update={"items": []})
        return full_job

    def list_jobs(self, *, user_id: str | None = None, limit: int = 20) -> list[BatchIngestionJob]:
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq("BATCHJOBS"),
            ScanIndexForward=False,
            Limit=max(1, min(limit * 2, 100)),
        )
        jobs: list[BatchIngestionJob] = []
        for row in resp.get("Items", []):
            job_id = str(row.get("job_id", "")).strip()
            row_user = str(row.get("user_id", "anonymous"))
            if not job_id:
                continue
            if user_id and row_user not in {user_id, "anonymous"}:
                continue
            loaded = self.get_job(job_id, include_items=True)
            if loaded is not None:
                jobs.append(loaded)
            if len(jobs) >= limit:
                break
        return jobs

    def update_item(
        self,
        job_id: str,
        item_id: str,
        *,
        index: int | None = None,
        status: BatchPaperItemStatus,
        message: str = "",
        paper_id: str | None = None,
        saved_title: str | None = None,
    ) -> None:
        if index is None:
            # Resolve index by querying the job items if caller omitted it.
            job = self.get_job(job_id, include_items=True)
            if job is None:
                return
            match = next((it for it in job.items if it.item_id == item_id), None)
            if match is None:
                return
            index = match.index

        now_ms = int(time.time() * 1000)
        expr_parts = ["#st = :st", "#msg = :msg", "updated_at_ms = :ts"]
        expr_names = {"#st": "status", "#msg": "message"}
        expr_values: dict[str, Any] = {
            ":st": status,
            ":msg": (message or "")[:1000],
            ":ts": now_ms,
        }
        if paper_id:
            expr_parts.append("paper_id = :pid")
            expr_values[":pid"] = paper_id
        if saved_title:
            expr_parts.append("saved_title = :stitle")
            expr_values[":stitle"] = saved_title[:300]

        self._table.update_item(
            Key={"PK": self.job_pk(job_id), "SK": self.item_sk(index, item_id)},
            UpdateExpression="SET " + ", ".join(expr_parts),
            ExpressionAttributeNames=expr_names,
            ExpressionAttributeValues=expr_values,
        )


def build_batch_job_payload_for_sqs(job: BatchIngestionJob, item: BatchPaperItem) -> str:
    """Serialize a single queued paper item as an SQS message body for the Lambda worker."""
    return json.dumps(
        {
            "job_id": job.job_id,
            "item_id": item.item_id,
            "index": item.index,
            "user_id": job.user_id,
            "url": item.url,
            "title": item.title,
            "doi": item.doi,
            "arxiv_id": item.arxiv_id,
            "notes": item.notes,
            "enqueued_at_ms": int(time.time() * 1000),
        }
    )

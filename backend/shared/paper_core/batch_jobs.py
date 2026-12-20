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
from pydantic import BaseModel, Field, computed_field

BatchPaperItemStatus = Literal[
    "queued",
    "processing",
    "saved",
    "duplicate",
    "paywalled",
    "rejected",
    "failed",
    "cancelled",
]

BatchJobStatus = Literal[
    "queued",
    "running",
    "completed",
    "completed_with_errors",
    "failed",
    "cancelled",
]

BatchJobType = Literal["reading_list", "reference_crawl"]

TERMINAL_ITEM_STATUSES: frozenset[str] = frozenset(
    {"saved", "duplicate", "paywalled", "rejected", "failed", "cancelled"}
)

ACTIVE_BUDGET_STATUSES: frozenset[str] = frozenset({"queued", "processing", "saved"})
ACTIVE_JOB_STATUSES: frozenset[str] = frozenset({"queued", "running"})


def hard_attempt_cap_for(max_papers: int) -> int:
    """Upper safety cap on total crawl attempts so dead/paywalled bibliographies cannot fan out forever."""
    bounded = max(1, int(max_papers))
    return min(max(bounded * 2, bounded + 20), 1000)


class BatchPaperItem(BaseModel):
    """Single paper entry inside a batch reading-list or recursive reference-crawl job."""

    item_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    index: int
    url: str = ""
    title: str = ""
    doi: str = ""
    arxiv_id: str = ""
    notes: str = ""
    depth: int = 0
    parent_paper_id: str | None = None
    parent_title: str = ""
    status: BatchPaperItemStatus = "queued"
    paper_id: str | None = None
    saved_title: str | None = None
    message: str = ""
    updated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class BatchIngestionJob(BaseModel):
    """Top-level batch ingestion or recursive reference-crawl job tracking queued research papers."""

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    user_id: str = "anonymous"
    filename: str = "reading-list.md"
    job_type: BatchJobType = "reading_list"
    seed_paper_id: str | None = None
    seed_paper_title: str = ""
    max_depth: int = 1
    max_papers: int = 200
    max_refs_per_paper: int = 200
    current_depth: int = 0
    cancelled: bool = False
    crawled_paper_ids: list[str] = Field(default_factory=list)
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
    cancelled_count: int = 0
    skipped_non_paper_count: int = 0
    truncated_count: int = 0
    items: list[BatchPaperItem] = Field(default_factory=list)

    @computed_field
    @property
    def seed_title(self) -> str:
        """Frontend Observability alias for ``seed_paper_title``."""
        return self.seed_paper_title

    @computed_field
    @property
    def total_dispatched(self) -> int:
        """Frontend Observability alias for ``total_items``."""
        return self.total_items

    @computed_field
    @property
    def created_at(self) -> int:
        """Frontend Observability alias for ``created_at_ms``."""
        return self.created_at_ms

    @computed_field
    @property
    def updated_at(self) -> int:
        """Frontend Observability alias for ``updated_at_ms``."""
        return self.updated_at_ms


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
        "cancelled": 0,
    }
    latest_ms = max(job.created_at_ms, job.updated_at_ms)
    max_seen_depth = job.current_depth
    for it in items:
        counts[it.status] = counts.get(it.status, 0) + 1
        if it.updated_at_ms > latest_ms:
            latest_ms = it.updated_at_ms
        if it.depth > max_seen_depth:
            max_seen_depth = it.depth

    total = len(items)
    in_flight = counts["queued"] + counts["processing"]
    if job.cancelled:
        status: BatchJobStatus = "cancelled"
    elif total == 0:
        # Reference-crawl jobs start with 0 items while the seed paper's references are extracted.
        if job.job_type == "reference_crawl" and not job.crawled_paper_ids:
            status = "running"
        else:
            status = "completed"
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
            "current_depth": max_seen_depth,
            "updated_at_ms": latest_ms,
            "total_items": total,
            "queued_count": counts["queued"],
            "processing_count": counts["processing"],
            "saved_count": counts["saved"],
            "duplicate_count": counts["duplicate"],
            "paywalled_count": counts["paywalled"],
            "rejected_count": counts["rejected"],
            "failed_count": counts["failed"],
            "cancelled_count": counts["cancelled"],
            "items": items,
        }
    )


class BatchJobStore(ABC):
    """Persistence contract for batch ingestion and reference-crawl jobs."""

    @abstractmethod
    def create_job(self, job: BatchIngestionJob) -> BatchIngestionJob:
        raise NotImplementedError

    @abstractmethod
    def get_job(self, job_id: str, *, include_items: bool = True) -> BatchIngestionJob | None:
        raise NotImplementedError

    @abstractmethod
    def list_jobs(
        self,
        *,
        user_id: str | None = None,
        limit: int = 20,
        include_anonymous: bool = False,
    ) -> list[BatchIngestionJob]:
        raise NotImplementedError

    def count_active_jobs(
        self,
        *,
        user_id: str | None = None,
        job_type: BatchJobType | None = None,
    ) -> int:
        """Count currently active (queued or running, non-cancelled) jobs."""
        jobs = self.list_jobs(user_id=user_id, limit=50, include_anonymous=False)
        return sum(
            1
            for job in jobs
            if not job.cancelled
            and job.status in ACTIVE_JOB_STATUSES
            and (job_type is None or job.job_type == job_type)
        )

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

    @abstractmethod
    def cancel_job(self, job_id: str) -> BatchIngestionJob | None:
        raise NotImplementedError

    @abstractmethod
    def is_job_cancelled(self, job_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def append_items(
        self,
        job_id: str,
        candidates: list[BatchPaperItem],
        *,
        crawled_paper_id: str | None = None,
    ) -> list[BatchPaperItem]:
        """Deduplicate and append new crawl items up to ``job.max_papers``.

        Returns only the items actually appended (assigned sequential ``index`` values).
        Returns an empty list if the job is missing, cancelled, or at budget.
        """
        raise NotImplementedError

    @abstractmethod
    def mark_paper_crawled(self, job_id: str, paper_id: str) -> None:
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

    def list_jobs(
        self,
        *,
        user_id: str | None = None,
        limit: int = 20,
        include_anonymous: bool = False,
    ) -> list[BatchIngestionJob]:
        with self._lock:
            jobs: list[BatchIngestionJob] = []
            for path in self._dir.glob("*.json"):
                try:
                    job = recompute_job_summary(
                        BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
                    )
                except Exception:
                    continue
                if user_id:
                    allowed = {user_id, "anonymous"} if include_anonymous else {user_id}
                    if job.user_id not in allowed:
                        continue
                jobs.append(job)
            jobs.sort(key=lambda j: j.created_at_ms, reverse=True)
            return jobs[: max(1, min(limit, 50))]

    def count_active_jobs(
        self,
        *,
        user_id: str | None = None,
        job_type: BatchJobType | None = None,
    ) -> int:
        with self._lock:
            count = 0
            for path in self._dir.glob("*.json"):
                try:
                    job = recompute_job_summary(
                        BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
                    )
                except Exception:
                    continue
                if job.cancelled or job.status not in ACTIVE_JOB_STATUSES:
                    continue
                if user_id is not None and job.user_id != user_id:
                    continue
                if job_type is not None and job.job_type != job_type:
                    continue
                count += 1
            return count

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

    def cancel_job(self, job_id: str) -> BatchIngestionJob | None:
        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return None
            job = BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
            now_ms = int(time.time() * 1000)
            updated_items: list[BatchPaperItem] = []
            for it in job.items:
                if it.status == "queued":
                    updated_items.append(
                        it.model_copy(
                            update={
                                "status": "cancelled",
                                "message": "Crawl stopped by user.",
                                "updated_at_ms": now_ms,
                            }
                        )
                    )
                else:
                    updated_items.append(it)
            job = recompute_job_summary(
                job.model_copy(
                    update={
                        "cancelled": True,
                        "updated_at_ms": now_ms,
                        "items": updated_items,
                    }
                )
            )
            path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
            return job

    def is_job_cancelled(self, job_id: str) -> bool:
        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return True
            job = BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
            return bool(job.cancelled)

    def append_items(
        self,
        job_id: str,
        candidates: list[BatchPaperItem],
        *,
        crawled_paper_id: str | None = None,
    ) -> list[BatchPaperItem]:
        from paper_core.references import candidate_dedup_keys

        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return []
            job = BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
            crawled = list(job.crawled_paper_ids)
            if crawled_paper_id and crawled_paper_id not in crawled:
                crawled.append(crawled_paper_id)

            if job.cancelled:
                job = recompute_job_summary(job.model_copy(update={"crawled_paper_ids": crawled}))
                path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
                return []

            existing_keys: set[str] = set()
            if job.seed_paper_title:
                existing_keys |= candidate_dedup_keys(title=job.seed_paper_title)
            for it in job.items:
                existing_keys |= candidate_dedup_keys(
                    doi=it.doi, arxiv_id=it.arxiv_id, url=it.url, title=it.title or (it.saved_title or "")
                )

            active_count = sum(1 for it in job.items if it.status in ACTIVE_BUDGET_STATUSES)
            active_remaining = max(0, job.max_papers - active_count)
            attempt_remaining = max(0, hard_attempt_cap_for(job.max_papers) - len(job.items))
            next_index = max((it.index for it in job.items), default=-1) + 1
            now_ms = int(time.time() * 1000)
            appended: list[BatchPaperItem] = []
            appended_active = 0

            for cand in candidates:
                if len(appended) >= attempt_remaining:
                    break
                is_active = cand.status in ACTIVE_BUDGET_STATUSES
                if is_active and appended_active >= active_remaining:
                    continue
                if cand.depth > job.max_depth:
                    continue
                keys = candidate_dedup_keys(
                    doi=cand.doi, arxiv_id=cand.arxiv_id, url=cand.url, title=cand.title
                )
                if keys and (keys & existing_keys):
                    continue
                existing_keys |= keys
                item = cand.model_copy(
                    update={
                        "index": next_index,
                        "updated_at_ms": now_ms,
                    }
                )
                next_index += 1
                if is_active:
                    appended_active += 1
                appended.append(item)

            all_items = [*job.items, *appended]
            job = recompute_job_summary(
                job.model_copy(
                    update={
                        "items": all_items,
                        "crawled_paper_ids": crawled,
                        "updated_at_ms": now_ms,
                    }
                )
            )
            path.write_text(job.model_dump_json(indent=2), encoding="utf-8")
            return appended

    def mark_paper_crawled(self, job_id: str, paper_id: str) -> None:
        if not paper_id:
            return
        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return
            job = BatchIngestionJob.model_validate_json(path.read_text(encoding="utf-8"))
            crawled = list(job.crawled_paper_ids)
            if paper_id not in crawled:
                crawled.append(paper_id)
                job = recompute_job_summary(
                    job.model_copy(
                        update={
                            "crawled_paper_ids": crawled,
                            "updated_at_ms": int(time.time() * 1000),
                        }
                    )
                )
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

        initial_active = sum(1 for it in normalized.items if it.status in ACTIVE_BUDGET_STATUSES)
        with self._table.batch_writer() as writer:
            writer.put_item(
                Item={
                    "PK": self.job_pk(normalized.job_id),
                    "SK": "META",
                    "GSI1PK": "BATCHJOBS",
                    "GSI1SK": f"TS#{normalized.created_at_ms:013d}#{normalized.job_id}",
                    "job_id": normalized.job_id,
                    "user_id": normalized.user_id,
                    "cancelled": normalized.cancelled,
                    "crawled_paper_ids": list(normalized.crawled_paper_ids),
                    "next_index": len(normalized.items),
                    "active_count": initial_active,
                    "total_dispatched": len(normalized.items),
                    "max_papers": normalized.max_papers,
                    "max_depth": normalized.max_depth,
                    "max_refs_per_paper": normalized.max_refs_per_paper,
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
                    parsed_meta = BatchIngestionJob.model_validate_json(row["job_meta_json"])
                    meta_overlay: dict[str, Any] = {}
                    if "cancelled" in row:
                        meta_overlay["cancelled"] = bool(row["cancelled"])
                    if "crawled_paper_ids" in row and isinstance(row["crawled_paper_ids"], list):
                        meta_overlay["crawled_paper_ids"] = list(
                            dict.fromkeys(str(p) for p in row["crawled_paper_ids"] if p)
                        )
                    if "updated_at_ms" in row and row["updated_at_ms"] is not None:
                        meta_overlay["updated_at_ms"] = int(row["updated_at_ms"])
                    meta_job = (
                        parsed_meta.model_copy(update=meta_overlay) if meta_overlay else parsed_meta
                    )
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

    def list_jobs(
        self,
        *,
        user_id: str | None = None,
        limit: int = 20,
        include_anonymous: bool = False,
    ) -> list[BatchIngestionJob]:
        target = max(1, min(limit, 50))
        allowed_users = (
            ({user_id, "anonymous"} if include_anonymous else {user_id}) if user_id else None
        )
        jobs: list[BatchIngestionJob] = []
        query_kwargs: dict[str, Any] = {
            "IndexName": "GSI1",
            "KeyConditionExpression": Key("GSI1PK").eq("BATCHJOBS"),
            "ScanIndexForward": False,
            "Limit": max(target * 2, 40),
        }
        for _ in range(5):
            resp = self._table.query(**query_kwargs)
            for row in resp.get("Items", []):
                job_id = str(row.get("job_id", "")).strip()
                row_user = str(row.get("user_id", "anonymous"))
                if not job_id:
                    continue
                if allowed_users is not None and row_user not in allowed_users:
                    continue
                loaded = self.get_job(job_id, include_items=True)
                if loaded is not None:
                    jobs.append(loaded)
                if len(jobs) >= target:
                    return jobs
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key
        return jobs

    def count_active_jobs(
        self,
        *,
        user_id: str | None = None,
        job_type: BatchJobType | None = None,
    ) -> int:
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq("BATCHJOBS"),
            ScanIndexForward=False,
            Limit=50,
        )
        count = 0
        for row in resp.get("Items", []):
            if row.get("cancelled") is True:
                continue
            job_id = str(row.get("job_id", "")).strip()
            if not job_id:
                continue
            row_user = str(row.get("user_id", "anonymous"))
            if user_id is not None and row_user != user_id:
                continue
            raw_meta = row.get("job_meta_json")
            if job_type is not None and isinstance(raw_meta, str) and raw_meta:
                try:
                    meta_obj = json.loads(raw_meta)
                    if meta_obj.get("job_type", "reading_list") != job_type:
                        continue
                except Exception:
                    pass
            loaded = self.get_job(job_id, include_items=True)
            if loaded is None or loaded.cancelled or loaded.status not in ACTIVE_JOB_STATUSES:
                continue
            if job_type is not None and loaded.job_type != job_type:
                continue
            count += 1
        return count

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

    def cancel_job(self, job_id: str) -> BatchIngestionJob | None:
        job = self.get_job(job_id, include_items=True)
        if job is None:
            return None
        now_ms = int(time.time() * 1000)
        self._table.update_item(
            Key={"PK": self.job_pk(job_id), "SK": "META"},
            UpdateExpression="SET cancelled = :c, updated_at_ms = :ts",
            ExpressionAttributeValues={":c": True, ":ts": now_ms},
        )
        for it in job.items:
            if it.status == "queued":
                self.update_item(
                    job_id,
                    it.item_id,
                    index=it.index,
                    status="cancelled",
                    message="Crawl stopped by user.",
                )
        return self.get_job(job_id, include_items=True)

    def is_job_cancelled(self, job_id: str) -> bool:
        resp = self._table.get_item(Key={"PK": self.job_pk(job_id), "SK": "META"})
        row = resp.get("Item")
        if not row:
            return True
        if "cancelled" in row:
            return bool(row["cancelled"])
        if row.get("job_meta_json"):
            parsed = BatchIngestionJob.model_validate_json(row["job_meta_json"])
            return bool(parsed.cancelled)
        return False

    def append_items(
        self,
        job_id: str,
        candidates: list[BatchPaperItem],
        *,
        crawled_paper_id: str | None = None,
    ) -> list[BatchPaperItem]:
        from paper_core.references import candidate_dedup_keys

        job = self.get_job(job_id, include_items=True)
        if job is None:
            return []

        if crawled_paper_id:
            self.mark_paper_crawled(job_id, crawled_paper_id)

        if job.cancelled:
            return []

        existing_keys: set[str] = set()
        if job.seed_paper_title:
            existing_keys |= candidate_dedup_keys(title=job.seed_paper_title)
        for it in job.items:
            existing_keys |= candidate_dedup_keys(
                doi=it.doi, arxiv_id=it.arxiv_id, url=it.url, title=it.title or (it.saved_title or "")
            )

        active_count = sum(1 for it in job.items if it.status in ACTIVE_BUDGET_STATUSES)
        active_remaining = max(0, job.max_papers - active_count)
        attempt_remaining = max(0, hard_attempt_cap_for(job.max_papers) - len(job.items))
        next_index = max((it.index for it in job.items), default=-1) + 1
        now_ms = int(time.time() * 1000)
        expires_at = int(time.time()) + self._ttl_days * 86400
        appended: list[BatchPaperItem] = []
        appended_active = 0

        for cand in candidates:
            if len(appended) >= attempt_remaining:
                break
            is_active = cand.status in ACTIVE_BUDGET_STATUSES
            if is_active and appended_active >= active_remaining:
                continue
            if cand.depth > job.max_depth:
                continue
            keys = candidate_dedup_keys(
                doi=cand.doi, arxiv_id=cand.arxiv_id, url=cand.url, title=cand.title
            )
            if keys and (keys & existing_keys):
                continue
            existing_keys |= keys
            item = cand.model_copy(update={"index": next_index, "updated_at_ms": now_ms})
            next_index += 1
            if is_active:
                appended_active += 1
            appended.append(item)

        if appended:
            with self._table.batch_writer() as writer:
                for item in appended:
                    writer.put_item(
                        Item={
                            "PK": self.job_pk(job_id),
                            "SK": self.item_sk(item.index, item.item_id),
                            "job_id": job_id,
                            "item_id": item.item_id,
                            "index": item.index,
                            "status": item.status,
                            "expires_at": expires_at,
                            "item_json": item.model_dump_json(),
                        }
                    )
        return appended

    def mark_paper_crawled(self, job_id: str, paper_id: str) -> None:
        if not paper_id:
            return
        self._table.update_item(
            Key={"PK": self.job_pk(job_id), "SK": "META"},
            UpdateExpression=(
                "SET crawled_paper_ids = list_append(if_not_exists(crawled_paper_ids, :empty), :new_pid), "
                "updated_at_ms = :ts"
            ),
            ExpressionAttributeValues={
                ":empty": [],
                ":new_pid": [paper_id],
                ":ts": int(time.time() * 1000),
            },
        )


def build_batch_job_payload_for_sqs(job: BatchIngestionJob, item: BatchPaperItem) -> str:
    """Serialize a single queued paper item as an SQS message body for the Lambda worker."""
    return json.dumps(
        {
            "task_type": "acquire_paper",
            "job_type": job.job_type,
            "job_id": job.job_id,
            "item_id": item.item_id,
            "index": item.index,
            "user_id": job.user_id,
            "url": item.url,
            "title": item.title,
            "doi": item.doi,
            "arxiv_id": item.arxiv_id,
            "notes": item.notes,
            "depth": item.depth,
            "max_depth": job.max_depth,
            "max_papers": job.max_papers,
            "max_refs_per_paper": job.max_refs_per_paper,
            "parent_paper_id": item.parent_paper_id,
            "parent_title": item.parent_title,
            "enqueued_at_ms": int(time.time() * 1000),
        }
    )


def build_crawl_references_payload_for_sqs(
    job: BatchIngestionJob,
    *,
    paper_id: str,
    paper_title: str = "",
    depth: int = 0,
) -> str:
    """Serialize a reference-extraction hop task as an SQS message body for the Lambda worker."""
    return json.dumps(
        {
            "task_type": "crawl_references",
            "job_type": "reference_crawl",
            "job_id": job.job_id,
            "user_id": job.user_id,
            "paper_id": paper_id,
            "paper_title": paper_title,
            "depth": depth,
            "max_depth": job.max_depth,
            "max_papers": job.max_papers,
            "max_refs_per_paper": job.max_refs_per_paper,
            "enqueued_at_ms": int(time.time() * 1000),
        }
    )


def build_cross_paper_synthesis_payload_for_sqs(
    *,
    paper_id: str,
    paper_title: str = "",
    user_id: str = "anonymous",
    parent_trace_id: str = "",
    trigger: str = "post_ingest",
) -> str:
    """Serialize a background cross-paper fact synthesis job as an SQS message body."""
    return json.dumps(
        {
            "task_type": "cross_paper_synthesis",
            "paper_id": paper_id,
            "paper_title": paper_title[:300],
            "user_id": user_id or "anonymous",
            "parent_trace_id": parent_trace_id,
            "trigger": trigger,
            "enqueued_at_ms": int(time.time() * 1000),
        }
    )


def build_challenge_facts_payload_for_sqs(
    *,
    fact_id: str = "",
    paper_id: str = "",
    user_id: str = "background",
    parent_trace_id: str = "",
    include_external: bool = True,
    trigger: str = "initial",
    delta_only: bool = False,
) -> str:
    """Serialize a background adversarial fact-challenge job as an SQS message body."""
    return json.dumps(
        {
            "task_type": "challenge_facts",
            "fact_id": fact_id,
            "paper_id": paper_id,
            "user_id": user_id or "background",
            "parent_trace_id": parent_trace_id,
            "include_external": bool(include_external),
            "trigger": trigger,
            "delta_only": bool(delta_only),
            "enqueued_at_ms": int(time.time() * 1000),
        }
    )


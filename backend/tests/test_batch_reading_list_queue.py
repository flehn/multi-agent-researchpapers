"""Tests for markdown reading-list extraction, durable batch job store, SQS Lambda worker, and BFF batch endpoints."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from paper_core.batch_jobs import (
    BatchIngestionJob,
    BatchPaperItem,
    LocalBatchJobStore,
)
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.models import PaperDocument, PaperMetadata
from paper_core.reading_list import (
    is_reading_list_document,
)

BFF_MAIN_PATH = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
_bff_spec = importlib.util.spec_from_file_location("bff_main_batch_test", BFF_MAIN_PATH)
assert _bff_spec is not None and _bff_spec.loader is not None
_bff_mod = importlib.util.module_from_spec(_bff_spec)
sys.modules["bff_main_batch_test"] = _bff_mod
_bff_spec.loader.exec_module(_bff_mod)
create_app = _bff_mod.create_app

WORKER_PATH = Path(__file__).resolve().parents[1] / "worker" / "ingestion_worker.py"


def _load_worker_module() -> Any:
    spec = importlib.util.spec_from_file_location("ingestion_worker", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_120_paper_markdown_reading_list() -> None:
    lines = ["# Psychological Research Studies", "## Cognitive Neuroscience"]
    for i in range(1, 121):
        lines.append(f"- [Study {i}: Effects of Sleep on Memory](https://arxiv.org/abs/2401.{i:05d})")
    # Duplicate link + non-paper links that should be skipped
    lines.append("- [Duplicate Study 1](https://arxiv.org/abs/2401.00001)")
    lines.append("- [Lecture Video](https://www.youtube.com/watch?v=dQw4w9WgXcQ)")
    lines.append("- [Social Post](https://x.com/researcher/status/12345)")
    lines.append("## Genetics")
    lines.append("- Bare DOI paper: doi: 10.1038/s41586-024-00001-1")
    lines.append("- Bare arXiv paper: arXiv:2502.12345")

    md = "\n".join(lines)
    is_list, result = is_reading_list_document(md, filename="Psychological Research.md")
    assert is_list is True
    assert len(result.candidates) == 122
    assert result.skipped_non_paper_count == 2
    assert result.candidates[0].arxiv_id == "2401.00001"
    assert "Cognitive Neuroscience" in result.candidates[0].notes
    assert result.candidates[-2].doi == "10.1038/s41586-024-00001-1"
    assert result.candidates[-1].arxiv_id == "2502.12345"


def test_single_full_text_paper_is_not_misclassified_as_reading_list() -> None:
    prose = ("This study investigates neural scaling laws in transformer models. " * 200)
    full_paper = (
        "# Neural Scaling Laws\n\n"
        "## Abstract\n"
        f"{prose}\n\n"
        "## References\n"
        "1. https://arxiv.org/abs/2001.08361\n"
        "2. https://arxiv.org/abs/2203.15556\n"
    )
    is_list, _ = is_reading_list_document(full_paper, filename="paper.md")
    assert is_list is False


def test_local_batch_job_store_lifecycle(tmp_path: Path) -> None:
    store = LocalBatchJobStore(tmp_path)
    job = store.create_job(
        BatchIngestionJob(
            user_id="user-1",
            filename="studies.md",
            items=[
                BatchPaperItem(index=0, url="https://arxiv.org/abs/2401.00001", title="Paper A"),
                BatchPaperItem(index=1, url="https://arxiv.org/abs/2401.00002", title="Paper B"),
            ],
        )
    )
    assert job.status == "queued"
    assert job.queued_count == 2

    store.update_item(job.job_id, job.items[0].item_id, status="processing")
    mid = store.get_job(job.job_id)
    assert mid is not None and mid.status == "running" and mid.processing_count == 1

    store.update_item(
        job.job_id,
        job.items[0].item_id,
        status="saved",
        paper_id="p-1",
        saved_title="Paper A",
    )
    store.update_item(
        job.job_id,
        job.items[1].item_id,
        status="paywalled",
        message="Requires institutional subscription",
    )
    done = store.get_job(job.job_id)
    assert done is not None
    assert done.status == "completed"
    assert done.saved_count == 1
    assert done.paywalled_count == 1
    assert done.queued_count == 0


def test_bff_upload_stream_auto_routes_markdown_reading_list_to_sqs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/q")
    paper_store = create_local_dynamodb_paper_store(tmp_path)
    # Pre-save one paper so upfront deduplication catches it before enqueuing to SQS
    paper_store.save(
        PaperDocument(
            metadata=PaperMetadata(
                paper_id="existing-1",
                title="Existing Paper One",
                source_type="link",
                source_ref="https://arxiv.org/abs/2401.00001",
                arxiv_id="2401.00001",
                content_type="application/pdf",
                page_count=5,
                char_count=1000,
                status="processed",
            ),
            full_text="Full text of existing paper one.",
        )
    )

    sent_batches: list[list[dict[str, Any]]] = []

    class FakeSqs:
        def send_message_batch(self, *, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            assert QueueUrl.endswith("/q")
            sent_batches.append(Entries)
            return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}

    class DummyRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("Reading list should be queued via SQS, not sent to runtime directly")

    batch_store = LocalBatchJobStore(tmp_path)
    app = create_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=False,
        agentcore_client=DummyRuntime(),
        paper_store=paper_store,
        batch_job_store=batch_store,
        sqs_client=FakeSqs(),
    )
    client = TestClient(app)

    md_lines = [f"- [Paper {i}](https://arxiv.org/abs/2401.{i:05d})" for i in range(1, 26)]
    md_bytes = "\n".join(md_lines).encode("utf-8")

    resp = client.post(
        "/api/papers/upload/stream",
        files={"file": ("Psychological Research.md", md_bytes, "text/markdown")},
    )
    assert resp.status_code == 200
    assert "batch_job_created" in resp.text

    # 25 links total: 1 already exists -> 24 queued in 3 SQS batches (10 + 10 + 4)
    assert [len(b) for b in sent_batches] == [10, 10, 4]

    jobs_resp = client.get("/api/ingestion-jobs")
    assert jobs_resp.status_code == 200
    jobs = jobs_resp.json()
    assert len(jobs) == 1
    job = jobs[0]
    assert job["total_items"] == 25
    assert job["duplicate_count"] == 1
    assert job["queued_count"] == 24
    assert job["max_concurrency"] == 10

    detail_resp = client.get(f"/api/ingestion-jobs/{job['job_id']}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["job_id"] == job["job_id"]


def test_lambda_worker_processes_records_and_reports_only_transient_failures() -> None:
    worker = _load_worker_module()
    updates: list[dict[str, Any]] = []

    class FakeTable:
        def update_item(self, **kwargs: Any) -> None:
            updates.append(kwargs)

    class FakeAgentCore:
        def __init__(self) -> None:
            self.calls = 0

        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            assert kwargs.get("contentType") == "application/json"
            assert kwargs.get("accept") == "application/json"
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            if "saved" in payload["url"]:
                body = json.dumps(
                    {
                        "ingestion": {"status": "ingested", "message": "Saved paper."},
                        "paper": {"paper_id": "p-100", "title": "Saved Study"},
                    }
                ).encode("utf-8")
                return {"response": io.BytesIO(body)}
            if "paywall" in payload["url"]:
                body = json.dumps(
                    {
                        "ingestion": {"status": "paywalled", "message": "Publisher paywall."},
                        "paper": None,
                    }
                ).encode("utf-8")
                return {"response": io.BytesIO(body)}
            raise ClientError(
                {"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}},
                "InvokeAgentRuntime",
            )

    table = FakeTable()
    ac = FakeAgentCore()

    # 1. Saved paper -> no failure
    worker.process_record(
        {
            "messageId": "m-1",
            "body": json.dumps(
                {
                    "job_id": "job123",
                    "item_id": "item1",
                    "index": 0,
                    "url": "https://example.org/saved",
                    "title": "Saved Study",
                }
            ),
        },
        table=table,
        agentcore_client=ac,
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123:runtime/r",
    )
    assert updates[-1]["ExpressionAttributeValues"][":st"] == "saved"
    assert updates[-1]["ExpressionAttributeValues"][":pid"] == "p-100"

    # 2. Paywalled paper -> recorded cleanly, NOT raised
    worker.process_record(
        {
            "messageId": "m-2",
            "body": json.dumps(
                {
                    "job_id": "job123",
                    "item_id": "item2",
                    "index": 1,
                    "url": "https://example.org/paywall",
                }
            ),
        },
        table=table,
        agentcore_client=ac,
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123:runtime/r",
    )
    assert updates[-1]["ExpressionAttributeValues"][":st"] == "paywalled"

    # 3. ThrottlingException -> re-raised so SQS retries via batchItemFailures
    raised = False
    try:
        worker.process_record(
            {
                "messageId": "m-3",
                "body": json.dumps(
                    {
                        "job_id": "job123",
                        "item_id": "item3",
                        "index": 2,
                        "url": "https://example.org/throttle",
                    }
                ),
            },
            table=table,
            agentcore_client=ac,
            agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123:runtime/r",
        )
    except ClientError:
        raised = True
    assert raised is True
    assert updates[-1]["ExpressionAttributeValues"][":st"] == "queued"

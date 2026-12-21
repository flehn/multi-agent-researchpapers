"""Tests for markdown reading-list batch queues, recursive reference crawler, SQS Lambda worker, and BFF endpoints."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from app.agents.models import ModelProviderFactory
from app.agents.reference_crawler_agent import (
    build_reference_crawler_agent,
    run_reference_crawler_agent,
)
from app.config import Settings
from app.loop.working_memory import SharedWorkingMemory
from app.stash import prepare_stash_workspace
from botocore.exceptions import ClientError
from conftest import load_bff_create_app, load_worker_module
from fastapi.testclient import TestClient
from paper_core.batch_jobs import BatchIngestionJob, BatchPaperItem, LocalBatchJobStore
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from paper_core.parser import parse_paper_bytes
from paper_core.reading_list import is_reading_list_document
from paper_core.references import candidate_dedup_keys, extract_reference_candidates

create_bff_app = load_bff_create_app()

SAMPLE_PAPER_TEXT = """# Scaling Laws for Neural Language Models

## Abstract
We study empirical scaling laws for language model performance.

## References
[1] Vaswani, A., et al. (2017). Attention Is All You Need. arXiv:1706.03762
[2] Brown, T., et al. (2020). Language Models are Few-Shot Learners. doi: 10.48550/arXiv.2005.14165
[3] Hoffmann, J., et al. (2022). Training Compute-Optimal LLMs. https://arxiv.org/abs/2203.15556
[4] Video Tutorial. https://www.youtube.com/watch?v=abc12345
[5] Vaswani, A. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
"""


def test_reading_list_and_reference_candidate_extraction() -> None:
    # 1. Reading list with 120 links + duplicate + non-paper URLs + bare DOI/arXiv
    lines = ["# Psychological Research Studies", "## Cognitive Neuroscience"]
    for i in range(1, 121):
        lines.append(f"- [Study {i}](https://arxiv.org/abs/2401.{i:05d})")
    lines.extend(
        [
            "- [Duplicate 1](https://arxiv.org/abs/2401.00001)",
            "- [Video](https://www.youtube.com/watch?v=dQw4w9WgXcQ)",
            "- [Post](https://x.com/researcher/status/12345)",
            "- Bare DOI: doi: 10.1038/s41586-024-00001-1",
            "- Bare arXiv: arXiv:2502.12345",
        ]
    )
    is_list, result = is_reading_list_document("\n".join(lines), filename="Reading.md")
    assert is_list is True and len(result.candidates) == 122 and result.skipped_non_paper_count == 2
    assert result.candidates[0].arxiv_id == "2401.00001"
    assert result.candidates[-2].doi == "10.1038/s41586-024-00001-1"

    # Full-text paper with a few references is NOT misclassified as a reading list
    full_paper = "# Neural Scaling\n\n## Abstract\n" + ("Neural scaling laws in transformers. " * 200) + "\n## References\n1. https://arxiv.org/abs/2001.08361\n"
    assert is_reading_list_document(full_paper, filename="paper.md")[0] is False

    # 2. Reference extractor dedups, skips non-papers, and excludes seed paper
    refs = extract_reference_candidates(SAMPLE_PAPER_TEXT, max_refs=20)
    assert len(refs.candidates) == 3
    assert {"1706.03762", "2203.15556"} <= {c.arxiv_id for c in refs.candidates if c.arxiv_id}
    assert all("youtube.com" not in c.url for c in refs.candidates)

    refs_no_seed = extract_reference_candidates(
        SAMPLE_PAPER_TEXT, max_refs=20, exclude_keys=candidate_dedup_keys(arxiv_id="1706.03762")
    )
    assert len(refs_no_seed.candidates) == 2 and all(c.arxiv_id != "1706.03762" for c in refs_no_seed.candidates)


def test_batch_job_store_reading_list_and_reference_crawl_lifecycle(tmp_path: Path) -> None:
    store = LocalBatchJobStore(tmp_path)

    # Reading-list lifecycle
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
    store.update_item(job.job_id, job.items[0].item_id, status="processing")
    assert store.get_job(job.job_id).status == "running"  # type: ignore[union-attr]
    store.update_item(job.job_id, job.items[0].item_id, status="saved", paper_id="p-1", saved_title="Paper A")
    store.update_item(job.job_id, job.items[1].item_id, status="paywalled", message="Subscription required")
    done = store.get_job(job.job_id)
    assert done is not None and done.status == "completed" and done.saved_count == 1 and done.paywalled_count == 1

    # Reference crawl caps (max_depth, max_papers), dedup, and cancellation
    crawl = store.create_job(
        BatchIngestionJob(
            user_id="u1",
            filename="References: Seed",
            job_type="reference_crawl",
            seed_paper_id="seed-1",
            max_depth=2,
            max_papers=3,
            max_refs_per_paper=10,
            status="running",
        )
    )
    appended = store.append_items(
        crawl.job_id,
        [
            BatchPaperItem(index=0, url="https://arxiv.org/abs/1706.03762", title="Attention", depth=1),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/1706.03762", title="Attention dup", depth=1),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2203.15556", title="Chinchilla", depth=1),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2302.13971", title="LLaMA", depth=3),  # > max_depth
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2005.14165", title="GPT-3", depth=2),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2303.08774", title="GPT-4", depth=2),  # > max_papers
        ],
        crawled_paper_id="seed-1",
    )
    assert len(appended) == 3
    cancelled = store.cancel_job(crawl.job_id)
    assert cancelled is not None and cancelled.status == "cancelled" and cancelled.cancelled_count == 3
    assert store.append_items(crawl.job_id, [BatchPaperItem(index=0, url="https://arxiv.org/abs/2401.99999", depth=1)]) == []


def test_bff_reading_list_sqs_routing_and_auto_reference_crawl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/q")
    paper_store = create_local_dynamodb_paper_store(tmp_path / "papers")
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
            full_text="Existing paper.",
        )
    )

    sent_batches: list[list[dict[str, Any]]] = []
    sent_single: list[dict[str, Any]] = []

    class FakeSqs:
        def send_message_batch(self, *, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            sent_batches.append(Entries)
            return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}

        def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            sent_single.append(json.loads(MessageBody))
            return {"MessageId": "m-1"}

    class FakeRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            assert payload["action"] == "ingest_upload"
            resp = {
                "response": "Ingested",
                "ingestion": {"status": "ingested", "message": "Saved."},
                "paper": {
                    "paper_id": "p-uploaded-1",
                    "title": "Uploaded Seed Paper",
                    "source_type": "upload",
                    "source_ref": "seed.pdf",
                    "content_type": "application/pdf",
                    "page_count": 5,
                    "char_count": 4000,
                },
            }
            return {"contentType": "application/json", "response": io.BytesIO(json.dumps(resp).encode("utf-8"))}

    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=False,
        agentcore_client=FakeRuntime(),
        paper_store=paper_store,
        batch_job_store=LocalBatchJobStore(tmp_path / "jobs"),
        sqs_client=FakeSqs(),
        auto_crawl_references=True,
    )
    client = TestClient(app)

    # 1. Markdown reading list -> auto-routed to SQS in batches of 10 with upfront dedup (1 dup, 24 queued)
    md_bytes = "\n".join(f"- [Paper {i}](https://arxiv.org/abs/2401.{i:05d})" for i in range(1, 26)).encode()
    resp = client.post("/api/papers/upload/stream", files={"file": ("Reading.md", md_bytes, "text/markdown")})
    assert resp.status_code == 200 and "batch_job_created" in resp.text
    assert [len(b) for b in sent_batches] == [10, 10, 4]

    # 2. PDF upload auto-triggers reference crawl job and cancel endpoint stops it
    up = client.post("/api/papers/upload", files={"file": ("seed.pdf", b"%PDF-1.4 fake", "application/pdf")})
    assert up.status_code == 200 and up.json()["paper_id"] == "p-uploaded-1"
    assert len(sent_single) == 1 and sent_single[0]["task_type"] == "crawl_references"

    jobs = client.get("/api/ingestion-jobs").json()
    crawl_job = next(j for j in jobs if j["job_type"] == "reference_crawl")
    cancel = client.post(f"/api/ingestion-jobs/{crawl_job['job_id']}/cancel")
    assert cancel.status_code == 200 and cancel.json()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_reference_crawler_agent_wiring_and_deterministic_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(
        data_dir=str(tmp_path / "data"),
        openrouter_api_key="sk-or-test",
        enable_stash=False,
        enable_todos=True,
        stash_storage_prefix=str(tmp_path / "stash"),
    )
    paper_store = create_local_dynamodb_paper_store(tmp_path / "data")
    factory = ModelProviderFactory(cfg)

    agent, model_used = build_reference_crawler_agent(
        settings=cfg,
        model_factory=factory,
        paper_store=paper_store,
        working_memory=SharedWorkingMemory(),
        stash_workspace=prepare_stash_workspace(cfg, session_id="refcrawl"),
    )
    assert model_used == "meta/muse-ember-1.1"
    assert {"load_paper_references", "record_discovered_references", "lookup_open_access_pdf", "read", "todo_write"} <= set(agent.tool_names)

    # Graceful deterministic fallback + Stash offload when OpenRouter fails
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="paper-seed-1",
            title="Scaling Laws",
            doi="10.48550/arXiv.2001.08361",
            source_type="upload",
            source_ref="scaling.pdf",
            content_type="application/pdf",
            page_count=1,
            char_count=len(SAMPLE_PAPER_TEXT),
        ),
        full_text=SAMPLE_PAPER_TEXT,
        pages=[PaperPage(page_number=1, text=SAMPLE_PAPER_TEXT)],
    )
    await paper_store.asave(doc)

    class _FailingAgent:
        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated OpenRouter outage")

    monkeypatch.setattr(
        "app.agents.reference_crawler_agent.build_reference_crawler_agent",
        lambda **_kw: (_FailingAgent(), "meta/muse-ember-1.1"),
    )
    result = await run_reference_crawler_agent(
        settings=cfg, model_factory=factory, paper_store=paper_store, paper_id="paper-seed-1", depth=0, max_refs_per_paper=10
    )
    assert result.status == "completed" and result.model_used == "deterministic-fallback"
    assert len(result.discovered_references) == 3
    assert result.stash_paths["candidates_json_path"].endswith("references_candidates.json")
    # Ephemeral staging directory is automatically cleaned up after the run (zero /tmp leaks).
    assert not Path(result.stash_paths["candidates_json_path"]).exists()


def test_lambda_worker_batch_failures_and_multi_hop_reference_crawl() -> None:
    worker = load_worker_module()

    class _FakeTable:
        def __init__(self) -> None:
            self.updates: list[dict[str, Any]] = []
            self.rows: dict[tuple[str, str], dict[str, Any]] = {
                ("BATCHJOB#job-crawl-1", "META"): {
                    "PK": "BATCHJOB#job-crawl-1",
                    "SK": "META",
                    "cancelled": False,
                    "crawled_paper_ids": [],
                    "job_meta_json": json.dumps(
                        {"job_id": "job-crawl-1", "job_type": "reference_crawl", "seed_paper_title": "Seed", "max_depth": 3, "max_papers": 50}
                    ),
                }
            }

        def get_item(self, Key: dict[str, str]) -> dict[str, Any]:
            row = self.rows.get((Key["PK"], Key["SK"]))
            return {"Item": row} if row else {}

        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": list(self.rows.values())}

        def update_item(self, **kwargs: Any) -> None:
            self.updates.append(kwargs)
            key = kwargs["Key"]
            row = self.rows.setdefault((key["PK"], key["SK"]), dict(key))
            vals = kwargs.get("ExpressionAttributeValues", {})
            if ":cids" in vals:
                row["crawled_paper_ids"] = vals[":cids"]
            if ":st" in vals:
                row["status"] = vals[":st"]

        def batch_writer(self) -> Any:
            table = self

            class _W:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *_a: Any) -> None:
                    return None

                def put_item(self, Item: dict[str, Any]) -> None:
                    table.rows[(Item["PK"], Item["SK"])] = Item

            return _W()

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs.get("contentType") == "application/json" and kwargs.get("accept") == "application/json"
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            if payload.get("action") == "crawl_references":
                body = {
                    "crawl_result": {
                        "status": "completed",
                        "paper_id": payload["paper_id"],
                        "paper_title": "Seed",
                        "discovered_references": [
                            {"title": "Attention", "arxiv_id": "1706.03762", "url": "https://arxiv.org/abs/1706.03762"},
                            {"title": "Chinchilla", "arxiv_id": "2203.15556", "url": "https://arxiv.org/abs/2203.15556"},
                        ],
                    }
                }
                return {"response": io.BytesIO(json.dumps(body).encode("utf-8"))}
            url = payload.get("url", "")
            if "paywall" in url:
                return {"response": io.BytesIO(json.dumps({"ingestion": {"status": "paywalled", "message": "Locked"}, "paper": None}).encode())}
            if "throttle" in url:
                raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "Rate exceeded"}}, "InvokeAgentRuntime")
            return {"response": io.BytesIO(json.dumps({"ingestion": {"status": "ingested", "message": "Saved"}, "paper": {"paper_id": "p-hop", "title": "Saved"}}).encode())}

    class _FakeSQS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        def send_message_batch(self, QueueUrl: str, Entries: list[dict[str, Any]]) -> None:
            self.sent.extend(json.loads(e["MessageBody"]) for e in Entries)

    table, ac, sqs = _FakeTable(), _FakeAgentCore(), _FakeSQS()
    arn = "arn:aws:bedrock-agentcore:eu-north-1:123:runtime/r"
    q_url = "https://sqs.eu-north-1.amazonaws.com/123/q"

    # 1. Reading-list records: saved -> ok, paywalled -> ok (no retry), throttling -> raises for SQS retry
    worker.process_record({"body": json.dumps({"job_id": "j1", "item_id": "i1", "index": 0, "url": "https://ex/saved"})}, table=table, agentcore_client=ac, agent_runtime_arn=arn)
    assert table.updates[-1]["ExpressionAttributeValues"][":st"] == "saved"

    worker.process_record({"body": json.dumps({"job_id": "j1", "item_id": "i2", "index": 1, "url": "https://ex/paywall"})}, table=table, agentcore_client=ac, agent_runtime_arn=arn)
    assert table.updates[-1]["ExpressionAttributeValues"][":st"] == "paywalled"

    with pytest.raises(ClientError):
        worker.process_record({"body": json.dumps({"job_id": "j1", "item_id": "i3", "index": 2, "url": "https://ex/throttle"})}, table=table, agentcore_client=ac, agent_runtime_arn=arn)
    assert table.updates[-1]["ExpressionAttributeValues"][":st"] == "queued"

    # 2. Multi-hop crawl_references (depth 0 -> enqueues 2 depth-1 acquire_paper -> depth-1 crawl_references)
    worker.process_record(
        {"body": json.dumps({"task_type": "crawl_references", "job_type": "reference_crawl", "job_id": "job-crawl-1", "user_id": "u1", "paper_id": "seed-1", "paper_title": "Seed", "depth": 0, "max_depth": 3, "max_papers": 50, "max_refs_per_paper": 20})},
        table=table,
        agentcore_client=ac,
        agent_runtime_arn=arn,
        sqs_client=sqs,
        queue_url=q_url,
    )
    assert len(sqs.sent) == 2 and all(m["task_type"] == "acquire_paper" and m["depth"] == 1 for m in sqs.sent)

    hop1_msg = sqs.sent[0]
    sqs.sent.clear()
    worker.process_record({"body": json.dumps(hop1_msg)}, table=table, agentcore_client=ac, agent_runtime_arn=arn, sqs_client=sqs, queue_url=q_url)
    assert len(sqs.sent) == 1 and sqs.sent[0]["task_type"] == "crawl_references" and sqs.sent[0]["depth"] == 1


def test_bff_link_and_multi_paper_auto_crawl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123456789012/q")
    monkeypatch.setenv("CRAWL_MAX_ACTIVE_JOBS", "3")
    paper_store = create_local_dynamodb_paper_store(tmp_path / "papers")

    sent_single: list[dict[str, Any]] = []
    sent_batches: list[list[dict[str, Any]]] = []

    class FakeSqs:
        def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            sent_single.append(json.loads(MessageBody))
            return {"MessageId": "m-single"}

        def send_message_batch(self, *, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            sent_batches.append([json.loads(e["MessageBody"]) for e in Entries])
            return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}

    class FakeRuntime:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            if payload.get("stream"):
                if payload["action"] == "ingest_link":
                    done_ev = {
                        "type": "done",
                        "status": "ingested",
                        "paper": {
                            "paper_id": "p-link-stream-1",
                            "title": "Link Stream Paper",
                            "source_type": "link",
                            "source_ref": payload["url"],
                            "content_type": "application/pdf",
                            "page_count": 12,
                            "char_count": 8000,
                        },
                        "papers": [
                            {
                                "paper_id": "p-link-stream-1",
                                "title": "Link Stream Paper",
                                "source_type": "link",
                                "source_ref": payload["url"],
                                "content_type": "application/pdf",
                                "page_count": 12,
                                "char_count": 8000,
                            }
                        ],
                    }
                    sse = f"event: done\ndata: {json.dumps(done_ev)}\n\n"
                    return {"contentType": "text/event-stream", "response": io.BytesIO(sse.encode("utf-8"))}

                # Multi-paper upload stream (e.g., screenshot extracting 2 papers + 1 image ignored)
                done_multi = {
                    "type": "done",
                    "status": "ingested",
                    "paper": {
                        "paper_id": "p-multi-1",
                        "title": "First Extracted Paper",
                        "source_type": "upload",
                        "source_ref": "img.jpg",
                        "content_type": "application/pdf",
                        "page_count": 10,
                        "char_count": 6000,
                    },
                    "papers": [
                        {
                            "paper_id": "p-multi-1",
                            "title": "First Extracted Paper",
                            "source_type": "upload",
                            "source_ref": "img.jpg",
                            "content_type": "application/pdf",
                            "page_count": 10,
                            "char_count": 6000,
                        },
                        {
                            "paper_id": "p-multi-2",
                            "title": "Second Extracted Paper",
                            "source_type": "upload",
                            "source_ref": "img.jpg",
                            "content_type": "application/pdf",
                            "page_count": 15,
                            "char_count": 9000,
                        },
                        {
                            "paper_id": "p-img-skip",
                            "title": "Image Only",
                            "source_type": "upload",
                            "source_ref": "img.jpg",
                            "content_type": "image/jpeg",
                            "page_count": 1,
                            "char_count": 100,
                        },
                    ],
                }
                sse = f"event: done\ndata: {json.dumps(done_multi)}\n\n"
                return {"contentType": "text/event-stream", "response": io.BytesIO(sse.encode("utf-8"))}

            resp = {
                "response": "Ingested",
                "ingestion": {"status": "ingested", "message": "Saved."},
                "paper": {
                    "paper_id": "p-link-sync-1",
                    "title": "Link Sync Paper",
                    "source_type": "link",
                    "source_ref": payload["url"],
                    "content_type": "application/pdf",
                    "page_count": 10,
                    "char_count": 5000,
                },
            }
            return {"contentType": "application/json", "response": io.BytesIO(json.dumps(resp).encode("utf-8"))}

    app = create_bff_app(
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=False,
        agentcore_client=FakeRuntime(),
        paper_store=paper_store,
        batch_job_store=LocalBatchJobStore(tmp_path / "jobs"),
        sqs_client=FakeSqs(),
        auto_crawl_references=True,
    )
    client = TestClient(app)

    # 1. Sync POST /api/papers/link auto-triggers crawl with defaults (depth=1, max_papers=200, max_refs=200)
    r_sync = client.post("/api/papers/link", json={"url": "https://arxiv.org/pdf/2609.09233"})
    assert r_sync.status_code == 200 and r_sync.json()["paper_id"] == "p-link-sync-1"
    assert len(sent_single) == 1
    assert sent_single[0]["task_type"] == "crawl_references"
    assert sent_single[0]["paper_id"] == "p-link-sync-1"
    assert sent_single[0]["max_depth"] == 1 and sent_single[0]["max_papers"] == 200 and sent_single[0]["max_refs_per_paper"] == 200

    # 2. Streaming POST /api/papers/link/stream emits batch_job_created and enqueues crawl_references
    r_stream = client.post("/api/papers/link/stream", json={"url": "https://www.alphaxiv.org/abs/2612.13801"})
    assert r_stream.status_code == 200
    assert "event: batch_job_created" in r_stream.text
    assert len(sent_single) == 2 and sent_single[1]["paper_id"] == "p-link-stream-1"

    # 3. Multi-paper upload stream creates ONE shared crawl job with hop-0 messages for BOTH PDFs (skipping image)
    r_multi = client.post("/api/papers/upload/stream", files={"file": ("shot.jpg", b"\xff\xd8\xff", "image/jpeg")})
    assert r_multi.status_code == 200 and "event: batch_job_created" in r_multi.text
    assert len(sent_batches) == 1
    seeded_ids = [m["paper_id"] for m in sent_batches[0]]
    assert seeded_ids == ["p-multi-1", "p-multi-2"]
    assert sent_batches[0][0]["job_id"] == sent_batches[0][1]["job_id"]


def test_worker_scalable_atomic_dedup_budget_release_and_catalog_precheck() -> None:
    import concurrent.futures
    import hashlib
    import threading

    worker = load_worker_module()

    class _AtomicDdbTable:
        """Thread-safe fake DynamoDB table implementing conditional puts and atomic counters."""

        def __init__(self, initial_rows: dict[tuple[str, str], dict[str, Any]]) -> None:
            self.lock = threading.Lock()
            self.rows: dict[tuple[str, str], dict[str, Any]] = dict(initial_rows)

        def get_item(self, Key: dict[str, str], **_kwargs: Any) -> dict[str, Any]:
            with self.lock:
                row = self.rows.get((Key["PK"], Key["SK"]))
                return {"Item": dict(row)} if row else {}

        def put_item(self, Item: dict[str, Any], ConditionExpression: str | None = None) -> None:
            with self.lock:
                k = (Item["PK"], Item["SK"])
                if ConditionExpression == "attribute_not_exists(PK)" and k in self.rows:
                    raise ClientError(
                        {"Error": {"Code": "ConditionalCheckFailedException", "Message": "Exists"}},
                        "PutItem",
                    )
                self.rows[k] = dict(Item)

        def delete_item(self, Key: dict[str, str]) -> None:
            with self.lock:
                self.rows.pop((Key["PK"], Key["SK"]), None)

        def update_item(self, **kwargs: Any) -> dict[str, Any]:
            with self.lock:
                key = kwargs["Key"]
                k = (key["PK"], key["SK"])
                row = self.rows.setdefault(k, dict(key))
                vals = kwargs.get("ExpressionAttributeValues", {})
                cond = kwargs.get("ConditionExpression", "")
                expr = kwargs.get("UpdateExpression", "")

                if "cancelled = :false" in cond and row.get("cancelled") is True:
                    raise ClientError(
                        {"Error": {"Code": "ConditionalCheckFailedException", "Message": "Cancelled"}},
                        "UpdateItem",
                    )
                if "active_count < :max_papers" in cond and int(row.get("active_count", 0)) >= int(vals[":max_papers"]):
                    raise ClientError(
                        {"Error": {"Code": "ConditionalCheckFailedException", "Message": "Budget full"}},
                        "UpdateItem",
                    )
                if "total_dispatched < :hard_cap" in cond and int(row.get("total_dispatched", 0)) >= int(vals[":hard_cap"]):
                    raise ClientError(
                        {"Error": {"Code": "ConditionalCheckFailedException", "Message": "Hard cap"}},
                        "UpdateItem",
                    )
                if "active_count > :zero" in cond and int(row.get("active_count", 0)) <= 0:
                    raise ClientError(
                        {"Error": {"Code": "ConditionalCheckFailedException", "Message": "Zero"}},
                        "UpdateItem",
                    )

                if "ADD next_index :one" in expr:
                    row["next_index"] = int(row.get("next_index", 0)) + 1
                    row["active_count"] = int(row.get("active_count", 0)) + 1
                    row["total_dispatched"] = int(row.get("total_dispatched", 0)) + 1
                elif "ADD active_count :neg_one" in expr:
                    row["active_count"] = int(row.get("active_count", 0)) - 1
                if "list_append" in expr and ":new_pid" in vals:
                    row["crawled_paper_ids"] = [*list(row.get("crawled_paper_ids") or []), *vals[":new_pid"]]
                if ":st" in vals:
                    row["status"] = vals[":st"]

                return {"Attributes": dict(row)}

        def batch_writer(self) -> Any:
            table = self

            class _W:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *_a: Any) -> None:
                    return None

                def put_item(self, Item: dict[str, Any]) -> None:
                    with table.lock:
                        table.rows[(Item["PK"], Item["SK"])] = dict(Item)

            return _W()

    existing_doi = "10.1000/already-saved"
    existing_doi_sk = f"doi/{hashlib.sha256(existing_doi.encode()).hexdigest()}"

    class _FakeCatalogTable:
        def get_item(self, Key: dict[str, str], **_kwargs: Any) -> dict[str, Any]:
            if Key["pk"] == "papers/catalog" and Key["sk"] in {"arxiv/1706.03762", existing_doi_sk}:
                return {"Item": Key}
            return {}

    class _CountingAgentCore:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.crawl_calls: list[str] = []

        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            if payload["action"] == "crawl_references":
                with self.lock:
                    self.crawl_calls.append(payload["paper_id"])
                refs = [
                    # Already in global library (arXiv + DOI) -> skipped via O(1) catalog check
                    {"title": "Attention Is All You Need", "arxiv_id": "1706.03762", "url": "https://arxiv.org/abs/1706.03762"},
                    {"title": "Already Saved By DOI", "doi": existing_doi, "url": f"https://doi.org/{existing_doi}"},
                ]
                for i in range(1, 10):
                    refs.append({"title": f"Shared Reference Paper {i}", "arxiv_id": f"2501.{i:05d}", "url": f"https://arxiv.org/abs/2501.{i:05d}"})
                return {"response": io.BytesIO(json.dumps({"crawl_result": {"paper_title": "Seed", "discovered_references": refs}}).encode())}
            # acquire_paper rejects "reject-me" so its slot is released
            if "reject" in payload.get("url", ""):
                return {"response": io.BytesIO(json.dumps({"ingestion": {"status": "rejected", "message": "Not a paper"}}).encode())}
            return {"response": io.BytesIO(json.dumps({"ingestion": {"status": "ingested"}, "paper": {"paper_id": "p-new", "title": "Saved"}}).encode())}

    class _RetryingSqs:
        def __init__(self) -> None:
            self.lock = threading.Lock()
            self.sent_entries: list[dict[str, Any]] = []
            self.failed_once = False

        def send_message_batch(self, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            with self.lock:
                if not self.failed_once and len(Entries) > 1:
                    self.failed_once = True
                    # Simulate partial failure of entry 0 once -> worker must retry it!
                    self.sent_entries.extend(Entries[1:])
                    return {"Successful": [{"Id": e["Id"]} for e in Entries[1:]], "Failed": [{"Id": Entries[0]["Id"], "Code": "InternalError"}]}
                self.sent_entries.extend(Entries)
                return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}

    job_id = "job-scale-1"
    table = _AtomicDdbTable(
        {
            (f"BATCHJOB#{job_id}", "META"): {
                "PK": f"BATCHJOB#{job_id}",
                "SK": "META",
                "cancelled": False,
                "crawled_paper_ids": [],
                "next_index": 0,
                "active_count": 0,
                "total_dispatched": 0,
                "max_papers": 6,
                "job_meta_json": json.dumps({"job_id": job_id, "job_type": "reference_crawl", "max_depth": 3, "max_papers": 6}),
            }
        }
    )
    catalog = _FakeCatalogTable()
    ac = _CountingAgentCore()
    sqs = _RetryingSqs()
    arn = "arn:aws:bedrock-agentcore:eu-north-1:123:runtime/r"
    q_url = "https://sqs.eu-north-1.amazonaws.com/123/q"

    # 1. Run 4 concurrent Lambdas: 2 for the same paper_id (must dedup crawl) + 2 for other seeds sharing identical refs
    records = [
        {"body": json.dumps({"task_type": "crawl_references", "job_id": job_id, "paper_id": "seed-A", "depth": 0, "max_depth": 3, "max_papers": 6})},
        {"body": json.dumps({"task_type": "crawl_references", "job_id": job_id, "paper_id": "seed-A", "depth": 0, "max_depth": 3, "max_papers": 6})},
        {"body": json.dumps({"task_type": "crawl_references", "job_id": job_id, "paper_id": "seed-B", "depth": 0, "max_depth": 3, "max_papers": 6})},
        {"body": json.dumps({"task_type": "crawl_references", "job_id": job_id, "paper_id": "seed-C", "depth": 0, "max_depth": 3, "max_papers": 6})},
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                worker.process_record,
                rec,
                table=table,
                agentcore_client=ac,
                agent_runtime_arn=arn,
                sqs_client=sqs,
                queue_url=q_url,
                catalog_table=catalog,
            )
            for rec in records
        ]
        for f in futs:
            f.result()

    # seed-A crawled at most once despite duplicate message; total items strictly capped at max_papers=6 with unique indexes 0..5
    assert ac.crawl_calls.count("seed-A") == 1
    item_rows = [v for (pk, sk), v in table.rows.items() if pk == f"BATCHJOB#{job_id}" and sk.startswith("ITEM#")]
    assert len(item_rows) == 6
    assert sorted(int(r["index"]) for r in item_rows) == [0, 1, 2, 3, 4, 5]
    # Global library items (1706.03762 and existing_doi) were skipped before reserving budget!
    sent_bodies = [json.loads(e["MessageBody"]) for e in sqs.sent_entries]
    assert len(sent_bodies) == 6
    assert all(m["arxiv_id"] != "1706.03762" and m["doi"] != existing_doi for m in sent_bodies)
    # Burst staggering is asserted deterministically in test_sqs_fanout_staggers_bursts_and_retries:
    # here the 6 slots can be split across threads, so no single call may exceed the >5 threshold.

    # 2. Early budget short-circuit: budget is full (active_count == 6), so crawl_references does NOT call AgentCore!
    prev_calls = len(ac.crawl_calls)
    worker.process_record(
        {"body": json.dumps({"task_type": "crawl_references", "job_id": job_id, "paper_id": "seed-D", "depth": 1, "max_depth": 3, "max_papers": 6})},
        table=table,
        agentcore_client=ac,
        agent_runtime_arn=arn,
        sqs_client=sqs,
        queue_url=q_url,
        catalog_table=catalog,
    )
    assert len(ac.crawl_calls) == prev_calls

    # 3. Rejected acquire_paper releases 1 active budget slot -> seed-D can now crawl and enqueue 1 replacement paper!
    worker.process_record(
        {"body": json.dumps({"task_type": "acquire_paper", "job_type": "reference_crawl", "job_id": job_id, "item_id": "item-x", "index": 0, "url": "https://ex/reject-me", "depth": 1, "max_depth": 3, "max_papers": 6})},
        table=table,
        agentcore_client=ac,
        agent_runtime_arn=arn,
        sqs_client=sqs,
        queue_url=q_url,
        catalog_table=catalog,
    )
    assert table.rows[(f"BATCHJOB#{job_id}", "META")]["active_count"] == 5

    worker.process_record(
        {"body": json.dumps({"task_type": "crawl_references", "job_id": job_id, "paper_id": "seed-D", "depth": 1, "max_depth": 3, "max_papers": 6})},
        table=table,
        agentcore_client=ac,
        agent_runtime_arn=arn,
        sqs_client=sqs,
        queue_url=q_url,
        catalog_table=catalog,
    )
    assert len(ac.crawl_calls) == prev_calls + 1
    assert table.rows[(f"BATCHJOB#{job_id}", "META")]["active_count"] == 6
    assert table.rows[(f"BATCHJOB#{job_id}", "META")]["total_dispatched"] == 7


def test_worker_handles_background_cross_paper_synthesis_in_isolated_session() -> None:
    """SQS worker dispatches cross_paper_synthesis to a dedicated AgentCore session and retries transient errors."""
    import io

    from botocore.exceptions import ClientError

    worker = load_worker_module()
    invocations: list[dict[str, Any]] = []

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            invocations.append(
                {
                    "session_id": kwargs["runtimeSessionId"],
                    "payload": payload,
                }
            )
            if payload.get("paper_id") == "paper-throttle":
                raise ClientError(
                    {"Error": {"Code": "ThrottlingException", "Message": "Slow down"}},
                    "InvokeAgentRuntime",
                )
            if payload.get("paper_id") == "paper-bad":
                raise ValueError("non-transient failure")
            body = json.dumps(
                {
                    "response": "Cross-paper check complete",
                    "cross_paper_synthesis": {
                        "paper_id": payload["paper_id"],
                        "combined_facts_created": 2,
                        "superseded_fact_ids": ["f-old-1"],
                    },
                }
            ).encode("utf-8")
            return {"response": io.BytesIO(body)}

    ac = _FakeAgentCore()
    arn = "arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa"

    # 1. Normal background cross_paper_synthesis invocation uses an isolated >=33-char xpaper session
    worker.process_record(
        {
            "body": json.dumps(
                {
                    "task_type": "cross_paper_synthesis",
                    "paper_id": "paper-42",
                    "user_id": "u-9",
                    "parent_trace_id": "trace-abc",
                    "trigger": "ingest_upload",
                }
            )
        },
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )
    assert len(invocations) == 1
    assert invocations[0]["session_id"].startswith("xpaper-paper-42-")
    assert len(invocations[0]["session_id"]) >= 33
    assert invocations[0]["payload"]["action"] == "cross_paper_synthesis"
    assert invocations[0]["payload"]["paper_id"] == "paper-42"
    assert invocations[0]["payload"]["metadata"]["parent_trace_id"] == "trace-abc"

    # 2. Transient AgentCore throttling re-raises so SQS retries via partial batch failures
    with pytest.raises(ClientError):
        worker.process_record(
            {"body": json.dumps({"task_type": "cross_paper_synthesis", "paper_id": "paper-throttle"})},
            table=None,
            agentcore_client=ac,
            agent_runtime_arn=arn,
        )

    # 3. Non-transient failure is logged and swallowed so poison records do not retry forever
    worker.process_record(
        {"body": json.dumps({"task_type": "cross_paper_synthesis", "paper_id": "paper-bad"})},
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )


@pytest.mark.parametrize(
    ("message", "retried"),
    [
        (
            "Runtime initialization time exceeded. Please make sure that initialization "
            "completes in 120s.",
            True,
        ),
        ("Received error (422) from runtime.", False),
    ],
)
def test_worker_retries_synthesis_when_agentcore_session_is_lost(
    monkeypatch: pytest.MonkeyPatch, message: str, retried: bool
) -> None:
    """A lost session goes back to SQS; other runtime errors are not retried."""
    worker = load_worker_module()

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **_kwargs: Any) -> dict[str, Any]:
            raise ClientError(
                {
                    "Error": {"Code": "RuntimeClientError", "Message": message},
                    "ResponseMetadata": {"HTTPStatusCode": 424},
                },
                "InvokeAgentRuntime",
            )

    monkeypatch.setenv("DYNAMODB_TABLE_NAME", "t")
    monkeypatch.setenv("AGENT_RUNTIME_ARN", "arn:aws:bedrock-agentcore:eu-north-1:1:runtime/x")
    monkeypatch.setattr(worker, "_get_ddb_table", lambda *_a: None)
    monkeypatch.setattr(worker, "_get_catalog_table", lambda *_a: None)
    monkeypatch.setattr(worker, "_get_sqs_client", lambda *_a: None)
    monkeypatch.setattr(worker, "_get_agentcore_client", lambda *_a: _FakeAgentCore())

    body = json.dumps({"task_type": "cross_paper_synthesis", "paper_id": "paper-lost"})
    result = worker.handler({"Records": [{"messageId": "m-1", "body": body}]})
    expected = [{"itemIdentifier": "m-1"}] if retried else []
    assert result == {"batchItemFailures": expected}


def test_worker_never_reinvokes_agentcore_after_a_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A client-side retry would start the same long job twice."""
    from botocore.exceptions import ReadTimeoutError
    from botocore.httpsession import URLLib3Session

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    worker = load_worker_module()
    monkeypatch.setattr(worker, "_AGENTCORE_CLIENT", None)
    client = worker._get_agentcore_client("eu-north-1")
    sends = 0

    def time_out(_self: Any, request: Any) -> Any:
        nonlocal sends
        sends += 1
        raise ReadTimeoutError(endpoint_url=request.url)

    monkeypatch.setattr(URLLib3Session, "send", time_out)
    with pytest.raises(ReadTimeoutError) as excinfo:
        client.invoke_agent_runtime(
            agentRuntimeArn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/x-abcdefghij",
            runtimeSessionId="s" * 40,
            payload=b"{}",
        )
    assert sends == 1
    assert worker._is_transient_exception(excinfo.value)
    assert client.meta.config.read_timeout < 300  # Lambda timeout


def test_reference_extraction_and_crawl_caps_support_200_refs() -> None:
    from app.agents.reference_crawler_agent import _merge_and_dedup_candidates
    from app.main import InvocationRequest
    from paper_core.references import extract_reference_candidates

    lines = ["References"]
    for i in range(1, 136):
        lines.append(
            f"[{i}] Author {i}. Paper Title Number {i} on Agent Systems. "
            f"arXiv:2601.{i:05d}, 2026."
        )
    text = "\n".join(lines)

    res = extract_reference_candidates(text, max_refs=200)
    assert res.total_detected == 135
    assert len(res.candidates) == 135
    assert res.truncated_count == 0

    merged = _merge_and_dedup_candidates([], res.candidates, exclude_keys=set(), max_refs=200)
    assert len(merged) == 135

    req = InvocationRequest(action="crawl_references", paper_id="seed-1", max_refs_per_paper=200)
    assert req.max_refs_per_paper == 200


def test_worker_stops_agentcore_sessions_fail_open() -> None:
    worker = load_worker_module()
    stopped: list[tuple[str, str]] = []
    raise_on_stop = False

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            return {"response": io.BytesIO(json.dumps({"response": f"ok:{body['action']}"}).encode("utf-8"))}

        def stop_runtime_session(self, **kwargs: Any) -> dict[str, Any]:
            stopped.append((kwargs["agentRuntimeArn"], kwargs["runtimeSessionId"]))
            if raise_on_stop:
                raise RuntimeError("stop throttled")
            return {}

    ac = _FakeAgentCore()
    arn = "arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test"

    worker.process_record(
        {"body": json.dumps({"task_type": "extract_facts", "paper_id": "p-1", "user_id": "u-1"})},
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )
    worker.process_record(
        {"body": json.dumps({"task_type": "cross_paper_synthesis", "paper_id": "p-1"})},
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )
    worker.process_record(
        {"body": json.dumps({"task_type": "crawl_references", "paper_id": "p-1", "depth": 0, "max_depth": 1})},
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )
    worker.process_record(
        {"body": json.dumps({"task_type": "acquire_paper", "url": "https://arxiv.org/abs/2401.00001"})},
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )
    assert len(stopped) == 4
    assert all(a == arn and len(sid) >= 33 for a, sid in stopped)

    # Stop failure must fail open and never fail an already-completed worker record.
    raise_on_stop = True
    worker.process_record(
        {"body": json.dumps({"task_type": "extract_facts", "paper_id": "p-2", "user_id": "u-1"})},
        table=None,
        agentcore_client=ac,
        agent_runtime_arn=arn,
    )
    assert len(stopped) == 5


def test_sqs_fanout_staggers_bursts_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fan-outs above 5 messages get DelaySeconds; partially failed entries are re-sent once."""
    worker = load_worker_module()
    monkeypatch.setattr(worker.time, "sleep", lambda _s: None)

    class _Sqs:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, Any]]] = []

        def send_message_batch(self, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            self.calls.append(Entries)
            if len(self.calls) == 1:
                return {"Failed": [{"Id": Entries[0]["Id"], "Code": "InternalError"}]}
            return {"Failed": []}

    sqs = _Sqs()
    worker._send_sqs_messages(sqs, "https://q", [f"m{i}" for i in range(6)], stagger_seconds=12)
    first = sqs.calls[0]
    assert [e.get("DelaySeconds", 0) for e in first] == [0, 2, 4, 7, 9, 12]
    assert [e["Id"] for e in sqs.calls[1]] == ["msg-0"]

    small = _Sqs()
    worker._send_sqs_messages(small, "https://q", ["a", "b"], stagger_seconds=12)
    assert all("DelaySeconds" not in e for e in small.calls[0])


def test_unlimited_crawl_queue_and_dedicated_crawl_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CRAWL_MAX_ACTIVE_JOBS=0 allows queuing unlimited crawl jobs onto REFERENCE_CRAWL_QUEUE_URL."""
    fast_q = "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-ingestion-queue"
    crawl_q = "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-reference-crawl-queue"
    monkeypatch.setenv("INGESTION_QUEUE_URL", fast_q)
    monkeypatch.setenv("REFERENCE_CRAWL_QUEUE_URL", crawl_q)
    monkeypatch.setenv("CRAWL_MAX_ACTIVE_JOBS", "0")
    monkeypatch.setenv("CRAWL_WORKER_MAX_CONCURRENCY", "2")
    monkeypatch.delenv("CRAWL_MAX_ACTIVE_JOBS_GLOBAL", raising=False)

    paper_store = create_local_dynamodb_paper_store(tmp_path / "papers")
    job_store = LocalBatchJobStore(tmp_path / "jobs")
    for idx in range(6):
        doc = parse_paper_bytes(
            f"Sample research content for paper {idx}.".encode(),
            filename=f"seed_{idx}.txt",
        )
        doc.metadata.paper_id = f"p-unbounded-{idx}"
        doc.metadata.title = f"Unbounded Seed Paper {idx}"
        paper_store.save(doc)

    sent_records: list[tuple[str, dict[str, Any]]] = []

    class _FakeSqs:
        def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            sent_records.append((QueueUrl, json.loads(MessageBody)))
            return {"MessageId": f"m-{len(sent_records)}"}

        def send_message_batch(self, *, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            for entry in Entries:
                sent_records.append((QueueUrl, json.loads(entry["MessageBody"])))
            return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}

    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa",
        require_auth=False,
        agentcore_client=type("R", (), {"invoke_agent_runtime": lambda self, **kw: {"response": b"{}"}})(),
        paper_store=paper_store,
        batch_job_store=job_store,
        sqs_client=_FakeSqs(),
    )
    client = TestClient(app)

    # Queue 6 concurrent crawl jobs back-to-back; none should be skipped or rate-limited (429).
    for idx in range(6):
        resp = client.post(
            f"/api/papers/p-unbounded-{idx}/crawl-references",
            json={"max_depth": 1, "max_papers": 50, "max_refs_per_paper": 50},
        )
        assert resp.status_code == 200, resp.text
        job = resp.json()
        assert job["status"] == "running"
        assert job["max_concurrency"] == 2

    assert len(sent_records) == 6
    assert all(q_url == crawl_q for q_url, _ in sent_records)
    assert all(msg["task_type"] == "crawl_references" for _, msg in sent_records)

    # Worker fans out crawl_references -> acquire_paper AND next-hop crawl_references to crawl_queue_url.
    worker = load_worker_module()

    class _FakeTable:
        def __init__(self) -> None:
            self.rows: dict[tuple[str, str], dict[str, Any]] = {
                ("BATCHJOB#crawl-route-1", "META"): {
                    "PK": "BATCHJOB#crawl-route-1",
                    "SK": "META",
                    "cancelled": False,
                    "crawled_paper_ids": [],
                    "job_meta_json": json.dumps(
                        {
                            "job_id": "crawl-route-1",
                            "job_type": "reference_crawl",
                            "seed_paper_title": "Seed",
                            "max_depth": 2,
                            "max_papers": 10,
                        }
                    ),
                }
            }

        def get_item(self, Key: dict[str, str]) -> dict[str, Any]:
            row = self.rows.get((Key["PK"], Key["SK"]))
            return {"Item": row} if row else {}

        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": list(self.rows.values())}

        def update_item(self, **kwargs: Any) -> None:
            key = kwargs["Key"]
            row = self.rows.setdefault((key["PK"], key["SK"]), dict(key))
            vals = kwargs.get("ExpressionAttributeValues", {})
            if ":cids" in vals:
                row["crawled_paper_ids"] = vals[":cids"]
            if ":st" in vals:
                row["status"] = vals[":st"]

        def batch_writer(self) -> Any:
            tbl = self

            class _W:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *_a: Any) -> None:
                    return None

                def put_item(self, Item: dict[str, Any]) -> None:
                    tbl.rows[(Item["PK"], Item["SK"])] = Item

            return _W()

    class _WorkerAc:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            body = json.loads(kwargs["payload"].decode("utf-8"))
            if body["action"] == "crawl_references":
                payload = {
                    "crawl_result": {
                        "status": "completed",
                        "paper_id": body["paper_id"],
                        "paper_title": "Seed",
                        "discovered_references": [
                            {
                                "title": "Ref Paper A",
                                "arxiv_id": "2401.11111",
                                "url": "https://arxiv.org/abs/2401.11111",
                            }
                        ],
                    }
                }
                return {"response": io.BytesIO(json.dumps(payload).encode("utf-8"))}
            payload = {
                "ingestion": {"status": "ingested", "message": "Saved"},
                "paper": {"paper_id": "p-hop-1", "title": "Ref Paper A"},
            }
            return {"response": io.BytesIO(json.dumps(payload).encode("utf-8"))}

    worker_sent: list[tuple[str, dict[str, Any]]] = []

    class _WorkerSqs:
        def send_message(self, *, QueueUrl: str, MessageBody: str, **_kw: Any) -> dict[str, str]:
            worker_sent.append((QueueUrl, json.loads(MessageBody)))
            return {"MessageId": "wm"}

        def send_message_batch(self, *, QueueUrl: str, Entries: list[dict[str, Any]]) -> dict[str, Any]:
            for entry in Entries:
                worker_sent.append((QueueUrl, json.loads(entry["MessageBody"])))
            return {"Successful": [{"Id": e["Id"]} for e in Entries], "Failed": []}

    table = _FakeTable()
    arn = "arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/paper-qa"
    worker.process_record(
        {
            "body": json.dumps(
                {
                    "task_type": "crawl_references",
                    "job_type": "reference_crawl",
                    "job_id": "crawl-route-1",
                    "paper_id": "p-unbounded-0",
                    "paper_title": "Seed",
                    "user_id": "user-1",
                    "depth": 0,
                    "max_depth": 2,
                    "max_papers": 10,
                    "max_refs_per_paper": 10,
                }
            )
        },
        table=table,
        agentcore_client=_WorkerAc(),
        agent_runtime_arn=arn,
        sqs_client=_WorkerSqs(),
        queue_url=fast_q,
        crawl_queue_url=crawl_q,
    )
    assert len(worker_sent) == 1
    assert worker_sent[0][0] == crawl_q
    assert worker_sent[0][1]["task_type"] == "acquire_paper"

    hop_msg = worker_sent[0][1]
    worker_sent.clear()
    worker.process_record(
        {"body": json.dumps(hop_msg)},
        table=table,
        agentcore_client=_WorkerAc(),
        agent_runtime_arn=arn,
        sqs_client=_WorkerSqs(),
        queue_url=fast_q,
        crawl_queue_url=crawl_q,
    )
    assert len(worker_sent) == 1
    assert worker_sent[0][0] == crawl_q
    assert worker_sent[0][1]["task_type"] == "crawl_references"


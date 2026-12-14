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
    assert model_used == "meta/muse-ember-1.1:free"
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
    paper_store.save(doc)

    class _FailingAgent:
        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated OpenRouter outage")

    monkeypatch.setattr(
        "app.agents.reference_crawler_agent.build_reference_crawler_agent",
        lambda **_kw: (_FailingAgent(), "meta/muse-ember-1.1:free"),
    )
    result = await run_reference_crawler_agent(
        settings=cfg, model_factory=factory, paper_store=paper_store, paper_id="paper-seed-1", depth=0, max_refs_per_paper=10
    )
    assert result.status == "completed" and result.model_used == "deterministic-fallback"
    assert len(result.discovered_references) == 3
    assert Path(result.stash_paths["candidates_json_path"]).exists()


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

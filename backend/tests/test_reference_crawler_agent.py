"""Tests for the reference_crawler_agent, reference extraction, durable crawl jobs, SQS worker, and BFF auto-crawl."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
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
from fastapi.testclient import TestClient
from paper_core.batch_jobs import (
    BatchIngestionJob,
    BatchPaperItem,
    LocalBatchJobStore,
)
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.models import PaperDocument, PaperMetadata, PaperPage
from paper_core.references import (
    candidate_dedup_keys,
    extract_reference_candidates,
)

BFF_MAIN_PATH = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
_bff_spec = importlib.util.spec_from_file_location("bff_main_refcrawl_test", BFF_MAIN_PATH)
assert _bff_spec is not None and _bff_spec.loader is not None
_bff_mod = importlib.util.module_from_spec(_bff_spec)
sys.modules["bff_main_refcrawl_test"] = _bff_mod
_bff_spec.loader.exec_module(_bff_mod)
create_bff_app = _bff_mod.create_app

WORKER_PATH = Path(__file__).resolve().parents[1] / "worker" / "ingestion_worker.py"


def _load_worker_module() -> Any:
    spec = importlib.util.spec_from_file_location("ingestion_worker_refcrawl", WORKER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SAMPLE_PAPER_TEXT = """# Scaling Laws for Neural Language Models

## Abstract
We study empirical scaling laws for language model performance on the cross-entropy loss.

## References
[1] Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention Is All You Need. NeurIPS 2017. arXiv:1706.03762
[2] Brown, T., Mann, B., Ryder, N., et al. (2020). Language Models are Few-Shot Learners. doi: 10.48550/arXiv.2005.14165
[3] Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). Training Compute-Optimal Large Language Models. https://arxiv.org/abs/2203.15556
[4] Video Tutorial on Transformers. https://www.youtube.com/watch?v=abc12345
[5] Vaswani, A. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
"""


def test_extract_reference_candidates_dedups_and_filters_non_papers() -> None:
    res = extract_reference_candidates(SAMPLE_PAPER_TEXT, max_refs=20)
    assert res.total_detected == 3
    assert len(res.candidates) == 3
    arxiv_ids = {c.arxiv_id for c in res.candidates if c.arxiv_id}
    dois = {c.doi for c in res.candidates if c.doi}
    assert "1706.03762" in arxiv_ids
    assert "2203.15556" in arxiv_ids
    assert "10.48550/arxiv.2005.14165" in dois
    # YouTube link should be excluded and duplicate Vaswani entry deduped
    assert all("youtube.com" not in c.url for c in res.candidates)


def test_extract_reference_candidates_excludes_seed_paper() -> None:
    exclude = candidate_dedup_keys(arxiv_id="1706.03762")
    res = extract_reference_candidates(SAMPLE_PAPER_TEXT, max_refs=20, exclude_keys=exclude)
    assert all(c.arxiv_id != "1706.03762" for c in res.candidates)
    assert len(res.candidates) == 2


def test_local_batch_job_store_reference_crawl_caps_dedup_and_cancel(tmp_path: Path) -> None:
    store = LocalBatchJobStore(tmp_path)
    job = store.create_job(
        BatchIngestionJob(
            user_id="u1",
            filename="References: Seed Paper",
            job_type="reference_crawl",
            seed_paper_id="seed-1",
            seed_paper_title="Seed Paper Title",
            max_depth=2,
            max_papers=3,
            max_refs_per_paper=10,
            status="running",
        )
    )
    assert job.status == "running"

    # Append 4 candidates (1 duplicate, 1 over depth, 2 valid + 1 valid) -> budget max_papers=3
    appended = store.append_items(
        job.job_id,
        [
            BatchPaperItem(index=0, url="https://arxiv.org/abs/1706.03762", title="Attention Is All You Need", depth=1),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/1706.03762", title="Attention Is All You Need", depth=1),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2203.15556", title="Chinchilla Scaling", depth=1),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2302.13971", title="LLaMA", depth=3),  # > max_depth=2
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2005.14165", title="GPT-3 Paper", depth=2),
            BatchPaperItem(index=0, url="https://arxiv.org/abs/2303.08774", title="GPT-4 Technical Report", depth=2),
        ],
        crawled_paper_id="seed-1",
    )
    assert len(appended) == 3
    assert [it.index for it in appended] == [0, 1, 2]

    loaded = store.get_job(job.job_id)
    assert loaded is not None
    assert loaded.total_items == 3
    assert loaded.current_depth == 2
    assert "seed-1" in loaded.crawled_paper_ids

    # Cancel job -> marks queued items cancelled and blocks further appends
    cancelled = store.cancel_job(job.job_id)
    assert cancelled is not None
    assert cancelled.cancelled is True
    assert cancelled.status == "cancelled"
    assert cancelled.cancelled_count == 3
    assert store.is_job_cancelled(job.job_id) is True

    after_cancel = store.append_items(
        job.job_id,
        [BatchPaperItem(index=0, url="https://arxiv.org/abs/2401.99999", title="Late Paper", depth=1)],
    )
    assert after_cancel == []


def test_reference_crawler_model_default_and_agent_plugins(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=str(tmp_path / "data"),
        openrouter_api_key="sk-or-test-key",
        enable_stash=False,
        enable_todos=True,
    )
    assert cfg.reference_crawler_model_id == "meta/muse-ember-1.1:free"
    assert cfg.reference_crawler_max_depth == 3
    assert cfg.reference_crawler_max_papers == 50
    assert cfg.reference_crawler_max_refs_per_paper == 20

    factory = ModelProviderFactory(cfg)
    model = factory.build(role="reference_crawler")
    assert getattr(model, "config", {}).get("model_id") == "meta/muse-ember-1.1:free"

    paper_store = create_local_dynamodb_paper_store(tmp_path / "data")
    workspace = prepare_stash_workspace(cfg, session_id="test-refcrawl")
    wm = SharedWorkingMemory()
    agent, model_used = build_reference_crawler_agent(
        settings=cfg,
        model_factory=factory,
        paper_store=paper_store,
        working_memory=wm,
        stash_workspace=workspace,
    )
    assert model_used == "meta/muse-ember-1.1:free"
    tool_names = set(agent.tool_names)
    assert "load_paper_references" in tool_names
    assert "record_discovered_references" in tool_names
    assert "lookup_open_access_pdf" in tool_names
    assert "read" in tool_names
    assert "todo_write" in tool_names


@pytest.mark.anyio
async def test_run_reference_crawler_agent_stashes_and_falls_back_deterministically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        data_dir=str(tmp_path / "data"),
        openrouter_api_key="sk-or-test-key",
        enable_stash=False,
        stash_storage_prefix=str(tmp_path / "stash"),
    )
    paper_store = create_local_dynamodb_paper_store(tmp_path / "data")
    doc = PaperDocument(
        metadata=PaperMetadata(
            paper_id="paper-seed-1",
            title="Scaling Laws for Neural Language Models",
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

    # Force agent invocation to fail so we verify graceful deterministic fallback + Stash offload.
    class _FailingAgent:
        async def invoke_async(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated OpenRouter outage")

    monkeypatch.setattr(
        "app.agents.reference_crawler_agent.build_reference_crawler_agent",
        lambda **_kwargs: (_FailingAgent(), "meta/muse-ember-1.1:free"),
    )

    result = await run_reference_crawler_agent(
        settings=cfg,
        model_factory=ModelProviderFactory(cfg),
        paper_store=paper_store,
        paper_id="paper-seed-1",
        depth=0,
        max_refs_per_paper=10,
    )
    assert result.status == "completed"
    assert result.model_used == "deterministic-fallback"
    assert len(result.discovered_references) == 3
    assert Path(result.stash_paths["references_md_path"]).exists()
    assert Path(result.stash_paths["candidates_json_path"]).exists()


def test_worker_crawl_references_and_multi_hop_continuation() -> None:
    worker = _load_worker_module()

    class _FakeTable:
        def __init__(self) -> None:
            self.rows: dict[tuple[str, str], dict[str, Any]] = {
                ("BATCHJOB#job-crawl-1", "META"): {
                    "PK": "BATCHJOB#job-crawl-1",
                    "SK": "META",
                    "cancelled": False,
                    "crawled_paper_ids": [],
                    "job_meta_json": json.dumps(
                        {
                            "job_id": "job-crawl-1",
                            "job_type": "reference_crawl",
                            "seed_paper_title": "Seed Paper",
                            "max_depth": 3,
                            "max_papers": 50,
                        }
                    ),
                }
            }

        def get_item(self, Key: dict[str, str]) -> dict[str, Any]:
            row = self.rows.get((Key["PK"], Key["SK"]))
            return {"Item": row} if row else {}

        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": list(self.rows.values())}

        def update_item(self, Key: dict[str, str], **_kwargs: Any) -> None:
            row = self.rows.setdefault((Key["PK"], Key["SK"]), dict(Key))
            vals = _kwargs.get("ExpressionAttributeValues", {})
            if ":cids" in vals:
                row["crawled_paper_ids"] = vals[":cids"]
            if ":st" in vals:
                row["status"] = vals[":st"]

        def batch_writer(self) -> Any:
            table = self

            class _Writer:
                def __enter__(self) -> Any:
                    return self

                def __exit__(self, *_args: Any) -> None:
                    return None

                def put_item(self, Item: dict[str, Any]) -> None:
                    table.rows[(Item["PK"], Item["SK"])] = Item

            return _Writer()

    class _FakeAgentCore:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            self.calls.append(payload)
            if payload["action"] == "crawl_references":
                body = {
                    "crawl_result": {
                        "status": "completed",
                        "paper_id": payload["paper_id"],
                        "paper_title": "Seed Paper",
                        "discovered_references": [
                            {
                                "title": "Attention Is All You Need",
                                "arxiv_id": "1706.03762",
                                "url": "https://arxiv.org/abs/1706.03762",
                            },
                            {
                                "title": "Chinchilla Scaling Laws",
                                "arxiv_id": "2203.15556",
                                "url": "https://arxiv.org/abs/2203.15556",
                            },
                        ],
                    }
                }
            else:
                body = {
                    "ingestion": {"status": "ingested", "message": "Saved paper."},
                    "paper": {"paper_id": "paper-hop-1", "title": payload.get("title") or "Saved Hop"},
                }
            return {"response": io.BytesIO(json.dumps(body).encode("utf-8"))}

    class _FakeSQS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        def send_message_batch(self, QueueUrl: str, Entries: list[dict[str, Any]]) -> None:
            for e in Entries:
                self.sent.append(json.loads(e["MessageBody"]))

    table = _FakeTable()
    agentcore = _FakeAgentCore()
    sqs = _FakeSQS()

    # Step 1: crawl_references on seed paper (depth 0) -> enqueues 2 acquire_paper items at depth 1
    worker.process_record(
        {
            "body": json.dumps(
                {
                    "task_type": "crawl_references",
                    "job_type": "reference_crawl",
                    "job_id": "job-crawl-1",
                    "user_id": "u1",
                    "paper_id": "seed-1",
                    "paper_title": "Seed Paper",
                    "depth": 0,
                    "max_depth": 3,
                    "max_papers": 50,
                    "max_refs_per_paper": 20,
                }
            )
        },
        table=table,
        agentcore_client=agentcore,
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123:runtime/test",
        sqs_client=sqs,
        queue_url="https://sqs.us-east-1.amazonaws.com/123/q",
    )
    assert len(sqs.sent) == 2
    assert all(m["task_type"] == "acquire_paper" and m["depth"] == 1 for m in sqs.sent)

    # Step 2: acquire_paper for depth-1 item -> saves paper and enqueues depth-1 crawl_references!
    first_item_msg = sqs.sent[0]
    sqs.sent.clear()
    worker.process_record(
        {"body": json.dumps(first_item_msg)},
        table=table,
        agentcore_client=agentcore,
        agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123:runtime/test",
        sqs_client=sqs,
        queue_url="https://sqs.us-east-1.amazonaws.com/123/q",
    )
    assert len(sqs.sent) == 1
    assert sqs.sent[0]["task_type"] == "crawl_references"
    assert sqs.sent[0]["paper_id"] == "paper-hop-1"
    assert sqs.sent[0]["depth"] == 1


def test_bff_upload_auto_triggers_reference_crawl_and_cancel_endpoint(tmp_path: Path) -> None:
    paper_store = create_local_dynamodb_paper_store(tmp_path / "papers")
    batch_store = LocalBatchJobStore(tmp_path / "jobs")
    enqueued_msgs: list[dict[str, Any]] = []

    class _FakeSQS:
        def send_message(self, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            enqueued_msgs.append(json.loads(MessageBody))
            return {"MessageId": "m-1"}

    class _FakeAgentCore:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(kwargs["payload"].decode("utf-8"))
            assert payload["action"] == "ingest_upload"
            resp = {
                "response": "Ingested paper",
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
            return {
                "contentType": "application/json",
                "response": io.BytesIO(json.dumps(resp).encode("utf-8")),
            }

    import os

    os.environ["INGESTION_QUEUE_URL"] = "https://sqs.us-east-1.amazonaws.com/123/test-q"
    try:
        app = create_bff_app(
            agent_runtime_arn="arn:aws:bedrock-agentcore:us-east-1:123:runtime/test",
            require_auth=False,
            agentcore_client=_FakeAgentCore(),
            paper_store=paper_store,
            batch_job_store=batch_store,
            sqs_client=_FakeSQS(),
            auto_crawl_references=True,
        )
    finally:
        os.environ.pop("INGESTION_QUEUE_URL", None)

    client = TestClient(app)
    resp = client.post(
        "/api/papers/upload",
        files={"file": ("seed.pdf", b"%PDF-1.4 fake pdf bytes", "application/pdf")},
    )
    assert resp.status_code == 200
    assert resp.json()["paper_id"] == "p-uploaded-1"

    # Reference crawl job was automatically created & enqueued with Depth 3 / Max 50 / Refs 20
    assert len(enqueued_msgs) == 1
    assert enqueued_msgs[0]["task_type"] == "crawl_references"
    assert enqueued_msgs[0]["paper_id"] == "p-uploaded-1"
    assert enqueued_msgs[0]["max_depth"] == 3
    assert enqueued_msgs[0]["max_papers"] == 50
    assert enqueued_msgs[0]["max_refs_per_paper"] == 20

    jobs = client.get("/api/ingestion-jobs").json()
    assert len(jobs) == 1
    job_id = jobs[0]["job_id"]
    assert jobs[0]["job_type"] == "reference_crawl"
    assert jobs[0]["seed_paper_id"] == "p-uploaded-1"

    # Cancel endpoint stops the crawl immediately
    cancel_resp = client.post(f"/api/ingestion-jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["cancelled"] is True
    assert cancel_resp.json()["status"] == "cancelled"

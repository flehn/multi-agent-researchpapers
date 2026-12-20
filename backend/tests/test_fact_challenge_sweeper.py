"""Offline unit tests for Stage 5 weekly $0-LLM Fact Challenge Delta Sweeper Lambda."""

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest

WORKER_DIR = str(Path(__file__).resolve().parents[1] / "worker")
if WORKER_DIR not in sys.path:
    sys.path.insert(0, WORKER_DIR)

sweeper = importlib.import_module("fact_challenge_sweeper")


class _FakeResponse(io.BytesIO):
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        super().__init__(json.dumps(payload).encode("utf-8"))
        self.status = status

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def test_sweeper_advances_no_delta_and_enqueues_on_citation_or_retraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sweeper skips SQS when 0 deltas exist, enqueues on retraction or new citation, and advances due_at_ms."""
    now_ms = 1_750_000_000_000
    due_items = [
        {
            "PK": "FACT_WATCH#DUE",
            "SK": f"DUE#{now_ms - 1000:013d}#f-no-delta",
            "fact_id": "f-no-delta",
            "paper_id": "p-1",
            "challenge_tier": "standard",
            "source_doi": "10.1000/stable",
            "last_challenged_at_ms": now_ms - 90 * 86_400_000,
        },
        {
            "PK": "FACT_WATCH#DUE",
            "SK": f"DUE#{now_ms - 500:013d}#f-retracted",
            "fact_id": "f-retracted",
            "paper_id": "p-2",
            "challenge_tier": "high",
            "source_doi": "10.1000/retracted",
            "last_challenged_at_ms": now_ms - 30 * 86_400_000,
        },
        {
            "PK": "FACT_WATCH#DUE",
            "SK": f"DUE#{now_ms - 200:013d}#f-new-cite",
            "fact_id": "f-new-cite",
            "paper_id": "p-3",
            "challenge_tier": "high",
            "source_doi": "10.1000/cited",
            "last_challenged_at_ms": now_ms - 30 * 86_400_000,
        },
    ]

    deleted: list[dict[str, Any]] = []
    put_items: list[dict[str, Any]] = []
    sent_sqs: list[dict[str, Any]] = []

    class _FakeTable:
        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {"Items": due_items}

        def delete_item(self, Key: dict[str, Any]) -> None:
            deleted.append(Key)

        def put_item(self, Item: dict[str, Any]) -> None:
            put_items.append(Item)

    class _FakeSqs:
        def send_message(self, *, QueueUrl: str, MessageBody: str) -> dict[str, str]:
            sent_sqs.append({"queue_url": QueueUrl, "body": json.loads(MessageBody)})
            return {"MessageId": f"msg-{len(sent_sqs)}"}

    def _fake_urlopen(req: Any, timeout: int = 8) -> _FakeResponse:
        _ = timeout
        url = unquote(req.full_url)
        if "10.1000/stable" in url:
            return _FakeResponse({"id": "https://openalex.org/W100", "is_retracted": False})
        if "cites:W100" in url:
            return _FakeResponse({"results": []})
        if "10.1000/retracted" in url:
            return _FakeResponse({"id": "https://openalex.org/W200", "is_retracted": True})
        if "10.1000/cited" in url:
            return _FakeResponse({"id": "https://openalex.org/W300", "is_retracted": False})
        if "cites:W300" in url:
            return _FakeResponse({"results": [{"id": "https://openalex.org/W999", "publication_year": 2026}]})
        return _FakeResponse({"results": []})

    monkeypatch.setenv("INGESTION_QUEUE_URL", "https://sqs.eu-north-1.amazonaws.com/123/test-q")
    summary = sweeper.handler(
        table=_FakeTable(),
        sqs_client=_FakeSqs(),
        urlopen=_fake_urlopen,
        now_ms=now_ms,
    )

    assert summary["ok"] is True
    assert summary["due_scanned"] == 3
    assert summary["deltas_found"] == 2
    assert summary["enqueued"] == 2
    assert summary["advanced_no_delta"] == 1
    assert summary["errors"] == 0

    # Only retracted and newly-cited facts were enqueued to SQS (delta_only=True)
    enqueued_fids = [m["body"]["fact_id"] for m in sent_sqs]
    assert enqueued_fids == ["f-retracted", "f-new-cite"]
    assert all(m["body"]["task_type"] == "challenge_facts" for m in sent_sqs)
    assert all(m["body"]["trigger"] == "scheduled_delta" for m in sent_sqs)
    assert all(m["body"]["delta_only"] is True for m in sent_sqs)

    # All 3 watch entries were moved forward (old SK deleted, new future SK written)
    assert len(deleted) == 3
    assert len(put_items) == 3
    by_fid = {it["fact_id"]: it for it in put_items}
    assert by_fid["f-no-delta"]["due_at_ms"] == now_ms + 90 * 86_400_000
    assert by_fid["f-retracted"]["due_at_ms"] == now_ms + 30 * 86_400_000
    assert by_fid["f-new-cite"]["source_openalex_id"] == "W300"

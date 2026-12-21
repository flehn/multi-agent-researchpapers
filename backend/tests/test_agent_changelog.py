"""Offline unit tests for scripts/agent_changelog.py."""

from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import agent_changelog as cli  # noqa: E402


class _FakeChangelogTable:
    """In-memory fake matching the DynamoDB Table query/put_item surface used by agent_changelog."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], dict[str, Any]] = {}
        self.last_query_kwargs: dict[str, Any] = {}

    def put_item(self, *, Item: dict[str, Any], ConditionExpression: str = "") -> None:
        key = (Item["PK"], Item["SK"])
        if "attribute_not_exists" in ConditionExpression and key in self.items:
            raise RuntimeError("ConditionalCheckFailedException")
        self.items[key] = dict(Item)

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.last_query_kwargs = dict(kwargs)
        index_name = kwargs.get("IndexName")
        scan_forward = kwargs.get("ScanIndexForward", True)
        limit = kwargs.get("Limit", 100)
        start_key = kwargs.get("ExclusiveStartKey")
        kce = kwargs["KeyConditionExpression"]

        pk_attr = {"GSI1": "GSI1PK", "GSI2": "GSI2PK"}.get(index_name, "PK")
        sk_attr = {"GSI1": "GSI1SK", "GSI2": "GSI2SK"}.get(index_name, "SK")

        pk_val, sk_gte = self._extract_condition(kce)

        matched = [
            item
            for item in self.items.values()
            if item.get(pk_attr) == pk_val and (sk_gte is None or item.get(sk_attr, "") >= sk_gte)
        ]
        matched.sort(key=lambda item: item[sk_attr], reverse=not scan_forward)

        start_idx = 0
        if start_key is not None:
            for idx, item in enumerate(matched):
                if item["PK"] == start_key["PK"] and item["SK"] == start_key["SK"]:
                    start_idx = idx + 1
                    break

        page = matched[start_idx : start_idx + limit]
        resp: dict[str, Any] = {"Items": page}
        if start_idx + limit < len(matched) and page:
            resp["LastEvaluatedKey"] = {"PK": page[-1]["PK"], "SK": page[-1]["SK"]}
        return resp

    @staticmethod
    def _extract_condition(cond: Any) -> tuple[str, str | None]:
        expr = cond.get_expression()
        op = expr["operator"]
        vals = expr["values"]
        if op == "=":
            return str(vals[1]), None
        if op == "AND":
            pk_val, _ = _FakeChangelogTable._extract_condition(vals[0])
            right = vals[1].get_expression()
            assert right["operator"] == ">="
            return pk_val, str(right["values"][1])
        raise AssertionError(f"Unsupported KeyConditionExpression operator: {op}")


def _seed_entries(table: _FakeChangelogTable) -> list[dict[str, Any]]:
    base = dt.datetime(2026, 12, 20, 10, 0, 0, tzinfo=dt.UTC)
    entries = [
        cli.build_changelog_item(
            kind="issue_resolved",
            area="bff",
            title="Disable stalled-stream protection for AgentCore SSE",
            summary="Rust SDK 5s stalled-stream timeout aborted long SSE streams.",
            issue_id="ISS-20261220-sse-stall",
            commit_sha="b0272b1",
            files=["backend/bff-rs/src/agentcore.rs"],
            tags=["sse", "bff-rs"],
            severity="P1",
            agent="antigravity",
            verification="Tested live SSE upload stream in prod",
            entry_id="CHG-001",
            now=base,
        ),
        cli.build_changelog_item(
            kind="improvement",
            area="facts",
            title="Add 5-stage adversarial fact challenger",
            summary="Separated verification_status from challenge_status with temporal watchlist.",
            commit_sha="91462f5",
            files=["backend/agent/app/agents/fact_challenger.py"],
            tags=["facts", "challenger"],
            entry_id="CHG-002",
            now=base + dt.timedelta(hours=1),
        ),
        cli.build_changelog_item(
            kind="change",
            area="infra",
            title="Lower async_ingestion_max_concurrency to 3",
            summary="Reduced burst concurrency to keep Bedrock/OpenRouter costs bounded.",
            commit_sha="1cf86e2",
            files=["infra/config.py", "infra/cdk.json"],
            tags=["cost", "sqs"],
            entry_id="CHG-003",
            now=base + dt.timedelta(hours=2),
        ),
    ]
    for item in entries:
        cli.add_entry(table, item)
    return entries


def test_recent_queries_timeline_and_gsis() -> None:
    table = _FakeChangelogTable()
    _seed_entries(table)

    all_recent = cli.list_recent(table, limit=10)
    assert [e["entry_id"] for e in all_recent] == ["CHG-003", "CHG-002", "CHG-001"]
    assert "IndexName" not in table.last_query_kwargs

    by_area = cli.list_recent(table, area="bff", limit=10)
    assert [e["entry_id"] for e in by_area] == ["CHG-001"]
    assert table.last_query_kwargs["IndexName"] == "GSI1"

    by_kind = cli.list_recent(table, kind="improvement", limit=10)
    assert [e["entry_id"] for e in by_kind] == ["CHG-002"]
    assert table.last_query_kwargs["IndexName"] == "GSI2"

    by_since = cli.list_recent(table, since="2026-12-20T11:00:00Z", limit=10)
    assert [e["entry_id"] for e in by_since] == ["CHG-003", "CHG-002"]


def test_search_and_get_by_entry_or_issue_id() -> None:
    table = _FakeChangelogTable()
    _seed_entries(table)

    hits = cli.search_entries(table, "stalled-stream")
    assert [h["entry_id"] for h in hits] == ["CHG-001"]

    by_issue = cli.get_entry(table, "ISS-20261220-sse-stall")
    assert by_issue is not None
    assert by_issue["entry_id"] == "CHG-001"

    by_id = cli.get_entry(table, "CHG-003")
    assert by_id is not None
    assert by_id["area"] == "infra"

    assert cli.get_entry(table, "CHG-DOES-NOT-EXIST") is None


def test_secret_leak_guard_blocks_credentials() -> None:
    with pytest.raises(ValueError, match="secret/token"):
        cli.build_changelog_item(
            kind="change",
            area="infra",
            title="Leaked key test",
            summary="Accidentally pasted AKIAIOSFODNN7EXAMPLE in summary",
        )

    with pytest.raises(ValueError, match="secret/token"):
        cli.build_changelog_item(
            kind="change",
            area="bff",
            title="Leaked token test",
            summary="Header was Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9",
        )


def test_validation_rejects_invalid_kind_area_or_empty_fields() -> None:
    with pytest.raises(ValueError, match="Invalid kind"):
        cli.build_changelog_item(kind="bogus", area="infra", title="t", summary="s")
    with pytest.raises(ValueError, match="Invalid area"):
        cli.build_changelog_item(kind="change", area="unknown", title="t", summary="s")
    with pytest.raises(ValueError, match="title must not be empty"):
        cli.build_changelog_item(kind="change", area="infra", title="   ", summary="s")


def test_cli_main_add_recent_search_get_roundtrip(capsys: pytest.CaptureFixture[str]) -> None:
    table = _FakeChangelogTable()

    rc = cli.main(
        [
            "add",
            "--kind",
            "issue_resolved",
            "--area",
            "worker",
            "--title",
            "Fix SQS claim release on timeout",
            "--summary",
            "Release dedup claim in finally block on ReadTimeout.",
            "--issue-id",
            "ISS-20261221-worker-claim",
            "--commit",
            "abc1234",
            "--files",
            "backend/worker/ingestion_worker.py",
            "--tags",
            "sqs,timeout",
            "--severity",
            "P2",
            "--agent",
            "test-agent",
            "--verification",
            "pytest passed",
            "--id",
            "CHG-TEST-1",
            "--json",
        ],
        table=table,
    )
    assert rc == 0
    created = json.loads(capsys.readouterr().out)
    assert created["entry_id"] == "CHG-TEST-1"
    assert created["GSI1PK"] == "AREA#worker"
    assert created["GSI2PK"] == "KIND#issue_resolved"

    rc = cli.main(["recent", "--area", "worker", "--json"], table=table)
    assert rc == 0
    recent = json.loads(capsys.readouterr().out)
    assert len(recent) == 1
    assert recent[0]["issue_id"] == "ISS-20261221-worker-claim"

    rc = cli.main(["get", "ISS-20261221-worker-claim"], table=table)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Fix SQS claim release on timeout" in out
    assert "backend/worker/ingestion_worker.py" in out

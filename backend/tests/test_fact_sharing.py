"""Shared fact links need a preview with a clear headline, and a fast way to find the fact."""

from __future__ import annotations

from typing import Any

from botocore.exceptions import ClientError
from paper_core.fact_share import render_fact_share_html
from paper_core.feed import DynamoDBFactStore, PaperFact


def _fact(**overrides: Any) -> PaperFact:
    fields: dict[str, Any] = {
        "fact_id": "f1",
        "paper_id": "p1",
        "paper_title": "Breakfast trial",
        "framing": "In a trial",
        "claim_text": "35 g of protein lowers midday glucose spikes by 22%.",
        "plain_description": "Steadier blood sugar can help with energy.",
        "verification_status": "verified",
    }
    return PaperFact(**{**fields, **overrides})


def _html(fact: PaperFact) -> str:
    return render_fact_share_html(
        spa_template=None, fact=fact, studies=[], fact_id="f1", public_origin="https://x.test"
    )


def test_preview_uses_the_plain_question_and_answer() -> None:
    html = _html(_fact(intro_question="Does protein help?", simple_finding="Yes, peaks fell."))
    assert 'og:title" content="Does protein help?"' in html
    assert 'og:description" content="Yes, peaks fell. (' in html


def test_preview_of_older_facts_uses_the_finding() -> None:
    html = _html(_fact())
    assert 'og:title" content="35 g of protein lowers' in html
    assert 'og:description" content="Steadier blood sugar' in html


class _Table:
    def __init__(self, index_ready: bool) -> None:
        self.index_ready = index_ready
        self.row = {"PK": "FACT#GLOBAL", "SK": "FACT#1#f1", "fact_id": "f1"}
        self.row["payload"] = _fact().model_dump_json()
        self.scans = 0

    def query(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("IndexName") == "FactIdIndex":
            if not self.index_ready:
                raise ClientError({"Error": {"Code": "ValidationException"}}, "Query")
            wanted = kwargs["KeyConditionExpression"].get_expression()["values"][0]
            hit = wanted.get_expression()["values"][1] == "f1"
            return {"Items": [{k: self.row[k] for k in ("PK", "SK", "fact_id")}] if hit else []}
        self.scans += 1
        return {"Items": [self.row]}

    def get_item(self, Key: dict[str, str]) -> dict[str, Any]:
        assert Key == {"PK": self.row["PK"], "SK": self.row["SK"]}
        return {"Item": self.row}


class _Resource:
    def __init__(self, table: _Table) -> None:
        self.table = table

    def Table(self, _name: str) -> _Table:
        return self.table


def test_fact_is_found_by_index_without_reading_all_facts() -> None:
    table = _Table(index_ready=True)
    store = DynamoDBFactStore("t", dynamodb_resource=_Resource(table))
    found = store.get_fact("f1")
    assert found is not None and found.fact_id == "f1"
    assert store.get_fact("unknown") is None
    assert table.scans == 0


def test_fact_is_still_found_while_the_index_is_missing() -> None:
    table = _Table(index_ready=False)
    found = DynamoDBFactStore("t", dynamodb_resource=_Resource(table)).get_fact("f1")
    assert found is not None and table.scans == 1

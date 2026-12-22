"""Challenges confirmed in chat are stored for review and never change the shared fact."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from app.agents.chat_challenge_tool import build_submit_fact_challenge_tool
from app.agents.orchestrator import AgentSystemFactory
from app.agents.tool_names import tool_name_of
from app.config import Settings
from boto3.dynamodb.conditions import ConditionExpressionBuilder
from paper_core.chat_challenges import (
    ChatChallengeEvidence,
    ChatFactChallenge,
    chat_challenge_id,
)
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import DynamoDBFactStore, LocalFactStore, PaperFact

EXTERNAL_TITLE = "Dynamic stability of sequential stimulus representations"
EXTERNAL_QUOTE = "plasticity maintains asynchronous and irregular firing"
EVIDENCE = {
    "kind": "scope_boundary",
    "explanation": "Irregular firing can stay stable while the input changes.",
    "title": EXTERNAL_TITLE,
    "doi": "https://doi.org/10.3389/fncom.2014.00124",
    "quote": EXTERNAL_QUOTE,
}


def _store(tmp_path: Path) -> tuple[LocalFactStore, PaperFact]:
    store = LocalFactStore(tmp_path)
    fact = store.upsert_fact(
        PaperFact(
            fact_id="fact-1",
            paper_id="paper-1",
            paper_title="A renewal framework",
            claim_text="Spiking irregularity depends on connectivity.",
            study_design="causal_experiment",
        )
    )
    return store, fact


def _messages() -> list[dict[str, Any]]:
    result = {
        "papers": [
            {
                "title": EXTERNAL_TITLE,
                "doi": "10.3389/fncom.2014.00124",
                "abstract": f"We show that {EXTERNAL_QUOTE}.",
            }
        ]
    }
    return [
        {"role": "user", "content": [{"text": "See doi 10.9999/only-in-user-text"}]},
        {
            "role": "user",
            "content": [
                {"toolResult": {"status": "success", "content": [{"text": json.dumps(result)}]}}
            ],
        },
    ]


async def _submit(store: LocalFactStore, fact_id: str = "fact-1", **kwargs: Any) -> dict[str, Any]:
    submit = build_submit_fact_challenge_tool(fact_store=store, fact_id=fact_id)
    context = SimpleNamespace(
        agent=SimpleNamespace(messages=_messages()),
        invocation_state={"user_id": "user-a", "session_id": "s-1", "request_id": "trace-1"},
    )
    args = {"verdict": "nuanced", "summary": "Too broad.", "proposed_change": "x -> y", "evidence": [EVIDENCE], **kwargs}
    return json.loads(await submit._tool_func(tool_context=context, **args))


@pytest.mark.asyncio
async def test_justified_challenge_is_stored_and_fact_is_unchanged(tmp_path: Path) -> None:
    store, fact = _store(tmp_path)

    assert (await _submit(store))["saved"] is True
    # A retry in the same chat replaces the record.
    assert (await _submit(store, verdict="contested"))["saved"] is True

    [record] = store.list_pending_chat_challenges()
    assert (record.fact_id, record.verdict, record.user_id) == ("fact-1", "contested", "user-a")
    assert record.claim_text == fact.claim_text
    assert record.trace_id == "trace-1"
    assert record.proposed_change == "x -> y"
    assert record.evidence[0].doi == "10.3389/fncom.2014.00124"
    assert record.evidence[0].quote_verified is True
    assert store.list_pending_chat_challenges("other-fact") == []
    assert store.get_fact("fact-1") == fact
    assert len(store.list_all_facts()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"verdict": "robust"},
        {"evidence": []},
        {"proposed_change": " "},
        {"evidence": [{**EVIDENCE, "title": "", "doi": "10.9999/only-in-user-text"}]},
        # A prefix of a real DOI is not that DOI.
        {"evidence": [{**EVIDENCE, "title": "", "doi": "10.3389/fncom.2014"}]},
        {"fact_id": "missing-fact"},
    ],
)
async def test_unjustified_or_ungrounded_challenge_is_rejected(
    tmp_path: Path, bad: dict[str, Any]
) -> None:
    store, _ = _store(tmp_path)
    assert (await _submit(store, **bad))["saved"] is False
    assert store.list_pending_chat_challenges() == []


@pytest.mark.asyncio
async def test_invented_source_and_quote_are_not_kept(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    mixed = {**EVIDENCE, "url": "https://invented.example/paper", "quote": "This was never said by it."}
    invented = {**EVIDENCE, "title": "A paper that no search tool returned", "doi": "10.1/x"}

    result = await _submit(store, evidence=[mixed, invented])

    assert (result["evidence_kept"], result["evidence_dropped"]) == (1, 1)
    [evidence] = store.list_pending_chat_challenges()[0].evidence
    assert evidence.url == ""
    assert evidence.quote_verified is False


@pytest.mark.asyncio
async def test_storage_failure_does_not_break_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, _ = _store(tmp_path)

    def fail(_challenge: ChatFactChallenge) -> ChatFactChallenge:
        raise RuntimeError("table unavailable")

    monkeypatch.setattr(store, "save_chat_challenge", fail)
    assert (await _submit(store))["saved"] is False


def test_dynamodb_store_keeps_challenges_apart_from_facts_and_paginates() -> None:
    items: dict[tuple[str, str], dict[str, Any]] = {}

    class FakeTable:
        def put_item(self, Item: dict[str, Any]) -> None:
            items[(Item["PK"], Item["SK"])] = Item

        def query(self, **kwargs: Any) -> dict[str, Any]:
            built = ConditionExpressionBuilder().build_expression(
                kwargs["KeyConditionExpression"], is_key_condition=True
            )
            pk, *prefix = built.attribute_value_placeholders.values()
            keys = sorted(k for k in items if k[0] == pk and k[1].startswith(tuple(prefix) or ""))
            start = kwargs.get("ExclusiveStartKey", 0)
            page: dict[str, Any] = {"Items": [items[k] for k in keys[start : start + 1]]}
            if start + 1 < len(keys):
                page["LastEvaluatedKey"] = start + 1
            return page

    store = DynamoDBFactStore.__new__(DynamoDBFactStore)
    store._table = FakeTable()
    for fact_id, user_id in (("f1", "a"), ("f1", "b"), ("f2", "a")):
        store.save_chat_challenge(
            ChatFactChallenge(
                challenge_id=chat_challenge_id(fact_id=fact_id, user_id=user_id, session_id="s"),
                fact_id=fact_id,
                paper_id="p",
                claim_text="Claim",
                fact_version=1,
                challenge_version=0,
                verdict="nuanced",
                summary="Too broad.",
                proposed_change="x -> y",
                evidence=[ChatChallengeEvidence(kind="scope_boundary", explanation="x", doi="10.1/x")],
                user_id=user_id,
                session_id="s",
            )
        )

    assert {pk for pk, _ in items} == {"FACT_CHAT_CHALLENGE#PENDING"}
    assert [c.fact_id for c in store.list_pending_chat_challenges()] == ["f1", "f1", "f2"]
    assert {c.user_id for c in store.list_pending_chat_challenges("f1")} == {"a", "b"}


def test_tool_is_only_attached_for_a_challenged_fact(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    factory = AgentSystemFactory(
        Settings(paper_store_backend="local", paper_store_path=str(tmp_path)),
        paper_store=create_local_dynamodb_paper_store(tmp_path),
        fact_store=store,
    )

    def names(fact_id: str | None) -> set[str | None]:
        tools = factory._build_qa_tools(
            paper_ids=None, http_client=None, active_sandbox=None, challenge_fact_id=fact_id
        )
        return {tool_name_of(t) for t in tools}

    assert "submit_fact_challenge" in names("fact-1")
    assert "submit_fact_challenge" not in names(None)

    def prompt(fact_id: str | None) -> str:
        return factory._build_effective_prompt(
            "Q", routing=None, paper_ids=None, challenge_mode=True, challenge_fact_id=fact_id
        )

    assert "submit_fact_challenge" in prompt("fact-1")
    assert "submit_fact_challenge" not in prompt(None)


def test_records_saved_before_proposed_change_existed_still_load(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    old = {
        "challenge_id": "c1",
        "fact_id": "fact-1",
        "paper_id": "paper-1",
        "claim_text": "Claim",
        "fact_version": 1,
        "challenge_version": 1,
        "verdict": "nuanced",
        "summary": "Too broad.",
        "evidence": [{"kind": "wrong_label", "explanation": "x", "paper_id": "paper-1"}],
        "user_id": "a",
        "session_id": "s",
        "status": "pending",
        "created_at_ms": 1,
    }
    folder = tmp_path / "facts" / "chat_challenges"
    folder.mkdir()
    (folder / "c1.json").write_text(json.dumps(old), encoding="utf-8")
    assert store.list_pending_chat_challenges()[0].proposed_change == ""

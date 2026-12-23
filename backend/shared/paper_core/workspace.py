"""A user's "My papers" workspace. Mirrors ``backend/bff-rs/src/routes/workspace.rs``.

Adding a library paper here never makes the user an owner: owners may delete a paper for everyone.
"""

from __future__ import annotations

import json
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

import boto3
from boto3.dynamodb.conditions import Key

from paper_core.feed import PaperFact
from paper_core.models import PaperMetadata, sanitize_paper_for_user

CHOICE_PREFIX = "WORKSPACE#PAPER#"


class WorkspaceStore(Protocol):
    """Which papers a user added to, or removed from, their workspace by hand."""

    def list_choices(self, user_id: str) -> dict[str, bool]: ...

    def set_choice(self, user_id: str, paper_id: str, included: bool) -> None: ...

    def delete_choices(self, user_id: str) -> int: ...


class LocalWorkspaceStore:
    """Filesystem-backed store for local development."""

    def __init__(self, data_dir: str | Path) -> None:
        self._path = Path(data_dir) / "workspace.json"
        self._lock = threading.Lock()

    def _load(self) -> dict[str, dict[str, bool]]:
        return json.loads(self._path.read_text("utf-8")) if self._path.is_file() else {}

    def _save(self, data: dict[str, dict[str, bool]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(data), "utf-8")

    def list_choices(self, user_id: str) -> dict[str, bool]:
        with self._lock:
            return self._load().get(user_id, {})

    def set_choice(self, user_id: str, paper_id: str, included: bool) -> None:
        with self._lock:
            data = self._load()
            data.setdefault(user_id, {})[paper_id] = included
            self._save(data)

    def delete_choices(self, user_id: str) -> int:
        with self._lock:
            data = self._load()
            removed = data.pop(user_id, {})
            self._save(data)
            return len(removed)


class DynamoDBWorkspaceStore:
    """One item per choice in the sessions table, next to the user's other private records."""

    def __init__(self, table_name: str, *, region_name: str) -> None:
        self._table = boto3.resource("dynamodb", region_name=region_name).Table(table_name)

    def list_choices(self, user_id: str) -> dict[str, bool]:
        query: dict[str, Any] = {
            "KeyConditionExpression": Key("PK").eq(f"USER#{user_id}")
            & Key("SK").begins_with(CHOICE_PREFIX)
        }
        choices: dict[str, bool] = {}
        while True:
            page = self._table.query(**query)
            for item in page["Items"]:
                choices[item["SK"].removeprefix(CHOICE_PREFIX)] = bool(item["included"])
            if "LastEvaluatedKey" not in page:
                return choices
            query["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    def set_choice(self, user_id: str, paper_id: str, included: bool) -> None:
        self._table.put_item(
            Item={
                "PK": f"USER#{user_id}",
                "SK": f"{CHOICE_PREFIX}{paper_id}",
                "included": included,
            }
        )

    def delete_choices(self, user_id: str) -> int:
        choices = self.list_choices(user_id)
        with self._table.batch_writer() as batch:
            for paper_id in choices:
                batch.delete_item(Key={"PK": f"USER#{user_id}", "SK": f"{CHOICE_PREFIX}{paper_id}"})
        return len(choices)


def in_workspace(paper: PaperMetadata, user_id: str, choices: Mapping[str, bool]) -> bool:
    """The user's own choice wins. Otherwise papers they added are in, except the ones that the
    former automatic reference crawl brought in without being asked."""
    if paper.paper_id in choices:
        return choices[paper.paper_id]
    return user_id in paper.added_by_user_ids and user_id not in paper.reference_parent_by_user


def present_paper(
    paper: PaperMetadata, user_id: str, choices: Mapping[str, bool]
) -> PaperMetadata:
    return sanitize_paper_for_user(paper, user_id).model_copy(
        update={"in_my_papers": in_workspace(paper, user_id, choices)}
    )


def build_workspace(
    papers: Iterable[PaperMetadata],
    facts: Iterable[PaperFact],
    user_id: str,
    choices: Mapping[str, bool],
) -> dict[str, Any]:
    mine = [p for p in papers if in_workspace(p, user_id, choices)]
    ids = {p.paper_id for p in mine}
    topics: dict[str, Counter[str]] = defaultdict(Counter)
    rows: list[dict[str, Any]] = []
    for fact in facts:
        if fact.verification_status != "verified" or fact.fact_status == "superseded":
            continue
        topic = fact.domains[0] if fact.domains else "other"
        if fact.paper_id in ids:
            topics[fact.paper_id][topic] += 1
        # A combined fact may be led by a foreign paper; list it under the user's supporting one.
        own_paper = next((i for i in (fact.paper_id, *fact.supporting_paper_ids) if i in ids), None)
        if own_paper:
            rows.append(
                {
                    "fact_id": fact.fact_id,
                    "paper_id": own_paper,
                    "title": fact.intro_question.strip() or fact.claim_text,
                    "topic": topic,
                }
            )

    def topic_of(paper_id: str) -> str | None:
        # The most common topic of its facts; the alphabetically first one on a tie.
        counts = topics.get(paper_id)
        return min(counts, key=lambda t: (-counts[t], t)) if counts else None

    return {
        "papers": [
            {**present_paper(p, user_id, choices).model_dump(), "topic": topic_of(p.paper_id)}
            for p in mine
        ],
        "facts": rows,
    }

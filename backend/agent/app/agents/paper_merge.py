"""Merge two stored copies of one paper: move what points to the extra copy, then delete it.

Every step can run again, so a merge that stopped halfway is finished by asking for it once more.
"""

from __future__ import annotations

import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from boto3 import resource
from boto3.dynamodb.conditions import Attr
from fastapi import HTTPException
from paper_core.dynamodb_store import (
    DynamoDBPaperStore,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
)
from paper_core.feed import FactStore, PaperFact
from paper_core.models import PaperMetadata
from paper_core.projects import PROJECT_PREFIX
from paper_core.workspace import CHOICE_PREFIX

from app.agents.fact_matching import all_papers, is_current
from app.config import Settings

logger = logging.getLogger("app.paper_merge")

SCAN_SEGMENTS = 8
MAX_FACTS = 100_000


def is_same_paper(a: PaperMetadata, b: PaperMetadata) -> bool:
    """Same title, and the same file, DOI or arXiv ID. A title alone can belong to two papers."""
    if a.paper_id == b.paper_id or normalize_title(a.title) != normalize_title(b.title):
        return False

    def identifiers(paper: PaperMetadata) -> set[str]:
        doi = normalize_doi(paper.doi)
        arxiv = normalize_arxiv_id(paper.arxiv_id) or normalize_arxiv_id(paper.doi)
        return {i for i in (paper.content_sha256, doi, arxiv) if i}

    return bool(identifiers(a) & identifiers(b))


def merged_metadata(keep: PaperMetadata, extra: PaperMetadata) -> PaperMetadata:
    """``keep`` with the owners of both. A user's mark from the automatic crawl only stays if it is
    on every copy they own: a copy they asked for themselves counts."""
    owners = list(dict.fromkeys([*keep.added_by_user_ids, *extra.added_by_user_ids]))
    parents: dict[str, str] = {}
    for user in owners:
        marks = [
            paper.reference_parent_by_user.get(user)
            for paper in (keep, extra)
            if user in paper.added_by_user_ids
        ]
        if all(marks):
            parents[user] = str(marks[0])
    return keep.model_copy(
        update={
            "added_by_user_ids": owners,
            "reference_parent_by_user": parents,
            "doi": keep.doi or extra.doi,
            "arxiv_id": keep.arxiv_id or extra.arxiv_id,
        }
    )


@dataclass
class FactChanges:
    # Facts about the extra copy alone. The kept copy has its own facts about the same text.
    dropped: list[PaperFact] = field(default_factory=list)
    # Combined facts that counted both copies as separate papers. They stay stored but hidden.
    hidden: list[PaperFact] = field(default_factory=list)
    # Combined facts with other papers, now pointing to the kept copy.
    moved: list[PaperFact] = field(default_factory=list)
    # Facts that only a now hidden combined fact had replaced.
    restored: list[PaperFact] = field(default_factory=list)


def plan_facts(facts: list[PaperFact], keep_id: str, extra_id: str) -> FactChanges:
    changes = FactChanges()
    for fact in facts:
        papers = all_papers(fact)
        if extra_id not in papers:
            continue
        if papers == {extra_id}:
            changes.dropped.append(fact)
            continue
        moved = PaperFact.model_validate_json(
            fact.model_dump_json().replace(f'"{extra_id}"', f'"{keep_id}"')
        )
        if keep_id not in papers:
            changes.moved.append(moved)
            continue
        for ids in ("supporting_paper_ids", "contradicting_paper_ids"):
            setattr(moved, ids, list(dict.fromkeys(getattr(moved, ids))))
        moved.fact_status = "superseded"
        changes.hidden.append(moved)
    hidden_ids = {fact.fact_id for fact in changes.hidden}
    changes.restored = [
        fact.model_copy(update={"fact_status": "active", "superseded_by_fact_id": None})
        for fact in facts
        if fact.fact_status == "superseded"
        and fact.superseded_by_fact_id in hidden_ids
        and all_papers(fact) != {extra_id}
        and fact.fact_id not in hidden_ids
    ]
    return changes


def move_user_lists(table: Any, keep_id: str, extra_id: str) -> int:
    """Point every user's My papers choice and projects to the kept copy."""

    def rows(segment: int) -> list[dict[str, Any]]:
        query: dict[str, Any] = {
            "FilterExpression": Attr("PK").begins_with("USER#")
            & (
                Attr("SK").eq(f"{CHOICE_PREFIX}{extra_id}")
                | (Attr("SK").begins_with(PROJECT_PREFIX) & Attr("paper_ids").contains(extra_id))
            ),
            "Segment": segment,
            "TotalSegments": SCAN_SEGMENTS,
        }
        found: list[dict[str, Any]] = []
        while True:
            page = table.scan(**query)
            found += page["Items"]
            if "LastEvaluatedKey" not in page:
                return found
            query["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    with ThreadPoolExecutor(SCAN_SEGMENTS) as pool:
        found = [row for part in pool.map(rows, range(SCAN_SEGMENTS)) for row in part]
    for row in found:
        key = {"PK": row["PK"], "SK": row["SK"]}
        if row["SK"].startswith(PROJECT_PREFIX):
            for action, paper_id in (("ADD", keep_id), ("DELETE", extra_id)):
                table.update_item(
                    Key=key,
                    UpdateExpression=f"{action} paper_ids :p",
                    # A project deleted in the meantime must not come back.
                    ConditionExpression=Attr("PK").exists(),
                    ExpressionAttributeValues={":p": {paper_id}},
                )
            continue
        # A removed copy says nothing about the other one, which the user can still see.
        if row["included"]:
            table.put_item(
                Item={"PK": row["PK"], "SK": f"{CHOICE_PREFIX}{keep_id}", "included": True}
            )
        table.delete_item(Key=key)
    return len(found)


async def merge_papers(
    store: DynamoDBPaperStore,
    facts: FactStore,
    sessions_table: Any,
    *,
    keep_id: str,
    extra_id: str,
) -> dict[str, Any]:
    """Merge ``extra_id`` into ``keep_id``. Raises ValueError if they are not the same paper."""
    keep, extra = await asyncio.gather(store.aget_meta(keep_id), store.aget_meta(extra_id))
    if keep is None or extra is None or extra.paper_id != extra_id:
        return {"merged": False, "reason": "One of the papers is no longer stored."}
    if not is_same_paper(keep, extra):
        raise ValueError(f"'{keep_id}' and '{extra_id}' are not the same paper.")

    await store.aredirect_paper(extra, merged_metadata(keep, extra))
    lists = await asyncio.to_thread(move_user_lists, sessions_table, keep_id, extra_id)

    everything = await asyncio.to_thread(facts.list_all_facts, max_items=MAX_FACTS)
    changes = plan_facts(everything, keep_id, extra_id)
    led_by_extra = {fact.fact_id for fact in everything if fact.paper_id == extra_id}
    changed = changes.moved + changes.hidden + changes.restored
    if led_by_extra.intersection(fact.fact_id for fact in changed):
        # Its figure ids belong to the extra copy's own images.
        document = await store.aget(keep_id)
        figures = {asset.asset_id for asset in document.visual_assets} if document else set()
        for fact in changed:
            if fact.fact_id in led_by_extra and fact.visual_asset_id not in figures:
                fact.visual_asset_id = None

    def write_facts() -> None:
        # Delete first: a moved fact keeps its key, and the index would still list it here.
        facts.delete_facts_for_paper(extra_id)
        for fact in changed:
            facts.upsert_fact(fact)
        for fact in changes.hidden:
            facts.remove_fact_watch(fact.fact_id)

    await asyncio.to_thread(write_facts)
    # Worked out here, because reading facts right after writing them can return the old ones.
    current = {fact.fact_id: fact for fact in everything if fact.paper_id != extra_id}
    current.update({fact.fact_id: fact for fact in changed})
    for paper_id in {fact.paper_id for fact in changed}:
        await store.aindex_facts_for_paper(
            paper_id, [f for f in current.values() if f.paper_id == paper_id and is_current(f)]
        )

    await store.adelete(extra_id)
    result = {
        "merged": True,
        "facts_dropped": len(changes.dropped),
        "facts_hidden": len(changes.hidden),
        "facts_moved": len(changes.moved),
        "facts_restored": len(changes.restored),
        "user_lists_moved": lists,
    }
    logger.info("Merged paper %s into %s: %s", extra_id, keep_id, result)
    return result


async def merge_papers_action(
    settings: Settings,
    store: DynamoDBPaperStore,
    facts: FactStore,
    *,
    keep_id: str,
    extra_id: str,
) -> str:
    if settings.paper_store_backend != "aws":
        raise HTTPException(status_code=501, detail="Merging papers needs the AWS stores.")
    table = resource("dynamodb", region_name=settings.aws_region).Table(
        settings.dynamodb_table_name
    )
    try:
        result = await merge_papers(store, facts, table, keep_id=keep_id, extra_id=extra_id)
    except ValueError as exc:
        logger.warning("Merge refused: %s", exc)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return json.dumps(result)

#!/usr/bin/env python3
"""One-time: mark stored papers that a reference crawl brought in, and count each paper's references.

Crawl jobs expire after 14 days, so run this soon after automatic crawling is switched off. New
papers get both values while they are saved. Without ``--apply`` nothing is written.

    uv run python scripts/mark_reference_papers.py --region eu-north-1 --bucket BUCKET
    uv run python scripts/mark_reference_papers.py --region eu-north-1 --bucket BUCKET --apply
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from typing import Any

from boto3 import resource
from boto3.dynamodb.conditions import Key
from paper_core.dynamodb_store import DynamoDBPaperStore, create_aws_dynamodb_paper_store
from paper_core.embedder import LocalHashEmbedder
from paper_core.models import PaperMetadata
from paper_core.references import extract_reference_candidates

READ_CONCURRENCY = 16


def plan_marks(
    papers: dict[str, PaperMetadata],
    crawls: list[dict[str, Any]],
    reading_lists: list[dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """Return ``{paper_id: {user_id: parent_paper_id}}`` for papers a crawl clearly brought in.

    A paper stays the user's own when it was a crawl's starting point, was on their reading list,
    or was first added by them before the crawl started.
    """
    own: dict[str, set[str]] = defaultdict(set)
    for job in crawls:
        own[job["user_id"]].add(str(job.get("seed_paper_id") or ""))
    for job in reading_lists:
        own[job["user_id"]].update(str(i.get("paper_id") or "") for i in job["items"])

    marks: dict[str, dict[str, str]] = defaultdict(dict)
    for job in sorted(crawls, key=lambda j: int(j.get("created_at_ms") or 0)):
        user_id = job["user_id"]
        for item in job["items"]:
            paper = papers.get(str(item.get("paper_id") or ""))
            parent_id = str(item.get("parent_paper_id") or job.get("seed_paper_id") or "")
            if paper is None or not parent_id or parent_id == paper.paper_id:
                continue
            owners = paper.added_by_user_ids
            if user_id not in owners or paper.paper_id in own[user_id]:
                continue
            arrived_before = paper.created_at_ms < int(job.get("created_at_ms") or 0)
            if arrived_before and owners[0] == user_id:
                continue
            marks[paper.paper_id].setdefault(user_id, parent_id)
    return dict(marks)


def load_jobs(table: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the stored (reference crawls, reading lists) with their items."""

    def rows(**kwargs: Any) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        while True:
            page = table.query(**kwargs)
            found.extend(page["Items"])
            if "LastEvaluatedKey" not in page:
                return found
            kwargs["ExclusiveStartKey"] = page["LastEvaluatedKey"]

    crawls: list[dict[str, Any]] = []
    lists: list[dict[str, Any]] = []
    for row in rows(IndexName="GSI1", KeyConditionExpression=Key("GSI1PK").eq("BATCHJOBS")):
        job = json.loads(row.get("job_meta_json") or "{}")
        job["user_id"] = row["user_id"]
        job["items"] = [
            # The row's paper_id is updated by the worker; the JSON holds the original request.
            {**json.loads(item["item_json"]), "paper_id": item.get("paper_id")}
            for item in rows(
                KeyConditionExpression=Key("PK").eq(row["PK"]) & Key("SK").begins_with("ITEM#")
            )
        ]
        (crawls if job.get("job_type") == "reference_crawl" else lists).append(job)
    return crawls, lists


async def run(store: DynamoDBPaperStore, table: Any, *, apply: bool) -> dict[str, Any]:
    papers = {p.paper_id: p for p in await store.alist_papers()}
    crawls, lists = await asyncio.to_thread(load_jobs, table)
    marks = plan_marks(papers, crawls, lists)
    gate = asyncio.Semaphore(READ_CONCURRENCY)
    totals: Counter[str] = Counter()

    async def update(paper: PaperMetadata) -> None:
        async with gate:
            count = paper.reference_count
            if count is None and (doc := await store.aget(paper.paper_id)) is not None:
                text = doc.full_text or "\n\n".join(p.text for p in doc.pages)
                count = (await asyncio.to_thread(extract_reference_candidates, text)).total_detected
            # Re-read right before writing so that a change made meanwhile is kept.
            fresh = await store.aget_meta(paper.paper_id)
            if fresh is None:
                return
            parents = {**marks.get(paper.paper_id, {}), **fresh.reference_parent_by_user}
            updated = fresh.model_copy(
                update={"reference_count": count, "reference_parent_by_user": parents}
            )
            if updated == fresh:
                return
            totals["changed"] += 1
            totals["without_references"] += count == 0
            if apply:
                await store.catalog_storage.write(
                    store._meta_key(paper.paper_id), updated.model_dump_json().encode("utf-8")
                )

    await asyncio.gather(*(update(p) for p in papers.values()))
    return {
        "applied": apply,
        "papers": len(papers),
        "marked_as_reference": len(marks),
        **totals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--bucket", required=True, help="S3 bucket that holds the papers")
    parser.add_argument("--storage-table", default="paper-qa-prod-agent-storage")
    parser.add_argument("--sessions-table", default="paper-qa-prod-sessions")
    parser.add_argument("--apply", action="store_true", help="write the changes")
    args = parser.parse_args()
    store = create_aws_dynamodb_paper_store(
        table_name=args.storage_table,
        s3_bucket=args.bucket,
        region_name=args.region,
        embedder=LocalHashEmbedder(dimensions=64),  # Never used: nothing is embedded here.
    )
    table = resource("dynamodb", region_name=args.region).Table(args.sessions_table)
    print(json.dumps(asyncio.run(run(store, table, apply=args.apply)), indent=2))


if __name__ == "__main__":
    main()

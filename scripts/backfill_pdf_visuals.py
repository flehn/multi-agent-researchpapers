#!/usr/bin/env python3
"""Upgrade figures of already-stored PDFs to the current extractor, in small resumable batches.

Calls the AgentCore ``backfill_visuals`` action. Without ``--apply`` it only counts outdated papers.
Safe to stop and re-run: upgraded papers are version-stamped and skipped.

    uv run python scripts/backfill_pdf_visuals.py --runtime-arn ARN
    uv run python scripts/backfill_pdf_visuals.py --runtime-arn ARN --apply --max-papers 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from typing import Any


def run(
    client: Any,
    runtime_arn: str,
    *,
    apply: bool,
    paper_ids: list[str] | None = None,
    batch_size: int = 5,
    max_papers: int = 0,
    cursor: str = "",
) -> dict[str, Any]:
    """Invoke batches until the library (or ``max_papers``) is done; return the totals."""
    totals: dict[str, Any] = {"papers_outdated": 0, "papers_upgraded": 0, "visuals_stored": 0, "errors": []}
    session_id = f"visual-backfill-{uuid.uuid4().hex}"
    while True:
        limit = batch_size
        if max_papers:
            limit = min(batch_size, max_papers - totals["papers_outdated"])
        response = client.invoke_agent_runtime(
            agentRuntimeArn=runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(
                {
                    "action": "backfill_visuals",
                    "paper_ids": paper_ids,
                    "metadata": {"limit": limit, "cursor": cursor, "dry_run": not apply},
                }
            ).encode("utf-8"),
        )
        body = json.loads(response["response"].read().decode("utf-8"))
        batch = body.get("visual_backfill")
        if not isinstance(batch, dict):
            raise RuntimeError(f"Unexpected runtime response: {str(body)[:300]}")
        for key in ("papers_outdated", "papers_upgraded", "visuals_stored"):
            totals[key] += batch[key]
        totals["errors"].extend(batch["errors"])
        cursor = batch["next_cursor"]
        print(json.dumps({**batch, "total_upgraded": totals["papers_upgraded"]}), flush=True)
        if not apply or not cursor or (max_papers and totals["papers_outdated"] >= max_papers):
            return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-arn", default=os.environ.get("AGENT_RUNTIME_ARN", ""))
    parser.add_argument("--apply", action="store_true", help="Write changes (default: only count)")
    parser.add_argument("--paper-id", action="append", help="Limit to this paper (repeatable)")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-papers", type=int, default=0, help="Stop after N outdated papers (0 = all)")
    parser.add_argument("--cursor", default="", help="Resume after this paper ID")
    args = parser.parse_args()
    if not args.runtime_arn:
        parser.error("--runtime-arn or AGENT_RUNTIME_ARN is required (stack output AgentRuntimeArn)")

    import boto3
    from botocore.config import Config

    client = boto3.client(
        "bedrock-agentcore",
        region_name=args.runtime_arn.split(":")[3],
        # A retry after a client timeout would run the same batch twice in parallel.
        config=Config(read_timeout=600, retries={"total_max_attempts": 1}),
    )
    totals = run(
        client,
        args.runtime_arn,
        apply=args.apply,
        paper_ids=args.paper_id,
        batch_size=max(1, min(args.batch_size, 20)),
        max_papers=max(0, args.max_papers),
        cursor=args.cursor,
    )
    print(json.dumps(totals, indent=2))
    return 1 if totals["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())

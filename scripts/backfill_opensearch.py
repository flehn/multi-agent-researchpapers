"""Idempotent backfill CLI: copy existing DynamoDB chunks/vectors/facts into Amazon OpenSearch.

Reads every item in the ``library/papers`` partition of ``paper-qa-prod-agent-storage``
(reusing already-computed 2048-d embeddings with zero re-embedding cost) and bulk-upserts
them into OpenSearch via :class:`OpenSearchHybridSearchEngine`.

Usage:
    uv run python scripts/backfill_opensearch.py \\
        --opensearch-url https://search-paper-qa-prod-....eu-north-1.es.amazonaws.com \\
        --table-name paper-qa-prod-agent-storage \\
        --region eu-north-1 \\
        --index-name paper_chunks \\
        --batch-size 100 \\
        --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = REPO_ROOT / "backend" / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

import boto3  # noqa: E402
from botocore.config import Config as BotoConfig  # noqa: E402
from paper_core.rag_evals import _unmarshal_ddb_meta  # noqa: E402
from paper_core.search_engine import (  # noqa: E402
    DEFAULT_OPENSEARCH_INDEX,
    OpenSearchHybridSearchEngine,
    SearchChunk,
)

logger = logging.getLogger("backfill_opensearch")

DEFAULT_TABLE_NAME = "paper-qa-prod-agent-storage"
DEFAULT_PARTITION_KEY = "library/papers"
DEFAULT_SORT_KEY_PREFIX = "memory/papers/"


@dataclass(slots=True)
class BackfillStats:
    """Summary metrics from an OpenSearch backfill run."""

    scanned: int = 0
    indexed: int = 0
    batches: int = 0
    skipped_no_vector: int = 0
    skipped_dim_mismatch: int = 0
    skipped_empty_content: int = 0
    skipped_reference: int = 0
    errors: int = 0
    elapsed_seconds: float = 0.0
    final_doc_count: int | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        rate = self.indexed / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0
        return {
            "scanned": self.scanned,
            "indexed": self.indexed,
            "batches": self.batches,
            "skipped_no_vector": self.skipped_no_vector,
            "skipped_dim_mismatch": self.skipped_dim_mismatch,
            "skipped_empty_content": self.skipped_empty_content,
            "skipped_reference": self.skipped_reference,
            "errors": self.errors,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "docs_per_second": round(rate, 2),
            "final_doc_count": self.final_doc_count,
            "dry_run": self.dry_run,
        }


def _decode_item_content(
    item: dict[str, Any],
    *,
    s3_client: Any | None = None,
    s3_bucket: str = "",
    s3_prefix: str = "agent-storage/",
) -> str:
    """Extract and decompress text content from a DynamoDB storage item (inline or S3-offloaded)."""
    compressed = item.get("z", {}).get("BOOL") is True
    s3_offloaded = item.get("s3", {}).get("BOOL") is True
    raw_bytes: bytes | None = None

    if s3_offloaded:
        if s3_client is not None and s3_bucket:
            full_key = item.get("k", {}).get("S") or ""
            s3_key = f"{s3_prefix.rstrip('/')}/{full_key.lstrip('/')}" if full_key else ""
            if s3_key:
                obj = s3_client.get_object(Bucket=s3_bucket, Key=s3_key)
                body = obj["Body"].read()
                raw_bytes = body if isinstance(body, bytes) else bytes(body)
    else:
        raw_attr = item.get("data", {}).get("B")
        if isinstance(raw_attr, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(raw_attr)

    if not raw_bytes:
        return ""
    plain = gzip.decompress(raw_bytes) if compressed else raw_bytes
    return plain.decode("utf-8", errors="replace")


def parse_ddb_memory_item(
    item: dict[str, Any],
    *,
    expected_dimensions: int = 2048,
    vector_attribute: str = "vector",
    skip_references: bool = False,
    s3_client: Any | None = None,
    s3_bucket: str = "",
    s3_prefix: str = "agent-storage/",
) -> tuple[SearchChunk | None, str]:
    """Convert a raw DynamoDB ``library/papers`` item into a :class:`SearchChunk`.

    Returns ``(chunk, "")`` on success or ``(None, skip_reason)`` when skipped.
    """
    sk = str(item.get("sk", {}).get("S") or "")
    full_key = str(item.get("k", {}).get("S") or "")
    key = sk
    if not key and full_key.startswith(f"{DEFAULT_PARTITION_KEY}/"):
        key = full_key[len(f"{DEFAULT_PARTITION_KEY}/") :]
    if not key:
        return None, "missing_key"

    meta = _unmarshal_ddb_meta(item.get("meta"))
    if skip_references and (
        meta.get("is_reference") is True
        or str(meta.get("section") or "").strip().lower()
        in {"references", "bibliography", "works cited", "acknowledgments", "acknowledgements"}
    ):
        return None, "reference"

    raw_vec = item.get(vector_attribute, {}).get("L")
    if not isinstance(raw_vec, list) or not raw_vec:
        return None, "no_vector"

    vector: list[float] = []
    for elem in raw_vec:
        if isinstance(elem, dict) and "N" in elem:
            vector.append(float(elem["N"]))
    if not vector:
        return None, "no_vector"
    if expected_dimensions > 0 and len(vector) != expected_dimensions:
        return None, "dim_mismatch"

    content = _decode_item_content(
        item,
        s3_client=s3_client,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
    )
    if not content.strip():
        return None, "empty_content"

    paper_id = str(meta.get("paper_id") or "")
    if "tenant_id" not in meta or not meta["tenant_id"]:
        meta["tenant_id"] = "default"
    meta["_key"] = key

    return (
        SearchChunk(
            key=key,
            paper_id=paper_id,
            content=content,
            vector=vector,
            metadata=meta,
        ),
        "",
    )


async def backfill_opensearch(
    *,
    table_name: str = DEFAULT_TABLE_NAME,
    region: str = "eu-north-1",
    opensearch_url: str = "",
    index_name: str = DEFAULT_OPENSEARCH_INDEX,
    dimensions: int = 2048,
    batch_size: int = 100,
    dry_run: bool = False,
    skip_references: bool = False,
    limit: int | None = None,
    refresh: bool = False,
    s3_bucket: str = "",
    s3_prefix: str = "agent-storage/",
    api_key: str = "",
    dynamodb_client: Any | None = None,
    s3_client: Any | None = None,
    search_engine: OpenSearchHybridSearchEngine | None = None,
) -> BackfillStats:
    """Stream all items in DynamoDB ``library/papers`` and bulk-upsert them into OpenSearch."""
    t0 = time.perf_counter()
    stats = BackfillStats(dry_run=dry_run)
    size = max(1, int(batch_size))

    ddb = dynamodb_client or boto3.client(
        "dynamodb",
        region_name=region,
        config=BotoConfig(max_pool_connections=50),
    )
    s3 = s3_client
    if s3_bucket and s3 is None:
        s3 = boto3.client("s3", region_name=region, config=BotoConfig(max_pool_connections=20))

    owns_engine = search_engine is None
    engine: OpenSearchHybridSearchEngine | None = search_engine
    if not dry_run and engine is None:
        if not opensearch_url.strip():
            raise ValueError("--opensearch-url (or SEARCH_ENGINE_URL) is required unless --dry-run is set.")
        engine = OpenSearchHybridSearchEngine(
            url=opensearch_url.strip(),
            index_name=index_name,
            dimensions=dimensions,
            api_key=api_key,
            aws_region=region,
            timeout_seconds=30.0,
        )

    try:
        if engine is not None and not dry_run:
            await engine.ensure_index()

        pending_batch: list[SearchChunk] = []

        async def _flush_batch() -> None:
            if not pending_batch:
                return
            batch = list(pending_batch)
            pending_batch.clear()
            stats.batches += 1
            if dry_run:
                stats.indexed += len(batch)
                return
            assert engine is not None
            try:
                await engine.upsert_chunks(batch, batch_size=len(batch), refresh=refresh)
                stats.indexed += len(batch)
            except Exception:
                stats.errors += len(batch)
                logger.exception("Failed bulk upsert for batch %d (%d chunks).", stats.batches, len(batch))

        query_kwargs: dict[str, Any] = {
            "TableName": table_name,
            "KeyConditionExpression": "#pk = :pk AND begins_with(#sk, :sk)",
            "ExpressionAttributeNames": {"#pk": "pk", "#sk": "sk"},
            "ExpressionAttributeValues": {
                ":pk": {"S": DEFAULT_PARTITION_KEY},
                ":sk": {"S": DEFAULT_SORT_KEY_PREFIX},
            },
        }

        while True:
            resp = await asyncio.to_thread(ddb.query, **query_kwargs)
            items = resp.get("Items", [])
            for item in items:
                if limit is not None and stats.scanned >= limit:
                    break
                stats.scanned += 1
                chunk, skip_reason = parse_ddb_memory_item(
                    item,
                    expected_dimensions=dimensions,
                    skip_references=skip_references,
                    s3_client=s3,
                    s3_bucket=s3_bucket,
                    s3_prefix=s3_prefix,
                )
                if chunk is None:
                    if skip_reason == "no_vector":
                        stats.skipped_no_vector += 1
                    elif skip_reason == "dim_mismatch":
                        stats.skipped_dim_mismatch += 1
                    elif skip_reason == "reference":
                        stats.skipped_reference += 1
                    else:
                        stats.skipped_empty_content += 1
                    continue

                pending_batch.append(chunk)
                if len(pending_batch) >= size:
                    await _flush_batch()
                    logger.info(
                        "Progress: scanned=%d indexed=%d batches=%d skipped(ref=%d,no_vec=%d,dim=%d) errors=%d",
                        stats.scanned,
                        stats.indexed,
                        stats.batches,
                        stats.skipped_reference,
                        stats.skipped_no_vector,
                        stats.skipped_dim_mismatch,
                        stats.errors,
                    )

            if limit is not None and stats.scanned >= limit:
                break
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key

        await _flush_batch()
        if engine is not None and not dry_run:
            stats.final_doc_count = await engine.count_documents()
    finally:
        if owns_engine and engine is not None:
            await engine.aclose()

    stats.elapsed_seconds = time.perf_counter() - t0
    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Idempotently backfill existing DynamoDB library/papers vectors into Amazon OpenSearch."
    )
    parser.add_argument(
        "--table-name",
        default=os.getenv("AGENT_STORAGE_TABLE_NAME", DEFAULT_TABLE_NAME),
        help=f"DynamoDB AgentStorage table name (default: {DEFAULT_TABLE_NAME}).",
    )
    parser.add_argument(
        "--region",
        default=os.getenv("AWS_REGION", "eu-north-1"),
        help="AWS region for DynamoDB and OpenSearch SigV4 signing (default: $AWS_REGION or eu-north-1).",
    )
    parser.add_argument(
        "--opensearch-url",
        default=os.getenv("SEARCH_ENGINE_URL", ""),
        help="Target OpenSearch HTTPS endpoint URL (default: $SEARCH_ENGINE_URL).",
    )
    parser.add_argument(
        "--index-name",
        default=os.getenv("SEARCH_ENGINE_COLLECTION", DEFAULT_OPENSEARCH_INDEX),
        help=f"Target OpenSearch index name (default: {DEFAULT_OPENSEARCH_INDEX}).",
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=int(os.getenv("EMBEDDING_DIMENSIONS", "2048")),
        help="Expected vector dimensions (default: 2048).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Number of documents per OpenSearch _bulk request (default: 100).",
    )
    parser.add_argument(
        "--s3-bucket",
        default=os.getenv("PAPERS_S3_BUCKET", ""),
        help="Optional S3 offload bucket for >380 KB payloads (default: $PAPERS_S3_BUCKET).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("SEARCH_ENGINE_API_KEY", ""),
        help="Optional Bearer API key for non-AWS OpenSearch clusters.",
    )
    parser.add_argument(
        "--skip-references",
        action="store_true",
        help="Skip chunks tagged with is_reference=True or References/Bibliography sections.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of DynamoDB items to scan (for testing).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Pass refresh=true on _bulk calls (slower; defaults to refresh=false).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and validate DynamoDB items without writing to OpenSearch.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    stats = asyncio.run(
        backfill_opensearch(
            table_name=args.table_name,
            region=args.region,
            opensearch_url=args.opensearch_url,
            index_name=args.index_name,
            dimensions=args.dimensions,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
            skip_references=args.skip_references,
            limit=args.limit,
            refresh=args.refresh,
            s3_bucket=args.s3_bucket,
            api_key=args.api_key,
        )
    )
    print(json.dumps(stats.to_dict(), indent=2))
    return 1 if stats.errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

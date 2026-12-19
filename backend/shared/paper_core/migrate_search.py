"""Idempotent zero-re-embedding migration from Amazon OpenSearch (+ DynamoDB fallback) to Qdrant.

Streams existing 2048-d float32 vectors directly out of in-VPC OpenSearch via the scroll API
and optionally supplements any pre-OpenSearch DynamoDB vectors not already present, upserting
batches into Qdrant with deterministic point UUIDs (fully idempotent).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config as BotoConfig

from paper_core.backfill_opensearch import (
    DEFAULT_PARTITION_KEY,
    DEFAULT_SORT_KEY_PREFIX,
    parse_ddb_memory_item,
)
from paper_core.search_engine import (
    OpenSearchHybridSearchEngine,
    QdrantHybridSearchEngine,
    SearchChunk,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class QdrantMigrationStats:
    """Summary metrics from an OpenSearch/DynamoDB -> Qdrant migration run."""

    source_opensearch_count: int = 0
    migrated_from_opensearch: int = 0
    migrated_from_dynamodb: int = 0
    dynamodb_scanned: int = 0
    dynamodb_skipped_existing: int = 0
    batches: int = 0
    errors: int = 0
    elapsed_seconds: float = 0.0
    final_qdrant_count: int | None = None
    final_paper_count: int | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        total = self.migrated_from_opensearch + self.migrated_from_dynamodb
        rate = total / self.elapsed_seconds if self.elapsed_seconds > 0 else 0.0
        return {
            "source_opensearch_count": self.source_opensearch_count,
            "migrated_from_opensearch": self.migrated_from_opensearch,
            "migrated_from_dynamodb": self.migrated_from_dynamodb,
            "total_migrated": total,
            "dynamodb_scanned": self.dynamodb_scanned,
            "dynamodb_skipped_existing": self.dynamodb_skipped_existing,
            "batches": self.batches,
            "errors": self.errors,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "docs_per_second": round(rate, 2),
            "final_qdrant_count": self.final_qdrant_count,
            "final_paper_count": self.final_paper_count,
            "dry_run": self.dry_run,
        }


async def migrate_opensearch_to_qdrant(
    *,
    target_qdrant: QdrantHybridSearchEngine,
    source_opensearch: OpenSearchHybridSearchEngine | None = None,
    dynamodb_table_name: str = "",
    aws_region: str = "eu-north-1",
    s3_bucket: str = "",
    batch_size: int = 48,
    include_dynamodb_fallback: bool = True,
    skip_references: bool = False,
    dry_run: bool = False,
    progress_out: dict[str, Any] | None = None,
    ddb_client: Any | None = None,
    s3_client: Any | None = None,
) -> QdrantMigrationStats:
    """Copy all indexed chunks + embeddings into Qdrant with zero re-embedding."""
    t0 = time.perf_counter()
    stats = QdrantMigrationStats(dry_run=dry_run)
    seen_keys: set[str] = set()
    upsert_batch_size = max(1, min(int(batch_size), 128))
    scroll_size = max(upsert_batch_size, 150)

    def _sync_progress(phase: str) -> None:
        if progress_out is None:
            return
        stats.elapsed_seconds = time.perf_counter() - t0
        progress_out["phase"] = phase
        progress_out["stats"] = stats.to_dict()

    if not dry_run:
        await target_qdrant.ensure_collection()

    # Phase 1: stream all vectors from in-VPC OpenSearch (covers post-OpenSearch papers + backfilled ones)
    if source_opensearch is not None:
        try:
            stats.source_opensearch_count = await source_opensearch.count_documents()
        except Exception:
            logger.warning("Failed reading OpenSearch source document count.", exc_info=True)
        _sync_progress("streaming_opensearch")

        pending: list[SearchChunk] = []
        async for scroll_batch in source_opensearch.iter_all_chunks(batch_size=scroll_size):
            for chunk in scroll_batch:
                if skip_references and chunk.metadata.get("is_reference") is True:
                    continue
                if chunk.key in seen_keys:
                    continue
                seen_keys.add(chunk.key)
                pending.append(chunk)
                if len(pending) >= upsert_batch_size:
                    await _flush_qdrant_batch(
                        target_qdrant,
                        pending,
                        stats=stats,
                        source="opensearch",
                        dry_run=dry_run,
                    )
                    pending.clear()
                    _sync_progress("streaming_opensearch")
        if pending:
            await _flush_qdrant_batch(
                target_qdrant,
                pending,
                stats=stats,
                source="opensearch",
                dry_run=dry_run,
            )
            pending.clear()
            _sync_progress("streaming_opensearch")

    # Phase 2: optional idempotent catch-up from DynamoDB library/papers (covers any pre-OpenSearch vectors)
    if include_dynamodb_fallback and dynamodb_table_name:
        _sync_progress("backfilling_dynamodb")
        boto_cfg = BotoConfig(retries={"max_attempts": 5, "mode": "adaptive"})
        ddb = ddb_client or boto3.client("dynamodb", region_name=aws_region, config=boto_cfg)
        s3 = (
            s3_client
            if s3_client is not None
            else (boto3.client("s3", region_name=aws_region, config=boto_cfg) if s3_bucket else None)
        )
        pending_ddb: list[SearchChunk] = []
        last_key: dict[str, Any] | None = None
        while True:
            query_kwargs: dict[str, Any] = {
                "TableName": dynamodb_table_name,
                "KeyConditionExpression": "pk = :pk AND begins_with(sk, :prefix)",
                "ExpressionAttributeValues": {
                    ":pk": {"S": DEFAULT_PARTITION_KEY},
                    ":prefix": {"S": DEFAULT_SORT_KEY_PREFIX},
                },
            }
            if last_key:
                query_kwargs["ExclusiveStartKey"] = last_key

            resp = await asyncio.to_thread(ddb.query, **query_kwargs)
            for item in resp.get("Items") or []:
                stats.dynamodb_scanned += 1
                chunk, _reason = parse_ddb_memory_item(
                    item,
                    expected_dimensions=target_qdrant.dimensions,
                    skip_references=skip_references,
                    s3_client=s3,
                    s3_bucket=s3_bucket,
                )
                if chunk is None:
                    continue
                if chunk.key in seen_keys:
                    stats.dynamodb_skipped_existing += 1
                    continue
                seen_keys.add(chunk.key)
                pending_ddb.append(chunk)
                if len(pending_ddb) >= upsert_batch_size:
                    await _flush_qdrant_batch(
                        target_qdrant,
                        pending_ddb,
                        stats=stats,
                        source="dynamodb",
                        dry_run=dry_run,
                    )
                    pending_ddb.clear()
                    _sync_progress("backfilling_dynamodb")

            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break

        if pending_ddb:
            await _flush_qdrant_batch(
                target_qdrant,
                pending_ddb,
                stats=stats,
                source="dynamodb",
                dry_run=dry_run,
            )
            pending_ddb.clear()

    if not dry_run:
        try:
            stats.final_qdrant_count = await target_qdrant.count_documents()
            paper_counts = await target_qdrant.paper_chunk_counts()
            stats.final_paper_count = len(paper_counts)
        except Exception:
            logger.warning("Failed fetching final Qdrant counts after migration.", exc_info=True)

    stats.elapsed_seconds = time.perf_counter() - t0
    _sync_progress("completed" if stats.errors == 0 else "completed_with_errors")
    return stats


async def _flush_qdrant_batch(
    target_qdrant: QdrantHybridSearchEngine,
    batch: list[SearchChunk],
    *,
    stats: QdrantMigrationStats,
    source: str,
    dry_run: bool,
) -> None:
    if not batch:
        return
    if dry_run:
        stats.batches += 1
        if source == "opensearch":
            stats.migrated_from_opensearch += len(batch)
        else:
            stats.migrated_from_dynamodb += len(batch)
        return
    try:
        await target_qdrant.upsert_chunks(batch, batch_size=len(batch), wait=True)
        stats.batches += 1
        if source == "opensearch":
            stats.migrated_from_opensearch += len(batch)
        else:
            stats.migrated_from_dynamodb += len(batch)
    except Exception:
        stats.errors += len(batch)
        logger.warning(
            "Qdrant migration batch upsert failed (%d chunks from %s).",
            len(batch),
            source,
            exc_info=True,
        )

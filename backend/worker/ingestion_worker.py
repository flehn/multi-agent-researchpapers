"""AWS Lambda worker triggered by SQS (MaximumConcurrency=10) for batch ingestion & recursive reference crawling.

Each SQS message represents either:
- ``task_type == "acquire_paper"`` (default): download, verify, and save one paper via
  AgentCore Runtime ``action="acquire_paper"``. When ``job_type == "reference_crawl"``
  and the paper is newly saved at ``depth < max_depth`` (and the crawl job still has
  remaining budget and is not cancelled), the worker enqueues a follow-up
  ``crawl_references`` message so the recursive crawl continues safely across hops.
  If acquisition ends in a non-saved terminal state (``failed``, ``rejected``,
  ``paywalled``, ``duplicate``), the active budget slot is atomically released so
  valid depth-2/depth-3 papers can still fill ``max_papers`` up to a hard attempt cap.
- ``task_type == "crawl_references"``: atomically claim the paper in
  ``PK=BATCHJOB_CRAWLED#<job_id>``, short-circuit before calling AgentCore if the job
  is cancelled or at budget, invoke AgentCore Runtime ``action="crawl_references"``,
  filter out papers already in the global library via O(1) ``AGENT_STORAGE_TABLE_NAME``
  lookups, atomically deduplicate via ``PK=BATCHJOB_DEDUP#<job_id>`` conditional puts,
  reserve collision-free ``next_index`` / ``active_count`` slots on ``META``, persist
  new ``ITEM#`` rows, and fan out staggered ``acquire_paper`` SQS messages with
  partial-batch retry.
- ``task_type == "extract_facts"``: invoke AgentCore Runtime ``action="extract_facts"``
  asynchronously for a newly ingested paper without blocking the ingestion request.
- ``task_type == "cross_paper_synthesis"``: invoke AgentCore Runtime
  ``action="cross_paper_synthesis"`` in a dedicated isolated ``runtimeSessionId`` so
  background Cross-Paper Fact Synthesis runs asynchronously without blocking or sharing
  compute with any active user session.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import time
import uuid
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DEFAULT_MAX_DEPTH = 1
DEFAULT_MAX_PAPERS = 200
DEFAULT_MAX_REFS_PER_PAPER = 200
PAPERS_CATALOG_PK = "papers/catalog"
_NON_SAVED_RELEASE_STATUSES = frozenset({"failed", "rejected", "paywalled", "duplicate", "cancelled"})

_TRANSIENT_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "RequestTimeout",
        "RequestTimeoutException",
        "ModelTimeoutException",
        "ProvisionedThroughputExceededException",
    }
)
# AgentCore reports a session lost mid-invocation as a generic RuntimeClientError, so match its text.
_SESSION_LOST_MESSAGE = "runtime initialization time exceeded"

_DDB_TABLE: Any | None = None
_CATALOG_TABLE: Any | None = None
_AGENTCORE_CLIENT: Any | None = None
_SQS_CLIENT: Any | None = None


def _get_ddb_table(table_name: str, region: str) -> Any:
    global _DDB_TABLE
    if _DDB_TABLE is None:
        ddb = boto3.resource("dynamodb", region_name=region)
        _DDB_TABLE = ddb.Table(table_name)
    return _DDB_TABLE


def _get_catalog_table(table_name: str, region: str) -> Any | None:
    global _CATALOG_TABLE
    if not table_name:
        return None
    if _CATALOG_TABLE is None:
        ddb = boto3.resource("dynamodb", region_name=region)
        _CATALOG_TABLE = ddb.Table(table_name)
    return _CATALOG_TABLE


def _get_agentcore_client(region: str) -> Any:
    global _AGENTCORE_CLIENT
    if _AGENTCORE_CLIENT is None:
        _AGENTCORE_CLIENT = boto3.client(
            "bedrock-agentcore",
            region_name=region,
            # No client retries: after a read timeout the job is still running, so a retry starts it
            # twice and overruns the 300 s Lambda timeout. SQS redelivers failed jobs instead.
            config=BotoConfig(
                read_timeout=280, connect_timeout=10, retries={"total_max_attempts": 1}
            ),
        )
    return _AGENTCORE_CLIENT


def _get_sqs_client(region: str) -> Any:
    global _SQS_CLIENT
    if _SQS_CLIENT is None:
        _SQS_CLIENT = boto3.client("sqs", region_name=region)
    return _SQS_CLIENT


def _hard_attempt_cap(max_papers: int) -> int:
    bounded = max(1, int(max_papers))
    return min(max(bounded * 2, bounded + 20), 1000)


def _norm_doi(value: str) -> str:
    raw = (value or "").strip().lower()
    raw = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw)
    raw = re.sub(r"^doi:\s*", "", raw)
    return raw.strip(" .;,/)")


def _norm_arxiv(value: str) -> str:
    m = re.search(r"(\d{4}\.\d{4,5})(?:v\d+)?", value or "")
    return m.group(1) if m else ""


def _norm_title(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _dedup_keys(*, doi: str = "", arxiv_id: str = "", url: str = "", title: str = "") -> set[str]:
    keys: set[str] = set()
    nd = _norm_doi(doi)
    if nd:
        keys.add(f"doi:{nd}")
    na = _norm_arxiv(arxiv_id or url)
    if na:
        keys.add(f"arxiv:{na}")
    nu = (url or "").strip().rstrip("/").lower()
    if nu:
        keys.add(f"url:{nu}")
    nt = _norm_title(title)
    if len(nt) >= 12:
        keys.add(f"title:{nt}")
    return keys


def _is_conditional_check_failed(exc: Exception) -> bool:
    if isinstance(exc, ClientError):
        return str(exc.response.get("Error", {}).get("Code", "")) == "ConditionalCheckFailedException"
    return False


def _load_job_meta(table: Any, job_id: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Fetch only the META row for ``job_id`` (O(1) single GetItem)."""
    if not job_id or not hasattr(table, "get_item"):
        return None, {}
    try:
        resp = table.get_item(Key={"PK": f"BATCHJOB#{job_id}", "SK": "META"})
    except Exception:
        return None, {}
    row = (resp or {}).get("Item")
    if not row:
        return None, {}
    meta_json: dict[str, Any] = {}
    if row.get("job_meta_json"):
        try:
            meta_json = json.loads(row["job_meta_json"])
        except Exception:
            meta_json = {}
    return row, meta_json


def _is_job_cancelled(table: Any, job_id: str) -> bool:
    row, meta_json = _load_job_meta(table, job_id)
    if not row:
        return False
    if "cancelled" in row:
        return bool(row["cancelled"])
    return bool(meta_json.get("cancelled", False))


def _job_has_remaining_budget(table: Any, job_id: str, fallback_max_papers: int) -> bool:
    """Cheap O(1) META check to short-circuit before calling AgentCore when cancelled or full."""
    if not job_id:
        return True
    row, meta_json = _load_job_meta(table, job_id)
    if not row:
        return True
    cancelled = bool(row.get("cancelled", meta_json.get("cancelled", False)))
    if cancelled:
        return False
    eff_max = int(row.get("max_papers") or meta_json.get("max_papers") or fallback_max_papers or DEFAULT_MAX_PAPERS)
    hard_cap = _hard_attempt_cap(eff_max)
    active_count = int(row.get("active_count", 0) or 0)
    total_dispatched = int(row.get("total_dispatched", 0) or 0)
    return active_count < eff_max and total_dispatched < hard_cap


def _load_catalog_title_url_keys(catalog_table: Any | None) -> set[str]:
    """Load normalized title/URL dedup keys from ``papers/catalog`` ``meta/`` rows (fail-open)."""
    if catalog_table is None or not hasattr(catalog_table, "query"):
        return set()
    keys: set[str] = set()
    last_key = None
    pages = 0
    try:
        while pages < 10:
            query_kwargs: dict[str, Any] = {
                "KeyConditionExpression": Key("pk").eq(PAPERS_CATALOG_PK)
                & Key("sk").begins_with("meta/"),
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = catalog_table.query(**query_kwargs)
            pages += 1
            for item in (resp or {}).get("Items") or []:
                raw_data = item.get("data") or item.get("value") or item.get("payload")
                parsed: dict[str, Any] | None = None
                if isinstance(raw_data, dict):
                    parsed = raw_data
                elif isinstance(raw_data, str) and raw_data:
                    with contextlib.suppress(Exception):
                        obj = json.loads(raw_data)
                        if isinstance(obj, dict):
                            parsed = obj
                if parsed is None:
                    # Fallback if item stores top-level title/source_ref directly
                    parsed = item if isinstance(item, dict) else {}
                title_val = str(parsed.get("title") or "")
                url_val = str(parsed.get("source_ref") or parsed.get("url") or "")
                doi_val = str(parsed.get("doi") or "")
                arxiv_val = str(parsed.get("arxiv_id") or "")
                keys |= _dedup_keys(doi=doi_val, arxiv_id=arxiv_val, url=url_val, title=title_val)
            last_key = (resp or {}).get("LastEvaluatedKey")
            if not last_key:
                break
    except Exception as exc:
        logger.debug("Catalog meta title/URL preload skipped: %s", exc)
    return keys


def _is_in_global_library(
    catalog_table: Any | None,
    *,
    doi: str = "",
    arxiv_id: str = "",
    url: str = "",
    title: str = "",
    catalog_keys: set[str] | None = None,
) -> bool:
    """O(1) DynamoDB GetItem + title/URL pre-check against ``papers/catalog`` to skip already-ingested papers."""
    if catalog_keys:
        cand_keys = _dedup_keys(doi=doi, arxiv_id=arxiv_id, url=url, title=title)
        if cand_keys and (cand_keys & catalog_keys):
            return True

    if catalog_table is None or not hasattr(catalog_table, "get_item"):
        return False

    checks: list[str] = []
    if arxiv_id:
        checks.append(f"arxiv/{arxiv_id}")
    if doi:
        digest = hashlib.sha256(doi.encode("utf-8")).hexdigest()
        checks.append(f"doi/{digest}")
    norm_url = (url or "").strip().rstrip("/").lower()
    if norm_url:
        checks.append(f"url/{hashlib.sha256(norm_url.encode('utf-8')).hexdigest()}")
    norm_title = _norm_title(title)
    if len(norm_title) >= 12:
        checks.append(f"title/{hashlib.sha256(norm_title.encode('utf-8')).hexdigest()}")

    for sk in checks:
        try:
            resp = catalog_table.get_item(
                Key={"pk": PAPERS_CATALOG_PK, "sk": sk},
                ProjectionExpression="pk, sk",
            )
            if (resp or {}).get("Item"):
                return True
        except Exception as exc:
            logger.debug("Catalog pre-check skipped for sk=%s: %s", sk, exc)
    return False


def _try_claim_paper_crawl(table: Any, job_id: str, paper_id: str, expires_at: int) -> bool:
    """Atomically claim ``paper_id`` in ``BATCHJOB_CRAWLED#<job_id>`` so it is crawled at most once."""
    if not job_id or not paper_id or not hasattr(table, "put_item"):
        return True
    try:
        table.put_item(
            Item={
                "PK": f"BATCHJOB_CRAWLED#{job_id}",
                "SK": paper_id,
                "job_id": job_id,
                "paper_id": paper_id,
                "expires_at": expires_at,
            },
            ConditionExpression="attribute_not_exists(PK)",
        )
        return True
    except Exception as exc:
        if _is_conditional_check_failed(exc):
            return False
        raise


def _release_paper_crawl_claim(table: Any, job_id: str, paper_id: str) -> None:
    """Release a paper crawl claim after a transient AgentCore failure so SQS retry can succeed."""
    if not job_id or not paper_id or not hasattr(table, "delete_item"):
        return
    try:
        table.delete_item(Key={"PK": f"BATCHJOB_CRAWLED#{job_id}", "SK": paper_id})
    except Exception:
        logger.debug("Could not release crawl claim job=%s paper=%s", job_id, paper_id)


def _record_crawled_paper_on_meta(table: Any, job_id: str, paper_id: str) -> None:
    """Append ``paper_id`` to ``META.crawled_paper_ids`` without read-modify-write overwrite races."""
    if not job_id or not paper_id or not hasattr(table, "update_item"):
        return
    try:
        table.update_item(
            Key={"PK": f"BATCHJOB#{job_id}", "SK": "META"},
            UpdateExpression=(
                "SET crawled_paper_ids = list_append(if_not_exists(crawled_paper_ids, :empty), :new_pid), "
                "updated_at_ms = :ts"
            ),
            ExpressionAttributeValues={
                ":empty": [],
                ":new_pid": [paper_id],
                ":ts": int(time.time() * 1000),
            },
        )
    except Exception:
        logger.debug("Failed to append crawled_paper_ids on META job=%s paper=%s", job_id, paper_id)


def _try_claim_dedup_keys(table: Any, job_id: str, keys: set[str], expires_at: int) -> bool:
    """Atomically claim candidate dedup keys in ``BATCHJOB_DEDUP#<job_id>`` (O(1) per key)."""
    if not keys:
        return True
    claimed: list[str] = []
    for key in sorted(keys):
        # DynamoDB SK limit is 1024 bytes; hash long normalized keys safely.
        sk = key if len(key.encode("utf-8")) <= 200 else f"h:{hashlib.sha256(key.encode('utf-8')).hexdigest()}"
        try:
            table.put_item(
                Item={
                    "PK": f"BATCHJOB_DEDUP#{job_id}",
                    "SK": sk,
                    "job_id": job_id,
                    "expires_at": expires_at,
                },
                ConditionExpression="attribute_not_exists(PK)",
            )
            claimed.append(sk)
        except Exception as exc:
            if _is_conditional_check_failed(exc):
                # Roll back any partial keys claimed for this duplicate candidate
                if hasattr(table, "delete_item"):
                    for prev_sk in claimed:
                        with contextlib.suppress(Exception):
                            table.delete_item(Key={"PK": f"BATCHJOB_DEDUP#{job_id}", "SK": prev_sk})
                return False
            raise
    return True


def _reserve_crawl_slot(
    table: Any,
    job_id: str,
    *,
    max_papers: int,
    hard_cap: int,
) -> tuple[bool, int | None]:
    """Atomically reserve 1 budget slot and allocate a collision-free ``next_index`` on ``META``.

    Returns ``(reserved, allocated_index)``. ``allocated_index`` may be ``None`` if a
    simplified mock table does not return ``Attributes``.
    """
    try:
        resp = table.update_item(
            Key={"PK": f"BATCHJOB#{job_id}", "SK": "META"},
            UpdateExpression="ADD next_index :one, active_count :one, total_dispatched :one SET updated_at_ms = :ts",
            ConditionExpression=(
                "(attribute_not_exists(cancelled) OR cancelled = :false) "
                "AND (attribute_not_exists(active_count) OR active_count < :max_papers) "
                "AND (attribute_not_exists(total_dispatched) OR total_dispatched < :hard_cap)"
            ),
            ExpressionAttributeValues={
                ":one": 1,
                ":false": False,
                ":max_papers": max_papers,
                ":hard_cap": hard_cap,
                ":ts": int(time.time() * 1000),
            },
            ReturnValues="UPDATED_NEW",
        )
    except Exception as exc:
        if _is_conditional_check_failed(exc):
            return False, None
        raise

    attrs = (resp or {}).get("Attributes") if isinstance(resp, dict) else None
    if isinstance(attrs, dict) and "next_index" in attrs:
        return True, int(attrs["next_index"]) - 1
    return True, None


def _release_budget_slot(table: Any, job_id: str) -> None:
    """Atomically release 1 active budget slot when an item ends in failed/rejected/paywalled/duplicate."""
    if not job_id or not hasattr(table, "update_item"):
        return
    try:
        table.update_item(
            Key={"PK": f"BATCHJOB#{job_id}", "SK": "META"},
            UpdateExpression="ADD active_count :neg_one SET updated_at_ms = :ts",
            ConditionExpression="active_count > :zero",
            ExpressionAttributeValues={
                ":neg_one": -1,
                ":zero": 0,
                ":ts": int(time.time() * 1000),
            },
        )
    except Exception as exc:
        if not _is_conditional_check_failed(exc):
            logger.debug("Could not release budget slot for job=%s: %s", job_id, exc)


def _update_job_item(
    table: Any,
    *,
    job_id: str,
    item_id: str,
    index: int,
    status: str,
    message: str = "",
    paper_id: str | None = None,
    saved_title: str | None = None,
) -> None:
    now_ms = int(time.time() * 1000)
    expr_parts = ["#st = :st", "#msg = :msg", "updated_at_ms = :ts"]
    expr_names = {"#st": "status", "#msg": "message"}
    expr_values: dict[str, Any] = {
        ":st": status,
        ":msg": (message or "")[:1000],
        ":ts": now_ms,
    }
    if paper_id:
        expr_parts.append("paper_id = :pid")
        expr_values[":pid"] = paper_id
    if saved_title:
        expr_parts.append("saved_title = :stitle")
        expr_values[":stitle"] = saved_title[:300]

    table.update_item(
        Key={"PK": f"BATCHJOB#{job_id}", "SK": f"ITEM#{index:05d}#{item_id}"},
        UpdateExpression="SET " + ", ".join(expr_parts),
        ExpressionAttributeNames=expr_names,
        ExpressionAttributeValues=expr_values,
    )


def _safe_session_id(prefix: str, job_id: str, suffix: str) -> str:
    raw = f"{prefix}-{job_id}-{suffix}-worker"
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", raw)
    # Bedrock AgentCore requires runtimeSessionId length >= 33 characters.
    if len(cleaned) < 33:
        cleaned = (cleaned + "-" + "0" * 33)[:36]
    return cleaned[:64]


def _stop_agentcore_session(
    agentcore_client: Any,
    agent_runtime_arn: str,
    session_id: str,
) -> None:
    """Release one-shot AgentCore microVM memory immediately after a worker task finishes (fail-open)."""
    stop_fn = getattr(agentcore_client, "stop_runtime_session", None)
    if not callable(stop_fn) or not agent_runtime_arn or not session_id:
        return
    try:
        stop_fn(agentRuntimeArn=agent_runtime_arn, runtimeSessionId=session_id)
    except Exception:
        logger.warning(
            "Failed to stop one-shot AgentCore session_id=%s (non-fatal; will expire on idle timeout)",
            session_id,
            exc_info=True,
        )


def _classify_agent_response(resp_json: dict[str, Any]) -> tuple[str, str, str | None, str | None]:
    """Map AgentCore ``acquire_paper`` JSON response into (item_status, message, paper_id, saved_title)."""
    ingestion = resp_json.get("ingestion") or {}
    paper = resp_json.get("paper") or {}
    if not paper and isinstance(resp_json.get("ingested_papers"), list) and resp_json["ingested_papers"]:
        paper = resp_json["ingested_papers"][0] or {}

    paper_id = str(paper.get("paper_id") or "") or None
    saved_title = str(paper.get("title") or "") or None
    message = str(ingestion.get("message") or resp_json.get("response") or resp_json.get("error") or "").strip()
    ing_status = str(ingestion.get("status") or "").lower().strip()

    if ing_status == "ingested" or paper_id:
        lower_msg = message.lower()
        if "already exists" in lower_msg or "duplicate" in lower_msg or "already in library" in lower_msg:
            return "duplicate", message or "Paper already in library.", paper_id, saved_title
        return "saved", message or "Paper downloaded and indexed.", paper_id, saved_title
    if ing_status == "paywalled":
        return "paywalled", message or "Full paper is behind a paywall.", None, None
    if ing_status == "rejected":
        return "rejected", message or "Not a valid research paper.", None, None
    return "failed", message or "Paper acquisition failed.", None, None


def _is_transient_exception(exc: Exception) -> bool:
    if isinstance(exc, ClientError):
        code = str(exc.response.get("Error", {}).get("Code", ""))
        status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) or 0)
        if code == "RuntimeClientError":
            message = str(exc.response.get("Error", {}).get("Message", ""))
            if _SESSION_LOST_MESSAGE in message.lower():
                return True
        return code in _TRANSIENT_ERROR_CODES or status >= 500 or status == 429
    name = type(exc).__name__
    return name in {"ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError", "TimeoutError"}


def _send_sqs_messages(
    sqs_client: Any,
    queue_url: str,
    bodies: list[str],
    *,
    stagger_seconds: int = 0,
) -> None:
    """Send SQS messages in batches of 10 with optional burst-smoothing stagger and partial-failure retry."""
    if not sqs_client or not queue_url or not bodies:
        return
    total = len(bodies)
    for start in range(0, total, 10):
        chunk = bodies[start : start + 10]
        if hasattr(sqs_client, "send_message_batch"):
            entries: list[dict[str, Any]] = []
            for offset, msg in enumerate(chunk):
                idx = start + offset
                entry: dict[str, Any] = {"Id": f"msg-{idx}", "MessageBody": msg}
                if stagger_seconds > 0 and total > 5:
                    delay = min(15, (idx * stagger_seconds) // max(total - 1, 1))
                    if delay > 0:
                        entry["DelaySeconds"] = delay
                entries.append(entry)

            pending = entries
            for attempt in range(3):
                resp = sqs_client.send_message_batch(QueueUrl=queue_url, Entries=pending)
                failed = (resp or {}).get("Failed") if isinstance(resp, dict) else None
                if not failed:
                    break
                failed_ids = {str(f.get("Id")) for f in failed}
                pending = [e for e in pending if e["Id"] in failed_ids]
                if not pending or attempt == 2:
                    if pending:
                        logger.warning(
                            "SQS send_message_batch still failed %d/%d entries after retries",
                            len(pending),
                            len(entries),
                        )
                    break
                time.sleep(0.2 * (2**attempt))
        else:
            for msg in chunk:
                sqs_client.send_message(QueueUrl=queue_url, MessageBody=msg)


def _append_crawl_candidates_to_ddb(
    table: Any,
    *,
    job_id: str,
    parent_paper_id: str,
    parent_title: str,
    next_depth: int,
    max_depth: int,
    max_papers: int,
    discovered: list[dict[str, Any]],
    catalog_table: Any | None = None,
) -> list[dict[str, Any]]:
    """Deduplicate, budget-check, and persist newly discovered references into the DynamoDB crawl job.

    Uses O(1) conditional puts in ``BATCHJOB_DEDUP#<job_id>`` + atomic ``META`` slot/index
    reservation when the table supports ``put_item`` (real AWS DynamoDB), eliminating O(N^2)
    partition scans and concurrent-worker race conditions. Falls back cleanly to a legacy
    partition query for minimal test doubles that omit ``put_item``.
    """
    pk = f"BATCHJOB#{job_id}"
    meta_row, meta_json = _load_job_meta(table, job_id)
    if meta_row is None:
        return []

    cancelled = bool(meta_row.get("cancelled", meta_json.get("cancelled", False)))
    _record_crawled_paper_on_meta(table, job_id, parent_paper_id)

    if cancelled or next_depth > max_depth:
        return []

    effective_max_papers = int(
        meta_row.get("max_papers") or meta_json.get("max_papers") or max_papers or DEFAULT_MAX_PAPERS
    )
    hard_cap = _hard_attempt_cap(effective_max_papers)
    now_ms = int(time.time() * 1000)
    expires_at = int(time.time()) + 14 * 86400

    seed_title = str(meta_json.get("seed_paper_title") or "")
    seed_keys = _dedup_keys(title=seed_title) if seed_title else set()

    use_atomic_claims = hasattr(table, "put_item")
    legacy_seen_keys: set[str] = set(seed_keys)
    legacy_next_index = 0
    legacy_active_remaining = effective_max_papers
    legacy_attempt_remaining = hard_cap

    if not use_atomic_claims:
        # Backward-compatible fallback for minimal test doubles without put_item.
        existing_items: list[dict[str, Any]] = []
        query_kwargs: dict[str, Any] = {"KeyConditionExpression": Key("PK").eq(pk)}
        while True:
            resp = table.query(**query_kwargs)
            for row in resp.get("Items", []):
                sk = str(row.get("SK", ""))
                if sk.startswith("ITEM#") and row.get("item_json"):
                    try:
                        parsed_item = json.loads(row["item_json"])
                        if "status" in row and row["status"]:
                            parsed_item["status"] = str(row["status"])
                        existing_items.append(parsed_item)
                    except Exception:
                        continue
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
            query_kwargs["ExclusiveStartKey"] = last_key

        for it in existing_items:
            legacy_seen_keys |= _dedup_keys(
                doi=str(it.get("doi") or ""),
                arxiv_id=str(it.get("arxiv_id") or ""),
                url=str(it.get("url") or ""),
                title=str(it.get("title") or it.get("saved_title") or ""),
            )
        active_existing = sum(
            1 for it in existing_items if str(it.get("status") or "queued") in {"queued", "processing", "saved"}
        )
        legacy_active_remaining = max(0, effective_max_papers - active_existing)
        legacy_attempt_remaining = max(0, hard_cap - len(existing_items))
        legacy_next_index = max((int(it.get("index", -1)) for it in existing_items), default=-1) + 1
        if legacy_active_remaining <= 0 or legacy_attempt_remaining <= 0:
            return []

    local_batch_seen: set[str] = set(seed_keys)
    catalog_keys = _load_catalog_title_url_keys(catalog_table)
    appended: list[dict[str, Any]] = []

    for raw in discovered:
        if not use_atomic_claims and (
            len(appended) >= legacy_active_remaining or len(appended) >= legacy_attempt_remaining
        ):
            break
        if not isinstance(raw, dict):
            continue

        url = str(raw.get("url") or "").strip()
        title = str(raw.get("title") or "").strip()[:240]
        doi = _norm_doi(str(raw.get("doi") or ""))
        arxiv_id = _norm_arxiv(str(raw.get("arxiv_id") or "") or url)
        if not (url or doi or arxiv_id or len(title) >= 12):
            continue

        keys = _dedup_keys(doi=doi, arxiv_id=arxiv_id, url=url, title=title)
        if keys and (keys & local_batch_seen):
            continue

        # Global library pre-check (arxiv/doi + title/URL): skip papers already in papers/catalog.
        if _is_in_global_library(
            catalog_table,
            doi=doi,
            arxiv_id=arxiv_id,
            url=url,
            title=title,
            catalog_keys=catalog_keys,
        ):
            local_batch_seen |= keys
            continue

        if use_atomic_claims:
            if not _try_claim_dedup_keys(table, job_id, keys, expires_at):
                local_batch_seen |= keys
                continue
            reserved, allocated_idx = _reserve_crawl_slot(
                table,
                job_id,
                max_papers=effective_max_papers,
                hard_cap=hard_cap,
            )
            if not reserved:
                # Budget exhausted or job cancelled concurrently — stop immediately.
                break
            item_index = allocated_idx if allocated_idx is not None else legacy_next_index
            if allocated_idx is None:
                legacy_next_index += 1
        else:
            if keys and (keys & legacy_seen_keys):
                continue
            legacy_seen_keys |= keys
            item_index = legacy_next_index
            legacy_next_index += 1

        local_batch_seen |= keys
        item_id = uuid.uuid4().hex[:10]
        notes = f"Cited by: {parent_title}" if parent_title else f"Depth {next_depth} reference"
        item_dict = {
            "item_id": item_id,
            "index": item_index,
            "url": url,
            "title": title,
            "doi": doi,
            "arxiv_id": arxiv_id,
            "notes": notes[:300],
            "depth": next_depth,
            "parent_paper_id": parent_paper_id,
            "parent_title": parent_title[:240],
            "status": "queued",
            "paper_id": None,
            "saved_title": None,
            "message": f"Queued from depth-{next_depth - 1} references...",
            "updated_at_ms": now_ms,
        }
        appended.append(item_dict)

    if appended:
        with table.batch_writer() as writer:
            for item in appended:
                writer.put_item(
                    Item={
                        "PK": pk,
                        "SK": f"ITEM#{item['index']:05d}#{item['item_id']}",
                        "job_id": job_id,
                        "item_id": item["item_id"],
                        "index": item["index"],
                        "status": item["status"],
                        "expires_at": expires_at,
                        "item_json": json.dumps(item),
                    }
                )
    return appended


def _process_extract_facts_record(
    body: dict[str, Any],
    *,
    agentcore_client: Any,
    agent_runtime_arn: str,
) -> None:
    """Invoke AgentCore ``action="extract_facts"`` asynchronously for a newly ingested paper."""
    paper_id = str(body.get("paper_id") or "").strip()
    user_id = str(body.get("user_id") or "anonymous")
    job_id = str(body.get("job_id") or "").strip()
    force = bool(body.get("force", False))
    if not paper_id:
        return

    payload: dict[str, Any] = {
        "action": "extract_facts",
        "paper_id": paper_id,
        "user_id": user_id,
        "metadata": {"force": force, "job_id": job_id} if job_id else {"force": force},
    }
    if requested_at_ms := int(body.get("requested_at_ms") or 0):
        # Lets the agent skip a request that the queue delivers a second time.
        payload["metadata"]["requested_at_ms"] = requested_at_ms
    if job_id:
        payload["job_id"] = job_id
    session_id = _safe_session_id("facts", job_id or "async", paper_id)
    try:
        response = agentcore_client.invoke_agent_runtime(
            agentRuntimeArn=agent_runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        raw_body = response["response"].read().decode("utf-8")
        resp_json = json.loads(raw_body)
        logger.info(
            "extract_facts completed paper_id=%s job_id=%s response=%s",
            paper_id,
            job_id or "-",
            str(resp_json.get("response") or "")[:200],
        )
    except Exception as exc:
        logger.exception("extract_facts failed for paper_id=%s job_id=%s", paper_id, job_id)
        if _is_transient_exception(exc):
            raise
    finally:
        _stop_agentcore_session(agentcore_client, agent_runtime_arn, session_id)


def _process_crawl_references_record(
    body: dict[str, Any],
    *,
    table: Any,
    agentcore_client: Any,
    agent_runtime_arn: str,
    sqs_client: Any | None = None,
    queue_url: str = "",
    catalog_table: Any | None = None,
) -> None:
    job_id = str(body.get("job_id") or "").strip()
    user_id = str(body.get("user_id") or "anonymous")
    paper_id = str(body.get("paper_id") or "").strip()
    paper_title = str(body.get("paper_title") or "").strip()
    depth = int(body.get("depth", 0))
    max_depth = int(body.get("max_depth", DEFAULT_MAX_DEPTH))
    max_papers = int(body.get("max_papers", DEFAULT_MAX_PAPERS))
    max_refs_per_paper = int(body.get("max_refs_per_paper", DEFAULT_MAX_REFS_PER_PAPER))

    if not paper_id or depth >= max_depth:
        return
    if job_id and not _job_has_remaining_budget(table, job_id, max_papers):
        logger.info(
            "Skipping crawl_references (cancelled or budget reached) job=%s paper=%s depth=%d",
            job_id,
            paper_id,
            depth,
        )
        return

    expires_at = int(time.time()) + 14 * 86400
    if job_id and not _try_claim_paper_crawl(table, job_id, paper_id, expires_at):
        logger.info("Skipping duplicate crawl_references claim job=%s paper=%s", job_id, paper_id)
        return

    payload: dict[str, Any] = {
        "action": "crawl_references",
        "user_id": user_id,
        "paper_id": paper_id,
        "depth": depth,
        "max_refs_per_paper": max_refs_per_paper,
    }
    if job_id:
        payload["job_id"] = job_id
        payload["metadata"] = {"job_id": job_id}
    session_id = _safe_session_id("crawl", job_id or "single", paper_id)
    try:
        response = agentcore_client.invoke_agent_runtime(
            agentRuntimeArn=agent_runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        raw_body = response["response"].read().decode("utf-8")
        resp_json = json.loads(raw_body)
    except Exception as exc:
        logger.exception("crawl_references failed for job=%s paper=%s", job_id, paper_id)
        if _is_transient_exception(exc):
            if job_id:
                _release_paper_crawl_claim(table, job_id, paper_id)
            raise
        if job_id:
            _record_crawled_paper_on_meta(table, job_id, paper_id)
        return
    finally:
        _stop_agentcore_session(agentcore_client, agent_runtime_arn, session_id)

    crawl_result = resp_json.get("crawl_result") or {}
    discovered = list(crawl_result.get("discovered_references") or [])
    resolved_title = str(crawl_result.get("paper_title") or paper_title or "")

    if not job_id:
        return

    appended = _append_crawl_candidates_to_ddb(
        table,
        job_id=job_id,
        parent_paper_id=paper_id,
        parent_title=resolved_title,
        next_depth=depth + 1,
        max_depth=max_depth,
        max_papers=max_papers,
        discovered=discovered,
        catalog_table=catalog_table,
    )
    if appended and sqs_client and queue_url:
        msg_bodies = [
            json.dumps(
                {
                    "task_type": "acquire_paper",
                    "job_type": "reference_crawl",
                    "job_id": job_id,
                    "item_id": it["item_id"],
                    "index": it["index"],
                    "user_id": user_id,
                    "url": it["url"],
                    "title": it["title"],
                    "doi": it["doi"],
                    "arxiv_id": it["arxiv_id"],
                    "notes": it["notes"],
                    "depth": it["depth"],
                    "max_depth": max_depth,
                    "max_papers": max_papers,
                    "max_refs_per_paper": max_refs_per_paper,
                    "parent_paper_id": paper_id,
                    "parent_title": resolved_title,
                    "enqueued_at_ms": int(time.time() * 1000),
                }
            )
            for it in appended
        ]
        _send_sqs_messages(sqs_client, queue_url, msg_bodies, stagger_seconds=12)


def _process_merge_papers_record(
    body: dict[str, Any],
    *,
    agentcore_client: Any,
    agent_runtime_arn: str,
) -> None:
    """Merge two stored copies of one paper. A second delivery finds the extra copy gone."""
    keep_id = str(body["paper_id"])
    extra_id = str(body["extra_paper_id"])
    session_id = _safe_session_id("merge", keep_id, extra_id)
    try:
        response = agentcore_client.invoke_agent_runtime(
            agentRuntimeArn=agent_runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(
                {
                    "action": "merge_papers",
                    "paper_id": keep_id,
                    "user_id": str(body.get("user_id") or "background"),
                    "metadata": {"extra_paper_id": extra_id},
                }
            ).encode("utf-8"),
        )
        answer = json.loads(response["response"].read().decode("utf-8"))
        # A warning, because Lambda hides INFO here and this is the only record of a rare deletion.
        logger.warning(
            "merge_papers keep=%s extra=%s result=%s", keep_id, extra_id, answer.get("response")
        )
    except Exception as exc:
        logger.exception("merge_papers failed keep=%s extra=%s", keep_id, extra_id)
        if _is_transient_exception(exc):
            raise
    finally:
        _stop_agentcore_session(agentcore_client, agent_runtime_arn, session_id)


def _process_cross_paper_synthesis_record(
    body: dict[str, Any],
    *,
    agentcore_client: Any,
    agent_runtime_arn: str,
) -> None:
    """Invoke AgentCore Runtime ``action="cross_paper_synthesis"`` in an isolated background session."""
    paper_id = str(body.get("paper_id") or "").strip()
    if not paper_id:
        logger.warning("Skipping cross_paper_synthesis record without paper_id")
        return

    user_id = str(body.get("user_id") or "background")
    parent_trace_id = str(body.get("parent_trace_id") or "").strip()
    trigger = str(body.get("trigger") or "post_ingest").strip()

    payload = {
        "action": "cross_paper_synthesis",
        "paper_id": paper_id,
        "user_id": user_id,
        "metadata": {
            "parent_trace_id": parent_trace_id,
            "trigger": trigger,
        },
    }
    session_id = _safe_session_id("xpaper", paper_id, uuid.uuid4().hex[:8])

    try:
        response = agentcore_client.invoke_agent_runtime(
            agentRuntimeArn=agent_runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        raw_body = response["response"].read().decode("utf-8")
        resp_json = json.loads(raw_body) if raw_body else {}
        synth = resp_json.get("cross_paper_synthesis") or {}
        logger.info(
            "Background cross_paper_synthesis finished paper_id=%s combined=%s superseded=%s",
            paper_id,
            synth.get("combined_facts_created", 0),
            len(synth.get("superseded_fact_ids") or []),
        )
    except Exception as exc:
        logger.exception("Background cross_paper_synthesis failed for paper_id=%s", paper_id)
        if _is_transient_exception(exc):
            raise
    finally:
        _stop_agentcore_session(agentcore_client, agent_runtime_arn, session_id)


def _process_challenge_facts_record(
    body: dict[str, Any],
    *,
    agentcore_client: Any,
    agent_runtime_arn: str,
) -> None:
    """Invoke AgentCore Runtime ``action="challenge_facts"`` in an isolated background session."""
    fact_id = str(body.get("fact_id") or "").strip()
    paper_id = str(body.get("paper_id") or "").strip()
    if not fact_id and not paper_id:
        logger.warning("Skipping challenge_facts record without fact_id or paper_id")
        return

    user_id = str(body.get("user_id") or "background")
    parent_trace_id = str(body.get("parent_trace_id") or "").strip()
    trigger = str(body.get("trigger") or "initial").strip()
    include_external = bool(body.get("include_external", True))
    delta_only = bool(body.get("delta_only", False))

    payload: dict[str, Any] = {
        "action": "challenge_facts",
        "user_id": user_id,
        "metadata": {
            "parent_trace_id": parent_trace_id,
            "trigger": trigger,
            "include_external": include_external,
            "delta_only": delta_only,
        },
    }
    if fact_id:
        payload["fact_id"] = fact_id
    if paper_id:
        payload["paper_id"] = paper_id

    target_key = fact_id or paper_id
    session_id = _safe_session_id("challenge", target_key, uuid.uuid4().hex[:8])

    try:
        response = agentcore_client.invoke_agent_runtime(
            agentRuntimeArn=agent_runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        raw_body = response["response"].read().decode("utf-8")
        resp_json = json.loads(raw_body) if raw_body else {}
        ch = resp_json.get("challenge_facts") or {}
        logger.info(
            "Background challenge_facts finished target=%s checked=%s updated=%s new_challenges=%s",
            target_key,
            ch.get("facts_checked", 0),
            ch.get("facts_updated", 0),
            ch.get("new_challenges_added", 0),
        )
    except Exception as exc:
        logger.exception("Background challenge_facts failed for target=%s", target_key)
        if _is_transient_exception(exc):
            raise
    finally:
        _stop_agentcore_session(agentcore_client, agent_runtime_arn, session_id)


def process_record(
    record: dict[str, Any],
    *,
    table: Any,
    agentcore_client: Any,
    agent_runtime_arn: str,
    sqs_client: Any | None = None,
    queue_url: str = "",
    crawl_queue_url: str = "",
    catalog_table: Any | None = None,
) -> None:
    """Process one SQS record (``acquire_paper``, ``crawl_references``, ``extract_facts``, ``cross_paper_synthesis``, or ``challenge_facts``)."""
    effective_crawl_queue_url = (crawl_queue_url or "").strip() or queue_url
    body = json.loads(record.get("body") or "{}")
    task_type = str(body.get("task_type") or "acquire_paper").strip()

    if task_type == "extract_facts":
        _process_extract_facts_record(
            body,
            agentcore_client=agentcore_client,
            agent_runtime_arn=agent_runtime_arn,
        )
        return

    if task_type == "merge_papers":
        _process_merge_papers_record(
            body,
            agentcore_client=agentcore_client,
            agent_runtime_arn=agent_runtime_arn,
        )
        return

    if task_type == "cross_paper_synthesis":
        _process_cross_paper_synthesis_record(
            body,
            agentcore_client=agentcore_client,
            agent_runtime_arn=agent_runtime_arn,
        )
        return

    if task_type == "challenge_facts":
        _process_challenge_facts_record(
            body,
            agentcore_client=agentcore_client,
            agent_runtime_arn=agent_runtime_arn,
        )
        return

    if task_type == "crawl_references":
        _process_crawl_references_record(
            body,
            table=table,
            agentcore_client=agentcore_client,
            agent_runtime_arn=agent_runtime_arn,
            sqs_client=sqs_client,
            queue_url=effective_crawl_queue_url,
            catalog_table=catalog_table,
        )
        return

    job_id = str(body.get("job_id") or "").strip()
    job_type = str(body.get("job_type") or "reading_list").strip()
    item_id = str(body.get("item_id") or "").strip()
    index = int(body.get("index", 0))
    user_id = str(body.get("user_id") or "anonymous")
    url = str(body.get("url") or "").strip()
    title = str(body.get("title") or "").strip()
    doi = str(body.get("doi") or "").strip()
    notes = str(body.get("notes") or "").strip()
    depth = int(body.get("depth", 0))
    max_depth = int(body.get("max_depth", DEFAULT_MAX_DEPTH))
    max_papers = int(body.get("max_papers", DEFAULT_MAX_PAPERS))
    max_refs_per_paper = int(body.get("max_refs_per_paper", DEFAULT_MAX_REFS_PER_PAPER))

    if job_id and _is_job_cancelled(table, job_id):
        if item_id:
            _update_job_item(
                table,
                job_id=job_id,
                item_id=item_id,
                index=index,
                status="cancelled",
                message="Crawl stopped by user.",
            )
            if job_type == "reference_crawl":
                _release_budget_slot(table, job_id)
        return

    if not (url or title or doi):
        if job_id and item_id:
            _update_job_item(
                table,
                job_id=job_id,
                item_id=item_id,
                index=index,
                status="rejected",
                message="No URL, title, or DOI provided.",
            )
            if job_type == "reference_crawl":
                _release_budget_slot(table, job_id)
        return

    if job_id and item_id:
        _update_job_item(
            table,
            job_id=job_id,
            item_id=item_id,
            index=index,
            status="processing",
            message="Downloading and verifying paper...",
        )

    payload: dict[str, Any] = {
        "action": "acquire_paper",
        "user_id": user_id,
        "url": url,
        "title": title,
        "doi": doi,
        "prompt": notes,
    }
    if job_id:
        payload["job_id"] = job_id
        payload["metadata"] = {"job_id": job_id}
    session_id = _safe_session_id("batch", job_id or "single", item_id or str(index))

    try:
        response = agentcore_client.invoke_agent_runtime(
            agentRuntimeArn=agent_runtime_arn,
            runtimeSessionId=session_id,
            contentType="application/json",
            accept="application/json",
            payload=json.dumps(payload).encode("utf-8"),
        )
        raw_body = response["response"].read().decode("utf-8")
        resp_json = json.loads(raw_body)
        status, message, paper_id, saved_title = _classify_agent_response(resp_json)
        if job_id and item_id:
            _update_job_item(
                table,
                job_id=job_id,
                item_id=item_id,
                index=index,
                status=status,
                message=message,
                paper_id=paper_id,
                saved_title=saved_title,
            )
        if job_type == "reference_crawl" and job_id and status in _NON_SAVED_RELEASE_STATUSES:
            _release_budget_slot(table, job_id)

        # Durable multi-hop continuation: if this is a reference crawl and we saved a new paper
        # below max_depth (and budget still remains), enqueue a crawl_references task for it.
        if (
            job_type == "reference_crawl"
            and status == "saved"
            and paper_id
            and depth < max_depth
            and sqs_client
            and effective_crawl_queue_url
            and _job_has_remaining_budget(table, job_id, max_papers)
        ):
            next_hop_msg = json.dumps(
                {
                    "task_type": "crawl_references",
                    "job_type": "reference_crawl",
                    "job_id": job_id,
                    "user_id": user_id,
                    "paper_id": paper_id,
                    "paper_title": saved_title or title,
                    "depth": depth,
                    "max_depth": max_depth,
                    "max_papers": max_papers,
                    "max_refs_per_paper": max_refs_per_paper,
                    "enqueued_at_ms": int(time.time() * 1000),
                }
            )
            _send_sqs_messages(sqs_client, effective_crawl_queue_url, [next_hop_msg])
    except Exception as exc:
        logger.exception("Batch ingestion worker failed for job=%s item=%s url=%s", job_id, item_id, url)
        if _is_transient_exception(exc):
            if job_id and item_id:
                _update_job_item(
                    table,
                    job_id=job_id,
                    item_id=item_id,
                    index=index,
                    status="queued",
                    message=f"Transient error ({type(exc).__name__}); retrying via SQS...",
                )
            raise
        if job_id and item_id:
            _update_job_item(
                table,
                job_id=job_id,
                item_id=item_id,
                index=index,
                status="failed",
                message=f"Worker error ({type(exc).__name__}): {exc}",
            )
            if job_type == "reference_crawl":
                _release_budget_slot(table, job_id)
    finally:
        _stop_agentcore_session(agentcore_client, agent_runtime_arn, session_id)


def handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    """AWS Lambda SQS event handler with partial batch failure reporting."""
    region = os.environ.get("AWS_REGION", "us-east-1")
    table_name = os.environ["DYNAMODB_TABLE_NAME"]
    agent_runtime_arn = os.environ["AGENT_RUNTIME_ARN"]
    queue_url = os.environ.get("INGESTION_QUEUE_URL", "").strip()
    crawl_queue_url = os.environ.get("REFERENCE_CRAWL_QUEUE_URL", "").strip() or queue_url
    catalog_table_name = os.environ.get("AGENT_STORAGE_TABLE_NAME", "").strip()

    table = _get_ddb_table(table_name, region)
    catalog_table = _get_catalog_table(catalog_table_name, region)
    agentcore_client = _get_agentcore_client(region)
    sqs_client = _get_sqs_client(region) if (queue_url or crawl_queue_url) else None

    batch_item_failures: list[dict[str, str]] = []
    for record in event.get("Records", []):
        msg_id = str(record.get("messageId") or "")
        try:
            process_record(
                record,
                table=table,
                agentcore_client=agentcore_client,
                agent_runtime_arn=agent_runtime_arn,
                sqs_client=sqs_client,
                queue_url=queue_url,
                crawl_queue_url=crawl_queue_url,
                catalog_table=catalog_table,
            )
        except Exception:
            if msg_id:
                batch_item_failures.append({"itemIdentifier": msg_id})

    return {"batchItemFailures": batch_item_failures}

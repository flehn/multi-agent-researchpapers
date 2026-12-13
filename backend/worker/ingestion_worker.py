"""AWS Lambda worker triggered by SQS (MaximumConcurrency=10) for batch ingestion & recursive reference crawling.

Each SQS message represents either:
- ``task_type == "acquire_paper"`` (default): download, verify, and save one paper via
  AgentCore Runtime ``action="acquire_paper"``. When ``job_type == "reference_crawl"``
  and the paper is newly saved at ``depth < max_depth``, the worker automatically enqueues
  a follow-up ``crawl_references`` message so the recursive crawl continues across hops
  without ever exceeding Lambda/AgentCore timeouts.
- ``task_type == "crawl_references"``: invoke AgentCore Runtime ``action="crawl_references"``
  (running the ``reference_crawler_agent`` backed by ``meta/muse-ember-1.1:free``, Stash,
  and Todos), deduplicate discovered references against the DynamoDB crawl job, respect
  ``max_papers`` / ``max_depth`` / ``cancelled``, write new ``ITEM#`` rows, and enqueue
  ``acquire_paper`` SQS messages for each newly discovered paper.
"""

from __future__ import annotations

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

_TRANSIENT_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "RequestTimeout",
        "RequestTimeoutException",
        "ModelTimeoutException",
    }
)

_DDB_TABLE: Any | None = None
_AGENTCORE_CLIENT: Any | None = None
_SQS_CLIENT: Any | None = None


def _get_ddb_table(table_name: str, region: str) -> Any:
    global _DDB_TABLE
    if _DDB_TABLE is None:
        ddb = boto3.resource("dynamodb", region_name=region)
        _DDB_TABLE = ddb.Table(table_name)
    return _DDB_TABLE


def _get_agentcore_client(region: str) -> Any:
    global _AGENTCORE_CLIENT
    if _AGENTCORE_CLIENT is None:
        _AGENTCORE_CLIENT = boto3.client(
            "bedrock-agentcore",
            region_name=region,
            config=BotoConfig(read_timeout=240, connect_timeout=10, retries={"max_attempts": 1}),
        )
    return _AGENTCORE_CLIENT


def _get_sqs_client(region: str) -> Any:
    global _SQS_CLIENT
    if _SQS_CLIENT is None:
        _SQS_CLIENT = boto3.client("sqs", region_name=region)
    return _SQS_CLIENT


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


def _is_job_cancelled(table: Any, job_id: str) -> bool:
    if not job_id or not hasattr(table, "get_item"):
        return False
    try:
        resp = table.get_item(Key={"PK": f"BATCHJOB#{job_id}", "SK": "META"})
    except Exception:
        return False
    row = (resp or {}).get("Item")
    if not row:
        return False
    if "cancelled" in row:
        return bool(row["cancelled"])
    meta_raw = row.get("job_meta_json")
    if meta_raw:
        try:
            return bool(json.loads(meta_raw).get("cancelled", False))
        except Exception:
            return False
    return False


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


def _classify_agent_response(resp_json: dict[str, Any]) -> tuple[str, str, str | None, str | None]:
    """Map AgentCore `acquire_paper` JSON response into (item_status, message, paper_id, saved_title)."""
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
        return code in _TRANSIENT_ERROR_CODES or status >= 500 or status == 429
    name = type(exc).__name__
    return name in {"ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError", "TimeoutError"}


def _send_sqs_messages(sqs_client: Any, queue_url: str, bodies: list[str]) -> None:
    if not sqs_client or not queue_url or not bodies:
        return
    for start in range(0, len(bodies), 10):
        chunk = bodies[start : start + 10]
        if hasattr(sqs_client, "send_message_batch"):
            entries = [
                {"Id": f"msg-{start + offset}", "MessageBody": msg}
                for offset, msg in enumerate(chunk)
            ]
            sqs_client.send_message_batch(QueueUrl=queue_url, Entries=entries)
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
) -> list[dict[str, Any]]:
    """Deduplicate and persist newly discovered references into the DynamoDB crawl job."""
    pk = f"BATCHJOB#{job_id}"
    meta_row: dict[str, Any] | None = None
    existing_items: list[dict[str, Any]] = []

    query_kwargs: dict[str, Any] = {"KeyConditionExpression": Key("PK").eq(pk)}
    while True:
        resp = table.query(**query_kwargs)
        for row in resp.get("Items", []):
            sk = str(row.get("SK", ""))
            if sk == "META":
                meta_row = row
            elif sk.startswith("ITEM#") and row.get("item_json"):
                try:
                    existing_items.append(json.loads(row["item_json"]))
                except Exception:
                    continue
        last_key = resp.get("LastEvaluatedKey")
        if not last_key:
            break
        query_kwargs["ExclusiveStartKey"] = last_key

    if meta_row is None:
        return []

    meta_json: dict[str, Any] = {}
    if meta_row.get("job_meta_json"):
        try:
            meta_json = json.loads(meta_row["job_meta_json"])
        except Exception:
            meta_json = {}

    cancelled = bool(meta_row.get("cancelled", meta_json.get("cancelled", False)))
    crawled_ids = list(meta_row.get("crawled_paper_ids") or meta_json.get("crawled_paper_ids") or [])
    if parent_paper_id and parent_paper_id not in crawled_ids:
        crawled_ids.append(parent_paper_id)
        table.update_item(
            Key={"PK": pk, "SK": "META"},
            UpdateExpression="SET crawled_paper_ids = :cids, updated_at_ms = :ts",
            ExpressionAttributeValues={":cids": crawled_ids, ":ts": int(time.time() * 1000)},
        )

    if cancelled or next_depth > max_depth:
        return []

    effective_max_papers = int(meta_json.get("max_papers") or max_papers or 50)
    budget_remaining = max(0, effective_max_papers - len(existing_items))
    if budget_remaining <= 0:
        return []

    seen_keys: set[str] = set()
    seed_title = str(meta_json.get("seed_paper_title") or "")
    if seed_title:
        seen_keys |= _dedup_keys(title=seed_title)
    for it in existing_items:
        seen_keys |= _dedup_keys(
            doi=str(it.get("doi") or ""),
            arxiv_id=str(it.get("arxiv_id") or ""),
            url=str(it.get("url") or ""),
            title=str(it.get("title") or it.get("saved_title") or ""),
        )

    next_index = max((int(it.get("index", -1)) for it in existing_items), default=-1) + 1
    now_ms = int(time.time() * 1000)
    expires_at = int(time.time()) + 14 * 86400
    appended: list[dict[str, Any]] = []

    for raw in discovered:
        if len(appended) >= budget_remaining:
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
        if keys and (keys & seen_keys):
            continue
        seen_keys |= keys

        item_id = uuid.uuid4().hex[:10]
        notes = f"Cited by: {parent_title}" if parent_title else f"Depth {next_depth} reference"
        item_dict = {
            "item_id": item_id,
            "index": next_index,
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
        next_index += 1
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


def _process_crawl_references_record(
    body: dict[str, Any],
    *,
    table: Any,
    agentcore_client: Any,
    agent_runtime_arn: str,
    sqs_client: Any | None = None,
    queue_url: str = "",
) -> None:
    job_id = str(body.get("job_id") or "").strip()
    user_id = str(body.get("user_id") or "anonymous")
    paper_id = str(body.get("paper_id") or "").strip()
    paper_title = str(body.get("paper_title") or "").strip()
    depth = int(body.get("depth", 0))
    max_depth = int(body.get("max_depth", 3))
    max_papers = int(body.get("max_papers", 50))
    max_refs_per_paper = int(body.get("max_refs_per_paper", 20))

    if not paper_id or depth >= max_depth:
        return
    if job_id and _is_job_cancelled(table, job_id):
        logger.info("Skipping crawl_references for cancelled job=%s paper=%s", job_id, paper_id)
        return

    payload = {
        "action": "crawl_references",
        "user_id": user_id,
        "paper_id": paper_id,
        "depth": depth,
        "max_refs_per_paper": max_refs_per_paper,
    }
    session_id = _safe_session_id("crawl", job_id or "single", paper_id)
    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=agent_runtime_arn,
        runtimeSessionId=session_id,
        contentType="application/json",
        accept="application/json",
        payload=json.dumps(payload).encode("utf-8"),
    )
    raw_body = response["response"].read().decode("utf-8")
    resp_json = json.loads(raw_body)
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
        _send_sqs_messages(sqs_client, queue_url, msg_bodies)


def process_record(
    record: dict[str, Any],
    *,
    table: Any,
    agentcore_client: Any,
    agent_runtime_arn: str,
    sqs_client: Any | None = None,
    queue_url: str = "",
) -> None:
    """Process one SQS record (either ``acquire_paper`` or ``crawl_references``)."""
    body = json.loads(record.get("body") or "{}")
    task_type = str(body.get("task_type") or "acquire_paper").strip()

    if task_type == "crawl_references":
        _process_crawl_references_record(
            body,
            table=table,
            agentcore_client=agentcore_client,
            agent_runtime_arn=agent_runtime_arn,
            sqs_client=sqs_client,
            queue_url=queue_url,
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
    max_depth = int(body.get("max_depth", 3))
    max_papers = int(body.get("max_papers", 50))
    max_refs_per_paper = int(body.get("max_refs_per_paper", 20))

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

    payload = {
        "action": "acquire_paper",
        "user_id": user_id,
        "url": url,
        "title": title,
        "doi": doi,
        "prompt": notes,
    }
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
        # Durable multi-hop continuation: if this is a reference crawl and we saved a new paper
        # below max_depth, enqueue a crawl_references task for it so the loop continues safely.
        if (
            job_type == "reference_crawl"
            and status == "saved"
            and paper_id
            and depth < max_depth
            and sqs_client
            and queue_url
            and not (job_id and _is_job_cancelled(table, job_id))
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
            _send_sqs_messages(sqs_client, queue_url, [next_hop_msg])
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


def handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    """AWS Lambda SQS event handler with partial batch failure reporting."""
    region = os.environ.get("AWS_REGION", "us-east-1")
    table_name = os.environ["DYNAMODB_TABLE_NAME"]
    agent_runtime_arn = os.environ["AGENT_RUNTIME_ARN"]
    queue_url = os.environ.get("INGESTION_QUEUE_URL", "").strip()

    table = _get_ddb_table(table_name, region)
    agentcore_client = _get_agentcore_client(region)
    sqs_client = _get_sqs_client(region) if queue_url else None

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
            )
        except Exception:
            if msg_id:
                batch_item_failures.append({"itemIdentifier": msg_id})

    return {"batchItemFailures": batch_item_failures}

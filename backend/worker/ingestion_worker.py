"""AWS Lambda worker triggered by SQS (MaximumConcurrency=10) for batch paper ingestion.

Each SQS message represents a single paper candidate extracted from an uploaded reading list
(e.g., a 100+ link markdown file). The worker:
1. Marks the item ``processing`` in DynamoDB (``PK = BATCHJOB#<job_id>``, ``SK = ITEM#<index:05d>#<item_id>``).
2. Invokes Amazon Bedrock AgentCore Runtime with ``action="acquire_paper"`` in an isolated session.
3. Persists the terminal item outcome (``saved``, ``duplicate``, ``paywalled``, ``rejected``, or ``failed``)
   back to DynamoDB.
4. Returns ``batchItemFailures`` ONLY for transient infrastructure/network errors so SQS retries
   transient outages while permanent paper outcomes (e.g., paywalled/rejected) never loop.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import boto3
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


def _safe_session_id(job_id: str, item_id: str) -> str:
    raw = f"batch-{job_id}-{item_id}-worker"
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


def process_record(
    record: dict[str, Any],
    *,
    table: Any,
    agentcore_client: Any,
    agent_runtime_arn: str,
) -> None:
    """Process one SQS record representing a single paper to acquire."""
    body = json.loads(record.get("body") or "{}")
    job_id = str(body.get("job_id") or "").strip()
    item_id = str(body.get("item_id") or "").strip()
    index = int(body.get("index", 0))
    user_id = str(body.get("user_id") or "anonymous")
    url = str(body.get("url") or "").strip()
    title = str(body.get("title") or "").strip()
    doi = str(body.get("doi") or "").strip()
    notes = str(body.get("notes") or "").strip()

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
    session_id = _safe_session_id(job_id or "single", item_id or str(index))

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

    table = _get_ddb_table(table_name, region)
    agentcore_client = _get_agentcore_client(region)

    batch_item_failures: list[dict[str, str]] = []
    for record in event.get("Records", []):
        msg_id = str(record.get("messageId") or "")
        try:
            process_record(
                record,
                table=table,
                agentcore_client=agentcore_client,
                agent_runtime_arn=agent_runtime_arn,
            )
        except Exception:
            if msg_id:
                batch_item_failures.append({"itemIdentifier": msg_id})

    return {"batchItemFailures": batch_item_failures}

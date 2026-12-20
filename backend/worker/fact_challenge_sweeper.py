"""Stage 5 weekly $0-LLM Fact Challenge Delta Sweeper Lambda.

Runs on an EventBridge ``rate(7 days)`` schedule outside any VPC:
1. Queries DynamoDB ``FACT_WATCH#DUE`` for up to ``MAX_WATCH_ITEMS_PER_RUN`` (default 50)
   facts whose ``next_challenge_after_ms <= now_ms`` (O(due items), never scans all facts).
2. For each due fact, runs a deterministic ``$0``-LLM OpenAlex check for:
   - Source paper retraction (``is_retracted == true``)
   - New forward citations published since ``last_challenged_at_ms`` (``cites:<oa_id>``)
   - Fallback date-filtered keyword search when the source paper has no DOI/OpenAlex ID
3. If NO new literature or retraction appeared (~90-95% of checks), advances
   ``due_at_ms`` directly in ``FACT_WATCH#DUE`` at $0 LLM / $0 AgentCore cost.
4. Only when a real delta or retraction is detected, enqueues a bounded
   ``task_type="challenge_facts"`` (``delta_only=True``, ``trigger="scheduled_delta"``)
   SQS message onto ``INGESTION_QUEUE_URL`` and advances ``due_at_ms``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

HIGH_TIER_REFRESH_DAYS = 30
STANDARD_TIER_REFRESH_DAYS = 90
DEFAULT_MAX_WATCH_ITEMS = 50
DEFAULT_MAX_ENQUEUES_PER_RUN = 20
OPENALEX_USER_AGENT = "paper-qa-fact-sweeper/1.0 (mailto:research-assistant@example.com)"

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


def _clean_doi(raw: str | None) -> str:
    cleaned = _DOI_PREFIX_RE.sub("", str(raw or "").strip())
    return cleaned.strip().rstrip(".")


def _iso_date_from_ms(ts_ms: int | None) -> str:
    if not ts_ms or ts_ms <= 0:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")


def _refresh_days_for_tier(tier: str) -> int:
    return HIGH_TIER_REFRESH_DAYS if (tier or "").strip().lower() == "high" else STANDARD_TIER_REFRESH_DAYS


def _http_get_json(
    url: str,
    *,
    urlopen: Any = urllib.request.urlopen,
    timeout: int = 8,
) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": OPENALEX_USER_AGENT},
        method="GET",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            if int(getattr(resp, "status", 200)) != 200:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        logger.debug("OpenAlex GET failed for %s: %s", url[:120], exc)
        return None


def _hydrate_watch_item(watch_item: dict[str, Any]) -> dict[str, Any]:
    """Merge JSON ``payload`` fields into top-level watch dict when top-level keys are absent."""
    merged: dict[str, Any] = {}
    raw_payload = watch_item.get("payload")
    if isinstance(raw_payload, str) and raw_payload.strip():
        try:
            parsed = json.loads(raw_payload)
            if isinstance(parsed, dict):
                merged.update(parsed)
        except Exception:
            pass
    for k, v in watch_item.items():
        if v is not None and v != "":
            merged[k] = v
    return merged


def check_watch_item_delta(
    watch_item: dict[str, Any],
    *,
    fact_query_hint: str = "",
    urlopen: Any = urllib.request.urlopen,
) -> tuple[bool, str, str]:
    """Check OpenAlex for retraction or new literature since ``last_challenged_at_ms``.

    Returns ``(delta_found, reason, resolved_openalex_id)``.
    """
    hydrated = _hydrate_watch_item(watch_item)
    doi = _clean_doi(hydrated.get("source_doi"))
    oa_id = str(hydrated.get("source_openalex_id") or "").strip().split("/")[-1]
    last_checked_ms = int(hydrated.get("last_challenged_at_ms") or 0)
    since_date = _iso_date_from_ms(last_checked_ms)

    # 1. Resolve OpenAlex work & check retraction status ($0)
    work_url = ""
    if doi:
        work_url = (
            f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi, safe='/')}"
            "?select=id,doi,is_retracted"
        )
    elif oa_id:
        work_url = (
            f"https://api.openalex.org/works/{urllib.parse.quote(oa_id, safe='')}"
            "?select=id,doi,is_retracted"
        )

    if work_url:
        work = _http_get_json(work_url, urlopen=urlopen)
        if work:
            raw_id = str(work.get("id") or "").strip()
            if raw_id:
                oa_id = raw_id.split("/")[-1]
            if bool(work.get("is_retracted", False)):
                return True, "retraction", oa_id

    # 2. Forward citations published after last_challenged_at_ms ($0)
    if oa_id:
        flt = f"cites:{oa_id}"
        if since_date:
            flt += f",from_publication_date:{since_date}"
        cite_url = (
            "https://api.openalex.org/works?"
            + urllib.parse.urlencode({"filter": flt, "per-page": "3", "select": "id,publication_year"})
        )
        cites = _http_get_json(cite_url, urlopen=urlopen)
        results = (cites or {}).get("results") or []
        if results:
            return True, f"new_citations({len(results)})", oa_id
        return False, "no_new_citations", oa_id

    # 3. Fallback: date-filtered OpenAlex search when no DOI/OpenAlex ID is available
    cleaned_q = " ".join(str(fact_query_hint or "").split())[:140]
    if cleaned_q and since_date:
        search_url = (
            "https://api.openalex.org/works?"
            + urllib.parse.urlencode(
                {
                    "search": cleaned_q,
                    "filter": f"from_publication_date:{since_date}",
                    "per-page": "3",
                    "select": "id",
                }
            )
        )
        res = _http_get_json(search_url, urlopen=urlopen)
        if (res or {}).get("results"):
            return True, "new_search_hits", oa_id

    return False, "no_delta", oa_id


def _load_fact_query_hint(table: Any, fact_id: str) -> str:
    """Fetch a compact search query hint from FACT#GLOBAL only when DOI/OpenAlex ID is absent."""
    try:
        resp = table.get_item(Key={"PK": "FACT#GLOBAL", "SK": f"FACT#{fact_id}"})
        item = resp.get("Item") or {}
        raw = item.get("payload")
        if not raw:
            return ""
        data = json.loads(raw)
        fals = data.get("falsifiability") or {}
        queries = fals.get("adversarial_queries") or []
        if queries and isinstance(queries[0], str) and queries[0].strip():
            return queries[0].strip()
        return str(data.get("paper_title") or data.get("claim_text") or "")[:140]
    except Exception:
        return ""


def _advance_watch_item(
    table: Any,
    old_item: dict[str, Any],
    *,
    now_ms: int,
    resolved_oa_id: str,
) -> int:
    """Move a due watch entry forward to its next scheduled check date."""
    hydrated = _hydrate_watch_item(old_item)
    fact_id = str(hydrated.get("fact_id") or "").strip()
    old_sk = str(old_item.get("SK") or "").strip()
    tier = str(hydrated.get("challenge_tier") or "standard").strip().lower()
    next_due_ms = now_ms + _refresh_days_for_tier(tier) * 86_400_000
    new_sk = f"DUE#{next_due_ms:013d}#{fact_id}"

    raw_payload: dict[str, Any] = {
        "fact_id": fact_id,
        "paper_id": str(hydrated.get("paper_id") or ""),
        "due_at_ms": next_due_ms,
        "challenge_tier": tier if tier in {"high", "standard", "low"} else "standard",
        "source_doi": _clean_doi(hydrated.get("source_doi")),
        "source_openalex_id": resolved_oa_id or str(hydrated.get("source_openalex_id") or ""),
        "last_challenged_at_ms": now_ms,
    }

    if old_sk and old_sk != new_sk:
        table.delete_item(Key={"PK": "FACT_WATCH#DUE", "SK": old_sk})

    table.put_item(
        Item={
            "PK": "FACT_WATCH#DUE",
            "SK": new_sk,
            "GSI1PK": f"FACT_WATCH_ID#{fact_id}",
            "GSI1SK": "WATCH",
            "fact_id": fact_id,
            "paper_id": raw_payload["paper_id"],
            "due_at_ms": next_due_ms,
            "challenge_tier": raw_payload["challenge_tier"],
            "source_doi": raw_payload["source_doi"],
            "source_openalex_id": raw_payload["source_openalex_id"],
            "last_challenged_at_ms": now_ms,
            "payload": json.dumps(raw_payload),
        }
    )
    return next_due_ms


def handler(
    event: dict[str, Any] | None = None,
    context: Any | None = None,
    *,
    table: Any | None = None,
    sqs_client: Any | None = None,
    urlopen: Any = urllib.request.urlopen,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Sweep due FACT_WATCH#DUE items and enqueue SQS challenge_facts only on real deltas."""
    _ = event, context
    table_name = os.getenv("SESSIONS_TABLE_NAME", "").strip()
    queue_url = os.getenv("INGESTION_QUEUE_URL", "").strip()
    region = os.getenv("AWS_REGION", "us-east-1").strip() or "us-east-1"
    max_items = max(1, min(int(os.getenv("MAX_WATCH_ITEMS_PER_RUN", str(DEFAULT_MAX_WATCH_ITEMS))), 100))
    max_enqueues = max(
        1,
        min(int(os.getenv("MAX_ENQUEUES_PER_RUN", str(DEFAULT_MAX_ENQUEUES_PER_RUN))), 50),
    )

    if table is None:
        if not table_name:
            raise RuntimeError("SESSIONS_TABLE_NAME is required for fact challenge sweeper.")
        table = boto3.resource("dynamodb", region_name=region).Table(table_name)
    if sqs_client is None and queue_url:
        sqs_client = boto3.client("sqs", region_name=region)

    ts_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    resp = table.query(
        KeyConditionExpression=Key("PK").eq("FACT_WATCH#DUE") & Key("SK").lte(f"DUE#{ts_ms:013d}~"),
        ScanIndexForward=True,
        Limit=max_items,
    )
    due_items = resp.get("Items", [])

    scanned = 0
    deltas_found = 0
    enqueued = 0
    advanced_no_delta = 0
    errors = 0

    for item in due_items:
        scanned += 1
        hydrated = _hydrate_watch_item(item)
        fact_id = str(hydrated.get("fact_id") or "").strip()
        if not fact_id:
            continue
        try:
            query_hint = ""
            if not _clean_doi(hydrated.get("source_doi")) and not str(hydrated.get("source_openalex_id") or "").strip():
                query_hint = _load_fact_query_hint(table, fact_id)

            delta_found, reason, resolved_oa = check_watch_item_delta(
                item,
                fact_query_hint=query_hint,
                urlopen=urlopen,
            )
            if delta_found:
                deltas_found += 1
                if sqs_client is not None and queue_url and enqueued < max_enqueues:
                    body = json.dumps(
                        {
                            "task_type": "challenge_facts",
                            "fact_id": fact_id,
                            "paper_id": str(item.get("paper_id") or ""),
                            "user_id": "background",
                            "include_external": True,
                            "trigger": "scheduled_delta",
                            "delta_only": True,
                            "enqueued_at_ms": ts_ms,
                        }
                    )
                    sqs_client.send_message(QueueUrl=queue_url, MessageBody=body)
                    enqueued += 1
                    logger.info(
                        "Enqueued scheduled_delta challenge_facts fact_id=%s reason=%s",
                        fact_id,
                        reason,
                    )
            else:
                advanced_no_delta += 1

            _advance_watch_item(table, item, now_ms=ts_ms, resolved_oa_id=resolved_oa)
        except Exception as exc:
            errors += 1
            logger.warning("Fact challenge sweeper failed for fact_id=%s: %s", fact_id, exc)

    summary = {
        "ok": True,
        "due_scanned": scanned,
        "deltas_found": deltas_found,
        "enqueued": enqueued,
        "advanced_no_delta": advanced_no_delta,
        "errors": errors,
    }
    logger.info("Fact challenge delta sweep complete: %s", summary)
    return summary

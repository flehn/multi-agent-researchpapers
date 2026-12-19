"""Scheduled keep-alive Lambda for Qdrant Cloud Free Tier.

Qdrant Cloud Free Tier automatically suspends clusters after 7 days of complete inactivity.
This tiny EventBridge-triggered Lambda runs every 3 days and issues a lightweight collection
points/count query so the cluster stays active at $0/month AWS cost (runs outside VPC).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import Any

import boto3

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

_CACHED_API_KEY: str | None = None


def _resolve_qdrant_api_key(
    *,
    secrets_client: Any | None = None,
) -> str:
    """Resolve the Qdrant API key from env or AWS Secrets Manager without logging its value."""
    global _CACHED_API_KEY
    direct = os.getenv("QDRANT_API_KEY", "").strip()
    if direct:
        return direct
    if _CACHED_API_KEY:
        return _CACHED_API_KEY

    secret_arn = os.getenv("SEARCH_ENGINE_API_KEY_SECRET_ARN", "").strip()
    if not secret_arn:
        return ""

    client = secrets_client or boto3.client("secretsmanager")
    resp = client.get_secret_value(SecretId=secret_arn)
    raw = (resp.get("SecretString") or "").strip()
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            for key in ("qdrant_api_key", "search_engine_api_key", "api_key", "key"):
                val = str(parsed.get(key) or "").strip()
                if val:
                    raw = val
                    break
            else:
                if len(parsed) == 1:
                    raw = str(next(iter(parsed.values())) or "").strip()
    _CACHED_API_KEY = raw
    return raw


def handler(
    event: dict[str, Any] | None = None,
    context: Any | None = None,
    *,
    secrets_client: Any | None = None,
    urlopen: Any = urllib.request.urlopen,
) -> dict[str, Any]:
    """Ping Qdrant Cloud collection points/count endpoint to keep the free cluster awake."""
    _ = event, context
    base_url = os.getenv("SEARCH_ENGINE_URL", "").strip().rstrip("/")
    collection = os.getenv("SEARCH_ENGINE_COLLECTION", "paper_chunks").strip() or "paper_chunks"
    if not base_url:
        raise RuntimeError("SEARCH_ENGINE_URL is required for Qdrant keep-alive.")

    api_key = _resolve_qdrant_api_key(secrets_client=secrets_client)
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["api-key"] = api_key

    url = f"{base_url}/collections/{collection}/points/count"
    req = urllib.request.Request(
        url,
        data=json.dumps({"exact": False}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urlopen(req, timeout=10) as resp:
        status = int(getattr(resp, "status", 200))
        body = json.loads(resp.read().decode("utf-8"))

    count = (body.get("result") or {}).get("count") if isinstance(body, dict) else None
    logger.info(
        "Qdrant keep-alive succeeded: collection=%s status=%d points_count=%s",
        collection,
        status,
        count,
    )
    return {
        "ok": True,
        "status": status,
        "collection": collection,
        "points_count": count,
    }

"""Second-stage rerankers for post-retrieval re-scoring (OpenRouter Nemotron 3.5 Rerank & Bedrock)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Protocol

import boto3
import httpx

from paper_core.embedder import PLACEHOLDER_KEY

logger = logging.getLogger(__name__)

DEFAULT_OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
DEFAULT_OPENROUTER_RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b:free"
DEFAULT_BEDROCK_RERANK_MODEL = "cohere.rerank-v3-5:0"


class Reranker(Protocol):
    """Protocol for second-stage retrieval rerankers."""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        """Return ``(original_index, relevance_score)`` pairs sorted descending by relevance."""
        ...


class OpenRouterReranker:
    """Reranker using OpenRouter's ``POST /api/v1/rerank`` API (default: Nemotron 3.5 Rerank 8B)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_OPENROUTER_RERANK_MODEL,
        endpoint_url: str = DEFAULT_OPENROUTER_RERANK_URL,
        api_key: str = "",
        api_key_secret_arn: str = "",
        aws_region: str = "us-east-1",
        timeout_seconds: float = 20.0,
        fail_open: bool = True,
        http_client: httpx.AsyncClient | None = None,
        secrets_client: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.endpoint_url = endpoint_url.strip()
        self._api_key = api_key.strip()
        self._api_key_secret_arn = api_key_secret_arn.strip()
        self._aws_region = aws_region
        self._timeout = timeout_seconds
        self._fail_open = fail_open
        self._http_client = http_client
        self._secrets_client = secrets_client
        self._cached_api_key: str | None = None

    def _resolve_api_key(self) -> str:
        if self._cached_api_key is not None:
            return self._cached_api_key

        direct = (
            self._api_key
            or os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("NEMOTRON_API_KEY", "").strip()
            or os.getenv("NVIDIA_API_KEY", "").strip()
        )
        if direct and direct != PLACEHOLDER_KEY:
            self._cached_api_key = direct
            return direct

        if self._api_key_secret_arn:
            sm = self._secrets_client or boto3.client("secretsmanager", region_name=self._aws_region)
            resp = sm.get_secret_value(SecretId=self._api_key_secret_arn)
            raw_secret = (resp.get("SecretString") or "").strip()
            if raw_secret.startswith("{"):
                parsed = json.loads(raw_secret)
                if isinstance(parsed, dict):
                    normalized = {
                        str(k).strip().lower(): str(v).strip()
                        for k, v in parsed.items()
                        if v is not None and str(v).strip()
                    }
                    candidate = (
                        normalized.get("openrouter_api_key")
                        or normalized.get("nvidia_api_key")
                        or normalized.get("nemotron_api_key")
                        or normalized.get("api_key")
                        or normalized.get("key")
                    )
                    if not candidate and len(normalized) == 1:
                        candidate = next(iter(normalized.values()))
                    raw_secret = (candidate or "").strip()
            if raw_secret and raw_secret != PLACEHOLDER_KEY:
                self._cached_api_key = raw_secret
                return raw_secret

        self._cached_api_key = ""
        return ""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        limit = max(1, min(int(top_n), len(documents)))
        fallback = [(idx, 0.0) for idx in range(limit)]

        try:
            api_key = self._resolve_api_key()
            if not api_key:
                if self._fail_open:
                    logger.warning("OpenRouterReranker has no API key; skipping rerank.")
                    return fallback
                raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouterReranker.")

            payload = {
                "model": self.model_id,
                "query": query,
                "documents": documents,
                "top_n": limit,
            }
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            owns_client = self._http_client is None
            client = self._http_client or httpx.AsyncClient(timeout=self._timeout)
            try:
                resp = await client.post(self.endpoint_url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"OpenRouter rerank failed (HTTP {resp.status_code}): {resp.text[:300]}"
                    )
                data = resp.json()
            finally:
                if owns_client:
                    await client.aclose()

            raw_results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(raw_results, list) or not raw_results:
                raise RuntimeError("OpenRouter rerank returned empty or invalid 'results'.")

            scored: list[tuple[int, float]] = []
            seen: set[int] = set()
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("relevance_score", 0.0)
                if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen:
                    seen.add(idx)
                    scored.append((idx, float(score)))
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:limit] if scored else fallback
        except Exception as exc:
            if self._fail_open:
                logger.warning("OpenRouterReranker failed (%s); falling back to vector order.", exc)
                return fallback
            raise


class BedrockReranker:
    """Optional AWS-native reranker using Amazon Bedrock Agent Runtime ``rerank()``."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_BEDROCK_RERANK_MODEL,
        aws_region: str = "us-east-1",
        fail_open: bool = True,
        bedrock_agent_client: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self._aws_region = aws_region
        self._fail_open = fail_open
        self._client = bedrock_agent_client

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        limit = max(1, min(int(top_n), len(documents)))
        fallback = [(idx, 0.0) for idx in range(limit)]

        def _call() -> dict[str, Any]:
            if self._client is None:
                self._client = boto3.client("bedrock-agent-runtime", region_name=self._aws_region)
            model_arn = (
                self.model_id
                if self.model_id.startswith("arn:")
                else f"arn:aws:bedrock:{self._aws_region}::foundation-model/{self.model_id}"
            )
            return self._client.rerank(
                queries=[{"type": "TEXT", "textQuery": {"text": query}}],
                sources=[
                    {
                        "type": "INLINE",
                        "inlineDocumentSource": {
                            "type": "TEXT",
                            "textDocument": {"text": doc},
                        },
                    }
                    for doc in documents
                ],
                rerankingConfiguration={
                    "type": "BEDROCK_RERANKING_MODEL",
                    "bedrockRerankingConfiguration": {
                        "modelConfiguration": {"modelArn": model_arn},
                        "numberOfResults": limit,
                    },
                },
            )

        try:
            data = await asyncio.to_thread(_call)
            raw_results = data.get("results") if isinstance(data, dict) else None
            if not isinstance(raw_results, list) or not raw_results:
                return fallback
            scored: list[tuple[int, float]] = []
            seen: set[int] = set()
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("relevanceScore", 0.0)
                if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen:
                    seen.add(idx)
                    scored.append((idx, float(score)))
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:limit] if scored else fallback
        except Exception as exc:
            if self._fail_open:
                logger.warning("BedrockReranker failed (%s); falling back to vector order.", exc)
                return fallback
            raise


def build_reranker(
    *,
    provider: str = "openrouter",
    endpoint_url: str = DEFAULT_OPENROUTER_RERANK_URL,
    model_id: str = DEFAULT_OPENROUTER_RERANK_MODEL,
    api_key: str = "",
    api_key_secret_arn: str = "",
    aws_region: str = "us-east-1",
    allow_disabled_without_credentials: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> Reranker | None:
    """Build the configured second-stage reranker (or ``None`` when disabled)."""
    normalized = (provider or "none").strip().lower()
    if normalized in {"none", "off", "disabled", ""}:
        return None

    if normalized == "openrouter":
        has_creds = bool(
            api_key.strip()
            or os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("NEMOTRON_API_KEY", "").strip()
            or os.getenv("NVIDIA_API_KEY", "").strip()
            or api_key_secret_arn.strip()
        )
        if allow_disabled_without_credentials and not has_creds:
            return None
        return OpenRouterReranker(
            model_id=model_id or DEFAULT_OPENROUTER_RERANK_MODEL,
            endpoint_url=endpoint_url or DEFAULT_OPENROUTER_RERANK_URL,
            api_key=api_key,
            api_key_secret_arn=api_key_secret_arn,
            aws_region=aws_region,
            http_client=http_client,
        )

    if normalized == "bedrock":
        return BedrockReranker(
            model_id=model_id or DEFAULT_BEDROCK_RERANK_MODEL,
            aws_region=aws_region,
        )

    raise ValueError(
        f"Unsupported reranker provider '{provider}'. Expected 'openrouter', 'bedrock', or 'none'."
    )

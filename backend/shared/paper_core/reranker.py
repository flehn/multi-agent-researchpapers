"""Second-stage rerankers with persistent HTTP pooling and strict latency budgets."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Protocol

import boto3
import httpx

from paper_core.secrets import resolve_api_key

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
    """Reranker using OpenRouter / in-VPC rerank HTTP API with persistent connection pooling."""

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
        self._external_http_client = http_client is not None
        self._http_client = http_client
        self._secrets_client = secrets_client
        self._cached_api_key: str | None = None
        self.last_fallback_reason: str = ""

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=self._timeout,
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
            )
        return self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None and not self._external_http_client:
            await self._http_client.aclose()
            self._http_client = None

    def _resolve_api_key(self) -> str:
        if self._cached_api_key is not None:
            return self._cached_api_key

        resolved, _ = resolve_api_key(
            direct_value=self._api_key,
            env_vars=("OPENROUTER_API_KEY", "NEMOTRON_API_KEY", "NVIDIA_API_KEY"),
            secret_arn=self._api_key_secret_arn,
            json_keys=("openrouter_api_key", "nvidia_api_key", "nemotron_api_key", "api_key", "key"),
            aws_region=self._aws_region,
            secrets_client=self._secrets_client,
        )
        self._cached_api_key = resolved
        return resolved

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        self.last_fallback_reason = ""
        if not documents:
            return []
        limit = max(1, min(int(top_n), len(documents)))
        fallback = [(idx, 0.0) for idx in range(limit)]

        try:
            api_key = self._resolve_api_key()
            is_external_hosted = any(
                host in self.endpoint_url.lower()
                for host in ("openrouter.ai", "api.nvidia.com", "cohere.com")
            )
            if not api_key and is_external_hosted:
                if self._fail_open:
                    self.last_fallback_reason = "missing_api_key"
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
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            client = self._get_http_client()
            resp = await client.post(self.endpoint_url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"OpenRouter rerank failed (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            data = resp.json()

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
            if not scored:
                self.last_fallback_reason = "empty_results"
                return fallback
            return scored[:limit]
        except Exception as exc:
            if self._fail_open:
                self.last_fallback_reason = "error"
                logger.warning("OpenRouterReranker failed (%s); falling back to RRF order.", exc)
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
        self.last_fallback_reason: str = ""

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        self.last_fallback_reason = ""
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
                self.last_fallback_reason = "empty_results"
                return fallback
            scored: list[tuple[int, float]] = []
            seen: set[int] = set()
            for item in raw_results:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                score = item.get("relevance_score", item.get("relevanceScore", 0.0))
                if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen:
                    seen.add(idx)
                    scored.append((idx, float(score)))
            scored.sort(key=lambda pair: pair[1], reverse=True)
            if not scored:
                self.last_fallback_reason = "empty_results"
                return fallback
            return scored[:limit]
        except Exception as exc:
            if self._fail_open:
                self.last_fallback_reason = "error"
                logger.warning("BedrockReranker failed (%s); falling back to RRF order.", exc)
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
    timeout_seconds: float = 20.0,
    allow_disabled_without_credentials: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> Reranker | None:
    """Build the configured second-stage reranker (or ``None`` when disabled)."""
    normalized = (provider or "none").strip().lower()
    if normalized in {"none", "off", "disabled", ""}:
        return None

    if normalized == "openrouter":
        is_internal_url = bool(
            endpoint_url.strip()
            and endpoint_url.strip() != DEFAULT_OPENROUTER_RERANK_URL
            and not any(
                host in endpoint_url.lower()
                for host in ("openrouter.ai", "api.nvidia.com", "cohere.com")
            )
        )
        has_creds = bool(
            api_key.strip()
            or os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("NEMOTRON_API_KEY", "").strip()
            or os.getenv("NVIDIA_API_KEY", "").strip()
            or api_key_secret_arn.strip()
            or is_internal_url
        )
        if allow_disabled_without_credentials and not has_creds:
            return None
        return OpenRouterReranker(
            model_id=model_id or DEFAULT_OPENROUTER_RERANK_MODEL,
            endpoint_url=endpoint_url or DEFAULT_OPENROUTER_RERANK_URL,
            api_key=api_key,
            api_key_secret_arn=api_key_secret_arn,
            aws_region=aws_region,
            timeout_seconds=timeout_seconds,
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

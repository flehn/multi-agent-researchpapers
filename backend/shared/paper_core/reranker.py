"""Second-stage rerankers with persistent HTTP pooling, Bedrock region mapping, and fallback chain."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any, Protocol

import boto3
import httpx

from paper_core.embedder import DEFAULT_NEMOTRON_URL, NemotronEmbedder
from paper_core.secrets import resolve_api_key

logger = logging.getLogger(__name__)

DEFAULT_OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"
DEFAULT_OPENROUTER_RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b:free"
DEFAULT_BEDROCK_RERANK_MODEL = "cohere.rerank-v3-5:0"
DEFAULT_FALLBACK_EMBED_MODEL = "google/gemini-embedding-2"
DEFAULT_FALLBACK_EMBED_DIMENSIONS = 768

BEDROCK_RERANK_SUPPORTED_REGIONS = frozenset(
    {
        "us-west-2",
        "us-east-1",
        "eu-central-1",
        "ap-northeast-1",
        "ca-central-1",
    }
)


def resolve_bedrock_rerank_region(aws_region: str, override_region: str = "") -> str:
    """Resolve an AWS region that supports Amazon Bedrock Rerank (e.g. ``cohere.rerank-v3-5:0``).

    When ``override_region`` is non-empty, it is returned verbatim. Otherwise, if ``aws_region``
    is already supported it is kept; unsupported regions (such as ``eu-north-1``) are auto-mapped
    to the nearest supported Bedrock Rerank region by geographic prefix.
    """
    override = (override_region or "").strip()
    if override:
        return override

    region = (aws_region or "").strip().lower()
    if region in BEDROCK_RERANK_SUPPORTED_REGIONS:
        return region
    if region.startswith("eu-"):
        return "eu-central-1"
    if region.startswith("us-"):
        return "us-west-2"
    if region.startswith("ap-"):
        return "ap-northeast-1"
    if region.startswith("ca-"):
        return "ca-central-1"
    return "us-west-2"


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return dot / denom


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
        self.active_model_id = model_id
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
        self.fallback_used: bool = False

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
        self.active_model_id = self.model_id
        self.fallback_used = False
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
    """AWS-native reranker using Amazon Bedrock Agent Runtime ``rerank()`` with region mapping."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_BEDROCK_RERANK_MODEL,
        aws_region: str = "us-east-1",
        override_region: str = "",
        fail_open: bool = True,
        bedrock_agent_client: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.active_model_id = model_id
        self._aws_region = aws_region
        self.rerank_region = resolve_bedrock_rerank_region(aws_region, override_region)
        self._fail_open = fail_open
        self._client = bedrock_agent_client
        self.last_fallback_reason: str = ""
        self.fallback_used: bool = False

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        self.last_fallback_reason = ""
        self.active_model_id = self.model_id
        self.fallback_used = False
        if not documents:
            return []
        limit = max(1, min(int(top_n), len(documents)))
        fallback = [(idx, 0.0) for idx in range(limit)]

        def _call() -> dict[str, Any]:
            if self._client is None:
                self._client = boto3.client(
                    "bedrock-agent-runtime", region_name=self.rerank_region
                )
            model_arn = (
                self.model_id
                if self.model_id.startswith("arn:")
                else f"arn:aws:bedrock:{self.rerank_region}::foundation-model/{self.model_id}"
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
                logger.warning(
                    "BedrockReranker (%s in %s) failed (%s); falling back.",
                    self.model_id,
                    self.rerank_region,
                    exc,
                )
                return fallback
            raise


class EmbeddingReranker:
    """Bi-encoder cosine reranker using a dedicated embedding model (e.g. Gemma/Gemini Embedding).

    Embeds BOTH the query and candidate documents in the same embedding space on-the-fly
    (never mixing with index vectors) and ranks candidates by cosine similarity.
    """

    def __init__(
        self,
        embedder: Any,
        *,
        model_id: str = "",
        fail_open: bool = True,
        batch_size: int = 32,
        max_doc_chars: int = 4000,
    ) -> None:
        self.embedder = embedder
        self.model_id = (
            model_id.strip()
            or str(getattr(embedder, "model_id", "") or "")
            or type(embedder).__name__
        )
        self.active_model_id = self.model_id
        self.endpoint_url = str(getattr(embedder, "endpoint_url", "") or "")
        self._fail_open = fail_open
        self._batch_size = max(1, int(batch_size))
        self._max_doc_chars = max(200, int(max_doc_chars))
        self.last_fallback_reason: str = ""
        self.fallback_used: bool = False

    async def aclose(self) -> None:
        close_fn = getattr(self.embedder, "aclose", None)
        if callable(close_fn):
            await close_fn()

    async def _embed_documents(self, docs: list[str]) -> list[list[float]]:
        batch_fn = getattr(self.embedder, "embed_batch", None)
        if callable(batch_fn):
            try:
                return await batch_fn(docs, purpose="document", batch_size=self._batch_size)
            except TypeError:
                return await batch_fn(docs, purpose="document")
        return list(await asyncio.gather(*(self.embedder.embed(d, purpose="document") for d in docs)))

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        self.last_fallback_reason = ""
        self.active_model_id = self.model_id
        self.fallback_used = False
        if not documents:
            return []
        limit = max(1, min(int(top_n), len(documents)))
        fallback = [(idx, 0.0) for idx in range(limit)]

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            self.last_fallback_reason = "empty_query"
            return fallback

        cleaned_docs = [
            (doc or "").strip()[: self._max_doc_chars] or "empty" for doc in documents
        ]
        try:
            query_vec, doc_vecs = await asyncio.gather(
                self.embedder.embed(cleaned_query, purpose="query"),
                self._embed_documents(cleaned_docs),
            )
            if len(doc_vecs) != len(documents):
                raise RuntimeError(
                    f"EmbeddingReranker expected {len(documents)} doc vectors, got {len(doc_vecs)}."
                )
            scored = [
                (idx, round(_cosine_similarity(query_vec, doc_vec), 6))
                for idx, doc_vec in enumerate(doc_vecs)
            ]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            return scored[:limit]
        except Exception as exc:
            if self._fail_open:
                self.last_fallback_reason = "error"
                logger.warning(
                    "EmbeddingReranker (%s) failed (%s); falling back to RRF order.",
                    self.model_id,
                    exc,
                )
                return fallback
            raise


class ChainedReranker:
    """Two-stage fallback reranker: tries ``primary`` first, transparently falls back to ``fallback``."""

    def __init__(self, primary: Any, fallback: Any) -> None:
        self.primary = primary
        self.fallback = fallback
        self.model_id = str(getattr(primary, "model_id", type(primary).__name__))
        self.fallback_model_id = str(getattr(fallback, "model_id", type(fallback).__name__))
        self.active_model_id: str = self.model_id
        self.fallback_used: bool = False
        self.last_fallback_reason: str = ""

    async def aclose(self) -> None:
        for member in (self.primary, self.fallback):
            close_fn = getattr(member, "aclose", None)
            if callable(close_fn):
                await close_fn()

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        self.last_fallback_reason = ""
        self.fallback_used = False
        self.active_model_id = self.model_id
        if not documents:
            return []
        limit = max(1, min(int(top_n), len(documents)))
        rrf_order = [(idx, 0.0) for idx in range(limit)]

        primary_reason = ""
        try:
            primary_res = await self.primary.rerank(query, documents, top_n=limit)
            primary_reason = str(getattr(self.primary, "last_fallback_reason", "") or "").strip()
            if not primary_reason and primary_res:
                self.active_model_id = str(
                    getattr(self.primary, "active_model_id", None)
                    or getattr(self.primary, "model_id", self.model_id)
                )
                self.fallback_used = False
                return primary_res
            if not primary_reason:
                primary_reason = "empty_results"
        except Exception as exc:
            primary_reason = f"exception:{type(exc).__name__}"
            logger.warning(
                "ChainedReranker primary (%s) raised %s; trying fallback (%s).",
                self.model_id,
                exc,
                self.fallback_model_id,
            )

        logger.info(
            "ChainedReranker falling back from '%s' (%s) to '%s'.",
            self.model_id,
            primary_reason,
            self.fallback_model_id,
        )
        try:
            fb_res = await self.fallback.rerank(query, documents, top_n=limit)
            fb_reason = str(getattr(self.fallback, "last_fallback_reason", "") or "").strip()
            if not fb_reason and fb_res:
                self.fallback_used = True
                self.active_model_id = str(
                    getattr(self.fallback, "active_model_id", None)
                    or getattr(self.fallback, "model_id", self.fallback_model_id)
                )
                self.last_fallback_reason = ""
                return fb_res
            fb_reason = fb_reason or "empty_results"
        except Exception as exc:
            fb_reason = f"exception:{type(exc).__name__}"
            logger.warning(
                "ChainedReranker fallback (%s) also failed (%s); preserving RRF order.",
                self.fallback_model_id,
                exc,
            )

        self.fallback_used = True
        self.last_fallback_reason = f"primary:{primary_reason}|fallback:{fb_reason}"
        return rrf_order


def _has_openrouter_credentials(
    *,
    endpoint_url: str,
    api_key: str,
    api_key_secret_arn: str,
) -> bool:
    is_internal_url = bool(
        endpoint_url.strip()
        and endpoint_url.strip() not in {DEFAULT_OPENROUTER_RERANK_URL, DEFAULT_NEMOTRON_URL}
        and not any(
            host in endpoint_url.lower()
            for host in ("openrouter.ai", "api.nvidia.com", "cohere.com", "deepinfra.com")
        )
    )
    return bool(
        api_key.strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
        or os.getenv("NEMOTRON_API_KEY", "").strip()
        or os.getenv("NVIDIA_API_KEY", "").strip()
        or api_key_secret_arn.strip()
        or is_internal_url
    )


def build_reranker(
    *,
    provider: str = "bedrock",
    endpoint_url: str = DEFAULT_OPENROUTER_RERANK_URL,
    model_id: str = "",
    api_key: str = "",
    api_key_secret_arn: str = "",
    aws_region: str = "us-east-1",
    reranker_aws_region: str = "",
    fallback_embed_model: str = DEFAULT_FALLBACK_EMBED_MODEL,
    fallback_embed_url: str = DEFAULT_NEMOTRON_URL,
    fallback_embed_dimensions: int = DEFAULT_FALLBACK_EMBED_DIMENSIONS,
    timeout_seconds: float = 20.0,
    allow_disabled_without_credentials: bool = False,
    http_client: httpx.AsyncClient | None = None,
    bedrock_agent_client: Any | None = None,
    fallback_embedder: Any | None = None,
) -> Reranker | None:
    """Build the configured second-stage reranker (or ``None`` when disabled)."""
    normalized = (provider or "none").strip().lower()
    if normalized in {"none", "off", "disabled", ""}:
        return None

    if normalized == "openrouter":
        has_creds = _has_openrouter_credentials(
            endpoint_url=endpoint_url,
            api_key=api_key,
            api_key_secret_arn=api_key_secret_arn,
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

    if normalized == "embedding":
        resolved_model = (
            model_id.strip() or fallback_embed_model.strip() or DEFAULT_FALLBACK_EMBED_MODEL
        )
        resolved_url = fallback_embed_url.strip() or DEFAULT_NEMOTRON_URL
        if fallback_embedder is None:
            has_creds = _has_openrouter_credentials(
                endpoint_url=resolved_url,
                api_key=api_key,
                api_key_secret_arn=api_key_secret_arn,
            )
            if allow_disabled_without_credentials and not has_creds:
                return None
            embedder_obj: Any = NemotronEmbedder(
                model_id=resolved_model,
                endpoint_url=resolved_url,
                dimensions=fallback_embed_dimensions,
                api_key=api_key,
                api_key_secret_arn=api_key_secret_arn,
                aws_region=aws_region,
                timeout_seconds=timeout_seconds,
                http_client=http_client,
            )
        else:
            embedder_obj = fallback_embedder
        return EmbeddingReranker(embedder_obj, model_id=resolved_model)

    if normalized == "bedrock":
        primary = BedrockReranker(
            model_id=model_id or DEFAULT_BEDROCK_RERANK_MODEL,
            aws_region=aws_region,
            override_region=reranker_aws_region or os.getenv("RERANKER_AWS_REGION", ""),
            bedrock_agent_client=bedrock_agent_client,
        )
        fb_model = (fallback_embed_model or "").strip()
        if fallback_embedder is not None or fb_model:
            if fallback_embedder is not None:
                fb_embedder: Any = fallback_embedder
            else:
                fb_embedder = NemotronEmbedder(
                    model_id=fb_model,
                    endpoint_url=fallback_embed_url.strip() or DEFAULT_NEMOTRON_URL,
                    dimensions=fallback_embed_dimensions,
                    api_key=api_key,
                    api_key_secret_arn=api_key_secret_arn,
                    aws_region=aws_region,
                    timeout_seconds=timeout_seconds,
                    http_client=http_client,
                )
            fallback = EmbeddingReranker(fb_embedder, model_id=fb_model)
            return ChainedReranker(primary, fallback)
        return primary

    raise ValueError(
        f"Unsupported reranker provider '{provider}'. "
        "Expected 'bedrock', 'openrouter', 'embedding', or 'none'."
    )

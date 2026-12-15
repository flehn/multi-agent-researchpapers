"""Embedding adapters with connection pooling, batching, and query LRU caching.

Supports NVIDIA Nemotron-3.5-Embed-1B (default via OpenRouter, NIM, in-VPC vLLM,
SageMaker), Google Gemini Embedding 2 (via OpenRouter), Amazon Bedrock Titan, and
deterministic LocalHashEmbedder for offline tests.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import math
import os
import re
import time
from collections import OrderedDict
from typing import Any, Literal

import boto3
import httpx
from strands.types.exceptions import StorageError
from strands_dynamodb_storage import BedrockEmbedder, Embedder, EmbeddingPurpose

from paper_core.secrets import PLACEHOLDER_KEY, resolve_api_key

logger = logging.getLogger(__name__)

DEFAULT_NEMOTRON_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_NEMOTRON_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_NEMOTRON_DIMENSIONS = 2048
MIN_NEMOTRON_DIMENSIONS = 128
MAX_NEMOTRON_DIMENSIONS = 3072

NemotronApiFormat = Literal["auto", "openrouter", "openai", "vllm", "sagemaker"]


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0 or not math.isfinite(norm):
        return vector
    return [v / norm for v in vector]


def _validate_and_fit_vector(
    raw: Any,
    *,
    dimensions: int,
    model_id: str,
) -> list[float]:
    """Validate embedding response, apply Matryoshka truncation if needed, and L2-normalize."""
    if not isinstance(raw, list) or not raw:
        raise StorageError(f"Embedding model '{model_id}' returned an empty or non-list vector.")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw):
        raise StorageError(f"Embedding model '{model_id}' returned non-finite vector components.")

    vec = [float(v) for v in raw]
    if len(vec) > dimensions:
        # Matryoshka truncation from the end (e.g. 3072 -> 2048 or 2048 -> 1024).
        vec = vec[:dimensions]
    if len(vec) != dimensions:
        raise StorageError(
            f"Embedding model '{model_id}' returned {len(vec)} dimensions; expected {dimensions}."
        )
    # Truncated Matryoshka outputs (such as google/gemini-embedding-2 at <3072 dims)
    # are not guaranteed to be unit length; always L2-normalize for cosine retrieval.
    return _l2_normalize(vec)


class _QueryEmbeddingCache:
    """Bounded in-process LRU+TTL cache for query embeddings (sub-millisecond cache hits)."""

    def __init__(self, max_entries: int = 1024, ttl_seconds: float = 600.0) -> None:
        self._max = max(0, int(max_entries))
        self._ttl = max(1.0, float(ttl_seconds))
        self._entries: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()

    def get(self, key: str) -> list[float] | None:
        if self._max <= 0:
            return None
        item = self._entries.get(key)
        if item is None:
            return None
        expires_at, vec = item
        if time.monotonic() > expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return list(vec)

    def put(self, key: str, vec: list[float]) -> None:
        if self._max <= 0:
            return
        self._entries[key] = (time.monotonic() + self._ttl, list(vec))
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)


class NemotronEmbedder:
    """strands-dynamodb-storage Embedder for NVIDIA Nemotron-3.5-Embed-1B-BF16.

    Features:
    - Persistent pooled ``httpx.AsyncClient`` (avoids per-request TCP/TLS handshake latency).
    - Bounded LRU+TTL query embedding cache (<0.1 ms repeat/follow-up query embeddings).
    - Batched ``embed_batch`` for high-throughput multi-chunk paper ingestion.
    - Supports OpenRouter, NVIDIA NIM / OpenAI-compatible, in-VPC vLLM, and SageMaker.
    """

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_NEMOTRON_MODEL,
        endpoint_url: str = DEFAULT_NEMOTRON_URL,
        dimensions: int = DEFAULT_NEMOTRON_DIMENSIONS,
        api_key: str = "",
        api_key_secret_arn: str = "",
        sagemaker_endpoint: str = "",
        aws_region: str = "us-east-1",
        api_format: NemotronApiFormat = "auto",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        query_cache_size: int = 1024,
        query_cache_ttl_seconds: float = 600.0,
        http_client: httpx.AsyncClient | None = None,
        sagemaker_client: Any | None = None,
        secrets_client: Any | None = None,
    ) -> None:
        if not (MIN_NEMOTRON_DIMENSIONS <= dimensions <= MAX_NEMOTRON_DIMENSIONS):
            raise ValueError(
                f"Nemotron-3.5-Embed-1B supports dimensions {MIN_NEMOTRON_DIMENSIONS}..{MAX_NEMOTRON_DIMENSIONS}; "
                f"got {dimensions}."
            )
        self.model_id = model_id
        self.endpoint_url = endpoint_url.strip()
        self.dimensions = dimensions
        self._api_key = api_key.strip()
        self._api_key_secret_arn = api_key_secret_arn.strip()
        self._sagemaker_endpoint = sagemaker_endpoint.strip()
        self._aws_region = aws_region
        self._api_format = api_format
        self._timeout = timeout_seconds
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._external_http_client = http_client is not None
        self._http_client = http_client
        self._sagemaker_client = sagemaker_client
        self._secrets_client = secrets_client
        self._cached_api_key: str | None = None
        self._query_cache = _QueryEmbeddingCache(
            max_entries=query_cache_size, ttl_seconds=query_cache_ttl_seconds
        )
        self.last_cache_hit: bool = False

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

    @property
    def resolved_format(self) -> Literal["openrouter", "openai", "vllm", "sagemaker"]:
        if self._api_format != "auto":
            return self._api_format
        if self._sagemaker_endpoint:
            return "sagemaker"
        lowered = self.endpoint_url.lower().rstrip("/")
        if "openrouter.ai" in lowered:
            return "openrouter"
        if lowered.endswith("/v2/embed"):
            return "vllm"
        return "openai"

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
        if resolved:
            self._cached_api_key = resolved
            return resolved
        if self._api_key_secret_arn:
            raise StorageError(
                f"AWS Secrets Manager secret '{self._api_key_secret_arn}' contains no usable API key."
            )
        # Self-hosted internal vLLM endpoints inside a private VPC may not require a Bearer token.
        self._cached_api_key = ""
        return ""

    async def embed(self, text: str, purpose: EmbeddingPurpose = "document") -> list[float]:
        """Embed text for document indexing (``purpose='document'``) or search (``purpose='query'``)."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("NemotronEmbedder.embed requires a non-empty string.")
        if purpose not in ("document", "query"):
            raise ValueError(f"purpose must be 'document' or 'query'; got {purpose!r}")

        self.last_cache_hit = False
        if purpose == "query":
            normalized_query = " ".join(text.strip().lower().split())
            cache_key = f"{self.model_id}:{self.dimensions}:{normalized_query}"
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self.last_cache_hit = True
                return cached
            vec = await self.embed_multimodal(text=text, purpose=purpose)
            self._query_cache.put(cache_key, vec)
            return vec

        return await self.embed_multimodal(text=text, purpose=purpose)

    @staticmethod
    def _should_fallback_batch_to_single(exc: StorageError) -> bool:
        """Return True when an OpenRouter batch error may succeed via single-item provider routing."""
        msg = str(exc).lower()
        # Auth, bad payload, and account-level credit exhaustion will fail identically per-item.
        if any(code in msg for code in ("(http 400)", "(http 401)", "(http 402)", "(http 403)")):
            return False
        # Provider-specific rate limits/spending caps (429), missing batch support (404),
        # upstream 5xx errors, or transport/timeout errors can succeed on alternate single-item providers.
        return any(
            marker in msg
            for marker in (
                "(http 404)",
                "(http 429)",
                "(http 500)",
                "(http 502)",
                "(http 503)",
                "(http 504)",
                "(http 524)",
                "(http 529)",
                "timeout",
                "transport",
            )
        )

    async def _embed_batch_single_fallback(
        self,
        batch: list[str],
        *,
        purpose: EmbeddingPurpose,
        max_concurrency: int = 8,
    ) -> list[list[float]]:
        """Embed a batch as bounded-concurrency single-item requests, probing the first item."""
        if not batch:
            return []
        # Probe the first item before fanning out so total provider outages fail in 1 call.
        first_vec = await self.embed(batch[0], purpose=purpose)
        if len(batch) == 1:
            return [first_vec]

        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _embed_one(text: str) -> list[float]:
            async with sem:
                return await self.embed(text, purpose=purpose)

        rest = await asyncio.gather(*(_embed_one(t) for t in batch[1:]))
        return [first_vec, *rest]

    async def _embed_one_batch(
        self,
        batch: list[str],
        *,
        fmt: Literal["openrouter", "openai", "vllm", "sagemaker"],
        purpose: EmbeddingPurpose,
        use_single_fallback: bool,
    ) -> tuple[list[list[float]], bool]:
        if fmt == "sagemaker":
            payload = {
                "model": self.model_id,
                "input_type": "query" if purpose == "query" else "document",
                "inputs": [{"content": [{"type": "text", "text": t}]} for t in batch],
                "embedding_types": ["float"],
                "truncate": "END",
            }
            data = await self._invoke_sagemaker(payload)
            return self._extract_vectors(data, expected_count=len(batch)), use_single_fallback

        if fmt == "openrouter":
            if use_single_fallback and len(batch) > 1:
                return await self._embed_batch_single_fallback(batch, purpose=purpose), True
            payload = {
                "model": self.model_id,
                "input": batch,
                "input_type": self._openrouter_input_type(purpose),
                "encoding_format": "float",
                "dimensions": self.dimensions,
                "provider": {"allow_fallbacks": True},
            }
            try:
                data = await self._post_json(payload)
                return self._extract_vectors(data, expected_count=len(batch)), use_single_fallback
            except StorageError as exc:
                if len(batch) > 1 and self._should_fallback_batch_to_single(exc):
                    logger.warning(
                        "OpenRouter batch embedding failed for '%s' (%d items); "
                        "falling back to single-item embeddings: %s",
                        self.model_id,
                        len(batch),
                        exc,
                    )
                    vecs = await self._embed_batch_single_fallback(batch, purpose=purpose)
                    return vecs, True
                raise

        if fmt == "vllm":
            payload = {
                "model": self.model_id,
                "input_type": "query" if purpose == "query" else "document",
                "inputs": [{"content": [{"type": "text", "text": t}]} for t in batch],
                "embedding_types": ["float"],
                "truncate": "END",
            }
            data = await self._post_json(payload)
            return self._extract_vectors(data, expected_count=len(batch)), use_single_fallback

        payload = {
            "model": self.model_id,
            "input": batch,
            "input_type": "query" if purpose == "query" else "passage",
            "encoding_format": "float",
            "truncate": "END",
            "dimensions": self.dimensions,
        }
        data = await self._post_json(payload)
        return self._extract_vectors(data, expected_count=len(batch)), use_single_fallback

    async def embed_batch(
        self,
        texts: list[str],
        *,
        purpose: EmbeddingPurpose = "document",
        batch_size: int = 32,
        max_concurrency: int = 4,
    ) -> list[list[float]]:
        """Embed text passages in batched HTTP calls with bounded concurrency (Semaphore(4))."""
        if not texts:
            return []
        if purpose not in ("document", "query"):
            raise ValueError(f"purpose must be 'document' or 'query'; got {purpose!r}")

        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise ValueError("NemotronEmbedder.embed_batch requires non-empty strings.")

        fmt = self.resolved_format
        size = max(1, int(batch_size))
        batches = [cleaned[start : start + size] for start in range(0, len(cleaned), size)]

        # Probe the first batch before fanning out so billing-cap 429s or auth errors fail fast.
        first_vecs, use_single_fallback = await self._embed_one_batch(
            batches[0],
            fmt=fmt,
            purpose=purpose,
            use_single_fallback=False,
        )
        if len(batches) == 1:
            return first_vecs

        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _run_batch(batch: list[str]) -> list[list[float]]:
            async with sem:
                vecs, _ = await self._embed_one_batch(
                    batch,
                    fmt=fmt,
                    purpose=purpose,
                    use_single_fallback=use_single_fallback,
                )
                return vecs

        rest_batches = await asyncio.gather(*(_run_batch(b) for b in batches[1:]))
        results = list(first_vecs)
        for batch_vecs in rest_batches:
            results.extend(batch_vecs)
        return results

    def _openrouter_input_type(self, purpose: EmbeddingPurpose) -> str:
        """Map embedding purpose to the OpenRouter input_type expected by the target model."""
        lowered = self.model_id.lower()
        if lowered.startswith(("google/", "cohere/")):
            return "search_query" if purpose == "query" else "search_document"
        return "query" if purpose == "query" else "document"

    async def embed_multimodal(
        self,
        *,
        text: str | None = None,
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: EmbeddingPurpose = "document",
    ) -> list[float]:
        """Embed text, a document/figure image, or combined image + text into the embedding space."""
        cleaned_text = (text or "").strip()
        if not cleaned_text and not image_bytes:
            raise ValueError("NemotronEmbedder requires text, image_bytes, or both.")
        if image_bytes is not None and purpose == "query" and self.model_id.lower().startswith("nvidia/"):
            raise ValueError("Nemotron-3.5-Embed-1B queries must be text-only (images require purpose='document').")

        fmt = self.resolved_format
        if fmt == "sagemaker":
            payload = self._build_vllm_payload(
                text=cleaned_text or None,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                purpose=purpose,
            )
            data = await self._invoke_sagemaker(payload)
            return self._extract_vector(data)

        if fmt == "openrouter":
            payload = self._build_openrouter_payload(
                text=cleaned_text or None,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                purpose=purpose,
            )
        elif fmt == "vllm":
            payload = self._build_vllm_payload(
                text=cleaned_text or None,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                purpose=purpose,
            )
        else:
            payload = self._build_openai_nim_payload(
                text=cleaned_text or None,
                image_bytes=image_bytes,
                image_mime_type=image_mime_type,
                purpose=purpose,
            )

        data = await self._post_json(payload)
        return self._extract_vector(data)

    def _build_openrouter_payload(
        self,
        *,
        text: str | None,
        image_bytes: bytes | None,
        image_mime_type: str,
        purpose: EmbeddingPurpose,
    ) -> dict[str, Any]:
        input_type = self._openrouter_input_type(purpose)
        if image_bytes is None:
            input_val: Any = [text]
        else:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            mime = (
                image_mime_type
                if image_mime_type in {"image/png", "image/jpeg", "image/webp"}
                else "image/png"
            )
            content: list[dict[str, Any]] = []
            if text:
                content.append({"type": "text", "text": text})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )
            input_val = [{"content": content}]

        return {
            "model": self.model_id,
            "input": input_val,
            "input_type": input_type,
            "encoding_format": "float",
            "dimensions": self.dimensions,
            "provider": {"allow_fallbacks": True},
        }

    def _build_openai_nim_payload(
        self,
        *,
        text: str | None,
        image_bytes: bytes | None,
        image_mime_type: str,
        purpose: EmbeddingPurpose,
    ) -> dict[str, Any]:
        input_type = "query" if purpose == "query" else "passage"
        if image_bytes is None:
            input_val: Any = [text]
            modality: str | None = "text"
        else:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            mime = image_mime_type if image_mime_type in {"image/png", "image/jpeg"} else "image/png"
            data_url = f"data:{mime};base64,{b64}"
            if text:
                input_val = [f"{text} <img src=\"{data_url}\" />"]
                modality = "text_image"
            else:
                input_val = [f"<img src=\"{data_url}\" />"]
                modality = "image"

        body: dict[str, Any] = {
            "model": self.model_id,
            "input": input_val,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END",
            "dimensions": self.dimensions,
        }
        if modality != "text":
            body["modality"] = [modality]
        return body

    def _build_vllm_payload(
        self,
        *,
        text: str | None,
        image_bytes: bytes | None,
        image_mime_type: str,
        purpose: EmbeddingPurpose,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            mime = image_mime_type if image_mime_type in {"image/png", "image/jpeg"} else "image/png"
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )
        if text:
            content.append({"type": "text", "text": text})
        return {
            "model": self.model_id,
            "input_type": "query" if purpose == "query" else "document",
            "inputs": [{"content": content}],
            "embedding_types": ["float"],
            "truncate": "END",
        }

    @staticmethod
    def _payload_has_image(payload: dict[str, Any]) -> bool:
        raw_inputs = payload.get("input") or payload.get("inputs")
        if isinstance(raw_inputs, list):
            for item in raw_inputs:
                if isinstance(item, str) and "<img " in item:
                    return True
                if isinstance(item, dict):
                    content = item.get("content")
                    if isinstance(content, list) and any(
                        isinstance(part, dict) and part.get("type") == "image_url"
                        for part in content
                    ):
                        return True
        return False

    @staticmethod
    def _parse_retry_after(header_value: str | None) -> float | None:
        if not header_value:
            return None
        try:
            seconds = float(header_value.strip())
            if math.isfinite(seconds) and seconds > 0:
                return min(seconds, 4.0)
        except ValueError:
            pass
        return None

    async def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        api_key = self._resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        elif any(
            host in self.endpoint_url.lower()
            for host in ("openrouter.ai", "api.nvidia.com", "deepinfra.com")
        ):
            raise StorageError(
                "OPENROUTER_API_KEY / NEMOTRON_API_KEY (or NEMOTRON_API_KEY_SECRET_ARN) is required "
                f"for hosted embedding endpoint '{self.endpoint_url}' (model '{self.model_id}')."
            )

        client = self._get_http_client()
        retryable_statuses = {429, 500, 502, 503, 504, 524, 529}
        has_image = self._payload_has_image(payload)
        max_attempts = 1 + self._max_retries
        last_error: StorageError | None = None

        for attempt in range(max_attempts):
            try:
                resp = await client.post(self.endpoint_url, json=payload, headers=headers)
                if resp.status_code >= 400:
                    detail = resp.text[:400]
                    detail_lower = detail.lower()
                    err = StorageError(
                        f"Embedding request for '{self.model_id}' failed (HTTP {resp.status_code}): {detail}"
                    )
                    # Upstream provider billing/spending-cap 429s won't clear within backoff;
                    # fail fast so OpenRouter batch -> single-item fallback can switch providers immediately.
                    is_billing_cap_429 = resp.status_code == 429 and (
                        "spending cap" in detail_lower or "billing account" in detail_lower
                    )
                    if is_billing_cap_429:
                        raise err
                    if resp.status_code in retryable_statuses and attempt < max_attempts - 1:
                        # If image content-safety screening is down upstream, retry at most once
                        # briefly so multimodal -> text fallback kicks in without stalling the user.
                        is_image_safety_503 = (
                            has_image
                            and resp.status_code == 503
                            and "content safety screening" in detail_lower
                        )
                        if is_image_safety_503 and attempt >= 1:
                            raise err
                        retry_after = self._parse_retry_after(resp.headers.get("retry-after"))
                        delay = (
                            min(0.35, self._retry_backoff_seconds)
                            if is_image_safety_503
                            else (
                                retry_after
                                if retry_after is not None
                                else self._retry_backoff_seconds * (2**attempt)
                            )
                        )
                        last_error = err
                        if delay > 0:
                            await asyncio.sleep(delay)
                        continue
                    raise err
                parsed = resp.json()
                if not isinstance(parsed, dict):
                    raise StorageError(
                        f"Embedding endpoint for '{self.model_id}' returned non-object JSON."
                    )
                return parsed
            except StorageError:
                raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                err = StorageError(
                    f"Embedding request for '{self.model_id}' to '{self.endpoint_url}' failed "
                    f"({type(exc).__name__}): {exc}"
                )
                if attempt < max_attempts - 1:
                    last_error = err
                    delay = self._retry_backoff_seconds * (2**attempt)
                    if delay > 0:
                        await asyncio.sleep(delay)
                    continue
                raise err from exc
            except Exception as exc:
                raise StorageError(
                    f"Embedding request for '{self.model_id}' to '{self.endpoint_url}' failed "
                    f"({type(exc).__name__}): {exc}"
                ) from exc

        assert last_error is not None
        raise last_error

    async def _invoke_sagemaker(self, payload: dict[str, Any]) -> dict[str, Any]:
        def _call() -> dict[str, Any]:
            if self._sagemaker_client is None:
                self._sagemaker_client = boto3.client(
                    "sagemaker-runtime", region_name=self._aws_region
                )
            resp = self._sagemaker_client.invoke_endpoint(
                EndpointName=self._sagemaker_endpoint,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps(payload).encode("utf-8"),
            )
            raw = resp["Body"].read()
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise StorageError("SageMaker Nemotron endpoint returned non-object JSON.")
            return parsed

        try:
            return await asyncio.to_thread(_call)
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(
                f"SageMaker Nemotron endpoint '{self._sagemaker_endpoint}' failed "
                f"({type(exc).__name__}): {exc}"
            ) from exc

    def _extract_vectors(self, payload: dict[str, Any], *, expected_count: int) -> list[list[float]]:
        data_items = payload.get("data")
        if isinstance(data_items, list) and len(data_items) >= expected_count:
            ordered = sorted(
                (item for item in data_items if isinstance(item, dict)),
                key=lambda item: int(item.get("index", 0)),
            )
            return [
                _validate_and_fit_vector(
                    item.get("embedding"), dimensions=self.dimensions, model_id=self.model_id
                )
                for item in ordered[:expected_count]
            ]

        embeddings = payload.get("embeddings")
        if isinstance(embeddings, dict):
            floats = embeddings.get("float")
            if isinstance(floats, list) and len(floats) >= expected_count:
                return [
                    _validate_and_fit_vector(
                        vec, dimensions=self.dimensions, model_id=self.model_id
                    )
                    for vec in floats[:expected_count]
                ]
        if isinstance(embeddings, list) and len(embeddings) >= expected_count:
            return [
                _validate_and_fit_vector(
                    vec, dimensions=self.dimensions, model_id=self.model_id
                )
                for vec in embeddings[:expected_count]
            ]

        if expected_count == 1 and "embedding" in payload:
            return [
                _validate_and_fit_vector(
                    payload["embedding"], dimensions=self.dimensions, model_id=self.model_id
                )
            ]

        raise StorageError(
            f"Embedding model '{self.model_id}' returned an unexpected response shape: "
            f"{list(payload.keys())}"
        )

    def _extract_vector(self, payload: dict[str, Any]) -> list[float]:
        return self._extract_vectors(payload, expected_count=1)[0]


class LocalHashEmbedder:
    """Deterministic local L2-normalized token/trigram hash embedder for offline dev and tests."""

    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(self, *, dimensions: int = DEFAULT_NEMOTRON_DIMENSIONS) -> None:
        self.dimensions = dimensions
        self.last_cache_hit = False

    async def embed(self, text: str, purpose: EmbeddingPurpose = "document") -> list[float]:  # noqa: ARG002
        tokens = self._TOKEN_RE.findall(text.lower())
        vec = [0.0] * self.dimensions
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            self._accumulate(vec, f"w:{token}", 2.0)
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    self._accumulate(vec, f"g:{token[i : i + 3]}", 0.5)
        for i in range(len(tokens) - 1):
            self._accumulate(vec, f"b:{tokens[i]}_{tokens[i + 1]}", 1.5)

        return _l2_normalize(vec)

    async def embed_batch(
        self,
        texts: list[str],
        *,
        purpose: EmbeddingPurpose = "document",
        batch_size: int = 32,  # noqa: ARG002
    ) -> list[list[float]]:
        return [await self.embed(t, purpose=purpose) for t in texts]

    def _accumulate(self, vec: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % self.dimensions
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight


def build_embedder(
    *,
    provider: str = "nemotron",
    dimensions: int = DEFAULT_NEMOTRON_DIMENSIONS,
    aws_region: str = "us-east-1",
    nemotron_url: str = DEFAULT_NEMOTRON_URL,
    nemotron_model: str = DEFAULT_NEMOTRON_MODEL,
    nemotron_api_key: str = "",
    nemotron_api_key_secret_arn: str = "",
    nemotron_sagemaker_endpoint: str = "",
    allow_local_fallback: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> Embedder:
    """Build the configured strands-dynamodb-storage Embedder."""
    normalized = provider.strip().lower()
    if normalized == "local":
        return LocalHashEmbedder(dimensions=dimensions)

    if normalized == "bedrock":
        bedrock_dims = dimensions if dimensions in (256, 512, 1024) else 1024
        return BedrockEmbedder(dimensions=bedrock_dims, region_name=aws_region)

    if normalized == "nemotron":
        has_credentials_or_endpoint = bool(
            nemotron_api_key.strip()
            or os.getenv("OPENROUTER_API_KEY", "").strip()
            or os.getenv("NEMOTRON_API_KEY", "").strip()
            or os.getenv("NVIDIA_API_KEY", "").strip()
            or nemotron_api_key_secret_arn.strip()
            or nemotron_sagemaker_endpoint.strip()
            or (
                nemotron_url.strip()
                and nemotron_url.strip() != DEFAULT_NEMOTRON_URL
                and not any(
                    host in nemotron_url.lower()
                    for host in ("openrouter.ai", "api.nvidia.com", "deepinfra.com")
                )
            )
        )
        if allow_local_fallback and not has_credentials_or_endpoint:
            return LocalHashEmbedder(dimensions=dimensions)
        return NemotronEmbedder(
            model_id=nemotron_model,
            endpoint_url=nemotron_url,
            dimensions=dimensions,
            api_key=nemotron_api_key,
            api_key_secret_arn=nemotron_api_key_secret_arn,
            sagemaker_endpoint=nemotron_sagemaker_endpoint,
            aws_region=aws_region,
            http_client=http_client,
        )

    raise ValueError(f"Unsupported embedding provider '{provider}'. Expected 'nemotron', 'bedrock', or 'local'.")


__all__ = [
    "DEFAULT_NEMOTRON_DIMENSIONS",
    "DEFAULT_NEMOTRON_MODEL",
    "DEFAULT_NEMOTRON_URL",
    "MAX_NEMOTRON_DIMENSIONS",
    "MIN_NEMOTRON_DIMENSIONS",
    "PLACEHOLDER_KEY",
    "LocalHashEmbedder",
    "NemotronApiFormat",
    "NemotronEmbedder",
    "build_embedder",
]

"""Embedding adapters for strands-dynamodb-storage (Nemotron-3.5-Embed-1B-BF16, Bedrock, local)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
from typing import Any, Literal

import boto3
import httpx
from strands.types.exceptions import StorageError
from strands_dynamodb_storage import BedrockEmbedder, Embedder, EmbeddingPurpose

DEFAULT_NEMOTRON_URL = "https://openrouter.ai/api/v1/embeddings"
DEFAULT_NEMOTRON_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
DEFAULT_NEMOTRON_DIMENSIONS = 2048
MIN_NEMOTRON_DIMENSIONS = 128
MAX_NEMOTRON_DIMENSIONS = 2048
PLACEHOLDER_KEY = "PLACEHOLDER_SET_IN_SECRETS_MANAGER"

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
    """Validate embedding response, apply Matryoshka truncation + L2 renorm if needed."""
    if not isinstance(raw, list) or not raw:
        raise StorageError(f"Embedding model '{model_id}' returned an empty or non-list vector.")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in raw):
        raise StorageError(f"Embedding model '{model_id}' returned non-finite vector components.")

    vec = [float(v) for v in raw]
    if len(vec) > dimensions:
        # Nemotron-3.5-Embed-1B supports Matryoshka truncation from the end + L2 renormalization.
        vec = _l2_normalize(vec[:dimensions])
    if len(vec) != dimensions:
        raise StorageError(
            f"Embedding model '{model_id}' returned {len(vec)} dimensions; expected {dimensions}."
        )
    return vec


class NemotronEmbedder:
    """strands-dynamodb-storage Embedder for NVIDIA Nemotron-3.5-Embed-1B-BF16.

    Supports all four deployment targets behind one interface:
    1. OpenRouter unified embeddings API (``https://openrouter.ai/api/v1/embeddings``,
       default ``nvidia/nemotron-3.5-embed-1b:free``) using OpenRouter's multimodal
       ``input: [{"content": [...]}]`` + ``input_type="document"|"query"`` schema.
    2. Direct NVIDIA NIM / OpenAI-compatible APIs (``integrate.api.nvidia.com/v1/embeddings``,
       DeepInfra, Baseten, FriendliAI) using ``input_type="passage"|"query"``.
    3. Self-hosted vLLM on AWS GPU (ECS/EKS/EC2) serving ``/v2/embed`` with
       ``input_type="document"|"query"`` and native text/image multimodal inputs.
    4. Self-hosted Amazon SageMaker Real-Time Endpoint (``sagemaker_endpoint``).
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
        self._http_client = http_client
        self._sagemaker_client = sagemaker_client
        self._secrets_client = secrets_client
        self._cached_api_key: str | None = None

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
        return await self.embed_multimodal(text=text, purpose=purpose)

    async def embed_multimodal(
        self,
        *,
        text: str | None = None,
        image_bytes: bytes | None = None,
        image_mime_type: str = "image/png",
        purpose: EmbeddingPurpose = "document",
    ) -> list[float]:
        """Embed text, a document/figure image, or combined image + text into the 2048-d space."""
        cleaned_text = (text or "").strip()
        if not cleaned_text and not image_bytes:
            raise ValueError("NemotronEmbedder requires text, image_bytes, or both.")
        if image_bytes is not None and purpose == "query":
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
        """Build OpenRouter ``POST /api/v1/embeddings`` payload (text or multimodal)."""
        input_type = "query" if purpose == "query" else "document"
        if image_bytes is None:
            input_val: Any = [text]
        else:
            b64 = base64.b64encode(image_bytes).decode("ascii")
            mime = image_mime_type if image_mime_type in {"image/png", "image/jpeg"} else "image/png"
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
        }

    def _build_openai_nim_payload(
        self,
        *,
        text: str | None,
        image_bytes: bytes | None,
        image_mime_type: str,
        purpose: EmbeddingPurpose,
    ) -> dict[str, Any]:
        """Build direct NVIDIA NIM / OpenAI-compatible ``/v1/embeddings`` request payload."""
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
        """Build vLLM ``/v2/embed`` request payload per NVIDIA Nemotron-3.5-Embed-1B model card."""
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
                f"for hosted Nemotron embedding endpoint '{self.endpoint_url}'."
            )

        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=self._timeout)
        try:
            resp = await client.post(self.endpoint_url, json=payload, headers=headers)
            if resp.status_code >= 400:
                detail = resp.text[:400]
                raise StorageError(
                    f"Nemotron embedding request failed (HTTP {resp.status_code}): {detail}"
                )
            parsed = resp.json()
            if not isinstance(parsed, dict):
                raise StorageError("Nemotron embedding endpoint returned non-object JSON.")
            return parsed
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(
                f"Nemotron embedding request to '{self.endpoint_url}' failed ({type(exc).__name__}): {exc}"
            ) from exc
        finally:
            if owns_client:
                await client.aclose()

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

    def _extract_vector(self, payload: dict[str, Any]) -> list[float]:
        # 1. OpenAI / NVIDIA NIM format: {"data": [{"embedding": [...]}]}
        data_items = payload.get("data")
        if isinstance(data_items, list) and data_items and isinstance(data_items[0], dict):
            vec = data_items[0].get("embedding")
            return _validate_and_fit_vector(vec, dimensions=self.dimensions, model_id=self.model_id)

        # 2. vLLM /v2/embed format: {"embeddings": {"float": [[...]]}}
        embeddings = payload.get("embeddings")
        if isinstance(embeddings, dict):
            floats = embeddings.get("float")
            if isinstance(floats, list) and floats:
                return _validate_and_fit_vector(
                    floats[0], dimensions=self.dimensions, model_id=self.model_id
                )
        if isinstance(embeddings, list) and embeddings:
            first = embeddings[0]
            if isinstance(first, list):
                return _validate_and_fit_vector(
                    first, dimensions=self.dimensions, model_id=self.model_id
                )

        # 3. Direct {"embedding": [...]} fallback
        if "embedding" in payload:
            return _validate_and_fit_vector(
                payload["embedding"], dimensions=self.dimensions, model_id=self.model_id
            )

        raise StorageError(
            f"Nemotron embedding model '{self.model_id}' returned an unexpected response shape: "
            f"{list(payload.keys())}"
        )


class LocalHashEmbedder:
    """Deterministic local L2-normalized token/trigram hash embedder for offline dev and tests.

    Produces finite unit-length vectors of any requested dimension (default 2048 to match
    Nemotron-3.5-Embed-1B-BF16) so ``DynamoDBMemoryStore`` cosine search works identically
    offline with zero API credentials.
    """

    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(self, *, dimensions: int = DEFAULT_NEMOTRON_DIMENSIONS) -> None:
        self.dimensions = dimensions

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

"""Persistent storage for generated images (S3 in AWS mode, local filesystem in dev/tests).

Only the final selected image from ``image_generation_agent`` is persisted here; discarded
drafts remain in memory during the critique loop so S3/disk I/O stays minimal.
"""

from __future__ import annotations

import asyncio
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

_SAFE_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")

_MIME_TO_EXT: dict[str, str] = {
    "image/webp": "webp",
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
}
_EXT_TO_MIME: dict[str, str] = {
    "webp": "image/webp",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
}
_EXT_PROBE_ORDER: tuple[str, ...] = ("webp", "png", "jpg")


def normalize_image_id(image_id: str) -> tuple[str, str | None]:
    """Validate and split an image_id (accepting optional .webp/.png/.jpg suffix).

    Returns ``(stem_id, optional_ext)``. Raises ``ValueError`` on unsafe IDs.
    """
    raw = (image_id or "").strip()
    ext_hint: str | None = None
    if "." in raw:
        stem, ext = raw.rsplit(".", 1)
        lower_ext = ext.lower()
        if lower_ext in _EXT_TO_MIME:
            raw = stem
            ext_hint = "jpg" if lower_ext == "jpeg" else lower_ext
    if not _SAFE_IMAGE_ID_RE.match(raw):
        raise ValueError(f"Invalid image_id: {image_id!r}")
    return raw, ext_hint


def mime_to_ext(mime_type: str) -> str:
    return _MIME_TO_EXT.get((mime_type or "").strip().lower(), "webp")


class GeneratedImageStore(ABC):
    """Storage contract for persisting and serving generated images."""

    @abstractmethod
    def save(
        self,
        image_id: str,
        raw_bytes: bytes,
        mime_type: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Persist final image bytes and return ``(storage_key, image_url)``."""
        raise NotImplementedError

    @abstractmethod
    def get(self, image_id: str) -> tuple[bytes, str] | None:
        """Retrieve ``(raw_bytes, mime_type)`` by ``image_id``, or ``None`` if not found."""
        raise NotImplementedError

    async def asave(
        self,
        image_id: str,
        raw_bytes: bytes,
        mime_type: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        return await asyncio.to_thread(
            self.save,
            image_id,
            raw_bytes,
            mime_type,
            metadata=metadata,
        )

    async def aget(self, image_id: str) -> tuple[bytes, str] | None:
        return await asyncio.to_thread(self.get, image_id)


class LocalGeneratedImageStore(GeneratedImageStore):
    """Filesystem-backed generated image store under ``<data_dir>/generated_images``."""

    def __init__(self, data_dir: str | Path, *, url_prefix: str = "/api/images") -> None:
        self._dir = Path(data_dir) / "generated_images"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._url_prefix = url_prefix.rstrip("/")

    def save(
        self,
        image_id: str,
        raw_bytes: bytes,
        mime_type: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        stem, _ = normalize_image_id(image_id)
        ext = mime_to_ext(mime_type)
        filename = f"{stem}.{ext}"
        target = self._dir / filename
        target.write_bytes(raw_bytes)
        if metadata:
            meta_path = self._dir / f"{stem}.meta.json"
            meta_path.write_text(
                json.dumps(
                    {**metadata, "image_id": stem, "mime_type": mime_type, "ext": ext},
                    default=str,
                ),
                encoding="utf-8",
            )
        storage_key = f"generated-images/{filename}"
        image_url = f"{self._url_prefix}/{stem}.{ext}"
        return storage_key, image_url

    def get(self, image_id: str) -> tuple[bytes, str] | None:
        try:
            stem, ext_hint = normalize_image_id(image_id)
        except ValueError:
            return None
        candidates = (ext_hint,) if ext_hint else _EXT_PROBE_ORDER
        for ext in candidates:
            path = self._dir / f"{stem}.{ext}"
            if path.is_file():
                return path.read_bytes(), _EXT_TO_MIME.get(ext, "image/webp")
        return None


class S3GeneratedImageStore(GeneratedImageStore):
    """S3-backed generated image store (reuses ``PAPERS_S3_BUCKET`` under ``generated-images/``)."""

    def __init__(
        self,
        bucket_name: str,
        *,
        region_name: str = "us-east-1",
        prefix: str = "generated-images",
        url_prefix: str = "/api/images",
        s3_client: Any | None = None,
    ) -> None:
        if not bucket_name.strip():
            raise ValueError("bucket_name (PAPERS_S3_BUCKET) is required for S3GeneratedImageStore.")
        self._bucket = bucket_name.strip()
        self._prefix = prefix.strip("/")
        self._url_prefix = url_prefix.rstrip("/")
        self._s3 = s3_client or boto3.client("s3", region_name=region_name)

    def _key(self, stem: str, ext: str) -> str:
        return f"{self._prefix}/{stem}.{ext}" if self._prefix else f"{stem}.{ext}"

    def save(
        self,
        image_id: str,
        raw_bytes: bytes,
        mime_type: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        stem, _ = normalize_image_id(image_id)
        ext = mime_to_ext(mime_type)
        key = self._key(stem, ext)
        s3_meta: dict[str, str] = {}
        if metadata:
            for k, v in metadata.items():
                if v is None:
                    continue
                # S3 user metadata requires ASCII-safe short values.
                safe_k = re.sub(r"[^a-z0-9_-]", "", str(k).lower())[:32]
                safe_v = str(v).encode("ascii", errors="ignore").decode("ascii").strip()[:256]
                if safe_k and safe_v:
                    s3_meta[safe_k] = safe_v

        self._s3.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=raw_bytes,
            ContentType=mime_type,
            CacheControl="public, max-age=31536000, immutable",
            Metadata=s3_meta,
        )
        image_url = f"{self._url_prefix}/{stem}.{ext}"
        return key, image_url

    def get(self, image_id: str) -> tuple[bytes, str] | None:
        try:
            stem, ext_hint = normalize_image_id(image_id)
        except ValueError:
            return None
        candidates = (ext_hint,) if ext_hint else _EXT_PROBE_ORDER
        for ext in candidates:
            key = self._key(stem, ext)
            try:
                obj = self._s3.get_object(Bucket=self._bucket, Key=key)
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                if code in {"NoSuchKey", "404", "NotFound"}:
                    continue
                raise
            body = obj["Body"].read()
            ctype = str(obj.get("ContentType") or _EXT_TO_MIME.get(ext, "image/webp"))
            return body, ctype
        return None


def build_generated_image_store(
    *,
    backend: str = "local",
    data_dir: str | Path = "./data",
    s3_bucket: str = "",
    region_name: str = "us-east-1",
    url_prefix: str = "/api/images",
    s3_client: Any | None = None,
) -> GeneratedImageStore:
    """Create the S3 or local generated-image store matching the runtime environment."""
    if backend == "aws" and s3_bucket.strip():
        return S3GeneratedImageStore(
            s3_bucket,
            region_name=region_name,
            url_prefix=url_prefix,
            s3_client=s3_client,
        )
    return LocalGeneratedImageStore(data_dir, url_prefix=url_prefix)

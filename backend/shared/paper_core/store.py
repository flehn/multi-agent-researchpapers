"""Paper persistence: LocalPaperStore (disk) and AwsPaperStore (S3 documents + DynamoDB metadata)."""

from __future__ import annotations

import contextlib
import json
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key
from botocore.config import Config as BotoConfig

from paper_core.models import PaperAnalysis, PaperDocument, PaperMetadata


def safe_download_filename(meta: PaperMetadata) -> str:
    """Build a safe ASCII filename for inline Content-Disposition headers."""
    if meta.raw_storage_key:
        raw_name = Path(meta.raw_storage_key).name
        prefix = f"{meta.paper_id}_"
        if raw_name.startswith(prefix):
            raw_name = raw_name[len(prefix) :]
        cleaned = "".join(ch for ch in raw_name if ch.isalnum() or ch in ("-", "_", ".", " ")).strip()
        if cleaned:
            return cleaned[:120]
    base = "".join(ch if ch.isalnum() or ch in ("-", "_", " ") else "_" for ch in meta.title).strip()
    base = "_".join(base.split())[:80] or meta.paper_id
    ext = ".pdf" if meta.has_raw_pdf or "pdf" in meta.content_type.lower() else ".txt"
    return f"{base}{ext}"


def _extract_snippet(text: str, terms: list[str], radius: int = 85) -> str:
    lower = text.lower()
    pos = -1
    for term in terms:
        idx = lower.find(term)
        if idx != -1 and (pos == -1 or idx < pos):
            pos = idx
    if pos == -1:
        compact = " ".join(text.split())
        return compact[: radius * 2] + ("..." if len(compact) > radius * 2 else "")
    start = max(0, pos - radius)
    end = min(len(text), pos + radius + 40)
    snippet = " ".join(text[start:end].split())
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


class PaperStore(ABC):
    """Persistence contract for papers (raw files + parsed documents + metadata index)."""

    @abstractmethod
    def save(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        raise NotImplementedError

    @abstractmethod
    def get(self, paper_id: str) -> PaperDocument | None:
        raise NotImplementedError

    @abstractmethod
    def get_raw_bytes(self, paper_id: str) -> bytes | None:
        raise NotImplementedError

    @abstractmethod
    def list_papers(self) -> list[PaperMetadata]:
        raise NotImplementedError

    @abstractmethod
    def update_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        raise NotImplementedError

    @abstractmethod
    def delete(self, paper_id: str) -> bool:
        raise NotImplementedError

    def search_papers(self, query: str) -> list[dict[str, Any]]:
        """Search papers across title, metadata, study analysis, and parsed document text."""
        cleaned = query.strip().lower()
        papers = self.list_papers()
        if not cleaned:
            return [{"paper": p.model_dump(), "match_field": "", "snippet": ""} for p in papers]

        terms = [t for t in cleaned.split() if t]
        scored: list[tuple[int, int, dict[str, Any]]] = []

        for idx, meta in enumerate(papers):
            analysis = meta.analysis
            title_hay = meta.title.lower()
            meta_fields: list[tuple[str, str, int]] = [
                ("title", meta.title, 100),
                ("source", meta.source_ref, 40),
            ]
            if analysis:
                meta_fields.extend(
                    [
                        ("authors", ", ".join(analysis.authors), 85),
                        ("topics", ", ".join(analysis.topics), 80),
                        ("study_type", analysis.study_type, 75),
                        ("summary", analysis.summary, 65),
                        ("main_approach", analysis.main_approach, 55),
                        ("key_findings", " ".join(analysis.key_findings), 55),
                        ("limitations", " ".join(analysis.limitations), 50),
                        ("sample_size", analysis.sample_size, 50),
                    ]
                )

            combined_meta = "\n".join(val for _, val, _ in meta_fields if val).lower()
            if all(term in combined_meta for term in terms):
                best_score = 10
                best_field = "metadata"
                best_snippet = ""
                if cleaned in title_hay:
                    best_score = 120
                    best_field = "title"
                else:
                    for field_name, field_val, weight in meta_fields:
                        low = field_val.lower()
                        if field_val and weight > best_score and any(term in low for term in terms):
                            best_score = weight
                            best_field = field_name
                            best_snippet = (
                                ""
                                if field_name == "title"
                                else _extract_snippet(field_val, terms)
                            )
                scored.append(
                    (
                        best_score,
                        -idx,
                        {
                            "paper": meta.model_dump(),
                            "match_field": best_field,
                            "snippet": best_snippet,
                        },
                    )
                )
                continue

            # Also check parsed page text for papers with extracted text
            if meta.char_count > 0:
                doc = self.get(meta.paper_id)
                if doc is not None:
                    body = doc.full_text
                    low_body = body.lower()
                    if body and all(term in low_body for term in terms):
                        scored.append(
                            (
                                35,
                                -idx,
                                {
                                    "paper": meta.model_dump(),
                                    "match_field": "document_text",
                                    "snippet": _extract_snippet(body, terms),
                                },
                            )
                        )

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [entry for _, _, entry in scored]


class LocalPaperStore(PaperStore):
    """Filesystem-backed PaperStore for local development and automated tests."""

    def __init__(self, data_dir: str | Path) -> None:
        self._root = Path(data_dir)
        self._papers_dir = self._root / "papers"
        self._raw_dir = self._root / "raw"
        self._papers_dir.mkdir(parents=True, exist_ok=True)
        self._raw_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _doc_path(self, paper_id: str) -> Path:
        safe_id = "".join(ch for ch in paper_id if ch.isalnum() or ch in ("-", "_"))
        return self._papers_dir / f"{safe_id}.json"

    def save(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        with self._lock:
            doc_path = self._doc_path(document.metadata.paper_id)
            document.metadata.document_storage_key = str(doc_path)
            if raw_bytes is not None and raw_filename:
                safe_name = Path(raw_filename).name
                raw_path = self._raw_dir / f"{document.metadata.paper_id}_{safe_name}"
                raw_path.write_bytes(raw_bytes)
                document.metadata.raw_storage_key = str(raw_path)

            doc_path.write_text(document.model_dump_json(indent=2), encoding="utf-8")
            return document

    def get(self, paper_id: str) -> PaperDocument | None:
        with self._lock:
            path = self._doc_path(paper_id)
            if not path.exists():
                return None
            return PaperDocument.model_validate_json(path.read_text(encoding="utf-8"))

    def get_raw_bytes(self, paper_id: str) -> bytes | None:
        with self._lock:
            doc = self.get(paper_id)
            if doc and doc.metadata.raw_storage_key:
                raw_path = Path(doc.metadata.raw_storage_key)
                if raw_path.exists():
                    return raw_path.read_bytes()
            for candidate in self._raw_dir.glob(f"{paper_id}_*"):
                return candidate.read_bytes()
            return None

    def list_papers(self) -> list[PaperMetadata]:
        with self._lock:
            items: list[PaperMetadata] = []
            for path in self._papers_dir.glob("*.json"):
                doc = PaperDocument.model_validate_json(path.read_text(encoding="utf-8"))
                items.append(doc.metadata)
            items.sort(key=lambda m: m.created_at_ms, reverse=True)
            return items

    def update_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        with self._lock:
            doc = self.get(paper_id)
            if doc is None:
                return None
            doc.metadata.analysis = analysis
            if analysis.title and analysis.title.strip():
                doc.metadata.title = analysis.title.strip()
            doc.metadata.status = "processed"
            return self.save(doc)

    def delete(self, paper_id: str) -> bool:
        with self._lock:
            path = self._doc_path(paper_id)
            if not path.exists():
                return False
            path.unlink()
            for raw_file in self._raw_dir.glob(f"{paper_id}_*"):
                raw_file.unlink(missing_ok=True)
            return True


class AwsPaperStore(PaperStore):
    """AWS PaperStore: raw papers and parsed documents in S3; lightweight catalog metadata in DynamoDB."""

    def __init__(
        self,
        *,
        table_name: str,
        bucket_name: str,
        region_name: str = "us-east-1",
        dynamodb_resource: Any | None = None,
        s3_client: Any | None = None,
    ) -> None:
        if not bucket_name:
            raise ValueError("bucket_name (PAPERS_S3_BUCKET) is required for AwsPaperStore.")
        self._table_name = table_name
        self._bucket_name = bucket_name
        self._ddb = dynamodb_resource or boto3.resource("dynamodb", region_name=region_name)
        self._table = self._ddb.Table(table_name)
        self._s3 = s3_client or boto3.client(
            "s3",
            region_name=region_name,
            endpoint_url=f"https://s3.{region_name}.amazonaws.com",
            config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "virtual"}),
        )

    @staticmethod
    def _doc_key(paper_id: str) -> str:
        return f"papers/{paper_id}/document.json"

    def save(
        self,
        document: PaperDocument,
        *,
        raw_bytes: bytes | None = None,
        raw_filename: str | None = None,
    ) -> PaperDocument:
        meta = document.metadata
        doc_key = self._doc_key(meta.paper_id)
        meta.document_storage_key = doc_key

        if raw_bytes is not None and raw_filename:
            safe_name = Path(raw_filename).name
            raw_key = f"papers/{meta.paper_id}/raw/{safe_name}"
            self._s3.put_object(
                Bucket=self._bucket_name,
                Key=raw_key,
                Body=raw_bytes,
                ContentType=meta.content_type,
            )
            meta.raw_storage_key = raw_key

        self._s3.put_object(
            Bucket=self._bucket_name,
            Key=doc_key,
            Body=document.model_dump_json().encode("utf-8"),
            ContentType="application/json",
        )

        self._table.put_item(
            Item={
                "PK": f"PAPER#{meta.paper_id}",
                "SK": "META",
                "GSI1PK": "PAPERS",
                "GSI1SK": f"CREATED#{meta.created_at_ms:013d}#{meta.paper_id}",
                "paper_id": meta.paper_id,
                "metadata_json": meta.model_dump_json(),
            }
        )
        return document

    def get(self, paper_id: str) -> PaperDocument | None:
        try:
            obj = self._s3.get_object(Bucket=self._bucket_name, Key=self._doc_key(paper_id))
        except Exception:
            return None
        body = obj["Body"].read()
        text = body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else str(body)
        return PaperDocument.model_validate_json(text)

    def get_raw_bytes(self, paper_id: str) -> bytes | None:
        item = self._table.get_item(Key={"PK": f"PAPER#{paper_id}", "SK": "META"}).get("Item")
        if not item or "metadata_json" not in item:
            return None
        meta = PaperMetadata.model_validate_json(item["metadata_json"])
        if not meta.raw_storage_key:
            return None
        try:
            obj = self._s3.get_object(Bucket=self._bucket_name, Key=meta.raw_storage_key)
            data = obj["Body"].read()
            return data if isinstance(data, bytes) else bytes(data)
        except Exception:
            return None

    def list_papers(self) -> list[PaperMetadata]:
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq("PAPERS"),
            ScanIndexForward=False,
        )
        results: list[PaperMetadata] = []
        for item in resp.get("Items", []):
            raw_meta = item.get("metadata_json")
            if raw_meta:
                results.append(PaperMetadata.model_validate_json(raw_meta))
        return results

    def update_analysis(self, paper_id: str, analysis: PaperAnalysis) -> PaperDocument | None:
        doc = self.get(paper_id)
        if doc is None:
            return None
        doc.metadata.analysis = analysis
        if analysis.title and analysis.title.strip():
            doc.metadata.title = analysis.title.strip()
        doc.metadata.status = "processed"
        return self.save(doc)

    def delete(self, paper_id: str) -> bool:
        item = self._table.get_item(Key={"PK": f"PAPER#{paper_id}", "SK": "META"}).get("Item")
        if not item:
            return False

        raw_key: str | None = None
        if "metadata_json" in item:
            meta = PaperMetadata.model_validate(json.loads(item["metadata_json"]))
            raw_key = meta.raw_storage_key

        self._table.delete_item(Key={"PK": f"PAPER#{paper_id}", "SK": "META"})
        with contextlib.suppress(Exception):
            self._s3.delete_object(Bucket=self._bucket_name, Key=self._doc_key(paper_id))
        if raw_key:
            with contextlib.suppress(Exception):
                self._s3.delete_object(Bucket=self._bucket_name, Key=raw_key)
        return True

    def create_presigned_upload_url(
        self,
        *,
        s3_key: str,
        content_type: str = "application/pdf",
        expires_in: int = 900,
    ) -> str:
        """Generate a short-lived S3 presigned PUT URL for direct browser uploads."""
        return str(
            self._s3.generate_presigned_url(
                ClientMethod="put_object",
                Params={
                    "Bucket": self._bucket_name,
                    "Key": s3_key,
                    "ContentType": content_type,
                },
                ExpiresIn=expires_in,
            )
        )

    def create_presigned_download_url(
        self,
        *,
        s3_key: str,
        content_type: str = "application/pdf",
        filename: str = "paper.pdf",
        expires_in: int = 900,
    ) -> str:
        """Generate a short-lived S3 presigned GET URL for inline browser document viewing."""
        safe_name = filename.replace('"', "").replace("\r", "").replace("\n", "")
        return str(
            self._s3.generate_presigned_url(
                ClientMethod="get_object",
                Params={
                    "Bucket": self._bucket_name,
                    "Key": s3_key,
                    "ResponseContentType": content_type,
                    "ResponseContentDisposition": f'inline; filename="{safe_name}"',
                },
                ExpiresIn=expires_in,
            )
        )

    def get_object_bytes(self, s3_key: str) -> bytes:
        """Read arbitrary staged upload bytes from the Papers S3 bucket."""
        obj = self._s3.get_object(Bucket=self._bucket_name, Key=s3_key)
        data = obj["Body"].read()
        return data if isinstance(data, bytes) else bytes(data)

    def delete_object(self, s3_key: str) -> None:
        """Delete a staged object from the Papers S3 bucket."""
        with contextlib.suppress(Exception):
            self._s3.delete_object(Bucket=self._bucket_name, Key=s3_key)


def _resolve_presigned_download_url(
    store: Any,
    meta: PaperMetadata,
    filename: str,
) -> str | None:
    """Resolve a short-lived S3 presigned GET URL on any store that supports it."""
    if not meta.raw_storage_key:
        return None
    presign_fn = getattr(store, "create_presigned_download_url", None)
    if not callable(presign_fn):
        return None
    if getattr(store, "supports_presigned_download", isinstance(store, AwsPaperStore)):
        with contextlib.suppress(Exception):
            return str(
                presign_fn(
                    s3_key=meta.raw_storage_key,
                    content_type=meta.content_type or "application/pdf",
                    filename=filename,
                )
            )
    return None


def _serialize_document_view_payload(
    store: Any,
    doc: PaperDocument,
) -> dict[str, Any]:
    meta = doc.metadata
    filename = safe_download_filename(meta)
    download_url = _resolve_presigned_download_url(store, meta, filename)
    has_raw_file = bool(meta.raw_storage_key) or meta.has_raw_pdf
    visual_assets = [
        {
            "asset_id": a.asset_id,
            "paper_id": meta.paper_id,
            "page_number": a.page_number,
            "kind": a.kind,
            "mime_type": a.mime_type,
            "width": a.width,
            "height": a.height,
            "caption": a.caption,
            "bbox": list(a.bbox or []),
            "markdown_table": a.markdown_table,
            "image_url": f"/api/papers/{meta.paper_id}/visuals/{a.asset_id}",
        }
        for a in (doc.visual_assets or [])
    ]
    return {
        "metadata": meta.model_dump(),
        "filename": filename,
        "content_type": meta.content_type,
        "has_raw_file": has_raw_file,
        "has_raw_pdf": meta.has_raw_pdf,
        "download_url": download_url,
        "pages": [
            {
                "page_number": p.page_number,
                "text": p.text,
                "blocks": [b.model_dump() for b in (p.blocks or [])],
            }
            for p in doc.pages
        ],
        "visual_assets": visual_assets,
        "full_text": doc.full_text,
    }


def build_document_view_payload(store: PaperStore, paper_id: str) -> dict[str, Any] | None:
    """Return full paper metadata, parsed pages/blocks/visuals, and inline view URL (if S3-backed)."""
    doc = store.get(paper_id)
    if doc is None:
        return None
    return _serialize_document_view_payload(store, doc)


def resolve_paper_file_bytes(store: PaperStore, paper_id: str) -> tuple[bytes, str, str] | None:
    """Resolve raw stored document bytes (or parsed text fallback) with media type and filename."""
    doc = store.get(paper_id)
    if doc is None:
        return None
    meta = doc.metadata
    filename = safe_download_filename(meta)
    raw = store.get_raw_bytes(paper_id)
    if raw is not None:
        media_type = meta.content_type or (
            "application/pdf" if meta.has_raw_pdf else "text/plain; charset=utf-8"
        )
        return raw, media_type, filename
    return doc.full_text.encode("utf-8"), "text/plain; charset=utf-8", filename


async def abuild_document_view_payload(store: Any, paper_id: str) -> dict[str, Any] | None:
    """Async variant of build_document_view_payload for async DynamoDBStorage-backed stores."""
    doc = await store.aget(paper_id) if hasattr(store, "aget") else store.get(paper_id)
    if doc is None:
        return None
    return _serialize_document_view_payload(store, doc)


async def aresolve_paper_file_bytes(store: Any, paper_id: str) -> tuple[bytes, str, str] | None:
    """Async variant of resolve_paper_file_bytes for async DynamoDBStorage-backed stores."""
    doc = await store.aget(paper_id) if hasattr(store, "aget") else store.get(paper_id)
    if doc is None:
        return None
    meta = doc.metadata
    filename = safe_download_filename(meta)
    raw = (
        await store.aget_raw_bytes(paper_id)
        if hasattr(store, "aget_raw_bytes")
        else store.get_raw_bytes(paper_id)
    )
    if raw is not None:
        media_type = meta.content_type or (
            "application/pdf" if meta.has_raw_pdf else "text/plain; charset=utf-8"
        )
        return raw, media_type, filename
    return doc.full_text.encode("utf-8"), "text/plain; charset=utf-8", filename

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

    def get_object_bytes(self, s3_key: str) -> bytes:
        """Read arbitrary staged upload bytes from the Papers S3 bucket."""
        obj = self._s3.get_object(Bucket=self._bucket_name, Key=s3_key)
        data = obj["Body"].read()
        return data if isinstance(data, bytes) else bytes(data)

    def delete_object(self, s3_key: str) -> None:
        """Delete a staged object from the Papers S3 bucket."""
        with contextlib.suppress(Exception):
            self._s3.delete_object(Bucket=self._bucket_name, Key=s3_key)

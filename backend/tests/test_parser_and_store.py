"""Tests for PDF/HTML parsing, webpage inspection, open-access lookup, and DynamoDB/Local PaperStore."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pytest
from paper_core.models import PaperAnalysis
from paper_core.parser import (
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
    validate_http_url,
)
from paper_core.store import AwsPaperStore, LocalPaperStore


def _build_minimal_pdf(text: str) -> bytes:
    """Construct a valid single-page PDF containing the given ASCII text (or blank page if empty)."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1") if text else b""
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def test_validate_http_url() -> None:
    assert validate_http_url("https://example.org/paper") == "https://example.org/paper"
    with pytest.raises(ValueError):
        validate_http_url("ftp://example.org/paper.pdf")


def test_parse_real_pdf_and_image_only_pdf_without_ocr() -> None:
    pdf_bytes = _build_minimal_pdf("Attention Is All You Need uses multi-head self-attention.")
    doc = parse_paper_bytes(pdf_bytes, filename="attention.pdf")
    assert doc.metadata.content_type == "application/pdf"
    assert doc.metadata.has_raw_pdf is True
    assert doc.metadata.raw_size_bytes == len(pdf_bytes)
    assert doc.metadata.page_count == 1
    assert doc.pages == []  # No pypdf extraction; raw PDF bytes go directly to Gemini 4 Neon

    # Image-only / scanned PDF also passes straight through without OCR or pypdf
    image_only_pdf = _build_minimal_pdf("")
    img_doc = parse_paper_bytes(image_only_pdf, filename="scanned.pdf")
    assert img_doc.metadata.has_raw_pdf is True
    assert img_doc.metadata.raw_size_bytes == len(image_only_pdf)
    assert img_doc.metadata.page_count == 1
    assert img_doc.pages == []


async def test_inspect_webpage_finds_citation_pdf_and_paywall() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "paywalled" in str(request.url):
            return httpx.Response(
                200,
                content=(
                    b"<html><head><title>Locked Paper</title>"
                    b'<meta name="citation_doi" content="10.1000/test.doi" /></head>'
                    b"<body><p>Subscribe to read or purchase PDF for $39.</p></body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        return httpx.Response(
            200,
            content=(
                b"<html><head><title>Landing Page</title>"
                b'<meta name="citation_pdf_url" content="/files/paper.pdf" /></head>'
                b'<body><a href="/files/paper.pdf">Download PDF</a></body></html>'
            ),
            headers={"content-type": "text/html"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        open_info = await inspect_url_metadata("https://journal.example/abs/1", http_client=client)
        assert open_info["citation_pdf_url"] == "https://journal.example/files/paper.pdf"
        assert open_info["paywall_detected"] is False

        locked_info = await inspect_url_metadata(
            "https://publisher.example/paywalled/1", http_client=client
        )
        assert locked_info["paywall_detected"] is True
        assert locked_info["doi"] == "10.1000/test.doi"


async def test_search_open_access_pdf() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "api.openalex.org" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "title": "Open Paper",
                    "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2401.00001.pdf"},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        hits = await search_open_access_pdf(doi="10.1000/test.doi", http_client=client)
    assert len(hits) == 1
    assert hits[0]["pdf_url"] == "https://arxiv.org/pdf/2401.00001.pdf"


def test_local_paper_store_crud_and_raw_bytes(tmp_path: Path) -> None:
    store = LocalPaperStore(tmp_path)
    pdf_bytes = _build_minimal_pdf("Chunking size affects recall.")
    doc = parse_paper_bytes(pdf_bytes, filename="retrieval.pdf")
    store.save(doc, raw_bytes=pdf_bytes, raw_filename="retrieval.pdf")

    assert store.get_raw_bytes(doc.metadata.paper_id) == pdf_bytes

    updated = store.update_analysis(
        doc.metadata.paper_id,
        PaperAnalysis(
            title="Refined Retrieval Study",
            summary="Examines chunk size tradeoffs.",
            key_findings=["Smaller chunks improve precision."],
            topics=["RAG", "chunking"],
        ),
    )
    assert updated is not None
    assert updated.metadata.status == "processed"
    assert updated.metadata.title == "Refined Retrieval Study"
    assert store.delete(doc.metadata.paper_id) is True
    assert store.get(doc.metadata.paper_id) is None


def test_aws_paper_store_stores_documents_in_s3_and_meta_in_dynamodb() -> None:
    class FakeTable:
        def __init__(self) -> None:
            self.items: dict[tuple[str, str], dict] = {}

        def put_item(self, Item: dict) -> None:
            self.items[(Item["PK"], Item["SK"])] = Item

        def get_item(self, Key: dict) -> dict:
            item = self.items.get((Key["PK"], Key["SK"]))
            return {"Item": item} if item else {}

        def delete_item(self, Key: dict) -> None:
            self.items.pop((Key["PK"], Key["SK"]), None)

        def query(self, **_kwargs) -> dict:
            return {"Items": [v for v in self.items.values() if v.get("GSI1PK") == "PAPERS"]}

    class FakeDdb:
        def __init__(self) -> None:
            self.table = FakeTable()

        def Table(self, _name: str) -> FakeTable:
            return self.table

    class FakeS3:
        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {}

        def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kwargs) -> None:
            self.objects[f"{Bucket}/{Key}"] = Body

        def get_object(self, *, Bucket: str, Key: str) -> dict:
            return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}

        def delete_object(self, *, Bucket: str, Key: str) -> None:
            self.objects.pop(f"{Bucket}/{Key}", None)

    ddb = FakeDdb()
    s3 = FakeS3()
    store = AwsPaperStore(
        table_name="test-table",
        bucket_name="test-bucket",
        dynamodb_resource=ddb,
        s3_client=s3,
    )
    pdf_bytes = _build_minimal_pdf("Stored in S3 bucket with lightweight META in DynamoDB.")
    doc = parse_paper_bytes(pdf_bytes, filename="aws.pdf")
    store.save(doc, raw_bytes=pdf_bytes, raw_filename="aws.pdf")

    pid = doc.metadata.paper_id
    # Raw PDF and parsed document live in S3
    assert f"test-bucket/papers/{pid}/raw/aws.pdf" in s3.objects
    assert f"test-bucket/papers/{pid}/document.json" in s3.objects
    # DynamoDB holds only the lightweight META catalog record
    assert set(ddb.table.items.keys()) == {(f"PAPER#{pid}", "META")}

    loaded = store.get(pid)
    assert loaded is not None
    assert loaded.metadata.raw_storage_key == f"papers/{pid}/raw/aws.pdf"
    assert loaded.metadata.document_storage_key == f"papers/{pid}/document.json"
    assert store.get_raw_bytes(pid) == pdf_bytes
    assert len(store.list_papers()) == 1

    assert store.delete(pid) is True
    assert store.list_papers() == []
    assert s3.objects == {}

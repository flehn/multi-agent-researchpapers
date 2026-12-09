"""Data models for parsed papers, agent-generated analysis, and ingestion results."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field


class PaperPage(BaseModel):
    """Single page (or logical section page for text/HTML) of a parsed paper."""

    page_number: int = Field(..., ge=1)
    text: str


class PaperAnalysis(BaseModel):
    """Structured intelligence produced by the Paper Ingestion Agent (VLM)."""

    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    summary: str = ""
    key_findings: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)


class PaperMetadata(BaseModel):
    """Lightweight paper catalog record stored in DynamoDB (PK=PAPER#<id>, SK=META)."""

    paper_id: str
    title: str
    source_type: Literal["upload", "link"]
    source_ref: str
    content_type: str
    page_count: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    has_raw_pdf: bool = False
    has_raw_image: bool = False
    raw_size_bytes: int = 0
    raw_storage_key: str | None = None
    document_storage_key: str | None = None
    status: Literal["parsed", "processed", "failed"] = "parsed"
    analysis: PaperAnalysis | None = None
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class PaperDocument(BaseModel):
    """Complete paper representation stored in S3 (metadata + full pages)."""

    metadata: PaperMetadata
    pages: list[PaperPage] = Field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"[Page {p.page_number}]\n{p.text}" for p in self.pages if p.text.strip())


class IngestionResult(BaseModel):
    """Structured outcome returned by the unified Paper Ingestion Agent."""

    status: Literal["ingested", "rejected", "paywalled", "failed"]
    paper: PaperMetadata | None = None
    papers: list[PaperMetadata] = Field(default_factory=list)
    resolved_url: str | None = None
    method: str = ""
    message: str = ""

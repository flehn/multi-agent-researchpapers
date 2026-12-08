"""Shared paper parsing and storage primitives."""

from paper_core.models import (
    IngestionResult,
    PaperAnalysis,
    PaperDocument,
    PaperMetadata,
    PaperPage,
)
from paper_core.parser import (
    fetch_and_parse_url,
    inspect_url_metadata,
    parse_paper_bytes,
    search_open_access_pdf,
    validate_http_url,
)
from paper_core.store import AwsPaperStore, LocalPaperStore, PaperStore

__all__ = [
    "AwsPaperStore",
    "IngestionResult",
    "LocalPaperStore",
    "PaperAnalysis",
    "PaperDocument",
    "PaperMetadata",
    "PaperPage",
    "PaperStore",
    "fetch_and_parse_url",
    "inspect_url_metadata",
    "parse_paper_bytes",
    "search_open_access_pdf",
    "validate_http_url",
]

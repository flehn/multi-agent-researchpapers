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
from paper_core.traces import (
    DynamoDBTraceStore,
    ExecutionTraceRecord,
    LocalTraceStore,
    TraceStore,
)

__all__ = [
    "AwsPaperStore",
    "DynamoDBTraceStore",
    "ExecutionTraceRecord",
    "IngestionResult",
    "LocalPaperStore",
    "LocalTraceStore",
    "PaperAnalysis",
    "PaperDocument",
    "PaperMetadata",
    "PaperPage",
    "PaperStore",
    "TraceStore",
    "fetch_and_parse_url",
    "inspect_url_metadata",
    "parse_paper_bytes",
    "search_open_access_pdf",
    "validate_http_url",
]

"""Unit tests for centralized service logging filters and configuration."""

from __future__ import annotations

import logging

from paper_core.logging_config import (
    GeminiAfcWarningFilter,
    PingAccessLogFilter,
    configure_service_logging,
)


def _make_record(logger_name: str, level: int, msg: str) -> logging.LogRecord:
    return logging.LogRecord(
        name=logger_name,
        level=level,
        pathname=__file__,
        lineno=1,
        msg=msg,
        args=(),
        exc_info=None,
    )


def test_ping_access_log_filter_drops_200_ping_and_keeps_others() -> None:
    flt = PingAccessLogFilter()
    assert not flt.filter(
        _make_record("uvicorn.access", logging.INFO, '10.0.0.90:54646 - "GET /ping HTTP/1.1" 200 OK')
    )
    assert flt.filter(
        _make_record("uvicorn.access", logging.INFO, '10.0.0.90:54646 - "GET /ping HTTP/1.1" 503')
    )
    assert flt.filter(
        _make_record(
            "uvicorn.access",
            logging.INFO,
            '10.0.1.247:35358 - "POST /api/invocations/stream HTTP/1.1" 200 OK',
        )
    )


def test_gemini_afc_warning_filter_drops_only_afc_notice() -> None:
    flt = GeminiAfcWarningFilter()
    assert not flt.filter(
        _make_record(
            "google_genai.models",
            logging.WARNING,
            "Tools at indices [0] are not compatible with automatic function calling (AFC). AFC is disabled.",
        )
    )
    assert flt.filter(
        _make_record(
            "google_genai.models",
            logging.WARNING,
            "Rate limit approaching for gemini-4-neon.",
        )
    )


def test_configure_service_logging_is_idempotent() -> None:
    logger1 = configure_service_logging("agent", level="INFO")
    logger2 = configure_service_logging("agent", level="INFO")

    assert logger1 is logger2
    assert logging.getLogger("app").level == logging.INFO
    assert logging.getLogger("paper_core").level == logging.INFO
    assert logging.getLogger("botocore").level == logging.WARNING

    uvicorn_filters = [
        f for f in logging.getLogger("uvicorn.access").filters if isinstance(f, PingAccessLogFilter)
    ]
    genai_filters = [
        f
        for f in logging.getLogger("google_genai.models").filters
        if isinstance(f, GeminiAfcWarningFilter)
    ]
    assert len(uvicorn_filters) == 1
    assert len(genai_filters) == 1

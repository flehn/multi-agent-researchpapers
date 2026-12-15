"""Centralized logging setup for AgentCore Runtime and Edge BFF services.

- Enables structured INFO logging for application modules (`app.*`, `paper_core.*`)
  so CloudWatch Logs and the E2E Trace Timeline capture real runtime lifecycle events.
- Filters out noisy `GET /ping` 200 health-check lines from `uvicorn.access`.
- Suppresses the repetitive benign `google_genai.models` AFC-disabled warning
  when using explicit tool declarations alongside Gemini models.
"""

from __future__ import annotations

import logging
import os
import sys

_NOISY_THIRD_PARTY_LOGGERS = (
    "botocore",
    "boto3",
    "urllib3",
    "httpx",
    "httpx2",
    "httpcore",
    "openai",
)

_AFC_DISABLED_SUBSTRING = "not compatible with automatic function calling (AFC)"


class PingAccessLogFilter(logging.Filter):
    """Drop successful ``GET /ping`` and ``HEAD /ping`` health-check access log lines."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        if "/ping" not in message:
            return True
        is_ping_request = (
            "GET /ping " in message
            or "GET /ping?" in message
            or "HEAD /ping " in message
            or "HEAD /ping?" in message
        )
        # Only suppress healthy 200 /ping responses; keep errors/non-200s.
        return not (is_ping_request and " 200" in message)


class GeminiAfcWarningFilter(logging.Filter):
    """Suppress the benign google-genai AFC-disabled warning on every model turn."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            return True
        return _AFC_DISABLED_SUBSTRING not in message


def _attach_filter_once(target: logging.Logger | logging.Handler, filter_cls: type[logging.Filter]) -> None:
    if not any(isinstance(existing, filter_cls) for existing in target.filters):
        target.addFilter(filter_cls())


def configure_service_logging(service_name: str, level: str | None = None) -> logging.Logger:
    """Configure root, application, uvicorn, and third-party logging idempotently."""
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                f"%(asctime)s %(levelname)s: [{service_name}] %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        root_logger.addHandler(handler)
    root_logger.setLevel(resolved_level)

    for app_logger_name in ("app", "paper_core"):
        logging.getLogger(app_logger_name).setLevel(resolved_level)

    for noisy in _NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)

    uvicorn_access = logging.getLogger("uvicorn.access")
    _attach_filter_once(uvicorn_access, PingAccessLogFilter)
    for handler in uvicorn_access.handlers:
        _attach_filter_once(handler, PingAccessLogFilter)
    _attach_filter_once(logging.getLogger("google_genai.models"), GeminiAfcWarningFilter)

    return logging.getLogger(f"app.{service_name}")

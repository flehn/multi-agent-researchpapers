"""Elsevier ScienceDirect Article Retrieval API client, rate limiter, and XML parser.

Rate limits and headers follow the official Elsevier Developer Portal specification
(https://dev.elsevier.com/api_key_settings.html):
- ScienceDirect Article Retrieval: 50,000 requests / 7 days (unlimited for TDM keys),
  throttling ceiling of 10 requests / second.
- Response headers inspected on every call:
  ``X-RateLimit-Limit``, ``X-RateLimit-Remaining``, ``X-RateLimit-Reset`` (epoch sec),
  and ``X-ELS-Status`` (distinguishing ``QUOTA_EXCEEDED`` from per-second throttling 429s).

Credentials are resolved from environment variables or AWS Secrets Manager via
``paper_core.secrets`` and are ONLY sent in HTTP request headers (``X-ELS-APIKey``,
optional ``X-ELS-Insttoken``) — never placed in URLs, traces, or logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlparse

import boto3
import httpx

from paper_core.models import PaperPage
from paper_core.secrets import PLACEHOLDER_KEY

logger = logging.getLogger("paper_core.elsevier")

ELSEVIER_API_HOST = "api.elsevier.com"
ELSEVIER_ARTICLE_BASE = "https://api.elsevier.com/content/article"
# Conservative per-process pacing (~4 req/s) to stay well below Elsevier's 10 req/s
# throttling limit even when multiple AgentCore sessions / SQS workers run concurrently.
DEFAULT_ELSEVIER_MIN_INTERVAL_SECONDS = 0.25
MAX_ELSEVIER_THROTTLE_RETRIES = 2
_THROTTLE_BACKOFF_SECONDS: tuple[float, ...] = (0.6, 1.5)
_MIN_QUOTA_COOLDOWN_SECONDS = 60.0
_MAX_QUOTA_COOLDOWN_SECONDS = 7.0 * 24.0 * 3600.0
_DEFAULT_QUOTA_COOLDOWN_SECONDS = 3600.0

_ELSEVIER_DOI_PREFIXES: tuple[str, ...] = (
    "10.1016/",
    "10.1053/",
    "10.1067/",
    "10.1078/",
)
_ELSEVIER_WEB_HOSTS: tuple[str, ...] = (
    "sciencedirect.com",
    "elsevier.com",
    "linkinghub.elsevier.com",
    "api.elsevier.com",
)
_SCIENCEDIRECT_PII_RE = re.compile(
    r"(?:sciencedirect\.com/science/article/(?:(?:abs|am|pii)/)*pii/"
    r"|linkinghub\.elsevier\.com/retrieve/pii/"
    r"|api\.elsevier\.com/content/article/pii/)"
    r"([A-Za-z0-9()\-]{10,32})",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ElsevierCredentials:
    api_key: str = ""
    insttoken: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


@dataclass(slots=True)
class ElsevierRateLimitState:
    """In-memory per-process pacing and weekly-quota circuit breaker for api.elsevier.com."""

    min_interval_seconds: float = DEFAULT_ELSEVIER_MIN_INTERVAL_SECONDS
    last_request_monotonic: float = 0.0
    quota_limit: int | None = None
    quota_remaining: int | None = None
    quota_reset_epoch: float | None = None
    quota_blocked_until_epoch: float = 0.0
    last_els_status: str = ""
    _lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def is_quota_exhausted(self, now_epoch: float | None = None) -> bool:
        now = time.time() if now_epoch is None else now_epoch
        return self.quota_blocked_until_epoch > now

    def seconds_until_quota_reset(self, now_epoch: float | None = None) -> int:
        now = time.time() if now_epoch is None else now_epoch
        return max(0, int(self.quota_blocked_until_epoch - now))

    async def wait_for_slot(self) -> None:
        """Pace outgoing requests to api.elsevier.com below Elsevier's 10 req/s ceiling."""
        interval = _configured_min_interval_seconds(self.min_interval_seconds)
        if interval <= 0:
            return
        async with self._get_lock():
            now = time.monotonic()
            elapsed = now - self.last_request_monotonic
            if self.last_request_monotonic > 0 and elapsed < interval:
                await asyncio.sleep(interval - elapsed)
            self.last_request_monotonic = time.monotonic()

    def record_response_headers(
        self,
        *,
        status_code: int,
        headers: httpx.Headers | dict[str, str],
        now_epoch: float | None = None,
    ) -> bool:
        """Update tracked quota state from response headers.

        Returns True when the response indicates weekly quota exhaustion
        (``QUOTA_EXCEEDED`` or ``X-RateLimit-Remaining == 0``).
        """
        now = time.time() if now_epoch is None else now_epoch
        limit = _parse_optional_int(headers.get("X-RateLimit-Limit") or headers.get("x-ratelimit-limit"))
        remaining = _parse_optional_int(
            headers.get("X-RateLimit-Remaining") or headers.get("x-ratelimit-remaining")
        )
        reset_val = _parse_optional_float(
            headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
        )
        els_status = str(
            headers.get("X-ELS-Status") or headers.get("x-els-status") or ""
        ).strip()

        if limit is not None:
            self.quota_limit = limit
        if remaining is not None:
            self.quota_remaining = remaining
        if reset_val is not None:
            self.quota_reset_epoch = reset_val
        if els_status:
            self.last_els_status = els_status

        quota_hit = (
            (status_code == 429 and "QUOTA_EXCEEDED" in els_status.upper())
            or (remaining is not None and remaining <= 0)
        )
        if quota_hit:
            self._trip_quota_breaker(reset_val, now)
        elif status_code == 200 and remaining is not None and remaining > 0:
            self.quota_blocked_until_epoch = 0.0
        return quota_hit

    def _trip_quota_breaker(self, reset_epoch: float | None, now: float) -> None:
        if reset_epoch is not None and reset_epoch > now:
            cooldown = min(
                max(reset_epoch - now, _MIN_QUOTA_COOLDOWN_SECONDS),
                _MAX_QUOTA_COOLDOWN_SECONDS,
            )
            self.quota_blocked_until_epoch = now + cooldown
        else:
            self.quota_blocked_until_epoch = now + _DEFAULT_QUOTA_COOLDOWN_SECONDS

    def snapshot(self) -> dict[str, Any]:
        return {
            "quota_limit": self.quota_limit,
            "quota_remaining": self.quota_remaining,
            "quota_reset_epoch": self.quota_reset_epoch,
            "quota_exhausted": self.is_quota_exhausted(),
            "last_els_status": self.last_els_status,
        }


_rate_limit_state = ElsevierRateLimitState()
_cached_credentials_key: tuple[str, str, str, str] | None = None
_cached_credentials: ElsevierCredentials | None = None


def reset_elsevier_state() -> None:
    """Reset cached credentials and rate-limit state (intended for unit tests)."""
    global _cached_credentials_key, _cached_credentials, _rate_limit_state
    _cached_credentials_key = None
    _cached_credentials = None
    _rate_limit_state = ElsevierRateLimitState()


def get_elsevier_rate_limit_state() -> ElsevierRateLimitState:
    return _rate_limit_state


def _configured_min_interval_seconds(default: float) -> float:
    raw = os.getenv("ELSEVIER_MIN_INTERVAL_SECONDS", "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return max(0.0, min(val, 10.0))
    except ValueError:
        return default


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _clean_secret_val(raw: str | None) -> str:
    val = (raw or "").strip()
    return "" if not val or val == PLACEHOLDER_KEY else val


def resolve_elsevier_credentials(
    *,
    api_key: str = "",
    insttoken: str = "",
    secret_arn: str = "",
    aws_region: str = "",
    secrets_client: Any | None = None,
) -> ElsevierCredentials:
    """Resolve and cache Elsevier API key + optional institutional token.

    Supports either direct env vars (``ELSEVIER_API_KEY``, ``ELSEVIER_INSTTOKEN``)
    or a single AWS Secrets Manager secret (``ELSEVIER_API_KEY_SECRET_ARN``) holding
    either a plaintext API key or JSON such as ``{"api_key": "...", "insttoken": "..."}``.
    """
    global _cached_credentials_key, _cached_credentials

    direct_key = _clean_secret_val(api_key or os.getenv("ELSEVIER_API_KEY", ""))
    direct_inst = _clean_secret_val(insttoken or os.getenv("ELSEVIER_INSTTOKEN", ""))
    resolved_arn = (secret_arn or os.getenv("ELSEVIER_API_KEY_SECRET_ARN", "")).strip()
    resolved_region = (aws_region or os.getenv("AWS_REGION", "us-east-1")).strip() or "us-east-1"

    cache_key = (direct_key, direct_inst, resolved_arn, resolved_region)
    if secrets_client is None and _cached_credentials is not None and _cached_credentials_key == cache_key:
        return _cached_credentials

    final_key = direct_key
    final_inst = direct_inst

    if (not final_key or not final_inst) and resolved_arn:
        try:
            sm = secrets_client or boto3.client("secretsmanager", region_name=resolved_region)
            resp = sm.get_secret_value(SecretId=resolved_arn)
            raw_secret = (resp.get("SecretString") or "").strip()
            if raw_secret.startswith("{"):
                parsed = json.loads(raw_secret)
                if isinstance(parsed, dict):
                    normalized = {
                        str(k).strip().lower(): _clean_secret_val(str(v))
                        for k, v in parsed.items()
                        if v is not None
                    }
                    if not final_key:
                        for k in ("api_key", "elsevier_api_key", "sciencedirect_api_key", "key"):
                            if normalized.get(k):
                                final_key = normalized[k]
                                break
                        if not final_key and len(normalized) == 1:
                            final_key = next(iter(normalized.values()))
                    if not final_inst:
                        for k in ("insttoken", "elsevier_insttoken", "inst_token", "institutional_token"):
                            if normalized.get(k):
                                final_inst = normalized[k]
                                break
            elif not final_key:
                final_key = _clean_secret_val(raw_secret)
        except Exception as exc:
            logger.warning(
                "Failed to resolve Elsevier secret '%s': %s",
                resolved_arn,
                type(exc).__name__,
            )

    creds = ElsevierCredentials(api_key=final_key, insttoken=final_inst)
    if secrets_client is None and creds.configured:
        _cached_credentials_key = cache_key
        _cached_credentials = creds
    return creds


def is_elsevier_configured() -> bool:
    """Return True when an Elsevier API key is available via env or Secrets Manager."""
    if _clean_secret_val(os.getenv("ELSEVIER_API_KEY", "")):
        return True
    if os.getenv("ELSEVIER_API_KEY_SECRET_ARN", "").strip():
        return resolve_elsevier_credentials().configured
    return False


def is_elsevier_api_url(url: str | None) -> bool:
    if not url:
        return False
    return (urlparse(url.strip()).hostname or "").lower() == ELSEVIER_API_HOST


def is_elsevier_host(url: str | None) -> bool:
    if not url:
        return False
    host = (urlparse(url.strip()).hostname or "").lower()
    if not host:
        return False
    return any(host == h or host.endswith(f".{h}") for h in _ELSEVIER_WEB_HOSTS)


def is_elsevier_doi(doi: str | None) -> bool:
    cleaned = (doi or "").strip().lower()
    return any(cleaned.startswith(prefix) for prefix in _ELSEVIER_DOI_PREFIXES)


def extract_sciencedirect_pii(url_or_text: str | None) -> str | None:
    """Extract an Elsevier PII identifier from a ScienceDirect or LinkingHub URL."""
    if not url_or_text:
        return None
    m = _SCIENCEDIRECT_PII_RE.search(url_or_text.strip())
    if not m:
        return None
    return m.group(1).strip(" .;,/")


def build_elsevier_article_url(*, pii: str | None = None, doi: str | None = None) -> str | None:
    """Build a canonical Elsevier Article Retrieval URL (credentials sent only via headers).

    Omits explicit ``?view=FULL`` so Elsevier returns full-text XML for entitled and
    Open Access articles by default (per dev.elsevier.com/tecdoc_text_mining.html)
    without forcing a 403 when non-subscriber keys access OA content.
    """
    cleaned_pii = (pii or "").strip()
    if cleaned_pii:
        return f"{ELSEVIER_ARTICLE_BASE}/pii/{quote(cleaned_pii, safe='')}"
    cleaned_doi = (doi or "").strip()
    if cleaned_doi:
        return f"{ELSEVIER_ARTICLE_BASE}/doi/{quote(cleaned_doi, safe='/')}"
    return None


async def fetch_elsevier_article(
    url: str,
    *,
    http_client: httpx.AsyncClient,
    credentials: ElsevierCredentials | None = None,
    rate_limiter: ElsevierRateLimitState | None = None,
) -> httpx.Response:
    """Fetch an article from ``api.elsevier.com`` with header auth and rate-limit handling.

    Enforces per-process pacing below Elsevier's 10 req/s throttling limit, tracks
    ``X-RateLimit-*`` weekly quota headers, trips a circuit breaker on
    ``QUOTA_EXCEEDED`` without retrying, and performs bounded retries on transient
    per-second throttling 429s.
    """
    limiter = rate_limiter or _rate_limit_state
    if limiter.is_quota_exhausted():
        wait_s = limiter.seconds_until_quota_reset()
        raise ValueError(
            f"ScienceDirect API weekly quota is exhausted (cooldown ~{wait_s}s remaining). "
            "Skipping api.elsevier.com until quota resets."
        )

    creds = credentials or resolve_elsevier_credentials()
    if not creds.configured:
        raise ValueError(
            "ScienceDirect API key is not configured (set ELSEVIER_API_KEY or "
            "ELSEVIER_API_KEY_SECRET_ARN)."
        )

    headers: dict[str, str] = {
        "X-ELS-APIKey": creds.api_key,
        "Accept": "text/xml",
    }
    if creds.insttoken:
        headers["X-ELS-Insttoken"] = creds.insttoken

    response: httpx.Response | None = None
    for attempt in range(MAX_ELSEVIER_THROTTLE_RETRIES + 1):
        await limiter.wait_for_slot()
        response = await http_client.get(url, headers=headers)
        els_status = str(
            response.headers.get("X-ELS-Status") or response.headers.get("x-els-status") or ""
        ).strip()
        quota_hit = limiter.record_response_headers(
            status_code=response.status_code,
            headers=response.headers,
        )
        logger.info(
            "elsevier_article_fetch status=%d els_status=%s remaining=%s limit=%s reset=%s bytes=%d",
            response.status_code,
            els_status or "-",
            limiter.quota_remaining if limiter.quota_remaining is not None else "-",
            limiter.quota_limit if limiter.quota_limit is not None else "-",
            int(limiter.quota_reset_epoch) if limiter.quota_reset_epoch is not None else "-",
            len(response.content),
        )

        if response.status_code == 429:
            if quota_hit:
                raise ValueError(
                    "ScienceDirect API weekly quota exceeded "
                    f"(X-ELS-Status: {els_status or 'QUOTA_EXCEEDED'})."
                )
            if attempt < MAX_ELSEVIER_THROTTLE_RETRIES:
                retry_after = _parse_optional_float(response.headers.get("Retry-After"))
                delay = (
                    min(max(retry_after, 0.2), 5.0)
                    if retry_after is not None
                    else _THROTTLE_BACKOFF_SECONDS[attempt]
                )
                await asyncio.sleep(delay)
                continue
            raise ValueError(
                "ScienceDirect API rate-limited (HTTP 429 throttling after retries; "
                f"X-ELS-Status: {els_status or 'throttled'})."
            )
        break

    assert response is not None
    if response.status_code in {401, 403}:
        els_status = str(response.headers.get("X-ELS-Status") or "").strip()
        detail = f" ({els_status})" if els_status else ""
        raise ValueError(
            f"ScienceDirect API denied access with HTTP {response.status_code}{detail}. "
            "Verify that the Elsevier API key has Article Retrieval entitlement "
            "or an institutional token (X-ELS-Insttoken) for paywalled content."
        )
    if response.status_code == 404:
        raise ValueError("Article not found in ScienceDirect Article Retrieval API (HTTP 404).")
    response.raise_for_status()
    return response


def _xml_local_tag(elem: ET.Element) -> str:
    tag = elem.tag
    if isinstance(tag, str) and "}" in tag:
        return tag.rsplit("}", 1)[-1].lower()
    return str(tag).lower()


def _xml_clean_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    raw = "".join(elem.itertext())
    return re.sub(r"\s+", " ", raw).strip()


def is_elsevier_xml(raw_bytes: bytes, content_type: str | None = None) -> bool:
    """Return True when raw_bytes is an Elsevier ScienceDirect Article Retrieval XML payload."""
    ct = (content_type or "").split(";")[0].strip().lower()
    head = raw_bytes[:2048].lstrip().lower()
    if ct == "text/html" or head.startswith((b"<!doctype html", b"<html")):
        return False
    return any(
        marker in head
        for marker in (
            b"<full-text-retrieval-response",
            b"www.elsevier.com/xml/svapi/article/dtd",
            b"<xocs:doc",
            b"<service-error",
        )
    )


def _format_elsevier_table(table_el: ET.Element) -> str:
    """Render an Elsevier CALS <ce:table> into Markdown."""
    parts: list[str] = []
    label = _xml_clean_text(next((c for c in table_el if _xml_local_tag(c) == "label"), None))
    caption = _xml_clean_text(next((c for c in table_el if _xml_local_tag(c) == "caption"), None))
    header = " ".join(p for p in (label, caption) if p).strip()
    if header:
        parts.append(header)

    rows: list[list[str]] = []
    for elem in table_el.iter():
        if _xml_local_tag(elem) == "row":
            cells = [
                _xml_clean_text(c).replace("|", "/")
                for c in elem
                if _xml_local_tag(c) == "entry"
            ]
            if any(cells):
                rows.append(cells)

    if rows:
        col_count = max(len(r) for r in rows)
        normalized = [r + [""] * (col_count - len(r)) for r in rows]
        md_lines = [
            "| " + " | ".join(normalized[0]) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for row in normalized[1:]:
            md_lines.append("| " + " | ".join(row) + " |")
        parts.append("\n".join(md_lines))
    return "\n".join(parts).strip()


def _append_elsevier_section(node: ET.Element, out: list[str]) -> None:
    """Recursively extract headings, paragraphs, tables, figures, and lists from Elsevier XML."""
    for child in node:
        tag = _xml_local_tag(child)
        if tag in {"section-title", "title"}:
            heading = _xml_clean_text(child)
            if heading:
                out.append(heading)
        elif tag in {"para", "simple-para"}:
            para = _xml_clean_text(child)
            if para:
                out.append(para)
        elif tag in {"section", "sections", "acknowledgment", "appendices"}:
            _append_elsevier_section(child, out)
        elif tag == "table":
            tbl = _format_elsevier_table(child)
            if tbl:
                out.append(tbl)
        elif tag == "figure":
            label = _xml_clean_text(next((c for c in child if _xml_local_tag(c) == "label"), None))
            cap = _xml_clean_text(next((c for c in child if _xml_local_tag(c) == "caption"), None))
            fig_line = " ".join(p for p in (label, cap) if p).strip()
            if fig_line:
                out.append(fig_line)
        elif tag == "list":
            items = [
                f"- {_xml_clean_text(li)}"
                for li in child
                if _xml_local_tag(li) == "list-item" and _xml_clean_text(li)
            ]
            if items:
                out.append("\n".join(items))


def extract_elsevier_xml(
    raw_bytes: bytes,
    *,
    split_pages_fn: Any,
    min_body_chars: int = 1500,
) -> tuple[str | None, list[PaperPage]]:
    """Parse Elsevier ``full-text-retrieval-response`` XML into structured PaperPages.

    Strictly requires full-text body content (at least ``min_body_chars`` characters)
    so abstract-only responses for non-entitled / paywalled ScienceDirect articles
    are rejected cleanly instead of saved as stubs.
    """
    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid Elsevier XML document: {exc}") from exc

    if _xml_local_tag(root) == "service-error":
        code = _xml_clean_text(next((e for e in root.iter() if _xml_local_tag(e) == "statuscode"), None))
        msg = _xml_clean_text(next((e for e in root.iter() if _xml_local_tag(e) == "statustext"), None))
        raise ValueError(f"ScienceDirect API error ({code or 'ERROR'}): {msg or 'request failed'}.")

    coredata = next((e for e in root.iter() if _xml_local_tag(e) == "coredata"), None)
    title: str | None = None
    authors: list[str] = []
    journal = ""
    pub_year = ""
    doi_val = ""
    pii_val = ""
    abstract_text = ""

    if coredata is not None:
        for child in coredata:
            tag = _xml_local_tag(child)
            text = _xml_clean_text(child)
            if not text:
                continue
            if tag == "title" and not title:
                title = text
            elif tag == "creator" and len(authors) < 25:
                if text not in authors:
                    authors.append(text)
            elif tag == "publicationname" and not journal:
                journal = text
            elif tag == "coverdate" and not pub_year:
                m_yr = re.match(r"(\d{4})", text)
                if m_yr:
                    pub_year = m_yr.group(1)
            elif tag == "doi" and not doi_val:
                doi_val = text
            elif tag == "pii" and not pii_val:
                pii_val = text
            elif tag == "description" and not abstract_text:
                abstract_text = text

    orig_el = next((e for e in root.iter() if _xml_local_tag(e) == "originaltext"), None)
    body_blocks: list[str] = []
    if orig_el is not None:
        parent_map = {child: parent for parent in orig_el.iter() for child in parent}

        def _has_sections_ancestor(el: ET.Element) -> bool:
            cur = parent_map.get(el)
            while cur is not None:
                if _xml_local_tag(cur) == "sections":
                    return True
                cur = parent_map.get(cur)
            return False

        top_sections = [
            e
            for e in orig_el.iter()
            if _xml_local_tag(e) == "sections" and not _has_sections_ancestor(e)
        ]
        if top_sections:
            for sec_container in top_sections:
                _append_elsevier_section(sec_container, body_blocks)
        else:
            # Older digitized Elsevier articles expose <xocs:rawtext> instead of <ce:sections>.
            rawtext_el = next((e for e in orig_el.iter() if _xml_local_tag(e) == "rawtext"), None)
            if rawtext_el is not None:
                raw_text = _xml_clean_text(rawtext_el)
                if raw_text:
                    body_blocks.append(raw_text)

    body_text_len = sum(len(b) for b in body_blocks)
    if body_text_len < min_body_chars:
        raise ValueError(
            "ScienceDirect API returned abstract/metadata only (full text is paywalled or "
            "not entitled for this API key)."
        )

    sections: list[str] = []
    header_lines: list[str] = []
    if title:
        header_lines.append(title)
    if authors:
        header_lines.append("Authors: " + ", ".join(authors))
    meta_bits = [
        b
        for b in (
            journal,
            pub_year,
            f"DOI: {doi_val}" if doi_val else "",
            f"PII: {pii_val}" if pii_val else "",
        )
        if b
    ]
    if meta_bits:
        header_lines.append(" | ".join(meta_bits))
    if header_lines:
        sections.append("\n".join(header_lines))

    if abstract_text:
        sections.append("Abstract\n\n" + abstract_text)

    sections.extend(body_blocks)

    if orig_el is not None:
        bib_el = next((e for e in orig_el.iter() if _xml_local_tag(e) == "bibliography"), None)
        if bib_el is not None:
            ref_lines: list[str] = []
            for idx, ref in enumerate(
                (el for el in bib_el.iter() if _xml_local_tag(el) == "bib-reference"),
                start=1,
            ):
                ref_text = _xml_clean_text(ref)
                if ref_text:
                    ref_lines.append(f"[{idx}] {ref_text}")
                if len(ref_lines) >= 250:
                    break
            if ref_lines:
                sections.append("REFERENCES\n\n" + "\n".join(ref_lines))

    full_text = "\n\n".join(sections)
    return title, split_pages_fn(full_text)

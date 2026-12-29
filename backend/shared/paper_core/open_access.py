"""Helpers for finding a paper's DOI by title and the PDF behind an open repository page."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import unicodedata
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_LOOKUP_TIMEOUT_SECONDS = 8.0
_MIN_PREFIX_WORDS = 4
MAX_LANDING_PAGES = 2

# Crossref record types that describe a part of, or a comment on, a paper.
_NON_PAPER_TYPES = frozenset({"component", "peer-review", "grant", "journal", "journal-issue"})

# The Norwegian national archive renders its pages with JavaScript, so its public API is used.
_NVA_WEB_HOST = "nva.sikt.no"
_NVA_API_HOST = "api.nva.unit.no"
_NVA_REGISTRATION_RE = re.compile(r"^/registration/([0-9a-f-]{20,})/?$", re.IGNORECASE)
_NVA_FILELINK_RE = re.compile(r"^/publication/[0-9a-f-]+/filelink/[0-9a-f-]+$", re.IGNORECASE)


def normalize_title(title: str | None) -> str:
    """Lowercase a title and keep only letters and digits, so that punctuation never matters."""
    text = re.sub(r"<[^>]+>", " ", html.unescape(title or ""))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"['’`]", "", text.lower())
    return re.sub(r"[\W_]+", " ", text).strip()


def titles_match(wanted: str | None, found: str | None) -> bool:
    """True for the same title, or when one is the other without its subtitle."""
    ours, theirs = normalize_title(wanted), normalize_title(found)
    if not ours or not theirs:
        return False
    if ours == theirs:
        return True
    shorter, longer = sorted((ours, theirs), key=len)
    return len(shorter.split()) >= _MIN_PREFIX_WORDS and longer.startswith(f"{shorter} ")


def query_matches_title(query: str | None, title: str | None) -> bool:
    """True when a search text plausibly names this title; it may also hold authors or a year."""
    if titles_match(query, title):
        return True
    wanted, found = set(normalize_title(query).split()), set(normalize_title(title).split())
    if not wanted or not found:
        return False
    shared = len(wanted & found)
    title_in_query = shared >= 0.85 * len(found) and shared >= 0.5 * len(wanted)
    query_in_title = len(wanted) >= 3 and shared >= 0.85 * len(wanted)
    return title_in_query or query_in_title


def _authors_agree(wanted_authors: str, surnames: list[str]) -> bool:
    wanted = set(normalize_title(wanted_authors).split())
    known = [normalize_title(name) for name in surnames if name]
    if not wanted or not any(known):
        return True
    return any(name and set(name.split()) <= wanted for name in known)


async def resolve_doi_by_title(
    title: str,
    *,
    authors: str = "",
    http_client: httpx.AsyncClient | None = None,
) -> str:
    """Return the DOI registered for this title, or "" when no record clearly matches."""
    cleaned = title.strip()
    if len(normalize_title(cleaned).split()) < _MIN_PREFIX_WORDS:
        return ""  # Too short to tell one paper from another.
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=_LOOKUP_TIMEOUT_SECONDS,
        headers={"User-Agent": "paper-qa-agent/1.0"},
    )

    async def _crossref() -> list[tuple[str, str, list[str]]]:
        resp = await client.get(
            "https://api.crossref.org/works",
            params={
                "query.bibliographic": cleaned[:300],
                "rows": 5,
                "select": "DOI,title,subtitle,author,type",
            },
        )
        resp.raise_for_status()
        rows = []
        for item in (resp.json().get("message") or {}).get("items") or []:
            if item.get("type") in _NON_PAPER_TYPES:
                continue
            full_title = " ".join([*(item.get("title") or [])[:1], *(item.get("subtitle") or [])[:1]])
            names = [str(a.get("family") or "") for a in item.get("author") or []]
            rows.append((str(item.get("DOI") or ""), full_title, names))
        return rows

    async def _openalex() -> list[tuple[str, str, list[str]]]:
        resp = await client.get(
            "https://api.openalex.org/works",
            params={"filter": f"title.search:{normalize_title(cleaned)[:300]}", "per-page": 5},
        )
        resp.raise_for_status()
        rows = []
        for work in resp.json().get("results") or []:
            names = [
                str((a.get("author") or {}).get("display_name") or "").split(" ")[-1]
                for a in work.get("authorships") or []
            ]
            doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(work.get("doi") or ""))
            rows.append((doi, str(work.get("title") or ""), names))
        return rows

    try:
        for lookup in (_crossref, _openalex):
            try:
                rows = await asyncio.wait_for(lookup(), timeout=_LOOKUP_TIMEOUT_SECONDS)
            except Exception as exc:
                logger.info("doi_title_lookup_failed source=%s err=%s", lookup.__name__, type(exc).__name__)
                continue
            matches = [
                row for row in rows if row[0] and titles_match(cleaned, row[1]) and _authors_agree(authors, row[2])
            ]
            # An equal title beats one that only shares its beginning.
            matches.sort(key=lambda row: normalize_title(row[1]) != normalize_title(cleaned))
            if matches:
                return matches[0][0].lower()
    finally:
        if owns_client:
            await client.aclose()
    return ""


async def resolve_repository_pdf(landing_url: str, *, client: httpx.AsyncClient) -> str:
    """Return the PDF address behind an open repository page, or "" when none is offered."""

    async def _resolve() -> str:
        response = await client.get(landing_url)
        response.raise_for_status()
        final_url = str(response.url)
        content_type = (response.headers.get("content-type") or "").lower()
        if response.content[:1024].lstrip().startswith(b"%PDF"):
            return landing_url
        parsed = urlparse(final_url)
        registration = _NVA_REGISTRATION_RE.match(parsed.path)
        if (parsed.hostname or "").lower() == _NVA_WEB_HOST and registration:
            return await _nva_file_link(registration.group(1), client)
        if "html" not in content_type:
            return ""
        soup = BeautifulSoup(response.content, "html.parser")
        tag = soup.find("meta", attrs={"name": "citation_pdf_url"})
        pdf_url = urljoin(final_url, str(tag.get("content") or "").strip()) if tag else ""
        return pdf_url if pdf_url.startswith(("https://", "http://")) and pdf_url != final_url else ""

    try:
        return await asyncio.wait_for(_resolve(), timeout=_LOOKUP_TIMEOUT_SECONDS)
    except Exception as exc:
        logger.info("repository_pdf_lookup_failed err=%s", type(exc).__name__)
        return ""


async def _nva_file_link(publication_id: str, client: httpx.AsyncClient) -> str:
    base = f"https://{_NVA_API_HOST}/publication/{publication_id}"
    response = await client.get(base, headers={"Accept": "application/json"})
    response.raise_for_status()
    for item in response.json().get("associatedArtifacts") or []:
        if (
            isinstance(item, dict)
            and item.get("type") == "OpenFile"
            and item.get("mimeType") == "application/pdf"
            and item.get("identifier")
        ):
            return f"{base}/filelink/{item['identifier']}"
    return ""


def is_file_link_api(url: str) -> bool:
    """True for an API address that answers with a short-lived download link, not with the file."""
    parsed = urlparse(url)
    return (parsed.hostname or "").lower() == _NVA_API_HOST and bool(_NVA_FILELINK_RE.match(parsed.path))


async def fetch_file_link(url: str, *, client: httpx.AsyncClient) -> httpx.Response:
    """Follow a file-link API answer. The signed link is never stored, logged or put in an error."""
    answer = await client.get(url)
    answer.raise_for_status()
    payload: Any = answer.json()
    signed_url = str(payload.get("id") or "") if isinstance(payload, dict) else ""
    if not signed_url.startswith("https://"):
        raise ValueError("The repository did not return a download link for this file.")
    response = await client.get(signed_url)
    if response.status_code >= 400:
        raise ValueError(f"The repository's file download failed with HTTP {response.status_code}.")
    return response

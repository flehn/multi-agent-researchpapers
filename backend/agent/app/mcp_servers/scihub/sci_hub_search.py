"""Sci-Hub search and download helpers adapted from https://github.com/flehn/sci-hub-mcp-server.

Replaces the defunct 2017 PyPI ``scihub==0.0.1`` hardcoded mirror list with configurable
active mirrors (via ``SCIHUB_MIRRORS``), sensible connect/read timeouts, modern HTML
PDF-link extraction (``<embed>``, ``<iframe>``, ``<object>``, ``<button onclick>``, ``<a>``),
and verified PDF downloads.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger("scihub_mcp.search")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

DEFAULT_SCIHUB_MIRRORS: tuple[str, ...] = (
    "https://sci-hub.ren",
    "https://sci-hub.al",
    "https://sci-hub.ru",
    "https://sci-hub.st",
    "https://sci-hub.su",
    "https://sci-hub.box",
    "https://sci-hub.red",
)

_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/pdf,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "article not found",
    "unfortunately, sci-hub doesn't have",
    "sci-hub doesn't have",
    "sci-hub - search proxy to download article",
    "paper not found",
    "document not found",
    "статья не найдена",
)

_ONCLICK_URL_RE = re.compile(
    r"""(?:location\.href|window\.open)\s*=?\s*\(?\s*['"]([^'"]+)['"]""",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

# Remember the most recently reachable mirror so subsequent lookups hit it first.
_LAST_WORKING_MIRROR: str | None = None


def _normalize_mirror(raw: str) -> str:
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    return cleaned


def get_scihub_mirrors() -> list[str]:
    """Return ordered Sci-Hub mirrors from ``SCIHUB_MIRRORS`` env var or modern defaults."""
    env_raw = os.environ.get("SCIHUB_MIRRORS", "").strip()
    if env_raw:
        mirrors = [_normalize_mirror(part) for part in env_raw.split(",")]
        mirrors = [m for m in mirrors if m]
    else:
        mirrors = list(DEFAULT_SCIHUB_MIRRORS)

    if _LAST_WORKING_MIRROR and _LAST_WORKING_MIRROR in mirrors:
        mirrors.remove(_LAST_WORKING_MIRROR)
        mirrors.insert(0, _LAST_WORKING_MIRROR)
    return mirrors


def _get_timeouts() -> tuple[float, float]:
    raw = os.environ.get("SCIHUB_TIMEOUT", "").strip()
    if raw:
        try:
            read_timeout = max(3.0, min(float(raw), 60.0))
            return (min(6.0, read_timeout), read_timeout)
        except ValueError:
            pass
    return (6.0, 15.0)


def _create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(_BROWSER_HEADERS)
    return session


def _normalize_pdf_url(raw_url: str, base_url: str) -> str:
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return ""
    # Unescape \/ sequences sometimes embedded in onclick handlers
    cleaned = cleaned.replace("\\/", "/")
    cleaned = f"https:{cleaned}" if cleaned.startswith("//") else urljoin(base_url, cleaned)
    # Strip PDF viewer fragment parameters (e.g. #view=FitH&navpanes=0)
    cleaned = cleaned.split("#", 1)[0].strip()
    if not cleaned.startswith(("http://", "https://")):
        return ""
    return cleaned


def extract_pdf_url_from_html(html: str, base_url: str) -> str | None:
    """Extract a direct PDF URL from modern or legacy Sci-Hub HTML pages."""
    soup = BeautifulSoup(html, "html.parser")

    # 1. Modern <embed id="pdf" src="..."> or <embed type="application/pdf" src="...">
    for embed in soup.find_all("embed"):
        src = str(embed.get("src") or "").strip()
        embed_id = str(embed.get("id") or "").lower()
        embed_type = str(embed.get("type") or "").lower()
        if src and (embed_id == "pdf" or "pdf" in embed_type or ".pdf" in src.lower()):
            resolved = _normalize_pdf_url(src, base_url)
            if resolved:
                return resolved

    # 2. Classic <iframe id="pdf" src="..."> or any PDF iframe
    for iframe in soup.find_all("iframe"):
        src = str(iframe.get("src") or "").strip()
        iframe_id = str(iframe.get("id") or "").lower()
        if src and (iframe_id == "pdf" or ".pdf" in src.lower() or "/downloads/" in src.lower()):
            resolved = _normalize_pdf_url(src, base_url)
            if resolved:
                return resolved
    first_iframe = soup.find("iframe", src=True)
    if first_iframe:
        resolved = _normalize_pdf_url(str(first_iframe.get("src") or ""), base_url)
        if resolved:
            return resolved

    # 3. <object data="...pdf...">
    for obj in soup.find_all("object"):
        data = str(obj.get("data") or "").strip()
        obj_type = str(obj.get("type") or "").lower()
        if data and ("pdf" in obj_type or ".pdf" in data.lower()):
            resolved = _normalize_pdf_url(data, base_url)
            if resolved:
                return resolved

    # 4. Save/download button onclick="location.href='...pdf...'"
    for elem in soup.find_all(attrs={"onclick": True}):
        onclick = str(elem.get("onclick") or "")
        match = _ONCLICK_URL_RE.search(onclick)
        if match:
            candidate = match.group(1)
            if ".pdf" in candidate.lower() or "/downloads/" in candidate.lower() or "/tree/" in candidate.lower():
                resolved = _normalize_pdf_url(candidate, base_url)
                if resolved:
                    return resolved

    # 5. Anchor links pointing to a PDF or download endpoint
    for anchor in soup.find_all("a", href=True):
        href = str(anchor.get("href") or "").strip()
        has_download_attr = anchor.has_attr("download")
        href_lower = href.lower()
        if has_download_attr or ".pdf" in href_lower or "/downloads/" in href_lower:
            resolved = _normalize_pdf_url(href, base_url)
            if resolved:
                return resolved

    return None


def _extract_html_metadata(html: str) -> dict[str, str]:
    """Best-effort extraction of title, author, and year from a Sci-Hub page."""
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    author = ""
    year = ""

    meta_title = soup.find("meta", attrs={"name": "citation_title"})
    if meta_title and meta_title.get("content"):
        title = str(meta_title["content"]).strip()
    elif soup.title and soup.title.string:
        raw_title = soup.title.string.strip()
        raw_title = re.sub(r"^Sci-Hub\s*\|\s*", "", raw_title, flags=re.IGNORECASE).strip()
        if raw_title and raw_title.lower() != "sci-hub":
            title = raw_title

    citation_div = soup.find(id="citation")
    citation_text = citation_div.get_text(" ", strip=True) if citation_div else ""
    if citation_text:
        year_match = _YEAR_RE.search(citation_text)
        if year_match:
            year = year_match.group(1)
        if not author:
            # Citation typically starts with author(s) before "(YYYY)"
            before_year = citation_text.split("(", 1)[0].strip(" ,-")
            if before_year and len(before_year) <= 180:
                author = before_year

    return {"title": title, "author": author, "year": year}


def _looks_like_captcha(html: str) -> bool:
    lower = html.lower()
    if "<title>verification - sci-hub</title>" in lower or "just a moment..." in lower:
        return True
    return ("captcha" in lower or "ddos-guard" in lower) and (
        "<form" in lower or 'id="captcha"' in lower or 'name="answer"' in lower
    )


def _looks_like_not_found(html: str) -> bool:
    lower = html.lower()
    return any(marker in lower for marker in _NOT_FOUND_MARKERS)


def _clean_identifier(identifier: str) -> str:
    cleaned = (identifier or "").strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _get_without_redirect_loop(
    sess: requests.Session,
    url: str,
    *,
    timeout: tuple[float, float],
    max_hops: int = 5,
) -> tuple[Any | None, bool]:
    """Follow redirects manually and detect self-redirect loops on hop 1.

    Sci-Hub mirrors such as ``sci-hub.ru`` / ``sci-hub.st`` / ``sci-hub.su`` return
    ``HTTP 302 Location: <same URL>`` for unindexed DOIs, which causes default
    ``requests`` redirect following to loop 30 times before failing.
    Returns ``(response, is_redirect_loop)``.
    """
    current = url
    visited: set[str] = {current.rstrip("/")}
    resp: Any = None
    for _ in range(max_hops + 1):
        resp = sess.get(current, timeout=timeout, verify=False, allow_redirects=False)
        status = int(getattr(resp, "status_code", 0) or 0)
        if status not in (301, 302, 303, 307, 308):
            return resp, False
        headers = getattr(resp, "headers", None) or {}
        location = str(headers.get("Location") or headers.get("location") or "").strip()
        if not location:
            return resp, False
        next_url = urljoin(current, location)
        normalized_next = next_url.rstrip("/")
        if normalized_next in visited:
            return resp, True
        visited.add(normalized_next)
        current = next_url
    return resp, True


def search_paper_by_doi(
    doi: str,
    *,
    session: requests.Session | None = None,
    mirrors: list[str] | None = None,
) -> dict[str, Any]:
    """Search for a paper on active Sci-Hub mirrors using its DOI or URL."""
    global _LAST_WORKING_MIRROR

    cleaned_doi = _clean_identifier(doi)
    if not cleaned_doi:
        return {"doi": doi, "status": "not_found", "error": "Empty DOI provided."}

    owns_session = session is None
    sess = session or _create_session()
    candidate_mirrors = mirrors if mirrors is not None else get_scihub_mirrors()
    timeout = _get_timeouts()

    checked_mirrors: list[str] = []
    live_not_found_mirrors: list[str] = []
    errors: list[str] = []

    try:
        encoded_id = quote(cleaned_doi, safe="/:.-_()")
        for mirror in candidate_mirrors:
            checked_mirrors.append(mirror)
            target_url = f"{mirror}/{encoded_id}"
            try:
                resp, is_redirect_loop = _get_without_redirect_loop(
                    sess, target_url, timeout=timeout
                )
            except Exception as exc:
                err_text = f"{mirror}: {type(exc).__name__}: {exc}"
                logger.info("Sci-Hub mirror failed: %s", err_text)
                errors.append(err_text)
                continue

            if is_redirect_loop:
                live_not_found_mirrors.append(mirror)
                logger.info(
                    "Live Sci-Hub mirror %s returned self-redirect loop for DOI %s (not in archive).",
                    mirror,
                    cleaned_doi,
                )
                return {
                    "doi": cleaned_doi,
                    "status": "not_found",
                    "mirror": mirror,
                    "checked_mirrors": checked_mirrors,
                    "live_not_found_mirrors": live_not_found_mirrors,
                    "error": (
                        f"Paper {cleaned_doi} is not indexed in Sci-Hub's archive "
                        f"(confirmed by redirect loop on live mirror {mirror}). "
                        "Do not retry this same DOI on Sci-Hub."
                    ),
                }

            if resp is None or resp.status_code >= 500 or resp.status_code in (403, 429):
                code = getattr(resp, "status_code", "unknown")
                err_text = f"{mirror}: HTTP {code}"
                logger.info("Sci-Hub mirror unavailable: %s", err_text)
                errors.append(err_text)
                continue

            content_type = (resp.headers.get("Content-Type") or "").lower()
            raw_bytes = resp.content or b""
            if "application/pdf" in content_type or raw_bytes[:1024].lstrip().startswith(b"%PDF"):
                _LAST_WORKING_MIRROR = mirror
                return {
                    "doi": cleaned_doi,
                    "pdf_url": str(resp.url),
                    "mirror": mirror,
                    "status": "success",
                    "title": "",
                    "author": "",
                    "year": "",
                }

            html = resp.text or ""
            pdf_url = extract_pdf_url_from_html(html, str(resp.url))
            if pdf_url:
                _LAST_WORKING_MIRROR = mirror
                meta = _extract_html_metadata(html)
                return {
                    "doi": cleaned_doi,
                    "pdf_url": pdf_url,
                    "mirror": mirror,
                    "status": "success",
                    "title": meta["title"],
                    "author": meta["author"],
                    "year": meta["year"],
                }

            if _looks_like_captcha(html):
                err_text = f"{mirror}: CAPTCHA/verification challenge encountered"
                logger.info("Sci-Hub mirror returned verification/CAPTCHA: %s", mirror)
                errors.append(err_text)
                continue

            if resp.status_code == 404 or _looks_like_not_found(html):
                _LAST_WORKING_MIRROR = mirror
                live_not_found_mirrors.append(mirror)
                logger.info("Live Sci-Hub mirror %s reported DOI %s not found.", mirror, cleaned_doi)
                # Once a live mirror explicitly confirms the paper is not in Sci-Hub's archive,
                # stop immediately instead of timing out across additional mirrors.
                return {
                    "doi": cleaned_doi,
                    "status": "not_found",
                    "mirror": mirror,
                    "checked_mirrors": checked_mirrors,
                    "live_not_found_mirrors": live_not_found_mirrors,
                    "error": (
                        f"Paper {cleaned_doi} is not indexed in Sci-Hub's archive "
                        f"(confirmed by live mirror {mirror}). Do not retry this same DOI on Sci-Hub."
                    ),
                }

            errors.append(f"{mirror}: HTTP {resp.status_code} with no embedded PDF URL found")
    finally:
        if owns_session:
            sess.close()

    detail = "; ".join(errors[-3:]) if errors else "No reachable Sci-Hub mirrors found."
    logger.warning("Sci-Hub DOI search failed for %s across %d mirrors: %s", cleaned_doi, len(checked_mirrors), detail)
    return {
        "doi": cleaned_doi,
        "status": "not_found",
        "checked_mirrors": checked_mirrors,
        "live_not_found_mirrors": live_not_found_mirrors,
        "error": f"Sci-Hub lookup failed across {len(checked_mirrors)} mirror(s): {detail}",
    }


_TITLE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "the",
        "to",
        "via",
        "with",
    }
)


def _normalize_title_tokens(title: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-z0-9]+", (title or "").lower())
        if tok not in _TITLE_STOPWORDS and (len(tok) > 1 or tok.isdigit())
    ]


def _titles_match(query_title: str, candidate_title: str) -> bool:
    """Return True when CrossRef's candidate title genuinely matches the requested title.

    Prevents fuzzy CrossRef title queries from resolving an unindexed preprint (e.g. arXiv)
    to a completely unrelated published paper's DOI.
    """
    q_norm = " ".join(re.findall(r"[a-z0-9]+", (query_title or "").lower()))
    c_norm = " ".join(re.findall(r"[a-z0-9]+", (candidate_title or "").lower()))
    if not q_norm or not c_norm:
        return False
    if q_norm == c_norm:
        return True
    if len(q_norm) >= 12 and (q_norm in c_norm or c_norm in q_norm):
        return True

    q_tokens = set(_normalize_title_tokens(query_title))
    c_tokens = set(_normalize_title_tokens(candidate_title))
    if not q_tokens or not c_tokens:
        return False
    overlap = len(q_tokens & c_tokens)
    min_ratio = overlap / min(len(q_tokens), len(c_tokens))
    jaccard = overlap / len(q_tokens | c_tokens)
    # Require strong bidirectional token agreement (at least 65% overlap with shorter title
    # AND >= 0.55 Jaccard similarity) to reject superficially similar titles.
    return min_ratio >= 0.65 and jaccard >= 0.55


def search_paper_by_title(
    title: str,
    *,
    session: requests.Session | None = None,
    mirrors: list[str] | None = None,
) -> dict[str, Any]:
    """Search for a paper on Sci-Hub by resolving its DOI via CrossRef first."""
    owns_session = session is None
    sess = session or _create_session()
    closest_title = ""
    try:
        response = sess.get(
            "https://api.crossref.org/works",
            params={"query.title": title, "rows": 5},
            timeout=(6.0, 20.0),
        )
        if response.status_code == 200:
            data = response.json()
            items = data.get("message", {}).get("items") or []
            for item in items:
                doi = item.get("DOI")
                titles = item.get("title") or []
                candidate_title = str(titles[0]).strip() if titles else ""
                if candidate_title and not closest_title:
                    closest_title = candidate_title
                if not doi or not _titles_match(title, candidate_title):
                    continue
                result = search_paper_by_doi(doi, session=sess, mirrors=mirrors)
                if result.get("status") == "success" and not result.get("title") and candidate_title:
                    result["title"] = candidate_title
                return result
    except Exception as exc:
        logger.warning("CrossRef title lookup failed for %s: %s", title, exc)
    finally:
        if owns_session:
            sess.close()

    detail = (
        f"CrossRef returned no matching paper for title '{title}' "
        f"(closest candidate was '{closest_title}')."
        if closest_title
        else f"Could not resolve a DOI on CrossRef for title '{title}'."
    )
    return {
        "title": title,
        "status": "not_found",
        "error": detail,
    }


def search_papers_by_keyword(
    keyword: str,
    num_results: int = 10,
    *,
    session: requests.Session | None = None,
    mirrors: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Search CrossRef by keyword and resolve available papers on Sci-Hub."""
    papers: list[dict[str, Any]] = []
    owns_session = session is None
    sess = session or _create_session()
    try:
        response = sess.get(
            "https://api.crossref.org/works",
            params={"query": keyword, "rows": max(1, min(int(num_results), 25))},
            timeout=(6.0, 20.0),
        )
        if response.status_code == 200:
            data = response.json()
            for item in data.get("message", {}).get("items") or []:
                doi = item.get("DOI")
                if doi:
                    result = search_paper_by_doi(doi, session=sess, mirrors=mirrors)
                    if result.get("status") == "success":
                        if not result.get("title"):
                            titles = item.get("title") or []
                            if titles:
                                result["title"] = str(titles[0])
                        papers.append(result)
    except Exception as exc:
        logger.warning("Sci-Hub keyword search failed for %s: %s", keyword, exc)
    finally:
        if owns_session:
            sess.close()

    return papers


def download_paper(
    pdf_url: str,
    output_path: str,
    *,
    session: requests.Session | None = None,
) -> bool:
    """Download a paper PDF from Sci-Hub to ``output_path`` and verify PDF header."""
    cleaned_url = (pdf_url or "").strip().split("#", 1)[0]
    if not cleaned_url.startswith(("http://", "https://")):
        return False

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    owns_session = session is None
    sess = session or _create_session()
    try:
        resp = sess.get(cleaned_url, verify=False, timeout=(10.0, 30.0), allow_redirects=True)
        resp.raise_for_status()
        raw = resp.content or b""
        content_type = (resp.headers.get("Content-Type") or "").lower()

        if not raw[:1024].lstrip().startswith(b"%PDF") and "application/pdf" not in content_type:
            # Handle Sci-Hub HTML viewer wrapper redirecting to the actual PDF URL.
            nested_url = extract_pdf_url_from_html(resp.text or "", str(resp.url))
            if not nested_url or nested_url == cleaned_url:
                return False
            resp2 = sess.get(nested_url, verify=False, timeout=(10.0, 30.0), allow_redirects=True)
            resp2.raise_for_status()
            raw = resp2.content or b""
            content_type = (resp2.headers.get("Content-Type") or "").lower()
            if not raw[:1024].lstrip().startswith(b"%PDF") and "application/pdf" not in content_type:
                return False

        if not raw:
            return False
        target.write_bytes(raw)
        return target.is_file() and target.stat().st_size > 0
    except Exception as exc:
        logger.warning("Sci-Hub PDF download failed for %s: %s", cleaned_url, exc)
        return False
    finally:
        if owns_session:
            sess.close()

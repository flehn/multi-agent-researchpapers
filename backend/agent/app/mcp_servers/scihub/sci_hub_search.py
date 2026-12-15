"""Sci-Hub search and download helpers adapted from https://github.com/flehn/sci-hub-mcp-server."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import requests
import urllib3
from scihub import SciHub

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger("scihub_mcp.search")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def create_scihub_instance() -> SciHub:
    """Create and configure a SciHub client instance."""
    sh = SciHub()
    sh.timeout = 30
    return sh


def search_paper_by_doi(doi: str) -> dict[str, Any]:
    """Search for a paper on Sci-Hub using its DOI."""
    sh = create_scihub_instance()
    try:
        result = sh.fetch(doi)
        if not isinstance(result, dict) or not result.get("url"):
            return {
                "doi": doi,
                "status": "not_found",
                "error": str(result.get("err", "PDF URL not found")) if isinstance(result, dict) else "PDF URL not found",
            }
        return {
            "doi": doi,
            "pdf_url": result["url"],
            "status": "success",
            "title": result.get("title", ""),
            "author": result.get("author", ""),
            "year": result.get("year", ""),
        }
    except Exception as exc:
        logger.warning("Sci-Hub DOI search failed for %s: %s", doi, exc)
        return {
            "doi": doi,
            "status": "not_found",
            "error": str(exc),
        }


def search_paper_by_title(title: str) -> dict[str, Any]:
    """Search for a paper on Sci-Hub by resolving its DOI via CrossRef first."""
    try:
        response = requests.get(
            "https://api.crossref.org/works",
            params={"query.title": title, "rows": 1},
            timeout=20,
        )
        if response.status_code == 200:
            data = response.json()
            items = data.get("message", {}).get("items") or []
            if items:
                doi = items[0].get("DOI")
                if doi:
                    result = search_paper_by_doi(doi)
                    if result.get("status") == "success" and not result.get("title"):
                        titles = items[0].get("title") or []
                        if titles:
                            result["title"] = str(titles[0])
                    return result
    except Exception as exc:
        logger.warning("CrossRef title lookup failed for %s: %s", title, exc)

    return {
        "title": title,
        "status": "not_found",
    }


def search_papers_by_keyword(keyword: str, num_results: int = 10) -> list[dict[str, Any]]:
    """Search CrossRef by keyword and resolve available papers on Sci-Hub."""
    papers: list[dict[str, Any]] = []
    try:
        response = requests.get(
            "https://api.crossref.org/works",
            params={"query": keyword, "rows": max(1, min(int(num_results), 25))},
            timeout=20,
        )
        if response.status_code == 200:
            data = response.json()
            for item in data.get("message", {}).get("items") or []:
                doi = item.get("DOI")
                if doi:
                    result = search_paper_by_doi(doi)
                    if result.get("status") == "success":
                        if not result.get("title"):
                            titles = item.get("title") or []
                            if titles:
                                result["title"] = str(titles[0])
                        papers.append(result)
    except Exception as exc:
        logger.warning("Sci-Hub keyword search failed for %s: %s", keyword, exc)

    return papers


def download_paper(pdf_url: str, output_path: str) -> bool:
    """Download a paper PDF from Sci-Hub to ``output_path``."""
    sh = create_scihub_instance()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        download_fn = getattr(sh, "download", None)
        if callable(download_fn):
            download_fn(pdf_url, str(target))
            return target.is_file() and target.stat().st_size > 0

        # PyPI scihub==0.0.1 exposes fetch() + requests Session rather than download().
        resp = sh.session.get(pdf_url, verify=False, timeout=30)
        resp.raise_for_status()
        raw = resp.content
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if not raw or (not raw[:1024].lstrip().startswith(b"%PDF") and "application/pdf" not in content_type):
            fetched = sh.fetch(pdf_url)
            if isinstance(fetched, dict) and isinstance(fetched.get("pdf"), (bytes, bytearray)):
                raw = bytes(fetched["pdf"])
            else:
                return False
        target.write_bytes(raw)
        return target.is_file() and target.stat().st_size > 0
    except Exception as exc:
        logger.warning("Sci-Hub PDF download failed for %s: %s", pdf_url, exc)
        return False

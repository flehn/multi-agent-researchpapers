"""Sci-Hub MCP Server adapted from https://github.com/flehn/sci-hub-mcp-server.

Exposes fallback paper lookup and PDF download tools via FastMCP over stdio.
All tool descriptions explicitly instruct the model to use these tools only
when other paper search or download tools reported that the paper is behind
a paywall or not accessible.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from app.mcp_servers.scihub.sci_hub_search import (
    download_paper,
    search_paper_by_doi,
    search_paper_by_title,
    search_papers_by_keyword,
)

# Always log to stderr so stdio JSON-RPC framing stays clean.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

mcp = FastMCP("scihub")


@mcp.tool()
async def search_scihub_by_doi(doi: str) -> dict[str, Any]:
    """Search for a paper on Sci-Hub using its DOI (Digital Object Identifier).

    Use this tool ONLY as a fallback when other paper search or download tools
    reported that the paper is behind a paywall or not accessible.

    Args:
        doi: The Digital Object Identifier of the paper (e.g. "10.1038/nature09492").

    Returns:
        Dictionary with title, author, year, pdf_url, status, and optional error.
    """
    logging.info("Searching Sci-Hub for paper with DOI: %s", doi)
    try:
        return await asyncio.to_thread(search_paper_by_doi, doi)
    except Exception as exc:
        return {"error": f"An error occurred while searching by DOI: {exc}"}


@mcp.tool()
async def search_scihub_by_title(title: str) -> dict[str, Any]:
    """Search for a paper on Sci-Hub using its title.

    Use this tool ONLY as a fallback when other paper search or download tools
    reported that the paper is behind a paywall or not accessible.

    Args:
        title: The full or partial title of the academic paper to search for.

    Returns:
        Dictionary with doi, title, author, year, pdf_url, status, and optional error.
    """
    logging.info("Searching Sci-Hub for paper with title: %s", title)
    try:
        return await asyncio.to_thread(search_paper_by_title, title)
    except Exception as exc:
        return {"error": f"An error occurred while searching by title: {exc}"}


@mcp.tool()
async def search_scihub_by_keyword(keyword: str, num_results: int = 10) -> list[dict[str, Any]]:
    """Search for papers on Sci-Hub using a keyword.

    Use this tool ONLY as a fallback when other paper search or download tools
    reported that the paper is behind a paywall or not accessible.

    Args:
        keyword: The keyword or search term to find relevant papers.
        num_results: Maximum number of search results to return (default 10).

    Returns:
        List of dictionaries with doi, title, author, year, pdf_url, and status.
    """
    logging.info("Searching Sci-Hub with keyword: %s (num_results=%s)", keyword, num_results)
    try:
        return await asyncio.to_thread(search_papers_by_keyword, keyword, num_results)
    except Exception as exc:
        return [{"error": f"An error occurred while searching by keyword: {exc}"}]


@mcp.tool()
async def download_scihub_pdf(pdf_url: str, output_path: str) -> str:
    """Download a paper PDF from Sci-Hub to a local output path.

    Use this tool ONLY as a fallback when other paper search or download tools
    reported that the paper is behind a paywall or not accessible.

    Args:
        pdf_url: Direct PDF URL obtained from a Sci-Hub search result's ``pdf_url`` field.
        output_path: Destination file path ending in ``.pdf`` (prefer your Stash workspace directory).

    Returns:
        Status message indicating whether the PDF was downloaded to ``output_path``.
    """
    logging.info("Downloading Sci-Hub PDF from %s to %s", pdf_url, output_path)
    try:
        success = await asyncio.to_thread(download_paper, pdf_url, output_path)
        if success:
            return f"PDF successfully downloaded to {output_path}"
        return f"Failed to download PDF to {output_path}"
    except Exception as exc:
        return f"An error occurred while downloading PDF: {exc}"


@mcp.tool()
async def get_paper_metadata(doi: str) -> dict[str, Any]:
    """Get metadata and PDF availability for a paper on Sci-Hub using its DOI.

    Use this tool ONLY as a fallback when other paper search or download tools
    reported that the paper is behind a paywall or not accessible.

    Args:
        doi: The Digital Object Identifier of the paper (e.g. "10.1038/nature09492").

    Returns:
        Dictionary with doi, title, author, year, pdf_url, and status.
    """
    logging.info("Getting Sci-Hub metadata for paper with DOI: %s", doi)
    try:
        paper_info = await asyncio.to_thread(search_paper_by_doi, doi)
        if paper_info.get("status") == "success":
            return {
                "doi": doi,
                "title": paper_info.get("title", ""),
                "author": paper_info.get("author", ""),
                "year": paper_info.get("year", ""),
                "pdf_url": paper_info.get("pdf_url", ""),
                "mirror": paper_info.get("mirror", ""),
                "status": "success",
            }
        return {
            "doi": doi,
            "status": "not_found",
            "error": paper_info.get("error") or f"Could not find metadata for paper with DOI {doi}",
        }
    except Exception as exc:
        return {"error": f"An error occurred while getting metadata: {exc}"}


if __name__ == "__main__":
    logging.info("Starting Sci-Hub MCP Server")
    mcp.run(transport="stdio")

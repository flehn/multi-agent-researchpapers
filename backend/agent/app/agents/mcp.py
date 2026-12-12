"""Managed Strands MCPClient factory for the openags/paper-search-mcp server."""

from __future__ import annotations

import os
import shlex
import sys
from typing import Any, cast

from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient
from strands.tools.mcp.mcp_client import ToolFilters

from app.config import Settings

# Curated default read-only academic search tools from openags/paper-search-mcp.
# Excludes disk-writing download_* / read_*_paper tools (our agent uses
# download_and_preview_paper -> save_paper into DynamoDBStorage/S3) and Sci-Hub.
DEFAULT_PAPER_SEARCH_ALLOWED_TOOLS: tuple[str, ...] = (
    "search_papers",
    "search_arxiv",
    "search_pubmed",
    "search_biorxiv",
    "search_medrxiv",
    "search_semantic",
    "search_openalex",
    "search_crossref",
    "get_crossref_paper_by_doi",
    "search_europepmc",
    "search_pmc",
    "search_dblp",
    "search_core",
    "search_doaj",
    "search_unpaywall",
    "search_openreview",
    "get_citing_papers",
    "get_referenced_papers",
)

# Always block paywall-bypassing tools regardless of allowlist overrides.
ALWAYS_REJECTED_PAPER_SEARCH_TOOLS: tuple[str, ...] = ("download_scihub",)

# Optional environment variables recognized by openags/paper-search-mcp.
_PASSTHROUGH_ENV_VARS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "SEMANTIC_SCHOLAR_API_KEY",
    "CROSSREF_MAILTO",
    "NCBI_API_KEY",
    "OPENALEX_EMAIL",
    "CORE_API_KEY",
    "DOAJ_API_KEY",
    "UNPAYWALL_EMAIL",
    "PAPER_SEARCH_MCP_UNPAYWALL_EMAIL",
    "EUROPEPMC_EMAIL",
    "WOS_API_KEY",
    "SCOPUS_API_KEY",
)


def _build_stdio_env() -> dict[str, str]:
    """Collect a minimal, safe environment for the stdio paper-search-mcp child process."""
    env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    for key in _PASSTHROUGH_ENV_VARS:
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def build_paper_search_tool_filters(allowed_tools: list[str] | None) -> ToolFilters:
    """Build Strands ToolFilters for paper-search-mcp.

    When ``allowed_tools`` is non-empty and does not contain ``"*"``, only those
    tools are exposed. Paywall-bypassing tools are always rejected.
    """
    filters: ToolFilters = {"rejected": list(ALWAYS_REJECTED_PAPER_SEARCH_TOOLS)}
    if allowed_tools and "*" not in allowed_tools:
        filters["allowed"] = list(allowed_tools)
    return filters


def create_paper_search_mcp_client(settings: Settings) -> MCPClient | None:
    """Create a managed Strands ``MCPClient`` for ``paper-search-mcp`` if enabled.

    Supports:
    - ``stdio`` (default): spawns ``python -m paper_search_mcp.server`` as a local subprocess.
    - ``http``: connects to a remote Streamable HTTP ``paper-search-mcp`` endpoint at
      ``settings.paper_search_mcp_url``.

    Uses ``prefix`` (default ``"paper_search"``) so external tools like
    ``paper_search_search_papers`` never collide with the library's ``search_papers`` tool,
    and ``continue_on_error=True`` so transient MCP startup failures degrade gracefully.
    """
    if not settings.enable_paper_search_mcp:
        return None

    prefix = settings.paper_search_mcp_prefix.strip() or "paper_search"
    tool_filters = build_paper_search_tool_filters(settings.paper_search_mcp_allowed_tools_list)
    startup_timeout = settings.paper_search_mcp_startup_timeout

    if settings.paper_search_mcp_transport == "http":
        url = settings.paper_search_mcp_url.strip()
        if not url:
            return None
        return MCPClient(
            url=url,
            prefix=prefix,
            tool_filters=tool_filters,
            startup_timeout=startup_timeout,
            continue_on_error=True,
            auto_reconnect=True,
            application_name="paper-qa-agent",
        )

    command = settings.paper_search_mcp_command.strip() or sys.executable
    args = shlex.split(settings.paper_search_mcp_args) if settings.paper_search_mcp_args.strip() else [
        "-m",
        "paper_search_mcp.server",
    ]
    params = StdioServerParameters(
        command=command,
        args=args,
        env=_build_stdio_env(),
    )
    return MCPClient(
        cast(Any, lambda: stdio_client(params)),
        prefix=prefix,
        tool_filters=tool_filters,
        startup_timeout=startup_timeout,
        continue_on_error=True,
        application_name="paper-qa-agent",
    )

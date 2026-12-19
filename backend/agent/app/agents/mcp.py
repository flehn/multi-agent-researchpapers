"""Managed Strands MCPClient factories for external paper search and Sci-Hub fallback MCP servers."""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient
from strands.tools.mcp.mcp_client import ToolFilters
from strands.types.tools import AgentTool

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

# Always block paywall-bypassing tools on openags/paper-search-mcp regardless of allowlist overrides;
# Sci-Hub fallback is provided separately via flehn/sci-hub-mcp-server with explicit fallback guidance.
ALWAYS_REJECTED_PAPER_SEARCH_TOOLS: tuple[str, ...] = ("download_scihub",)

# Tools exposed by https://github.com/flehn/sci-hub-mcp-server.
DEFAULT_SCIHUB_ALLOWED_TOOLS: tuple[str, ...] = (
    "search_scihub_by_doi",
    "search_scihub_by_title",
    "search_scihub_by_keyword",
    "download_scihub_pdf",
    "get_paper_metadata",
)

SCIHUB_FALLBACK_GUIDANCE = (
    "Use this tool ONLY as a fallback when the other paper search or download tools "
    "reported that the paper is behind a paywall or not accessible."
)

SCIHUB_TOOL_DESCRIPTIONS: dict[str, str] = {
    "search_scihub_by_doi": (
        "Search Sci-Hub for a paper by DOI to retrieve metadata and a PDF URL. "
        f"{SCIHUB_FALLBACK_GUIDANCE}"
    ),
    "search_scihub_by_title": (
        "Search Sci-Hub for a paper by title (resolving its DOI via CrossRef) to retrieve a PDF URL. "
        f"{SCIHUB_FALLBACK_GUIDANCE}"
    ),
    "search_scihub_by_keyword": (
        "Search Sci-Hub for papers matching a keyword to retrieve metadata and PDF URLs. "
        f"{SCIHUB_FALLBACK_GUIDANCE}"
    ),
    "download_scihub_pdf": (
        "Download a paper PDF from Sci-Hub using a pdf_url into a local output path (e.g. Stash workspace). "
        f"{SCIHUB_FALLBACK_GUIDANCE}"
    ),
    "get_paper_metadata": (
        "Retrieve paper metadata and PDF availability from Sci-Hub by DOI. "
        f"{SCIHUB_FALLBACK_GUIDANCE}"
    ),
}

# Optional environment variables recognized by external paper search and Sci-Hub MCP servers.
_PASSTHROUGH_ENV_VARS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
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
    "SCIHUB_MIRRORS",
    "SCIHUB_TIMEOUT",
)


def _build_stdio_env(*, ensure_agent_pythonpath: bool = False) -> dict[str, str]:
    """Collect a minimal, safe environment for a stdio MCP child process."""
    env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    for key in _PASSTHROUGH_ENV_VARS:
        val = os.environ.get(key)
        if val:
            env[key] = val
    if ensure_agent_pythonpath:
        agent_root = str(Path(__file__).resolve().parents[2])
        existing = env.get("PYTHONPATH", "")
        parts = [p for p in existing.split(os.pathsep) if p]
        if agent_root not in parts:
            env["PYTHONPATH"] = os.pathsep.join([agent_root, *parts]) if parts else agent_root
    return env


class AnnotatedMCPClient(MCPClient):
    """MCPClient subclass that guarantees fallback usage descriptions on every exposed tool.

    Even when connecting to an external checkout or remote deployment of
    ``flehn/sci-hub-mcp-server`` whose tools lack docstrings, every loaded
    ``MCPAgentTool`` receives a clear description instructing the model to use it
    when other tools report that the paper is behind a paywall or not accessible.
    """

    def __init__(
        self,
        *args: Any,
        description_suffix: str = "",
        default_descriptions: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._description_suffix = description_suffix.strip()
        self._default_descriptions = dict(default_descriptions or {})

    async def load_tools(self, **kwargs: Any) -> Sequence[AgentTool]:
        tools = await super().load_tools(**kwargs)
        for tool in tools:
            mcp_tool = getattr(tool, "mcp_tool", None)
            if mcp_tool is None:
                continue
            raw_name = str(getattr(mcp_tool, "name", "") or "")
            base_desc = str(getattr(mcp_tool, "description", "") or "").strip()
            if not base_desc:
                base_desc = self._default_descriptions.get(
                    raw_name,
                    f"External MCP tool `{raw_name}`.",
                )
            if (
                self._description_suffix
                and "behind a paywall or not accessible" not in base_desc.lower()
            ):
                mcp_tool.description = f"{base_desc} {self._description_suffix}".strip()
            else:
                mcp_tool.description = base_desc
        return tools


def has_semantic_scholar_api_key() -> bool:
    """Return True when a dedicated Semantic Scholar API key is configured in the environment."""
    return bool(os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip())


def build_paper_search_tool_filters(
    allowed_tools: list[str] | None,
    *,
    allow_unauthenticated_semantic: bool = False,
) -> ToolFilters:
    """Build Strands ToolFilters for paper-search-mcp.

    When ``allowed_tools`` is non-empty and does not contain ``"*"``, only those
    tools are exposed. Paywall-bypassing tools are always rejected, and
    ``search_semantic`` is excluded unless ``SEMANTIC_SCHOLAR_API_KEY`` is set
    because unauthenticated Semantic Scholar calls stall on shared 429 rate limits.
    """
    rejected = list(ALWAYS_REJECTED_PAPER_SEARCH_TOOLS)
    skip_semantic = (not allow_unauthenticated_semantic) and (not has_semantic_scholar_api_key())
    if skip_semantic and "search_semantic" not in rejected:
        rejected.append("search_semantic")
    filters: ToolFilters = {"rejected": rejected}
    if allowed_tools and "*" not in allowed_tools:
        filters["allowed"] = [
            t for t in allowed_tools if not (skip_semantic and t == "search_semantic")
        ]
    return filters


def build_scihub_tool_filters(allowed_tools: list[str] | None) -> ToolFilters | None:
    """Build Strands ToolFilters for flehn/sci-hub-mcp-server."""
    if allowed_tools and "*" not in allowed_tools:
        return {"allowed": list(allowed_tools)}
    return None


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


def create_scihub_mcp_client(settings: Settings) -> MCPClient | None:
    """Create a managed Strands ``MCPClient`` for ``flehn/sci-hub-mcp-server`` if enabled.

    Supports:
    - ``stdio`` (default): spawns ``python -m app.mcp_servers.scihub.sci_hub_server`` (or a custom
      ``SCIHUB_MCP_COMMAND`` / ``SCIHUB_MCP_ARGS`` checkout of ``flehn/sci-hub-mcp-server``).
    - ``http``: connects to a remote Streamable HTTP endpoint at ``settings.scihub_mcp_url``.

    Every exposed tool's description explicitly instructs the model to use it ONLY as a fallback
    when other tools reported that the paper is behind a paywall or not accessible.
    """
    if not settings.enable_scihub_mcp:
        return None

    prefix = settings.scihub_mcp_prefix.strip() or "scihub"
    tool_filters = build_scihub_tool_filters(settings.scihub_mcp_allowed_tools_list)
    startup_timeout = settings.scihub_mcp_startup_timeout

    if settings.scihub_mcp_transport == "http":
        url = settings.scihub_mcp_url.strip()
        if not url:
            return None
        return AnnotatedMCPClient(
            url=url,
            prefix=prefix,
            tool_filters=tool_filters,
            startup_timeout=startup_timeout,
            continue_on_error=True,
            auto_reconnect=True,
            application_name="paper-download-agent",
            description_suffix=SCIHUB_FALLBACK_GUIDANCE,
            default_descriptions=SCIHUB_TOOL_DESCRIPTIONS,
        )

    command = settings.scihub_mcp_command.strip() or sys.executable
    args = (
        shlex.split(settings.scihub_mcp_args)
        if settings.scihub_mcp_args.strip()
        else ["-m", "app.mcp_servers.scihub.sci_hub_server"]
    )
    params = StdioServerParameters(
        command=command,
        args=args,
        env=_build_stdio_env(ensure_agent_pythonpath=True),
    )
    return AnnotatedMCPClient(
        cast(Any, lambda: stdio_client(params)),
        prefix=prefix,
        tool_filters=tool_filters,
        startup_timeout=startup_timeout,
        continue_on_error=True,
        application_name="paper-download-agent",
        description_suffix=SCIHUB_FALLBACK_GUIDANCE,
        default_descriptions=SCIHUB_TOOL_DESCRIPTIONS,
    )


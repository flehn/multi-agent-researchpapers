"""Managed Strands MCPClient factory for the external paper-search MCP server."""

from __future__ import annotations

import os
import shlex
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient
from strands.tools.mcp.mcp_client import ToolFilters
from strands.types.tools import AgentTool

from app.config import Settings

# -P keeps this script's folder off sys.path, where our modules could shadow library ones.
_PAPER_SEARCH_LAUNCHER = Path(__file__).resolve().parents[1] / "paper_search_server.py"

# Always block paywall-bypassing tools on openags/paper-search-mcp regardless of allowlist overrides.
ALWAYS_REJECTED_PAPER_SEARCH_TOOLS: tuple[str, ...] = ("download_scihub",)

# Optional environment variables recognized by external paper search MCP servers.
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
)


def _build_stdio_env() -> dict[str, str]:
    """Collect a minimal, safe environment for a stdio MCP child process."""
    env: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    for key in _PASSTHROUGH_ENV_VARS:
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def has_semantic_scholar_api_key() -> bool:
    """Return True when a dedicated Semantic Scholar API key is configured in the environment."""
    return bool(os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "").strip())


def has_core_api_key() -> bool:
    """Return True when a CORE API key is configured in the environment."""
    return bool(os.environ.get("CORE_API_KEY", "").strip())


def has_unpaywall_email() -> bool:
    """Return True when an Unpaywall contact email is configured in the environment."""
    return bool(
        os.environ.get("UNPAYWALL_EMAIL", "").strip()
        or os.environ.get("PAPER_SEARCH_MCP_UNPAYWALL_EMAIL", "").strip()
    )


def paper_search_tool_disabled_reason(tool_name: str) -> str:
    """Return a human-readable reason if a paper-search-mcp tool lacks required credentials."""
    if tool_name == "search_semantic" and not has_semantic_scholar_api_key():
        return "Requires SEMANTIC_SCHOLAR_API_KEY"
    if tool_name == "search_core" and not has_core_api_key():
        return "Requires CORE_API_KEY"
    if tool_name == "search_unpaywall" and not has_unpaywall_email():
        return "Requires UNPAYWALL_EMAIL"
    return ""


def build_paper_search_tool_filters(
    allowed_tools: list[str] | None,
    *,
    allow_unauthenticated_semantic: bool = False,
) -> ToolFilters:
    """Build Strands ToolFilters for paper-search-mcp.

    When ``allowed_tools`` is non-empty and does not contain ``"*"``, only those
    tools are exposed. Paywall-bypassing tools are always rejected, and
    credential-gated tools (``search_semantic``, ``search_core``, ``search_unpaywall``)
    are excluded unless their required env vars are configured so agents never stall
    on 429 rate-limit loops or empty no-key responses.
    """
    rejected = list(ALWAYS_REJECTED_PAPER_SEARCH_TOOLS)
    gated_excluded: set[str] = set()
    if (not allow_unauthenticated_semantic) and (not has_semantic_scholar_api_key()):
        gated_excluded.add("search_semantic")
    if not has_core_api_key():
        gated_excluded.add("search_core")
    if not has_unpaywall_email():
        gated_excluded.add("search_unpaywall")

    for name in sorted(gated_excluded):
        if name not in rejected:
            rejected.append(name)

    filters: ToolFilters = {"rejected": rejected}
    if allowed_tools and "*" not in allowed_tools:
        filters["allowed"] = [t for t in allowed_tools if t not in gated_excluded]
    return filters


class SingleStartMCPClient(MCPClient):
    """``MCPClient`` whose concurrent ``load_tools`` calls share one server start.

    The base class raises when a second caller starts it during startup, and with
    ``continue_on_error`` that marks a healthy server as failed.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._load_lock = threading.Lock()

    async def load_tools(self, **kwargs: Any) -> Sequence[AgentTool]:
        # The base method blocks its thread and never yields, so a thread lock can't deadlock here.
        with self._load_lock:
            return await super().load_tools(**kwargs)


def create_paper_search_mcp_client(settings: Settings) -> MCPClient | None:
    """Create a managed Strands ``MCPClient`` for ``paper-search-mcp`` if enabled.

    Supports:
    - ``stdio`` (default): spawns ``app/paper_search_server.py`` as a local subprocess.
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
        return SingleStartMCPClient(
            url=url,
            prefix=prefix,
            tool_filters=tool_filters,
            startup_timeout=startup_timeout,
            continue_on_error=True,
            auto_reconnect=True,
            application_name="paper-qa-agent",
        )

    command = settings.paper_search_mcp_command.strip() or sys.executable
    args = (
        shlex.split(settings.paper_search_mcp_args)
        if settings.paper_search_mcp_args.strip()
        else ["-P", str(_PAPER_SEARCH_LAUNCHER)]
    )
    params = StdioServerParameters(
        command=command,
        args=args,
        env=_build_stdio_env(),
    )
    return SingleStartMCPClient(
        cast(Any, lambda: stdio_client(params)),
        prefix=prefix,
        tool_filters=tool_filters,
        startup_timeout=startup_timeout,
        continue_on_error=True,
        application_name="paper-qa-agent",
    )


"""When and how the Main Agent connects the external paper-search MCP server.

The stdio server lists its tools at once, but needs up to 14 s to load in a new AgentCore session.
The first search waits for whatever is left of that, so:

- a "library only" routing decision never waits for it;
- fact challenges and academic searches start it in the background while the router runs;
- ``connect_paper_search`` lets the model connect it mid-answer if "library only" was wrong.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from strands import ToolContext, tool
from strands.tools.mcp import MCPClient

from app.agents.tool_names import CONNECT_PAPER_SEARCH_TOOL
from app.loop.working_memory import SharedWorkingMemory, get_or_create_working_memory

logger = logging.getLogger("app.mcp_connect")


async def warm_up_paper_search(client: MCPClient) -> None:
    """Start the MCP server and cache its tool list without blocking the event loop."""
    try:
        # load_tools blocks while the server starts, so it needs its own thread and loop.
        await asyncio.to_thread(lambda: asyncio.run(client.load_tools()))
    except Exception as exc:
        logger.warning("Paper-search MCP warm-up failed (%s: %s)", type(exc).__name__, exc)


def record_mcp_connected(
    wm: SharedWorkingMemory,
    *,
    tool_count: int,
    started_at: float,
    trigger: str,
) -> None:
    """Record how long the answer waited for the external search tools."""
    wm.record_trace(
        "paper_agent",
        "middleware",
        "McpToolsConnected",
        servers=["paper_search_mcp"],
        latency_ms=round((time.perf_counter() - started_at) * 1000, 1),
        tool_count=tool_count,
        trigger=trigger,
    )


def count_paper_search_tools(agent: Any, prefix: str) -> int:
    """Count the external search tools registered on an agent (0 if the server is down)."""
    registry = getattr(getattr(agent, "tool_registry", None), "registry", None) or {}
    return sum(1 for name in registry if name.startswith(prefix))


def build_connect_paper_search_tool(client: MCPClient, *, prefix: str) -> Any:
    """Build the on-demand fallback for turns that were routed "library only"."""
    lock = asyncio.Lock()

    @tool(name=CONNECT_PAPER_SEARCH_TOOL, context=True)
    async def connect_paper_search(tool_context: ToolContext) -> dict[str, Any]:
        """Connect the external academic search tools (arXiv, PubMed, OpenAlex, Crossref, ...).

        They are not connected yet because this question looked answerable from the paper
        library. Call this only if the library does not contain the answer or the user wants
        papers from outside it. Afterwards the `paper_search_*` tools are available from your
        next step on.
        """
        agent = tool_context.agent
        async with lock:
            if not count_paper_search_tools(agent, prefix):
                started_at = time.perf_counter()
                try:
                    await asyncio.to_thread(agent.tool_registry.process_tools, [client])
                except Exception as exc:
                    logger.warning(
                        "On-demand paper-search MCP connection failed (%s: %s)",
                        type(exc).__name__,
                        exc,
                    )
                record_mcp_connected(
                    get_or_create_working_memory(tool_context.invocation_state),
                    tool_count=count_paper_search_tools(agent, prefix),
                    started_at=started_at,
                    trigger="on_demand",
                )
            names = sorted(n for n in agent.tool_registry.registry if n.startswith(prefix))
        if not names:
            return {
                "status": "error",
                "content": [
                    {
                        "text": "External academic search is unavailable right now. Answer from the "
                        "library and say that external databases could not be searched."
                    }
                ],
            }
        return {
            "status": "success",
            "content": [{"text": "Connected. Tools available now: " + ", ".join(names)}],
        }

    return connect_paper_search

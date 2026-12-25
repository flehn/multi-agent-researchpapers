"""Central registry of agent tool names and a collision guard.

Strands resolves tools by name, so two tools with the same name silently shadow each
other or fail at registration time. Several integrations ship generic names:

- Strands Stash (``StrandsStash``) registers ``search``, ``status``, ``save_note`` and
  ``<SOURCE>__<TOOL>`` MCP tools.
- Strands ``MemoryManager`` registers ``search_memory`` / ``add_memory`` by default.

Our tools therefore use domain-specific names (``search_papers``, ``read_paper``) and the
paper ``MemoryManager`` has its built-in search tool disabled. ``assert_unique_tool_names``
is called on every agent build to fail fast if a future integration introduces a clash.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

SEARCH_PAPERS_TOOL = "search_papers"
SEARCH_FACTS_TOOL = "search_facts"
READ_PAPER_TOOL = "read_paper"
NOTE_PAPER_TOOL = "note_paper"
GET_LIBRARY_OVERVIEW_TOOL = "get_library_overview"
SEARCH_WEB_TOOL = "search_web"
SUBMIT_FACT_CHALLENGE_TOOL = "submit_fact_challenge"
# Must not start with the MCP prefix (`paper_search_`), which marks real external searches.
CONNECT_PAPER_SEARCH_TOOL = "connect_paper_search"
COMPACT_CONTEXT_TOOL = "compact_context"
READ_CONTEXT_STATE_TOOL = "read_context_state"

# Names owned by third-party integrations that our own tools must never use.
STASH_TOOL_NAMES = frozenset({"search", "status", "save_note"})
MEMORY_MANAGER_DEFAULT_TOOL_NAMES = frozenset({"search_memory", "add_memory"})
RESERVED_EXTERNAL_TOOL_NAMES = STASH_TOOL_NAMES | MEMORY_MANAGER_DEFAULT_TOOL_NAMES


def tool_name_of(tool_obj: Any) -> str | None:
    """Best-effort extraction of a Strands tool's registered name."""
    name = getattr(tool_obj, "tool_name", None)
    if isinstance(name, str) and name:
        return name
    spec = getattr(tool_obj, "tool_spec", None)
    if isinstance(spec, dict) and isinstance(spec.get("name"), str):
        return str(spec["name"])
    fn_name = getattr(tool_obj, "__name__", None)
    return fn_name if isinstance(fn_name, str) else None


def assert_unique_tool_names(
    tools: Iterable[Any],
    *,
    external_tools: Iterable[Any] = (),
) -> list[str]:
    """Raise ``ValueError`` on duplicate tool names or first-party use of reserved names.

    Args:
        tools: First-party tools (ours). They may not use reserved external names.
        external_tools: Tools contributed by plugins/managers (e.g. MemoryManager, Stash).

    Returns:
        All registered tool names, in order.
    """
    own = [n for n in (tool_name_of(t) for t in tools) if n]
    external = [n for n in (tool_name_of(t) for t in external_tools) if n]

    reserved_hits = sorted(set(own) & RESERVED_EXTERNAL_TOOL_NAMES)
    if reserved_hits:
        raise ValueError(
            "First-party tools must not use names reserved by Strands Stash / MemoryManager: "
            + ", ".join(reserved_hits)
        )
    names = own + external
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError("Duplicate agent tool names would shadow each other: " + ", ".join(duplicates))
    return names

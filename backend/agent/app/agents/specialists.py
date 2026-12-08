"""Specialist subagent for direct agentic paper reading."""

from __future__ import annotations

from app.agents.registry import SubagentBuildContext, SubagentRegistry, SubagentSpec
from app.agents.tools import build_catalog_tools, build_paper_reader_tools
from app.loop.working_memory import read_working_memory, write_working_memory


def build_paper_reader_agent_spec() -> SubagentSpec:
    """Specialist answering questions by inspecting paper overviews, grepping, and reading pages."""

    def _tools(ctx: SubagentBuildContext) -> list:
        return [
            *build_catalog_tools(ctx.paper_store, allowed_paper_ids=ctx.paper_ids),
            *build_paper_reader_tools(ctx.paper_store, allowed_paper_ids=ctx.paper_ids),
            read_working_memory,
            write_working_memory,
        ]

    return SubagentSpec(
        name="paper_reader_agent",
        description=(
            "Answers questions about stored papers by inspecting paper overviews, searching exact "
            "text with grep, and reading full pages directly from S3."
        ),
        routing_hint="Inspect paper overviews, grep exact terms, and read pages directly.",
        system_prompt=(
            "You are the Paper Reader Specialist.\n"
            "1. Call `list_papers` to see available papers and their summaries.\n"
            "2. Use `get_paper_overview` or `grep_paper` to locate relevant sections/pages.\n"
            "3. Use `read_paper_pages` to read the full text of the relevant pages directly.\n"
            "Ground every claim in the pages you read, cite [Paper Title, p. X], and state if "
            "information is missing from the papers."
        ),
        tools_builder=_tools,
    )


def create_default_registry() -> SubagentRegistry:
    registry = SubagentRegistry()
    registry.register(build_paper_reader_agent_spec())
    return registry

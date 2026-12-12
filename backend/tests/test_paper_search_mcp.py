"""Tests for openags/paper-search-mcp Strands MCPClient integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.agents.mcp import (
    ALWAYS_REJECTED_PAPER_SEARCH_TOOLS,
    build_paper_search_tool_filters,
    create_paper_search_mcp_client,
)
from app.agents.orchestrator import AgentSystemFactory
from app.agents.tool_names import SEARCH_PAPERS_TOOL, assert_unique_tool_names
from app.config import Settings
from conftest import StubModelFactory
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from strands.tools.mcp import MCPClient


def test_settings_public_config_reports_paper_search_mcp() -> None:
    cfg = Settings()
    assert cfg.enable_paper_search_mcp is True
    assert cfg.paper_search_mcp_transport == "stdio"
    assert cfg.paper_search_mcp_prefix == "paper_search"
    public = cfg.public_config()["model_and_agent"]
    assert "openags/paper-search-mcp (stdio" in str(public["paper_search_mcp"])

    disabled_cfg = Settings(enable_paper_search_mcp=False)
    assert disabled_cfg.public_config()["model_and_agent"]["paper_search_mcp"] == "disabled"

    http_missing_url = Settings(paper_search_mcp_transport="http", paper_search_mcp_url="")
    assert http_missing_url.public_config()["model_and_agent"]["paper_search_mcp"] == "disabled"

    http_cfg = Settings(
        paper_search_mcp_transport="http",
        paper_search_mcp_url="http://127.0.0.1:8000/mcp",
    )
    assert "openags/paper-search-mcp (http" in str(
        http_cfg.public_config()["model_and_agent"]["paper_search_mcp"]
    )


def test_tool_filters_curate_and_always_reject_scihub() -> None:
    default_filters = build_paper_search_tool_filters(["search_papers", "search_arxiv"])
    assert default_filters["allowed"] == ["search_papers", "search_arxiv"]
    for blocked in ALWAYS_REJECTED_PAPER_SEARCH_TOOLS:
        assert blocked in default_filters["rejected"]

    wildcard_filters = build_paper_search_tool_filters(["*"])
    assert "allowed" not in wildcard_filters
    assert "download_scihub" in wildcard_filters["rejected"]


def test_create_paper_search_mcp_client_modes() -> None:
    assert create_paper_search_mcp_client(Settings(enable_paper_search_mcp=False)) is None
    assert (
        create_paper_search_mcp_client(
            Settings(paper_search_mcp_transport="http", paper_search_mcp_url="")
        )
        is None
    )

    stdio_client_obj = create_paper_search_mcp_client(Settings())
    assert isinstance(stdio_client_obj, MCPClient)

    http_client_obj = create_paper_search_mcp_client(
        Settings(
            paper_search_mcp_transport="http",
            paper_search_mcp_url="http://127.0.0.1:8000/mcp",
        )
    )
    assert isinstance(http_client_obj, MCPClient)


def test_live_stdio_paper_search_mcp_lists_prefixed_filtered_tools() -> None:
    cfg = Settings()
    client = create_paper_search_mcp_client(cfg)
    assert client is not None

    with client:
        tools = client.list_tools_sync()
        names = {t.tool_name for t in tools}

    # Prefixed academic search tools are exposed
    assert "paper_search_search_papers" in names
    assert "paper_search_search_arxiv" in names
    assert "paper_search_search_pubmed" in names
    assert "paper_search_search_semantic" in names
    assert "paper_search_search_openalex" in names
    assert "paper_search_search_crossref" in names
    assert "paper_search_get_crossref_paper_by_doi" in names

    # No collision with our first-party library `search_papers` tool
    assert SEARCH_PAPERS_TOOL not in names
    # Disk-writing downloads and Sci-Hub are filtered out by default
    assert "paper_search_download_scihub" not in names
    assert "paper_search_download_arxiv" not in names
    assert not any(n.startswith("paper_search_download_") for n in names)


async def test_agent_system_factory_attaches_paper_search_mcp_to_agent(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(str(tmp_path), dimensions=64)
    seen_tool_names: list[str] = []

    def responder(_messages: Any, specs: list[Any], _system_prompt: str) -> dict[str, Any]:
        seen_tool_names.extend(str(spec.get("name") or "") for spec in specs)
        return {"text": "Found papers."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=True,
    )
    factory = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
    )

    qa_tools = factory._build_qa_tools(paper_ids=None, http_client=None, active_sandbox=None)
    assert any(isinstance(t, MCPClient) for t in qa_tools)
    # Tool name collision guard passes cleanly
    assert_unique_tool_names(qa_tools)

    out = await factory.invoke(
        "Find recent papers on transformer quantization on arXiv",
        user_id="test-user",
        session_id="test-session",
    )
    assert out.answer == "Found papers."
    assert SEARCH_PAPERS_TOOL in seen_tool_names
    assert "paper_search_search_papers" in seen_tool_names
    assert "paper_search_search_arxiv" in seen_tool_names

    # Explicit disable removes the MCP client from tools
    disabled_factory = AgentSystemFactory(
        Settings(enable_paper_search_mcp=False),
        paper_store=store,
        model_factory=StubModelFactory(cfg),
    )
    disabled_tools = disabled_factory._build_qa_tools(
        paper_ids=None, http_client=None, active_sandbox=None
    )
    assert not any(isinstance(t, MCPClient) for t in disabled_tools)

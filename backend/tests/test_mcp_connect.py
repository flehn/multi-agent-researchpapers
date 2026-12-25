"""When the Main Agent waits for, prewarms or connects the paper-search MCP server (all fakes)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import app.agents.mcp as mcp_module
import pytest
from app.agents.decisions import GeminiDecisionService, InputSafetyDecision, QueryRoutingDecision
from app.agents.mcp import SingleStartMCPClient
from app.agents.orchestrator import AgentSystemFactory, _should_attach_paper_search_mcp
from app.agents.tool_names import CONNECT_PAPER_SEARCH_TOOL, assert_unique_tool_names
from app.config import Settings
from conftest import StubModelFactory
from mcp import StdioServerParameters, stdio_client
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from strands import tool
from strands.tools.mcp import MCPClient
from strands.tools.tool_provider import ToolProvider

EXTERNAL_TOOL = "paper_search_search_arxiv"


class FakeMcpServer(ToolProvider):
    """In-memory stand-in for the MCP client; ``fail`` mimics ``continue_on_error``."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.load_calls = 0
        self.load_started = threading.Event()
        self.searches: list[str] = []

        @tool(name=EXTERNAL_TOOL)
        def search_arxiv(query: str) -> str:
            """Search arXiv."""
            self.searches.append(query)
            return "Found: External Paper (2025)"

        self._tools = [search_arxiv]

    async def load_tools(self, **_kwargs: Any) -> Sequence[Any]:
        self.load_calls += 1
        self.load_started.set()
        return [] if self.fail else self._tools

    def add_consumer(self, consumer_id: Any, **_kwargs: Any) -> None: ...

    def remove_consumer(self, consumer_id: Any, **_kwargs: Any) -> None: ...


class FakeRouter:
    def __init__(self, decision: QueryRoutingDecision, server: FakeMcpServer) -> None:
        self.decision = decision
        self.server = server
        self.server_started_during_routing = False

    async def route_and_select_papers(self, **_kwargs: Any) -> QueryRoutingDecision:
        self.server_started_during_routing = await asyncio.to_thread(
            self.server.load_started.wait, 0.3
        )
        return self.decision

    async def screen_model_input(self, **_kwargs: Any) -> InputSafetyDecision:
        return InputSafetyDecision(
            verdict="allow",
            prompt_injection_prob=0.0,
            prompt_injection_confidence=1.0,
            is_prompt_injection=False,
            harmful_behavior_prob=0.0,
            harmful_behavior_confidence=1.0,
            is_harmful_behavior=False,
        )


LIBRARY_ONLY = QueryRoutingDecision(
    needs_external_search=False,
    needs_external_search_prob=0.08,
    needs_skills=True,
    selected_skills=["paper-ingestion"],
)
EXTERNAL = QueryRoutingDecision(needs_external_search=True, needs_external_search_prob=0.99)


async def _ask(
    tmp_path: Path,
    prompt: str,
    *,
    decision: QueryRoutingDecision,
    server: FakeMcpServer,
    steps: list[dict[str, Any]],
    stream: bool,
    **kwargs: Any,
) -> tuple[str, list[dict[str, Any]], list[set[str]], FakeRouter]:
    """Run one question; return the answer, trace, tool names offered per model call, and router."""
    offered: list[set[str]] = []

    def responder(_messages: Any, specs: list[Any], _system: str) -> dict[str, Any]:
        offered.append({str(s["name"]) for s in specs})
        return steps[min(len(offered), len(steps)) - 1]

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_answer_sufficiency_check=False,
        enable_goal_completion_check=False,
    )
    router = FakeRouter(decision, server)
    system = AgentSystemFactory(
        cfg,
        paper_store=create_local_dynamodb_paper_store(tmp_path, dimensions=64),
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        decision_service=router,  # type: ignore[arg-type]
        paper_search_mcp_client=server,  # type: ignore[arg-type]
    )
    if stream:
        done: dict[str, Any] = {}
        async for event in system.invoke_stream(prompt, user_id="u1", session_id="s1", **kwargs):
            if event.get("type") == "done":
                done = event
        answer, trace = str(done["response"]), done["loop_trace"]
    else:
        out = await system.invoke(prompt, user_id="u1", session_id="s1", **kwargs)
        answer, trace = out.answer, [e.to_dict() for e in out.loop_trace]
    await system.drain_background_tasks(timeout=5)
    return answer, trace, offered, router


def _connected(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e["details"] for e in trace if e["event_name"] == "McpToolsConnected"]


both_paths = pytest.mark.parametrize("stream", [False, True], ids=["invoke", "invoke_stream"])


@both_paths
@pytest.mark.asyncio
async def test_library_only_never_starts_the_server(tmp_path: Path, stream: bool) -> None:
    """Regression for trace a73a8d88: a selected skill overrode the router and cost 4.9 s."""
    server = FakeMcpServer()
    answer, trace, offered, _ = await _ask(
        tmp_path,
        "What limits how many items the model can hold?",
        decision=LIBRARY_ONLY,
        server=server,
        steps=[{"text": "From the library."}],
        stream=stream,
    )
    assert "From the library." in answer
    assert server.load_calls == 0
    assert _connected(trace) == []
    assert EXTERNAL_TOOL not in offered[0]
    assert CONNECT_PAPER_SEARCH_TOOL in offered[0]


@both_paths
@pytest.mark.asyncio
async def test_wrong_library_only_decision_can_connect_mid_answer(
    tmp_path: Path, stream: bool
) -> None:
    server = FakeMcpServer()
    answer, trace, offered, _ = await _ask(
        tmp_path,
        "What limits working memory?",
        decision=LIBRARY_ONLY,
        server=server,
        steps=[
            {"tool_calls": [{"name": CONNECT_PAPER_SEARCH_TOOL, "input": {}}]},
            {"tool_calls": [{"name": EXTERNAL_TOOL, "input": {"query": "working memory"}}]},
            {"text": "An external paper answers this."},
        ],
        stream=stream,
    )
    assert "An external paper answers this." in answer
    assert EXTERNAL_TOOL in offered[1]
    assert server.searches == ["working memory"]
    connected = _connected(trace)
    assert [(c["trigger"], c["tool_count"]) for c in connected] == [("on_demand", 1)]


@both_paths
@pytest.mark.asyncio
async def test_answer_survives_when_the_server_is_down(tmp_path: Path, stream: bool) -> None:
    answer, trace, offered, _ = await _ask(
        tmp_path,
        "What limits working memory?",
        decision=LIBRARY_ONLY,
        server=FakeMcpServer(fail=True),
        steps=[
            {"tool_calls": [{"name": CONNECT_PAPER_SEARCH_TOOL, "input": {}}]},
            {"text": "The library has no answer; external search is unavailable."},
        ],
        stream=stream,
    )
    assert "external search is unavailable" in answer
    assert EXTERNAL_TOOL not in offered[1]
    assert _connected(trace)[0]["tool_count"] == 0


@both_paths
@pytest.mark.asyncio
async def test_fact_challenge_starts_the_server_during_routing(
    tmp_path: Path, stream: bool
) -> None:
    server = FakeMcpServer()
    _, trace, offered, router = await _ask(
        tmp_path,
        "Stress-test this claim",
        decision=EXTERNAL,
        server=server,
        steps=[{"text": "Done."}],
        stream=stream,
        challenge_mode=True,
    )
    assert router.server_started_during_routing is True
    assert EXTERNAL_TOOL in offered[0]
    assert CONNECT_PAPER_SEARCH_TOOL not in offered[0]
    assert [(c["trigger"], c["tool_count"]) for c in _connected(trace)] == [("prewarmed", 1)]


@both_paths
@pytest.mark.asyncio
async def test_router_alone_can_request_the_server(tmp_path: Path, stream: bool) -> None:
    _, trace, offered, router = await _ask(
        tmp_path,
        "Any newer results on this?",
        decision=EXTERNAL,
        server=FakeMcpServer(),
        steps=[{"text": "Done."}],
        stream=stream,
    )
    assert router.server_started_during_routing is False
    assert EXTERNAL_TOOL in offered[0]
    assert _connected(trace)[0]["trigger"] == "routing"


@both_paths
@pytest.mark.asyncio
async def test_keywords_alone_never_start_the_server(tmp_path: Path, stream: bool) -> None:
    """Regression: a wasted start doubled routing time on cold hosts."""
    server = FakeMcpServer()
    await _ask(
        tmp_path,
        "Search the paper library for sleep and name one relevant paper",
        decision=LIBRARY_ONLY,
        server=server,
        steps=[{"text": "Done."}],
        stream=stream,
    )
    assert server.load_calls == 0


def test_router_decision_beats_keywords_images_and_skills() -> None:
    prompt = "Search the paper library for sleep and name one relevant paper"
    image = [{"bytes": b"x"}]
    assert _should_attach_paper_search_mcp(prompt, routing=LIBRARY_ONLY, images=image) is False
    assert _should_attach_paper_search_mcp(prompt, routing=None) is True
    undecided = QueryRoutingDecision(external_search_decided=False)
    assert _should_attach_paper_search_mcp(prompt, routing=undecided) is True
    # Explicit user actions beat the router
    assert _should_attach_paper_search_mcp("x", routing=LIBRARY_ONLY, challenge_mode=True) is True
    assert _should_attach_paper_search_mcp("x", routing=LIBRARY_ONLY, search_mode="academic")


@pytest.mark.parametrize(
    ("routing_answers", "decided"),
    [({"needs_external_search": {"noul": 0.08}}, True), ({}, False)],
)
@pytest.mark.asyncio
async def test_missing_router_answer_is_not_a_library_only_decision(
    monkeypatch: pytest.MonkeyPatch, routing_answers: dict[str, Any], decided: bool
) -> None:
    cfg = Settings(enable_decision_model=True)
    service = GeminiDecisionService(cfg, StubModelFactory(cfg))

    async def answers(**_kwargs: Any) -> tuple[dict[str, Any], int, str]:
        return routing_answers, 1, "fake-model"

    monkeypatch.setattr(service, "_is_enabled", lambda: True)
    for name in (
        "_call_gemini_decision",
        "_create_decision_with_model",
        "_create_security_decision",
    ):
        monkeypatch.setattr(service, name, answers)
    routing = await service.route_and_select_papers(prompt="hi", papers=[])
    assert routing is not None
    assert routing.needs_external_search is False
    assert routing.external_search_decided is decided


def test_connect_tool_and_server_tools_have_unique_names(tmp_path: Path) -> None:
    cfg = Settings(paper_store_backend="local", data_dir=str(tmp_path))
    server = FakeMcpServer()
    system = AgentSystemFactory(
        cfg,
        paper_store=create_local_dynamodb_paper_store(tmp_path, dimensions=64),
        model_factory=StubModelFactory(cfg),
        paper_search_mcp_client=server,  # type: ignore[arg-type]
    )
    tools = system._build_qa_tools(
        paper_ids=None, http_client=None, active_sandbox=None, include_paper_search_mcp=False
    )
    names = assert_unique_tool_names(tools, external_tools=server._tools)
    assert CONNECT_PAPER_SEARCH_TOOL in names
    assert EXTERNAL_TOOL in names


def test_concurrent_loads_share_one_server_start(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    overlaps = 0

    async def slow_load(_self: MCPClient, **_kwargs: Any) -> list[Any]:
        nonlocal active, overlaps
        active += 1
        overlaps += active > 1
        time.sleep(0.05)
        active -= 1
        return []

    monkeypatch.setattr(MCPClient, "load_tools", slow_load)
    client = SingleStartMCPClient(lambda: None)  # type: ignore[arg-type,return-value]
    threads = [
        threading.Thread(target=lambda: asyncio.run(client.load_tools())) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert overlaps == 0


def _run_python(code: str) -> str:
    """Run code in a fresh interpreter, since import side effects need clean ``sys.modules``."""
    launcher_dir = str(Path(mcp_module._PAPER_SEARCH_LAUNCHER).parent)
    result = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.append({launcher_dir!r})\n{code}"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_server_starts_without_the_pdf_stack() -> None:
    """Regression: pypdf pulled ~21 MB of cold files into every server start."""
    assert _run_python(
        "from paper_search_server import defer_pypdf\n"
        "defer_pypdf()\n"
        "import paper_search_mcp.server\n"
        "print([m for m in ('pypdf._reader', 'cryptography', 'PIL') if m in sys.modules])"
    ) == "[]"


def test_deferred_pypdf_still_reads_pdfs() -> None:
    assert _run_python(
        "import io\n"
        "from paper_search_server import defer_pypdf\n"
        "defer_pypdf()\n"
        "from pypdf import PdfReader\n"
        "from pypdf import PdfWriter\n"
        "writer = PdfWriter(); writer.add_blank_page(72, 72)\n"
        "buffer = io.BytesIO(); writer.write(buffer)\n"
        "print(len(PdfReader(buffer).pages))"
    ) == "1"


def test_default_client_runs_the_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(mcp_module, "stdio_client", seen.append)
    client = mcp_module.create_paper_search_mcp_client(Settings(enable_paper_search_mcp=True))
    assert client is not None
    client._transport_callable()
    assert seen[0].args == ["-P", str(mcp_module._PAPER_SEARCH_LAUNCHER)]
    assert Path(seen[0].args[1]).is_file()


def test_tools_are_listed_before_the_server_has_loaded(tmp_path: Path) -> None:
    """The saved answers must match the real server, and calls must still reach it."""
    launcher = tmp_path / "paper_search_server.py"
    launcher.write_text(mcp_module._PAPER_SEARCH_LAUNCHER.read_text())
    slow_server = tmp_path / "slow"
    subprocess.run([sys.executable, "-P", str(launcher), "--save-answers"], check=True, timeout=60)
    saved = json.loads(launcher.with_suffix(".json").read_text())

    # A file the test controls: loading the server blocks until it exists.
    wait = f"import os, time\nwhile not os.path.exists({str(slow_server)!r}): time.sleep(0.01)\n"
    source = launcher.read_text()
    launcher.write_text(source.replace("    defer_pypdf()\n", f"    exec({wait!r})\n    defer_pypdf()\n"))
    client = SingleStartMCPClient(
        lambda: stdio_client(StdioServerParameters(command=sys.executable, args=["-P", str(launcher)]))
    )
    try:
        tools = asyncio.run(client.load_tools())
        assert [t.tool_name for t in tools] == [t["name"] for t in saved["tools/list"]["tools"]]
        slow_server.touch()
        # An unknown tool is answered by the real server without any network access.
        result = client.call_tool_sync("t1", "no_such_tool", {})
        assert "Unknown tool" in result["content"][0]["text"]
    finally:
        client.stop(None, None, None)

"""A Q&A run that uses up its steps must still end with an answer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from conftest import StubModelFactory
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.traces import LocalTraceStore

MAX_TURNS = 3


def _system(tmp_path: Path, calls: list[dict[str, Any]], *, final_step: dict[str, Any]) -> Any:
    def keep_searching(messages: Any, specs: list[Any], _system_prompt: str) -> dict[str, Any]:
        names = {spec["name"] for spec in specs}
        calls.append({"tools": names, "last_message": str(messages[-1])})
        if "search_papers" in names:
            return {"tool_calls": [{"name": "search_papers", "input": {"query": "curiosity"}}]}
        return final_step

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        orchestrator_max_turns=MAX_TURNS,
    )
    return AgentSystemFactory(
        cfg,
        paper_store=create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64),
        trace_store=LocalTraceStore(tmp_path / "traces"),
        model_factory=StubModelFactory(cfg, orchestrator_responder=keep_searching),
        paper_search_mcp_client=None,
    )


async def _ask(system: Any, *, stream: bool) -> str:
    if not stream:
        return (await system.invoke("Is curiosity limited by fear?", user_id="u", session_id="s")).answer
    events = [
        ev
        async for ev in system.invoke_stream(
            "Is curiosity limited by fear?", user_id="u", session_id="s"
        )
    ]
    return next(ev for ev in events if ev.get("type") == "done")["response"]


@pytest.mark.parametrize("stream", [False, True])
async def test_last_step_answers_instead_of_searching(tmp_path: Path, stream: bool) -> None:
    calls: list[dict[str, Any]] = []
    system = _system(tmp_path, calls, final_step={"text": "Fear and curiosity compete."})

    answer = await _ask(system, stream=stream)

    assert answer == "Fear and curiosity compete."
    assert len(calls) == MAX_TURNS
    assert all("search_papers" in call["tools"] for call in calls[:-1])
    assert calls[-1]["tools"] == {"present_answer"}
    assert "<final_step>" in calls[-1]["last_message"]
    assert not any("<final_step>" in call["last_message"] for call in calls[:-1])


async def test_last_step_may_use_the_answer_card(tmp_path: Path) -> None:
    card = {"name": "present_answer", "input": {"short_answer": "Fear can limit curiosity."}}
    system = _system(tmp_path, [], final_step={"tool_calls": [card]})

    assert "Fear can limit curiosity." in await _ask(system, stream=False)


async def test_instruction_is_not_saved_in_the_conversation(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []
    system = _system(tmp_path, calls, final_step={"text": "Fear and curiosity compete."})

    await _ask(system, stream=False)
    await _ask(system, stream=False)

    second_run = calls[MAX_TURNS:]
    assert "search_papers" in second_run[0]["tools"]
    assert "<final_step>" not in second_run[0]["last_message"]

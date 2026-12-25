"""An opened paper leaves the context once the model has noted what it showed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.loop.paper_notes import remove_noted_papers, remove_search_text
from conftest import StubModelFactory, build_minimal_pdf
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.parser import parse_paper_bytes
from paper_core.traces import LocalTraceStore

LONG_TEXT = "Fear lowers curiosity. " * 100


def _call(call_id: str, name: str, **args: Any) -> dict[str, Any]:
    return {"toolUse": {"toolUseId": call_id, "name": name, "input": args}}


def _result(call_id: str, text: str, status: str = "success") -> dict[str, Any]:
    return {"toolResult": {"toolUseId": call_id, "status": status, "content": [{"text": text}]}}


def _paper(call_id: str, paper_id: str, title: str = "A study") -> dict[str, Any]:
    return _result(call_id, json.dumps({"paper_id": paper_id, "title": title, "text": LONG_TEXT}))


def _msg(role: str, *blocks: dict[str, Any]) -> dict[str, Any]:
    return {"role": role, "content": list(blocks)}


def _text(messages: list[Any], index: int, block: int = 0) -> str:
    return messages[index]["content"][block]["toolResult"]["content"][0]["text"]


def test_only_noted_papers_are_removed() -> None:
    messages = [
        _msg("user", {"text": "q"}),
        _msg(
            "assistant",
            _call("a", "read_paper", paper_id="p1"),
            _call("b", "read_paper", paper_id="p2"),
        ),
        _msg("user", _paper("a", "p1"), _paper("b", "p2")),
        _msg("assistant", _call("n", "note_paper", paper_id="p1", relevant=True, note="Yes.")),
        _msg("user", _result("n", "Noted.")),
    ]

    removed = remove_noted_papers(messages)

    assert [pid for pid, _ in removed] == ["p1"]
    assert LONG_TEXT not in _text(messages, 2, 0)
    assert json.loads(_text(messages, 2, 0))["title"] == "A study"
    assert LONG_TEXT in _text(messages, 2, 1)
    assert remove_noted_papers(messages) == []


def test_text_opened_in_the_same_step_as_the_note_stays() -> None:
    messages = [
        _msg(
            "assistant",
            _call("n", "note_paper", paper_id="p1", relevant=True, note="Need page 5."),
            _call("a", "read_paper", paper_id="p1", pages="5"),
        ),
        _msg("user", _result("n", "Noted."), _paper("a", "p1")),
    ]

    assert remove_noted_papers(messages) == []


def test_failed_note_keeps_the_text() -> None:
    messages = [
        _msg("assistant", _call("a", "read_paper", paper_id="p1")),
        _msg("user", _paper("a", "p1")),
        _msg("assistant", _call("n", "note_paper", paper_id="p1", relevant=True, note="")),
        _msg("user", _result("n", "Error: note must not be empty.", status="error")),
    ]

    assert remove_noted_papers(messages) == []


def test_marker_never_repeats_the_models_words() -> None:
    """Fact challenges accept tool results as evidence, so a note must not appear in one."""
    messages = [
        _msg("assistant", _call("a", "read_paper", paper_id="p1", reason="Invented 10.1/x")),
        _msg("user", _paper("a", "p1")),
        _msg("assistant", _call("n", "note_paper", paper_id="p1", relevant=True, note="Made up")),
    ]

    remove_noted_papers(messages)

    assert "10.1/x" not in _text(messages, 1)
    assert "Made up" not in _text(messages, 1)


def test_earlier_searches_keep_titles_and_lose_abstracts() -> None:
    found = {"papers": [{"title": "Fear study", "doi": "10.1/a", "abstract": LONG_TEXT}]}
    messages = [
        _msg("assistant", _call("s", "paper_search_search_papers", query="fear")),
        _msg("user", _result("s", json.dumps(found))),
        _msg("assistant", {"text": "One study."}),
        _msg("user", {"text": "next question"}),
    ]

    assert remove_search_text(messages[:1], messages) == 0
    assert remove_search_text(messages[:3], messages) > 1_000
    assert json.loads(_text(messages, 1)) == {"papers": [{"title": "Fear study", "doi": "10.1/a"}]}


async def test_model_sees_the_paper_once_and_not_in_the_next_question(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    doc = parse_paper_bytes(build_minimal_pdf("Fear and curiosity"), filename="fear.pdf")
    doc.pages = [doc.pages[0].model_copy(update={"text": LONG_TEXT})]
    await store.asave(doc, raw_bytes=None)
    paper_id = doc.metadata.paper_id
    read = {"name": "read_paper", "input": {"paper_id": paper_id, "reason": "Is it relevant?", "pages": "1"}}
    note = {"name": "note_paper", "input": {"paper_id": paper_id, "relevant": True, "note": "It is."}}
    steps = [
        {"tool_calls": [read]},
        {"tool_calls": [note]},
        {"tool_calls": [read]},
        {"text": "Fear lowers it."},
        {"text": "As I said."},
    ]
    seen: list[str] = []

    def responder(messages: Any, _specs: Any, _system: str) -> dict[str, Any]:
        seen.append(json.dumps(messages, default=str))
        return steps[len(seen) - 1]

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=LocalTraceStore(tmp_path / "traces"),
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )
    await system.invoke("Does fear lower curiosity?", user_id="u", session_id="s")
    await system.invoke("Are you sure?", user_id="u", session_id="s")

    # Read, noted, read again without a note, answered; then the next question.
    assert [LONG_TEXT.strip() in text for text in seen] == [False, True, False, True, False]
    assert "It is." in seen[-1]
    assert "Is it relevant?" in seen[-1]

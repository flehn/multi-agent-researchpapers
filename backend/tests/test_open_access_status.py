"""An open-access paper whose download is refused must not be reported as paywalled."""

from __future__ import annotations

from types import SimpleNamespace

from app.agents import download_agent
from app.agents.open_access_status import (
    note_download_error,
    note_open_access,
    open_access_blocked_message,
    pass_message_to_parent,
)
from app.agents.orchestrator import _explain_uncommitted
from app.config import Settings
from app.loop.working_memory import SharedWorkingMemory
from paper_core.dynamodb_store import create_local_dynamodb_paper_store

SMART = (
    "What Makes You Think You're so Smart? Measured Abilities, Personality, and Sex Differences "
    "in Relation to Self-Estimates of Multiple Intelligences"
)
TENSIONS = "Navigating expectation–evidence tensions in musculoskeletal physiotherapy"


def _blocked_memory(title: str = TENSIONS) -> SharedWorkingMemory:
    wm = SharedWorkingMemory()
    page = "https://doi.org/10.1016/j.msksp.2026.103659"
    cand = {"open_access": "yes", "title": title, "license": "cc-by", "article_page": page}
    note_open_access(wm, [cand], query=TENSIONS)
    note_download_error(wm, "Client error '403 Forbidden' for url 'https://journal.example'")
    return wm


def test_blocked_open_access_paper_is_not_called_paywalled() -> None:
    status, reason, message = _explain_uncommitted(_blocked_memory(), "Paywalled / inaccessible.", {})
    assert (status, reason) == ("failed", "open_access_blocked")
    assert message.startswith("Open access, but the publisher blocked the download.")
    assert "[Open the paper](https://doi.org/10.1016/j.msksp.2026.103659)" in message
    assert "CC-BY" in message and "aywall" not in message


def test_closed_papers_and_other_errors_keep_their_status() -> None:
    closed = SharedWorkingMemory()
    note_download_error(closed, "HTTP 403")
    assert _explain_uncommitted(closed, "Behind a paywall.", {})[:2] == ("paywalled", "")

    assert open_access_blocked_message(_blocked_memory(title="Impostor fears")) == ""

    broken = SharedWorkingMemory()
    note_open_access(broken, [{"open_access": "yes", "title": TENSIONS}])
    note_download_error(broken, "No readable text; 24031 bytes")
    assert open_access_blocked_message(broken) == ""


def test_parent_agent_receives_the_explanation_once() -> None:
    parent = SharedWorkingMemory()
    message = open_access_blocked_message(_blocked_memory())
    pass_message_to_parent(parent, message)
    pass_message_to_parent(parent, message)
    assert open_access_blocked_message(parent) == message


async def test_download_agent_gets_the_doi_and_reports_the_block(tmp_path, monkeypatch) -> None:
    prompts: list[str] = []

    class FakeAgent:
        def __init__(self, wm: SharedWorkingMemory) -> None:
            self.wm = wm

        async def invoke_async(self, prompt: str, **_: object) -> object:
            prompts.append(prompt)
            note_open_access(self.wm, [{"open_access": "yes", "title": SMART, "article_page": "https://doi.org/10.1/x"}])
            note_download_error(self.wm, "HTTP 403")
            return SimpleNamespace(stop_reason="end_turn", __str__=lambda: "Paywalled.")

    async def fake_doi(title: str, **_: object) -> str:
        return "10.1/x"

    async def no_cleanup(*_: object) -> None:
        return None

    monkeypatch.setattr(download_agent, "resolve_doi_by_title", fake_doi)
    monkeypatch.setattr(
        download_agent,
        "build_paper_download_agent",
        lambda **kwargs: (FakeAgent(kwargs["working_memory"]), "fake"),
    )
    parent = SharedWorkingMemory()
    result = await download_agent.run_paper_download_agent(
        settings=Settings(),
        model_factory=None,  # type: ignore[arg-type]
        paper_store=create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64),
        title=SMART,
        stash_workspace=SimpleNamespace(flush_and_cleanup=no_cleanup),  # type: ignore[arg-type]
        parent_wm=parent,
    )
    assert "- DOI / arXiv ID: 10.1/x" in prompts[0]
    assert (result.status, result.reason) == ("failed", "open_access_blocked")
    assert open_access_blocked_message(parent) == result.message

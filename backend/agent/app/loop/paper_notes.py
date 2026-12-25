"""Keep an opened paper in the context only until the model has noted what it learned.

The model opens a paper with a reason, sees the full text once, and records the outcome with
``note_paper``. From the next model call on, a short marker replaces the full text. The reason stays
in the ``read_paper`` call and the outcome in the ``note_paper`` call, so nothing is repeated.

The marker holds only stored paper facts, never the model's words: fact challenges treat tool
results as evidence, and a note must not become its own proof.

When the user asks the next question, abstracts and passages of earlier searches leave as well.
Titles, ids and links stay, so the model can still refer to a paper or open it.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from strands import ToolContext, tool
from strands.hooks import BeforeModelCallEvent, HookProvider, HookRegistry

from app.agents.tool_names import NOTE_PAPER_TOOL, READ_PAPER_TOOL, SEARCH_PAPERS_TOOL
from app.loop.working_memory import SharedWorkingMemory

logger = logging.getLogger(__name__)

# Shorter results cost about as much as the marker, so they stay.
_MIN_CHARS_TO_REMOVE = 1_000
_SEARCH_TEXT_KEYS = frozenset({"abstract", "content", "summary", "tldr"})
_MIN_SEARCH_TEXT_CHARS = 200
_EXTERNAL_SEARCH_PREFIX = "paper_search_"


@tool(name=NOTE_PAPER_TOOL, context=True)
def note_paper(tool_context: ToolContext, paper_id: str, relevant: bool, note: str) -> str:
    """Record what an opened paper showed. Its full text then leaves your context.

    After `read_paper`, call this in your next step, together with your next tool calls. Not needed
    if you answer the user right away. If you opened several papers, call it once for each.

    Args:
        paper_id: The paper you opened.
        relevant: Whether it helps with the reason you opened it for.
        note: Two sentences: the answer to why you opened it, and the evidence. Include exact
            numbers, page numbers and figure asset_ids you want to cite later.
    """
    del tool_context, paper_id, relevant
    if not note.strip():
        raise ValueError("note must not be empty.")
    return "Noted."


class PaperNotesHook(HookProvider):
    """Replaces the text of noted papers, and of papers opened for earlier questions."""

    def __init__(self, *, working_memory: SharedWorkingMemory) -> None:
        self._wm = working_memory
        self._started = False

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeModelCallEvent, self._on_before_model_call)

    def _on_before_model_call(self, event: BeforeModelCallEvent) -> None:
        messages = event.agent.messages
        # Before the first call of a run, everything except the new question is from earlier ones.
        earlier_end = 0 if self._started else len(messages) - 1
        self._started = True
        removed = remove_noted_papers(messages, earlier_end=earlier_end)
        if removed:
            self._wm.record_trace(
                "paper_agent",
                "middleware",
                "PaperTextRemoved",
                paper_ids=[pid for pid, _ in removed],
                chars_removed=sum(chars for _, chars in removed),
            )
        search_chars = remove_search_text(messages[:earlier_end], messages)
        if search_chars:
            self._wm.record_trace(
                "paper_agent", "middleware", "SearchTextRemoved", chars_removed=search_chars
            )


def remove_noted_papers(messages: list[Any], *, earlier_end: int = 0) -> list[tuple[str, int]]:
    """Replace opened papers with a marker; return ``(paper_id, removed characters)`` for each.

    A note only covers what the model had already seen when it wrote the note. Papers in
    ``messages[:earlier_end]`` are replaced even without a note.
    """
    opened: dict[str, str] = {}
    last_note: dict[str, int] = {}
    failed = {
        str(result.get("toolUseId"))
        for message in messages
        for result in _blocks(message, "toolResult")
        if result.get("status") == "error"
    }
    for index, message in enumerate(messages):
        for call in _blocks(message, "toolUse"):
            args = call.get("input")
            paper_id = str(args.get("paper_id") or "") if isinstance(args, dict) else ""
            if call.get("name") == READ_PAPER_TOOL:
                opened[str(call.get("toolUseId"))] = paper_id
            elif call.get("name") == NOTE_PAPER_TOOL and str(call.get("toolUseId")) not in failed:
                last_note[paper_id] = index

    removed: list[tuple[str, int]] = []
    for index, message in enumerate(messages):
        content: list[Any] = []
        changed = False
        for block in message.get("content") or []:
            result = block.get("toolResult") if isinstance(block, dict) else None
            paper_id = opened.get(str(result.get("toolUseId"))) if isinstance(result, dict) else None
            noted = paper_id is not None and last_note.get(paper_id, -1) > index
            if paper_id is not None and (noted or index < earlier_end):
                size = _size(result)
                if result.get("status") != "error" and size >= _MIN_CHARS_TO_REMOVE:
                    marker = {"text": _marker(paper_id, result, noted=noted)}
                    block = {"toolResult": {**result, "content": [marker]}}
                    removed.append((paper_id, size))
                    changed = True
            content.append(block)
        if changed:
            messages[index] = {**message, "content": content}
    return removed


def remove_search_text(earlier: list[Any], messages: list[Any]) -> int:
    """Drop abstracts and passages from the searches in ``earlier``, a prefix of ``messages``."""
    searches = {
        str(call.get("toolUseId"))
        for message in earlier
        for call in _blocks(message, "toolUse")
        if call.get("name") == SEARCH_PAPERS_TOOL
        or str(call.get("name")).startswith(_EXTERNAL_SEARCH_PREFIX)
    }
    removed = 0
    for index, message in enumerate(earlier):
        content: list[Any] = []
        saved = 0
        for block in message.get("content") or []:
            result = block.get("toolResult") if isinstance(block, dict) else None
            if isinstance(result, dict) and str(result.get("toolUseId")) in searches:
                items = [_without_search_text(item) for item in result.get("content") or []]
                shorter = {**result, "content": items}
                saved += _size(result) - _size(shorter)
                block = {"toolResult": shorter}
            content.append(block)
        if saved > 0:
            messages[index] = {**message, "content": content}
            removed += saved
    return removed


def _without_search_text(item: Any) -> Any:
    try:
        payload = json.loads(item["text"])
    except (KeyError, TypeError, ValueError):
        return item
    return {**item, "text": json.dumps(_drop_long_text(payload), ensure_ascii=False)}


def _drop_long_text(value: Any) -> Any:
    if isinstance(value, list):
        return [_drop_long_text(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: _drop_long_text(item)
        for key, item in value.items()
        if not (
            key in _SEARCH_TEXT_KEYS
            and isinstance(item, str)
            and len(item) >= _MIN_SEARCH_TEXT_CHARS
        )
    }


def _blocks(message: Any, kind: str) -> list[dict[str, Any]]:
    content = message.get("content") if isinstance(message, dict) else None
    return [
        block[kind]
        for block in (content if isinstance(content, list) else [])
        if isinstance(block, dict) and isinstance(block.get(kind), dict)
    ]


def _size(result: dict[str, Any]) -> int:
    total = 0
    for item in result.get("content") or []:
        if isinstance(item.get("text"), str):
            total += len(item["text"])
        elif "document" in item or "image" in item:
            media = item.get("document") or item.get("image") or {}
            total += max(_MIN_CHARS_TO_REMOVE, len((media.get("source") or {}).get("bytes") or b""))
    return total


def _marker(paper_id: str, result: dict[str, Any], *, noted: bool) -> str:
    title = ""
    for item in result.get("content") or []:
        try:
            payload = json.loads(item.get("text") or "")
        except ValueError:
            continue
        if isinstance(payload, dict):
            title = str(payload.get("title") or "")
            break
    why = (
        f"You read this and recorded the outcome with {NOTE_PAPER_TOOL}."
        if noted
        else "You read this for an earlier question."
    )
    return json.dumps(
        {
            "paper_id": paper_id,
            "title": title,
            "text_removed": f"{why} Call {READ_PAPER_TOOL} again if you need the text.",
        }
    )

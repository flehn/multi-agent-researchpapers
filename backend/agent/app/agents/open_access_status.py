"""Tell "open access, but the publisher blocked the download" apart from "paywalled"."""

from __future__ import annotations

import re
from typing import Any

from paper_core.open_access import query_matches_title

from app.loop.working_memory import SharedWorkingMemory

OPEN_ACCESS_BLOCKED = "open_access_blocked"

_FOUND_KEY = "open_access_found"
_REFUSED_KEY = "download_refused"
_MESSAGES_KEY = "open_access_blocked_messages"
_REFUSED_RE = re.compile(r"\b40[13]\b|anti-bot|challenge page|short HTML page", re.IGNORECASE)
_AUTHOR = "open_access_status"


def note_open_access(wm: SharedWorkingMemory, candidates: list[dict[str, Any]], *, query: str = "") -> None:
    """Remember that a scholarly index lists this paper as open access."""
    for cand in candidates:
        if not isinstance(cand, dict) or cand.get("open_access") != "yes":
            continue
        title = str(cand.get("title") or "")
        # A guessed DOI can belong to another paper, whose licence says nothing about ours.
        if query.strip() and not query_matches_title(query, title):
            continue
        wm.put(
            _FOUND_KEY,
            {
                "title": title,
                "license": str(cand.get("license") or ""),
                "page": str(cand.get("article_page") or ""),
            },
            author=_AUTHOR,
        )
        return


def note_download_error(wm: SharedWorkingMemory, error: str) -> None:
    """Remember that a site refused a download, as opposed to a broken file or a timeout."""
    if _REFUSED_RE.search(error or ""):
        wm.put(_REFUSED_KEY, True, author=_AUTHOR)


def open_access_blocked_message(wm: SharedWorkingMemory, *, title: str = "") -> str:
    """Explain a refused download of an open-access paper; "" when that is not what happened."""
    passed_up = [str(m) for m in (wm.get(_MESSAGES_KEY) or [])]
    if passed_up:
        return "\n\n".join(passed_up)
    found = wm.get(_FOUND_KEY)
    if not isinstance(found, dict) or not wm.get(_REFUSED_KEY):
        return ""
    if title.strip() and not query_matches_title(title, found["title"]):
        return ""
    licence = f" ({found['license'].upper()})" if found["license"] else ""
    name = f"“{found['title']}”" if found["title"] else "This paper"
    how = (
        f"[Open the paper]({found['page']}), download the PDF and upload it here."
        if found["page"].startswith(("https://", "http://"))
        else "Download the PDF from the publisher and upload it here."
    )
    return f"Open access, but the publisher blocked the download. {name} is free to read{licence}. {how}"


def pass_message_to_parent(parent_wm: SharedWorkingMemory, message: str) -> None:
    """Hand a sub-agent's explanation to the agent that asked for the download."""
    messages = list(parent_wm.get(_MESSAGES_KEY) or [])
    if message not in messages:
        parent_wm.put(_MESSAGES_KEY, [*messages, message], author=_AUTHOR)

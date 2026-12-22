"""Pending fact challenges confirmed in chat, kept apart from the shared fact until reviewed.

One user's chat must never change a fact everyone sees, so a justified chat challenge is stored
as its own record for a later reviewer. Each record keeps the claim and fact version it was
raised against, so the reviewer can tell when the fact has changed since.
"""

from __future__ import annotations

import hashlib
import time
from typing import Literal

from pydantic import BaseModel, Field

ChatChallengeVerdict = Literal["nuanced", "contested", "weakened"]
ChatChallengeKind = Literal[
    "direct_contradiction",
    "methodological_critique",
    "scope_boundary",
    "different_outcome",
    "newer_consensus",
    "wrong_label",
]


class ChatChallengeEvidence(BaseModel):
    """One piece of evidence whose source was returned by a tool during the chat."""

    kind: ChatChallengeKind
    explanation: str
    title: str = ""
    paper_id: str = ""
    doi: str = ""
    url: str = ""
    quote: str = ""
    # False means the quote was not found verbatim in the tool results; the reviewer must check it.
    quote_verified: bool = False


class ChatFactChallenge(BaseModel):
    """A justified challenge raised in one chat, waiting for review."""

    challenge_id: str
    fact_id: str
    paper_id: str
    claim_text: str
    fact_version: int
    challenge_version: int
    verdict: ChatChallengeVerdict
    summary: str
    # The corrected claim wording or label the reviewer should consider. The tool requires it;
    # it is empty only on the first production records, saved before this field existed.
    proposed_change: str = ""
    evidence: list[ChatChallengeEvidence] = Field(min_length=1)
    user_id: str
    session_id: str
    trace_id: str = ""
    status: Literal["pending"] = "pending"
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


def chat_challenge_id(*, fact_id: str, user_id: str, session_id: str) -> str:
    """Stable per fact, user and chat, so a retry replaces the record instead of duplicating it."""
    raw = "\x1f".join((fact_id, user_id, session_id))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

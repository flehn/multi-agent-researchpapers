"""Tool that stores a justified chat challenge for later review, without changing the fact."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from paper_core.chat_challenges import (
    ChatChallengeEvidence,
    ChatFactChallenge,
    chat_challenge_id,
)
from paper_core.feed import FactStore
from pydantic import ValidationError
from strands import ToolContext, tool

from app.agents.tool_names import SUBMIT_FACT_CHALLENGE_TOOL
from app.loop.working_memory import get_or_create_working_memory

logger = logging.getLogger("app.chat_challenge")

MAX_EVIDENCE_ITEMS = 6
MAX_TEXT_CHARS = 1_500
# Shorter strings match too much text by chance to count as a source match.
MIN_TITLE_KEY_CHARS = 20
MIN_QUOTE_KEY_CHARS = 20

_DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def _key(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _tool_result_strings(messages: list[Any]) -> list[str]:
    """Return every string tools returned in this chat; user and assistant text is excluded."""
    out: list[str] = []
    for message in messages:
        for block in message.get("content") or []:
            result = block.get("toolResult") if isinstance(block, dict) else None
            if not isinstance(result, dict) or result.get("status") == "error":
                continue
            for part in result.get("content") or []:
                if "json" in part:
                    out.extend(_strings(part["json"]))
                text = part.get("text")
                if isinstance(text, str):
                    try:
                        out.extend(_strings(json.loads(text)))
                    except ValueError:
                        out.append(text)
    return out


def _contains_identifier(text: str, identifier: str) -> bool:
    """Match a whole DOI, URL or paper id, not a prefix of a longer one."""
    pattern = rf"(?<![A-Za-z0-9]){re.escape(identifier)}(?![A-Za-z0-9]|[./_-][A-Za-z0-9])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _ground_evidence(raw: Any, strings: list[str], keys: list[str]) -> ChatChallengeEvidence | None:
    """Keep only source identifiers that tools returned; None when no source remains."""
    if not isinstance(raw, dict):
        return None
    fields = {
        name: str(raw.get(name) or "").strip()[:MAX_TEXT_CHARS]
        for name in ("kind", "explanation", "title", "paper_id", "doi", "url", "quote")
    }
    if not fields["explanation"]:
        return None
    fields["doi"] = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", fields["doi"], flags=re.I)
    if not _DOI_RE.match(fields["doi"]):
        fields["doi"] = ""
    if not fields["url"].startswith(("https://", "http://")):
        fields["url"] = ""
    for name in ("paper_id", "doi", "url"):
        if fields[name] and not any(_contains_identifier(s, fields[name]) for s in strings):
            fields[name] = ""
    title_key = _key(fields["title"])
    title_found = len(title_key) >= MIN_TITLE_KEY_CHARS and any(title_key in k for k in keys)
    if not (fields["paper_id"] or fields["doi"] or fields["url"] or title_found):
        return None
    quote_key = _key(fields["quote"])
    quote_verified = len(quote_key) >= MIN_QUOTE_KEY_CHARS and any(quote_key in k for k in keys)
    try:
        return ChatChallengeEvidence.model_validate({**fields, "quote_verified": quote_verified})
    except ValidationError:
        return None


def build_submit_fact_challenge_tool(*, fact_store: FactStore, fact_id: str) -> Any:
    """Build the tool for one challenge chat. The model cannot choose a different fact."""

    @tool(name=SUBMIT_FACT_CHALLENGE_TOOL, context=True)
    async def submit_fact_challenge(
        tool_context: ToolContext,
        verdict: str,
        summary: str,
        proposed_change: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        """Save a justified challenge to the current fact for later review.

        Call this only when the evidence shows that something the fact states is wrong: a
        specific statement in the claim, or a label such as study design. Ordinary limitations
        (small sample, one setup, needs replication, assumptions in the methods) do not count
        unless the claim's own wording contradicts them. If you cannot name the wrong words and
        their correction, do not call this. The shared fact is not changed.

        Args:
            verdict: "nuanced" (holds, but narrower than stated or mislabelled), "contested"
                (credible conflicting evidence) or "weakened" (overturned by stronger evidence).
            summary: 1-3 plain sentences saying what is wrong.
            proposed_change: The exact wrong wording or label and its replacement, for example
                "Study design: Controlled Experiment -> Computational model".
            evidence: 1-6 items from this chat's tool results. Each item:
                {"kind": "direct_contradiction|methodological_critique|scope_boundary|
                different_outcome|newer_consensus|wrong_label", "explanation": "why it challenges
                the fact", "title": "...", "paper_id": "library papers only", "doi": "...",
                "url": "...", "quote": "short verbatim text from the tool result"}.
                Items whose source no tool returned are rejected.
        """
        state = tool_context.invocation_state
        wm = get_or_create_working_memory(state)

        def reject(reason: str) -> str:
            wm.record_trace(
                "paper_agent", "tool", "FactChallengeRejected", fact_id=fact_id, reason=reason
            )
            return json.dumps({"saved": False, "error": reason})

        if verdict not in {"nuanced", "contested", "weakened"}:
            return reject("verdict must be nuanced, contested or weakened; do not submit if it holds.")
        if not summary.strip():
            return reject("summary must not be empty.")
        if not proposed_change.strip():
            return reject("proposed_change must name the wrong wording or label and its correction.")

        strings = _tool_result_strings(tool_context.agent.messages)
        keys = [_key(s) for s in strings]
        proposed = (evidence or [])[:MAX_EVIDENCE_ITEMS]
        grounded = [e for e in (_ground_evidence(r, strings, keys) for r in proposed) if e]
        if not grounded:
            return reject("No valid evidence item has a source returned by a tool in this chat.")

        dropped = len(evidence) - len(grounded)
        user_id = str(state.get("user_id") or "")
        session_id = str(state.get("session_id") or "")
        try:
            fact = await asyncio.to_thread(fact_store.get_fact, fact_id)
            if fact is None:
                return reject("The challenged fact does not exist.")
            record = ChatFactChallenge(
                challenge_id=chat_challenge_id(
                    fact_id=fact_id, user_id=user_id, session_id=session_id
                ),
                fact_id=fact_id,
                paper_id=fact.paper_id,
                claim_text=fact.claim_text,
                fact_version=fact.version,
                challenge_version=fact.challenge_version,
                verdict=verdict,  # type: ignore[arg-type]
                summary=summary.strip()[:MAX_TEXT_CHARS],
                proposed_change=proposed_change.strip()[:MAX_TEXT_CHARS],
                evidence=grounded,
                user_id=user_id,
                session_id=session_id,
                trace_id=str(state.get("request_id") or ""),
            )
            await asyncio.to_thread(fact_store.save_chat_challenge, record)
        except Exception as exc:
            # A storage failure must not break the user's answer.
            logger.warning("Saving chat challenge for fact=%s failed: %s", fact_id, exc)
            return reject("The challenge could not be stored. Continue with the answer.")

        wm.record_trace(
            "paper_agent",
            "tool",
            "FactChallengeSubmitted",
            fact_id=fact_id,
            challenge_id=record.challenge_id,
            verdict=verdict,
            evidence_kept=len(grounded),
            evidence_dropped=dropped,
        )
        return json.dumps(
            {
                "saved": True,
                "evidence_kept": len(grounded),
                "evidence_dropped": dropped,
                "note": "Saved for review. The shared fact is unchanged.",
            }
        )

    return submit_fact_challenge

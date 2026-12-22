"""Follow-up messages the user sends while the agent is still working.

AgentCore routes every invocation with the same ``runtimeSessionId`` to the same microVM, so an
``add_follow_up`` invocation reaches the process whose agent loop is running. The message waits in
that run's inbox until ``FollowUpHook`` adds it to the conversation right before the next model
call. A message that arrives too late for another model call is never reported as applied, and the
client sends it as a normal next turn instead.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from strands.hooks import BeforeModelCallEvent, HookProvider, HookRegistry

from app.loop.safety_guard import ModelInputSafetyGuardHook
from app.loop.working_memory import SharedWorkingMemory

logger = logging.getLogger("app.follow_ups")

# The leading underscore keeps this out of the persisted session stash.
_APPLIED_WM_KEY = "_applied_follow_ups"


@dataclass(frozen=True)
class FollowUp:
    """One user message waiting to join a running agent loop."""

    id: str
    text: str


class FollowUpInbox:
    """Bounded, thread-safe queue of follow-ups for a single agent run."""

    def __init__(self, *, max_messages: int) -> None:
        self._lock = threading.Lock()
        self._max_messages = max_messages
        self._pending: list[FollowUp] = []
        self._seen_ids: set[str] = set()
        self._closed = False

    def offer(self, message: FollowUp) -> bool:
        """Queue a message; False when the run is finishing or has taken its maximum."""
        with self._lock:
            if self._closed:
                return False
            if message.id in self._seen_ids:
                return True
            if len(self._seen_ids) >= self._max_messages:
                return False
            self._seen_ids.add(message.id)
            self._pending.append(message)
            return True

    def drain(self) -> list[FollowUp]:
        with self._lock:
            pending, self._pending = self._pending, []
            return pending

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._pending = []


class FollowUpRegistry:
    """Inboxes of the runs active in this process, keyed by owner and chat session."""

    def __init__(self, *, max_messages_per_run: int) -> None:
        self._lock = threading.Lock()
        self._max_messages = max_messages_per_run
        self._inboxes: dict[tuple[str, str], FollowUpInbox] = {}

    def open(self, *, user_id: str, session_id: str) -> FollowUpInbox:
        inbox = FollowUpInbox(max_messages=self._max_messages)
        with self._lock:
            self._inboxes[(user_id, session_id)] = inbox
        return inbox

    def close(self, inbox: FollowUpInbox, *, user_id: str, session_id: str) -> None:
        """Close a run's inbox, leaving a newer run of the same session untouched."""
        inbox.close()
        with self._lock:
            if self._inboxes.get((user_id, session_id)) is inbox:
                del self._inboxes[(user_id, session_id)]

    def offer(self, message: FollowUp, *, user_id: str, session_id: str) -> bool:
        with self._lock:
            inbox = self._inboxes.get((user_id, session_id))
        return inbox is not None and inbox.offer(message)


def prompt_with_follow_ups(wm: SharedWorkingMemory, prompt: str) -> str:
    """The user's full request: the original prompt plus every follow-up the agent received."""
    return "\n\n".join([prompt, *(wm.get(_APPLIED_WM_KEY) or [])])


def _format_for_model(text: str) -> str:
    return (
        "The user sent this message while you were working. Take it into account together with "
        "their earlier request, and cover both in your final answer unless it replaces the "
        f"earlier request.\n<user_follow_up>\n{text}\n</user_follow_up>"
    )


class FollowUpHook(HookProvider):
    """Adds waiting follow-ups to the conversation before each model call.

    Register it before ``ModelInputSafetyGuardHook``. Follow-ups are screened one by one here, so
    an unsafe one is dropped without cancelling the answer that is already in progress.
    """

    def __init__(
        self,
        *,
        inbox: FollowUpInbox,
        safety_guard: ModelInputSafetyGuardHook,
        working_memory: SharedWorkingMemory,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_applied: Callable[[], None] | None = None,
    ) -> None:
        self._inbox = inbox
        self._safety_guard = safety_guard
        self._wm = working_memory
        self._on_event = on_event
        self._on_applied = on_applied

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeModelCallEvent, self._on_before_model_call)

    async def _on_before_model_call(self, event: BeforeModelCallEvent) -> None:
        for message in self._inbox.drain():
            model_text = _format_for_model(message.text)
            block_reason = await self._safety_guard.screen_follow_up(model_text, wm=self._wm)
            if block_reason is None:
                _append_user_text(event.agent.messages, model_text)
                applied = [*(self._wm.get(_APPLIED_WM_KEY) or []), message.text]
                self._wm.put(_APPLIED_WM_KEY, applied, author="user")
                if self._on_applied is not None:
                    self._on_applied()
            status = "applied" if block_reason is None else "rejected"
            self._wm.record_trace("paper_agent", "middleware", "UserFollowUp", status=status)
            logger.info("follow_up status=%s chars=%d", status, len(message.text))
            if self._on_event is not None:
                self._on_event(
                    {
                        "type": "follow_up",
                        "id": message.id,
                        "status": status,
                        "text": message.text,
                        "reason": block_reason,
                    }
                )


def _append_user_text(messages: list[Any], text: str) -> None:
    """Add user text, merging into a trailing user/tool-result message so roles alternate."""
    block = {"text": text}
    if messages and messages[-1].get("role") == "user":
        messages[-1] = {**messages[-1], "content": [*messages[-1]["content"], block]}
    else:
        messages.append({"role": "user", "content": [block]})

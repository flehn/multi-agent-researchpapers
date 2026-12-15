"""Thread-safe shared in-session working memory, source citations, and loop trace board."""

from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

WORKING_MEMORY_STATE_KEY = "working_memory"


@dataclass(slots=True)
class TraceEntry:
    """Single chronological event captured across hooks, middleware, tools, or thinking."""

    timestamp_ms: float
    agent_name: str
    layer: Literal["hook", "middleware", "tool", "thinking"]
    event_name: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_ms": round(self.timestamp_ms, 3),
            "agent_name": self.agent_name,
            "layer": self.layer,
            "event_name": self.event_name,
            "details": self.details,
        }


class SharedWorkingMemory:
    """Request-scoped scratchpad and chronological loop trace board."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._authors: dict[str, str] = {}
        self._trace: list[TraceEntry] = []
        self._system_prompt: str = ""
        self._loaded_skills: list[dict[str, Any]] = []
        self._thinking_steps: list[dict[str, Any]] = []
        self._notebooks: dict[str, str] = {}
        self._session_state: dict[str, Any] = {}
        self._start_perf = time.perf_counter()

    def put(self, key: str, value: Any, *, author: str = "unknown") -> None:
        with self._lock:
            self._data[key] = copy.deepcopy(value)
            self._authors[key] = author

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            if key not in self._data:
                return default
            return copy.deepcopy(self._data[key])

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                k: {"value": copy.deepcopy(v), "author": self._authors.get(k, "unknown")}
                for k, v in self._data.items()
            }

    def set_system_prompt(self, prompt: str) -> None:
        cleaned = (prompt or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._system_prompt = cleaned

    def get_system_prompt(self) -> str:
        with self._lock:
            return self._system_prompt

    def set_loaded_skills(self, skills: list[dict[str, Any]]) -> None:
        with self._lock:
            self._loaded_skills = copy.deepcopy(skills)

    def get_loaded_skills(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._loaded_skills)

    def set_notebooks(self, notebooks: dict[str, str]) -> None:
        with self._lock:
            self._notebooks = {str(k): str(v) for k, v in notebooks.items()}

    def get_notebooks(self) -> dict[str, str]:
        with self._lock:
            return dict(self._notebooks)

    def set_session_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._session_state = copy.deepcopy(state)

    def get_session_state(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._session_state)

    def record_thinking_step(
        self,
        *,
        agent_name: str,
        text: str,
        cycle: int = 0,
        phase: str = "model_reasoning",
        stop_reason: str | None = None,
        next_tools: list[str] | None = None,
        redacted: bool = False,
    ) -> dict[str, Any]:
        cleaned = (text or "").strip()
        elapsed_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 3)
        with self._lock:
            step_num = len(self._thinking_steps) + 1
            step: dict[str, Any] = {
                "step": step_num,
                "cycle": cycle,
                "agent_name": agent_name,
                "phase": phase,
                "timestamp_ms": elapsed_ms,
                "text": cleaned,
                "stop_reason": stop_reason,
                "next_tools": list(next_tools or []),
                "redacted": bool(redacted),
            }
            self._thinking_steps.append(step)
            event_details: dict[str, Any] = {
                "step": step_num,
                "cycle": cycle,
                "phase": phase,
                "text": cleaned,
            }
            if stop_reason:
                event_details["stop_reason"] = stop_reason
            if next_tools:
                event_details["next_tools"] = list(next_tools)
            if redacted:
                event_details["redacted"] = True
            self._trace.append(
                TraceEntry(
                    timestamp_ms=elapsed_ms,
                    agent_name=agent_name,
                    layer="thinking",
                    event_name="ThinkingStep",
                    details=event_details,
                )
            )
            return copy.deepcopy(step)

    def get_thinking_steps(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._thinking_steps)

    def record_trace(
        self,
        agent_name: str,
        layer: Literal["hook", "middleware", "tool", "thinking"],
        event_name: str,
        **details: Any,
    ) -> None:
        elapsed_ms = (time.perf_counter() - self._start_perf) * 1000.0
        entry = TraceEntry(
            timestamp_ms=elapsed_ms,
            agent_name=agent_name,
            layer=layer,
            event_name=event_name,
            details=details,
        )
        with self._lock:
            self._trace.append(entry)

    def get_trace(self) -> list[TraceEntry]:
        with self._lock:
            return list(self._trace)

    def merge_child_trace(self, child: SharedWorkingMemory) -> None:
        """Merge a specialist subagent's trace events, thinking steps, and system prompt into this memory."""
        child_events = child.get_trace()
        child_thinking = child.get_thinking_steps()
        child_prompt = child.get_system_prompt()
        offset_ms = max(0.0, (child._start_perf - self._start_perf) * 1000.0)
        with self._lock:
            if not self._system_prompt and child_prompt:
                self._system_prompt = child_prompt
            for ev in child_events:
                self._trace.append(
                    TraceEntry(
                        timestamp_ms=round(offset_ms + ev.timestamp_ms, 3),
                        agent_name=ev.agent_name,
                        layer=ev.layer,
                        event_name=ev.event_name,
                        details=copy.deepcopy(ev.details),
                    )
                )
            for step in child_thinking:
                merged_step = copy.deepcopy(step)
                merged_step["step"] = len(self._thinking_steps) + 1
                merged_step["timestamp_ms"] = round(
                    offset_ms + float(merged_step.get("timestamp_ms") or 0.0), 3
                )
                self._thinking_steps.append(merged_step)


def get_or_create_working_memory(invocation_state: dict[str, Any] | None) -> SharedWorkingMemory:
    if invocation_state is None:
        return SharedWorkingMemory()
    existing = invocation_state.get(WORKING_MEMORY_STATE_KEY)
    if isinstance(existing, SharedWorkingMemory):
        return existing
    wm = SharedWorkingMemory()
    invocation_state[WORKING_MEMORY_STATE_KEY] = wm
    return wm

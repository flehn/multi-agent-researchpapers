"""Thread-safe shared in-session working memory, source citations, and loop trace board."""

from __future__ import annotations

import copy
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from strands import ToolContext, tool

WORKING_MEMORY_STATE_KEY = "working_memory"


@dataclass(slots=True)
class TraceEntry:
    """Single chronological event captured across hooks, middleware, or tools."""

    timestamp_ms: float
    agent_name: str
    layer: Literal["hook", "middleware", "tool"]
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
    """Request-scoped scratchpad, citation tracker, and trace board shared across agents."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._authors: dict[str, str] = {}
        self._sources: list[dict[str, Any]] = []
        self._trace: list[TraceEntry] = []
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

    def add_source(self, source: dict[str, Any]) -> None:
        with self._lock:
            self._sources.append(copy.deepcopy(source))

    def get_sources(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._sources)

    def record_trace(
        self,
        agent_name: str,
        layer: Literal["hook", "middleware", "tool"],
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


def get_or_create_working_memory(invocation_state: dict[str, Any] | None) -> SharedWorkingMemory:
    if invocation_state is None:
        return SharedWorkingMemory()
    existing = invocation_state.get(WORKING_MEMORY_STATE_KEY)
    if isinstance(existing, SharedWorkingMemory):
        return existing
    wm = SharedWorkingMemory()
    invocation_state[WORKING_MEMORY_STATE_KEY] = wm
    return wm


@tool(context=True)
def write_working_memory(
    tool_context: ToolContext,
    key: str,
    value: str,
    author: str = "agent",
) -> str:
    """Write a structured note or intermediate finding to shared working memory."""
    wm = get_or_create_working_memory(tool_context.invocation_state)
    parsed: Any
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        parsed = value
    wm.put(key, parsed, author=author)
    wm.record_trace(author, "tool", "write_working_memory", key=key)
    return json.dumps({"status": "stored", "key": key, "author": author})


@tool(context=True)
def read_working_memory(tool_context: ToolContext, key: str | None = None) -> str:
    """Read entries from shared working memory written by peer agents in this request."""
    wm = get_or_create_working_memory(tool_context.invocation_state)
    wm.record_trace("agent", "tool", "read_working_memory", key=key or "*")
    if key:
        val = wm.get(key)
        return json.dumps({"key": key, "found": val is not None, "value": val}, default=str)
    return json.dumps({"entries": wm.snapshot()}, default=str)

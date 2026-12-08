"""Strands Hook Plugin and HookProvider implementations for observability and tool quotas."""

from __future__ import annotations

from typing import Any

from strands.hooks import (
    AfterInvocationEvent,
    AfterModelCallEvent,
    AfterToolCallEvent,
    AfterToolsEvent,
    BeforeInvocationEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    BeforeToolsEvent,
    HookProvider,
    HookRegistry,
    MessageAddedEvent,
)
from strands.plugins import Plugin, hook

from app.loop.working_memory import SharedWorkingMemory, get_or_create_working_memory


class AgentLoopTracerPlugin(Plugin):
    """Observability plugin recording lifecycle events of a Strands Agent Loop."""

    name = "paper-qa:loop-tracer"

    def __init__(
        self,
        agent_name: str = "agent",
        default_working_memory: SharedWorkingMemory | None = None,
    ) -> None:
        self.agent_name = agent_name
        self._active_wm: SharedWorkingMemory | None = default_working_memory
        super().__init__()

    def _resolve_wm(self, event: Any) -> SharedWorkingMemory | None:
        inv_state = getattr(event, "invocation_state", None)
        if inv_state is not None:
            wm = get_or_create_working_memory(inv_state)
            self._active_wm = wm
            return wm
        return self._active_wm

    @hook
    def on_before_invocation(self, event: BeforeInvocationEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            wm.record_trace(
                self.agent_name,
                "hook",
                "BeforeInvocationEvent",
                initial_messages=len(event.messages or []),
            )

    @hook
    def on_message_added(self, event: MessageAddedEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            role = event.message.get("role", "unknown")
            block_types = [
                next(iter(b.keys()), "unknown") for b in event.message.get("content", [])
            ]
            wm.record_trace(
                self.agent_name,
                "hook",
                "MessageAddedEvent",
                role=role,
                blocks=block_types,
            )

    @hook
    def on_before_model_call(self, event: BeforeModelCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            wm.record_trace(
                self.agent_name,
                "hook",
                "BeforeModelCallEvent",
                projected_input_tokens=event.projected_input_tokens,
            )

    @hook
    def on_after_model_call(self, event: AfterModelCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            stop_reason = (
                event.stop_response.stop_reason if event.stop_response is not None else "error"
            )
            wm.record_trace(
                self.agent_name,
                "hook",
                "AfterModelCallEvent",
                stop_reason=stop_reason,
                has_exception=event.exception is not None,
            )

    @hook
    def on_before_tools(self, event: BeforeToolsEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            tool_names = [
                b["toolUse"]["name"]
                for b in event.message.get("content", [])
                if "toolUse" in b
            ]
            wm.record_trace(self.agent_name, "hook", "BeforeToolsEvent", tools=tool_names)

    @hook
    def on_before_tool_call(self, event: BeforeToolCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            wm.record_trace(
                self.agent_name,
                "hook",
                "BeforeToolCallEvent",
                tool_name=event.tool_use.get("name"),
                tool_use_id=event.tool_use.get("toolUseId"),
            )

    @hook
    def on_after_tool_call(self, event: AfterToolCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            wm.record_trace(
                self.agent_name,
                "hook",
                "AfterToolCallEvent",
                tool_name=event.tool_use.get("name"),
                status=event.result.get("status"),
                duration_s=round(event.duration, 4) if event.duration is not None else None,
            )

    @hook
    def on_after_tools(self, event: AfterToolsEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            wm.record_trace(
                self.agent_name,
                "hook",
                "AfterToolsEvent",
                end_turn=bool(event.end_turn),
            )

    @hook
    def on_after_invocation(self, event: AfterInvocationEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            stop_reason = event.result.stop_reason if event.result is not None else "none"
            wm.record_trace(
                self.agent_name,
                "hook",
                "AfterInvocationEvent",
                stop_reason=stop_reason,
            )


class ToolQuotaHook(HookProvider):
    """Safety HookProvider bounding the maximum number of tool calls per invocation."""

    def __init__(self, agent_name: str, max_tool_calls: int) -> None:
        self.agent_name = agent_name
        self.max_tool_calls = max_tool_calls
        self._fallback_count = 0

    def _state_key(self) -> str:
        return f"_tool_quota_count:{self.agent_name}"

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeInvocationEvent, self._reset_count)
        registry.add_callback(BeforeToolCallEvent, self._enforce_quota)

    def _reset_count(self, event: BeforeInvocationEvent) -> None:
        self._fallback_count = 0
        if event.invocation_state is not None:
            event.invocation_state[self._state_key()] = 0

    def _enforce_quota(self, event: BeforeToolCallEvent) -> None:
        key = self._state_key()
        if event.invocation_state is not None:
            count = int(event.invocation_state.get(key, 0)) + 1
            event.invocation_state[key] = count
        else:
            self._fallback_count += 1
            count = self._fallback_count

        if count > self.max_tool_calls:
            event.cancel_tool = (
                f"Tool call budget exceeded for '{self.agent_name}': "
                f"limit is {self.max_tool_calls} tool calls per invocation."
            )

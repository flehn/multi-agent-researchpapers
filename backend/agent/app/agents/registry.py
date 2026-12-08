"""Extensible SubagentSpec and SubagentRegistry for paper Q&A specialists."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from paper_core.store import PaperStore
from strands import Agent, ToolContext, tool
from strands.plugins import Plugin
from strands.types.agent import Limits
from strands.types.tools import AgentTool

from app.agents.models import ModelProviderFactory
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.working_memory import SharedWorkingMemory


@dataclass(slots=True)
class SubagentBuildContext:
    """Shared infrastructure and per-request context passed to specialist builders."""

    settings: Settings
    model_factory: ModelProviderFactory
    paper_store: PaperStore
    user_id: str
    session_id: str
    working_memory: SharedWorkingMemory
    paper_ids: list[str] | None = None


@dataclass(slots=True)
class SubagentSpec:
    """Declarative specification for registering a specialist subagent."""

    name: str
    description: str
    routing_hint: str
    system_prompt: str
    tools_builder: Callable[[SubagentBuildContext], list[Any]]
    max_turns: int | None = None
    max_total_tokens: int | None = None


class SubagentRegistry:
    """Thread-safe registry enabling pluggable specialist subagents."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._specs: dict[str, SubagentSpec] = {}

    def register(self, spec: SubagentSpec, *, overwrite: bool = True) -> None:
        with self._lock:
            if not overwrite and spec.name in self._specs:
                raise ValueError(f"Subagent '{spec.name}' is already registered.")
            self._specs[spec.name] = spec

    def list_specs(self, enabled_names: Sequence[str] | None = None) -> list[SubagentSpec]:
        with self._lock:
            if enabled_names is None:
                return list(self._specs.values())
            enabled_set = set(enabled_names)
            return [spec for name, spec in self._specs.items() if name in enabled_set]

    def build_tools(
        self,
        ctx: SubagentBuildContext,
        enabled_names: Sequence[str] | None = None,
    ) -> list[AgentTool]:
        specs = self.list_specs(enabled_names=enabled_names)
        return [self._build_single_tool(spec, ctx) for spec in specs]

    def _build_single_tool(self, spec: SubagentSpec, ctx: SubagentBuildContext) -> AgentTool:
        plugins: list[Plugin] = [
            AgentLoopTracerPlugin(agent_name=spec.name, default_working_memory=ctx.working_memory)
        ]

        subagent = Agent(
            name=spec.name,
            description=spec.description,
            model=ctx.model_factory.build(role="specialist"),
            system_prompt=spec.system_prompt,
            tools=spec.tools_builder(ctx),
            plugins=plugins,
            hooks=[
                ToolQuotaHook(
                    agent_name=spec.name,
                    max_tool_calls=ctx.settings.max_tool_calls_per_invocation,
                )
            ],
            callback_handler=None,
        )
        register_loop_middlewares(subagent, agent_name=spec.name, working_memory=ctx.working_memory)

        subagent_limits: Limits = {
            "turns": spec.max_turns or ctx.settings.subagent_max_turns,
            "total_tokens": spec.max_total_tokens or ctx.settings.max_total_tokens,
        }

        @tool(name=spec.name, description=spec.description, context=True)
        async def invoke_specialist(tool_context: ToolContext, query: str) -> str:
            """Delegate a paper research question to this specialist subagent."""
            result = await subagent.invoke_async(
                query,
                invocation_state=tool_context.invocation_state,
                cancel_signal=tool_context.cancel_signal,
                limits=subagent_limits,
            )
            return str(result).strip()

        return invoke_specialist

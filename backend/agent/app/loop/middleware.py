"""Non-mutating Strands Middleware telemetry on InvokeModelStage and ExecuteToolStage."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Callable
from typing import Any

from strands import Agent
from strands.middleware import ExecuteToolStage, InvokeModelStage
from strands.middleware.stages import ExecuteToolContext, InvokeModelContext
from strands.types._events import TypedEvent

from app.loop.hooks import extract_loaded_skills, format_system_prompt
from app.loop.working_memory import SharedWorkingMemory, get_or_create_working_memory


def register_loop_middlewares(
    agent: Agent,
    agent_name: str,
    working_memory: SharedWorkingMemory | None = None,
    safety_guard: Any | None = None,
) -> None:
    """Attach telemetry middlewares and optional safety-guard middleware on agent stages."""

    async def measure_model_invocation(
        context: InvokeModelContext,
        next_fn: Callable[[InvokeModelContext], AsyncGenerator[TypedEvent, None]],
    ) -> AsyncGenerator[TypedEvent, None]:
        wm = working_memory or get_or_create_working_memory(context.invocation_state)
        effective_prompt = format_system_prompt(
            context.system_prompt,
            getattr(context.agent, "system_prompt_content", None),
        )
        if effective_prompt:
            wm.set_system_prompt(effective_prompt)
        skills = extract_loaded_skills(context.agent)
        if skills:
            wm.set_loaded_skills(skills)
        wm.record_trace(
            agent_name,
            "middleware",
            "InvokeModelStage.Start",
            message_count=len(context.messages),
            tool_count=len(context.tool_specs),
            system_prompt_chars=len(effective_prompt),
        )
        started = time.perf_counter()
        try:
            async for event in next_fn(context):
                yield event
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            wm.record_trace(
                agent_name,
                "middleware",
                "InvokeModelStage.End",
                duration_ms=round(duration_ms, 3),
            )

    async def measure_tool_execution(
        context: ExecuteToolContext,
        next_fn: Callable[[ExecuteToolContext], AsyncGenerator[TypedEvent, None]],
    ) -> AsyncGenerator[TypedEvent, None]:
        wm = working_memory or get_or_create_working_memory(context.invocation_state)
        tool_name = context.tool_use.get("name", "unknown")
        wm.record_trace(
            agent_name,
            "middleware",
            "ExecuteToolStage.Start",
            tool_name=tool_name,
        )
        started = time.perf_counter()
        try:
            async for event in next_fn(context):
                yield event
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            wm.record_trace(
                agent_name,
                "middleware",
                "ExecuteToolStage.End",
                tool_name=tool_name,
                duration_ms=round(duration_ms, 3),
            )

    agent.add_middleware(InvokeModelStage, measure_model_invocation)
    if safety_guard is not None and callable(getattr(safety_guard, "register_middleware", None)):
        safety_guard.register_middleware(agent)
    agent.add_middleware(ExecuteToolStage, measure_tool_execution)

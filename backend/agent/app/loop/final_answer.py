"""Reserve the last step of a Q&A run for the answer.

Strands stops a run as soon as ``limits["turns"]`` is used up. If the last step was another
search, the user got no answer at all, although the evidence was already collected.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from dataclasses import replace
from typing import Any

from strands import Agent
from strands.middleware import InvokeModelStage
from strands.middleware.stages import InvokeModelContext
from strands.types._events import TypedEvent

from app.loop.working_memory import SharedWorkingMemory

ANSWER_TOOL = "present_answer"

FINAL_STEP_INSTRUCTION = (
    "<final_step>\n"
    "This is your last step for this message. Searching and reading are no longer possible. "
    "Answer the user now from what you have already found. Say plainly what you could not check "
    "or finish. Do not say that you will look something up.\n"
    "</final_step>"
)


def register_final_answer_step(
    agent: Agent,
    *,
    working_memory: SharedWorkingMemory,
    max_turns: int,
) -> None:
    """On the last allowed model call, offer only the answer tool and ask for the answer."""

    async def answer_on_last_step(
        context: InvokeModelContext,
        next_fn: Callable[[InvokeModelContext], AsyncGenerator[TypedEvent, None]],
    ) -> AsyncGenerator[TypedEvent, None]:
        # The SDK counts the turn before it calls the model, so this includes the current step.
        run = context.invocation_context
        turns_taken = int(run.usage["turns_taken"]) if run is not None else 0
        if max_turns > 1 and turns_taken >= max_turns:
            context = _as_final_step(context)
            working_memory.record_trace(
                "paper_agent",
                "middleware",
                "FinalAnswerStep",
                turn=turns_taken,
                max_turns=max_turns,
            )
        async for event in next_fn(context):
            yield event

    agent.add_middleware(InvokeModelStage, answer_on_last_step)


def _as_final_step(context: InvokeModelContext) -> InvokeModelContext:
    # ``context.messages`` is a copy, so the instruction never enters the saved conversation.
    messages: list[Any] = list(context.messages)
    block = {"text": FINAL_STEP_INSTRUCTION}
    if messages and messages[-1].get("role") == "user":
        messages[-1] = {**messages[-1], "content": [*messages[-1]["content"], block]}
    else:
        messages.append({"role": "user", "content": [block]})
    return replace(
        context,
        messages=messages,
        tool_specs=[spec for spec in context.tool_specs if spec.get("name") == ANSWER_TOOL],
        dynamic_trailing_blocks=context.dynamic_trailing_blocks + 1,
    )

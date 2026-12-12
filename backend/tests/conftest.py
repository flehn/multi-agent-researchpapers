"""Shared pytest fixtures providing a Strands Model test double emitting real StreamEvents."""

from __future__ import annotations

import json
import threading
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from typing import Any, Literal, TypeVar

from app.agents.models import ModelProviderFactory
from app.config import Settings
from pydantic import BaseModel
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

T = TypeVar("T", bound=BaseModel)
StepResponder = Callable[[Messages, list[ToolSpec], str], dict[str, Any]]


class SequenceStubModel(Model):
    """Minimal Strands Model test double emitting real Strands StreamEvents."""

    def __init__(
        self,
        *,
        steps: Sequence[dict[str, Any]] | None = None,
        responder: StepResponder | None = None,
    ) -> None:
        self._steps = list(steps or [])
        self._responder = responder
        self._cursor = 0
        self._lock = threading.Lock()
        self._config: dict[str, Any] = {
            "model_id": "test-model",
            "context_window_limit": 128_000,
        }

    def get_config(self) -> dict[str, Any]:
        return dict(self._config)

    def update_config(self, **model_config: Any) -> None:
        self._config.update(model_config)

    async def structured_output(
        self,
        output_model: type[T],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        chunks: list[str] = []
        async for ev in self.stream(prompt, system_prompt=system_prompt):
            if "contentBlockDelta" in ev:
                delta = ev["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    chunks.append(delta["text"])
        yield {"output": output_model.model_validate_json("".join(chunks))}

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        model_state: dict[str, Any] | None = None,
        dynamic_trailing_blocks: int = 0,
        cancel_signal: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        if cancel_signal is not None and cancel_signal.is_set():
            return

        specs = tool_specs or []
        if self._responder is not None:
            step = self._responder(messages, specs, system_prompt or "")
        else:
            with self._lock:
                if self._cursor < len(self._steps):
                    step = self._steps[self._cursor]
                    self._cursor += 1
                else:
                    step = {"text": "done"}

        yield {"messageStart": {"role": "assistant"}}
        thinking = step.get("thinking")
        if isinstance(thinking, str) and thinking:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"reasoningContent": {"text": thinking}}}}
            yield {"contentBlockStop": {}}
        if "tool_calls" in step:
            for call in step["tool_calls"]:
                tu_id = f"tu_{uuid.uuid4().hex[:8]}"
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"name": call["name"], "toolUseId": tu_id}}
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {"toolUse": {"input": json.dumps(call.get("input", {}))}}
                    }
                }
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            text = str(step.get("text", ""))
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

        yield {
            "metadata": {
                "usage": {"inputTokens": 25, "outputTokens": 15, "totalTokens": 40},
                "metrics": {"latencyMs": 1},
            }
        }


class StubModelFactory(ModelProviderFactory):
    """Test factory returning fresh SequenceStubModel instances per agent role."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        orchestrator_responder: StepResponder | None = None,
        specialist_responder: StepResponder | None = None,
    ) -> None:
        super().__init__(settings or Settings())
        self._orchestrator_responder = orchestrator_responder
        self._specialist_responder = specialist_responder
        self.requested_thinking_levels: list[str | None] = []
        self.requested_web_search_flags: list[bool | None] = []

    def build(
        self,
        role: Literal["orchestrator", "specialist", "download_agent"] = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        model_id_override: str | None = None,
    ) -> Model:
        del model_id_override
        self.requested_thinking_levels.append(thinking_level_override)
        self.requested_web_search_flags.append(enable_web_search)
        responder = (
            self._orchestrator_responder
            if role == "orchestrator" or self._specialist_responder is None
            else self._specialist_responder
        )
        return SequenceStubModel(responder=responder)


def latest_turn_prompt_and_results(messages: Messages) -> tuple[str, dict[str, list[str]]]:
    """Extract the latest user prompt and tool results from Strands messages."""
    start = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if any("text" in b for b in content) and not any("toolResult" in b for b in content):
            start = idx

    turn = messages[start:]
    prompt = ""
    if turn:
        prompt = "\n".join(b["text"] for b in turn[0].get("content", []) if "text" in b)

    id_to_name: dict[str, str] = {}
    results: dict[str, list[str]] = {}
    for msg in turn:
        for block in msg.get("content", []):
            if "toolUse" in block:
                tu = block["toolUse"]
                id_to_name[tu.get("toolUseId", "")] = tu.get("name", "")
            elif "toolResult" in block:
                tr = block["toolResult"]
                name = id_to_name.get(tr.get("toolUseId", ""), "unknown")
                texts = [
                    item["text"]
                    for item in tr.get("content", [])
                    if isinstance(item, dict) and "text" in item
                ]
                results.setdefault(name, []).append("\n".join(texts))
    return prompt, results

"""Strands Hook Plugin and HookProvider implementations for observability and tool quotas."""

from __future__ import annotations

from typing import Any

from paper_core.agent_loop import describe_tool_lineage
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


def format_system_prompt(system_prompt: Any, system_prompt_content: Any = None) -> str:
    """Normalize Strands system_prompt (str or SystemContentBlock list) to plain text."""
    if isinstance(system_prompt, str) and system_prompt.strip():
        return system_prompt.strip()
    blocks = system_prompt if isinstance(system_prompt, list) else system_prompt_content
    if isinstance(blocks, list):
        parts: list[str] = []
        for block in blocks:
            if isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
            elif isinstance(block, str) and block.strip():
                parts.append(block.strip())
        if parts:
            return "\n\n".join(parts)
    return ""


def extract_loaded_skills(agent: Any) -> list[dict[str, Any]]:
    """Inspect attached Strands AgentSkills plugins and agent state for loaded & activated skills."""
    if agent is None:
        return []

    skills_by_name: dict[str, dict[str, Any]] = {}
    activated_order: list[str] = []

    plugin_registry = getattr(agent, "_plugin_registry", None)
    plugins_map = getattr(plugin_registry, "_plugins", None)
    plugins = list(plugins_map.values()) if isinstance(plugins_map, dict) else []

    for plugin in plugins:
        get_available = getattr(plugin, "get_available_skills", None)
        get_activated = getattr(plugin, "get_activated_skills", None)
        if not callable(get_available):
            continue

        try:
            activated = list(get_activated(agent)) if callable(get_activated) else []
        except Exception:
            activated = []
        for name in activated:
            name_str = str(name)
            if name_str and name_str not in activated_order:
                activated_order.append(name_str)

        try:
            available = list(get_available(agent))
        except Exception:
            try:
                available = list(get_available())
            except Exception:
                available = []

        for skill in available:
            name = str(getattr(skill, "name", "") or "").strip()
            if not name:
                continue
            skill_path = getattr(skill, "path", None)
            source = str(skill_path / "SKILL.md") if skill_path is not None else "inline"
            allowed_tools = getattr(skill, "allowed_tools", None)
            instructions = str(getattr(skill, "instructions", "") or "")
            skills_by_name[name] = {
                "name": name,
                "description": str(getattr(skill, "description", "") or ""),
                "status": "activated" if name in activated_order else "available",
                "source": source,
                "allowed_tools": [str(t) for t in allowed_tools] if allowed_tools else [],
                "instructions": instructions[:4000],
            }

    # Also check agent.state["agent_skills"] for activated skill names not already listed
    agent_state = getattr(agent, "state", None)
    if agent_state is not None and hasattr(agent_state, "get"):
        try:
            state_data = agent_state.get("agent_skills")
        except Exception:
            state_data = None
        if isinstance(state_data, dict):
            for name in state_data.get("activated_skills", []) or []:
                name_str = str(name).strip()
                if not name_str:
                    continue
                if name_str in skills_by_name:
                    skills_by_name[name_str]["status"] = "activated"
                else:
                    skills_by_name[name_str] = {
                        "name": name_str,
                        "description": "",
                        "status": "activated",
                        "source": "agent_state",
                        "allowed_tools": [],
                        "instructions": "",
                    }

    # Present activated skills first, preserving discovery order within each group
    entries = list(skills_by_name.values())
    entries.sort(key=lambda s: (0 if s.get("status") == "activated" else 1, s.get("name", "")))
    return entries


def extract_reasoning_from_message(message: Any) -> tuple[list[str], bool]:
    """Extract plain-text reasoning blocks (and redacted flag) from an assistant Message."""
    if not isinstance(message, dict):
        return [], False
    content = message.get("content")
    if not isinstance(content, list):
        return [], False

    texts: list[str] = []
    has_redacted = False
    for block in content:
        if not isinstance(block, dict):
            continue
        rc = block.get("reasoningContent")
        if not isinstance(rc, dict):
            continue
        if "redactedContent" in rc and rc["redactedContent"] is not None:
            has_redacted = True
        rt = rc.get("reasoningText")
        text = ""
        if isinstance(rt, dict) and isinstance(rt.get("text"), str):
            text = rt["text"].strip()
        elif isinstance(rc.get("text"), str):
            text = rc["text"].strip()
        if text:
            texts.append(text)
    return texts, has_redacted


def extract_notebooks(agent: Any) -> dict[str, str]:
    """Read session-persisted Strands notebook contents from ``agent.state['notebooks']``."""
    if agent is None:
        return {}
    agent_state = getattr(agent, "state", None)
    if agent_state is None or not hasattr(agent_state, "get"):
        return {}
    try:
        raw = agent_state.get("notebooks")
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if isinstance(k, str)}


def _json_safe_preview(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return str(value)[:500]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 4000 else f"{value[:4000]}... (+{len(value) - 4000} chars)"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, dict):
        return {
            str(k): _json_safe_preview(v, depth=depth + 1)
            for k, v in list(value.items())[:50]
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_preview(item, depth=depth + 1) for item in value[:50]]
    return str(value)[:500]


def extract_session_state(agent: Any, invocation_state: Any = None) -> dict[str, Any]:
    """Capture Strands ``agent.state``, ``invocation_state`` (ctx), and conversation context."""
    snapshot: dict[str, Any] = {}

    if agent is not None:
        agent_state = getattr(agent, "state", None)
        if agent_state is not None and hasattr(agent_state, "get"):
            try:
                all_state = agent_state.get()
            except Exception:
                all_state = None
            if isinstance(all_state, dict):
                # Exclude `notebooks` since it has its own dedicated inspector panel
                filtered = {
                    str(k): _json_safe_preview(v)
                    for k, v in all_state.items()
                    if k != "notebooks"
                }
                if filtered:
                    snapshot["agent_state"] = filtered

        messages = getattr(agent, "messages", None)
        if isinstance(messages, list):
            role_counts: dict[str, int] = {}
            for msg in messages:
                if isinstance(msg, dict):
                    role = str(msg.get("role") or "unknown")
                    role_counts[role] = role_counts.get(role, 0) + 1
            conv_info: dict[str, Any] = {
                "message_count": len(messages),
                "roles": role_counts,
            }
            conv_mgr = getattr(agent, "conversation_manager", None)
            if conv_mgr is not None:
                conv_info["manager"] = type(conv_mgr).__name__
                summary_msg = getattr(conv_mgr, "_summary_message", None)
                if summary_msg is not None:
                    conv_info["has_summary"] = True
            snapshot["conversation"] = conv_info

    if isinstance(invocation_state, dict):
        skip_keys = {
            "working_memory",
            "system_prompt",
            "agent",
            "model",
            "event_loop_cycle_trace",
            "event_loop_cycle_span",
        }
        ctx: dict[str, Any] = {}
        for k, v in invocation_state.items():
            key_str = str(k)
            if key_str in skip_keys:
                continue
            if key_str == "messages" and isinstance(v, list):
                ctx["messages_summary"] = {
                    "count": len(v),
                    "roles": [
                        str(m.get("role", "?"))
                        for m in v[-12:]
                        if isinstance(m, dict)
                    ],
                }
                continue
            if key_str == "tool_config" and isinstance(v, dict):
                tools_list = v.get("tools") if isinstance(v.get("tools"), list) else []
                tool_names = []
                for item in tools_list:
                    if isinstance(item, dict):
                        spec = item.get("toolSpec")
                        if isinstance(spec, dict) and spec.get("name"):
                            tool_names.append(str(spec["name"]))
                ctx["tool_config_summary"] = {
                    "tool_count": len(tools_list),
                    "tool_names": tool_names[:40],
                }
                continue
            ctx[key_str] = _json_safe_preview(v)
        if ctx:
            snapshot["invocation_context"] = ctx

    return snapshot


class AgentLoopTracerPlugin(Plugin):
    """Observability plugin recording lifecycle events, prompts, skills, notebooks, and state."""

    name = "paper-qa:loop-tracer"

    def __init__(
        self,
        agent_name: str = "agent",
        default_working_memory: SharedWorkingMemory | None = None,
    ) -> None:
        self.agent_name = agent_name
        self._active_wm: SharedWorkingMemory | None = default_working_memory
        self._model_cycle: int = 0
        super().__init__()

    def _resolve_wm(self, event: Any) -> SharedWorkingMemory | None:
        inv_state = getattr(event, "invocation_state", None)
        if inv_state is not None:
            wm = get_or_create_working_memory(inv_state)
            self._active_wm = wm
            return wm
        return self._active_wm

    def _sync_agent_context(self, event: Any, wm: SharedWorkingMemory) -> None:
        agent = getattr(event, "agent", None)
        if agent is None:
            return
        prompt_text = format_system_prompt(
            getattr(agent, "system_prompt", None),
            getattr(agent, "system_prompt_content", None),
        )
        if prompt_text:
            wm.set_system_prompt(prompt_text)
        skills = extract_loaded_skills(agent)
        if skills:
            wm.set_loaded_skills(skills)
        notebooks = extract_notebooks(agent)
        if notebooks:
            wm.set_notebooks(notebooks)
        session_state = extract_session_state(agent, getattr(event, "invocation_state", None))
        if session_state:
            wm.set_session_state(session_state)

    @hook
    def on_before_invocation(self, event: BeforeInvocationEvent) -> None:
        self._model_cycle = 0
        wm = self._resolve_wm(event)
        if wm is not None:
            self._sync_agent_context(event, wm)
            agent = getattr(event, "agent", None)
            sandbox_obj = getattr(agent, "sandbox", None) if agent is not None else None
            wm.record_trace(
                self.agent_name,
                "hook",
                "BeforeInvocationEvent",
                initial_messages=len(event.messages or []),
                system_prompt_chars=len(wm.get_system_prompt()),
                loaded_skills_count=len(wm.get_loaded_skills()),
                sandbox=type(sandbox_obj).__name__ if sandbox_obj is not None else None,
            )

    @staticmethod
    def _summarize_message_text(message: Any, *, max_chars: int = 420) -> str:
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        if not isinstance(content, list):
            return ""
        parts: list[str] = []
        for block in content[:10]:
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str) and block["text"].strip():
                parts.append(block["text"].strip())
            elif isinstance(block.get("toolUse"), dict):
                tu = block["toolUse"]
                parts.append(f"[toolUse:{tu.get('name', 'tool')}]")
            elif isinstance(block.get("toolResult"), dict):
                tr = block["toolResult"]
                parts.append(f"[toolResult:{tr.get('status', 'ok')}]")
            elif "document" in block:
                parts.append("[document]")
            elif "image" in block:
                parts.append("[image]")
        joined = " ".join(parts).strip()
        if len(joined) > max_chars:
            return f"{joined[:max_chars]}..."
        return joined

    @hook
    def on_message_added(self, event: MessageAddedEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            role = event.message.get("role", "unknown")
            block_types = [
                next(iter(b.keys()), "unknown") for b in event.message.get("content", [])
            ]
            preview = self._summarize_message_text(event.message, max_chars=360)
            extra: dict[str, Any] = {}
            if preview:
                extra["content_preview"] = preview
            wm.record_trace(
                self.agent_name,
                "hook",
                "MessageAddedEvent",
                role=role,
                blocks=block_types,
                **extra,
            )

    @hook
    def on_before_model_call(self, event: BeforeModelCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            self._sync_agent_context(event, wm)
            wm.record_trace(
                self.agent_name,
                "hook",
                "BeforeModelCallEvent",
                projected_input_tokens=event.projected_input_tokens,
            )

    @hook
    def on_after_model_call(self, event: AfterModelCallEvent) -> None:
        self._model_cycle += 1
        wm = self._resolve_wm(event)
        if wm is not None:
            stop_reason = (
                event.stop_response.stop_reason if event.stop_response is not None else "error"
            )
            has_thinking = False
            output_text_preview = ""
            tool_uses_summary: list[dict[str, Any]] = []
            if event.stop_response is not None and event.stop_response.message is not None:
                message = event.stop_response.message
                reasoning_texts, has_redacted = extract_reasoning_from_message(message)
                text_parts: list[str] = []
                next_tools: list[str] = []
                for b in message.get("content", []):
                    if not isinstance(b, dict):
                        continue
                    if isinstance(b.get("text"), str) and b["text"].strip():
                        text_parts.append(b["text"].strip())
                    if "toolUse" in b and isinstance(b["toolUse"], dict):
                        tu = b["toolUse"]
                        tname = str(tu.get("name") or "tool")
                        next_tools.append(tname)
                        tool_uses_summary.append(
                            {
                                "tool_use_id": str(tu.get("toolUseId") or ""),
                                "name": tname,
                                "input": self._summarize_tool_input(tu.get("input")),
                            }
                        )
                joined_text = "\n".join(text_parts).strip()
                output_text_preview = (
                    f"{joined_text[:600]}..." if len(joined_text) > 600 else joined_text
                )
                if reasoning_texts or has_redacted:
                    has_thinking = True
                    wm.record_thinking_step(
                        agent_name=self.agent_name,
                        text="\n\n".join(reasoning_texts),
                        cycle=self._model_cycle,
                        phase="model_reasoning",
                        stop_reason=str(stop_reason),
                        next_tools=next_tools,
                        redacted=bool(has_redacted and not reasoning_texts),
                    )
            extra: dict[str, Any] = {"cycle": self._model_cycle}
            if output_text_preview:
                extra["output_text_preview"] = output_text_preview
            if tool_uses_summary:
                extra["tool_uses"] = tool_uses_summary[:12]
            wm.record_trace(
                self.agent_name,
                "hook",
                "AfterModelCallEvent",
                stop_reason=stop_reason,
                has_exception=event.exception is not None,
                has_thinking=has_thinking,
                **extra,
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

    @staticmethod
    def _summarize_tool_input(raw_input: Any) -> dict[str, Any] | None:
        if not isinstance(raw_input, dict) or not raw_input:
            return None
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(raw_input.items()):
            if idx >= 8:
                out["..."] = f"+{len(raw_input) - idx} more"
                break
            if isinstance(v, str):
                out[str(k)] = v if len(v) <= 220 else f"{v[:220]}..."
            elif isinstance(v, (int, float, bool)) or v is None:
                out[str(k)] = v
            elif isinstance(v, list):
                out[str(k)] = [
                    (x[:80] + "...") if isinstance(x, str) and len(x) > 80 else x
                    for x in v[:6]
                ] if len(v) <= 6 else f"[{len(v)} items]"
            else:
                s = str(v)
                out[str(k)] = s if len(s) <= 160 else f"{s[:160]}..."
        return out

    @staticmethod
    def _summarize_tool_result(result: Any) -> str:
        if not isinstance(result, dict):
            return ""
        content = result.get("content")
        if not isinstance(content, list):
            return ""
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str) and block["text"].strip():
                parts.append(block["text"].strip())
            elif "json" in block and block["json"] is not None:
                parts.append(str(block["json"]))
            elif "image" in block:
                parts.append("[image]")
            elif "document" in block:
                parts.append("[document]")
        joined = " ".join(parts).strip()
        if len(joined) > 320:
            return f"{joined[:320]}..."
        return joined

    @hook
    def on_before_tool_call(self, event: BeforeToolCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            tool_name = str(event.tool_use.get("name") or "")
            tool_input = self._summarize_tool_input(event.tool_use.get("input"))
            agent = getattr(event, "agent", None)
            sandbox_obj = getattr(agent, "sandbox", None) if agent is not None else None
            lineage = describe_tool_lineage(
                tool_name,
                sandbox_name=type(sandbox_obj).__name__ if sandbox_obj is not None else None,
            )
            extra: dict[str, Any] = {
                "cycle": self._model_cycle,
                "execution_location": lineage.execution_location,
                "execution_category": lineage.execution_category,
            }
            if tool_input is not None:
                extra["tool_input"] = tool_input
            wm.record_trace(
                self.agent_name,
                "hook",
                "BeforeToolCallEvent",
                tool_name=tool_name,
                tool_use_id=event.tool_use.get("toolUseId"),
                **extra,
            )

    @hook
    def on_after_tool_call(self, event: AfterToolCallEvent) -> None:
        wm = self._resolve_wm(event)
        if wm is not None:
            tool_name = str(event.tool_use.get("name") or "")
            preview = self._summarize_tool_result(event.result)
            agent = getattr(event, "agent", None)
            sandbox_obj = getattr(agent, "sandbox", None) if agent is not None else None
            lineage = describe_tool_lineage(
                tool_name,
                sandbox_name=type(sandbox_obj).__name__ if sandbox_obj is not None else None,
            )
            extra: dict[str, Any] = {
                "cycle": self._model_cycle,
                "tool_use_id": event.tool_use.get("toolUseId"),
                "execution_location": lineage.execution_location,
                "execution_category": lineage.execution_category,
                "response_storage": lineage.response_storage,
            }
            if preview:
                extra["result_preview"] = preview
            wm.record_trace(
                self.agent_name,
                "hook",
                "AfterToolCallEvent",
                tool_name=tool_name,
                status=event.result.get("status"),
                duration_s=round(event.duration, 4) if event.duration is not None else None,
                **extra,
            )
            if tool_name in {"skills", "notebook", "todo_write", "compact_context"}:
                self._sync_agent_context(event, wm)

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
            self._sync_agent_context(event, wm)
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
        if event.invocation_state is not None:
            # Preserve cumulative count across GoalLoop resumes sharing the same invocation_state.
            event.invocation_state.setdefault(self._state_key(), 0)
        else:
            self._fallback_count = 0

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


class PresentAnswerEndTurnHook(Plugin):
    """Halt the agent loop immediately after ``present_answer`` succeeds.

    ``present_answer`` already populates the full structured UI card (including ``short_answer``).
    Ending the turn via ``AfterToolsEvent.end_turn`` eliminates an extra LLM round-trip (and any
    compaction triggered by it) that previously existed only to generate a 1-sentence closing line.
    """

    name = "paper-qa:present-answer-end-turn"
    _STATE_KEY = "_present_answer_end_turn_text"

    @hook
    def on_before_tools(self, event: BeforeToolsEvent) -> None:
        if isinstance(event.invocation_state, dict):
            event.invocation_state.pop(self._STATE_KEY, None)

    @hook
    def on_after_tool_call(self, event: AfterToolCallEvent) -> None:
        if event.tool_use.get("name") != "present_answer":
            return
        if event.exception is not None or event.cancel_message:
            return
        result = event.result
        if not isinstance(result, dict) or result.get("status") != "success":
            return
        if not isinstance(event.invocation_state, dict):
            return
        wm = get_or_create_working_memory(event.invocation_state)
        raw_sa = wm.get("structured_answer")
        if isinstance(raw_sa, dict):
            short = str(raw_sa.get("short_answer") or "").strip()
            if short:
                event.invocation_state[self._STATE_KEY] = short

    @hook
    def on_after_tools(self, event: AfterToolsEvent) -> None:
        if event.end_turn:
            return
        if not isinstance(event.invocation_state, dict):
            return
        closing_text = event.invocation_state.pop(self._STATE_KEY, None)
        if isinstance(closing_text, str) and closing_text:
            event.end_turn = closing_text


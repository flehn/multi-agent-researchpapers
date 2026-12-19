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


def _compact_message_preview(message: Any) -> dict[str, Any]:
    """Produce a compact, DynamoDB-safe preview of a single conversation message."""
    if not isinstance(message, dict):
        text = str(message)
        return {"role": "unknown", "blocks": ["raw"], "chars": len(text), "preview": text[:240]}
    role = str(message.get("role") or "unknown")
    content = message.get("content")
    if not isinstance(content, list):
        text = str(content or "")
        return {"role": role, "blocks": ["text"], "chars": len(text), "preview": text[:240]}
    blocks: list[str] = []
    parts: list[str] = []
    chars = 0
    for block in content[:12]:
        if not isinstance(block, dict):
            s = str(block)
            blocks.append("raw")
            chars += len(s)
            continue
        bkey = next(iter(block.keys()), "unknown")
        blocks.append(str(bkey))
        if isinstance(block.get("text"), str):
            t = block["text"].strip()
            chars += len(t)
            if t:
                parts.append(t)
        elif isinstance(block.get("injected"), dict):
            t = str(block["injected"].get("text") or "").strip()
            chars += len(t)
            if t:
                parts.append(t)
        elif isinstance(block.get("toolUse"), dict):
            tu = block["toolUse"]
            name = str(tu.get("name") or "tool")
            chars += len(str(tu))
            parts.append(f"[toolUse:{name}]")
        elif isinstance(block.get("toolResult"), dict):
            tr = block["toolResult"]
            status = str(tr.get("status") or "ok")
            tr_parts: list[str] = []
            for sub in tr.get("content", []) or []:
                if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                    chars += len(sub["text"])
                    tr_parts.append(sub["text"].strip())
                elif isinstance(sub, dict) and ("image" in sub or "document" in sub):
                    chars += 4800
                    tr_parts.append("[binary]")
            snippet = " ".join(tr_parts)[:160]
            parts.append(f"[toolResult:{status}] {snippet}".strip())
        elif "image" in block or "document" in block:
            chars += 4800
            parts.append(f"[{bkey}]")
    joined = " | ".join(parts).strip()
    if len(joined) > 260:
        joined = f"{joined[:260]}..."
    return {"role": role, "blocks": blocks[:8], "chars": chars, "preview": joined}


def _estimate_context_tokens(messages: list[Any], system_prompt: str) -> int:
    total_chars = len(system_prompt)
    for msg in messages:
        total_chars += int(_compact_message_preview(msg).get("chars") or 0)
    return max(1, total_chars // 4)


def _compact_ctx_snapshot(agent: Any) -> dict[str, Any]:
    """Capture a lightweight per-cycle snapshot of Strands agent.state (ctx)."""
    state = getattr(agent, "state", None)
    if state is None or not hasattr(state, "get"):
        return {}
    try:
        raw = state.get()
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in list(raw.items())[:20]:
        key = str(k)
        if key == "notebooks" and isinstance(v, dict):
            out["notebooks"] = {str(nk): f"{len(str(nv))} chars" for nk, nv in list(v.items())[:10]}
        elif key == "ctx_archive" and isinstance(v, dict):
            out["ctx_archive"] = {
                str(ak): (
                    str(av.get("summary") or "")[:140]
                    if isinstance(av, dict)
                    else str(av)[:140]
                )
                for ak, av in list(v.items())[:15]
            }
        elif key == "todos" and isinstance(v, list):
            out["todos"] = [
                {
                    "content": str(item.get("content") or "")[:100],
                    "status": str(item.get("status") or "pending"),
                }
                for item in v[:12]
                if isinstance(item, dict)
            ]
        elif isinstance(v, (dict, list)):
            out[key] = v if len(str(v)) <= 500 else f"{str(v)[:500]}..."
        else:
            out[key] = v if len(str(v)) <= 240 else f"{str(v)[:240]}..."
    return out


def register_loop_middlewares(
    agent: Agent,
    agent_name: str,
    working_memory: SharedWorkingMemory | None = None,
    safety_guard: Any | None = None,
) -> None:
    """Attach telemetry middlewares and optional safety-guard middleware on agent stages."""
    cycle_state = {"count": 0}

    async def measure_model_invocation(
        context: InvokeModelContext,
        next_fn: Callable[[InvokeModelContext], AsyncGenerator[TypedEvent, None]],
    ) -> AsyncGenerator[TypedEvent, None]:
        cycle_state["count"] += 1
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

        tool_names: list[str] = []
        for spec in list(context.tool_specs or [])[:40]:
            if isinstance(spec, dict):
                name = spec.get("name") or (
                    spec.get("toolSpec", {}).get("name")
                    if isinstance(spec.get("toolSpec"), dict)
                    else None
                )
                if name:
                    tool_names.append(str(name))

        model_obj = getattr(context.agent, "model", None)
        model_cfg = getattr(model_obj, "config", None)
        resolved_model_id = (
            str(model_cfg.get("model_id") or "")
            if isinstance(model_cfg, dict)
            else str(getattr(model_obj, "model_id", "") or "")
        )
        raw_limit = getattr(model_obj, "context_window_limit", None)
        latest_budget = wm.get("latest_context_budget")
        tokens_used: int | None = None
        context_window_limit: int | None = (
            int(raw_limit) if isinstance(raw_limit, (int, float)) and raw_limit > 0 else None
        )
        utilization_pct: float | None = None
        if (
            agent_name == "paper_agent"
            and isinstance(latest_budget, dict)
            and isinstance(latest_budget.get("tokens_used"), (int, float))
        ):
            tokens_used = int(latest_budget["tokens_used"])
            if isinstance(latest_budget.get("context_window_limit"), (int, float)):
                context_window_limit = int(latest_budget["context_window_limit"])
            if isinstance(latest_budget.get("utilization_pct"), (int, float)):
                utilization_pct = float(latest_budget["utilization_pct"])
        if tokens_used is None:
            tokens_used = _estimate_context_tokens(list(context.messages or []), effective_prompt)
            if context_window_limit:
                utilization_pct = round((tokens_used / max(1, context_window_limit)) * 100.0, 1)

        msgs_list = list(context.messages or [])
        msgs_preview = [_compact_message_preview(m) for m in msgs_list[-8:]]
        ctx_snap = _compact_ctx_snapshot(context.agent)
        wm_snap_raw = wm.snapshot()
        wm_snap = {
            str(k): {
                "author": str(v.get("author") or "unknown"),
                "preview": str(v.get("value"))[:180],
            }
            for k, v in list(wm_snap_raw.items())[:16]
        }

        wm.record_trace(
            agent_name,
            "middleware",
            "InvokeModelStage.Start",
            cycle=cycle_state["count"],
            model_id=resolved_model_id,
            message_count=len(msgs_list),
            tool_count=len(context.tool_specs),
            available_tools=tool_names,
            system_prompt_chars=len(effective_prompt),
            tokens_used=tokens_used,
            context_window_limit=context_window_limit,
            utilization_pct=utilization_pct,
            messages_preview=msgs_preview,
            ctx_snapshot=ctx_snap,
            working_memory_snapshot=wm_snap,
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
                cycle=cycle_state["count"],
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

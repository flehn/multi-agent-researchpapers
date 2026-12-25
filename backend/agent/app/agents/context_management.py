"""Per-turn context budget injection, model-callable context compaction, and ctx state outsourcing.

Reuses Strands SDK primitives:
- ``strands.vended_plugins.context_injector.ContextInjector`` (`trigger="everyTurn"`) to inject
  real-time token usage, context window limit, utilization %, turn budget, and pointers to
  outsourced ctx state (`agent.state["ctx_archive"]`), notebooks, and goal todos on every turn.
- ``strands.agent.conversation_manager.SummarizingConversationManager.reduce_context`` inside the
  model-callable ``compact_context`` tool after archiving structured findings/pointers into
  ``agent.state["ctx_archive"]`` so the model never loses track of where information lives.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from strands import ToolContext, tool
from strands.agent.conversation_manager import SummarizingConversationManager
from strands.agent.invocation_context import _create_auxiliary_invocation_context
from strands.injection.types import InjectionContext
from strands.vended_plugins.context_injector import ContextInjector

from app.agents.tool_names import COMPACT_CONTEXT_TOOL, READ_CONTEXT_STATE_TOOL
from app.loop.hooks import extract_notebooks, extract_session_state, format_system_prompt
from app.loop.working_memory import SharedWorkingMemory, get_or_create_working_memory

logger = logging.getLogger("app.context_management")

CTX_ARCHIVE_STATE_KEY = "ctx_archive"
CTX_BUDGET_STATE_KEY = "context_budget"
CONTEXT_BUDGET_INJECTOR_NAME = "paper-qa:context-budget"
CURRENT_TIME_INJECTOR_NAME = "paper-qa:current-time"

MAX_ARCHIVE_ENTRIES = 50
MAX_ARCHIVE_VALUE_CHARS = 24_000
MAX_PREVIEW_CHARS = 140


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """Recursively coerce arbitrary Python objects into JSON-safe values."""
    if depth > 5:
        return str(value)[:MAX_ARCHIVE_VALUE_CHARS]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= MAX_ARCHIVE_VALUE_CHARS:
            return value
        return f"{value[:MAX_ARCHIVE_VALUE_CHARS]}... (+{len(value) - MAX_ARCHIVE_VALUE_CHARS} chars)"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, dict):
        return {
            str(k): _json_safe(v, depth=depth + 1)
            for k, v in list(value.items())[:MAX_ARCHIVE_ENTRIES]
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth=depth + 1) for item in value[:100]]
    return str(value)[:MAX_ARCHIVE_VALUE_CHARS]


def _short_preview(value: Any, max_chars: int = MAX_PREVIEW_CHARS) -> str:
    """Produce a single-line human-readable preview for a ctx archive entry."""
    if isinstance(value, dict):
        summary = value.get("summary")
        if isinstance(summary, str) and summary.strip():
            raw = summary.strip()
        else:
            raw = json.dumps(value, ensure_ascii=False, default=str)
    elif isinstance(value, str):
        raw = value.strip()
    else:
        raw = json.dumps(value, ensure_ascii=False, default=str)
    single_line = " ".join(raw.split())
    if len(single_line) <= max_chars:
        return single_line
    return f"{single_line[: max_chars - 3]}..."


def _heuristic_estimate_tokens(messages: list[Any], system_prompt: str = "") -> int:
    """Fallback token estimator (~4 chars/token) when a model lacks ``count_tokens``."""
    chars = len(system_prompt)
    for msg in messages:
        if not isinstance(msg, dict):
            chars += len(str(msg))
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            chars += len(str(content or ""))
            continue
        for block in content:
            if not isinstance(block, dict):
                chars += len(str(block))
                continue
            if "text" in block and isinstance(block["text"], str):
                chars += len(block["text"])
            elif "injected" in block and isinstance(block["injected"], dict):
                chars += len(str(block["injected"].get("text") or ""))
            elif "toolUse" in block:
                chars += len(json.dumps(block["toolUse"], default=str))
            elif "toolResult" in block:
                tr = block["toolResult"]
                if isinstance(tr, dict):
                    for item in tr.get("content", []) or []:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            chars += len(item["text"])
                        elif isinstance(item, dict) and ("image" in item or "document" in item):
                            # Approximate visual/document token footprint (~1200 tokens -> 4800 chars)
                            chars += 4800
                        else:
                            chars += len(str(item))
            elif "image" in block or "document" in block:
                chars += 4800
            else:
                chars += len(str(block))
    return max(1, chars // 4)


def _read_agent_state_dict(agent: Any, key: str) -> dict[str, Any]:
    state = getattr(agent, "state", None)
    if state is None or not hasattr(state, "get"):
        return {}
    try:
        raw = state.get(key)
    except Exception:
        return {}
    return dict(raw) if isinstance(raw, dict) else {}


def _read_agent_todos(agent: Any) -> list[dict[str, Any]]:
    state = getattr(agent, "state", None)
    if state is None or not hasattr(state, "get"):
        return []
    try:
        raw = state.get("todos")
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def summarize_todos(todos: list[dict[str, Any]]) -> dict[str, Any]:
    """Return status counts and open task labels for a Strands Todos list."""
    completed = 0
    in_progress: list[str] = []
    pending: list[str] = []
    for item in todos:
        status = str(item.get("status") or "pending").strip().lower()
        label = str(item.get("content") or item.get("activeForm") or "").strip()
        if status == "completed":
            completed += 1
        elif status == "in_progress":
            in_progress.append(label or "(untitled task)")
        else:
            pending.append(label or "(untitled task)")
    return {
        "total": len(todos),
        "completed": completed,
        "in_progress": len(in_progress),
        "pending": len(pending),
        "open_tasks": [*in_progress, *pending],
    }


def build_ctx_archive_index(archive: dict[str, Any]) -> dict[str, str]:
    """Return a compact map of ``ctx_archive`` key -> short description preview."""
    index: dict[str, str] = {}
    for key, entry in archive.items():
        index[str(key)] = _short_preview(entry)
    return index


async def compute_context_budget(
    agent: Any,
    *,
    messages: list[Any] | None = None,
    default_limit: int = 1_048_576,
    current_turn: int = 0,
    max_turns: int = 8,
    deep_mode: bool = False,
    compaction_threshold: float = 0.85,
    advisory_threshold: float = 0.70,
) -> dict[str, Any]:
    """Compute current context token usage, window limit, utilization %, and ctx state index."""
    msgs = list(messages) if messages is not None else list(getattr(agent, "messages", []) or [])
    sys_prompt = format_system_prompt(
        getattr(agent, "system_prompt", None),
        getattr(agent, "system_prompt_content", None),
    )
    model = getattr(agent, "model", None)
    raw_limit = getattr(model, "context_window_limit", None) if model is not None else None
    context_window_limit = int(raw_limit) if isinstance(raw_limit, (int, float)) and raw_limit > 0 else int(default_limit)

    used_tokens: int | None = None
    count_fn = getattr(model, "count_tokens", None) if model is not None else None
    if callable(count_fn):
        try:
            maybe = count_fn(
                msgs,
                system_prompt=sys_prompt or None,
            )
            if asyncio.iscoroutine(maybe):
                maybe = await maybe
            if isinstance(maybe, (int, float)) and maybe >= 0:
                used_tokens = int(maybe)
        except Exception:
            used_tokens = None

    if used_tokens is None:
        used_tokens = _heuristic_estimate_tokens(msgs, sys_prompt)

    ratio = used_tokens / max(1, context_window_limit)
    utilization_pct = round(ratio * 100.0, 1)
    remaining_tokens = max(0, context_window_limit - used_tokens)

    archive = _read_agent_state_dict(agent, CTX_ARCHIVE_STATE_KEY)
    notebooks = extract_notebooks(agent)
    todos_summary = summarize_todos(_read_agent_todos(agent))

    return {
        "tokens_used": used_tokens,
        "context_window_limit": context_window_limit,
        "utilization_ratio": round(ratio, 4),
        "utilization_pct": utilization_pct,
        "remaining_tokens": remaining_tokens,
        "message_count": len(msgs),
        "turn": current_turn,
        "max_turns": max_turns,
        "deep_mode": bool(deep_mode),
        "advisory_threshold_pct": round(advisory_threshold * 100.0, 1),
        "auto_compaction_threshold_pct": round(compaction_threshold * 100.0, 1),
        "ctx_archive_index": build_ctx_archive_index(archive),
        "notebooks": sorted(notebooks.keys()),
        "todos_summary": todos_summary,
    }


def format_context_budget_block(budget: dict[str, Any]) -> str:
    """Format a compact ``<context_budget>`` XML block injected before each model call."""
    used = int(budget["tokens_used"])
    limit = int(budget["context_window_limit"])
    pct = float(budget["utilization_pct"])
    remaining = int(budget["remaining_tokens"])
    turn = int(budget["turn"])
    max_turns = int(budget["max_turns"])
    deep_mode = bool(budget["deep_mode"])
    advisory_pct = float(budget["advisory_threshold_pct"])
    auto_pct = float(budget["auto_compaction_threshold_pct"])

    lines: list[str] = [
        "<context_budget>",
        (
            f"tokens_used: {used:,} / {limit:,} ({pct:.1f}% used, {remaining:,} remaining)"
        ),
        f"turn: {turn} / {max_turns} (deep_mode={'true' if deep_mode else 'false'})",
        (
            "turn_use: tool calls made together cost one turn. Call `todo_write` in the same turn "
            "as your next searches or reads, not on its own."
        ),
        f"auto_compaction_safety_net: {auto_pct:.0f}%",
    ]

    if pct >= advisory_pct:
        lines.append(
            f"action_recommended: Context usage is {pct:.1f}% (>= {advisory_pct:.0f}%). "
            f"Call `{COMPACT_CONTEXT_TOOL}` now to archive important findings/state into ctx state "
            "and compact older conversation messages."
        )

    archive_index = budget.get("ctx_archive_index") or {}
    if isinstance(archive_index, dict) and archive_index:
        preview_items = [f'{k}: "{v}"' for k, v in list(archive_index.items())[:12]]
        extra = f" (+{len(archive_index) - 12} more)" if len(archive_index) > 12 else ""
        lines.append(
            f"ctx_state_archive (read via `{READ_CONTEXT_STATE_TOOL}`): "
            + "; ".join(preview_items)
            + extra
        )

    notebooks = budget.get("notebooks") or []
    if isinstance(notebooks, list) and notebooks:
        lines.append(f"notebooks (read via `notebook`): {', '.join(str(n) for n in notebooks[:10])}")

    todos_summary = budget.get("todos_summary") or {}
    if isinstance(todos_summary, dict) and int(todos_summary.get("total", 0)) > 0:
        lines.append(
            f"goal_tasks (update via `todo_write`): "
            f"{todos_summary['completed']} completed, "
            f"{todos_summary['in_progress']} in_progress, "
            f"{todos_summary['pending']} pending"
        )
    else:
        lines.append(
            "goal_tasks: none recorded yet (use `todo_write` for goals, plans, or checklists; "
            "never use `notebook` for todos)"
        )

    lines.append("</context_budget>")
    return "\n".join(lines)


def build_context_budget_injector(
    *,
    working_memory: SharedWorkingMemory,
    default_context_window_limit: int,
    max_turns: int,
    deep_mode: bool = False,
    compaction_threshold: float = 0.85,
    advisory_threshold: float = 0.70,
    on_budget: Any | None = None,
) -> ContextInjector:
    """Create a Strands ``ContextInjector`` that injects live token usage & ctx pointers every turn."""
    turn_state = {"turn": 0}

    async def _render_context_budget(context: InjectionContext) -> str:
        turn_state["turn"] += 1
        budget = await compute_context_budget(
            context.agent,
            messages=list(context.messages),
            default_limit=default_context_window_limit,
            current_turn=turn_state["turn"],
            max_turns=max_turns,
            deep_mode=deep_mode,
            compaction_threshold=compaction_threshold,
            advisory_threshold=advisory_threshold,
        )

        # Persist latest budget snapshot in Strands agent.state for Session State Drawer & Observability
        if context.state is not None and hasattr(context.state, "set"):
            with contextlib.suppress(Exception):
                context.state.set(
                    CTX_BUDGET_STATE_KEY,
                    {
                        "tokens_used": budget["tokens_used"],
                        "context_window_limit": budget["context_window_limit"],
                        "utilization_pct": budget["utilization_pct"],
                        "remaining_tokens": budget["remaining_tokens"],
                        "turn": budget["turn"],
                        "max_turns": budget["max_turns"],
                        "deep_mode": budget["deep_mode"],
                        "advisory_threshold_pct": budget["advisory_threshold_pct"],
                        "auto_compaction_threshold_pct": budget["auto_compaction_threshold_pct"],
                    },
                )

        working_memory.put("latest_context_budget", budget, author="context_budget_injector")
        working_memory.record_trace(
            "paper_agent",
            "middleware",
            "ContextBudgetInjected",
            turn=budget["turn"],
            max_turns=budget["max_turns"],
            tokens_used=budget["tokens_used"],
            context_window_limit=budget["context_window_limit"],
            utilization_pct=budget["utilization_pct"],
            deep_mode=budget["deep_mode"],
            ctx_archive_keys=sorted(budget["ctx_archive_index"].keys()),
        )
        if callable(on_budget):
            with contextlib.suppress(Exception):
                on_budget(budget)
        return format_context_budget_block(budget)

    return ContextInjector(
        _render_context_budget,
        name=CONTEXT_BUDGET_INJECTOR_NAME,
        trigger="everyTurn",
    )


def format_current_time_block(now: datetime | None = None) -> str:
    """Render an unambiguous UTC date/time XML block for per-turn ContextInjector delivery."""
    current = (now or datetime.now(UTC)).astimezone(UTC)
    iso_utc = current.strftime("%Y-%m-%dT%H:%M:%SZ")
    human = current.strftime("%A, %B %d, %Y %H:%M:%S UTC")
    return f"<current_time>\n{iso_utc} ({human})\n</current_time>"


def build_current_time_injector(
    *,
    clock: Callable[[], datetime] | None = None,
) -> ContextInjector:
    """Create a Strands ``ContextInjector`` that injects current UTC date and time every turn."""

    def _render_current_time(_context: InjectionContext) -> str:
        now = clock() if callable(clock) else datetime.now(UTC)
        return format_current_time_block(now)

    return ContextInjector(
        _render_current_time,
        name=CURRENT_TIME_INJECTOR_NAME,
        trigger="everyTurn",
    )


def _merge_workspace_pointers(
    archive: dict[str, Any],
    *,
    agent: Any,
    wm: SharedWorkingMemory,
    compaction_index: int,
) -> None:
    """Automatically save workspace pointers (papers read, notebooks, todos) into ctx_archive."""
    read_papers = wm.get("read_paper_ids") or []
    notebooks = sorted(extract_notebooks(agent).keys())
    todos_summary = summarize_todos(_read_agent_todos(agent))
    archive["_workspace_pointers"] = {
        "summary": (
            f"Workspace pointers: {len(read_papers)} read paper(s), "
            f"{len(notebooks)} notebook(s), {todos_summary['total']} todo(s)"
        ),
        "value": {
            "read_paper_ids": [str(pid) for pid in read_papers[:50]],
            "notebooks": notebooks,
            "todos_summary": todos_summary,
        },
        "updated_at_ms": int(time.time() * 1000),
        "compaction_index": compaction_index,
    }


def build_context_management_tools(
    *,
    default_context_window_limit: int = 1_048_576,
    compaction_threshold: float = 0.85,
    advisory_threshold: float = 0.70,
) -> list[Any]:
    """Create the ``compact_context`` and ``read_context_state`` Strands tools."""

    @tool(name=COMPACT_CONTEXT_TOOL, context=True)
    async def compact_context(
        tool_context: ToolContext,
        summary_notes: str = "",
        state_entries: dict[str, Any] | None = None,
        open_items: list[str] | None = None,
        preserve_recent_messages: int | None = None,
    ) -> str:
        """Outsource key findings/state to durable ctx state and compact older conversation history.

        Call this tool when ``<context_budget>`` shows high context utilization (e.g. >= 70%)
        or when finishing a major research phase in a long-running task. All ``state_entries``,
        ``summary_notes``, and ``open_items`` are saved into durable ``agent.state["ctx_archive"]``
        BEFORE Strands ``SummarizingConversationManager.reduce_context`` summarizes older messages,
        and the returned pointer map tells you exactly where to retrieve anything later via
        ``read_context_state``.

        Args:
            summary_notes: Concise summary of progress, verified conclusions, and decisions so far.
            state_entries: Optional dict of named artifacts/findings to outsource to ctx state
                (e.g. ``{"paper_a_metrics": "BLEU=28.4 on WMT14", "comparison_table": "..."}``).
            open_items: Optional list of remaining subtasks or open questions to track across compaction.
            preserve_recent_messages: Optional override for how many recent messages to keep verbatim
                (minimum 2, default uses the agent's SummarizingConversationManager setting).

        Returns:
            JSON report containing before/after token & message counts, compaction status, and a
            complete pointer map of all keys stored in ctx state, notebooks, and todos.
        """
        agent = tool_context.agent
        wm = get_or_create_working_memory(tool_context.invocation_state)
        now_ms = int(time.time() * 1000)

        before_budget = await compute_context_budget(
            agent,
            default_limit=default_context_window_limit,
            compaction_threshold=compaction_threshold,
            advisory_threshold=advisory_threshold,
        )

        # 1. Persist outsourced information to agent.state["ctx_archive"] BEFORE compacting history.
        archive = _read_agent_state_dict(agent, CTX_ARCHIVE_STATE_KEY)
        compaction_count = int(wm.get("_compaction_count") or 0) + 1
        wm.put("_compaction_count", compaction_count, author="compact_context")

        archived_keys: list[str] = []
        if isinstance(state_entries, dict):
            for raw_key, raw_val in list(state_entries.items())[:MAX_ARCHIVE_ENTRIES]:
                key = str(raw_key).strip()[:80]
                if not key:
                    continue
                cleaned = _json_safe(raw_val)
                archive[key] = {
                    "summary": _short_preview(cleaned),
                    "value": cleaned,
                    "updated_at_ms": now_ms,
                    "compaction_index": compaction_count,
                }
                archived_keys.append(key)

        cleaned_notes = (summary_notes or "").strip()
        if cleaned_notes:
            note_key = f"compaction_checkpoint_{compaction_count}"
            note_entry = {
                "summary": _short_preview(cleaned_notes),
                "value": _json_safe(cleaned_notes),
                "updated_at_ms": now_ms,
                "compaction_index": compaction_count,
            }
            archive[note_key] = note_entry
            archive["latest_compaction_summary"] = note_entry
            archived_keys.append(note_key)

        if isinstance(open_items, list) and open_items:
            cleaned_open = [str(item).strip() for item in open_items if str(item).strip()][:50]
            if cleaned_open:
                archive["open_items"] = {
                    "summary": f"{len(cleaned_open)} open item(s): " + "; ".join(cleaned_open[:3]),
                    "value": cleaned_open,
                    "updated_at_ms": now_ms,
                    "compaction_index": compaction_count,
                }
                archived_keys.append("open_items")

        _merge_workspace_pointers(archive, agent=agent, wm=wm, compaction_index=compaction_count)

        # Enforce max entry cap while preserving special pointer keys
        if len(archive) > MAX_ARCHIVE_ENTRIES:
            protected = {"_workspace_pointers", "latest_compaction_summary", "open_items"}
            removable = sorted(
                (k for k in archive if k not in protected),
                key=lambda k: int((archive.get(k) or {}).get("updated_at_ms", 0))
                if isinstance(archive.get(k), dict)
                else 0,
            )
            for old_key in removable[: max(0, len(archive) - MAX_ARCHIVE_ENTRIES)]:
                archive.pop(old_key, None)

        agent_state = getattr(agent, "state", None)
        if agent_state is not None and hasattr(agent_state, "set"):
            agent_state.set(CTX_ARCHIVE_STATE_KEY, archive)

        # 2. Invoke Strands SDK's native SummarizingConversationManager.reduce_context.
        conv_mgr = getattr(agent, "conversation_manager", None)
        messages_before = len(getattr(agent, "messages", []) or [])
        compacted = False
        compaction_note = ""

        if conv_mgr is None or not hasattr(conv_mgr, "reduce_context"):
            compaction_note = (
                "No Strands ConversationManager attached; outsourced state was saved to ctx_archive."
            )
        elif messages_before < 4:
            compaction_note = (
                f"Conversation currently has only {messages_before} messages (need >= 4 to safely "
                "summarize older turns without breaking the active tool call); outsourced state "
                "was saved to ctx_archive."
            )
        else:
            orig_preserve = getattr(conv_mgr, "preserve_recent_messages", None)
            orig_ratio = getattr(conv_mgr, "summary_ratio", None)
            try:
                if isinstance(conv_mgr, SummarizingConversationManager):
                    if preserve_recent_messages is not None:
                        target_preserve = max(2, min(int(preserve_recent_messages), messages_before - 2))
                    elif orig_preserve is not None and messages_before <= int(orig_preserve):
                        # Short history with large messages: keep at least the active tool turn + recent message
                        target_preserve = max(2, min(int(orig_preserve), messages_before - 2))
                    else:
                        target_preserve = int(orig_preserve) if orig_preserve is not None else 6
                    conv_mgr.preserve_recent_messages = target_preserve
                    # Ensure at least ~50% of older messages are summarized during explicit compaction
                    if orig_ratio is not None and float(orig_ratio) < 0.5:
                        conv_mgr.summary_ratio = 0.5

                aux_ctx = (
                    _create_auxiliary_invocation_context(tool_context.invocation_context)
                    if tool_context.invocation_context is not None
                    else None
                )
                kwargs: dict[str, Any] = {}
                if aux_ctx is not None:
                    kwargs["invocation_context"] = aux_ctx

                # Run in a worker thread because Strands' SummarizingConversationManager.reduce_context
                # internally calls run_async() synchronously to stream the summary model.
                await asyncio.to_thread(conv_mgr.reduce_context, agent, None, **kwargs)
                messages_after_call = len(getattr(agent, "messages", []) or [])
                if messages_after_call < messages_before:
                    compacted = True
                    compaction_note = (
                        f"Compacted conversation via Strands {type(conv_mgr).__name__} "
                        f"({messages_before} -> {messages_after_call} messages)."
                    )
                else:
                    compaction_note = (
                        "Strands conversation manager kept existing messages (not enough "
                        "summarizable turns outside preserved recent window); outsourced state "
                        "was saved to ctx_archive."
                    )
            except Exception as exc:
                logger.warning("Explicit compact_context summarization failed: %s", exc)
                compaction_note = (
                    f"Summarization skipped ({type(exc).__name__}: {exc}); "
                    "outsourced state was safely saved to ctx_archive."
                )
            finally:
                if isinstance(conv_mgr, SummarizingConversationManager):
                    if orig_preserve is not None:
                        conv_mgr.preserve_recent_messages = orig_preserve
                    if orig_ratio is not None:
                        conv_mgr.summary_ratio = orig_ratio

        after_budget = await compute_context_budget(
            agent,
            default_limit=default_context_window_limit,
            compaction_threshold=compaction_threshold,
            advisory_threshold=advisory_threshold,
        )

        # Keep Session State Drawer & Observability in sync immediately
        wm.set_session_state(extract_session_state(agent, tool_context.invocation_state))
        wm.record_trace(
            "paper_agent",
            "tool",
            "ContextCompacted",
            compacted=compacted,
            compaction_index=compaction_count,
            messages_before=messages_before,
            messages_after=after_budget["message_count"],
            tokens_before=before_budget["tokens_used"],
            tokens_after=after_budget["tokens_used"],
            context_window_limit=after_budget["context_window_limit"],
            utilization_pct_before=before_budget["utilization_pct"],
            utilization_pct_after=after_budget["utilization_pct"],
            archived_keys=archived_keys,
            note=compaction_note,
        )

        payload = {
            "status": "compacted" if compacted else "archived_only",
            "compacted": compacted,
            "note": compaction_note,
            "compaction_index": compaction_count,
            "messages_before": messages_before,
            "messages_after": after_budget["message_count"],
            "tokens_before": before_budget["tokens_used"],
            "tokens_after": after_budget["tokens_used"],
            "context_window_limit": after_budget["context_window_limit"],
            "utilization_pct_before": before_budget["utilization_pct"],
            "utilization_pct_after": after_budget["utilization_pct"],
            "archived_keys_added": archived_keys,
            "where_to_find_state": {
                "ctx_archive_index": build_ctx_archive_index(archive),
                "how_to_read_ctx_archive": f"Call `{READ_CONTEXT_STATE_TOOL}(key=...)` (or omit `key` to list all entries).",
                "notebooks": after_budget["notebooks"],
                "how_to_read_notebooks": "Call `notebook(mode='read', name=...)`.",
                "todos_summary": after_budget["todos_summary"],
                "how_to_update_todos": "Call `todo_write(...)` to update goal progress.",
            },
        }
        return json.dumps(payload, ensure_ascii=False, default=str)

    @tool(name=READ_CONTEXT_STATE_TOOL, context=True)
    def read_context_state(
        tool_context: ToolContext,
        key: str | None = None,
    ) -> str:
        """Read outsourced findings/artifacts saved in durable ctx state (``agent.state["ctx_archive"]``).

        Use this after calling ``compact_context`` (or across turns in a long-running task) to
        retrieve archived facts, tables, paper pointers, or open items without keeping them
        verbatim in the message history.

        Args:
            key: Specific ctx archive key to retrieve in full. Omit to list the index of all
                available ctx archive keys, active notebooks, and current goal todos.

        Returns:
            JSON payload with the requested entry or the complete ctx state index.
        """
        agent = tool_context.agent
        wm = get_or_create_working_memory(tool_context.invocation_state)
        archive = _read_agent_state_dict(agent, CTX_ARCHIVE_STATE_KEY)
        notebooks = sorted(extract_notebooks(agent).keys())
        todos = _read_agent_todos(agent)

        cleaned_key = (key or "").strip()
        wm.record_trace(
            "paper_agent",
            "tool",
            "ReadContextState",
            key=cleaned_key or "*",
            available_keys=sorted(archive.keys()),
        )

        if cleaned_key:
            entry = archive.get(cleaned_key)
            if entry is None:
                return json.dumps(
                    {
                        "found": False,
                        "key": cleaned_key,
                        "available_keys": sorted(archive.keys()),
                        "notebooks": notebooks,
                    },
                    ensure_ascii=False,
                    default=str,
                )
            return json.dumps(
                {
                    "found": True,
                    "key": cleaned_key,
                    "entry": entry,
                },
                ensure_ascii=False,
                default=str,
            )

        return json.dumps(
            {
                "ctx_archive_index": build_ctx_archive_index(archive),
                "ctx_archive_count": len(archive),
                "notebooks": notebooks,
                "todos": todos,
                "todos_summary": summarize_todos(todos),
            },
            ensure_ascii=False,
            default=str,
        )

    return [compact_context, read_context_state]


def _sanitize_trailing_unexecuted_tool_use(agent: Any) -> int:
    """Drop trailing assistant toolUse messages that never received a toolResult before continuation."""
    msgs = getattr(agent, "messages", None)
    if not isinstance(msgs, list) or not msgs:
        return 0
    dropped = 0
    while msgs:
        last = msgs[-1]
        if not isinstance(last, dict) or last.get("role") != "assistant":
            break
        blocks = last.get("content")
        has_tool_use = isinstance(blocks, list) and any(
            isinstance(b, dict) and "toolUse" in b for b in blocks
        )
        if not has_tool_use:
            break
        msgs.pop()
        dropped += 1
    return dropped


def build_token_budget_continuation_prompt(
    wm: SharedWorkingMemory,
    *,
    continuation_index: int = 1,
) -> str:
    """Build a focused prompt that lets the agent continue cleanly after automatic compaction."""
    completed_notes: list[str] = []
    batch_jobs = [
        item
        for item in (wm.get("enqueued_batch_jobs") or [])
        if isinstance(item, dict) and item.get("job_id")
    ]
    if batch_jobs:
        summary = ", ".join(
            f"job {j['job_id']} ({j.get('total_items', '?')} paper(s))" for j in batch_jobs
        )
        completed_notes.append(f"Already queued background downloads: {summary} (do NOT re-queue them).")
    saved_ids = [str(pid) for pid in (wm.get("saved_paper_ids") or []) if pid]
    if saved_ids:
        completed_notes.append(
            f"Already saved {len(saved_ids)} paper(s) ({', '.join(saved_ids[:5])})."
        )
    notes_block = ("\n" + "\n".join(f"- {line}" for line in completed_notes)) if completed_notes else ""
    return (
        f"[System auto-continuation #{continuation_index}] You hit the per-turn token budget before "
        "finishing your response, so older context was automatically compacted and workspace pointers "
        f"were preserved in `ctx_archive` / todos / notebooks.{notes_block}\n"
        "Continue from your current state without repeating completed tool calls, and provide the "
        "complete final answer to the user (call `read_context_state` only if you need an archived detail)."
    )


async def auto_compact_agent_context(
    agent: Any,
    *,
    wm: SharedWorkingMemory,
    invocation_state: dict[str, Any],
    default_context_window_limit: int = 1_048_576,
    compaction_threshold: float = 0.85,
    advisory_threshold: float = 0.70,
    max_turns: int = 8,
    deep_mode: bool = False,
    reason: str = "limit_total_tokens",
    continuation_index: int = 1,
) -> dict[str, Any]:
    """Automatically archive workspace pointers and compact Strands history before continuing."""
    dropped_dangling = _sanitize_trailing_unexecuted_tool_use(agent)
    before_budget = await compute_context_budget(
        agent,
        default_limit=default_context_window_limit,
        max_turns=max_turns,
        deep_mode=deep_mode,
        compaction_threshold=compaction_threshold,
        advisory_threshold=advisory_threshold,
    )

    archive = _read_agent_state_dict(agent, CTX_ARCHIVE_STATE_KEY)
    compaction_count = int(wm.get("_compaction_count") or 0) + 1
    wm.put("_compaction_count", compaction_count, author="auto_compact")
    _merge_workspace_pointers(archive, agent=agent, wm=wm, compaction_index=compaction_count)
    agent_state = getattr(agent, "state", None)
    if agent_state is not None and hasattr(agent_state, "set"):
        agent_state.set(CTX_ARCHIVE_STATE_KEY, archive)

    conv_mgr = getattr(agent, "conversation_manager", None)
    messages_before = len(getattr(agent, "messages", []) or [])
    compacted = False
    note = ""

    if conv_mgr is not None and hasattr(conv_mgr, "reduce_context") and messages_before >= 4:
        orig_preserve = getattr(conv_mgr, "preserve_recent_messages", None)
        orig_ratio = getattr(conv_mgr, "summary_ratio", None)
        try:
            if isinstance(conv_mgr, SummarizingConversationManager):
                base_preserve = int(orig_preserve) if orig_preserve is not None else 6
                conv_mgr.preserve_recent_messages = max(2, min(base_preserve, messages_before - 2))
                if orig_ratio is not None and float(orig_ratio) < 0.5:
                    conv_mgr.summary_ratio = 0.5
            await asyncio.to_thread(conv_mgr.reduce_context, agent, None)
            messages_after = len(getattr(agent, "messages", []) or [])
            if messages_after < messages_before:
                compacted = True
                note = f"Auto-compacted ({messages_before} -> {messages_after} messages)."
            else:
                note = "Conversation manager retained existing messages."
        except Exception as exc:
            logger.warning("Auto-compaction on %s failed: %s", reason, exc)
            note = f"Auto-compaction skipped ({type(exc).__name__}: {exc})."
        finally:
            if isinstance(conv_mgr, SummarizingConversationManager):
                if orig_preserve is not None:
                    conv_mgr.preserve_recent_messages = orig_preserve
                if orig_ratio is not None:
                    conv_mgr.summary_ratio = orig_ratio
    else:
        note = f"Too few messages ({messages_before}) to summarize; preserved pointers only."

    after_budget = await compute_context_budget(
        agent,
        default_limit=default_context_window_limit,
        max_turns=max_turns,
        deep_mode=deep_mode,
        compaction_threshold=compaction_threshold,
        advisory_threshold=advisory_threshold,
    )
    wm.put("latest_context_budget", after_budget, author="auto_compact")
    if agent_state is not None and hasattr(agent_state, "set"):
        with contextlib.suppress(Exception):
            agent_state.set(CTX_BUDGET_STATE_KEY, after_budget)
    wm.set_session_state(extract_session_state(agent, invocation_state))
    wm.record_trace(
        "paper_agent",
        "middleware",
        "TokenBudgetAutoCompact",
        reason=reason,
        continuation_index=continuation_index,
        compacted=compacted,
        dropped_dangling_tool_use=dropped_dangling,
        messages_before=messages_before,
        messages_after=after_budget["message_count"],
        tokens_before=before_budget["tokens_used"],
        tokens_after=after_budget["tokens_used"],
        context_window_limit=after_budget["context_window_limit"],
        note=note,
    )
    return {
        "compacted": compacted,
        "messages_before": messages_before,
        "messages_after": after_budget["message_count"],
        "tokens_before": before_budget["tokens_used"],
        "tokens_after": after_budget["tokens_used"],
        "budget": after_budget,
        "note": note,
    }


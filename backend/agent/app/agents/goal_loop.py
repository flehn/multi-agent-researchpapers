"""Decision-model goal completion loop powered by Strands SDK ``GoalLoop``.

After an invocation finishes, when either a goal task list (``agent.state["todos"]``) exists
or ``deep_mode=True`` is active, this plugin asks the Gemini Decision model whether all goals
and open todo items have been sufficiently accomplished. If work remains open, Strands'
``GoalLoop`` resumes the agent via ``AfterInvocationEvent.resume`` with explicit feedback
listing the exact remaining tasks.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from collections.abc import Callable
from typing import Any

from strands.types.content import Message
from strands.vended_plugins.goal import GoalLoop, ValidationOutcome

from app.agents.context_management import (
    COMPACT_CONTEXT_TOOL,
    CTX_ARCHIVE_STATE_KEY,
    build_ctx_archive_index,
)
from app.agents.decisions import DecisionService, GoalCompletionDecision
from app.loop.follow_ups import prompt_with_follow_ups
from app.loop.safety_guard import record_pre_screened_inputs
from app.loop.working_memory import SharedWorkingMemory

logger = logging.getLogger("app.goal_loop")

GOAL_LOOP_PLUGIN_NAME = "paper-qa:decision-goal-loop"
GOAL_COMPLETION_CHECKS_WM_KEY = "goal_completion_checks"


def _extract_message_text(message: Message | None) -> str:
    if not isinstance(message, dict):
        return ""
    parts: list[str] = []
    for block in message.get("content", []) or []:
        if isinstance(block, dict) and isinstance(block.get("text"), str):
            text = block["text"].strip()
            if text:
                parts.append(text)
    return "\n\n".join(parts).strip()


def _read_todos(agent: Any) -> list[dict[str, Any]]:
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


def _read_archive_index(agent: Any) -> dict[str, str]:
    state = getattr(agent, "state", None)
    if state is None or not hasattr(state, "get"):
        return {}
    try:
        raw = state.get(CTX_ARCHIVE_STATE_KEY)
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return build_ctx_archive_index(raw)


def _read_background_jobs(working_memory: SharedWorkingMemory) -> list[dict[str, Any]]:
    """Extract active asynchronous SQS batch jobs queued during this turn."""
    raw = working_memory.get("enqueued_batch_jobs")
    if not isinstance(raw, list):
        return []
    jobs: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        job_id = str(item.get("job_id") or "").strip()
        if not job_id:
            continue
        queued_count = int(item.get("queued_count") or 0)
        status = str(item.get("status") or "").strip().lower()
        if queued_count > 0 or status in {"queued", "running", "in_progress"}:
            label = str(item.get("source_label") or item.get("filename") or "").strip()
            jobs.append(
                {
                    "job_id": job_id,
                    "status": status or "queued",
                    "queued_count": queued_count,
                    "total_items": int(item.get("total_items") or queued_count),
                    "source_label": label[:120],
                }
            )
    return jobs


def _read_completed_actions(working_memory: SharedWorkingMemory) -> list[str]:
    """Summarize verified tool actions completed during this turn for the decision model."""
    actions: list[str] = []
    saved_ids = [
        str(pid).strip() for pid in (working_memory.get("saved_paper_ids") or []) if str(pid).strip()
    ]
    if saved_ids:
        preview = ", ".join(saved_ids[:8])
        suffix = f" (+{len(saved_ids) - 8} more)" if len(saved_ids) > 8 else ""
        actions.append(f"Saved {len(saved_ids)} paper(s) to the Knowledge Base: {preview}{suffix}")

    visuals = [v for v in (working_memory.get("generated_visuals") or []) if isinstance(v, dict)]
    if visuals:
        actions.append(f"Generated {len(visuals)} visual(s)/chart(s) for the answer")

    read_ids = [
        str(pid).strip() for pid in (working_memory.get("read_paper_ids") or []) if str(pid).strip()
    ]
    if read_ids:
        actions.append(f"Read {len(read_ids)} paper(s) from the Knowledge Base")

    if isinstance(working_memory.get("structured_answer"), dict):
        actions.append("Built structured answer UI card via present_answer")

    return actions


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def format_goal_resume_prompt(feedback: str | None) -> str:
    """Build the clear user-role continuation directive injected by ``GoalLoop`` on resume."""
    detail = (feedback or "").strip()
    if not detail:
        return (
            "You are not done yet. Review your goal task list and the user's request, "
            "complete all remaining tasks, update `todo_write` (never `notebook`) as you finish "
            "each item, and provide a complete final response."
        )
    return (
        "You are not done yet. The decision model verified that the current goals are not "
        f"sufficiently accomplished:\n\n{detail}\n\n"
        "Continue working now:\n"
        "1. Complete every remaining open task listed above (do not stop or defer synchronous work).\n"
        "2. Update your goal task list with `todo_write` (never `notebook`) as you finish each item.\n"
        f"3. Check `<context_budget>` and call `{COMPACT_CONTEXT_TOOL}` if context usage is high.\n"
        "4. Once all in-turn goals are truly finished, present the complete final answer."
    )


def build_goal_completion_summary(wm: SharedWorkingMemory) -> dict[str, Any] | None:
    """Summarize all decision-model goal completion checks for Observability & API payloads."""
    raw = wm.get(GOAL_COMPLETION_CHECKS_WM_KEY)
    if not isinstance(raw, list) or not raw:
        return None
    last = raw[-1]
    return {
        "attempts": len(raw),
        "final_accomplished": bool(last.get("accomplished")),
        "resumes_triggered": sum(
            1 for item in raw if bool(item.get("will_resume", not item.get("accomplished")))
        ),
        "total_latency_ms": sum(int(item.get("latency_ms") or 0) for item in raw),
        "checks": raw,
    }


def build_decision_goal_loop(
    *,
    user_prompt: str,
    decision_service: DecisionService | None,
    working_memory: SharedWorkingMemory,
    deep_mode: bool = False,
    max_attempts: int = 3,
    timeout_seconds: float = 120.0,
    remaining_seconds_fn: Callable[[], float] | None = None,
    min_resume_remaining_seconds: float = 60.0,
    on_decision: Callable[[GoalCompletionDecision, bool], None] | None = None,
) -> GoalLoop:
    """Build a Strands ``GoalLoop`` plugin backed by the Gemini Decision model."""
    attempt_counter = {"count": 0}

    async def _validator(response: Message, agent: Any) -> ValidationOutcome:
        todos = _read_todos(agent)
        # Skip simple 1-turn Q&A when neither deep_mode nor a todo goal list is active.
        if not deep_mode and not todos:
            return ValidationOutcome(passed=True)

        attempt_counter["count"] += 1
        attempt = attempt_counter["count"]

        evaluate_fn = getattr(decision_service, "evaluate_goal_completion", None)
        if not callable(evaluate_fn):
            working_memory.record_trace(
                "decision_model",
                "middleware",
                "GoalCompletionCheckSkipped",
                attempt=attempt,
                reason="decision_service_unavailable",
                deep_mode=deep_mode,
                todo_count=len(todos),
            )
            return ValidationOutcome(passed=True)

        candidate_text = _extract_message_text(response)
        if not candidate_text:
            raw_sa = working_memory.get("structured_answer")
            if isinstance(raw_sa, dict):
                candidate_text = str(raw_sa.get("short_answer") or "").strip()

        archive_index = _read_archive_index(agent)
        background_jobs = _read_background_jobs(working_memory)
        completed_actions = _read_completed_actions(working_memory)

        try:
            eval_kwargs: dict[str, Any] = {
                "user_prompt": prompt_with_follow_ups(working_memory, user_prompt),
                "candidate_response": candidate_text,
                "todos": todos,
                "ctx_archive_index": archive_index,
                "deep_mode": deep_mode,
                "attempt": attempt,
            }
            if background_jobs and _accepts_kwarg(evaluate_fn, "background_jobs"):
                eval_kwargs["background_jobs"] = background_jobs
            if completed_actions and _accepts_kwarg(evaluate_fn, "completed_actions"):
                eval_kwargs["completed_actions"] = completed_actions
            decision: GoalCompletionDecision | None = await evaluate_fn(**eval_kwargs)
        except Exception as exc:
            logger.warning("Goal completion decision check failed (fail-open): %s", exc)
            working_memory.record_trace(
                "decision_model",
                "middleware",
                "GoalCompletionCheckError",
                attempt=attempt,
                error=f"{type(exc).__name__}: {exc}",
                deep_mode=deep_mode,
            )
            return ValidationOutcome(passed=True)

        if decision is None:
            working_memory.record_trace(
                "decision_model",
                "middleware",
                "GoalCompletionCheckSkipped",
                attempt=attempt,
                reason="decision_model_disabled",
                deep_mode=deep_mode,
                todo_count=len(todos),
            )
            return ValidationOutcome(passed=True)

        remaining_s: float | None = None
        if remaining_seconds_fn is not None:
            with contextlib.suppress(Exception):
                remaining_s = float(remaining_seconds_fn())

        insufficient_time = (
            (not decision.accomplished)
            and remaining_s is not None
            and min_resume_remaining_seconds > 0.0
            and remaining_s < min_resume_remaining_seconds
        )
        will_resume = (
            (not decision.accomplished)
            and (attempt < max_attempts)
            and (not insufficient_time)
        )

        # Record check in working memory & trace board
        check_record = decision.to_dict()
        check_record["will_resume"] = will_resume
        if insufficient_time and remaining_s is not None:
            check_record["resume_skipped_reason"] = "insufficient_time_remaining"
            check_record["remaining_seconds"] = round(remaining_s, 1)
        checks = list(working_memory.get(GOAL_COMPLETION_CHECKS_WM_KEY) or [])
        checks.append(check_record)
        working_memory.put(GOAL_COMPLETION_CHECKS_WM_KEY, checks, author="decision_model")
        trace_extra: dict[str, Any] = {
            "will_resume": will_resume,
            "deep_mode": deep_mode,
        }
        if remaining_s is not None:
            trace_extra["remaining_seconds"] = round(remaining_s, 1)
        if insufficient_time:
            trace_extra["resume_skipped_reason"] = "insufficient_time_remaining"
        working_memory.record_trace(
            "decision_model",
            "middleware",
            "GoalCompletionDecision",
            **decision.to_dict(),
            **trace_extra,
        )

        if on_decision is not None:
            with contextlib.suppress(Exception):
                on_decision(decision, will_resume)

        if decision.accomplished or insufficient_time:
            return ValidationOutcome(passed=True)

        feedback_lines = [decision.reason]
        if decision.open_tasks:
            feedback_lines.append("Open / uncompleted tasks:")
            feedback_lines.extend(f"- {task}" for task in decision.open_tasks)
        if background_jobs:
            job_ids = ", ".join(j["job_id"] for j in background_jobs)
            feedback_lines.append(
                f"Note: Background SQS batch job(s) ({job_ids}) are already queued; "
                "do NOT call `acquire_paper` inline to re-download papers already queued in those jobs."
            )
        feedback = "\n".join(feedback_lines)

        # Pre-screen our trusted orchestrator continuation message so ModelInputSafetyGuardHook
        # does not redundantly screen or block GoalLoop's resume prompt.
        resume_prompt = format_goal_resume_prompt(feedback)
        record_pre_screened_inputs(working_memory, texts=[resume_prompt])

        return ValidationOutcome(passed=False, feedback=feedback)

    return GoalLoop(
        goal=_validator,
        max_attempts=max(1, int(max_attempts)),
        timeout=max(1.0, float(timeout_seconds)),
        name=GOAL_LOOP_PLUGIN_NAME,
        preserve_context=True,
        resume_prompt_template=format_goal_resume_prompt,
    )

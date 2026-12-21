"""Tests for per-turn context budget injection, model-callable compaction, goal loop, and Deep Mode."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from app.agents.context_management import (
    CTX_ARCHIVE_STATE_KEY,
    CTX_BUDGET_STATE_KEY,
    format_context_budget_block,
)
from app.agents.decisions import (
    GeminiDecisionService,
    GoalCompletionDecision,
    QueryRoutingDecision,
)
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from conftest import StubModelFactory, latest_turn_prompt_and_results
from paper_core.dynamodb_store import create_local_dynamodb_paper_store


def _extract_injected_blocks(messages: list[Any]) -> list[str]:
    found: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for block in msg.get("content", []) or []:
            if isinstance(block, dict):
                inj = block.get("injected")
                if isinstance(inj, dict) and isinstance(inj.get("text"), str):
                    found.append(inj["text"])
                elif isinstance(block.get("text"), str) and "<context_budget>" in block["text"]:
                    found.append(block["text"])
    return found


def test_format_context_budget_block_includes_advisory_and_pointers() -> None:
    block = format_context_budget_block(
        {
            "tokens_used": 96_000,
            "context_window_limit": 128_000,
            "utilization_pct": 75.0,
            "remaining_tokens": 32_000,
            "turn": 12,
            "max_turns": 80,
            "deep_mode": True,
            "advisory_threshold_pct": 70.0,
            "auto_compaction_threshold_pct": 85.0,
            "ctx_archive_index": {
                "paper_metrics": "BLEU=28.4 on WMT14",
                "open_items": "Compare RoPE vs ALiBi",
            },
            "notebooks": ["study_notes"],
            "todos_summary": {"total": 3, "completed": 1, "in_progress": 1, "pending": 1},
        }
    )
    assert "96,000 / 128,000 (75.0% used, 32,000 remaining)" in block
    assert "turn: 12 / 80 (deep_mode=true)" in block
    assert "auto_compaction_safety_net: 85%" in block
    assert "action_recommended" in block
    assert "compact_context" in block
    assert "read_context_state" in block
    assert "paper_metrics" in block
    assert "study_notes" in block
    assert "1 completed, 1 in_progress, 1 pending" in block


@pytest.mark.asyncio
async def test_context_budget_injected_every_turn_and_compact_context_offloads_to_ctx_state(
    tmp_path: Path,
) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    seen_budgets: list[str] = []
    compact_result_payload: dict[str, Any] = {}
    read_state_payload: dict[str, Any] = {}
    step = {"n": 0}

    def responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        # Handle Strands SummarizingConversationManager summary call cleanly
        if messages and isinstance(messages[-1], dict):
            last_text = " ".join(
                str(b.get("text", ""))
                for b in messages[-1].get("content", [])
                if isinstance(b, dict)
            )
            if "Please summarize this conversation." in last_text:
                return {"text": "Summary of earlier research turns and tool results."}

        step["n"] += 1
        injected = _extract_injected_blocks(messages)
        if injected:
            seen_budgets.append(injected[-1])

        _prompt, results = latest_turn_prompt_and_results(messages)

        if step["n"] == 1:
            return {
                "tool_calls": [
                    {
                        "name": "todo_write",
                        "input": {
                            "todos": [
                                {
                                    "content": "Archive key findings",
                                    "activeForm": "Archiving key findings",
                                    "status": "in_progress",
                                },
                                {
                                    "content": "Read back archived state",
                                    "activeForm": "Reading back archived state",
                                    "status": "pending",
                                },
                            ]
                        },
                    }
                ]
            }

        if step["n"] == 2:
            # Pad history with another tool call so >= 4 messages exist before compacting
            return {
                "tool_calls": [
                    {
                        "name": "compact_context",
                        "input": {
                            "summary_notes": "Extracted main benchmark numbers from Paper A.",
                            "state_entries": {
                                "paper_a_bleu": "28.4 on WMT14 En-De",
                                "key_caveat": "Evaluated only on short sequences.",
                            },
                            "open_items": ["Verify Table 3 ablation"],
                            "preserve_recent_messages": 2,
                        },
                    }
                ]
            }

        if step["n"] == 3:
            raw_compact_list = results.get("compact_context") or []
            if raw_compact_list:
                compact_result_payload.update(json.loads(raw_compact_list[-1]))
            return {
                "tool_calls": [
                    {
                        "name": "read_context_state",
                        "input": {"key": "paper_a_bleu"},
                    }
                ]
            }

        raw_read_list = results.get("read_context_state") or []
        if raw_read_list:
            read_state_payload.update(json.loads(raw_read_list[-1]))
        return {"text": "Finished archiving, compacting, and reading back paper_a_bleu=28.4."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        model_context_window_limit=128_000,
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        paper_search_mcp_client=None,
    )
    out = await system.invoke(
        "Compare benchmarks and keep notes compacted.",
        user_id="u1",
        session_id="s-compact",
    )

    assert "28.4" in out.answer
    # Every model turn received a live <context_budget> block with tokens & window limit
    assert len(seen_budgets) >= 4
    assert all("<context_budget>" in b and "/ 128,000" in b for b in seen_budgets)
    # After compact_context ran (turn 3+), <context_budget> explicitly advertises archived keys!
    assert any("paper_a_bleu" in b and "read_context_state" in b for b in seen_budgets[2:])

    # compact_context delegated to Strands SummarizingConversationManager and returned pointer map
    assert compact_result_payload.get("compacted") is True
    assert compact_result_payload["messages_after"] < compact_result_payload["messages_before"]
    where_map = compact_result_payload.get("where_to_find_state", {})
    assert "paper_a_bleu" in where_map.get("ctx_archive_index", {})
    assert "open_items" in where_map.get("ctx_archive_index", {})

    # read_context_state returned the outsourced entry cleanly after compaction
    assert read_state_payload.get("found") is True
    assert read_state_payload["entry"]["value"] == "28.4 on WMT14 En-De"

    # Trace and session state captured ContextBudgetInjected and ContextCompacted
    trace_events = {e.event_name for e in out.loop_trace}
    assert "ContextBudgetInjected" in trace_events
    assert "ContextCompacted" in trace_events
    assert "ReadContextState" in trace_events
    agent_state = out.session_state.get("agent_state", {})
    assert CTX_ARCHIVE_STATE_KEY in agent_state
    assert CTX_BUDGET_STATE_KEY in agent_state
    assert out.metrics.get("context_budget", {}).get("context_window_limit") == 128_000


class _FakeGoalDecisionService:
    """Deterministic fake DecisionService that rejects attempt 1 (open todo) and approves attempt 2."""

    def __init__(self) -> None:
        self.goal_calls: list[dict[str, Any]] = []

    async def route_and_select_papers(self, **_kwargs: Any) -> QueryRoutingDecision:
        return QueryRoutingDecision(
            route="single_paper_low_thinking",
            needs_rag=False,
            needs_external_search=False,
        )

    async def screen_model_input(self, **_kwargs: Any) -> Any:
        from app.agents.decisions import InputSafetyDecision

        return InputSafetyDecision(
            verdict="allow",
            prompt_injection_prob=0.01,
            prompt_injection_confidence=0.99,
            is_prompt_injection=False,
            harmful_behavior_prob=0.01,
            harmful_behavior_confidence=0.99,
            is_harmful_behavior=False,
        )

    async def verify_answer_claims(self, **_kwargs: Any) -> None:
        return None

    async def evaluate_goal_completion(
        self,
        *,
        user_prompt: str,
        candidate_response: str,
        todos: list[dict[str, Any]] | None = None,
        ctx_archive_index: dict[str, str] | None = None,
        deep_mode: bool = False,
        attempt: int = 1,
    ) -> GoalCompletionDecision:
        self.goal_calls.append(
            {
                "user_prompt": user_prompt,
                "candidate_response": candidate_response,
                "todos": list(todos or []),
                "deep_mode": deep_mode,
                "attempt": attempt,
            }
        )
        open_tasks = [
            f"[{t.get('status', 'pending')}] {t.get('content', '')}"
            for t in (todos or [])
            if str(t.get("status", "pending")).lower() != "completed"
        ]
        if open_tasks or (attempt == 1 and "part 2" not in candidate_response.lower()):
            return GoalCompletionDecision(
                accomplished=False,
                accomplished_prob=0.22,
                accomplished_confidence=0.91,
                unaddressed_work_prob=0.88,
                unaddressed_work_confidence=0.90,
                open_tasks=open_tasks or ["[pending] Complete Part 2 analysis"],
                reason="Open goal tasks remain incomplete.",
                attempt=attempt,
                latency_ms=42,
            )
        return GoalCompletionDecision(
            accomplished=True,
            accomplished_prob=0.94,
            accomplished_confidence=0.92,
            unaddressed_work_prob=0.05,
            unaddressed_work_confidence=0.91,
            open_tasks=[],
            reason="All goals and tasks sufficiently accomplished.",
            attempt=attempt,
            latency_ms=38,
        )


@pytest.mark.asyncio
async def test_goal_loop_skips_simple_qa_without_todos_or_deep_mode(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    fake_dec = _FakeGoalDecisionService()

    def responder(_messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        return {"text": "Quick simple answer."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=True,
        enable_model_input_safety_guard=False,
        enable_paper_search_mcp=False,
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        decision_service=fake_dec,  # type: ignore[arg-type]
        paper_search_mcp_client=None,
    )
    out = await system.invoke("What is LoRA?", user_id="u1", session_id="s-simple", deep_mode=False)
    assert out.answer == "Quick simple answer."
    # Zero extra decision-model goal checks on simple 1-turn Q&A!
    assert len(fake_dec.goal_calls) == 0
    assert "goal_completion" not in out.decisions


@pytest.mark.asyncio
async def test_goal_loop_resumes_when_open_tasks_remain_in_invoke_and_stream(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    fake_dec = _FakeGoalDecisionService()
    seen_system_prompts: list[str] = []
    seen_resume_messages: list[str] = []
    call_idx = {"n": 0}

    def responder(messages: Any, _specs: list[Any], sys_prompt: str) -> dict[str, Any]:
        seen_system_prompts.append(sys_prompt)
        call_idx["n"] += 1
        prompt_text, _results = latest_turn_prompt_and_results(messages)
        if "You are not done yet" in prompt_text:
            seen_resume_messages.append(prompt_text)

        if call_idx["n"] == 1:
            return {
                "tool_calls": [
                    {
                        "name": "todo_write",
                        "input": {
                            "todos": [
                                {
                                    "content": "Part 1: Summarize baseline",
                                    "activeForm": "Summarizing baseline",
                                    "status": "completed",
                                },
                                {
                                    "content": "Part 2: Compare scaling laws",
                                    "activeForm": "Comparing scaling laws",
                                    "status": "pending",
                                },
                            ]
                        },
                    }
                ]
            }
        if call_idx["n"] == 2:
            # Prematurely stop while Part 2 is still pending!
            return {"text": "Part 1 baseline summary is done."}
        if call_idx["n"] == 3:
            # After GoalLoop resume directive, mark Part 2 completed!
            return {
                "tool_calls": [
                    {
                        "name": "todo_write",
                        "input": {
                            "todos": [
                                {
                                    "content": "Part 1: Summarize baseline",
                                    "activeForm": "Summarizing baseline",
                                    "status": "completed",
                                },
                                {
                                    "content": "Part 2: Compare scaling laws",
                                    "activeForm": "Comparing scaling laws",
                                    "status": "completed",
                                },
                            ]
                        },
                    }
                ]
            }
        return {"text": "Part 1 baseline summary and Part 2 scaling laws comparison complete."}

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=True,
        enable_model_input_safety_guard=False,
        enable_paper_search_mcp=False,
        deep_mode_max_turns=90,
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        decision_service=fake_dec,  # type: ignore[arg-type]
        paper_search_mcp_client=None,
    )

    out = await system.invoke(
        "Do a deep 2-part study of baseline and scaling laws.",
        user_id="u1",
        session_id="s-deep-invoke",
        deep_mode=True,
    )
    assert "Part 2 scaling laws comparison complete" in out.answer
    assert len(fake_dec.goal_calls) == 2
    assert fake_dec.goal_calls[0]["deep_mode"] is True
    assert len(seen_resume_messages) >= 1
    assert "Part 2: Compare scaling laws" in seen_resume_messages[0]
    assert "Deep / Long-Running Mode is ACTIVE (turn budget: 90 turns)" in seen_system_prompts[0]
    assert out.decisions["goal_completion"]["attempts"] == 2
    assert out.decisions["goal_completion"]["resumes_triggered"] == 1
    assert out.decisions["goal_completion"]["final_accomplished"] is True
    assert out.metrics["deep_mode"] is True

    # Now verify streaming parity via invoke_stream!
    fake_dec.goal_calls.clear()
    call_idx["n"] = 0
    stream_events: list[dict[str, Any]] = []
    async for ev in system.invoke_stream(
        "Do a deep 2-part study of baseline and scaling laws.",
        user_id="u1",
        session_id="s-deep-stream",
        deep_mode=True,
    ):
        stream_events.append(ev)

    done_events = [e for e in stream_events if e.get("type") == "done"]
    assert len(done_events) == 1
    done = done_events[0]
    assert "Part 2 scaling laws comparison complete" in done["response"]
    assert done["decisions"]["goal_completion"]["attempts"] == 2
    assert done["decisions"]["goal_completion"]["resumes_triggered"] == 1
    assert done["metrics"]["deep_mode"] is True
    thinking_msgs = [e.get("message", "") for e in stream_events if e.get("type") == "thinking"]
    assert any("goals still open" in m for m in thinking_msgs)
    budget_events = [e for e in stream_events if e.get("type") == "context_budget"]
    assert len(budget_events) >= 2
    assert budget_events[-1]["context_budget"]["max_turns"] == 90
    goal_check_events = [e for e in stream_events if e.get("type") == "goal_check"]
    assert len(goal_check_events) >= 2
    assert goal_check_events[0]["will_resume"] is True
    assert goal_check_events[-1]["goal_completion"]["final_accomplished"] is True
    session_state_events = [e for e in stream_events if e.get("type") == "session_state"]
    assert any(
        len(((e.get("session_state") or {}).get("agent_state") or {}).get("todos") or []) == 2
        for e in session_state_events
    )


@pytest.mark.asyncio
async def test_gemini_decision_service_evaluate_goal_completion_parses_open_todos() -> None:
    cfg = Settings(
        paper_store_backend="local",
        enable_decision_model=True,
        gemini_api_key="test-key",
    )

    class _StubGeminiDecision(GeminiDecisionService):
        def __init__(self, settings: Settings) -> None:
            self.settings = settings
            self.captured_questions: dict[str, Any] = {}

        def _is_enabled(self) -> bool:
            return True

        async def _create_decision(
            self,
            *,
            input_payload: Any,
            questions: dict[str, dict[str, Any]],
            timeout_s: float | None = None,
        ) -> tuple[dict[str, Any], int]:
            from types import SimpleNamespace

            self.captured_questions = questions
            return (
                {
                    "goals_accomplished": SimpleNamespace(noul=0.40, confidence=0.88),
                    "has_unaddressed_work": SimpleNamespace(noul=0.82, confidence=0.90),
                    "todo_done_0": SimpleNamespace(noul=0.85, confidence=0.92),
                    "todo_done_1": SimpleNamespace(noul=0.15, confidence=0.95),
                },
                55,
            )

    svc = _StubGeminiDecision(cfg)
    decision = await svc.evaluate_goal_completion(
        user_prompt="Compare papers A, B, and C",
        candidate_response="Compared A and B.",
        todos=[
            {"content": "Read paper A", "status": "completed"},
            {"content": "Read paper B", "status": "in_progress"},
            {"content": "Read paper C", "status": "pending"},
        ],
        deep_mode=True,
        attempt=1,
    )
    assert decision is not None
    assert "todo_done_0" in svc.captured_questions
    assert "todo_done_1" in svc.captured_questions
    assert "todo_done_2" not in svc.captured_questions  # completed todo excluded
    assert decision.accomplished is False
    assert decision.open_tasks == ["[pending] Read paper C"]
    assert decision.latency_ms == 55


def test_format_context_budget_block_surfaces_todo_write_hint_when_empty() -> None:
    block = format_context_budget_block(
        {
            "tokens_used": 4_200,
            "context_window_limit": 128_000,
            "utilization_pct": 3.3,
            "remaining_tokens": 123_800,
            "turn": 1,
            "max_turns": 8,
            "deep_mode": False,
            "advisory_threshold_pct": 70.0,
            "auto_compaction_threshold_pct": 85.0,
            "ctx_archive_index": {},
            "notebooks": [],
            "todos_summary": {"total": 0, "completed": 0, "in_progress": 0, "pending": 0},
        }
    )
    assert "goal_tasks: none recorded yet" in block
    assert "todo_write" in block
    assert "never use `notebook` for todos" in block


def test_system_prompt_and_ingestion_skill_enforce_todo_write_over_notebook() -> None:
    from app.agents.orchestrator import PAPER_AGENT_SYSTEM_PROMPT

    assert (
        "Crucial, understand the user intend and then store goals, plans, or checklists with "
        "`todo_write`"
    ) in PAPER_AGENT_SYSTEM_PROMPT
    assert "never store goals, plans, or todo checklists in `notebook`" in PAPER_AGENT_SYSTEM_PROMPT

    skill_path = (
        Path(__file__).resolve().parents[1]
        / "agent"
        / "skills"
        / "paper-ingestion"
        / "SKILL.md"
    )
    skill_text = skill_path.read_text(encoding="utf-8")
    assert "Crucial, understand the user intend and then store goals, plans, or checklists with `todo_write`" in skill_text
    assert "job_id" in skill_text


@pytest.mark.asyncio
async def test_goal_loop_and_decision_service_handle_async_background_jobs() -> None:
    from types import SimpleNamespace

    from app.agents.goal_loop import build_decision_goal_loop
    from app.loop.working_memory import SharedWorkingMemory

    cfg = Settings(
        paper_store_backend="local",
        enable_decision_model=True,
        gemini_api_key="test-key",
    )

    class _StubAsyncBgDecision(GeminiDecisionService):
        def __init__(self, settings: Settings) -> None:
            self.settings = settings
            self.captured_input: Any = None
            self.captured_questions: dict[str, Any] = {}

        def _is_enabled(self) -> bool:
            return True

        async def _create_decision(
            self,
            *,
            input_payload: Any,
            questions: dict[str, dict[str, Any]],
            timeout_s: float | None = None,
        ) -> tuple[dict[str, Any], int]:
            self.captured_input = input_payload
            self.captured_questions = questions
            return (
                {
                    "goals_accomplished": SimpleNamespace(noul=0.92, confidence=0.90),
                    "has_unaddressed_work": SimpleNamespace(noul=0.08, confidence=0.91),
                    "todo_done_0": SimpleNamespace(noul=0.88, confidence=0.90),
                },
                33,
            )

    svc = _StubAsyncBgDecision(cfg)
    wm = SharedWorkingMemory()
    wm.put(
        "enqueued_batch_jobs",
        [
            {
                "job_id": "1fc7b8168aa",
                "status": "queued",
                "queued_count": 7,
                "total_items": 9,
                "source_label": "ADHD papers",
            }
        ],
        author="paper_agent",
    )
    goal_loop = build_decision_goal_loop(
        user_prompt="Find ADHD papers and download them to the library.",
        decision_service=svc,
        working_memory=wm,
        deep_mode=False,
    )

    class _StubState:
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data

        def get(self, key: str, default: Any = None) -> Any:
            return self._data.get(key, default)

    fake_agent = SimpleNamespace(
        state=_StubState(
            {
                "todos": [
                    {"content": "Search ADHD papers", "status": "completed"},
                    {
                        "content": "Verify saved papers once background job 1fc7b8168aa finishes",
                        "status": "in_progress",
                    },
                ]
            }
        )
    )
    response_msg = {
        "role": "assistant",
        "content": [
            {
                "text": (
                    "Queued 7 ADHD papers in background job 1fc7b8168aa (2 already saved). "
                    "Ask me to check status once downloads finish."
                )
            }
        ],
    }

    assert goal_loop._validator is not None  # type: ignore[attr-defined]
    outcome = await goal_loop._validator(response_msg, fake_agent)  # type: ignore[attr-defined]
    assert outcome.passed is True
    assert svc.captured_input is not None
    rendered_context = svc.captured_input[0]["text"]
    assert "job_id=1fc7b8168aa" in rendered_context
    assert "queued=7/9" in rendered_context
    assert "background SQS batch job" in svc.captured_questions["todo_done_0"]["instructions"]
    assert "background SQS batch job" in svc.captured_questions["has_unaddressed_work"]["instructions"]


@pytest.mark.asyncio
async def test_evaluate_goal_completion_passes_064_with_no_open_tasks_and_includes_actions() -> None:
    """Reproduces the 0.6409 < 0.65 behavioural-science false-negative and verifies completed_actions."""
    from types import SimpleNamespace

    from app.agents.goal_loop import build_decision_goal_loop
    from app.loop.working_memory import SharedWorkingMemory

    cfg = Settings(
        paper_store_backend="local",
        enable_decision_model=True,
        gemini_api_key="test-key",
    )

    class _StubDecision(GeminiDecisionService):
        def __init__(self, settings: Settings, acc_noul: float) -> None:
            self.settings = settings
            self.acc_noul = acc_noul
            self.captured_input: Any = None

        def _is_enabled(self) -> bool:
            return True

        async def _create_decision(
            self,
            *,
            input_payload: Any,
            questions: dict[str, dict[str, Any]],
            timeout_s: float | None = None,
        ) -> tuple[dict[str, Any], int]:
            del questions, timeout_s
            self.captured_input = input_payload
            return (
                {
                    "goals_accomplished": SimpleNamespace(noul=self.acc_noul, confidence=self.acc_noul),
                    "has_unaddressed_work": SimpleNamespace(noul=0.2345, confidence=0.7655),
                },
                42,
            )

    wm = SharedWorkingMemory()
    wm.put(
        "enqueued_batch_jobs",
        [
            {
                "job_id": "a8c6a57b467d",
                "status": "queued",
                "queued_count": 50,
                "total_items": 50,
                "filename": "Chat: Behavioural Science Papers (50+)",
            }
        ],
        author="paper_agent",
    )
    wm.put("saved_paper_ids", ["paper111", "paper222"], author="paper_agent")

    class _StubState:
        def get(self, key: str, default: Any = None) -> Any:
            if key == "todos":
                return [{"content": "Enqueue 50 behavioural science papers", "status": "completed"}]
            return default

    fake_agent = SimpleNamespace(state=_StubState())
    response_msg = {
        "role": "assistant",
        "content": [{"text": "Queued 50 behavioural science papers in job a8c6a57b467d."}],
    }

    # With default goal_completion_min_accomplished_prob=0.45, 0.6409 passes cleanly.
    svc_pass = _StubDecision(cfg, acc_noul=0.6409)
    loop_pass = build_decision_goal_loop(
        user_prompt="Find 50 behavioural science papers and download them",
        decision_service=svc_pass,
        working_memory=wm,
        deep_mode=True,
    )
    outcome_pass = await loop_pass._validator(response_msg, fake_agent)  # type: ignore[attr-defined]
    assert outcome_pass.passed is True
    rendered = svc_pass.captured_input[0]["text"]
    assert "Chat: Behavioural Science Papers (50+)" in rendered
    assert "Saved 2 paper(s) to the Knowledge Base" in rendered

    # Truly low score (< 0.45) still triggers resume with no-inline-redownload note.
    svc_fail = _StubDecision(cfg, acc_noul=0.35)
    loop_fail = build_decision_goal_loop(
        user_prompt="Find 50 behavioural science papers and download them",
        decision_service=svc_fail,
        working_memory=wm,
        deep_mode=True,
    )
    outcome_fail = await loop_fail._validator(response_msg, fake_agent)  # type: ignore[attr-defined]
    assert outcome_fail.passed is False
    assert "do NOT call `acquire_paper` inline" in (outcome_fail.feedback or "")


@pytest.mark.asyncio
async def test_goal_loop_skips_resume_when_watchdog_time_remaining_is_low() -> None:
    """When remaining request time is below min_resume_remaining_seconds, accept the finished answer."""
    from types import SimpleNamespace

    from app.agents.goal_loop import build_decision_goal_loop, build_goal_completion_summary
    from app.loop.working_memory import SharedWorkingMemory

    fake_dec = _FakeGoalDecisionService()
    wm = SharedWorkingMemory()
    decisions_seen: list[bool] = []

    goal_loop = build_decision_goal_loop(
        user_prompt="Deep multi-step synthesis",
        decision_service=fake_dec,
        working_memory=wm,
        deep_mode=True,
        max_attempts=5,
        remaining_seconds_fn=lambda: 35.0,
        min_resume_remaining_seconds=60.0,
        on_decision=lambda _d, will_resume: decisions_seen.append(will_resume),
    )

    class _StubState:
        def get(self, key: str, default: Any = None) -> Any:
            if key == "todos":
                return [{"content": "Step 2", "status": "pending"}]
            return default

    outcome = await goal_loop._validator(  # type: ignore[attr-defined]
        {"role": "assistant", "content": [{"text": "Partial summary so far."}]},
        SimpleNamespace(state=_StubState()),
    )
    assert outcome.passed is True
    assert decisions_seen == [False]
    summary = build_goal_completion_summary(wm)
    assert summary is not None
    assert summary["resumes_triggered"] == 0
    assert summary["checks"][0]["resume_skipped_reason"] == "insufficient_time_remaining"


@pytest.mark.asyncio
async def test_timeout_persists_chat_turn_with_background_jobs_in_invoke_and_stream(
    tmp_path: Path,
) -> None:
    """Both invoke() and invoke_stream() persist a fallback chat turn on TimeoutError."""
    from paper_core.chats import LocalChatStore
    from paper_core.traces import LocalTraceStore

    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)
    traces = LocalTraceStore(tmp_path / "traces")
    chats = LocalChatStore(tmp_path / "chats")

    def timeout_responder(_messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
        raise TimeoutError("Agent invocation timed out.")

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        enable_image_agent=False,
        enable_goal_completion_check=False,
    )
    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=traces,
        chat_store=chats,
        model_factory=StubModelFactory(cfg, orchestrator_responder=timeout_responder),
        paper_search_mcp_client=None,
    )

    # 1. Non-streaming invoke() raises TimeoutError AND persists the chat turn
    with pytest.raises(TimeoutError):
        await system.invoke(
            "Find 50 papers on behavioural science",
            user_id="u-timeout",
            session_id="sess-timeout-invoke",
            deep_mode=False,
        )
    saved_invoke = chats.get_chat("u-timeout", "sess-timeout-invoke")
    assert saved_invoke is not None
    assert len(saved_invoke.messages) == 2
    assert "behavioural science" in saved_invoke.messages[0].content
    assert "timed out" in saved_invoke.messages[1].content.lower()

    # 2. Streaming invoke_stream() emits error event AND persists the chat turn
    events = [
        ev
        async for ev in system.invoke_stream(
            "Stream 50 papers on behavioural science",
            user_id="u-timeout",
            session_id="sess-timeout-stream",
            deep_mode=False,
        )
    ]
    assert any(
        ev.get("type") == "error" and "timed out" in str(ev.get("error", "")).lower()
        for ev in events
    )
    saved_stream = chats.get_chat("u-timeout", "sess-timeout-stream")
    assert saved_stream is not None
    assert len(saved_stream.messages) == 2
    assert "behavioural science" in saved_stream.messages[0].content
    assert "timed out" in saved_stream.messages[1].content.lower()


def test_model_aware_1m_context_window_limit_and_explicit_override(tmp_path: Path) -> None:
    """Gemini 4 Neon, Muse Ember 1.1, and Nemotron 3.5 Super VL expose 1,048,576-token windows by default."""
    from app.agents.models import ModelProviderFactory
    from paper_core.models import (
        DEFAULT_MAIN_MODEL_ID,
        GEMINI_NEON_MODEL_ID,
        NEMOTRON_SUPER_VL_MODEL_ID,
        get_model_context_window_limit,
    )

    assert get_model_context_window_limit(GEMINI_NEON_MODEL_ID) == 1_048_576
    assert get_model_context_window_limit(DEFAULT_MAIN_MODEL_ID) == 1_048_576
    assert get_model_context_window_limit(NEMOTRON_SUPER_VL_MODEL_ID) == 1_048_576
    assert get_model_context_window_limit("us.anthropic.claude-sonnet-4-6") == 200_000

    cfg_default = Settings(paper_store_backend="local", data_dir=str(tmp_path))
    assert cfg_default.model_context_window_limit == 1_048_576
    assert cfg_default.max_total_tokens == 1_000_000
    assert cfg_default.max_token_budget_continuations == 2
    factory_default = ModelProviderFactory(cfg_default)
    assert factory_default.resolve_context_window_limit(GEMINI_NEON_MODEL_ID) == 1_048_576
    assert factory_default.resolve_context_window_limit("us.anthropic.claude-sonnet-4-6") == 200_000

    # Explicit Settings override is still honored cleanly.
    cfg_override = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        model_context_window_limit=256_000,
    )
    factory_override = ModelProviderFactory(cfg_override)
    assert factory_override.resolve_context_window_limit(GEMINI_NEON_MODEL_ID) == 256_000


@pytest.mark.asyncio
async def test_token_budget_auto_compact_and_continue_sync_and_stream_parity(tmp_path: Path) -> None:
    """When hitting limit_total_tokens mid-turn, invoke() and invoke_stream() auto-compact and finish."""
    store = create_local_dynamodb_paper_store(tmp_path / "store", dimensions=64)

    def _make_responder() -> Any:
        state = {"continuation_seen": False}

        def _responder(messages: Any, _specs: list[Any], _sys: str) -> dict[str, Any]:
            all_text = "\n".join(
                str(block.get("text", ""))
                for m in messages
                for block in (m.get("content") or [])
                if isinstance(block, dict)
            )
            if "System auto-continuation" in all_text:
                state["continuation_seen"] = True
                return {"text": "Completed final synthesis after automatic compaction."}
            # Force tool calls on pass 1 so Strands hits the small max_total_tokens budget mid-turn.
            return {
                "tool_calls": [
                    {
                        "name": "read_context_state",
                        "input": {},
                    }
                ]
            }

        return _responder, state

    cfg = Settings(
        paper_store_backend="local",
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_paper_search_mcp=False,
        max_total_tokens=256,
        orchestrator_max_turns=10,
        max_token_budget_continuations=2,
    )

    responder_sync, state_sync = _make_responder()
    system_sync = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder_sync),
        paper_search_mcp_client=None,
    )
    out = await system_sync.invoke(
        "Research creatine cognition studies.",
        user_id="u-cont",
        session_id="sess-cont-sync",
    )
    assert state_sync["continuation_seen"] is True
    assert "Completed final synthesis after automatic compaction." in out.answer
    assert any(e.event_name == "TokenBudgetAutoCompact" for e in out.loop_trace)

    responder_stream, state_stream = _make_responder()
    system_stream = AgentSystemFactory(
        cfg,
        paper_store=store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder_stream),
        paper_search_mcp_client=None,
    )
    events = [
        ev
        async for ev in system_stream.invoke_stream(
            "Research creatine cognition studies.",
            user_id="u-cont",
            session_id="sess-cont-stream",
        )
    ]
    assert state_stream["continuation_seen"] is True
    done_ev = next(ev for ev in events if ev.get("type") == "done")
    assert "Completed final synthesis after automatic compaction." in done_ev["response"]
    assert any(
        ev.get("type") == "thinking"
        and "compacting context and continuing" in str(ev.get("message", "")).lower()
        for ev in events
    )


@pytest.mark.asyncio
async def test_current_time_context_injector_runs_every_turn_and_is_registered(
    tmp_path: Path,
) -> None:
    """Strands ContextInjector injects fresh UTC date/time on user and tool turns and is listed in registry."""
    from datetime import UTC, datetime

    from app.agents.context_management import (
        CURRENT_TIME_INJECTOR_NAME,
        build_current_time_injector,
    )
    from app.agents.registry import build_agents_overview
    from strands import Agent, tool

    ticks = iter(
        [
            datetime(2026, 12, 21, 7, 30, 0, tzinfo=UTC),
            datetime(2026, 12, 21, 7, 30, 42, tzinfo=UTC),
        ]
    )
    observed_texts: list[list[str]] = []

    @tool
    def ping_clock_tool() -> str:
        """Simple tool to trigger a second model turn."""
        return "pong"

    def responder(messages: Any, _tool_specs: list[Any], _sys_prompt: str) -> dict[str, Any]:
        last_user = next(m for m in reversed(messages) if m.get("role") == "user")
        texts = [
            b["injected"]["text"] if "injected" in b else str(b.get("text", ""))
            for b in last_user.get("content", [])
            if isinstance(b, dict) and ("injected" in b or "text" in b)
        ]
        observed_texts.append(texts)
        if len(observed_texts) == 1:
            return {"tool_calls": [{"name": "ping_clock_tool", "input": {}}]}
        return {"text": "Done."}

    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    model = StubModelFactory(cfg, orchestrator_responder=responder).build(role="orchestrator")
    agent = Agent(
        name="paper_agent",
        model=model,
        system_prompt="You are helpful.",
        tools=[ping_clock_tool],
        plugins=[build_current_time_injector(clock=lambda: next(ticks))],
        callback_handler=None,
    )
    await agent.invoke_async("What time is it?")

    assert len(observed_texts) == 2
    assert any(
        "<current_time>" in t
        and "2026-12-21T07:30:00Z" in t
        and "Monday, December 21, 2026" in t
        for t in observed_texts[0]
    )
    assert any(
        "<current_time>" in t and "2026-12-21T07:30:42Z" in t for t in observed_texts[1]
    )

    stored_injected = [
        b["injected"]
        for m in agent.messages
        if m.get("role") == "user"
        for b in m.get("content", [])
        if isinstance(b, dict)
        and "injected" in b
        and b["injected"].get("source") == CURRENT_TIME_INJECTOR_NAME
    ]
    assert len(stored_injected) == 2
    assert "2026-12-21T07:30:00Z" in stored_injected[0]["text"]
    assert "2026-12-21T07:30:42Z" in stored_injected[1]["text"]

    # Verify AgentsOverview advertises ContextInjector (CurrentTime) on all 4 Strands agents.
    overview = build_agents_overview(cfg, paper_agent_system_prompt="System prompt.")
    by_id = {a.agent_id: a for a in overview.agents}
    for aid in (
        "paper_agent",
        "paper_download_agent",
        "reference_crawler_agent",
        "image_generation_agent",
    ):
        assert "ContextInjector (CurrentTime)" in by_id[aid].plugins





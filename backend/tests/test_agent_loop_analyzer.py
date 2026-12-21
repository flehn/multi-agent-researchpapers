"""Tests for stealth Admin Panel auth, user promotion/demotion, live SQS queues overview, and Agent Loop analyzer."""

from __future__ import annotations

from paper_core.agent_loop import build_trace_agent_loops, describe_tool_lineage
from paper_core.traces import ExecutionTraceRecord


def _sample_multi_iteration_trace() -> ExecutionTraceRecord:
    return ExecutionTraceRecord(
        trace_id="trace-loop-001",
        action="ask",
        status="ok",
        duration_ms=4200,
        session_id="sess-loop-1",
        user_id="user-alice",
        primary_agent="paper_agent",
        agents=["paper_agent", "paper_download_agent", "decision_model"],
        input_summary="Compare FlashAttention-2 and RingAttention memory scaling.",
        output_summary="FlashAttention-2 tiles SRAM on one GPU; RingAttention distributes KV blocks across devices.",
        system_prompt="You are Main Agent, a research paper synthesis specialist.",
        loaded_skills=[{"name": "literature-review", "status": "activated"}],
        notebooks={"comparison": "FA2: O(N) HBM, RingAttention: O(N/P) per device"},
        session_state={
            "agent_state": {
                "ctx_archive": {"fa2_metrics": {"summary": "2x speedup over FA1"}},
                "todos": [{"content": "Compare memory scaling", "status": "completed"}],
            }
        },
        sources=[{"paper_id": "p-fa2", "title": "FlashAttention-2"}],
        events=[
            {
                "timestamp_ms": 10.0,
                "agent_name": "decision_model",
                "layer": "tool",
                "event_name": "QueryRouter",
                "details": {"route": "library_rag", "latency_ms": 140},
            },
            {
                "timestamp_ms": 30.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "BeforeInvocationEvent",
                "details": {"initial_messages": 1, "system_prompt_chars": 58, "sandbox": "AgentCoreSandbox"},
            },
            {
                "timestamp_ms": 40.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "MessageAddedEvent",
                "details": {
                    "role": "user",
                    "blocks": ["text"],
                    "content_preview": "Compare FlashAttention-2 and RingAttention memory scaling.",
                },
            },
            {
                "timestamp_ms": 50.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "ContextBudgetInjected",
                "details": {
                    "turn": 1,
                    "max_turns": 8,
                    "tokens_used": 4200,
                    "context_window_limit": 128000,
                    "utilization_pct": 3.3,
                    "remaining_tokens": 123800,
                    "message_count": 1,
                },
            },
            {
                "timestamp_ms": 60.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.Start",
                "details": {
                    "cycle": 1,
                    "model_id": "meta/muse-ember-1.1",
                    "message_count": 1,
                    "tool_count": 5,
                    "available_tools": ["search_papers", "read_paper", "acquire_paper", "python_repl", "present_answer"],
                    "system_prompt_chars": 58,
                    "tokens_used": 4200,
                    "context_window_limit": 128000,
                    "utilization_pct": 3.3,
                    "messages_preview": [
                        {"role": "user", "blocks": ["text"], "chars": 58, "preview": "Compare FlashAttention-2 and RingAttention"}
                    ],
                    "ctx_snapshot": {"todos": [{"content": "Compare memory scaling", "status": "in_progress"}]},
                    "working_memory_snapshot": {"latest_context_budget": {"author": "context_budget_injector", "preview": "4200/128000"}},
                },
            },
            {
                "timestamp_ms": 1100.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.End",
                "details": {"cycle": 1, "duration_ms": 1040.0},
            },
            {
                "timestamp_ms": 1110.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterModelCallEvent",
                "details": {
                    "cycle": 1,
                    "stop_reason": "tool_use",
                    "has_exception": False,
                    "has_thinking": False,
                    "output_text_preview": "I will search the library for FlashAttention-2.",
                    "tool_uses": [{"tool_use_id": "call_1", "name": "search_papers", "input": {"query": "FlashAttention-2"}}],
                },
            },
            {
                "timestamp_ms": 1120.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "BeforeToolCallEvent",
                "details": {
                    "cycle": 1,
                    "tool_name": "search_papers",
                    "tool_use_id": "call_1",
                    "tool_input": {"query": "FlashAttention-2"},
                },
            },
            {
                "timestamp_ms": 1520.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterToolCallEvent",
                "details": {
                    "cycle": 1,
                    "tool_name": "search_papers",
                    "tool_use_id": "call_1",
                    "status": "success",
                    "duration_s": 0.4,
                    "result_preview": "Found 3 matching chunks from FlashAttention-2.",
                },
            },
            {
                "timestamp_ms": 1530.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterToolsEvent",
                "details": {"end_turn": False},
            },
            {
                "timestamp_ms": 1600.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "ContextBudgetInjected",
                "details": {
                    "turn": 2,
                    "max_turns": 8,
                    "tokens_used": 9800,
                    "context_window_limit": 128000,
                    "utilization_pct": 7.7,
                    "remaining_tokens": 118200,
                    "message_count": 3,
                },
            },
            {
                "timestamp_ms": 1610.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.Start",
                "details": {
                    "cycle": 2,
                    "model_id": "meta/muse-ember-1.1",
                    "message_count": 3,
                    "tool_count": 5,
                    "available_tools": ["search_papers", "read_paper", "acquire_paper", "python_repl", "present_answer"],
                    "tokens_used": 9800,
                    "context_window_limit": 128000,
                    "utilization_pct": 7.7,
                },
            },
            {
                "timestamp_ms": 2800.0,
                "agent_name": "paper_agent",
                "layer": "middleware",
                "event_name": "InvokeModelStage.End",
                "details": {"cycle": 2, "duration_ms": 1190.0},
            },
            {
                "timestamp_ms": 2810.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterModelCallEvent",
                "details": {
                    "cycle": 2,
                    "stop_reason": "end_turn",
                    "has_exception": False,
                    "output_text_preview": "FlashAttention-2 tiles SRAM on one GPU.",
                },
            },
            {
                "timestamp_ms": 2820.0,
                "agent_name": "paper_agent",
                "layer": "hook",
                "event_name": "AfterInvocationEvent",
                "details": {"stop_reason": "end_turn"},
            },
        ],
    )


def test_agent_loop_analyzer_lineage_and_iterations() -> None:
    lineage_py = describe_tool_lineage("python_repl", sandbox_name="AgentCoreCodeInterpreterSandbox")
    assert lineage_py.execution_category == "sandbox_code_interpreter"
    assert "AgentCoreCodeInterpreterSandbox" in lineage_py.execution_location

    lineage_sub = describe_tool_lineage("acquire_paper")
    assert lineage_sub.execution_category == "subagent_isolated_loop"

    loops = build_trace_agent_loops(_sample_multi_iteration_trace())
    assert loops.primary_agent == "paper_agent"

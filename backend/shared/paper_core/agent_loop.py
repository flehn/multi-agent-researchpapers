"""Structured per-agent, per-iteration Agent Loop analyzer for Admin Panel visualization.

Transforms any ``ExecutionTraceRecord`` (both newly enriched traces with per-cycle snapshots
and legacy historical traces) into a normalized, interactive Strands Agent Loop model:
- Agent initialization (system prompt, skills, tool/MCP/subagent catalog, initial user message)
- Per-iteration loop cycles (``BeforeModelCallEvent`` -> ``InvokeModelStage.Input`` ->
  ``Model (LLM)`` -> ``InvokeModelStage.Output`` -> ``AfterModelCallEvent`` -> ``toolUse ?`` ->
  ``BeforeToolsEvent`` -> ``ExecuteToolStage`` -> ``AfterToolsEvent`` -> ``Stop_Loop?``)
- Live context window size trajectory across cycles (tokens used, limit, %, delta)
- Full ``ctx`` state snapshot + all available memory options for that agent
- Tool execution location & response storage lineage for every tool call
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from paper_core.agents_catalog import canonicalize_agent_name
from paper_core.traces import ExecutionTraceRecord


class ToolLineageInfo(BaseModel):
    """Describes where a tool executed and how/where its response was stored."""

    execution_location: str
    execution_category: Literal[
        "agentcore_in_process",
        "sandbox_code_interpreter",
        "subagent_isolated_loop",
        "search_and_rerank",
        "external_mcp_server",
        "sqs_lambda_worker",
        "external_api",
        "control_plane",
    ] = "agentcore_in_process"
    response_storage: list[str] = Field(default_factory=list)


def describe_tool_lineage(tool_name: str, *, sandbox_name: str | None = None) -> ToolLineageInfo:
    """Resolve deterministic execution target and storage destinations for any platform tool."""
    name = (tool_name or "").strip()
    lower = name.lower()

    if lower == "search_papers":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Qdrant Cloud (INT8 HNSW + IDF Sparse) + OpenRouter Embed API",
            execution_category="search_and_rerank",
            response_storage=[
                "Conversation Context: returned as toolResult message appended to agent.messages (enters next LLM cycle)",
                "SharedWorkingMemory: candidate sources & retrieval telemetry recorded in working_memory",
                "DynamoDB (agent-storage): RAG search trace persisted under rag_searches/ for RAG Evals",
            ],
        )
    if lower == "read_paper":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> DynamoDB (agent-storage) + Amazon S3 (papers bucket, raw PDF/figures)",
            execution_category="agentcore_in_process",
            response_storage=[
                "Conversation Context: raw PDF pages, text, or extracted figure images returned as multimodal toolResult in agent.messages",
                "SharedWorkingMemory: paper_id appended to working_memory['read_paper_ids'] (tracked for compaction & claim verification)",
            ],
        )
    if lower == "present_answer":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime (in-process structured answer validator & PresentAnswerEndTurnHook)",
            execution_category="agentcore_in_process",
            response_storage=[
                "SharedWorkingMemory: full StructuredAnswer JSON saved to working_memory['structured_answer']",
                "Conversation Context: compact confirmation toolResult appended; PresentAnswerEndTurnHook sets end_turn to halt loop",
                "Long-Term DynamoDB (sessions): persisted as final assistant turn in CHAT#<session_id> after invocation",
            ],
        )
    if lower == "save_paper":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> PyMuPDF Parser + Gemini Decision 2 Gate + Embedder + Storage",
            execution_category="agentcore_in_process",
            response_storage=[
                "Amazon S3 (papers bucket): raw PDF bytes & extracted figure/chart PNG assets",
                "DynamoDB (agent-storage): paper metadata, text chunks, and catalog rows",
                "Qdrant Cloud: INT8 HNSW dense + IDF sparse chunk index points",
                "Amazon SQS (ingestion-queue): enqueues async extract_facts message (and optional crawl_references)",
                "Conversation Context: saved paper_id & citation returned as toolResult in agent.messages",
            ],
        )
    if lower == "acquire_paper":
        return ToolLineageInfo(
            execution_location="Isolated Sub-Agent Loop: paper_download_agent (fresh Strands Agent inside AgentCore Runtime)",
            execution_category="subagent_isolated_loop",
            response_storage=[
                "Amazon S3 + DynamoDB + Qdrant Cloud: verified PDF, chunks, embeddings, and metadata saved if valid",
                "Parent SharedWorkingMemory: child sub-agent trace events & thinking steps merged via merge_child_trace()",
                "Parent Conversation Context: concise acquisition summary returned as toolResult (sub-agent full context discarded)",
            ],
        )
    if lower == "enqueue_paper_downloads":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> DynamoDB BatchJobStore + Amazon SQS (ingestion-queue)",
            execution_category="sqs_lambda_worker",
            response_storage=[
                "DynamoDB (sessions): BatchIngestionJob META + per-paper ITEM# rows persisted",
                "Amazon SQS (ingestion-queue): 1 acquire_paper message per paper fanned out to Lambda Worker",
                "Conversation Context: job_id & queued item count returned as toolResult in agent.messages",
            ],
        )
    if lower == "generate_image":
        return ToolLineageInfo(
            execution_location="Isolated Sub-Agent Loop: image_generation_agent -> OpenRouter FLUX 3 + VLM Visual Critique",
            execution_category="subagent_isolated_loop",
            response_storage=[
                "Amazon S3 (papers bucket) + DynamoDB: rendered diagram image & metadata stored via GeneratedImageStore",
                "Parent SharedWorkingMemory: generated VisualEvidence ref & child trace events merged",
                "Parent Conversation Context: asset_id, URL & critique summary returned as toolResult in agent.messages",
            ],
        )
    if lower == "python_repl":
        sb_label = sandbox_name or "AgentCore Code Interpreter Sandbox"
        return ToolLineageInfo(
            execution_location=f"Isolated Sandbox Container ({sb_label} — bedrock-agentcore Code Interpreter)",
            execution_category="sandbox_code_interpreter",
            response_storage=[
                "Sandbox Filesystem / Ephemeral Session: Python variables & /tmp artifacts live for session lifetime",
                "Conversation Context: stdout/stderr & computed outputs returned as toolResult (screened by Safety Guard)",
            ],
        )
    if lower == "compact_context":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands SummarizingConversationManager.reduce_context()",
            execution_category="agentcore_in_process",
            response_storage=[
                "Agent Session State (ctx): outsourced state_entries, notes & workspace pointers saved to agent.state['ctx_archive']",
                "Conversation Context: older agent.messages replaced by condensed summary message; pointer map returned as toolResult",
            ],
        )
    if lower == "read_context_state":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands Session State Reader (agent.state['ctx_archive'])",
            execution_category="agentcore_in_process",
            response_storage=[
                "Conversation Context: requested archived entries re-hydrated into agent.messages as toolResult",
            ],
        )
    if lower == "notebook":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands Vended Notebook Tool",
            execution_category="agentcore_in_process",
            response_storage=[
                "Agent Session State (ctx): persisted in agent.state['notebooks'][name] (survives context compaction & turns)",
                "Conversation Context: operation result returned as toolResult in agent.messages",
            ],
        )
    if lower in ("todo_write", "todos"):
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands Vended Todos Plugin",
            execution_category="agentcore_in_process",
            response_storage=[
                "Agent Session State (ctx): task list persisted in agent.state['todos'] (used by GoalLoop & ContextInjector)",
                "Conversation Context: updated task counts returned as toolResult in agent.messages",
            ],
        )
    if lower == "skills":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands AgentSkills Plugin (local SKILL.md loader)",
            execution_category="agentcore_in_process",
            response_storage=[
                "Agent Session State (ctx): activated skill recorded in agent.state['agent_skills']",
                "Conversation Context: SKILL.md instructions injected into agent.messages / system prompt",
            ],
        )
    if lower == "web_fetch":
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands Vended web_fetch (outbound HTTPS -> Markdown)",
            execution_category="external_api",
            response_storage=[
                "Conversation Context: fetched Markdown returned as toolResult (screened by Gemini Decision 2 Safety Guard)",
            ],
        )
    if lower.startswith(("paper_search_", "scihub_", "mcp_")):
        server = "Sci-Hub MCP Server (stdio/HTTP)" if lower.startswith("scihub_") else "Paper Search MCP Server (stdio/HTTP)"
        return ToolLineageInfo(
            execution_location=f"External MCP Tool Server ({server}) invoked from AgentCore Runtime",
            execution_category="external_mcp_server",
            response_storage=[
                "McpToolResultCompactorHook: oversized MCP payloads compacted before entering LLM context",
                "Conversation Context: compacted search results / paper metadata returned as toolResult (Safety Guard screened)",
            ],
        )
    if lower in ("stash_read", "read"):
        return ToolLineageInfo(
            execution_location="AgentCore Runtime -> Strands Stash Workspace (S3 / local offload reader)",
            execution_category="agentcore_in_process",
            response_storage=[
                "Conversation Context: requested slice of offloaded artifact returned as toolResult in agent.messages",
            ],
        )
    return ToolLineageInfo(
        execution_location="AgentCore Runtime (in-process Strands tool executor)",
        execution_category="agentcore_in_process",
        response_storage=[
            "Conversation Context: returned as toolResult message appended to agent.messages",
        ],
    )


class MemoryOptionStatus(BaseModel):
    """Describes one memory layer available to an agent and what it held during this run."""

    memory_id: str
    name: str
    tier: Literal["active_context", "in_session", "session_state_ctx", "long_term", "external_index"]
    backing_store: str
    description: str
    available: bool = True
    populated: bool = False
    item_count: int | None = None
    summary: str = ""
    keys: list[str] = Field(default_factory=list)


class LoopContextSize(BaseModel):
    """Context window measurement for one loop iteration."""

    tokens_used: int | None = None
    context_window_limit: int | None = None
    utilization_pct: float | None = None
    remaining_tokens: int | None = None
    delta_tokens: int | None = None
    message_count: int | None = None
    system_prompt_chars: int | None = None
    tool_count: int | None = None
    source: Literal["context_budget", "middleware_estimate", "projected_hook", "unavailable"] = "unavailable"


class LoopToolCallDetail(BaseModel):
    """One tool invocation inside a loop iteration's ExecuteToolStage."""

    tool_use_id: str
    tool_name: str
    status: str = "unknown"
    start_ms: float | None = None
    duration_ms: float | None = None
    input: Any = None
    result_preview: str = ""
    safety_verdict: str | None = None
    safety_reason: str | None = None
    execution_location: str = ""
    execution_category: str = "agentcore_in_process"
    response_storage: list[str] = Field(default_factory=list)


class LoopHookAnnotation(BaseModel):
    """Compact hook/middleware event that fired during a phase of the loop."""

    event_name: str
    layer: str
    timestamp_ms: float
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class AgentLoopIteration(BaseModel):
    """Complete data for a single iteration (cycle) of an agent's loop."""

    cycle: int
    start_ms: float | None = None
    end_ms: float | None = None
    duration_ms: float | None = None
    model_id: str = ""
    context_size: LoopContextSize = Field(default_factory=LoopContextSize)
    before_model_hooks: list[LoopHookAnnotation] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list)
    messages_preview: list[dict[str, Any]] = Field(default_factory=list)
    injected_context_budget: dict[str, Any] | None = None
    ctx_snapshot: dict[str, Any] = Field(default_factory=dict)
    working_memory_snapshot: dict[str, Any] = Field(default_factory=dict)
    model_output_text: str = ""
    thinking_steps: list[dict[str, Any]] = Field(default_factory=list)
    tool_uses_requested: list[dict[str, Any]] = Field(default_factory=list)
    stop_reason: str = ""
    has_exception: bool = False
    has_tool_use: bool = False
    tools_called: list[LoopToolCallDetail] = Field(default_factory=list)
    after_tools_end_turn: bool = False
    compaction_event: dict[str, Any] | None = None
    loop_decision: Literal[
        "continue_loop",
        "final_answer",
        "end_turn_hook",
        "goal_loop_resume",
        "error",
        "unknown",
    ] = "unknown"
    loop_decision_reason: str = ""


class AgentLoopTimeline(BaseModel):
    """Full reconstructed Strands Agent Loop for one agent inside a trace."""

    agent_id: str
    is_primary: bool = False
    loop_kind: Literal["strands_event_loop", "control_plane", "pipeline"] = "strands_event_loop"
    model_id: str = ""
    sandbox: str | None = None
    system_prompt: str = ""
    system_prompt_chars: int = 0
    loaded_skills: list[dict[str, Any]] = Field(default_factory=list)
    initial_message_count: int = 0
    initial_user_message: str = ""
    available_tools: list[str] = Field(default_factory=list)
    iterations: list[AgentLoopIteration] = Field(default_factory=list)
    memory_options: list[MemoryOptionStatus] = Field(default_factory=list)
    final_stop_reason: str = ""
    final_output_summary: str = ""
    total_tool_calls: int = 0
    peak_context_tokens: int | None = None
    peak_context_pct: float | None = None
    context_window_limit: int | None = None
    non_loop_events: list[LoopHookAnnotation] = Field(default_factory=list)


class TraceAgentLoopsResponse(BaseModel):
    """Per-agent loop breakdown for a single ExecutionTraceRecord."""

    trace_id: str
    action: str
    status: str
    started_at_ms: int
    duration_ms: int
    session_id: str = ""
    user_id: str = ""
    primary_agent: str = ""
    agents: list[AgentLoopTimeline] = Field(default_factory=list)


def _build_memory_options_for_agent(
    *,
    agent_id: str,
    trace: ExecutionTraceRecord,
    peak_tokens: int | None,
    window_limit: int | None,
    peak_pct: float | None,
    last_ctx: dict[str, Any],
    last_wm: dict[str, Any],
) -> list[MemoryOptionStatus]:
    session_state = trace.session_state or {}
    agent_state = (
        session_state.get("agent_state")
        if isinstance(session_state.get("agent_state"), dict)
        else {}
    )
    if isinstance(last_ctx.get("agent_state"), dict):
        agent_state = {**agent_state, **last_ctx["agent_state"]}

    ctx_archive = agent_state.get("ctx_archive") if isinstance(agent_state.get("ctx_archive"), dict) else {}
    notebooks = trace.notebooks or {}
    todos = agent_state.get("todos") if isinstance(agent_state.get("todos"), list) else []
    stash = trace.stash or {}
    sources = trace.sources or []
    wm_keys = sorted(str(k) for k in last_wm) if isinstance(last_wm, dict) else []

    is_main = agent_id == "paper_agent"
    is_control_plane = agent_id == "decision_model"

    options: list[MemoryOptionStatus] = [
        MemoryOptionStatus(
            memory_id="active_context_window",
            name="Active LLM Context Window",
            tier="active_context",
            backing_store="In-flight Model.stream() prompt (system_prompt + messages + toolConfig)",
            description=(
                "Tokens directly visible to the LLM on the current iteration. Managed by "
                "SummarizingConversationManager + compact_context tool."
            ),
            available=not is_control_plane,
            populated=peak_tokens is not None and peak_tokens > 0,
            item_count=peak_tokens,
            summary=(
                f"Peak {peak_tokens:,} / {window_limit:,} tokens ({peak_pct:.1f}%)"
                if peak_tokens is not None and window_limit
                else (f"Peak ~{peak_tokens:,} tokens" if peak_tokens is not None else "No token snapshot recorded")
            ),
        ),
        MemoryOptionStatus(
            memory_id="shared_working_memory",
            name="Shared In-Session Working Memory",
            tier="in_session",
            backing_store="SharedWorkingMemory (invocation_state['working_memory'])",
            description=(
                "Request-scoped ephemeral scratchpad shared across Main Agent and delegated "
                "sub-agents (structured_answer, read_paper_ids, latest_context_budget, merged trace events)."
            ),
            available=True,
            populated=bool(wm_keys or sources),
            item_count=len(wm_keys) if wm_keys else len(sources),
            summary=(
                f"{len(wm_keys)} working-memory key(s) captured"
                if wm_keys
                else f"{len(sources)} source citation(s) + request trace board"
            ),
            keys=wm_keys[:20],
        ),
        MemoryOptionStatus(
            memory_id="ctx_archive",
            name="Outsourced Context Archive (ctx_archive)",
            tier="session_state_ctx",
            backing_store="Strands agent.state['ctx_archive'] (via compact_context / read_context_state)",
            description=(
                "Durable key-value findings & workspace pointers archived outside the LLM message "
                "window before compaction so the model can re-read them on demand."
            ),
            available=is_main,
            populated=bool(ctx_archive),
            item_count=len(ctx_archive),
            summary=(
                f"{len(ctx_archive)} archived entry/entries"
                if ctx_archive
                else "Empty (no compaction triggered in this run)"
            ),
            keys=sorted(str(k) for k in ctx_archive)[:20],
        ),
        MemoryOptionStatus(
            memory_id="notebooks",
            name="Session Notebooks",
            tier="session_state_ctx",
            backing_store="Strands agent.state['notebooks'] (vended notebook tool)",
            description=(
                "Named scratchpads persisted across turns and compactions for intermediate derivations, "
                "comparison tables, and multi-step synthesis."
            ),
            available=is_main,
            populated=bool(notebooks),
            item_count=len(notebooks),
            summary=f"{len(notebooks)} notebook(s)" if notebooks else "No notebooks written",
            keys=sorted(notebooks.keys())[:15],
        ),
        MemoryOptionStatus(
            memory_id="todos",
            name="Goal & Task Checklist (Todos)",
            tier="session_state_ctx",
            backing_store="Strands agent.state['todos'] (Todos plugin + Decision GoalLoop)",
            description=(
                "Structured task checklist evaluated by ContextInjector every turn and by the "
                "Decision GoalLoop to decide whether the agent finished all user goals."
            ),
            available=is_main,
            populated=bool(todos),
            item_count=len(todos),
            summary=f"{len(todos)} task(s) tracked" if todos else "No todos created",
        ),
        MemoryOptionStatus(
            memory_id="strands_stash",
            name="Strands Stash Offload",
            tier="in_session",
            backing_store="StashWorkspace (S3 / local file offload for oversized artifacts)",
            description=(
                "Off-context file storage used by crawlers and large tool outputs so bulky raw "
                "content stays outside the LLM token window and is read selectively."
            ),
            available=agent_id in ("paper_agent", "reference_crawler_agent", "paper_download_agent"),
            populated=bool(stash),
            item_count=len(stash) if isinstance(stash, dict) else 0,
            summary=f"{len(stash)} stash entry/entries" if stash else "No offloaded stash files",
            keys=sorted(str(k) for k in stash)[:15] if isinstance(stash, dict) else [],
        ),
        MemoryOptionStatus(
            memory_id="long_term_dynamodb",
            name="Long-Term NoSQL Memory (DynamoDB)",
            tier="long_term",
            backing_store="DynamoDB (sessions table + agent-storage table)",
            description=(
                "Per-user persistent ChatHistory (CHAT#<session_id>), Strands SnapshotSessionManager "
                "HistorySessionState, UserInterestProfile, PaperFacts, and ExecutionTraceRecords."
            ),
            available=True,
            populated=bool(trace.session_id),
            summary=f"Session '{trace.session_id[:24]}' persisted per user",
        ),
        MemoryOptionStatus(
            memory_id="vector_rag_library",
            name="Shared Research Library (Qdrant Cloud + S3)",
            tier="external_index",
            backing_store="Qdrant Cloud (INT8 HNSW + IDF Sparse) + DynamoDB catalog + S3 raw PDFs & figures",
            description=(
                "Shared semantic + lexical paper index queried on-demand via search_papers and "
                "read_paper (raw multimodal PDF pages & figure PNGs)."
            ),
            available=not is_control_plane,
            populated=bool(sources),
            item_count=len(sources),
            summary=f"{len(sources)} cited paper source(s) used in this trace",
        ),
    ]
    return options


def build_trace_agent_loops(trace: ExecutionTraceRecord) -> TraceAgentLoopsResponse:
    """Reconstruct per-agent Strands Event Loops from an ``ExecutionTraceRecord``."""
    primary_agent, participating = trace.resolved_agents()
    events = list(trace.events or [])
    thinking_steps = list(trace.thinking_steps or [])
    metrics = dict(trace.metrics or {})

    # Bucket events and thinking steps by canonical agent name
    events_by_agent: dict[str, list[dict[str, Any]]] = {a: [] for a in participating}
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ag = canonicalize_agent_name(str(ev.get("agent_name") or "")) or primary_agent or "paper_agent"
        events_by_agent.setdefault(ag, []).append(ev)
        if ag not in participating:
            participating.append(ag)

    thinking_by_agent: dict[str, list[dict[str, Any]]] = {a: [] for a in participating}
    for step in thinking_steps:
        if not isinstance(step, dict):
            continue
        ag = canonicalize_agent_name(str(step.get("agent_name") or "")) or primary_agent or "paper_agent"
        thinking_by_agent.setdefault(ag, []).append(step)

    agent_loops: list[AgentLoopTimeline] = []
    for agent_id in participating:
        ag_events = events_by_agent.get(agent_id, [])
        ag_thinking = thinking_by_agent.get(agent_id, [])
        is_primary = agent_id == primary_agent

        loop_kind: Literal["strands_event_loop", "control_plane", "pipeline"]
        if agent_id == "decision_model":
            loop_kind = "control_plane"
        elif agent_id in ("fact_extractor", "fact_synthesizer"):
            loop_kind = "pipeline"
        else:
            loop_kind = "strands_event_loop"

        timeline = _build_single_agent_loop(
            agent_id=agent_id,
            is_primary=is_primary,
            loop_kind=loop_kind,
            trace=trace,
            ag_events=ag_events,
            ag_thinking=ag_thinking,
            metrics=metrics,
        )
        agent_loops.append(timeline)

    return TraceAgentLoopsResponse(
        trace_id=trace.trace_id,
        action=trace.action,
        status=trace.status,
        started_at_ms=trace.started_at_ms,
        duration_ms=trace.duration_ms,
        session_id=trace.session_id,
        user_id=trace.user_id,
        primary_agent=primary_agent,
        agents=agent_loops,
    )


def _build_single_agent_loop(
    *,
    agent_id: str,
    is_primary: bool,
    loop_kind: Literal["strands_event_loop", "control_plane", "pipeline"],
    trace: ExecutionTraceRecord,
    ag_events: list[dict[str, Any]],
    ag_thinking: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> AgentLoopTimeline:
    sandbox_name: str | None = None
    initial_messages = 0
    initial_user_msg = trace.input_summary if is_primary else ""
    sys_prompt = trace.system_prompt if is_primary else ""
    sys_prompt_chars = len(sys_prompt)
    available_tools_global: list[str] = []
    final_stop_reason = str(metrics.get("stop_reason") or "") if is_primary else ""
    model_id_default = str(
        metrics.get("model_id")
        or metrics.get("download_agent_model")
        or metrics.get("decision_model_id")
        or ""
    )

    if loop_kind != "strands_event_loop":
        non_loop: list[LoopHookAnnotation] = []
        for ev in ag_events:
            ev_name = str(ev.get("event_name") or "")
            d = ev.get("details") if isinstance(ev.get("details"), dict) else {}
            non_loop.append(
                LoopHookAnnotation(
                    event_name=ev_name,
                    layer=str(ev.get("layer") or "tool"),
                    timestamp_ms=float(ev.get("timestamp_ms") or 0.0),
                    summary=str(d.get("verdict") or d.get("route") or d.get("note") or ""),
                    details=dict(d),
                )
            )
        memory_opts = _build_memory_options_for_agent(
            agent_id=agent_id,
            trace=trace,
            peak_tokens=None,
            window_limit=None,
            peak_pct=None,
            last_ctx={},
            last_wm={},
        )
        return AgentLoopTimeline(
            agent_id=agent_id,
            is_primary=is_primary,
            loop_kind=loop_kind,
            model_id="gemini-decision-2" if agent_id == "decision_model" else model_id_default,
            system_prompt=sys_prompt,
            system_prompt_chars=sys_prompt_chars,
            loaded_skills=list(trace.loaded_skills) if is_primary else [],
            initial_user_message=initial_user_msg,
            memory_options=memory_opts,
            final_stop_reason=final_stop_reason,
            final_output_summary=trace.output_summary if is_primary else "",
            non_loop_events=non_loop,
        )

    # Reconstruct iterative Strands Event Loop cycles
    iterations: list[AgentLoopIteration] = []
    current: AgentLoopIteration | None = None
    pending_before_hooks: list[LoopHookAnnotation] = []
    pending_budget: dict[str, Any] | None = None
    pending_projected_tokens: int | None = None
    pending_compaction: dict[str, Any] | None = None
    seen_initial_user_msg = False
    open_tools: dict[str, LoopToolCallDetail] = {}
    last_ctx_snapshot: dict[str, Any] = {}
    last_wm_snapshot: dict[str, Any] = {}
    default_window_limit: int | None = None

    def _start_new_cycle(ts_ms: float) -> AgentLoopIteration:
        nonlocal current, pending_before_hooks, pending_budget, pending_projected_tokens, pending_compaction
        cycle_num = len(iterations) + 1
        it = AgentLoopIteration(
            cycle=cycle_num,
            start_ms=ts_ms,
            model_id=model_id_default,
            before_model_hooks=list(pending_before_hooks),
            injected_context_budget=pending_budget,
            compaction_event=pending_compaction,
        )
        if pending_budget:
            it.context_size = LoopContextSize(
                tokens_used=_as_int(pending_budget.get("tokens_used")),
                context_window_limit=_as_int(pending_budget.get("context_window_limit")),
                utilization_pct=_as_float(pending_budget.get("utilization_pct")),
                remaining_tokens=_as_int(pending_budget.get("remaining_tokens")),
                message_count=_as_int(pending_budget.get("message_count")),
                source="context_budget",
            )
        elif pending_projected_tokens is not None:
            it.context_size = LoopContextSize(
                tokens_used=pending_projected_tokens,
                source="projected_hook",
            )
        pending_before_hooks = []
        pending_budget = None
        pending_projected_tokens = None
        pending_compaction = None
        iterations.append(it)
        current = it
        return it

    for ev in ag_events:
        ev_name = str(ev.get("event_name") or "")
        layer = str(ev.get("layer") or "")
        ts_ms = float(ev.get("timestamp_ms") or 0.0)
        d = ev.get("details") if isinstance(ev.get("details"), dict) else {}

        if ev_name == "BeforeInvocationEvent":
            initial_messages = int(d.get("initial_messages") or initial_messages)
            if d.get("system_prompt_chars"):
                sys_prompt_chars = int(d["system_prompt_chars"])
            if d.get("sandbox"):
                sandbox_name = str(d["sandbox"])
            continue

        if ev_name == "MessageAddedEvent":
            role = str(d.get("role") or "")
            preview = str(d.get("content_preview") or "")
            if not seen_initial_user_msg and role == "user":
                seen_initial_user_msg = True
                if preview:
                    initial_user_msg = preview
            if current is not None:
                current.before_model_hooks.append(
                    LoopHookAnnotation(
                        event_name="MessageAddedEvent",
                        layer=layer,
                        timestamp_ms=ts_ms,
                        summary=f"role={role} blocks={d.get('blocks') or []}",
                        details=dict(d),
                    )
                )
            continue

        if ev_name == "ContextBudgetInjected":
            pending_budget = dict(d)
            if _as_int(d.get("context_window_limit")):
                default_window_limit = _as_int(d.get("context_window_limit"))
            pending_before_hooks.append(
                LoopHookAnnotation(
                    event_name=ev_name,
                    layer=layer,
                    timestamp_ms=ts_ms,
                    summary=(
                        f"{d.get('tokens_used', '?')} / {d.get('context_window_limit', '?')} tokens "
                        f"({d.get('utilization_pct', '?')}%)"
                    ),
                    details=dict(d),
                )
            )
            continue

        if ev_name == "BeforeModelCallEvent":
            proj = _as_int(d.get("projected_input_tokens"))
            if proj is not None:
                pending_projected_tokens = proj
            pending_before_hooks.append(
                LoopHookAnnotation(
                    event_name=ev_name,
                    layer=layer,
                    timestamp_ms=ts_ms,
                    summary=f"projected_input_tokens={proj}" if proj is not None else "Pre-model hook",
                    details=dict(d),
                )
            )
            continue

        if ev_name == "InvokeModelStage.Start":
            it = _start_new_cycle(ts_ms)
            if d.get("model_id"):
                it.model_id = str(d["model_id"])
            if isinstance(d.get("available_tools"), list):
                it.available_tools = [str(t) for t in d["available_tools"]]
                if not available_tools_global:
                    available_tools_global = list(it.available_tools)
            if isinstance(d.get("messages_preview"), list):
                it.messages_preview = [dict(m) for m in d["messages_preview"] if isinstance(m, dict)]
            if isinstance(d.get("ctx_snapshot"), dict):
                it.ctx_snapshot = dict(d["ctx_snapshot"])
                last_ctx_snapshot = dict(d["ctx_snapshot"])
            if isinstance(d.get("working_memory_snapshot"), dict):
                it.working_memory_snapshot = dict(d["working_memory_snapshot"])
                last_wm_snapshot = dict(d["working_memory_snapshot"])

            msg_cnt = _as_int(d.get("message_count"))
            tool_cnt = _as_int(d.get("tool_count"))
            sp_chars = _as_int(d.get("system_prompt_chars"))
            if sp_chars:
                sys_prompt_chars = sp_chars

            # Fill context size from middleware if ContextBudgetInjected didn't fire (e.g. sub-agents)
            mw_tokens = _as_int(d.get("tokens_used"))
            mw_limit = _as_int(d.get("context_window_limit")) or default_window_limit
            mw_pct = _as_float(d.get("utilization_pct"))
            if it.context_size.tokens_used is None and mw_tokens is not None:
                it.context_size.tokens_used = mw_tokens
                it.context_size.source = "middleware_estimate"
            if it.context_size.context_window_limit is None and mw_limit is not None:
                it.context_size.context_window_limit = mw_limit
                default_window_limit = mw_limit
            if it.context_size.utilization_pct is None and mw_pct is not None:
                it.context_size.utilization_pct = mw_pct
            elif (
                it.context_size.utilization_pct is None
                and it.context_size.tokens_used is not None
                and it.context_size.context_window_limit
            ):
                it.context_size.utilization_pct = round(
                    (it.context_size.tokens_used / it.context_size.context_window_limit) * 100.0,
                    1,
                )
            if (
                it.context_size.remaining_tokens is None
                and it.context_size.tokens_used is not None
                and it.context_size.context_window_limit
            ):
                it.context_size.remaining_tokens = max(
                    0, it.context_size.context_window_limit - it.context_size.tokens_used
                )
            it.context_size.message_count = msg_cnt or it.context_size.message_count
            it.context_size.tool_count = tool_cnt
            it.context_size.system_prompt_chars = sp_chars or sys_prompt_chars
            continue

        if ev_name == "InvokeModelStage.End":
            if current is None:
                current = _start_new_cycle(ts_ms)
            current.end_ms = ts_ms
            dur = _as_float(d.get("duration_ms"))
            if dur is not None:
                current.duration_ms = round(dur, 1)
            elif current.start_ms is not None:
                current.duration_ms = round(max(0.0, ts_ms - current.start_ms), 1)
            continue

        if ev_name == "AfterModelCallEvent":
            if current is None:
                current = _start_new_cycle(ts_ms)
            current.stop_reason = str(d.get("stop_reason") or current.stop_reason)
            current.has_exception = bool(d.get("has_exception"))
            if d.get("output_text_preview"):
                current.model_output_text = str(d["output_text_preview"])
            if isinstance(d.get("tool_uses"), list):
                current.tool_uses_requested = [
                    dict(tu) for tu in d["tool_uses"] if isinstance(tu, dict)
                ]
                if current.tool_uses_requested:
                    current.has_tool_use = True
            if current.stop_reason == "tool_use":
                current.has_tool_use = True
            continue

        if ev_name == "BeforeToolsEvent":
            if current is None:
                current = _start_new_cycle(ts_ms)
            current.has_tool_use = True
            continue

        if ev_name == "BeforeToolCallEvent":
            if current is None:
                current = _start_new_cycle(ts_ms)
            current.has_tool_use = True
            tname = str(d.get("tool_name") or "tool")
            tuid = str(d.get("tool_use_id") or f"{tname}-{len(current.tools_called) + 1}")
            lineage = describe_tool_lineage(tname, sandbox_name=sandbox_name)
            item = LoopToolCallDetail(
                tool_use_id=tuid,
                tool_name=tname,
                status="running",
                start_ms=ts_ms,
                input=d.get("tool_input"),
                execution_location=str(d.get("execution_location") or lineage.execution_location),
                execution_category=str(d.get("execution_category") or lineage.execution_category),
                response_storage=(
                    list(d["response_storage"])
                    if isinstance(d.get("response_storage"), list) and d["response_storage"]
                    else list(lineage.response_storage)
                ),
            )
            current.tools_called.append(item)
            open_tools[tuid] = item
            continue

        if ev_name == "AfterToolCallEvent":
            if current is None:
                current = _start_new_cycle(ts_ms)
            tname = str(d.get("tool_name") or "tool")
            tuid = str(d.get("tool_use_id") or "")
            item = open_tools.get(tuid)
            if item is None:
                item = next(
                    (
                        t
                        for t in reversed(current.tools_called)
                        if t.tool_name == tname and t.status == "running"
                    ),
                    None,
                )
            if item is None:
                lineage = describe_tool_lineage(tname, sandbox_name=sandbox_name)
                item = LoopToolCallDetail(
                    tool_use_id=tuid or f"{tname}-{len(current.tools_called) + 1}",
                    tool_name=tname,
                    execution_location=str(d.get("execution_location") or lineage.execution_location),
                    execution_category=str(d.get("execution_category") or lineage.execution_category),
                    response_storage=(
                        list(d["response_storage"])
                        if isinstance(d.get("response_storage"), list) and d["response_storage"]
                        else list(lineage.response_storage)
                    ),
                )
                current.tools_called.append(item)
            item.status = str(d.get("status") or "success")
            if d.get("duration_s") is not None:
                item.duration_ms = round(float(d["duration_s"]) * 1000.0, 1)
            elif item.start_ms is not None:
                item.duration_ms = round(max(0.0, ts_ms - item.start_ms), 1)
            if d.get("result_preview"):
                item.result_preview = str(d["result_preview"])
            if isinstance(d.get("response_storage"), list) and d["response_storage"]:
                item.response_storage = [str(x) for x in d["response_storage"]]
            if d.get("execution_location"):
                item.execution_location = str(d["execution_location"])
            continue

        if ev_name == "AfterToolsEvent":
            if current is not None:
                current.after_tools_end_turn = bool(d.get("end_turn"))
            continue

        if ev_name == "ContextCompacted":
            if current is not None:
                current.compaction_event = dict(d)
            else:
                pending_compaction = dict(d)
            continue

        if ev_name == "AfterInvocationEvent":
            if d.get("stop_reason"):
                final_stop_reason = str(d["stop_reason"])
            continue

        if ev_name.startswith(("ModelInputSafety", "ToolOutputSafety", "GoalLoop", "SafetyGuard")):
            ann = LoopHookAnnotation(
                event_name=ev_name,
                layer=layer,
                timestamp_ms=ts_ms,
                summary=str(d.get("verdict") or d.get("status") or d.get("reason") or ""),
                details=dict(d),
            )
            if current is not None:
                current.before_model_hooks.append(ann)
                # Attach safety verdict to matching tool if present
                tname = str(d.get("tool_name") or "")
                if tname and current.tools_called:
                    for tc in reversed(current.tools_called):
                        if tc.tool_name == tname and tc.safety_verdict is None:
                            tc.safety_verdict = str(d.get("verdict") or d.get("status") or "safe")
                            if d.get("reason"):
                                tc.safety_reason = str(d["reason"])
                            break
            else:
                pending_before_hooks.append(ann)

    # Attach thinking steps to their respective cycles
    for step in ag_thinking:
        cy = _as_int(step.get("cycle")) or 1
        target = next((it for it in iterations if it.cycle == cy), None)
        if target is None and iterations:
            target = iterations[-1]
        if target is not None:
            target.thinking_steps.append(dict(step))

    # Populate deltas, loop decisions, and fallback ctx from trace.session_state
    prev_tokens: int | None = None
    peak_tokens: int | None = None
    peak_pct: float | None = None
    total_tools = 0
    for idx, it in enumerate(iterations):
        total_tools += len(it.tools_called)
        if not it.ctx_snapshot and is_primary and trace.session_state:
            it.ctx_snapshot = dict(trace.session_state)
        if it.context_size.tokens_used is not None:
            if prev_tokens is not None:
                it.context_size.delta_tokens = it.context_size.tokens_used - prev_tokens
            prev_tokens = it.context_size.tokens_used
            if peak_tokens is None or it.context_size.tokens_used > peak_tokens:
                peak_tokens = it.context_size.tokens_used
        if it.context_size.utilization_pct is not None and (
            peak_pct is None or it.context_size.utilization_pct > peak_pct
        ):
            peak_pct = it.context_size.utilization_pct

        is_last = idx == len(iterations) - 1
        if it.has_exception:
            it.loop_decision = "error"
            it.loop_decision_reason = "Model call raised an exception."
        elif it.after_tools_end_turn:
            it.loop_decision = "end_turn_hook"
            it.loop_decision_reason = "AfterToolsEvent.end_turn halted loop after present_answer succeeded."
        elif it.has_tool_use and not is_last:
            it.loop_decision = "continue_loop"
            it.loop_decision_reason = (
                f"{len(it.tools_called)} tool result(s) appended to messages -> next cycle {it.cycle + 1}."
            )
        elif is_last and not it.has_tool_use:
            it.loop_decision = "final_answer"
            it.loop_decision_reason = f"Model finished without tool calls (stop_reason={it.stop_reason or final_stop_reason or 'end_turn'})."
        elif is_last and it.has_tool_use:
            it.loop_decision = "final_answer"
            it.loop_decision_reason = f"Loop ended after tools (stop_reason={final_stop_reason or it.stop_reason or 'end_turn'})."
        else:
            it.loop_decision = "continue_loop"
            it.loop_decision_reason = f"Proceeded to cycle {it.cycle + 1}."

    if not available_tools_global and is_primary:
        inv_ctx = (trace.session_state or {}).get("invocation_context")
        if isinstance(inv_ctx, dict):
            tc_summary = inv_ctx.get("tool_config_summary")
            if isinstance(tc_summary, dict) and isinstance(tc_summary.get("tool_names"), list):
                available_tools_global = [str(t) for t in tc_summary["tool_names"]]

    memory_opts = _build_memory_options_for_agent(
        agent_id=agent_id,
        trace=trace,
        peak_tokens=peak_tokens,
        window_limit=default_window_limit,
        peak_pct=peak_pct,
        last_ctx=last_ctx_snapshot,
        last_wm=last_wm_snapshot,
    )

    return AgentLoopTimeline(
        agent_id=agent_id,
        is_primary=is_primary,
        loop_kind=loop_kind,
        model_id=iterations[0].model_id if iterations and iterations[0].model_id else model_id_default,
        sandbox=sandbox_name,
        system_prompt=sys_prompt,
        system_prompt_chars=sys_prompt_chars,
        loaded_skills=list(trace.loaded_skills) if is_primary else [],
        initial_message_count=initial_messages,
        initial_user_message=initial_user_msg,
        available_tools=available_tools_global,
        iterations=iterations,
        memory_options=memory_opts,
        final_stop_reason=final_stop_reason,
        final_output_summary=trace.output_summary if is_primary else "",
        total_tool_calls=total_tools,
        peak_context_tokens=peak_tokens,
        peak_context_pct=peak_pct,
        context_window_limit=default_window_limit,
    )


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


__all__ = [
    "AgentLoopIteration",
    "AgentLoopTimeline",
    "LoopContextSize",
    "LoopHookAnnotation",
    "LoopToolCallDetail",
    "MemoryOptionStatus",
    "ToolLineageInfo",
    "TraceAgentLoopsResponse",
    "build_trace_agent_loops",
    "describe_tool_lineage",
]

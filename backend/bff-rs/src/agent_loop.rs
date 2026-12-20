use std::collections::HashMap;

use serde::Serialize;
use serde_json::{Map, Value, json};

pub fn canonicalize_agent_name(name: Option<&str>) -> String {
    let cleaned = name.unwrap_or("").trim();
    match cleaned {
        "" => String::new(),
        "reference_crawler" => "reference_crawler_agent".into(),
        "download_agent" => "paper_download_agent".into(),
        "image_agent" => "image_generation_agent".into(),
        other => other.into(),
    }
}

fn action_default_agent(action: &str) -> &'static str {
    match action {
        "ask" | "ingest_upload" | "ingest_link" => "paper_agent",
        "backfill_facts" => "fact_extractor",
        "cross_paper_synthesis" => "fact_synthesizer",
        "challenge_facts" => "fact_challenger",
        "crawl_references" => "reference_crawler_agent",
        "generate_image" => "image_generation_agent",
        _ => "paper_agent",
    }
}

pub fn extract_agents_from_trace(trace: &Value) -> (String, Vec<String>) {
    let action = trace.get("action").and_then(|v| v.as_str()).unwrap_or("");
    let primary_agent = trace
        .get("primary_agent")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mut seen: Vec<String> = Vec::new();
    let push_unique = |seen: &mut Vec<String>, raw: Option<&str>| {
        let c = canonicalize_agent_name(raw);
        if !c.is_empty() && !seen.contains(&c) {
            seen.push(c);
        }
    };

    push_unique(&mut seen, Some(primary_agent));
    if let Some(arr) = trace.get("agents").and_then(|v| v.as_array()) {
        for v in arr {
            push_unique(&mut seen, v.as_str());
        }
    }
    if let Some(arr) = trace.get("events").and_then(|v| v.as_array()) {
        for ev in arr {
            push_unique(&mut seen, ev.get("agent_name").and_then(|v| v.as_str()));
        }
    }
    if let Some(arr) = trace.get("thinking_steps").and_then(|v| v.as_array()) {
        for st in arr {
            push_unique(&mut seen, st.get("agent_name").and_then(|v| v.as_str()));
        }
    }

    if seen.is_empty() {
        let has_dl = trace
            .get("metrics")
            .and_then(|m| m.get("download_agent_model"))
            .and_then(|v| v.as_str())
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        if action == "ingest_link" && has_dl {
            push_unique(&mut seen, Some("paper_download_agent"));
        } else {
            push_unique(&mut seen, Some(action_default_agent(action)));
        }
    }

    let mut resolved_primary = canonicalize_agent_name(Some(primary_agent));
    if resolved_primary.is_empty() {
        if action == "crawl_references" && seen.iter().any(|s| s == "reference_crawler_agent") {
            resolved_primary = "reference_crawler_agent".into();
        } else if action == "generate_image" && seen.iter().any(|s| s == "image_generation_agent") {
            resolved_primary = "image_generation_agent".into();
        } else if action == "backfill_facts" && seen.iter().any(|s| s == "fact_extractor") {
            resolved_primary = "fact_extractor".into();
        } else if action == "cross_paper_synthesis" && seen.iter().any(|s| s == "fact_synthesizer")
        {
            resolved_primary = "fact_synthesizer".into();
        } else if action == "challenge_facts" && seen.iter().any(|s| s == "fact_challenger") {
            resolved_primary = "fact_challenger".into();
        } else if action == "ingest_link"
            && seen.iter().any(|s| s == "paper_download_agent")
            && !seen.iter().any(|s| s == "paper_agent")
        {
            resolved_primary = "paper_download_agent".into();
        } else {
            resolved_primary = seen
                .iter()
                .find(|s| s.as_str() != "decision_model")
                .or_else(|| seen.first())
                .cloned()
                .unwrap_or_default();
        }
    }

    if !resolved_primary.is_empty() && !seen.contains(&resolved_primary) {
        seen.insert(0, resolved_primary.clone());
    }

    (resolved_primary, seen)
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolLineageInfo {
    pub execution_location: String,
    pub execution_category: String,
    pub response_storage: Vec<String>,
}

pub fn describe_tool_lineage(tool_name: &str, sandbox_name: Option<&str>) -> ToolLineageInfo {
    let lower = tool_name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "search_papers" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Qdrant Cloud (INT8 HNSW + IDF Sparse) + OpenRouter Embed API".into(),
            execution_category: "search_and_rerank".into(),
            response_storage: vec![
                "Conversation Context: returned as toolResult message appended to agent.messages (enters next LLM cycle)".into(),
                "SharedWorkingMemory: candidate sources & retrieval telemetry recorded in working_memory".into(),
                "DynamoDB (agent-storage): RAG search trace persisted under rag_searches/ for RAG Evals".into(),
            ],
        },
        "read_paper" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> DynamoDB (agent-storage) + Amazon S3 (papers bucket, raw PDF/figures)".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Conversation Context: raw PDF pages, text, or extracted figure images returned as multimodal toolResult in agent.messages".into(),
                "SharedWorkingMemory: paper_id appended to working_memory['read_paper_ids'] (tracked for compaction & claim verification)".into(),
            ],
        },
        "present_answer" => ToolLineageInfo {
            execution_location: "AgentCore Runtime (in-process structured answer validator & PresentAnswerEndTurnHook)".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "SharedWorkingMemory: full StructuredAnswer JSON saved to working_memory['structured_answer']".into(),
                "Conversation Context: compact confirmation toolResult appended; PresentAnswerEndTurnHook sets end_turn to halt loop".into(),
                "Long-Term DynamoDB (sessions): persisted as final assistant turn in CHAT#<session_id> after invocation".into(),
            ],
        },
        "save_paper" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> PyMuPDF Parser + Gemini Decision 2 Gate + Embedder + Storage".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Amazon S3 (papers bucket): raw PDF bytes & extracted figure/chart PNG assets".into(),
                "DynamoDB (agent-storage): paper metadata, text chunks, and catalog rows".into(),
                "Qdrant Cloud: INT8 HNSW dense + IDF sparse chunk index points".into(),
                "Amazon SQS (ingestion-queue): enqueues async extract_facts message (and optional crawl_references)".into(),
                "Conversation Context: saved paper_id & citation returned as toolResult in agent.messages".into(),
            ],
        },
        "acquire_paper" => ToolLineageInfo {
            execution_location: "Isolated Sub-Agent Loop: paper_download_agent (fresh Strands Agent inside AgentCore Runtime)".into(),
            execution_category: "subagent_isolated_loop".into(),
            response_storage: vec![
                "Amazon S3 + DynamoDB + Qdrant Cloud: verified PDF, chunks, embeddings, and metadata saved if valid".into(),
                "Parent SharedWorkingMemory: child sub-agent trace events & thinking steps merged via merge_child_trace()".into(),
                "Parent Conversation Context: concise acquisition summary returned as toolResult (sub-agent full context discarded)".into(),
            ],
        },
        "enqueue_paper_downloads" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> DynamoDB BatchJobStore + Amazon SQS (ingestion-queue)".into(),
            execution_category: "sqs_lambda_worker".into(),
            response_storage: vec![
                "DynamoDB (sessions): BatchIngestionJob META + per-paper ITEM# rows persisted".into(),
                "Amazon SQS (ingestion-queue): 1 acquire_paper message per paper fanned out to Lambda Worker".into(),
                "Conversation Context: job_id & queued item count returned as toolResult in agent.messages".into(),
            ],
        },
        "generate_image" => ToolLineageInfo {
            execution_location: "Isolated Sub-Agent Loop: image_generation_agent -> OpenRouter FLUX 3 + VLM Visual Critique".into(),
            execution_category: "subagent_isolated_loop".into(),
            response_storage: vec![
                "Amazon S3 (papers bucket) + DynamoDB: rendered diagram image & metadata stored via GeneratedImageStore".into(),
                "Parent SharedWorkingMemory: generated VisualEvidence ref & child trace events merged".into(),
                "Parent Conversation Context: asset_id, URL & critique summary returned as toolResult in agent.messages".into(),
            ],
        },
        "python_repl" => {
            let sb_label = sandbox_name.unwrap_or("AgentCore Code Interpreter Sandbox");
            ToolLineageInfo {
                execution_location: format!("Isolated Sandbox Container ({sb_label} — bedrock-agentcore Code Interpreter)"),
                execution_category: "sandbox_code_interpreter".into(),
                response_storage: vec![
                    "Sandbox Filesystem / Ephemeral Session: Python variables & /tmp artifacts live for session lifetime".into(),
                    "Conversation Context: stdout/stderr & computed outputs returned as toolResult (screened by Safety Guard)".into(),
                ],
            }
        }
        "compact_context" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands SummarizingConversationManager.reduce_context()".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Agent Session State (ctx): outsourced state_entries, notes & workspace pointers saved to agent.state['ctx_archive']".into(),
                "Conversation Context: older agent.messages replaced by condensed summary message; pointer map returned as toolResult".into(),
            ],
        },
        "read_context_state" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands Session State Reader (agent.state['ctx_archive'])".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Conversation Context: requested archived entries re-hydrated into agent.messages as toolResult".into(),
            ],
        },
        "notebook" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands Vended Notebook Tool".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Agent Session State (ctx): persisted in agent.state['notebooks'][name] (survives context compaction & turns)".into(),
                "Conversation Context: operation result returned as toolResult in agent.messages".into(),
            ],
        },
        "todo_write" | "todos" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands Vended Todos Plugin".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Agent Session State (ctx): task list persisted in agent.state['todos'] (used by GoalLoop & ContextInjector)".into(),
                "Conversation Context: updated task counts returned as toolResult in agent.messages".into(),
            ],
        },
        "skills" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands AgentSkills Plugin (local SKILL.md loader)".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Agent Session State (ctx): activated skill recorded in agent.state['agent_skills']".into(),
                "Conversation Context: SKILL.md instructions injected into agent.messages / system prompt".into(),
            ],
        },
        "web_fetch" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands Vended web_fetch (outbound HTTPS -> Markdown)".into(),
            execution_category: "external_api".into(),
            response_storage: vec![
                "Conversation Context: fetched Markdown returned as toolResult (screened by Gemini Decision 2 Safety Guard)".into(),
            ],
        },
        "stash_read" | "read" => ToolLineageInfo {
            execution_location: "AgentCore Runtime -> Strands Stash Workspace (S3 / local offload reader)".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Conversation Context: requested slice of offloaded artifact returned as toolResult in agent.messages".into(),
            ],
        },
        _ if lower.starts_with("paper_search_") || lower.starts_with("mcp_") => ToolLineageInfo {
            execution_location: "External MCP Tool Server (Paper Search MCP Server (stdio/HTTP)) invoked from AgentCore Runtime".into(),
            execution_category: "external_mcp_server".into(),
            response_storage: vec![
                "McpToolResultCompactorHook: oversized MCP payloads compacted before entering LLM context".into(),
                "Conversation Context: compacted search results / paper metadata returned as toolResult (Safety Guard screened)".into(),
            ],
        },
        _ => ToolLineageInfo {
            execution_location: "AgentCore Runtime (in-process Strands tool executor)".into(),
            execution_category: "agentcore_in_process".into(),
            response_storage: vec![
                "Conversation Context: returned as toolResult message appended to agent.messages".into(),
            ],
        },
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryOptionStatus {
    pub memory_id: String,
    pub name: String,
    pub tier: String,
    pub backing_store: String,
    pub description: String,
    pub available: bool,
    pub populated: bool,
    pub item_count: Option<i64>,
    pub summary: String,
    pub keys: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LoopContextSize {
    pub tokens_used: Option<i64>,
    pub context_window_limit: Option<i64>,
    pub utilization_pct: Option<f64>,
    pub remaining_tokens: Option<i64>,
    pub delta_tokens: Option<i64>,
    pub message_count: Option<i64>,
    pub system_prompt_chars: Option<i64>,
    pub tool_count: Option<i64>,
    pub source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoopToolCallDetail {
    pub tool_use_id: String,
    pub tool_name: String,
    pub status: String,
    pub start_ms: Option<f64>,
    pub duration_ms: Option<f64>,
    pub input: Value,
    pub result_preview: String,
    pub safety_verdict: Option<String>,
    pub safety_reason: Option<String>,
    pub execution_location: String,
    pub execution_category: String,
    pub response_storage: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoopHookAnnotation {
    pub event_name: String,
    pub layer: String,
    pub timestamp_ms: f64,
    pub summary: String,
    pub details: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentLoopIteration {
    pub cycle: i64,
    pub start_ms: Option<f64>,
    pub end_ms: Option<f64>,
    pub duration_ms: Option<f64>,
    pub model_id: String,
    pub context_size: LoopContextSize,
    pub before_model_hooks: Vec<LoopHookAnnotation>,
    pub available_tools: Vec<String>,
    pub messages_preview: Vec<Value>,
    pub injected_context_budget: Option<Value>,
    pub ctx_snapshot: Value,
    pub working_memory_snapshot: Value,
    pub model_output_text: String,
    pub thinking_steps: Vec<Value>,
    pub tool_uses_requested: Vec<Value>,
    pub stop_reason: String,
    pub has_exception: bool,
    pub has_tool_use: bool,
    pub tools_called: Vec<LoopToolCallDetail>,
    pub after_tools_end_turn: bool,
    pub compaction_event: Option<Value>,
    pub loop_decision: String,
    pub loop_decision_reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentLoopTimeline {
    pub agent_id: String,
    pub is_primary: bool,
    pub loop_kind: String,
    pub model_id: String,
    pub sandbox: Option<String>,
    pub system_prompt: String,
    pub system_prompt_chars: i64,
    pub loaded_skills: Vec<Value>,
    pub initial_message_count: i64,
    pub initial_user_message: String,
    pub available_tools: Vec<String>,
    pub iterations: Vec<AgentLoopIteration>,
    pub memory_options: Vec<MemoryOptionStatus>,
    pub final_stop_reason: String,
    pub final_output_summary: String,
    pub total_tool_calls: i64,
    pub peak_context_tokens: Option<i64>,
    pub peak_context_pct: Option<f64>,
    pub context_window_limit: Option<i64>,
    pub non_loop_events: Vec<LoopHookAnnotation>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceAgentLoopsResponse {
    pub trace_id: String,
    pub action: String,
    pub status: String,
    pub started_at_ms: i64,
    pub duration_ms: i64,
    pub session_id: String,
    pub user_id: String,
    pub primary_agent: String,
    pub agents: Vec<AgentLoopTimeline>,
}

fn fmt_commas(n: i64) -> String {
    let s = n.to_string();
    let neg = s.starts_with('-');
    let d = if neg { &s[1..] } else { &s[..] };
    let mut out = String::new();
    for (i, ch) in d.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if neg {
        out.push('-');
    }
    out.chars().rev().collect()
}

fn as_int(v: Option<&Value>) -> Option<i64> {
    let val = v?;
    if val.is_boolean() {
        return None;
    }
    val.as_i64().or_else(|| val.as_f64().map(|f| f as i64))
}

fn as_float(v: Option<&Value>) -> Option<f64> {
    let val = v?;
    if val.is_boolean() {
        return None;
    }
    val.as_f64()
}

fn build_memory_options_for_agent(
    agent_id: &str,
    trace: &Value,
    peak_tokens: Option<i64>,
    window_limit: Option<i64>,
    peak_pct: Option<f64>,
    last_ctx: &Map<String, Value>,
    last_wm: &Map<String, Value>,
) -> Vec<MemoryOptionStatus> {
    let mut agent_state = trace
        .get("session_state")
        .and_then(|s| s.get("agent_state"))
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    if let Some(extra) = last_ctx.get("agent_state").and_then(|v| v.as_object()) {
        for (k, v) in extra {
            agent_state.insert(k.clone(), v.clone());
        }
    }

    let ctx_archive = agent_state
        .get("ctx_archive")
        .and_then(|v| v.as_object());
    let notebooks = trace.get("notebooks").and_then(|v| v.as_object());
    let todos_len = agent_state
        .get("todos")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let stash = trace.get("stash").and_then(|v| v.as_object());
    let sources_len = trace
        .get("sources")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let mut wm_keys: Vec<String> = last_wm.keys().cloned().collect();
    wm_keys.sort();

    let is_main = agent_id == "paper_agent";
    let is_control_plane = agent_id == "decision_model";

    let ctx_summary = match (peak_tokens, window_limit) {
        (Some(pt), Some(wl)) if wl > 0 => format!(
            "Peak {} / {} tokens ({:.1}%)",
            fmt_commas(pt),
            fmt_commas(wl),
            peak_pct.unwrap_or(0.0)
        ),
        (Some(pt), _) => format!("Peak ~{} tokens", fmt_commas(pt)),
        _ => "No token snapshot recorded".into(),
    };

    let ctx_archive_count = ctx_archive.map(|m| m.len()).unwrap_or(0);
    let mut ctx_archive_keys: Vec<String> = ctx_archive
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    ctx_archive_keys.sort();
    ctx_archive_keys.truncate(20);

    let nb_count = notebooks.map(|m| m.len()).unwrap_or(0);
    let mut nb_keys: Vec<String> = notebooks
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    nb_keys.sort();
    nb_keys.truncate(15);

    let stash_count = stash.map(|m| m.len()).unwrap_or(0);
    let mut stash_keys: Vec<String> = stash
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    stash_keys.sort();
    stash_keys.truncate(15);

    let session_id = trace
        .get("session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let sid_short: String = session_id.chars().take(24).collect();

    vec![
        MemoryOptionStatus {
            memory_id: "active_context_window".into(),
            name: "Active LLM Context Window".into(),
            tier: "active_context".into(),
            backing_store: "In-flight Model.stream() prompt (system_prompt + messages + toolConfig)".into(),
            description: "Tokens directly visible to the LLM on the current iteration. Managed by SummarizingConversationManager + compact_context tool.".into(),
            available: !is_control_plane,
            populated: peak_tokens.map(|p| p > 0).unwrap_or(false),
            item_count: peak_tokens,
            summary: ctx_summary,
            keys: Vec::new(),
        },
        MemoryOptionStatus {
            memory_id: "shared_working_memory".into(),
            name: "Shared In-Session Working Memory".into(),
            tier: "in_session".into(),
            backing_store: "SharedWorkingMemory (invocation_state['working_memory'])".into(),
            description: "Request-scoped ephemeral scratchpad shared across Main Agent and delegated sub-agents (structured_answer, read_paper_ids, latest_context_budget, merged trace events).".into(),
            available: true,
            populated: !wm_keys.is_empty() || sources_len > 0,
            item_count: Some(if !wm_keys.is_empty() { wm_keys.len() } else { sources_len } as i64),
            summary: if !wm_keys.is_empty() {
                format!("{} working-memory key(s) captured", wm_keys.len())
            } else {
                format!("{sources_len} source citation(s) + request trace board")
            },
            keys: wm_keys.into_iter().take(20).collect(),
        },
        MemoryOptionStatus {
            memory_id: "ctx_archive".into(),
            name: "Outsourced Context Archive (ctx_archive)".into(),
            tier: "session_state_ctx".into(),
            backing_store: "Strands agent.state['ctx_archive'] (via compact_context / read_context_state)".into(),
            description: "Durable key-value findings & workspace pointers archived outside the LLM message window before compaction so the model can re-read them on demand.".into(),
            available: is_main,
            populated: ctx_archive_count > 0,
            item_count: Some(ctx_archive_count as i64),
            summary: if ctx_archive_count > 0 {
                format!("{ctx_archive_count} archived entry/entries")
            } else {
                "Empty (no compaction triggered in this run)".into()
            },
            keys: ctx_archive_keys,
        },
        MemoryOptionStatus {
            memory_id: "notebooks".into(),
            name: "Session Notebooks".into(),
            tier: "session_state_ctx".into(),
            backing_store: "Strands agent.state['notebooks'] (vended notebook tool)".into(),
            description: "Named scratchpads persisted across turns and compactions for intermediate derivations, comparison tables, and multi-step synthesis.".into(),
            available: is_main,
            populated: nb_count > 0,
            item_count: Some(nb_count as i64),
            summary: if nb_count > 0 {
                format!("{nb_count} notebook(s)")
            } else {
                "No notebooks written".into()
            },
            keys: nb_keys,
        },
        MemoryOptionStatus {
            memory_id: "todos".into(),
            name: "Goal & Task Checklist (Todos)".into(),
            tier: "session_state_ctx".into(),
            backing_store: "Strands agent.state['todos'] (Todos plugin + Decision GoalLoop)".into(),
            description: "Structured task checklist evaluated by ContextInjector every turn and by the Decision GoalLoop to decide whether the agent finished all user goals.".into(),
            available: is_main,
            populated: todos_len > 0,
            item_count: Some(todos_len as i64),
            summary: if todos_len > 0 {
                format!("{todos_len} task(s) tracked")
            } else {
                "No todos created".into()
            },
            keys: Vec::new(),
        },
        MemoryOptionStatus {
            memory_id: "strands_stash".into(),
            name: "Strands Stash Offload".into(),
            tier: "in_session".into(),
            backing_store: "StashWorkspace (S3 / local file offload for oversized artifacts)".into(),
            description: "Off-context file storage used by crawlers and large tool outputs so bulky raw content stays outside the LLM token window and is read selectively.".into(),
            available: matches!(agent_id, "paper_agent" | "reference_crawler_agent" | "paper_download_agent"),
            populated: stash_count > 0,
            item_count: Some(stash_count as i64),
            summary: if stash_count > 0 {
                format!("{stash_count} stash entry/entries")
            } else {
                "No offloaded stash files".into()
            },
            keys: stash_keys,
        },
        MemoryOptionStatus {
            memory_id: "long_term_dynamodb".into(),
            name: "Long-Term NoSQL Memory (DynamoDB)".into(),
            tier: "long_term".into(),
            backing_store: "DynamoDB (sessions table + agent-storage table)".into(),
            description: "Per-user persistent ChatHistory (CHAT#<session_id>), Strands SnapshotSessionManager HistorySessionState, UserInterestProfile, PaperFacts, and ExecutionTraceRecords.".into(),
            available: true,
            populated: !session_id.is_empty(),
            item_count: None,
            summary: format!("Session '{sid_short}' persisted per user"),
            keys: Vec::new(),
        },
        MemoryOptionStatus {
            memory_id: "vector_rag_library".into(),
            name: "Shared Research Library (Qdrant Cloud + S3)".into(),
            tier: "external_index".into(),
            backing_store: "Qdrant Cloud (INT8 HNSW + IDF Sparse) + DynamoDB catalog + S3 raw PDFs & figures".into(),
            description: "Shared semantic + lexical paper index queried on-demand via search_papers and read_paper (raw multimodal PDF pages & figure PNGs).".into(),
            available: !is_control_plane,
            populated: sources_len > 0,
            item_count: Some(sources_len as i64),
            summary: format!("{sources_len} cited paper source(s) used in this trace"),
            keys: Vec::new(),
        },
    ]
}

pub fn build_trace_agent_loops(trace: &Value) -> TraceAgentLoopsResponse {
    let (primary_agent, mut participating) = extract_agents_from_trace(trace);
    let empty_arr = Vec::new();
    let events = trace
        .get("events")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_arr);
    let thinking_steps = trace
        .get("thinking_steps")
        .and_then(|v| v.as_array())
        .unwrap_or(&empty_arr);
    let metrics = trace.get("metrics").and_then(|v| v.as_object());

    let mut events_by_agent: HashMap<String, Vec<&Value>> = HashMap::new();
    for a in &participating {
        events_by_agent.entry(a.clone()).or_default();
    }
    for ev in events {
        if !ev.is_object() {
            continue;
        }
        let mut ag = canonicalize_agent_name(ev.get("agent_name").and_then(|v| v.as_str()));
        if ag.is_empty() {
            ag = if primary_agent.is_empty() {
                "paper_agent".into()
            } else {
                primary_agent.clone()
            };
        }
        events_by_agent.entry(ag.clone()).or_default().push(ev);
        if !participating.contains(&ag) {
            participating.push(ag);
        }
    }

    let mut thinking_by_agent: HashMap<String, Vec<&Value>> = HashMap::new();
    for step in thinking_steps {
        if !step.is_object() {
            continue;
        }
        let mut ag = canonicalize_agent_name(step.get("agent_name").and_then(|v| v.as_str()));
        if ag.is_empty() {
            ag = if primary_agent.is_empty() {
                "paper_agent".into()
            } else {
                primary_agent.clone()
            };
        }
        thinking_by_agent.entry(ag).or_default().push(step);
    }

    let mut agents = Vec::new();
    for agent_id in participating {
        let ag_events = events_by_agent.remove(&agent_id).unwrap_or_default();
        let ag_thinking = thinking_by_agent.remove(&agent_id).unwrap_or_default();
        let is_primary = agent_id == primary_agent;
        let loop_kind = if agent_id == "decision_model" {
            "control_plane"
        } else if agent_id == "fact_extractor" || agent_id == "fact_synthesizer" {
            "pipeline"
        } else {
            "strands_event_loop"
        };
        agents.push(build_single_agent_loop(
            &agent_id,
            is_primary,
            loop_kind,
            trace,
            &ag_events,
            &ag_thinking,
            metrics,
        ));
    }

    TraceAgentLoopsResponse {
        trace_id: trace
            .get("trace_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        action: trace
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        status: trace
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        started_at_ms: trace
            .get("started_at_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(0),
        duration_ms: trace
            .get("duration_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(0),
        session_id: trace
            .get("session_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        user_id: trace
            .get("user_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        primary_agent,
        agents,
    }
}

fn build_single_agent_loop(
    agent_id: &str,
    is_primary: bool,
    loop_kind: &str,
    trace: &Value,
    ag_events: &[&Value],
    ag_thinking: &[&Value],
    metrics: Option<&Map<String, Value>>,
) -> AgentLoopTimeline {
    let mut sandbox_name: Option<String> = None;
    let mut initial_messages = 0i64;
    let mut initial_user_msg = if is_primary {
        trace
            .get("input_summary")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };
    let sys_prompt = if is_primary {
        trace
            .get("system_prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };
    let mut sys_prompt_chars = sys_prompt.len() as i64;
    let mut available_tools_global: Vec<String> = Vec::new();
    let mut final_stop_reason = if is_primary {
        metrics
            .and_then(|m| m.get("stop_reason"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    } else {
        String::new()
    };
    let model_id_default = metrics
        .and_then(|m| {
            m.get("model_id")
                .or_else(|| m.get("download_agent_model"))
                .or_else(|| m.get("decision_model_id"))
        })
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let loaded_skills = if is_primary {
        trace
            .get("loaded_skills")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    if loop_kind != "strands_event_loop" {
        let mut non_loop = Vec::new();
        for ev in ag_events {
            let ev_name = ev
                .get("event_name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let d = ev.get("details").and_then(|v| v.as_object());
            let summary = d
                .and_then(|m| m.get("verdict").or_else(|| m.get("route")).or_else(|| m.get("note")))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            non_loop.push(LoopHookAnnotation {
                event_name: ev_name,
                layer: ev
                    .get("layer")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_string(),
                timestamp_ms: ev
                    .get("timestamp_ms")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                summary,
                details: d
                    .map(|m| Value::Object(m.clone()))
                    .unwrap_or_else(|| json!({})),
            });
        }
        let empty = Map::new();
        let mem = build_memory_options_for_agent(agent_id, trace, None, None, None, &empty, &empty);
        return AgentLoopTimeline {
            agent_id: agent_id.into(),
            is_primary,
            loop_kind: loop_kind.into(),
            model_id: if agent_id == "decision_model" {
                "gemini-decision-2".into()
            } else {
                model_id_default
            },
            sandbox: None,
            system_prompt: sys_prompt,
            system_prompt_chars: sys_prompt_chars,
            loaded_skills,
            initial_message_count: 0,
            initial_user_message: initial_user_msg,
            available_tools: Vec::new(),
            iterations: Vec::new(),
            memory_options: mem,
            final_stop_reason,
            final_output_summary: if is_primary {
                trace
                    .get("output_summary")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            } else {
                String::new()
            },
            total_tool_calls: 0,
            peak_context_tokens: None,
            peak_context_pct: None,
            context_window_limit: None,
            non_loop_events: non_loop,
        };
    }

    let mut iterations: Vec<AgentLoopIteration> = Vec::new();
    let mut pending_before_hooks: Vec<LoopHookAnnotation> = Vec::new();
    let mut pending_budget: Option<Value> = None;
    let mut pending_projected_tokens: Option<i64> = None;
    let mut pending_compaction: Option<Value> = None;
    let mut seen_initial_user_msg = false;
    let mut last_ctx_snapshot: Map<String, Value> = Map::new();
    let mut last_wm_snapshot: Map<String, Value> = Map::new();
    let mut default_window_limit: Option<i64> = None;

    let start_new_cycle = |iterations: &mut Vec<AgentLoopIteration>,
                           pending_before_hooks: &mut Vec<LoopHookAnnotation>,
                           pending_budget: &mut Option<Value>,
                           pending_projected_tokens: &mut Option<i64>,
                           pending_compaction: &mut Option<Value>,
                           ts_ms: f64| {
        let cycle_num = (iterations.len() + 1) as i64;
        let ctx_size = if let Some(b) = pending_budget.as_ref() {
            LoopContextSize {
                tokens_used: as_int(b.get("tokens_used")),
                context_window_limit: as_int(b.get("context_window_limit")),
                utilization_pct: as_float(b.get("utilization_pct")),
                remaining_tokens: as_int(b.get("remaining_tokens")),
                delta_tokens: None,
                message_count: as_int(b.get("message_count")),
                system_prompt_chars: None,
                tool_count: None,
                source: "context_budget".into(),
            }
        } else if let Some(proj) = *pending_projected_tokens {
            LoopContextSize {
                tokens_used: Some(proj),
                source: "projected_hook".into(),
                ..Default::default()
            }
        } else {
            LoopContextSize {
                source: "unavailable".into(),
                ..Default::default()
            }
        };
        let it = AgentLoopIteration {
            cycle: cycle_num,
            start_ms: Some(ts_ms),
            end_ms: None,
            duration_ms: None,
            model_id: model_id_default.clone(),
            context_size: ctx_size,
            before_model_hooks: std::mem::take(pending_before_hooks),
            available_tools: Vec::new(),
            messages_preview: Vec::new(),
            injected_context_budget: pending_budget.take(),
            ctx_snapshot: json!({}),
            working_memory_snapshot: json!({}),
            model_output_text: String::new(),
            thinking_steps: Vec::new(),
            tool_uses_requested: Vec::new(),
            stop_reason: String::new(),
            has_exception: false,
            has_tool_use: false,
            tools_called: Vec::new(),
            after_tools_end_turn: false,
            compaction_event: pending_compaction.take(),
            loop_decision: "unknown".into(),
            loop_decision_reason: String::new(),
        };
        *pending_projected_tokens = None;
        iterations.push(it);
    };

    for ev in ag_events {
        let ev_name = ev.get("event_name").and_then(|v| v.as_str()).unwrap_or("");
        let layer = ev
            .get("layer")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let ts_ms = ev
            .get("timestamp_ms")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let d = ev.get("details").and_then(|v| v.as_object());

        match ev_name {
            "BeforeInvocationEvent" => {
                if let Some(m) = d {
                    if let Some(im) = as_int(m.get("initial_messages")) {
                        initial_messages = im;
                    }
                    if let Some(sc) = as_int(m.get("system_prompt_chars"))
                        && sc > 0
                    {
                        sys_prompt_chars = sc;
                    }
                    if let Some(sb) = m.get("sandbox").and_then(|v| v.as_str())
                        && !sb.is_empty()
                    {
                        sandbox_name = Some(sb.to_string());
                    }
                }
            }
            "MessageAddedEvent" => {
                let role = d
                    .and_then(|m| m.get("role"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let preview = d
                    .and_then(|m| m.get("content_preview"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !seen_initial_user_msg && role == "user" {
                    seen_initial_user_msg = true;
                    if !preview.is_empty() {
                        initial_user_msg = preview.to_string();
                    }
                }
                if let Some(cur) = iterations.last_mut() {
                    let blocks = d
                        .and_then(|m| m.get("blocks"))
                        .cloned()
                        .unwrap_or_else(|| json!([]));
                    cur.before_model_hooks.push(LoopHookAnnotation {
                        event_name: "MessageAddedEvent".into(),
                        layer,
                        timestamp_ms: ts_ms,
                        summary: format!("role={role} blocks={blocks}"),
                        details: d
                            .map(|m| Value::Object(m.clone()))
                            .unwrap_or_else(|| json!({})),
                    });
                }
            }
            "ContextBudgetInjected" => {
                if let Some(m) = d {
                    pending_budget = Some(Value::Object(m.clone()));
                    if let Some(lim) = as_int(m.get("context_window_limit"))
                        && lim > 0
                    {
                        default_window_limit = Some(lim);
                    }
                    let summary = format!(
                        "{} / {} tokens ({}%)",
                        m.get("tokens_used")
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "?".into()),
                        m.get("context_window_limit")
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "?".into()),
                        m.get("utilization_pct")
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "?".into()),
                    );
                    pending_before_hooks.push(LoopHookAnnotation {
                        event_name: ev_name.into(),
                        layer,
                        timestamp_ms: ts_ms,
                        summary,
                        details: Value::Object(m.clone()),
                    });
                }
            }
            "BeforeModelCallEvent" => {
                let proj = as_int(d.and_then(|m| m.get("projected_input_tokens")));
                if proj.is_some() {
                    pending_projected_tokens = proj;
                }
                pending_before_hooks.push(LoopHookAnnotation {
                    event_name: ev_name.into(),
                    layer,
                    timestamp_ms: ts_ms,
                    summary: match proj {
                        Some(p) => format!("projected_input_tokens={p}"),
                        None => "Pre-model hook".into(),
                    },
                    details: d
                        .map(|m| Value::Object(m.clone()))
                        .unwrap_or_else(|| json!({})),
                });
            }
            "InvokeModelStage.Start" => {
                start_new_cycle(
                    &mut iterations,
                    &mut pending_before_hooks,
                    &mut pending_budget,
                    &mut pending_projected_tokens,
                    &mut pending_compaction,
                    ts_ms,
                );
                let cur = iterations.last_mut().expect("just pushed");
                if let Some(m) = d {
                    if let Some(mid) = m.get("model_id").and_then(|v| v.as_str())
                        && !mid.is_empty()
                    {
                        cur.model_id = mid.to_string();
                    }
                    if let Some(arr) = m.get("available_tools").and_then(|v| v.as_array()) {
                        cur.available_tools = arr
                            .iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect();
                        if available_tools_global.is_empty() {
                            available_tools_global = cur.available_tools.clone();
                        }
                    }
                    if let Some(arr) = m.get("messages_preview").and_then(|v| v.as_array()) {
                        cur.messages_preview =
                            arr.iter().filter(|v| v.is_object()).cloned().collect();
                    }
                    if let Some(obj) = m.get("ctx_snapshot").and_then(|v| v.as_object()) {
                        cur.ctx_snapshot = Value::Object(obj.clone());
                        last_ctx_snapshot = obj.clone();
                    }
                    if let Some(obj) = m.get("working_memory_snapshot").and_then(|v| v.as_object())
                    {
                        cur.working_memory_snapshot = Value::Object(obj.clone());
                        last_wm_snapshot = obj.clone();
                    }
                    let msg_cnt = as_int(m.get("message_count"));
                    let tool_cnt = as_int(m.get("tool_count"));
                    let sp_chars = as_int(m.get("system_prompt_chars"));
                    if let Some(sc) = sp_chars
                        && sc > 0
                    {
                        sys_prompt_chars = sc;
                    }
                    let mw_tokens = as_int(m.get("tokens_used"));
                    let mw_limit =
                        as_int(m.get("context_window_limit")).or(default_window_limit);
                    let mw_pct = as_float(m.get("utilization_pct"));
                    if cur.context_size.tokens_used.is_none()
                        && let Some(t) = mw_tokens
                    {
                        cur.context_size.tokens_used = Some(t);
                        cur.context_size.source = "middleware_estimate".into();
                    }
                    if cur.context_size.context_window_limit.is_none()
                        && let Some(l) = mw_limit
                    {
                        cur.context_size.context_window_limit = Some(l);
                        default_window_limit = Some(l);
                    }
                    if cur.context_size.utilization_pct.is_none() {
                        if let Some(p) = mw_pct {
                            cur.context_size.utilization_pct = Some(p);
                        } else if let (Some(t), Some(l)) = (
                            cur.context_size.tokens_used,
                            cur.context_size.context_window_limit,
                        ) && l > 0
                        {
                            cur.context_size.utilization_pct =
                                Some((((t as f64 / l as f64) * 100.0) * 10.0).round() / 10.0);
                        }
                    }
                    if cur.context_size.remaining_tokens.is_none()
                        && let (Some(t), Some(l)) = (
                            cur.context_size.tokens_used,
                            cur.context_size.context_window_limit,
                        )
                        && l > 0
                    {
                        cur.context_size.remaining_tokens = Some((l - t).max(0));
                    }
                    if msg_cnt.is_some() {
                        cur.context_size.message_count = msg_cnt;
                    }
                    cur.context_size.tool_count = tool_cnt;
                    cur.context_size.system_prompt_chars =
                        sp_chars.or(Some(sys_prompt_chars));
                }
            }
            "InvokeModelStage.End" => {
                if iterations.is_empty() {
                    start_new_cycle(
                        &mut iterations,
                        &mut pending_before_hooks,
                        &mut pending_budget,
                        &mut pending_projected_tokens,
                        &mut pending_compaction,
                        ts_ms,
                    );
                }
                let cur = iterations.last_mut().expect("non-empty");
                cur.end_ms = Some(ts_ms);
                if let Some(dur) = as_float(d.and_then(|m| m.get("duration_ms"))) {
                    cur.duration_ms = Some((dur * 10.0).round() / 10.0);
                } else if let Some(st) = cur.start_ms {
                    cur.duration_ms = Some(((ts_ms - st).max(0.0) * 10.0).round() / 10.0);
                }
            }
            "AfterModelCallEvent" => {
                if iterations.is_empty() {
                    start_new_cycle(
                        &mut iterations,
                        &mut pending_before_hooks,
                        &mut pending_budget,
                        &mut pending_projected_tokens,
                        &mut pending_compaction,
                        ts_ms,
                    );
                }
                let cur = iterations.last_mut().expect("non-empty");
                if let Some(m) = d {
                    if let Some(sr) = m.get("stop_reason").and_then(|v| v.as_str())
                        && !sr.is_empty()
                    {
                        cur.stop_reason = sr.to_string();
                    }
                    cur.has_exception = m
                        .get("has_exception")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    if let Some(txt) = m.get("output_text_preview").and_then(|v| v.as_str())
                        && !txt.is_empty()
                    {
                        cur.model_output_text = txt.to_string();
                    }
                    if let Some(arr) = m.get("tool_uses").and_then(|v| v.as_array()) {
                        cur.tool_uses_requested =
                            arr.iter().filter(|v| v.is_object()).cloned().collect();
                        if !cur.tool_uses_requested.is_empty() {
                            cur.has_tool_use = true;
                        }
                    }
                    if cur.stop_reason == "tool_use" {
                        cur.has_tool_use = true;
                    }
                }
            }
            "BeforeToolsEvent" => {
                if iterations.is_empty() {
                    start_new_cycle(
                        &mut iterations,
                        &mut pending_before_hooks,
                        &mut pending_budget,
                        &mut pending_projected_tokens,
                        &mut pending_compaction,
                        ts_ms,
                    );
                }
                iterations.last_mut().expect("non-empty").has_tool_use = true;
            }
            "BeforeToolCallEvent" => {
                if iterations.is_empty() {
                    start_new_cycle(
                        &mut iterations,
                        &mut pending_before_hooks,
                        &mut pending_budget,
                        &mut pending_projected_tokens,
                        &mut pending_compaction,
                        ts_ms,
                    );
                }
                let cur = iterations.last_mut().expect("non-empty");
                cur.has_tool_use = true;
                let tname = d
                    .and_then(|m| m.get("tool_name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_string();
                let tuid = d
                    .and_then(|m| m.get("tool_use_id"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("{tname}-{}", cur.tools_called.len() + 1));
                let lineage = describe_tool_lineage(&tname, sandbox_name.as_deref());
                let exec_loc = d
                    .and_then(|m| m.get("execution_location"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or(lineage.execution_location);
                let exec_cat = d
                    .and_then(|m| m.get("execution_category"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .unwrap_or(lineage.execution_category);
                let resp_storage = d
                    .and_then(|m| m.get("response_storage"))
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(|s| s.to_string()))
                            .collect()
                    })
                    .unwrap_or(lineage.response_storage);
                cur.tools_called.push(LoopToolCallDetail {
                    tool_use_id: tuid,
                    tool_name: tname,
                    status: "running".into(),
                    start_ms: Some(ts_ms),
                    duration_ms: None,
                    input: d
                        .and_then(|m| m.get("tool_input"))
                        .cloned()
                        .unwrap_or(Value::Null),
                    result_preview: String::new(),
                    safety_verdict: None,
                    safety_reason: None,
                    execution_location: exec_loc,
                    execution_category: exec_cat,
                    response_storage: resp_storage,
                });
            }
            "AfterToolCallEvent" => {
                if iterations.is_empty() {
                    start_new_cycle(
                        &mut iterations,
                        &mut pending_before_hooks,
                        &mut pending_budget,
                        &mut pending_projected_tokens,
                        &mut pending_compaction,
                        ts_ms,
                    );
                }
                let cur = iterations.last_mut().expect("non-empty");
                let tname = d
                    .and_then(|m| m.get("tool_name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool")
                    .to_string();
                let tuid = d
                    .and_then(|m| m.get("tool_use_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let idx = if !tuid.is_empty() {
                    cur.tools_called
                        .iter()
                        .rposition(|t| t.tool_use_id == tuid)
                } else {
                    None
                }
                .or_else(|| {
                    cur.tools_called
                        .iter()
                        .rposition(|t| t.tool_name == tname && t.status == "running")
                });
                let target_idx = match idx {
                    Some(i) => i,
                    None => {
                        let lineage = describe_tool_lineage(&tname, sandbox_name.as_deref());
                        cur.tools_called.push(LoopToolCallDetail {
                            tool_use_id: if !tuid.is_empty() {
                                tuid.to_string()
                            } else {
                                format!("{tname}-{}", cur.tools_called.len() + 1)
                            },
                            tool_name: tname,
                            status: "unknown".into(),
                            start_ms: None,
                            duration_ms: None,
                            input: Value::Null,
                            result_preview: String::new(),
                            safety_verdict: None,
                            safety_reason: None,
                            execution_location: lineage.execution_location,
                            execution_category: lineage.execution_category,
                            response_storage: lineage.response_storage,
                        });
                        cur.tools_called.len() - 1
                    }
                };
                let item = &mut cur.tools_called[target_idx];
                item.status = d
                    .and_then(|m| m.get("status"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or("success")
                    .to_string();
                if let Some(dur_s) = as_float(d.and_then(|m| m.get("duration_s"))) {
                    item.duration_ms = Some(((dur_s * 1000.0) * 10.0).round() / 10.0);
                } else if let Some(st) = item.start_ms {
                    item.duration_ms = Some(((ts_ms - st).max(0.0) * 10.0).round() / 10.0);
                }
                if let Some(rp) = d
                    .and_then(|m| m.get("result_preview"))
                    .and_then(|v| v.as_str())
                    && !rp.is_empty()
                {
                    item.result_preview = rp.to_string();
                }
                if let Some(arr) = d
                    .and_then(|m| m.get("response_storage"))
                    .and_then(|v| v.as_array())
                    && !arr.is_empty()
                {
                    item.response_storage = arr
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect();
                }
                if let Some(loc) = d
                    .and_then(|m| m.get("execution_location"))
                    .and_then(|v| v.as_str())
                    && !loc.is_empty()
                {
                    item.execution_location = loc.to_string();
                }
            }
            "AfterToolsEvent" => {
                if let Some(cur) = iterations.last_mut() {
                    cur.after_tools_end_turn = d
                        .and_then(|m| m.get("end_turn"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                }
            }
            "ContextCompacted" => {
                let obj = d
                    .map(|m| Value::Object(m.clone()))
                    .unwrap_or_else(|| json!({}));
                if let Some(cur) = iterations.last_mut() {
                    cur.compaction_event = Some(obj);
                } else {
                    pending_compaction = Some(obj);
                }
            }
            "AfterInvocationEvent" => {
                if let Some(sr) = d.and_then(|m| m.get("stop_reason")).and_then(|v| v.as_str())
                    && !sr.is_empty()
                {
                    final_stop_reason = sr.to_string();
                }
            }
            other
                if other.starts_with("ModelInputSafety")
                    || other.starts_with("ToolOutputSafety")
                    || other.starts_with("GoalLoop")
                    || other.starts_with("SafetyGuard") =>
            {
                let summary = d
                    .and_then(|m| {
                        m.get("verdict")
                            .or_else(|| m.get("status"))
                            .or_else(|| m.get("reason"))
                    })
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let ann = LoopHookAnnotation {
                    event_name: other.into(),
                    layer,
                    timestamp_ms: ts_ms,
                    summary: summary.clone(),
                    details: d
                        .map(|m| Value::Object(m.clone()))
                        .unwrap_or_else(|| json!({})),
                };
                if let Some(cur) = iterations.last_mut() {
                    cur.before_model_hooks.push(ann);
                    let tname = d
                        .and_then(|m| m.get("tool_name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if !tname.is_empty() {
                        for tc in cur.tools_called.iter_mut().rev() {
                            if tc.tool_name == tname && tc.safety_verdict.is_none() {
                                tc.safety_verdict = Some(
                                    d.and_then(|m| m.get("verdict").or_else(|| m.get("status")))
                                        .and_then(|v| v.as_str())
                                        .unwrap_or("safe")
                                        .to_string(),
                                );
                                if let Some(r) =
                                    d.and_then(|m| m.get("reason")).and_then(|v| v.as_str())
                                    && !r.is_empty()
                                {
                                    tc.safety_reason = Some(r.to_string());
                                }
                                break;
                            }
                        }
                    }
                } else {
                    pending_before_hooks.push(ann);
                }
            }
            _ => {}
        }
    }

    for step in ag_thinking {
        let cy = as_int(step.get("cycle")).unwrap_or(1);
        let idx = iterations
            .iter()
            .position(|it| it.cycle == cy)
            .or_else(|| iterations.len().checked_sub(1));
        if let Some(i) = idx {
            iterations[i].thinking_steps.push((*step).clone());
        }
    }

    let mut prev_tokens: Option<i64> = None;
    let mut peak_tokens: Option<i64> = None;
    let mut peak_pct: Option<f64> = None;
    let mut total_tools = 0i64;
    let total_iters = iterations.len();
    let fallback_session_state = trace.get("session_state").cloned().unwrap_or_else(|| json!({}));

    for (idx, it) in iterations.iter_mut().enumerate() {
        total_tools += it.tools_called.len() as i64;
        if it.ctx_snapshot.as_object().map(|m| m.is_empty()).unwrap_or(true)
            && is_primary
            && !fallback_session_state
                .as_object()
                .map(|m| m.is_empty())
                .unwrap_or(true)
        {
            it.ctx_snapshot = fallback_session_state.clone();
        }
        if let Some(tok) = it.context_size.tokens_used {
            if let Some(prev) = prev_tokens {
                it.context_size.delta_tokens = Some(tok - prev);
            }
            prev_tokens = Some(tok);
            if peak_tokens.map(|p| tok > p).unwrap_or(true) {
                peak_tokens = Some(tok);
            }
        }
        if let Some(pct) = it.context_size.utilization_pct
            && peak_pct.map(|p| pct > p).unwrap_or(true)
        {
            peak_pct = Some(pct);
        }

        let is_last = idx + 1 == total_iters;
        if it.has_exception {
            it.loop_decision = "error".into();
            it.loop_decision_reason = "Model call raised an exception.".into();
        } else if it.after_tools_end_turn {
            it.loop_decision = "end_turn_hook".into();
            it.loop_decision_reason =
                "AfterToolsEvent.end_turn halted loop after present_answer succeeded.".into();
        } else if it.has_tool_use && !is_last {
            it.loop_decision = "continue_loop".into();
            it.loop_decision_reason = format!(
                "{} tool result(s) appended to messages -> next cycle {}.",
                it.tools_called.len(),
                it.cycle + 1
            );
        } else if is_last && !it.has_tool_use {
            it.loop_decision = "final_answer".into();
            let sr = if !it.stop_reason.is_empty() {
                it.stop_reason.as_str()
            } else if !final_stop_reason.is_empty() {
                final_stop_reason.as_str()
            } else {
                "end_turn"
            };
            it.loop_decision_reason = format!("Model finished without tool calls (stop_reason={sr}).");
        } else if is_last && it.has_tool_use {
            it.loop_decision = "final_answer".into();
            let sr = if !final_stop_reason.is_empty() {
                final_stop_reason.as_str()
            } else if !it.stop_reason.is_empty() {
                it.stop_reason.as_str()
            } else {
                "end_turn"
            };
            it.loop_decision_reason = format!("Loop ended after tools (stop_reason={sr}).");
        } else {
            it.loop_decision = "continue_loop".into();
            it.loop_decision_reason = format!("Proceeded to cycle {}.", it.cycle + 1);
        }
    }

    if available_tools_global.is_empty()
        && is_primary
        && let Some(arr) = trace
            .get("session_state")
            .and_then(|s| s.get("invocation_context"))
            .and_then(|ic| ic.get("tool_config_summary"))
            .and_then(|tc| tc.get("tool_names"))
            .and_then(|v| v.as_array())
    {
        available_tools_global = arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect();
    }

    let memory_options = build_memory_options_for_agent(
        agent_id,
        trace,
        peak_tokens,
        default_window_limit,
        peak_pct,
        &last_ctx_snapshot,
        &last_wm_snapshot,
    );

    let resolved_model_id = iterations
        .first()
        .filter(|it| !it.model_id.is_empty())
        .map(|it| it.model_id.clone())
        .unwrap_or(model_id_default);

    AgentLoopTimeline {
        agent_id: agent_id.into(),
        is_primary,
        loop_kind: loop_kind.into(),
        model_id: resolved_model_id,
        sandbox: sandbox_name,
        system_prompt: sys_prompt,
        system_prompt_chars: sys_prompt_chars,
        loaded_skills,
        initial_message_count: initial_messages,
        initial_user_message: initial_user_msg,
        available_tools: available_tools_global,
        iterations,
        memory_options,
        final_stop_reason,
        final_output_summary: if is_primary {
            trace
                .get("output_summary")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string()
        } else {
            String::new()
        },
        total_tool_calls: total_tools,
        peak_context_tokens: peak_tokens,
        peak_context_pct: peak_pct,
        context_window_limit: default_window_limit,
        non_loop_events: Vec::new(),
    }
}

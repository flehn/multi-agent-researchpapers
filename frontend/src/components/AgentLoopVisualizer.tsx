import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AgentDefinitionSpec,
  AgentLoopIteration,
  AgentLoopTimeline,
  AgentsOverviewResponse,
  ExecutionTraceRecord,
  MemoryOptionStatus,
  TraceAgentLoopsResponse,
  getAgentsOverview,
  getTraceAgentLoop,
  listTraces,
} from "../lib/api";
import {
  formatAgentLabel,
  formatDurationHuman,
  formatTimeShort,
  formatTokensCompact,
  getActionMeta,
  getTraceStatusMeta,
} from "../lib/observabilityDescriptions";

interface Props {
  accessToken: string | null;
  initialTraceId?: string | null;
  initialAgentId?: string | null;
}

type InspectorSectionId = "input" | "ctx" | "memory" | "output" | "tools";

const TIER_LABELS: Record<MemoryOptionStatus["tier"], string> = {
  active_context: "Active LLM Window",
  in_session: "In-Session Memory",
  session_state_ctx: "Agent State (ctx)",
  long_term: "Long-Term NoSQL",
  external_index: "External RAG Index",
};

const EXEC_CATEGORY_LABEL: Record<string, string> = {
  agentcore_in_process: "AgentCore Runtime (In-Process)",
  sandbox_code_interpreter: "Code Interpreter Sandbox",
  subagent_isolated_loop: "Isolated Sub-Agent Loop",
  search_and_rerank: "Qdrant Cloud Hybrid Search",
  external_mcp_server: "External MCP Server",
  sqs_lambda_worker: "Amazon SQS + Lambda Worker",
  external_api: "Outbound HTTPS Fetch",
  control_plane: "Gemini Decision 2",
};

function formatNumber(n: number | null | undefined): string {
  if (typeof n !== "number" || !Number.isFinite(n)) return "—";
  return n.toLocaleString();
}

function prettyJson(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

export function AgentLoopVisualizer({
  accessToken,
  initialTraceId = null,
  initialAgentId = null,
}: Props) {
  const [agentsOverview, setAgentsOverview] = useState<AgentsOverviewResponse | null>(null);
  const [traces, setTraces] = useState<ExecutionTraceRecord[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState<string | null>(null);

  const [selectedAgentId, setSelectedAgentId] = useState<string>(initialAgentId || "paper_agent");
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(initialTraceId);
  const [traceSearch, setTraceSearch] = useState("");

  const [loopData, setLoopData] = useState<TraceAgentLoopsResponse | null>(null);
  const [loadingLoop, setLoadingLoop] = useState(false);
  const [loopError, setLoopError] = useState<string | null>(null);

  const [selectedCycleIdx, setSelectedCycleIdx] = useState<number>(0);
  const [activeStageFocus, setActiveStageFocus] = useState<string>("model_input");
  const [expandedSections, setExpandedSections] = useState<Record<InspectorSectionId, boolean>>({
    input: true,
    ctx: true,
    memory: false,
    output: true,
    tools: true,
  });
  const [showSystemPromptFull, setShowSystemPromptFull] = useState(false);

  const loadCatalogAndTraces = useCallback(async () => {
    setLoadingList(true);
    setListError(null);
    try {
      const [overview, traceItems] = await Promise.all([
        getAgentsOverview(accessToken).catch(() => null),
        listTraces(accessToken, { limit: 80 }),
      ]);
      if (overview) setAgentsOverview(overview);
      setTraces(traceItems);
    } catch (err) {
      setListError(err instanceof Error ? err.message : "Failed to load agents and traces.");
    } finally {
      setLoadingList(false);
    }
  }, [accessToken]);

  useEffect(() => {
    void loadCatalogAndTraces();
  }, [loadCatalogAndTraces]);

  const agentsById = useMemo(() => {
    const map = new Map<string, AgentDefinitionSpec>();
    for (const ag of agentsOverview?.agents ?? []) {
      map.set(ag.agent_id, ag);
    }
    return map;
  }, [agentsOverview]);

  // Build roster combining live registered agents + any agent appearing in traces
  const agentRoster = useMemo(() => {
    const ids: string[] = [];
    for (const ag of agentsOverview?.agents ?? []) {
      if (!ids.includes(ag.agent_id)) ids.push(ag.agent_id);
    }
    for (const tr of traces) {
      if (tr.primary_agent && !ids.includes(tr.primary_agent)) ids.push(tr.primary_agent);
      for (const a of tr.agents ?? []) {
        if (a && !ids.includes(a)) ids.push(a);
      }
    }
    if (ids.length === 0) {
      ids.push("paper_agent");
    }
    return ids;
  }, [agentsOverview, traces]);

  // Traces where the selected agent participated
  const tracesForAgent = useMemo(() => {
    const q = traceSearch.trim().toLowerCase();
    return traces.filter((tr) => {
      const participated =
        tr.primary_agent === selectedAgentId ||
        (tr.agents ?? []).includes(selectedAgentId) ||
        (tr.events ?? []).some((e) => e.agent_name === selectedAgentId);
      if (!participated) return false;
      if (!q) return true;
      return `${tr.trace_id} ${tr.action} ${tr.input_summary} ${tr.output_summary} ${tr.user_id}`
        .toLowerCase()
        .includes(q);
    });
  }, [traces, selectedAgentId, traceSearch]);

  const traceCountByAgent = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const agId of agentRoster) counts[agId] = 0;
    for (const tr of traces) {
      const seen = new Set<string>();
      if (tr.primary_agent) seen.add(tr.primary_agent);
      for (const a of tr.agents ?? []) if (a) seen.add(a);
      for (const ev of tr.events ?? []) if (ev.agent_name) seen.add(ev.agent_name);
      for (const ag of seen) {
        counts[ag] = (counts[ag] ?? 0) + 1;
      }
    }
    return counts;
  }, [agentRoster, traces]);

  // Auto-select the best trace whenever the agent changes
  useEffect(() => {
    if (initialTraceId && tracesForAgent.some((t) => t.trace_id === initialTraceId)) {
      setSelectedTraceId(initialTraceId);
      return;
    }
    if (selectedTraceId && tracesForAgent.some((t) => t.trace_id === selectedTraceId)) {
      return;
    }
    const preferred =
      tracesForAgent.find((t) => (t.events?.length ?? 0) > 0) ?? tracesForAgent[0] ?? null;
    setSelectedTraceId(preferred ? preferred.trace_id : null);
  }, [tracesForAgent, selectedTraceId, initialTraceId]);

  useEffect(() => {
    if (!selectedTraceId) {
      setLoopData(null);
      return;
    }
    let cancelled = false;
    setLoadingLoop(true);
    setLoopError(null);
    getTraceAgentLoop(selectedTraceId, accessToken)
      .then((res) => {
        if (!cancelled) {
          setLoopData(res);
          setSelectedCycleIdx(0);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setLoopError(err instanceof Error ? err.message : "Failed to load agent loop trace.");
          setLoopData(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingLoop(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedTraceId, accessToken]);

  const activeAgentLoop: AgentLoopTimeline | null = useMemo(() => {
    if (!loopData) return null;
    return (
      loopData.agents.find((a) => a.agent_id === selectedAgentId) ??
      loopData.agents.find((a) => a.is_primary) ??
      loopData.agents[0] ??
      null
    );
  }, [loopData, selectedAgentId]);

  const iterations = activeAgentLoop?.iterations ?? [];
  const currentIteration: AgentLoopIteration | null =
    iterations[selectedCycleIdx] ?? iterations[0] ?? null;
  const activeSpec = agentsById.get(selectedAgentId);

  const toggleSection = (key: InspectorSectionId) => {
    setExpandedSections((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const focusStage = (stage: string, section?: InspectorSectionId) => {
    setActiveStageFocus(stage);
    if (section) {
      setExpandedSections((prev) => ({ ...prev, [section]: true }));
    }
  };

  const setAllSections = (open: boolean) => {
    setExpandedSections({
      input: open,
      ctx: open,
      memory: open,
      output: open,
      tools: open,
    });
  };

  const specialistAgents = useMemo(
    () => (agentsOverview?.agents ?? []).filter((a) => a.role === "specialist" || a.role === "pipeline"),
    [agentsOverview]
  );

  const ctxSize = currentIteration?.context_size;
  const ctxPct = ctxSize?.utilization_pct ?? null;
  const ctxBarWidth = ctxPct !== null ? Math.min(100, Math.max(2, ctxPct)) : 0;
  const ctxTone =
    ctxPct !== null && ctxPct >= 85
      ? "danger"
      : ctxPct !== null && ctxPct >= 70
        ? "warn"
        : "ok";

  return (
    <div className="admin-loop-page">
      {/* Header */}
      <div className="admin-section-header">
        <div>
          <span className="admin-kicker">Agent Loop Inspector · Strands Event Loop</span>
          <h2>Per-Agent Execution Loop &amp; Context Flow</h2>
          <p className="muted">
            Inspect how information travels through every agent loop iteration — context window size,
            model inputs, <code>ctx</code> state &amp; memory options, LLM outputs, and where every tool
            executed and saved its response.
          </p>
        </div>
        <div className="admin-header-actions">
          <button
            type="button"
            className="btn secondary"
            onClick={() => void loadCatalogAndTraces()}
            disabled={loadingList}
          >
            {loadingList ? "Refreshing…" : "Refresh Traces"}
          </button>
        </div>
      </div>

      {listError && (
        <div className="banner-error" role="alert">
          <span>{listError}</span>
        </div>
      )}

      {/* Agent Roster Strip */}
      <section className="loop-roster-strip" aria-label="Registered agents">
        {agentRoster.map((agId) => {
          const spec = agentsById.get(agId);
          const count = traceCountByAgent[agId] ?? 0;
          const active = agId === selectedAgentId;
          return (
            <button
              key={agId}
              type="button"
              className={active ? "loop-agent-chip active" : "loop-agent-chip"}
              onClick={() => {
                setSelectedAgentId(agId);
                setSelectedCycleIdx(0);
              }}
            >
              <div className="loop-agent-chip-top">
                <span className="loop-agent-chip-name">{formatAgentLabel(agId, agentsById)}</span>
                <span className="loop-agent-chip-count">{count}</span>
              </div>
              <span className="loop-agent-chip-sub">
                <code>{agId}</code>
                {spec?.role ? ` · ${spec.role}` : ""}
              </span>
            </button>
          );
        })}
      </section>

      {/* Main Split: Trace Picker + Loop Canvas & Inspector */}
      <div className="loop-main-grid">
        {/* Left column: Trace List for Selected Agent */}
        <aside className="loop-trace-sidebar">
          <div className="loop-sidebar-head">
            <h3>
              Runs for {formatAgentLabel(selectedAgentId, agentsById)} ({tracesForAgent.length})
            </h3>
            <input
              type="search"
              className="loop-search-input"
              placeholder="Filter traces by prompt, action, user…"
              value={traceSearch}
              onChange={(e) => setTraceSearch(e.target.value)}
            />
          </div>

          {tracesForAgent.length === 0 ? (
            <div className="loop-empty-box">
              <strong>No recorded traces yet</strong>
              <p className="muted">
                No execution traces for <code>{selectedAgentId}</code> have been persisted yet. Trigger
                this agent in the app and click Refresh to inspect its live loop iterations.
              </p>
            </div>
          ) : (
            <div className="loop-trace-list">
              {tracesForAgent.map((tr) => {
                const statusMeta = getTraceStatusMeta(tr.status);
                const actionMeta = getActionMeta(tr.action);
                const isSelected = tr.trace_id === selectedTraceId;
                return (
                  <button
                    key={tr.trace_id}
                    type="button"
                    className={isSelected ? "loop-trace-item active" : "loop-trace-item"}
                    onClick={() => setSelectedTraceId(tr.trace_id)}
                  >
                    <div className="loop-trace-item-row">
                      <span className={`obs-status-pill ${statusMeta.tone}`}>
                        {statusMeta.label}
                      </span>
                      <span className="loop-trace-action">{actionMeta.label}</span>
                      <span className="loop-trace-dur">{formatDurationHuman(tr.duration_ms)}</span>
                    </div>
                    <p className="loop-trace-summary">
                      {tr.input_summary || tr.output_summary || tr.trace_id}
                    </p>
                    <div className="loop-trace-meta">
                      <span>{formatTimeShort(tr.started_at_ms)}</span>
                      <span>{tr.events?.length ?? 0} events</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </aside>

        {/* Right column: Environment + Interactive Loop + Iteration Inspector */}
        <div className="loop-canvas-col">
          {/* Top Environment & Memory Topology Card (matching IMG_5319 top panel) */}
          <section className="loop-env-card">
            <div className="loop-env-header">
              <span className="loop-badge-env">Environment &amp; Memory Topology</span>
              {activeSpec && (
                <span className="loop-env-model">
                  Model: <code>{activeAgentLoop?.model_id || activeSpec.model_id || "—"}</code>
                </span>
              )}
            </div>

            <div className="loop-env-diagram">
              <div className="loop-env-node request">
                <span className="loop-env-node-kicker">Incoming</span>
                <strong>Request</strong>
                <span className="loop-env-node-sub">
                  {loopData ? loopData.action : activeSpec?.actions.join(", ") || "invocation"}
                </span>
              </div>
              <div className="loop-env-arrow" aria-hidden="true">→</div>

              <div
                className={
                  selectedAgentId === "paper_agent"
                    ? "loop-env-node main-agent active"
                    : "loop-env-node main-agent"
                }
                role="button"
                tabIndex={0}
                onClick={() => setSelectedAgentId("paper_agent")}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") setSelectedAgentId("paper_agent");
                }}
              >
                <span className="loop-env-node-kicker">Orchestrator</span>
                <strong>Main Agent</strong>
                <span className="loop-env-node-sub">paper_agent</span>
              </div>

              <div className="loop-env-arrow" aria-hidden="true">⇄</div>

              <div className="loop-env-specialists">
                {specialistAgents.slice(0, 4).map((sp) => (
                  <button
                    key={sp.agent_id}
                    type="button"
                    className={
                      selectedAgentId === sp.agent_id
                        ? "loop-env-subagent active"
                        : "loop-env-subagent"
                    }
                    onClick={() => setSelectedAgentId(sp.agent_id)}
                  >
                    <strong>{sp.display_name}</strong>
                    <span>{sp.agent_id}</span>
                  </button>
                ))}
              </div>

              <div className="loop-env-arrow" aria-hidden="true">⇄</div>

              <div className="loop-env-memories">
                <div className="loop-env-mem-box">
                  <span className="loop-env-node-kicker">Ephemeral</span>
                  <strong>Shared In-Session Memory</strong>
                  <span>SharedWorkingMemory · agent.state (ctx) · Stash</span>
                </div>
                <div className="loop-env-mem-box">
                  <span className="loop-env-node-kicker">Persistent NoSQL &amp; Index</span>
                  <strong>Long-Term Memory</strong>
                  <span>DynamoDB ChatHistory &amp; SessionState · Qdrant Cloud · S3</span>
                </div>
              </div>
            </div>
          </section>

          {loadingLoop && (
            <div className="loop-loading-box">Loading execution loop iterations…</div>
          )}
          {loopError && (
            <div className="banner-error" role="alert">
              <span>{loopError}</span>
            </div>
          )}

          {/* Blueprint notice when agent has no traces yet */}
          {!loadingLoop && !activeAgentLoop && activeSpec && (
            <section className="loop-blueprint-card">
              <div className="loop-blueprint-head">
                <h3>{activeSpec.display_name} — Agent Blueprint</h3>
                <span className="loop-pill-hook">No live trace selected</span>
              </div>
              <p className="muted">{activeSpec.summary}</p>
              <div className="loop-blueprint-grid">
                <div>
                  <h4>Configured Tools ({activeSpec.tools.length})</h4>
                  <ul className="loop-tool-pill-list">
                    {activeSpec.tools.map((t) => (
                      <li key={t.name} className={t.enabled ? "loop-tool-pill" : "loop-tool-pill off"}>
                        <code>{t.name}</code>
                        <span>{t.category}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <div>
                  <h4>Plugins &amp; Guardrails</h4>
                  <ul className="loop-simple-list">
                    {activeSpec.plugins.map((p) => (
                      <li key={p}>{p}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </section>
          )}

          {/* Control-plane / non-Strands-loop agents */}
          {!loadingLoop && activeAgentLoop && activeAgentLoop.loop_kind !== "strands_event_loop" && (
            <section className="loop-diagram-card">
              <div className="loop-diagram-head">
                <div>
                  <h3>
                    {formatAgentLabel(activeAgentLoop.agent_id, agentsById)} ·{" "}
                    {activeAgentLoop.loop_kind === "control_plane"
                      ? "Parallel Calibrated Probability Control Plane"
                      : "Structured Extraction / Synthesis Pipeline"}
                  </h3>
                  <p className="muted">
                    Model: <code>{activeAgentLoop.model_id || "—"}</code> ·{" "}
                    {activeAgentLoop.non_loop_events.length} recorded stage(s)
                  </p>
                </div>
              </div>

              {activeAgentLoop.non_loop_events.length === 0 ? (
                <p className="muted">No individual stage events were emitted in this trace.</p>
              ) : (
                <div className="loop-pipeline-list">
                  {activeAgentLoop.non_loop_events.map((ev, i) => (
                    <details key={`${ev.event_name}-${i}`} className="loop-inspector-card" open={i < 3}>
                      <summary className="loop-inspector-summary">
                        <span className="loop-pill-hook">{ev.event_name}</span>
                        <span>{ev.summary || ev.layer}</span>
                        <span className="muted">+{Math.round(ev.timestamp_ms)} ms</span>
                      </summary>
                      <pre className="loop-json-pre">{prettyJson(ev.details)}</pre>
                    </details>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* Strands Event Loop Interactive Diagram + Iteration Stepper */}
          {!loadingLoop && activeAgentLoop && activeAgentLoop.loop_kind === "strands_event_loop" && (
            <>
              {/* Context Size & Iteration Stepper Bar */}
              <section className="loop-stepper-card">
                <div className="loop-stepper-top">
                  <div className="loop-stepper-title">
                    <h3>
                      {formatAgentLabel(activeAgentLoop.agent_id, agentsById)} Loop
                    </h3>
                    <span className="loop-stepper-meta">
                      {iterations.length} iteration{iterations.length === 1 ? "" : "s"} ·{" "}
                      {activeAgentLoop.total_tool_calls} tool call
                      {activeAgentLoop.total_tool_calls === 1 ? "" : "s"} · Final stop:{" "}
                      <code>{activeAgentLoop.final_stop_reason || "end_turn"}</code>
                    </span>
                  </div>
                  <div className="loop-stepper-controls">
                    <button
                      type="button"
                      className="btn secondary"
                      disabled={selectedCycleIdx <= 0}
                      onClick={() => setSelectedCycleIdx((i) => Math.max(0, i - 1))}
                    >
                      ◀ Prev
                    </button>
                    <span className="loop-cycle-counter">
                      Iteration {iterations.length > 0 ? selectedCycleIdx + 1 : 0} / {iterations.length}
                    </span>
                    <button
                      type="button"
                      className="btn secondary"
                      disabled={selectedCycleIdx >= iterations.length - 1}
                      onClick={() =>
                        setSelectedCycleIdx((i) => Math.min(iterations.length - 1, i + 1))
                      }
                    >
                      Next ▶
                    </button>
                  </div>
                </div>

                {/* Clickable Iteration Trajectory Bars showing Context Size growth */}
                {iterations.length > 0 && (
                  <div className="loop-trajectory" role="tablist" aria-label="Loop iterations">
                    {iterations.map((it, idx) => {
                      const active = idx === selectedCycleIdx;
                      const tok = it.context_size.tokens_used;
                      const pct = it.context_size.utilization_pct;
                      const delta = it.context_size.delta_tokens;
                      return (
                        <button
                          key={it.cycle}
                          type="button"
                          role="tab"
                          aria-selected={active}
                          className={active ? "loop-cycle-pill active" : "loop-cycle-pill"}
                          onClick={() => setSelectedCycleIdx(idx)}
                        >
                          <div className="loop-cycle-pill-head">
                            <strong>Cycle {it.cycle}</strong>
                            <span>
                              {it.tools_called.length > 0
                                ? `${it.tools_called.length} tool${it.tools_called.length > 1 ? "s" : ""}`
                                : it.stop_reason || "answer"}
                            </span>
                          </div>
                          <div className="loop-cycle-pill-ctx">
                            <span>
                              {tok != null ? `${formatTokensCompact(tok)} tok` : "ctx —"}
                              {pct != null ? ` (${pct.toFixed(1)}%)` : ""}
                            </span>
                            {delta != null && delta !== 0 && (
                              <span className={delta < 0 ? "delta-down" : "delta-up"}>
                                {delta > 0 ? `+${formatTokensCompact(delta)}` : formatTokensCompact(delta)}
                              </span>
                            )}
                          </div>
                          <div className="loop-cycle-mini-bar">
                            <div
                              className="loop-cycle-mini-fill"
                              style={{
                                width: `${pct != null ? Math.min(100, Math.max(4, pct)) : 12}%`,
                              }}
                            />
                          </div>
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Current Context Size Gauge */}
                {currentIteration && (
                  <div className="loop-ctx-gauge">
                    <div className="loop-ctx-gauge-row">
                      <span>
                        <strong>Current Context Size (Cycle {currentIteration.cycle}):</strong>{" "}
                        {ctxSize?.tokens_used != null
                          ? `${formatNumber(ctxSize.tokens_used)} tokens`
                          : "Not reported on this legacy trace"}
                        {ctxSize?.context_window_limit != null &&
                          ` / ${formatNumber(ctxSize.context_window_limit)} limit`}
                        {ctxPct != null && ` (${ctxPct.toFixed(1)}%)`}
                      </span>
                      <span className="loop-ctx-gauge-meta">
                        {ctxSize?.message_count != null && `${ctxSize.message_count} messages`}
                        {ctxSize?.tool_count != null && ` · ${ctxSize.tool_count} tools in toolConfig`}
                        {ctxSize?.system_prompt_chars != null &&
                          ` · ${formatNumber(ctxSize.system_prompt_chars)} sys chars`}
                      </span>
                    </div>
                    <div className="loop-ctx-bar-track">
                      <div
                        className={`loop-ctx-bar-fill ${ctxTone}`}
                        style={{ width: `${ctxBarWidth}%` }}
                      />
                      <span className="loop-ctx-marker" style={{ left: "70%" }} title="70% Advisory Compaction" />
                      <span className="loop-ctx-marker hard" style={{ left: "85%" }} title="85% Auto-Compaction" />
                    </div>
                  </div>
                )}
              </section>

              {/* Interactive Strands Agent Loop Flowchart (faithful to IMG_5319 & IMG_5320) */}
              <section className="loop-diagram-card">
                <div className="loop-diagram-legend">
                  <span className="loop-pill-hook">Hook Event</span>
                  <span className="loop-pill-middleware">MiddlewareStage</span>
                  <span className="loop-legend-line solid">One-time init</span>
                  <span className="loop-legend-line dotted">Per-iteration loop</span>
                  <span className="loop-legend-hint">Click any node below to inspect its exact data</span>
                </div>

                <div className="loop-flow-canvas">
                  {/* Column 1: One-time Init */}
                  <div className="loop-col-init">
                    <div className="loop-col-label">Agent Initialization (One-Time)</div>
                    <button
                      type="button"
                      className={
                        activeStageFocus === "init"
                          ? "loop-stage-node hook active"
                          : "loop-stage-node hook"
                      }
                      onClick={() => focusStage("init", "input")}
                    >
                      <span className="loop-pill-hook">BeforeInvocationEvent</span>
                      <span className="loop-node-detail">
                        {formatNumber(activeAgentLoop.system_prompt_chars)} char system prompt ·{" "}
                        {activeAgentLoop.loaded_skills.length} skill(s)
                      </span>
                    </button>
                    <div className="loop-v-arrow">↓</div>
                    <button
                      type="button"
                      className={
                        activeStageFocus === "user_msg"
                          ? "loop-stage-node hook active"
                          : "loop-stage-node hook"
                      }
                      onClick={() => focusStage("user_msg", "input")}
                    >
                      <span className="loop-pill-hook">MessageAddedEvent</span>
                      <span className="loop-node-detail">
                        role: user · {activeAgentLoop.initial_message_count || 1} initial msg(s)
                      </span>
                    </button>
                  </div>

                  <div className="loop-h-arrow" aria-hidden="true">→</div>

                  {/* Event Loop Enclosure */}
                  <div className="loop-event-box">
                    <div className="loop-event-box-header">
                      <span>Event Loop — Cycle {currentIteration?.cycle ?? 1}</span>
                      {currentIteration?.duration_ms != null && (
                        <span>Model latency: {formatDurationHuman(currentIteration.duration_ms)}</span>
                      )}
                    </div>

                    <div className="loop-event-stages">
                      {/* Pre-Model Hook */}
                      <div className="loop-stage-col">
                        <button
                          type="button"
                          className={
                            activeStageFocus === "before_model"
                              ? "loop-stage-node hook active"
                              : "loop-stage-node hook"
                          }
                          onClick={() => focusStage("before_model", "ctx")}
                        >
                          <span className="loop-pill-hook">BeforeModelCallEvent</span>
                          <span className="loop-node-detail">
                            {currentIteration?.before_model_hooks.length ?? 0} pre-call hook(s) ·{" "}
                            {currentIteration?.available_tools.length ||
                              activeAgentLoop.available_tools.length}{" "}
                            tools
                          </span>
                        </button>
                        <ul className="loop-mini-bullets">
                          <li>Context budget &amp; ctx pointers injected</li>
                          <li>Safety Guard prompt-injection check</li>
                          <li>Compaction check ({currentIteration?.compaction_event ? "ran" : "idle"})</li>
                        </ul>
                      </div>

                      <div className="loop-h-arrow dotted" aria-hidden="true">⇢</div>

                      {/* Model Stage Box */}
                      <div className="loop-stage-group model">
                        <div className="loop-stage-group-label">Model</div>
                        <button
                          type="button"
                          className={
                            activeStageFocus === "model_input"
                              ? "loop-stage-node middleware active"
                              : "loop-stage-node middleware"
                          }
                          onClick={() => focusStage("model_input", "input")}
                        >
                          <span className="loop-pill-middleware">InvokeModelStage.Input</span>
                          <span className="loop-node-detail">
                            ContextInjector · Todos · Memory · {ctxSize?.message_count ?? "?"} msgs
                          </span>
                        </button>
                        <div className="loop-v-arrow dotted">⇣</div>
                        <div className="loop-llm-core">
                          <strong>Model (LLM)</strong>
                          <code>{currentIteration?.model_id || activeAgentLoop.model_id || "Model.stream()"}</code>
                          <span>Autoregressive next-token generation</span>
                        </div>
                        <div className="loop-v-arrow dotted">⇣</div>
                        <button
                          type="button"
                          className={
                            activeStageFocus === "model_output"
                              ? "loop-stage-node middleware active"
                              : "loop-stage-node middleware"
                          }
                          onClick={() => focusStage("model_output", "output")}
                        >
                          <span className="loop-pill-middleware">InvokeModelStage.Output</span>
                          <span className="loop-node-detail">
                            stop: {currentIteration?.stop_reason || "—"} ·{" "}
                            {currentIteration?.tool_uses_requested.length ||
                              currentIteration?.tools_called.length ||
                              0}{" "}
                            toolUse
                          </span>
                        </button>
                      </div>

                      <div className="loop-h-arrow dotted" aria-hidden="true">⇢</div>

                      {/* Decision: toolUse ? */}
                      <div className="loop-stage-col">
                        <button
                          type="button"
                          className={
                            activeStageFocus === "after_model"
                              ? "loop-stage-node hook active"
                              : "loop-stage-node hook"
                          }
                          onClick={() => focusStage("after_model", "output")}
                        >
                          <span className="loop-pill-hook">AfterModelCallEvent</span>
                          <span className="loop-node-detail">MessageAddedEvent (assistant)</span>
                        </button>
                        <div className="loop-decision-diamond">
                          <strong>toolUse ?</strong>
                          <span
                            className={
                              currentIteration?.has_tool_use
                                ? "loop-branch-tag yes"
                                : "loop-branch-tag no"
                            }
                          >
                            {currentIteration?.has_tool_use ? "YES → Execute Tools" : "NO → Final Answer"}
                          </span>
                        </div>
                      </div>

                      <div className="loop-h-arrow dotted" aria-hidden="true">⇢</div>

                      {/* Tools Stage Box */}
                      <div
                        className={
                          currentIteration?.has_tool_use
                            ? "loop-stage-group tools active-branch"
                            : "loop-stage-group tools dimmed"
                        }
                      >
                        <div className="loop-stage-group-label">Tools</div>
                        <button
                          type="button"
                          className={
                            activeStageFocus === "tools"
                              ? "loop-stage-node middleware active"
                              : "loop-stage-node middleware"
                          }
                          onClick={() => focusStage("tools", "tools")}
                        >
                          <span className="loop-pill-hook">BeforeToolsEvent</span>
                          <span className="loop-pill-middleware">ExecuteToolStage → tool.stream()</span>
                          <span className="loop-pill-hook">AfterToolsEvent</span>
                          <span className="loop-node-detail">
                            {currentIteration?.tools_called.length
                              ? currentIteration.tools_called.map((t) => t.tool_name).join(", ")
                              : "No tools invoked in this cycle"}
                          </span>
                        </button>
                        <div className="loop-stop-decision">
                          <strong>Stop_Loop ?</strong>
                          <span>{currentIteration?.loop_decision_reason || "—"}</span>
                        </div>
                      </div>
                    </div>

                    {/* Loopback vs Final Answer Footer */}
                    <div className="loop-event-footer">
                      {currentIteration?.loop_decision === "continue_loop" ? (
                        <button
                          type="button"
                          className="loop-loopback-btn"
                          onClick={() =>
                            setSelectedCycleIdx((i) => Math.min(iterations.length - 1, i + 1))
                          }
                        >
                          ↺ Loop back to BeforeModelCallEvent → Inspect Iteration{" "}
                          {(currentIteration.cycle ?? 1) + 1}
                        </button>
                      ) : (
                        <div className="loop-final-exit">
                          <span className="loop-pill-hook">AfterInvocationEvent</span>
                          <span>
                            Final Answer · stop_reason:{" "}
                            <code>{activeAgentLoop.final_stop_reason || currentIteration?.stop_reason || "end_turn"}</code>
                          </span>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </section>

              {/* Deep Iteration Inspector (Expandable Sections) */}
              {currentIteration && (
                <section className="loop-inspector-wrap">
                  <div className="loop-inspector-toolbar">
                    <h3>Iteration {currentIteration.cycle} Deep Inspection</h3>
                    <div className="loop-inspector-toolbar-btns">
                      <button
                        type="button"
                        className="btn secondary"
                        onClick={() => setAllSections(true)}
                      >
                        Expand All
                      </button>
                      <button
                        type="button"
                        className="btn secondary"
                        onClick={() => setAllSections(false)}
                      >
                        Collapse All
                      </button>
                    </div>
                  </div>

                  {/* 1. Model Input */}
                  <div className="loop-accordion">
                    <button
                      type="button"
                      className="loop-accordion-head"
                      aria-expanded={expandedSections.input}
                      onClick={() => toggleSection("input")}
                    >
                      <span>
                        <span className="loop-pill-middleware">InvokeModelStage.Input</span>
                        <strong>What Was the Input (Messages, System Prompt, Available Tools)</strong>
                      </span>
                      <span>{expandedSections.input ? "▾" : "▸"}</span>
                    </button>
                    {expandedSections.input && (
                      <div className="loop-accordion-body">
                        <div className="loop-subblock">
                          <div className="loop-subblock-head">
                            <h4>
                              System Prompt ({formatNumber(activeAgentLoop.system_prompt_chars)} chars) &amp;
                              Loaded Skills ({activeAgentLoop.loaded_skills.length})
                            </h4>
                            {activeAgentLoop.system_prompt && (
                              <button
                                type="button"
                                className="btn secondary"
                                onClick={() => setShowSystemPromptFull((v) => !v)}
                              >
                                {showSystemPromptFull ? "Collapse Prompt" : "Show Full Prompt"}
                              </button>
                            )}
                          </div>
                          {activeAgentLoop.loaded_skills.length > 0 && (
                            <div className="loop-skill-tags">
                              {activeAgentLoop.loaded_skills.map((sk, idx) => (
                                <span
                                  key={idx}
                                  className={
                                    sk.status === "activated" ? "loop-skill-tag active" : "loop-skill-tag"
                                  }
                                >
                                  {String(sk.name || "skill")} ({String(sk.status || "available")})
                                </span>
                              ))}
                            </div>
                          )}
                          {activeAgentLoop.system_prompt ? (
                            <pre className="loop-json-pre">
                              {showSystemPromptFull
                                ? activeAgentLoop.system_prompt
                                : `${activeAgentLoop.system_prompt.slice(0, 520)}${
                                    activeAgentLoop.system_prompt.length > 520 ? "\n… (click Show Full Prompt)" : ""
                                  }`}
                            </pre>
                          ) : (
                            <p className="muted">System prompt not captured for this sub-agent trace.</p>
                          )}
                        </div>

                        <div className="loop-subblock">
                          <h4>
                            Messages Sent to Model ({currentIteration.context_size.message_count ?? currentIteration.messages_preview.length})
                          </h4>
                          {currentIteration.messages_preview.length > 0 ? (
                            <div className="loop-messages-list">
                              {currentIteration.messages_preview.map((m, idx) => (
                                <div key={idx} className={`loop-msg-row role-${m.role || "unknown"}`}>
                                  <div className="loop-msg-meta">
                                    <strong>{m.role || "unknown"}</strong>
                                    <span>blocks: {(m.blocks ?? []).join(", ") || "—"}</span>
                                    <span>{formatNumber(m.chars)} chars</span>
                                  </div>
                                  <p className="loop-msg-text">{m.preview || "(empty)"}</p>
                                </div>
                              ))}
                            </div>
                          ) : (
                            <div className="loop-msg-row">
                              <div className="loop-msg-meta">
                                <strong>Initial User Prompt</strong>
                              </div>
                              <p className="loop-msg-text">
                                {activeAgentLoop.initial_user_message || "(not recorded in legacy trace)"}
                              </p>
                            </div>
                          )}
                        </div>

                        {currentIteration.injected_context_budget && (
                          <div className="loop-subblock">
                            <h4>Injected &lt;context_budget&gt; Block</h4>
                            <pre className="loop-json-pre">
                              {prettyJson(currentIteration.injected_context_budget)}
                            </pre>
                          </div>
                        )}

                        <div className="loop-subblock">
                          <h4>
                            Available Tools in toolConfig (
                            {(currentIteration.available_tools.length > 0
                              ? currentIteration.available_tools
                              : activeAgentLoop.available_tools
                            ).length}
                            )
                          </h4>
                          <div className="loop-tool-pill-list">
                            {(currentIteration.available_tools.length > 0
                              ? currentIteration.available_tools
                              : activeAgentLoop.available_tools
                            ).map((t) => (
                              <span key={t} className="loop-tool-pill">
                                <code>{t}</code>
                              </span>
                            ))}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* 2. What Was in ctx */}
                  <div className="loop-accordion">
                    <button
                      type="button"
                      className="loop-accordion-head"
                      aria-expanded={expandedSections.ctx}
                      onClick={() => toggleSection("ctx")}
                    >
                      <span>
                        <span className="loop-pill-hook">ctx &amp; Session State</span>
                        <strong>What Was in ctx (agent.state, ctx_archive, notebooks, todos, Working Memory)</strong>
                      </span>
                      <span>{expandedSections.ctx ? "▾" : "▸"}</span>
                    </button>
                    {expandedSections.ctx && (
                      <div className="loop-accordion-body">
                        <div className="loop-two-col">
                          <div className="loop-subblock">
                            <h4>Strands agent.state (ctx) at Cycle {currentIteration.cycle}</h4>
                            {Object.keys(currentIteration.ctx_snapshot || {}).length > 0 ? (
                              <pre className="loop-json-pre">
                                {prettyJson(currentIteration.ctx_snapshot)}
                              </pre>
                            ) : (
                              <p className="muted">No agent.state entries populated at this iteration.</p>
                            )}
                          </div>
                          <div className="loop-subblock">
                            <h4>SharedWorkingMemory (invocation_state)</h4>
                            {Object.keys(currentIteration.working_memory_snapshot || {}).length > 0 ? (
                              <pre className="loop-json-pre">
                                {prettyJson(currentIteration.working_memory_snapshot)}
                              </pre>
                            ) : (
                              <p className="muted">
                                Working memory snapshot not captured on this legacy trace (new traces
                                capture live key/author snapshots on every cycle).
                              </p>
                            )}
                          </div>
                        </div>
                        {currentIteration.compaction_event && (
                          <div className="loop-subblock">
                            <h4>Context Compaction Event</h4>
                            <pre className="loop-json-pre">
                              {prettyJson(currentIteration.compaction_event)}
                            </pre>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 3. What Other Memory Options Existed */}
                  <div className="loop-accordion">
                    <button
                      type="button"
                      className="loop-accordion-head"
                      aria-expanded={expandedSections.memory}
                      onClick={() => toggleSection("memory")}
                    >
                      <span>
                        <span className="loop-pill-hook">Memory Architecture</span>
                        <strong>
                          What Other Memory Options Existed ({activeAgentLoop.memory_options.filter((m) => m.available).length} available)
                        </strong>
                      </span>
                      <span>{expandedSections.memory ? "▾" : "▸"}</span>
                    </button>
                    {expandedSections.memory && (
                      <div className="loop-accordion-body">
                        <div className="loop-memory-grid">
                          {activeAgentLoop.memory_options.map((mem) => (
                            <div
                              key={mem.memory_id}
                              className={
                                mem.populated
                                  ? "loop-memory-card populated"
                                  : mem.available
                                    ? "loop-memory-card available"
                                    : "loop-memory-card unavailable"
                              }
                            >
                              <div className="loop-memory-card-head">
                                <span className="loop-memory-tier">{TIER_LABELS[mem.tier]}</span>
                                <span
                                  className={
                                    mem.populated
                                      ? "loop-status-dot active"
                                      : mem.available
                                        ? "loop-status-dot idle"
                                        : "loop-status-dot off"
                                  }
                                >
                                  {mem.populated
                                    ? "Used in run"
                                    : mem.available
                                      ? "Available (unused)"
                                      : "Not attached"}
                                </span>
                              </div>
                              <h4>{mem.name}</h4>
                              <p className="loop-memory-backing">
                                <code>{mem.backing_store}</code>
                              </p>
                              <p className="muted">{mem.description}</p>
                              <p className="loop-memory-summary">{mem.summary}</p>
                              {mem.keys.length > 0 && (
                                <div className="loop-memory-keys">
                                  {mem.keys.map((k) => (
                                    <code key={k}>{k}</code>
                                  ))}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* 4. Model Output */}
                  <div className="loop-accordion">
                    <button
                      type="button"
                      className="loop-accordion-head"
                      aria-expanded={expandedSections.output}
                      onClick={() => toggleSection("output")}
                    >
                      <span>
                        <span className="loop-pill-middleware">InvokeModelStage.Output</span>
                        <strong>
                          What Was the Model Output (stop_reason: {currentIteration.stop_reason || "—"})
                        </strong>
                      </span>
                      <span>{expandedSections.output ? "▾" : "▸"}</span>
                    </button>
                    {expandedSections.output && (
                      <div className="loop-accordion-body">
                        {currentIteration.thinking_steps.length > 0 && (
                          <div className="loop-subblock">
                            <h4>Model Thinking / Reasoning ({currentIteration.thinking_steps.length})</h4>
                            {currentIteration.thinking_steps.map((step, idx) => (
                              <pre key={idx} className="loop-json-pre">
                                {String(step.text || (step.redacted ? "[Redacted reasoning block]" : ""))}
                              </pre>
                            ))}
                          </div>
                        )}
                        <div className="loop-subblock">
                          <h4>Assistant Text Output</h4>
                          {currentIteration.model_output_text ? (
                            <pre className="loop-json-pre">{currentIteration.model_output_text}</pre>
                          ) : currentIteration.cycle === iterations.length &&
                            activeAgentLoop.final_output_summary ? (
                            <pre className="loop-json-pre">{activeAgentLoop.final_output_summary}</pre>
                          ) : (
                            <p className="muted">
                              {currentIteration.has_tool_use
                                ? "Model emitted tool call(s) directly without accompanying assistant prose."
                                : "No assistant text captured on this cycle."}
                            </p>
                          )}
                        </div>
                        {currentIteration.tool_uses_requested.length > 0 && (
                          <div className="loop-subblock">
                            <h4>Structured toolUse Blocks Emitted</h4>
                            <pre className="loop-json-pre">
                              {prettyJson(currentIteration.tool_uses_requested)}
                            </pre>
                          </div>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 5. Tool Calls: Execution Location & Response Storage */}
                  <div className="loop-accordion">
                    <button
                      type="button"
                      className="loop-accordion-head"
                      aria-expanded={expandedSections.tools}
                      onClick={() => toggleSection("tools")}
                    >
                      <span>
                        <span className="loop-pill-middleware">ExecuteToolStage</span>
                        <strong>
                          Tool Calls — Where Executed &amp; How/Where Responses Were Saved (
                          {currentIteration.tools_called.length})
                        </strong>
                      </span>
                      <span>{expandedSections.tools ? "▾" : "▸"}</span>
                    </button>
                    {expandedSections.tools && (
                      <div className="loop-accordion-body">
                        {currentIteration.tools_called.length === 0 ? (
                          <p className="muted">
                            No tools were called in Iteration {currentIteration.cycle}. The loop
                            exited directly to Final Answer.
                          </p>
                        ) : (
                          <div className="loop-tools-detail-list">
                            {currentIteration.tools_called.map((tc) => (
                              <div key={tc.tool_use_id} className="loop-tool-detail-card">
                                <div className="loop-tool-detail-head">
                                  <div>
                                    <code className="loop-tool-name">{tc.tool_name}</code>
                                    <span className="loop-tool-id">id: {tc.tool_use_id}</span>
                                  </div>
                                  <div className="loop-tool-badges">
                                    <span className="loop-exec-badge">
                                      {EXEC_CATEGORY_LABEL[tc.execution_category] || tc.execution_category}
                                    </span>
                                    <span
                                      className={
                                        tc.status === "error"
                                          ? "obs-status-pill error"
                                          : "obs-status-pill ok"
                                      }
                                    >
                                      {tc.status}
                                    </span>
                                    {tc.duration_ms != null && (
                                      <span className="loop-trace-dur">
                                        {formatDurationHuman(tc.duration_ms)}
                                      </span>
                                    )}
                                  </div>
                                </div>

                                <div className="loop-lineage-box">
                                  <div>
                                    <span className="loop-lineage-label">Where Executed</span>
                                    <p>{tc.execution_location}</p>
                                  </div>
                                  <div>
                                    <span className="loop-lineage-label">
                                      How &amp; Where Response Was Saved
                                    </span>
                                    <ul className="loop-storage-list">
                                      {tc.response_storage.map((dest, idx) => (
                                        <li key={idx}>{dest}</li>
                                      ))}
                                    </ul>
                                  </div>
                                </div>

                                {tc.safety_verdict && (
                                  <div className="loop-safety-line">
                                    Safety Guard verdict: <strong>{tc.safety_verdict}</strong>
                                    {tc.safety_reason ? ` — ${tc.safety_reason}` : ""}
                                  </div>
                                )}

                                <div className="loop-two-col">
                                  <div>
                                    <h5>Tool Input</h5>
                                    <pre className="loop-json-pre">
                                      {tc.input ? prettyJson(tc.input) : "(no input arguments)"}
                                    </pre>
                                  </div>
                                  <div>
                                    <h5>Tool Output Preview</h5>
                                    <pre className="loop-json-pre">
                                      {tc.result_preview || "(empty response preview)"}
                                    </pre>
                                  </div>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

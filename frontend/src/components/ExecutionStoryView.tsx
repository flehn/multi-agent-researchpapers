import { useMemo } from "react";
import { ExecutionTraceRecord, LoopEvent, TraceThinkingStep } from "../lib/api";

interface Props {
  trace: ExecutionTraceRecord;
}

interface WaterfallSpan {
  id: string;
  label: string;
  sublabel?: string;
  kind: "decision" | "setup" | "model" | "tool" | "error";
  startMs: number;
  endMs: number;
  durationMs: number;
}

interface ToolCallItem {
  id: string;
  toolName: string;
  cycle: number;
  startMs: number;
  durationMs: number | null;
  status: string;
  input?: Record<string, unknown> | null;
  resultPreview?: string;
}

interface CycleGroup {
  cycle: number;
  startMs: number | null;
  endMs: number | null;
  durationMs: number | null;
  projectedInputTokens: number | null;
  messageCount: number | null;
  toolCount: number | null;
  stopReason: string | null;
  thinking: TraceThinkingStep[];
  tools: ToolCallItem[];
}

function fmtDur(ms: number | null | undefined): string {
  if (typeof ms !== "number" || Number.isNaN(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

function fmtTokens(n: number | null | undefined): string {
  if (typeof n !== "number" || Number.isNaN(n)) return "—";
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

function summarizeInputInline(input: Record<string, unknown> | null | undefined): string {
  if (!input) return "";
  const priorityKeys = ["query", "paper_id", "url", "title", "pages", "mode", "name", "reason"];
  const keys = [
    ...priorityKeys.filter((k) => k in input),
    ...Object.keys(input).filter((k) => !priorityKeys.includes(k)),
  ];
  const parts: string[] = [];
  for (const k of keys.slice(0, 3)) {
    const raw = input[k];
    if (raw === undefined || raw === null || raw === "") continue;
    const str =
      typeof raw === "string"
        ? raw.length > 48
          ? `"${raw.slice(0, 48)}…"`
          : `"${raw}"`
        : Array.isArray(raw)
          ? `[${raw.length}]`
          : String(raw);
    parts.push(`${k}=${str}`);
  }
  return parts.join(", ");
}

function extractMetricsUsage(metrics: Record<string, unknown> | undefined) {
  const usage = (metrics?.accumulated_usage ?? {}) as Record<string, unknown>;
  const inputTokens = typeof usage.inputTokens === "number" ? usage.inputTokens : null;
  const outputTokens = typeof usage.outputTokens === "number" ? usage.outputTokens : null;
  const cacheRead =
    typeof usage.cacheReadInputTokens === "number" ? usage.cacheReadInputTokens : null;
  const totalCycles = typeof metrics?.total_cycles === "number" ? metrics.total_cycles : null;
  const retrieval = (metrics?.retrieval ?? null) as {
    call_count?: number;
    avg_total_ms?: number;
    max_total_ms?: number;
  } | null;
  const toolUsage = (metrics?.tool_usage ?? {}) as Record<
    string,
    {
      tool_info?: { tool_use_id?: string; name?: string; input_params?: Record<string, unknown> };
      execution_stats?: { call_count?: number; error_count?: number; total_time?: number };
    }
  >;
  return { inputTokens, outputTokens, cacheRead, totalCycles, retrieval, toolUsage };
}

export function ExecutionStoryView({ trace }: Props) {
  const analysis = useMemo(() => {
    const events: LoopEvent[] = trace.events ?? [];
    const thinkingSteps: TraceThinkingStep[] = trace.thinking_steps ?? [];
    const { inputTokens, outputTokens, cacheRead, totalCycles, retrieval, toolUsage } =
      extractMetricsUsage(trace.metrics);

    const totalMs = Math.max(1, trace.duration_ms || 1);
    const spans: WaterfallSpan[] = [];
    const cyclesMap = new Map<number, CycleGroup>();

    const getCycle = (num: number): CycleGroup => {
      let grp = cyclesMap.get(num);
      if (!grp) {
        grp = {
          cycle: num,
          startMs: null,
          endMs: null,
          durationMs: null,
          projectedInputTokens: null,
          messageCount: null,
          toolCount: null,
          stopReason: null,
          thinking: [],
          tools: [],
        };
        cyclesMap.set(num, grp);
      }
      return grp;
    };

    // Map thinking steps into cycles
    for (const step of thinkingSteps) {
      getCycle(step.cycle ?? 0).thinking.push(step);
    }

    // Track model cycles and per-call tool executions from events
    let currentCycle = 0;
    let firstModelStartMs: number | null = null;
    let lastDecisionEndMs = 0;
    let totalModelMs = 0;
    let totalToolMs = 0;

    const pendingTools = new Map<string, ToolCallItem>();
    const orderedTools: ToolCallItem[] = [];

    for (let idx = 0; idx < events.length; idx += 1) {
      const ev = events[idx];
      const ts = Math.max(0, Number(ev.timestamp_ms) || 0);
      const d = ev.details ?? {};

      if (
        ev.agent_name === "decision_model" ||
        ev.event_name.startsWith("QueryRouter") ||
        ev.event_name.startsWith("IngestionGate") ||
        ev.event_name.startsWith("ClaimVerification")
      ) {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 200;
        const startMs = Math.max(0, ts - latMs);
        lastDecisionEndMs = Math.max(lastDecisionEndMs, ts);
        const route = d.route || d.verdict || (d.needs_rag === true ? "RAG: on" : d.needs_rag === false ? "RAG: off" : "");
        spans.push({
          id: `dec-${idx}`,
          label: `Decision 1 · ${ev.event_name}`,
          sublabel: route ? String(route) : undefined,
          kind: "decision",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (ev.event_name === "BeforeModelCallEvent") {
        const nextCyc = currentCycle + 1;
        const grp = getCycle(nextCyc);
        if (typeof d.projected_input_tokens === "number") {
          grp.projectedInputTokens = d.projected_input_tokens;
        }
        continue;
      }

      if (ev.event_name === "InvokeModelStage.Start") {
        currentCycle += 1;
        if (firstModelStartMs === null) {
          firstModelStartMs = ts;
        }
        const grp = getCycle(currentCycle);
        grp.startMs = ts;
        if (typeof d.message_count === "number") grp.messageCount = d.message_count;
        if (typeof d.tool_count === "number") grp.toolCount = d.tool_count;
        continue;
      }

      if (ev.event_name === "InvokeModelStage.End") {
        const c = Math.max(1, currentCycle);
        const grp = getCycle(c);
        const dur =
          typeof d.duration_ms === "number"
            ? d.duration_ms
            : grp.startMs !== null
              ? Math.max(0, ts - grp.startMs)
              : 0;
        grp.endMs = ts;
        grp.durationMs = dur;
        totalModelMs += dur;
        spans.push({
          id: `model-${c}-${idx}`,
          label: `Cycle ${c} · LLM`,
          sublabel: grp.projectedInputTokens ? `${fmtTokens(grp.projectedInputTokens)} in` : undefined,
          kind: "model",
          startMs: grp.startMs ?? Math.max(0, ts - dur),
          endMs: ts,
          durationMs: dur,
        });
        continue;
      }

      if (ev.event_name === "AfterModelCallEvent") {
        const c = Math.max(1, currentCycle);
        const grp = getCycle(c);
        if (typeof d.stop_reason === "string") grp.stopReason = d.stop_reason;
        continue;
      }

      if (ev.event_name === "BeforeToolCallEvent") {
        const tName = String(d.tool_name || "tool");
        const tId = String(d.tool_use_id || `${tName}-${idx}`);
        const cyc = typeof d.cycle === "number" && d.cycle > 0 ? d.cycle : Math.max(1, currentCycle);
        const rawInput =
          d.tool_input && typeof d.tool_input === "object"
            ? (d.tool_input as Record<string, unknown>)
            : toolUsage[tName]?.tool_info?.input_params ?? null;
        const item: ToolCallItem = {
          id: tId,
          toolName: tName,
          cycle: cyc,
          startMs: ts,
          durationMs: null,
          status: "running",
          input: rawInput,
        };
        pendingTools.set(tId, item);
        orderedTools.push(item);
        getCycle(cyc).tools.push(item);
        continue;
      }

      if (ev.event_name === "AfterToolCallEvent") {
        const tName = String(d.tool_name || "tool");
        const tId = d.tool_use_id ? String(d.tool_use_id) : "";
        let item = tId ? pendingTools.get(tId) : undefined;
        if (!item) {
          // Match earliest unfinished tool of same name
          item = orderedTools.find((t) => t.toolName === tName && t.durationMs === null);
        }
        const durMs =
          typeof d.duration_s === "number"
            ? d.duration_s * 1000
            : item
              ? Math.max(0, ts - item.startMs)
              : 0;
        const status = String(d.status || "ok");
        const preview = typeof d.result_preview === "string" ? d.result_preview : undefined;
        if (item) {
          item.durationMs = durMs;
          item.status = status;
          if (preview) item.resultPreview = preview;
          pendingTools.delete(item.id);
        } else {
          const cyc = typeof d.cycle === "number" && d.cycle > 0 ? d.cycle : Math.max(1, currentCycle);
          const created: ToolCallItem = {
            id: `${tName}-${idx}`,
            toolName: tName,
            cycle: cyc,
            startMs: Math.max(0, ts - durMs),
            durationMs: durMs,
            status,
            input: toolUsage[tName]?.tool_info?.input_params ?? null,
            resultPreview: preview,
          };
          orderedTools.push(created);
          getCycle(cyc).tools.push(created);
          item = created;
        }
        totalToolMs += durMs;
        const inlineArgs = summarizeInputInline(item.input);
        spans.push({
          id: `tool-${item.id}-${idx}`,
          label: item.toolName,
          sublabel: inlineArgs || undefined,
          kind: status === "error" ? "error" : "tool",
          startMs: item.startMs,
          endMs: ts,
          durationMs: durMs,
        });
      }
    }

    // Surface any large setup/MCP overhead gap before Cycle 1
    if (firstModelStartMs !== null) {
      const gapStart = lastDecisionEndMs;
      const gapMs = firstModelStartMs - gapStart;
      if (gapMs >= 800) {
        spans.push({
          id: "setup-gap",
          label: "Setup / MCP / Context Init",
          sublabel: gapMs >= 2500 ? "overhead gap" : undefined,
          kind: "setup",
          startMs: gapStart,
          endMs: firstModelStartMs,
          durationMs: gapMs,
        });
      }
    }

    spans.sort((a, b) => a.startMs - b.startMs);

    const cycles = Array.from(cyclesMap.values()).sort((a, b) => a.cycle - b.cycle);
    const errorToolCount = orderedTools.filter((t) => t.status === "error").length;
    const setupOverheadMs = Math.max(0, totalMs - totalModelMs - totalToolMs);
    const cachePct =
      inputTokens && inputTokens > 0 && cacheRead !== null
        ? Math.round((cacheRead / inputTokens) * 100)
        : null;

    return {
      totalMs,
      totalModelMs,
      totalToolMs,
      setupOverheadMs,
      totalCycles: totalCycles ?? cycles.filter((c) => c.cycle > 0).length,
      toolCount: orderedTools.length,
      errorToolCount,
      inputTokens,
      outputTokens,
      cacheRead,
      cachePct,
      retrieval,
      spans,
      cycles,
    };
  }, [trace]);

  const modelPct = Math.round((analysis.totalModelMs / analysis.totalMs) * 100);
  const toolPct = Math.round((analysis.totalToolMs / analysis.totalMs) * 100);

  return (
    <div className="exec-story">
      {/* First-class KPI strip */}
      <div className="exec-kpi-strip">
        <div className="exec-kpi">
          <span className="exec-kpi-label">Duration</span>
          <strong className="exec-kpi-val">{fmtDur(trace.duration_ms)}</strong>
          <span className="exec-kpi-sub">
            LLM {modelPct}% · Tools {toolPct}%
          </span>
        </div>

        <div className="exec-kpi">
          <span className="exec-kpi-label">Cycles &amp; Tools</span>
          <strong className="exec-kpi-val">
            {analysis.totalCycles} cyc · {analysis.toolCount} tools
          </strong>
          <span className="exec-kpi-sub">
            {analysis.errorToolCount > 0
              ? `${analysis.errorToolCount} tool error(s)`
              : "All tools succeeded"}
          </span>
        </div>

        <div className="exec-kpi">
          <span className="exec-kpi-label">Tokens</span>
          <strong className="exec-kpi-val">
            {fmtTokens(analysis.inputTokens)} in · {fmtTokens(analysis.outputTokens)} out
          </strong>
          <span className="exec-kpi-sub">
            {analysis.cachePct !== null
              ? `Cache hit: ${fmtTokens(analysis.cacheRead)} (${analysis.cachePct}%)`
              : "No cache metrics"}
          </span>
        </div>

        {analysis.retrieval && (
          <div className="exec-kpi">
            <span className="exec-kpi-label">Hybrid RAG</span>
            <strong className="exec-kpi-val">
              {analysis.retrieval.call_count ?? 0} calls
            </strong>
            <span className="exec-kpi-sub">
              avg {fmtDur(analysis.retrieval.avg_total_ms)} · max{" "}
              {fmtDur(analysis.retrieval.max_total_ms)}
            </span>
          </div>
        )}
      </div>

      {/* Horizontal Gantt Waterfall */}
      {analysis.spans.length > 0 && (
        <div className="exec-waterfall-card">
          <div className="exec-section-head">
            <strong>Execution Waterfall</strong>
            <span className="muted-sm">
              0.0s → {(analysis.totalMs / 1000).toFixed(1)}s ({analysis.spans.length} spans)
            </span>
          </div>
          <div className="exec-waterfall-rows">
            {analysis.spans.map((span) => {
              const leftPct = Math.max(0, Math.min(98, (span.startMs / analysis.totalMs) * 100));
              const widthPct = Math.max(
                1.5,
                Math.min(100 - leftPct, (span.durationMs / analysis.totalMs) * 100)
              );
              return (
                <div key={span.id} className="exec-wf-row">
                  <div className="exec-wf-meta">
                    <span className={`exec-wf-dot ${span.kind}`} />
                    <span className="exec-wf-label" title={span.sublabel ? `${span.label} — ${span.sublabel}` : span.label}>
                      {span.label}
                    </span>
                    {span.sublabel && (
                      <span className="exec-wf-sub" title={span.sublabel}>
                        {span.sublabel}
                      </span>
                    )}
                  </div>
                  <div className="exec-wf-track">
                    <div
                      className={`exec-wf-bar ${span.kind}`}
                      style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      title={`+${fmtDur(span.startMs)} → +${fmtDur(span.endMs)} (${fmtDur(span.durationMs)})`}
                    />
                  </div>
                  <span className="exec-wf-dur">{fmtDur(span.durationMs)}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Cycle-by-Cycle Execution Story */}
      <div className="exec-cycles-wrap">
        <div className="exec-section-head">
          <strong>Agent Execution Story</strong>
          <span className="muted-sm">
            Step-by-step reasoning, tool calls, arguments &amp; outcomes
          </span>
        </div>

        {analysis.cycles.length === 0 ? (
          <p className="muted-sm">
            No model cycles or tool calls were recorded for this trace (for example, a direct
            gatekeeper rejection or lightweight worker run).
          </p>
        ) : (
          <div className="exec-cycles-list">
            {analysis.cycles.map((cyc) => (
              <div key={cyc.cycle} className="exec-cycle-card">
                <div className="exec-cycle-head">
                  <span className="exec-cycle-badge">
                    {cyc.cycle === 0 ? "Pre-Loop · Decision 1" : `Cycle ${cyc.cycle}`}
                  </span>
                  {cyc.startMs !== null && (
                    <span className="muted-sm">
                      +{(cyc.startMs / 1000).toFixed(1)}s
                      {cyc.durationMs !== null ? ` · ${fmtDur(cyc.durationMs)}` : ""}
                    </span>
                  )}
                  {cyc.projectedInputTokens !== null && (
                    <span className="topic-tag">
                      ~{fmtTokens(cyc.projectedInputTokens)} ctx tok
                    </span>
                  )}
                  {cyc.stopReason && <span className="topic-tag">stop: {cyc.stopReason}</span>}
                </div>

                {cyc.thinking.map((step, sIdx) => (
                  <div key={`${step.step}-${sIdx}`} className="exec-cycle-thinking">
                    {step.text ? (
                      <div className="exec-thinking-prose">{step.text}</div>
                    ) : step.redacted ? (
                      <p className="muted-sm">(Redacted provider reasoning block)</p>
                    ) : null}
                  </div>
                ))}

                {cyc.tools.length > 0 && (
                  <div className="exec-tools-list">
                    {cyc.tools.map((tool) => {
                      const argEntries = tool.input ? Object.entries(tool.input) : [];
                      return (
                        <div
                          key={tool.id}
                          className={`exec-tool-card ${tool.status === "error" ? "is-error" : ""}`}
                        >
                          <div className="exec-tool-head">
                            <code className="exec-tool-name">{tool.toolName}</code>
                            <span
                              className={`verify-pill ${
                                tool.status === "error" ? "bad" : "ok"
                              }`}
                            >
                              {tool.status}
                            </span>
                            {tool.durationMs !== null && (
                              <span className="muted-sm">{fmtDur(tool.durationMs)}</span>
                            )}
                          </div>

                          {argEntries.length > 0 && (
                            <div className="exec-tool-args">
                              {argEntries.map(([k, v]) => (
                                <div key={k} className="exec-tool-arg-row">
                                  <span className="exec-tool-arg-key">{k}</span>
                                  <code className="exec-tool-arg-val">
                                    {typeof v === "string" ? v : JSON.stringify(v)}
                                  </code>
                                </div>
                              ))}
                            </div>
                          )}

                          {tool.resultPreview && (
                            <div className="exec-tool-result">
                              <span className="exec-tool-result-label">Result:</span>{" "}
                              <span>{tool.resultPreview}</span>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

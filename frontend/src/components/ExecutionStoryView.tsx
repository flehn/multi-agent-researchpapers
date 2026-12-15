import { useMemo } from "react";
import {
  ExecutionTraceRecord,
  LoopEvent,
  RuntimeConfigMap,
  TraceThinkingStep,
} from "../lib/api";

interface Props {
  trace: ExecutionTraceRecord;
  runtimeConfig?: RuntimeConfigMap | null;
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

interface RetrievalCallTelemetry {
  backend?: string;
  mode?: string;
  total_ms?: number;
  embed_ms?: number;
  dense_ms?: number;
  sparse_ms?: number;
  fuse_ms?: number;
  rerank_ms?: number;
  embed_cache_hit?: boolean;
  rerank_skipped?: boolean;
  rerank_skip_reason?: string;
  rerank_provider?: string;
  rerank_model?: string;
  rerank_active_model?: string;
  rerank_fallback_used?: boolean;
  rerank_fallback_reason?: string;
  candidate_count?: number;
  result_count?: number;
}

interface RetrievalMetricsSummary {
  backend?: string;
  call_count?: number;
  avg_total_ms?: number;
  max_total_ms?: number;
  embed_cache_hits?: number;
  reranker_provider?: string;
  reranker_model_id?: string;
  reranker_fallback_used?: boolean;
  calls?: RetrievalCallTelemetry[];
}

/**
 * Merges overlapping [start, end] intervals and returns total union duration.
 * Prevents parallel tool calls from summing beyond 100% of wall-clock trace duration.
 */
function mergeIntervalsTotalMs(
  intervals: Array<[number, number]>,
  clampMaxMs: number
): number {
  const valid: Array<[number, number]> = [];
  for (const [rawStart, rawEnd] of intervals) {
    const s = Math.max(0, Math.min(clampMaxMs, rawStart));
    const e = Math.max(s, Math.min(clampMaxMs, rawEnd));
    if (e > s) valid.push([s, e]);
  }
  if (valid.length === 0) return 0;
  valid.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let total = 0;
  let [curStart, curEnd] = valid[0];
  for (let i = 1; i < valid.length; i += 1) {
    const [nextStart, nextEnd] = valid[i];
    if (nextStart <= curEnd) {
      curEnd = Math.max(curEnd, nextEnd);
    } else {
      total += curEnd - curStart;
      curStart = nextStart;
      curEnd = nextEnd;
    }
  }
  total += curEnd - curStart;
  return total;
}

export function getRetrievalSloThresholdMs(backend: string | undefined): {
  thresholdMs: number;
  label: string;
} {
  const b = (backend || "dynamodb").toLowerCase();
  if (b.includes("opensearch") || b.includes("qdrant")) {
    return { thresholdMs: 100, label: "100ms" };
  }
  return { thresholdMs: 1500, label: "1.5s" };
}

export function resolveRuntimeConfigField(
  runtimeConfig: RuntimeConfigMap | null | undefined,
  keys: string[]
): string {
  if (!runtimeConfig) return "";
  const sections = [
    runtimeConfig.storage_and_sessions,
    runtimeConfig.aws_infrastructure,
    runtimeConfig.retrieval,
    runtimeConfig.search_and_retrieval,
    runtimeConfig.model_and_agent,
  ];
  for (const section of sections) {
    if (!section || typeof section !== "object") continue;
    for (const key of keys) {
      const val = section[key];
      if (val !== undefined && val !== null && String(val).trim() !== "") {
        return String(val).trim();
      }
    }
  }
  return "";
}

export function describeRerankerStatus(
  retrieval: RetrievalMetricsSummary | null | undefined,
  runtimeConfig?: RuntimeConfigMap | null
): { label: string; tone: "ok" | "warn" | "neutral"; detail: string } {
  const calls = Array.isArray(retrieval?.calls) ? retrieval.calls : [];

  const anyFallback =
    Boolean(retrieval?.reranker_fallback_used) ||
    calls.some(
      (c) =>
        Boolean(c.rerank_fallback_used) ||
        Boolean(c.rerank_fallback_reason) ||
        (c.rerank_active_model || c.rerank_model || "").toLowerCase().includes("embedding") ||
        (c.rerank_active_model || c.rerank_model || "").toLowerCase().includes("gemma")
    );
  const allSkipped = calls.length > 0 && calls.every((c) => Boolean(c.rerank_skipped));

  const activeModel =
    calls.find((c) => c.rerank_active_model)?.rerank_active_model ||
    calls.find((c) => c.rerank_model)?.rerank_model ||
    retrieval?.reranker_model_id ||
    resolveRuntimeConfigField(runtimeConfig, ["reranker_model_id", "reranker_model"]);
  const fallbackModel =
    resolveRuntimeConfigField(runtimeConfig, ["reranker_fallback_embed_model"]) ||
    "google/gemini-embedding-2";
  const provider =
    calls.find((c) => c.rerank_provider)?.rerank_provider ||
    retrieval?.reranker_provider ||
    resolveRuntimeConfigField(runtimeConfig, ["reranker_provider"]);

  if (anyFallback) {
    const reason = calls.find((c) => c.rerank_fallback_reason)?.rerank_fallback_reason;
    const isGemma = `${activeModel} ${fallbackModel}`.toLowerCase().includes("gemma");
    return {
      label: isGemma ? "Gemma fallback" : "Gemma/Gemini fallback",
      tone: "warn",
      detail: reason ? `Fallback active (${reason})` : `Embedding fallback (${fallbackModel})`,
    };
  }
  if (allSkipped) {
    const skipReason = calls[0]?.rerank_skip_reason || "margin";
    return {
      label: `Rerank skipped (${skipReason})`,
      tone: "neutral",
      detail: "RRF margin exceeded threshold; cross-encoder skipped to save latency",
    };
  }
  if (
    activeModel.toLowerCase().includes("cohere.rerank") ||
    provider.toLowerCase() === "bedrock"
  ) {
    return {
      label: "Cohere v3.5",
      tone: "ok",
      detail: activeModel || "cohere.rerank-v3-5:0 (Amazon Bedrock)",
    };
  }
  if (provider.toLowerCase() === "none") {
    return {
      label: "RRF only",
      tone: "neutral",
      detail: "Reranker disabled",
    };
  }
  if (activeModel) {
    return {
      label: activeModel.split("/").pop() || activeModel,
      tone: "ok",
      detail: `${provider || "reranker"}: ${activeModel}`,
    };
  }
  return {
    label: "Cohere v3.5",
    tone: "ok",
    detail: "Default Bedrock Cohere Rerank v3.5 + Gemma/Gemini fallback",
  };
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
  const usage = (metrics?.accumulated_usage ?? metrics?.usage ?? {}) as Record<string, unknown>;
  const inputTokens =
    typeof usage.inputTokens === "number"
      ? usage.inputTokens
      : typeof usage.input_tokens === "number"
        ? usage.input_tokens
        : null;
  const outputTokens =
    typeof usage.outputTokens === "number"
      ? usage.outputTokens
      : typeof usage.output_tokens === "number"
        ? usage.output_tokens
        : null;
  const totalTokens =
    typeof usage.totalTokens === "number"
      ? usage.totalTokens
      : typeof usage.total_tokens === "number"
        ? usage.total_tokens
        : inputTokens !== null && outputTokens !== null
          ? inputTokens + outputTokens
          : null;
  const cacheRead =
    typeof usage.cacheReadInputTokens === "number"
      ? usage.cacheReadInputTokens
      : typeof usage.cache_read_input_tokens === "number"
        ? usage.cache_read_input_tokens
        : null;
  const totalCycles = typeof metrics?.total_cycles === "number" ? metrics.total_cycles : null;
  const retrieval = (metrics?.retrieval ?? null) as RetrievalMetricsSummary | null;
  const toolUsage = (metrics?.tool_usage ?? {}) as Record<
    string,
    {
      tool_info?: { tool_use_id?: string; name?: string; input_params?: Record<string, unknown> };
      execution_stats?: { call_count?: number; error_count?: number; total_time?: number };
    }
  >;
  return { inputTokens, outputTokens, totalTokens, cacheRead, totalCycles, retrieval, toolUsage };
}

interface LinkedPaperRef {
  paper_id: string;
  title: string;
  citation: string;
}

interface CombinedFactTraceSummary {
  fact_id: string;
  fact_status: string;
  version: number;
  claim_text: string;
  revision_note?: string;
  verification_status: string;
  verification_probability: number;
  supporting_papers: LinkedPaperRef[];
  added_other_papers: LinkedPaperRef[];
  contradicting_paper_ids: string[];
  superseded_fact_ids: string[];
}

interface FactExtractionTraceItem {
  id: string;
  paperId: string;
  title: string;
  factsCreated: number;
  factsVerified: number;
  factsRejected: number;
  latencyMs: number;
  factsPreview: Array<{
    fact_id: string;
    claim_text: string;
    verification_status: string;
    verification_probability: number;
  }>;
}

interface CrossPaperSynthesisTraceItem {
  id: string;
  paperId: string;
  title: string;
  retrievedCandidateCount: number;
  otherPapersConsidered: LinkedPaperRef[];
  combinedFactsCreated: number;
  combinedFacts: CombinedFactTraceSummary[];
  supersededFactIds: string[];
  latencyMs: number;
}

interface CrossPaperScheduledItem {
  id: string;
  paperId: string;
  title: string;
  mode: string;
  trigger: string;
}

interface ReferenceCrawlTraceItem {
  id: string;
  seedPaperId: string;
  seedPaperTitle: string;
  depth: number;
  discoveredCount: number;
  discoveredPapers: Array<{
    title: string;
    url: string;
    doi: string;
    arxiv_id: string;
  }>;
  latencyMs: number;
}

export function ExecutionStoryView({ trace, runtimeConfig }: Props) {
  const analysis = useMemo(() => {
    const events: LoopEvent[] = trace.events ?? [];
    const thinkingSteps: TraceThinkingStep[] = trace.thinking_steps ?? [];
    const {
      inputTokens,
      outputTokens,
      totalTokens,
      cacheRead,
      totalCycles,
      retrieval,
      toolUsage,
    } = extractMetricsUsage(trace.metrics);

    const totalMs = Math.max(1, trace.duration_ms || 1);
    const spans: WaterfallSpan[] = [];
    const cyclesMap = new Map<number, CycleGroup>();
    const factExtractions: FactExtractionTraceItem[] = [];
    const crossPaperSyntheses: CrossPaperSynthesisTraceItem[] = [];
    const crossPaperScheduled: CrossPaperScheduledItem[] = [];
    const referenceCrawls: ReferenceCrawlTraceItem[] = [];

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

    const modelIntervals: Array<[number, number]> = [];
    const toolIntervals: Array<[number, number]> = [];
    const decisionIntervals: Array<[number, number]> = [];

    const pendingTools = new Map<string, ToolCallItem>();
    const orderedTools: ToolCallItem[] = [];

    for (let idx = 0; idx < events.length; idx += 1) {
      const ev = events[idx];
      const ts = Math.max(0, Number(ev.timestamp_ms) || 0);
      const d = ev.details ?? {};

      if (ev.event_name === "FactExtraction") {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 250;
        const startMs = Math.max(0, ts - latMs);
        const factsCreated = Number(d.facts_created ?? 0);
        const factsVerified = Number(d.facts_verified ?? 0);
        const factsRejected = Number(d.facts_rejected ?? 0);
        const title = String(d.title || d.paper_id || "Paper");
        const factsPreview = Array.isArray(d.facts_preview)
          ? (d.facts_preview as FactExtractionTraceItem["factsPreview"])
          : [];
        factExtractions.push({
          id: `fact-ext-${idx}`,
          paperId: String(d.paper_id || ""),
          title,
          factsCreated,
          factsVerified,
          factsRejected,
          latencyMs: latMs,
          factsPreview,
        });
        toolIntervals.push([startMs, ts]);
        spans.push({
          id: `fact-ext-span-${idx}`,
          label: "Fact Extraction",
          sublabel: `${factsCreated} facts (${factsVerified} verified) · ${title.slice(0, 36)}`,
          kind: "tool",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (ev.event_name === "CrossPaperFactSynthesis") {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 250;
        const startMs = Math.max(0, ts - latMs);
        const otherPapersConsidered = Array.isArray(d.other_papers_considered)
          ? (d.other_papers_considered as LinkedPaperRef[])
          : [];
        const combinedFacts = Array.isArray(d.combined_facts)
          ? (d.combined_facts as CombinedFactTraceSummary[])
          : [];
        const supersededFactIds = Array.isArray(d.superseded_fact_ids)
          ? (d.superseded_fact_ids as string[])
          : [];
        const combinedFactsCreated = Number(d.combined_facts_created ?? combinedFacts.length);
        crossPaperSyntheses.push({
          id: `fact-synth-${idx}`,
          paperId: String(d.paper_id || ""),
          title: String(d.title || d.paper_id || "Paper"),
          retrievedCandidateCount: Number(d.retrieved_candidate_count ?? 0),
          otherPapersConsidered,
          combinedFactsCreated,
          combinedFacts,
          supersededFactIds,
          latencyMs: latMs,
        });
        toolIntervals.push([startMs, ts]);
        spans.push({
          id: `fact-synth-span-${idx}`,
          label: "Cross-Paper Synthesis",
          sublabel:
            combinedFactsCreated > 0
              ? `${combinedFactsCreated} combined · ${otherPapersConsidered.length} other paper(s) checked`
              : `${otherPapersConsidered.length} other paper(s) checked · no merge`,
          kind: "decision",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (ev.event_name === "CrossPaperSynthesisScheduled") {
        crossPaperScheduled.push({
          id: `fact-synth-sched-${idx}`,
          paperId: String(d.paper_id || ""),
          title: String(d.title || d.paper_id || "Paper"),
          mode: String(d.mode || "background"),
          trigger: String(d.trigger || "post_ingest"),
        });
        continue;
      }

      if (ev.event_name === "ReferenceCrawlDiscovered") {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 250;
        const startMs = Math.max(0, ts - latMs);
        const discoveredPapers = Array.isArray(d.discovered_papers)
          ? (d.discovered_papers as ReferenceCrawlTraceItem["discoveredPapers"])
          : [];
        const discoveredCount = Number(d.discovered_count ?? discoveredPapers.length);
        referenceCrawls.push({
          id: `ref-crawl-${idx}`,
          seedPaperId: String(d.seed_paper_id || ""),
          seedPaperTitle: String(d.seed_paper_title || d.seed_paper_id || "Paper"),
          depth: Number(d.depth ?? 0),
          discoveredCount,
          discoveredPapers,
          latencyMs: latMs,
        });
        toolIntervals.push([startMs, ts]);
        spans.push({
          id: `ref-crawl-span-${idx}`,
          label: "Reference Crawl",
          sublabel: `${discoveredCount} paper(s) discovered (depth ${Number(d.depth ?? 0)})`,
          kind: "tool",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (
        ev.agent_name === "decision_model" ||
        ev.event_name.startsWith("QueryRouter") ||
        ev.event_name.startsWith("IngestionGate") ||
        ev.event_name.startsWith("ClaimVerification") ||
        ev.event_name.startsWith("FactVerification")
      ) {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 200;
        const startMs = Math.max(0, ts - latMs);
        lastDecisionEndMs = Math.max(lastDecisionEndMs, ts);
        decisionIntervals.push([startMs, ts]);
        const route =
          d.route ||
          d.verdict ||
          (d.needs_rag === true ? "RAG: on" : d.needs_rag === false ? "RAG: off" : "");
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
        const startMs = grp.startMs ?? Math.max(0, ts - dur);
        grp.endMs = ts;
        grp.durationMs = dur;
        modelIntervals.push([startMs, Math.max(ts, startMs + dur)]);
        spans.push({
          id: `model-${c}-${idx}`,
          label: `Cycle ${c} · LLM`,
          sublabel: grp.projectedInputTokens ? `${fmtTokens(grp.projectedInputTokens)} in` : undefined,
          kind: "model",
          startMs,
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
        const spanStart = item.startMs;
        const spanEnd = Math.max(ts, spanStart + durMs);
        toolIntervals.push([spanStart, spanEnd]);
        const inlineArgs = summarizeInputInline(item.input);
        spans.push({
          id: `tool-${item.id}-${idx}`,
          label: item.toolName,
          sublabel: inlineArgs || undefined,
          kind: status === "error" ? "error" : "tool",
          startMs: spanStart,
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

    // Union overlapping intervals so parallel tools never exceed 100% of wall-clock time
    const totalModelMs = mergeIntervalsTotalMs(modelIntervals, totalMs);
    const totalToolMs = mergeIntervalsTotalMs(toolIntervals, totalMs);
    const activeUnionMs = mergeIntervalsTotalMs(
      [...modelIntervals, ...toolIntervals, ...decisionIntervals],
      totalMs
    );
    const setupOverheadMs = Math.max(0, totalMs - activeUnionMs);
    const cachePct =
      inputTokens && inputTokens > 0 && cacheRead !== null
        ? Math.round((cacheRead / inputTokens) * 100)
        : null;

    const retrievalBackend =
      retrieval?.backend ||
      retrieval?.calls?.[0]?.backend ||
      resolveRuntimeConfigField(runtimeConfig, ["search_engine_backend"]) ||
      "dynamodb";
    const retrievalSlo = getRetrievalSloThresholdMs(retrievalBackend);
    const rerankerStatus = describeRerankerStatus(retrieval, runtimeConfig);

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
      totalTokens,
      cacheRead,
      cachePct,
      retrieval,
      retrievalBackend,
      retrievalSlo,
      rerankerStatus,
      spans,
      cycles,
      factExtractions,
      crossPaperSyntheses,
      crossPaperScheduled,
      referenceCrawls,
    };
  }, [trace, runtimeConfig]);

  const modelPct = Math.min(100, Math.round((analysis.totalModelMs / analysis.totalMs) * 100));
  const toolPct = Math.min(100, Math.round((analysis.totalToolMs / analysis.totalMs) * 100));
  const overheadPct = Math.min(
    100,
    Math.round((analysis.setupOverheadMs / analysis.totalMs) * 100)
  );
  const retrievalMaxMs = analysis.retrieval?.max_total_ms ?? 0;
  const retrievalUnderSlo = retrievalMaxMs < analysis.retrievalSlo.thresholdMs;

  return (
    <div className="exec-story">
      {/* First-class KPI strip */}
      <div className="exec-kpi-strip">
        <div className="exec-kpi">
          <span className="exec-kpi-label">Duration</span>
          <strong className="exec-kpi-val">{fmtDur(trace.duration_ms)}</strong>
          <span className="exec-kpi-sub">
            LLM {modelPct}% · Tools {toolPct}%
            {overheadPct >= 5 ? ` · Overhead ${overheadPct}%` : ""}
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
              : analysis.totalTokens !== null
                ? `${fmtTokens(analysis.totalTokens)} total tokens`
                : "No token metrics reported"}
          </span>
        </div>

        {analysis.retrieval && (
          <div className="exec-kpi">
            <span className="exec-kpi-label">
              Hybrid RAG ({analysis.retrievalBackend})
            </span>
            <strong className="exec-kpi-val">
              {analysis.retrieval.call_count ?? 0} calls{" "}
              <span
                className={`verify-pill ${retrievalUnderSlo ? "ok" : "warn"}`}
                style={{ fontSize: "0.66rem", verticalAlign: "middle" }}
                title={`SLO target for ${analysis.retrievalBackend}: < ${analysis.retrievalSlo.label}`}
              >
                max {fmtDur(retrievalMaxMs)}
              </span>
            </strong>
            <span className="exec-kpi-sub" title={analysis.rerankerStatus.detail}>
              avg {fmtDur(analysis.retrieval.avg_total_ms)} · Rerank:{" "}
              <strong>{analysis.rerankerStatus.label}</strong>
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

      {/* Background Cross-Paper Check Handoff */}
      {analysis.crossPaperScheduled.length > 0 && (
        <div className="exec-cycles-wrap">
          <div className="exec-section-head">
            <strong>Cross-Paper Check (Background)</strong>
            <span className="muted-sm">
              Dispatched asynchronously without blocking the user request — inspect{" "}
              <code>cross_paper_synthesis</code> traces for results
            </span>
          </div>
          <div className="exec-cycles-list">
            {analysis.crossPaperScheduled.map((item) => (
              <div key={item.id} className="exec-cycle-card">
                <div className="exec-cycle-head">
                  <span className="exec-cycle-badge">Cross-Paper Check</span>
                  <strong>{item.title}</strong>
                  <span className="verify-pill ok">
                    {item.mode === "sqs"
                      ? "Queued in background (SQS worker)"
                      : "Running in background (async)"}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Cross-Paper Fact Synthesis & Automatic Paper Linking */}
      {analysis.crossPaperSyntheses.length > 0 && (
        <div className="exec-cycles-wrap">
          <div className="exec-section-head">
            <strong>Cross-Paper Fact Synthesis</strong>
            <span className="muted-sm">
              Other papers automatically retrieved, checked, and combined
            </span>
          </div>
          <div className="exec-cycles-list">
            {analysis.crossPaperSyntheses.map((item) => (
              <div key={item.id} className="exec-cycle-card">
                <div className="exec-cycle-head">
                  <span className="exec-cycle-badge">Cross-Paper Check</span>
                  <strong>{item.title}</strong>
                  <span className="muted-sm">
                    {fmtDur(item.latencyMs)} · {item.retrievedCandidateCount} retrieved hits
                  </span>
                  <span
                    className={`verify-pill ${item.combinedFactsCreated > 0 ? "ok" : ""}`}
                  >
                    {item.combinedFactsCreated > 0
                      ? `${item.combinedFactsCreated} combined fact${item.combinedFactsCreated === 1 ? "" : "s"}`
                      : "No merge needed"}
                  </span>
                </div>

                {item.otherPapersConsidered.length > 0 && (
                  <div className="exec-tool-result">
                    <span className="exec-tool-result-label">
                      Other papers retrieved ({item.otherPapersConsidered.length}):
                    </span>{" "}
                    <div className="exec-tool-args" style={{ marginTop: "0.35rem" }}>
                      {item.otherPapersConsidered.map((p) => (
                        <div key={p.paper_id} className="exec-tool-arg-row">
                          <span className="exec-tool-arg-key">{p.citation || p.paper_id}</span>
                          <code className="exec-tool-arg-val">
                            {p.title} ({p.paper_id})
                          </code>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {item.combinedFacts.length > 0 && (
                  <div className="exec-tools-list" style={{ marginTop: "0.5rem" }}>
                    {item.combinedFacts.map((cf) => (
                      <div key={cf.fact_id} className="exec-tool-card">
                        <div className="exec-tool-head">
                          <code className="exec-tool-name">
                            Combined Fact v{cf.version} ({cf.fact_status})
                          </code>
                          <span
                            className={`verify-pill ${
                              cf.verification_status === "verified" ? "ok" : "bad"
                            }`}
                          >
                            {cf.verification_status} ·{" "}
                            {Math.round((cf.verification_probability || 0) * 100)}%
                          </span>
                        </div>
                        <div className="exec-tool-result">
                          <span>{cf.claim_text}</span>
                        </div>
                        {cf.added_other_papers.length > 0 && (
                          <div className="exec-tool-args">
                            {cf.added_other_papers.map((other) => (
                              <div key={other.paper_id} className="exec-tool-arg-row">
                                <span className="exec-tool-arg-key">Auto-linked paper</span>
                                <code className="exec-tool-arg-val">
                                  {other.title} · {other.citation} ({other.paper_id})
                                </code>
                              </div>
                            ))}
                          </div>
                        )}
                        {cf.revision_note && (
                          <div className="exec-tool-result">
                            <span className="exec-tool-result-label">Why combined:</span>{" "}
                            <span>{cf.revision_note}</span>
                          </div>
                        )}
                        {cf.superseded_fact_ids.length > 0 && (
                          <div className="exec-tool-result">
                            <span className="exec-tool-result-label">Superseded facts:</span>{" "}
                            <code>{cf.superseded_fact_ids.join(", ")}</code>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Single-Paper Fact Extraction */}
      {analysis.factExtractions.length > 0 && (
        <div className="exec-cycles-wrap">
          <div className="exec-section-head">
            <strong>Fact Extraction</strong>
            <span className="muted-sm">
              Plain-English facts extracted and verified per paper
            </span>
          </div>
          <div className="exec-cycles-list">
            {analysis.factExtractions.map((fe) => (
              <div key={fe.id} className="exec-cycle-card">
                <div className="exec-cycle-head">
                  <span className="exec-cycle-badge">Fact Extractor</span>
                  <strong>{fe.title}</strong>
                  <span className="muted-sm">{fmtDur(fe.latencyMs)}</span>
                  <span className="verify-pill ok">
                    {fe.factsVerified}/{fe.factsCreated} verified
                  </span>
                  {fe.factsRejected > 0 && (
                    <span className="verify-pill bad">{fe.factsRejected} rejected</span>
                  )}
                </div>
                {fe.factsPreview.length > 0 && (
                  <div className="exec-tool-args">
                    {fe.factsPreview.map((fp) => (
                      <div key={fp.fact_id} className="exec-tool-arg-row">
                        <span className="exec-tool-arg-key">
                          {fp.verification_status} ({Math.round((fp.verification_probability || 0) * 100)}%)
                        </span>
                        <span className="exec-tool-arg-val">{fp.claim_text}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Auto-Discovered Reference Crawl Papers */}
      {analysis.referenceCrawls.length > 0 && (
        <div className="exec-cycles-wrap">
          <div className="exec-section-head">
            <strong>Auto-Discovered Papers (Reference Crawl)</strong>
            <span className="muted-sm">
              Cited papers automatically discovered and queued for ingestion
            </span>
          </div>
          <div className="exec-cycles-list">
            {analysis.referenceCrawls.map((rc) => (
              <div key={rc.id} className="exec-cycle-card">
                <div className="exec-cycle-head">
                  <span className="exec-cycle-badge">Depth {rc.depth}</span>
                  <strong>{rc.seedPaperTitle}</strong>
                  <span className="verify-pill ok">{rc.discoveredCount} discovered</span>
                  <span className="muted-sm">{fmtDur(rc.latencyMs)}</span>
                </div>
                {rc.discoveredPapers.length > 0 && (
                  <div className="exec-tool-args">
                    {rc.discoveredPapers.map((p, pIdx) => (
                      <div key={`${p.title}-${pIdx}`} className="exec-tool-arg-row">
                        <span className="exec-tool-arg-key">
                          {p.arxiv_id || p.doi || `#${pIdx + 1}`}
                        </span>
                        <code className="exec-tool-arg-val">
                          {p.title || p.url}
                          {p.url && p.title ? ` — ${p.url}` : ""}
                        </code>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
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

        {analysis.cycles.length === 0 &&
        analysis.factExtractions.length === 0 &&
        analysis.crossPaperSyntheses.length === 0 &&
        analysis.crossPaperScheduled.length === 0 &&
        analysis.referenceCrawls.length === 0 ? (
          <p className="muted-sm">
            No model cycles or tool calls were recorded for this trace (for example, a direct
            gatekeeper rejection or lightweight worker run).
          </p>
        ) : analysis.cycles.length === 0 ? (
          <p className="muted-sm">
            Completed directly via background pipeline stages shown above (no multi-turn chat loop).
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

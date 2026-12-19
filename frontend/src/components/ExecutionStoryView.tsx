import { useMemo } from "react";
import type {
  AgentDefinitionSpec,
  ExecutionTraceRecord,
  LoopEvent,
  RuntimeConfigMap,
  TraceThinkingStep,
} from "../lib/api";
import {
  describeStopReason,
  describeToolCall,
  describeTraceEvent,
  formatAgentLabel,
  formatDurationHuman,
  formatPct,
  formatTokensCompact,
  getActionMeta,
} from "../lib/observabilityDescriptions";
import { DecisionStepCard, extractDecisionSteps } from "./DecisionStepCard";

interface Props {
  trace: ExecutionTraceRecord;
  runtimeConfig?: RuntimeConfigMap | null;
  agentsById?: Map<string, AgentDefinitionSpec>;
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
  safetyStatus?: "safe" | "blocked" | "fallback";
  safetyLatencyMs?: number | null;
  safetyReason?: string;
}

interface CycleGroup {
  cycle: number;
  agentName: string;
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
  timestampMs: number;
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
  timestampMs: number;
  paperId: string;
  title: string;
  retrievedCandidateCount: number;
  otherPapersConsidered: LinkedPaperRef[];
  combinedFactsCreated: number;
  combinedFacts: CombinedFactTraceSummary[];
  supersededFactIds: string[];
  latencyMs: number;
}

interface ReferenceCrawlTraceItem {
  id: string;
  timestampMs: number;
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

interface HighlightEventItem {
  id: string;
  timestampMs: number;
  event: LoopEvent;
}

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
    return { thresholdMs: 100, label: "100 ms" };
  }
  return { thresholdMs: 1500, label: "1.5 s" };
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
      label: isGemma ? "Embedding fallback (Gemma)" : "Embedding fallback",
      tone: "warn",
      detail: reason
        ? `Primary reranker unavailable (${reason}); used embedding similarity instead.`
        : `Used fallback embedding ranking (${fallbackModel}).`,
    };
  }
  if (allSkipped) {
    const skipReason = calls[0]?.rerank_skip_reason || "confident match";
    return {
      label: "Fast path (skipped rerank)",
      tone: "neutral",
      detail: `Top search results were already clearly separated (${skipReason}), so reranking was skipped to save time.`,
    };
  }
  if (
    activeModel.toLowerCase().includes("cohere.rerank") ||
    provider.toLowerCase() === "bedrock"
  ) {
    return {
      label: "Cohere Rerank v3.5",
      tone: "ok",
      detail: activeModel || "cohere.rerank-v3-5:0 (Amazon Bedrock)",
    };
  }
  if (provider.toLowerCase() === "none") {
    return {
      label: "Hybrid rank only",
      tone: "neutral",
      detail: "Secondary reranker is disabled.",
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
    label: "Cohere Rerank v3.5",
    tone: "ok",
    detail: "Default Bedrock Cohere Rerank v3.5 with embedding fallback.",
  };
}

function summarizeInputInline(input: Record<string, unknown> | null | undefined): string {
  if (!input) return "";
  const priorityKeys = ["query", "paper_id", "url", "title", "pages", "mode", "name", "reason"];
  const keys = [
    ...priorityKeys.filter((k) => k in input),
    ...Object.keys(input).filter((k) => !priorityKeys.includes(k)),
  ];
  const parts: string[] = [];
  for (const k of keys.slice(0, 2)) {
    const raw = input[k];
    if (raw === undefined || raw === null || raw === "") continue;
    const str =
      typeof raw === "string"
        ? raw.length > 40
          ? `"${raw.slice(0, 40)}…"`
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

export function ExecutionStoryView({ trace, runtimeConfig, agentsById }: Props) {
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
    const referenceCrawls: ReferenceCrawlTraceItem[] = [];
    const highlightEvents: HighlightEventItem[] = [];

    const getCycle = (num: number, agentName = "paper_agent"): CycleGroup => {
      let grp = cyclesMap.get(num);
      if (!grp) {
        grp = {
          cycle: num,
          agentName,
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

    for (const step of thinkingSteps) {
      if (step.cycle > 0) {
        getCycle(step.cycle, step.agent_name).thinking.push(step);
      }
    }

    let currentCycle = 0;
    let firstModelStartMs: number | null = null;
    let lastDecisionEndMs = 0;
    let hasExplicitMcpConnect = false;

    const modelIntervals: Array<[number, number]> = [];
    const toolIntervals: Array<[number, number]> = [];
    const decisionIntervals: Array<[number, number]> = [];

    const pendingTools = new Map<string, ToolCallItem>();
    const orderedTools: ToolCallItem[] = [];
    let routineSafetyChecksPassed = 0;

    for (let idx = 0; idx < events.length; idx += 1) {
      const ev = events[idx];
      const ts = Math.max(0, Number(ev.timestamp_ms) || 0);
      const d = (ev.details ?? {}) as Record<string, unknown>;
      const name = ev.event_name || "";

      if (name === "McpToolsConnected") {
        hasExplicitMcpConnect = true;
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 500;
        const startMs = Math.max(0, ts - latMs);
        highlightEvents.push({ id: `hl-${idx}`, timestampMs: ts, event: ev });
        spans.push({
          id: `mcp-${idx}`,
          label: "Connected External Search",
          sublabel: typeof d.tool_count === "number" ? `${d.tool_count} tools` : undefined,
          kind: "setup",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (name === "FactExtraction") {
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
          timestampMs: ts,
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
          label: "Extracted Feed Facts",
          sublabel: `${factsVerified}/${factsCreated} verified · ${title.slice(0, 32)}`,
          kind: "tool",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (name === "CrossPaperFactSynthesis") {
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
          timestampMs: ts,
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
          label: "Compared Across Papers",
          sublabel:
            combinedFactsCreated > 0
              ? `${combinedFactsCreated} combined · ${otherPapersConsidered.length} related`
              : `${otherPapersConsidered.length} related checked`,
          kind: "decision",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (name === "ReferenceCrawlDiscovered") {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 250;
        const startMs = Math.max(0, ts - latMs);
        const discoveredPapers = Array.isArray(d.discovered_papers)
          ? (d.discovered_papers as ReferenceCrawlTraceItem["discoveredPapers"])
          : [];
        const discoveredCount = Number(d.discovered_count ?? discoveredPapers.length);
        referenceCrawls.push({
          id: `ref-crawl-${idx}`,
          timestampMs: ts,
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
          label: "Discovered Citations",
          sublabel: `${discoveredCount} found (depth ${Number(d.depth ?? 0)})`,
          kind: "tool",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (
        name === "CrossPaperSynthesisScheduled" ||
        name === "FactExtractionEnqueued" ||
        name === "FactExtractionSkipped" ||
        name === "CitationGrounding" ||
        name === "python_repl_blocked" ||
        name === "sandbox_output_file_skipped" ||
        name === "acquire_paper_error" ||
        name === "generate_image_failed" ||
        name === "generate_image_error" ||
        name === "generate_image_timeout_fallback"
      ) {
        highlightEvents.push({ id: `hl-${idx}`, timestampMs: ts, event: ev });
        continue;
      }

      // Attach routine safe ToolOutputSafetyChecked directly to the corresponding tool call so the story stays clean
      if (name === "ToolOutputSafetyChecked") {
        routineSafetyChecksPassed += 1;
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 0;
        if (latMs > 0) decisionIntervals.push([Math.max(0, ts - latMs), ts]);
        const srcName = String(d.source_name || "");
        const matchingTool = [...orderedTools]
          .reverse()
          .find((t) => t.toolName === srcName && !t.safetyStatus);
        if (matchingTool) {
          matchingTool.safetyStatus = "safe";
          matchingTool.safetyLatencyMs = latMs || null;
        }
        continue;
      }

      if (name === "ModelInputSafetyChecked") {
        routineSafetyChecksPassed += 1;
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 0;
        if (latMs > 0) decisionIntervals.push([Math.max(0, ts - latMs), ts]);
        continue;
      }

      if (
        name === "ToolOutputSafetyBlocked" ||
        name === "ToolOutputSafetyErrorBlocked" ||
        name === "ToolOutputSafetyFallback"
      ) {
        const srcName = String(d.source_name || "");
        const matchingTool = [...orderedTools]
          .reverse()
          .find((t) => t.toolName === srcName && !t.safetyStatus);
        if (matchingTool) {
          matchingTool.safetyStatus = name.includes("Fallback") ? "fallback" : "blocked";
          matchingTool.safetyReason = String(d.reason || d.error || "");
        }
        highlightEvents.push({ id: `hl-${idx}`, timestampMs: ts, event: ev });
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 150;
        spans.push({
          id: `safety-blk-${idx}`,
          label: `Safety Guard · ${srcName || "tool"}`,
          sublabel: name.includes("Fallback") ? "fallback" : "blocked",
          kind: "error",
          startMs: Math.max(0, ts - latMs),
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (
        name === "ModelInputSafetyBlocked" ||
        name === "ModelInputSafetyErrorBlocked" ||
        name === "ModelInputSafetyFallback"
      ) {
        highlightEvents.push({ id: `hl-${idx}`, timestampMs: ts, event: ev });
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 150;
        spans.push({
          id: `in-safety-blk-${idx}`,
          label: "Safety Guard · Model Input",
          sublabel: name.includes("Fallback") ? "fallback" : "blocked",
          kind: "error",
          startMs: Math.max(0, ts - latMs),
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (
        name.startsWith("QueryRouter") ||
        name.startsWith("IngestionGate") ||
        name.startsWith("ClaimVerification") ||
        name.startsWith("FactVerification")
      ) {
        const latMs = typeof d.latency_ms === "number" ? d.latency_ms : 200;
        const startMs = Math.max(0, ts - latMs);
        lastDecisionEndMs = Math.max(lastDecisionEndMs, ts);
        decisionIntervals.push([startMs, ts]);
        const desc = describeTraceEvent(ev);
        spans.push({
          id: `dec-${idx}`,
          label: desc.title,
          sublabel: desc.badgeLabel,
          kind: desc.tone === "bad" ? "error" : "decision",
          startMs,
          endMs: ts,
          durationMs: latMs,
        });
        continue;
      }

      if (name === "BeforeModelCallEvent") {
        const nextCyc = currentCycle + 1;
        const grp = getCycle(nextCyc, ev.agent_name);
        if (typeof d.projected_input_tokens === "number") {
          grp.projectedInputTokens = d.projected_input_tokens;
        }
        continue;
      }

      if (name === "InvokeModelStage.Start") {
        currentCycle += 1;
        if (firstModelStartMs === null) {
          firstModelStartMs = ts;
        }
        const grp = getCycle(currentCycle, ev.agent_name);
        grp.startMs = ts;
        if (typeof d.message_count === "number") grp.messageCount = d.message_count;
        if (typeof d.tool_count === "number") grp.toolCount = d.tool_count;
        continue;
      }

      if (name === "InvokeModelStage.End") {
        const c = Math.max(1, currentCycle);
        const grp = getCycle(c, ev.agent_name);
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
          label: `AI Turn ${c}`,
          sublabel: grp.projectedInputTokens
            ? `${formatTokensCompact(grp.projectedInputTokens)} tokens in`
            : undefined,
          kind: "model",
          startMs,
          endMs: ts,
          durationMs: dur,
        });
        continue;
      }

      if (name === "AfterModelCallEvent") {
        const c = Math.max(1, currentCycle);
        const grp = getCycle(c, ev.agent_name);
        if (typeof d.stop_reason === "string") grp.stopReason = d.stop_reason;
        continue;
      }

      if (name === "BeforeToolCallEvent") {
        const tName = String(d.tool_name || "tool");
        const tId = String(d.tool_use_id || `${tName}-${idx}`);
        const cyc =
          typeof d.cycle === "number" && d.cycle > 0 ? d.cycle : Math.max(1, currentCycle);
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
        getCycle(cyc, ev.agent_name).tools.push(item);
        continue;
      }

      if (name === "AfterToolCallEvent") {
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
          const cyc =
            typeof d.cycle === "number" && d.cycle > 0 ? d.cycle : Math.max(1, currentCycle);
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
          getCycle(cyc, ev.agent_name).tools.push(created);
          item = created;
        }
        const spanStart = item.startMs;
        const spanEnd = Math.max(ts, spanStart + durMs);
        toolIntervals.push([spanStart, spanEnd]);
        const friendlyTool = describeToolCall(item.toolName, item.input, item.resultPreview, status);
        const inlineArgs = summarizeInputInline(item.input);
        spans.push({
          id: `tool-${item.id}-${idx}`,
          label: friendlyTool.title,
          sublabel: inlineArgs || undefined,
          kind: status === "error" ? "error" : "tool",
          startMs: spanStart,
          endMs: ts,
          durationMs: durMs,
        });
      }
    }

    // Surface large startup / external-MCP gap before Turn 1 cleanly
    let startupGapMs = 0;
    if (firstModelStartMs !== null && !hasExplicitMcpConnect) {
      const gapStart = lastDecisionEndMs;
      const gapMs = firstModelStartMs - gapStart;
      if (gapMs >= 1500) {
        startupGapMs = gapMs;
        spans.push({
          id: "setup-gap",
          label: "Starting Tools & Context",
          sublabel: gapMs >= 4000 ? "MCP / runtime warmup" : undefined,
          kind: "setup",
          startMs: gapStart,
          endMs: firstModelStartMs,
          durationMs: gapMs,
        });
      }
    }

    spans.sort((a, b) => a.startMs - b.startMs);

    const cycles = Array.from(cyclesMap.values())
      .filter((c) => c.cycle > 0)
      .sort((a, b) => a.cycle - b.cycle);
    const errorToolCount = orderedTools.filter((t) => t.status === "error").length;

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

    // Extract high-level Decision steps (pre-flight & post-answer; routine safe tool checks are attached to tools)
    const allDecisionSteps = extractDecisionSteps(trace);
    const primaryDecisionSteps = allDecisionSteps.filter(
      (s) =>
        s.categoryKey === "IngestionGate" ||
        s.categoryKey === "QueryRouter" ||
        s.categoryKey === "ClaimVerification" ||
        s.categoryKey === "FactVerification"
    );

    const preLoopDecisions = primaryDecisionSteps.filter(
      (s) => s.categoryKey === "IngestionGate" || s.categoryKey === "QueryRouter"
    );
    const postLoopDecisions = primaryDecisionSteps.filter(
      (s) => s.categoryKey === "ClaimVerification" || s.categoryKey === "FactVerification"
    );

    return {
      totalMs,
      totalModelMs,
      totalToolMs,
      setupOverheadMs,
      startupGapMs,
      totalCycles: totalCycles ?? cycles.length,
      toolCount: orderedTools.length,
      errorToolCount,
      routineSafetyChecksPassed,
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
      preLoopDecisions,
      postLoopDecisions,
      factExtractions,
      crossPaperSyntheses,
      referenceCrawls,
      highlightEvents,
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
  const actionMeta = getActionMeta(trace.action);

  const hasAnyStorySteps =
    analysis.preLoopDecisions.length > 0 ||
    analysis.cycles.length > 0 ||
    analysis.postLoopDecisions.length > 0 ||
    analysis.factExtractions.length > 0 ||
    analysis.crossPaperSyntheses.length > 0 ||
    analysis.referenceCrawls.length > 0 ||
    analysis.highlightEvents.length > 0;

  return (
    <div className="exec-story">
      {/* Plain-English Run Summary KPIs */}
      <div className="exec-kpi-strip">
        <div
          className="exec-kpi"
          title="Total wall-clock time from start to finish, split across AI thinking, tools, and startup."
        >
          <span className="exec-kpi-label">Total Time</span>
          <strong className="exec-kpi-val">{formatDurationHuman(trace.duration_ms)}</strong>
          <span className="exec-kpi-sub">
            {analysis.totalCycles > 0 || analysis.toolCount > 0
              ? `AI ${modelPct}% · Tools ${toolPct}%${overheadPct >= 10 ? ` · Setup ${overheadPct}%` : ""}`
              : "Direct background run"}
          </span>
        </div>

        <div
          className="exec-kpi"
          title="How many thinking turns the AI took and how many tools (search, read PDF, etc.) it ran."
        >
          <span className="exec-kpi-label">AI Turns &amp; Tools</span>
          <strong className="exec-kpi-val">
            {analysis.totalCycles} {analysis.totalCycles === 1 ? "turn" : "turns"} ·{" "}
            {analysis.toolCount} {analysis.toolCount === 1 ? "tool" : "tools"}
          </strong>
          <span className="exec-kpi-sub">
            {analysis.errorToolCount > 0
              ? `${analysis.errorToolCount} tool error(s)`
              : analysis.routineSafetyChecksPassed > 0
                ? `${analysis.routineSafetyChecksPassed} safety check${analysis.routineSafetyChecksPassed === 1 ? "" : "s"} passed`
                : analysis.toolCount > 0
                  ? "All tools succeeded"
                  : "No tool loop needed"}
          </span>
        </div>

        <div
          className="exec-kpi"
          title="Tokens are pieces of text read (input) and written (output) by the AI model."
        >
          <span className="exec-kpi-label">Text Processed</span>
          <strong className="exec-kpi-val">
            {analysis.inputTokens !== null || analysis.outputTokens !== null
              ? `${formatTokensCompact(analysis.inputTokens)} in · ${formatTokensCompact(analysis.outputTokens)} out`
              : "—"}
          </strong>
          <span className="exec-kpi-sub">
            {analysis.cachePct !== null
              ? `Prompt cache reused ${analysis.cachePct}%`
              : analysis.totalTokens !== null
                ? `${formatTokensCompact(analysis.totalTokens)} total tokens`
                : "No token usage reported"}
          </span>
        </div>

        {analysis.retrieval && (
          <div
            className="exec-kpi"
            title={`Hybrid search across your library using ${analysis.retrievalBackend}. Target speed: under ${analysis.retrievalSlo.label}.`}
          >
            <span className="exec-kpi-label">Library Search</span>
            <strong className="exec-kpi-val">
              {analysis.retrieval.call_count ?? 0}{" "}
              {(analysis.retrieval.call_count ?? 0) === 1 ? "search" : "searches"}{" "}
              <span
                className={`verify-pill ${retrievalUnderSlo ? "ok" : "warn"}`}
                style={{ fontSize: "0.66rem", verticalAlign: "middle" }}
              >
                {formatDurationHuman(retrievalMaxMs)} max
              </span>
            </strong>
            <span className="exec-kpi-sub" title={analysis.rerankerStatus.detail}>
              {analysis.rerankerStatus.label}
            </span>
          </div>
        )}
      </div>

      {/* Collapsible Library Search Breakdown (only when retrieval calls exist) */}
      {analysis.retrieval &&
        Array.isArray(analysis.retrieval.calls) &&
        analysis.retrieval.calls.length > 0 && (
          <details className="obs-tech-drawer obs-retrieval-drawer">
            <summary>
              Library Search Details ({analysis.retrieval.calls.length} call
              {analysis.retrieval.calls.length === 1 ? "" : "s"} · avg{" "}
              {formatDurationHuman(analysis.retrieval.avg_total_ms)} · backend:{" "}
              {analysis.retrievalBackend})
            </summary>
            <div className="retrieval-calls-list" style={{ marginTop: "0.45rem" }}>
              {analysis.retrieval.calls.map((c, cIdx) => (
                <div key={cIdx} className="retrieval-call-row">
                  <span>
                    Search #{cIdx + 1} · <strong>{c.mode ?? "hybrid"}</strong>
                  </span>
                  <span>
                    Total <strong>{formatDurationHuman(c.total_ms ?? 0)}</strong> (embed{" "}
                    {Math.round(c.embed_ms ?? 0)}ms · vector {Math.round(c.dense_ms ?? 0)}ms ·
                    keyword {Math.round(c.sparse_ms ?? 0)}ms · rerank{" "}
                    {Math.round(c.rerank_ms ?? 0)}ms)
                  </span>
                  <span>
                    {c.result_count ?? 0} of {c.candidate_count ?? 0} passages kept
                    {c.embed_cache_hit ? " · cache hit" : ""}
                  </span>
                </div>
              ))}
            </div>
          </details>
        )}

      {/* Visual Execution Waterfall with Plain-English Legend */}
      {analysis.spans.length > 0 && (
        <div className="exec-waterfall-card">
          <div className="exec-section-head">
            <div>
              <strong>Where the Time Went</strong>
              <span className="muted-sm" style={{ marginLeft: "0.5rem" }}>
                0.0 s → {formatDurationHuman(analysis.totalMs)}
              </span>
            </div>
            <div className="obs-wf-legend">
              <span>
                <i className="exec-wf-dot decision" /> Safety &amp; Routing
              </span>
              <span>
                <i className="exec-wf-dot model" /> AI Thinking
              </span>
              <span>
                <i className="exec-wf-dot tool" /> Tools &amp; Work
              </span>
              <span>
                <i className="exec-wf-dot setup" /> Setup
              </span>
            </div>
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
                    <span
                      className="exec-wf-label"
                      title={span.sublabel ? `${span.label} — ${span.sublabel}` : span.label}
                    >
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
                      title={`Started at +${formatDurationHuman(span.startMs)}, lasted ${formatDurationHuman(span.durationMs)}`}
                    />
                  </div>
                  <span className="exec-wf-dur">{formatDurationHuman(span.durationMs)}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Unified Step-by-Step Story */}
      <div className="exec-cycles-wrap">
        <div className="exec-section-head">
          <div>
            <strong>What Happened Step by Step</strong>
            <span className="muted-sm" style={{ marginLeft: "0.5rem" }}>
              Every safety check, AI reasoning turn, and tool call in plain English
            </span>
          </div>
        </div>

        {!hasAnyStorySteps ? (
          <div className="obs-empty-card">
            <strong>Quick direct run — no multi-step AI loop was needed</strong>
            <p className="muted-sm">
              {trace.action === "extract_facts"
                ? `This "${actionMeta.label}" check finished in ${formatDurationHuman(trace.duration_ms)} without calling the AI model — usually because verified facts already existed for this paper.`
                : trace.status === "rejected"
                  ? "The request was stopped before the Main Agent ran (blocked by pre-flight safety or upload screening)."
                  : `Completed "${actionMeta.label}" directly in ${formatDurationHuman(trace.duration_ms)}. Check Technical Data or Server Logs if you need low-level details.`}
            </p>
          </div>
        ) : (
          <div className="obs-step-timeline">
            {/* 1. Pre-Loop Safety & Routing Checks */}
            {analysis.preLoopDecisions.map((step) => (
              <DecisionStepCard key={step.id} step={step} />
            ))}

            {/* Startup gap explainer if >1.5s and no explicit McpToolsConnected event */}
            {analysis.startupGapMs >= 1500 && (
              <div className="obs-step-card is-setup">
                <div className="obs-step-head">
                  <div className="obs-step-title-row">
                    <span className="obs-step-dot setup" />
                    <strong>Connected Tools &amp; Prepared Workspace</strong>
                  </div>
                  <div className="obs-step-meta">
                    <span className="verify-pill">Setup</span>
                    <span className="muted-sm">{formatDurationHuman(analysis.startupGapMs)}</span>
                  </div>
                </div>
                <p className="obs-step-desc">
                  Waited {formatDurationHuman(analysis.startupGapMs)} before Turn 1 while starting
                  external academic search servers (MCP) or loading session memory.
                </p>
              </div>
            )}

            {/* 2. Highlight System / Pipeline / Guard / Blocked Safety Events */}
            {analysis.highlightEvents.map((item) => {
              const desc = describeTraceEvent(item.event);
              const badgeTone =
                desc.tone === "ok"
                  ? "ok"
                  : desc.tone === "bad"
                    ? "bad"
                    : desc.tone === "warn"
                      ? "warn"
                      : "";
              return (
                <div
                  key={item.id}
                  className={`obs-step-card ${desc.tone === "bad" ? "is-error" : ""}`}
                >
                  <div className="obs-step-head">
                    <div className="obs-step-title-row">
                      <span
                        className={`obs-step-dot ${
                          desc.tone === "bad"
                            ? "error"
                            : desc.category === "safety"
                              ? "decision"
                              : desc.category === "system"
                                ? "setup"
                                : "tool"
                        }`}
                      />
                      <strong>{desc.title}</strong>
                    </div>
                    <div className="obs-step-meta">
                      <span className={`verify-pill ${badgeTone}`}>{desc.badgeLabel}</span>
                      <span className="muted-sm">+{formatDurationHuman(item.timestampMs)}</span>
                    </div>
                  </div>
                  <p className="obs-step-desc">{desc.summary}</p>
                  {Object.keys(item.event.details || {}).length > 0 && (
                    <details className="obs-tech-drawer">
                      <summary>
                        Technical details · <code>{item.event.event_name}</code>
                      </summary>
                      <pre className="event-details">
                        {JSON.stringify(item.event.details, null, 2)}
                      </pre>
                    </details>
                  )}
                </div>
              );
            })}

            {/* 3. AI Reasoning Turns & Tool Calls */}
            {analysis.cycles.map((cyc) => {
              const agentLabel = formatAgentLabel(cyc.agentName, agentsById);
              const stopPlain = describeStopReason(cyc.stopReason);
              const toolTitles = cyc.tools.map((t) => describeToolCall(t.toolName, t.input).title);
              const turnSummary =
                cyc.tools.length > 0
                  ? `${agentLabel} decided to run ${cyc.tools.length} tool${cyc.tools.length === 1 ? "" : "s"}: ${toolTitles.join(", ")}.`
                  : stopPlain
                    ? `${agentLabel} completed this turn (${stopPlain.toLowerCase()}).`
                    : `${agentLabel} processed the context and wrote a response.`;

              return (
                <div key={cyc.cycle} className="obs-step-card is-turn">
                  <div className="obs-step-head">
                    <div className="obs-step-title-row">
                      <span className="obs-step-dot model" />
                      <strong>AI Turn {cyc.cycle}</strong>
                      <span className="obs-micro-tag">{agentLabel}</span>
                    </div>
                    <div className="obs-step-meta">
                      {stopPlain && <span className="obs-micro-tag">{stopPlain}</span>}
                      {cyc.durationMs !== null && (
                        <span className="muted-sm">{formatDurationHuman(cyc.durationMs)}</span>
                      )}
                      {cyc.startMs !== null && (
                        <span className="muted-sm">at +{formatDurationHuman(cyc.startMs)}</span>
                      )}
                    </div>
                  </div>

                  <p className="obs-step-desc">{turnSummary}</p>

                  {cyc.thinking.map((step, sIdx) => (
                    <div key={`${step.step}-${sIdx}`} className="obs-thinking-callout">
                      <span className="obs-thinking-kicker">AI reasoning note</span>
                      {step.text ? (
                        <div className="exec-thinking-prose">{step.text}</div>
                      ) : step.redacted ? (
                        <p className="muted-sm" style={{ margin: 0 }}>
                          Reasoning summary was kept private by the AI provider.
                        </p>
                      ) : null}
                    </div>
                  ))}

                  {cyc.tools.length > 0 && (
                    <div className="obs-turn-tools">
                      {cyc.tools.map((tool) => {
                        const described = describeToolCall(
                          tool.toolName,
                          tool.input,
                          tool.resultPreview,
                          tool.status
                        );
                        const isErr = tool.status === "error";
                        return (
                          <div
                            key={tool.id}
                            className={`obs-tool-step ${isErr ? "is-error" : ""}`}
                          >
                            <div className="obs-step-head">
                              <div className="obs-step-title-row">
                                <span className={`obs-step-dot ${isErr ? "error" : "tool"}`} />
                                <strong>{described.title}</strong>
                              </div>
                              <div className="obs-step-meta">
                                {tool.safetyStatus === "safe" && (
                                  <span
                                    className="verify-pill ok"
                                    title="Tool output was checked by the Decision Model for prompt injection before the AI read it."
                                  >
                                    Screened safe
                                  </span>
                                )}
                                {tool.safetyStatus === "blocked" && (
                                  <span className="verify-pill bad">Output blocked</span>
                                )}
                                <span className={`verify-pill ${isErr ? "bad" : "ok"}`}>
                                  {isErr ? "Error" : "Succeeded"}
                                </span>
                                {tool.durationMs !== null && (
                                  <span className="muted-sm">
                                    {formatDurationHuman(tool.durationMs)}
                                  </span>
                                )}
                              </div>
                            </div>

                            <p className="obs-step-desc">{described.summary}</p>

                            {tool.safetyReason && (
                              <div className="decision-fallback-box">{tool.safetyReason}</div>
                            )}

                            <details className="obs-tech-drawer">
                              <summary>
                                Technical details · <code>{tool.toolName}</code>
                              </summary>
                              {tool.input && Object.keys(tool.input).length > 0 && (
                                <div className="obs-tech-block">
                                  <span className="muted-sm">Arguments sent to tool</span>
                                  <pre className="event-details">
                                    {JSON.stringify(tool.input, null, 2)}
                                  </pre>
                                </div>
                              )}
                              {tool.resultPreview && (
                                <div className="obs-tech-block">
                                  <span className="muted-sm">Result preview</span>
                                  <pre className="event-details">{tool.resultPreview}</pre>
                                </div>
                              )}
                            </details>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {cyc.projectedInputTokens !== null && (
                    <details className="obs-tech-drawer">
                      <summary>Turn {cyc.cycle} technical metrics</summary>
                      <div className="muted-sm" style={{ marginTop: "0.35rem" }}>
                        Estimated input tokens: {cyc.projectedInputTokens.toLocaleString()}
                        {cyc.messageCount !== null ? ` · Messages in context: ${cyc.messageCount}` : ""}
                        {cyc.toolCount !== null ? ` · Available tools: ${cyc.toolCount}` : ""}
                        {cyc.stopReason ? ` · Raw stop_reason: ${cyc.stopReason}` : ""}
                      </div>
                    </details>
                  )}
                </div>
              );
            })}

            {/* 4. Single-Paper Fact Extraction Results */}
            {analysis.factExtractions.map((fe) => (
              <div key={fe.id} className="obs-step-card">
                <div className="obs-step-head">
                  <div className="obs-step-title-row">
                    <span className="obs-step-dot tool" />
                    <strong>Extracted Feed Facts · {fe.title}</strong>
                  </div>
                  <div className="obs-step-meta">
                    <span className="verify-pill ok">
                      {fe.factsVerified}/{fe.factsCreated} verified
                    </span>
                    {fe.factsRejected > 0 && (
                      <span className="verify-pill bad">{fe.factsRejected} rejected</span>
                    )}
                    <span className="muted-sm">{formatDurationHuman(fe.latencyMs)}</span>
                  </div>
                </div>
                <p className="obs-step-desc">
                  Pulled {fe.factsCreated} key takeaway{fe.factsCreated === 1 ? "" : "s"} from this
                  paper and checked every claim against the source PDF.
                </p>
                {fe.factsPreview.length > 0 && (
                  <ul className="verification-list">
                    {fe.factsPreview.map((fp) => (
                      <li key={fp.fact_id} className="verification-item">
                        <span
                          className={`claim-score ${
                            fp.verification_status === "verified" ? "supported" : "unsupported"
                          }`}
                        >
                          {formatPct(fp.verification_probability)} {fp.verification_status}
                        </span>
                        <span>{fp.claim_text}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            ))}

            {/* 5. Cross-Paper Fact Synthesis Results */}
            {analysis.crossPaperSyntheses.map((item) => (
              <div key={item.id} className="obs-step-card">
                <div className="obs-step-head">
                  <div className="obs-step-title-row">
                    <span className="obs-step-dot decision" />
                    <strong>Compared Across Related Papers · {item.title}</strong>
                  </div>
                  <div className="obs-step-meta">
                    <span className={`verify-pill ${item.combinedFactsCreated > 0 ? "ok" : ""}`}>
                      {item.combinedFactsCreated > 0
                        ? `${item.combinedFactsCreated} combined`
                        : "No merge needed"}
                    </span>
                    <span className="muted-sm">{formatDurationHuman(item.latencyMs)}</span>
                  </div>
                </div>
                <p className="obs-step-desc">
                  Searched your library for studies related to "{item.title}", checked{" "}
                  {item.otherPapersConsidered.length} other paper
                  {item.otherPapersConsidered.length === 1 ? "" : "s"}, and{" "}
                  {item.combinedFactsCreated > 0
                    ? `synthesized ${item.combinedFactsCreated} multi-paper fact${item.combinedFactsCreated === 1 ? "" : "s"}.`
                    : "found no overlapping claims that needed merging."}
                </p>

                {item.combinedFacts.length > 0 && (
                  <div className="obs-turn-tools">
                    {item.combinedFacts.map((cf) => (
                      <div key={cf.fact_id} className="obs-tool-step">
                        <div className="obs-step-head">
                          <strong>
                            Combined Fact v{cf.version} ({cf.fact_status})
                          </strong>
                          <span
                            className={`verify-pill ${
                              cf.verification_status === "verified" ? "ok" : "bad"
                            }`}
                          >
                            {cf.verification_status} · {formatPct(cf.verification_probability)}
                          </span>
                        </div>
                        <p className="obs-step-desc">{cf.claim_text}</p>
                        {cf.revision_note && (
                          <div className="muted-sm">Why combined: {cf.revision_note}</div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {item.otherPapersConsidered.length > 0 && (
                  <details className="obs-tech-drawer">
                    <summary>
                      Related papers checked ({item.otherPapersConsidered.length})
                    </summary>
                    <ul className="verification-list" style={{ marginTop: "0.4rem" }}>
                      {item.otherPapersConsidered.map((p) => (
                        <li key={p.paper_id} className="muted-sm">
                          <strong>{p.title}</strong> {p.citation ? `(${p.citation})` : ""}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </div>
            ))}

            {/* 6. Auto-Discovered Reference Crawl Results */}
            {analysis.referenceCrawls.map((rc) => (
              <div key={rc.id} className="obs-step-card">
                <div className="obs-step-head">
                  <div className="obs-step-title-row">
                    <span className="obs-step-dot tool" />
                    <strong>Discovered Cited Papers · {rc.seedPaperTitle}</strong>
                  </div>
                  <div className="obs-step-meta">
                    <span className="verify-pill ok">{rc.discoveredCount} found</span>
                    <span className="obs-micro-tag">Depth {rc.depth}</span>
                    <span className="muted-sm">{formatDurationHuman(rc.latencyMs)}</span>
                  </div>
                </div>
                <p className="obs-step-desc">
                  Read the bibliography of "{rc.seedPaperTitle}" and queued {rc.discoveredCount}{" "}
                  cited open-access paper{rc.discoveredCount === 1 ? "" : "s"} for background
                  download.
                </p>
                {rc.discoveredPapers.length > 0 && (
                  <details className="obs-tech-drawer">
                    <summary>See {rc.discoveredPapers.length} discovered citations</summary>
                    <ul className="verification-list" style={{ marginTop: "0.4rem" }}>
                      {rc.discoveredPapers.map((p, pIdx) => (
                        <li key={`${p.title}-${pIdx}`} className="muted-sm">
                          <strong>{p.title || p.url}</strong>
                          {p.arxiv_id || p.doi ? ` (${p.arxiv_id || p.doi})` : ""}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </div>
            ))}

            {/* 7. Post-Answer Claim & Fact Verification Checks */}
            {analysis.postLoopDecisions.map((step) => (
              <DecisionStepCard key={step.id} step={step} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

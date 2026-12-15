import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ApiCallLog,
  ClaimVerificationSummary,
  ExecutionTraceRecord,
  LoopEvent,
  QueryRoutingDecision,
  RuntimeConfigMap,
  TraceTimelineResponse,
  clearApiCallLogs,
  getApiCallLogs,
  getRuntimeConfig,
  getTraceTimeline,
  listTraces,
  subscribeApiCallLogs,
} from "../lib/api";
import { getAuthConfig, isCognitoConfigured } from "../lib/auth";
import { ExecutionStoryView } from "./ExecutionStoryView";

interface Props {
  accessToken: string | null;
  cognitoReady: boolean;
}

interface IngestionGatePayload {
  verdict: string;
  is_research_paper_prob: number;
  is_research_paper_confidence: number;
  is_paywalled_prob: number;
  is_paywalled_confidence: number;
  prompt_injection_prob: number;
  prompt_injection_confidence: number;
  primary_field: string;
  reason: string;
  latency_ms: number;
  model_id: string;
}

interface TraceDecisionsPayload {
  ingestion_gate?: IngestionGatePayload;
  routing?: QueryRoutingDecision;
  claim_verification?: ClaimVerificationSummary;
}

interface DecisionStepRecord {
  id: string;
  traceId: string;
  traceAction: ExecutionTraceRecord["action"];
  traceStatus: ExecutionTraceRecord["status"];
  traceInput: string;
  startedAtMs: number;
  offsetMs: number;
  stepName: string;
  isFallback: boolean;
  latencyMs: number | null;
  details: Record<string, unknown>;
  structured?: {
    ingestionGate?: IngestionGatePayload;
    routing?: QueryRoutingDecision;
    claimVerification?: ClaimVerificationSummary;
  };
}

function formatTime(ms: number): string {
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function formatPct(prob: number | undefined): string {
  if (typeof prob !== "number" || Number.isNaN(prob)) return "—";
  return `${Math.round(prob * 100)}%`;
}

function formatSectionLabel(key: string): string {
  return key
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function getTraceDecisions(trace: ExecutionTraceRecord): TraceDecisionsPayload {
  const raw = (trace.metrics as { decisions?: TraceDecisionsPayload } | undefined)?.decisions;
  return raw && typeof raw === "object" ? raw : {};
}

function isDecisionEvent(ev: LoopEvent): boolean {
  return (
    ev.agent_name === "decision_model" ||
    ev.event_name.startsWith("IngestionGate") ||
    ev.event_name.startsWith("QueryRouter") ||
    ev.event_name.startsWith("ClaimVerification")
  );
}

function extractDecisionSteps(trace: ExecutionTraceRecord): DecisionStepRecord[] {
  const decisions = getTraceDecisions(trace);
  const events = (trace.events ?? []).filter(isDecisionEvent);
  const steps: DecisionStepRecord[] = [];

  events.forEach((ev, idx) => {
    const isFallback = ev.event_name.toLowerCase().includes("fallback");
    const details = ev.details || {};
    const latencyRaw = details.latency_ms;
    const latencyMs = typeof latencyRaw === "number" ? latencyRaw : null;

    const structured: DecisionStepRecord["structured"] = {};
    if (ev.event_name === "IngestionGate" && decisions.ingestion_gate) {
      structured.ingestionGate = decisions.ingestion_gate;
    } else if (ev.event_name === "QueryRouter" && decisions.routing) {
      structured.routing = decisions.routing;
    } else if (ev.event_name === "ClaimVerification" && decisions.claim_verification) {
      structured.claimVerification = decisions.claim_verification;
    }

    steps.push({
      id: `${trace.trace_id}-${ev.event_name}-${idx}`,
      traceId: trace.trace_id,
      traceAction: trace.action,
      traceStatus: trace.status,
      traceInput: trace.input_summary,
      startedAtMs: trace.started_at_ms + Math.round(ev.timestamp_ms),
      offsetMs: Math.round(ev.timestamp_ms),
      stepName: ev.event_name,
      isFallback,
      latencyMs,
      details,
      structured,
    });
  });

  // Also surface structured decisions if metrics had them without a matching event
  if (steps.length === 0) {
    if (decisions.ingestion_gate) {
      steps.push({
        id: `${trace.trace_id}-gate-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: 0,
        stepName: "IngestionGate",
        isFallback: false,
        latencyMs: decisions.ingestion_gate.latency_ms,
        details: decisions.ingestion_gate as unknown as Record<string, unknown>,
        structured: { ingestionGate: decisions.ingestion_gate },
      });
    }
    if (decisions.routing) {
      steps.push({
        id: `${trace.trace_id}-route-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: 0,
        stepName: "QueryRouter",
        isFallback: false,
        latencyMs: decisions.routing.latency_ms,
        details: decisions.routing as unknown as Record<string, unknown>,
        structured: { routing: decisions.routing },
      });
    }
    if (decisions.claim_verification) {
      steps.push({
        id: `${trace.trace_id}-verify-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: trace.duration_ms,
        stepName: "ClaimVerification",
        isFallback: false,
        latencyMs: decisions.claim_verification.latency_ms,
        details: decisions.claim_verification as unknown as Record<string, unknown>,
        structured: { claimVerification: decisions.claim_verification },
      });
    }
  }

  return steps;
}

function DecisionStepBody({ step }: { step: DecisionStepRecord }) {
  const gate = step.structured?.ingestionGate;
  const routing = step.structured?.routing;
  const verify = step.structured?.claimVerification;

  if (step.isFallback) {
    return (
      <div className="decision-fallback-box">
        <strong>Fail-open fallback:</strong>{" "}
        <code>{String(step.details.error ?? "Unknown error")}</code>
      </div>
    );
  }

  if (gate) {
    const verdictTone =
      gate.verdict === "allow" ? "ok" : gate.verdict === "escalate" ? "warn" : "bad";
    return (
      <div className="decision-card-body">
        <div className="decision-metrics-row">
          <span className={`verify-pill ${verdictTone}`}>verdict: {gate.verdict}</span>
          <span className="decision-pill">
            p(paper): {formatPct(gate.is_research_paper_prob)} (conf{" "}
            {formatPct(gate.is_research_paper_confidence)})
          </span>
          <span className="decision-pill">p(paywall): {formatPct(gate.is_paywalled_prob)}</span>
          <span className="decision-pill">
            p(injection): {formatPct(gate.prompt_injection_prob)}
          </span>
          <span className="decision-pill">field: {gate.primary_field}</span>
        </div>
        {gate.reason && <p className="decision-reason">{gate.reason}</p>}
      </div>
    );
  }

  if (routing) {
    const routeProbs = Object.entries(routing.route_probabilities ?? {}).sort(
      (a, b) => b[1] - a[1]
    );
    const paperScores = Object.entries(routing.paper_scores ?? {}).sort((a, b) => b[1] - a[1]);
    const selectedPaperIds = Array.isArray(routing.selected_paper_ids)
      ? routing.selected_paper_ids
      : [];
    const selectedSkills = Array.isArray(routing.selected_skills) ? routing.selected_skills : [];
    const skillScores = Object.entries(routing.skill_scores ?? {}).sort((a, b) => b[1] - a[1]);
    const routeLabel = (routing.route ?? "default").replace(/_/g, " ");
    return (
      <div className="decision-card-body">
        <div className="decision-metrics-row">
          {typeof routing.needs_rag === "boolean" && (
            <span className={`verify-pill ${routing.needs_rag ? "ok" : "warn"}`}>
              RAG: {routing.needs_rag ? "on" : "off"} ({formatPct(routing.needs_rag_prob)})
            </span>
          )}
          {routing.is_prompt_injection && (
            <span className="verify-pill bad">
              prompt injection ({formatPct(routing.prompt_injection_prob)})
            </span>
          )}
          {typeof routing.prompt_injection_prob === "number" && !routing.is_prompt_injection && (
            <span className="decision-pill">
              p(injection): {formatPct(routing.prompt_injection_prob)}
            </span>
          )}
          {routing.route && (
            <span className="decision-pill">
              route: {routeLabel} ({formatPct(routing.route_confidence)})
            </span>
          )}
          {routing.thinking_level && (
            <span className="decision-pill">thinking_level: {routing.thinking_level}</span>
          )}
          {selectedSkills.length > 0 && (
            <span className="decision-pill">skills: {selectedSkills.join(", ")}</span>
          )}
          {selectedPaperIds.length > 0 && (
            <span className="decision-pill">
              pre-selected papers: {selectedPaperIds.join(", ")}
            </span>
          )}
        </div>
        {(routeProbs.length > 0 || paperScores.length > 0 || skillScores.length > 0) && (
          <div className="decision-subgrid">
            {skillScores.length > 0 && (
              <div>
                <span className="muted-sm">Skill relevance scores</span>
                <div className="decision-prob-list">
                  {skillScores.map(([name, prob]) => (
                    <span
                      key={name}
                      className={`topic-tag ${
                        selectedSkills.includes(name) ? "selected-paper-score" : ""
                      }`}
                    >
                      {name}: {formatPct(prob)}
                    </span>
                  ))}
                </div>
              </div>
            )}
            {routeProbs.length > 0 && (
              <div>
                <span className="muted-sm">Route probabilities</span>
                <div className="decision-prob-list">
                  {routeProbs.map(([name, prob]) => (
                    <span key={name} className="topic-tag">
                      {name}: {formatPct(prob)}
                    </span>
                  ))}
                </div>
              </div>
            )}
            {paperScores.length > 0 && (
              <div>
                <span className="muted-sm">Paper relevance scores</span>
                <div className="decision-prob-list">
                  {paperScores.map(([pid, prob]) => (
                    <span
                      key={pid}
                      className={`topic-tag ${
                        selectedPaperIds.includes(pid) ? "selected-paper-score" : ""
                      }`}
                    >
                      {pid}: {formatPct(prob)}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    );
  }

  if (verify) {
    const verifyPaperIds = Array.isArray(verify.paper_ids) ? verify.paper_ids : [];
    const verifyClaims = Array.isArray(verify.claims) ? verify.claims : [];
    const verifyTone =
      verify.unsupported_count > 0 ? "bad" : verify.uncertain_count > 0 ? "warn" : "ok";
    return (
      <div className="decision-card-body">
        <div className="decision-metrics-row">
          <span className={`verify-pill ${verifyTone}`}>
            {verify.supported_count}/{verify.total_claims} supported (avg{" "}
            {formatPct(verify.avg_support_probability)})
          </span>
          {verify.uncertain_count > 0 && (
            <span className="verify-pill warn">{verify.uncertain_count} uncertain</span>
          )}
          {verify.unsupported_count > 0 && (
            <span className="verify-pill bad">{verify.unsupported_count} unsupported</span>
          )}
          <span className="decision-pill">
            verified PDFs: {verifyPaperIds.join(", ") || "—"}
          </span>
        </div>
        {verifyClaims.length > 0 && (
          <ul className="verification-list">
            {verifyClaims.map((c, idx) => (
              <li key={idx} className="verification-item">
                <span className={`claim-score ${c.verdict}`}>
                  {formatPct(c.supported_probability)} {c.verdict}
                </span>
                <span>{c.claim}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    );
  }

  return <pre className="event-details">{JSON.stringify(step.details, null, 2)}</pre>;
}

export function ObservabilityDashboard({ accessToken, cognitoReady }: Props) {
  const [subTab, setSubTab] = useState<"traces" | "decisions" | "api">("traces");
  const [traces, setTraces] = useState<ExecutionTraceRecord[]>([]);
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfigMap | null>(null);
  const [apiLogs, setApiLogs] = useState<ApiCallLog[]>(() => getApiCallLogs());
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [traceDetailTab, setTraceDetailTab] = useState<
    "story" | "timeline" | "context" | "raw"
  >("story");

  const [statusFilter, setStatusFilter] = useState<"all" | "ok" | "issues">("all");
  const [actionFilter, setActionFilter] = useState<string>("all");
  const [decisionStepFilter, setDecisionStepFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);

  useEffect(() => {
    return subscribeApiCallLogs(() => setApiLogs([...getApiCallLogs()]));
  }, []);

  const refreshTraces = useCallback(async () => {
    if (cognitoReady && !accessToken) return;
    setLoading(true);
    setFetchError(null);
    try {
      const [items, cfg] = await Promise.all([
        listTraces(accessToken, 50),
        getRuntimeConfig(accessToken).catch(() => null),
      ]);
      setTraces(items);
      if (cfg) setRuntimeConfig(cfg);
      setSelectedTraceId((prev) => prev ?? items[0]?.trace_id ?? null);
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : "Failed to load traces");
    } finally {
      setLoading(false);
    }
  }, [accessToken, cognitoReady]);

  useEffect(() => {
    void refreshTraces();
  }, [refreshTraces]);

  const combinedInfraConfig = useMemo<RuntimeConfigMap>(() => {
    const authCfg = getAuthConfig();
    const frontendSection: Record<string, unknown> = {
      frontend_origin: window.location.origin,
      api_base_url: import.meta.env.VITE_API_BASE_URL ?? "/api",
      cognito_configured: isCognitoConfigured(),
      cognito_region: authCfg.region,
      cognito_user_pool_id: authCfg.userPoolId || "(not set)",
      cognito_client_id: authCfg.clientId || "(not set)",
      cognito_domain: authCfg.domain || "(not set)",
    };
    return {
      ...(runtimeConfig ?? {}),
      frontend_and_cognito: frontendSection,
    };
  }, [runtimeConfig]);

  const summaryRegion = String(
    runtimeConfig?.aws_infrastructure?.aws_region ?? getAuthConfig().region ?? "unknown"
  );
  const summaryModel = String(
    runtimeConfig?.model_and_agent?.active_model_id ?? "loading..."
  );
  const summaryDecisionModel = String(
    runtimeConfig?.model_and_agent?.gemini_decision_model_id ?? "gemini-decision-1"
  );
  const summaryProvider = String(runtimeConfig?.model_and_agent?.model_provider ?? "—");
  const totalVarCount = Object.values(combinedInfraConfig).reduce(
    (acc, group) => acc + Object.keys(group ?? {}).length,
    0
  );

  const allDecisionSteps = useMemo(() => {
    const steps: DecisionStepRecord[] = [];
    for (const trace of traces) {
      steps.push(...extractDecisionSteps(trace));
    }
    return steps.sort((a, b) => b.startedAtMs - a.startedAtMs);
  }, [traces]);

  const [copiedPromptTraceId, setCopiedPromptTraceId] = useState<string | null>(null);

  const filteredTraces = useMemo(() => {
    const q = search.trim().toLowerCase();
    return traces.filter((t) => {
      if (statusFilter === "ok" && t.status !== "ok") return false;
      if (statusFilter === "issues" && t.status === "ok") return false;
      if (actionFilter !== "all" && t.action !== actionFilter) return false;
      if (q) {
        const skillsText = (t.loaded_skills ?? [])
          .map((s) => `${s.name} ${s.description} ${s.status}`)
          .join(" ");
        const thinkingText = (t.thinking_steps ?? []).map((s) => s.text).join(" ");
        const hay =
          `${t.trace_id} ${t.action} ${t.input_summary} ${t.output_summary} ${t.error ?? ""} ${t.system_prompt ?? ""} ${skillsText} ${thinkingText}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [traces, statusFilter, actionFilter, search]);

  const filteredDecisionSteps = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allDecisionSteps.filter((step) => {
      if (statusFilter === "ok" && step.isFallback) return false;
      if (statusFilter === "issues" && !step.isFallback && step.traceStatus === "ok") return false;
      if (decisionStepFilter !== "all" && !step.stepName.startsWith(decisionStepFilter)) {
        return false;
      }
      if (q) {
        const hay = `${step.stepName} ${step.traceId} ${step.traceAction} ${step.traceInput} ${JSON.stringify(step.details)}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [allDecisionSteps, statusFilter, decisionStepFilter, search]);

  const filteredApiLogs = useMemo(() => {
    const q = search.trim().toLowerCase();
    return apiLogs.filter((log) => {
      if (statusFilter === "ok" && !log.ok) return false;
      if (statusFilter === "issues" && log.ok) return false;
      if (q) {
        const hay = `${log.method} ${log.path} ${log.status} ${log.error ?? ""} ${log.requestPreview ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [apiLogs, statusFilter, search]);

  const selectedTrace = useMemo(
    () => filteredTraces.find((t) => t.trace_id === selectedTraceId) ?? filteredTraces[0] ?? null,
    [filteredTraces, selectedTraceId]
  );

  const [timeline, setTimeline] = useState<TraceTimelineResponse | null>(null);
  const [timelineLoading, setTimelineLoading] = useState(false);
  const [timelineError, setTimelineError] = useState<string | null>(null);
  const [includeCloudwatch, setIncludeCloudwatch] = useState(true);

  const loadTimeline = useCallback(
    async (traceId: string, withCloudwatch: boolean) => {
      if (cognitoReady && !accessToken) return;
      setTimelineLoading(true);
      setTimelineError(null);
      try {
        const res = await getTraceTimeline(accessToken, traceId, withCloudwatch);
        setTimeline(res);
      } catch (err) {
        setTimeline(null);
        setTimelineError(err instanceof Error ? err.message : "Failed to load timeline");
      } finally {
        setTimelineLoading(false);
      }
    },
    [accessToken, cognitoReady]
  );

  useEffect(() => {
    if (!selectedTrace?.trace_id) {
      setTimeline(null);
      setTimelineError(null);
      return;
    }
    void loadTimeline(selectedTrace.trace_id, includeCloudwatch);
  }, [selectedTrace?.trace_id, includeCloudwatch, loadTimeline]);

  const selectedTraceDecisionSteps = useMemo(
    () => (selectedTrace ? extractDecisionSteps(selectedTrace) : []),
    [selectedTrace]
  );

  const selectedTraceSkills = selectedTrace?.loaded_skills ?? [];
  const selectedTraceThinkingSteps = selectedTrace?.thinking_steps ?? [];
  const selectedTraceSystemPrompt = selectedTrace?.system_prompt ?? "";
  const selectedTraceNotebooks = Object.entries(selectedTrace?.notebooks ?? {});
  const selectedTraceSessionState = selectedTrace?.session_state ?? {};
  const selectedTraceSessionStateKeys = Object.keys(selectedTraceSessionState);
  const selectedTraceStash = Object.entries(selectedTrace?.stash ?? {});
  const activatedSkillsCount = selectedTraceSkills.filter((s) => s.status === "activated").length;

  async function handleCopySystemPrompt(traceId: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedPromptTraceId(traceId);
      window.setTimeout(() => {
        setCopiedPromptTraceId((curr) => (curr === traceId ? null : curr));
      }, 1800);
    } catch {
      // Clipboard may be unavailable in non-HTTPS contexts
    }
  }

  const errorTraceCount = traces.filter((t) => t.status !== "ok").length;
  const failedApiCount = apiLogs.filter((l) => !l.ok).length;
  const avgDuration =
    traces.length > 0
      ? Math.round(traces.reduce((acc, t) => acc + t.duration_ms, 0) / traces.length)
      : 0;
  const decisionLatencies = allDecisionSteps
    .map((s) => s.latencyMs)
    .filter((v): v is number => typeof v === "number");
  const avgDecisionLatency =
    decisionLatencies.length > 0
      ? Math.round(decisionLatencies.reduce((acc, v) => acc + v, 0) / decisionLatencies.length)
      : 0;

  return (
    <div className="obs-root">
      <div className="obs-kpis">
        <div className="kpi-card">
          <span className="kpi-label">Agent Traces</span>
          <strong className="kpi-value">{traces.length}</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Decision Model Steps</span>
          <strong className="kpi-value">
            {allDecisionSteps.length}
            {avgDecisionLatency > 0 && (
              <span className="kpi-sub"> · {avgDecisionLatency} ms avg</span>
            )}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Trace Errors / Rejected</span>
          <strong className={`kpi-value ${errorTraceCount > 0 ? "text-danger" : ""}`}>
            {errorTraceCount}
          </strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Avg Agent Latency</span>
          <strong className="kpi-value">{avgDuration} ms</strong>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Browser API Calls (Errors)</span>
          <strong className={`kpi-value ${failedApiCount > 0 ? "text-danger" : ""}`}>
            {apiLogs.length} ({failedApiCount})
          </strong>
        </div>
      </div>

      <details className="infra-config-panel">
        <summary className="infra-config-summary">
          <span className="infra-config-title">
            Infrastructure &amp; Runtime Variables ({totalVarCount})
          </span>
          <span className="infra-config-pills">
            <span className="layer-pill">Region: {summaryRegion}</span>
            <span className="layer-pill tool">Provider: {summaryProvider}</span>
            <span className="layer-pill middleware">Model: {summaryModel}</span>
            <span className="layer-pill decision">Decision: {summaryDecisionModel}</span>
          </span>
        </summary>
        <div className="infra-config-grid">
          {Object.entries(combinedInfraConfig).map(([sectionKey, entries]) => (
            <div key={sectionKey} className="infra-config-group">
              <h4>{formatSectionLabel(sectionKey)}</h4>
              <dl className="infra-kv-list">
                {Object.entries(entries).map(([k, v]) => (
                  <div key={k} className="infra-kv-row">
                    <dt>{k}</dt>
                    <dd>{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      </details>

      <div className="obs-toolbar">
        <div className="seg-group">
          <button
            type="button"
            className={subTab === "traces" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("traces")}
          >
            Agent Traces &amp; Events ({filteredTraces.length})
          </button>
          <button
            type="button"
            className={subTab === "decisions" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("decisions")}
          >
            Decision Model Steps ({filteredDecisionSteps.length})
          </button>
          <button
            type="button"
            className={subTab === "api" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("api")}
          >
            API Calls &amp; Errors ({filteredApiLogs.length})
          </button>
        </div>

        <div className="obs-filters">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as "all" | "ok" | "issues")}
          >
            <option value="all">All statuses</option>
            <option value="ok">OK only</option>
            <option value="issues">Errors / Rejected / Fallbacks</option>
          </select>

          {subTab === "traces" && (
            <select value={actionFilter} onChange={(e) => setActionFilter(e.target.value)}>
              <option value="all">All actions</option>
              <option value="ask">ask</option>
              <option value="ingest_link">ingest_link</option>
              <option value="ingest_upload">ingest_upload</option>
              <option value="backfill_facts">backfill_facts</option>
              <option value="crawl_references">crawl_references</option>
              <option value="generate_image">generate_image</option>
            </select>
          )}

          {subTab === "decisions" && (
            <select
              value={decisionStepFilter}
              onChange={(e) => setDecisionStepFilter(e.target.value)}
            >
              <option value="all">All decision steps</option>
              <option value="IngestionGate">IngestionGate</option>
              <option value="QueryRouter">QueryRouter</option>
              <option value="ClaimVerification">ClaimVerification</option>
            </select>
          )}

          <input
            type="search"
            placeholder="Search traces, prompts, skills, thoughts..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />

          {subTab !== "api" ? (
            <button
              type="button"
              className="btn secondary"
              disabled={loading}
              onClick={() => void refreshTraces()}
            >
              {loading ? "Refreshing..." : "Refresh"}
            </button>
          ) : (
            <button type="button" className="btn secondary" onClick={clearApiCallLogs}>
              Clear API Log
            </button>
          )}
        </div>
      </div>

      {fetchError && <div className="banner-error">{fetchError}</div>}

      {subTab === "traces" ? (
        <div className="obs-split">
          <div className="trace-list">
            {filteredTraces.length === 0 ? (
              <p className="muted">
                No traces recorded yet. Ingest a paper or ask a question, then click Refresh.
              </p>
            ) : (
              filteredTraces.map((trace) => {
                const dCount = extractDecisionSteps(trace).length;
                const thinkingCount = trace.thinking_steps?.length ?? 0;
                const skillCount = trace.loaded_skills?.length ?? 0;
                const notebookCount = Object.keys(trace.notebooks ?? {}).length;
                const stashCount = Object.keys(trace.stash ?? {}).length;
                const synthEvents = (trace.events ?? []).filter(
                  (e) => e.event_name === "CrossPaperFactSynthesis"
                );
                const combinedFactsCount = synthEvents.reduce(
                  (sum, e) => sum + Number((e.details as Record<string, unknown>)?.combined_facts_created ?? 0),
                  0
                );
                const crawlDiscoveredCount = (trace.events ?? [])
                  .filter((e) => e.event_name === "ReferenceCrawlDiscovered")
                  .reduce(
                    (sum, e) => sum + Number((e.details as Record<string, unknown>)?.discovered_count ?? 0),
                    0
                  );
                return (
                  <button
                    key={trace.trace_id}
                    type="button"
                    className={
                      selectedTrace?.trace_id === trace.trace_id
                        ? "trace-row active"
                        : "trace-row"
                    }
                    onClick={() => setSelectedTraceId(trace.trace_id)}
                  >
                    <div className="trace-row-top">
                      <span className={`status-pill ${trace.status}`}>{trace.status}</span>
                      <span className="action-tag">{trace.action}</span>
                      <span className="trace-row-badges">
                        {dCount > 0 && <span className="layer-pill decision">D1: {dCount}</span>}
                        {combinedFactsCount > 0 && (
                          <span className="layer-pill skill">
                            Combined: {combinedFactsCount}
                          </span>
                        )}
                        {crawlDiscoveredCount > 0 && (
                          <span className="layer-pill tool">
                            Refs: {crawlDiscoveredCount}
                          </span>
                        )}
                        {thinkingCount > 0 && (
                          <span className="layer-pill thinking">Think: {thinkingCount}</span>
                        )}
                        {skillCount > 0 && (
                          <span className="layer-pill skill">Skills: {skillCount}</span>
                        )}
                        {notebookCount > 0 && (
                          <span className="layer-pill tool">NB: {notebookCount}</span>
                        )}
                        {stashCount > 0 && (
                          <span className="layer-pill middleware">Stash: {stashCount}</span>
                        )}
                      </span>
                      <span className="muted-sm">{trace.duration_ms} ms</span>
                    </div>
                    <div className="trace-row-input">{trace.input_summary || "(empty input)"}</div>
                    <div className="trace-row-meta">
                      <span>{formatTime(trace.started_at_ms)}</span>
                      <span>{(trace.events ?? []).length} events</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>

          <div className="trace-detail">
            {!selectedTrace ? (
              <p className="muted">Select a trace on the left to inspect every agent event.</p>
            ) : (
              <>
                <div className="trace-detail-head">
                  <div>
                    <h3>
                      {selectedTrace.action} · <code>{selectedTrace.trace_id}</code>
                    </h3>
                    <p className="muted-sm">
                      Started {new Date(selectedTrace.started_at_ms).toLocaleString()} ·{" "}
                      {selectedTrace.duration_ms} ms · Session{" "}
                      <code>{selectedTrace.session_id || "—"}</code>
                    </p>
                  </div>
                  <span className={`status-pill ${selectedTrace.status}`}>
                    {selectedTrace.status}
                  </span>
                </div>

                {selectedTrace.error && (
                  <div className="error-box">
                    <strong>Error / Rejection Reason:</strong>
                    <pre>{selectedTrace.error}</pre>
                  </div>
                )}

                <div className="detail-grid">
                  <div>
                    <strong>Input</strong>
                    <pre className="code-block">{selectedTrace.input_summary || "—"}</pre>
                  </div>
                  <div>
                    <strong>Output</strong>
                    <pre className="code-block">{selectedTrace.output_summary || "—"}</pre>
                  </div>
                </div>

                <div className="trace-detail-tabs" role="tablist" aria-label="Trace inspection view">
                  <button
                    type="button"
                    className={traceDetailTab === "story" ? "seg-btn active" : "seg-btn"}
                    onClick={() => setTraceDetailTab("story")}
                  >
                    Execution Story
                  </button>
                  <button
                    type="button"
                    className={traceDetailTab === "timeline" ? "seg-btn active" : "seg-btn"}
                    onClick={() => setTraceDetailTab("timeline")}
                  >
                    Timeline &amp; Logs{timeline ? ` (${timeline.entries.length})` : ""}
                  </button>
                  <button
                    type="button"
                    className={traceDetailTab === "context" ? "seg-btn active" : "seg-btn"}
                    onClick={() => setTraceDetailTab("context")}
                  >
                    Context &amp; Skills ({selectedTraceSkills.length})
                  </button>
                  <button
                    type="button"
                    className={traceDetailTab === "raw" ? "seg-btn active" : "seg-btn"}
                    onClick={() => setTraceDetailTab("raw")}
                  >
                    Raw Events &amp; Metrics ({(selectedTrace.events ?? []).length})
                  </button>
                </div>

                {traceDetailTab === "story" && <ExecutionStoryView trace={selectedTrace} />}

                {/* End-to-End Timeline (Trace + CloudWatch Logs) */}
                {traceDetailTab === "timeline" && (
                <details className="detail-section trace-inspector-panel" open>
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      End-to-End Timeline (Trace + CloudWatch Logs)
                    </span>
                    <span className="trace-panel-meta">
                      {timelineLoading ? (
                        <span className="layer-pill">Loading…</span>
                      ) : timeline ? (
                        <>
                          <span className="layer-pill">{timeline.entries.length} events</span>
                          {timeline.cloudwatch_enabled ? (
                            <span className="layer-pill tool">
                              CloudWatch ({timeline.cloudwatch_log_groups.length})
                            </span>
                          ) : (
                            <span className="layer-pill">Trace only</span>
                          )}
                        </>
                      ) : null}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    <div className="trace-panel-actions">
                      <span className="muted-sm">
                        {timeline?.cloudwatch_enabled
                          ? `Merged with CloudWatch: ${timeline.cloudwatch_log_groups.join(", ")}`
                          : timeline?.cloudwatch_error
                            ? `CloudWatch unavailable (${timeline.cloudwatch_error})`
                            : "Unified chronological view of BFF ECS, Decision 1, AgentCore, and tool events"}
                      </span>
                      <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                        <label className="muted-sm" style={{ display: "inline-flex", gap: "0.3rem", alignItems: "center", cursor: "pointer" }}>
                          <input
                            type="checkbox"
                            checked={includeCloudwatch}
                            onChange={(e) => setIncludeCloudwatch(e.target.checked)}
                          />
                          Include CloudWatch
                        </label>
                        <button
                          type="button"
                          className="btn-ghost btn-sm"
                          disabled={timelineLoading}
                          onClick={() =>
                            void loadTimeline(selectedTrace.trace_id, includeCloudwatch)
                          }
                        >
                          {timelineLoading ? "Loading…" : "Refresh"}
                        </button>
                      </div>
                    </div>

                    {timelineError && (
                      <div className="error-box">
                        <strong>Timeline Error:</strong> {timelineError}
                      </div>
                    )}

                    {timeline && timeline.entries.length > 0 ? (
                      <div className="e2e-timeline-wrap">
                        <table className="e2e-timeline-table">
                          <thead>
                            <tr>
                              <th>Time (UTC)</th>
                              <th className="num">Offset</th>
                              <th>Source</th>
                              <th>Event</th>
                            </tr>
                          </thead>
                          <tbody>
                            {timeline.entries.map((entry, idx) => {
                              const offsetSec = entry.offset_ms / 1000;
                              const offsetLabel =
                                offsetSec === 0
                                  ? "0.0s"
                                  : `${offsetSec > 0 ? "+" : ""}${offsetSec.toFixed(1)}s`;
                              const sourceClass =
                                entry.source === "Decision 1"
                                  ? "decision"
                                  : entry.source === "Tool"
                                    ? "tool"
                                    : entry.source === "BFF ECS"
                                      ? "middleware"
                                      : "thinking";
                              return (
                                <tr
                                  key={`${entry.timestamp_ms}-${entry.source}-${idx}`}
                                  className={`e2e-row ${entry.level}`}
                                >
                                  <td>
                                    <code className="e2e-time-badge">{entry.time_utc}</code>
                                  </td>
                                  <td className="num">
                                    <code className="e2e-offset-badge">{offsetLabel}</code>
                                  </td>
                                  <td>
                                    <span className={`layer-pill ${sourceClass}`}>
                                      {entry.source}
                                    </span>
                                  </td>
                                  <td className="e2e-event-cell">
                                    <div className="e2e-event-text">{entry.event}</div>
                                    {entry.details && (
                                      <details className="e2e-event-details">
                                        <summary>Raw log / traceback</summary>
                                        <pre className="code-block">{entry.details}</pre>
                                      </details>
                                    )}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : !timelineLoading ? (
                      <p className="muted-sm">No timeline events available for this trace.</p>
                    ) : null}
                  </div>
                </details>
                )}

                {traceDetailTab === "context" && (
                <>
                {/* System Prompt */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={false}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">System Prompt</span>
                    <span className="trace-panel-meta">
                      {selectedTraceSystemPrompt ? (
                        <span className="layer-pill">
                          {selectedTraceSystemPrompt.length.toLocaleString()} chars
                        </span>
                      ) : (
                        <span className="muted-sm">not invoked</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedTraceSystemPrompt ? (
                      <>
                        <div className="trace-panel-actions">
                          <span className="muted-sm">
                            Effective system prompt sent to the model (including plugin injections)
                          </span>
                          <button
                            type="button"
                            className="text-toggle-btn"
                            onClick={() =>
                              void handleCopySystemPrompt(
                                selectedTrace.trace_id,
                                selectedTraceSystemPrompt
                              )
                            }
                          >
                            {copiedPromptTraceId === selectedTrace.trace_id
                              ? "Copied!"
                              : "Copy prompt"}
                          </button>
                        </div>
                        <pre className="code-block trace-system-prompt">
                          {selectedTraceSystemPrompt}
                        </pre>
                      </>
                    ) : (
                      <p className="muted">
                        No agent system prompt recorded (this trace completed before invoking the
                        agent, e.g. blocked by the pre-ingestion gatekeeper).
                      </p>
                    )}
                  </div>
                </details>

                {/* Loaded Skills */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={selectedTraceSkills.length > 0}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Loaded Skills ({selectedTraceSkills.length})
                    </span>
                    <span className="trace-panel-meta">
                      {selectedTraceSkills.length > 0 ? (
                        <>
                          {activatedSkillsCount > 0 && (
                            <span className="layer-pill skill-activated">
                              {activatedSkillsCount} activated
                            </span>
                          )}
                          <span className="layer-pill skill">
                            {selectedTraceSkills.length - activatedSkillsCount} available
                          </span>
                        </>
                      ) : (
                        <span className="muted-sm">none loaded</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedTraceSkills.length === 0 ? (
                      <p className="muted">
                        No Strands AgentSkills were loaded for this run. Configure{" "}
                        <code>AGENT_SKILLS_DIRS</code> or attach <code>AgentSkills</code> to load{" "}
                        <code>SKILL.md</code> skills.
                      </p>
                    ) : (
                      <div className="trace-skills-grid">
                        {selectedTraceSkills.map((skill, idx) => (
                          <div
                            key={`${skill.name}-${idx}`}
                            className={`trace-skill-card ${skill.status === "activated" ? "is-activated" : ""}`}
                          >
                            <div className="trace-skill-head">
                              <code className="trace-skill-name">{skill.name}</code>
                              <span
                                className={`layer-pill ${
                                  skill.status === "activated" ? "skill-activated" : "skill"
                                }`}
                              >
                                {skill.status}
                              </span>
                              {skill.source && (
                                <span className="muted-sm trace-skill-source">{skill.source}</span>
                              )}
                            </div>
                            {skill.description && (
                              <p className="trace-skill-desc">{skill.description}</p>
                            )}
                            {skill.allowed_tools && skill.allowed_tools.length > 0 && (
                              <div className="trace-skill-tools">
                                <span className="muted-sm">Allowed tools:</span>
                                {skill.allowed_tools.map((toolName) => (
                                  <span key={toolName} className="topic-tag">
                                    {toolName}
                                  </span>
                                ))}
                              </div>
                            )}
                            {skill.instructions && (
                              <details className="trace-skill-instructions">
                                <summary>View skill instructions</summary>
                                <pre className="code-block">{skill.instructions}</pre>
                              </details>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </details>

                {/* Thinking Steps */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={selectedTraceThinkingSteps.length > 0}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Thinking Steps ({selectedTraceThinkingSteps.length})
                    </span>
                    <span className="trace-panel-meta">
                      {selectedTraceThinkingSteps.length > 0 ? (
                        <span className="layer-pill thinking">
                          {selectedTraceThinkingSteps.length}{" "}
                          {selectedTraceThinkingSteps.length === 1 ? "step" : "steps"}
                        </span>
                      ) : (
                        <span className="muted-sm">none captured</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedTraceThinkingSteps.length === 0 ? (
                      <p className="muted">
                        No model or routing thinking steps were captured for this trace.
                      </p>
                    ) : (
                      <div className="thinking-steps-stack">
                        {selectedTraceThinkingSteps.map((step, idx) => (
                          <div key={`${step.step}-${idx}`} className="thinking-step-card">
                            <div className="thinking-step-head">
                              <span className="thinking-step-num">Step {step.step}</span>
                              <span className="event-time">
                                +{Math.round(step.timestamp_ms)} ms
                              </span>
                              <span className="layer-pill thinking">{step.phase}</span>
                              <strong className="event-agent">{step.agent_name}</strong>
                              {step.cycle > 0 && (
                                <span className="muted-sm">Cycle {step.cycle}</span>
                              )}
                              {step.stop_reason && (
                                <span className="topic-tag">stop: {step.stop_reason}</span>
                              )}
                              {step.next_tools && step.next_tools.length > 0 && (
                                <span className="layer-pill tool">
                                  → {step.next_tools.join(", ")}
                                </span>
                              )}
                            </div>
                            {step.text ? (
                              <pre className="thinking-step-text">{step.text}</pre>
                            ) : step.redacted ? (
                              <p className="muted">
                                Model returned a redacted reasoning block (plain-text summary not
                                exposed by provider).
                              </p>
                            ) : (
                              <p className="muted">(empty thinking step)</p>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </details>

                {/* Notebook */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={selectedTraceNotebooks.length > 0}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Notebook ({selectedTraceNotebooks.length})
                    </span>
                    <span className="trace-panel-meta">
                      {selectedTraceNotebooks.length > 0 ? (
                        <span className="layer-pill tool">
                          {selectedTraceNotebooks.length}{" "}
                          {selectedTraceNotebooks.length === 1 ? "notebook" : "notebooks"}
                        </span>
                      ) : (
                        <span className="muted-sm">empty</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedTraceNotebooks.length === 0 ? (
                      <p className="muted">
                        No notebook entries were written in this session (the agent only uses{" "}
                        <code>notebook</code> for multi-step plans, notes, or open questions).
                      </p>
                    ) : (
                      <div className="thinking-steps-stack">
                        {selectedTraceNotebooks.map(([nbName, nbContent]) => (
                          <div key={nbName} className="thinking-step-card">
                            <div className="thinking-step-head">
                              <code className="trace-skill-name">{nbName}</code>
                              <span className="muted-sm">
                                {nbContent.length.toLocaleString()} chars ·{" "}
                                {nbContent.split("\n").length} lines
                              </span>
                            </div>
                            <pre className="code-block">{nbContent || "(empty)"}</pre>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </details>

                {/* Session State & Invocation Context (ctx) */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={selectedTraceSessionStateKeys.length > 0}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Session State &amp; Context (ctx)
                    </span>
                    <span className="trace-panel-meta">
                      {selectedTraceSessionStateKeys.length > 0 ? (
                        <span className="layer-pill middleware">
                          {selectedTraceSessionStateKeys.join(" · ")}
                        </span>
                      ) : (
                        <span className="muted-sm">not captured</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedTraceSessionStateKeys.length === 0 ? (
                      <p className="muted">
                        No Strands session state or invocation context (<code>ctx</code>) was
                        recorded for this trace.
                      </p>
                    ) : (
                      <div className="thinking-steps-stack">
                        {selectedTraceSessionStateKeys.map((sectionKey) => (
                          <div key={sectionKey} className="thinking-step-card">
                            <div className="thinking-step-head">
                              <span className="layer-pill middleware">
                                {formatSectionLabel(sectionKey)}
                              </span>
                            </div>
                            <pre className="code-block">
                              {JSON.stringify(selectedTraceSessionState[sectionKey], null, 2)}
                            </pre>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </details>

                {/* Stash / Working Memory Variables */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={selectedTraceStash.length > 0}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Stash / Working Memory ({selectedTraceStash.length})
                    </span>
                    <span className="trace-panel-meta">
                      {selectedTraceStash.length > 0 ? (
                        <span className="layer-pill">
                          {selectedTraceStash.length}{" "}
                          {selectedTraceStash.length === 1 ? "variable" : "variables"}
                        </span>
                      ) : (
                        <span className="muted-sm">empty</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedTraceStash.length === 0 ? (
                      <p className="muted">
                        No working-memory / stash variables were recorded during this invocation.
                      </p>
                    ) : (
                      <div className="thinking-steps-stack">
                        {selectedTraceStash.map(([varName, rawEntry]) => {
                          const isWrapped =
                            rawEntry !== null &&
                            typeof rawEntry === "object" &&
                            "value" in (rawEntry as Record<string, unknown>);
                          const author = isWrapped
                            ? String((rawEntry as { author?: unknown }).author ?? "")
                            : "";
                          const val = isWrapped
                            ? (rawEntry as { value?: unknown }).value
                            : rawEntry;
                          return (
                            <div key={varName} className="thinking-step-card">
                              <div className="thinking-step-head">
                                <code className="trace-skill-name">{varName}</code>
                                {author && <span className="topic-tag">by {author}</span>}
                              </div>
                              <pre className="code-block">
                                {typeof val === "string" ? val : JSON.stringify(val, null, 2)}
                              </pre>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </details>
                </>
                )}

                {(traceDetailTab === "story" || traceDetailTab === "raw") && (
                <>
                {selectedTraceDecisionSteps.length > 0 && (
                  <div className="detail-section">
                    <strong>
                      Gemini Decision 1 Steps ({selectedTraceDecisionSteps.length})
                    </strong>
                    <div className="decision-steps-stack">
                      {selectedTraceDecisionSteps.map((step) => (
                        <div
                          key={step.id}
                          className={`decision-step-card ${step.isFallback ? "fallback" : ""}`}
                        >
                          <div className="decision-step-head">
                            <span className="event-time">+{step.offsetMs} ms</span>
                            <span className="layer-pill decision">gemini-decision-1</span>
                            <code className="event-name">{step.stepName}</code>
                            {step.latencyMs !== null && (
                              <span className="muted-sm">{step.latencyMs} ms</span>
                            )}
                          </div>
                          <DecisionStepBody step={step} />
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {(() => {
                  const retrieval = (
                    selectedTrace.metrics as {
                      retrieval?: {
                        backend?: string;
                        call_count?: number;
                        avg_total_ms?: number;
                        max_total_ms?: number;
                        embed_cache_hits?: number;
                        calls?: Array<{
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
                          candidate_count?: number;
                          result_count?: number;
                        }>;
                      };
                    }
                  )?.retrieval;
                  if (!retrieval) return null;
                  const underSlo = (retrieval.max_total_ms ?? 0) < 100;
                  return (
                    <div className="detail-section retrieval-telemetry-box">
                      <div className="decision-step-head">
                        <strong>Retrieval Latency Telemetry</strong>
                        <span className={`verify-pill ${underSlo ? "ok" : "warn"}`}>
                          max {retrieval.max_total_ms ?? 0} ms {underSlo ? "(sub-100ms)" : "(>100ms)"}
                        </span>
                        <span className="decision-pill">
                          backend: {retrieval.backend ?? "dynamodb"}
                        </span>
                        <span className="decision-pill">
                          avg: {retrieval.avg_total_ms ?? 0} ms · calls: {retrieval.call_count ?? 0}
                        </span>
                        <span className="decision-pill">
                          embed cache hits: {retrieval.embed_cache_hits ?? 0}
                        </span>
                      </div>
                      {Array.isArray(retrieval.calls) && retrieval.calls.length > 0 && (
                        <div className="retrieval-calls-list">
                          {retrieval.calls.map((c, cIdx) => (
                            <div key={cIdx} className="retrieval-call-row">
                              <span>
                                #{cIdx + 1} <code>{c.mode ?? "hybrid"}</code> ({c.backend ?? "ddb"})
                              </span>
                              <span>
                                total <strong>{c.total_ms ?? 0}ms</strong> (embed {c.embed_ms ?? 0}ms ·
                                dense {c.dense_ms ?? 0}ms · sparse {c.sparse_ms ?? 0}ms · rerank{" "}
                                {c.rerank_ms ?? 0}ms)
                              </span>
                              <span>
                                {c.result_count ?? 0}/{c.candidate_count ?? 0} hits
                                {c.embed_cache_hit ? " · cache-hit" : ""}
                                {c.rerank_skipped
                                  ? ` · rerank-skipped(${c.rerank_skip_reason || "auto"})`
                                  : ""}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })()}
                </>
                )}

                {traceDetailTab === "raw" && (
                <>
                {Object.keys(selectedTrace.metrics ?? {}).length > 0 && (
                  <details className="detail-section">
                    <summary>Metrics (JSON)</summary>
                    <pre className="code-block">
                      {JSON.stringify(selectedTrace.metrics, null, 2)}
                    </pre>
                  </details>
                )}

                {(selectedTrace.sources ?? []).length > 0 && (
                  <details className="detail-section">
                    <summary>Sources ({(selectedTrace.sources ?? []).length})</summary>
                    <ul>
                      {(selectedTrace.sources ?? []).map((s, idx) => (
                        <li key={idx}>
                          <strong>{s.paper_title}</strong> (p. {s.page_number}): {s.excerpt}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}

                <div className="detail-section">
                  <strong>Agent Loop Events ({(selectedTrace.events ?? []).length})</strong>
                  <div className="event-timeline">
                    {(selectedTrace.events ?? []).map((ev, idx) => {
                      const decisionEv = isDecisionEvent(ev);
                      const thinkingEv = ev.layer === "thinking" || ev.event_name === "ThinkingStep";
                      return (
                        <div
                          key={idx}
                          className={`event-item ${
                            decisionEv
                              ? "event-item-decision"
                              : thinkingEv
                                ? "event-item-thinking"
                                : ""
                          }`}
                        >
                          <div className="event-head">
                            <span className="event-time">+{Math.round(ev.timestamp_ms)} ms</span>
                            <span
                              className={`layer-pill ${
                                decisionEv ? "decision" : thinkingEv ? "thinking" : ev.layer
                              }`}
                            >
                              {decisionEv ? "decision" : ev.layer}
                            </span>
                            <strong className="event-agent">{ev.agent_name}</strong>
                            <code className="event-name">{ev.event_name}</code>
                          </div>
                          {Object.keys(ev.details || {}).length > 0 && (
                            <pre className="event-details">
                              {JSON.stringify(ev.details, null, 2)}
                            </pre>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
                </>
                )}
              </>
            )}
          </div>
        </div>
      ) : subTab === "decisions" ? (
        <div className="decision-feed">
          {filteredDecisionSteps.length === 0 ? (
            <p className="muted">
              No Gemini Decision 1 steps recorded yet. Ask a question or ingest a paper/link, then
              click Refresh.
            </p>
          ) : (
            filteredDecisionSteps.map((step) => (
              <div
                key={step.id}
                className={`decision-step-card ${step.isFallback ? "fallback" : ""}`}
              >
                <div className="decision-step-head">
                  <span className="layer-pill decision">gemini-decision-1</span>
                  <code className="event-name">{step.stepName}</code>
                  <span className="action-tag">{step.traceAction}</span>
                  <span className={`status-pill ${step.traceStatus}`}>{step.traceStatus}</span>
                  {step.latencyMs !== null && (
                    <span className="muted-sm">{step.latencyMs} ms</span>
                  )}
                  <span className="muted-sm">{formatTime(step.startedAtMs)}</span>
                  <button
                    type="button"
                    className="link-inline-btn"
                    onClick={() => {
                      setSelectedTraceId(step.traceId);
                      setSubTab("traces");
                    }}
                  >
                    Open trace {step.traceId.slice(0, 8)} →
                  </button>
                </div>
                <div className="decision-step-input">
                  <strong>Input:</strong> {step.traceInput || "(empty)"}
                </div>
                <DecisionStepBody step={step} />
              </div>
            ))
          )}
        </div>
      ) : (
        <div className="api-log-list">
          {filteredApiLogs.length === 0 ? (
            <p className="muted">No API calls captured in this browser session yet.</p>
          ) : (
            filteredApiLogs.map((log) => (
              <details key={log.id} className={`api-log-row ${log.ok ? "" : "api-log-err"}`}>
                <summary>
                  <span className={`status-pill ${log.ok ? "ok" : "error"}`}>{log.status}</span>
                  <strong className="api-method">{log.method}</strong>
                  <code className="api-path">{log.path}</code>
                  <span className="muted-sm">{log.durationMs} ms</span>
                  <span className="muted-sm">{formatTime(log.timestampMs)}</span>
                  {log.error && <span className="api-err-inline">{log.error}</span>}
                </summary>
                <div className="api-log-body">
                  {log.requestPreview && (
                    <div>
                      <strong>Request</strong>
                      <pre className="code-block">{log.requestPreview}</pre>
                    </div>
                  )}
                  {log.responsePreview && (
                    <div>
                      <strong>Response</strong>
                      <pre className="code-block">{log.responsePreview}</pre>
                    </div>
                  )}
                </div>
              </details>
            ))
          )}
        </div>
      )}
    </div>
  );
}

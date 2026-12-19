import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AgentDefinitionSpec,
  AgentRole,
  AgentsOverviewResponse,
  ApiCallLog,
  BatchIngestionJob,
  ExecutionTraceRecord,
  RuntimeConfigMap,
  TraceTimelineResponse,
  cancelIngestionJob,
  clearApiCallLogs,
  getAgentsOverview,
  getApiCallLogs,
  getRuntimeConfig,
  getTraceTimeline,
  listIngestionJobs,
  listTraces,
  subscribeApiCallLogs,
} from "../lib/api";
import { getAuthConfig, isCognitoConfigured } from "../lib/auth";
import {
  ACTION_DEFAULT_AGENT,
  DETAIL_TAB_EXPLAINERS,
  OBS_TAB_EXPLAINERS,
  canonicalizeAgentName,
  describeTraceEvent,
  describeTraceFailureHeadline,
  explainTimelineEntryText,
  formatAgentLabel,
  formatDurationHuman,
  formatTimeShort,
  formatTimelineSource,
  getActionMeta,
  getTraceStatusMeta,
} from "../lib/observabilityDescriptions";
import { AgentsOverviewView } from "./AgentsOverviewView";
import {
  DECISION_FILTER_OPTIONS,
  DecisionStepCard,
  DecisionStepRecord,
  extractDecisionSteps,
  isDecisionEvent,
} from "./DecisionStepCard";
import { ExecutionStoryView } from "./ExecutionStoryView";
import { ObsJobsPanel } from "./ObsJobsPanel";

function getTraceAgents(trace: ExecutionTraceRecord): { primary: string; all: string[] } {
  const seen: string[] = [];
  const add = (raw: string | null | undefined) => {
    const canon = canonicalizeAgentName(raw);
    if (canon && !seen.includes(canon)) {
      seen.push(canon);
    }
  };

  add(trace.primary_agent);
  for (const name of trace.agents ?? []) add(name);
  for (const ev of trace.events ?? []) add(ev.agent_name);
  for (const step of trace.thinking_steps ?? []) add(step.agent_name);

  if (seen.length === 0) {
    const metrics = (trace.metrics ?? {}) as Record<string, unknown>;
    if (trace.action === "ingest_link" && metrics.download_agent_model) {
      add("paper_download_agent");
    } else {
      add(ACTION_DEFAULT_AGENT[trace.action] ?? "paper_agent");
    }
  }

  let primary = canonicalizeAgentName(trace.primary_agent);
  if (!primary) {
    if (trace.action === "crawl_references" && seen.includes("reference_crawler_agent")) {
      primary = "reference_crawler_agent";
    } else if (trace.action === "generate_image" && seen.includes("image_generation_agent")) {
      primary = "image_generation_agent";
    } else if (trace.action === "backfill_facts" && seen.includes("fact_extractor")) {
      primary = "fact_extractor";
    } else if (trace.action === "cross_paper_synthesis" && seen.includes("fact_synthesizer")) {
      primary = "fact_synthesizer";
    } else if (
      trace.action === "ingest_link" &&
      seen.includes("paper_download_agent") &&
      !seen.includes("paper_agent")
    ) {
      primary = "paper_download_agent";
    } else {
      const nonDecision = seen.filter((a) => a !== "decision_model");
      primary = nonDecision[0] ?? seen[0] ?? "";
    }
  }
  if (primary && !seen.includes(primary)) {
    seen.unshift(primary);
  }
  return { primary, all: seen };
}

function formatSectionLabel(key: string): string {
  return key
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function deriveFailureReason(trace: ExecutionTraceRecord): string | null {
  const directErr = (trace.error ?? "").trim();
  if (directErr) return directErr;

  const metrics = (trace.metrics ?? {}) as Record<string, unknown>;
  const stopReason = String(trace.stop_reason ?? metrics.stop_reason ?? "").trim();
  const metricError = String(metrics.error ?? metrics.failure_reason ?? "").trim();

  if (metricError) {
    return stopReason && !metricError.includes(stopReason)
      ? `${metricError} (stop_reason: ${stopReason})`
      : metricError;
  }

  const events = trace.events ?? [];
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const ev = events[i];
    const d = (ev.details ?? {}) as Record<string, unknown>;
    const evErr = String(d.error ?? d.reason ?? d.message ?? "").trim();
    const isErrEvent =
      ev.layer === "error" ||
      String(d.status ?? "").toLowerCase() === "error" ||
      ev.event_name.toLowerCase().includes("error") ||
      ev.event_name.toLowerCase().includes("failed") ||
      ev.event_name.toLowerCase().includes("timeout");
    if (isErrEvent && evErr) {
      return `${ev.event_name}: ${evErr}${stopReason ? ` (stop_reason: ${stopReason})` : ""}`;
    }
  }

  if (stopReason && trace.status !== "ok") {
    return `Stopped with reason: ${stopReason}`;
  }

  if (trace.status === "error") {
    return "Run ended with status 'error' without an explicit error message. Check Server Logs for timeouts or upstream provider errors.";
  }

  return null;
}

function pickBestDefaultTraceId(items: ExecutionTraceRecord[]): string | null {
  if (items.length === 0) return null;
  // Prefer the newest run that actually has story events over a 0-event fast-skipped background check
  const withEvents = items.find((t) => (t.events?.length ?? 0) > 0);
  return (withEvents ?? items[0]).trace_id;
}

interface Props {
  accessToken: string | null;
  cognitoReady: boolean;
}

export function ObservabilityDashboard({ accessToken, cognitoReady }: Props) {
  const [subTab, setSubTab] = useState<"traces" | "jobs" | "decisions" | "agents" | "api">(
    "traces"
  );
  const [showGuide, setShowGuide] = useState(false);
  const [mobileDetailOpen, setMobileDetailOpen] = useState(false);
  const [hidePlumbingEvents, setHidePlumbingEvents] = useState(true);
  const [expandSummaries, setExpandSummaries] = useState(false);

  const [traces, setTraces] = useState<ExecutionTraceRecord[]>([]);
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfigMap | null>(null);
  const [agentsOverview, setAgentsOverview] = useState<AgentsOverviewResponse | null>(null);
  const [agentsLoading, setAgentsLoading] = useState(false);
  const [agentsError, setAgentsError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<BatchIngestionJob[]>([]);
  const [jobsLoading, setJobsLoading] = useState(false);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [cancellingJobId, setCancellingJobId] = useState<string | null>(null);
  const [apiLogs, setApiLogs] = useState<ApiCallLog[]>(() => getApiCallLogs());
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);
  const [traceDetailTab, setTraceDetailTab] = useState<
    "story" | "timeline" | "context" | "raw"
  >("story");

  const [statusFilter, setStatusFilter] = useState<"all" | "ok" | "issues">("all");
  const [agentFilter, setAgentFilter] = useState<string>("all");
  const [actionFilter, setActionFilter] = useState<string>("all");
  const [jobIdFilter, setJobIdFilter] = useState<string | null>(null);
  const [roleFilter, setRoleFilter] = useState<"all" | AgentRole>("all");
  const [decisionStepFilter, setDecisionStepFilter] = useState<string>("all");
  const [eventAgentFilter, setEventAgentFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [copiedPromptTraceId, setCopiedPromptTraceId] = useState<string | null>(null);

  useEffect(() => {
    return subscribeApiCallLogs(() => setApiLogs([...getApiCallLogs()]));
  }, []);

  const refreshAgentsOverview = useCallback(
    async (forceRefresh = false) => {
      if (cognitoReady && !accessToken) return;
      setAgentsLoading(true);
      setAgentsError(null);
      try {
        const catalog = await getAgentsOverview(accessToken, forceRefresh);
        setAgentsOverview(catalog);
      } catch (err) {
        setAgentsError(err instanceof Error ? err.message : "Failed to load agents overview");
      } finally {
        setAgentsLoading(false);
      }
    },
    [accessToken, cognitoReady]
  );

  const refreshJobs = useCallback(
    async (silent = false) => {
      if (cognitoReady && !accessToken) return;
      if (!silent) {
        setJobsLoading(true);
        setJobsError(null);
      }
      try {
        const items = await listIngestionJobs(accessToken, 30);
        setJobs(items);
      } catch (err) {
        if (!silent) {
          setJobsError(err instanceof Error ? err.message : "Failed to load background jobs");
        }
      } finally {
        if (!silent) setJobsLoading(false);
      }
    },
    [accessToken, cognitoReady]
  );

  const refreshTraces = useCallback(
    async (forceAgentsRefresh = false) => {
      if (cognitoReady && !accessToken) return;
      setLoading(true);
      setFetchError(null);
      try {
        const serverStatus =
          statusFilter === "ok" ? "ok" : statusFilter === "issues" ? "error" : undefined;
        const baseOpts = {
          limit: 50,
          agent: agentFilter !== "all" ? agentFilter : undefined,
          status: serverStatus,
          jobId: jobIdFilter ?? undefined,
        };

        const tracesPromise =
          actionFilter === "ingestion"
            ? Promise.all([
                listTraces(accessToken, { ...baseOpts, action: "ingest_upload" }),
                listTraces(accessToken, { ...baseOpts, action: "ingest_link" }),
              ]).then(([uploads, links]) => {
                const seen = new Set<string>();
                const merged: ExecutionTraceRecord[] = [];
                for (const item of [...uploads, ...links]) {
                  if (!seen.has(item.trace_id)) {
                    seen.add(item.trace_id);
                    merged.push(item);
                  }
                }
                merged.sort((a, b) => b.started_at_ms - a.started_at_ms);
                return merged.slice(0, 50);
              })
            : listTraces(accessToken, {
                ...baseOpts,
                action: actionFilter !== "all" ? actionFilter : undefined,
              });

        const [items, cfg] = await Promise.all([
          tracesPromise,
          runtimeConfig
            ? Promise.resolve(runtimeConfig)
            : getRuntimeConfig(accessToken).catch(() => null),
        ]);
        setTraces(items);
        if (cfg) setRuntimeConfig(cfg);
        setSelectedTraceId((prev) =>
          prev && items.some((t) => t.trace_id === prev) ? prev : pickBestDefaultTraceId(items)
        );
      } catch (err) {
        setFetchError(err instanceof Error ? err.message : "Failed to load traces");
      } finally {
        setLoading(false);
      }
      if (forceAgentsRefresh || !agentsOverview) {
        void refreshAgentsOverview(forceAgentsRefresh);
      }
    },
    [
      accessToken,
      cognitoReady,
      agentFilter,
      actionFilter,
      statusFilter,
      jobIdFilter,
      runtimeConfig,
      agentsOverview,
      refreshAgentsOverview,
    ]
  );

  useEffect(() => {
    void refreshTraces(false);
  }, [refreshTraces]);

  useEffect(() => {
    void refreshJobs(false);
  }, [refreshJobs]);

  const hasActiveJobs = useMemo(
    () => jobs.some((j) => j.status === "running" || j.status === "queued"),
    [jobs]
  );

  useEffect(() => {
    if (subTab !== "jobs" || !hasActiveJobs) return;
    const timer = window.setInterval(() => {
      void refreshJobs(true);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [subTab, hasActiveJobs, refreshJobs]);

  const handleCancelJob = async (jobId: string) => {
    setCancellingJobId(jobId);
    setJobsError(null);
    try {
      const updated = await cancelIngestionJob(jobId, accessToken);
      setJobs((prev) => prev.map((j) => (j.job_id === updated.job_id ? updated : j)));
    } catch (err) {
      setJobsError(err instanceof Error ? err.message : "Failed to stop job");
    } finally {
      setCancellingJobId(null);
    }
  };

  const handleInspectJobTraces = (jobId: string) => {
    setJobIdFilter(jobId);
    setActionFilter("all");
    setAgentFilter("all");
    setStatusFilter("all");
    setSearch("");
    setSubTab("traces");
    setMobileDetailOpen(false);
  };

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
  const summaryModel = String(runtimeConfig?.model_and_agent?.active_model_id ?? "loading…");
  const summaryDecisionModel = String(
    runtimeConfig?.model_and_agent?.gemini_decision_model_id ?? "gemini-decision-2"
  );
  const summaryProvider = String(runtimeConfig?.model_and_agent?.model_provider ?? "—");
  const totalVarCount = Object.values(combinedInfraConfig).reduce(
    (acc, group) => acc + Object.keys(group ?? {}).length,
    0
  );

  const agentsById = useMemo(() => {
    const map = new Map<string, AgentDefinitionSpec>();
    for (const a of agentsOverview?.agents ?? []) {
      map.set(a.agent_id, a);
    }
    return map;
  }, [agentsOverview]);

  const traceAgentsMap = useMemo(() => {
    const map = new Map<string, { primary: string; all: string[] }>();
    for (const trace of traces) {
      map.set(trace.trace_id, getTraceAgents(trace));
    }
    return map;
  }, [traces]);

  const traceCountByAgent = useMemo(() => {
    const counts: Record<string, { total: number; issues: number }> = {};
    for (const trace of traces) {
      const info = traceAgentsMap.get(trace.trace_id) ?? getTraceAgents(trace);
      const isIssue = trace.status !== "ok";
      for (const agentId of info.all) {
        if (!counts[agentId]) {
          counts[agentId] = { total: 0, issues: 0 };
        }
        counts[agentId].total += 1;
        if (isIssue) counts[agentId].issues += 1;
      }
    }
    return counts;
  }, [traces, traceAgentsMap]);

  const availableAgentOptions = useMemo(() => {
    const ordered: string[] = [];
    for (const spec of agentsOverview?.agents ?? []) {
      if (!ordered.includes(spec.agent_id)) ordered.push(spec.agent_id);
    }
    for (const agentId of Object.keys(traceCountByAgent)) {
      if (!ordered.includes(agentId)) ordered.push(agentId);
    }
    return ordered.map((agentId) => ({
      id: agentId,
      label: formatAgentLabel(agentId, agentsById),
      count: traceCountByAgent[agentId]?.total ?? 0,
    }));
  }, [agentsOverview, traceCountByAgent, agentsById]);

  const allDecisionSteps = useMemo(() => {
    const steps: DecisionStepRecord[] = [];
    for (const trace of traces) {
      steps.push(...extractDecisionSteps(trace));
    }
    return steps.sort((a, b) => b.startedAtMs - a.startedAtMs);
  }, [traces]);

  const filteredTraces = useMemo(() => {
    const q = search.trim().toLowerCase();
    return traces.filter((t) => {
      if (statusFilter === "ok" && t.status !== "ok") return false;
      if (statusFilter === "issues" && t.status === "ok") return false;
      if (actionFilter === "ingestion") {
        if (t.action !== "ingest_upload" && t.action !== "ingest_link") return false;
      } else if (actionFilter !== "all" && t.action !== actionFilter) {
        return false;
      }
      if (jobIdFilter) {
        const metricsJobId = String((t.metrics as Record<string, unknown> | undefined)?.job_id ?? "");
        const matchesJob =
          t.job_id === jobIdFilter ||
          metricsJobId === jobIdFilter ||
          (t.session_id || "").includes(jobIdFilter);
        if (!matchesJob) return false;
      }
      const agentInfo = traceAgentsMap.get(t.trace_id) ?? getTraceAgents(t);
      if (agentFilter !== "all" && !agentInfo.all.includes(agentFilter)) return false;
      if (q) {
        const actionLabel = getActionMeta(t.action).label;
        const skillsText = (t.loaded_skills ?? [])
          .map((s) => `${s.name} ${s.description} ${s.status}`)
          .join(" ");
        const thinkingText = (t.thinking_steps ?? []).map((s) => s.text).join(" ");
        const agentsText = agentInfo.all
          .map((id) => `${id} ${formatAgentLabel(id, agentsById)}`)
          .join(" ");
        const hay =
          `${t.trace_id} ${t.action} ${actionLabel} ${agentsText} ${t.input_summary} ${t.output_summary} ${t.error ?? ""} ${t.system_prompt ?? ""} ${skillsText} ${thinkingText}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [traces, statusFilter, actionFilter, agentFilter, jobIdFilter, search, traceAgentsMap, agentsById]);

  const filteredJobs = useMemo(() => {
    const q = search.trim().toLowerCase();
    return jobs.filter((job) => {
      if (statusFilter === "ok" && job.status !== "completed" && job.status !== "running") {
        return false;
      }
      if (
        statusFilter === "issues" &&
        job.status !== "failed" &&
        job.status !== "completed_with_errors" &&
        job.status !== "cancelled" &&
        (job.failed_count ?? 0) === 0
      ) {
        return false;
      }
      if (q) {
        const hay = `${job.job_id} ${job.job_type ?? ""} ${job.status} ${job.seed_title ?? ""} ${job.seed_paper_title ?? ""} ${job.filename ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [jobs, statusFilter, search]);

  const filteredDecisionSteps = useMemo(() => {
    const q = search.trim().toLowerCase();
    return allDecisionSteps.filter((step) => {
      if (statusFilter === "ok" && (step.isFallback || step.isBlocked)) return false;
      if (statusFilter === "issues" && !step.isFallback && !step.isBlocked && step.traceStatus === "ok") {
        return false;
      }
      if (decisionStepFilter !== "all" && step.categoryKey !== decisionStepFilter) {
        return false;
      }
      if (q) {
        const hay = `${step.stepName} ${step.categoryKey} ${step.traceId} ${step.traceAction} ${step.traceInput} ${JSON.stringify(step.details)}`.toLowerCase();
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
    () =>
      filteredTraces.find((t) => t.trace_id === selectedTraceId) ??
      filteredTraces.find((t) => (t.events?.length ?? 0) > 0) ??
      filteredTraces[0] ??
      null,
    [filteredTraces, selectedTraceId]
  );

  useEffect(() => {
    setEventAgentFilter("all");
    setExpandSummaries(false);
  }, [selectedTrace?.trace_id]);

  const selectedTraceAgents = useMemo(
    () =>
      selectedTrace
        ? traceAgentsMap.get(selectedTrace.trace_id) ?? getTraceAgents(selectedTrace)
        : { primary: "", all: [] },
    [selectedTrace, traceAgentsMap]
  );

  const selectedTraceEventAgents = useMemo(() => {
    const counts = new Map<string, number>();
    for (const ev of selectedTrace?.events ?? []) {
      const canon = canonicalizeAgentName(ev.agent_name) || "system";
      counts.set(canon, (counts.get(canon) ?? 0) + 1);
    }
    return Array.from(counts.entries());
  }, [selectedTrace]);

  const filteredSelectedTraceEvents = useMemo(() => {
    const events = selectedTrace?.events ?? [];
    return events.filter((ev) => {
      if (
        eventAgentFilter !== "all" &&
        (canonicalizeAgentName(ev.agent_name) || "system") !== eventAgentFilter
      ) {
        return false;
      }
      if (hidePlumbingEvents) {
        const desc = describeTraceEvent(ev);
        if (desc.isPlumbing) return false;
      }
      return true;
    });
  }, [selectedTrace, eventAgentFilter, hidePlumbingEvents]);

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
      // Clipboard may be unavailable
    }
  }

  const okTraceCount = traces.filter((t) => t.status === "ok").length;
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
  const blockedDecisionCount = allDecisionSteps.filter((s) => s.isBlocked).length;

  const activeTabInfo = OBS_TAB_EXPLAINERS[subTab];
  const activeDetailInfo = DETAIL_TAB_EXPLAINERS[traceDetailTab];

  return (
    <div className="obs-root obs-redesign">
      {/* Calm Editorial Page Header + Guide Toggle */}
      <header className="obs-hero-header">
        <div className="obs-hero-copy">
          <h2 className="obs-hero-title">Observability</h2>
          <p className="obs-hero-subtitle">
            Understand what the AI did behind the scenes — every question, safety check, tool call,
            and background download explained in plain English.
          </p>
        </div>
        <div className="obs-hero-actions">
          <button
            type="button"
            className={`btn secondary btn-sm ${showGuide ? "is-active-guide" : ""}`}
            aria-expanded={showGuide}
            onClick={() => setShowGuide((v) => !v)}
          >
            {showGuide ? "Hide guide" : "? How to read this"}
          </button>
          {subTab === "jobs" ? (
            <button
              type="button"
              className="btn secondary btn-sm"
              disabled={jobsLoading}
              onClick={() => void refreshJobs(false)}
            >
              {jobsLoading ? "Refreshing…" : "Refresh"}
            </button>
          ) : subTab !== "api" ? (
            <button
              type="button"
              className="btn secondary btn-sm"
              disabled={loading || (subTab === "agents" && agentsLoading)}
              onClick={() => void refreshTraces(subTab === "agents")}
            >
              {loading || (subTab === "agents" && agentsLoading) ? "Refreshing…" : "Refresh"}
            </button>
          ) : (
            <button type="button" className="btn secondary btn-sm" onClick={clearApiCallLogs}>
              Clear API Log
            </button>
          )}
        </div>
      </header>

      {/* Optional Beginner Onboarding Strip */}
      {showGuide && (
        <section className="obs-guide-panel" aria-label="How to read Observability">
          <div className="obs-guide-card">
            <span className="obs-guide-num">1</span>
            <div>
              <strong>Activity &amp; Traces</strong>
              <p>
                Every row is one complete run — such as asking the Main Agent a question, importing
                a paper, or extracting feed facts. Click any row to read its step-by-step story.
              </p>
            </div>
          </div>
          <div className="obs-guide-card">
            <span className="obs-guide-num">2</span>
            <div>
              <strong>Safety &amp; Routing Checks</strong>
              <p>
                Before and after the AI thinks, a fast Decision Model screens inputs and tool
                outputs for prompt injection, selects helpful skills, and verifies factual claims
                against source PDFs.
              </p>
            </div>
          </div>
          <div className="obs-guide-card">
            <span className="obs-guide-num">3</span>
            <div>
              <strong>AI Turns &amp; Tools</strong>
              <p>
                An AI run often happens in loops: the Main Agent thinks (Turn 1), calls tools like
                library search or PDF reading, then writes your grounded answer. Expand{" "}
                <em>Technical details</em> on any step if you ever want raw JSON.
              </p>
            </div>
          </div>
        </section>
      )}

      {/* 4 Clean Plain-English KPI Cards */}
      <div className="obs-kpis obs-kpis-4">
        <button
          type="button"
          className="kpi-card kpi-card-interactive"
          onClick={() => setSubTab("traces")}
        >
          <span className="kpi-label">Recent Runs</span>
          <strong className="kpi-value">{traces.length}</strong>
          <span className="kpi-helper">
            {okTraceCount} succeeded · questions, uploads &amp; tasks
          </span>
        </button>

        <button
          type="button"
          className="kpi-card kpi-card-interactive"
          onClick={() => {
            setSubTab("traces");
            setStatusFilter((curr) => (curr === "issues" ? "all" : "issues"));
          }}
        >
          <span className="kpi-label">Issues &amp; Blocks</span>
          <strong className={`kpi-value ${errorTraceCount > 0 ? "text-danger" : ""}`}>
            {errorTraceCount}
          </strong>
          <span className="kpi-helper">
            {errorTraceCount === 0
              ? "All recent runs completed cleanly"
              : "Errors, paywalls, or safety blocks"}
          </span>
        </button>

        <div className="kpi-card">
          <span className="kpi-label">Typical Run Speed</span>
          <strong className="kpi-value">{formatDurationHuman(avgDuration)}</strong>
          <span className="kpi-helper">Average time from request to answer</span>
        </div>

        <button
          type="button"
          className="kpi-card kpi-card-interactive"
          onClick={() => setSubTab("decisions")}
        >
          <span className="kpi-label">Safety &amp; Routing Checks</span>
          <strong className="kpi-value">
            {allDecisionSteps.length}
            {avgDecisionLatency > 0 && (
              <span className="kpi-sub"> · {formatDurationHuman(avgDecisionLatency)} avg</span>
            )}
          </strong>
          <span className="kpi-helper">
            {blockedDecisionCount > 0
              ? `${blockedDecisionCount} blocked for safety`
              : "Automated guardrails & claim checks"}
          </span>
        </button>
      </div>

      {/* Primary Navigation Tabs (Mobile-Friendly Wrap/Scroll) */}
      <div className="obs-nav-strip">
        <div className="obs-tabs-row" role="tablist" aria-label="Observability sections">
          {(
            [
              { id: "traces", count: filteredTraces.length },
              { id: "jobs", count: jobs.length },
              { id: "decisions", count: filteredDecisionSteps.length },
              { id: "agents", count: agentsOverview?.agents.length ?? 0 },
              { id: "api", count: filteredApiLogs.length, badgeAlert: failedApiCount > 0 },
            ] as Array<{
              id: "traces" | "jobs" | "decisions" | "agents" | "api";
              count: number;
              badgeAlert?: boolean;
            }>
          ).map((tab) => {
            const meta = OBS_TAB_EXPLAINERS[tab.id];
            const active = subTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={active}
                className={`obs-tab-btn ${active ? "active" : ""}`}
                onClick={() => {
                  setSubTab(tab.id);
                  setMobileDetailOpen(false);
                }}
              >
                <span>{meta.label}</span>
                <span className={`obs-tab-count ${tab.badgeAlert ? "is-alert" : ""}`}>
                  {tab.count}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Contextual 1-Sentence Explainer + Inline Filters */}
      <div className="obs-tab-explainer">
        <p className="obs-tab-explainer-text">{activeTabInfo.description}</p>

        <div className="obs-filters">
          {subTab !== "agents" && (
            <select
              aria-label="Filter by outcome"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as "all" | "ok" | "issues")}
            >
              <option value="all">All outcomes</option>
              <option value="ok">Succeeded only</option>
              <option value="issues">Issues, blocks &amp; fallbacks</option>
            </select>
          )}

          {subTab === "traces" && (
            <>
              <select
                aria-label="Filter runs by agent"
                value={agentFilter}
                onChange={(e) => setAgentFilter(e.target.value)}
              >
                <option value="all">All agents ({availableAgentOptions.length})</option>
                {availableAgentOptions.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label} ({opt.count})
                  </option>
                ))}
              </select>

              <select
                aria-label="Filter runs by task type"
                value={actionFilter}
                onChange={(e) => setActionFilter(e.target.value)}
              >
                <option value="all">All task types</option>
                <option value="ask">Answered a Question (ask)</option>
                <option value="ingestion">All Paper Imports (upload + link)</option>
                <option value="ingest_upload">Processed Uploaded File</option>
                <option value="ingest_link">Imported Paper Link</option>
                <option value="extract_facts">Extracted Feed Facts</option>
                <option value="backfill_facts">Backfilled Library Facts</option>
                <option value="cross_paper_synthesis">Linked Facts Across Papers</option>
                <option value="crawl_references">Crawled Cited References</option>
                <option value="generate_image">Generated Visual</option>
              </select>
            </>
          )}

          {subTab === "agents" && (
            <select
              aria-label="Filter agents by role"
              value={roleFilter}
              onChange={(e) => setRoleFilter(e.target.value as "all" | AgentRole)}
            >
              <option value="all">All roles</option>
              <option value="orchestrator">Main Coordinator</option>
              <option value="specialist">Specialist Workers</option>
              <option value="pipeline">Background Pipelines</option>
              <option value="control_plane">Safety &amp; Routing</option>
            </select>
          )}

          {subTab === "decisions" && (
            <select
              aria-label="Filter by check type"
              value={decisionStepFilter}
              onChange={(e) => setDecisionStepFilter(e.target.value)}
            >
              {DECISION_FILTER_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          )}

          <input
            type="search"
            placeholder={
              subTab === "agents"
                ? "Search agents, tools, skills…"
                : subTab === "jobs"
                  ? "Search jobs by paper title or ID…"
                  : subTab === "decisions"
                    ? "Search safety & routing checks…"
                    : "Search questions, papers, agents…"
            }
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
      </div>

      {/* Quick Filter Pills for Activity & Traces */}
      {subTab === "traces" && (
        <div className="obs-quick-filters" role="group" aria-label="Quick filters">
          <span className="obs-quick-label">Show:</span>
          {(
            [
              { id: "all", label: "Everything", action: "all", agent: "all" },
              { id: "ask", label: "Questions (Q&A)", action: "ask", agent: "all" },
              { id: "ingestion", label: "Paper Imports", action: "ingestion", agent: "all" },
              { id: "facts", label: "Feed Facts", action: "extract_facts", agent: "all" },
              {
                id: "crawler",
                label: "Citation Crawls",
                action: "crawl_references",
                agent: "all",
              },
            ] as const
          ).map((pill) => {
            const isActive =
              !jobIdFilter && actionFilter === pill.action && agentFilter === pill.agent;
            return (
              <button
                key={pill.id}
                type="button"
                className={isActive ? "chip-btn active" : "chip-btn"}
                onClick={() => {
                  setJobIdFilter(null);
                  setActionFilter(pill.action);
                  setAgentFilter(pill.agent);
                }}
              >
                {pill.label}
              </button>
            );
          })}

          {jobIdFilter && (
            <span className="obs-active-job-pill">
              <span>
                Filtered to Job <code>#{jobIdFilter}</code>
              </span>
              <button
                type="button"
                className="obs-active-job-clear"
                onClick={() => setJobIdFilter(null)}
                aria-label="Clear job filter"
              >
                × Clear
              </button>
            </span>
          )}
        </div>
      )}

      {fetchError && subTab !== "agents" && subTab !== "jobs" && (
        <div className="banner-error">{fetchError}</div>
      )}
      {jobsError && subTab === "jobs" && <div className="banner-error">{jobsError}</div>}

      {/* MAIN TAB CONTENT */}
      {subTab === "traces" ? (
        <div
          className={`obs-split obs-traces-split ${mobileDetailOpen ? "is-mobile-detail" : ""}`}
        >
          {/* Left Rail: Scannable Plain-English Trace List */}
          <div className="trace-list" aria-label="Recent AI runs">
            {filteredTraces.length === 0 ? (
              <div className="obs-empty-card">
                <strong>No runs match your current filter</strong>
                <p className="muted-sm">
                  {jobIdFilter
                    ? `No child runs found yet for job #${jobIdFilter}. Click Refresh or clear the job filter.`
                    : agentFilter !== "all" || actionFilter !== "all" || statusFilter !== "all"
                      ? 'Try switching filters back to "Everything" or click Refresh.'
                      : "Ask a question in Chat or upload a paper, then click Refresh."}
                </p>
              </div>
            ) : (
              filteredTraces.map((trace) => {
                const traceAgents = traceAgentsMap.get(trace.trace_id) ?? getTraceAgents(trace);
                const actionMeta = getActionMeta(trace.action);
                const statusMeta = getTraceStatusMeta(trace.status);
                const primaryAgentLabel = formatAgentLabel(traceAgents.primary, agentsById);
                const otherAgentsCount = Math.max(0, traceAgents.all.length - 1);

                const decisionSteps = extractDecisionSteps(trace);
                const hasSafetyBlock = decisionSteps.some((d) => d.isBlocked);
                const combinedFactsCount = (trace.events ?? [])
                  .filter((e) => e.event_name === "CrossPaperFactSynthesis")
                  .reduce(
                    (sum, e) =>
                      sum +
                      Number((e.details as Record<string, unknown>)?.combined_facts_created ?? 0),
                    0
                  );
                const crawlDiscoveredCount = (trace.events ?? [])
                  .filter((e) => e.event_name === "ReferenceCrawlDiscovered")
                  .reduce(
                    (sum, e) =>
                      sum + Number((e.details as Record<string, unknown>)?.discovered_count ?? 0),
                    0
                  );
                const isSelected = selectedTrace?.trace_id === trace.trace_id;

                return (
                  <button
                    key={trace.trace_id}
                    type="button"
                    className={isSelected ? "trace-row obs-run-row active" : "trace-row obs-run-row"}
                    onClick={() => {
                      setSelectedTraceId(trace.trace_id);
                      setMobileDetailOpen(true);
                    }}
                  >
                    <div className="trace-row-top">
                      <span className="obs-run-action-title">{actionMeta.shortLabel}</span>
                      <span
                        className={`status-pill ${trace.status}`}
                        title={statusMeta.description}
                      >
                        {statusMeta.label}
                      </span>
                    </div>

                    <div className="obs-run-input">
                      {trace.input_summary || "(Background task)"}
                    </div>

                    <div className="trace-row-meta obs-run-footer">
                      <span
                        className="obs-run-agent"
                        title={`Agents involved: ${traceAgents.all
                          .map((a) => formatAgentLabel(a, agentsById))
                          .join(", ")}`}
                      >
                        {primaryAgentLabel}
                        {otherAgentsCount > 0 ? ` +${otherAgentsCount}` : ""}
                      </span>
                      <span className="obs-run-timing">
                        {formatDurationHuman(trace.duration_ms)} · {formatTimeShort(trace.started_at_ms)}
                      </span>
                    </div>

                    {(hasSafetyBlock || combinedFactsCount > 0 || crawlDiscoveredCount > 0) && (
                      <div className="obs-run-highlights">
                        {hasSafetyBlock && (
                          <span className="verify-pill bad">Safety check blocked</span>
                        )}
                        {combinedFactsCount > 0 && (
                          <span className="verify-pill ok">
                            {combinedFactsCount} combined fact{combinedFactsCount === 1 ? "" : "s"}
                          </span>
                        )}
                        {crawlDiscoveredCount > 0 && (
                          <span className="obs-micro-tag">
                            {crawlDiscoveredCount} cited paper
                            {crawlDiscoveredCount === 1 ? "" : "s"} found
                          </span>
                        )}
                      </div>
                    )}
                  </button>
                );
              })
            )}
          </div>

          {/* Right Pane: Selected Trace Detail */}
          <div className="trace-detail obs-run-detail">
            {!selectedTrace ? (
              <div className="obs-empty-card">
                <strong>Select a run on the left</strong>
                <p className="muted-sm">
                  Click any question, paper import, or background task to see a plain-English
                  walkthrough of every step.
                </p>
              </div>
            ) : (
              <>
                <button
                  type="button"
                  className="btn secondary btn-sm obs-mobile-back-btn"
                  onClick={() => setMobileDetailOpen(false)}
                >
                  ← Back to all runs
                </button>

                {(() => {
                  const actionMeta = getActionMeta(selectedTrace.action);
                  const statusMeta = getTraceStatusMeta(selectedTrace.status);
                  return (
                    <div className="trace-detail-head obs-detail-head">
                      <div>
                        <div className="obs-detail-title-row">
                          <h3>{actionMeta.label}</h3>
                          <span
                            className={`status-pill ${selectedTrace.status}`}
                            title={statusMeta.description}
                          >
                            {statusMeta.label}
                          </span>
                        </div>
                        <p className="obs-detail-action-desc">{actionMeta.description}</p>
                        <div className="obs-detail-meta-strip">
                          <span>
                            {new Date(selectedTrace.started_at_ms).toLocaleString()} ·{" "}
                            <strong>{formatDurationHuman(selectedTrace.duration_ms)}</strong>
                          </span>
                          <span className="muted-sm">
                            Run ID <code>{selectedTrace.trace_id}</code>
                          </span>
                        </div>
                        {selectedTraceAgents.all.length > 0 && (
                          <div className="trace-detail-agents-row">
                            <span className="muted-sm">Handled by:</span>
                            {selectedTraceAgents.all.map((aid) => (
                              <button
                                key={aid}
                                type="button"
                                className={`obs-agent-chip ${
                                  agentFilter === aid ? "is-filtered" : ""
                                }`}
                                title={`Click to filter runs by ${formatAgentLabel(aid, agentsById)}`}
                                onClick={() =>
                                  setAgentFilter((curr) => (curr === aid ? "all" : aid))
                                }
                              >
                                {formatAgentLabel(aid, agentsById)}
                                {aid === selectedTraceAgents.primary ? " (Lead)" : ""}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })()}

                {/* Friendly Failure Callout */}
                {(() => {
                  const failureReason = deriveFailureReason(selectedTrace);
                  const headline = describeTraceFailureHeadline(selectedTrace, failureReason);
                  if (!headline) return null;
                  return (
                    <div className="error-box obs-failure-callout" role="alert">
                      <strong>{headline.title}</strong>
                      <p style={{ margin: "0.25rem 0 0" }}>{headline.summary}</p>
                      {failureReason && (
                        <details className="obs-tech-drawer" style={{ marginTop: "0.4rem" }}>
                          <summary>Exact error message</summary>
                          <pre>{failureReason}</pre>
                        </details>
                      )}
                    </div>
                  );
                })()}

                {/* Compact Request -> Outcome Summary (keeps Execution Story above the fold!) */}
                <div className="obs-io-strip">
                  <div className="obs-io-box">
                    <span className="obs-io-label">What was requested</span>
                    <p className={`obs-io-text ${expandSummaries ? "is-expanded" : ""}`}>
                      {selectedTrace.input_summary || "—"}
                    </p>
                  </div>
                  <div className="obs-io-box">
                    <span className="obs-io-label">Outcome summary</span>
                    <p className={`obs-io-text ${expandSummaries ? "is-expanded" : ""}`}>
                      {selectedTrace.output_summary ||
                        (selectedTrace.status === "error"
                          ? "No final answer was produced before the error."
                          : "—")}
                    </p>
                  </div>
                  {((selectedTrace.input_summary?.length ?? 0) > 160 ||
                    (selectedTrace.output_summary?.length ?? 0) > 160) && (
                    <button
                      type="button"
                      className="text-toggle-btn obs-io-expand-btn"
                      onClick={() => setExpandSummaries((v) => !v)}
                    >
                      {expandSummaries ? "Show less" : "Read full request & outcome"}
                    </button>
                  )}
                </div>

                {/* Inner Trace Detail Tabs */}
                <div className="obs-detail-tabs-wrap">
                  <div
                    className="trace-detail-tabs"
                    role="tablist"
                    aria-label="Run inspection view"
                  >
                    <button
                      type="button"
                      className={traceDetailTab === "story" ? "seg-btn active" : "seg-btn"}
                      onClick={() => setTraceDetailTab("story")}
                    >
                      {DETAIL_TAB_EXPLAINERS.story.label}
                    </button>
                    <button
                      type="button"
                      className={traceDetailTab === "timeline" ? "seg-btn active" : "seg-btn"}
                      onClick={() => setTraceDetailTab("timeline")}
                    >
                      {DETAIL_TAB_EXPLAINERS.timeline.label}
                      {timeline ? ` (${timeline.entries.length})` : ""}
                    </button>
                    <button
                      type="button"
                      className={traceDetailTab === "context" ? "seg-btn active" : "seg-btn"}
                      onClick={() => setTraceDetailTab("context")}
                    >
                      {DETAIL_TAB_EXPLAINERS.context.label}
                      {activatedSkillsCount > 0 ? ` (${activatedSkillsCount} active)` : ""}
                    </button>
                    <button
                      type="button"
                      className={traceDetailTab === "raw" ? "seg-btn active" : "seg-btn"}
                      onClick={() => setTraceDetailTab("raw")}
                    >
                      {DETAIL_TAB_EXPLAINERS.raw.label} ({(selectedTrace.events ?? []).length})
                    </button>
                  </div>
                  <p className="muted-sm obs-detail-tab-hint">{activeDetailInfo.description}</p>
                </div>

                {/* 1. STEP-BY-STEP STORY */}
                {traceDetailTab === "story" && (
                  <ExecutionStoryView
                    trace={selectedTrace}
                    runtimeConfig={runtimeConfig}
                    agentsById={agentsById}
                  />
                )}

                {/* 2. SERVER LOGS (Trace + CloudWatch) */}
                {traceDetailTab === "timeline" && (
                  <div className="detail-section trace-inspector-panel obs-panel-card">
                    <div className="trace-panel-actions" style={{ marginBottom: "0.65rem" }}>
                      <span className="muted-sm">
                        {timeline?.cloudwatch_enabled
                          ? `Merged with live AWS CloudWatch logs (${timeline.cloudwatch_log_groups.length} log groups)`
                          : timeline?.cloudwatch_error
                            ? `CloudWatch logs unavailable (${timeline.cloudwatch_error})`
                            : "Chronological view of server, Decision Model, AI runtime, and tool events"}
                      </span>
                      <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                        <label
                          className="muted-sm"
                          style={{
                            display: "inline-flex",
                            gap: "0.3rem",
                            alignItems: "center",
                            cursor: "pointer",
                          }}
                        >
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
                              <th>Component</th>
                              <th>What Happened</th>
                            </tr>
                          </thead>
                          <tbody>
                            {timeline.entries.map((entry, idx) => {
                              const offsetSec = entry.offset_ms / 1000;
                              const offsetLabel =
                                offsetSec === 0
                                  ? "0.0 s"
                                  : `${offsetSec > 0 ? "+" : ""}${offsetSec.toFixed(1)} s`;
                              const srcInfo = formatTimelineSource(entry.source);
                              const friendlyEvent = explainTimelineEntryText(entry);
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
                                    <span
                                      className={`layer-pill ${srcInfo.cssClass}`}
                                      title={srcInfo.tooltip}
                                    >
                                      {srcInfo.label}
                                    </span>
                                  </td>
                                  <td className="e2e-event-cell">
                                    <div className="e2e-event-text">{friendlyEvent}</div>
                                    {entry.details && (
                                      <details className="e2e-event-details">
                                        <summary>Raw server log / traceback</summary>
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
                      <p className="muted-sm">No server log entries available for this run.</p>
                    ) : null}
                  </div>
                )}

                {/* 3. PROMPT & MEMORY */}
                {traceDetailTab === "context" && (
                  <>
                    {/* Loaded Skills */}
                    <details
                      className="detail-section trace-inspector-panel"
                      open={selectedTraceSkills.length > 0}
                    >
                      <summary className="trace-panel-summary">
                        <span className="trace-panel-title">
                          Workflow Skills ({activatedSkillsCount} activated of{" "}
                          {selectedTraceSkills.length} available)
                        </span>
                        <span className="trace-panel-meta">
                          {activatedSkillsCount > 0 ? (
                            <span className="layer-pill skill-activated">
                              {activatedSkillsCount} used in this run
                            </span>
                          ) : (
                            <span className="muted-sm">none activated</span>
                          )}
                        </span>
                      </summary>
                      <div className="trace-panel-body">
                        {selectedTraceSkills.length === 0 ? (
                          <p className="muted">
                            No specialized workflow skills were attached to this run.
                          </p>
                        ) : (
                          <div className="trace-skills-grid">
                            {selectedTraceSkills.map((skill, idx) => (
                              <div
                                key={`${skill.name}-${idx}`}
                                className={`trace-skill-card ${
                                  skill.status === "activated" ? "is-activated" : ""
                                }`}
                              >
                                <div className="trace-skill-head">
                                  <code className="trace-skill-name">{skill.name}</code>
                                  <span
                                    className={`layer-pill ${
                                      skill.status === "activated" ? "skill-activated" : "skill"
                                    }`}
                                  >
                                    {skill.status === "activated" ? "Active" : "Available"}
                                  </span>
                                </div>
                                {skill.description && (
                                  <p className="trace-skill-desc">{skill.description}</p>
                                )}
                                {skill.instructions && (
                                  <details className="trace-skill-instructions">
                                    <summary>Read skill instructions</summary>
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
                          AI Reasoning Notes ({selectedTraceThinkingSteps.length})
                        </span>
                        <span className="trace-panel-meta">
                          <span className="muted-sm">Internal planning notes captured during turns</span>
                        </span>
                      </summary>
                      <div className="trace-panel-body">
                        {selectedTraceThinkingSteps.length === 0 ? (
                          <p className="muted">
                            No internal reasoning notes were captured for this run.
                          </p>
                        ) : (
                          <div className="thinking-steps-stack">
                            {selectedTraceThinkingSteps.map((step, idx) => (
                              <div key={`${step.step}-${idx}`} className="thinking-step-card">
                                <div className="thinking-step-head">
                                  <span className="thinking-step-num">Note {step.step}</span>
                                  <span className="event-time">
                                    +{formatDurationHuman(step.timestamp_ms)}
                                  </span>
                                  <strong className="event-agent">
                                    {formatAgentLabel(step.agent_name, agentsById)}
                                  </strong>
                                  {step.cycle > 0 && (
                                    <span className="muted-sm">Turn {step.cycle}</span>
                                  )}
                                  {step.next_tools && step.next_tools.length > 0 && (
                                    <span className="layer-pill tool">
                                      Next: {step.next_tools.join(", ")}
                                    </span>
                                  )}
                                </div>
                                {step.text ? (
                                  <pre className="thinking-step-text">{step.text}</pre>
                                ) : step.redacted ? (
                                  <p className="muted">
                                    Reasoning summary was kept private by the AI provider.
                                  </p>
                                ) : (
                                  <p className="muted">(empty note)</p>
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
                          Agent Scratchpad Notebook ({selectedTraceNotebooks.length})
                        </span>
                        <span className="trace-panel-meta">
                          <span className="muted-sm">
                            {selectedTraceNotebooks.length > 0
                              ? `${selectedTraceNotebooks.length} saved`
                              : "empty"}
                          </span>
                        </span>
                      </summary>
                      <div className="trace-panel-body">
                        {selectedTraceNotebooks.length === 0 ? (
                          <p className="muted">
                            No scratchpad notes were written in this session.
                          </p>
                        ) : (
                          <div className="thinking-steps-stack">
                            {selectedTraceNotebooks.map(([nbName, nbContent]) => (
                              <div key={nbName} className="thinking-step-card">
                                <div className="thinking-step-head">
                                  <code className="trace-skill-name">{nbName}</code>
                                  <span className="muted-sm">
                                    {nbContent.length.toLocaleString()} chars
                                  </span>
                                </div>
                                <pre className="code-block">{nbContent || "(empty)"}</pre>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    </details>

                    {/* System Prompt (collapsed by default) */}
                    <details className="detail-section trace-inspector-panel" open={false}>
                      <summary className="trace-panel-summary">
                        <span className="trace-panel-title">System Instructions Sent to AI</span>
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
                                Full system prompt including active skill instructions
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
                            No system prompt recorded (this run completed without calling a chat
                            model).
                          </p>
                        )}
                      </div>
                    </details>

                    {/* Session State & Working Memory (collapsed by default) */}
                    <details className="detail-section trace-inspector-panel" open={false}>
                      <summary className="trace-panel-summary">
                        <span className="trace-panel-title">
                          Session State &amp; Working Memory (
                          {selectedTraceSessionStateKeys.length + selectedTraceStash.length})
                        </span>
                        <span className="trace-panel-meta">
                          <span className="muted-sm">Internal runtime state (advanced)</span>
                        </span>
                      </summary>
                      <div className="trace-panel-body">
                        {selectedTraceSessionStateKeys.length === 0 &&
                        selectedTraceStash.length === 0 ? (
                          <p className="muted">No session state variables were recorded.</p>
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
                                    {author && (
                                      <span className="topic-tag">
                                        by {formatAgentLabel(author, agentsById)}
                                      </span>
                                    )}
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

                {/* 4. TECHNICAL DATA (Raw Events, Metrics JSON, Sources) */}
                {traceDetailTab === "raw" && (
                  <>
                    {(selectedTrace.sources ?? []).length > 0 && (
                      <details className="detail-section trace-inspector-panel">
                        <summary className="trace-panel-summary">
                          <span className="trace-panel-title">
                            Retrieved Source Excerpts ({(selectedTrace.sources ?? []).length})
                          </span>
                        </summary>
                        <div className="trace-panel-body">
                          <ul className="verification-list">
                            {(selectedTrace.sources ?? []).map((s, idx) => (
                              <li key={idx} className="muted-sm">
                                <strong>{s.paper_title}</strong> (p. {s.page_number}): {s.excerpt}
                              </li>
                            ))}
                          </ul>
                        </div>
                      </details>
                    )}

                    {Object.keys(selectedTrace.metrics ?? {}).length > 0 && (
                      <details className="detail-section trace-inspector-panel">
                        <summary className="trace-panel-summary">
                          <span className="trace-panel-title">Raw Metrics (JSON)</span>
                        </summary>
                        <div className="trace-panel-body">
                          <pre className="code-block">
                            {JSON.stringify(selectedTrace.metrics, null, 2)}
                          </pre>
                        </div>
                      </details>
                    )}

                    <div className="detail-section">
                      <div className="event-section-head obs-raw-events-head">
                        <div>
                          <strong>
                            Event Log ({filteredSelectedTraceEvents.length} of{" "}
                            {(selectedTrace.events ?? []).length})
                          </strong>
                          <label className="obs-plumbing-toggle muted-sm">
                            <input
                              type="checkbox"
                              checked={hidePlumbingEvents}
                              onChange={(e) => setHidePlumbingEvents(e.target.checked)}
                            />
                            Hide internal loop plumbing
                          </label>
                        </div>
                        {selectedTraceEventAgents.length > 1 && (
                          <div className="agent-filter-chips">
                            <button
                              type="button"
                              className={eventAgentFilter === "all" ? "chip-btn active" : "chip-btn"}
                              onClick={() => setEventAgentFilter("all")}
                            >
                              All ({(selectedTrace.events ?? []).length})
                            </button>
                            {selectedTraceEventAgents.map(([aid, count]) => (
                              <button
                                key={aid}
                                type="button"
                                className={eventAgentFilter === aid ? "chip-btn active" : "chip-btn"}
                                onClick={() => setEventAgentFilter(aid)}
                              >
                                {formatAgentLabel(aid, agentsById)} ({count})
                              </button>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="event-timeline">
                        {filteredSelectedTraceEvents.length === 0 ? (
                          <p className="muted-sm">
                            No events match the current filter. Uncheck "Hide internal loop
                            plumbing" to inspect every low-level hook event.
                          </p>
                        ) : (
                          filteredSelectedTraceEvents.map((ev, idx) => {
                            const desc = describeTraceEvent(ev);
                            const decisionEv = isDecisionEvent(ev);
                            return (
                              <div
                                key={idx}
                                className={`event-item ${decisionEv ? "event-item-decision" : ""}`}
                              >
                                <div className="event-head">
                                  <span className="event-time">
                                    +{formatDurationHuman(ev.timestamp_ms)}
                                  </span>
                                  <span
                                    className={`verify-pill ${
                                      desc.tone === "ok"
                                        ? "ok"
                                        : desc.tone === "bad"
                                          ? "bad"
                                          : desc.tone === "warn"
                                            ? "warn"
                                            : ""
                                    }`}
                                  >
                                    {desc.badgeLabel}
                                  </span>
                                  <strong>{desc.title}</strong>
                                  <span className="obs-micro-tag">
                                    {formatAgentLabel(ev.agent_name, agentsById)}
                                  </span>
                                </div>
                                <p className="obs-raw-event-summary">{desc.summary}</p>
                                {Object.keys(ev.details || {}).length > 0 && (
                                  <details className="obs-tech-drawer">
                                    <summary>
                                      Technical JSON · <code>{ev.event_name}</code> ({ev.layer})
                                    </summary>
                                    <pre className="event-details">
                                      {JSON.stringify(ev.details, null, 2)}
                                    </pre>
                                  </details>
                                )}
                              </div>
                            );
                          })
                        )}
                      </div>
                    </div>
                  </>
                )}
              </>
            )}
          </div>
        </div>
      ) : subTab === "jobs" ? (
        <ObsJobsPanel
          jobs={filteredJobs}
          loading={jobsLoading}
          cancellingJobId={cancellingJobId}
          onCancelJob={(id) => void handleCancelJob(id)}
          onInspectJobTraces={handleInspectJobTraces}
        />
      ) : subTab === "agents" ? (
        <AgentsOverviewView
          overview={agentsOverview}
          loading={agentsLoading}
          error={agentsError}
          traces={traces}
          traceCountByAgent={traceCountByAgent}
          search={search}
          roleFilter={roleFilter}
          onSelectTracesForAgent={(agentId) => {
            setAgentFilter(agentId);
            setSubTab("traces");
            setMobileDetailOpen(false);
          }}
          onRefresh={() => void refreshAgentsOverview(true)}
        />
      ) : subTab === "decisions" ? (
        <div className="decision-feed">
          {filteredDecisionSteps.length === 0 ? (
            <div className="obs-empty-card">
              <strong>No automated safety or routing checks match this filter</strong>
              <p className="muted-sm">
                Ask a question or import a paper to see prompt-injection screening, skill selection,
                and PDF claim verification results here.
              </p>
            </div>
          ) : (
            filteredDecisionSteps.map((step) => (
              <DecisionStepCard
                key={step.id}
                step={step}
                showTraceContext
                onOpenTrace={(traceId) => {
                  setSelectedTraceId(traceId);
                  setSubTab("traces");
                  setTraceDetailTab("story");
                  setMobileDetailOpen(true);
                }}
              />
            ))
          )}
        </div>
      ) : (
        <div className="api-log-list">
          <div className="obs-api-scope-note" role="note">
            <div>
              <strong>Browser Network Log</strong> — Shows requests made by this browser tab only
              (clears when you refresh the page). For full AI execution traces and server logs, open
              Activity &amp; Traces.
            </div>
            <button
              type="button"
              className="btn secondary btn-sm"
              onClick={() => {
                setTraceDetailTab("timeline");
                setSubTab("traces");
              }}
            >
              Open Server Logs →
            </button>
          </div>
          {filteredApiLogs.length === 0 ? (
            <p className="muted">No API requests recorded in this browser session yet.</p>
          ) : (
            filteredApiLogs.map((log) => (
              <details key={log.id} className={`api-log-row ${log.ok ? "" : "api-log-err"}`}>
                <summary>
                  <span className={`status-pill ${log.ok ? "ok" : "error"}`}>{log.status}</span>
                  <strong className="api-method">{log.method}</strong>
                  <code className="api-path">{log.path}</code>
                  <span className="muted-sm">{formatDurationHuman(log.durationMs)}</span>
                  <span className="muted-sm">{formatTimeShort(log.timestampMs)}</span>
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

      {/* Utility Footer Drawer: Runtime & Infrastructure Config (keeps top clean & above-the-fold!) */}
      <details className="infra-config-panel obs-config-footer">
        <summary className="infra-config-summary">
          <span className="infra-config-title">
            System &amp; Runtime Settings ({totalVarCount} variables)
          </span>
          <span className="infra-config-pills">
            <span className="layer-pill">Region: {summaryRegion}</span>
            <span className="layer-pill tool">Provider: {summaryProvider}</span>
            <span className="layer-pill middleware">Main Model: {summaryModel}</span>
            <span className="layer-pill decision">Decision Model: {summaryDecisionModel}</span>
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
    </div>
  );
}

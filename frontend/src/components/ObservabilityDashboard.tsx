import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ApiCallLog,
  ExecutionTraceRecord,
  RuntimeConfigMap,
  clearApiCallLogs,
  getApiCallLogs,
  getRuntimeConfig,
  listTraces,
  subscribeApiCallLogs,
} from "../lib/api";
import { getAuthConfig, isCognitoConfigured } from "../lib/auth";

interface Props {
  accessToken: string | null;
  cognitoReady: boolean;
}

function formatTime(ms: number): string {
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function formatSectionLabel(key: string): string {
  return key
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function ObservabilityDashboard({ accessToken, cognitoReady }: Props) {
  const [subTab, setSubTab] = useState<"traces" | "api">("traces");
  const [traces, setTraces] = useState<ExecutionTraceRecord[]>([]);
  const [runtimeConfig, setRuntimeConfig] = useState<RuntimeConfigMap | null>(null);
  const [apiLogs, setApiLogs] = useState<ApiCallLog[]>(() => getApiCallLogs());
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);

  const [statusFilter, setStatusFilter] = useState<"all" | "ok" | "issues">("all");
  const [actionFilter, setActionFilter] = useState<string>("all");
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
  const summaryProvider = String(
    runtimeConfig?.model_and_agent?.model_provider ?? "—"
  );
  const totalVarCount = Object.values(combinedInfraConfig).reduce(
    (acc, group) => acc + Object.keys(group).length,
    0
  );

  const filteredTraces = useMemo(() => {
    const q = search.trim().toLowerCase();
    return traces.filter((t) => {
      if (statusFilter === "ok" && t.status !== "ok") return false;
      if (statusFilter === "issues" && t.status === "ok") return false;
      if (actionFilter !== "all" && t.action !== actionFilter) return false;
      if (q) {
        const hay = `${t.trace_id} ${t.action} ${t.input_summary} ${t.output_summary} ${t.error ?? ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [traces, statusFilter, actionFilter, search]);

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

  const errorTraceCount = traces.filter((t) => t.status !== "ok").length;
  const failedApiCount = apiLogs.filter((l) => !l.ok).length;
  const avgDuration =
    traces.length > 0
      ? Math.round(traces.reduce((acc, t) => acc + t.duration_ms, 0) / traces.length)
      : 0;

  return (
    <div className="obs-root">
      <div className="obs-kpis">
        <div className="kpi-card">
          <span className="kpi-label">Agent Traces</span>
          <strong className="kpi-value">{traces.length}</strong>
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
            <option value="issues">Errors / Rejected</option>
          </select>

          {subTab === "traces" && (
            <select value={actionFilter} onChange={(e) => setActionFilter(e.target.value)}>
              <option value="all">All actions</option>
              <option value="ask">ask</option>
              <option value="ingest_link">ingest_link</option>
              <option value="ingest_upload">ingest_upload</option>
            </select>
          )}

          <input
            type="search"
            placeholder="Search traces, errors, paths..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />

          {subTab === "traces" ? (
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
              filteredTraces.map((trace) => (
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
                    <span className="muted-sm">{trace.duration_ms} ms</span>
                  </div>
                  <div className="trace-row-input">{trace.input_summary || "(empty input)"}</div>
                  <div className="trace-row-meta">
                    <span>{formatTime(trace.started_at_ms)}</span>
                    <span>{trace.events.length} events</span>
                  </div>
                </button>
              ))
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

                {Object.keys(selectedTrace.metrics).length > 0 && (
                  <details className="detail-section">
                    <summary>Metrics</summary>
                    <pre className="code-block">
                      {JSON.stringify(selectedTrace.metrics, null, 2)}
                    </pre>
                  </details>
                )}

                {selectedTrace.sources.length > 0 && (
                  <details className="detail-section">
                    <summary>Sources ({selectedTrace.sources.length})</summary>
                    <ul>
                      {selectedTrace.sources.map((s, idx) => (
                        <li key={idx}>
                          <strong>{s.paper_title}</strong> (p. {s.page_number}): {s.excerpt}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}

                <div className="detail-section">
                  <strong>Agent Loop Events ({selectedTrace.events.length})</strong>
                  <div className="event-timeline">
                    {selectedTrace.events.map((ev, idx) => (
                      <div key={idx} className="event-item">
                        <div className="event-head">
                          <span className="event-time">+{Math.round(ev.timestamp_ms)} ms</span>
                          <span className={`layer-pill ${ev.layer}`}>{ev.layer}</span>
                          <strong className="event-agent">{ev.agent_name}</strong>
                          <code className="event-name">{ev.event_name}</code>
                        </div>
                        {Object.keys(ev.details || {}).length > 0 && (
                          <pre className="event-details">
                            {JSON.stringify(ev.details, null, 2)}
                          </pre>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>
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

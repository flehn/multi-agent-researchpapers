import { useCallback, useEffect, useState } from "react";
import {
  MessageQueueSpec,
  MessageQueuesOverviewResponse,
  QueueEventTypeSpec,
  getAdminQueues,
} from "../lib/api";
import { formatTimeShort } from "../lib/observabilityDescriptions";

interface Props {
  accessToken: string | null;
}

function formatRetention(seconds?: number | null, days?: number | null): string {
  if (typeof seconds === "number" && seconds > 0) {
    const d = Math.round(seconds / 86400);
    return d >= 1 ? `${d} day${d === 1 ? "" : "s"}` : `${seconds}s`;
  }
  if (typeof days === "number" && days > 0) {
    return `${days} day${days === 1 ? "" : "s"}`;
  }
  return "—";
}

export function MessageQueuesPage({ accessToken }: Props) {
  const [data, setData] = useState<MessageQueuesOverviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedQueueId, setSelectedQueueId] = useState<string>("ingestion_queue");
  const [selectedEventTaskType, setSelectedEventTaskType] = useState<string>("acquire_paper");

  const loadQueues = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const overview = await getAdminQueues(accessToken);
      setData(overview);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load message queues.");
    } finally {
      setLoading(false);
    }
  }, [accessToken]);

  useEffect(() => {
    void loadQueues();
  }, [loadQueues]);

  const queues = data?.queues ?? [];
  const activeQueues = queues.filter((q) => q.status !== "not_provisioned");
  const inactiveServices = queues.filter((q) => q.status === "not_provisioned");
  const selectedQueue: MessageQueueSpec | null =
    queues.find((q) => q.queue_id === selectedQueueId) ?? activeQueues[0] ?? queues[0] ?? null;

  const selectedEvent: QueueEventTypeSpec | null =
    selectedQueue?.event_types.find((e) => e.task_type === selectedEventTaskType) ??
    selectedQueue?.event_types[0] ??
    null;

  const mainQueue = queues.find((q) => q.queue_id === "ingestion_queue");
  const crawlQueue = queues.find((q) => q.queue_id === "reference_crawl_queue");
  const dlqQueue = queues.find((q) => q.queue_id === "ingestion_dlq");

  const extractMaxConcurrency = (note?: string | null): string | null => {
    if (!note) return null;
    const m = note.match(/max_concurrency=(\d+)/);
    return m ? m[1] : null;
  };
  const mainConcurrency = extractMaxConcurrency(mainQueue?.concurrency_note) ?? "3";
  const crawlConcurrency = extractMaxConcurrency(crawlQueue?.concurrency_note) ?? "2";

  return (
    <div className="admin-queues-page">
      <div className="admin-section-header">
        <div>
          <span className="admin-kicker">Messaging Infrastructure · SQS, DLQ &amp; Pub/Sub Audit</span>
          <h2>Message Queues &amp; Async Event Flow</h2>
          <p className="muted">
            Live topology of all provisioned queues (fast-lane SQS, dedicated reference-crawl SQS,
            and shared DLQ) and messaging services (SNS, EventBridge, DynamoDB Streams), including
            queue depths, timeout invariants, and every event schema carried across the platform.
          </p>
        </div>
        <div className="admin-header-actions">
          {data && (
            <span className="admin-env-pill">
              {data.environment} · {data.aws_region} ·{" "}
              {data.async_mode === "sqs_lambda" ? "SQS + Lambda" : "Local Background Fallback"}
            </span>
          )}
          <button
            type="button"
            className="btn secondary"
            onClick={() => void loadQueues()}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh Live Metrics"}
          </button>
        </div>
      </div>

      {error && (
        <div className="banner-error" role="alert">
          <span>{error}</span>
        </div>
      )}

      {loading && !data && <div className="loop-loading-box">Loading message queue telemetry…</div>}

      {data && (
        <>
          {/* Visual Topology Flow */}
          <section className="queue-topology-card" aria-label="Message queue topology">
            <div className="queue-topology-head">
              <h3>End-to-End Queue Topology</h3>
              <span className="muted">
                Updated {formatTimeShort(data.generated_at_ms)}
              </span>
            </div>

            <div className="queue-flow-diagram">
              <div className="queue-flow-col">
                <span className="queue-flow-kicker">Producers</span>
                <div className="queue-flow-box">
                  <strong>Edge BFF (Rust Lambda)</strong>
                  <span>/papers/ingest-async, /ingest-batch, /crawl-references</span>
                </div>
                <div className="queue-flow-box">
                  <strong>AgentCore Runtime</strong>
                  <span>enqueue_paper_downloads, extract_facts, cross_paper_synthesis, challenge_facts</span>
                </div>
                <div className="queue-flow-box">
                  <strong>Worker Self Fan-Out</strong>
                  <span>Staggered acquire_paper &amp; next-hop crawl_references → Crawl Queue</span>
                </div>
              </div>

              <div className="queue-flow-arrow" aria-hidden="true">→</div>

              <div className="queue-flow-col center">
                <span className="queue-flow-kicker">SQS Queues (Fast Lane + Reference Crawl Lane)</span>
                {mainQueue && (
                  <button
                    type="button"
                    className={
                      selectedQueue?.queue_id === "ingestion_queue"
                        ? "queue-node-card active"
                        : "queue-node-card"
                    }
                    onClick={() => setSelectedQueueId("ingestion_queue")}
                  >
                    <div className="queue-node-top">
                      <span className="queue-service-tag sqs">
                        SQS Fast Lane · {mainConcurrency} Workers
                      </span>
                      <span className={`queue-status-pill ${mainQueue.status}`}>
                        {mainQueue.status === "active" ? "Active" : "Local Mode"}
                      </span>
                    </div>
                    <strong>{mainQueue.name}</strong>
                    <div className="queue-metrics-mini">
                      <div>
                        <span>Visible</span>
                        <strong>{mainQueue.live_metrics.messages_visible ?? "—"}</strong>
                      </div>
                      <div>
                        <span>In-Flight</span>
                        <strong>{mainQueue.live_metrics.messages_in_flight ?? "—"}</strong>
                      </div>
                      <div>
                        <span>Delayed</span>
                        <strong>{mainQueue.live_metrics.messages_delayed ?? "—"}</strong>
                      </div>
                    </div>
                    <span className="queue-node-foot">
                      {mainQueue.event_types.length} event types · Visibility{" "}
                      {mainQueue.configured_visibility_timeout_s ?? 360}s · Retention{" "}
                      {formatRetention(
                        mainQueue.live_metrics.retention_period_s,
                        mainQueue.configured_retention_days
                      )}
                    </span>
                  </button>
                )}

                {crawlQueue && (
                  <button
                    type="button"
                    className={
                      selectedQueue?.queue_id === "reference_crawl_queue"
                        ? "queue-node-card crawl active"
                        : "queue-node-card crawl"
                    }
                    onClick={() => setSelectedQueueId("reference_crawl_queue")}
                  >
                    <div className="queue-node-top">
                      <span className="queue-service-tag crawl">
                        SQS Crawl Lane · {crawlConcurrency} Workers
                      </span>
                      <span className={`queue-status-pill ${crawlQueue.status}`}>
                        {crawlQueue.status === "active" ? "Active" : "Local Mode"}
                      </span>
                    </div>
                    <strong>{crawlQueue.name}</strong>
                    <div className="queue-metrics-mini">
                      <div>
                        <span>Visible</span>
                        <strong>{crawlQueue.live_metrics.messages_visible ?? "—"}</strong>
                      </div>
                      <div>
                        <span>In-Flight</span>
                        <strong>{crawlQueue.live_metrics.messages_in_flight ?? "—"}</strong>
                      </div>
                      <div>
                        <span>Delayed</span>
                        <strong>{crawlQueue.live_metrics.messages_delayed ?? "—"}</strong>
                      </div>
                    </div>
                    <span className="queue-node-foot">
                      Unlimited pending crawls · Visibility{" "}
                      {crawlQueue.configured_visibility_timeout_s ?? 360}s · Retention{" "}
                      {formatRetention(
                        crawlQueue.live_metrics.retention_period_s,
                        crawlQueue.configured_retention_days
                      )}
                    </span>
                  </button>
                )}

                <div className="queue-dlq-branch">
                  <span className="queue-dlq-arrow">↳ Shared redrive after 3 failed receives</span>
                  {dlqQueue && (
                    <button
                      type="button"
                      className={
                        selectedQueue?.queue_id === "ingestion_dlq"
                          ? "queue-node-card dlq active"
                          : "queue-node-card dlq"
                      }
                      onClick={() => setSelectedQueueId("ingestion_dlq")}
                    >
                      <div className="queue-node-top">
                        <span className="queue-service-tag dlq">SQS DLQ</span>
                        <span
                          className={
                            (dlqQueue.live_metrics.messages_visible ?? 0) > 0
                              ? "queue-status-pill warn"
                              : `queue-status-pill ${dlqQueue.status}`
                          }
                        >
                          {(dlqQueue.live_metrics.messages_visible ?? 0) > 0
                            ? `${dlqQueue.live_metrics.messages_visible} Dead Letter(s)`
                            : "Healthy (0)"}
                        </span>
                      </div>
                      <strong>{dlqQueue.name}</strong>
                      <span className="queue-node-foot">
                        14-day retention · Manual forensic inspection &amp; replay
                      </span>
                    </button>
                  )}
                </div>
              </div>

              <div className="queue-flow-arrow" aria-hidden="true">→</div>

              <div className="queue-flow-col">
                <span className="queue-flow-kicker">Consumer &amp; Execution</span>
                <div className="queue-flow-box consumer">
                  <strong>Batch Ingestion Worker (Lambda)</strong>
                  <span>
                    batch_size=1 · {mainConcurrency} fast-lane + {crawlConcurrency} crawl workers · partial batch failures
                  </span>
                </div>
                <div className="queue-flow-box">
                  <strong>AgentCore Runtime Actions</strong>
                  <span>acquire_paper · crawl_references · extract_facts · cross_paper_synthesis · challenge_facts</span>
                </div>
                <div className="queue-flow-box">
                  <strong>Idempotency State (DynamoDB)</strong>
                  <span>BATCHJOB_CRAWLED# · BATCHJOB_DEDUP# · atomic active_count</span>
                </div>
              </div>
            </div>
          </section>

          {/* Timeout Chain Invariant */}
          <section className="queue-timeout-card">
            <h3>Timeout Chain Invariant (Innermost &lt; Outermost)</h3>
            <div className="queue-timeout-strip">
              {data.timeout_chain.map((step, idx) => (
                <div key={step.component} className="queue-timeout-step">
                  <div className="queue-timeout-step-top">
                    <span className="queue-timeout-sec">{step.timeout_s}s</span>
                    <strong>{step.component}</strong>
                  </div>
                  <code>{step.setting}</code>
                  <p className="muted">{step.role}</p>
                  {idx < data.timeout_chain.length - 1 && (
                    <span className="queue-timeout-lt" aria-hidden="true">&lt;</span>
                  )}
                </div>
              ))}
            </div>
          </section>

          {/* Selected Queue Detail & Event Catalog */}
          {selectedQueue && (
            <section className="queue-detail-card">
              <div className="queue-detail-head">
                <div>
                  <div className="queue-detail-badges">
                    <span className={`queue-service-tag ${selectedQueue.kind === "sqs_dlq" ? "dlq" : "sqs"}`}>
                      {selectedQueue.service}
                    </span>
                    <span className={`queue-status-pill ${selectedQueue.status}`}>
                      {selectedQueue.status}
                    </span>
                  </div>
                  <h3>{selectedQueue.name}</h3>
                  <p className="muted">{selectedQueue.description}</p>
                </div>
                {selectedQueue.queue_url && (
                  <code className="queue-url-box">{selectedQueue.queue_url}</code>
                )}
              </div>

              {selectedQueue.live_metrics.error && (
                <div className="queue-warn-banner">
                  Live SQS GetQueueAttributes note: {selectedQueue.live_metrics.error}
                </div>
              )}

              <div className="queue-meta-grid">
                <div>
                  <span className="queue-meta-label">Encryption</span>
                  <strong>{selectedQueue.encryption || "—"}</strong>
                </div>
                <div>
                  <span className="queue-meta-label">Concurrency / Consumer Policy</span>
                  <strong>{selectedQueue.concurrency_note || "—"}</strong>
                </div>
                <div>
                  <span className="queue-meta-label">Max Receive Before DLQ</span>
                  <strong>
                    {selectedQueue.live_metrics.max_receive_count ??
                      selectedQueue.configured_max_receive_count ??
                      "—"}
                  </strong>
                </div>
                <div>
                  <span className="queue-meta-label">Visibility / Retention</span>
                  <strong>
                    {selectedQueue.live_metrics.visibility_timeout_s ??
                      selectedQueue.configured_visibility_timeout_s ??
                      "—"}
                    s /{" "}
                    {formatRetention(
                      selectedQueue.live_metrics.retention_period_s,
                      selectedQueue.configured_retention_days
                    )}
                  </strong>
                </div>
              </div>

              {/* Event Types in this Queue */}
              {selectedQueue.event_types.length > 0 && (
                <div className="queue-events-section">
                  <h4>
                    Event / Message Types in <code>{selectedQueue.name}</code> (
                    {selectedQueue.event_types.length})
                  </h4>
                  <div className="queue-event-tabs" role="tablist">
                    {selectedQueue.event_types.map((ev) => (
                      <button
                        key={ev.task_type}
                        type="button"
                        role="tab"
                        aria-selected={selectedEvent?.task_type === ev.task_type}
                        className={
                          selectedEvent?.task_type === ev.task_type
                            ? "queue-event-tab active"
                            : "queue-event-tab"
                        }
                        onClick={() => setSelectedEventTaskType(ev.task_type)}
                      >
                        <code>{ev.task_type}</code>
                        <span>{ev.display_name}</span>
                      </button>
                    ))}
                  </div>

                  {selectedEvent && (
                    <div className="queue-event-detail">
                      <div className="queue-event-detail-main">
                        <div className="queue-event-header">
                          <h5>
                            {selectedEvent.display_name} (<code>task_type="{selectedEvent.task_type}"</code>)
                          </h5>
                          {selectedEvent.target_agent && selectedEvent.target_agent !== "n/a" && (
                            <span className="loop-pill-hook">
                              Target Agent: {selectedEvent.target_agent}
                            </span>
                          )}
                        </div>
                        <p>{selectedEvent.description}</p>

                        <div className="queue-event-props">
                          <div>
                            <span className="queue-meta-label">Producers</span>
                            <ul>
                              {selectedEvent.producers.map((p) => (
                                <li key={p}>{p}</li>
                              ))}
                            </ul>
                          </div>
                          <div>
                            <span className="queue-meta-label">Consumer &amp; Action</span>
                            <p>
                              {selectedEvent.consumer}
                              {selectedEvent.target_action &&
                                selectedEvent.target_action !== "n/a" && (
                                  <>
                                    {" "}
                                    → <code>action="{selectedEvent.target_action}"</code>
                                  </>
                                )}
                            </p>
                          </div>
                          <div>
                            <span className="queue-meta-label">Idempotency &amp; Deduplication</span>
                            <p>{selectedEvent.idempotency}</p>
                          </div>
                          <div>
                            <span className="queue-meta-label">Retry &amp; Failure Behavior</span>
                            <p>{selectedEvent.retry_policy}</p>
                          </div>
                        </div>

                        {selectedEvent.chains_to.length > 0 && (
                          <div className="queue-chains-row">
                            <span className="queue-meta-label">Chains Follow-Up Events:</span>
                            {selectedEvent.chains_to.map((c) => (
                              <span key={c} className="loop-tool-pill">
                                → {c}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>

                      <div className="queue-event-schema">
                        <span className="queue-meta-label">Message Body JSON Schema</span>
                        <pre className="loop-json-pre">
                          {JSON.stringify(selectedEvent.payload_schema, null, 2)}
                        </pre>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}

          {/* Other Messaging Services Audit (SNS, EventBridge, DynamoDB Streams) */}
          <section className="queue-services-audit">
            <h3>Other AWS Messaging Services (SNS, EventBridge, DynamoDB Streams)</h3>
            <div className="queue-inactive-grid">
              {inactiveServices.map((svc) => (
                <div key={svc.queue_id} className="queue-inactive-card">
                  <div className="queue-node-top">
                    <span className="queue-service-tag muted">{svc.service}</span>
                    <span className="queue-status-pill not_provisioned">Not Provisioned</span>
                  </div>
                  <strong>{svc.name}</strong>
                  <p className="muted">{svc.description}</p>
                  <span className="queue-node-foot">{svc.concurrency_note}</span>
                </div>
              ))}
            </div>
          </section>

          {/* Recent Queue-Driven Jobs */}
          <section className="queue-jobs-card">
            <h3>Recent Queue-Driven Jobs ({data.recent_jobs.length})</h3>
            {data.recent_jobs.length === 0 ? (
              <p className="muted">No batch download or reference crawl jobs recorded yet.</p>
            ) : (
              <div className="admin-table-wrap">
                <table className="admin-table">
                  <thead>
                    <tr>
                      <th>Job</th>
                      <th>Type</th>
                      <th>Status</th>
                      <th>Progress (Queued / Running / Done / Failed)</th>
                      <th>Updated</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent_jobs.map((job) => (
                      <tr key={job.job_id}>
                        <td>
                          <strong>{job.seed_title || job.job_id}</strong>
                          <div className="muted">
                            <code>{job.job_id}</code>
                          </div>
                        </td>
                        <td>
                          <code>{job.job_type}</code>
                        </td>
                        <td>
                          <span className={`queue-status-pill ${job.status}`}>{job.status}</span>
                        </td>
                        <td>
                          {job.queued} queued · {job.running} running · {job.completed} done ·{" "}
                          {job.failed} failed (total {job.total})
                        </td>
                        <td>{formatTimeShort(job.updated_at_ms || job.created_at_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

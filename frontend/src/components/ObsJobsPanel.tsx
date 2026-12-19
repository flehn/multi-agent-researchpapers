import type { BatchIngestionJob } from "../lib/api";
import {
  JOB_ITEM_STATUS_META,
  JOB_STATUS_META,
  JOB_TYPE_META,
} from "../lib/observabilityDescriptions";

interface Props {
  jobs: BatchIngestionJob[];
  loading: boolean;
  cancellingJobId: string | null;
  onCancelJob: (jobId: string) => void;
  onInspectJobTraces: (jobId: string) => void;
}

function formatJobTimestamp(job: BatchIngestionJob): string {
  const raw = job.updated_at_ms || job.created_at_ms || job.updated_at || job.created_at;
  if (typeof raw === "number" && raw > 0) {
    return new Date(raw).toLocaleString();
  }
  if (typeof raw === "string" && raw.trim()) {
    const parsed = Date.parse(raw);
    return Number.isNaN(parsed) ? raw : new Date(parsed).toLocaleString();
  }
  return "—";
}

function buildJobOutcomeSentence(job: BatchIngestionJob, doneCount: number, totalDispatched: number): string {
  const saved = job.saved_count ?? 0;
  const dupes = job.duplicate_count ?? 0;
  const paywalled = job.paywalled_count ?? 0;
  const failed = job.failed_count ?? 0;
  const rejected = job.rejected_count ?? 0;
  const inFlight = (job.processing_count ?? 0) + (job.queued_count ?? 0);

  if (totalDispatched === 0) {
    return job.job_type === "reference_crawl"
      ? "Reading the seed paper's bibliography to find cited open-access papers..."
      : "No downloadable paper entries were queued in this job.";
  }

  const parts: string[] = [];
  if (saved > 0) parts.push(`${saved} saved to your library`);
  if (dupes > 0) parts.push(`${dupes} already in library`);
  if (inFlight > 0) parts.push(`${inFlight} still running`);
  if (paywalled > 0) parts.push(`${paywalled} behind paywalls`);
  if (rejected > 0) parts.push(`${rejected} skipped as non-papers`);
  if (failed > 0) parts.push(`${failed} failed`);

  if (parts.length === 0) {
    return `${doneCount} of ${totalDispatched} papers processed.`;
  }
  return parts.join(" · ") + ".";
}

export function ObsJobsPanel({
  jobs,
  loading,
  cancellingJobId,
  onCancelJob,
  onInspectJobTraces,
}: Props) {
  if (loading && jobs.length === 0) {
    return <p className="muted">Loading background download and reference-crawl jobs…</p>;
  }

  return (
    <div className="obs-jobs-view">
      <div className="obs-job-types-legend">
        <div className="obs-legend-card">
          <strong>{JOB_TYPE_META.reading_list.label}</strong>
          <span>{JOB_TYPE_META.reading_list.description}</span>
        </div>
        <div className="obs-legend-card">
          <strong>{JOB_TYPE_META.reference_crawl.label}</strong>
          <span>{JOB_TYPE_META.reference_crawl.description}</span>
        </div>
      </div>

      {jobs.length === 0 ? (
        <div className="obs-empty-card">
          <strong>No background jobs match your current filter.</strong>
          <p className="muted-sm">
            Upload a reading list or start a reference crawl from the Papers page to track live
            background progress here.
          </p>
        </div>
      ) : (
        <div className="obs-jobs-grid">
          {jobs.map((job) => {
            const isCrawl = job.job_type === "reference_crawl";
            const typeMeta = isCrawl ? JOB_TYPE_META.reference_crawl : JOB_TYPE_META.reading_list;
            const effectiveStatus = job.cancelled ? "cancelled" : job.status;
            const statusMeta = JOB_STATUS_META[effectiveStatus] ?? JOB_STATUS_META.queued;

            const seedTitle =
              job.seed_title || job.seed_paper_title || job.filename || `Job ${job.job_id}`;
            const totalDispatched = job.total_dispatched ?? job.total_items ?? 0;
            const doneCount =
              (job.saved_count ?? 0) +
              (job.duplicate_count ?? 0) +
              (job.paywalled_count ?? 0) +
              (job.rejected_count ?? 0) +
              (job.failed_count ?? 0) +
              (job.cancelled_count ?? 0);

            // Compute progress against dispatched items so finished reading lists always reach 100%
            const isRunning =
              (job.status === "running" || job.status === "queued") && !job.cancelled;
            const pct =
              totalDispatched > 0
                ? Math.min(100, Math.round((doneCount / totalDispatched) * 100))
                : isRunning
                  ? 8
                  : 100;

            const statusPillTone =
              statusMeta.tone === "ok"
                ? "ok"
                : statusMeta.tone === "bad"
                  ? "error"
                  : statusMeta.tone === "warn"
                    ? "rejected"
                    : "paywalled";

            return (
              <article key={job.job_id} className="obs-job-card">
                <div className="obs-job-head">
                  <div className="obs-job-title-block">
                    <div className="obs-job-kicker-row">
                      <span
                        className={`status-pill ${statusPillTone}`}
                        title={statusMeta.description}
                      >
                        {statusMeta.label}
                      </span>
                      <span className="obs-micro-tag" title={typeMeta.description}>
                        {typeMeta.label}
                      </span>
                      <code className="muted-sm">#{job.job_id}</code>
                    </div>
                    <h4 className="obs-job-title" title={seedTitle}>
                      {seedTitle}
                    </h4>
                    <p className="obs-job-summary-line">
                      {buildJobOutcomeSentence(job, doneCount, totalDispatched)}
                    </p>
                    <span className="muted-sm">
                      Updated {formatJobTimestamp(job)}
                      {isCrawl && job.max_depth !== undefined
                        ? ` · Citation depth ${job.current_depth ?? 0} of ${job.max_depth}`
                        : ""}
                      {isCrawl && job.max_papers !== undefined
                        ? ` · Crawl limit: ${job.max_papers} papers`
                        : ""}
                    </span>
                  </div>

                  <div className="obs-job-actions">
                    <button
                      type="button"
                      className="btn secondary btn-sm"
                      onClick={() => onInspectJobTraces(job.job_id)}
                    >
                      View Related Runs →
                    </button>
                    {isRunning && (
                      <button
                        type="button"
                        className="btn danger btn-sm"
                        disabled={cancellingJobId === job.job_id}
                        onClick={() => onCancelJob(job.job_id)}
                      >
                        {cancellingJobId === job.job_id ? "Stopping…" : "Stop Job"}
                      </button>
                    )}
                  </div>
                </div>

                <div className="obs-job-progress">
                  <div className="obs-job-progress-track">
                    <div
                      className={`obs-job-progress-fill status-${effectiveStatus}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="muted-sm">
                    {doneCount} of {totalDispatched} papers finished ({pct}%)
                  </span>
                </div>

                <div className="obs-job-stats">
                  <span className="verify-pill ok" title={JOB_ITEM_STATUS_META.saved.description}>
                    Saved: {job.saved_count ?? 0}
                  </span>
                  {(job.processing_count ?? 0) > 0 && (
                    <span
                      className="decision-pill"
                      title={JOB_ITEM_STATUS_META.processing.description}
                    >
                      Downloading: {job.processing_count}
                    </span>
                  )}
                  {(job.queued_count ?? 0) > 0 && (
                    <span className="decision-pill" title={JOB_ITEM_STATUS_META.queued.description}>
                      Queued: {job.queued_count}
                    </span>
                  )}
                  {(job.duplicate_count ?? 0) > 0 && (
                    <span
                      className="decision-pill"
                      title={JOB_ITEM_STATUS_META.duplicate.description}
                    >
                      Already in Library: {job.duplicate_count}
                    </span>
                  )}
                  {(job.paywalled_count ?? 0) > 0 && (
                    <span
                      className="verify-pill warn"
                      title={JOB_ITEM_STATUS_META.paywalled.description}
                    >
                      Paywalled: {job.paywalled_count}
                    </span>
                  )}
                  {(job.rejected_count ?? 0) > 0 && (
                    <span
                      className="verify-pill warn"
                      title={JOB_ITEM_STATUS_META.rejected.description}
                    >
                      Rejected: {job.rejected_count}
                    </span>
                  )}
                  {(job.failed_count ?? 0) > 0 && (
                    <span
                      className="verify-pill bad"
                      title={JOB_ITEM_STATUS_META.failed.description}
                    >
                      Failed: {job.failed_count}
                    </span>
                  )}
                  {(job.cancelled_count ?? 0) > 0 && (
                    <span
                      className="decision-pill"
                      title={JOB_ITEM_STATUS_META.cancelled.description}
                    >
                      Cancelled: {job.cancelled_count}
                    </span>
                  )}
                </div>

                {Array.isArray(job.items) && job.items.length > 0 && (
                  <details className="obs-job-items-drawer">
                    <summary>
                      See {job.items.length} paper{job.items.length === 1 ? "" : "s"} in this job
                    </summary>
                    <div className="obs-job-items-list">
                      {job.items.slice(0, 40).map((item) => {
                        const itemMeta =
                          JOB_ITEM_STATUS_META[item.status] ?? JOB_ITEM_STATUS_META.queued;
                        const itemPillTone =
                          itemMeta.tone === "ok"
                            ? "ok"
                            : itemMeta.tone === "bad"
                              ? "error"
                              : "paywalled";
                        return (
                          <div key={item.item_id} className="obs-job-item-row">
                            <span
                              className={`status-pill ${itemPillTone}`}
                              title={itemMeta.description}
                            >
                              {itemMeta.label}
                            </span>
                            <span
                              className="obs-job-item-title"
                              title={item.saved_title || item.title || item.url}
                            >
                              {item.saved_title || item.title || item.url || item.arxiv_id}
                            </span>
                            {isCrawl && item.depth !== undefined && (
                              <span className="muted-sm">Depth {item.depth}</span>
                            )}
                            {item.message && (
                              <span className="obs-job-item-msg">{item.message}</span>
                            )}
                          </div>
                        );
                      })}
                      {job.items.length > 40 && (
                        <p className="muted-sm">
                          Showing first 40 of {job.items.length} papers.
                        </p>
                      )}
                    </div>
                  </details>
                )}
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}

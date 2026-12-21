import type { BatchIngestionJob } from "./api";

/** Delay after a completed poll before scheduling the next one (non-overlapping). */
export const BATCH_JOB_POLL_INTERVAL_MS = 6000;
/** Minimum number of jobs requested per single-request poll. */
export const BATCH_JOB_POLL_MIN_LIMIT = 20;
/** Matches backend GET /api/ingestion-jobs max limit (clamp 1..50). */
export const BATCH_JOB_POLL_MAX_LIMIT = 50;

export function computeBatchJobPollLimit(activeJobCount: number): number {
  const desired = Math.max(BATCH_JOB_POLL_MIN_LIMIT, activeJobCount);
  return Math.min(BATCH_JOB_POLL_MAX_LIMIT, Math.max(1, desired));
}

export function mergePolledBatchJobs(
  prev: BatchIngestionJob[],
  fresh: BatchIngestionJob[]
): { next: BatchIngestionJob[]; savedIncreased: boolean } {
  if (fresh.length === 0) {
    return { next: prev, savedIncreased: false };
  }
  const byId = new Map<string, BatchIngestionJob>();
  for (const job of fresh) {
    byId.set(job.job_id, job);
  }
  let savedIncreased = false;
  const next = prev.map((existing) => {
    const updated = byId.get(existing.job_id);
    if (!updated) return existing;
    if (updated.saved_count > existing.saved_count) {
      savedIncreased = true;
    }
    return updated;
  });
  return { next, savedIncreased };
}

export interface BatchJobPollingOptions {
  activeJobCount: number;
  fetchJobs: (limit: number) => Promise<BatchIngestionJob[]>;
  onJobs: (jobs: BatchIngestionJob[]) => void;
  intervalMs?: number;
  getVisibilityState?: () => DocumentVisibilityState;
  addVisibilityListener?: (cb: () => void) => () => void;
}

/**
 * Poll active batch/crawl jobs using a single `GET /api/ingestion-jobs` request
 * on a non-overlapping `setTimeout` chain, pausing while the tab is hidden.
 *
 * Prevents the N+1 fan-out where 20 queued crawl jobs triggered 20 simultaneous
 * Lambda invocations every 3 seconds and tripped AWS Lambda concurrency limits.
 */
export function startBatchJobPolling(options: BatchJobPollingOptions): () => void {
  const {
    activeJobCount,
    fetchJobs,
    onJobs,
    intervalMs = BATCH_JOB_POLL_INTERVAL_MS,
    getVisibilityState = () =>
      typeof document !== "undefined" ? document.visibilityState : "visible",
    addVisibilityListener = (cb) => {
      if (typeof document === "undefined") return () => {};
      document.addEventListener("visibilitychange", cb);
      return () => document.removeEventListener("visibilitychange", cb);
    },
  } = options;

  const limit = computeBatchJobPollLimit(activeJobCount);
  let cancelled = false;
  let inFlight = false;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const clearTimer = () => {
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
  };

  const scheduleNext = () => {
    if (cancelled || getVisibilityState() !== "visible") return;
    clearTimer();
    timer = setTimeout(() => {
      timer = null;
      void runPoll();
    }, intervalMs);
  };

  const runPoll = async () => {
    if (cancelled || inFlight || getVisibilityState() !== "visible") return;
    inFlight = true;
    try {
      const fresh = await fetchJobs(limit);
      if (!cancelled && fresh.length > 0) {
        onJobs(fresh);
      }
    } catch {
      // Non-critical: next scheduled tick will retry cleanly.
    } finally {
      inFlight = false;
      scheduleNext();
    }
  };

  const handleVisibilityChange = () => {
    if (cancelled) return;
    if (getVisibilityState() === "visible") {
      clearTimer();
      void runPoll();
    } else {
      clearTimer();
    }
  };

  const removeVisibilityListener = addVisibilityListener(handleVisibilityChange);
  scheduleNext();

  return () => {
    cancelled = true;
    clearTimer();
    removeVisibilityListener();
  };
}

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { BatchIngestionJob } from "../api";
import {
  computeBatchJobPollLimit,
  mergePolledBatchJobs,
  startBatchJobPolling,
} from "../batchJobPolling";

function makeJob(overrides: Partial<BatchIngestionJob> = {}): BatchIngestionJob {
  return {
    job_id: "job-1",
    user_id: "test-user",
    filename: "seed.pdf",
    status: "running",
    total_items: 10,
    queued_count: 8,
    processing_count: 1,
    saved_count: 1,
    duplicate_count: 0,
    paywalled_count: 0,
    rejected_count: 0,
    failed_count: 0,
    skipped_non_paper_count: 0,
    truncated_count: 0,
    max_concurrency: 2,
    created_at_ms: 1000,
    updated_at_ms: 1000,
    items: [],
    ...overrides,
  };
}

describe("batchJobPolling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("clamps poll limit between 20 and 50", () => {
    expect(computeBatchJobPollLimit(1)).toBe(20);
    expect(computeBatchJobPollLimit(20)).toBe(20);
    expect(computeBatchJobPollLimit(35)).toBe(35);
    expect(computeBatchJobPollLimit(120)).toBe(50);
  });

  it("merges polled jobs and flags saved_count increases", () => {
    const prev = [makeJob({ job_id: "a", saved_count: 1 }), makeJob({ job_id: "b", saved_count: 0 })];
    const fresh = [makeJob({ job_id: "a", saved_count: 2 }), makeJob({ job_id: "b", saved_count: 0 })];
    const res = mergePolledBatchJobs(prev, fresh);
    expect(res.savedIncreased).toBe(true);
    expect(res.next[0].saved_count).toBe(2);
    expect(res.next[1].saved_count).toBe(0);

    const same = mergePolledBatchJobs(res.next, fresh);
    expect(same.savedIncreased).toBe(false);
  });

  it("issues a single request per tick and never overlaps slow polls", async () => {
    let resolveFetch: ((jobs: BatchIngestionJob[]) => void) | null = null;
    const fetchJobs = vi.fn(
      () =>
        new Promise<BatchIngestionJob[]>((resolve) => {
          resolveFetch = resolve;
        })
    );
    const onJobs = vi.fn();

    const stop = startBatchJobPolling({
      activeJobCount: 20,
      intervalMs: 6000,
      fetchJobs,
      onJobs,
      getVisibilityState: () => "visible",
      addVisibilityListener: () => () => {},
    });

    // Advance past 3 intervals while the first request is still in-flight
    await vi.advanceTimersByTimeAsync(6000);
    expect(fetchJobs).toHaveBeenCalledTimes(1);
    expect(fetchJobs).toHaveBeenCalledWith(20);

    await vi.advanceTimersByTimeAsync(18000);
    expect(fetchJobs).toHaveBeenCalledTimes(1);

    // Resolve the first request -> next poll is scheduled 6s later
    resolveFetch!([makeJob({ job_id: "a", saved_count: 3 })]);
    await Promise.resolve();
    await Promise.resolve();
    expect(onJobs).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(5999);
    expect(fetchJobs).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(1);
    expect(fetchJobs).toHaveBeenCalledTimes(2);

    stop();
  });

  it("pauses polling while hidden and immediately polls on return to visible", async () => {
    let visibility: DocumentVisibilityState = "hidden";
    const listeners: Array<() => void> = [];
    const fetchJobs = vi.fn(async () => [makeJob()]);
    const onJobs = vi.fn();

    const stop = startBatchJobPolling({
      activeJobCount: 25,
      intervalMs: 6000,
      fetchJobs,
      onJobs,
      getVisibilityState: () => visibility,
      addVisibilityListener: (cb) => {
        listeners.push(cb);
        return () => {
          const idx = listeners.indexOf(cb);
          if (idx >= 0) listeners.splice(idx, 1);
        };
      },
    });

    await vi.advanceTimersByTimeAsync(30000);
    expect(fetchJobs).not.toHaveBeenCalled();

    // User returns to the tab -> immediate single poll
    visibility = "visible";
    listeners.forEach((cb) => cb());
    await Promise.resolve();
    await Promise.resolve();
    expect(fetchJobs).toHaveBeenCalledTimes(1);
    expect(fetchJobs).toHaveBeenCalledWith(25);
    expect(onJobs).toHaveBeenCalledTimes(1);

    // Hide tab again -> no further polls
    visibility = "hidden";
    listeners.forEach((cb) => cb());
    await vi.advanceTimersByTimeAsync(30000);
    expect(fetchJobs).toHaveBeenCalledTimes(1);

    stop();
  });
});

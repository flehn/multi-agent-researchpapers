import type { BatchIngestionJob, PaperMetadata } from "./api";

/** Server limit for one reference crawl (CRAWL_MAX_PAPERS). */
export const MAX_REFERENCES_PER_RUN = 200;

/**
 * Rough AI cost of finding facts in one paper, in US dollars. Hardcoded because the app does not
 * record costs per paper; estimated in December 2026 from about $32 for 1,134 papers. Downloading
 * and reading the paper come on top, hence "at least" in the interface.
 */
export const FACT_COST_PER_PAPER_USD = 0.03;

const REFERENCE_CHOICES = [10, 25, 50, 100];

/** How long a new paper may still be waiting for its facts. */
export const FACTS_EXPECTED_WITHIN_MS = 10 * 60 * 1000;

/** Amounts the user can pick; the last one is everything the paper lists, up to the server limit. */
export function referenceChoices(count: number | null | undefined): number[] {
  if (count === null || count === undefined) return REFERENCE_CHOICES.slice(0, 3);
  const all = Math.min(count, MAX_REFERENCES_PER_RUN);
  return all > 0 ? [...REFERENCE_CHOICES.filter((n) => n < all), all] : [];
}

export function referenceCostText(papers: number): string {
  return `$${(papers * FACT_COST_PER_PAPER_USD).toFixed(2)}`;
}

/** Splits a user's papers into the ones they added and the ones a reference run brought in. */
export function splitByOrigin(papers: PaperMetadata[]): {
  own: PaperMetadata[];
  fromReferences: PaperMetadata[];
} {
  return {
    own: papers.filter((p) => !p.reference_parent_id),
    fromReferences: papers.filter((p) => Boolean(p.reference_parent_id)),
  };
}

/** Papers added in this visit first, even if the library has had them for a long time. */
export function justAddedFirst(papers: PaperMetadata[], justAdded: string[]): PaperMetadata[] {
  const rank = new Map(justAdded.map((id, idx) => [id, idx]));
  return [...papers].sort(
    (a, b) =>
      (rank.get(a.paper_id) ?? justAdded.length) - (rank.get(b.paper_id) ?? justAdded.length) ||
      (b.created_at_ms || 0) - (a.created_at_ms || 0)
  );
}

export type FactsState = "waiting" | "ready" | "none_passed" | "none" | "late";

/** `storedCount` includes rejected facts: above zero means the search for facts has finished. */
export function factsState(params: {
  shown: number;
  storedCount: number | null | undefined;
  expected: boolean;
  waitedMs: number;
}): FactsState {
  if (params.shown > 0) return "ready";
  if ((params.storedCount ?? 0) > 0) return "none_passed";
  if (!params.expected) return "none";
  return params.waitedMs < FACTS_EXPECTED_WITHIN_MS ? "waiting" : "late";
}

export function isActiveJob(job: BatchIngestionJob): boolean {
  return job.status === "queued" || job.status === "running";
}

/** The newest reference run started from this paper. */
export function referenceJobFor(
  jobs: BatchIngestionJob[],
  paperId: string
): BatchIngestionJob | undefined {
  return jobs
    .filter((j) => j.job_type === "reference_crawl" && j.seed_paper_id === paperId)
    .sort((a, b) => b.created_at_ms - a.created_at_ms)[0];
}

export function referenceJobText(job: BatchIngestionJob): string {
  const added = job.saved_count + job.duplicate_count;
  const unavailable = job.paywalled_count + job.rejected_count + job.failed_count;
  if (isActiveJob(job) && job.total_items === 0) return "Reading the reference list";
  const parts = [`${added} of ${job.total_items} added`];
  if (unavailable > 0) parts.push(`${unavailable} not available`);
  const lead = isActiveJob(job)
    ? "Adding references"
    : job.status === "cancelled"
      ? "Stopped"
      : "References finished";
  return `${lead}: ${parts.join(", ")}`;
}

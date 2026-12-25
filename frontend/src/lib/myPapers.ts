import {
  BatchIngestionJob,
  FEED_DOMAIN_LABELS,
  FeedDomain,
  Workspace,
  WorkspaceFact,
  WorkspacePaper,
} from "./api";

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

export interface TopicGroup<T> {
  label: string;
  items: T[];
}

/** Groups by topic: largest topic first, then "Other", then papers whose topic is not known yet. */
export function groupByTopic<T extends { topic: string | null }>(items: T[]): TopicGroup<T>[] {
  const groups = new Map<string | null, T[]>();
  for (const item of items) {
    const group = groups.get(item.topic);
    if (group) group.push(item);
    else groups.set(item.topic, [item]);
  }
  const rank = (topic: string | null) => (topic === null ? 2 : topic === "other" ? 1 : 0);
  return [...groups.entries()]
    .sort(([a, x], [b, y]) => rank(a) - rank(b) || y.length - x.length)
    .map(([topic, grouped]) => ({
      label:
        topic === null ? "No topic yet" : (FEED_DOMAIN_LABELS[topic as FeedDomain] ?? topic),
      items: grouped,
    }));
}

/** True when every word of the search text appears in the given text. */
export function matchesSearch(text: string, search: string): boolean {
  const haystack = text.toLowerCase();
  return search
    .toLowerCase()
    .split(/\s+/)
    .every((word) => haystack.includes(word));
}

/** The part of the workspace that belongs to one project; everything without a project. */
export function inProject(workspace: Workspace, paperIds: string[] | null): Workspace {
  if (paperIds === null) return workspace;
  const ids = new Set(paperIds);
  return {
    papers: workspace.papers.filter((p) => ids.has(p.paper_id)),
    facts: workspace.facts.filter((f) => ids.has(f.paper_id)),
  };
}

export interface ProjectPaperRow {
  paper: WorkspacePaper;
  /** How many of the given facts come from this paper. */
  factCount: number;
}

/** A project's papers for its start page: newest first, each with its number of facts. */
export function projectPaperRows(
  papers: WorkspacePaper[],
  facts: WorkspaceFact[]
): ProjectPaperRow[] {
  const counts = new Map<string, number>();
  for (const fact of facts) counts.set(fact.paper_id, (counts.get(fact.paper_id) ?? 0) + 1);
  return [...papers]
    .sort((a, b) => b.created_at_ms - a.created_at_ms || a.title.localeCompare(b.title))
    .map((paper) => ({ paper, factCount: counts.get(paper.paper_id) ?? 0 }));
}

/** Adds facts read directly from a paper, which the cached workspace may not contain yet. */
export function withLiveFacts(workspace: Workspace, live: WorkspaceFact[]): Workspace {
  const known = new Set(workspace.facts.map((f) => f.fact_id));
  return {
    facts: [...live.filter((f) => !known.has(f.fact_id)), ...workspace.facts],
    papers: workspace.papers.map((p) => ({
      ...p,
      topic: p.topic ?? live.find((f) => f.paper_id === p.paper_id)?.topic ?? null,
    })),
  };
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

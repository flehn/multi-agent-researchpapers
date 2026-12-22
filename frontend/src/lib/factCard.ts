import type { FeedFactCard } from "./api";

const YEAR = /\b(?:19|20)\d{2}\b/g;

/** Year (or range of years) of the studies behind a fact, read from the citations. */
export function studyYears(
  fact: Pick<FeedFactCard, "citation_short" | "supporting_citations">
): string {
  const citations = fact.supporting_citations?.length
    ? fact.supporting_citations
    : [fact.citation_short ?? ""];
  // A citation ends with its year; an earlier number can belong to the journal name.
  const years = citations
    .map((c) => Number(c.match(YEAR)?.pop() ?? 0))
    .filter((y) => y > 0);
  if (years.length === 0) return "";
  const first = Math.min(...years);
  const last = Math.max(...years);
  return first === last ? String(first) : `${first}–${last}`;
}

/** Caveats often start with the words that are already the section's title. */
export function caveatText(raw: string | undefined): string {
  const text = (raw ?? "").trim().replace(/^keep in mind(?:\s+that\b)?[\s,:–—-]*/i, "");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export interface FactPaper {
  paperId: string;
  title: string;
  citation: string;
  page?: number;
}

/** The papers behind a fact. Only the main paper's title is stored; others show their citation. */
export function factPapers(
  fact: Pick<
    FeedFactCard,
    | "paper_id"
    | "paper_title"
    | "citation_short"
    | "citation_pages"
    | "supporting_paper_ids"
    | "supporting_citations"
  >
): FactPaper[] {
  const ids = fact.supporting_paper_ids ?? [];
  const citations = (fact.supporting_citations ?? []).map((c) => c.trim());
  const aligned = ids.length === citations.length;
  const main: FactPaper = {
    paperId: fact.paper_id,
    title: fact.paper_title,
    // The citation of a combined fact names all its papers, so prefer the paper's own.
    citation: (aligned && citations[ids.indexOf(fact.paper_id)]) || (fact.citation_short ?? "").trim(),
    page: fact.citation_pages?.[0],
  };
  const others = ids
    .map((id, i) => ({
      paperId: id,
      title: "",
      citation: (aligned && citations[i]) || "Supporting paper",
    }))
    .filter((p) => p.paperId && p.paperId !== fact.paper_id);
  return [main, ...others];
}

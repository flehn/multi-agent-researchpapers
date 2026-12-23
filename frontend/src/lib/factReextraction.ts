import type { FeedFactCard } from "./api";

/**
 * The facts of a new extraction, or none while the old ones are still stored. Facts that combine
 * papers do not count on their own: adding another paper can write one at any time.
 */
export function newFacts(
  facts: FeedFactCard[],
  paperId: string,
  requestedAtMs: number
): FeedFactCard[] {
  const fresh = facts.filter((fact) => fact.created_at_ms >= requestedAtMs);
  const fromPaperAlone = fresh.some(
    (fact) =>
      fact.paper_id === paperId &&
      [...(fact.supporting_paper_ids ?? []), ...(fact.contradicting_paper_ids ?? [])].every(
        (id) => id === paperId
      )
  );
  return fromPaperAlone ? fresh : [];
}

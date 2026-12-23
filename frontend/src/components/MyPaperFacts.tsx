import { useEffect, useState } from "react";
import { getPaperFacts, PaperRelatedFactCard, WorkspaceFact } from "../lib/api";
import { factIntro } from "../lib/factIntro";
import { factsState, FACTS_EXPECTED_WITHIN_MS } from "../lib/myPapers";

const WAITING_POLL_MS = 6000;
/** Facts that combine several papers are written after the paper's own facts. */
const COMBINED_POLL_MS = 20000;
const COMBINED_POLLS = 6;

interface MyPaperFactsProps {
  paperId: string;
  accessToken: string | null;
  /** When the paper was added, if its facts may still be on their way; otherwise null. */
  expectedSinceMs: number | null;
  onOpenFact: (factId: string) => void;
  onLoaded: (facts: WorkspaceFact[]) => void;
}

export function MyPaperFacts({
  paperId,
  accessToken,
  expectedSinceMs,
  onOpenFact,
  onLoaded,
}: MyPaperFactsProps) {
  const [facts, setFacts] = useState<PaperRelatedFactCard[] | null>(null);
  const [storedCount, setStoredCount] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let combinedPolls = 0;

    async function load() {
      let delay = 0;
      try {
        const res = await getPaperFacts(paperId, accessToken, { live: true });
        if (cancelled) return;
        setFacts(res.items);
        onLoaded(
          res.items.map((fact) => ({
            fact_id: fact.fact_id,
            paper_id: paperId,
            title: factTitle(fact),
            topic: fact.domains?.[0] ?? "other",
          }))
        );
        setStoredCount(res.stored_fact_count ?? null);
        setError(null);
        const stillExpected =
          expectedSinceMs !== null && Date.now() - expectedSinceMs < FACTS_EXPECTED_WITHIN_MS;
        const finished = res.items.length > 0 || (res.stored_fact_count ?? 0) > 0;
        if (stillExpected && !finished) delay = WAITING_POLL_MS;
        else if (stillExpected && combinedPolls < COMBINED_POLLS) {
          combinedPolls += 1;
          delay = COMBINED_POLL_MS;
        }
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "The facts could not be loaded.");
      }
      if (delay > 0) timer = window.setTimeout(() => void load(), delay);
    }

    void load();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [paperId, accessToken, expectedSinceMs, attempt, onLoaded]);

  if (error) {
    return (
      <p className="my-papers-note" role="alert">
        The facts could not be loaded: {error}{" "}
        <button type="button" className="text-toggle-btn" onClick={() => setAttempt((n) => n + 1)}>
          Try again
        </button>
      </p>
    );
  }
  if (facts === null) {
    return <p className="my-papers-note">Loading the facts…</p>;
  }

  const state = factsState({
    shown: facts.length,
    storedCount,
    expected: expectedSinceMs !== null,
    waitedMs: expectedSinceMs === null ? 0 : Date.now() - expectedSinceMs,
  });
  if (state === "waiting") {
    return (
      <ol className="my-papers-steps" aria-live="polite">
        <li className="done">Paper read</li>
        <li className="active">Finding and checking the facts, usually one to two minutes</li>
      </ol>
    );
  }
  if (state !== "ready") {
    return (
      <p className="my-papers-note">
        {state === "none_passed"
          ? "The app found possible facts in this paper, but none of them passed its checks."
          : state === "late"
            ? "No facts so far. This is taking longer than usual, so please look again later."
            : "There are no facts for this paper yet."}
      </p>
    );
  }
  return (
    <ul className="my-paper-facts">
      {facts.map((fact) => (
        <li key={fact.fact_id}>
          <button type="button" onClick={() => onOpenFact(fact.fact_id)}>
            {factTitle(fact)}
          </button>
        </li>
      ))}
    </ul>
  );
}

function factTitle(fact: PaperRelatedFactCard): string {
  return factIntro(fact)?.question ?? fact.claim_text;
}

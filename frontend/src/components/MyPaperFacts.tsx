import { useEffect, useState } from "react";
import { FeedFactCard, formatFactDomains, getPaperFacts, PaperRelatedFactCard } from "../lib/api";
import { factPapers } from "../lib/factCard";
import { factIntro } from "../lib/factIntro";
import { factsState, FACTS_EXPECTED_WITHIN_MS } from "../lib/myPapers";
import { FactByline, FactCaveat, FactPapers } from "./FactCardParts";
import { FactIntroBody } from "./FactIntro";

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
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
}

export function MyPaperFacts({
  paperId,
  accessToken,
  expectedSinceMs,
  onOpenFact,
  onOpenPaper,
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
  }, [paperId, accessToken, expectedSinceMs, attempt]);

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
    <div className="my-papers-facts">
      {facts.map((fact) => (
        <MyFactCard
          key={fact.fact_id}
          fact={fact}
          onOpenFact={onOpenFact}
          onOpenPaper={onOpenPaper}
        />
      ))}
    </div>
  );
}

function MyFactCard({
  fact,
  onOpenFact,
  onOpenPaper,
}: {
  fact: FeedFactCard;
  onOpenFact: (factId: string) => void;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
}) {
  const intro = factIntro(fact);
  return (
    <article className="simple-feed-card">
      <FactByline category={formatFactDomains(fact, 1)} fact={fact} />
      <h4 className={`simple-feed-claim${intro ? " question" : ""}`}>
        <a
          href={`/facts/${encodeURIComponent(fact.fact_id)}`}
          className="simple-feed-claim-link"
          onClick={(e) => {
            if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
            e.preventDefault();
            onOpenFact(fact.fact_id);
          }}
        >
          {intro ? intro.question : fact.claim_text}
        </a>
      </h4>
      {intro && <FactIntroBody intro={intro} />}
      <FactCaveat fact={fact}>
        {fact.study_design_label && (
          <span className="simple-feed-design">{fact.study_design_label}</span>
        )}
      </FactCaveat>
      {factPapers(fact).length > 1 && (
        <FactPapers fact={fact} isGuest={false} onOpenPaper={onOpenPaper} />
      )}
    </article>
  );
}

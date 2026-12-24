import type { PaperFactRow } from "../lib/api";
import { AppLink } from "./AppLink";

/** The facts of a paper: each question with its short answer, linked to the full fact. */
export function FactRows({
  facts,
  onOpenFact,
}: {
  facts: PaperFactRow[];
  onOpenFact: (factId: string) => void;
}) {
  return (
    <ul className="fact-rows">
      {facts.map((fact) => (
        <li key={fact.fact_id}>
          <AppLink
            href={`/facts/${encodeURIComponent(fact.fact_id)}`}
            onOpen={() => onOpenFact(fact.fact_id)}
          >
            <span className="fact-row-headline">{fact.headline}</span>
            {fact.answer && <span className="fact-row-answer">{fact.answer}</span>}
          </AppLink>
        </li>
      ))}
    </ul>
  );
}

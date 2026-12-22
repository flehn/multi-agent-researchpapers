import type { ReactNode } from "react";
import type { FactGlossaryTerm, FeedFactCard } from "../lib/api";
import { caveatText, factPapers, studyYears } from "../lib/factCard";

const factDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

/** Main category with the date of the study and the date the fact was added. */
export function FactByline({ category, fact }: { category: string; fact: FeedFactCard }) {
  const added = new Date(fact.created_at_ms);
  const years = studyYears(fact);
  return (
    <div className="feed-card-byline">
      <span>{category}</span>
      <span className="feed-card-dates">
        {years && <span>Study: {years}</span>}
        {fact.created_at_ms > 0 && Number.isFinite(added.getTime()) && (
          <time dateTime={added.toISOString()}>Added: {factDate.format(added)}</time>
        )}
      </span>
    </div>
  );
}

/** Limits of the finding, with the evidence labels (children) underneath. */
export function FactCaveat({ fact, children }: { fact: FeedFactCard; children: ReactNode }) {
  const text = caveatText(fact.key_caveat);
  return (
    <section className="simple-feed-caveat">
      <span className="simple-feed-label">Keep in mind</span>
      {text && <p>{text}</p>}
      <div className="simple-feed-card-badges">{children}</div>
    </section>
  );
}

/** Closed by default: the exact claim (if the card opens with a question), method and key terms. */
export function FactMore({
  fact,
  exactClaim,
  framing,
  terms,
}: {
  fact: FeedFactCard;
  exactClaim: ReactNode;
  framing?: string | null;
  terms: FactGlossaryTerm[];
}) {
  const method = (fact.methodology_summary ?? "").trim();
  const sample = (fact.sample_size ?? "").trim();
  const revision = (fact.revision_note ?? "").trim();
  const parts = [
    exactClaim ? "exact finding" : "",
    method || sample ? "method" : "",
    revision ? "changes" : "",
    terms.length > 0 ? "key terms" : "",
  ].filter(Boolean);
  if (parts.length === 0) return null;
  const list = parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}` : parts[0];
  return (
    <details className="simple-feed-more">
      <summary>{list.charAt(0).toUpperCase() + list.slice(1)}</summary>
      <div className="simple-feed-more-body">
        {exactClaim && (
          <section>
            <span className="simple-feed-label">Exact finding</span>
            {framing && <p className="simple-feed-framing">{framing}</p>}
            <p className="simple-feed-exact">{exactClaim}</p>
          </section>
        )}
        {(method || sample) && (
          <section>
            <span className="simple-feed-label">How it was studied</span>
            {method && <p className="simple-feed-summary">{method}</p>}
            {sample && <p className="simple-feed-sample">Sample: {sample}</p>}
          </section>
        )}
        {revision && (
          <section>
            <span className="simple-feed-label">What changed across papers</span>
            <p className="simple-feed-summary">{revision}</p>
          </section>
        )}
        {terms.length > 0 && (
          <section>
            <span className="simple-feed-label">Key terms</span>
            <dl className="simple-feed-terms-list">
              {terms.map((g, idx) => (
                <div key={`${g.term}-${idx}`} className="simple-feed-term-row">
                  <dt>{g.term}</dt>
                  <dd>{g.plain_meaning}</dd>
                </div>
              ))}
            </dl>
          </section>
        )}
      </div>
    </details>
  );
}

export function FactPapers({
  fact,
  isGuest,
  onOpenPaper,
}: {
  fact: FeedFactCard;
  isGuest: boolean;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
}) {
  const papers = factPapers(fact);
  return (
    <footer className="simple-feed-papers">
      <span className="simple-feed-papers-title">
        Corresponding {papers.length === 1 ? "paper" : "papers"}:
      </span>
      <ul>
        {papers.map((paper, idx) => (
          <li key={paper.paperId}>
            <button
              type="button"
              className="simple-feed-source-link"
              title={isGuest ? "Sign in to open the paper" : "Open the paper"}
              onClick={() =>
                onOpenPaper(paper.paperId, paper.page, idx === 0 ? fact.evidence_quote : undefined)
              }
            >
              <span className="simple-feed-source-title">{paper.title || paper.citation}</span>
              {(paper.page || (paper.title && paper.citation)) && (
                <span className="simple-feed-source-page">
                  {[paper.title ? paper.citation : "", paper.page ? `p. ${paper.page}` : ""]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
              )}
            </button>
          </li>
        ))}
      </ul>
    </footer>
  );
}

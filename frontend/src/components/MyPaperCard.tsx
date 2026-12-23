import { useEffect, useState } from "react";
import {
  addPaperReferences,
  BatchIngestionJob,
  findRelatedPapers,
  PaperMetadata,
} from "../lib/api";
import {
  isActiveJob,
  MAX_REFERENCES_PER_RUN,
  referenceChoices,
  referenceCostText,
  referenceJobText,
} from "../lib/myPapers";
import { MyPaperFacts } from "./MyPaperFacts";

const RELATED_PAPERS_SHOWN = 5;

interface MyPaperCardProps {
  paper: PaperMetadata;
  parentTitle?: string;
  accessToken: string | null;
  initiallyOpen: boolean;
  factsExpectedSinceMs: number | null;
  referenceJob?: BatchIngestionJob;
  onAsk: () => void;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
  onOpenFact: (factId: string) => void;
  onReferencesStarted: (job: BatchIngestionJob) => void;
  onStopReferences: (jobId: string) => void;
}

export function MyPaperCard({
  paper,
  parentTitle,
  accessToken,
  initiallyOpen,
  factsExpectedSinceMs,
  referenceJob,
  onAsk,
  onOpenPaper,
  onOpenFact,
  onReferencesStarted,
  onStopReferences,
}: MyPaperCardProps) {
  const [factsOpen, setFactsOpen] = useState(initiallyOpen);
  const [panel, setPanel] = useState<"related" | "references" | null>(null);
  const year = paper.analysis?.publication_year;
  const authors = paper.analysis?.authors ?? [];
  const byline = [
    authors.length > 2 ? `${authors[0]} and others` : authors.join(" and "),
    year ? String(year) : "",
  ]
    .filter(Boolean)
    .join(", ");
  const toggle = (next: "related" | "references") =>
    setPanel((current) => (current === next ? null : next));

  return (
    <article className="my-paper">
      <header>
        <h3>
          <button type="button" className="my-paper-title" onClick={() => onOpenPaper(paper.paper_id)}>
            {paper.title}
          </button>
        </h3>
        {byline && <p className="my-paper-byline">{byline}</p>}
        {parentTitle && <p className="my-paper-byline">From the references of: {parentTitle}</p>}
      </header>

      <div className="my-paper-actions">
        <button type="button" className="btn secondary" onClick={onAsk}>
          Ask about this paper
        </button>
        <button
          type="button"
          className="btn secondary"
          aria-expanded={panel === "related"}
          onClick={() => toggle("related")}
        >
          Find related papers
        </button>
        <button
          type="button"
          className="btn secondary"
          aria-expanded={panel === "references"}
          onClick={() => toggle("references")}
        >
          Add its references
        </button>
      </div>

      {panel === "related" && (
        <RelatedPapers paper={paper} accessToken={accessToken} onOpenPaper={onOpenPaper} />
      )}
      {panel === "references" && !(referenceJob && isActiveJob(referenceJob)) && (
        <AddReferences
          paper={paper}
          accessToken={accessToken}
          onStarted={(job) => {
            setPanel(null);
            onReferencesStarted(job);
          }}
        />
      )}
      {referenceJob && (
        <p className="my-papers-note" aria-live="polite">
          {referenceJobText(referenceJob)}
          {isActiveJob(referenceJob) && (
            <>
              {" "}
              <button
                type="button"
                className="text-toggle-btn"
                onClick={() => onStopReferences(referenceJob.job_id)}
              >
                Stop
              </button>
            </>
          )}
        </p>
      )}

      <button
        type="button"
        className="text-toggle-btn my-paper-facts-toggle"
        aria-expanded={factsOpen}
        onClick={() => setFactsOpen((open) => !open)}
      >
        {factsOpen ? "Hide facts" : "Show facts"}
      </button>
      {factsOpen && (
        <MyPaperFacts
          paperId={paper.paper_id}
          accessToken={accessToken}
          expectedSinceMs={factsExpectedSinceMs}
          onOpenFact={onOpenFact}
          onOpenPaper={onOpenPaper}
        />
      )}
    </article>
  );
}

function AddReferences({
  paper,
  accessToken,
  onStarted,
}: {
  paper: PaperMetadata;
  accessToken: string | null;
  onStarted: (job: BatchIngestionJob) => void;
}) {
  const count = paper.reference_count;
  const choices = referenceChoices(count);
  const [amount, setAmount] = useState(choices[0] ?? 0);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (choices.length === 0) {
    return (
      <section className="my-paper-panel">
        <p>The app found no reference list in the text of this paper.</p>
      </section>
    );
  }

  async function start() {
    setStarting(true);
    setError(null);
    try {
      onStarted(await addPaperReferences(paper.paper_id, amount, accessToken));
    } catch (err) {
      setError(err instanceof Error ? err.message : "The references could not be added.");
      setStarting(false);
    }
  }

  return (
    <section className="my-paper-panel" aria-label="Add the references of this paper">
      <p>
        {typeof count === "number"
          ? `The app found about ${count} ${count === 1 ? "reference" : "references"} in this paper.`
          : "The references of this paper have not been counted yet."}{" "}
        {typeof count === "number" && count > MAX_REFERENCES_PER_RUN
          ? `At most ${MAX_REFERENCES_PER_RUN} can be added at once. `
          : ""}
        How many papers should be added?
      </p>
      <div className="seg-group" role="radiogroup" aria-label="Number of papers">
        {choices.map((n) => (
          <button
            key={n}
            type="button"
            role="radio"
            aria-checked={amount === n}
            className={amount === n ? "seg-btn active" : "seg-btn"}
            onClick={() => setAmount(n)}
          >
            {n === count ? `All ${n}` : n}
          </button>
        ))}
      </div>
      <p className="my-papers-note">
        The app reads each paper and looks for facts in it. For {amount}{" "}
        {amount === 1 ? "paper" : "papers"} that costs roughly {referenceCostText(amount)} or more.
        Papers behind a paywall are skipped. It runs in the background and you can stop it.
      </p>
      {error && (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      )}
      <button
        type="button"
        className="btn primary"
        disabled={starting}
        onClick={() => void start()}
      >
        {starting ? "Starting…" : `Add up to ${amount} ${amount === 1 ? "paper" : "papers"}`}
      </button>
    </section>
  );
}

function RelatedPapers({
  paper,
  accessToken,
  onOpenPaper,
}: {
  paper: PaperMetadata;
  accessToken: string | null;
  onOpenPaper: (paperId: string) => void;
}) {
  const [related, setRelated] = useState<PaperMetadata[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    findRelatedPapers(paper, RELATED_PAPERS_SHOWN, accessToken)
      .then((found) => {
        if (!cancelled) setRelated(found);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "The search failed.");
      });
    return () => {
      cancelled = true;
    };
  }, [paper.paper_id, accessToken]);

  return (
    <section className="my-paper-panel" aria-label="Related papers in the library">
      {related === null && !error && <p>Searching the library…</p>}
      {error && (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      )}
      {related?.length === 0 && <p>The library has no related papers yet.</p>}
      {related && related.length > 0 && (
        <>
          <p>Papers in the library on a similar topic:</p>
          <ul>
            {related.map((p) => (
              <li key={p.paper_id}>
                <button
                  type="button"
                  className="my-paper-link"
                  onClick={() => onOpenPaper(p.paper_id)}
                >
                  {p.title}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}

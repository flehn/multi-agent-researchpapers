import { ReactNode, useEffect, useState } from "react";
import {
  addPaperReferences,
  BatchIngestionJob,
  findRelatedPapers,
  PaperMetadata,
  WorkspaceFact,
} from "../lib/api";
import {
  isActiveJob,
  MAX_REFERENCES_PER_RUN,
  referenceChoices,
  referenceCostText,
  referenceJobText,
} from "../lib/myPapers";
import type { Projects } from "../lib/useProjects";
import { AddToMyPapers } from "./AddToMyPapers";
import { ExtractFactsAgain } from "./ExtractFactsAgain";
import { MyPaperFacts } from "./MyPaperFacts";
import { PaperProjects } from "./PaperProjects";

const RELATED_PAPERS_SHOWN = 5;

type Panel = "projects" | "related" | "references";

const PANEL_BUTTONS: { panel: Panel; label: string; adminOnly?: boolean }[] = [
  { panel: "projects", label: "Projects" },
  { panel: "related", label: "Find related papers" },
  { panel: "references", label: "Add its references", adminOnly: true },
];

interface MyPaperDetailProps {
  paper: PaperMetadata;
  /** False for a paper opened from the search in the whole library. */
  inMyPapers: boolean;
  projects: Projects;
  accessToken: string | null;
  isAdmin: boolean;
  factsExpectedSinceMs: number | null;
  referenceJob?: BatchIngestionJob;
  onAsk: () => void;
  chat: ReactNode;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
  onOpenFact: (factId: string) => void;
  onFactsLoaded: (facts: WorkspaceFact[]) => void;
  onReferencesStarted: (job: BatchIngestionJob) => void;
  onStopReferences: (jobId: string) => void;
  onWorkspaceChanged: () => Promise<void>;
  onRemove: () => Promise<void>;
}

export function MyPaperDetail({
  paper,
  inMyPapers,
  projects,
  accessToken,
  isAdmin,
  factsExpectedSinceMs,
  referenceJob,
  onAsk,
  chat,
  onOpenPaper,
  onOpenFact,
  onFactsLoaded,
  onReferencesStarted,
  onStopReferences,
  onWorkspaceChanged,
  onRemove,
}: MyPaperDetailProps) {
  const [panel, setPanel] = useState<Panel | null>(null);
  const [extracting, setExtracting] = useState(false);
  const [factsReplaced, setFactsReplaced] = useState(0);
  const [removeError, setRemoveError] = useState<string | null>(null);
  const year = paper.analysis?.publication_year;
  const authors = paper.analysis?.authors ?? [];
  const byline = [
    authors.length > 2 ? `${authors[0]} and others` : authors.join(" and "),
    year ? String(year) : "",
  ]
    .filter(Boolean)
    .join(", ");
  // While references are being added, their progress line replaces the form.
  const addingReferences = referenceJob !== undefined && isActiveJob(referenceJob);
  const openPanel = panel === "references" && addingReferences ? null : panel;
  const toggle = (next: Panel) =>
    setPanel((current) => (current === next ? null : next));

  async function remove() {
    try {
      await onRemove();
    } catch (err) {
      setRemoveError(err instanceof Error ? err.message : "The paper could not be removed.");
    }
  }

  return (
    <main className="my-paper" aria-label={paper.title}>
      <header>
        <h2>{paper.title}</h2>
        {byline && <p className="my-paper-byline">{byline}</p>}
      </header>
      {paper.analysis?.summary && <p className="my-paper-summary">{paper.analysis.summary}</p>}
      <p className="my-paper-links">
        <button type="button" className="my-paper-link" onClick={() => onOpenPaper(paper.paper_id)}>
          Read the paper
        </button>
        {inMyPapers ? (
          <button type="button" className="my-paper-link" onClick={() => void remove()}>
            Remove from my papers
          </button>
        ) : (
          <AddToMyPapers
            paper={paper}
            accessToken={accessToken}
            onAdded={onWorkspaceChanged}
            className="my-paper-link"
          />
        )}
      </p>
      {removeError && (
        <p className="my-papers-error" role="alert">
          {removeError}
        </p>
      )}

      <div className="my-paper-actions">
        <button type="button" className="btn secondary" onClick={onAsk}>
          Ask about this paper
        </button>
        {PANEL_BUTTONS.filter((item) => isAdmin || !item.adminOnly).map((item) => (
          <button
            key={item.panel}
            type="button"
            className="btn secondary"
            aria-expanded={openPanel === item.panel}
            onClick={() => toggle(item.panel)}
          >
            {item.label}
          </button>
        ))}
        {isAdmin && (
          <button
            type="button"
            className="btn secondary"
            disabled={extracting}
            onClick={() => setExtracting(true)}
            title="Admin: replace this paper's facts with a new extraction"
          >
            Extract facts again
          </button>
        )}
      </div>

      {isAdmin && extracting && (
        <ExtractFactsAgain
          paperId={paper.paper_id}
          accessToken={accessToken}
          onClose={() => setExtracting(false)}
          onReplaced={() => setFactsReplaced((n) => n + 1)}
        />
      )}

      {openPanel && (
        <div className="my-paper-panel-wrap">
          <button
            type="button"
            className="my-paper-link my-paper-panel-hide"
            aria-label="Hide this section"
            onClick={() => setPanel(null)}
          >
            Hide
          </button>
          {openPanel === "projects" && (
            <PaperProjects
              paperId={paper.paper_id}
              projects={projects}
              onChanged={onWorkspaceChanged}
            />
          )}
          {openPanel === "related" && (
            <RelatedPapers
              paper={paper}
              accessToken={accessToken}
              onOpenPaper={onOpenPaper}
              onAdded={onWorkspaceChanged}
            />
          )}
          {isAdmin && openPanel === "references" && (
            <AddReferences
              paper={paper}
              accessToken={accessToken}
              onStarted={(job) => {
                setPanel(null);
                onReferencesStarted(job);
              }}
            />
          )}
        </div>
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

      <h3>Facts</h3>
      <MyPaperFacts
        key={factsReplaced}
        paperId={paper.paper_id}
        accessToken={accessToken}
        expectedSinceMs={factsExpectedSinceMs}
        onOpenFact={onOpenFact}
        onLoaded={onFactsLoaded}
      />
      {chat}
    </main>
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
  onAdded,
}: {
  paper: PaperMetadata;
  accessToken: string | null;
  onOpenPaper: (paperId: string) => void;
  onAdded: () => Promise<void>;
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
                <AddToMyPapers paper={p} accessToken={accessToken} onAdded={onAdded} />
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}

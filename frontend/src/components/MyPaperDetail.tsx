import { ReactNode, useEffect, useState } from "react";
import {
  BatchIngestionJob,
  buildPaperShareUrl,
  findRelatedPapers,
  PaperMetadata,
  warmPaperSharePreview,
  WorkspaceFact,
} from "../lib/api";
import { isActiveJob } from "../lib/myPapers";
import { paperByline } from "../lib/study";
import type { Projects } from "../lib/useProjects";
import { AddPaperReferences, ReferenceJobStatus } from "./AddPaperReferences";
import { AddToMyPapers } from "./AddToMyPapers";
import { ExtractFactsAgain } from "./ExtractFactsAgain";
import { MyPaperFacts } from "./MyPaperFacts";
import { PaperProjects } from "./PaperProjects";
import { ShareLinks } from "./ShareLinks";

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
  const byline = paperByline(paper.analysis?.authors, paper.analysis?.publication_year);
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
      <ShareLinks
        url={buildPaperShareUrl(paper.paper_id)}
        title={paper.title}
        onShare={() => warmPaperSharePreview(paper.paper_id)}
      />
      <p className="my-paper-links">
        <button type="button" className="my-paper-link" onClick={() => onOpenPaper(paper.paper_id)}>
          Read the paper
        </button>
        {inMyPapers ? (
          <button type="button" className="my-paper-link" onClick={() => void remove()}>
            Remove from my library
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
            <AddPaperReferences
              paperId={paper.paper_id}
              referenceCount={paper.reference_count}
              accessToken={accessToken}
              onStarted={(job) => {
                setPanel(null);
                onReferencesStarted(job);
              }}
            />
          )}
        </div>
      )}
      {referenceJob && <ReferenceJobStatus job={referenceJob} onStop={onStopReferences} />}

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

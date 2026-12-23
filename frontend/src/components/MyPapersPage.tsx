import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BatchIngestionJob, listPapers, PaperMetadata } from "../lib/api";
import {
  FACTS_EXPECTED_WITHIN_MS,
  justAddedFirst,
  referenceJobFor,
  splitByOrigin,
} from "../lib/myPapers";
import { IngestionJobState } from "./IngestionPanel";
import { MyPaperCard } from "./MyPaperCard";

const PAGE_SIZE = 10;

interface MyPapersPageProps {
  accessToken: string | null;
  ingestionJob: IngestionJobState | null;
  batchJobs: BatchIngestionJob[];
  onAddLink: (url: string) => void;
  onAddFile: (file: File) => void;
  onCancelIngestion: () => void;
  onRetryIngestion: () => void;
  onDismissIngestion: () => void;
  onReferencesStarted: (job: BatchIngestionJob) => void;
  onStopReferences: (jobId: string) => void;
  onAskPaper: (paperId: string) => void;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
  onOpenFact: (factId: string) => void;
  onOpenLibrary: () => void;
}

export function MyPapersPage(props: MyPapersPageProps) {
  const { accessToken, ingestionJob, batchJobs } = props;
  const [papers, setPapers] = useState<PaperMetadata[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  /** Papers added during this visit, newest first, with the time they were saved. */
  const [justAdded, setJustAdded] = useState<{ id: string; atMs: number }[]>([]);
  const [filter, setFilter] = useState("");

  const refresh = useCallback(async () => {
    try {
      setPapers(await listPapers(accessToken, "mine"));
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : "Your papers could not be loaded.");
    }
  }, [accessToken]);

  // Reload when a paper was saved here or a background run added more of them.
  const savedIds = (ingestionJob?.savedPapers ?? []).map((p) => p.paper_id).join(" ");
  const backgroundSaved = batchJobs.reduce((sum, j) => sum + j.saved_count + j.duplicate_count, 0);
  useEffect(() => {
    void refresh();
  }, [refresh, savedIds, backgroundSaved, ingestionJob?.status]);
  useEffect(() => {
    const ids = savedIds.split(" ").filter(Boolean);
    if (ids.length === 0) return;
    setJustAdded((prev) => {
      const fresh = ids.filter((id) => !prev.some((p) => p.id === id));
      return fresh.length ? [...fresh.map((id) => ({ id, atMs: Date.now() })), ...prev] : prev;
    });
  }, [savedIds]);

  const { own, fromReferences } = useMemo(() => {
    const words = filter.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const matching = (papers ?? []).filter((p) =>
      words.every((w) => p.title.toLowerCase().includes(w))
    );
    const split = splitByOrigin(matching);
    return { ...split, own: justAddedFirst(split.own, justAdded.map((p) => p.id)) };
  }, [papers, filter, justAdded]);

  const titles = useMemo(() => new Map((papers ?? []).map((p) => [p.paper_id, p.title])), [papers]);

  const renderCard = (paper: PaperMetadata) => {
    const added = justAdded.find((p) => p.id === paper.paper_id);
    const expectedSince = added?.atMs ?? paper.created_at_ms;
    return (
      <MyPaperCard
        key={paper.paper_id}
        paper={paper}
        parentTitle={
          paper.reference_parent_id
            ? (titles.get(paper.reference_parent_id) ?? "another paper")
            : undefined
        }
        accessToken={accessToken}
        initiallyOpen={Boolean(added)}
        factsExpectedSinceMs={
          Date.now() - expectedSince < FACTS_EXPECTED_WITHIN_MS ? expectedSince : null
        }
        referenceJob={referenceJobFor(batchJobs, paper.paper_id)}
        onAsk={() => props.onAskPaper(paper.paper_id)}
        onOpenPaper={props.onOpenPaper}
        onOpenFact={props.onOpenFact}
        onReferencesStarted={props.onReferencesStarted}
        onStopReferences={props.onStopReferences}
      />
    );
  };

  return (
    <main className="my-papers-page" aria-label="My papers">
      <div className="my-papers-shell">
        <header>
          <h2 className="simple-feed-title">My papers</h2>
          <span className="simple-feed-subtitle">
            Add a paper and see what it found, in plain words.
          </span>
        </header>

        <AddPaper {...props} />

        {papers !== null && papers.length > PAGE_SIZE && (
          <input
            type="search"
            className="my-papers-filter"
            placeholder="Filter by title"
            aria-label="Filter my papers by title"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        )}

        {loadError && (
          <p className="my-papers-error" role="alert">
            {loadError}{" "}
            <button type="button" className="text-toggle-btn" onClick={() => void refresh()}>
              Try again
            </button>
          </p>
        )}
        {papers === null && !loadError && <p className="my-papers-note">Loading your papers…</p>}
        {papers !== null && own.length === 0 && (
          <p className="my-papers-note">
            {filter.trim()
              ? "None of your papers match this title."
              : "You have not added a paper yet. Paste a link or drop a PDF above."}
          </p>
        )}
        <PaperList papers={own} render={renderCard} />

        {fromReferences.length > 0 && (
          <details className="my-papers-references">
            <summary>Added through references ({fromReferences.length})</summary>
            <PaperList papers={fromReferences} render={renderCard} />
          </details>
        )}
      </div>
    </main>
  );
}

function PaperList({
  papers,
  render,
}: {
  papers: PaperMetadata[];
  render: (paper: PaperMetadata) => React.ReactNode;
}) {
  const [shown, setShown] = useState(PAGE_SIZE);
  if (papers.length === 0) return null;
  return (
    <div className="my-papers-list">
      {papers.slice(0, shown).map(render)}
      {papers.length > shown && (
        <button
          type="button"
          className="btn secondary"
          onClick={() => setShown((n) => n + PAGE_SIZE)}
        >
          Show more ({papers.length - shown} left)
        </button>
      )}
    </div>
  );
}

function AddPaper({
  ingestionJob,
  onAddLink,
  onAddFile,
  onCancelIngestion,
  onRetryIngestion,
  onDismissIngestion,
  onOpenLibrary,
}: MyPapersPageProps) {
  const [url, setUrl] = useState("");
  const [dragging, setDragging] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const running = ingestionJob?.status === "running";
  const failed =
    ingestionJob !== null && !["running", "ingested", "queued"].includes(ingestionJob.status);

  function submit(event: FormEvent) {
    event.preventDefault();
    const link = url.trim();
    if (!link || running) return;
    setFileError(null);
    onAddLink(link);
    setUrl("");
  }

  function addFile(file: File | undefined) {
    if (!file || running) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setFileError("Please choose a PDF. Lists and screenshots of links can be added in the Library.");
      return;
    }
    setFileError(null);
    onAddFile(file);
  }

  return (
    <section
      className={dragging ? "my-papers-add dragging" : "my-papers-add"}
      aria-label="Add a paper"
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        addFile(e.dataTransfer.files[0]);
      }}
    >
      {running && ingestionJob ? (
        <div className="my-papers-progress" aria-live="polite">
          <strong>{ingestionJob.kind === "file" ? ingestionJob.label : ingestionJob.url}</strong>
          <ol className="my-papers-steps">
            <li className="active">Reading the paper</li>
            <li>Finding and checking the facts</li>
          </ol>
          <progress max={100} value={ingestionJob.progress} aria-label="Reading the paper" />
          <button type="button" className="text-toggle-btn" onClick={onCancelIngestion}>
            Cancel
          </button>
        </div>
      ) : (
        <>
          <form onSubmit={submit}>
            <input
              id="my-papers-link"
              type="text"
              inputMode="url"
              placeholder="Paste a link to a paper"
              aria-label="Link to a paper"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
            />
            <button type="submit" className="btn primary" disabled={!url.trim()}>
              Add paper
            </button>
          </form>
          <p>
            or drop a PDF here, or{" "}
            <button
              type="button"
              className="my-paper-link"
              onClick={() => fileRef.current?.click()}
            >
              choose a file
            </button>
          </p>
        </>
      )}
      <input
        ref={fileRef}
        type="file"
        accept=".pdf,application/pdf"
        hidden
        onChange={(e) => {
          addFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      {failed && ingestionJob && (
        <p className="my-papers-error" role="alert">
          {ingestionJob.message || ingestionJob.headline}{" "}
          <button type="button" className="text-toggle-btn" onClick={onRetryIngestion}>
            Try again
          </button>{" "}
          <button type="button" className="text-toggle-btn" onClick={onDismissIngestion}>
            Dismiss
          </button>
        </p>
      )}
      {fileError && (
        <p className="my-papers-error" role="alert">
          {fileError}{" "}
          <button type="button" className="text-toggle-btn" onClick={onOpenLibrary}>
            Open the Library
          </button>
        </p>
      )}
      <p className="my-papers-note">
        Papers you add, and their facts, are visible to everyone who uses this app. Your name is not
        shown.
      </p>
    </section>
  );
}

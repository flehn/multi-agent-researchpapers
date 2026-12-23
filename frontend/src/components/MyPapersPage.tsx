import { FormEvent, RefObject, useCallback, useEffect, useMemo, useState } from "react";
import {
  BatchIngestionJob,
  FeedFactCard,
  getWorkspace,
  setInMyPapers,
  Workspace,
  WorkspaceFact,
} from "../lib/api";
import {
  FACTS_EXPECTED_WITHIN_MS,
  groupByTopic,
  matchesSearch,
  referenceJobFor,
  withLiveFacts,
} from "../lib/myPapers";
import { FactDetailPage } from "./FactDetailPage";
import { IngestionJobState, IngestionPanel } from "./IngestionPanel";
import { MyPaperDetail } from "./MyPaperDetail";

interface MyPapersPageProps {
  accessToken: string | null;
  ingestionJob: IngestionJobState | null;
  batchJobs: BatchIngestionJob[];
  onDismissBatchJob: (jobId: string) => void;
  onCancelBatchJob: (jobId: string) => void;
  linkUrl: string;
  fileInputRef: RefObject<HTMLInputElement | null>;
  onLinkUrlChange: (url: string) => void;
  onFileSelected: (file: File) => void;
  onLinkSubmit: (event: FormEvent) => void;
  onCancelIngestion: () => void;
  onRetryIngestion: () => void;
  onDismissIngestion: () => void;
  onReferencesStarted: (job: BatchIngestionJob) => void;
  onAskPaper: (paperId: string) => void;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onChallengeFactInChat: (fact: FeedFactCard) => void;
  onRequireAuth: () => void;
}

const CLOSED_TOPICS_KEY = "paper_qa_closed_topics";

function readClosedTopics(): Set<string> {
  try {
    const saved: unknown = JSON.parse(window.localStorage.getItem(CLOSED_TOPICS_KEY) ?? "[]");
    return new Set(Array.isArray(saved) ? saved.filter((x) => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

/** What the centre shows. Null is the starting view: the form, or on phones the list. */
type Selection = { kind: "add" } | { kind: "paper" | "fact"; id: string } | null;

export function MyPapersPage(props: MyPapersPageProps) {
  const { accessToken, ingestionJob, batchJobs } = props;
  const [loaded, setLoaded] = useState<Workspace | null>(null);
  const [liveFacts, setLiveFacts] = useState<WorkspaceFact[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"papers" | "facts">("papers");
  const [search, setSearch] = useState("");
  /** Topics the user closed, by label. Both lists share them. */
  const [closedTopics, setClosedTopics] = useState<Set<string>>(readClosedTopics);
  const [selection, setSelection] = useState<Selection>(null);
  /** When papers were added during this visit, by paper id. */
  const [addedAt, setAddedAt] = useState<Record<string, number>>({});

  const refresh = useCallback(async () => {
    try {
      setLoaded(await getWorkspace(accessToken));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Your papers could not be loaded.");
    }
  }, [accessToken]);

  // Reload when a background run has added more papers.
  const backgroundSaved = batchJobs.reduce((sum, j) => sum + j.saved_count + j.duplicate_count, 0);
  useEffect(() => {
    void refresh();
  }, [refresh, backgroundSaved]);

  // A paper that was just added opens in the centre, unless the user is reading something else.
  const savedIds = (ingestionJob?.savedPapers ?? []).map((p) => p.paper_id).join(" ");
  useEffect(() => {
    const ids = savedIds.split(" ").filter(Boolean);
    if (ids.length === 0) return;
    setAddedAt((prev) => ({ ...Object.fromEntries(ids.map((id) => [id, Date.now()])), ...prev }));
    // Needed when the user had taken this paper out of the workspace before.
    void Promise.all(ids.map((id) => setInMyPapers(id, true, accessToken)))
      .catch(() => undefined)
      .then(refresh)
      .then(() =>
        setSelection((now) =>
          now === null || now.kind === "add" ? { kind: "paper", id: ids[0] } : now
        )
      );
  }, [savedIds, accessToken, refresh]);

  const workspace = useMemo(() => loaded && withLiveFacts(loaded, liveFacts), [loaded, liveFacts]);
  const titles = useMemo(
    () => new Map((workspace?.papers ?? []).map((p) => [p.paper_id, p.title])),
    [workspace]
  );
  const groups = useMemo(() => {
    const rows =
      mode === "papers"
        ? (workspace?.papers ?? []).map((p) => ({
            id: p.paper_id,
            title: p.title,
            topic: p.topic,
            text: p.title,
          }))
        : (workspace?.facts ?? []).map((f) => ({
            id: f.fact_id,
            title: f.title,
            topic: f.topic as string | null,
            text: `${f.title} ${titles.get(f.paper_id) ?? ""}`,
          }));
    return groupByTopic(rows.filter((row) => matchesSearch(row.text, search)));
  }, [workspace, titles, mode, search]);

  const addLiveFacts = useCallback((found: WorkspaceFact[]) => {
    setLiveFacts((prev) => {
      const known = new Set(prev.map((f) => f.fact_id));
      const fresh = found.filter((f) => !known.has(f.fact_id));
      return fresh.length ? [...fresh, ...prev] : prev;
    });
  }, []);

  const toggleTopic = (label: string) => {
    const next = new Set(closedTopics);
    if (!next.delete(label)) next.add(label);
    setClosedTopics(next);
    try {
      window.localStorage.setItem(CLOSED_TOPICS_KEY, JSON.stringify([...next]));
    } catch {
      // Without storage the choice lasts for this visit only.
    }
  };

  const paper =
    selection?.kind === "paper"
      ? workspace?.papers.find((p) => p.paper_id === selection.id)
      : undefined;
  const factPaperId =
    selection?.kind === "fact"
      ? workspace?.facts.find((f) => f.fact_id === selection.id)?.paper_id
      : undefined;

  return (
    <div className={`workspace my-workspace${selection ? " show-detail" : ""}`}>
      <aside className="sidebar" aria-label="My papers">
        <div className="sidebar-head">
          <h2>My papers</h2>
          <button
            type="button"
            className="btn secondary btn-sm"
            onClick={() => setSelection({ kind: "add" })}
          >
            + Add
          </button>
        </div>
        <SearchBox mode={mode} value={search} onChange={setSearch} />
        <div className="seg-group" role="group" aria-label="Show papers or facts">
          {(["papers", "facts"] as const).map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={mode === option}
              className={mode === option ? "seg-btn active" : "seg-btn"}
              onClick={() => setMode(option)}
            >
              {option === "papers" ? "Papers" : "Facts"}
            </button>
          ))}
        </div>

        {error && (
          <p className="my-papers-error" role="alert">
            {error}{" "}
            <button type="button" className="text-toggle-btn" onClick={() => void refresh()}>
              Try again
            </button>
          </p>
        )}
        {!workspace && !error && <p className="my-papers-note">Loading your papers…</p>}
        {workspace && groups.length === 0 && (
          <p className="my-papers-note">
            {search.trim()
              ? `Nothing matches "${search.trim()}".`
              : mode === "papers"
                ? "You have not added a paper yet."
                : "There are no facts for your papers yet."}
          </p>
        )}
        <nav className="my-topics" aria-label={mode === "papers" ? "Papers" : "Facts"}>
          {groups.map((group) => {
            // A search shows its hits in every topic.
            const open = search.trim() !== "" || !closedTopics.has(group.label);
            return (
              <section key={group.label}>
                <h3>
                  <button
                    type="button"
                    aria-expanded={open}
                    disabled={search.trim() !== ""}
                    onClick={() => toggleTopic(group.label)}
                  >
                    {group.label}
                    <span className="my-topic-count">{group.items.length}</span>
                    <span className="my-topic-chevron" aria-hidden="true">▾</span>
                  </button>
                </h3>
                {open && (
                  <ul>
                    {group.items.map((item) => {
                      const kind = mode === "papers" ? "paper" : "fact";
                      const active = selection?.kind === kind && selection.id === item.id;
                      return (
                        <li key={item.id}>
                          <button
                            type="button"
                            aria-current={active || undefined}
                            onClick={() => setSelection({ kind, id: item.id })}
                          >
                            <span title={item.title}>{item.title}</span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </section>
            );
          })}
        </nav>
      </aside>

      <div className="my-workspace-center">
        <button
          type="button"
          className="text-toggle-btn my-workspace-back"
          onClick={() => setSelection(null)}
        >
          ← My papers
        </button>
        {selection?.kind === "fact" ? (
          <FactDetailPage
            key={selection.id}
            factId={selection.id}
            accessToken={accessToken}
            cognitoReady
            backLabel={factPaperId ? "To the paper" : "My papers"}
            onBack={() =>
              setSelection(factPaperId ? { kind: "paper", id: factPaperId } : null)
            }
            onRequireAuth={props.onRequireAuth}
            onOpenPaper={props.onOpenPaper}
            onAskAgentAboutFact={props.onAskAgentAboutFact}
            onChallengeFactInChat={props.onChallengeFactInChat}
          />
        ) : paper ? (
          <MyPaperDetail
            key={paper.paper_id}
            paper={paper}
            accessToken={accessToken}
            factsExpectedSinceMs={expectedSince(addedAt[paper.paper_id] ?? paper.created_at_ms)}
            referenceJob={referenceJobFor(batchJobs, paper.paper_id)}
            onAsk={() => props.onAskPaper(paper.paper_id)}
            onOpenPaper={props.onOpenPaper}
            onOpenFact={(id) => setSelection({ kind: "fact", id })}
            onFactsLoaded={addLiveFacts}
            onReferencesStarted={props.onReferencesStarted}
            onStopReferences={props.onCancelBatchJob}
            onWorkspaceChanged={refresh}
            onRemoved={() => {
              setSelection(null);
              void refresh();
            }}
          />
        ) : (
          <main className="my-workspace-add" aria-label="Add a paper">
            <div className="papers-ingest-card">
              <h3>Add a Paper</h3>
              <p className="muted-sm">
                Upload a PDF or paste a link. Papers you add, and their facts, are visible to
                everyone who uses this app. Your name is not shown.
              </p>
              <IngestionPanel
                job={ingestionJob}
                batchJobs={batchJobs}
                onDismissBatchJob={props.onDismissBatchJob}
                onCancelBatchJob={props.onCancelBatchJob}
                linkUrl={props.linkUrl}
                onLinkUrlChange={props.onLinkUrlChange}
                fileInputRef={props.fileInputRef}
                onFileSelected={props.onFileSelected}
                onLinkSubmit={props.onLinkSubmit}
                onCancel={props.onCancelIngestion}
                onRetry={props.onRetryIngestion}
                onDismiss={props.onDismissIngestion}
                onOpenPaper={(id) =>
                  titles.has(id) ? setSelection({ kind: "paper", id }) : props.onOpenPaper(id)
                }
                onAskPaper={props.onAskPaper}
              />
            </div>
          </main>
        )}
      </div>
    </div>
  );
}

/** Facts of a paper added long ago are not on their way any more. */
function expectedSince(addedMs: number): number | null {
  return Date.now() - addedMs < FACTS_EXPECTED_WITHIN_MS ? addedMs : null;
}

function SearchBox({
  mode,
  value,
  onChange,
}: {
  mode: "papers" | "facts";
  value: string;
  onChange: (value: string) => void;
}) {
  const label = mode === "papers" ? "Search my papers" : "Search my facts";
  return (
    <div className="paper-search-box">
      <svg
        className="paper-search-icon"
        viewBox="0 0 18 18"
        width="14"
        height="14"
        fill="none"
        aria-hidden="true"
      >
        <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.25" />
        <path
          d="M12.2 12.2L15.5 15.5"
          stroke="currentColor"
          strokeWidth="1.25"
          strokeLinecap="round"
        />
      </svg>
      <input
        type="text"
        placeholder={`${label}...`}
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
      {value && (
        <button
          type="button"
          className="search-clear-btn"
          onClick={() => onChange("")}
          aria-label="Clear search"
        >
          ×
        </button>
      )}
    </div>
  );
}

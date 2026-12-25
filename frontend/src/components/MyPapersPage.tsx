import {
  FormEvent,
  ReactNode,
  RefObject,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  BatchIngestionJob,
  FeedFactCard,
  getSavedFacts,
  getWorkspace,
  PaperMetadata,
  setInMyPapers,
  Workspace,
  WorkspaceFact,
} from "../lib/api";
import {
  FACTS_EXPECTED_WITHIN_MS,
  groupByTopic,
  inProject,
  matchesSearch,
  referenceJobFor,
  withLiveFacts,
} from "../lib/myPapers";
import { factIntro } from "../lib/factIntro";
import type { Projects } from "../lib/useProjects";
import { FactDetailPage } from "./FactDetailPage";
import { IngestionJobState, IngestionPanel } from "./IngestionPanel";
import { LibraryResults } from "./LibraryResults";
import { MyPaperDetail } from "./MyPaperDetail";
import { ProjectList } from "./ProjectList";
import { ProjectOverview } from "./ProjectOverview";

interface MyPapersPageProps {
  accessToken: string | null;
  projects: Projects;
  /** The open project; null shows all of the user's papers. */
  projectId: string | null;
  onProjectChange: (projectId: string | null) => void;
  /** The project that was open when the running upload started. */
  uploadProjectRef: RefObject<string | null>;
  /** Number of papers in the whole library. */
  libraryCount: number;
  isAdmin: boolean;
  onAskProject: (projectId: string) => void;
  onOpenChat: (sessionId: string) => void;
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
  /** The chat beside the list and the opened item; it names chosen papers by their title. */
  renderChat: (titleOf: (paperId: string) => string | undefined) => ReactNode;
  onBackToMain: () => void;
  onOpenPaper: (paperId: string, page?: number, quote?: string) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onChallengeFactInChat: (fact: FeedFactCard) => void;
  onRequireAuth: () => void;
}

export const ADD_PAPER_HINT =
  "Upload a PDF or paste a link, and see what the paper found. Every user of this " +
  "app can read papers you add, and anyone can see their summary and facts. Your name is not shown.";

const CLOSED_TOPICS_KEY = "paper_qa_closed_topics";

function readClosedTopics(): Set<string> {
  try {
    const saved: unknown = JSON.parse(window.localStorage.getItem(CLOSED_TOPICS_KEY) ?? "[]");
    return new Set(Array.isArray(saved) ? saved.filter((x) => typeof x === "string") : []);
  } catch {
    return new Set();
  }
}

/** Uploads already put into the lists, so that a paper removed later does not come back. */
const placedUploads = new Set<string>();

interface Removal {
  title: string;
  undo: () => Promise<void>;
}

type ListMode = "papers" | "facts" | "saved";
const LIST_LABELS: Record<ListMode, string> = {
  papers: "Papers",
  facts: "Facts",
  saved: "Saved facts",
};

const PROJECT_LISTS: ListMode[] = ["papers", "facts"];
const ALL_LISTS: ListMode[] = [...PROJECT_LISTS, "saved"];

/**
 * What the centre shows. "start" is the start page of the open project or of all of My library.
 * Null is the same start page, but on phones it shows the list instead.
 */
type Selection = { kind: "add" } | { kind: "start" } | { kind: "paper" | "fact"; id: string } | null;

export function MyPapersPage(props: MyPapersPageProps) {
  const { accessToken, ingestionJob, batchJobs, projects, uploadProjectRef } = props;
  const project = projects.list?.find((p) => p.project_id === props.projectId) ?? null;
  const [loaded, setLoaded] = useState<Workspace | null>(null);
  const [liveFacts, setLiveFacts] = useState<WorkspaceFact[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [listMode, setMode] = useState<ListMode>("papers");
  // Saved facts can come from any paper, so a project does not list them.
  const mode = project && listMode === "saved" ? "papers" : listMode;
  const [savedFacts, setSavedFacts] = useState<WorkspaceFact[] | null>(null);
  const [search, setSearch] = useState("");
  /** Topics the user closed, by label. Both lists share them. */
  const [closedTopics, setClosedTopics] = useState<Set<string>>(readClosedTopics);
  const [selection, setSelection] = useState<Selection>(
    project
      ? { kind: "start" }
      : // An upload that was started on the start page.
        ingestionJob?.status === "running"
        ? { kind: "add" }
        : null
  );
  const [scope, setScope] = useState<"mine" | "library">("mine");
  /** A library paper opened from the search, which may not be in the user's papers. */
  const [libraryPaper, setLibraryPaper] = useState<PaperMetadata | null>(null);
  const [removal, setRemoval] = useState<Removal | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  /** When papers were added during this visit, by paper id. */
  const [addedAt, setAddedAt] = useState<Record<string, number>>({});
  /** Phones only: the chat covers the page. Wide screens always show it beside the page. */
  const [chatOpen, setChatOpen] = useState(false);
  /** Runs an action that points the chat at something, and shows the chat on phones. */
  const toChat = (action: () => void) => {
    action();
    setChatOpen(true);
  };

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

  // Read again each time, because facts are saved and removed on other pages.
  useEffect(() => {
    if (mode !== "saved" || selection?.kind === "fact") return;
    let cancelled = false;
    getSavedFacts(accessToken)
      .then((facts) => {
        if (cancelled) return;
        setSavedFacts(
          facts.map((fact) => ({
            fact_id: fact.fact_id,
            paper_id: fact.paper_id,
            title: factIntro(fact)?.question ?? fact.claim_text,
            topic: fact.domains?.[0] ?? "other",
          }))
        );
      })
      .catch((err) => {
        if (!cancelled)
          setError(err instanceof Error ? err.message : "Your saved facts could not be loaded.");
      });
    return () => {
      cancelled = true;
    };
  }, [mode, accessToken, selection?.kind]);

  // A paper that was just added opens in the centre, unless the user is reading something else.
  const savedIds = (ingestionJob?.savedPapers ?? []).map((p) => p.paper_id).join(" ");
  const uploadId = ingestionJob?.id ?? "";
  useEffect(() => {
    const ids = savedIds
      .split(" ")
      .filter((id) => id && !placedUploads.has(`${uploadId} ${id}`));
    if (ids.length === 0) return;
    for (const id of ids) placedUploads.add(`${uploadId} ${id}`);
    const target = uploadProjectRef.current;
    setAddedAt((prev) => ({ ...Object.fromEntries(ids.map((id) => [id, Date.now()])), ...prev }));
    // Needed when the user had taken this paper out of the workspace before.
    void Promise.all(
      ids.map((id) =>
        target ? projects.setPaper(target, id, true) : setInMyPapers(id, true, accessToken)
      )
    )
      .catch((err) =>
        setError(err instanceof Error ? err.message : "The paper was not added to your list.")
      )
      .then(refresh)
      .then(() =>
        setSelection((now) =>
          now === null || now.kind === "add" ? { kind: "paper", id: ids[0] } : now
        )
      );
  }, [savedIds, uploadId, accessToken, refresh]);

  const workspace = useMemo(() => loaded && withLiveFacts(loaded, liveFacts), [loaded, liveFacts]);
  const titles = useMemo(
    () => new Map((workspace?.papers ?? []).map((p) => [p.paper_id, p.title])),
    [workspace]
  );
  const shown = useMemo(
    () => workspace && inProject(workspace, project?.paper_ids ?? null),
    [workspace, project]
  );
  const groups = useMemo(() => {
    const rows =
      mode === "papers"
        ? (shown?.papers ?? []).map((p) => ({
            id: p.paper_id,
            title: p.title,
            topic: p.topic,
            text: p.title,
            paper: p as PaperMetadata | null,
          }))
        : ((mode === "saved" ? savedFacts : shown?.facts) ?? []).map((f) => ({
            id: f.fact_id,
            title: f.title,
            topic: f.topic as string | null,
            text: `${f.title} ${titles.get(f.paper_id) ?? ""}`,
            paper: null,
          }));
    return groupByTopic(rows.filter((row) => matchesSearch(row.text, search)));
  }, [shown, savedFacts, titles, mode, search]);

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

  const ownPaper =
    selection?.kind === "paper"
      ? workspace?.papers.find((p) => p.paper_id === selection.id)
      : undefined;
  const paper =
    ownPaper ??
    (selection?.kind === "paper" && libraryPaper?.paper_id === selection.id
      ? libraryPaper
      : undefined);

  const openProject = (id: string | null) => {
    props.onProjectChange(id);
    setScope("mine");
    setSearch("");
    setRemoval(null);
    setSelection({ kind: "start" });
  };

  const findInLibrary = () => {
    setScope("library");
    setSearch("");
    // On phones this shows the list with the search field.
    setSelection((now) => (now?.kind === "start" ? null : now));
    window.setTimeout(() => searchRef.current?.focus(), 40);
  };

  const add = async (id: string) => {
    if (project) await projects.setPaper(project.project_id, id, true);
    else await setInMyPapers(id, true, accessToken);
    setRemoval(null);
    await refresh();
  };

  /** Takes a paper out of one project, or out of My papers and with that out of every project. */
  const remove = async (target: PaperMetadata, fromProject: string | null) => {
    const id = target.paper_id;
    const lost = fromProject
      ? [fromProject]
      : (projects.list ?? []).filter((p) => p.paper_ids.includes(id)).map((p) => p.project_id);
    if (fromProject) await projects.setPaper(fromProject, id, false);
    else {
      await setInMyPapers(id, false, accessToken);
      setLoaded((now) =>
        now && {
          papers: now.papers.filter((p) => p.paper_id !== id),
          facts: now.facts.filter((f) => f.paper_id !== id),
        }
      );
      await projects.refresh();
    }
    setSelection((now) => (now?.kind === "paper" && now.id === id ? null : now));
    setRemoval({
      title: target.title,
      undo: async () => {
        await setInMyPapers(id, true, accessToken);
        for (const lostId of lost) await projects.setPaper(lostId, id, true);
        await refresh();
      },
    });
  };

  const attempt = async (action: () => Promise<void>) => {
    try {
      await action();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The change could not be saved.");
    }
  };
  const factPaperId =
    selection?.kind === "fact"
      ? workspace?.facts.find((f) => f.fact_id === selection.id)?.paper_id
      : undefined;

  return (
    <div
      className={`workspace my-workspace with-library-chat${selection ? " show-detail" : ""}${
        chatOpen ? " show-chat" : ""
      }`}
    >
      <aside className="sidebar" aria-label="My library">
        <button type="button" className="my-papers-back-to-main" onClick={props.onBackToMain}>
          ← Back to main
        </button>
        <div className="sidebar-head">
          <h2>My library</h2>
          <button
            type="button"
            className="btn secondary btn-sm"
            onClick={() => setSelection({ kind: "add" })}
          >
            + Add
          </button>
        </div>
        <ProjectList
          projects={projects}
          activeId={project?.project_id ?? null}
          allCount={workspace?.papers.length ?? null}
          onSelect={openProject}
        />
        <div className="seg-group" role="group" aria-label="Where to search">
          {(["mine", "library"] as const).map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={scope === option}
              className={scope === option ? "seg-btn active" : "seg-btn"}
              onClick={() => setScope(option)}
            >
              {option === "library" ? "Whole library" : project ? "This project" : "My library"}
            </button>
          ))}
        </div>
        <SearchBox
          label={
            scope === "library"
              ? `Search ${props.libraryCount || "all"} papers`
              : `Search ${project ? "this project's" : "my"} ${LIST_LABELS[mode].toLowerCase()}`
          }
          inputRef={searchRef}
          value={search}
          onChange={setSearch}
        />
        {removal && (
          <p className="my-papers-note" role="status">
            Removed &quot;{removal.title}&quot;.{" "}
            <button
              type="button"
              className="text-toggle-btn"
              onClick={() => {
                setRemoval(null);
                void attempt(removal.undo);
              }}
            >
              Undo
            </button>
          </p>
        )}
        {scope === "library" && (
          <LibraryResults
            query={search}
            accessToken={accessToken}
            activeId={selection?.kind === "paper" ? selection.id : null}
            targetName={project ? project.name : "my library"}
            isIncluded={(p) =>
              project
                ? project.paper_ids.includes(p.paper_id)
                : workspace
                  ? titles.has(p.paper_id)
                  : Boolean(p.in_my_papers)
            }
            onOpen={(p) => {
              setLibraryPaper(p);
              setSelection({ kind: "paper", id: p.paper_id });
            }}
            onChange={(p, included) =>
              included ? add(p.paper_id) : remove(p, project?.project_id ?? null)
            }
          />
        )}
        {scope === "mine" && (
          <div className="seg-group" role="group" aria-label="What to list">
            {(project ? PROJECT_LISTS : ALL_LISTS).map((option) => (
              <button
                key={option}
                type="button"
                aria-pressed={mode === option}
                className={mode === option ? "seg-btn active" : "seg-btn"}
                onClick={() => setMode(option)}
              >
                {LIST_LABELS[option]}
              </button>
            ))}
          </div>
        )}

        {error && (
          <p className="my-papers-error" role="alert">
            {error}{" "}
            <button type="button" className="text-toggle-btn" onClick={() => void refresh()}>
              Try again
            </button>
          </p>
        )}
        {scope === "mine" && !workspace && !error && <p className="my-papers-note">Loading your papers…</p>}
        {scope === "mine" && mode === "saved" && !savedFacts && !error && (
          <p className="my-papers-note">Loading your saved facts…</p>
        )}
        {scope === "mine" && workspace && groups.length === 0 && (mode !== "saved" || savedFacts) && (
          <p className="my-papers-note">
            {search.trim()
              ? `Nothing matches "${search.trim()}".`
              : mode === "papers"
                ? project
                  ? "This project has no papers yet."
                  : "You have not added a paper yet."
                : mode === "saved"
                  ? "You have not saved a fact yet. Open a fact and choose Save."
                  : "There are no facts for these papers yet."}
            {!search.trim() && mode === "papers" && (
              <>
                {" "}
                <button type="button" className="text-toggle-btn" onClick={findInLibrary}>
                  Find papers in the library
                </button>
              </>
            )}
          </p>
        )}
        {scope === "mine" && (
          <nav className="my-topics" aria-label={LIST_LABELS[mode]}>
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
                          <li key={item.id} className="my-paper-row">
                            <button
                              type="button"
                              aria-current={active || undefined}
                              onClick={() => setSelection({ kind, id: item.id })}
                            >
                              <span title={item.title}>{item.title}</span>
                            </button>
                            {item.paper && (
                              <button
                                type="button"
                                className="my-paper-remove"
                                title={`Remove from ${project ? project.name : "my library"}`}
                                aria-label={`Remove ${item.title} from ${
                                  project ? project.name : "my library"
                                }`}
                                onClick={() =>
                                  void attempt(async () => {
                                    if (item.paper)
                                      await remove(item.paper, project?.project_id ?? null);
                                  })
                                }
                              >
                                ×
                              </button>
                            )}
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </section>
              );
            })}
          </nav>
        )}
      </aside>

      <div className="my-workspace-center">
        {/* Back to the start page; on phones the start page leads back to the list. */}
        {selection && selection.kind !== "fact" && (
          <button
            type="button"
            className={
              selection.kind === "start"
                ? "my-workspace-back my-workspace-back-list"
                : "my-workspace-back"
            }
            onClick={() => setSelection(selection.kind === "start" ? null : { kind: "start" })}
          >
            ←{" "}
            {selection.kind === "start" && project
              ? `Papers in ${project.name}`
              : (project?.name ?? "My library")}
          </button>
        )}
        {selection?.kind === "fact" ? (
          <FactDetailPage
            key={selection.id}
            factId={selection.id}
            accessToken={accessToken}
            cognitoReady
            backLabel={factPaperId ? "To the paper" : "My library"}
            onBack={() =>
              setSelection(factPaperId ? { kind: "paper", id: factPaperId } : { kind: "start" })
            }
            onRequireAuth={props.onRequireAuth}
            onOpenPaper={props.onOpenPaper}
            onAskAgentAboutFact={(fact) => toChat(() => props.onAskAgentAboutFact(fact))}
            onChallengeFactInChat={props.onChallengeFactInChat}
          />
        ) : selection === null || selection.kind === "start" ? (
          <ProjectOverview
            key={project?.project_id ?? "library"}
            project={project}
            projects={projects}
            accessToken={accessToken}
            papers={shown?.papers ?? null}
            facts={shown?.facts ?? null}
            onAsk={() => project && toChat(() => props.onAskProject(project.project_id))}
            onAdd={() => setSelection({ kind: "add" })}
            onFindPapers={findInLibrary}
            onOpenChat={(id) => toChat(() => props.onOpenChat(id))}
            onOpenPaper={(id) => setSelection({ kind: "paper", id })}
            onOpenFact={(id) => setSelection({ kind: "fact", id })}
            onDeleted={() => openProject(null)}
          />
        ) : paper ? (
          <MyPaperDetail
            key={paper.paper_id}
            paper={paper}
            inMyPapers={ownPaper !== undefined}
            projects={projects}
            accessToken={accessToken}
            factsExpectedSinceMs={expectedSince(addedAt[paper.paper_id] ?? paper.created_at_ms)}
            isAdmin={props.isAdmin}
            referenceJob={referenceJobFor(batchJobs, paper.paper_id)}
            onAsk={() => toChat(() => props.onAskPaper(paper.paper_id))}
            onOpenPaper={props.onOpenPaper}
            onOpenFact={(id) => setSelection({ kind: "fact", id })}
            onFactsLoaded={addLiveFacts}
            onReferencesStarted={props.onReferencesStarted}
            onStopReferences={props.onCancelBatchJob}
            onWorkspaceChanged={refresh}
            onRemove={() => remove(paper, null)}
          />
        ) : (
          <main className="my-workspace-add" aria-label="Add a paper">
            <div className="papers-ingest-card">
              <h3>{project ? `Add a paper to ${project.name}` : "Add a paper to extract facts"}</h3>
              <p className="muted-sm">
                {ADD_PAPER_HINT}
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
                onAskPaper={(id) => toChat(() => props.onAskPaper(id))}
              />
            </div>
          </main>
        )}
      </div>

      <section className="library-chat-column" aria-label="Chat">
        <button type="button" className="library-chat-close" onClick={() => setChatOpen(false)}>
          ← {project ? project.name : "My library"}
        </button>
        {props.renderChat(
          (id) => titles.get(id) ?? (libraryPaper?.paper_id === id ? libraryPaper.title : undefined)
        )}
      </section>
      {!chatOpen && (
        <button type="button" className="btn primary library-chat-open" onClick={() => setChatOpen(true)}>
          Chat
        </button>
      )}
    </div>
  );
}

/** Facts of a paper added long ago are not on their way any more. */
function expectedSince(addedMs: number): number | null {
  return Date.now() - addedMs < FACTS_EXPECTED_WITHIN_MS ? addedMs : null;
}

function SearchBox({
  label,
  inputRef,
  value,
  onChange,
}: {
  label: string;
  inputRef: RefObject<HTMLInputElement | null>;
  value: string;
  onChange: (value: string) => void;
}) {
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
        ref={inputRef}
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

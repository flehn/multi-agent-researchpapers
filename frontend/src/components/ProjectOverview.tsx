import { useEffect, useState } from "react";
import {
  ChatSummary,
  listProjectChats,
  Project,
  WorkspaceFact,
  WorkspacePaper,
} from "../lib/api";
import { projectPaperRows } from "../lib/myPapers";
import { paperByline } from "../lib/study";
import type { Projects } from "../lib/useProjects";
import { ProjectNameForm } from "./ProjectNameForm";

/** Rows listed before "Show all". */
const ROWS_SHOWN = 10;

type ProjectView = "papers" | "facts";
const VIEWS: ProjectView[] = ["papers", "facts"];
const VIEW_LABELS: Record<ProjectView, string> = { papers: "Papers", facts: "Facts" };
const VIEW_KEY = "paper_qa_project_view";

function readView(): ProjectView {
  try {
    return window.localStorage.getItem(VIEW_KEY) === "papers" ? "papers" : "facts";
  } catch {
    return "facts";
  }
}

interface ProjectOverviewProps {
  project: Project;
  projects: Projects;
  accessToken: string | null;
  /** Null while they load. */
  papers: WorkspacePaper[] | null;
  /** Null while they load. */
  facts: WorkspaceFact[] | null;
  onAsk: () => void;
  onFindPapers: () => void;
  onOpenChat: (sessionId: string) => void;
  onOpenPaper: (paperId: string) => void;
  onOpenFact: (factId: string) => void;
  onDeleted: () => void;
}

/** The start page of a project: ask about it, its chats, and its facts or papers. */
export function ProjectOverview({
  project,
  projects,
  accessToken,
  papers,
  facts,
  onAsk,
  onFindPapers,
  onOpenChat,
  onOpenPaper,
  onOpenFact,
  onDeleted,
}: ProjectOverviewProps) {
  const [chats, setChats] = useState<ChatSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<"name" | "delete" | null>(null);
  /** Facts or papers: the choice is kept for every project. */
  const [view, setView] = useState<ProjectView>(readView);
  const [showAll, setShowAll] = useState(false);
  const paperCount = project.paper_ids.length;

  useEffect(() => {
    let cancelled = false;
    listProjectChats(project.project_id, accessToken)
      .then((found) => {
        if (!cancelled) setChats(found);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "The chats could not be loaded.");
      });
    return () => {
      cancelled = true;
    };
  }, [project.project_id, project.session_ids.length, accessToken]);

  function chooseView(next: ProjectView) {
    setView(next);
    setShowAll(false);
    try {
      window.localStorage.setItem(VIEW_KEY, next);
    } catch {
      // Without storage the choice lasts for this visit only.
    }
  }

  async function remove() {
    try {
      await projects.remove(project.project_id);
      onDeleted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The project could not be deleted.");
    }
  }

  return (
    <main className="my-paper" aria-label={project.name}>
      <header>
        <h2>{project.name}</h2>
        <p className="my-paper-byline">
          {paperCount} {paperCount === 1 ? "paper" : "papers"}
          {facts && `, ${facts.length} ${facts.length === 1 ? "fact" : "facts"}`}
        </p>
      </header>

      {editing === null && (
        <p className="my-paper-links">
          <button type="button" className="my-paper-link" onClick={() => setEditing("name")}>
            Rename
          </button>
          <button type="button" className="my-paper-link" onClick={() => setEditing("delete")}>
            Delete project
          </button>
        </p>
      )}
      {editing === "name" && (
        <ProjectNameForm
          initial={project.name}
          submitLabel="Save"
          onCancel={() => setEditing(null)}
          onSubmit={async (name) => {
            await projects.rename(project.project_id, name);
            setEditing(null);
          }}
        />
      )}
      {editing === "delete" && (
        <section className="my-paper-panel" role="alert">
          <p>
            Delete this project? Its papers stay in My library, and its chats stay in your chat list.
          </p>
          <div className="project-name-actions">
            <button type="button" className="btn primary btn-sm" onClick={() => void remove()}>
              Delete project
            </button>
            <button
              type="button"
              className="btn secondary btn-sm"
              onClick={() => setEditing(null)}
            >
              Cancel
            </button>
          </div>
        </section>
      )}
      {error && (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      )}

      <div className="my-paper-actions">
        <button type="button" className="btn primary" onClick={onAsk} disabled={paperCount === 0}>
          Ask about this project
        </button>
        <button type="button" className="btn secondary" onClick={onFindPapers}>
          Find papers
        </button>
      </div>
      {paperCount === 0 && (
        <p className="my-papers-note">
          This project has no papers yet. Find some in the library, then ask questions about them
          here.
        </p>
      )}

      {chats && chats.length > 0 && (
        <>
          <h3>Chats</h3>
          <ul className="my-paper-facts">
            {chats.map((chat) => (
              <li key={chat.session_id}>
                <button type="button" onClick={() => onOpenChat(chat.session_id)}>
                  {chat.title}
                </button>
              </li>
            ))}
          </ul>
        </>
      )}

      {paperCount > 0 && (
        <>
          <div className="project-view-head">
            <h3>{VIEW_LABELS[view]}</h3>
            <div className="seg-group" role="group" aria-label="What to list">
              {VIEWS.map((option) => (
                <button
                  key={option}
                  type="button"
                  aria-pressed={view === option}
                  className={view === option ? "seg-btn active" : "seg-btn"}
                  onClick={() => chooseView(option)}
                >
                  {VIEW_LABELS[option]}
                </button>
              ))}
            </div>
          </div>
          {view === "facts" ? (
            <FactList facts={facts} showAll={showAll} onOpenFact={onOpenFact} />
          ) : (
            <PaperList papers={papers} facts={facts} showAll={showAll} onOpenPaper={onOpenPaper} />
          )}
          {!showAll && ((view === "facts" ? facts : papers)?.length ?? 0) > ROWS_SHOWN && (
            <button
              type="button"
              className="btn secondary project-more"
              onClick={() => setShowAll(true)}
            >
              Show all {(view === "facts" ? facts : papers)?.length}{" "}
              {VIEW_LABELS[view].toLowerCase()}
            </button>
          )}
        </>
      )}
    </main>
  );
}

function FactList({
  facts,
  showAll,
  onOpenFact,
}: {
  facts: WorkspaceFact[] | null;
  showAll: boolean;
  onOpenFact: (factId: string) => void;
}) {
  if (facts === null) return <p className="my-papers-note">Loading the facts…</p>;
  if (facts.length === 0) {
    return <p className="my-papers-note">There are no facts for these papers yet.</p>;
  }
  return (
    <ul className="my-paper-facts">
      {facts.slice(0, showAll ? undefined : ROWS_SHOWN).map((fact) => (
        <li key={fact.fact_id}>
          <button type="button" onClick={() => onOpenFact(fact.fact_id)}>
            {fact.title}
          </button>
        </li>
      ))}
    </ul>
  );
}

function PaperList({
  papers,
  facts,
  showAll,
  onOpenPaper,
}: {
  papers: WorkspacePaper[] | null;
  facts: WorkspaceFact[] | null;
  showAll: boolean;
  onOpenPaper: (paperId: string) => void;
}) {
  if (papers === null) return <p className="my-papers-note">Loading the papers…</p>;
  if (papers.length === 0) {
    // The project names papers that are no longer in My library.
    return <p className="my-papers-note">None of this project&apos;s papers are in My library.</p>;
  }
  return (
    <ul className="my-paper-facts">
      {projectPaperRows(papers, facts ?? [])
        .slice(0, showAll ? undefined : ROWS_SHOWN)
        .map(({ paper, factCount }) => (
          <li key={paper.paper_id}>
            <button type="button" onClick={() => onOpenPaper(paper.paper_id)}>
              {paper.title}
              <span className="project-paper-meta">
                {[
                  paperByline(paper.analysis?.authors, paper.analysis?.publication_year),
                  factCount === 0
                    ? "No facts"
                    : `${factCount} ${factCount === 1 ? "fact" : "facts"}`,
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </span>
            </button>
          </li>
        ))}
    </ul>
  );
}

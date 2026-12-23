import { useEffect, useState } from "react";
import { ChatSummary, listProjectChats, Project, WorkspaceFact } from "../lib/api";
import type { Projects } from "../lib/useProjects";
import { ProjectNameForm } from "./ProjectNameForm";

const FACTS_SHOWN = 10;

interface ProjectOverviewProps {
  project: Project;
  projects: Projects;
  accessToken: string | null;
  /** Null while they load. */
  facts: WorkspaceFact[] | null;
  onAsk: () => void;
  onFindPapers: () => void;
  onOpenChat: (sessionId: string) => void;
  onOpenFact: (factId: string) => void;
  onDeleted: () => void;
}

/** The start page of a project: ask about it, its chats and its facts. */
export function ProjectOverview({
  project,
  projects,
  accessToken,
  facts,
  onAsk,
  onFindPapers,
  onOpenChat,
  onOpenFact,
  onDeleted,
}: ProjectOverviewProps) {
  const [chats, setChats] = useState<ChatSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState<"name" | "delete" | null>(null);
  const [allFacts, setAllFacts] = useState(false);
  const papers = project.paper_ids.length;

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
          {papers} {papers === 1 ? "paper" : "papers"}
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
            Delete this project? Its papers stay in My papers, and its chats stay in your chat list.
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
        <button type="button" className="btn primary" onClick={onAsk} disabled={papers === 0}>
          Ask about this project
        </button>
        <button type="button" className="btn secondary" onClick={onFindPapers}>
          Find papers
        </button>
      </div>
      {papers === 0 && (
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

      {papers > 0 && (
        <>
          <h3>Facts</h3>
          {facts === null ? (
            <p className="my-papers-note">Loading the facts…</p>
          ) : facts.length === 0 ? (
            <p className="my-papers-note">There are no facts for these papers yet.</p>
          ) : (
            <ul className="my-paper-facts">
              {facts.slice(0, allFacts ? undefined : FACTS_SHOWN).map((fact) => (
                <li key={fact.fact_id}>
                  <button type="button" onClick={() => onOpenFact(fact.fact_id)}>
                    {fact.title}
                  </button>
                </li>
              ))}
            </ul>
          )}
          {facts && facts.length > FACTS_SHOWN && !allFacts && (
            <button
              type="button"
              className="btn secondary project-more"
              onClick={() => setAllFacts(true)}
            >
              Show all {facts.length} facts
            </button>
          )}
        </>
      )}
    </main>
  );
}

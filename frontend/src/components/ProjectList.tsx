import { useState } from "react";
import type { Projects } from "../lib/useProjects";
import { ProjectNameForm } from "./ProjectNameForm";

/** Switches "My library" between all of the user's papers and one project. */
export function ProjectList({
  projects,
  activeId,
  allCount,
  onSelect,
}: {
  projects: Projects;
  activeId: string | null;
  allCount: number | null;
  onSelect: (projectId: string | null) => void;
}) {
  const [naming, setNaming] = useState(false);
  const row = (id: string | null, name: string, count: number | null) => (
    <li key={id ?? "all"}>
      <button type="button" aria-pressed={activeId === id} onClick={() => onSelect(id)}>
        <span>{name}</span>
        <span className="my-topic-count">{count}</span>
      </button>
    </li>
  );

  return (
    <nav className="project-list" aria-label="Projects">
      <ul>
        {row(null, "All my papers", allCount)}
        {projects.list?.map((p) => row(p.project_id, p.name, p.paper_ids.length))}
      </ul>
      {projects.error && (
        <p className="my-papers-error" role="alert">
          {projects.error}{" "}
          <button type="button" className="text-toggle-btn" onClick={() => void projects.refresh()}>
            Try again
          </button>
        </p>
      )}
      {naming ? (
        <ProjectNameForm
          submitLabel="Create"
          onCancel={() => setNaming(false)}
          onSubmit={async (name) => {
            const project = await projects.create(name);
            setNaming(false);
            onSelect(project.project_id);
          }}
        />
      ) : (
        <button type="button" className="text-toggle-btn" onClick={() => setNaming(true)}>
          + New project
        </button>
      )}
    </nav>
  );
}

import { useState } from "react";
import type { Projects } from "../lib/useProjects";
import { ProjectNameForm } from "./ProjectNameForm";

/** Tick the projects that a paper belongs to. */
export function PaperProjects({
  paperId,
  projects,
  onChanged,
}: {
  paperId: string;
  projects: Projects;
  onChanged: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [naming, setNaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function change(projectId: string, included: boolean) {
    setBusy(true);
    setError(null);
    try {
      await projects.setPaper(projectId, paperId, included);
      await onChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : "The change could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="my-paper-panel" aria-label="Projects with this paper">
      {projects.list?.length === 0 && !naming && <p>You have no projects yet.</p>}
      {projects.list?.map((project) => (
        <label key={project.project_id} className="paper-project">
          <input
            type="checkbox"
            disabled={busy}
            checked={project.paper_ids.includes(paperId)}
            onChange={(event) => void change(project.project_id, event.target.checked)}
          />
          {project.name}
        </label>
      ))}
      {naming ? (
        <ProjectNameForm
          submitLabel="Create and add"
          onCancel={() => setNaming(false)}
          onSubmit={async (name) => {
            const project = await projects.create(name);
            setNaming(false);
            await change(project.project_id, true);
          }}
        />
      ) : (
        <button type="button" className="text-toggle-btn" onClick={() => setNaming(true)}>
          + New project
        </button>
      )}
      {error && (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}

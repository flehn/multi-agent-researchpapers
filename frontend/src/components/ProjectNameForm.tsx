import { FormEvent, useState } from "react";

/** One line to name a new project or rename one. */
export function ProjectNameForm({
  initial = "",
  submitLabel,
  onSubmit,
  onCancel,
}: {
  initial?: string;
  submitLabel: string;
  onSubmit: (name: string) => Promise<void>;
  onCancel: () => void;
}) {
  const [name, setName] = useState(initial);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setSaving(true);
    setError(null);
    try {
      await onSubmit(name.trim());
    } catch (err) {
      setError(err instanceof Error ? err.message : "The project could not be saved.");
      setSaving(false);
    }
  }

  return (
    <form
      className="project-name-form"
      onSubmit={(event) => void submit(event)}
      onKeyDown={(event) => event.key === "Escape" && onCancel()}
    >
      <input
        type="text"
        autoFocus
        maxLength={80}
        placeholder="For example: Agent harness, Sauna"
        aria-label="Project name"
        value={name}
        onChange={(event) => setName(event.target.value)}
      />
      <div className="project-name-actions">
        <button type="submit" className="btn primary btn-sm" disabled={saving || !name.trim()}>
          {submitLabel}
        </button>
        <button type="button" className="btn secondary btn-sm" onClick={onCancel}>
          Cancel
        </button>
      </div>
      {error && (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      )}
    </form>
  );
}

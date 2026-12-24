import { useEffect, useState } from "react";
import { addPaperReferences, BatchIngestionJob } from "../lib/api";
import {
  isActiveJob,
  MAX_REFERENCES_PER_RUN,
  referenceChoices,
  referenceCostText,
  referenceJobText,
} from "../lib/myPapers";

interface AddPaperReferencesProps {
  paperId: string;
  referenceCount: number | null | undefined;
  accessToken: string | null;
  onStarted: (job: BatchIngestionJob) => void;
  /** When set, wraps the panel with a top-right Hide button. */
  onClose?: () => void;
}

/** Admin only: lets an admin pick how many cited references to acquire and extract facts from. */
export function AddPaperReferences({
  paperId,
  referenceCount,
  accessToken,
  onStarted,
  onClose,
}: AddPaperReferencesProps) {
  const choices = referenceChoices(referenceCount);
  const [amount, setAmount] = useState(choices[0] ?? 0);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Sync the selected amount when referenceCount finishes loading after the panel opened.
  useEffect(() => {
    const next = referenceChoices(referenceCount);
    setAmount((current) => (next.includes(current) ? current : (next[0] ?? 0)));
  }, [referenceCount]);

  async function start() {
    setStarting(true);
    setError(null);
    try {
      onStarted(await addPaperReferences(paperId, amount, accessToken));
    } catch (err) {
      setError(err instanceof Error ? err.message : "The references could not be added.");
      setStarting(false);
    }
  }

  const content =
    choices.length === 0 ? (
      <section className="my-paper-panel">
        <p>The app found no reference list in the text of this paper.</p>
      </section>
    ) : (
      <section className="my-paper-panel" aria-label="Add the references of this paper">
        <p>
          {typeof referenceCount === "number"
            ? `The app found about ${referenceCount} ${referenceCount === 1 ? "reference" : "references"} in this paper.`
            : "The references of this paper have not been counted yet."}{" "}
          {typeof referenceCount === "number" && referenceCount > MAX_REFERENCES_PER_RUN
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
              {n === referenceCount ? `All ${n}` : n}
            </button>
          ))}
        </div>
        <p className="my-papers-note">
          The app reads each paper and looks for facts in it. For {amount}{" "}
          {amount === 1 ? "paper" : "papers"} that costs roughly {referenceCostText(amount)} or
          more. Papers behind a paywall are skipped. It runs in the background and you can stop it.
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

  if (!onClose) return content;

  return (
    <div className="my-paper-panel-wrap">
      <button
        type="button"
        className="my-paper-link my-paper-panel-hide"
        aria-label="Hide this section"
        onClick={onClose}
      >
        Hide
      </button>
      {content}
    </div>
  );
}

/** Shows the progress of a paper's newest reference crawl with a Stop control while active. */
export function ReferenceJobStatus({
  job,
  onStop,
}: {
  job: BatchIngestionJob;
  onStop?: (jobId: string) => void;
}) {
  return (
    <p className="my-papers-note" aria-live="polite">
      {referenceJobText(job)}
      {isActiveJob(job) && onStop && (
        <>
          {" "}
          <button
            type="button"
            className="text-toggle-btn"
            onClick={() => onStop(job.job_id)}
          >
            Stop
          </button>
        </>
      )}
    </p>
  );
}

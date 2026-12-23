import { useEffect, useRef, useState } from "react";
import { FeedFactCard, factShareTitle, getPaperFacts, reextractPaperFacts } from "../lib/api";
import { newFacts } from "../lib/factReextraction";

const CHECK_EVERY_MS = 10_000;
// An extraction usually takes one to four minutes, plus the wait in the queue.
const GIVE_UP_AFTER_MS = 8 * 60_000;

type Step =
  | { name: "confirm" }
  | { name: "sending" }
  | { name: "waiting"; requestedAtMs: number }
  | { name: "done"; facts: FeedFactCard[] }
  | { name: "late" }
  | { name: "failed"; message: string };

/** Admin only: confirms, queues a new extraction and shows the new facts once they are stored. */
export function ExtractFactsAgain({
  paperId,
  accessToken,
  onClose,
  onReplaced,
}: {
  paperId: string;
  accessToken: string | null;
  onClose: () => void;
  /** The new facts are stored; reload any list that still shows the old ones. */
  onReplaced?: () => void;
}) {
  const [step, setStep] = useState<Step>({ name: "confirm" });
  const onReplacedRef = useRef(onReplaced);
  onReplacedRef.current = onReplaced;
  const requestedAtMs = step.name === "waiting" ? step.requestedAtMs : null;

  useEffect(() => {
    if (requestedAtMs === null) return;
    const startedAt = Date.now();
    let stopped = false;
    let timer = 0;
    const check = async () => {
      try {
        const { items } = await getPaperFacts(paperId, accessToken, { live: true });
        const facts = newFacts(items, paperId, requestedAtMs);
        if (stopped) return;
        if (facts.length > 0) {
          setStep({ name: "done", facts });
          onReplacedRef.current?.();
          return;
        }
      } catch {
        // A single failed check is not the extraction failing; the next one may work.
      }
      if (stopped) return;
      if (Date.now() - startedAt > GIVE_UP_AFTER_MS) setStep({ name: "late" });
      else timer = window.setTimeout(() => void check(), CHECK_EVERY_MS);
    };
    timer = window.setTimeout(() => void check(), CHECK_EVERY_MS);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [paperId, accessToken, requestedAtMs]);

  async function start() {
    setStep({ name: "sending" });
    try {
      const { requested_at_ms } = await reextractPaperFacts(paperId, accessToken);
      setStep({ name: "waiting", requestedAtMs: requested_at_ms });
    } catch (err) {
      setStep({
        name: "failed",
        message: err instanceof Error ? err.message : "The request failed.",
      });
    }
  }

  if (step.name === "confirm" || step.name === "sending") {
    const sending = step.name === "sending";
    return (
      <div className="inline-confirm-bar" role="alert">
        <span>
          Overwrite this paper's facts for everyone? Old facts also leave saved lists, and links to
          them stop working.
        </span>
        <div className="inline-confirm-actions">
          <button
            type="button"
            className="btn danger btn-sm"
            disabled={sending}
            onClick={() => void start()}
          >
            {sending ? "Starting..." : "Overwrite facts"}
          </button>
          <button
            type="button"
            className="btn secondary btn-sm"
            disabled={sending}
            onClick={onClose}
          >
            Cancel
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="facts-again" role="status">
      {step.name === "waiting" && (
        <p>Extracting new facts. This takes a few minutes. The old facts stay until then.</p>
      )}
      {step.name === "late" && (
        <p>
          No new facts after 8 minutes, so the old ones are still shown. Look for this paper under
          Admin, Observability before you try again.
        </p>
      )}
      {step.name === "failed" && <p>Not started: {step.message}</p>}
      {step.name === "done" && (
        <>
          <p>
            Facts replaced. {step.facts.length} new{" "}
            {step.facts.length === 1 ? "fact" : "facts"}:
          </p>
          <ul>
            {step.facts.map((fact) => (
              <li key={fact.fact_id}>
                <a href={`/facts/${encodeURIComponent(fact.fact_id)}`}>{factShareTitle(fact)}</a>
              </li>
            ))}
          </ul>
        </>
      )}
      {step.name !== "waiting" && (
        <button type="button" className="text-toggle-btn" onClick={onClose}>
          Close
        </button>
      )}
    </div>
  );
}

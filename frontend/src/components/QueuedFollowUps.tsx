import type { FollowUpState, QueuedFollowUp } from "../lib/followUpQueue";

const STATE_LABELS: Record<FollowUpState, string> = {
  sending: "Sending…",
  accepted: "Waiting for the next step",
  next_turn: "Sent after this answer",
};

export function QueuedFollowUps({ items }: { items: QueuedFollowUp[] }) {
  return (
    <ul className="queued-follow-ups" aria-label="Queued messages" aria-live="polite">
      {items.map((item) => (
        <li key={item.id} className="queued-follow-up">
          <span className="queued-follow-up-text">{item.text}</span>
          <span className="queued-follow-up-state">{STATE_LABELS[item.state]}</span>
        </li>
      ))}
    </ul>
  );
}

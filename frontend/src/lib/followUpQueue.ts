/**
 * Messages the user sends while an answer is still running.
 *
 * Each message is offered to the running agent, which adds it before its next model call and
 * confirms with a `follow_up` event. Until then it stays here, so nothing is lost when the run
 * ends first: whatever is left goes out as the next question.
 */

export type FollowUpState = "sending" | "accepted" | "next_turn";

export interface QueuedFollowUp {
  id: string;
  text: string;
  state: FollowUpState;
}

export type DeliverFollowUp = (sessionId: string, item: QueuedFollowUp) => Promise<boolean>;

export class FollowUpQueue {
  private items: QueuedFollowUp[] = [];
  private sessionId: string | null = null;

  constructor(
    private readonly deliver: DeliverFollowUp,
    private readonly onChange: (items: QueuedFollowUp[]) => void
  ) {}

  /** The agent confirmed it is running: deliver what was typed while it was starting. */
  runStarted(sessionId: string): void {
    if (this.sessionId === sessionId) return;
    this.sessionId = sessionId;
    for (const item of this.items) void this.send(sessionId, item);
  }

  runEnded(): void {
    this.sessionId = null;
  }

  add(text: string): void {
    const item: QueuedFollowUp = { id: crypto.randomUUID(), text, state: "sending" };
    this.update([...this.items, item]);
    if (this.sessionId) void this.send(this.sessionId, item);
  }

  /** The agent answered for this message (applied or rejected), so it is no longer waiting. */
  settle(id: string): void {
    this.update(this.items.filter((item) => item.id !== id));
  }

  /** Remove everything still waiting and return it as one message. */
  takeAll(): string {
    const text = this.items.map((item) => item.text).join("\n\n");
    this.update([]);
    return text;
  }

  private async send(sessionId: string, item: QueuedFollowUp): Promise<void> {
    let accepted = false;
    try {
      accepted = await this.deliver(sessionId, item);
    } catch {
      // The message stays queued and goes out as the next question.
    }
    const state: FollowUpState = accepted ? "accepted" : "next_turn";
    this.update(this.items.map((it) => (it.id === item.id ? { ...it, state } : it)));
  }

  private update(items: QueuedFollowUp[]): void {
    this.items = items;
    this.onChange(items);
  }
}

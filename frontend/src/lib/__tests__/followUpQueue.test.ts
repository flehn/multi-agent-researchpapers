import { describe, expect, it, vi } from "vitest";
import { FollowUpQueue, type QueuedFollowUp } from "../followUpQueue";

function setup(deliver: () => Promise<boolean>) {
  let items: QueuedFollowUp[] = [];
  const deliverSpy = vi.fn(deliver);
  const queue = new FollowUpQueue(deliverSpy, (next) => {
    items = next;
  });
  return { queue, deliver: deliverSpy, items: () => items };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("FollowUpQueue", () => {
  it("holds messages until the run has started, then delivers each exactly once", async () => {
    const { queue, deliver, items } = setup(async () => true);
    queue.add("first");
    queue.add("second");
    expect(deliver).not.toHaveBeenCalled();

    queue.runStarted("session-1");
    queue.runStarted("session-1");
    queue.add("third");
    await flush();

    expect(deliver.mock.calls.length).toBe(3);
    expect(items().map((i) => [i.text, i.state])).toEqual([
      ["first", "accepted"],
      ["second", "accepted"],
      ["third", "accepted"],
    ]);
  });

  it("removes a message once the agent has answered for it", async () => {
    const { queue, items } = setup(async () => true);
    queue.runStarted("session-1");
    queue.add("first");
    queue.add("second");
    queue.settle(items()[0].id);
    await flush();
    expect(items().map((i) => i.text)).toEqual(["second"]);
  });

  it("keeps refused and failed messages for the next question", async () => {
    const refused = setup(async () => false);
    refused.queue.runStarted("session-1");
    refused.queue.add("late");
    const failed = setup(async () => {
      throw new Error("offline");
    });
    failed.queue.runStarted("session-1");
    failed.queue.add("one");
    failed.queue.add("two");
    await flush();

    expect(refused.items()[0].state).toBe("next_turn");
    expect(failed.queue.takeAll()).toBe("one\n\ntwo");
    expect(failed.items()).toEqual([]);
  });

  it("does not deliver to a run that has ended", () => {
    const { queue, deliver } = setup(async () => true);
    queue.runStarted("session-1");
    queue.runEnded();
    queue.add("next");
    expect(deliver).not.toHaveBeenCalled();
  });
});

import { describe, expect, it } from "vitest";
import type { FeedFactCard } from "../api";
import { newFacts } from "../factReextraction";

const fact = (id: string, created_at_ms: number, supporting_paper_ids: string[] = []) =>
  ({ fact_id: id, paper_id: "p-1", created_at_ms, supporting_paper_ids }) as FeedFactCard;

describe("newFacts", () => {
  it("finds nothing while the old facts are still stored", () => {
    expect(newFacts([fact("old", 10)], "p-1", 100)).toEqual([]);
  });

  it("returns only facts written after the request", () => {
    const found = newFacts([fact("old", 10), fact("new", 120, ["p-1"])], "p-1", 100);
    expect(found.map((f) => f.fact_id)).toEqual(["new"]);
  });

  it("does not take a fact combined with another paper for the new extraction", () => {
    expect(newFacts([fact("combined", 120, ["p-1", "p-2"])], "p-1", 100)).toEqual([]);
  });
});

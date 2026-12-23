import { describe, expect, it } from "vitest";
import type { BatchIngestionJob, PaperMetadata } from "../api";
import {
  factsState,
  FACTS_EXPECTED_WITHIN_MS,
  justAddedFirst,
  referenceChoices,
  referenceJobFor,
  referenceJobText,
  splitByOrigin,
} from "../myPapers";

const paper = (id: string, createdAt: number, parent = "") =>
  ({ paper_id: id, created_at_ms: createdAt, reference_parent_id: parent }) as PaperMetadata;

const job = (overrides: Partial<BatchIngestionJob>) =>
  ({
    job_id: "j",
    job_type: "reference_crawl",
    seed_paper_id: "p",
    status: "running",
    created_at_ms: 1,
    total_items: 10,
    saved_count: 3,
    duplicate_count: 1,
    paywalled_count: 1,
    rejected_count: 0,
    failed_count: 1,
    ...overrides,
  }) as BatchIngestionJob;

describe("my papers", () => {
  it("offers amounts up to what the paper lists and the server allows", () => {
    expect(referenceChoices(7)).toEqual([7]);
    expect(referenceChoices(42)).toEqual([10, 25, 42]);
    expect(referenceChoices(900)).toEqual([10, 25, 50, 100, 200]);
    expect(referenceChoices(0)).toEqual([]);
    expect(referenceChoices(null)).toEqual([10, 25, 50]);
  });

  it("keeps papers from references apart from the user's own", () => {
    const split = splitByOrigin([paper("a", 1), paper("b", 2, "a")]);
    expect(split.own.map((p) => p.paper_id)).toEqual(["a"]);
    expect(split.fromReferences.map((p) => p.paper_id)).toEqual(["b"]);
  });

  it("puts a paper the library already had on top once it is added again", () => {
    const order = justAddedFirst([paper("new", 9), paper("old", 1), paper("mid", 5)], ["old"]);
    expect(order.map((p) => p.paper_id)).toEqual(["old", "new", "mid"]);
  });

  it("tells waiting apart from finished without a usable fact", () => {
    const base = { shown: 0, storedCount: 0, expected: true, waitedMs: 0 };
    expect(factsState(base)).toBe("waiting");
    expect(factsState({ ...base, storedCount: 2 })).toBe("none_passed");
    expect(factsState({ ...base, shown: 1 })).toBe("ready");
    expect(factsState({ ...base, expected: false })).toBe("none");
    expect(factsState({ ...base, waitedMs: FACTS_EXPECTED_WITHIN_MS })).toBe("late");
  });

  it("describes the newest reference run of a paper", () => {
    const newest = job({ job_id: "new", created_at_ms: 5 });
    const jobs = [job({}), newest, job({ job_id: "other", seed_paper_id: "q", created_at_ms: 9 })];
    expect(referenceJobFor(jobs, "p")).toBe(newest);
    expect(referenceJobText(newest)).toBe("Adding references: 4 of 10 added, 2 not available");
    expect(referenceJobText(job({ total_items: 0 }))).toBe("Reading the reference list");
    expect(referenceJobText(job({ status: "cancelled" }))).toMatch(/^Stopped: /);
  });
});

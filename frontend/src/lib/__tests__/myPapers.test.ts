import { describe, expect, it } from "vitest";
import type { BatchIngestionJob, WorkspacePaper } from "../api";
import {
  factsState,
  FACTS_EXPECTED_WITHIN_MS,
  groupByTopic,
  inProject,
  matchesSearch,
  projectPaperRows,
  referenceChoices,
  referenceJobFor,
  referenceJobText,
  withLiveFacts,
} from "../myPapers";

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
  it("shows only a project's papers and their facts, and everything without a project", () => {
    const workspace = {
      papers: [{ paper_id: "a" }, { paper_id: "b" }] as WorkspacePaper[],
      facts: [
        { fact_id: "1", paper_id: "a", title: "", topic: "ai" },
        { fact_id: "2", paper_id: "b", title: "", topic: "ai" },
      ],
    };
    const part = inProject(workspace, ["b", "gone"]);
    expect(part.papers.map((p) => p.paper_id)).toEqual(["b"]);
    expect(part.facts.map((f) => f.fact_id)).toEqual(["2"]);
    expect(inProject(workspace, []).papers).toEqual([]);
    expect(inProject(workspace, null)).toBe(workspace);
  });

  it("lists a project's papers newest first with their number of facts", () => {
    const papers = [
      { paper_id: "old", title: "B", created_at_ms: 1 },
      { paper_id: "new", title: "C", created_at_ms: 9 },
      { paper_id: "tie", title: "A", created_at_ms: 1 },
    ] as WorkspacePaper[];
    const facts = ["new", "new", "tie", "elsewhere"].map((paper_id, i) => ({
      fact_id: String(i),
      paper_id,
      title: "",
      topic: "ai",
    }));
    expect(projectPaperRows(papers, facts).map((r) => [r.paper.paper_id, r.factCount])).toEqual([
      ["new", 2],
      ["tie", 1],
      ["old", 0],
    ]);
    expect(papers.map((p) => p.paper_id)).toEqual(["old", "new", "tie"]);
  });

  it("offers amounts up to what the paper lists and the server allows", () => {
    expect(referenceChoices(7)).toEqual([7]);
    expect(referenceChoices(42)).toEqual([10, 25, 42]);
    expect(referenceChoices(900)).toEqual([10, 25, 50, 100, 200]);
    expect(referenceChoices(0)).toEqual([]);
    expect(referenceChoices(null)).toEqual([10, 25, 50]);
  });

  it("groups by topic with the largest first and unknown topics last", () => {
    const rows = [null, "other", "other", "other", "ai", "neuroscience", "ai"].map((topic) => ({
      topic,
    }));
    expect(groupByTopic(rows).map((g) => [g.label, g.items.length])).toEqual([
      ["AI & Robotics", 2],
      ["Neuroscience", 1],
      ["Other", 3],
      ["No topic yet", 1],
    ]);
  });

  it("finds titles by any words in any order", () => {
    expect(matchesSearch("Neural dynamics of composition", " composition NEURAL ")).toBe(true);
    expect(matchesSearch("Neural dynamics", "neural sleep")).toBe(false);
    expect(matchesSearch("Anything", "")).toBe(true);
  });

  it("shows new facts and their topic before the server list contains them", () => {
    const fact = { fact_id: "f", paper_id: "p", title: "Why?", topic: "ai" };
    const papers = [{ paper_id: "p", topic: null }] as WorkspacePaper[];
    const merged = withLiveFacts({ papers, facts: [] }, [fact]);
    expect(merged.papers[0].topic).toBe("ai");
    expect(withLiveFacts(merged, [fact]).facts).toEqual([fact]);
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

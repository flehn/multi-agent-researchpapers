import { describe, expect, it } from "vitest";
import { caveatText, factPapers, studyYears } from "../factCard";

describe("studyYears", () => {
  it("reads the last year of each citation", () => {
    expect(studyYears({ citation_short: "KIM ET AL., NEURIPS 2024, 2025" })).toBe("2025");
    expect(
      studyYears({
        citation_short: "",
        supporting_citations: ["MAOZ ET AL., 2018", "RIGOTTI ET AL., NATURE, 2010"],
      })
    ).toBe("2010–2018");
  });

  it("shows nothing when the year is unknown", () => {
    expect(studyYears({ citation_short: "SCHULER ET AL., PREPRINT, N.D." })).toBe("");
  });
});

describe("caveatText", () => {
  it("does not repeat the section title", () => {
    expect(caveatText("Keep in mind this was a small study.")).toBe("This was a small study.");
    expect(caveatText("Keep in mind that, so far, n=3.")).toBe("So far, n=3.");
    expect(caveatText("Only mice were tested.")).toBe("Only mice were tested.");
    expect(caveatText(undefined)).toBe("");
  });
});

describe("factPapers", () => {
  const fact = {
    paper_id: "p1",
    paper_title: "Main paper",
    citation_short: "A, 2018 + B, 2010",
    citation_pages: [6],
    supporting_paper_ids: ["p1", "p2"],
    supporting_citations: ["A, 2018", "B, 2010"],
  };

  it("lists every paper with its own citation", () => {
    expect(factPapers(fact)).toEqual([
      { paperId: "p1", title: "Main paper", citation: "A, 2018", page: 6 },
      { paperId: "p2", title: "", citation: "B, 2010" },
    ]);
  });

  it("does not guess which citation belongs to a paper", () => {
    const papers = factPapers({ ...fact, supporting_citations: ["A, 2018", "B, 2010", "C, 2011"] });
    expect(papers[1].citation).toBe("Supporting paper");
  });
});

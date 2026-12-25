import { describe, expect, it } from "vitest";
import { libraryChatScope } from "../libraryChat";

const base = {
  picked: [] as string[],
  titleOf: (id: string) => (id === "p1" ? "Low-dimensional codes" : undefined),
  project: { name: "Neural Dimensions", paper_ids: ["p1", "p2"] },
  wholeLibrary: false,
  factClaim: null,
};

describe("library chat scope", () => {
  it("searches the open project, or the whole library without one", () => {
    const own = libraryChatScope(base);
    expect(own.scope).toBe("the 2 papers in Neural Dimensions");
    expect(own.change).toBeNull();
    expect(own.placeholder).toBe("Ask about Neural Dimensions...");
    expect(libraryChatScope({ ...base, project: null }).scope).toBe("the whole library");
    // A project without papers has nothing to narrow the search to.
    expect(libraryChatScope({ ...base, project: { name: "Empty", paper_ids: [] } }).scope).toBe(
      "the whole library"
    );
  });

  it("names a chosen paper and offers to widen again", () => {
    const one = libraryChatScope({ ...base, picked: ["p1"] });
    expect(one.scope).toBe("\u201cLow-dimensional codes\u201d");
    expect(one.change).toBe("widen");
    expect(one.changeLabel).toBe("Search the whole project");
    expect(one.emptyHint).toBe("Ask a question about this paper.");
    expect(libraryChatScope({ ...base, picked: ["x"] }).scope).toBe("the chosen paper");
    expect(libraryChatScope({ ...base, picked: ["p1", "p2"] }).scope).toBe("2 chosen papers");
    expect(libraryChatScope({ ...base, project: null, picked: ["p1"] }).changeLabel).toBe(
      "Search the whole library"
    );
  });

  it("offers the project back when its chat searches the whole library", () => {
    const wide = libraryChatScope({ ...base, wholeLibrary: true });
    expect(wide.scope).toBe("the whole library");
    expect(wide.change).toBe("project");
    expect(wide.changeLabel).toBe("Search only Neural Dimensions");
  });

  it("mentions a loaded fact", () => {
    expect(libraryChatScope({ ...base, picked: ["p1"], factClaim: "PFC uses 3 to 6 dimensions" }).emptyHint).toBe(
      "Ask a question about the fact \u201cPFC uses 3 to 6 dimensions\u201d."
    );
  });
});

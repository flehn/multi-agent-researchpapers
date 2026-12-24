import { describe, expect, it } from "vitest";
import { externalStudyLink, paperByline, paperIdFromPath } from "../study";

describe("paperByline", () => {
  it("shortens long author lists and leaves out what is unknown", () => {
    expect(paperByline(["A", "B", "C"], 2025)).toBe("A and others, 2025");
    expect(paperByline(["A", "B"], null)).toBe("A and B");
    expect(paperByline(undefined, undefined)).toBe("");
  });
});

describe("paperIdFromPath", () => {
  it("reads shared paper links only", () => {
    expect(paperIdFromPath("/paper/abc123")).toBe("abc123");
    expect(paperIdFromPath("/paper/abc123/")).toBe("abc123");
    expect(paperIdFromPath("/papers")).toBeNull();
    expect(paperIdFromPath("/facts/abc")).toBeNull();
    expect(paperIdFromPath("/paper/%E0%A4%A")).toBeNull();
  });
});

describe("externalStudyLink", () => {
  it("never links to anything but a web address", () => {
    const none = { doi: "", arxiv_id: "", source_url: "" };
    expect(externalStudyLink({ ...none, source_url: "javascript:alert(1)" })).toBeNull();
    expect(externalStudyLink({ ...none, doi: "10.1/x" })?.href).toBe("https://doi.org/10.1/x");
  });
});

import { describe, expect, it, vi } from "vitest";
import { loadRawTextFallback } from "../paperRawText";

const page = { page_number: 1, text: "Parsed page text" };

describe("loadRawTextFallback", () => {
  it("does not fetch the raw file when parsed pages exist but full_text is empty", async () => {
    const fetchRawFile = vi.fn().mockRejectedValue(new Error("Failed to fetch"));
    const doc = { pages: [page], full_text: "", has_raw_file: true };
    await expect(loadRawTextFallback(doc, fetchRawFile)).resolves.toBeNull();
    expect(fetchRawFile).not.toHaveBeenCalled();
  });

  it("does not fetch when full_text exists or there is no raw file", async () => {
    const fetchRawFile = vi.fn();
    await loadRawTextFallback({ pages: [], full_text: "text", has_raw_file: true }, fetchRawFile);
    await loadRawTextFallback({ pages: [], full_text: "", has_raw_file: false }, fetchRawFile);
    expect(fetchRawFile).not.toHaveBeenCalled();
  });

  it("returns the raw text when there are no pages and no full_text", async () => {
    const fetchRawFile = vi.fn().mockResolvedValue({ blob: new Blob(["raw text"]) });
    const doc = { pages: [], full_text: "", has_raw_file: true };
    await expect(loadRawTextFallback(doc, fetchRawFile)).resolves.toBe("raw text");
  });

  it("surfaces the fetch error when there is nothing else to show", async () => {
    const fetchRawFile = vi.fn().mockRejectedValue(new Error("Failed to fetch"));
    const doc = { pages: [], full_text: "", has_raw_file: true };
    await expect(loadRawTextFallback(doc, fetchRawFile)).rejects.toThrow("Failed to fetch");
  });
});

import { describe, expect, it } from "vitest";
import { DEFAULT_MAIN_MODEL_ID, normalizeMainModelId } from "../api";
import { formatDurationHuman, formatTokensCompact } from "../observabilityDescriptions";

describe("normalizeMainModelId", () => {
  it("maps legacy :free aliases and unknown ids to the default model", () => {
    expect(normalizeMainModelId("meta/muse-ember-1.1:free")).toBe(DEFAULT_MAIN_MODEL_ID);
    expect(normalizeMainModelId("  ")).toBe(DEFAULT_MAIN_MODEL_ID);
    expect(normalizeMainModelId("some/unknown-model")).toBe(DEFAULT_MAIN_MODEL_ID);
  });
});

describe("observability formatters", () => {
  it("formats durations", () => {
    expect(formatDurationHuman(250)).toBe("250 ms");
    expect(formatDurationHuman(1500)).toBe("1.5 s");
    expect(formatDurationHuman(125_000)).toBe("2m 5s");
    expect(formatDurationHuman(-1)).toBe("—");
  });

  it("formats token counts compactly", () => {
    expect(formatTokensCompact(950)).toBe("950");
    expect(formatTokensCompact(12_300)).toBe("12.3k");
    expect(formatTokensCompact(2_500_000)).toBe("2.5M");
  });
});

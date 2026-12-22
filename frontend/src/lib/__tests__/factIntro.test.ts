import { describe, expect, it } from "vitest";
import { factIntro } from "../factIntro";

const full = {
  intro_question: "Can a walk after dinner lower blood sugar?",
  intro_background: "Blood sugar rises after a meal.",
  simple_finding: "It was lower when 48 adults with diabetes walked.",
};

describe("factIntro", () => {
  it("returns the three texts of a complete opening", () => {
    expect(factIntro(full)?.question).toBe(full.intro_question);
  });

  it("falls back to the exact claim for old cards and partial openings", () => {
    expect(factIntro({})).toBeNull();
    expect(factIntro({ ...full, simple_finding: " " })).toBeNull();
  });
});

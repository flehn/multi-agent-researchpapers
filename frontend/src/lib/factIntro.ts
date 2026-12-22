import type { FeedFactCard } from "./api";

export interface FactIntroTexts {
  question: string;
  background: string;
  finding: string;
}

/**
 * The plain opening of a fact card. Null unless all three texts exist: they were checked together,
 * so a partial opening falls back to the exact claim.
 */
export function factIntro(
  fact: Pick<FeedFactCard, "intro_question" | "intro_background" | "simple_finding">
): FactIntroTexts | null {
  const question = (fact.intro_question ?? "").trim();
  const background = (fact.intro_background ?? "").trim();
  const finding = (fact.simple_finding ?? "").trim();
  return question && background && finding ? { question, background, finding } : null;
}

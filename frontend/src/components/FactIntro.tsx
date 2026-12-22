import type { FactIntroTexts } from "../lib/factIntro";

/** Background and plain answer shown under the card's question. */
export function FactIntroBody({ intro }: { intro: FactIntroTexts }) {
  return (
    <div className="simple-feed-intro">
      <p className="simple-feed-intro-background">{intro.background}</p>
      <div className="simple-feed-intro-answer">
        <span className="simple-feed-label">What the study found</span>
        <p>{intro.finding}</p>
      </div>
    </div>
  );
}

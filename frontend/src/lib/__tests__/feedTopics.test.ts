import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { FeedTopics } from "../../components/FeedTopics";
import css from "../../feed-topics.css?raw";
import type { FeedDomainCount } from "../api";

const topics: FeedDomainCount[] = [
  { slug: "neuroscience", label: "Neuroscience", count: 758 },
  { slug: "other", label: "Other", count: 418 },
];

describe("feed topics", () => {
  it("lists every topic, marks the selected one and starts closed", () => {
    const html = renderToStaticMarkup(
      createElement(FeedTopics, { topics, selected: "neuroscience", onSelect: () => {} })
    );
    expect(html.match(/<li>/g)).toHaveLength(3);
    expect(html.match(/aria-pressed="true"/g)).toHaveLength(1);
    expect(html).toContain("Topic: <strong>Neuroscience</strong>");
    expect(html).toContain('aria-expanded="false"');
  });

  it("hides the closed list on narrow screens only", () => {
    const [wide, narrow] = css.split("@media (max-width: 980px)");
    expect(narrow).toMatch(/\.feed-topics-list \{\s+display: none;/);
    expect(wide).not.toMatch(/\.feed-topics-list \{\s+display: none;/);
  });
});

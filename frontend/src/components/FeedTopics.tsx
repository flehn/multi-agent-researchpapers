import { useState } from "react";
import type { FeedDomain, FeedDomainCount } from "../lib/api";

interface FeedTopicsProps {
  topics: FeedDomainCount[];
  selected: FeedDomain | null;
  onSelect: (topic: FeedDomain | null) => void;
}

/** Topic filter: a list beside the feed, or a closed menu on narrow screens. */
export function FeedTopics({ topics, selected, onSelect }: FeedTopicsProps) {
  // Only matters on narrow screens; feed-topics.css always shows the list beside the feed.
  const [open, setOpen] = useState(false);
  const selectedLabel = topics.find((topic) => topic.slug === selected)?.label ?? "All";

  const choose = (topic: FeedDomain | null) => {
    setOpen(false);
    onSelect(topic);
  };

  return (
    <nav className="feed-topics" aria-label="Filter by topic">
      <div className="feed-topics-panel">
        <h3 className="feed-topics-title">Topics</h3>
        <button
          type="button"
          className="feed-topics-toggle"
          aria-expanded={open}
          aria-controls="feed-topics-list"
          onClick={() => setOpen((value) => !value)}
        >
          <span>
            Topic: <strong>{selectedLabel}</strong>
          </span>
          <span className="feed-topics-chevron" aria-hidden="true">
            ▾
          </span>
        </button>
        <ul id="feed-topics-list" className={open ? "feed-topics-list open" : "feed-topics-list"}>
          <li>
            <button type="button" aria-pressed={selected === null} onClick={() => choose(null)}>
              All
            </button>
          </li>
          {topics.map((topic) => (
            <li key={topic.slug}>
              <button
                type="button"
                aria-pressed={selected === topic.slug}
                onClick={() => choose(topic.slug)}
              >
                <span>{topic.label}</span>
                <span className="feed-topics-count">{topic.count}</span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </nav>
  );
}

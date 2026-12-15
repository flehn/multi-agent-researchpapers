import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BackfillFactsResult,
  FeedFactCard,
  FeedResponse,
  UserInterest,
  addInterest,
  backfillFeedFacts,
  deleteInterest,
  fetchVisualAssetBlobUrl,
  getFeed,
  sendFactFeedback,
  updateInterest,
} from "../lib/api";

interface FeedPageProps {
  accessToken: string | null;
  cognitoReady: boolean;
  onOpenPaper: (paperId: string, initialPage?: number) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onRequireAuth?: () => void;
}

function FeedFigureThumb({
  imageUrl,
  alt,
  accessToken,
  onClick,
}: {
  imageUrl: string;
  alt: string;
  accessToken: string | null;
  onClick?: () => void;
}) {
  const isApiRelative = imageUrl.startsWith("/api/") || imageUrl.startsWith("/papers/");
  const [resolvedSrc, setResolvedSrc] = useState<string | null>(
    isApiRelative && accessToken ? null : imageUrl
  );
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
    if (!imageUrl) {
      setResolvedSrc(null);
      return;
    }
    if (!isApiRelative || !accessToken) {
      setResolvedSrc(imageUrl);
      return;
    }
    let active = true;
    let objectUrl: string | null = null;
    fetchVisualAssetBlobUrl(imageUrl, accessToken)
      .then((url) => {
        if (!active) {
          URL.revokeObjectURL(url);
          return;
        }
        objectUrl = url;
        setResolvedSrc(url);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [imageUrl, accessToken, isApiRelative]);

  if (failed || !resolvedSrc) return null;

  return (
    <button
      type="button"
      className="qualia-stage-thumb-btn"
      onClick={onClick}
      title="Open paper figure"
      aria-label={`Open figure from ${alt}`}
    >
      <img
        src={resolvedSrc}
        alt={alt}
        className="qualia-stage-thumb-img"
        loading="lazy"
        onError={() => setFailed(true)}
      />
    </button>
  );
}

const STARTER_TOPICS = [
  "Nutrition",
  "Metabolic Health",
  "Neuroscience",
  "Longevity",
  "Large Language Models",
  "Clinical Trials",
];

function renderHighlightedClaim(claimText: string, highlightPhrase: string) {
  const cleanClaim = (claimText || "").trim();
  const cleanHighlight = (highlightPhrase || "").trim();
  if (!cleanHighlight) {
    return <span>{cleanClaim}</span>;
  }
  const idx = cleanClaim.indexOf(cleanHighlight);
  if (idx === -1) {
    const lowerIdx = cleanClaim.toLowerCase().indexOf(cleanHighlight.toLowerCase());
    if (lowerIdx === -1) {
      return <span>{cleanClaim}</span>;
    }
    const before = cleanClaim.slice(0, lowerIdx);
    const matched = cleanClaim.slice(lowerIdx, lowerIdx + cleanHighlight.length);
    const after = cleanClaim.slice(lowerIdx + cleanHighlight.length);
    return (
      <>
        {before}
        <strong>{matched}</strong>
        {after}
      </>
    );
  }
  const before = cleanClaim.slice(0, idx);
  const after = cleanClaim.slice(idx + cleanHighlight.length);
  return (
    <>
      {before}
      <strong>{cleanHighlight}</strong>
      {after}
    </>
  );
}

function sourceBadgeLabel(source: UserInterest["source"]): string {
  switch (source) {
    case "explicit":
      return "Topic";
    case "paper":
      return "Papers";
    case "chat":
      return "Chats";
    case "feedback":
      return "Likes";
    default:
      return source;
  }
}

function renderEvidenceDots(rating: number) {
  const clamped = Math.max(1, Math.min(5, Math.round(rating)));
  return (
    <span className="feed-rigor-dots" aria-label={`Evidence rating ${clamped} of 5`}>
      {[1, 2, 3, 4, 5].map((n) => (
        <span key={n} className={n <= clamped ? "feed-rigor-dot filled" : "feed-rigor-dot"} />
      ))}
    </span>
  );
}

interface PaperFactGroup {
  groupKey: string;
  isSynthesis: boolean;
  paperId: string;
  paperTitle: string;
  citationShort: string;
  supportingPaperIds: string[];
  supportingCitations: string[];
  visualTheme: FeedFactCard["visual_theme"];
  studyDesignLabel: string;
  topics: string[];
  facts: FeedFactCard[];
}

function PaperDocIcon() {
  return (
    <svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
      <path d="M5 2.75h6.5L15.75 7v10.25H5V2.75Z" strokeLinejoin="round" />
      <path d="M11.5 2.75V7h4.25" strokeLinejoin="round" />
      <path d="M7.5 10.5h5.5M7.5 13.5h4" strokeLinecap="round" />
    </svg>
  );
}

function HeartIcon({ filled }: { filled: boolean }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="18"
      height="18"
      fill={filled ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.75"
      aria-hidden="true"
    >
      <path
        d="M12 20.25s-7.5-4.65-9.2-9.05C1.5 7.85 3.65 4.5 7.2 4.5c2.05 0 3.65 1.15 4.8 2.65 1.15-1.5 2.75-2.65 4.8-2.65 3.55 0 5.7 3.35 4.4 6.7-1.7 4.4-9.2 9.05-9.2 9.05Z"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function BookmarkIcon({ filled }: { filled: boolean }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="18"
      height="18"
      fill={filled ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.75"
      aria-hidden="true"
    >
      <path
        d="M6.25 4.25h11.5v15.75L12 16l-5.75 4V4.25Z"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function AskAgentIcon() {
  return (
    <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <path
        d="M3.5 4.5h13v9.25H8.25L4.75 16.5v-2.75H3.5V4.5Z"
        strokeLinejoin="round"
      />
      <path d="M7 8.5h6M7 11h3.75" strokeLinecap="round" />
    </svg>
  );
}

function DismissIcon() {
  return (
    <svg viewBox="0 0 20 20" width="15" height="15" fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
      <path d="M5.5 5.5 14.5 14.5M14.5 5.5 5.5 14.5" strokeLinecap="round" />
    </svg>
  );
}

function matchesFactLocally(fact: FeedFactCard, query: string): boolean {
  const cleaned = query.trim().toLowerCase();
  if (!cleaned) return true;
  const terms = cleaned.match(/[a-z0-9]+/g) ?? cleaned.split(/\s+/).filter(Boolean);
  if (terms.length === 0) return true;
  const glossaryParts: string[] = [];
  for (const entry of fact.glossary ?? []) {
    if (entry.term) glossaryParts.push(entry.term);
    if (entry.plain_meaning) glossaryParts.push(entry.plain_meaning);
  }
  const haystack = [
    fact.claim_text,
    fact.highlight_phrase,
    fact.framing,
    fact.plain_description ?? "",
    fact.key_caveat,
    fact.methodology_summary ?? "",
    fact.evidence_quote,
    fact.revision_note ?? "",
    fact.sample_size,
    fact.study_design_label,
    ...fact.topics,
    ...glossaryParts,
  ]
    .join("\n")
    .toLowerCase();
  return terms.every((t) => haystack.includes(t));
}

export function FeedPage({
  accessToken,
  cognitoReady,
  onOpenPaper,
  onAskAgentAboutFact,
  onRequireAuth,
}: FeedPageProps) {
  const isGuest = cognitoReady && !accessToken;

  const [feed, setFeed] = useState<FeedResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [activeTopic, setActiveTopic] = useState<string | null>(null);
  const [savedOnly, setSavedOnly] = useState(false);
  const [factQuery, setFactQuery] = useState("");
  const [debouncedFactQuery, setDebouncedFactQuery] = useState("");
  const [corpusTopics, setCorpusTopics] = useState<string[]>([]);
  const [newInterest, setNewInterest] = useState("");
  const [addingInterest, setAddingInterest] = useState(false);
  const [showMuted, setShowMuted] = useState(false);
  const [interestsOpen, setInterestsOpen] = useState(false);
  const [topicSearch, setTopicSearch] = useState("");
  const interestsDropdownRef = useRef<HTMLElement | null>(null);
  const loadSeqRef = useRef(0);

  const [backfilling, setBackfilling] = useState(false);
  const [backfillResult, setBackfillResult] = useState<BackfillFactsResult | null>(null);

  const [expandedFactIds, setExpandedFactIds] = useState<Record<string, boolean>>({});
  const [busyFactIds, setBusyFactIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (isGuest && savedOnly) {
      setSavedOnly(false);
    }
  }, [isGuest, savedOnly]);

  useEffect(() => {
    const trimmed = factQuery.trim();
    if (!trimmed) {
      setDebouncedFactQuery("");
      return;
    }
    const timer = window.setTimeout(() => {
      setDebouncedFactQuery(trimmed);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [factQuery]);

  useEffect(() => {
    if (!interestsOpen) {
      setTopicSearch("");
      return;
    }
    const handlePointerDown = (event: MouseEvent) => {
      if (
        interestsDropdownRef.current &&
        !interestsDropdownRef.current.contains(event.target as Node)
      ) {
        setInterestsOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setInterestsOpen(false);
      }
    };
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [interestsOpen]);

  const loadFeed = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    setLoading(true);
    setLoadingMore(false);
    setError(null);
    try {
      const data = await getFeed(accessToken, {
        topic: activeTopic,
        query: debouncedFactQuery || null,
        savedOnly: isGuest ? false : savedOnly,
        limit: 48,
      });
      if (seq !== loadSeqRef.current) return;
      setFeed(data);
      if (!activeTopic && !savedOnly && !debouncedFactQuery && data.items.length > 0) {
        const counts = new Map<string, number>();
        for (const item of data.items) {
          for (const t of item.topics) {
            const label = t.trim();
            if (!label) continue;
            counts.set(label, (counts.get(label) ?? 0) + 1);
          }
        }
        const sorted = Array.from(counts.entries())
          .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
          .map(([label]) => label)
          .slice(0, 14);
        if (sorted.length > 0) {
          setCorpusTopics(sorted);
        }
      }
    } catch (err) {
      if (seq !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Failed to load Knowledge Timeline.");
    } finally {
      if (seq === loadSeqRef.current) {
        setLoading(false);
      }
    }
  }, [accessToken, isGuest, activeTopic, debouncedFactQuery, savedOnly]);

  const loadMoreFacts = useCallback(async () => {
    const cursor = feed?.next_cursor;
    if (!cursor || loadingMore || loading) return;
    const seq = loadSeqRef.current;
    setLoadingMore(true);
    setError(null);
    try {
      const page = await getFeed(accessToken, {
        topic: activeTopic,
        query: debouncedFactQuery || null,
        savedOnly: isGuest ? false : savedOnly,
        limit: 48,
        cursor,
      });
      if (seq !== loadSeqRef.current) return;
      setFeed((prev) => {
        if (!prev) return page;
        const existingIds = new Set(prev.items.map((item) => item.fact_id));
        const appended = page.items.filter((item) => !existingIds.has(item.fact_id));
        return {
          ...page,
          items: [...prev.items, ...appended],
        };
      });
    } catch (err) {
      if (seq !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Could not load more facts.");
    } finally {
      if (seq === loadSeqRef.current) {
        setLoadingMore(false);
      }
    }
  }, [feed?.next_cursor, loadingMore, loading, accessToken, activeTopic, debouncedFactQuery, isGuest, savedOnly]);

  useEffect(() => {
    void loadFeed();
  }, [loadFeed]);

  const handleAddInterest = async (e: FormEvent) => {
    e.preventDefault();
    const cleaned = newInterest.trim();
    if (cleaned.length < 2) return;
    setAddingInterest(true);
    setError(null);
    try {
      await addInterest(cleaned, accessToken, false);
      setNewInterest("");
      await loadFeed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add interest.");
    } finally {
      setAddingInterest(false);
    }
  };

  const handleQuickAddInterest = async (topic: string) => {
    setAddingInterest(true);
    setError(null);
    try {
      await addInterest(topic, accessToken, false);
      await loadFeed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add interest.");
    } finally {
      setAddingInterest(false);
    }
  };

  const handleTogglePin = async (interest: UserInterest) => {
    try {
      const updated = await updateInterest(
        interest.slug,
        { pinned: !interest.pinned },
        accessToken
      );
      setFeed((prev) => (prev ? { ...prev, profile: updated } : prev));
      void loadFeed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update interest.");
    }
  };

  const handleToggleMute = async (interest: UserInterest) => {
    try {
      const updated = await updateInterest(interest.slug, { muted: !interest.muted }, accessToken);
      setFeed((prev) => (prev ? { ...prev, profile: updated } : prev));
      if (!interest.muted && activeTopic === interest.label) {
        setActiveTopic(null);
      }
      void loadFeed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update interest.");
    }
  };

  const handleRemoveInterest = async (interest: UserInterest) => {
    try {
      const updated = await deleteInterest(interest.slug, accessToken);
      setFeed((prev) => (prev ? { ...prev, profile: updated } : prev));
      if (activeTopic === interest.label) {
        setActiveTopic(null);
      }
      void loadFeed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not remove interest.");
    }
  };

  const handleBackfill = async (force = false) => {
    setBackfilling(true);
    setBackfillResult(null);
    setError(null);
    const aggregate: BackfillFactsResult = {
      papers_scanned: 0,
      papers_processed: 0,
      papers_skipped_existing: 0,
      facts_created: 0,
      facts_verified: 0,
      facts_rejected: 0,
      errors: [],
    };
    try {
      const targetBatches = force ? 1 : 8;
      for (let batchIdx = 0; batchIdx < targetBatches; batchIdx += 1) {
        const summary = await backfillFeedFacts(accessToken, { limit: 3, force });
        aggregate.papers_scanned = Math.max(aggregate.papers_scanned, summary.papers_scanned);
        aggregate.papers_processed += summary.papers_processed;
        aggregate.papers_skipped_existing = summary.papers_skipped_existing;
        aggregate.facts_created += summary.facts_created;
        aggregate.facts_verified += summary.facts_verified;
        aggregate.facts_rejected += summary.facts_rejected;
        aggregate.errors.push(...(summary.errors ?? []));
        setBackfillResult({ ...aggregate });
        await loadFeed();
        if (summary.papers_processed < 3) {
          break;
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fact backfill failed.");
    } finally {
      setBackfilling(false);
    }
  };

  const handleFeedback = async (
    fact: FeedFactCard,
    action: "save" | "unsave" | "like" | "unlike" | "dismiss"
  ) => {
    if (isGuest) {
      onRequireAuth?.();
      return;
    }
    setBusyFactIds((prev) => ({ ...prev, [fact.fact_id]: true }));
    try {
      const updatedProfile = await sendFactFeedback(fact.fact_id, action, accessToken);
      setFeed((prev) => {
        if (!prev) return prev;
        const nextItems =
          action === "dismiss"
            ? prev.items.filter((item) => item.fact_id !== fact.fact_id)
            : prev.items.map((item) => {
                if (item.fact_id !== fact.fact_id) return item;
                return {
                  ...item,
                  saved: action === "save" ? true : action === "unsave" ? false : item.saved,
                  liked: action === "like" ? true : action === "unlike" ? false : item.liked,
                };
              });
        return { ...prev, items: nextItems, profile: updatedProfile };
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not record feedback.");
    } finally {
      setBusyFactIds((prev) => ({ ...prev, [fact.fact_id]: false }));
    }
  };

  const activeInterests = useMemo(
    () => (feed?.profile.interests ?? []).filter((i) => !i.muted),
    [feed]
  );
  const mutedInterests = useMemo(
    () => (feed?.profile.interests ?? []).filter((i) => i.muted),
    [feed]
  );
  const existingSlugs = useMemo(
    () => new Set((feed?.profile.interests ?? []).map((i) => i.slug)),
    [feed]
  );

  const normalizedTopicSearch = topicSearch.trim().toLowerCase();
  const filteredActiveInterests = useMemo(() => {
    if (!normalizedTopicSearch) return activeInterests;
    return activeInterests.filter((interest) => {
      const sourceText = interest.pinned ? "pinned" : sourceBadgeLabel(interest.source);
      return (
        interest.label.toLowerCase().includes(normalizedTopicSearch) ||
        sourceText.toLowerCase().includes(normalizedTopicSearch)
      );
    });
  }, [activeInterests, normalizedTopicSearch]);

  const filteredCorpusTopics = useMemo(() => {
    if (!normalizedTopicSearch) return corpusTopics;
    return corpusTopics.filter((topic) => topic.toLowerCase().includes(normalizedTopicSearch));
  }, [corpusTopics, normalizedTopicSearch]);

  const handleSelectTopic = (topic: string | null) => {
    setActiveTopic(topic);
    setInterestsOpen(false);
  };

  const trimmedFactQuery = factQuery.trim();
  const isSearchingFacts =
    trimmedFactQuery !== "" && (loading || trimmedFactQuery !== debouncedFactQuery);

  const items = useMemo(() => {
    const raw = feed?.items ?? [];
    if (!trimmedFactQuery) return raw;
    return raw.filter((fact) => matchesFactLocally(fact, trimmedFactQuery));
  }, [feed, trimmedFactQuery]);

  const paperGroups = useMemo<PaperFactGroup[]>(() => {
    const byKey = new Map<string, PaperFactGroup>();
    const ordered: PaperFactGroup[] = [];
    for (const fact of items) {
      const supportingIds =
        fact.supporting_paper_ids && fact.supporting_paper_ids.length > 0
          ? fact.supporting_paper_ids
          : [fact.paper_id];
      const supportingCites =
        fact.supporting_citations && fact.supporting_citations.length > 0
          ? fact.supporting_citations
          : fact.citation_short
            ? [fact.citation_short]
            : [];
      const isSynthesis = supportingIds.length > 1;
      const key = isSynthesis
        ? `synthesis:${[...supportingIds].sort().join("+")}`
        : fact.paper_id || fact.paper_title || fact.fact_id;
      let group = byKey.get(key);
      if (!group) {
        group = {
          groupKey: key,
          isSynthesis,
          paperId: fact.paper_id,
          paperTitle: isSynthesis
            ? `Combined Evidence Across ${supportingIds.length} Papers`
            : fact.paper_title,
          citationShort: fact.citation_short,
          supportingPaperIds: supportingIds,
          supportingCitations: supportingCites,
          visualTheme: fact.visual_theme,
          studyDesignLabel: fact.study_design_label,
          topics: [],
          facts: [],
        };
        byKey.set(key, group);
        ordered.push(group);
      }
      group.facts.push(fact);
      for (const topic of fact.topics) {
        const clean = topic.trim();
        if (clean && !group.topics.includes(clean)) {
          group.topics.push(clean);
        }
      }
    }
    return ordered;
  }, [items]);

  return (
    <main className="feed-page" aria-label="Research Briefings">
      <div className="feed-page-inner">
        <header className="feed-editorial-hero">
          <img
            src="/images/feed-briefings.jpg"
            alt="Minimalist travertine research gallery and reading salon"
            className="feed-editorial-hero-img"
          />
          <div className="feed-editorial-hero-scrim" aria-hidden="true" />

          <div className="feed-glass-plate">
            <span className="feed-glass-kicker">Paper-Backed Knowledge Timeline</span>
            <h2>Research Briefings</h2>
            <p>
              {isGuest
                ? "Atomic, evidence-rated findings distilled from peer-reviewed papers and verified against source PDFs."
                : "Atomic, evidence-rated findings distilled from your research archive, verified against source PDFs, and ranked for your evolving interests."}
            </p>
          </div>

          <div className="feed-hero-metrics" aria-label="Briefings overview">
            <div className="feed-hero-metric">
              <span className="feed-hero-metric-val">{items.length}</span>
              <span className="feed-hero-metric-lbl">
                {trimmedFactQuery ? "Matches" : "Cards"}
              </span>
            </div>
            <div className="feed-hero-metric">
              <span className="feed-hero-metric-val">{feed?.total_verified_facts ?? 0}</span>
              <span className="feed-hero-metric-lbl">Verified</span>
            </div>
            <div className="feed-hero-metric">
              <span className="feed-hero-metric-val">
                {feed ? `${feed.papers_with_facts}/${feed.papers_total}` : "0/0"}
              </span>
              <span className="feed-hero-metric-lbl">Papers Indexed</span>
            </div>
          </div>
        </header>

        <div className="feed-body-layout">
          <aside className="feed-search-aside" aria-label="Search facts">
            <div className="feed-search-card">
              <div className="feed-search-card-head">
                <h3>Search Facts</h3>
                <span className="feed-search-scope-badge">Facts only</span>
              </div>
              <div className="paper-search-box feed-fact-search-box">
                <svg
                  className="paper-search-icon"
                  viewBox="0 0 18 18"
                  width="14"
                  height="14"
                  fill="none"
                  aria-hidden="true"
                >
                  <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.25" />
                  <path
                    d="M12.2 12.2L15.5 15.5"
                    stroke="currentColor"
                    strokeWidth="1.25"
                    strokeLinecap="round"
                  />
                </svg>
                <input
                  id="input-feed-fact-search"
                  type="text"
                  placeholder="Search claims, caveats, terms..."
                  value={factQuery}
                  onChange={(e) => setFactQuery(e.target.value)}
                  aria-label="Search facts only"
                />
                {factQuery && (
                  <button
                    type="button"
                    className="search-clear-btn"
                    onClick={() => setFactQuery("")}
                    aria-label="Clear fact search"
                  >
                    ×
                  </button>
                )}
              </div>
              <div className="feed-search-meta">
                <span className="feed-search-hint">
                  {trimmedFactQuery
                    ? isSearchingFacts
                      ? "Searching verified facts..."
                      : `${items.length} ${items.length === 1 ? "fact" : "facts"} matched`
                    : "Searches verified claims, explanations, caveats & glossary terms only."}
                </span>
                {trimmedFactQuery && (
                  <button
                    type="button"
                    className="text-toggle-btn feed-search-reset-btn"
                    onClick={() => setFactQuery("")}
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
          </aside>

          <div className="feed-main-col">
            {!isGuest && (
              <div className="feed-toolbar">
                <div className="seg-group" role="tablist" aria-label="Feed filter">
                  <button
                    type="button"
                    className={!savedOnly ? "seg-btn active" : "seg-btn"}
                    onClick={() => setSavedOnly(false)}
                  >
                    For You
                  </button>
                  <button
                    type="button"
                    className={savedOnly ? "seg-btn active" : "seg-btn"}
                    onClick={() => setSavedOnly(true)}
                  >
                    Saved
                    {(feed?.profile.saved_fact_ids.length ?? 0) > 0 && (
                      <span className="tab-count-badge">
                        {feed?.profile.saved_fact_ids.length}
                      </span>
                    )}
                  </button>
                </div>
                <button
                  id="btn-backfill-facts"
                  type="button"
                  className="btn secondary"
                  disabled={backfilling || loading}
                  onClick={() => void handleBackfill(false)}
                  title="Extract & verify 2-5 atomic facts from existing papers that have not been indexed yet"
                >
                  {backfilling
                    ? "Extracting..."
                    : feed && feed.papers_needing_backfill > 0
                      ? `Extract Facts (${feed.papers_needing_backfill})`
                      : "Backfill Facts"}
                </button>
              </div>
            )}

            {error && (
              <div className="banner-error" role="alert">
                <span>{error}</span>
                <button
                  type="button"
                  className="banner-error-close"
                  onClick={() => setError(null)}
                  aria-label="Dismiss error"
                >
                  ×
                </button>
              </div>
            )}

            {backfillResult && (
              <div className="feed-backfill-banner">
                <span>
                  Processed <strong>{backfillResult.papers_processed}</strong> paper(s) · created{" "}
                  <strong>{backfillResult.facts_created}</strong> fact card(s) (
                  <strong>{backfillResult.facts_verified}</strong> verified against source PDFs
                  {backfillResult.facts_rejected > 0
                    ? `, ${backfillResult.facts_rejected} filtered out`
                    : ""}
                  ).
                </span>
                <button
                  type="button"
                  className="btn-link"
                  onClick={() => setBackfillResult(null)}
                >
                  Dismiss
                </button>
              </div>
            )}

            {!isGuest && feed && feed.papers_needing_backfill > 0 && !backfilling && (
              <div className="feed-notice-bar">
                <div>
                  <strong>
                    {feed.papers_needing_backfill} existing paper
                    {feed.papers_needing_backfill === 1 ? "" : "s"}
                  </strong>{" "}
                  in your library can be distilled into verified Qualia-style knowledge cards.
                </div>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => void handleBackfill(false)}
                >
                  Extract &amp; Verify Now
                </button>
              </div>
            )}

            {/* User Interest Profile Dropdown (or Public Topic Explorer for guests) */}
      {isGuest ? (
        <section
          ref={interestsDropdownRef}
          className={`feed-interests-panel feed-interests-dropdown${interestsOpen ? " open" : ""}`}
          aria-label="Explore Topics"
        >
          <div className="feed-interests-trigger-bar">
            <button
              type="button"
              className="feed-interests-trigger"
              aria-expanded={interestsOpen}
              aria-controls="feed-interests-menu"
              onClick={() => setInterestsOpen((v) => !v)}
            >
              <span className="feed-interests-trigger-title">Explore Topics</span>
              <span
                className={
                  activeTopic
                    ? "feed-interests-active-pill selected"
                    : "feed-interests-active-pill"
                }
              >
                {activeTopic ?? "All Topics"}
              </span>
              {corpusTopics.length > 0 && (
                <span className="feed-interests-count">
                  {corpusTopics.length} {corpusTopics.length === 1 ? "topic" : "topics"}
                </span>
              )}
              <span className="feed-interests-chevron" aria-hidden="true">
                ▾
              </span>
            </button>
            {activeTopic && (
              <button
                type="button"
                className="feed-interests-clear-btn"
                onClick={() => setActiveTopic(null)}
                title="Clear active topic filter"
              >
                Clear ×
              </button>
            )}
            {onRequireAuth && (
              <button
                type="button"
                className="btn primary feed-interests-auth-btn"
                onClick={onRequireAuth}
              >
                Sign in to Personalize
              </button>
            )}
          </div>

          {interestsOpen && (
            <div id="feed-interests-menu" className="feed-interests-menu">
              <div className="feed-interests-head">
                <p className="muted-sm">
                  Filter verified findings by topic. Sign in to save cards, follow custom topics,
                  inspect source PDFs, or ask the research agent.
                </p>
              </div>

              {corpusTopics.length > 8 && (
                <div className="feed-interests-search">
                  <input
                    type="search"
                    placeholder={`Filter ${corpusTopics.length} topics...`}
                    value={topicSearch}
                    onChange={(e) => setTopicSearch(e.target.value)}
                    aria-label="Filter topics"
                  />
                  {topicSearch && (
                    <button
                      type="button"
                      className="feed-interests-search-clear"
                      onClick={() => setTopicSearch("")}
                      aria-label="Clear topic filter search"
                    >
                      ×
                    </button>
                  )}
                </div>
              )}

              <div className="feed-interest-chips in-dropdown">
                {(!normalizedTopicSearch || "all topics".includes(normalizedTopicSearch)) && (
                  <button
                    type="button"
                    className={activeTopic === null ? "interest-chip active" : "interest-chip"}
                    onClick={() => handleSelectTopic(null)}
                  >
                    <span>All Topics</span>
                  </button>
                )}
                {filteredCorpusTopics.map((topic) => {
                  const isSelected = activeTopic === topic;
                  return (
                    <button
                      key={topic}
                      type="button"
                      className={isSelected ? "interest-chip active" : "interest-chip"}
                      onClick={() => handleSelectTopic(isSelected ? null : topic)}
                    >
                      <span>{topic}</span>
                    </button>
                  );
                })}
                {normalizedTopicSearch && filteredCorpusTopics.length === 0 && (
                  <span className="muted-sm">No topics matching “{topicSearch.trim()}”.</span>
                )}
              </div>
            </div>
          )}
        </section>
      ) : (
        <section
          ref={interestsDropdownRef}
          className={`feed-interests-panel feed-interests-dropdown${interestsOpen ? " open" : ""}`}
          aria-label="Areas of Interest"
        >
          <div className="feed-interests-trigger-bar">
            <button
              type="button"
              className="feed-interests-trigger"
              aria-expanded={interestsOpen}
              aria-controls="feed-interests-menu"
              onClick={() => setInterestsOpen((v) => !v)}
            >
              <span className="feed-interests-trigger-title">Your Areas of Interest</span>
              <span
                className={
                  activeTopic
                    ? "feed-interests-active-pill selected"
                    : "feed-interests-active-pill"
                }
              >
                {activeTopic ?? "All Topics"}
              </span>
              <span className="feed-interests-count">
                {activeInterests.length} {activeInterests.length === 1 ? "topic" : "topics"}
              </span>
              <span className="feed-interests-chevron" aria-hidden="true">
                ▾
              </span>
            </button>
            {activeTopic && (
              <button
                type="button"
                className="feed-interests-clear-btn"
                onClick={() => setActiveTopic(null)}
                title="Clear active topic filter"
              >
                Clear ×
              </button>
            )}
          </div>

          {interestsOpen && (
            <div id="feed-interests-menu" className="feed-interests-menu">
              <div className="feed-interests-head">
                <p className="muted-sm">
                  Explicit topics you follow plus interests captured passively from your papers,
                  chats, and saved cards. Click any topic to filter your timeline.
                </p>
                <form className="feed-interest-form" onSubmit={handleAddInterest}>
                  <input
                    id="input-add-interest"
                    type="text"
                    placeholder="+ Add topic (e.g. Nutrition, Sleep, AI)..."
                    value={newInterest}
                    onChange={(e) => setNewInterest(e.target.value)}
                    disabled={addingInterest}
                  />
                  <button
                    id="btn-add-interest"
                    type="submit"
                    className="btn primary"
                    disabled={addingInterest || newInterest.trim().length < 2}
                  >
                    Follow
                  </button>
                </form>
              </div>

              {activeInterests.length > 8 && (
                <div className="feed-interests-search">
                  <input
                    type="search"
                    placeholder={`Filter ${activeInterests.length} topics...`}
                    value={topicSearch}
                    onChange={(e) => setTopicSearch(e.target.value)}
                    aria-label="Filter your areas of interest"
                  />
                  {topicSearch && (
                    <button
                      type="button"
                      className="feed-interests-search-clear"
                      onClick={() => setTopicSearch("")}
                      aria-label="Clear topic filter search"
                    >
                      ×
                    </button>
                  )}
                </div>
              )}

              <div className="feed-interest-chips in-dropdown">
                {(!normalizedTopicSearch || "all topics".includes(normalizedTopicSearch)) && (
                  <button
                    type="button"
                    className={activeTopic === null ? "interest-chip active" : "interest-chip"}
                    onClick={() => handleSelectTopic(null)}
                  >
                    <span>All Topics</span>
                  </button>
                )}
                {filteredActiveInterests.map((interest) => {
                  const isSelected = activeTopic === interest.label;
                  return (
                    <div
                      key={interest.slug}
                      className={`interest-chip${isSelected ? " active" : ""}${interest.pinned ? " pinned" : ""}`}
                    >
                      <button
                        type="button"
                        className="interest-chip-main"
                        onClick={() => handleSelectTopic(isSelected ? null : interest.label)}
                        title={`Weight ${interest.weight.toFixed(1)} · ${interest.signal_count} signal(s)`}
                      >
                        <span className="interest-chip-label">{interest.label}</span>
                        <span className={`interest-source-tag src-${interest.source}`}>
                          {interest.pinned ? "Pinned" : sourceBadgeLabel(interest.source)}
                        </span>
                      </button>
                      <div className="interest-chip-actions">
                        <button
                          type="button"
                          className="interest-mini-btn"
                          title={interest.pinned ? "Unpin topic" : "Pin topic to top"}
                          onClick={() => void handleTogglePin(interest)}
                        >
                          {interest.pinned ? "★" : "☆"}
                        </button>
                        <button
                          type="button"
                          className="interest-mini-btn"
                          title="Mute topic"
                          onClick={() => void handleToggleMute(interest)}
                        >
                          ⊘
                        </button>
                        <button
                          type="button"
                          className="interest-mini-btn"
                          title="Remove topic"
                          onClick={() => void handleRemoveInterest(interest)}
                        >
                          ×
                        </button>
                      </div>
                    </div>
                  );
                })}
                {normalizedTopicSearch && filteredActiveInterests.length === 0 && (
                  <div className="feed-interests-empty-search">
                    <span className="muted-sm">
                      No topics matching “{topicSearch.trim()}”.
                    </span>
                    {topicSearch.trim().length >= 2 && (
                      <button
                        type="button"
                        className="starter-topic-btn"
                        disabled={addingInterest}
                        onClick={() => {
                          const target = topicSearch.trim();
                          setTopicSearch("");
                          void handleQuickAddInterest(target);
                        }}
                      >
                        + Follow “{topicSearch.trim()}”
                      </button>
                    )}
                  </div>
                )}
              </div>

              {activeInterests.length < 4 && (
                <div className="feed-starter-topics">
                  <span className="muted-sm">Suggested:</span>
                  {STARTER_TOPICS.filter(
                    (t) => !existingSlugs.has(t.toLowerCase().replace(/[^a-z0-9]+/g, "-"))
                  ).map((topic) => (
                    <button
                      key={topic}
                      type="button"
                      className="starter-topic-btn"
                      disabled={addingInterest}
                      onClick={() => void handleQuickAddInterest(topic)}
                    >
                      + {topic}
                    </button>
                  ))}
                </div>
              )}

              {mutedInterests.length > 0 && (
                <div className="feed-muted-row">
                  <button
                    type="button"
                    className="btn-link"
                    onClick={() => setShowMuted((v) => !v)}
                  >
                    {showMuted ? "Hide" : "Show"} muted topics ({mutedInterests.length})
                  </button>
                  {showMuted && (
                    <div className="feed-interest-chips muted-list">
                      {mutedInterests.map((interest) => (
                        <div key={interest.slug} className="interest-chip muted">
                          <span className="interest-chip-label">{interest.label}</span>
                          <button
                            type="button"
                            className="btn-link"
                            onClick={() => void handleToggleMute(interest)}
                          >
                            Unmute
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* Editorial Qualia-Style Timeline */}
      {loading && !feed ? (
        <div className="feed-empty-state">
          <p>Loading verified research briefings...</p>
        </div>
      ) : items.length === 0 ? (
        <div className="feed-empty-state">
          <h3>
            {isSearchingFacts
              ? "Searching verified facts..."
              : trimmedFactQuery
                ? `No verified facts matching "${trimmedFactQuery}"`
                : savedOnly
                  ? "No saved cards yet"
                  : activeTopic
                    ? `No verified facts matching "${activeTopic}" yet`
                    : "Research briefings are ready"}
          </h3>
          <p>
            {isSearchingFacts
              ? "Checking claims, explanations, caveats, and glossary terms across indexed facts."
              : trimmedFactQuery
                ? "Fact search looks inside verified claims, explanations, caveats, and glossary terms only. Try another term or clear the search."
                : activeTopic
                  ? "Try switching back to All Topics to browse all verified findings."
                  : !isGuest && feed && feed.papers_total > 0
                    ? `You have ${feed.papers_total} paper(s) in your archive. Click "Extract Facts from Library" to distill 2-5 verified editorial cards from each paper.`
                    : isGuest
                      ? "No verified research briefings have been published yet. Sign in to add papers and generate verified cards."
                      : "Upload a paper or paste a research URL in the Papers tab—every ingested paper automatically generates 2-5 verified editorial fact cards here."}
          </p>
          {trimmedFactQuery && !isSearchingFacts ? (
            <div className="feed-empty-actions">
              <button
                type="button"
                className="btn secondary"
                onClick={() => setFactQuery("")}
              >
                Clear Fact Search
              </button>
              {activeTopic && (
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => setActiveTopic(null)}
                >
                  Show All Topics
                </button>
              )}
            </div>
          ) : activeTopic ? (
            <button
              type="button"
              className="btn secondary"
              onClick={() => setActiveTopic(null)}
            >
              Show All Topics
            </button>
          ) : !isGuest && feed && feed.papers_total > 0 ? (
            <button
              type="button"
              className="btn primary"
              disabled={backfilling}
              onClick={() => void handleBackfill(true)}
            >
              {backfilling ? "Extracting & Verifying..." : "Extract Facts from Library"}
            </button>
          ) : isGuest && onRequireAuth ? (
            <button
              type="button"
              className="btn primary"
              onClick={onRequireAuth}
            >
              Sign in
            </button>
          ) : null}
        </div>
      ) : (
        <div className="feed-stream-shell">
          <div className="feed-stream-summary">
            <span>
              <strong>{items.length}</strong> {items.length === 1 ? "finding" : "findings"} grouped
              across <strong>{paperGroups.length}</strong>{" "}
              {paperGroups.length === 1 ? "paper" : "papers"}
              {activeTopic ? (
                <>
                  {" "}
                  for <strong>{activeTopic}</strong>
                </>
              ) : null}
              {trimmedFactQuery ? (
                <>
                  {" "}
                  matching <strong>“{trimmedFactQuery}”</strong>
                </>
              ) : null}
            </span>
          </div>

          <div className="feed-stream" role="feed" aria-label="Research findings grouped by paper">
            {paperGroups.map((group) => {
              const isMulti = group.facts.length > 1;
              return (
                <section
                  key={group.groupKey}
                  className={`paper-feed-group${isMulti ? " is-multi" : ""}${group.isSynthesis ? " is-synthesis" : ""}`}
                  aria-label={group.isSynthesis ? group.paperTitle : `Paper: ${group.paperTitle}`}
                >
                  {/* Sticky Paper / Combined Evidence Header */}
                  <header className="paper-group-header">
                    <div className="paper-group-identity">
                      <button
                        type="button"
                        className={`paper-group-avatar theme-${group.visualTheme}`}
                        title={
                          isGuest
                            ? "Sign in to open the full source paper"
                            : `Open "${group.paperTitle}"`
                        }
                        onClick={() => onOpenPaper(group.paperId)}
                        aria-label={`Open paper: ${group.paperTitle}`}
                      >
                        <PaperDocIcon />
                      </button>
                      <div className="paper-group-info">
                        <div className="paper-group-kicker">
                          <span className="paper-group-eyebrow">
                            {group.isSynthesis
                              ? `Combined Evidence · ${group.supportingPaperIds.length} Papers`
                              : "Source Paper"}
                          </span>
                          <span className="paper-group-count-pill">
                            {group.facts.length}{" "}
                            {group.facts.length === 1 ? "finding" : "findings"}
                          </span>
                          {!group.isSynthesis && group.citationShort && (
                            <span className="paper-group-citation">{group.citationShort}</span>
                          )}
                        </div>
                        <button
                          type="button"
                          className="paper-group-title-btn"
                          title={group.paperTitle}
                          onClick={() => onOpenPaper(group.paperId)}
                        >
                          {group.paperTitle}
                        </button>
                        {group.isSynthesis && group.supportingPaperIds.length > 1 && (
                          <div className="paper-group-sources" aria-label="Contributing papers">
                            {group.supportingPaperIds.map((pid, idx) => (
                              <button
                                key={pid}
                                type="button"
                                className="paper-source-chip"
                                title={
                                  isGuest
                                    ? "Sign in to open this source paper"
                                    : `Open source paper: ${group.supportingCitations[idx] || pid}`
                                }
                                onClick={() => onOpenPaper(pid)}
                              >
                                {group.supportingCitations[idx] || `Paper ${idx + 1}`}
                              </button>
                            ))}
                          </div>
                        )}
                        {group.topics.length > 0 && (
                          <div className="paper-group-topics">
                            {group.topics.slice(0, 4).map((topic) => (
                              <button
                                key={topic}
                                type="button"
                                className={
                                  activeTopic === topic
                                    ? "paper-group-topic-tag active"
                                    : "paper-group-topic-tag"
                                }
                                onClick={() => setActiveTopic(activeTopic === topic ? null : topic)}
                              >
                                {topic}
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>

                    {!group.isSynthesis && (
                      <div className="paper-group-header-actions">
                        <button
                          type="button"
                          className="btn secondary paper-group-open-btn"
                          title={
                            isGuest
                              ? "Sign in to open the full source paper"
                              : "Open full source paper"
                          }
                          onClick={() => onOpenPaper(group.paperId)}
                        >
                          Open Paper
                        </button>
                      </div>
                    )}
                  </header>

                  {/* Stacked Facts Belonging to This Paper or Multi-Paper Synthesis */}
                  <div className={`paper-group-facts${isMulti ? " is-multi" : ""}`}>
                    {isMulti && <div className="paper-thread-rail" aria-hidden="true" />}

                    {group.facts.map((fact, factIdx) => {
                      const isExpanded = Boolean(expandedFactIds[fact.fact_id]);
                      const isBusy = Boolean(busyFactIds[fact.fact_id]);
                      const primaryBrand = (
                        fact.topics[0] ||
                        fact.visual_theme ||
                        "ARCHIVE"
                      ).toUpperCase();
                      const isVerified = fact.verification_status === "verified";
                      const verifyPct = Math.round(fact.verification_probability * 100);
                      const isCombined = (fact.supporting_paper_ids?.length ?? 0) > 1;

                      return (
                        <article key={fact.fact_id} className="ig-fact-card">
                          {isMulti && (
                            <span className="paper-thread-node" aria-hidden="true">
                              {factIdx + 1}
                            </span>
                          )}

                          {/* Fact Context Bar */}
                          <div className="ig-fact-subhead">
                            <div className="ig-fact-subhead-left">
                              <span className="ig-fact-step">
                                {isCombined
                                  ? `Combined Finding (${fact.supporting_paper_ids?.length} papers)`
                                  : isMulti
                                    ? `Finding ${factIdx + 1} of ${group.facts.length}`
                                    : "Key Finding"}
                              </span>
                              {fact.citation_pages.length > 0 && (
                                <span className="ig-fact-page-group">
                                  {fact.citation_pages.map((pageNum) => (
                                    <button
                                      key={pageNum}
                                      type="button"
                                      className="ig-fact-page-btn"
                                      title={
                                        isGuest
                                          ? `Sign in to open page ${pageNum} of "${fact.paper_title}"`
                                          : `Open "${fact.paper_title}" at page ${pageNum}`
                                      }
                                      onClick={() => onOpenPaper(fact.paper_id, pageNum)}
                                    >
                                      p. {pageNum}
                                    </button>
                                  ))}
                                </span>
                              )}
                            </div>
                            <div className="ig-fact-subhead-right">
                              <span
                                className={`ig-verify-chip ${isVerified ? "verified" : "unverified"}`}
                                title={
                                  isVerified
                                    ? `Verified against source PDF${isCombined ? "s" : ""} (${verifyPct}% support)`
                                    : "Extracted from source paper; verification pending"
                                }
                              >
                                {isVerified ? `Verified · ${verifyPct}%` : "Pending Check"}
                              </span>
                              <span className="ig-design-chip">{fact.study_design_label}</span>
                            </div>
                          </div>

                          {/* Main Plain-English Finding Stage */}
                          <div
                            className={`qualia-stage ig-stage theme-${fact.visual_theme}${
                              fact.visual_image_url ? " has-visual-thumb" : ""
                            }`}
                          >
                            <div className="qualia-stage-glow" aria-hidden="true" />
                            <div className="qualia-stage-grain" aria-hidden="true" />

                            <div className="qualia-stage-top">
                              <span className="qualia-brand">{primaryBrand}</span>
                              <div className="ig-stage-rigor">
                                <span className="ig-stage-rigor-label">
                                  Evidence {fact.evidence_rating}/5
                                </span>
                                {renderEvidenceDots(fact.evidence_rating)}
                              </div>
                            </div>

                            <div className="qualia-stage-main">
                              <div className="qualia-stage-body">
                                <p className="qualia-claim">
                                  {renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
                                </p>
                                <div className="qualia-rule" />
                                <div className="qualia-citation-row">
                                  <span className="qualia-citation">
                                    {fact.citation_short || fact.paper_title.toUpperCase()}
                                  </span>
                                  {fact.proves_causation && (
                                    <span className="ig-stage-causal-tag">Causal Evidence</span>
                                  )}
                                </div>
                              </div>

                              {fact.visual_image_url && (
                                <FeedFigureThumb
                                  imageUrl={fact.visual_image_url}
                                  alt={fact.paper_title}
                                  accessToken={accessToken}
                                  onClick={() =>
                                    onOpenPaper(fact.paper_id, fact.citation_pages[0])
                                  }
                                />
                              )}
                            </div>
                          </div>

                          {/* Action Row */}
                          <div className="ig-action-bar">
                            <div className="ig-action-left">
                              <button
                                type="button"
                                className={`ig-icon-action like${fact.liked ? " active" : ""}`}
                                disabled={isBusy}
                                aria-label={fact.liked ? "Unlike finding" : "Like finding"}
                                aria-pressed={fact.liked}
                                title={
                                  isGuest
                                    ? "Sign in to personalize recommendations"
                                    : fact.liked
                                      ? "Unlike"
                                      : "More like this"
                                }
                                onClick={() =>
                                  void handleFeedback(fact, fact.liked ? "unlike" : "like")
                                }
                              >
                                <HeartIcon filled={fact.liked} />
                              </button>
                              <button
                                type="button"
                                className="ig-pill-action primary"
                                title={
                                  isGuest
                                    ? "Sign in to ask the research agent about this finding"
                                    : "Ask the research agent about this finding"
                                }
                                onClick={() => onAskAgentAboutFact(fact)}
                              >
                                <AskAgentIcon />
                                <span>Ask Agent</span>
                              </button>
                              <button
                                type="button"
                                className={`ig-pill-action${isExpanded ? " active" : ""}`}
                                aria-expanded={isExpanded}
                                onClick={() =>
                                  setExpandedFactIds((prev) => ({
                                    ...prev,
                                    [fact.fact_id]: !prev[fact.fact_id],
                                  }))
                                }
                              >
                                {isExpanded ? "Hide source quote" : "Source quote & details"}
                              </button>
                            </div>

                            <div className="ig-action-right">
                              {!isGuest && (
                                <button
                                  type="button"
                                  className="ig-icon-action dismiss"
                                  disabled={isBusy}
                                  aria-label="Dismiss finding"
                                  title="Dismiss finding (less like this)"
                                  onClick={() => void handleFeedback(fact, "dismiss")}
                                >
                                  <DismissIcon />
                                </button>
                              )}
                              <button
                                type="button"
                                className={`ig-icon-action save${fact.saved ? " active" : ""}`}
                                disabled={isBusy}
                                aria-label={fact.saved ? "Remove from saved" : "Save finding"}
                                aria-pressed={fact.saved}
                                title={
                                  isGuest
                                    ? "Sign in to save finding"
                                    : fact.saved
                                      ? "Remove from saved"
                                      : "Save finding"
                                }
                                onClick={() =>
                                  void handleFeedback(fact, fact.saved ? "unsave" : "save")
                                }
                              >
                                <BookmarkIcon filled={fact.saved} />
                              </button>
                            </div>
                          </div>

                          {/* Compact Reordered Subsections: 1. What this means -> 2. Caveats -> Collapsible Methods & Key Terms */}
                          <div className="ig-caption-body">
                            <div className="fact-subsections">
                              {fact.plain_description && (
                                <div className="fact-subsection implications">
                                  <span className="fact-subsection-label">
                                    1. What this means
                                  </span>
                                  <p className="fact-subsection-text">{fact.plain_description}</p>
                                </div>
                              )}

                              {fact.key_caveat && (
                                <div className="fact-subsection caveat">
                                  <span className="fact-subsection-label">
                                    2. Caveats &amp; limitations
                                  </span>
                                  <p className="fact-subsection-text">{fact.key_caveat}</p>
                                </div>
                              )}
                            </div>

                            {(fact.methodology_summary ||
                              (fact.glossary && fact.glossary.length > 0)) && (
                              <details className="fact-methods-accordion">
                                <summary className="fact-methods-summary">
                                  <span>
                                    Methods &amp; Key Terms
                                    {fact.glossary && fact.glossary.length > 0
                                      ? ` (${fact.glossary.length} ${
                                          fact.glossary.length === 1 ? "term" : "terms"
                                        })`
                                      : ""}
                                  </span>
                                  <span className="fact-methods-chevron" aria-hidden="true">
                                    ▾
                                  </span>
                                </summary>
                                <div className="fact-methods-body">
                                  {fact.methodology_summary && (
                                    <div className="fact-subsection methodology">
                                      <span className="fact-subsection-label">
                                        How the research was done
                                      </span>
                                      <p className="fact-subsection-text">
                                        {fact.methodology_summary}
                                      </p>
                                    </div>
                                  )}

                                  {fact.glossary && fact.glossary.length > 0 && (
                                    <div
                                      className="qualia-glossary-bar"
                                      aria-label="Key terms explained"
                                    >
                                      <span className="qualia-glossary-kicker">
                                        Key terms explained:
                                      </span>
                                      <div className="qualia-term-dropdowns">
                                        {fact.glossary.map((entry, gIdx) => (
                                          <details
                                            key={`${entry.term}-${gIdx}`}
                                            className="qualia-term-dropdown"
                                          >
                                            <summary className="qualia-term-summary">
                                              <span className="qualia-term-label">
                                                {entry.term}
                                              </span>
                                              <span
                                                className="qualia-term-chevron"
                                                aria-hidden="true"
                                              >
                                                ▾
                                              </span>
                                            </summary>
                                            <p className="qualia-term-meaning">
                                              {entry.plain_meaning}
                                            </p>
                                          </details>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                </div>
                              </details>
                            )}

                            {(fact.matched_interests.length > 0 ||
                              isCombined ||
                              (fact.fact_status && fact.fact_status !== "active") ||
                              fact.proves_causation ||
                              fact.sample_size) && (
                              <div className="qualia-meta-tags">
                                {fact.matched_interests.length > 0 && (
                                  <span className="qualia-match-pill">
                                    Matches: {fact.matched_interests.join(", ")}
                                  </span>
                                )}
                                {isCombined && (
                                  <span className="qualia-sample-pill">
                                    Combined from {fact.supporting_paper_ids?.length} papers
                                  </span>
                                )}
                                {fact.fact_status && fact.fact_status !== "active" && (
                                  <span className={`qualia-status-pill ${fact.fact_status}`}>
                                    {fact.fact_status === "updated"
                                      ? `Updated v${fact.version ?? 2}`
                                      : fact.fact_status === "contested"
                                        ? "Conflicting evidence across studies"
                                        : "Superseded"}
                                  </span>
                                )}
                                {fact.proves_causation && (
                                  <span className="qualia-causal-pill">Causal Evidence</span>
                                )}
                                {fact.sample_size && (
                                  <span className="qualia-sample-pill">{fact.sample_size}</span>
                                )}
                              </div>
                            )}

                            {isExpanded && (
                              <div className="qualia-details-drawer">
                                {fact.revision_note && (
                                  <div className="qualia-detail-row">
                                    <span className="qualia-detail-label">
                                      How papers connect
                                    </span>
                                    <span>{fact.revision_note}</span>
                                  </div>
                                )}
                                {fact.evidence_quote && (
                                  <div className="qualia-detail-row">
                                    <span className="qualia-detail-label">Source quote</span>
                                    <blockquote className="qualia-quote">
                                      “{fact.evidence_quote}”
                                    </blockquote>
                                  </div>
                                )}
                                <div className="qualia-detail-footer">
                                  <span>
                                    Rigor: {fact.evidence_rating}/5 · {fact.study_design_label}
                                    {fact.citation_pages.length > 0
                                      ? ` · p. ${fact.citation_pages.join(", ")}`
                                      : ""}
                                  </span>
                                  <div className="qualia-topic-tags">
                                    {fact.topics.map((t) => (
                                      <button
                                        key={t}
                                        type="button"
                                        className="qualia-topic-tag"
                                        onClick={() => setActiveTopic(t)}
                                      >
                                        {t}
                                      </button>
                                    ))}
                                  </div>
                                </div>
                              </div>
                            )}
                          </div>
                        </article>
                      );
                    })}
                  </div>

                  {isMulti && !group.isSynthesis && (
                    <footer className="paper-group-footer">
                      <span className="paper-group-footer-meta">
                        All {group.facts.length} findings from this paper
                      </span>
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() => onOpenPaper(group.paperId)}
                      >
                        Read full source paper →
                      </button>
                    </footer>
                  )}
                </section>
              );
            })}
          </div>

          {feed?.has_more && feed.next_cursor && (
            <div className="load-more-bar feed-load-more-bar">
              <span className="muted-sm">
                Showing <strong>{feed.items.length}</strong> of{" "}
                <strong>{feed.total_verified_facts}</strong> verified facts
              </span>
              <button
                id="btn-load-more-facts"
                type="button"
                className="btn secondary"
                disabled={loadingMore}
                onClick={() => void loadMoreFacts()}
              >
                {loadingMore ? "Loading more facts..." : "Load more facts"}
              </button>
            </div>
          )}
        </div>
      )}
          </div>
        </div>
      </div>
    </main>
  );
}

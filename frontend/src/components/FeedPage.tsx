import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BackfillFactsResult,
  FeedFactCard,
  FeedResponse,
  UserInterest,
  addInterest,
  backfillFeedFacts,
  deleteInterest,
  getFeed,
  sendFactFeedback,
} from "../lib/api";

interface FeedPageProps {
  accessToken: string | null;
  cognitoReady: boolean;
  onOpenPaper: (paperId: string, initialPage?: number) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onRequireAuth?: () => void;
}

const FEED_PAGE_SIZE = 16;

function evidenceBadgeMeta(rating: number): { label: string; tone: "strong" | "moderate" | "low" } {
  if (rating >= 4) return { label: "Strong Evidence", tone: "strong" };
  if (rating === 3) return { label: "Moderate Evidence", tone: "moderate" };
  return { label: "Low Evidence", tone: "low" };
}

function renderHighlightedClaim(claimText: string, highlightPhrase: string) {
  const cleanClaim = (claimText || "").trim();
  const cleanHighlight = (highlightPhrase || "").trim();
  if (!cleanHighlight) return <>{cleanClaim}</>;

  const idx = cleanClaim.toLowerCase().indexOf(cleanHighlight.toLowerCase());
  if (idx === -1) return <>{cleanClaim}</>;

  return (
    <>
      {cleanClaim.slice(0, idx)}
      <strong>{cleanClaim.slice(idx, idx + cleanHighlight.length)}</strong>
      {cleanClaim.slice(idx + cleanHighlight.length)}
    </>
  );
}

function matchesFactLocally(fact: FeedFactCard, query: string): boolean {
  const cleaned = query.trim().toLowerCase();
  if (!cleaned) return true;
  const terms = cleaned.match(/[a-z0-9]+/g) ?? cleaned.split(/\s+/).filter(Boolean);
  if (terms.length === 0) return true;
  const glossaryText = (fact.glossary ?? [])
    .map((g) => `${g.term} ${g.plain_meaning}`)
    .join(" ");
  const haystack = [
    fact.claim_text,
    fact.plain_description ?? "",
    fact.key_caveat,
    fact.study_design_label,
    ...fact.topics,
    glossaryText,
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
  const [topicsOpen, setTopicsOpen] = useState(false);
  const [newInterest, setNewInterest] = useState("");
  const [addingInterest, setAddingInterest] = useState(false);

  const [backfilling, setBackfilling] = useState(false);
  const [backfillResult, setBackfillResult] = useState<BackfillFactsResult | null>(null);
  const [expandedQuotes, setExpandedQuotes] = useState<Record<string, boolean>>({});
  const [busyFactIds, setBusyFactIds] = useState<Record<string, boolean>>({});

  const loadSeqRef = useRef(0);

  useEffect(() => {
    if (isGuest && savedOnly) setSavedOnly(false);
  }, [isGuest, savedOnly]);

  useEffect(() => {
    const trimmed = factQuery.trim();
    if (!trimmed) {
      setDebouncedFactQuery("");
      return;
    }
    const timer = window.setTimeout(() => setDebouncedFactQuery(trimmed), 220);
    return () => window.clearTimeout(timer);
  }, [factQuery]);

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
        limit: FEED_PAGE_SIZE,
      });
      if (seq !== loadSeqRef.current) return;
      setFeed(data);
    } catch (err) {
      if (seq !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Failed to load feed.");
    } finally {
      if (seq === loadSeqRef.current) setLoading(false);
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
        limit: FEED_PAGE_SIZE,
        cursor,
      });
      if (seq !== loadSeqRef.current) return;
      setFeed((prev) => {
        if (!prev) return page;
        const existingIds = new Set(prev.items.map((item) => item.fact_id));
        const appended = page.items.filter((item) => !existingIds.has(item.fact_id));
        return { ...page, items: [...prev.items, ...appended] };
      });
    } catch (err) {
      if (seq !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Could not load more findings.");
    } finally {
      if (seq === loadSeqRef.current) setLoadingMore(false);
    }
  }, [
    feed?.next_cursor,
    loadingMore,
    loading,
    accessToken,
    activeTopic,
    debouncedFactQuery,
    isGuest,
    savedOnly,
  ]);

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
      setError(err instanceof Error ? err.message : "Could not add topic.");
    } finally {
      setAddingInterest(false);
    }
  };

  const handleRemoveInterest = async (interest: UserInterest) => {
    try {
      const updated = await deleteInterest(interest.slug, accessToken);
      setFeed((prev) => (prev ? { ...prev, profile: updated } : prev));
      if (activeTopic === interest.label) setActiveTopic(null);
      void loadFeed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not remove topic.");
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
      const targetBatches = force ? 1 : 6;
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
        if (summary.papers_processed < 3) break;
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Fact extraction failed.");
    } finally {
      setBackfilling(false);
    }
  };

  const handleFeedback = async (
    fact: FeedFactCard,
    action: "save" | "unsave" | "dismiss"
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
            : prev.items.map((item) =>
                item.fact_id === fact.fact_id
                  ? { ...item, saved: action === "save" }
                  : item
              );
        return { ...prev, items: nextItems, profile: updatedProfile };
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save change.");
    } finally {
      setBusyFactIds((prev) => ({ ...prev, [fact.fact_id]: false }));
    }
  };

  const activeInterests = useMemo(
    () => (feed?.profile.interests ?? []).filter((i) => !i.muted),
    [feed]
  );

  const trimmedFactQuery = factQuery.trim();
  const isSearching =
    trimmedFactQuery !== "" && (loading || trimmedFactQuery !== debouncedFactQuery);

  const items = useMemo(() => {
    const raw = feed?.items ?? [];
    if (!trimmedFactQuery) return raw;
    return raw.filter((fact) => matchesFactLocally(fact, trimmedFactQuery));
  }, [feed, trimmedFactQuery]);

  return (
    <main className="simple-feed-page" aria-label="Research Feed">
      <div className="simple-feed-shell">
        <header className="simple-feed-header">
          <div className="simple-feed-title-row">
            <div>
              <h2 className="simple-feed-title">Feed</h2>
              {feed && (
                <span className="simple-feed-subtitle">
                  {feed.total_verified_facts} verified findings · {feed.papers_total} papers
                </span>
              )}
            </div>

            <div className="simple-feed-header-actions">
              {!isGuest && (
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
              )}

              {!isGuest && (
                <button
                  type="button"
                  className={topicsOpen ? "btn secondary active" : "btn secondary"}
                  aria-expanded={topicsOpen}
                  onClick={() => setTopicsOpen((v) => !v)}
                >
                  Topics{activeInterests.length > 0 ? ` (${activeInterests.length})` : ""}
                </button>
              )}

              {!isGuest && feed && feed.papers_needing_backfill > 0 && (
                <button
                  id="btn-backfill-facts"
                  type="button"
                  className="btn secondary"
                  disabled={backfilling || loading}
                  onClick={() => void handleBackfill(false)}
                >
                  {backfilling ? "Extracting..." : `Extract (${feed.papers_needing_backfill})`}
                </button>
              )}

              {isGuest && onRequireAuth && (
                <button type="button" className="btn primary" onClick={onRequireAuth}>
                  Sign in
                </button>
              )}
            </div>
          </div>

          <div className="simple-feed-search-row">
            <div className="paper-search-box simple-feed-search-box">
              <input
                id="input-feed-fact-search"
                type="text"
                placeholder="Search findings, caveats, or terms..."
                value={factQuery}
                onChange={(e) => setFactQuery(e.target.value)}
                aria-label="Search findings"
              />
              {factQuery && (
                <button
                  type="button"
                  className="search-clear-btn"
                  onClick={() => setFactQuery("")}
                  aria-label="Clear search"
                >
                  ×
                </button>
              )}
            </div>

            {activeTopic && (
              <button
                type="button"
                className="simple-feed-active-topic"
                onClick={() => setActiveTopic(null)}
                title="Clear topic filter"
              >
                {activeTopic} ×
              </button>
            )}
          </div>

          {!isGuest && topicsOpen && (
            <div className="simple-feed-topics-bar">
              <form className="simple-feed-topic-form" onSubmit={handleAddInterest}>
                <input
                  id="input-add-interest"
                  type="text"
                  placeholder="Follow a topic..."
                  value={newInterest}
                  onChange={(e) => setNewInterest(e.target.value)}
                  disabled={addingInterest}
                />
                <button
                  id="btn-add-interest"
                  type="submit"
                  className="btn secondary"
                  disabled={addingInterest || newInterest.trim().length < 2}
                >
                  Add
                </button>
              </form>
              {activeInterests.length > 0 && (
                <div className="simple-feed-topic-chips">
                  {activeInterests.map((interest) => {
                    const selected = activeTopic === interest.label;
                    return (
                      <span
                        key={interest.slug}
                        className={`simple-feed-topic-chip${selected ? " active" : ""}`}
                      >
                        <button
                          type="button"
                          className="simple-feed-topic-chip-btn"
                          onClick={() => setActiveTopic(selected ? null : interest.label)}
                        >
                          {interest.label}
                        </button>
                        <button
                          type="button"
                          className="simple-feed-topic-remove"
                          aria-label={`Remove ${interest.label}`}
                          onClick={() => void handleRemoveInterest(interest)}
                        >
                          ×
                        </button>
                      </span>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </header>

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
              Processed {backfillResult.papers_processed} paper(s) · {backfillResult.facts_verified}{" "}
              verified findings added.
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

        {loading && !feed ? (
          <div className="simple-feed-skeletons" aria-busy="true" aria-label="Loading feed">
            {[0, 1, 2].map((n) => (
              <div key={n} className="simple-feed-card skeleton">
                <div className="skeleton-line short" />
                <div className="skeleton-line title" />
                <div className="skeleton-line body" />
                <div className="skeleton-line body" />
              </div>
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="simple-feed-empty">
            <p>
              {isSearching
                ? "Searching..."
                : trimmedFactQuery
                  ? `No findings matching "${trimmedFactQuery}".`
                  : savedOnly
                    ? "No saved findings yet."
                    : activeTopic
                      ? `No findings for "${activeTopic}".`
                      : "No verified findings yet."}
            </p>
            {(trimmedFactQuery || activeTopic) && (
              <button
                type="button"
                className="btn secondary"
                onClick={() => {
                  setFactQuery("");
                  setActiveTopic(null);
                }}
              >
                Reset filters
              </button>
            )}
          </div>
        ) : (
          <>
            <div className="simple-feed-list" role="feed" aria-label="Verified research findings">
              {items.map((fact) => {
                const badge = evidenceBadgeMeta(fact.evidence_rating);
                const isBusy = Boolean(busyFactIds[fact.fact_id]);
                const quoteOpen = Boolean(expandedQuotes[fact.fact_id]);
                const terms = (fact.glossary ?? []).filter(
                  (g) => g.term?.trim() && g.plain_meaning?.trim()
                );
                const firstPage = fact.citation_pages[0];
                const plainDesc = (fact.plain_description ?? "").trim();
                const showSummary =
                  plainDesc !== "" &&
                  plainDesc.toLowerCase() !== fact.claim_text.trim().toLowerCase();

                return (
                  <article key={fact.fact_id} className="simple-feed-card">
                    <div className="simple-feed-card-top">
                      <span className={`simple-evidence-pill ${badge.tone}`}>
                        {badge.label}
                      </span>
                      {fact.study_design_label && (
                        <span className="simple-feed-design">{fact.study_design_label}</span>
                      )}
                      {fact.sample_size && (
                        <span className="simple-feed-meta-sep">· {fact.sample_size}</span>
                      )}
                    </div>

                    <h3 className="simple-feed-claim">
                      {renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
                    </h3>

                    {showSummary && (
                      <p className="simple-feed-summary">{fact.plain_description}</p>
                    )}

                    {fact.key_caveat && (
                      <div className="simple-feed-caveat">
                        <span className="simple-feed-label">Caveats &amp; limitations</span>
                        <p>{fact.key_caveat}</p>
                      </div>
                    )}

                    {terms.length > 0 && (
                      <div className="simple-feed-terms">
                        <span className="simple-feed-label">Special terms</span>
                        <dl className="simple-feed-terms-list">
                          {terms.slice(0, 4).map((g, idx) => (
                            <div key={`${g.term}-${idx}`} className="simple-feed-term-row">
                              <dt>{g.term}</dt>
                              <dd>{g.plain_meaning}</dd>
                            </div>
                          ))}
                        </dl>
                      </div>
                    )}

                    {quoteOpen && fact.evidence_quote && (
                      <blockquote className="simple-feed-quote">
                        “{fact.evidence_quote}”
                      </blockquote>
                    )}

                    <footer className="simple-feed-card-footer">
                      <button
                        type="button"
                        className="simple-feed-source-link"
                        onClick={() => onOpenPaper(fact.paper_id, firstPage)}
                        title={
                          isGuest
                            ? "Sign in to open source paper"
                            : `Open "${fact.paper_title}"`
                        }
                      >
                        <span className="simple-feed-source-title">{fact.paper_title}</span>
                        {firstPage ? <span className="simple-feed-source-page">p. {firstPage}</span> : null}
                      </button>

                      <div className="simple-feed-card-actions">
                        <button
                          type="button"
                          className="simple-feed-action-btn"
                          onClick={() => onAskAgentAboutFact(fact)}
                        >
                          Ask
                        </button>
                        {fact.evidence_quote && (
                          <button
                            type="button"
                            className="simple-feed-action-btn"
                            aria-expanded={quoteOpen}
                            onClick={() =>
                              setExpandedQuotes((prev) => ({
                                ...prev,
                                [fact.fact_id]: !prev[fact.fact_id],
                              }))
                            }
                          >
                            {quoteOpen ? "Hide quote" : "Quote"}
                          </button>
                        )}
                        <button
                          type="button"
                          className={`simple-feed-action-btn${fact.saved ? " active" : ""}`}
                          disabled={isBusy}
                          onClick={() =>
                            void handleFeedback(fact, fact.saved ? "unsave" : "save")
                          }
                        >
                          {fact.saved ? "Saved" : "Save"}
                        </button>
                        {!isGuest && (
                          <button
                            type="button"
                            className="simple-feed-action-btn muted"
                            disabled={isBusy}
                            aria-label="Dismiss finding"
                            onClick={() => void handleFeedback(fact, "dismiss")}
                          >
                            Hide
                          </button>
                        )}
                      </div>
                    </footer>
                  </article>
                );
              })}
            </div>

            {feed?.has_more && feed.next_cursor && (
              <div className="simple-feed-load-more">
                <button
                  id="btn-load-more-facts"
                  type="button"
                  className="btn secondary"
                  disabled={loadingMore}
                  onClick={() => void loadMoreFacts()}
                >
                  {loadingMore ? "Loading..." : "Load more"}
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </main>
  );
}

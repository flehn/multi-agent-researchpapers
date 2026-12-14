import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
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
  updateInterest,
} from "../lib/api";

interface FeedPageProps {
  accessToken: string | null;
  cognitoReady: boolean;
  onOpenPaper: (paperId: string) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onRequireAuth?: () => void;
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
  const [error, setError] = useState<string | null>(null);

  const [activeTopic, setActiveTopic] = useState<string | null>(null);
  const [savedOnly, setSavedOnly] = useState(false);
  const [corpusTopics, setCorpusTopics] = useState<string[]>([]);
  const [newInterest, setNewInterest] = useState("");
  const [addingInterest, setAddingInterest] = useState(false);
  const [showMuted, setShowMuted] = useState(false);

  const [backfilling, setBackfilling] = useState(false);
  const [backfillResult, setBackfillResult] = useState<BackfillFactsResult | null>(null);

  const [expandedFactIds, setExpandedFactIds] = useState<Record<string, boolean>>({});
  const [busyFactIds, setBusyFactIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (isGuest && savedOnly) {
      setSavedOnly(false);
    }
  }, [isGuest, savedOnly]);

  const loadFeed = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getFeed(accessToken, {
        topic: activeTopic,
        savedOnly: isGuest ? false : savedOnly,
        limit: 48,
      });
      setFeed(data);
      if (!activeTopic && !savedOnly && data.items.length > 0) {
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
      setError(err instanceof Error ? err.message : "Failed to load Knowledge Timeline.");
    } finally {
      setLoading(false);
    }
  }, [accessToken, isGuest, activeTopic, savedOnly]);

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

  const items = feed?.items ?? [];

  return (
    <div className="feed-page">
      <header className="feed-header">
        <div className="feed-header-copy">
          <p className="feed-eyebrow">PAPER-BACKED KNOWLEDGE TIMELINE</p>
          <h2>Research Briefings</h2>
          <p className="feed-subtitle">
            {isGuest ? (
              <>
                Atomic, evidence-rated findings distilled from peer-reviewed papers and verified
                against primary sources by <code>gemini-decision-1</code>.
              </>
            ) : (
              <>
                Atomic, evidence-rated findings distilled from your research archive, verified
                against primary sources by <code>gemini-decision-1</code>, and ranked for your
                evolving interests.
              </>
            )}
          </p>
        </div>

        <div className="feed-header-actions">
          <div className="feed-stats-strip">
            <div className="feed-stat">
              <span className="feed-stat-num">{items.length}</span>
              <span className="feed-stat-label">Cards</span>
            </div>
            <div className="feed-stat">
              <span className="feed-stat-num">{feed?.total_verified_facts ?? 0}</span>
              <span className="feed-stat-label">Verified</span>
            </div>
            <div className="feed-stat">
              <span className="feed-stat-num">
                {feed ? `${feed.papers_with_facts}/${feed.papers_total}` : "0/0"}
              </span>
              <span className="feed-stat-label">Papers Indexed</span>
            </div>
          </div>

          {!isGuest && (
            <div className="feed-filter-controls">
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
                    <span className="tab-count-badge">{feed?.profile.saved_fact_ids.length}</span>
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
        </div>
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
            Processed <strong>{backfillResult.papers_processed}</strong> paper(s) · created{" "}
            <strong>{backfillResult.facts_created}</strong> fact card(s) (
            <strong>{backfillResult.facts_verified}</strong> verified by{" "}
            <code>gemini-decision-1</code>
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

      {/* User Interest Profile Bar (or Public Topic Explorer for guests) */}
      {isGuest ? (
        <section className="feed-interests-panel" aria-label="Explore Topics">
          <div className="feed-interests-head">
            <div>
              <h3>Explore Topics</h3>
              <p className="muted-sm">
                Filter verified findings by topic. Sign in to save cards, follow custom topics,
                inspect source PDFs, or ask the research agent.
              </p>
            </div>
            {onRequireAuth && (
              <button
                type="button"
                className="btn primary"
                onClick={onRequireAuth}
              >
                Sign in to Personalize
              </button>
            )}
          </div>

          <div className="feed-interest-chips">
            <button
              type="button"
              className={activeTopic === null ? "interest-chip active" : "interest-chip"}
              onClick={() => setActiveTopic(null)}
            >
              <span>All Topics</span>
            </button>
            {corpusTopics.map((topic) => {
              const isSelected = activeTopic === topic;
              return (
                <button
                  key={topic}
                  type="button"
                  className={isSelected ? "interest-chip active" : "interest-chip"}
                  onClick={() => setActiveTopic(isSelected ? null : topic)}
                >
                  <span>{topic}</span>
                </button>
              );
            })}
          </div>
        </section>
      ) : (
        <section className="feed-interests-panel" aria-label="Areas of Interest">
          <div className="feed-interests-head">
            <div>
              <h3>Your Areas of Interest</h3>
              <p className="muted-sm">
                Explicit topics you follow plus interests captured passively from your papers,
                chats, and saved cards. Click any topic to filter your timeline.
              </p>
            </div>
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

          <div className="feed-interest-chips">
            <button
              type="button"
              className={activeTopic === null ? "interest-chip active" : "interest-chip"}
              onClick={() => setActiveTopic(null)}
            >
              <span>All Topics</span>
            </button>
            {activeInterests.map((interest) => {
              const isSelected = activeTopic === interest.label;
              return (
                <div
                  key={interest.slug}
                  className={`interest-chip${isSelected ? " active" : ""}${interest.pinned ? " pinned" : ""}`}
                >
                  <button
                    type="button"
                    className="interest-chip-main"
                    onClick={() => setActiveTopic(isSelected ? null : interest.label)}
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
            {savedOnly
              ? "No saved cards yet"
              : activeTopic
                ? `No verified facts matching "${activeTopic}" yet`
                : "Research briefings are ready"}
          </h3>
          <p>
            {activeTopic
              ? "Try switching back to All Topics to browse all verified findings."
              : !isGuest && feed && feed.papers_total > 0
                ? `You have ${feed.papers_total} paper(s) in your archive. Click "Extract Facts from Library" to distill 2-5 verified editorial cards from each paper.`
                : isGuest
                  ? "No verified research briefings have been published yet. Sign in to add papers and generate verified cards."
                  : "Upload a paper or paste a research URL in the Papers tab—every ingested paper automatically generates 2-5 verified editorial fact cards here."}
          </p>
          {activeTopic ? (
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
        <div className="feed-grid">
          {items.map((fact) => {
            const isExpanded = Boolean(expandedFactIds[fact.fact_id]);
            const isBusy = Boolean(busyFactIds[fact.fact_id]);
            const primaryBrand = (fact.topics[0] || fact.visual_theme || "ARCHIVE").toUpperCase();
            const isVerified = fact.verification_status === "verified";
            const verifyPct = Math.round(fact.verification_probability * 100);

            return (
              <article key={fact.fact_id} className="qualia-card">
                {/* Qualia-inspired Atmospheric Visual Card Stage */}
                <div className={`qualia-stage theme-${fact.visual_theme}`}>
                  <div className="qualia-stage-glow" aria-hidden="true" />
                  <div className="qualia-stage-grain" aria-hidden="true" />

                  <div className="qualia-stage-top">
                    <span className="qualia-brand">{primaryBrand}</span>
                    <div className="qualia-badges">
                      <span
                        className={`qualia-badge ${isVerified ? "verified" : "unverified"}`}
                        title={
                          isVerified
                            ? `Verified against source paper by ${fact.verification_model_id || "gemini-decision-1"} (${verifyPct}% support)`
                            : "Extracted from paper; Decision 1 verification pending"
                        }
                      >
                        {isVerified ? `Verified · ${verifyPct}%` : "Pending Check"}
                      </span>
                      <span className="qualia-badge design">{fact.study_design_label}</span>
                    </div>
                  </div>

                  <div className="qualia-stage-body">
                    <p className="qualia-claim">
                      {renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
                    </p>
                    <div className="qualia-rule" />
                    <div className="qualia-citation-row">
                      <span className="qualia-citation">
                        {fact.citation_short || fact.paper_title.toUpperCase()}
                      </span>
                      {renderEvidenceDots(fact.evidence_rating)}
                    </div>
                  </div>
                </div>

                {/* Card Metadata & Action Bar */}
                <div className="qualia-meta-bar">
                  {fact.plain_description && (
                    <div className="qualia-meaning-box">
                      <span className="qualia-meaning-label">What this means</span>
                      <p className="qualia-plain-desc">{fact.plain_description}</p>
                    </div>
                  )}

                  {fact.glossary && fact.glossary.length > 0 && (
                    <div className="qualia-glossary-bar" aria-label="Explain key terms">
                      <span className="qualia-glossary-kicker">Explain terms:</span>
                      <div className="qualia-term-dropdowns">
                        {fact.glossary.map((entry, gIdx) => (
                          <details
                            key={`${entry.term}-${gIdx}`}
                            className="qualia-term-dropdown"
                          >
                            <summary className="qualia-term-summary">
                              <span className="qualia-term-label">{entry.term}</span>
                              <span className="qualia-term-chevron" aria-hidden="true">
                                ▾
                              </span>
                            </summary>
                            <p className="qualia-term-meaning">{entry.plain_meaning}</p>
                          </details>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="qualia-meta-tags">
                    {fact.matched_interests.length > 0 && (
                      <span className="qualia-match-pill">
                        Matches: {fact.matched_interests.join(", ")}
                      </span>
                    )}
                    {fact.supporting_paper_ids && fact.supporting_paper_ids.length > 1 && (
                      <span className="qualia-sample-pill">
                        Synthesized from {fact.supporting_paper_ids.length} papers
                      </span>
                    )}
                    {fact.fact_status && fact.fact_status !== "active" && (
                      <span className={`qualia-status-pill ${fact.fact_status}`}>
                        {fact.fact_status === "updated"
                          ? `Updated v${fact.version ?? 2}`
                          : fact.fact_status === "contested"
                            ? "Contested by newer evidence"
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

                  <div className="qualia-actions">
                    <button
                      type="button"
                      className="btn secondary qualia-action-btn"
                      title={isGuest ? "Sign in to open the full source paper" : "Open source paper"}
                      onClick={() => onOpenPaper(fact.paper_id)}
                    >
                      Open Paper
                    </button>
                    <button
                      type="button"
                      className="btn primary qualia-action-btn"
                      title={
                        isGuest
                          ? "Sign in to ask the research agent about this finding"
                          : "Ask the research agent about this finding"
                      }
                      onClick={() => onAskAgentAboutFact(fact)}
                    >
                      Ask Agent
                    </button>
                    <button
                      type="button"
                      className="btn-link qualia-details-toggle"
                      onClick={() =>
                        setExpandedFactIds((prev) => ({
                          ...prev,
                          [fact.fact_id]: !prev[fact.fact_id],
                        }))
                      }
                    >
                      {isExpanded ? "Hide details" : "Caveats & quote"}
                    </button>
                    <div className="qualia-feedback-group">
                      <button
                        type="button"
                        className={`qualia-icon-btn${fact.saved ? " active" : ""}`}
                        disabled={isBusy}
                        title={
                          isGuest
                            ? "Sign in to save card"
                            : fact.saved
                              ? "Remove from saved"
                              : "Save card"
                        }
                        onClick={() => void handleFeedback(fact, fact.saved ? "unsave" : "save")}
                      >
                        {fact.saved ? "★" : "☆"}
                      </button>
                      <button
                        type="button"
                        className={`qualia-icon-btn${fact.liked ? " active" : ""}`}
                        disabled={isBusy}
                        title={
                          isGuest
                            ? "Sign in to personalize recommendations"
                            : fact.liked
                              ? "Unlike"
                              : "More like this"
                        }
                        onClick={() => void handleFeedback(fact, fact.liked ? "unlike" : "like")}
                      >
                        ♥
                      </button>
                      {!isGuest && (
                        <button
                          type="button"
                          className="qualia-icon-btn"
                          disabled={isBusy}
                          title="Dismiss card (less like this)"
                          onClick={() => void handleFeedback(fact, "dismiss")}
                        >
                          ×
                        </button>
                      )}
                    </div>
                  </div>

                  {isExpanded && (
                    <div className="qualia-details-drawer">
                      <div className="qualia-detail-row">
                        <span className="qualia-detail-label">Source Paper</span>
                        <span>{fact.paper_title}</span>
                      </div>
                      {fact.revision_note && (
                        <div className="qualia-detail-row">
                          <span className="qualia-detail-label">Evidence Update</span>
                          <span>{fact.revision_note}</span>
                        </div>
                      )}
                      {fact.key_caveat && (
                        <div className="qualia-detail-row">
                          <span className="qualia-detail-label">Key Caveat</span>
                          <span>{fact.key_caveat}</span>
                        </div>
                      )}
                      {fact.evidence_quote && (
                        <div className="qualia-detail-row">
                          <span className="qualia-detail-label">Excerpt</span>
                          <blockquote className="qualia-quote">“{fact.evidence_quote}”</blockquote>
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
      )}
    </div>
  );
}

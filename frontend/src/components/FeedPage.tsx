import { factIntro } from "../lib/factIntro";
import { FactIntroBody } from "./FactIntro";
import { FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BackfillFactsResult,
  ChallengeType,
  FEED_DOMAIN_LABELS,
  FactChallengeEntry,
  FactGlossaryTerm,
  FeedDomain,
  FeedDomainCount,
  FeedFactCard,
  FeedResponse,
  UserInterest,
  addInterest,
  addPaperLink,
  backfillFeedFacts,
  buildFactShareUrl,
  deleteInterest,
  formatFactDomains,
  getFeed,
  sendFactFeedback,
} from "../lib/api";

interface FeedPageProps {
  accessToken: string | null;
  cognitoReady: boolean;
  onOpenPaper: (paperId: string, initialPage?: number, initialQuote?: string) => void;
  onOpenFact: (factId: string) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onChallengeFactInChat: (fact: FeedFactCard) => void;
  onRequireAuth?: () => void;
}

const FEED_PAGE_SIZE = 16;
const factDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

function evidenceBadgeMeta(rating: number): {
  label: string;
  tone: "strong" | "moderate" | "low";
  title: string;
} {
  if (rating >= 4) {
    return {
      label: "Strong Evidence",
      tone: "strong",
      title: "Higher-rigor study design or well-replicated evidence",
    };
  }
  if (rating === 3) {
    return {
      label: "Moderate Evidence",
      tone: "moderate",
      title: "Solid evidence with meaningful scope or design caveats",
    };
  }
  return {
    label: "Low Evidence",
    tone: "low",
    title: "Preliminary, small-sample, or limited evidence",
  };
}

function causationBadgeMeta(fact: FeedFactCard): {
  label: string;
  tone: "causal" | "assoc";
  title: string;
} | null {
  if (fact.proves_causation) {
    return {
      label: "Shows cause & effect",
      tone: "causal",
      title: "Study design can support cause-and-effect conclusions",
    };
  }
  if (fact.study_design === "correlational") {
    return {
      label: "Association only",
      tone: "assoc",
      title: "Observational link — does not prove one factor caused the other",
    };
  }
  return null;
}

function synthesisBadgeMeta(fact: FeedFactCard): {
  label: string;
  tone: "confirmed" | "updated" | "mixed";
  paperCount: number;
} | null {
  const supporting = fact.supporting_paper_ids ?? [];
  const contradicting = fact.contradicting_paper_ids ?? [];
  const uniqueIds = new Set([fact.paper_id, ...supporting, ...contradicting].filter(Boolean));
  if (uniqueIds.size <= 1) return null;
  const paperCount = Math.max(2, uniqueIds.size);
  const isMixed = fact.fact_status === "contested" || contradicting.length > 0;
  if (isMixed) {
    return {
      label: `Mixed across ${paperCount} papers`,
      tone: "mixed",
      paperCount,
    };
  }
  if (fact.fact_status === "updated") {
    return {
      label: `Updated across ${paperCount} papers`,
      tone: "updated",
      paperCount,
    };
  }
  return {
    label: `Confirmed across ${paperCount} papers`,
    tone: "confirmed",
    paperCount,
  };
}

function challengeBadgeMeta(fact: FeedFactCard): {
  label: string;
  tone: "robust" | "nuanced" | "contested" | "weakened";
  title: string;
} | null {
  const status = fact.challenge_status;
  const count = (fact.challenges ?? []).length;
  if (!status || status === "unchallenged") return null;
  if (status === "weakened") {
    return {
      label: count > 0 ? `Weakened (${count})` : "Weakened",
      tone: "weakened",
      title: "Overturned by stronger newer consensus or a paper retraction alert",
    };
  }
  if (status === "contested") {
    return {
      label: count > 0 ? `Contested (${count})` : "Contested",
      tone: "contested",
      title: "Peer-level or stronger evidence conflicts on the same question or endpoint",
    };
  }
  if (status === "nuanced") {
    return {
      label: count > 0 ? `Nuanced (${count})` : "Nuanced",
      tone: "nuanced",
      title: "Holds in its core scope, with meaningful boundary conditions or exceptions",
    };
  }
  return {
    label: "Stress-tested",
    tone: "robust",
    title: "Adversarially checked against library and/or external literature with no credible refutation found",
  };
}

function challengeTypeLabel(kind: ChallengeType): string {
  switch (kind) {
    case "direct_contradiction":
      return "Direct contradiction";
    case "methodological_critique":
      return "Methodological critique";
    case "scope_boundary":
      return "Scope boundary";
    case "different_outcome":
      return "Different outcome";
    case "newer_consensus":
      return "Newer consensus";
    case "integrity_alert":
      return "Integrity alert";
    default:
      return "Counter-evidence";
  }
}

function relativeStrengthLabel(strength?: string): string {
  switch (strength) {
    case "stronger":
      return "Stronger design";
    case "comparable":
      return "Comparable rigor";
    case "weaker":
      return "Weaker design";
    case "different_scope":
      return "Different scope";
    default:
      return "";
  }
}

function normalizeForCompare(text: string): string {
  return text
    .toLowerCase()
    .replace(/^[\s,.;:–—-]+|[\s,.;:–—-]+$/g, "")
    .replace(/\s+/g, " ");
}

function formatFramingKicker(fact: FeedFactCard, hasSynthesisBadge: boolean): string | null {
  const cleaned = (fact.framing ?? "").trim().replace(/[,;:\s]+$/, "");
  if (!cleaned) return null;
  if (hasSynthesisBadge && /^across\s+\d+\s+(studies|papers)\.?$/i.test(cleaned)) {
    return null;
  }
  const framingNorm = normalizeForCompare(cleaned);
  const claimNorm = normalizeForCompare(fact.claim_text ?? "");
  if (!framingNorm) return null;
  if (claimNorm.startsWith(framingNorm)) return null;
  if (framingNorm.length >= 16 && claimNorm.includes(framingNorm)) return null;
  return cleaned;
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function termAppearsInText(term: string, lowerHaystack: string): boolean {
  const cleaned = term.trim().toLowerCase();
  if (!cleaned) return false;

  const variants = new Set<string>([cleaned]);
  for (const part of cleaned.split(/[/|()]+/)) {
    const trimmed = part.trim();
    if (trimmed.length >= 2) variants.add(trimmed);
  }

  for (const variant of variants) {
    if (variant.length <= 3) {
      const pattern = new RegExp(`\\b${escapeRegExp(variant)}\\b`, "i");
      if (pattern.test(lowerHaystack)) return true;
    } else {
      if (lowerHaystack.includes(variant)) return true;
      if (variant.endsWith("s") && variant.length >= 6 && lowerHaystack.includes(variant.slice(0, -1))) {
        return true;
      }
    }
  }
  return false;
}

function filterRelevantGlossary(
  fact: FeedFactCard,
  framingKicker: string | null,
  plainDesc: string,
  revisionNote: string
): FactGlossaryTerm[] {
  const seen = new Set<string>();
  const valid: FactGlossaryTerm[] = [];
  for (const entry of fact.glossary ?? []) {
    const term = entry.term?.trim() ?? "";
    const plainMeaning = entry.plain_meaning?.trim() ?? "";
    if (!term || !plainMeaning) continue;
    const key = term.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    valid.push({ term, plain_meaning: plainMeaning });
  }
  if (valid.length === 0) return [];

  const visibleHaystack = [
    framingKicker ?? "",
    fact.claim_text ?? "",
    plainDesc,
    revisionNote,
    fact.key_caveat ?? "",
  ]
    .join(" ")
    .toLowerCase();

  const matched = valid.filter((entry) => termAppearsInText(entry.term, visibleHaystack));
  return matched.length > 0 ? matched.slice(0, 4) : valid.slice(0, 3);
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
    fact.highlight_phrase ?? "",
    fact.framing ?? "",
    fact.intro_question ?? "",
    fact.intro_background ?? "",
    fact.simple_finding ?? "",
    fact.plain_description ?? "",
    fact.methodology_summary ?? "",
    fact.revision_note ?? "",
    fact.key_caveat,
    fact.evidence_quote ?? "",
    fact.paper_title ?? "",
    fact.study_design_label,
    fact.sample_size ?? "",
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
  onOpenFact,
  onAskAgentAboutFact,
  onChallengeFactInChat,
  onRequireAuth,
}: FeedPageProps) {
  const isGuest = cognitoReady && !accessToken;

  const [feed, setFeed] = useState<FeedResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [domain, setDomain] = useState<FeedDomain | null>(null);
  const [availableDomains, setAvailableDomains] = useState<FeedDomainCount[]>([]);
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
  const [expandedMethods, setExpandedMethods] = useState<Record<string, boolean>>({});
  const [expandedChallenges, setExpandedChallenges] = useState<Record<string, boolean>>({});
  const [busyFactIds, setBusyFactIds] = useState<Record<string, boolean>>({});
  const [copiedFactIds, setCopiedFactIds] = useState<Record<string, boolean>>({});
  const [addingChallengerUrls, setAddingChallengerUrls] = useState<Record<string, boolean>>({});
  const [addedChallengerUrls, setAddedChallengerUrls] = useState<Record<string, string>>({});

  const loadSeqRef = useRef(0);

  useEffect(() => {
    if (isGuest && savedOnly) setSavedOnly(false);
  }, [isGuest, savedOnly]);

  const accessTokenRef = useRef(accessToken);
  accessTokenRef.current = accessToken;
  const authStateKey = accessToken ? "authenticated" : "guest";

  useEffect(() => {
    const trimmed = factQuery.trim();
    if (!trimmed) {
      setDebouncedFactQuery("");
      return;
    }
    const timer = window.setTimeout(() => setDebouncedFactQuery(trimmed), 220);
    return () => window.clearTimeout(timer);
  }, [factQuery]);

  const filters = useMemo(() => ({
    domain,
    topic: activeTopic,
    query: debouncedFactQuery || null,
    savedOnly: !isGuest && savedOnly,
    limit: FEED_PAGE_SIZE,
  }), [domain, activeTopic, debouncedFactQuery, isGuest, savedOnly]);

  // A backfill can finish after the reader switches domains.
  const filtersRef = useRef(filters);
  filtersRef.current = filters;

  const loadFeed = useCallback(async () => {
    const seq = ++loadSeqRef.current;
    setLoading(true);
    setLoadingMore(false);
    setError(null);
    try {
      const data = await getFeed(accessTokenRef.current, filtersRef.current);
      if (seq !== loadSeqRef.current) return;
      setFeed(data);
      if (Array.isArray(data.available_domains)) {
        setAvailableDomains(data.available_domains);
      }
    } catch (err) {
      if (seq !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Failed to load feed.");
    } finally {
      if (seq === loadSeqRef.current) setLoading(false);
    }
  }, []);

  const loadMoreFacts = useCallback(async () => {
    const cursor = feed?.next_cursor;
    if (!cursor || loadingMore || loading) return;
    const seq = loadSeqRef.current;
    setLoadingMore(true);
    setError(null);
    try {
      const page = await getFeed(accessToken, { ...filters, cursor });
      if (seq !== loadSeqRef.current) return;
      setFeed((prev) => {
        if (!prev) return page;
        const existingIds = new Set(prev.items.map((item) => item.fact_id));
        const appended = page.items.filter((item) => !existingIds.has(item.fact_id));
        // An offset can point into newer results after the server refreshes its snapshot.
        const items = [...prev.items, ...appended].sort((a, b) =>
          (b.created_at_ms ?? 0) - (a.created_at_ms ?? 0) ||
          (a.fact_id > b.fact_id ? -1 : a.fact_id < b.fact_id ? 1 : 0)
        );
        return { ...page, items };
      });
    } catch (err) {
      if (seq !== loadSeqRef.current) return;
      setError(err instanceof Error ? err.message : "Could not load more findings.");
    } finally {
      if (seq === loadSeqRef.current) setLoadingMore(false);
    }
  }, [feed?.next_cursor, loadingMore, loading, accessToken, filters]);

  useEffect(() => {
    void loadFeed();
  }, [loadFeed, authStateKey, filters]);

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

  const handleShareFact = async (fact: FeedFactCard) => {
    const url = buildFactShareUrl(fact.fact_id);
    let copied = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(url);
        copied = true;
      }
    } catch {
      // fall through to textarea copy fallback
    }
    if (!copied) {
      try {
        const el = document.createElement("textarea");
        el.value = url;
        el.setAttribute("readonly", "");
        el.style.position = "fixed";
        el.style.opacity = "0";
        document.body.appendChild(el);
        el.select();
        copied = document.execCommand("copy");
        document.body.removeChild(el);
      } catch {
        copied = false;
      }
    }
    if (copied) {
      setCopiedFactIds((prev) => ({ ...prev, [fact.fact_id]: true }));
      window.setTimeout(() => {
        setCopiedFactIds((prev) => ({ ...prev, [fact.fact_id]: false }));
      }, 2200);
    } else {
      onOpenFact(fact.fact_id);
    }
  };

  const handleIngestChallenger = async (entry: FactChallengeEntry) => {
    const url = (entry.open_access_url ?? "").trim();
    if (!url) return;
    if (isGuest) {
      onRequireAuth?.();
      return;
    }
    setAddingChallengerUrls((prev) => ({ ...prev, [url]: true }));
    setError(null);
    try {
      const savedPaper = await addPaperLink(url, accessToken, entry.title);
      setAddedChallengerUrls((prev) => ({ ...prev, [url]: savedPaper.paper_id }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add challenger paper.");
    } finally {
      setAddingChallengerUrls((prev) => ({ ...prev, [url]: false }));
    }
  };

  const activeInterests = useMemo(
    () => (feed?.profile.interests ?? []).filter((i) => !i.muted),
    [feed]
  );

  const selectDomain = (next: FeedDomain | null) => {
    if (domain === next) return;
    setDomain(next);
    setFeed(null);
  };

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
                  {feed.total_verified_facts} verified findings · {feed.papers_total} papers · Newest first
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
                    Latest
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
                  Following{activeInterests.length > 0 ? ` (${activeInterests.length})` : ""}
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

          <div className="feed-categories" role="group" aria-label="Filter by domain">
            <button
              key="all"
              type="button"
              aria-pressed={domain === null}
              onClick={() => selectDomain(null)}
            >
              All
            </button>
            {availableDomains.map((dom) => (
              <button
                key={dom.slug}
                type="button"
                aria-pressed={domain === dom.slug}
                onClick={() => selectDomain(dom.slug)}
              >
                {dom.label} ({dom.count})
              </button>
            ))}
          </div>

          <div className="simple-feed-search-row">
            <div className="paper-search-box simple-feed-search-box">
              <input
                id="input-feed-fact-search"
                type="text"
                placeholder="Search findings, methods, caveats, or terms..."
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
                  : domain
                    ? `No ${savedOnly ? "saved " : ""}findings in ${FEED_DOMAIN_LABELS[domain] ?? domain} for these filters.`
                    : savedOnly
                      ? "No saved findings yet."
                      : activeTopic
                        ? `No findings for "${activeTopic}".`
                        : "No verified findings yet."}
            </p>
            {(trimmedFactQuery || activeTopic || domain) && (
              <button
                type="button"
                className="btn secondary"
                onClick={() => {
                  setFactQuery("");
                  setActiveTopic(null);
                  selectDomain(null);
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
                const added = new Date(fact.created_at_ms);
                const badge = evidenceBadgeMeta(fact.evidence_rating);
                const causation = causationBadgeMeta(fact);
                const synthesis = synthesisBadgeMeta(fact);
                const challengeBadge = challengeBadgeMeta(fact);
                const challenges = fact.challenges ?? [];
                const reconciledTakeaway = (fact.reconciled_takeaway ?? "").trim();
                const framingKicker = formatFramingKicker(fact, Boolean(synthesis));
                const isBusy = Boolean(busyFactIds[fact.fact_id]);
                const isCopied = Boolean(copiedFactIds[fact.fact_id]);
                const methodOpen = Boolean(expandedMethods[fact.fact_id]);
                const quoteOpen = Boolean(expandedQuotes[fact.fact_id]);
                const challengesOpen = Boolean(expandedChallenges[fact.fact_id]);

                const intro = factIntro(fact);
                const plainDesc = (fact.plain_description ?? "").trim();
                const showSummary =
                  plainDesc !== "" &&
                  normalizeForCompare(plainDesc) !== normalizeForCompare(fact.claim_text ?? "");
                const revisionNote = (fact.revision_note ?? "").trim();
                const keyCaveat = (fact.key_caveat ?? "").trim();
                const methodologySummary = (fact.methodology_summary ?? "").trim();
                const evidenceQuote = (fact.evidence_quote ?? "").trim();
                const sampleSize = (fact.sample_size ?? "").trim();
                const terms = filterRelevantGlossary(fact, framingKicker, plainDesc, revisionNote);

                const seenTopics = new Set<string>();
                const cardTopics: string[] = [];
                for (const rawTopic of fact.topics ?? []) {
                  const cleaned = rawTopic.trim();
                  if (!cleaned) continue;
                  const lower = cleaned.toLowerCase();
                  if (seenTopics.has(lower)) continue;
                  seenTopics.add(lower);
                  cardTopics.push(cleaned);
                  if (cardTopics.length >= 3) break;
                }

                const firstPage = fact.citation_pages[0];
                const extraPaperCount = synthesis ? Math.max(0, synthesis.paperCount - 1) : 0;
                const supportingCitations = (fact.supporting_citations ?? [])
                  .map((c) => c.trim())
                  .filter(Boolean);
                const hasMetaRow =
                  cardTopics.length > 0 ||
                  methodologySummary !== "" ||
                  evidenceQuote !== "" ||
                  challenges.length > 0;

                const whySection = showSummary && (
                  <section className="simple-feed-why">
                    <span className="simple-feed-label">Why it matters</span>
                    <p className="simple-feed-summary">{plainDesc}</p>
                  </section>
                );
                const termsSection = terms.length > 0 && (
                  <section className="simple-feed-terms">
                    <span className="simple-feed-label">Key terms</span>
                    <dl className="simple-feed-terms-list">
                      {terms.map((g, idx) => (
                        <div key={`${g.term}-${idx}`} className="simple-feed-term-row">
                          <dt>{g.term}</dt>
                          <dd>{g.plain_meaning}</dd>
                        </div>
                      ))}
                    </dl>
                  </section>
                );

                return (
                  <article key={fact.fact_id} className="simple-feed-card">
                    <div className="simple-feed-card-top">
                      <div className="feed-card-byline">
                        <span>{formatFactDomains(fact)}</span>
                        {Number.isFinite(added.getTime()) && fact.created_at_ms > 0 && (
                          <time dateTime={added.toISOString()}>
                            Added {factDate.format(added)}
                          </time>
                        )}
                      </div>
                      <div className="simple-feed-card-badges">
                        <span
                          className={`simple-evidence-pill ${badge.tone}`}
                          title={badge.title}
                        >
                          {badge.label}
                        </span>
                        {challengeBadge && (
                          <span
                            className={`simple-feed-challenge-pill ${challengeBadge.tone}`}
                            title={challengeBadge.title}
                          >
                            {challengeBadge.label}
                          </span>
                        )}
                        {fact.evidence_updated && (
                          <span
                            className="simple-feed-updated-pill"
                            title="New counter-evidence or status change arrived after you saved this finding"
                          >
                            Evidence Updated
                          </span>
                        )}
                        {causation && (
                          <span
                            className={`simple-feed-causal-pill ${causation.tone}`}
                            title={causation.title}
                          >
                            {causation.label}
                          </span>
                        )}
                        {synthesis && (
                          <span
                            className={`simple-feed-synthesis-pill ${synthesis.tone}`}
                            title={
                              supportingCitations.length > 1
                                ? `Synthesized from: ${supportingCitations.join(" · ")}`
                                : "Synthesized across multiple verified papers"
                            }
                          >
                            {synthesis.label}
                          </span>
                        )}
                        {fact.study_design_label && (
                          <span className="simple-feed-design">{fact.study_design_label}</span>
                        )}
                      </div>
                      {sampleSize && <p className="simple-feed-sample">{sampleSize}</p>}
                    </div>

                    <div className="simple-feed-headline-block">
                      {!intro && framingKicker && (
                        <p className="simple-feed-framing">{framingKicker}</p>
                      )}
                      <h3 className="simple-feed-claim">
                        <a
                          href={`/facts/${encodeURIComponent(fact.fact_id)}`}
                          className="simple-feed-claim-link"
                          onClick={(e) => {
                            if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
                              return;
                            }
                            e.preventDefault();
                            onOpenFact(fact.fact_id);
                          }}
                        >
                          {intro
                            ? intro.question
                            : renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
                        </a>
                      </h3>
                    </div>

                    {intro ? <FactIntroBody intro={intro} /> : whySection}

                    {reconciledTakeaway && (
                      <section className="simple-feed-reconciled">
                        <span className="simple-feed-label">Balanced takeaway</span>
                        <p>{reconciledTakeaway}</p>
                      </section>
                    )}

                    {revisionNote && (
                      <section className="simple-feed-revision">
                        <span className="simple-feed-label">What changed across papers</span>
                        <p>{revisionNote}</p>
                      </section>
                    )}

                    {keyCaveat && (
                      <section className="simple-feed-caveat">
                        <span className="simple-feed-label">Keep in mind</span>
                        <p>{keyCaveat}</p>
                      </section>
                    )}

                    {!intro && termsSection}

                    {intro && (
                      <details className="simple-feed-more">
                        <summary>Exact finding and key terms</summary>
                        <div className="simple-feed-more-body">
                          {framingKicker && <p className="simple-feed-framing">{framingKicker}</p>}
                          <p className="simple-feed-exact">
                            {renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
                          </p>
                          {whySection}
                          {termsSection}
                        </div>
                      </details>
                    )}

                    {hasMetaRow && (
                      <div className="simple-feed-meta-row">
                        {cardTopics.length > 0 && (
                          <div className="simple-feed-card-topics" aria-label="Topics">
                            {cardTopics.map((topic) => {
                              const isSelected =
                                activeTopic?.toLowerCase() === topic.toLowerCase();
                              return (
                                <button
                                  key={topic}
                                  type="button"
                                  className={`simple-feed-card-topic${isSelected ? " active" : ""}`}
                                  aria-pressed={isSelected}
                                  title={
                                    isSelected
                                      ? `Clear "${topic}" filter`
                                      : `Filter feed by "${topic}"`
                                  }
                                  onClick={() => setActiveTopic(isSelected ? null : topic)}
                                >
                                  {topic}
                                </button>
                              );
                            })}
                          </div>
                        )}

                        {(methodologySummary || evidenceQuote || challenges.length > 0) && (
                          <div className="simple-feed-disclosures">
                            {challenges.length > 0 && (
                              <button
                                type="button"
                                className={`simple-feed-disclosure-btn${challengesOpen ? " active" : ""}`}
                                aria-expanded={challengesOpen}
                                onClick={() =>
                                  setExpandedChallenges((prev) => ({
                                    ...prev,
                                    [fact.fact_id]: !prev[fact.fact_id],
                                  }))
                                }
                              >
                                {challengesOpen
                                  ? `Hide challenges (${challenges.length})`
                                  : `Challenges (${challenges.length})`}
                              </button>
                            )}
                            {methodologySummary && (
                              <button
                                type="button"
                                className={`simple-feed-disclosure-btn${methodOpen ? " active" : ""}`}
                                aria-expanded={methodOpen}
                                onClick={() =>
                                  setExpandedMethods((prev) => ({
                                    ...prev,
                                    [fact.fact_id]: !prev[fact.fact_id],
                                  }))
                                }
                              >
                                {methodOpen ? "Hide how it was studied" : "How it was studied"}
                              </button>
                            )}
                            {evidenceQuote && (
                              <button
                                type="button"
                                className={`simple-feed-disclosure-btn${quoteOpen ? " active" : ""}`}
                                aria-expanded={quoteOpen}
                                onClick={() =>
                                  setExpandedQuotes((prev) => ({
                                    ...prev,
                                    [fact.fact_id]: !prev[fact.fact_id],
                                  }))
                                }
                              >
                                {quoteOpen ? "Hide quote" : "Source quote"}
                              </button>
                            )}
                          </div>
                        )}
                      </div>
                    )}

                    {challengesOpen && challenges.length > 0 && (
                      <section
                        className="simple-feed-challenges-panel"
                        aria-label="Counter-evidence and challenges"
                      >
                        <span className="simple-feed-label">
                          Counter-evidence &amp; boundary conditions
                        </span>
                        <div className="simple-feed-challenges-list">
                          {challenges.map((entry) => {
                            const strengthText = relativeStrengthLabel(entry.relative_strength);
                            const oaUrl = (entry.open_access_url ?? "").trim();
                            const addedPid = oaUrl ? addedChallengerUrls[oaUrl] : undefined;
                            const resolvedPid = entry.paper_id || addedPid;
                            const isAddingOa = Boolean(oaUrl && addingChallengerUrls[oaUrl]);
                            return (
                              <div key={entry.challenge_id} className="simple-feed-challenge-item">
                                <div className="simple-feed-challenge-item-head">
                                  <span
                                    className={`simple-feed-challenge-type ${entry.challenge_type}`}
                                  >
                                    {challengeTypeLabel(entry.challenge_type)}
                                  </span>
                                  {strengthText && (
                                    <span className="simple-feed-challenge-strength">
                                      {strengthText}
                                    </span>
                                  )}
                                  {entry.is_preprint && (
                                    <span className="simple-feed-challenge-preprint">
                                      Preprint (not peer-reviewed)
                                    </span>
                                  )}
                                </div>
                                <p className="simple-feed-challenge-title">{entry.title}</p>
                                {(entry.citation_short || entry.sample_size) && (
                                  <p className="simple-feed-challenge-meta">
                                    {[entry.citation_short, entry.sample_size]
                                      .filter(Boolean)
                                      .join(" · ")}
                                  </p>
                                )}
                                <p className="simple-feed-challenge-why">
                                  {entry.why_it_challenges}
                                </p>
                                {entry.why_they_differ && (
                                  <p className="simple-feed-challenge-diff">
                                    <strong>Why they differ:</strong> {entry.why_they_differ}
                                  </p>
                                )}
                                <div className="simple-feed-challenge-item-actions">
                                  {resolvedPid ? (
                                    <button
                                      type="button"
                                      className="simple-feed-disclosure-btn"
                                      onClick={() => onOpenPaper(resolvedPid)}
                                    >
                                      Open paper
                                    </button>
                                  ) : oaUrl && !isGuest ? (
                                    <button
                                      type="button"
                                      className="simple-feed-disclosure-btn"
                                      disabled={isAddingOa}
                                      onClick={() => void handleIngestChallenger(entry)}
                                    >
                                      {isAddingOa ? "Adding..." : "Add paper to library"}
                                    </button>
                                  ) : null}
                                  {oaUrl && !resolvedPid && (
                                    <a
                                      className="simple-feed-disclosure-btn"
                                      href={oaUrl}
                                      target="_blank"
                                      rel="noreferrer"
                                    >
                                      View source
                                    </a>
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </section>
                    )}

                    {methodOpen && methodologySummary && (
                      <section className="simple-feed-method">
                        <span className="simple-feed-label">How it was studied</span>
                        <p>{methodologySummary}</p>
                        {supportingCitations.length > 1 && (
                          <p className="simple-feed-method-sources">
                            Contributing papers: {supportingCitations.join(" · ")}
                          </p>
                        )}
                      </section>
                    )}

                    {quoteOpen && evidenceQuote && (
                      <blockquote className="simple-feed-quote">
                        <span className="simple-feed-label">Source quote</span>
                        <p>“{evidenceQuote}”</p>
                      </blockquote>
                    )}

                    <footer className="simple-feed-card-footer">
                      <button
                        type="button"
                        className="simple-feed-source-link"
                        onClick={() => onOpenPaper(fact.paper_id, firstPage, fact.evidence_quote)}
                        title={
                          isGuest
                            ? "Sign in to open source paper"
                            : `Open "${fact.paper_title}"`
                        }
                      >
                        <span className="simple-feed-source-title">{fact.paper_title}</span>
                        {firstPage ? (
                          <span className="simple-feed-source-page">p. {firstPage}</span>
                        ) : null}
                        {extraPaperCount > 0 && (
                          <span
                            className="simple-feed-source-more"
                            title={
                              supportingCitations.length > 1
                                ? supportingCitations.join(" · ")
                                : undefined
                            }
                          >
                            +{extraPaperCount} more{" "}
                            {extraPaperCount === 1 ? "paper" : "papers"}
                          </span>
                        )}
                      </button>

                      <div className="simple-feed-card-actions">
                        <button
                          type="button"
                          className="simple-feed-action-btn primary"
                          onClick={() => onAskAgentAboutFact(fact)}
                        >
                          Ask Main Agent
                        </button>
                        {!isGuest && (
                          <button
                            type="button"
                            className="simple-feed-action-btn"
                            title="Load this finding in Chat and search for counter-evidence"
                            onClick={() => onChallengeFactInChat(fact)}
                          >
                            Challenge
                          </button>
                        )}
                        <button
                          type="button"
                          className={`simple-feed-action-btn${isCopied ? " active" : ""}`}
                          title="Copy shareable link to this finding and its studies"
                          onClick={() => void handleShareFact(fact)}
                        >
                          {isCopied ? "Link copied" : "Share"}
                        </button>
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

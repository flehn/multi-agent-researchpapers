import { FormEvent, RefObject, useEffect, useMemo, useState } from "react";
import { BatchIngestionJob, PaperMetadata, PaperScope, PaperSearchHit, searchPapers } from "../lib/api";
import { isActiveJob, referenceJobFor } from "../lib/myPapers";
import { AddPaperReferences, ReferenceJobStatus } from "./AddPaperReferences";
import { AddToMyPapers } from "./AddToMyPapers";
import { ExtractFactsAgain } from "./ExtractFactsAgain";
import { IngestionJobState, IngestionPanel } from "./IngestionPanel";

interface PapersPageProps {
  papers: PaperMetadata[];
  selectedPaperIds: string[];
  accessToken: string | null;
  cognitoReady: boolean;
  isAdmin: boolean;
  ingestionJob: IngestionJobState | null;
  batchJobs: BatchIngestionJob[];
  onDismissBatchJob: (jobId: string) => void;
  onCancelBatchJob?: (jobId: string) => void;
  onReferencesStarted?: (job: BatchIngestionJob) => void;
  linkUrl: string;
  fileInputRef: RefObject<HTMLInputElement | null>;
  onLinkUrlChange: (url: string) => void;
  onFileSelected: (file: File | undefined) => void;
  onLinkSubmit: (event: FormEvent) => Promise<void>;
  onCancelIngestion: () => void;
  onRetryIngestion: () => void;
  onDismissIngestion: () => void;
  onTogglePaperSelection: (paperId: string) => void;
  onClearSelection: () => void;
  onOpenPaper: (paperId: string) => void;
  onAskPapers: (paperIds: string[]) => void;
  onDeletePaper: (paperId: string) => Promise<void>;
}

function matchesPaperLocally(paper: PaperMetadata, query: string): boolean {
  const cleaned = query.trim().toLowerCase();
  if (!cleaned) return true;
  const terms = cleaned.split(/\s+/).filter(Boolean);
  const haystack = [
    paper.title,
    paper.source_ref,
    paper.analysis?.summary ?? "",
    paper.analysis?.study_type ?? "",
    paper.analysis?.sample_size ?? "",
    paper.analysis?.main_approach ?? "",
    ...(paper.analysis?.authors ?? []),
    ...(paper.analysis?.topics ?? []),
    ...(paper.analysis?.key_findings ?? []),
    ...(paper.analysis?.limitations ?? []),
  ]
    .join("\n")
    .toLowerCase();
  return terms.every((t) => haystack.includes(t));
}

type PaperSortMode = "newest" | "title_asc" | "most_facts";
const PAPERS_PAGE_SIZE = 24;

export function PapersPage({
  papers,
  selectedPaperIds,
  accessToken,
  cognitoReady,
  isAdmin,
  ingestionJob,
  batchJobs,
  onDismissBatchJob,
  onCancelBatchJob,
  onReferencesStarted,
  linkUrl,
  fileInputRef,
  onLinkUrlChange,
  onFileSelected,
  onLinkSubmit,
  onCancelIngestion,
  onRetryIngestion,
  onDismissIngestion,
  onTogglePaperSelection,
  onClearSelection,
  onOpenPaper,
  onAskPapers,
  onDeletePaper,
}: PapersPageProps) {
  const [scope, setScope] = useState<PaperScope>("all");
  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState<PaperSortMode>("newest");
  const [studyDesignFilter, setStudyDesignFilter] = useState<string>("all");
  const [topicFilter, setTopicFilter] = useState<string>("all");
  const [visibleCount, setVisibleCount] = useState<number>(PAPERS_PAGE_SIZE);
  const [serverHits, setServerHits] = useState<PaperSearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [expandedPaperId, setExpandedPaperId] = useState<string | null>(null);
  const [reextractPaperIds, setReextractPaperIds] = useState<string[]>([]);
  const [referencesPaperId, setReferencesPaperId] = useState<string | null>(null);
  const [confirmDeletePaperId, setConfirmDeletePaperId] = useState<string | null>(null);
  const [deletingPaperId, setDeletingPaperId] = useState<string | null>(null);

  const myPapers = useMemo(() => papers.filter((p) => Boolean(p.added_by_me)), [papers]);
  const scopedPapers = scope === "mine" ? myPapers : papers;

  const availableStudyDesigns = useMemo(() => {
    const grouped = new Map<string, { label: string; count: number }>();
    for (const p of scopedPapers) {
      const st = (p.analysis?.study_type ?? "").trim();
      if (!st) continue;
      const key = st.toLowerCase();
      const prev = grouped.get(key);
      if (prev) {
        prev.count += 1;
        if (prev.label === prev.label.toLowerCase() && st !== st.toLowerCase()) {
          prev.label = st;
        }
      } else {
        grouped.set(key, { label: st, count: 1 });
      }
    }
    return Array.from(grouped.values())
      .map((entry): [string, number] => [entry.label, entry.count])
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 24);
  }, [scopedPapers]);

  const availableTopics = useMemo(() => {
    const grouped = new Map<string, { label: string; count: number }>();
    for (const p of scopedPapers) {
      const seenForPaper = new Set<string>();
      for (const rawTopic of p.analysis?.topics ?? []) {
        const t = rawTopic.trim();
        if (!t) continue;
        const key = t.toLowerCase();
        if (seenForPaper.has(key)) continue;
        seenForPaper.add(key);
        const prev = grouped.get(key);
        if (prev) {
          prev.count += 1;
          if (prev.label === prev.label.toLowerCase() && t !== t.toLowerCase()) {
            prev.label = t;
          }
        } else {
          grouped.set(key, { label: t, count: 1 });
        }
      }
    }
    return Array.from(grouped.values())
      .map((entry): [string, number] => [entry.label, entry.count])
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 30);
  }, [scopedPapers]);

  const canonicalTopicByLower = useMemo(() => {
    const map = new Map<string, string>();
    for (const [label] of availableTopics) {
      map.set(label.toLowerCase(), label);
    }
    return map;
  }, [availableTopics]);

  useEffect(() => {
    setVisibleCount(PAPERS_PAGE_SIZE);
  }, [scope, query, sortBy, studyDesignFilter, topicFilter]);

  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setServerHits(null);
      setSearching(false);
      return;
    }
    if (cognitoReady && !accessToken) return;

    let cancelled = false;
    setSearching(true);
    const timer = window.setTimeout(() => {
      searchPapers(q, accessToken, scope)
        .then((hits) => {
          if (!cancelled) setServerHits(hits);
        })
        .catch(() => {
          if (!cancelled) setServerHits(null);
        })
        .finally(() => {
          if (!cancelled) setSearching(false);
        });
    }, 220);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [query, scope, accessToken, cognitoReady]);

  const displayedPapers = useMemo(() => {
    const q = query.trim();
    let base: { paper: PaperMetadata; matchField: string; snippet: string }[];
    if (!q) {
      base = scopedPapers.map((paper) => ({ paper, matchField: "", snippet: "" }));
    } else if (serverHits !== null) {
      base = serverHits.map((hit) => ({
        paper: hit.paper,
        matchField: hit.match_field,
        snippet: hit.snippet,
      }));
    } else {
      base = scopedPapers
        .filter((p) => matchesPaperLocally(p, q))
        .map((paper) => ({ paper, matchField: "", snippet: "" }));
    }

    if (studyDesignFilter !== "all") {
      const targetDesignLower = studyDesignFilter.toLowerCase();
      base = base.filter(
        ({ paper }) => (paper.analysis?.study_type ?? "").trim().toLowerCase() === targetDesignLower
      );
    }
    if (topicFilter !== "all") {
      const targetLower = topicFilter.toLowerCase();
      base = base.filter(({ paper }) =>
        (paper.analysis?.topics ?? []).some((t) => t.trim().toLowerCase() === targetLower)
      );
    }

    const sorted = [...base];
    if (sortBy === "title_asc") {
      sorted.sort((a, b) => a.paper.title.localeCompare(b.paper.title));
    } else if (sortBy === "most_facts") {
      const factScore = (p: PaperMetadata) =>
        p.fact_count ?? p.analysis?.key_findings?.length ?? 0;
      sorted.sort(
        (a, b) =>
          factScore(b.paper) - factScore(a.paper) ||
          (b.paper.created_at_ms || 0) - (a.paper.created_at_ms || 0)
      );
    } else if (!q) {
      sorted.sort((a, b) => (b.paper.created_at_ms || 0) - (a.paper.created_at_ms || 0));
    }

    return sorted;
  }, [scopedPapers, query, serverHits, studyDesignFilter, topicFilter, sortBy]);

  const paginatedPapers = useMemo(
    () => displayedPapers.slice(0, visibleCount),
    [displayedPapers, visibleCount]
  );
  const hasMorePapers = displayedPapers.length > paginatedPapers.length;
  const activeFilterCount =
    (studyDesignFilter !== "all" ? 1 : 0) + (topicFilter !== "all" ? 1 : 0);

  async function confirmAndDeletePaper(paperId: string) {
    setDeletingPaperId(paperId);
    try {
      await onDeletePaper(paperId);
    } finally {
      setDeletingPaperId(null);
      setConfirmDeletePaperId((curr) => (curr === paperId ? null : curr));
    }
  }

  return (
    <main className="papers-page" aria-label="Research Papers Library">
      <div className="papers-page-inner">
        <div className="papers-editorial-hero">
          <img
            src="/images/papers-archive.jpg"
            alt="Minimalist travertine research library gallery"
            className="papers-editorial-hero-img"
          />
          <div className="papers-editorial-hero-scrim" aria-hidden="true" />

          <div className="papers-glass-plate">
            <span className="papers-glass-kicker">Curated Knowledge Repository</span>
            <h2>Research Papers Library</h2>
            <p>
              Browse and search your own added papers or explore the entire shared library. Every
              paper is anonymously available to all users.
            </p>
          </div>

          <div className="papers-hero-metrics" aria-label="Library overview">
            <div className="papers-hero-metric">
              <span className="papers-hero-metric-val">{papers.length}</span>
              <span className="papers-hero-metric-lbl">Total</span>
            </div>
            <div className="papers-hero-metric">
              <span className="papers-hero-metric-val">{myPapers.length}</span>
              <span className="papers-hero-metric-lbl">Added by You</span>
            </div>
            <div className="papers-hero-metric">
              <span className="papers-hero-metric-val">{selectedPaperIds.length}</span>
              <span className="papers-hero-metric-lbl">In Scope</span>
            </div>
          </div>
        </div>

        {selectedPaperIds.length > 0 && (
          <div className="papers-selection-bar">
            <span>
              <strong>{selectedPaperIds.length}</strong>{" "}
              {selectedPaperIds.length === 1 ? "paper" : "papers"} selected for chat
            </span>
            <div style={{ display: "inline-flex", alignItems: "center", gap: "0.75rem" }}>
              <button
                type="button"
                className="btn primary btn-sm"
                onClick={() => onAskPapers(selectedPaperIds)}
              >
                Ask in Chat →
              </button>
              <button type="button" className="text-toggle-btn" onClick={onClearSelection}>
                Clear
              </button>
            </div>
          </div>
        )}

        <div className="papers-page-layout">
          <section className="papers-ingest-col" aria-label="Add paper">
            <div className="papers-ingest-card">
              <h3>Add a Paper</h3>
              <p className="muted-sm">
                Upload a PDF, Markdown reading list (.md with paper links), screenshot of links, or
                paste an arXiv / journal URL. Papers you add appear under <strong>My Added Papers</strong>{" "}
                and become available in the shared library without showing your identity.
              </p>
              <IngestionPanel
                job={ingestionJob}
                batchJobs={batchJobs}
                onDismissBatchJob={onDismissBatchJob}
                onCancelBatchJob={onCancelBatchJob}
                linkUrl={linkUrl}
                onLinkUrlChange={onLinkUrlChange}
                fileInputRef={fileInputRef}
                onFileSelected={onFileSelected}
                onLinkSubmit={onLinkSubmit}
                onCancel={onCancelIngestion}
                onRetry={onRetryIngestion}
                onDismiss={onDismissIngestion}
                onOpenPaper={onOpenPaper}
                onAskPaper={(pid) => onAskPapers([pid])}
              />
            </div>
          </section>

          <section className="papers-catalog-col" aria-label="Paper catalog">
            <div className="papers-toolbar">
              <div className="seg-group" role="tablist" aria-label="Paper scope">
                <button
                  id="papers-scope-all"
                  type="button"
                  role="tab"
                  aria-selected={scope === "all"}
                  className={scope === "all" ? "seg-btn active" : "seg-btn"}
                  onClick={() => setScope("all")}
                >
                  All Available Papers ({papers.length})
                </button>
                <button
                  id="papers-scope-mine"
                  type="button"
                  role="tab"
                  aria-selected={scope === "mine"}
                  className={scope === "mine" ? "seg-btn active" : "seg-btn"}
                  onClick={() => setScope("mine")}
                >
                  My Added Papers ({myPapers.length})
                </button>
              </div>

              <div className="paper-search-box papers-page-search">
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
                  id="input-papers-page-search"
                  type="text"
                  placeholder={
                    scope === "mine"
                      ? "Search your added papers..."
                      : "Search papers by title, topic, or text..."
                  }
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  aria-label="Search papers"
                />
                {query && (
                  <button
                    type="button"
                    className="search-clear-btn"
                    onClick={() => setQuery("")}
                    aria-label="Clear search"
                  >
                    ×
                  </button>
                )}
              </div>
            </div>

            {scopedPapers.length > 0 && (
              <div className="papers-controls-bar" aria-label="Sort and filter papers">
                <div className="papers-controls-group">
                  <label className="papers-control-field">
                    <span className="papers-control-label">Sort</span>
                    <select
                      aria-label="Sort papers"
                      value={sortBy}
                      onChange={(e) => setSortBy(e.target.value as PaperSortMode)}
                    >
                      <option value="newest">Newest</option>
                      <option value="title_asc">Title A–Z</option>
                      <option value="most_facts">Most Facts</option>
                    </select>
                  </label>

                  {availableStudyDesigns.length > 0 && (
                    <label className="papers-control-field">
                      <span className="papers-control-label">Study Design</span>
                      <select
                        aria-label="Filter by study design"
                        value={studyDesignFilter}
                        onChange={(e) => setStudyDesignFilter(e.target.value)}
                      >
                        <option value="all">All designs</option>
                        {availableStudyDesigns.map(([design, count]) => (
                          <option key={design} value={design}>
                            {design.length > 36 ? `${design.slice(0, 35)}…` : design} ({count})
                          </option>
                        ))}
                      </select>
                    </label>
                  )}

                  {availableTopics.length > 0 && (
                    <label className="papers-control-field">
                      <span className="papers-control-label">Topic</span>
                      <select
                        aria-label="Filter by topic"
                        value={topicFilter}
                        onChange={(e) => setTopicFilter(e.target.value)}
                      >
                        <option value="all">All topics</option>
                        {availableTopics.map(([topic, count]) => (
                          <option key={topic} value={topic}>
                            {topic} ({count})
                          </option>
                        ))}
                      </select>
                    </label>
                  )}

                  {activeFilterCount > 0 && (
                    <button
                      type="button"
                      className="text-toggle-btn"
                      onClick={() => {
                        setStudyDesignFilter("all");
                        setTopicFilter("all");
                      }}
                    >
                      Reset filters ({activeFilterCount})
                    </button>
                  )}
                </div>

                <span className="muted-sm papers-count-caption">
                  Showing {paginatedPapers.length} of {displayedPapers.length}{" "}
                  {displayedPapers.length === 1 ? "paper" : "papers"}
                </span>
              </div>
            )}

            {scopedPapers.length === 0 ? (
              <div className="papers-empty-state">
                <p className="muted">
                  {scope === "mine"
                    ? "You haven't added any papers yet. Upload a PDF or paste a paper URL in the Add a Paper panel, or switch to All Available Papers to browse the shared library."
                    : "No papers in the knowledge base yet. Upload a PDF, screenshot of links, or paste a paper URL in the Add a Paper panel."}
                </p>
                {scope === "mine" && papers.length > 0 && (
                  <button
                    type="button"
                    className="btn secondary"
                    onClick={() => setScope("all")}
                  >
                    Browse All Available Papers ({papers.length})
                  </button>
                )}
              </div>
            ) : displayedPapers.length === 0 ? (
              <div className="papers-empty-state">
                <p className="muted">
                  {searching
                    ? "Searching papers..."
                    : `No papers match your current search/filters in ${
                        scope === "mine" ? "My Added Papers" : "All Available Papers"
                      }.`}
                </p>
                {!searching && (
                  <div style={{ display: "inline-flex", gap: "0.75rem", flexWrap: "wrap" }}>
                    {query && (
                      <button type="button" className="text-toggle-btn" onClick={() => setQuery("")}>
                        Clear search
                      </button>
                    )}
                    {activeFilterCount > 0 && (
                      <button
                        type="button"
                        className="text-toggle-btn"
                        onClick={() => {
                          setStudyDesignFilter("all");
                          setTopicFilter("all");
                        }}
                      >
                        Clear filters
                      </button>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <>
                <div className="papers-grid">
                  {paginatedPapers.map(({ paper, matchField, snippet }) => {
                    const isSelected = selectedPaperIds.includes(paper.paper_id);
                    const isExpanded = expandedPaperId === paper.paper_id;
                    const isConfirmingDelete = confirmDeletePaperId === paper.paper_id;
                    const isDeleting = deletingPaperId === paper.paper_id;
                    const factCount = paper.fact_count ?? paper.analysis?.key_findings?.length ?? 0;
                    const paperRefJob = isAdmin
                      ? referenceJobFor(batchJobs, paper.paper_id)
                      : undefined;
                    const refJobActive = paperRefJob !== undefined && isActiveJob(paperRefJob);

                    return (
                      <div
                        key={paper.paper_id}
                        className={isSelected ? "paper-card selected" : "paper-card"}
                      >
                        <div className="paper-card-head">
                          <input
                            type="checkbox"
                            checked={isSelected}
                            onChange={() => onTogglePaperSelection(paper.paper_id)}
                            title="Scope chat questions to this paper"
                            aria-label={`Scope questions to ${paper.title}`}
                          />
                          <button
                            type="button"
                            className="paper-title-btn"
                            onClick={() =>
                              setExpandedPaperId(isExpanded ? null : paper.paper_id)
                            }
                          >
                            {paper.title}
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            onClick={() =>
                              setConfirmDeletePaperId(isConfirmingDelete ? null : paper.paper_id)
                            }
                            title="Delete paper"
                            aria-label={`Delete ${paper.title}`}
                            aria-expanded={isConfirmingDelete}
                          >
                            ×
                          </button>
                        </div>

                        {isConfirmingDelete && (
                          <div className="inline-confirm-bar" role="alert">
                            <span>Remove this paper from the shared library?</span>
                            <div className="inline-confirm-actions">
                              <button
                                type="button"
                                className="btn danger btn-sm"
                                disabled={isDeleting}
                                onClick={() => void confirmAndDeletePaper(paper.paper_id)}
                              >
                                {isDeleting ? "Deleting..." : "Confirm Delete"}
                              </button>
                              <button
                                type="button"
                                className="btn secondary btn-sm"
                                disabled={isDeleting}
                                onClick={() => setConfirmDeletePaperId(null)}
                              >
                                Cancel
                              </button>
                            </div>
                          </div>
                        )}

                        <div className="paper-meta-row">
                          <div className="paper-meta">
                            <span>{paper.page_count} pages</span>
                            {factCount > 0 && (
                              <span>
                                {factCount} {factCount === 1 ? "fact" : "facts"}
                              </span>
                            )}
                            <span className={`pill ${paper.status}`}>{paper.status}</span>
                            {paper.added_by_me && (
                              <span className="paper-mine-badge">Added by you</span>
                            )}
                            {paper.analysis?.study_type && (
                              <span
                                className="study-type-chip"
                                title={paper.analysis.study_type}
                              >
                                {paper.analysis.study_type}
                              </span>
                            )}
                          </div>
                          <div className="paper-card-actions">
                            <AddToMyPapers
                              paper={paper}
                              accessToken={accessToken}
                              className="paper-open-btn"
                            />
                            <button
                              type="button"
                              className="paper-open-btn"
                              onClick={() => onAskPapers([paper.paper_id])}
                              title="Ask about this paper in Chat"
                            >
                              Ask
                            </button>
                            <button
                              type="button"
                              className="paper-open-btn"
                              onClick={() => onOpenPaper(paper.paper_id)}
                              title="Open actual paper document"
                            >
                              Open Paper
                            </button>
                            {isAdmin && (
                              <button
                                type="button"
                                className="paper-open-btn"
                                aria-expanded={
                                  referencesPaperId === paper.paper_id && !refJobActive
                                }
                                disabled={refJobActive}
                                onClick={() =>
                                  setReferencesPaperId((cur) =>
                                    cur === paper.paper_id ? null : paper.paper_id
                                  )
                                }
                                title="Admin: add cited reference papers and extract their facts"
                              >
                                Add its references
                              </button>
                            )}
                            {isAdmin && (
                              <button
                                type="button"
                                className="paper-open-btn"
                                disabled={reextractPaperIds.includes(paper.paper_id)}
                                onClick={() =>
                                  setReextractPaperIds((ids) => [...ids, paper.paper_id])
                                }
                                title="Admin: replace this paper's facts with a new extraction"
                              >
                                Extract facts again
                              </button>
                            )}
                          </div>
                        </div>
                        {isAdmin && referencesPaperId === paper.paper_id && !refJobActive && (
                          <div className="paper-card-references">
                            <AddPaperReferences
                              key={paper.paper_id}
                              paperId={paper.paper_id}
                              referenceCount={paper.reference_count}
                              accessToken={accessToken}
                              onClose={() => setReferencesPaperId(null)}
                              onStarted={(job) => {
                                setReferencesPaperId(null);
                                onReferencesStarted?.(job);
                              }}
                            />
                          </div>
                        )}
                        {isAdmin && paperRefJob && (
                          <div className="paper-card-references-status">
                            <ReferenceJobStatus job={paperRefJob} onStop={onCancelBatchJob} />
                          </div>
                        )}
                        {isAdmin && reextractPaperIds.includes(paper.paper_id) && (
                          <ExtractFactsAgain
                            paperId={paper.paper_id}
                            accessToken={accessToken}
                            onClose={() =>
                              setReextractPaperIds((ids) =>
                                ids.filter((id) => id !== paper.paper_id)
                              )
                            }
                          />
                        )}

                        {snippet && (
                          <div className="search-snippet">
                            <span className="snippet-field">{matchField.replace("_", " ")}:</span>{" "}
                            {snippet}
                          </div>
                        )}

                        {!isExpanded && paper.analysis?.summary && (
                          <p className="paper-card-summary">{paper.analysis.summary}</p>
                        )}

                        {isExpanded && paper.analysis && (
                          <div className="paper-details">
                            {paper.analysis.summary && <p>{paper.analysis.summary}</p>}
                            {paper.analysis.sample_size && (
                              <div className="paper-detail-kv">
                                <strong>Sample:</strong> {paper.analysis.sample_size}
                              </div>
                            )}
                            {paper.analysis.main_approach && (
                              <div className="paper-detail-kv">
                                <strong>Approach:</strong> {paper.analysis.main_approach}
                              </div>
                            )}
                            {paper.analysis.key_findings.length > 0 && (
                              <div className="paper-detail-block">
                                <strong>Key findings</strong>
                                <ul>
                                  {paper.analysis.key_findings.map((finding, idx) => (
                                    <li key={idx}>{finding}</li>
                                  ))}
                                </ul>
                              </div>
                            )}
                            {paper.analysis.limitations && paper.analysis.limitations.length > 0 && (
                              <div className="paper-detail-block limitations">
                                <strong>Limitations</strong>
                                <ul>
                                  {paper.analysis.limitations.map((lim, idx) => (
                                    <li key={idx}>{lim}</li>
                                  ))}
                                </ul>
                              </div>
                            )}
                            {paper.analysis.topics.length > 0 && (
                              <div className="topics">
                                {paper.analysis.topics.map((topic) => (
                                  <button
                                    key={topic}
                                    type="button"
                                    className="topic-tag topic-tag-btn"
                                    onClick={() => {
                                      const canonical =
                                        canonicalTopicByLower.get(topic.trim().toLowerCase()) ??
                                        topic.trim();
                                      setTopicFilter((curr) =>
                                        curr.toLowerCase() === canonical.toLowerCase()
                                          ? "all"
                                          : canonical
                                      );
                                    }}
                                    title={`Filter by topic: ${topic}`}
                                  >
                                    {topic}
                                  </button>
                                ))}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {hasMorePapers && (
                  <div className="load-more-bar">
                    <span className="muted-sm">
                      Showing {paginatedPapers.length} of {displayedPapers.length} papers
                    </span>
                    <button
                      type="button"
                      className="btn secondary"
                      onClick={() => setVisibleCount((prev) => prev + PAPERS_PAGE_SIZE)}
                    >
                      Show more papers ({Math.min(PAPERS_PAGE_SIZE, displayedPapers.length - paginatedPapers.length)} more)
                    </button>
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      </div>
    </main>
  );
}

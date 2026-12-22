import { useCallback, useEffect, useState } from "react";
import { factIntro } from "../lib/factIntro";
import { FactIntroBody } from "./FactIntro";
import {
  ChallengeType,
  FactChallengeEntry,
  FactDetailResponse,
  FeedFactCard,
  PublicStudySummary,
  addPaperLink,
  buildFactShareUrl,
  getFactDetail,
  sendFactFeedback,
} from "../lib/api";

interface FactDetailPageProps {
  factId: string;
  accessToken: string | null;
  cognitoReady: boolean;
  onBackToFeed: () => void;
  onOpenPaper: (paperId: string, initialPage?: number, initialQuote?: string) => void;
  onAskAgentAboutFact: (fact: FeedFactCard) => void;
  onChallengeFactInChat: (fact: FeedFactCard) => void;
  onRequireAuth: () => void;
}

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
} | null {
  if (fact.proves_causation) {
    return { label: "Shows cause & effect", tone: "causal" };
  }
  if (fact.study_design === "correlational") {
    return { label: "Association only", tone: "assoc" };
  }
  return null;
}

function challengeBadgeMeta(fact: FeedFactCard): {
  label: string;
  tone: "robust" | "nuanced" | "contested" | "weakened";
} | null {
  const status = fact.challenge_status;
  const count = (fact.challenges ?? []).length;
  if (!status || status === "unchallenged") return null;
  if (status === "weakened") {
    return { label: count > 0 ? `Weakened (${count})` : "Weakened", tone: "weakened" };
  }
  if (status === "contested") {
    return { label: count > 0 ? `Contested (${count})` : "Contested", tone: "contested" };
  }
  if (status === "nuanced") {
    return { label: count > 0 ? `Nuanced (${count})` : "Nuanced", tone: "nuanced" };
  }
  return { label: "Stress-tested", tone: "robust" };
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

function studyRoleLabel(role: string): { label: string; tone: string } {
  switch (role) {
    case "primary":
      return { label: "Primary study", tone: "primary" };
    case "supporting":
      return { label: "Supporting study", tone: "supporting" };
    case "contradicting":
      return { label: "Conflicting study", tone: "contradicting" };
    default:
      return { label: "Related study", tone: "supporting" };
  }
}

function resolveExternalStudyUrl(study: PublicStudySummary): { label: string; href: string } | null {
  const doi = (study.doi ?? "").trim();
  if (doi) {
    const href = doi.startsWith("http") ? doi : `https://doi.org/${doi.replace(/^doi:\s*/i, "")}`;
    return { label: `DOI: ${doi.replace(/^https?:\/\/doi\.org\//i, "")}`, href };
  }
  const arxiv = (study.arxiv_id ?? "").trim();
  if (arxiv) {
    return { label: `arXiv:${arxiv}`, href: `https://arxiv.org/abs/${encodeURIComponent(arxiv)}` };
  }
  const src = (study.source_url ?? "").trim();
  if (src.startsWith("https://") || src.startsWith("http://")) {
    return { label: "Original paper", href: src };
  }
  return null;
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

async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fall through to textarea fallback
  }
  try {
    const el = document.createElement("textarea");
    el.value = text;
    el.setAttribute("readonly", "");
    el.style.position = "fixed";
    el.style.opacity = "0";
    document.body.appendChild(el);
    el.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(el);
    return ok;
  } catch {
    return false;
  }
}

export function FactDetailPage({
  factId,
  accessToken,
  cognitoReady,
  onBackToFeed,
  onOpenPaper,
  onAskAgentAboutFact,
  onChallengeFactInChat,
  onRequireAuth,
}: FactDetailPageProps) {
  const isGuest = cognitoReady && !accessToken;
  const [data, setData] = useState<FactDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notFound, setNotFound] = useState(false);
  const [copied, setCopied] = useState(false);
  const [saving, setSaving] = useState(false);
  const [addingUrls, setAddingUrls] = useState<Record<string, boolean>>({});
  const [addedUrls, setAddedUrls] = useState<Record<string, string>>({});

  const loadDetail = useCallback(async () => {
    setLoading(true);
    setError(null);
    setNotFound(false);
    try {
      const resp = await getFactDetail(factId, accessToken);
      setData(resp);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to load finding.";
      if (msg.toLowerCase().includes("not found") || msg.includes("404")) {
        setNotFound(true);
      } else {
        setError(msg);
      }
      setData(null);
    } finally {
      setLoading(false);
    }
  }, [factId, accessToken]);

  useEffect(() => {
    void loadDetail();
  }, [loadDetail]);

  useEffect(() => {
    const prevTitle = document.title;
    if (data?.fact.claim_text) {
      const short =
        data.fact.claim_text.length > 76
          ? `${data.fact.claim_text.slice(0, 75).trimEnd()}…`
          : data.fact.claim_text;
      document.title = `${short} — Paper Q&A`;
    } else if (notFound) {
      document.title = "Finding not found — Paper Q&A";
    }
    return () => {
      document.title = prevTitle;
    };
  }, [data?.fact.claim_text, notFound]);

  const shareUrl = buildFactShareUrl(factId);

  const handleCopyShareLink = async () => {
    const ok = await copyTextToClipboard(shareUrl);
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2400);
    }
  };

  const handleToggleSave = async () => {
    if (!data) return;
    if (isGuest) {
      onRequireAuth();
      return;
    }
    setSaving(true);
    try {
      const action = data.fact.saved ? "unsave" : "save";
      await sendFactFeedback(data.fact.fact_id, action, accessToken);
      setData((prev) =>
        prev ? { ...prev, fact: { ...prev.fact, saved: action === "save" } } : prev
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update saved status.");
    } finally {
      setSaving(false);
    }
  };

  const handleIngestChallenger = async (entry: FactChallengeEntry) => {
    const url = (entry.open_access_url ?? "").trim();
    if (!url) return;
    if (isGuest) {
      onRequireAuth();
      return;
    }
    setAddingUrls((prev) => ({ ...prev, [url]: true }));
    try {
      const savedPaper = await addPaperLink(url, accessToken, entry.title);
      setAddedUrls((prev) => ({ ...prev, [url]: savedPaper.paper_id }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not add paper to library.");
    } finally {
      setAddingUrls((prev) => ({ ...prev, [url]: false }));
    }
  };

  if (loading) {
    return (
      <main className="fact-detail-page" aria-label="Shared research finding">
        <div className="fact-detail-shell">
          <div className="fact-detail-nav">
            <button type="button" className="btn secondary btn-sm" onClick={onBackToFeed}>
              ← Back to Feed
            </button>
          </div>
          <div className="simple-feed-card skeleton" aria-busy="true">
            <div className="skeleton-line short" />
            <div className="skeleton-line title" />
            <div className="skeleton-line body" />
            <div className="skeleton-line body" />
          </div>
        </div>
      </main>
    );
  }

  if (notFound || !data) {
    return (
      <main className="fact-detail-page" aria-label="Finding not found">
        <div className="fact-detail-shell">
          <div className="fact-detail-nav">
            <button type="button" className="btn secondary btn-sm" onClick={onBackToFeed}>
              ← Back to Feed
            </button>
          </div>
          <div className="simple-feed-empty">
            <p>{error || "This shared research finding could not be found."}</p>
            <button type="button" className="btn primary" onClick={onBackToFeed}>
              Explore Feed
            </button>
          </div>
        </div>
      </main>
    );
  }

  const { fact, studies } = data;
  const badge = evidenceBadgeMeta(fact.evidence_rating);
  const causation = causationBadgeMeta(fact);
  const challengeBadge = challengeBadgeMeta(fact);
  const challenges = fact.challenges ?? [];
  const plainDesc = (fact.plain_description ?? "").trim();
  const reconciledTakeaway = (fact.reconciled_takeaway ?? "").trim();
  const revisionNote = (fact.revision_note ?? "").trim();
  const keyCaveat = (fact.key_caveat ?? "").trim();
  const methodologySummary = (fact.methodology_summary ?? "").trim();
  const evidenceQuote = (fact.evidence_quote ?? "").trim();
  const sampleSize = (fact.sample_size ?? "").trim();
  const framing = (fact.framing ?? "").trim();
  const intro = factIntro(fact);
  const glossary = (fact.glossary ?? []).filter((g) => g.term?.trim() && g.plain_meaning?.trim());
  const topics = (fact.topics ?? []).filter((t) => t.trim());
  const firstPage = fact.citation_pages?.[0];

  const shareText = encodeURIComponent(`${fact.claim_text} — ${shareUrl}`);
  const whatsappHref = `https://wa.me/?text=${shareText}`;
  const xHref = `https://x.com/intent/tweet?text=${encodeURIComponent(
    fact.claim_text.slice(0, 200)
  )}&url=${encodeURIComponent(shareUrl)}`;

  return (
    <main className="fact-detail-page" aria-label="Shared research finding">
      <div className="fact-detail-shell">
        <div className="fact-detail-nav">
          <button
            id="btn-fact-back-feed"
            type="button"
            className="btn secondary btn-sm"
            onClick={onBackToFeed}
          >
            ← Back to Feed
          </button>

          <div className="fact-detail-share-controls">
            <button
              id="btn-fact-copy-link"
              type="button"
              className={`simple-feed-action-btn${copied ? " active" : ""}`}
              onClick={() => void handleCopyShareLink()}
            >
              {copied ? "Link copied" : "Copy share link"}
            </button>
            <a
              className="simple-feed-action-btn"
              href={whatsappHref}
              target="_blank"
              rel="noreferrer"
              aria-label="Share on WhatsApp"
            >
              WhatsApp
            </a>
            <a
              className="simple-feed-action-btn"
              href={xHref}
              target="_blank"
              rel="noreferrer"
              aria-label="Share on X"
            >
              X
            </a>
          </div>
        </div>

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

        <article className="simple-feed-card fact-detail-card">
          <div className="simple-feed-card-top">
            <div className="simple-feed-card-badges">
              <span className={`simple-evidence-pill ${badge.tone}`} title={badge.title}>
                {badge.label}
              </span>
              {challengeBadge && (
                <span className={`simple-feed-challenge-pill ${challengeBadge.tone}`}>
                  {challengeBadge.label}
                </span>
              )}
              {causation && (
                <span className={`simple-feed-causal-pill ${causation.tone}`}>
                  {causation.label}
                </span>
              )}
              {fact.study_design_label && (
                <span className="simple-feed-design">{fact.study_design_label}</span>
              )}
            </div>
            {sampleSize && <p className="simple-feed-sample">{sampleSize}</p>}
          </div>

          <div className="simple-feed-headline-block">
            {!intro && framing && <p className="simple-feed-framing">{framing}</p>}
            <h1 className="simple-feed-claim fact-detail-claim">
              {intro
                ? intro.question
                : renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
            </h1>
          </div>

          {intro && (
            <>
              <FactIntroBody intro={intro} />
              <section>
                <span className="simple-feed-label">Exact finding</span>
                {framing && <p className="simple-feed-framing">{framing}</p>}
                <p className="simple-feed-exact">
                  {renderHighlightedClaim(fact.claim_text, fact.highlight_phrase)}
                </p>
              </section>
            </>
          )}

          {plainDesc && (
            <section className="simple-feed-why">
              <span className="simple-feed-label">Why it matters</span>
              <p className="simple-feed-summary">{plainDesc}</p>
            </section>
          )}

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

          {methodologySummary && (
            <section className="simple-feed-method">
              <span className="simple-feed-label">How it was studied</span>
              <p>{methodologySummary}</p>
            </section>
          )}

          {evidenceQuote && (
            <blockquote className="simple-feed-quote">
              <span className="simple-feed-label">Source quote</span>
              <p>“{evidenceQuote}”</p>
            </blockquote>
          )}

          {glossary.length > 0 && (
            <section className="simple-feed-terms">
              <span className="simple-feed-label">Key terms</span>
              <dl className="simple-feed-terms-list">
                {glossary.slice(0, 6).map((g, idx) => (
                  <div key={`${g.term}-${idx}`} className="simple-feed-term-row">
                    <dt>{g.term}</dt>
                    <dd>{g.plain_meaning}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}

          {topics.length > 0 && (
            <div className="simple-feed-card-topics" aria-label="Topics">
              {topics.slice(0, 6).map((t) => (
                <span key={t} className="simple-feed-card-topic static">
                  {t}
                </span>
              ))}
            </div>
          )}

          <div className="fact-detail-action-bar">
            {!isGuest ? (
              <>
                <button
                  id="btn-challenge-fact-chat"
                  type="button"
                  className="simple-feed-action-btn primary"
                  onClick={() => onChallengeFactInChat(fact)}
                >
                  Challenge Fact in Chat
                </button>
                <button
                  type="button"
                  className="simple-feed-action-btn"
                  onClick={() => onAskAgentAboutFact(fact)}
                >
                  Ask Main Agent
                </button>
                <button
                  type="button"
                  className={`simple-feed-action-btn${fact.saved ? " active" : ""}`}
                  disabled={saving}
                  onClick={() => void handleToggleSave()}
                >
                  {fact.saved ? "Saved" : "Save"}
                </button>
              </>
            ) : (
              <div className="fact-detail-guest-cta">
                <span>
                  Sign in to challenge this finding in Chat for counter-evidence or inspect the full
                  study PDFs.
                </span>
                <button
                  id="btn-fact-guest-signin"
                  type="button"
                  className="simple-feed-action-btn primary"
                  onClick={onRequireAuth}
                >
                  Sign in
                </button>
              </div>
            )}
          </div>
        </article>

        <section className="fact-detail-studies" aria-label="Corresponding studies">
          <div className="fact-detail-section-head">
            <h2>
              Corresponding {studies.length === 1 ? "Study" : "Studies"} (
              {Math.max(studies.length, 1)})
            </h2>
            <span className="fact-detail-section-sub">
              Research papers directly backing or evaluating this claim
            </span>
          </div>

          {studies.length > 0 ? (
            <div className="fact-detail-study-list">
              {studies.map((study) => {
                const roleMeta = studyRoleLabel(study.role);
                const extLink = resolveExternalStudyUrl(study);
                const metaParts = [
                  study.journal,
                  study.publication_year ? String(study.publication_year) : "",
                  study.study_type,
                  study.sample_size,
                  study.page_count > 0 ? `${study.page_count} pages` : "",
                ].filter(Boolean);
                const citedPages = study.citation_pages ?? [];
                const targetPage = citedPages[0] ?? (study.role === "primary" ? firstPage : undefined);

                return (
                  <article key={study.paper_id} className="fact-study-card">
                    <div className="fact-study-card-top">
                      <span className={`fact-study-role-pill ${roleMeta.tone}`}>
                        {roleMeta.label}
                      </span>
                      {citedPages.length > 0 && (
                        <span className="fact-study-pages-pill">
                          Cited on p. {citedPages.join(", ")}
                        </span>
                      )}
                    </div>

                    <h3 className="fact-study-title">{study.title || fact.paper_title}</h3>

                    {study.authors.length > 0 && (
                      <p className="fact-study-authors">
                        {study.authors.slice(0, 6).join(", ")}
                        {study.authors.length > 6 ? " et al." : ""}
                      </p>
                    )}

                    {metaParts.length > 0 && (
                      <p className="fact-study-meta">{metaParts.join(" · ")}</p>
                    )}

                    {study.summary && <p className="fact-study-summary">{study.summary}</p>}

                    {study.key_findings.length > 0 && (
                      <div className="fact-study-list-block">
                        <span className="simple-feed-label">Key findings</span>
                        <ul>
                          {study.key_findings.slice(0, 4).map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {study.limitations.length > 0 && (
                      <div className="fact-study-list-block">
                        <span className="simple-feed-label">Limitations</span>
                        <ul>
                          {study.limitations.slice(0, 3).map((item, idx) => (
                            <li key={idx}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    <div className="fact-study-actions">
                      {!isGuest ? (
                        <button
                          type="button"
                          className="simple-feed-action-btn primary"
                          onClick={() =>
                            onOpenPaper(
                              study.paper_id,
                              targetPage,
                              study.role === "primary" ? fact.evidence_quote : undefined
                            )
                          }
                        >
                          {targetPage ? `Read paper (p. ${targetPage})` : "Read paper"}
                        </button>
                      ) : null}
                      {extLink && (
                        <a
                          className="simple-feed-action-btn"
                          href={extLink.href}
                          target="_blank"
                          rel="noreferrer"
                        >
                          {extLink.label} ↗
                        </a>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>
          ) : (
            <article className="fact-study-card">
              <div className="fact-study-card-top">
                <span className="fact-study-role-pill primary">Primary study</span>
                {firstPage ? (
                  <span className="fact-study-pages-pill">Cited on p. {firstPage}</span>
                ) : null}
              </div>
              <h3 className="fact-study-title">{fact.paper_title}</h3>
              {fact.citation_short && <p className="fact-study-meta">{fact.citation_short}</p>}
              {!isGuest && fact.paper_id && (
                <div className="fact-study-actions">
                  <button
                    type="button"
                    className="simple-feed-action-btn primary"
                    onClick={() => onOpenPaper(fact.paper_id, firstPage, fact.evidence_quote)}
                  >
                    Read paper
                  </button>
                </div>
              )}
            </article>
          )}
        </section>

        {challenges.length > 0 && (
          <section className="fact-detail-challenges" aria-label="Recorded counter-evidence">
            <div className="fact-detail-section-head">
              <h2>Counter-evidence &amp; boundary conditions ({challenges.length})</h2>
              <span className="fact-detail-section-sub">
                Conflicting studies, critiques, and scope limits found so far
              </span>
            </div>
            <div className="simple-feed-challenges-list">
              {challenges.map((entry) => {
                const oaUrl = (entry.open_access_url ?? "").trim();
                const resolvedPid = entry.paper_id || (oaUrl ? addedUrls[oaUrl] : undefined);
                const isAdding = Boolean(oaUrl && addingUrls[oaUrl]);
                return (
                  <div key={entry.challenge_id} className="simple-feed-challenge-item">
                    <div className="simple-feed-challenge-item-head">
                      <span className={`simple-feed-challenge-type ${entry.challenge_type}`}>
                        {challengeTypeLabel(entry.challenge_type)}
                      </span>
                      {entry.is_preprint && (
                        <span className="simple-feed-challenge-preprint">
                          Preprint (not peer-reviewed)
                        </span>
                      )}
                    </div>
                    <p className="simple-feed-challenge-title">{entry.title}</p>
                    {(entry.citation_short || entry.sample_size) && (
                      <p className="simple-feed-challenge-meta">
                        {[entry.citation_short, entry.sample_size].filter(Boolean).join(" · ")}
                      </p>
                    )}
                    <p className="simple-feed-challenge-why">{entry.why_it_challenges}</p>
                    {entry.why_they_differ && (
                      <p className="simple-feed-challenge-diff">
                        <strong>Why they differ:</strong> {entry.why_they_differ}
                      </p>
                    )}
                    <div className="simple-feed-challenge-item-actions">
                      {resolvedPid && !isGuest ? (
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
                          disabled={isAdding}
                          onClick={() => void handleIngestChallenger(entry)}
                        >
                          {isAdding ? "Adding..." : "Add paper to library"}
                        </button>
                      ) : null}
                      {oaUrl && (
                        <a
                          className="simple-feed-disclosure-btn"
                          href={oaUrl}
                          target="_blank"
                          rel="noreferrer"
                        >
                          View source ↗
                        </a>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        )}
      </div>
    </main>
  );
}

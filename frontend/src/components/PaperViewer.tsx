import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  BatchIngestionJob,
  FeedFactCard,
  PaperDocumentPage,
  PaperDocumentView,
  PaperDocumentVisualAsset,
  PaperMetadata,
  PaperRelatedFactCard,
  fetchPaperFileBlob,
  fetchVisualAssetBlobUrl,
  formatFactDomains,
  getPaperDocument,
  getPaperFacts,
} from "../lib/api";
import { isActiveJob } from "../lib/myPapers";
import { loadRawTextFallback } from "../lib/paperRawText";
import { AddPaperReferences, ReferenceJobStatus } from "./AddPaperReferences";
import { ExtractFactsAgain } from "./ExtractFactsAgain";

interface PaperViewerProps {
  paperId: string;
  initialPaper?: PaperMetadata | null;
  accessToken: string | null;
  isAdmin?: boolean;
  referenceJob?: BatchIngestionJob;
  initialSearchQuery?: string;
  initialPage?: number;
  initialQuote?: string;
  onClose: () => void;
  onAskAboutPaper?: (paperId: string) => void;
  onOpenFact?: (factId: string) => void;
  onAskFact?: (fact: FeedFactCard) => void;
  onChallengeFact?: (fact: FeedFactCard) => void;
  onReferencesStarted?: (job: BatchIngestionJob) => void;
  onStopReferences?: (jobId: string) => void;
}

function viewerEvidenceBadge(rating: number): { label: string; tone: "strong" | "moderate" | "low" } {
  if (rating >= 4) return { label: "Strong Evidence", tone: "strong" };
  if (rating === 3) return { label: "Moderate Evidence", tone: "moderate" };
  return { label: "Low Evidence", tone: "low" };
}

function viewerPaperRoleBadge(
  fact: PaperRelatedFactCard
): { label: string; tone: "primary" | "supporting" | "contradicting" } | null {
  if (fact.paper_role === "supporting") {
    return { label: "Supporting study", tone: "supporting" };
  }
  if (fact.paper_role === "contradicting") {
    return { label: "Contradicting study", tone: "contradicting" };
  }
  const extraCount =
    (fact.supporting_paper_ids?.filter((id) => id && id !== fact.paper_id).length ?? 0) +
    (fact.contradicting_paper_ids?.filter((id) => id && id !== fact.paper_id).length ?? 0);
  if (extraCount > 0) {
    return { label: `Primary · ${extraCount + 1} papers`, tone: "primary" };
  }
  return null;
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Locate ``quote`` inside ``text`` tolerating PDF whitespace/hyphenation/dash differences.
 * Returns [start, end] character offsets in ``text``, or null if not found.
 */
function findQuoteSpanInText(text: string, quote: string): [number, number] | null {
  const cleanedQuote = (quote || "").replace(/\s+/g, " ").trim();
  if (!text || cleanedQuote.length < 18) return null;

  const lowerText = text.toLowerCase();
  const lowerQuote = cleanedQuote.toLowerCase();
  const directIdx = lowerText.indexOf(lowerQuote);
  if (directIdx !== -1) {
    return [directIdx, directIdx + cleanedQuote.length];
  }

  // Build normalized alphanumeric+space map from text -> original character indices.
  const normChars: string[] = [];
  const origIndices: number[] = [];
  let prevSpace = true;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (/[a-zA-Z0-9]/.test(ch)) {
      normChars.push(ch.toLowerCase());
      origIndices.push(i);
      prevSpace = false;
    } else if (!prevSpace) {
      normChars.push(" ");
      origIndices.push(i);
      prevSpace = true;
    }
  }
  const normText = normChars.join("");
  const normQuote = cleanedQuote
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
  if (normQuote.length < 18) return null;

  // Try full normalized quote, then progressively shorter leading/middle anchor windows.
  const probes: string[] = [normQuote];
  if (normQuote.length > 70) {
    probes.push(normQuote.slice(0, 70).trim());
    probes.push(normQuote.slice(0, 48).trim());
    const midStart = Math.floor(normQuote.length * 0.2);
    probes.push(normQuote.slice(midStart, midStart + 56).trim());
  }

  for (const probe of probes) {
    if (probe.length < 18) continue;
    const matchPos = normText.indexOf(probe);
    if (matchPos !== -1) {
      const startOrig = origIndices[matchPos] ?? 0;
      const endNormIdx = Math.min(normText.length - 1, matchPos + Math.min(normQuote.length, probe.length + 140) - 1);
      let endOrig = (origIndices[endNormIdx] ?? text.length - 1) + 1;
      // Extend cleanly to the end of the containing sentence if nearby.
      const tail = text.slice(endOrig, Math.min(text.length, endOrig + 90));
      const sentEnd = tail.search(/[.!?](?:\d+)?(?:\s|$)/);
      if (sentEnd !== -1 && sentEnd <= 70) {
        endOrig += sentEnd + 1;
      }
      return [startOrig, Math.min(text.length, endOrig)];
    }
  }
  return null;
}

function highlightText(
  text: string,
  query: string,
  citationQuote?: string,
  onCitationRef?: (el: HTMLElement | null) => void
): { nodes: ReactNode; matchCount: number; hasCitationMatch: boolean } {
  const quoteSpan = citationQuote ? findQuoteSpanInText(text, citationQuote) : null;
  if (quoteSpan) {
    const [start, end] = quoteSpan;
    const before = text.slice(0, start);
    const cited = text.slice(start, end);
    const after = text.slice(end);
    const beforeRes = query.trim() ? highlightText(before, query) : { nodes: before, matchCount: 0, hasCitationMatch: false };
    const afterRes = query.trim() ? highlightText(after, query) : { nodes: after, matchCount: 0, hasCitationMatch: false };
    return {
      nodes: (
        <>
          {beforeRes.nodes}
          <mark
            ref={(el) => onCitationRef?.(el)}
            className="doc-citation-highlight"
            title="Cited evidence sentence"
          >
            {cited}
          </mark>
          {afterRes.nodes}
        </>
      ),
      matchCount: beforeRes.matchCount + afterRes.matchCount,
      hasCitationMatch: true,
    };
  }

  const cleaned = query.trim();
  if (!cleaned) return { nodes: text, matchCount: 0, hasCitationMatch: false };
  const regex = new RegExp(`(${escapeRegExp(cleaned)})`, "gi");
  const parts = text.split(regex);
  let count = 0;
  const nodes = parts.map((part, idx) => {
    if (part.toLowerCase() === cleaned.toLowerCase()) {
      count += 1;
      return (
        <mark key={idx} className="doc-highlight">
          {part}
        </mark>
      );
    }
    return part;
  });
  return { nodes, matchCount: count, hasCitationMatch: false };
}

function InlinePaperVisual({
  imageUrl,
  caption,
  kind,
  pageNumber,
  accessToken,
  compact = false,
  onZoom,
}: {
  imageUrl: string;
  caption: string;
  kind: string;
  pageNumber: number;
  accessToken: string | null;
  compact?: boolean;
  onZoom: (src: string, caption: string, kind: string, pageNumber: number) => void;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!imageUrl) {
      setFailed(true);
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
        setSrc(url);
        setFailed(false);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [imageUrl, accessToken]);

  const badgeLabel =
    kind === "table_image"
      ? "Table"
      : kind === "figure_page"
        ? "Diagram / Chart"
        : "Figure";

  if (failed) return null;

  return (
    <figure className={`doc-inline-figure${compact ? " compact" : ""}`}>
      {!src ? (
        <div className="doc-inline-figure-loading">Loading {badgeLabel.toLowerCase()}…</div>
      ) : (
        <button
          type="button"
          className="doc-inline-figure-btn"
          onClick={() => onZoom(src, caption, badgeLabel, pageNumber)}
          title="Click to enlarge"
        >
          <img
            src={src}
            alt={caption || `${badgeLabel} on page ${pageNumber}`}
            className="doc-inline-figure-img"
            loading="lazy"
          />
        </button>
      )}
      <figcaption className="doc-inline-figure-caption">
        <span className={`doc-inline-figure-badge ${kind === "table_image" ? "is-table" : "is-figure"}`}>
          {badgeLabel} · p. {pageNumber}
        </span>
        {caption && <span className="doc-inline-figure-text">{caption}</span>}
      </figcaption>
    </figure>
  );
}

/**
 * Converts raw PDF-extracted page text into clean paragraphs:
 * - Preserves intentional paragraph breaks (blank lines, bullet/numbered lines, short headings)
 * - Rejoins hyphenated line wraps (e.g., "trans-\nformer" -> "transformer")
 * - Joins soft single-line PDF wraps with spaces for comfortable reading.
 */
function formatPageParagraphs(rawText: string): string[] {
  const normalized = (rawText || "").replace(/\r\n?/g, "\n").trim();
  if (!normalized) return [];

  const blocks = normalized.split(/\n[ \t]*\n+/);
  const paragraphs: string[] = [];

  for (const block of blocks) {
    const lines = block
      .split("\n")
      .map((line) => line.trim())
      .filter(Boolean);
    if (lines.length === 0) continue;

    let current = "";
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      const isBulletOrNumbered = /^(?:[-•*▪‣]|\d+[.)]|\([a-z0-9]+\))\s+/i.test(line);
      const isHeadingLike =
        lines.length > 1 &&
        line.length <= 68 &&
        !/[.?!,;]$/.test(line) &&
        (/^\d+(?:\.\d+)*\s+[A-Z]/.test(line) || /^[A-Z][A-Z0-9\s:-]{2,}$/.test(line));

      if (!current) {
        current = line;
        continue;
      }

      if (isBulletOrNumbered || isHeadingLike) {
        paragraphs.push(current);
        current = line;
        continue;
      }

      if (/[a-zA-Z]-$/.test(current) && /^[a-z]/.test(line)) {
        current = current.slice(0, -1) + line;
      } else {
        current = `${current} ${line}`;
      }
    }
    if (current) {
      paragraphs.push(current);
    }
  }

  return paragraphs;
}

function appendPdfPageHash(url: string, page?: number): string {
  if (!page || page < 1) return url;
  const base = url.split("#")[0];
  return `${base}#page=${Math.floor(page)}`;
}

export function PaperViewer({
  paperId,
  initialPaper,
  accessToken,
  isAdmin = false,
  referenceJob,
  initialSearchQuery = "",
  initialPage,
  initialQuote = "",
  onClose,
  onAskAboutPaper,
  onOpenFact,
  onAskFact,
  onChallengeFact,
  onReferencesStarted,
  onStopReferences,
}: PaperViewerProps) {
  const [doc, setDoc] = useState<PaperDocumentView | null>(null);
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const [rawTextFallback, setRawTextFallback] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showInfo, setShowInfo] = useState<boolean>(
    () => typeof window !== "undefined" && window.innerWidth > 900
  );
  const [sidePanelTab, setSidePanelTab] = useState<"facts" | "info">("facts");
  const [relatedFacts, setRelatedFacts] = useState<PaperRelatedFactCard[]>([]);
  const [factsLoading, setFactsLoading] = useState(true);
  const [factsError, setFactsError] = useState<string | null>(null);
  const [extractingFor, setExtractingFor] = useState<string | null>(null);
  const [addingRefsFor, setAddingRefsFor] = useState<string | null>(null);
  const [factsReplaced, setFactsReplaced] = useState(0);
  const [findQuery, setFindQuery] = useState(initialSearchQuery);
  const [activeQuote, setActiveQuote] = useState(initialQuote);
  const [activeTargetPage, setActiveTargetPage] = useState<number | undefined>(
    initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined
  );
  const [preferTextMode, setPreferTextMode] = useState<boolean>(
    () => typeof window !== "undefined" && window.innerWidth <= 768
  );
  const [zoomedFigure, setZoomedFigure] = useState<{
    src: string;
    caption: string;
    kind: string;
    pageNumber: number;
  } | null>(null);
  const pageRefs = useRef<Map<number, HTMLElement>>(new Map());
  const citationMarkRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    setActiveTargetPage(initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined);
    setActiveQuote(initialQuote || "");
  }, [initialPage, initialQuote, paperId]);

  useEffect(() => {
    let active = true;
    setFactsLoading(true);
    setFactsError(null);
    setRelatedFacts([]);
    // The feed's cached facts can still be the old ones right after a new extraction.
    getPaperFacts(paperId, accessToken, { live: factsReplaced > 0 })
      .then((res) => {
        if (!active) return;
        setRelatedFacts(res.items ?? []);
      })
      .catch((err) => {
        if (!active) return;
        setFactsError(err instanceof Error ? err.message : "Failed to load related facts.");
      })
      .finally(() => {
        if (active) setFactsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [paperId, accessToken, factsReplaced]);

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose]);

  useEffect(() => {
    let active = true;
    let createdObjectUrl: string | null = null;

    async function load() {
      setLoading(true);
      setError(null);
      setFileUrl(null);
      setRawTextFallback(null);
      try {
        const docData = await getPaperDocument(paperId, accessToken);
        if (!active) return;
        setDoc(docData);

        const isPdf =
          docData.has_raw_pdf ||
          (docData.content_type || "").toLowerCase().includes("pdf") ||
          docData.filename.toLowerCase().endsWith(".pdf");

        if (isPdf) {
          if (docData.download_url) {
            setFileUrl(docData.download_url);
          } else {
            const { blob } = await fetchPaperFileBlob(paperId, accessToken);
            if (!active) return;
            const pdfBlob =
              blob.type === "application/pdf"
                ? blob
                : new Blob([blob], { type: "application/pdf" });
            createdObjectUrl = URL.createObjectURL(pdfBlob);
            setFileUrl(createdObjectUrl);
          }
        } else {
          const text = await loadRawTextFallback(docData, () =>
            fetchPaperFileBlob(paperId, accessToken)
          );
          if (!active) return;
          setRawTextFallback(text);
        }
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load paper document");
      } finally {
        if (active) setLoading(false);
      }
    }

    void load();

    return () => {
      active = false;
      if (createdObjectUrl) {
        URL.revokeObjectURL(createdObjectUrl);
      }
    };
  }, [paperId, accessToken]);

  const meta = doc?.metadata ?? initialPaper ?? null;
  const isPdf = Boolean(
    doc &&
      (doc.has_raw_pdf ||
        (doc.content_type || "").toLowerCase().includes("pdf") ||
        doc.filename.toLowerCase().endsWith(".pdf"))
  );

  const pagesToRender = useMemo<PaperDocumentPage[]>(() => {
    if (!doc) return [];
    if (doc.pages.length > 0) return doc.pages;
    const text = doc.full_text || rawTextFallback || "";
    if (!text) return [];
    return [{ page_number: 1, text }];
  }, [doc, rawTextFallback]);

  const visualAssets = useMemo<PaperDocumentVisualAsset[]>(() => {
    return (doc?.visual_assets ?? []).filter((a) => {
      if (!a.asset_id || !a.image_url) return false;
      // Skip bare page-1 cover renders when no figure/table caption is present.
      if (
        a.page_number === 1 &&
        a.kind === "figure_page" &&
        !/^(?:fig|figure|table|chart|graph|diagram)\s*\d/i.test(a.caption || "")
      ) {
        return false;
      }
      return true;
    });
  }, [doc]);

  const visualAssetsById = useMemo(() => {
    const map = new Map<string, PaperDocumentVisualAsset>();
    for (const a of visualAssets) {
      map.set(a.asset_id, a);
    }
    return map;
  }, [visualAssets]);

  const visualAssetsByPage = useMemo(() => {
    const map = new Map<number, PaperDocumentVisualAsset[]>();
    for (const a of visualAssets) {
      const list = map.get(a.page_number) ?? [];
      list.push(a);
      map.set(a.page_number, list);
    }
    return map;
  }, [visualAssets]);

  const canToggleTextPdf = isPdf && Boolean(fileUrl) && pagesToRender.length > 0;
  const showingPdfFrame = isPdf && Boolean(fileUrl) && !(canToggleTextPdf && preferTextMode);
  const pdfFrameSrc = useMemo(
    () => (fileUrl ? appendPdfPageHash(fileUrl, activeTargetPage) : null),
    [fileUrl, activeTargetPage]
  );

  // Scroll to highlighted cited sentence (or target page) in parsed-text reader once loaded
  useEffect(() => {
    if (loading || showingPdfFrame || pagesToRender.length === 0) return;
    const timer = window.setTimeout(() => {
      if (activeQuote.trim() && citationMarkRef.current) {
        citationMarkRef.current.scrollIntoView({ behavior: "smooth", block: "center" });
        return;
      }
      if (activeTargetPage) {
        pageRefs.current.get(activeTargetPage)?.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }
    }, 80);
    return () => window.clearTimeout(timer);
  }, [loading, showingPdfFrame, activeTargetPage, activeQuote, pagesToRender.length]);

  const totalTextMatches = useMemo(() => {
    const q = findQuery.trim().toLowerCase();
    if (!q || showingPdfFrame) return 0;
    let total = 0;
    for (const p of pagesToRender) {
      let idx = 0;
      const hay = p.text.toLowerCase();
      while ((idx = hay.indexOf(q, idx)) !== -1) {
        total += 1;
        idx += q.length;
      }
    }
    return total;
  }, [findQuery, showingPdfFrame, pagesToRender]);

  async function handleDownload() {
    if (!doc) return;
    if (fileUrl) {
      const a = document.createElement("a");
      a.href = fileUrl;
      a.download = doc.filename || "paper.pdf";
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.click();
      return;
    }
    try {
      const { blob } = await fetchPaperFileBlob(paperId, accessToken);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = doc.filename || "paper.txt";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Download failed");
    }
  }

  return (
    <div
      className="viewer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={meta ? `Document viewer: ${meta.title}` : "Document viewer"}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="viewer-modal">
        <header className="viewer-header">
          <div className="viewer-title-wrap">
            <div className="viewer-kicker">
              <span>Paper Document</span>
              {meta?.page_count ? <span>· {meta.page_count} pages</span> : null}
              {activeTargetPage ? (
                <span className="viewer-page-jump-badge">p. {activeTargetPage}</span>
              ) : null}
              {meta?.analysis?.study_type && (
                <span className="study-type-chip" title={meta.analysis.study_type}>
                  {meta.analysis.study_type}
                </span>
              )}
            </div>
            <h2 className="viewer-title">{meta?.title || "Loading paper..."}</h2>
            {meta?.analysis?.authors && meta.analysis.authors.length > 0 && (
              <div className="viewer-authors">{meta.analysis.authors.join(", ")}</div>
            )}
          </div>

          <div className="viewer-actions">
            {onAskAboutPaper && (
              <button
                type="button"
                className="btn primary"
                onClick={() => {
                  onAskAboutPaper(paperId);
                  onClose();
                }}
              >
                Ask About Paper
              </button>
            )}
            {canToggleTextPdf && (
              <button
                type="button"
                className="btn secondary"
                onClick={() => setPreferTextMode((v) => !v)}
                title={
                  preferTextMode
                    ? "Switch to embedded PDF viewer"
                    : "Switch to searchable text reader with inline figures & sentence highlighting"
                }
              >
                {preferTextMode ? "PDF View" : "Text Reader"}
              </button>
            )}
            <button
              type="button"
              className={showInfo && sidePanelTab === "facts" ? "btn primary" : "btn secondary"}
              onClick={() => {
                if (showInfo && sidePanelTab === "facts") {
                  setShowInfo(false);
                } else {
                  setSidePanelTab("facts");
                  setShowInfo(true);
                }
              }}
            >
              Facts{!factsLoading ? ` (${relatedFacts.length})` : ""}
            </button>
            <button
              type="button"
              className={showInfo && sidePanelTab === "info" ? "btn primary" : "btn secondary"}
              onClick={() => {
                if (showInfo && sidePanelTab === "info") {
                  setShowInfo(false);
                } else {
                  setSidePanelTab("info");
                  setShowInfo(true);
                }
              }}
            >
              Study Info
            </button>
            {isAdmin && (
              <button
                type="button"
                className="btn secondary"
                aria-expanded={addingRefsFor === paperId && !(referenceJob && isActiveJob(referenceJob))}
                disabled={Boolean(referenceJob && isActiveJob(referenceJob))}
                onClick={() => setAddingRefsFor((cur) => (cur === paperId ? null : paperId))}
                title="Admin: add cited reference papers and extract their facts"
              >
                Add its references
              </button>
            )}
            {isAdmin && (
              <button
                type="button"
                className="btn secondary"
                disabled={extractingFor === paperId}
                onClick={() => setExtractingFor(paperId)}
                title="Admin: replace this paper's facts with a new extraction"
              >
                Extract facts again
              </button>
            )}
            {pdfFrameSrc && (
              <a
                href={pdfFrameSrc}
                target="_blank"
                rel="noopener noreferrer"
                className="btn secondary viewer-link-btn"
              >
                New Tab ↗
              </a>
            )}
            <button type="button" className="btn secondary" onClick={() => void handleDownload()}>
              Download
            </button>
            <button
              type="button"
              className="viewer-close-btn"
              onClick={onClose}
              aria-label="Close document viewer"
              title="Close (Esc)"
            >
              ×
            </button>
          </div>
        </header>

        {isAdmin && addingRefsFor === paperId && !(referenceJob && isActiveJob(referenceJob)) && (
          <div className="viewer-references-panel">
            <AddPaperReferences
              key={paperId}
              paperId={paperId}
              referenceCount={meta?.reference_count ?? initialPaper?.reference_count}
              accessToken={accessToken}
              onClose={() => setAddingRefsFor(null)}
              onStarted={(job) => {
                setAddingRefsFor(null);
                onReferencesStarted?.(job);
              }}
            />
          </div>
        )}

        {isAdmin && referenceJob && (
          <div className="viewer-references-status">
            <ReferenceJobStatus job={referenceJob} onStop={onStopReferences} />
          </div>
        )}

        {isAdmin && extractingFor === paperId && (
          <div className="viewer-facts-again">
            <ExtractFactsAgain
              key={paperId}
              paperId={paperId}
              accessToken={accessToken}
              onClose={() => setExtractingFor(null)}
              onReplaced={() => setFactsReplaced((n) => n + 1)}
            />
          </div>
        )}

        {!showInfo && !factsLoading && relatedFacts.length > 0 && (
          <div className="viewer-mobile-facts-bar" role="region" aria-label="Related findings summary">
            <span>
              <strong>{relatedFacts.length}</strong>{" "}
              {relatedFacts.length === 1 ? "related finding" : "related findings"} for this paper
            </span>
            <button
              type="button"
              className="btn secondary btn-sm"
              onClick={() => {
                setSidePanelTab("facts");
                setShowInfo(true);
              }}
            >
              Show Facts
            </button>
          </div>
        )}

        {activeQuote.trim() && !loading && !error && (
          <div className="viewer-citation-banner" role="region" aria-label="Cited evidence sentence">
            <div className="viewer-citation-banner-body">
              <span className="viewer-citation-label">
                Cited sentence{activeTargetPage ? ` · p. ${activeTargetPage}` : ""}
              </span>
              <span className="viewer-citation-quote">“{activeQuote.trim()}”</span>
            </div>
            <div className="viewer-citation-actions">
              {showingPdfFrame && canToggleTextPdf && (
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => setPreferTextMode(true)}
                >
                  Highlight in Text
                </button>
              )}
              {!showingPdfFrame && (
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => {
                    if (citationMarkRef.current) {
                      citationMarkRef.current.scrollIntoView({
                        behavior: "smooth",
                        block: "center",
                      });
                    } else if (activeTargetPage) {
                      pageRefs.current.get(activeTargetPage)?.scrollIntoView({
                        behavior: "smooth",
                        block: "start",
                      });
                    }
                  }}
                >
                  Jump to Highlight
                </button>
              )}
              <button
                type="button"
                className="text-toggle-btn"
                onClick={() => setActiveQuote("")}
                title="Dismiss citation highlight"
              >
                ×
              </button>
            </div>
          </div>
        )}

        {!showingPdfFrame && !loading && !error && pagesToRender.length > 0 && (
          <div className="viewer-find-bar">
            <input
              id="input-doc-find"
              type="search"
              placeholder="Find text inside this paper..."
              value={findQuery}
              onChange={(e) => setFindQuery(e.target.value)}
            />
            {findQuery.trim() && (
              <span className="find-count">
                {totalTextMatches} {totalTextMatches === 1 ? "match" : "matches"}
              </span>
            )}
            {pagesToRender.length > 1 && (
              <label className="viewer-page-select-wrap">
                <span className="muted-sm">Jump:</span>
                <select
                  aria-label="Jump to page"
                  value={activeTargetPage ?? pagesToRender[0]?.page_number ?? 1}
                  onChange={(e) => {
                    const pNum = Number(e.target.value);
                    setActiveTargetPage(pNum);
                    pageRefs.current.get(pNum)?.scrollIntoView({
                      behavior: "smooth",
                      block: "start",
                    });
                  }}
                >
                  {pagesToRender.map((p) => (
                    <option key={p.page_number} value={p.page_number}>
                      Page {p.page_number}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
        )}

        <div className={`viewer-body ${showInfo ? "with-info" : ""}`}>
          <div className="viewer-canvas">
            {loading ? (
              <div className="viewer-state">
                <span className="loading-spinner" aria-hidden="true" />
                <span>Loading actual paper document...</span>
              </div>
            ) : error ? (
              <div className="viewer-state viewer-error">
                <strong>Could not display paper document</strong>
                <p>{error}</p>
              </div>
            ) : showingPdfFrame && pdfFrameSrc ? (
              <iframe
                key={pdfFrameSrc}
                className="pdf-frame"
                src={pdfFrameSrc}
                title={meta?.title || "Paper PDF"}
              />
            ) : pagesToRender.length > 0 ? (
              <div className="doc-text-reader">
                {pagesToRender.map((page) => {
                  const structuredBlocks = page.blocks && page.blocks.length > 0 ? page.blocks : null;
                  const paragraphs = structuredBlocks ? [] : formatPageParagraphs(page.text);
                  const legacyPageVisuals = structuredBlocks
                    ? []
                    : (visualAssetsByPage.get(page.page_number) ?? []);
                  const isTarget = activeTargetPage === page.page_number;
                  const pageQuote =
                    activeQuote.trim() && (!activeTargetPage || isTarget) ? activeQuote : "";

                  return (
                    <section
                      key={page.page_number}
                      ref={(el) => {
                        if (el) pageRefs.current.set(page.page_number, el);
                        else pageRefs.current.delete(page.page_number);
                      }}
                      className={`doc-page${isTarget ? " is-target-page" : ""}`}
                    >
                      <div className="doc-page-label">
                        <span>Page {page.page_number}</span>
                        {isTarget && <span className="doc-page-cited-tag">Cited page</span>}
                      </div>
                      <div className="doc-page-body doc-page-paragraphs">
                        {structuredBlocks ? (
                          structuredBlocks.map((blk, bIdx) => {
                            if (
                              (blk.block_type === "figure_image" || blk.block_type === "table_image") &&
                              blk.asset_id
                            ) {
                              const assetMeta = visualAssetsById.get(blk.asset_id);
                              const imageUrl =
                                assetMeta?.image_url ||
                                `/api/papers/${encodeURIComponent(paperId)}/visuals/${encodeURIComponent(blk.asset_id)}`;
                              return (
                                <InlinePaperVisual
                                  key={`blk-${bIdx}-${blk.asset_id}`}
                                  imageUrl={imageUrl}
                                  caption={blk.caption || assetMeta?.caption || ""}
                                  kind={blk.block_type === "table_image" ? "table_image" : (assetMeta?.kind || "embedded_image")}
                                  pageNumber={page.page_number}
                                  accessToken={accessToken}
                                  onZoom={(src, caption, kind, pNum) =>
                                    setZoomedFigure({ src, caption, kind, pageNumber: pNum })
                                  }
                                />
                              );
                            }
                            const textVal = blk.text || "";
                            if (!textVal) return null;
                            const rendered = highlightText(textVal, findQuery, pageQuote, (el) => {
                              if (el) citationMarkRef.current = el;
                            });
                            return (
                              <p key={`blk-${bIdx}`} className="doc-page-paragraph">
                                {rendered.nodes}
                              </p>
                            );
                          })
                        ) : paragraphs.length > 0 || legacyPageVisuals.length > 0 ? (
                          <>
                            {paragraphs.map((para, pIdx) => {
                              const rendered = highlightText(para, findQuery, pageQuote, (el) => {
                                if (el) citationMarkRef.current = el;
                              });
                              return (
                                <p key={pIdx} className="doc-page-paragraph">
                                  {rendered.nodes}
                                </p>
                              );
                            })}
                            {legacyPageVisuals.map((asset) => (
                              <InlinePaperVisual
                                key={asset.asset_id}
                                imageUrl={asset.image_url}
                                caption={asset.caption}
                                kind={asset.kind}
                                pageNumber={asset.page_number}
                                accessToken={accessToken}
                                onZoom={(src, caption, kind, pNum) =>
                                  setZoomedFigure({ src, caption, kind, pageNumber: pNum })
                                }
                              />
                            ))}
                          </>
                        ) : (
                          <p className="muted-sm">(No selectable text extracted on this page)</p>
                        )}
                      </div>
                    </section>
                  );
                })}
              </div>
            ) : (
              <div className="viewer-state">
                <p>No previewable content is available for this paper.</p>
                <button type="button" className="btn primary" onClick={() => void handleDownload()}>
                  Download file
                </button>
              </div>
            )}
          </div>

          {showInfo && (
            <aside
              className="viewer-info-panel"
              aria-label={sidePanelTab === "facts" ? "Related Facts" : "Paper Study Profile"}
            >
              <div className="viewer-panel-tabs" role="tablist" aria-label="Paper details">
                <button
                  type="button"
                  role="tab"
                  aria-selected={sidePanelTab === "facts"}
                  className={sidePanelTab === "facts" ? "viewer-panel-tab active" : "viewer-panel-tab"}
                  onClick={() => setSidePanelTab("facts")}
                >
                  <span>Related Facts</span>
                  {!factsLoading && (
                    <span className="viewer-panel-count">{relatedFacts.length}</span>
                  )}
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={sidePanelTab === "info"}
                  className={sidePanelTab === "info" ? "viewer-panel-tab active" : "viewer-panel-tab"}
                  onClick={() => setSidePanelTab("info")}
                >
                  <span>Study Info</span>
                </button>
              </div>

              {sidePanelTab === "facts" ? (
                <div className="viewer-facts-stack">
                  {factsLoading ? (
                    <div className="viewer-facts-empty">Loading related findings…</div>
                  ) : factsError ? (
                    <div className="viewer-facts-empty error">{factsError}</div>
                  ) : relatedFacts.length === 0 ? (
                    <div className="viewer-facts-empty">
                      No verified findings have been extracted for this paper yet.
                    </div>
                  ) : (
                    relatedFacts.map((fact) => {
                      const ev = viewerEvidenceBadge(fact.evidence_rating);
                      const roleBadge = viewerPaperRoleBadge(fact);
                      const firstPage =
                        fact.paper_id === paperId &&
                        Array.isArray(fact.citation_pages) &&
                        fact.citation_pages.length > 0
                          ? fact.citation_pages[0]
                          : undefined;
                      const canJumpInPaper =
                        fact.paper_id === paperId &&
                        Boolean(firstPage || (fact.evidence_quote && fact.evidence_quote.trim()));

                      return (
                        <article key={fact.fact_id} className="viewer-fact-card">
                          <div className="viewer-fact-badges">
                            <span className="viewer-fact-category">
                              {formatFactDomains(fact)}
                            </span>
                            <span className={`viewer-fact-pill ${ev.tone}`}>{ev.label}</span>
                            {roleBadge && (
                              <span className={`viewer-fact-pill ${roleBadge.tone}`}>
                                {roleBadge.label}
                              </span>
                            )}
                            {fact.challenge_status &&
                              fact.challenge_status !== "unchallenged" && (
                                <span
                                  className={`viewer-fact-pill ${
                                    fact.challenge_status === "robust"
                                      ? "strong"
                                      : fact.challenge_status
                                  }`}
                                >
                                  {fact.challenge_status === "robust"
                                    ? "Stress-tested"
                                    : fact.challenge_status.charAt(0).toUpperCase() +
                                      fact.challenge_status.slice(1)}
                                </span>
                              )}
                          </div>

                          <p className="viewer-fact-claim">{fact.claim_text}</p>

                          {fact.plain_description && (
                            <p className="viewer-fact-desc">{fact.plain_description}</p>
                          )}

                          {fact.key_caveat && (
                            <p className="viewer-fact-caveat">
                              <strong>Keep in mind</strong>
                              {fact.key_caveat}
                            </p>
                          )}

                          <div className="viewer-fact-actions">
                            {canJumpInPaper && (
                              <button
                                type="button"
                                className="viewer-fact-action-btn primary"
                                onClick={() => {
                                  if (firstPage) setActiveTargetPage(firstPage);
                                  if (fact.evidence_quote?.trim()) {
                                    setActiveQuote(fact.evidence_quote.trim());
                                    if (canToggleTextPdf) setPreferTextMode(true);
                                  }
                                }}
                              >
                                {firstPage ? `Jump to p. ${firstPage}` : "Highlight Quote"}
                              </button>
                            )}
                            {onOpenFact && (
                              <button
                                type="button"
                                className="viewer-fact-action-btn"
                                onClick={() => onOpenFact(fact.fact_id)}
                              >
                                Open Fact
                              </button>
                            )}
                            {onAskFact && (
                              <button
                                type="button"
                                className="viewer-fact-action-btn"
                                onClick={() => onAskFact(fact)}
                              >
                                Ask
                              </button>
                            )}
                            {onChallengeFact && (
                              <button
                                type="button"
                                className="viewer-fact-action-btn challenge"
                                onClick={() => onChallengeFact(fact)}
                              >
                                Challenge
                              </button>
                            )}
                          </div>
                        </article>
                      );
                    })
                  )}
                </div>
              ) : meta ? (
                <>
                  <h3>Study Profile</h3>
                  {meta.analysis?.summary && (
                    <div className="viewer-info-section">
                      <div className="viewer-info-label">Plain-English Summary</div>
                      <p>{meta.analysis.summary}</p>
                    </div>
                  )}
                  {meta.analysis?.sample_size && (
                    <div className="viewer-info-section">
                      <div className="viewer-info-label">Participants / Sample</div>
                      <p>{meta.analysis.sample_size}</p>
                    </div>
                  )}
                  {meta.analysis?.main_approach && (
                    <div className="viewer-info-section">
                      <div className="viewer-info-label">Main Approach</div>
                      <p>{meta.analysis.main_approach}</p>
                    </div>
                  )}
                  {meta.analysis?.key_findings && meta.analysis.key_findings.length > 0 && (
                    <div className="viewer-info-section">
                      <div className="viewer-info-label">Key Findings</div>
                      <ul>
                        {meta.analysis.key_findings.map((f, idx) => (
                          <li key={idx}>{f}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {meta.analysis?.limitations && meta.analysis.limitations.length > 0 && (
                    <div className="viewer-info-section">
                      <div className="viewer-info-label warn">Limitations</div>
                      <ul>
                        {meta.analysis.limitations.map((l, idx) => (
                          <li key={idx}>{l}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {visualAssets.length > 0 && (
                    <div className="viewer-info-section">
                      <div className="viewer-info-label">
                        Figures &amp; Tables ({visualAssets.length})
                      </div>
                      <div className="doc-info-visuals">
                        {visualAssets.slice(0, 8).map((asset) => (
                          <InlinePaperVisual
                            key={`info-${asset.asset_id}`}
                            imageUrl={asset.image_url}
                            caption={asset.caption}
                            kind={asset.kind}
                            pageNumber={asset.page_number}
                            accessToken={accessToken}
                            compact
                            onZoom={(src, caption, kind, pNum) =>
                              setZoomedFigure({ src, caption, kind, pageNumber: pNum })
                            }
                          />
                        ))}
                      </div>
                    </div>
                  )}
                  <div className="viewer-info-section">
                    <div className="viewer-info-label">Source</div>
                    <p className="viewer-source-ref">
                      {meta.source_ref.startsWith("http") ? (
                        <a href={meta.source_ref} target="_blank" rel="noopener noreferrer">
                          {meta.source_ref}
                        </a>
                      ) : (
                        meta.source_ref
                      )}
                    </p>
                  </div>
                </>
              ) : (
                <div className="viewer-facts-empty">Loading study profile…</div>
              )}
            </aside>
          )}
        </div>
      </div>

      {zoomedFigure && (
        <div
          className="visual-lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Enlarged figure preview"
          onClick={() => setZoomedFigure(null)}
        >
          <div className="visual-lightbox-content" onClick={(e) => e.stopPropagation()}>
            <div className="visual-lightbox-header">
              <div>
                <strong>{zoomedFigure.kind}</strong>
                <span className="muted-sm"> · Page {zoomedFigure.pageNumber}</span>
              </div>
              <button
                type="button"
                className="text-toggle-btn"
                onClick={() => setZoomedFigure(null)}
              >
                Close
              </button>
            </div>
            <img
              src={zoomedFigure.src}
              alt={zoomedFigure.caption || "Enlarged figure"}
              className="visual-lightbox-img"
            />
            {zoomedFigure.caption && (
              <p className="visual-lightbox-caption">{zoomedFigure.caption}</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

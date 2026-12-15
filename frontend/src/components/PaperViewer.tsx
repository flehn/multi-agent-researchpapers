import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  PaperDocumentView,
  PaperMetadata,
  fetchPaperFileBlob,
  getPaperDocument,
} from "../lib/api";

interface PaperViewerProps {
  paperId: string;
  initialPaper?: PaperMetadata | null;
  accessToken: string | null;
  initialSearchQuery?: string;
  initialPage?: number;
  onClose: () => void;
  onAskAboutPaper?: (paperId: string) => void;
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function highlightText(text: string, query: string): { nodes: ReactNode; matchCount: number } {
  const cleaned = query.trim();
  if (!cleaned) return { nodes: text, matchCount: 0 };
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
  return { nodes, matchCount: count };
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
  initialSearchQuery = "",
  initialPage,
  onClose,
  onAskAboutPaper,
}: PaperViewerProps) {
  const [doc, setDoc] = useState<PaperDocumentView | null>(null);
  const [fileUrl, setFileUrl] = useState<string | null>(null);
  const [rawTextFallback, setRawTextFallback] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [showInfo, setShowInfo] = useState(false);
  const [findQuery, setFindQuery] = useState(initialSearchQuery);
  const [activeTargetPage, setActiveTargetPage] = useState<number | undefined>(
    initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined
  );
  const [preferTextMode, setPreferTextMode] = useState<boolean>(
    () => typeof window !== "undefined" && window.innerWidth <= 768
  );
  const pageRefs = useRef<Map<number, HTMLElement>>(new Map());

  useEffect(() => {
    setActiveTargetPage(initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined);
  }, [initialPage, paperId]);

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
        } else if (!docData.full_text && docData.has_raw_file) {
          const { blob } = await fetchPaperFileBlob(paperId, accessToken);
          if (!active) return;
          const text = await blob.text();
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

  const pagesToRender = useMemo(() => {
    if (!doc) return [];
    if (doc.pages.length > 0) return doc.pages;
    const text = doc.full_text || rawTextFallback || "";
    if (!text) return [];
    return [{ page_number: 1, text }];
  }, [doc, rawTextFallback]);

  const canToggleTextPdf = isPdf && Boolean(fileUrl) && pagesToRender.length > 0;
  const showingPdfFrame = isPdf && Boolean(fileUrl) && !(canToggleTextPdf && preferTextMode);
  const pdfFrameSrc = useMemo(
    () => (fileUrl ? appendPdfPageHash(fileUrl, activeTargetPage) : null),
    [fileUrl, activeTargetPage]
  );

  // Scroll to target page in parsed-text reader once loaded or when switching modes
  useEffect(() => {
    if (loading || showingPdfFrame || !activeTargetPage || pagesToRender.length === 0) return;
    const el = pageRefs.current.get(activeTargetPage);
    if (!el) return;
    const timer = window.setTimeout(() => {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 60);
    return () => window.clearTimeout(timer);
  }, [loading, showingPdfFrame, activeTargetPage, pagesToRender.length]);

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
                    : "Switch to searchable text reader (recommended on mobile)"
                }
              >
                {preferTextMode ? "PDF View" : "Text Reader"}
              </button>
            )}
            <button
              type="button"
              className={showInfo ? "btn primary" : "btn secondary"}
              onClick={() => setShowInfo((v) => !v)}
            >
              {showInfo ? "Hide Info" : "Study Info"}
            </button>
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
                  const paragraphs = formatPageParagraphs(page.text);
                  const isTarget = activeTargetPage === page.page_number;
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
                        {paragraphs.length > 0 ? (
                          paragraphs.map((para, pIdx) => (
                            <p key={pIdx} className="doc-page-paragraph">
                              {highlightText(para, findQuery).nodes}
                            </p>
                          ))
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

          {showInfo && meta && (
            <aside className="viewer-info-panel" aria-label="Paper Study Profile">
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
            </aside>
          )}
        </div>
      </div>
    </div>
  );
}

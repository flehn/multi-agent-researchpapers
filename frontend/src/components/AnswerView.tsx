import {
  EvidenceLevel,
  StructuredAnswer,
  VisualEvidence,
} from "../lib/api";
import { InlineMarkdown, MarkdownText } from "./MarkdownText";
import { VisualGallery } from "./VisualGallery";

interface AnswerViewProps {
  answer: StructuredAnswer;
  visuals?: VisualEvidence[];
  accessToken?: string | null;
  traceCount?: number;
  modelId?: string;
  onOpenPaper?: (paperId: string, paperTitle: string, initialPage?: number, initialQuote?: string) => void;
}

const INLINE_VISUAL_RE =
  /!\[[^\]]*\]\((?:paper-visual:\/\/([A-Za-z0-9_-]+)\/([A-Za-z0-9_.-]+)|\/api\/papers\/([A-Za-z0-9_-]+)\/visuals\/([A-Za-z0-9_.-]+))\)/g;

function extractInlineVisualKeys(markdown: string): Set<string> {
  const keys = new Set<string>();
  if (!markdown) return keys;
  let match: RegExpExecArray | null = INLINE_VISUAL_RE.exec(markdown);
  while (match !== null) {
    const pid = (match[1] || match[3] || "").trim();
    const aid = (match[2] || match[4] || "").trim();
    if (pid && aid) keys.add(`${pid}:${aid}`);
    match = INLINE_VISUAL_RE.exec(markdown);
  }
  INLINE_VISUAL_RE.lastIndex = 0;
  return keys;
}

function parseCitationPageNumber(cite: string): number | undefined {
  const match = cite.match(/\d+/);
  if (!match) return undefined;
  const num = parseInt(match[0], 10);
  return Number.isFinite(num) && num > 0 ? num : undefined;
}

interface ConfidenceMeta {
  label: string;
  segments: number;
  tone: "strong" | "moderate" | "preliminary" | "mixed" | "insufficient";
}

const CONFIDENCE_META: Record<EvidenceLevel, ConfidenceMeta> = {
  strong: { label: "Strong Evidence", segments: 4, tone: "strong" },
  moderate: { label: "Moderate Evidence", segments: 3, tone: "moderate" },
  preliminary: { label: "Low Evidence", segments: 1, tone: "preliminary" },
  mixed: { label: "Mixed Evidence", segments: 2, tone: "mixed" },
  insufficient: { label: "Not Covered in Library", segments: 0, tone: "insufficient" },
};

function collectCaveats(answer: StructuredAnswer): string[] {
  const seen = new Set<string>();
  const items: string[] = [];

  const push = (raw: string) => {
    const cleaned = raw.trim();
    if (!cleaned) return;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    items.push(cleaned);
  };

  for (const caveat of answer.caveats ?? []) {
    push(caveat);
  }

  // Backward compatibility for historical chats saved before top-level caveats existed.
  if (items.length === 0) {
    for (const paper of answer.paper_evaluations ?? []) {
      for (const lim of paper.limitations ?? []) {
        push(lim);
      }
    }
  }

  return items;
}

export function AnswerView({
  answer,
  visuals,
  accessToken,
  traceCount,
  modelId,
  onOpenPaper,
}: AnswerViewProps) {
  const confidence = CONFIDENCE_META[answer.confidence_level] ?? CONFIDENCE_META.moderate;
  const caveats = collectCaveats(answer);
  const terms = (answer.glossary ?? []).filter((g) => g.term?.trim() && g.plain_meaning?.trim());
  const papers = (answer.paper_evaluations ?? []).filter((p) => p.paper_title?.trim());

  // Surface curated paper visuals and generated charts/images; avoid duplicating figures
  // already rendered natively inline inside short_answer.
  const allVisuals = visuals && visuals.length > 0 ? visuals : (answer.visuals ?? []);
  const inlineKeys = extractInlineVisualKeys(answer.short_answer);
  const galleryVisuals = allVisuals.filter((v) => {
    if (v.paper_id && v.asset_id && inlineKeys.has(`${v.paper_id}:${v.asset_id}`)) {
      return false;
    }
    return true;
  });

  return (
    <div className="answer-card answer-card-compact">
      {/* 1. Evidence Strength + Plain-English Summary (with native inline visuals) */}
      <section className="answer-hero">
        <div className="answer-hero-top">
          <span className="answer-kicker">Summary</span>
          <div className={`confidence-badge ${confidence.tone}`}>
            <span className="confidence-bars" aria-hidden="true">
              {[1, 2, 3, 4].map((seg) => (
                <span
                  key={seg}
                  className={seg <= confidence.segments ? "conf-bar filled" : "conf-bar"}
                />
              ))}
            </span>
            <span>{confidence.label}</span>
          </div>
        </div>

        <MarkdownText
          content={answer.short_answer}
          className="answer-summary-body"
          visuals={allVisuals}
          accessToken={accessToken}
          onOpenPaper={onOpenPaper}
        />

        {answer.confidence_summary && (
          <div className={`confidence-note ${confidence.tone}`}>
            <strong>Evidence check:</strong> <InlineMarkdown text={answer.confidence_summary} />
          </div>
        )}
      </section>

      {/* 2. Special Terms Explained */}
      {terms.length > 0 && (
        <section className="answer-section">
          <div className="section-label">Special Terms Explained</div>
          <dl className="answer-terms-list">
            {terms.map((g, idx) => (
              <div key={`${g.term}-${idx}`} className="answer-term-row">
                <dt className="answer-term-name">{g.term}</dt>
                <dd className="answer-term-meaning">
                  <InlineMarkdown text={g.plain_meaning} />
                </dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      {/* 3. Caveats & Limitations */}
      {caveats.length > 0 && (
        <section className="answer-section answer-caveats-section">
          <div className="section-label">Caveats &amp; Limitations</div>
          <ul className="answer-caveats-list">
            {caveats.map((item, idx) => (
              <li key={idx}>
                <InlineMarkdown text={item} />
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* 4. Curated Paper Figures, Tables & Generated Charts not already inline */}
      {galleryVisuals.length > 0 && (
        <VisualGallery
          visuals={galleryVisuals}
          accessToken={accessToken}
          onOpenPaper={onOpenPaper}
        />
      )}

      {/* 5. Compact Verified Source Links */}
      {papers.length > 0 && (
        <section className="answer-section answer-sources-section">
          <div className="section-label">Sources</div>
          <div className="answer-sources-row">
            {papers.map((paper, idx) => {
              const firstPage =
                paper.citation_pages && paper.citation_pages.length > 0
                  ? parseCitationPageNumber(paper.citation_pages[0])
                  : undefined;
              const quoteHint = paper.citation_quote?.trim() || "";
              return (
                <div
                  key={`${paper.paper_id || paper.paper_title}-${idx}`}
                  className="answer-source-item"
                >
                  {onOpenPaper && paper.paper_id ? (
                    <button
                      type="button"
                      className="answer-source-chip"
                      onClick={() =>
                        onOpenPaper(paper.paper_id, paper.paper_title, firstPage, quoteHint)
                      }
                      title={
                        quoteHint
                          ? `Open "${paper.paper_title}" and highlight cited sentence`
                          : `Open "${paper.paper_title}"`
                      }
                    >
                      <span className="answer-source-title">{paper.paper_title}</span>
                      {paper.citation_pages && paper.citation_pages.length > 0 && (
                        <span className="answer-source-pages">
                          {paper.citation_pages.join(", ")}
                        </span>
                      )}
                    </button>
                  ) : (
                    <span className="answer-source-chip static">
                      <span className="answer-source-title">{paper.paper_title}</span>
                      {paper.citation_pages && paper.citation_pages.length > 0 && (
                        <span className="answer-source-pages">
                          {paper.citation_pages.join(", ")}
                        </span>
                      )}
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* 6. Minimal Metadata Footer */}
      {(typeof traceCount === "number" || modelId) && (
        <footer className="answer-footer">
          <div className="answer-footer-meta">
            {typeof traceCount === "number" && <span>{traceCount} steps</span>}
            {modelId && (
              <>
                {typeof traceCount === "number" && <span className="dot-sep">·</span>}
                <span>{modelId}</span>
              </>
            )}
          </div>
        </footer>
      )}
    </div>
  );
}

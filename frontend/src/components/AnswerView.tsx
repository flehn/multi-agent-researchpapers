import { useId, useState } from "react";
import {
  CausalStrength,
  ClaimStance,
  EvidenceLevel,
  PaperEvidenceEvaluation,
  SampleAdequacy,
  StructuredAnswer,
  VisualEvidence,
} from "../lib/api";
import { InlineMarkdown, MarkdownText } from "./MarkdownText";
import { VisualGallery } from "./VisualGallery";

interface AnswerViewProps {
  answer: StructuredAnswer;
  visuals?: VisualEvidence[];
  accessToken?: string | null;
  fallbackText?: string;
  traceCount?: number;
  modelId?: string;
  onFollowUp?: (question: string) => void;
  onOpenPaper?: (paperId: string, paperTitle: string, initialPage?: number) => void;
  disabled?: boolean;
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
  preliminary: { label: "Early / Preliminary", segments: 2, tone: "preliminary" },
  mixed: { label: "Mixed Evidence", segments: 2, tone: "mixed" },
  insufficient: { label: "Not Covered in Library", segments: 0, tone: "insufficient" },
};

const STANCE_META: Record<ClaimStance, { label: string; tone: string }> = {
  supports: { label: "Supports answer", tone: "supports" },
  partially_supports: { label: "Partially supports", tone: "partial" },
  contradicts: { label: "Challenges / contradicts", tone: "contradicts" },
  contextual: { label: "Background context", tone: "contextual" },
};

const DESIGN_META: Record<
  CausalStrength,
  { defaultLabel: string; rung: 1 | 2 | 3 | 4; rungName: string }
> = {
  meta_analysis: {
    defaultLabel: "Meta-Analysis / Systematic Review",
    rung: 4,
    rungName: "Highest tier (combines many studies)",
  },
  causal_experiment: {
    defaultLabel: "Causal Experiment (Controlled)",
    rung: 4,
    rungName: "Causal tier (controlled experiment)",
  },
  quasi_experimental: {
    defaultLabel: "Quasi-Experimental Study",
    rung: 3,
    rungName: "Quasi-causal tier",
  },
  benchmark_simulation: {
    defaultLabel: "Empirical Benchmark / Simulation",
    rung: 3,
    rungName: "Controlled benchmark tier",
  },
  correlational: {
    defaultLabel: "Correlational / Observational Study",
    rung: 2,
    rungName: "Correlational tier (shows links only)",
  },
  qualitative_case_study: {
    defaultLabel: "Case Study / Qualitative",
    rung: 1,
    rungName: "Exploratory tier",
  },
  theoretical_review: {
    defaultLabel: "Theoretical / Narrative Review",
    rung: 1,
    rungName: "Conceptual tier (no new data)",
  },
};

const SAMPLE_META: Record<SampleAdequacy, { label: string; tone: string }> = {
  large: { label: "Well-powered sample", tone: "good" },
  moderate: { label: "Moderate sample", tone: "mid" },
  small: { label: "Small / limited sample", tone: "warn" },
  not_applicable: { label: "Sample N/A", tone: "neutral" },
};

function ratingTone(score: number): "high" | "mid" | "low" {
  if (score >= 4) return "high";
  if (score === 3) return "mid";
  return "low";
}

function defaultRatingLabel(score: number): string {
  if (score >= 5) return "Very Strong Rigor";
  if (score === 4) return "Strong Rigor";
  if (score === 3) return "Moderate Rigor";
  if (score === 2) return "Weak / Preliminary";
  return "Very Limited";
}

function ScoreMeter({ score, compact = false }: { score: number; compact?: boolean }) {
  const clamped = Math.max(1, Math.min(5, Math.round(score)));
  const tone = ratingTone(clamped);
  return (
    <div
      className={`score-meter ${tone} ${compact ? "compact" : ""}`}
      aria-label={`Evidence rigor ${clamped} out of 5`}
    >
      <div className="score-bars" aria-hidden="true">
        {[1, 2, 3, 4, 5].map((n) => (
          <span key={n} className={n <= clamped ? "score-bar filled" : "score-bar"} />
        ))}
      </div>
      <span className="score-num">{clamped}/5</span>
    </div>
  );
}

function EvidenceLadder({ rung, label }: { rung: 1 | 2 | 3 | 4; label: string }) {
  const tiers = ["Theory / Case", "Correlational", "Quasi / Bench", "Causal / Meta"];
  return (
    <div className="evidence-ladder" title={label}>
      <div className="ladder-track" aria-hidden="true">
        {[1, 2, 3, 4].map((step) => (
          <span
            key={step}
            className={`ladder-seg ${step <= rung ? `active tier-${rung}` : ""}`}
          />
        ))}
      </div>
      <div className="ladder-caption">
        <span>{tiers[rung - 1]}</span>
        <span className="ladder-step-num">Tier {rung}/4</span>
      </div>
    </div>
  );
}

function PaperEvaluationCard({
  paper,
  index,
  idPrefix,
  expanded,
  onToggle,
  onOpenPaper,
}: {
  paper: PaperEvidenceEvaluation;
  index: number;
  idPrefix: string;
  expanded: boolean;
  onToggle: () => void;
  onOpenPaper?: (paperId: string, paperTitle: string, initialPage?: number) => void;
}) {
  const designInfo = DESIGN_META[paper.study_design] ?? DESIGN_META.correlational;
  const stanceInfo = STANCE_META[paper.relevance_stance] ?? STANCE_META.supports;
  const sampleInfo = SAMPLE_META[paper.sample_adequacy] ?? SAMPLE_META.moderate;
  const designLabel = paper.study_design_label || designInfo.defaultLabel;
  const ratingLabel = paper.evidence_rating_label || defaultRatingLabel(paper.evidence_rating);

  return (
    <article
      className={`eval-card ${expanded ? "expanded" : "collapsed"}`}
      id={`paper-eval-${idPrefix}-${index}`}
    >
      <button
        type="button"
        className="eval-card-header"
        onClick={onToggle}
        aria-expanded={expanded}
      >
        <div className="eval-title-col">
          <div className="eval-badges-row">
            <span className={`stance-pill ${stanceInfo.tone}`}>{stanceInfo.label}</span>
            <span className={`causal-chip ${paper.proves_causation ? "causal" : "non-causal"}`}>
              {paper.proves_causation ? (
                <>
                  <svg viewBox="0 0 16 16" width="12" height="12" fill="none" aria-hidden="true">
                    <path
                      d="M3.5 8.5L6.5 11.5L12.5 4.5"
                      stroke="currentColor"
                      strokeWidth="1.8"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                  Tests Cause &amp; Effect
                </>
              ) : (
                <>
                  <svg viewBox="0 0 16 16" width="12" height="12" fill="none" aria-hidden="true">
                    <path
                      d="M8 5V8.5M8 11.2H8.01M2.5 13H13.5L8 2.5L2.5 13Z"
                      stroke="currentColor"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                  Link Only (Not Causal Proof)
                </>
              )}
            </span>
          </div>
          <h4 className="eval-paper-title">{paper.paper_title}</h4>
          <div className="eval-subline">
            {paper.authors_or_year && <span>{paper.authors_or_year}</span>}
            {paper.sample_size && (
              <>
                {paper.authors_or_year && <span className="dot-sep">·</span>}
                <span>Sample: {paper.sample_size}</span>
              </>
            )}
          </div>
        </div>

        <div className="eval-score-col">
          <ScoreMeter score={paper.evidence_rating} />
          <span className="eval-score-label">{ratingLabel}</span>
          <span className="eval-chevron" aria-hidden="true">
            {expanded ? "Hide details" : "Inspect study"}
          </span>
        </div>
      </button>

      {expanded && (
        <div className="eval-card-body">
          <div className="rigor-matrix">
            <div className="rigor-cell">
              <div className="rigor-cell-kicker">Study Design</div>
              <div className="rigor-cell-value">{designLabel}</div>
              <EvidenceLadder rung={designInfo.rung} label={designInfo.rungName} />
            </div>

            <div className="rigor-cell">
              <div className="rigor-cell-kicker">Participants &amp; Sample Size</div>
              <div className="rigor-cell-value">{paper.sample_size || "Not explicitly stated"}</div>
              <div className={`sample-status ${sampleInfo.tone}`}>
                <span className="sample-dot" aria-hidden="true" />
                {sampleInfo.label}
              </div>
              {paper.sample_adequacy_note && (
                <p className="rigor-cell-note">
                  <InlineMarkdown text={paper.sample_adequacy_note} />
                </p>
              )}
            </div>

            <div className="rigor-cell">
              <div className="rigor-cell-kicker">Why This Rating</div>
              <p className="rigor-cell-note strong-note">
                <InlineMarkdown
                  text={
                    paper.rating_rationale ||
                    "Rated based on study design strength, sample adequacy, and relevance to your question."
                  }
                />
              </p>
            </div>
          </div>

          {paper.main_approach && (
            <div className="eval-block">
              <h5 className="eval-block-heading">
                <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
                  <path
                    d="M2.5 3.5H6.5C7.6 3.5 8.5 4.4 8.5 5.5V13C8.5 12.2 7.8 11.5 7 11.5H2.5V3.5Z"
                    stroke="currentColor"
                    strokeWidth="1.4"
                    strokeLinejoin="round"
                  />
                  <path
                    d="M13.5 3.5H9.5C8.4 3.5 7.5 4.4 7.5 5.5V13C7.5 12.2 8.2 11.5 9 11.5H13.5V3.5Z"
                    stroke="currentColor"
                    strokeWidth="1.4"
                    strokeLinejoin="round"
                  />
                </svg>
                Main Approach — How They Studied It
              </h5>
              <p className="eval-approach-text">
                <InlineMarkdown text={paper.main_approach} />
              </p>
            </div>
          )}

          <div className="eval-split-grid">
            {paper.main_findings.length > 0 && (
              <div className="eval-block findings-block">
                <h5 className="eval-block-heading">
                  <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
                    <circle cx="8" cy="8" r="6" stroke="currentColor" strokeWidth="1.4" />
                    <path
                      d="M5.5 8.2L7.2 9.9L10.7 6.3"
                      stroke="currentColor"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                  Main Findings
                </h5>
                <ul className="eval-list findings-list">
                  {paper.main_findings.map((finding, idx) => (
                    <li key={idx}>
                      <InlineMarkdown text={finding} />
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {paper.limitations.length > 0 && (
              <div className="eval-block limitations-block">
                <h5 className="eval-block-heading">
                  <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
                    <path
                      d="M8 5.2V8.6M8 11.1H8.01M2.3 13H13.7L8 2.4L2.3 13Z"
                      stroke="currentColor"
                      strokeWidth="1.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                  Limitations &amp; Caveats
                </h5>
                <ul className="eval-list limitations-list">
                  {paper.limitations.map((lim, idx) => (
                    <li key={idx}>
                      <InlineMarkdown text={lim} />
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {(paper.citation_pages.length > 0 || onOpenPaper) && (
            <div className="eval-card-footer-row">
              <div className="citation-row">
                {paper.citation_pages.length > 0 && (
                  <>
                    <span className="citation-label">Referenced in paper:</span>
                    {paper.citation_pages.map((cite, idx) => {
                      const pageNum = parseCitationPageNumber(cite);
                      return onOpenPaper ? (
                        <button
                          key={idx}
                          type="button"
                          className="citation-chip citation-chip-btn"
                          title={
                            pageNum
                              ? `Open "${paper.paper_title}" at page ${pageNum}`
                              : `Open "${paper.paper_title}"`
                          }
                          onClick={() => onOpenPaper(paper.paper_id, paper.paper_title, pageNum)}
                        >
                          {cite}
                        </button>
                      ) : (
                        <span key={idx} className="citation-chip">
                          {cite}
                        </span>
                      );
                    })}
                  </>
                )}
              </div>
              {onOpenPaper && (
                <button
                  type="button"
                  className="open-paper-inline-btn"
                  onClick={() => {
                    const firstPage =
                      paper.citation_pages.length > 0
                        ? parseCitationPageNumber(paper.citation_pages[0])
                        : undefined;
                    onOpenPaper(paper.paper_id, paper.paper_title, firstPage);
                  }}
                >
                  <svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true">
                    <path
                      d="M3 2.5H9.5L13 6V13.5H3V2.5Z"
                      stroke="currentColor"
                      strokeWidth="1.4"
                      strokeLinejoin="round"
                    />
                    <path d="M9 2.5V6.5H13" stroke="currentColor" strokeWidth="1.4" />
                  </svg>
                  Read Original Paper
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </article>
  );
}

export function AnswerView({
  answer,
  visuals,
  accessToken,
  fallbackText,
  traceCount,
  modelId,
  onFollowUp,
  onOpenPaper,
  disabled = false,
}: AnswerViewProps) {
  const uid = useId();
  const confidence = CONFIDENCE_META[answer.confidence_level] ?? CONFIDENCE_META.moderate;
  const resolvedVisuals = visuals && visuals.length > 0 ? visuals : (answer.visuals ?? []);
  const [selectedGlossaryIdx, setSelectedGlossaryIdx] = useState<number>(0);
  const [showAllGlossary, setShowAllGlossary] = useState<boolean>(answer.glossary.length <= 3);
  const [expandedPapers, setExpandedPapers] = useState<Record<number, boolean>>(() => {
    const initial: Record<number, boolean> = {};
    answer.paper_evaluations.forEach((_, idx) => {
      initial[idx] = idx < 2;
    });
    return initial;
  });
  const [showRawText, setShowRawText] = useState(false);

  const paperCount = answer.paper_evaluations.length;
  const causalCount = answer.paper_evaluations.filter((p) => p.proves_causation).length;
  const avgRating =
    paperCount > 0
      ? (
          answer.paper_evaluations.reduce((sum, p) => sum + p.evidence_rating, 0) / paperCount
        ).toFixed(1)
      : null;

  function togglePaper(idx: number) {
    setExpandedPapers((prev) => ({ ...prev, [idx]: !prev[idx] }));
  }

  function focusPaper(idx: number) {
    setExpandedPapers((prev) => ({ ...prev, [idx]: true }));
    const el = document.getElementById(`paper-eval-${uid}-${idx}`);
    el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <div className="answer-card">
      {/* 1. Plain-English Bottom Line + Overall Evidence Strength */}
      <section className="answer-hero">
        <div className="answer-hero-top">
          <span className="answer-kicker">Plain-English Answer</span>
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

        <p className="short-answer-text">
          <InlineMarkdown text={answer.short_answer} />
        </p>

        {answer.confidence_summary && (
          <div className={`confidence-note ${confidence.tone}`}>
            <strong>Evidence check:</strong> <InlineMarkdown text={answer.confidence_summary} />
          </div>
        )}
      </section>

      {/* 2. Quick-Scan Key Takeaways */}
      {answer.key_takeaways.length > 0 && (
        <section className="answer-section">
          <div className="section-label">Key Takeaways</div>
          <div className="takeaways-grid">
            {answer.key_takeaways.map((item, idx) => (
              <div key={idx} className="takeaway-item">
                <span className="takeaway-num">{idx + 1}</span>
                <p>
                  <InlineMarkdown text={item} />
                </p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* 3. Step-by-Step Simple Explanation + Everyday Analogy */}
      {(answer.simple_explanation.length > 0 || answer.everyday_analogy) && (
        <section className="answer-section">
          <div className="section-label">How It Works (No Prior Knowledge Needed)</div>

          {answer.simple_explanation.length > 0 && (
            <ol className="steps-timeline">
              {answer.simple_explanation.map((step, idx) => (
                <li key={idx} className="step-item">
                  <div className="step-marker" aria-hidden="true">
                    {idx + 1}
                  </div>
                  <div className="step-content">
                    <h4 className="step-title">
                      <InlineMarkdown text={step.title} />
                    </h4>
                    <p className="step-body">
                      <InlineMarkdown text={step.explanation} />
                    </p>
                  </div>
                </li>
              ))}
            </ol>
          )}

          {answer.everyday_analogy && (
            <div className="analogy-callout">
              <div className="analogy-icon" aria-hidden="true">
                <svg viewBox="0 0 20 20" width="18" height="18" fill="none">
                  <path
                    d="M10 2.5C6.96 2.5 4.5 4.96 4.5 8C4.5 9.95 5.51 11.66 7.04 12.64C7.35 12.84 7.5 13.19 7.5 13.56V14.25C7.5 14.94 8.06 15.5 8.75 15.5H11.25C11.94 15.5 12.5 14.94 12.5 14.25V13.56C12.5 13.19 12.65 12.84 12.96 12.64C14.49 11.66 15.5 9.95 15.5 8C15.5 4.96 13.04 2.5 10 2.5Z"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinejoin="round"
                  />
                  <path
                    d="M8.25 17.5H11.75"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                  />
                </svg>
              </div>
              <div>
                <div className="analogy-label">Think of it like this</div>
                <p className="analogy-text">
                  <InlineMarkdown text={answer.everyday_analogy} />
                </p>
              </div>
            </div>
          )}
        </section>
      )}

      {/* 4. Interactive Plain-English Glossary */}
      {answer.glossary.length > 0 && (
        <section className="answer-section">
          <div className="section-head-row">
            <div className="section-label">Plain-English Terms Explained</div>
            {answer.glossary.length > 1 && (
              <button
                type="button"
                className="text-toggle-btn"
                onClick={() => setShowAllGlossary((v) => !v)}
              >
                {showAllGlossary ? "Compact view" : `Show all (${answer.glossary.length})`}
              </button>
            )}
          </div>

          {showAllGlossary ? (
            <div className="glossary-grid">
              {answer.glossary.map((g, idx) => (
                <div key={idx} className="glossary-def-item">
                  <span className="glossary-term-name">{g.term}</span>
                  <p className="glossary-term-meaning">
                    <InlineMarkdown text={g.plain_meaning} />
                  </p>
                </div>
              ))}
            </div>
          ) : (
            <div className="glossary-interactive">
              <div className="glossary-pills" role="tablist" aria-label="Technical terms">
                {answer.glossary.map((g, idx) => (
                  <button
                    key={idx}
                    type="button"
                    role="tab"
                    aria-selected={selectedGlossaryIdx === idx}
                    className={
                      selectedGlossaryIdx === idx ? "glossary-pill active" : "glossary-pill"
                    }
                    onClick={() => setSelectedGlossaryIdx(idx)}
                  >
                    {g.term}
                  </button>
                ))}
              </div>
              {answer.glossary[selectedGlossaryIdx] && (
                <div className="glossary-active-def" role="tabpanel">
                  <strong>{answer.glossary[selectedGlossaryIdx].term}:</strong>{" "}
                  <InlineMarkdown text={answer.glossary[selectedGlossaryIdx].plain_meaning} />
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* 4.5. Returned Paper Figures, Graphs & Sandbox Plots */}
      {resolvedVisuals.length > 0 && (
        <VisualGallery
          visuals={resolvedVisuals}
          accessToken={accessToken}
          onOpenPaper={onOpenPaper}
        />
      )}

      {/* 5. Scientific Evidence & Study-Quality Rating Section */}
      {paperCount > 0 && (
        <section className="answer-section evidence-section">
          <div className="evidence-header">
            <div>
              <div className="section-label">How Well Did the Papers Study This?</div>
              <p className="evidence-subtitle">
                Each backing paper rated by study design (causal vs. correlational), sample size,
                approach, findings, and limitations.
              </p>
            </div>
            <div className="evidence-summary-pills">
              <span className="summary-stat">
                {paperCount} {paperCount === 1 ? "paper" : "papers"}
              </span>
              <span className="summary-stat">
                {causalCount} causal · {paperCount - causalCount} non-causal
              </span>
              {avgRating && <span className="summary-stat">Avg rigor {avgRating}/5</span>}
            </div>
          </div>

          {paperCount >= 2 && (
            <div className="comparison-strip" role="region" aria-label="Paper evidence comparison">
              <table className="comparison-table">
                <thead>
                  <tr>
                    <th>Paper</th>
                    <th>Rigor</th>
                    <th>Cause vs. Link</th>
                    <th>Sample</th>
                    <th>Stance</th>
                  </tr>
                </thead>
                <tbody>
                  {answer.paper_evaluations.map((paper, idx) => {
                    const stanceInfo = STANCE_META[paper.relevance_stance] ?? STANCE_META.supports;
                    const sampleInfo = SAMPLE_META[paper.sample_adequacy] ?? SAMPLE_META.moderate;
                    return (
                      <tr key={idx} onClick={() => focusPaper(idx)}>
                        <td className="cmp-title-cell">
                          <span className="cmp-title">{paper.paper_title}</span>
                          {paper.authors_or_year && (
                            <span className="cmp-authors">{paper.authors_or_year}</span>
                          )}
                        </td>
                        <td>
                          <ScoreMeter score={paper.evidence_rating} compact />
                        </td>
                        <td>
                          <span
                            className={`causal-chip compact ${
                              paper.proves_causation ? "causal" : "non-causal"
                            }`}
                          >
                            {paper.proves_causation ? "Causal" : "Link only"}
                          </span>
                        </td>
                        <td>
                          <span className={`sample-inline ${sampleInfo.tone}`}>
                            <span className="sample-dot" aria-hidden="true" />
                            {paper.sample_size || sampleInfo.label}
                          </span>
                        </td>
                        <td>
                          <span className={`stance-pill compact ${stanceInfo.tone}`}>
                            {stanceInfo.label}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          <div className="eval-list-wrap">
            {answer.paper_evaluations.map((paper, idx) => (
              <PaperEvaluationCard
                key={`${paper.paper_id || paper.paper_title}-${idx}`}
                paper={paper}
                index={idx}
                idPrefix={uid}
                expanded={Boolean(expandedPapers[idx])}
                onToggle={() => togglePaper(idx)}
                onOpenPaper={onOpenPaper}
              />
            ))}
          </div>
        </section>
      )}

      {/* 6. Clickable Follow-Up Questions */}
      {answer.follow_up_questions.length > 0 && onFollowUp && (
        <section className="answer-section followup-section">
          <div className="section-label">Explore Further</div>
          <div className="followup-chips">
            {answer.follow_up_questions.map((q, idx) => (
              <button
                key={idx}
                type="button"
                className="followup-chip"
                disabled={disabled}
                onClick={() => onFollowUp(q)}
              >
                <span>{q}</span>
                <svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true">
                  <path
                    d="M3.5 8H12.5M9 4.5L12.5 8L9 11.5"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>
            ))}
          </div>
        </section>
      )}

      {/* 7. Subtle Footer Metadata */}
      <footer className="answer-footer">
        <div className="answer-footer-meta">
          {typeof traceCount === "number" && <span>{traceCount} agent steps</span>}
          {modelId && (
            <>
              {typeof traceCount === "number" && <span className="dot-sep">·</span>}
              <span>{modelId}</span>
            </>
          )}
        </div>
        {fallbackText && (
          <button
            type="button"
            className="text-toggle-btn"
            onClick={() => setShowRawText((v) => !v)}
          >
            {showRawText ? "Hide plain summary" : "Plain summary"}
          </button>
        )}
      </footer>

      {showRawText && fallbackText && (
        <MarkdownText content={fallbackText} className="raw-summary-box" />
      )}
    </div>
  );
}

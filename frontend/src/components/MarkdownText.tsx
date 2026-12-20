import katex from "katex";
import { Fragment, ReactNode, useEffect, useState } from "react";
import { VisualEvidence, fetchVisualAssetBlobUrl } from "../lib/api";

type TableAlign = "left" | "center" | "right" | undefined;

const PAPER_VISUAL_LINE_RE =
  /^\s*!\[([^\]]*)\]\((?:paper-visual:\/\/([A-Za-z0-9_-]+)\/([A-Za-z0-9_.-]+)|\/api\/papers\/([A-Za-z0-9_-]+)\/visuals\/([A-Za-z0-9_.-]+))\)\s*$/;

function ChatInlineVisual({
  paperId,
  assetId,
  altCaption,
  matchedVisual,
  accessToken,
  onOpenPaper,
  onZoom,
}: {
  paperId: string;
  assetId: string;
  altCaption: string;
  matchedVisual?: VisualEvidence;
  accessToken?: string | null;
  onOpenPaper?: (paperId: string, paperTitle: string, initialPage?: number, initialQuote?: string) => void;
  onZoom: (src: string, caption: string, title: string, page?: number) => void;
}) {
  const imageUrl =
    matchedVisual?.image_url ||
    `/api/papers/${encodeURIComponent(paperId)}/visuals/${encodeURIComponent(assetId)}`;
  const [src, setSrc] = useState<string | null>(matchedVisual?.image_data_url || null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (matchedVisual?.image_data_url) {
      setSrc(matchedVisual.image_data_url);
      setFailed(false);
      return;
    }
    let active = true;
    let objectUrl: string | null = null;
    fetchVisualAssetBlobUrl(imageUrl, accessToken ?? null)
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
  }, [imageUrl, matchedVisual?.image_data_url, accessToken]);

  if (failed) return null;

  const caption = altCaption || matchedVisual?.caption || "";
  const pageNum = matchedVisual?.page_number && matchedVisual.page_number > 0 ? matchedVisual.page_number : undefined;
  const kind = matchedVisual?.kind || "embedded_image";
  const badgeLabel =
    kind === "table_image" ? "Table" : kind === "figure_page" ? "Chart / Diagram" : "Figure";
  const paperTitle = matchedVisual?.paper_title || "Source paper";

  return (
    <figure className="chat-inline-visual">
      {!src ? (
        <div className="doc-inline-figure-loading">Loading {badgeLabel.toLowerCase()}…</div>
      ) : (
        <button
          type="button"
          className="chat-inline-visual-btn"
          onClick={() => onZoom(src, caption, paperTitle, pageNum)}
          title="Click to enlarge"
        >
          <img
            src={src}
            alt={caption || paperTitle}
            className="chat-inline-visual-img"
            loading="lazy"
          />
        </button>
      )}
      <figcaption className="chat-inline-visual-meta">
        <span className={`doc-inline-figure-badge ${kind === "table_image" ? "is-table" : "is-figure"}`}>
          {badgeLabel}
          {pageNum ? ` · p. ${pageNum}` : ""}
        </span>
        {caption && <span className="chat-inline-visual-caption">{caption}</span>}
        {onOpenPaper && (
          <button
            type="button"
            className="link-inline-btn"
            onClick={() => onOpenPaper(paperId, paperTitle, pageNum)}
          >
            Open{pageNum ? ` p. ${pageNum}` : ""} →
          </button>
        )}
      </figcaption>
    </figure>
  );
}

function renderKatexHtml(expr: string, displayMode: boolean): string {
  try {
    return katex.renderToString(expr.trim(), {
      displayMode,
      throwOnError: false,
      strict: false,
      trust: false,
      output: "htmlAndMathml",
    });
  } catch {
    return "";
  }
}

function MathSpan({ expr, displayMode = false }: { expr: string; displayMode?: boolean }) {
  const html = renderKatexHtml(expr, displayMode);
  if (!html) {
    return <code className="md-inline-code">{expr}</code>;
  }
  if (displayMode) {
    return <div className="md-math-block" dangerouslySetInnerHTML={{ __html: html }} />;
  }
  return <span className="md-math-inline" dangerouslySetInnerHTML={{ __html: html }} />;
}

/**
 * Guard against false-positive inline math on ordinary currency ranges such as
 * "$50 million-$100 million" while keeping scientific/statistical math like
 * "$n = 29$" and "$0.2\text{ g/kg}$".
 */
function looksLikeCurrencySpan(inner: string): boolean {
  const trimmed = inner.trim();
  if (!trimmed) return true;
  if (trimmed.includes("\\") || /[=^_<>±×÷∑∫√α-ωΑ-Ω]/.test(trimmed)) {
    return false;
  }
  return /^\d[\d,.]*(?:\s+[a-zA-Z]+.*)?$/.test(trimmed);
}

/**
 * Safely parse inline Markdown (`code`, LaTeX math `$...$`, `$$...$$`,
 * `\(...\)`, `\[...\]`, [links](url), ***bold italic***, **bold**, __bold__,
 * *italic*, ~~strike~~) into React elements with no raw HTML injection.
 */
export function renderInlineMarkdown(text: string, keyPrefix = "md"): ReactNode[] {
  if (!text) return [];

  const nodes: ReactNode[] = [];
  // Order matters: code first, then escaped $, display/inline math, links, emphasis.
  const tokenRe =
    /`([^`]+)`|\\(\$)|\$\$([^\n$](?:[^\n]*?[^\n$])?)\$\$|\\\(([^\n]+?)\\\)|\\\[([^\n]+?)\\\]|(?<!\\)\$(?!\s|\$)([^\n$]+?)(?<!\s|\\)\$(?!\d|\$)|\[([^\]]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\)|\*\*\*([^\s*](?:[\s\S]*?[^\s*])?)\*\*\*|\*\*(.+?)\*\*|(?<![\w])__([^\s_](?:[\s\S]*?[^\s_])?)__(?![\w])|\*([^\s*](?:[^*]*[^\s*])?)\*|~~([^\s~](?:[\s\S]*?[^\s~])?)~~/g;

  let lastIdx = 0;
  let match: RegExpExecArray | null = tokenRe.exec(text);
  let keyIdx = 0;

  while (match !== null) {
    if (match.index > lastIdx) {
      nodes.push(text.slice(lastIdx, match.index));
    }

    const k = `${keyPrefix}-${keyIdx++}`;
    if (match[1] !== undefined) {
      nodes.push(
        <code key={k} className="md-inline-code">
          {match[1]}
        </code>,
      );
    } else if (match[2] !== undefined) {
      nodes.push("$");
    } else if (match[3] !== undefined) {
      nodes.push(<MathSpan key={k} expr={match[3]} displayMode />);
    } else if (match[4] !== undefined) {
      nodes.push(<MathSpan key={k} expr={match[4]} />);
    } else if (match[5] !== undefined) {
      nodes.push(<MathSpan key={k} expr={match[5]} displayMode />);
    } else if (match[6] !== undefined) {
      if (looksLikeCurrencySpan(match[6])) {
        nodes.push(match[0]);
      } else {
        nodes.push(<MathSpan key={k} expr={match[6]} />);
      }
    } else if (match[7] !== undefined && match[8] !== undefined) {
      nodes.push(
        <a
          key={k}
          href={match[8]}
          target="_blank"
          rel="noopener noreferrer"
          className="md-link"
        >
          {renderInlineMarkdown(match[7], `${k}-a`)}
        </a>,
      );
    } else if (match[9] !== undefined) {
      nodes.push(
        <strong key={k}>
          <em>{renderInlineMarkdown(match[9], `${k}-bi`)}</em>
        </strong>,
      );
    } else if (match[10] !== undefined) {
      nodes.push(
        <strong key={k}>{renderInlineMarkdown(match[10].trim(), `${k}-b`)}</strong>,
      );
    } else if (match[11] !== undefined) {
      nodes.push(
        <strong key={k}>{renderInlineMarkdown(match[11], `${k}-ub`)}</strong>,
      );
    } else if (match[12] !== undefined) {
      nodes.push(
        <em key={k}>{renderInlineMarkdown(match[12], `${k}-i`)}</em>,
      );
    } else if (match[13] !== undefined) {
      nodes.push(
        <del key={k}>{renderInlineMarkdown(match[13], `${k}-s`)}</del>,
      );
    } else {
      nodes.push(match[0]);
    }

    lastIdx = match.index + match[0].length;
    match = tokenRe.exec(text);
  }

  if (lastIdx < text.length) {
    nodes.push(text.slice(lastIdx));
  }

  return nodes;
}

export function InlineMarkdown({ text }: { text: string }) {
  return <>{renderInlineMarkdown(text)}</>;
}

const HEADING_RE = /^(#{1,6})\s+(.*)$/;
const UNORDERED_ITEM_RE = /^\s*[-*•]\s+(.*)$/;
const ORDERED_ITEM_RE = /^\s*(\d+)\.\s+(.*)$/;
const BLOCKQUOTE_RE = /^>\s?(.*)$/;
const HR_RE = /^\s*(?:[-*_]\s*){3,}$/;
const FENCE_RE = /^```([\w-]*)\s*$/;
const DISPLAY_MATH_DOLLAR_OPEN_RE = /^\s*\$\$(.*)$/;
const DISPLAY_MATH_BRACKET_OPEN_RE = /^\s*\\\[(.*)$/;
const TABLE_SEP_CELL_RE = /^:?-{2,}:?$/;

function splitTableRow(line: string): string[] {
  const trimmed = line.trim();
  const cells: string[] = [];
  let current = "";
  let inCode = false;
  let inMath = false;
  for (let idx = 0; idx < trimmed.length; idx += 1) {
    const ch = trimmed[idx];
    if (ch === "\\" && idx + 1 < trimmed.length && trimmed[idx + 1] === "|") {
      current += "|";
      idx += 1;
      continue;
    }
    if (ch === "`") {
      inCode = !inCode;
      current += ch;
      continue;
    }
    if (ch === "$" && !inCode) {
      inMath = !inMath;
      current += ch;
      continue;
    }
    if (ch === "|" && !inCode && !inMath) {
      cells.push(current.trim());
      current = "";
      continue;
    }
    current += ch;
  }
  cells.push(current.trim());

  if (trimmed.startsWith("|") && cells.length > 0 && cells[0] === "") {
    cells.shift();
  }
  if (trimmed.endsWith("|") && !trimmed.endsWith("\\|") && cells.length > 0 && cells[cells.length - 1] === "") {
    cells.pop();
  }
  return cells;
}

function parseTableSeparator(line: string): TableAlign[] | null {
  if (!line.includes("|") && !line.includes("-")) return null;
  const cells = splitTableRow(line);
  if (cells.length === 0) return null;
  if (cells.length === 1 && !line.trim().startsWith("|") && !line.trim().endsWith("|")) {
    return null;
  }
  const alignments: TableAlign[] = [];
  for (const cell of cells) {
    const cleaned = cell.replace(/\s+/g, "");
    if (!TABLE_SEP_CELL_RE.test(cleaned)) {
      return null;
    }
    const left = cleaned.startsWith(":");
    const right = cleaned.endsWith(":");
    if (left && right) {
      alignments.push("center");
    } else if (right) {
      alignments.push("right");
    } else if (left) {
      alignments.push("left");
    } else {
      alignments.push(undefined);
    }
  }
  return alignments;
}

function isTableStart(lines: string[], idx: number): boolean {
  if (idx + 1 >= lines.length) return false;
  const headerLine = lines[idx];
  const sepLine = lines[idx + 1];
  if (!headerLine.includes("|")) return false;
  const sep = parseTableSeparator(sepLine);
  if (!sep) return false;
  const headers = splitTableRow(headerLine);
  return headers.length > 0 && headers.length === sep.length;
}

function isBlockStarter(lines: string[], idx: number): boolean {
  const line = lines[idx];
  return (
    FENCE_RE.test(line) ||
    HEADING_RE.test(line) ||
    UNORDERED_ITEM_RE.test(line) ||
    ORDERED_ITEM_RE.test(line) ||
    BLOCKQUOTE_RE.test(line) ||
    HR_RE.test(line) ||
    PAPER_VISUAL_LINE_RE.test(line) ||
    DISPLAY_MATH_DOLLAR_OPEN_RE.test(line) ||
    DISPLAY_MATH_BRACKET_OPEN_RE.test(line) ||
    isTableStart(lines, idx)
  );
}

interface MarkdownTextProps {
  content: string;
  className?: string;
  visuals?: VisualEvidence[];
  accessToken?: string | null;
  onOpenPaper?: (paperId: string, paperTitle: string, initialPage?: number, initialQuote?: string) => void;
}

/**
 * Lightweight, XSS-safe Markdown renderer for model responses.
 * Supports headings, paragraphs, GFM tables, KaTeX display & inline math,
 * native inline paper visuals (`paper-visual://`), ordered/unordered lists,
 * blockquotes, fenced code blocks, horizontal rules, and rich inline formatting.
 */
export function MarkdownText({
  content,
  className,
  visuals,
  accessToken,
  onOpenPaper,
}: MarkdownTextProps) {
  const [zoomed, setZoomed] = useState<{
    src: string;
    caption: string;
    title: string;
    page?: number;
  } | null>(null);
  const visualMap = new Map<string, VisualEvidence>();
  for (const v of visuals ?? []) {
    if (v.paper_id && v.asset_id) {
      visualMap.set(`${v.paper_id}:${v.asset_id}`, v);
    }
  }
  const normalized = content.replace(/\r\n?/g, "\n");
  const lines = normalized.split("\n");
  const blocks: ReactNode[] = [];

  let i = 0;
  let blockKey = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Skip blank lines
    if (line.trim() === "") {
      i += 1;
      continue;
    }

    // Fenced code block
    const fenceMatch = FENCE_RE.exec(line);
    if (fenceMatch) {
      const lang = fenceMatch[1];
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !lines[i].startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].startsWith("```")) {
        i += 1;
      }
      blocks.push(
        <pre key={`b-${blockKey++}`} className="md-code-block" data-lang={lang || undefined}>
          <code>{codeLines.join("\n")}</code>
        </pre>,
      );
      continue;
    }

    // Display math block: $$...$$ or \[...\] (single-line or multi-line)
    const dollarMathOpen = DISPLAY_MATH_DOLLAR_OPEN_RE.exec(line);
    const bracketMathOpen = !dollarMathOpen ? DISPLAY_MATH_BRACKET_OPEN_RE.exec(line) : null;
    if (dollarMathOpen || bracketMathOpen) {
      const closeDelim = dollarMathOpen ? "$$" : "\\]";
      const firstTail = (dollarMathOpen ? dollarMathOpen[1] : bracketMathOpen![1]).trim();
      const closePos = firstTail.lastIndexOf(closeDelim);
      if (firstTail && closePos !== -1 && closePos === firstTail.length - closeDelim.length) {
        const expr = firstTail.slice(0, closePos).trim();
        blocks.push(<MathSpan key={`b-${blockKey++}`} expr={expr} displayMode />);
        i += 1;
        continue;
      }
      const mathLines: string[] = [];
      if (firstTail) mathLines.push(firstTail);
      let scan = i + 1;
      let closed = false;
      while (scan < lines.length) {
        const cur = lines[scan];
        const idxClose = cur.indexOf(closeDelim);
        if (idxClose !== -1) {
          const before = cur.slice(0, idxClose).trim();
          if (before) mathLines.push(before);
          closed = true;
          scan += 1;
          break;
        }
        mathLines.push(cur);
        scan += 1;
      }
      if (closed && mathLines.length > 0) {
        blocks.push(
          <MathSpan key={`b-${blockKey++}`} expr={mathLines.join("\n")} displayMode />,
        );
        i = scan;
        continue;
      }
    }

    // GFM Markdown table
    if (isTableStart(lines, i)) {
      const headers = splitTableRow(lines[i]);
      const alignments = parseTableSeparator(lines[i + 1]) ?? headers.map(() => undefined);
      i += 2;
      const bodyRows: string[][] = [];
      while (
        i < lines.length &&
        lines[i].trim() !== "" &&
        lines[i].includes("|") &&
        !FENCE_RE.test(lines[i]) &&
        !HEADING_RE.test(lines[i]) &&
        !HR_RE.test(lines[i])
      ) {
        const rawCells = splitTableRow(lines[i]);
        const normalizedRow = headers.map((_, colIdx) => rawCells[colIdx] ?? "");
        bodyRows.push(normalizedRow);
        i += 1;
      }
      const k = `b-${blockKey++}`;
      blocks.push(
        <div key={k} className="md-table-wrap">
          <table className="md-table">
            <thead>
              <tr>
                {headers.map((cell, ci) => (
                  <th
                    key={`${k}-h-${ci}`}
                    style={alignments[ci] ? { textAlign: alignments[ci] } : undefined}
                  >
                    {renderInlineMarkdown(cell, `${k}-h-${ci}`)}
                  </th>
                ))}
              </tr>
            </thead>
            {bodyRows.length > 0 && (
              <tbody>
                {bodyRows.map((row, ri) => (
                  <tr key={`${k}-r-${ri}`}>
                    {row.map((cell, ci) => (
                      <td
                        key={`${k}-r-${ri}-c-${ci}`}
                        style={alignments[ci] ? { textAlign: alignments[ci] } : undefined}
                      >
                        {renderInlineMarkdown(cell, `${k}-r-${ri}-c-${ci}`)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            )}
          </table>
        </div>,
      );
      continue;
    }

    // Standalone native paper visual embed: ![Caption](paper-visual://<pid>/<aid>)
    const visualLineMatch = PAPER_VISUAL_LINE_RE.exec(line);
    if (visualLineMatch) {
      const altCaption = (visualLineMatch[1] || "").trim();
      const pid = (visualLineMatch[2] || visualLineMatch[4] || "").trim();
      const aid = (visualLineMatch[3] || visualLineMatch[5] || "").trim();
      const matched = visualMap.get(`${pid}:${aid}`);
      blocks.push(
        <ChatInlineVisual
          key={`b-${blockKey++}`}
          paperId={pid}
          assetId={aid}
          altCaption={altCaption}
          matchedVisual={matched}
          accessToken={accessToken}
          onOpenPaper={onOpenPaper}
          onZoom={(src, caption, title, page) => setZoomed({ src, caption, title, page })}
        />,
      );
      i += 1;
      continue;
    }

    // Horizontal rule
    if (HR_RE.test(line)) {
      blocks.push(<hr key={`b-${blockKey++}`} className="md-hr" />);
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = HEADING_RE.exec(line);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const text = headingMatch[2].trim();
      const k = `b-${blockKey++}`;
      const rendered = renderInlineMarkdown(text, k);
      if (level <= 2) {
        blocks.push(
          <h3 key={k} className={`md-heading md-h${level}`}>
            {rendered}
          </h3>,
        );
      } else {
        blocks.push(
          <h4 key={k} className={`md-heading md-h${level}`}>
            {rendered}
          </h4>,
        );
      }
      i += 1;
      continue;
    }

    // Blockquote
    if (BLOCKQUOTE_RE.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && BLOCKQUOTE_RE.test(lines[i])) {
        const m = BLOCKQUOTE_RE.exec(lines[i]);
        quoteLines.push(m ? m[1] : lines[i]);
        i += 1;
      }
      const k = `b-${blockKey++}`;
      blocks.push(
        <blockquote key={k} className="md-blockquote">
          {quoteLines.map((ql, idx) => (
            <Fragment key={`${k}-q-${idx}`}>
              {idx > 0 && <br />}
              {renderInlineMarkdown(ql, `${k}-q-${idx}`)}
            </Fragment>
          ))}
        </blockquote>,
      );
      continue;
    }

    // Unordered list
    if (UNORDERED_ITEM_RE.test(line)) {
      const items: string[] = [];
      while (i < lines.length) {
        const m = UNORDERED_ITEM_RE.exec(lines[i]);
        if (m) {
          items.push(m[1]);
          i += 1;
        } else if (
          lines[i].trim() !== "" &&
          /^\s{2,}/.test(lines[i]) &&
          !isBlockStarter(lines, i) &&
          items.length > 0
        ) {
          items[items.length - 1] += " " + lines[i].trim();
          i += 1;
        } else {
          break;
        }
      }
      const k = `b-${blockKey++}`;
      blocks.push(
        <ul key={k} className="md-list md-ul">
          {items.map((item, idx) => (
            <li key={`${k}-li-${idx}`}>{renderInlineMarkdown(item, `${k}-li-${idx}`)}</li>
          ))}
        </ul>,
      );
      continue;
    }

    // Ordered list
    if (ORDERED_ITEM_RE.test(line)) {
      const items: string[] = [];
      const firstMatch = ORDERED_ITEM_RE.exec(line);
      const startNum = firstMatch ? Number.parseInt(firstMatch[1], 10) : 1;
      while (i < lines.length) {
        const m = ORDERED_ITEM_RE.exec(lines[i]);
        if (m) {
          items.push(m[2]);
          i += 1;
        } else if (
          lines[i].trim() !== "" &&
          /^\s{2,}/.test(lines[i]) &&
          !isBlockStarter(lines, i) &&
          items.length > 0
        ) {
          items[items.length - 1] += " " + lines[i].trim();
          i += 1;
        } else {
          break;
        }
      }
      const k = `b-${blockKey++}`;
      blocks.push(
        <ol key={k} className="md-list md-ol" start={startNum !== 1 ? startNum : undefined}>
          {items.map((item, idx) => (
            <li key={`${k}-li-${idx}`}>{renderInlineMarkdown(item, `${k}-li-${idx}`)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    // Paragraph: collect contiguous non-blank, non-block-starter lines
    const paraLines: string[] = [lines[i]];
    i += 1;
    while (i < lines.length && lines[i].trim() !== "" && !isBlockStarter(lines, i)) {
      paraLines.push(lines[i]);
      i += 1;
    }
    const k = `b-${blockKey++}`;
    blocks.push(
      <p key={k} className="md-p">
        {paraLines.map((pl, idx) => (
          <Fragment key={`${k}-l-${idx}`}>
            {idx > 0 && <br />}
            {renderInlineMarkdown(pl, `${k}-l-${idx}`)}
          </Fragment>
        ))}
      </p>,
    );
  }

  return (
    <div className={className ? `md-content ${className}` : "md-content"}>
      {blocks}
      {zoomed && (
        <div
          className="visual-lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Enlarged figure preview"
          onClick={() => setZoomed(null)}
        >
          <div className="visual-lightbox-content" onClick={(e) => e.stopPropagation()}>
            <div className="visual-lightbox-header">
              <div>
                <strong>{zoomed.title}</strong>
                {zoomed.page ? <span className="muted-sm"> · Page {zoomed.page}</span> : null}
              </div>
              <button type="button" className="text-toggle-btn" onClick={() => setZoomed(null)}>
                Close
              </button>
            </div>
            <img
              src={zoomed.src}
              alt={zoomed.caption || zoomed.title}
              className="visual-lightbox-img"
            />
            {zoomed.caption && <p className="visual-lightbox-caption">{zoomed.caption}</p>}
          </div>
        </div>
      )}
    </div>
  );
}

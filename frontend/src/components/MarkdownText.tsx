import { Fragment, ReactNode } from "react";

/**
 * Safely parse inline Markdown (`code`, [links](url), ***bold italic***,
 * **bold**, __bold__, *italic*, ~~strike~~) into React elements with no raw
 * HTML injection.
 */
export function renderInlineMarkdown(text: string, keyPrefix = "md"): ReactNode[] {
  if (!text) return [];

  const nodes: ReactNode[] = [];
  // Order matters: code first (so asterisks inside code aren't parsed),
  // then links, bold+italic, bold, italic, strikethrough.
  const tokenRe =
    /`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\)|\*\*\*([^\s*](?:[\s\S]*?[^\s*])?)\*\*\*|\*\*(.+?)\*\*|(?<![\w])__([^\s_](?:[\s\S]*?[^\s_])?)__(?![\w])|\*([^\s*](?:[^*]*[^\s*])?)\*|~~([^\s~](?:[\s\S]*?[^\s~])?)~~/g;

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
    } else if (match[2] !== undefined && match[3] !== undefined) {
      nodes.push(
        <a
          key={k}
          href={match[3]}
          target="_blank"
          rel="noopener noreferrer"
          className="md-link"
        >
          {renderInlineMarkdown(match[2], `${k}-a`)}
        </a>,
      );
    } else if (match[4] !== undefined) {
      nodes.push(
        <strong key={k}>
          <em>{renderInlineMarkdown(match[4], `${k}-bi`)}</em>
        </strong>,
      );
    } else if (match[5] !== undefined) {
      nodes.push(
        <strong key={k}>{renderInlineMarkdown(match[5].trim(), `${k}-b`)}</strong>,
      );
    } else if (match[6] !== undefined) {
      nodes.push(
        <strong key={k}>{renderInlineMarkdown(match[6], `${k}-ub`)}</strong>,
      );
    } else if (match[7] !== undefined) {
      nodes.push(
        <em key={k}>{renderInlineMarkdown(match[7], `${k}-i`)}</em>,
      );
    } else if (match[8] !== undefined) {
      nodes.push(
        <del key={k}>{renderInlineMarkdown(match[8], `${k}-s`)}</del>,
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

function isBlockStarter(line: string): boolean {
  return (
    FENCE_RE.test(line) ||
    HEADING_RE.test(line) ||
    UNORDERED_ITEM_RE.test(line) ||
    ORDERED_ITEM_RE.test(line) ||
    BLOCKQUOTE_RE.test(line) ||
    HR_RE.test(line)
  );
}

interface MarkdownTextProps {
  content: string;
  className?: string;
}

/**
 * Lightweight, XSS-safe Markdown renderer for model responses.
 * Supports headings, paragraphs, ordered/unordered lists, blockquotes,
 * fenced code blocks, horizontal rules, and rich inline formatting.
 */
export function MarkdownText({ content, className }: MarkdownTextProps) {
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
          !isBlockStarter(lines[i]) &&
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
          !isBlockStarter(lines[i]) &&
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
    const paraLines: string[] = [];
    while (i < lines.length && lines[i].trim() !== "" && !isBlockStarter(lines[i])) {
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

  return <div className={className ? `md-content ${className}` : "md-content"}>{blocks}</div>;
}

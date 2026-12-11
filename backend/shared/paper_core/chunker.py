"""Structure-aware, overlapping parent-child chunker for research papers.

Replaces fixed-offset character slicing (0 overlap, 16-chunk cap) with:
- Section heading detection across pages (Abstract, Methods, Results, numbered headings, Markdown).
- Paragraph -> sentence -> word boundary splitting (never cuts mid-word or mid-sentence).
- Configurable overlap (~15% default) so claims/numbers spanning chunk boundaries stay intact.
- Contextual metadata headers prepended to each passage for higher dense + lexical precision.
- High safety cap (default 500 chunks/paper) so long papers and appendices are fully indexed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from paper_core.models import PaperDocument

DEFAULT_CHUNK_CHARS = 1400
DEFAULT_CHUNK_OVERLAP_CHARS = 220
DEFAULT_MAX_CHUNKS_PER_PAPER = 500

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`])")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.{2,120})$")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+){0,3}|[IVX]{1,5})[.)]?\s+([A-Z][A-Za-z0-9 ,:\-/()]{2,90})$"
)
_KNOWN_SECTIONS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "methods",
        "methodology",
        "materials and methods",
        "experimental setup",
        "experiments",
        "results",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "acknowledgments",
        "acknowledgements",
        "references",
        "appendix",
        "supplementary material",
    }
)


@dataclass(slots=True, frozen=True)
class PaperChunk:
    """Single searchable child passage derived from a paper page/section."""

    chunk_index: int
    page_number: int
    section: str
    text: str
    formatted_text: str


def detect_section_heading(line: str) -> str | None:
    """Detect whether a single trimmed line is a research paper section heading."""
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 120 or cleaned.endswith((".", ",", ";")):
        return None
    md = _MARKDOWN_HEADING_RE.match(cleaned)
    if md:
        return md.group(1).strip()
    if cleaned.lower() in _KNOWN_SECTIONS:
        return cleaned.title()
    num = _NUMBERED_HEADING_RE.match(cleaned)
    if num and len(cleaned.split()) <= 12:
        return cleaned
    if (
        cleaned.isupper()
        and 3 <= len(cleaned) <= 60
        and len(cleaned.split()) <= 8
        and any(ch.isalpha() for ch in cleaned)
    ):
        return cleaned.title()
    return None


def _split_long_block(block: str, max_chars: int) -> list[str]:
    """Split a single paragraph/block along sentence then word boundaries."""
    text = block.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        # Word-boundary fallback when a block has no standard sentence punctuation.
        words = text.split()
        out: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for word in words:
            add_len = len(word) + (1 if buf else 0)
            if buf and buf_len + add_len > max_chars:
                out.append(" ".join(buf))
                buf = [word]
                buf_len = len(word)
            else:
                buf.append(word)
                buf_len += add_len
        if buf:
            out.append(" ".join(buf))
        return out

    pieces: list[str] = []
    cur = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.extend(_split_long_block(sent, max_chars))
            continue
        candidate = f"{cur} {sent}".strip() if cur else sent
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                pieces.append(cur)
            cur = sent
    if cur:
        pieces.append(cur)
    return pieces


def _tail_overlap(text: str, overlap_chars: int) -> str:
    """Extract a clean word-aligned trailing overlap snippet from the previous chunk."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    tail = text[-overlap_chars:]
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 10:
        tail = tail[first_space + 1 :]
    return tail.strip()


def format_contextual_passage(
    *,
    paper_id: str,
    title: str,
    page_number: int,
    chunk_text: str,
    section: str = "",
) -> str:
    """Format a child chunk with contextual provenance header for dense + lexical retrieval."""
    sec_part = f" | Section: {section}" if section else ""
    return f"Paper ID: {paper_id} | Title: {title}{sec_part} | Page {page_number}\n{chunk_text}"


def chunk_paper_document(
    doc: PaperDocument,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    max_chunks: int = DEFAULT_MAX_CHUNKS_PER_PAPER,
) -> list[PaperChunk]:
    """Split a PaperDocument's extracted pages into structure-aware overlapping chunks."""
    target = max(200, int(chunk_chars))
    overlap = max(0, min(int(overlap_chars), target // 2))
    cap = max(1, int(max_chunks))

    chunks: list[PaperChunk] = []
    current_section = ""
    meta = doc.metadata

    for page in doc.pages:
        raw_page = (page.text or "").strip()
        if not raw_page:
            continue

        # Split page into paragraphs while tracking section headings.
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", raw_page) if p.strip()]
        units: list[tuple[str, str]] = []  # (section_label, text_unit)
        for para in paragraphs:
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if not lines:
                continue
            maybe_heading = detect_section_heading(lines[0])
            if maybe_heading:
                current_section = maybe_heading
                body_lines = lines[1:]
                if not body_lines:
                    continue
                para_body = "\n".join(body_lines)
            else:
                para_body = para

            for piece in _split_long_block(para_body, target):
                units.append((current_section, piece))

        buf_parts: list[str] = []
        buf_len = 0
        buf_section = current_section

        def _flush(section_name: str, parts: list[str], *, page_num: int = page.page_number) -> str:
            joined = "\n\n".join(parts).strip()
            if not joined or len(chunks) >= cap:
                return ""
            idx = len(chunks)
            formatted = format_contextual_passage(
                paper_id=meta.paper_id,
                title=meta.title,
                page_number=page_num,
                section=section_name,
                chunk_text=joined,
            )
            chunks.append(
                PaperChunk(
                    chunk_index=idx,
                    page_number=page_num,
                    section=section_name,
                    text=joined,
                    formatted_text=formatted,
                )
            )
            return joined

        for sec_name, unit in units:
            if len(chunks) >= cap:
                break
            # Flush on section transition if buffer already has meaningful text.
            if buf_parts and sec_name != buf_section and buf_len >= target // 3:
                flushed = _flush(buf_section, buf_parts)
                buf_parts = []
                buf_len = 0
                buf_section = sec_name
                if flushed and overlap > 0 and sec_name == buf_section:
                    seed = _tail_overlap(flushed, overlap)
                    if seed:
                        buf_parts.append(seed)
                        buf_len = len(seed)

            if not buf_parts:
                buf_section = sec_name

            add_len = len(unit) + (2 if buf_parts else 0)
            if buf_parts and buf_len + add_len > target:
                flushed = _flush(buf_section, buf_parts)
                if len(chunks) >= cap:
                    buf_parts = []
                    break
                seed = _tail_overlap(flushed, overlap) if flushed and overlap > 0 else ""
                buf_parts = [seed, unit] if seed else [unit]
                buf_len = sum(len(p) for p in buf_parts) + (2 if len(buf_parts) > 1 else 0)
                buf_section = sec_name
            else:
                buf_parts.append(unit)
                buf_len += add_len

        if buf_parts and len(chunks) < cap:
            _flush(buf_section, buf_parts)
        if len(chunks) >= cap:
            break

    return chunks

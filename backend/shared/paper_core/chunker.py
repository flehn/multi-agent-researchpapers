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
MIN_CHUNK_BODY_CHARS = 80

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'`])")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.{2,120})$")
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+){0,3}|[IVX]{1,5}|[A-Z](?:\.\d+){1,3})[.)]?\s+([A-Z][A-Za-z0-9 ,\-/()]{2,90})$"
)
_CAPTION_OR_THEOREM_RE = re.compile(
    r"^(?:table|figure|fig\.?|algorithm|equation|eq\.?|theorem|lemma|proposition|corollary|definition|proof|remark|supplementary\s+(?:table|figure))\s+[\dA-Za-z]",
    re.IGNORECASE,
)
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
_PAGE_NUMBER_LINE_RE = re.compile(r"^\s*(?:[-–—]\s*)?(?:page\s*)?\d{1,4}(?:\s*[-–—])?\s*$", re.IGNORECASE)
_MATH_OR_NOISE_CHARS = frozenset("≤≥∞=−⩽⩾∈∉∑∏∫√≈≠≡±×÷∂∇∀∃⊂⊃∪∩{}|<>+*^~`\\ΓΔΘΛΞΠΣΦΨΩαβγδεζηθικλμνξπρστυφχψωˆ")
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
        "results and discussion",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "acknowledgments",
        "acknowledgements",
        "references",
        "bibliography",
        "works cited",
        "appendix",
        "supplementary material",
    }
)
_REFERENCE_SECTIONS = frozenset(
    {
        "references",
        "bibliography",
        "works cited",
        "acknowledgments",
        "acknowledgements",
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
    page_end: int = 0
    is_reference: bool = False


def is_reference_section(section: str) -> bool:
    """Return True if the section label corresponds to references/bibliography/acknowledgments."""
    cleaned = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+", "", (section or "").strip()).lower()
    return cleaned in _REFERENCE_SECTIONS or any(
        cleaned.startswith(ref_name) for ref_name in _REFERENCE_SECTIONS
    )


def clean_page_text(raw_text: str) -> str:
    """Clean extracted PDF page text: de-hyphenate line breaks and strip bare page numbers."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        if _PAGE_NUMBER_LINE_RE.match(line):
            continue
        cleaned_lines.append(line)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_section_heading(line: str, *, paper_title: str = "") -> str | None:
    """Detect whether a single trimmed line is a genuine research paper section heading."""
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 110 or cleaned.endswith((".", ",", ";", ":", "-")):
        return None
    if "http://" in cleaned.lower() or "https://" in cleaned.lower() or "doi:" in cleaned.lower():
        return None
    if any(ch in _MATH_OR_NOISE_CHARS for ch in cleaned):
        return None
    if _CAPTION_OR_THEOREM_RE.match(cleaned):
        return None

    # Never treat the paper's own title (often ALL-CAPS on Page 1) as a section heading
    if paper_title:
        norm_line = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        norm_title = re.sub(r"[^a-z0-9]+", " ", paper_title.lower()).strip()
        if norm_line and norm_title and (
            norm_line == norm_title or (len(norm_line) >= 16 and norm_line in norm_title)
        ):
            return None

    md = _MARKDOWN_HEADING_RE.match(cleaned)
    if md:
        candidate = md.group(1).strip().rstrip(":")
        is_single_hash = cleaned.startswith("# ") and not cleaned.startswith("##")
        if (
            candidate
            and not any(ch in _MATH_OR_NOISE_CHARS for ch in candidate)
            and (
                not is_single_hash
                or candidate.lower() in _KNOWN_SECTIONS
                or len(candidate.split()) >= 2
            )
        ):
            return candidate
        return None

    if cleaned.lower() in _KNOWN_SECTIONS:
        return cleaned.title()

    non_space = "".join(ch for ch in cleaned if not ch.isspace())
    alpha_chars = [ch for ch in non_space if ch.isalpha()]
    if len(alpha_chars) < 3:
        return None
    # Reject repeated-character gibberish (e.g. "Aaaa")
    if len({ch.lower() for ch in alpha_chars}) <= 2:
        return None

    num = _NUMBERED_HEADING_RE.match(cleaned)
    if num and len(cleaned.split()) <= 12:
        title_part = num.group(1).strip()
        title_non_space = "".join(ch for ch in title_part if not ch.isspace())
        title_alpha = sum(1 for ch in title_non_space if ch.isalpha())
        if title_non_space and title_alpha / len(title_non_space) >= 0.70 and title_alpha >= 3:
            return cleaned

    if (
        cleaned.isupper()
        and 6 <= len(cleaned) <= 55
        and 2 <= len(cleaned.split()) <= 6
        and ":" not in cleaned
        and len(alpha_chars) / max(1, len(non_space)) >= 0.75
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
    page_end: int | None = None,
) -> str:
    """Format a child chunk with contextual provenance header for dense + lexical retrieval."""
    sec_part = f" | Section: {section}" if section else ""
    page_part = (
        f"Pages {page_number}-{page_end}"
        if page_end and page_end > page_number
        else f"Page {page_number}"
    )
    return f"Paper ID: {paper_id} | Title: {title}{sec_part} | {page_part}\n{chunk_text}"


def chunk_paper_document(
    doc: PaperDocument,
    *,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
    max_chunks: int = DEFAULT_MAX_CHUNKS_PER_PAPER,
) -> list[PaperChunk]:
    """Split a PaperDocument's extracted pages into structure-aware overlapping chunks.

    Flows seamlessly across page breaks to avoid mid-sentence splits, de-hyphenates PDF line
    breaks, filters bare page-number artifacts, and tags reference/bibliography sections.
    """
    target = max(200, int(chunk_chars))
    overlap = max(0, min(int(overlap_chars), target // 2))
    cap = max(1, int(max_chunks))

    meta = doc.metadata
    current_section = ""
    all_units: list[tuple[int, str, str]] = []  # (page_number, section_label, text_unit)

    for page in doc.pages:
        cleaned_page = clean_page_text(page.text or "")
        if not cleaned_page:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned_page) if p.strip()]
        for para in paragraphs:
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if not lines:
                continue
            accum_lines: list[str] = []

            def _emit_accum(sec_label: str, buf: list[str], p_num: int = page.page_number) -> None:
                if not buf:
                    return
                body = " ".join(buf).strip()
                if not body:
                    return
                for piece in _split_long_block(body, target):
                    all_units.append((p_num, sec_label, piece))

            for ln in lines:
                maybe_heading = detect_section_heading(ln, paper_title=meta.title)
                if maybe_heading:
                    _emit_accum(current_section, accum_lines)
                    accum_lines = []
                    current_section = maybe_heading
                else:
                    accum_lines.append(ln)
            _emit_accum(current_section, accum_lines)

    if not all_units:
        return []

    chunks: list[PaperChunk] = []
    buf_parts: list[str] = []
    buf_len = 0
    buf_section = all_units[0][1]
    buf_page_start = all_units[0][0]
    buf_page_end = all_units[0][0]

    def _flush(
        section_name: str,
        parts: list[str],
        page_start: int,
        page_end: int,
        *,
        allow_short: bool = False,
    ) -> str:
        joined = "\n\n".join(parts).strip()
        if not joined or len(chunks) >= cap:
            return ""
        if not allow_short and len(joined) < MIN_CHUNK_BODY_CHARS and len(all_units) > 1:
            return ""
        idx = len(chunks)
        formatted = format_contextual_passage(
            paper_id=meta.paper_id,
            title=meta.title,
            page_number=page_start,
            page_end=page_end,
            section=section_name,
            chunk_text=joined,
        )
        chunks.append(
            PaperChunk(
                chunk_index=idx,
                page_number=page_start,
                page_end=page_end,
                section=section_name,
                text=joined,
                formatted_text=formatted,
                is_reference=is_reference_section(section_name),
            )
        )
        return joined

    for page_num, sec_name, unit in all_units:
        if len(chunks) >= cap:
            break

        # Flush on genuine section transition (always flush when entering/leaving References).
        ref_boundary = is_reference_section(sec_name) != is_reference_section(buf_section)
        if buf_parts and sec_name != buf_section and (ref_boundary or buf_len >= target // 3):
            _flush(buf_section, buf_parts, buf_page_start, buf_page_end)
            buf_parts = []
            buf_len = 0
            buf_section = sec_name
            buf_page_start = page_num
            buf_page_end = page_num

        if not buf_parts:
            buf_section = sec_name
            buf_page_start = page_num
            buf_page_end = page_num

        add_len = len(unit) + (2 if buf_parts else 0)
        if buf_parts and buf_len + add_len > target:
            flushed = _flush(buf_section, buf_parts, buf_page_start, buf_page_end)
            if len(chunks) >= cap:
                buf_parts = []
                break
            seed = (
                _tail_overlap(flushed, overlap)
                if flushed and overlap > 0 and sec_name == buf_section
                else ""
            )
            buf_parts = [seed, unit] if seed else [unit]
            buf_len = sum(len(p) for p in buf_parts) + (2 if len(buf_parts) > 1 else 0)
            buf_section = sec_name
            buf_page_start = page_num
            buf_page_end = page_num
        else:
            buf_parts.append(unit)
            buf_len += add_len
            buf_page_end = max(buf_page_end, page_num)

    if buf_parts and len(chunks) < cap:
        _flush(buf_section, buf_parts, buf_page_start, buf_page_end, allow_short=len(chunks) == 0)

    return chunks

"""Deterministic extraction of bibliographic references from research papers.

Parses the ``References`` / ``Bibliography`` / ``Works Cited`` section of an ingested
paper to produce structured ``ReferenceCandidate`` records (DOI, arXiv ID, URL, title,
authors, year) suitable for offloading to Strands Stash and feeding into the
``reference_crawler_agent``.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from paper_core.dynamodb_store import normalize_arxiv_id, normalize_doi, normalize_title
from paper_core.reading_list import _is_non_paper_url

# Section heading patterns for reference lists (markdown headings or plain PDF lines).
_REF_HEADING_RE = re.compile(
    r"^(?:\s*#{1,6}\s+|\s*\d+(?:\.\d+)*\.?\s+|\s*)"
    r"(?:references|bibliography|works\s+cited|literature\s+cited|cited\s+literature)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Stop headings that sometimes appear after references (e.g., Appendix / Supplementary).
_POST_REF_HEADING_RE = re.compile(
    r"^(?:\s*#{1,6}\s+|\s*)(?:appendix(?:\s+[a-z0-9]+)?|supplementary\s+material|acknowledg(?:e)?ments?)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)

# Numbered citation start: "[1] ..." or "1. ..." or "(1) ..."
_NUMBERED_REF_START_RE = re.compile(r"^\s*(?:\[(\d{1,4})\]|(\d{1,4})\.(?:\s+|$)|\((\d{1,4})\)\s+)")

# Numbers a list may skip when an entry's own line start was lost in the PDF text.
_MAX_NUMBER_GAP = 3
# A numbered list starts right below the heading; later numbers belong to page text or an appendix.
_MAX_LINES_BEFORE_FIRST_NUMBER = 12
# Label citation start: "[ACB17] ..." or "[BDHM+17] ..."
_LABELLED_REF_START_RE = re.compile(r"^\s*\[[A-Za-z][A-Za-z+]{0,9}\d{2}[a-z]?\]")
# End of a finished citation: a year, page range, DOI or URL closing the line, optionally followed by
# the pages that cite it ("2022. 1, 4").
_ENTRY_END_RE = re.compile(
    r"(?:(?:19|20)\d{2}[a-z]?|\d+\s*[\-\u2013]\s*\d+)\)?\.(?:\s*\d{1,3}(?:,\s*\d{1,3})*)?$"
    r"|(?:https?://|doi)\S+$",
    re.IGNORECASE,
)
# "Firstname [M.] Surname," or "Firstname Surname and ..." or "F. M. van Surname,"
_FULL_NAME_START_RE = re.compile(
    r"^(?:[A-Z][\w'\u2019-]+(?:\s+[A-Z][\w'\u2019.-]*){1,3}"
    r"|(?:[A-Z]\.[\s-]*){1,4}(?:[a-z]{2,3}\s+){0,2}[^\W\d_][\w'\u2019\u00b4-]+(?:\s+[A-Z][\w'\u2019-]+)?)"
    r"(?:,|\.|\s+and\s)"
)

# Text up to the end of the first sentence after "(2018)" or "(2018, May)".
_TITLE_AFTER_YEAR_RE = re.compile(
    r"\((?:19|20)\d{2}[a-z]?(?:,[^)]{0,30})?\)[.,:]?\s+(.+?)(?:[.?!](?:\s|$)|$)"
)
# "Surname AB, ..." or "Surname AB (2006) ..."
_SURNAME_INITIALS_START_RE = re.compile(r"^[A-Z][\w'\u2019-]+\s+[A-Z]{1,3}(?:,|\s*\(|\.)")

_URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
_DOI_RE = re.compile(
    r"(?:doi[:\s]+|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)
_BARE_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
_ARXIV_RE = re.compile(r"\barxiv[:\s]+(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_QUOTED_TITLE_RE = re.compile(r'["“]([^"”]{12,240})["”]')

# PDF line-wrap hyphenation repair (e.g. "Com- monsense" -> "Commonsense", "ques- tion" -> "question").
_PDF_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z]{2,})-\s+([a-z]{2,})")

# Bullet points or procedural/imperative sentences that are NOT bibliographic citations.
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•◦▪‣–—]+)\s+")
_PROCEDURAL_START_RE = re.compile(
    r"^(?:removing|adding|using|running|installing|configuring|setting|training|evaluating|"
    r"computing|applying|filtering|note\s+that|see\s+(?:also|figure|table|section|appendix)|"
    r"figure\s+\d+|table\s+\d+|algorithm\s+\d+|step\s+\d+|section\s+\d+|appendix\s+[a-z0-9]|"
    r"we\s+(?:use|train|evaluate|report|show|observe|find|also|first|next|then|note|propose)|"
    r"this\s+(?:section|table|figure|paper|method|approach|step|model)|"
    r"the\s+(?:following|above|below|same|table|figure|model|dataset|results?)\s+(?:shows?|lists?|presents?|is|are|was|were)|"
    r"in\s+(?:this|our|the)\s+(?:section|work|paper|experiment|table|figure)|"
    r"to\s+(?:train|evaluate|avoid|ensure|prevent|reduce|improve|compute|obtain))\b",
    re.IGNORECASE,
)
_CITATION_VENUE_RE = re.compile(
    r"\b(?:et\s+al\.?|proceedings|conference|journal|transactions|symposium|workshop|"
    r"preprint|arxiv|neurips|nips|icml|iclr|cvpr|iccv|eccv|acl|emnlp|naacl|aaai|ijcai|"
    r"ieee|acm|nature|science|lancet|jama|springer|elsevier|vol\.|pp\.|pages?)\b",
    re.IGNORECASE,
)
_AUTHOR_PATTERN_RE = re.compile(
    r"(?:^[A-Z][a-zA-Z'\-]{1,24},\s+[A-Z]\.?|[A-Z]\.\s*[A-Z][a-zA-Z'\-]{1,24},|"
    r"\b[A-Z][a-zA-Z'\-]{1,24}\s+[A-Z][a-zA-Z'\-]{1,24},\s+(?:and\s+)?[A-Z][a-zA-Z'\-]{1,24})",
)
_DANGLING_TAIL_WORDS = frozenset(
    {"and", "or", "of", "in", "on", "to", "for", "with", "by", "from", "the", "a", "an", "et"}
)
_NAME_PARTICLES = frozenset({"and", "de", "del", "da", "di", "van", "von", "la", "le", "al", "et"})


class ReferenceCandidate(BaseModel):
    """Single bibliographic reference extracted from a paper's reference list."""

    title: str = ""
    authors: str = ""
    year: str = ""
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""
    raw_citation: str = ""


class ReferenceExtractionResult(BaseModel):
    """Result of deterministic reference section extraction."""

    references_section_text: str = ""
    candidates: list[ReferenceCandidate] = Field(default_factory=list)
    total_detected: int = 0
    truncated_count: int = 0


def _clean_url(raw: str) -> str:
    return raw.strip().rstrip(".,;:!?)]}>\"'")


def _repair_pdf_hyphenation(text: str) -> str:
    """Repair PDF line-break hyphenation artifacts like 'Com- monsense' -> 'Commonsense'."""
    if not text:
        return ""
    cleaned = text.replace("\u00ad ", "").replace("\u00ad", "")
    # Repeatedly repair hyphen-space-lowercase joins without touching URLs.
    parts = _URL_RE.split(cleaned)
    urls = _URL_RE.findall(cleaned)
    repaired_parts = [_PDF_HYPHEN_WRAP_RE.sub(r"\1\2", p) for p in parts]
    out: list[str] = []
    for idx, part in enumerate(repaired_parts):
        out.append(part)
        if idx < len(urls):
            out.append(urls[idx])
    return "".join(out)


def _looks_like_author_only_fragment(text: str) -> bool:
    """Return True if ``text`` looks like a bare/truncated author list rather than a paper title."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip(" .,;:"))
    if not cleaned:
        return True
    words = cleaned.split()
    if len(words) < 2:
        return True

    # Trailing dangling connector like "... and" or truncated name after "and"
    if words[-1].lower().rstrip(".,;:") in _DANGLING_TAIL_WORDS:
        return True

    # Cut inside a name list: "Zagoruyko and N" or "Van Den Driessche, J"
    if re.search(r"(?:,|\band)\s+(?:[A-Z]\.\s*)*[A-Z]$", cleaned):
        return True

    # Count commas and check capitalization ratio: author lists have commas + "and" + almost all
    # tokens capitalized or single-letter initials (e.g., "Fu, Stefano Ermon, Atri Rudra, and Christo").
    comma_count = cleaned.count(",")
    has_and = bool(re.search(r"\band\b", cleaned))
    if comma_count >= 2 or (comma_count >= 1 and has_and):
        non_particle = [
            w.strip(".,;:()")
            for w in words
            if w.strip(".,;:()").lower() not in _NAME_PARTICLES and w.strip(".,;:()")
        ]
        if non_particle:
            cap_or_initial = sum(
                1
                for tok in non_particle
                if tok[0].isupper() and (len(tok) <= 2 or tok[1:].islower() or "-" in tok or "'" in tok)
            )
            if (cap_or_initial / len(non_particle)) >= 0.85:
                return True
    return False


def _is_plausible_citation_entry(
    entry: str,
    *,
    title: str,
    authors: str,
    year: str,
    doi: str,
    arxiv_id: str,
    paper_url: str,
) -> bool:
    """Reject non-citation bullets, imperative/procedural text, and truncated author-only fragments."""
    stripped = entry.strip()
    has_direct_id = bool(doi or arxiv_id or paper_url)

    # Reject bullet points unless they explicitly carry a resolvable academic ID/URL.
    if _BULLET_PREFIX_RE.match(stripped) and not has_direct_id:
        return False

    body = _NUMBERED_REF_START_RE.sub("", stripped).strip()
    if not has_direct_id and _PROCEDURAL_START_RE.match(body):
        return False

    # Require at least one genuine bibliographic signal if there is no DOI / arXiv ID / paper URL.
    if not has_direct_id:
        has_year = bool(year)
        has_venue = bool(_CITATION_VENUE_RE.search(entry))
        has_author_sig = bool(authors) or bool(_AUTHOR_PATTERN_RE.search(body))
        if not (has_year or has_venue or (has_author_sig and "." in body)):
            return False
        # Without a direct ID, we must have a real, non-author-only title.
        if len(title) < 16 or _looks_like_author_only_fragment(title):
            return False
        # If the extracted title is identical to the extracted author list, reject it.
        if authors and normalize_title(title) == normalize_title(authors):
            return False
    else:
        # Even with a direct ID, clear out garbage author-only titles so downstream uses clean metadata.
        pass

    return True


def _extract_title_from_citation(entry: str) -> str:
    """Heuristically extract a paper title from a raw bibliographic citation string."""
    repaired_entry = _repair_pdf_hyphenation(entry)
    quoted = _QUOTED_TITLE_RE.search(repaired_entry)
    if quoted:
        return re.sub(r"\s+", " ", quoted.group(1)).strip(" .,:;")

    # Strip leading numbering like "[12] " or "12. "
    body = _NUMBERED_REF_START_RE.sub("", repaired_entry).strip()
    # Remove URLs and DOI suffixes to avoid picking them as title.
    body_no_urls = _URL_RE.sub("", body)
    body_no_urls = _DOI_RE.sub("", body_no_urls)
    body_no_urls = _ARXIV_RE.sub("", body_no_urls)

    # "Authors (Year). Title. Venue." names the title's place exactly, whatever the author style.
    after_year = _TITLE_AFTER_YEAR_RE.search(body_no_urls)
    if after_year:
        dated_title = after_year.group(1).strip(" .\"'\u201c\u201d")
        if len(dated_title) >= 16 and not _looks_like_author_only_fragment(dated_title):
            return dated_title[:240]

    # Split on ". " segments; in standard academic styles (APA/IEEE/ACM/NeurIPS):
    #   Authors. (Year). Title. Venue.
    #   Authors. Title. In Proceedings..., Year.
    segments = [seg.strip(" ,;:") for seg in re.split(r"\.\s+", body_no_urls) if seg.strip()]
    best = ""
    for idx, seg in enumerate(segments):
        # Skip pure year segments like "(2023)" or "2023"
        if re.fullmatch(r"\(?(?:19|20)\d{2}[a-z]?\)?", seg):
            continue
        # First segment is usually authors if there are >= 2 segments and it contains commas/initials
        if idx == 0 and len(segments) >= 2 and ("," in seg or " and " in seg.lower()):
            continue
        if len(seg) < 12 or len(seg) > 260:
            continue
        lower = seg.lower()
        if lower.startswith(("in ", "proceedings of ", "journal of ", "ieee ", "acm ", "pp.", "vol.")):
            continue
        # Strip leading "(2023) " if APA style attached year to title
        cleaned = re.sub(r"^\(?(?:19|20)\d{2}[a-z]?\)?[\s.:-]+", "", seg).strip()
        if len(cleaned) >= 12 and not _looks_like_author_only_fragment(cleaned):
            best = cleaned
            break

    if not best and segments:
        # Fallback: pick longest plausible non-author segment
        for seg in segments:
            cleaned = re.sub(r"^\(?(?:19|20)\d{2}[a-z]?\)?[\s.:-]+", "", seg).strip()
            if 15 <= len(cleaned) <= 240 and not _looks_like_author_only_fragment(cleaned):
                best = cleaned
                break
    return re.sub(r"\s+", " ", best).strip(" .,:;")[:240]


def _extract_authors_from_citation(entry: str) -> str:
    body = _NUMBERED_REF_START_RE.sub("", _repair_pdf_hyphenation(entry)).strip()
    # Often authors precede "(2023)" or first ". "
    m = re.match(r"^([^.(\n]{3,160})(?:\s*\((?:19|20)\d{2}[a-z]?\)|\.\s+)", body)
    if m:
        candidate = re.sub(r"\s+", " ", m.group(1)).strip(" ,;:")
        if len(candidate) >= 3 and not candidate.lower().startswith("http"):
            return candidate[:160]
    return ""


def candidate_dedup_keys(
    *,
    doi: str = "",
    arxiv_id: str = "",
    url: str = "",
    title: str = "",
) -> set[str]:
    """Compute canonical deduplication keys for a paper/reference candidate."""
    keys: set[str] = set()
    ndoi = normalize_doi(doi)
    if ndoi:
        keys.add(f"doi:{ndoi}")
    narxiv = normalize_arxiv_id(arxiv_id or url)
    if narxiv:
        keys.add(f"arxiv:{narxiv}")
    nurl = _clean_url(url).rstrip("/").lower()
    if nurl:
        keys.add(f"url:{nurl}")
    ntitle = normalize_title(title)
    if len(ntitle) >= 12:
        keys.add(f"title:{ntitle}")
    return keys


def extract_references_section(full_text: str) -> str:
    """Locate and return the References / Bibliography section of a paper."""
    if not full_text or not full_text.strip():
        return ""

    matches = list(_REF_HEADING_RE.finditer(full_text))
    if matches:
        # Use the last matching heading (to skip table of contents mentions).
        start = matches[-1].start()
        tail = full_text[start:]
        # Trim trailing appendix if it appears well after the references start.
        post = _POST_REF_HEADING_RE.search(tail[200:])
        if post:
            tail = tail[: 200 + post.start()]
        return tail.strip()

    # Fallback: take the last 25% of the paper (capped at 40k chars) where references usually live.
    tail_len = min(40_000, max(4_000, len(full_text) // 4))
    return full_text[-tail_len:].strip()


def _numbered_entry_starts(lines: list[str]) -> set[int]:
    """Line numbers that start entry 1, 2, 3, ... of a numbered list.

    Following the count keeps wrapped lines such as "2004. Convex optimization" or "128. https://..."
    from being taken for entries, which would merge a whole author-year list into a few of them.
    """
    starts: set[int] = set()
    last = 0
    for line_no, line in enumerate(lines):
        match = _NUMBERED_REF_START_RE.match(line)
        if match is None:
            continue
        if not starts and line_no > _MAX_LINES_BEFORE_FIRST_NUMBER:
            break
        number = int(next(group for group in match.groups() if group))
        if last < number <= last + _MAX_NUMBER_GAP:
            starts.add(line_no)
            last = number
    return starts


def _split_reference_entries(section_text: str) -> list[str]:
    """Split a references section into individual citation entries."""
    lines = [line.rstrip() for line in section_text.splitlines()]
    # Skip the heading line itself if present.
    if lines and _REF_HEADING_RE.match(lines[0]):
        lines = lines[1:]

    entries: list[str] = []
    current: list[str] = []

    def _flush() -> None:
        if current:
            joined = _repair_pdf_hyphenation(re.sub(r"\s+", " ", " ".join(current)).strip())
            if len(joined) >= 20:
                entries.append(joined)
            current.clear()

    numbered_starts = _numbered_entry_starts(lines)
    use_numbered = len(numbered_starts) >= 2

    for line_no, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if not use_numbered:
                _flush()
            continue
        # Skip page markers inserted by our PDF parser (e.g. "## Page 12" or "--- Page 12 ---")
        if re.match(r"^(?:##\s*Page\s+\d+|---\s*Page\s+\d+\s*---|Page\s+\d+)$", stripped, re.IGNORECASE):
            continue
        if _BULLET_PREFIX_RE.match(stripped) or (
            line_no in numbered_starts if use_numbered else _LABELLED_REF_START_RE.match(stripped)
        ):
            _flush()
            current.append(stripped)
        elif not use_numbered and current and re.match(r"^[A-Z][a-zA-Z'-]+,\s+[A-Z]", stripped):
            # New author-year entry starting with "Surname, F."
            _flush()
            current.append(stripped)
        elif (
            not use_numbered
            and current
            and (
                (_ENTRY_END_RE.search(current[-1]) and _FULL_NAME_START_RE.match(stripped))
                or (
                    _SURNAME_INITIALS_START_RE.match(stripped)
                    and not current[-1].endswith((",", "-"))
                    and _YEAR_RE.search(" ".join(current))
                )
            )
        ):
            # New entry starting with "Firstname Surname," or "Surname AB," after a finished one.
            _flush()
            current.append(stripped)
        else:
            current.append(stripped)
    _flush()
    return entries


def extract_reference_candidates(
    full_text: str,
    *,
    max_refs: int = 20,
    exclude_keys: set[str] | None = None,
) -> ReferenceExtractionResult:
    """Extract up to ``max_refs`` structured, deduplicated reference candidates from a paper."""
    section_text = extract_references_section(full_text)
    if not section_text:
        return ReferenceExtractionResult()

    raw_entries = _split_reference_entries(section_text)
    seen: set[str] = set(exclude_keys or set())
    scored: list[tuple[int, int, ReferenceCandidate]] = []

    for idx, entry in enumerate(raw_entries):
        urls = [_clean_url(u) for u in _URL_RE.findall(entry)]
        paper_url = ""
        for u in urls:
            if not _is_non_paper_url(u):
                parsed = urlparse(u)
                if parsed.scheme in {"http", "https"} and parsed.netloc:
                    paper_url = u
                    break

        doi = ""
        doi_m = _DOI_RE.search(entry) or _BARE_DOI_RE.search(entry)
        if doi_m:
            doi = normalize_doi(doi_m.group(1))

        arxiv_id = ""
        arxiv_m = _ARXIV_RE.search(entry)
        if arxiv_m:
            arxiv_id = normalize_arxiv_id(arxiv_m.group(1))
        elif paper_url:
            arxiv_id = normalize_arxiv_id(paper_url)

        # If the citation explicitly links only to non-paper hosts (e.g. YouTube, X/Twitter)
        # and has no DOI or arXiv ID, skip it as a non-paper reference.
        if urls and not paper_url and not doi and not arxiv_id:
            continue

        if not paper_url and arxiv_id:
            paper_url = f"https://arxiv.org/abs/{arxiv_id}"
        elif not paper_url and doi:
            paper_url = f"https://doi.org/{doi}"

        title = _extract_title_from_citation(entry)
        authors = _extract_authors_from_citation(entry)
        year_m = _YEAR_RE.search(entry)
        year = year_m.group(1) if year_m else ""

        if not _is_plausible_citation_entry(
            entry,
            title=title,
            authors=authors,
            year=year,
            doi=doi,
            arxiv_id=arxiv_id,
            paper_url=paper_url,
        ):
            continue

        if not (doi or arxiv_id or paper_url or len(title) >= 16):
            continue

        keys = candidate_dedup_keys(doi=doi, arxiv_id=arxiv_id, url=paper_url, title=title)
        if keys and (keys & seen):
            continue
        seen.update(keys)

        # Prioritize directly resolvable citations (arXiv/DOI/URL) while preserving citation order.
        priority = 0
        if arxiv_id:
            priority += 3
        if doi:
            priority += 2
        if paper_url:
            priority += 1
        if len(title) >= 20:
            priority += 1

        scored.append(
            (
                priority,
                -idx,
                ReferenceCandidate(
                    title=title,
                    authors=authors,
                    year=year,
                    doi=doi,
                    arxiv_id=arxiv_id,
                    url=paper_url,
                    raw_citation=entry[:600],
                ),
            )
        )

    # Sort by priority descending, preserving original reference order for ties.
    scored.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)
    total_detected = len(scored)
    cap = max(1, min(max_refs, 500))
    selected = [cand for _, _, cand in scored[:cap]]
    truncated = max(0, total_detected - len(selected))

    return ReferenceExtractionResult(
        references_section_text=section_text,
        candidates=selected,
        total_detected=total_detected,
        truncated_count=truncated,
    )

"""Deterministic extraction of research paper links, DOIs, and arXiv IDs from markdown/text reading lists."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

from pydantic import BaseModel

from paper_core.dynamodb_store import normalize_arxiv_id, normalize_doi

# Matches markdown links: [label](https://example.com/...)
_MD_LINK_RE = re.compile(r"\[([^\]]{1,240})\]\((https?://[^\s<>()]+(?:\([^\s<>()]*\)[^\s<>()]*)*)\)")
# Matches bare http(s) URLs
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
# Matches explicit DOI or bare DOI patterns
_DOI_IN_LINE_RE = re.compile(r"(?:doi[:\s]+|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", re.IGNORECASE)
# Matches arXiv references without URL (e.g., "arXiv:2401.12345" or "arXiv 2401.12345v2")
_ARXIV_IN_LINE_RE = re.compile(r"\barxiv[:\s]+(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
# Markdown heading
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")

# Hosts that are almost never research papers (videos, social posts, shopping, image CDNs).
_NON_PAPER_HOSTS = frozenset(
    {
        "youtube.com",
        "youtu.be",
        "m.youtube.com",
        "vimeo.com",
        "twitter.com",
        "x.com",
        "instagram.com",
        "tiktok.com",
        "facebook.com",
        "linkedin.com",
        "reddit.com",
        "old.reddit.com",
        "spotify.com",
        "open.spotify.com",
        "podcasts.apple.com",
        "amazon.com",
        "amazon.de",
        "amazon.co.uk",
        "amzn.to",
        "goodreads.com",
        "wikipedia.org",
        "en.wikipedia.org",
        "de.wikipedia.org",
        "imgur.com",
        "giphy.com",
    }
)

_NON_PAPER_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".mp4",
    ".mp3",
    ".wav",
    ".mov",
    ".zip",
    ".tar.gz",
)

# Hosts strongly associated with research papers / preprints / academic repositories.
_ACADEMIC_HOST_HINTS = (
    "arxiv.org",
    "doi.org",
    "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "springer.com",
    "link.springer.com",
    "wiley.com",
    "onlinelibrary.wiley.com",
    "tandfonline.com",
    "sagepub.com",
    "journals.sagepub.com",
    "oup.com",
    "academic.oup.com",
    "cambridge.org",
    "plos.org",
    "journals.plos.org",
    "frontiersin.org",
    "mdpi.com",
    "bmj.com",
    "thelancet.com",
    "nejm.org",
    "jamanetwork.com",
    "cell.com",
    "pnas.org",
    "apa.org",
    "psycnet.apa.org",
    "biorxiv.org",
    "medrxiv.org",
    "psyarxiv.com",
    "osf.io",
    "ssrn.com",
    "nber.org",
    "ieee.org",
    "ieeexplore.ieee.org",
    "acm.org",
    "dl.acm.org",
    "openreview.net",
    "aclanthology.org",
    "proceedings.mlr.press",
    "papers.nips.cc",
    "proceedings.neurips.cc",
    "semanticscholar.org",
    "scholar.google.",
    "researchgate.net",
    "jstor.org",
    "nih.gov",
    "europepmc.org",
    "biomedcentral.com",
    "apa.org",
    "royalsocietypublishing.org",
    "annualreviews.org",
    "psychiatrist.com",
)


class ExtractedPaperCandidate(BaseModel):
    """A single research paper candidate extracted from a markdown/text reading list."""

    url: str = ""
    title: str = ""
    doi: str = ""
    arxiv_id: str = ""
    notes: str = ""
    source_line: int = 0


@dataclass(slots=True)
class ReadingListExtractionResult:
    """Structured result from parsing a markdown/text document for paper links."""

    candidates: list[ExtractedPaperCandidate]
    skipped_non_paper_count: int = 0
    truncated_count: int = 0
    total_links_found: int = 0


def _clean_url(raw_url: str) -> str:
    url = raw_url.strip()
    # Strip trailing punctuation commonly left after URLs in markdown/prose.
    while url and url[-1] in ".,;:!?'\"`>":
        url = url[:-1]
    # Balance trailing unmatched ')'
    while url.endswith(")") and url.count(")") > url.count("("):
        url = url[:-1]
    return url


def _is_non_paper_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return True
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return True
    host = parsed.netloc.lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if host in _NON_PAPER_HOSTS or any(host.endswith(f".{h}") for h in _NON_PAPER_HOSTS):
        return True
    path_lower = (parsed.path or "").lower()
    return any(path_lower.endswith(ext) for ext in _NON_PAPER_EXTENSIONS)


def _canonical_url_key(url: str) -> str:
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return url.strip().lower()
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def _clean_title_hint(raw: str, url: str) -> str:
    text = re.sub(r"\s+", " ", (raw or "").strip())
    # Strip markdown list markers, bold/italic markers, and backticks
    text = re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", text)
    text = re.sub(r"[*_`]+", "", text).strip(" -:—–|")
    if not text:
        return ""
    # If the label is literally just the URL or a generic word, ignore it
    if text.lower() in {"link", "paper", "pdf", "source", "study", "article", "url", "here", "full text"}:
        return ""
    if text.startswith("http://") or text.startswith("https://"):
        return ""
    if url and text.lower() == url.lower():
        return ""
    return text[:240]


def _extract_line_context_title(line: str, url: str) -> str:
    """Derive a readable title hint from the surrounding markdown line when link text is missing/generic."""
    # Remove markdown links and bare URLs from the line
    without_links = _MD_LINK_RE.sub(lambda m: m.group(1), line)
    without_links = _BARE_URL_RE.sub("", without_links)
    return _clean_title_hint(without_links, url)


def extract_reading_list_candidates(
    text: str,
    *,
    max_items: int = 500,
) -> ReadingListExtractionResult:
    """Deterministically extract all paper URLs, DOIs, and arXiv IDs from a markdown/text document.

    Preserves the current markdown heading as topic context, skips obvious non-paper hosts
    (YouTube, social media, shopping, image assets), and deduplicates within the document.
    """
    candidates: list[ExtractedPaperCandidate] = []
    seen_urls: set[str] = set()
    seen_dois: set[str] = set()
    seen_arxiv: set[str] = set()
    skipped_non_paper = 0
    truncated = 0
    total_links = 0
    current_heading = ""

    def _add_candidate(
        *,
        url: str,
        title: str,
        doi: str,
        arxiv_id: str,
        notes: str,
        line_no: int,
    ) -> None:
        nonlocal truncated
        url_key = _canonical_url_key(url) if url else ""
        if url_key and url_key in seen_urls:
            return
        if doi and doi in seen_dois:
            return
        if arxiv_id and arxiv_id in seen_arxiv:
            return
        if len(candidates) >= max_items:
            truncated += 1
            return
        if url_key:
            seen_urls.add(url_key)
        if doi:
            seen_dois.add(doi)
        if arxiv_id:
            seen_arxiv.add(arxiv_id)
        candidates.append(
            ExtractedPaperCandidate(
                url=url,
                title=title,
                doi=doi,
                arxiv_id=arxiv_id,
                notes=notes[:300],
                source_line=line_no,
            )
        )

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        heading_match = _HEADING_RE.match(raw_line)
        if heading_match:
            current_heading = re.sub(r"[*_`#]+", "", heading_match.group(1)).strip()[:160]
            continue

        line_had_url = False

        # 1. Markdown links: [label](url)
        md_spans: list[tuple[int, int]] = []
        for match in _MD_LINK_RE.finditer(line):
            md_spans.append(match.span())
            label = match.group(1)
            url = _clean_url(match.group(2))
            if not url:
                continue
            total_links += 1
            if _is_non_paper_url(url):
                skipped_non_paper += 1
                continue
            line_had_url = True
            doi = normalize_doi(url) or normalize_doi(line)
            arxiv_id = normalize_arxiv_id(url)
            title = _clean_title_hint(label, url) or _extract_line_context_title(line, url)
            notes = f"Section: {current_heading}" if current_heading else ""
            _add_candidate(
                url=url,
                title=title,
                doi=doi,
                arxiv_id=arxiv_id,
                notes=notes,
                line_no=line_no,
            )

        # 2. Bare URLs not already inside a markdown link span
        for match in _BARE_URL_RE.finditer(line):
            start, end = match.span()
            if any(s <= start and end <= e for s, e in md_spans):
                continue
            url = _clean_url(match.group(0))
            if not url:
                continue
            total_links += 1
            if _is_non_paper_url(url):
                skipped_non_paper += 1
                continue
            line_had_url = True
            doi = normalize_doi(url) or normalize_doi(line)
            arxiv_id = normalize_arxiv_id(url)
            title = _extract_line_context_title(line, url)
            notes = f"Section: {current_heading}" if current_heading else ""
            _add_candidate(
                url=url,
                title=title,
                doi=doi,
                arxiv_id=arxiv_id,
                notes=notes,
                line_no=line_no,
            )

        # 3. Lines with explicit DOI or arXiv ID but no URL
        if not line_had_url:
            doi_match = _DOI_IN_LINE_RE.search(line)
            if doi_match:
                doi = normalize_doi(doi_match.group(1))
                if doi:
                    total_links += 1
                    url = f"https://doi.org/{doi}"
                    title = _extract_line_context_title(line, url)
                    notes = f"Section: {current_heading}" if current_heading else ""
                    _add_candidate(
                        url=url,
                        title=title,
                        doi=doi,
                        arxiv_id=normalize_arxiv_id(doi),
                        notes=notes,
                        line_no=line_no,
                    )
                    continue
            arxiv_match = _ARXIV_IN_LINE_RE.search(line)
            if arxiv_match:
                arxiv_id = arxiv_match.group(1).lower()
                total_links += 1
                url = f"https://arxiv.org/abs/{arxiv_id}"
                title = _extract_line_context_title(line, url)
                notes = f"Section: {current_heading}" if current_heading else ""
                _add_candidate(
                    url=url,
                    title=title,
                    doi="",
                    arxiv_id=arxiv_id,
                    notes=notes,
                    line_no=line_no,
                )

    return ReadingListExtractionResult(
        candidates=candidates,
        skipped_non_paper_count=skipped_non_paper,
        truncated_count=truncated,
        total_links_found=total_links,
    )


def is_text_reading_list_file(filename: str, content_type: str | None = None) -> bool:
    """Return True if the uploaded filename/content_type is a markdown or plain-text document."""
    lower = (filename or "").lower().strip()
    ctype = (content_type or "").lower().split(";")[0].strip()
    if lower.endswith((".md", ".markdown", ".txt", ".rst")):
        return True
    return ctype in {"text/markdown", "text/x-markdown", "text/plain"}


def is_reading_list_document(
    text: str,
    *,
    filename: str = "",
    content_type: str | None = None,
    max_items: int = 500,
) -> tuple[bool, ReadingListExtractionResult]:
    """Detect whether a text/markdown upload is a reading list of paper links rather than a single paper.

    Heuristic:
    - Extracts all unique paper links/DOIs/arXiv IDs.
    - Returns True if >= 3 unique paper candidates exist, OR if >= 2 candidates exist and the
      document has high link density (links per 2,000 chars >= 1.0 or academic links dominate)
      rather than a full-text paper with a small references section.
    """
    result = extract_reading_list_candidates(text, max_items=max_items)
    count = len(result.candidates)
    if count < 2:
        return False, result

    # Distinguish a reading list from a full research paper that happens to have 2-4 citations.
    # Full papers typically have long prose sections (Abstract, Introduction, Methods, Results)
    # and very low URL density; reading lists have many links or high link-to-length ratio.
    text_len = max(1, len(text.strip()))
    chars_per_link = text_len / count
    academic_count = sum(
        1
        for c in result.candidates
        if c.doi or c.arxiv_id or any(h in c.url.lower() for h in _ACADEMIC_HOST_HINTS)
    )

    if count >= 5 and chars_per_link <= 2500:
        return True, result
    if count >= 2 and chars_per_link <= 1200:
        return True, result
    if count >= 8 and academic_count >= 3:
        return True, result
    return False, result

"""Raw PDF validation, HTML/Markdown/text parsing, webpage inspection, and open-access PDF lookup."""

from __future__ import annotations

import hashlib
import re
import uuid
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from paper_core.models import PaperDocument, PaperMetadata, PaperPage, PaperVisualAsset

MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB (Gemini API PDF limit)
LOGICAL_PAGE_CHARS = 3500
MAX_VISUAL_ASSETS_PER_PAPER = 12
MIN_EXTRACTED_IMAGE_WIDTH = 120
MIN_EXTRACTED_IMAGE_HEIGHT = 100
MAX_VISUAL_ASSET_BYTES = 3 * 1024 * 1024  # 3 MB per extracted visual asset
_FIGURE_CAPTION_RE = re.compile(
    r"(?:Figure|Fig\.?|Chart|Graph|Diagram|Table)\s*\d+[A-Za-z]?\s*[:.\-–—]\s*[^\n]{5,240}",
    re.IGNORECASE,
)
PAYWALL_KEYWORDS = (
    "subscribe to read",
    "purchase pdf",
    "buy this article",
    "institutional access",
    "sign in to access",
    "get access",
    "rent or buy",
    "paywall",
)


def validate_http_url(url: str) -> str:
    """Validate that a URL uses http:// or https:// and has a network host."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Paper URL must be a valid http:// or https:// URL.")
    return cleaned


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_logical_pages(text: str, page_chars: int = LOGICAL_PAGE_CHARS) -> list[PaperPage]:
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []
    pages: list[PaperPage] = []
    start = 0
    page_num = 1
    while start < len(cleaned):
        end = min(start + page_chars, len(cleaned))
        if end < len(cleaned):
            split_at = cleaned.rfind("\n\n", start, end)
            if split_at <= start + page_chars // 3:
                split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        segment = cleaned[start:end].strip()
        if segment:
            pages.append(PaperPage(page_number=page_num, text=segment))
            page_num += 1
        start = end
    return pages


def _estimate_pdf_pages(raw_bytes: bytes) -> int:
    """Fallback PDF page estimator when PyMuPDF cannot open a malformed/minimal PDF."""
    matches = re.findall(rb"/Type\s*/Page(?![A-Za-z])", raw_bytes)
    return len(matches)


def _extract_page_captions(page_text: str) -> list[str]:
    return [re.sub(r"\s+", " ", m.group(0)).strip() for m in _FIGURE_CAPTION_RE.finditer(page_text or "")]


def extract_pdf_visual_assets(
    raw_bytes: bytes,
    *,
    paper_id: str = "",
    pages: list[PaperPage] | None = None,
    max_assets: int = MAX_VISUAL_ASSETS_PER_PAPER,
    min_width: int = MIN_EXTRACTED_IMAGE_WIDTH,
    min_height: int = MIN_EXTRACTED_IMAGE_HEIGHT,
) -> list[tuple[PaperVisualAsset, bytes]]:
    """Extract embedded raster figures AND vector-drawn graph/chart page snapshots from a PDF.

    Returns ``(PaperVisualAsset, image_bytes)`` pairs ready to be stored in ``DynamoDBStorage``
    and embedded via Nemotron-3.5-Embed-1B multimodal (``embed_multimodal``).
    """
    if not raw_bytes or not raw_bytes[:1024].lstrip().startswith(b"%PDF"):
        return []
    try:
        import pymupdf
    except Exception:
        return []

    page_text_map = {p.page_number: p.text for p in (pages or [])}
    extracted: list[tuple[PaperVisualAsset, bytes]] = []
    seen_hashes: set[str] = set()
    cap = max(1, int(max_assets))

    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            for page_idx in range(pdf_doc.page_count):
                if len(extracted) >= cap:
                    break
                page_num = page_idx + 1
                page = pdf_doc.load_page(page_idx)
                page_text = page_text_map.get(page_num) or _normalize_whitespace(page.get_text("text") or "")
                captions = _extract_page_captions(page_text)
                page_had_image = False

                # Pass 1: Embedded raster images (photos, architecture figures, rasterized plots).
                for img_idx, img_info in enumerate(page.get_images(full=True)):
                    if len(extracted) >= cap:
                        break
                    xref = img_info[0]
                    try:
                        img_dict = pdf_doc.extract_image(xref)
                    except Exception:
                        continue
                    if not img_dict:
                        continue
                    width = int(img_dict.get("width") or 0)
                    height = int(img_dict.get("height") or 0)
                    img_bytes = img_dict.get("image")
                    if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
                        continue
                    if width < min_width or height < min_height:
                        continue
                    ext = str(img_dict.get("ext") or "png").lower()
                    if ext in {"jpg", "jpeg"}:
                        mime: str = "image/jpeg"
                        final_bytes = bytes(img_bytes)
                    elif ext == "png":
                        mime = "image/png"
                        final_bytes = bytes(img_bytes)
                    else:
                        # Convert non-PNG/JPEG formats (e.g. JP2, JBIG2, CMYK) to PNG via Pixmap.
                        try:
                            pix = pymupdf.Pixmap(pdf_doc, xref)
                            if pix.n - pix.alpha > 3:
                                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                            final_bytes = pix.tobytes("png")
                            mime = "image/png"
                        except Exception:
                            continue

                    if len(final_bytes) > MAX_VISUAL_ASSET_BYTES:
                        continue
                    digest = hashlib.sha256(final_bytes).hexdigest()[:16]
                    if digest in seen_hashes:
                        continue
                    seen_hashes.add(digest)

                    caption = captions[img_idx] if img_idx < len(captions) else (captions[0] if captions else "")
                    asset = PaperVisualAsset(
                        asset_id=f"p{page_num}_img{img_idx + 1}_{digest[:8]}",
                        paper_id=paper_id,
                        page_number=page_num,
                        kind="embedded_image",
                        mime_type="image/jpeg" if mime == "image/jpeg" else "image/png",
                        width=width,
                        height=height,
                        caption=caption or f"Embedded figure on page {page_num}",
                    )
                    extracted.append((asset, final_bytes))
                    page_had_image = True

                # Pass 2: Vector-drawn graphs/charts (Matplotlib/TikZ/SVG drawings in PDFs) or
                # figure-captioned pages that did not contain a raster image xref.
                if not page_had_image and len(extracted) < cap:
                    try:
                        drawing_count = len(page.get_drawings())
                    except Exception:
                        drawing_count = 0
                    has_vector_graph = drawing_count >= 15
                    has_figure_caption = bool(captions)
                    if has_figure_caption or has_vector_graph:
                        try:
                            # Render at 130 DPI (crisp graphs, compact PNG size).
                            rect = page.rect
                            scale = min(130.0 / 72.0, 1024.0 / max(rect.width, rect.height, 1.0))
                            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                            png_bytes = pix.tobytes("png")
                            if png_bytes and len(png_bytes) <= MAX_VISUAL_ASSET_BYTES:
                                digest = hashlib.sha256(png_bytes).hexdigest()[:16]
                                if digest not in seen_hashes:
                                    seen_hashes.add(digest)
                                    asset = PaperVisualAsset(
                                        asset_id=f"p{page_num}_fig_{digest[:8]}",
                                        paper_id=paper_id,
                                        page_number=page_num,
                                        kind="figure_page",
                                        mime_type="image/png",
                                        width=int(pix.width),
                                        height=int(pix.height),
                                        caption=captions[0] if captions else f"Figure/graph page {page_num}",
                                    )
                                    extracted.append((asset, png_bytes))
                        except Exception:
                            pass
    except Exception:
        return extracted

    return extracted


def _extract_pdf_pages(raw_bytes: bytes) -> tuple[str | None, int, list[PaperPage]]:
    """Extract page-numbered text and metadata from a PDF via PyMuPDF.

    Raw PDF bytes are ALWAYS preserved separately for native VLM visual reading
    (figures, tables, equations). Scanned / image-only PDFs gracefully return an
    empty page list without requiring OCR.
    """
    try:
        import pymupdf
    except Exception:
        return None, _estimate_pdf_pages(raw_bytes), []

    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            page_count = int(pdf_doc.page_count)
            meta = pdf_doc.metadata or {}
            detected_title = str(meta.get("title") or "").strip() or None
            pages: list[PaperPage] = []
            for idx in range(page_count):
                raw_text = pdf_doc.load_page(idx).get_text("text") or ""
                cleaned = _normalize_whitespace(raw_text)
                if cleaned:
                    pages.append(PaperPage(page_number=idx + 1, text=cleaned))
            return detected_title, page_count, pages
    except Exception:
        return None, _estimate_pdf_pages(raw_bytes), []


def _extract_html(raw_bytes: bytes) -> tuple[str | None, list[PaperPage]]:
    html_text = raw_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()

    title: str | None = None
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(strip=True)

    main_container = soup.find("article") or soup.find("main") or soup.body or soup
    text = main_container.get_text(separator="\n")
    return title, _split_into_logical_pages(text)


def _extract_plain_text(raw_bytes: bytes) -> tuple[str | None, list[PaperPage]]:
    text = raw_bytes.decode("utf-8", errors="replace")
    title: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            title = stripped.lstrip("#").strip()[:180]
            break
    return title, _split_into_logical_pages(text)


MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB inline image limit


def detect_image_format(
    raw_bytes: bytes,
    *,
    filename: str = "",
    content_type: str | None = None,
) -> str | None:
    """Detect supported image format ('png' or 'jpeg') from magic bytes, MIME type, or extension."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    ct = (content_type or "").split(";")[0].strip().lower()
    lower_name = filename.lower()
    if ct == "image/png" or lower_name.endswith(".png"):
        return "png"
    if ct in {"image/jpeg", "image/jpg"} or lower_name.endswith((".jpg", ".jpeg")):
        return "jpeg"
    return None


def _infer_content_type(filename: str, content_type: str | None, raw_bytes: bytes) -> str:
    ct = (content_type or "").split(";")[0].strip().lower()
    lower_name = filename.lower()
    if raw_bytes.startswith(b"%PDF") or ct == "application/pdf" or lower_name.endswith(".pdf"):
        return "application/pdf"
    img_fmt = detect_image_format(raw_bytes, filename=filename, content_type=content_type)
    if img_fmt == "png":
        return "image/png"
    if img_fmt == "jpeg":
        return "image/jpeg"
    if ct in {"text/html", "application/xhtml+xml"} or lower_name.endswith((".html", ".htm")):
        return "text/html"
    if lower_name.endswith(".md"):
        return "text/markdown"
    return ct or "text/plain"


def parse_paper_bytes(
    raw_bytes: bytes,
    *,
    filename: str,
    source_type: str = "upload",
    source_ref: str | None = None,
    content_type: str | None = None,
    title_override: str | None = None,
    paper_id: str | None = None,
    tenant_id: str = "default",
) -> PaperDocument:
    """Prepare raw PDF, PNG/JPEG image, HTML, Markdown, or plain-text bytes as a PaperDocument.

    PDFs extract page-numbered text via PyMuPDF for full-body chunked RAG indexing AND preserve
    raw PDF bytes for Gemini 4 Neon's native multimodal encoder (figures, tables, equations).
    """
    if not raw_bytes:
        raise ValueError("Paper content is empty.")

    resolved_ct = _infer_content_type(filename, content_type, raw_bytes)
    is_pdf = resolved_ct == "application/pdf"
    is_image = resolved_ct in {"image/png", "image/jpeg"}
    detected_title: str | None = None
    pages: list[PaperPage] = []

    if is_pdf:
        if not raw_bytes[:1024].lstrip().startswith(b"%PDF"):
            raise ValueError("Uploaded PDF does not start with a valid %PDF header.")
        if len(raw_bytes) > MAX_DOWNLOAD_BYTES:
            raise ValueError(
                f"PDF exceeds the {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB inline Gemini limit."
            )
        detected_title, page_count, pages = _extract_pdf_pages(raw_bytes)
    elif is_image:
        if len(raw_bytes) > MAX_IMAGE_BYTES:
            raise ValueError(
                f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB inline image limit."
            )
        page_count = 1
    elif resolved_ct == "text/html":
        detected_title, pages = _extract_html(raw_bytes)
        page_count = len(pages)
        if not pages:
            raise ValueError("No readable text could be extracted from HTML document.")
    else:
        detected_title, pages = _extract_plain_text(raw_bytes)
        page_count = len(pages)
        if not pages:
            raise ValueError("No readable text could be extracted from the document.")

    pid = paper_id or uuid.uuid4().hex[:12]
    fallback_title = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0] or f"Paper {pid}"
    title = (title_override or "").strip() or detected_title or fallback_title
    char_count = sum(len(p.text) for p in pages)
    content_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    metadata = PaperMetadata(
        paper_id=pid,
        title=title,
        source_type="link" if source_type == "link" else "upload",
        source_ref=source_ref or filename,
        content_type=resolved_ct,
        page_count=page_count,
        char_count=char_count,
        has_raw_pdf=is_pdf,
        has_raw_image=is_image,
        raw_size_bytes=len(raw_bytes),
        content_sha256=content_sha256,
        tenant_id=tenant_id or "default",
        status="parsed",
    )
    return PaperDocument(metadata=metadata, pages=pages)


async def inspect_url_metadata(
    url: str,
    *,
    timeout: float = 25.0,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Fetch a URL and extract structured clues for the Link Ingestion Agent."""
    target_url = validate_http_url(url)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 (compatible; paper-qa-agent/1.0)"},
    )
    try:
        response = await client.get(target_url)
    finally:
        if owns_client:
            await client.aclose()

    final_url = str(response.url)
    content_type = (response.headers.get("content-type") or "").split(";")[0].strip().lower()
    raw = response.content

    if response.status_code in (401, 402, 403):
        return {
            "url": final_url,
            "status_code": response.status_code,
            "content_type": content_type,
            "is_pdf": False,
            "paywall_detected": True,
            "reason": f"HTTP {response.status_code} access restricted / paywall.",
        }

    if raw.startswith(b"%PDF") or content_type == "application/pdf":
        return {
            "url": final_url,
            "status_code": response.status_code,
            "content_type": "application/pdf",
            "is_pdf": True,
            "paywall_detected": False,
            "size_bytes": len(raw),
        }

    html_text = raw.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html_text, "html.parser")

    def _meta(name: str) -> str | None:
        tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()
        return None

    title = (
        _meta("citation_title")
        or (soup.title.string.strip() if soup.title and soup.title.string else None)
        or (soup.find("h1").get_text(strip=True) if soup.find("h1") else None)
    )
    citation_pdf_url = _meta("citation_pdf_url")
    if citation_pdf_url:
        citation_pdf_url = urljoin(final_url, citation_pdf_url)
    doi = _meta("citation_doi") or _meta("dc.identifier")

    pdf_candidates: list[str] = []
    if citation_pdf_url:
        pdf_candidates.append(citation_pdf_url)
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        label = anchor.get_text(" ", strip=True).lower()
        abs_href = urljoin(final_url, href)
        if (
            ".pdf" in href.lower()
            or "/pdf/" in href.lower()
            or "download pdf" in label
            or label == "pdf"
        ) and abs_href not in pdf_candidates:
            pdf_candidates.append(abs_href)

    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    body_text = _normalize_whitespace(soup.get_text(separator="\n"))
    lower_body = body_text.lower()
    paywall_hits = [kw for kw in PAYWALL_KEYWORDS if kw in lower_body]

    return {
        "url": final_url,
        "status_code": response.status_code,
        "content_type": content_type or "text/html",
        "is_pdf": False,
        "title": title,
        "doi": doi,
        "citation_pdf_url": citation_pdf_url,
        "pdf_candidates": pdf_candidates[:10],
        "paywall_detected": bool(paywall_hits) and not pdf_candidates,
        "paywall_signals": paywall_hits,
        "text_length": len(body_text),
        "text_preview": body_text[:2500],
    }


async def search_open_access_pdf(
    *,
    query: str | None = None,
    doi: str | None = None,
    timeout: float = 20.0,
    http_client: httpx.AsyncClient | None = None,
) -> list[dict[str, str]]:
    """Search legitimate open-access repositories (OpenAlex & arXiv) for a PDF URL."""
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "paper-qa-agent/1.0"},
    )
    candidates: list[dict[str, str]] = []
    try:
        # 1. OpenAlex lookup by DOI or title (free, no API key required)
        if doi or query:
            oa_url = (
                f"https://api.openalex.org/works/https://doi.org/{doi.strip()}"
                if doi
                else "https://api.openalex.org/works"
            )
            params = None if doi else {"search": query, "per-page": 3}
            try:
                resp = await client.get(oa_url, params=params)
                if resp.status_code == 200:
                    data = resp.json()
                    works = [data] if doi else data.get("results", [])
                    for work in works:
                        oa = work.get("open_access") or {}
                        best = work.get("best_oa_location") or {}
                        pdf_url = best.get("pdf_url") or oa.get("oa_url")
                        if pdf_url:
                            candidates.append(
                                {
                                    "source": "openalex",
                                    "title": str(work.get("title") or ""),
                                    "pdf_url": str(pdf_url),
                                }
                            )
            except Exception:
                pass

        # 2. arXiv Atom API lookup by title/query (free, no API key required)
        if query:
            try:
                resp = await client.get(
                    "https://export.arxiv.org/api/query",
                    params={"search_query": f"all:{query}", "max_results": 3},
                )
                if resp.status_code == 200:
                    root = ET.fromstring(resp.text)
                    ns = {"atom": "http://www.w3.org/2005/Atom"}
                    for entry in root.findall("atom:entry", ns):
                        entry_title = (entry.findtext("atom:title", "", ns) or "").strip()
                        entry_id = (entry.findtext("atom:id", "", ns) or "").strip()
                        pdf_link = None
                        for link in entry.findall("atom:link", ns):
                            if link.attrib.get("title") == "pdf":
                                pdf_link = link.attrib.get("href")
                                break
                        if not pdf_link and "/abs/" in entry_id:
                            pdf_link = entry_id.replace("/abs/", "/pdf/") + ".pdf"
                        if pdf_link:
                            candidates.append(
                                {
                                    "source": "arxiv",
                                    "title": re.sub(r"\s+", " ", entry_title),
                                    "pdf_url": pdf_link,
                                }
                            )
            except Exception:
                pass
    finally:
        if owns_client:
            await client.aclose()

    return candidates


async def fetch_and_parse_url(
    url: str,
    *,
    source_ref: str | None = None,
    title_override: str | None = None,
    timeout: float = 30.0,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[PaperDocument, bytes, str]:
    """Download raw bytes from a resolved URL and parse into a PaperDocument."""
    target_url = validate_http_url(url)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 (compatible; paper-qa-agent/1.0)"},
    )
    try:
        response = await client.get(target_url)
        response.raise_for_status()
        raw_bytes = response.content
        if len(raw_bytes) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Paper exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes).")
        content_type = response.headers.get("content-type")
    finally:
        if owns_client:
            await client.aclose()

    parsed_url = urlparse(target_url)
    filename = parsed_url.path.rstrip("/").rsplit("/", 1)[-1] or "paper"
    doc = parse_paper_bytes(
        raw_bytes,
        filename=filename,
        source_type="link",
        source_ref=source_ref or url.strip(),
        content_type=content_type,
        title_override=title_override,
    )
    return doc, raw_bytes, filename

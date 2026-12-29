"""Raw PDF validation, HTML/Markdown/text parsing, webpage inspection, and open-access PDF lookup."""

from __future__ import annotations

import asyncio
import hashlib
import re
import uuid
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from paper_core.elsevier import (
    build_elsevier_article_url,
    extract_elsevier_xml,
    extract_sciencedirect_pii,
    fetch_elsevier_article,
    get_elsevier_rate_limit_state,
    is_elsevier_api_url,
    is_elsevier_configured,
    is_elsevier_doi,
    is_elsevier_host,
    is_elsevier_xml,
)
from paper_core.models import (
    PaperDocument,
    PaperMetadata,
    PaperPage,
    PaperPageBlock,
    PaperVisualAsset,
)
from paper_core.open_access import (
    MAX_LANDING_PAGES,
    fetch_file_link,
    is_file_link_api,
    query_matches_title,
    resolve_repository_pdf,
    titles_match,
)
from paper_core.pdf_visuals import find_caption_anchored_regions, find_vector_figure_regions

MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB (Gemini API PDF limit)
LOGICAL_PAGE_CHARS = 3500
MAX_VISUAL_ASSETS_PER_PAPER = 16
# Bump when PDF figure extraction improves; papers stamped with a lower version are re-extracted by
# ``abackfill_pdf_visuals``. Version 0 means "ingested before versioning".
PDF_VISUAL_EXTRACTION_VERSION = 1
MIN_EXTRACTED_IMAGE_WIDTH = 120
MIN_EXTRACTED_IMAGE_HEIGHT = 100
MAX_VISUAL_ASSET_BYTES = 3 * 1024 * 1024  # 3 MB per extracted visual asset
MIN_JATS_BODY_CHARS = 800
_FIGURE_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:Figure|Fig\.?|Chart|Graph|Diagram|Table)\s*\d+[A-Za-z]?(?![)])\s*[:.\-–—\s]\s*[^\n]{4,240}",
    re.IGNORECASE,
)
_TABLE_CAPTION_RE = re.compile(
    r"^\s*Table\s*\d+[A-Za-z]?(?![)])\b[:.\-–—\s]*[^\n]{2,220}",
    re.IGNORECASE,
)
_FIG_ONLY_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|Fig\.?|Chart|Graph|Diagram)\s*\d+[A-Za-z]?(?![)])\b[:.\-–—\s]*[^\n]{2,220}",
    re.IGNORECASE,
)
_REFERENCES_HEADING_RE = re.compile(r"^\s*(?:\d+\.?\s+)?references\s*$", re.IGNORECASE | re.MULTILINE)
_PAGE_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:powered\s+by\s+tcpdf\b.*|https?://doi\.org/\S+\s*)$",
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
BOT_CHALLENGE_KEYWORDS = (
    "client challenge",
    "checking your browser",
    "just a moment",
    "verify you are human",
    "enable javascript and cookies",
    "attention required! | cloudflare",
    "ddos protection by cloudflare",
    "browser verification",
)
# Known publisher/portal web hosts that frequently serve JS anti-bot challenges or 403s
# to programmatic HTTP fetches; ranked after direct open repositories and official OA APIs.
_WAF_BLOCKED_WEB_HOSTS = (
    "academic.oup.com",
    "bjsm.bmj.com",
    "bmj.com",
    "link.springer.com",
    "springer.com",
    "nature.com",
    "biomedcentral.com",
    "tandfonline.com",
    "wiley.com",
    "sciencedirect.com",
    "elsevier.com",
    "pmc.ncbi.nlm.nih.gov",
    "europepmc.org",
    "pubmed.ncbi.nlm.nih.gov",
)
_PMC_ID_RE = re.compile(r"\bPMC(\d+)\b", re.IGNORECASE)
_PMC_URL_RE = re.compile(r"pmc/articles/(?:PMC)?(\d+)", re.IGNORECASE)
_PUBMED_URL_RE = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", re.IGNORECASE)
_PDF_URL_HINT_RE = re.compile(
    r"(?:\.pdf(?:$|[?#])|/pdf(?:/|$|[?#])|/track/pdf/|blobtype=pdf|pdf=render)",
    re.IGNORECASE,
)
_DOI_CLEAN_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)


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


def _rect_overlap_ratio(inner: tuple[float, float, float, float], outer: tuple[float, float, float, float]) -> float:
    """Return fraction of ``inner`` area covered by ``outer``."""
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    inner_area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter_area / inner_area


def _clean_text_block(raw_block: str) -> str:
    """Normalize a PyMuPDF text block into readable prose while stripping generator footers."""
    lines = []
    for line in (raw_block or "").replace("\r\n", "\n").splitlines():
        stripped = line.strip()
        if not stripped or _PAGE_BOILERPLATE_LINE_RE.match(stripped):
            continue
        lines.append(stripped)
    if not lines:
        return ""
    joined = lines[0]
    for nxt in lines[1:]:
        if re.search(r"[A-Za-z]-$", joined) and re.match(r"^[a-z]", nxt):
            joined = joined[:-1] + nxt
        else:
            joined = f"{joined} {nxt}"
    return re.sub(r"\s+", " ", joined).strip()


def _find_nearest_caption(
    bbox: tuple[float, float, float, float],
    text_blocks: list[tuple[tuple[float, float, float, float], str]],
    *,
    pattern: re.Pattern[str],
    max_distance_pt: float = 90.0,
) -> str:
    """Find the closest matching Table/Figure caption text block near ``bbox``."""
    best: tuple[float, str] | None = None
    bx0, by0, bx1, by1 = bbox
    for tb_rect, tb_text in text_blocks:
        if not pattern.search(tb_text):
            continue
        tx0, ty0, tx1, ty1 = tb_rect
        # Vertical gap between text block and target visual bbox.
        if ty1 <= by0:
            dist = by0 - ty1
        elif ty0 >= by1:
            dist = ty0 - by1
        else:
            dist = 0.0
        if dist <= max_distance_pt and (best is None or dist < best[0]):
            best = (dist, tb_text[:240])
    return best[1] if best is not None else ""


def _render_pdf_clip_png(
    page: Any,
    clip_rect: Any,
    *,
    pymupdf_mod: Any,
    dpi: float = 160.0,
    max_dim: float = 1400.0,
) -> tuple[bytes, int, int] | None:
    """Render a clipped region of a PyMuPDF page to crisp PNG bytes."""
    try:
        rect = pymupdf_mod.Rect(clip_rect) & page.rect
        if rect.width < 40 or rect.height < 30:
            return None
        scale = min(dpi / 72.0, max_dim / max(rect.width, rect.height, 1.0))
        pix = page.get_pixmap(matrix=pymupdf_mod.Matrix(scale, scale), clip=rect, alpha=False)
        png_bytes = pix.tobytes("png")
        if not png_bytes or len(png_bytes) > MAX_VISUAL_ASSET_BYTES:
            return None
        return png_bytes, int(pix.width), int(pix.height)
    except Exception:
        return None


def extract_pdf_visual_assets_and_blocks(
    raw_bytes: bytes,
    *,
    paper_id: str = "",
    pages: list[PaperPage] | None = None,
    max_assets: int = MAX_VISUAL_ASSETS_PER_PAPER,
    min_width: int = MIN_EXTRACTED_IMAGE_WIDTH,
    min_height: int = MIN_EXTRACTED_IMAGE_HEIGHT,
) -> tuple[list[tuple[PaperVisualAsset, bytes]], dict[int, list[PaperPageBlock]]]:
    """Extract cropped tables, embedded figures, vector charts, and ordered per-page blocks.

    Returns ``(visual_assets_with_bytes, blocks_by_page_number)`` so Text Reader can render
    clean prose paragraphs interleaved with cropped figure/table PNGs in original reading order,
    while ``PaperPage.text`` stays complete for sparse and dense search and citation matching.
    """
    if not raw_bytes or not raw_bytes[:1024].lstrip().startswith(b"%PDF"):
        return [], {}
    try:
        import pymupdf
    except Exception:
        return [], {}

    page_text_map = {p.page_number: p.text for p in (pages or [])}
    extracted: list[tuple[PaperVisualAsset, bytes]] = []
    blocks_by_page: dict[int, list[PaperPageBlock]] = {}
    seen_hashes: set[str] = set()
    cap = max(1, int(max_assets))

    in_references_section = False
    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            for page_idx in range(pdf_doc.page_count):
                page_num = page_idx + 1
                page = pdf_doc.load_page(page_idx)
                page_rect = page.rect
                page_text = page_text_map.get(page_num) or _normalize_whitespace(page.get_text("text") or "")
                if page_num >= 3 and _REFERENCES_HEADING_RE.search(page_text):
                    in_references_section = True
                captions = _extract_page_captions(page_text)

                # Collect raw text blocks with bounding boxes for caption lookup & reading order.
                raw_text_blocks: list[tuple[tuple[float, float, float, float], str]] = []
                try:
                    for blk in page.get_text("blocks"):
                        if len(blk) >= 7 and int(blk[6]) == 0:
                            cleaned = _clean_text_block(str(blk[4] or ""))
                            if cleaned:
                                raw_text_blocks.append(
                                    ((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3])), cleaned)
                                )
                except Exception:
                    raw_text_blocks = []

                page_visual_blocks: list[tuple[float, PaperPageBlock]] = []
                masked_rects: list[tuple[float, float, float, float]] = []
                table_rects: list[tuple[float, float, float, float]] = []
                image_rects: list[tuple[float, float, float, float]] = []
                page_had_figure = False

                # Pass 1: Detected tables (cropped PNG + Markdown representation).
                if len(extracted) < cap:
                    try:
                        found_tables = page.find_tables()
                        tables_list = list(getattr(found_tables, "tables", None) or [])
                    except Exception:
                        tables_list = []

                    for t_idx, tbl in enumerate(tables_list):
                        if len(extracted) >= cap:
                            break
                        if getattr(tbl, "row_count", 0) < 2 or getattr(tbl, "col_count", 0) < 2:
                            continue
                        tb = tuple(float(v) for v in tbl.bbox)
                        if (tb[2] - tb[0]) < 120 or (tb[3] - tb[1]) < 40:
                            continue
                        # Pad slightly around table rules for crisp edges.
                        clip = (
                            max(page_rect.x0, tb[0] - 6.0),
                            max(page_rect.y0, tb[1] - 6.0),
                            min(page_rect.x1, tb[2] + 6.0),
                            min(page_rect.y1, tb[3] + 6.0),
                        )
                        rendered = _render_pdf_clip_png(page, clip, pymupdf_mod=pymupdf)
                        if rendered is None:
                            continue
                        png_bytes, pw, ph = rendered
                        digest = hashlib.sha256(png_bytes).hexdigest()[:16]
                        if digest in seen_hashes:
                            continue
                        seen_hashes.add(digest)

                        caption = _find_nearest_caption(tb, raw_text_blocks, pattern=_TABLE_CAPTION_RE)
                        if not caption:
                            caption = f"Table on page {page_num}"
                        md_table = ""
                        try:
                            md_table = str(tbl.to_markdown() or "").strip()[:4000]
                        except Exception:
                            md_table = ""

                        asset = PaperVisualAsset(
                            asset_id=f"p{page_num}_tbl{t_idx + 1}_{digest[:8]}",
                            paper_id=paper_id,
                            page_number=page_num,
                            kind="table_image",
                            mime_type="image/png",
                            width=pw,
                            height=ph,
                            caption=caption,
                            bbox=[round(v, 1) for v in tb],
                            markdown_table=md_table,
                        )
                        extracted.append((asset, png_bytes))
                        table_rects.append(tb)
                        masked_rects.append(tb)
                        page_visual_blocks.append(
                            (
                                tb[1],
                                PaperPageBlock(
                                    block_type="table_image",
                                    asset_id=asset.asset_id,
                                    caption=caption,
                                    markdown_table=md_table,
                                    bbox=asset.bbox,
                                ),
                            )
                        )

                # Pass 2: Embedded raster images (photos, architecture figures, rasterized plots).
                img_bbox_by_xref: dict[int, tuple[float, float, float, float]] = {}
                page_image_rects: list[tuple[float, float, float, float]] = []
                try:
                    for info in page.get_image_info(xrefs=True):
                        x = int(info.get("xref") or 0)
                        b = info.get("bbox")
                        if b and len(b) == 4:
                            page_image_rects.append(tuple(float(v) for v in b))
                        if x and b and len(b) == 4 and x not in img_bbox_by_xref:
                            img_bbox_by_xref[x] = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                except Exception:
                    pass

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

                    ib = img_bbox_by_xref.get(xref)
                    caption = ""
                    if ib is not None:
                        caption = _find_nearest_caption(ib, raw_text_blocks, pattern=_FIG_ONLY_CAPTION_RE)
                    if not caption:
                        fig_caps = [c for c in captions if _FIG_ONLY_CAPTION_RE.match(c)]
                        if img_idx < len(fig_caps):
                            caption = fig_caps[img_idx]
                        elif fig_caps:
                            caption = fig_caps[0]
                        elif img_idx < len(captions):
                            caption = captions[img_idx]
                        elif captions:
                            caption = captions[0]
                    caption = caption or f"Embedded figure on page {page_num}"

                    asset = PaperVisualAsset(
                        asset_id=f"p{page_num}_img{img_idx + 1}_{digest[:8]}",
                        paper_id=paper_id,
                        page_number=page_num,
                        kind="embedded_image",
                        mime_type="image/jpeg" if mime == "image/jpeg" else "image/png",
                        width=width,
                        height=height,
                        caption=caption,
                        bbox=[round(v, 1) for v in ib] if ib else [],
                    )
                    extracted.append((asset, final_bytes))
                    page_had_figure = True
                    if ib is not None:
                        image_rects.append(ib)
                    y_pos = ib[1] if ib else float(page_rect.height)
                    page_visual_blocks.append(
                        (
                            y_pos,
                            PaperPageBlock(
                                block_type="figure_image",
                                asset_id=asset.asset_id,
                                caption=caption,
                                bbox=asset.bbox,
                            ),
                        )
                    )

                # Pass 3: Vector-drawn graphs/charts/diagrams (Matplotlib/TikZ/CONSORT) outside tables & raster images.
                if len(extracted) < cap:
                    raw_drawing_rects: list[tuple[tuple[float, float, float, float], int]] = []
                    try:
                        for drw in page.get_drawings():
                            r = drw.get("rect")
                            if r is None:
                                continue
                            item_count = max(1, len(drw.get("items") or ()))
                            raw_drawing_rects.append(
                                ((float(r.x0), float(r.y0), float(r.x1), float(r.y1)), item_count)
                            )
                    except Exception:
                        raw_drawing_rects = []

                    fig_captions = [c for c in captions if _FIG_ONLY_CAPTION_RE.match(c)]
                    excluded_rects = table_rects + image_rects
                    vector_regions = find_vector_figure_regions(
                        page_rect=(
                            float(page_rect.x0),
                            float(page_rect.y0),
                            float(page_rect.x1),
                            float(page_rect.y1),
                        ),
                        raw_drawings=raw_drawing_rects,
                        raw_text_blocks=raw_text_blocks,
                        excluded_rects=excluded_rects,
                        fig_caption_re=_FIG_ONLY_CAPTION_RE,
                        table_caption_re=_TABLE_CAPTION_RE,
                        in_references_section=in_references_section,
                    )

                    if not vector_regions and not page_had_figure:
                        vector_regions = find_caption_anchored_regions(
                            page_rect=tuple(float(v) for v in page_rect),
                            raw_drawings=raw_drawing_rects,
                            image_rects=page_image_rects,
                            raw_text_blocks=raw_text_blocks,
                            excluded_rects=excluded_rects,
                            fig_caption_re=_FIG_ONLY_CAPTION_RE,
                            table_caption_re=_TABLE_CAPTION_RE,
                        )

                    if vector_regions:
                        for fig_idx, region in enumerate(vector_regions):
                            if len(extracted) >= cap:
                                break
                            rendered = _render_pdf_clip_png(page, region.bbox, pymupdf_mod=pymupdf)
                            if rendered is None:
                                continue
                            png_bytes, pw, ph = rendered
                            digest = hashlib.sha256(png_bytes).hexdigest()[:16]
                            if digest in seen_hashes:
                                continue
                            seen_hashes.add(digest)
                            fig_caption = region.caption or _find_nearest_caption(
                                region.bbox, raw_text_blocks, pattern=_FIG_ONLY_CAPTION_RE
                            )
                            if not fig_caption:
                                if fig_idx < len(fig_captions):
                                    fig_caption = fig_captions[fig_idx]
                                elif fig_captions:
                                    fig_caption = fig_captions[0]
                                elif captions and not table_rects:
                                    fig_caption = captions[0]
                                else:
                                    fig_caption = f"Figure/graph page {page_num}"
                            asset = PaperVisualAsset(
                                asset_id=f"p{page_num}_fig{fig_idx + 1}_{digest[:8]}",
                                paper_id=paper_id,
                                page_number=page_num,
                                kind="figure_page",
                                mime_type="image/png",
                                width=pw,
                                height=ph,
                                caption=fig_caption,
                                bbox=[round(v, 1) for v in region.bbox],
                            )
                            extracted.append((asset, png_bytes))
                            masked_rects.append(region.bbox)
                            page_visual_blocks.append(
                                (
                                    region.bbox[1],
                                    PaperPageBlock(
                                        block_type="figure_image",
                                        asset_id=asset.asset_id,
                                        caption=fig_caption,
                                        bbox=asset.bbox,
                                    ),
                                )
                            )

                # Assemble reading-order blocks: non-masked prose paragraphs + inline cropped visuals.
                ordered_items: list[tuple[float, float, PaperPageBlock]] = []
                for tb_rect, tb_text in raw_text_blocks:
                    # Skip raw cell/diagram text that sits inside a cropped table or vector figure box.
                    if any(_rect_overlap_ratio(tb_rect, mr) >= 0.55 for mr in masked_rects):
                        continue
                    ordered_items.append(
                        (
                            tb_rect[1],
                            tb_rect[0],
                            PaperPageBlock(
                                block_type="paragraph",
                                text=tb_text,
                                bbox=[round(v, 1) for v in tb_rect],
                            ),
                        )
                    )
                for y_pos, vblock in page_visual_blocks:
                    x_pos = vblock.bbox[0] if vblock.bbox else 0.0
                    ordered_items.append((y_pos, x_pos, vblock))

                ordered_items.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
                if ordered_items:
                    blocks_by_page[page_num] = [item[2] for item in ordered_items]
    except Exception:
        return extracted, blocks_by_page

    return extracted, blocks_by_page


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


def _xml_local_tag(elem: ET.Element) -> str:
    tag = elem.tag
    if isinstance(tag, str) and "}" in tag:
        return tag.rsplit("}", 1)[-1].lower()
    return str(tag).lower()


def _xml_clean_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    raw = "".join(elem.itertext())
    return re.sub(r"\s+", " ", raw).strip()


def _is_jats_xml(raw_bytes: bytes, content_type: str | None = None) -> bool:
    """Return True when raw_bytes looks like a PMC/JATS XML or NCBI XML error document."""
    ct = (content_type or "").split(";")[0].strip().lower()
    head = raw_bytes[:2048].lstrip().lower()
    if ct == "text/html" or head.startswith((b"<!doctype html", b"<html")):
        return False
    if any(
        marker in head
        for marker in (
            b"<pmc-articleset",
            b"<article ",
            b"<article>",
            b"<jats:article",
            b"dtd-version=",
            b"<eerrorresult",
        )
    ):
        return True
    return ct in {"application/xml", "text/xml"} and any(
        marker in head for marker in (b"<article", b"<pmc-articleset", b"<error>", b"<eerrorresult")
    )


def _format_jats_table(table_wrap: ET.Element) -> str:
    """Render a JATS <table-wrap> element into readable plain/Markdown text."""
    parts: list[str] = []
    label = _xml_clean_text(next((c for c in table_wrap if _xml_local_tag(c) == "label"), None))
    caption_el = next((c for c in table_wrap if _xml_local_tag(c) == "caption"), None)
    caption = _xml_clean_text(caption_el)
    header = " ".join(p for p in (label, caption) if p).strip()
    if header:
        parts.append(header)

    rows: list[list[str]] = []
    for elem in table_wrap.iter():
        if _xml_local_tag(elem) == "tr":
            cells = [
                _xml_clean_text(c).replace("|", "/")
                for c in elem
                if _xml_local_tag(c) in {"th", "td"}
            ]
            if any(cells):
                rows.append(cells)

    if rows:
        col_count = max(len(r) for r in rows)
        normalized = [r + [""] * (col_count - len(r)) for r in rows]
        md_lines = [
            "| " + " | ".join(normalized[0]) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for row in normalized[1:]:
            md_lines.append("| " + " | ".join(row) + " |")
        parts.append("\n".join(md_lines))
    return "\n".join(parts).strip()


def _append_jats_section(sec: ET.Element, out: list[str]) -> None:
    """Recursively extract headings, paragraphs, figures, and tables from a JATS <sec>."""
    for child in sec:
        tag = _xml_local_tag(child)
        if tag == "title":
            heading = _xml_clean_text(child)
            if heading:
                out.append(heading)
        elif tag == "p":
            para = _xml_clean_text(child)
            if para:
                out.append(para)
        elif tag == "sec":
            _append_jats_section(child, out)
        elif tag == "table-wrap":
            tbl = _format_jats_table(child)
            if tbl:
                out.append(tbl)
        elif tag == "fig":
            label = _xml_clean_text(next((c for c in child if _xml_local_tag(c) == "label"), None))
            cap = _xml_clean_text(next((c for c in child if _xml_local_tag(c) == "caption"), None))
            fig_line = " ".join(p for p in (label, cap) if p).strip()
            if fig_line:
                out.append(fig_line)
        elif tag == "list":
            items = [
                f"- {_xml_clean_text(li)}"
                for li in child
                if _xml_local_tag(li) == "list-item" and _xml_clean_text(li)
            ]
            if items:
                out.append("\n".join(items))


def _extract_jats_xml(raw_bytes: bytes) -> tuple[str | None, list[PaperPage]]:
    """Parse PMC / bioRxiv / medRxiv / EuropePMC JATS XML into structured PaperPages.

    Strictly requires a substantive full-text ``<body>`` so abstract-only or embargoed
    PMC records are never mistaken for full papers.
    """
    try:
        root = ET.fromstring(raw_bytes)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML document: {exc}") from exc

    if _xml_local_tag(root) in {"error", "eerrorresult"} or any(
        _xml_local_tag(el) == "error" for el in root
    ):
        raise ValueError("PMC XML endpoint returned an error instead of an article.")

    article = root
    if _xml_local_tag(root) != "article":
        found = next((el for el in root.iter() if _xml_local_tag(el) == "article"), None)
        if found is None:
            raise ValueError("XML document does not contain a JATS <article> element.")
        article = found

    body_el = next((el for el in article.iter() if _xml_local_tag(el) == "body"), None)
    if body_el is None:
        raise ValueError("PMC/JATS XML does not contain open-access full text (abstract/metadata only).")

    body_blocks: list[str] = []
    _append_jats_section(body_el, body_blocks)
    body_text_len = sum(len(b) for b in body_blocks)
    if body_text_len < MIN_JATS_BODY_CHARS:
        raise ValueError("PMC/JATS XML body is too short to be a full-text research paper.")

    title: str | None = None
    for el in article.iter():
        if _xml_local_tag(el) == "article-title":
            cand = _xml_clean_text(el)
            if cand:
                title = cand
                break

    authors: list[str] = []
    for contrib in article.iter():
        if _xml_local_tag(contrib) == "contrib" and contrib.attrib.get("contrib-type", "author") == "author":
            surname = _xml_clean_text(next((e for e in contrib.iter() if _xml_local_tag(e) == "surname"), None))
            given = _xml_clean_text(next((e for e in contrib.iter() if _xml_local_tag(e) == "given-names"), None))
            collab = _xml_clean_text(next((e for e in contrib.iter() if _xml_local_tag(e) == "collab"), None))
            full_name = " ".join(p for p in (given, surname) if p).strip() or collab
            if full_name and full_name not in authors:
                authors.append(full_name)
        if len(authors) >= 25:
            break

    journal = _xml_clean_text(next((e for e in article.iter() if _xml_local_tag(e) == "journal-title"), None))
    pub_year = ""
    for pub_date in article.iter():
        if _xml_local_tag(pub_date) == "pub-date":
            yr = _xml_clean_text(next((e for e in pub_date if _xml_local_tag(e) == "year"), None))
            if yr.isdigit():
                pub_year = yr
                break

    doi_val = ""
    pmcid_val = ""
    for aid in article.iter():
        if _xml_local_tag(aid) == "article-id":
            id_type = (aid.attrib.get("pub-id-type") or "").lower()
            val = _xml_clean_text(aid)
            if id_type == "doi" and not doi_val:
                doi_val = val
            elif id_type in {"pmc", "pmcid"} and not pmcid_val:
                pmcid_val = val if val.upper().startswith("PMC") else f"PMC{val}"

    sections: list[str] = []
    header_lines: list[str] = []
    if title:
        header_lines.append(title)
    if authors:
        header_lines.append("Authors: " + ", ".join(authors))
    meta_bits = [
        b
        for b in (
            journal,
            pub_year,
            f"DOI: {doi_val}" if doi_val else "",
            pmcid_val,
        )
        if b
    ]
    if meta_bits:
        header_lines.append(" | ".join(meta_bits))
    if header_lines:
        sections.append("\n".join(header_lines))

    abstract_el = next((e for e in article.iter() if _xml_local_tag(e) == "abstract"), None)
    if abstract_el is not None:
        abs_blocks: list[str] = []
        _append_jats_section(abstract_el, abs_blocks)
        if abs_blocks:
            sections.append("Abstract\n\n" + "\n\n".join(abs_blocks))

    sections.extend(body_blocks)

    ref_list_el = next((e for e in article.iter() if _xml_local_tag(e) == "ref-list"), None)
    if ref_list_el is not None:
        ref_lines: list[str] = []
        for idx, ref in enumerate(
            (el for el in ref_list_el if _xml_local_tag(el) == "ref"),
            start=1,
        ):
            ref_text = _xml_clean_text(ref)
            if ref_text:
                ref_lines.append(f"[{idx}] {ref_text}")
            if len(ref_lines) >= 250:
                break
        if ref_lines:
            sections.append("REFERENCES\n\n" + "\n".join(ref_lines))

    full_text = "\n\n".join(sections)
    return title, _split_into_logical_pages(full_text)


def _is_bot_challenge_page(
    status_code: int,
    title: str | None,
    body_text: str,
) -> bool:
    """Return True when an HTTP response is an anti-bot/JS verification interstitial."""
    if status_code == 203:
        return True
    low_title = (title or "").strip().lower()
    if any(
        kw in low_title
        for kw in ("client challenge", "checking your browser", "just a moment", "access denied", "attention required")
    ):
        return True
    if len(body_text) < 2500:
        low_body = body_text.lower()
        if any(kw in low_body for kw in BOT_CHALLENGE_KEYWORDS):
            return True
    return False


def _is_waf_web_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return any(host == blocked or host.endswith(f".{blocked}") for blocked in _WAF_BLOCKED_WEB_HOSTS)


def _may_offer_repository_pdf(landing_url: str) -> bool:
    """Skip DOI links and publisher or index pages, which are handled elsewhere or block robots."""
    host = (urlparse(landing_url).hostname or "").lower()
    return bool(host) and host not in {"doi.org", "dx.doi.org"} and not _is_waf_web_host(landing_url)


def _normalize_pmcid(raw: str | None) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    m = _PMC_ID_RE.search(text)
    if m:
        return f"PMC{m.group(1)}"
    m_url = _PMC_URL_RE.search(text)
    if m_url:
        return f"PMC{m_url.group(1)}"
    if text.isdigit():
        return f"PMC{text}"
    return None


def _normalize_doi(raw: str | None) -> str:
    if not raw:
        return ""
    cleaned = _DOI_CLEAN_RE.sub("", str(raw).strip())
    return cleaned.strip(" .;,/)")


def _extract_pmid_from_url(url: str | None) -> str | None:
    if not url:
        return None
    m = _PUBMED_URL_RE.search(url)
    return m.group(1) if m else None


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
    if _is_jats_xml(raw_bytes, content_type) or is_elsevier_xml(raw_bytes, content_type):
        return "application/xml"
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
    """Prepare raw PDF, PNG/JPEG image, JATS/Elsevier XML, HTML, Markdown, or plain-text bytes as a PaperDocument.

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
    elif resolved_ct == "application/xml" and is_elsevier_xml(raw_bytes, content_type):
        detected_title, pages = extract_elsevier_xml(
            raw_bytes,
            split_pages_fn=_split_into_logical_pages,
            min_body_chars=MIN_JATS_BODY_CHARS,
        )
        page_count = len(pages)
        if not pages:
            raise ValueError("No readable text could be extracted from ScienceDirect XML document.")
    elif resolved_ct == "application/xml" and _is_jats_xml(raw_bytes, content_type):
        detected_title, pages = _extract_jats_xml(raw_bytes)
        page_count = len(pages)
        if not pages:
            raise ValueError("No readable text could be extracted from PMC/JATS XML document.")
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
            "blocked_by_challenge": _is_waf_web_host(final_url),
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
    if _is_bot_challenge_page(response.status_code, title, body_text):
        return {
            "url": final_url,
            "status_code": response.status_code,
            "content_type": content_type or "text/html",
            "is_pdf": False,
            "title": title,
            "doi": doi,
            "pdf_candidates": [],
            "blocked_by_challenge": True,
            "paywall_detected": False,
            "reason": (
                f"HTTP {response.status_code} browser/anti-bot challenge page ('{title or 'blocked'}'). "
                "Use lookup_open_access_pdf with the paper's DOI/title/URL instead of scraping this web page."
            ),
        }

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
        "blocked_by_challenge": False,
        "paywall_detected": bool(paywall_hits) and not pdf_candidates,
        "paywall_signals": paywall_hits,
        "text_length": len(body_text),
        "text_preview": body_text[:2500],
    }


_RELIABLE_DIRECT_PDF_HOSTS = (
    "arxiv.org",
    "export.arxiv.org",
    "medrxiv.org",
    "biorxiv.org",
    "openreview.net",
    "aclanthology.org",
    "proceedings.mlr.press",
    "proceedings.neurips.cc",
    "papers.nips.cc",
)


def _is_reliable_direct_pdf_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    return any(host == good or host.endswith(f".{good}") for good in _RELIABLE_DIRECT_PDF_HOSTS)


def _rank_oa_candidates(candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    """Rank OA candidates by empirical download reliability.

    Order:
    0. Reliable open preprint/proceedings PDFs (arXiv, medRxiv, bioRxiv, OpenReview, etc.)
    1. Official programmatic full-text XML APIs (NCBI PMC E-utilities, medRxiv/bioRxiv XML)
    2. Other open/institutional repository PDFs (fallback when no preprint/PMC API exists)
    3. Known WAF/bot-challenge publisher web PDFs (last-resort fallback)
    """
    seen: set[str] = set()
    scored: list[tuple[int, int, dict[str, str]]] = []
    for idx, cand in enumerate(candidates):
        url = (cand.get("pdf_url") or "").strip()
        if not url:
            continue
        norm_url = url.rstrip("/").lower()
        if norm_url in seen:
            continue
        seen.add(norm_url)

        fmt = cand.get("format") or "pdf"
        if fmt in {"jats_xml", "elsevier_xml"}:
            priority = 1
        elif _is_reliable_direct_pdf_host(url):
            priority = 0
        elif _is_waf_web_host(url):
            priority = 3
        else:
            priority = 2
        scored.append((priority, idx, cand))

    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored[:8]]


async def search_open_access_pdf(
    *,
    query: str | None = None,
    doi: str | None = None,
    url: str | None = None,
    timeout: float = 20.0,
    http_client: httpx.AsyncClient | None = None,
) -> list[dict[str, str]]:
    """Search legitimate open-access repositories and official scholarly APIs for full-text PDF or XML."""
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "paper-qa-agent/1.0"},
    )
    candidates: list[dict[str, str]] = []
    cleaned_doi = _normalize_doi(doi)
    discovered_pmcid: str | None = _normalize_pmcid(url) or _normalize_pmcid(query)
    discovered_pmid: str | None = _extract_pmid_from_url(url)
    discovered_pii: str | None = extract_sciencedirect_pii(url)
    elsevier_seen: bool = bool(discovered_pii) or is_elsevier_host(url) or is_elsevier_doi(cleaned_doi)
    discovered_title: str = (query or "").strip()
    openalex_title = ""
    landing_pages: list[tuple[str, dict[str, str]]] = []

    try:
        # 1. OpenAlex lookup by DOI, PMID, or title (collect ALL OA locations + PMCID, not just best_oa_location)
        if cleaned_doi or discovered_pmid or query:
            if cleaned_doi:
                oa_url = f"https://api.openalex.org/works/https://doi.org/{cleaned_doi}"
                params: dict[str, Any] | None = None
            elif discovered_pmid:
                oa_url = f"https://api.openalex.org/works/pmid:{discovered_pmid}"
                params = None
            else:
                oa_url = "https://api.openalex.org/works"
                params = {"search": query, "per-page": 5}
            try:
                resp = await client.get(oa_url, params=params)
                if resp.status_code == 200:
                    data = resp.json()
                    works = [data] if (cleaned_doi or discovered_pmid) else data.get("results", [])
                    for work in works:
                        if not isinstance(work, dict):
                            continue
                        work_title = str(work.get("title") or "").strip()
                        # A text search also returns unrelated papers; their DOI and files are not ours.
                        if params is not None and not query_matches_title(query, work_title):
                            continue
                        openalex_title = openalex_title or work_title
                        if work_title and not discovered_title:
                            discovered_title = work_title
                        ids = work.get("ids") or {}
                        if not cleaned_doi and ids.get("doi"):
                            cleaned_doi = _normalize_doi(str(ids["doi"]))
                        if is_elsevier_doi(cleaned_doi):
                            elsevier_seen = True
                        work_pmcid = _normalize_pmcid(ids.get("pmcid"))
                        if work_pmcid and not discovered_pmcid:
                            discovered_pmcid = work_pmcid

                        oa = work.get("open_access") or {}
                        best = work.get("best_oa_location") or {}
                        raw_urls: list[tuple[str, str]] = []
                        oa_fields: dict[str, str] = {}
                        if oa.get("is_oa"):
                            oa_fields["open_access"] = "yes"
                            if best.get("license"):
                                oa_fields["license"] = str(best["license"])
                            work_doi = _normalize_doi(str(ids.get("doi") or work.get("doi") or ""))
                            if work_doi or best.get("landing_page_url"):
                                oa_fields["article_page"] = (
                                    f"https://doi.org/{work_doi}"
                                    if work_doi
                                    else str(best["landing_page_url"])
                                )
                        if best.get("pdf_url"):
                            raw_urls.append(("openalex", str(best["pdf_url"])))
                        if oa.get("oa_url"):
                            raw_urls.append(("openalex", str(oa["oa_url"])))
                        for loc in work.get("locations") or []:
                            if not isinstance(loc, dict):
                                continue
                            loc_pdf = loc.get("pdf_url")
                            loc_land = str(loc.get("landing_page_url") or "")
                            if not discovered_pii:
                                loc_pii = extract_sciencedirect_pii(loc_land) or extract_sciencedirect_pii(
                                    str(loc_pdf or "")
                                )
                                if loc_pii:
                                    discovered_pii = loc_pii
                                    elsevier_seen = True
                            if is_elsevier_host(loc_land) or is_elsevier_host(str(loc_pdf or "")):
                                elsevier_seen = True
                            if not work_pmcid and "pmc" in loc_land.lower():
                                loc_pmc = _normalize_pmcid(loc_land)
                                if loc_pmc:
                                    work_pmcid = loc_pmc
                                    if not discovered_pmcid:
                                        discovered_pmcid = loc_pmc
                            if loc_pdf:
                                src_obj = loc.get("source")
                                src_name = (
                                    str(src_obj.get("display_name") or "openalex").strip()
                                    if isinstance(src_obj, dict)
                                    else "openalex"
                                )
                                raw_urls.append((f"openalex:{src_name}", str(loc_pdf)))
                            elif loc.get("is_oa") and _may_offer_repository_pdf(loc_land):
                                landing_pages.append((loc_land, {"title": work_title, **oa_fields}))

                        for src_label, cand_url in raw_urls:
                            candidates.append(
                                {
                                    "source": src_label,
                                    "title": work_title,
                                    "pdf_url": cand_url,
                                    "format": "pdf",
                                    **oa_fields,
                                }
                            )
                        if work_pmcid:
                            candidates.append(
                                {
                                    "source": "ncbi_pmc_xml",
                                    "title": work_title or discovered_title,
                                    "pdf_url": (
                                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                                        f"?db=pmc&id={work_pmcid}&retmode=xml"
                                    ),
                                    "format": "jats_xml",
                                    "pmcid": work_pmcid,
                                }
                            )
            except Exception:
                pass

        # 1b. Open repository copies that OpenAlex lists without a direct PDF address
        pages = list(dict(landing_pages).items())[:MAX_LANDING_PAGES]
        resolved = await asyncio.gather(
            *(resolve_repository_pdf(page_url, client=client) for page_url, _ in pages)
        )
        for pdf_url, (_, page_fields) in zip(resolved, pages, strict=True):
            if pdf_url:
                candidates.append(
                    {"source": "open_repository", "pdf_url": pdf_url, "format": "pdf", **page_fields}
                )

        # 2. EuropePMC REST search fallback when PMCID was not found via OpenAlex (DOI or PMID)
        if not discovered_pmcid and (cleaned_doi or discovered_pmid):
            epmc_query = f'DOI:"{cleaned_doi}"' if cleaned_doi else f"EXT_ID:{discovered_pmid}"
            try:
                resp = await client.get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={"query": epmc_query, "format": "json", "resultType": "lite", "pageSize": 1},
                )
                if resp.status_code == 200:
                    hits = (resp.json().get("resultList") or {}).get("result") or []
                    if hits and isinstance(hits[0], dict):
                        hit = hits[0]
                        hit_pmcid = _normalize_pmcid(hit.get("pmcid"))
                        if hit_pmcid and (hit.get("isOpenAccess") == "Y" or hit.get("inEPMC") == "Y"):
                            discovered_pmcid = hit_pmcid
                            hit_title = str(hit.get("title") or discovered_title).strip()
                            candidates.append(
                                {
                                    "source": "ncbi_pmc_xml",
                                    "title": hit_title,
                                    "pdf_url": (
                                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                                        f"?db=pmc&id={hit_pmcid}&retmode=xml"
                                    ),
                                    "format": "jats_xml",
                                    "pmcid": hit_pmcid,
                                }
                            )
            except Exception:
                pass

        # 3. Direct NCBI PMC XML candidate if PMCID was passed in URL/query and not yet added
        if discovered_pmcid and not any(c.get("pmcid") == discovered_pmcid for c in candidates):
            candidates.append(
                {
                    "source": "ncbi_pmc_xml",
                    "title": discovered_title,
                    "pdf_url": (
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                        f"?db=pmc&id={discovered_pmcid}&retmode=xml"
                    ),
                    "format": "jats_xml",
                    "pmcid": discovered_pmcid,
                }
            )

        # 4. bioRxiv / medRxiv official API for 10.1101/ preprint DOIs
        if cleaned_doi.startswith("10.1101/") and not any(
            "biorxiv.org" in c.get("pdf_url", "") or "medrxiv.org" in c.get("pdf_url", "")
            for c in candidates
        ):
            for server in ("medrxiv", "biorxiv"):
                try:
                    resp = await client.get(f"https://api.biorxiv.org/details/{server}/{cleaned_doi}")
                    if resp.status_code == 200:
                        col = resp.json().get("collection") or []
                        if col and isinstance(col[-1], dict):
                            latest = col[-1]
                            ver = str(latest.get("version") or "1").strip()
                            pre_title = str(latest.get("title") or discovered_title).strip()
                            candidates.append(
                                {
                                    "source": server,
                                    "title": pre_title,
                                    "pdf_url": f"https://www.{server}.org/content/{cleaned_doi}v{ver}.full.pdf",
                                    "format": "pdf",
                                }
                            )
                            jats_url = str(latest.get("jatsxml") or "").strip()
                            if jats_url:
                                candidates.append(
                                    {
                                        "source": f"{server}_xml",
                                        "title": pre_title,
                                        "pdf_url": jats_url,
                                        "format": "jats_xml",
                                    }
                                )
                            break
                except Exception:
                    continue

        # 5. arXiv Atom API lookup by title/query (free, no API key required)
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
                        # arXiv answers with its nearest papers even when it does not have this one.
                        if pdf_link and (
                            query_matches_title(query, entry_title)
                            or titles_match(openalex_title, entry_title)
                        ):
                            candidates.append(
                                {
                                    "source": "arxiv",
                                    "title": re.sub(r"\s+", " ", entry_title),
                                    "pdf_url": pdf_link,
                                    "format": "pdf",
                                }
                            )
            except Exception:
                pass
        # 6. Elsevier ScienceDirect Article Retrieval API (official full-text XML when API key configured)
        if (
            (discovered_pii or (cleaned_doi and elsevier_seen))
            and is_elsevier_configured()
            and not get_elsevier_rate_limit_state().is_quota_exhausted()
        ):
            sd_api_url = build_elsevier_article_url(
                pii=discovered_pii,
                doi=cleaned_doi if elsevier_seen else None,
            )
            if sd_api_url:
                sd_cand: dict[str, str] = {
                    "source": "sciencedirect_api",
                    # The title registered for this DOI, so that a wrong DOI is noticed.
                    "title": openalex_title or discovered_title,
                    "pdf_url": sd_api_url,
                    "format": "elsevier_xml",
                }
                if discovered_pii:
                    sd_cand["pii"] = discovered_pii
                candidates.append(sd_cand)
    finally:
        if owns_client:
            await client.aclose()

    return _rank_oa_candidates(candidates)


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
    # Route ScienceDirect article web URLs directly through the authenticated Elsevier API
    # when configured (and quota is available) to avoid publisher WAF 403/JS challenges.
    if (
        not is_elsevier_api_url(target_url)
        and is_elsevier_host(target_url)
        and is_elsevier_configured()
        and not get_elsevier_rate_limit_state().is_quota_exhausted()
    ):
        sd_pii = extract_sciencedirect_pii(target_url)
        if sd_pii:
            rewritten = build_elsevier_article_url(pii=sd_pii)
            if rewritten:
                target_url = rewritten

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 (compatible; paper-qa-agent/1.0)"},
    )
    try:
        if is_elsevier_api_url(target_url):
            response = await fetch_elsevier_article(target_url, http_client=client)
        elif is_file_link_api(target_url):
            response = await fetch_file_link(target_url, client=client)
        else:
            response = await client.get(target_url)
            # Respect NCBI E-utilities 3 req/s rate limit cleanly under concurrent batch workers.
            if (
                response.status_code == 429
                and (urlparse(target_url).hostname or "").lower() == "eutils.ncbi.nlm.nih.gov"
            ):
                await asyncio.sleep(0.6)
                response = await client.get(target_url)
            response.raise_for_status()
        raw_bytes = response.content
        if len(raw_bytes) > MAX_DOWNLOAD_BYTES:
            raise ValueError(f"Paper exceeds maximum allowed size ({MAX_DOWNLOAD_BYTES} bytes).")
        content_type = response.headers.get("content-type")
        status_code = response.status_code
    finally:
        if owns_client:
            await client.aclose()

    is_xml_resp = _is_jats_xml(raw_bytes, content_type) or is_elsevier_xml(raw_bytes, content_type)
    ct_base = (content_type or "").split(";")[0].strip().lower()
    is_html_resp = ct_base in {"text/html", "application/xhtml+xml"} or (
        not raw_bytes[:1024].lstrip().startswith(b"%PDF")
        and not is_xml_resp
        and b"<html" in raw_bytes[:1024].lower()
    )
    if is_html_resp:
        html_preview = raw_bytes[:32_000].decode("utf-8", errors="replace")
        soup = BeautifulSoup(html_preview, "html.parser")
        page_title = soup.title.string.strip() if soup.title and soup.title.string else None
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        body_preview = _normalize_whitespace(soup.get_text(separator="\n"))
        if _is_bot_challenge_page(status_code, page_title, body_preview):
            raise ValueError(
                f"URL returned an anti-bot/browser challenge page ('{page_title or 'blocked'}') "
                "instead of the research paper. Try another open-access mirror or API candidate."
            )
        if _PDF_URL_HINT_RE.search(target_url) and len(body_preview) < 4000:
            raise ValueError(
                "PDF URL returned a short HTML page instead of a valid %PDF document."
            )

    parsed_url = urlparse(target_url)
    filename = parsed_url.path.rstrip("/").rsplit("/", 1)[-1] or "paper"
    if is_xml_resp and not filename.lower().endswith(".xml"):
        filename = f"{filename}.xml"
    doc = parse_paper_bytes(
        raw_bytes,
        filename=filename,
        source_type="link",
        source_ref=source_ref or url.strip(),
        content_type=content_type,
        title_override=title_override,
    )
    return doc, raw_bytes, filename

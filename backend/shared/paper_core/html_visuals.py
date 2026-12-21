"""SSRF-safe embedded figure/diagram extraction for HTML research articles.

Extracts substantive raster figures from HTML ``<figure>``/``<img>`` elements,
normalizes them (including WebP/GIF/oversized PNGs) to PNG or JPEG bytes suitable
for multimodal embeddings, VLM inspection, and inline chat/viewer rendering, and
maps each figure back to its logical ``PaperPage`` with ordered ``PaperPageBlock``s.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
import logging
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from paper_core.models import PaperPage, PaperPageBlock, PaperVisualAsset
from paper_core.parser import (
    MAX_VISUAL_ASSET_BYTES,
    MAX_VISUAL_ASSETS_PER_PAPER,
    MIN_EXTRACTED_IMAGE_HEIGHT,
    MIN_EXTRACTED_IMAGE_WIDTH,
)

logger = logging.getLogger(__name__)

# Hardcoded safety & quality bounds for HTML figure downloads (documented per AGENTS.md §1.1).
MAX_HTML_IMAGE_DOWNLOAD_BYTES = 8 * 1024 * 1024  # 8 MB per raw downloaded image
MAX_HTML_IMAGE_PIXELS = 40_000_000  # 40 MP decompression-bomb guard
MAX_HTML_IMAGE_DIM = 1400  # Downscale huge web assets for fast VLM/UI rendering
MAX_HTML_IMAGE_ASPECT_RATIO = 10.0  # Reject decorative thin divider banners/rules
PNG_PREFERRED_MAX_BYTES = 1_500_000  # Keep crisp PNG for diagrams up to 1.5 MB; else JPEG
HTML_IMAGE_FETCH_CONCURRENCY = 4
HTML_IMAGE_PER_REQUEST_TIMEOUT_S = 8.0
HTML_IMAGE_TOTAL_BUDGET_S = 25.0
MAX_HTML_IMAGE_REDIRECTS = 4
MIN_HTML_ATTR_DIM = 80  # Pre-filter explicit tiny icons/avatars before network fetch

_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
    }
)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_GENERIC_ALT_LABELS = frozenset(
    {
        "image",
        "img",
        "figure",
        "fig",
        "photo",
        "picture",
        "graphic",
        "icon",
        "logo",
        "avatar",
        "thumbnail",
        "banner",
    }
)
_REJECTED_CONTENT_TYPE_PREFIXES = (
    "text/",
    "application/json",
    "application/xml",
    "application/javascript",
    "image/svg",
)
_DIM_INT_RE = re.compile(r"^\s*(\d+)")
_SRCSET_WIDTH_RE = re.compile(r"(\d+)w$", re.IGNORECASE)
_SRCSET_DENSITY_RE = re.compile(r"(\d+(?:\.\d+)?)x$", re.IGNORECASE)


@dataclass(frozen=True)
class _HtmlImageCandidate:
    url: str
    caption: str
    anchor_text: str
    order_index: int
    total_candidates: int
    has_figcaption: bool


def _clean_inline_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _parse_html_dim(raw: Any) -> int | None:
    if raw is None:
        return None
    m = _DIM_INT_RE.match(str(raw))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _is_ip_public(raw_ip: str) -> bool:
    """Return True only when an IP literal is globally routable (blocks loopback/private/metadata)."""
    try:
        ip = ipaddress.ip_address(raw_ip.strip("[]"))
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _resolve_host_ips_sync(hostname: str) -> list[str]:
    ips: list[str] = []
    for info in socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM):
        sockaddr = info[4]
        if sockaddr:
            addr = str(sockaddr[0])
            if addr not in ips:
                ips.append(addr)
    return ips


async def _validate_public_image_url(
    url: str,
    *,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> str | None:
    """Validate that an image URL is public HTTP(S) and resolves strictly to global IPs."""
    cleaned = (url or "").strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname.lower().rstrip(".")
    if not host or host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOST_SUFFIXES):
        return None

    # Check literal IPs directly before any DNS lookup.
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass
    else:
        return cleaned if _is_ip_public(host) else None

    try:
        if dns_resolver is not None:
            resolved_ips = list(dns_resolver(host))
        else:
            resolved_ips = await asyncio.to_thread(_resolve_host_ips_sync, host)
    except Exception:
        return None

    if not resolved_ips:
        return None
    if not all(_is_ip_public(ip) for ip in resolved_ips):
        return None
    return cleaned


def _pick_srcset_url(srcset: str) -> str:
    best_url = ""
    best_score = -1.0
    for part in srcset.split(","):
        tokens = part.strip().split()
        if not tokens:
            continue
        cand_url = tokens[0].strip()
        if not cand_url or cand_url.startswith(("data:", "blob:", "javascript:")):
            continue
        score = 1.0
        if len(tokens) >= 2:
            desc = tokens[1].strip()
            mw = _SRCSET_WIDTH_RE.match(desc)
            md = _SRCSET_DENSITY_RE.match(desc)
            if mw:
                score = float(mw.group(1))
            elif md:
                score = float(md.group(1)) * 1000.0
        if score > best_score:
            best_score = score
            best_url = cand_url
    return best_url


def _resolve_img_url(img: Tag, base_url: str) -> str | None:
    raw = ""
    for attr in ("src", "data-src", "data-original", "data-lazy-src"):
        val = str(img.get(attr) or "").strip()
        if val and not val.startswith(("data:", "blob:", "javascript:")):
            raw = val
            break
    if not raw:
        for attr in ("srcset", "data-srcset"):
            val = str(img.get(attr) or "").strip()
            if val:
                raw = _pick_srcset_url(val)
                if raw:
                    break
    if not raw:
        return None

    abs_url = urljoin(base_url, raw) if base_url else raw
    parsed = urlparse(abs_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.path.lower().endswith(".svg"):
        return None
    return abs_url


def _extract_caption_and_anchor(img: Tag) -> tuple[str, str, bool]:
    """Extract caption text and a preceding/caption text anchor for logical page mapping."""
    caption = ""
    has_figcaption = False
    fig = img.find_parent("figure")
    if fig is not None:
        fc = fig.find("figcaption")
        if fc is not None:
            fc_text = _clean_inline_text(fc.get_text(" ", strip=True))
            if fc_text:
                caption = fc_text[:360]
                has_figcaption = True

    if not caption:
        alt = _clean_inline_text(str(img.get("alt") or ""))
        if alt and alt.lower() not in _GENERIC_ALT_LABELS and len(alt) >= 4:
            caption = alt[:360]
    if not caption:
        title_attr = _clean_inline_text(str(img.get("title") or img.get("aria-label") or ""))
        if title_attr and title_attr.lower() not in _GENERIC_ALT_LABELS and len(title_attr) >= 4:
            caption = title_attr[:360]

    anchor_text = ""
    if has_figcaption and caption:
        anchor_text = caption
    else:
        anchor_node: Tag = fig if fig is not None else img
        for prev in anchor_node.find_all_previous(["p", "h2", "h3", "h4", "li"], limit=3):
            snippet = _clean_inline_text(prev.get_text(" ", strip=True))
            if len(snippet) >= 16:
                anchor_text = snippet[-140:]
                break

    if not caption:
        anchor_node = fig if fig is not None else img
        heading = anchor_node.find_previous(["h2", "h3", "h4"])
        if heading is not None:
            ht = _clean_inline_text(heading.get_text(" ", strip=True))
            if ht:
                caption = f"Figure in section: {ht[:200]}"

    return caption, anchor_text, has_figcaption


def _discover_html_image_candidates(
    raw_bytes: bytes,
    *,
    base_url: str,
    max_candidates: int,
) -> list[_HtmlImageCandidate]:
    html_text = raw_bytes.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside"]):
        tag.decompose()

    main_container = soup.find("article") or soup.find("main") or soup.body or soup
    inside_body_fallback = main_container.name in {"body", "[document]"}

    raw_items: list[tuple[str, str, str, bool]] = []
    seen_urls: set[str] = set()
    for img in main_container.find_all("img"):
        if len(raw_items) >= max_candidates:
            break
        if str(img.get("role") or "").strip().lower() == "presentation":
            continue
        if str(img.get("aria-hidden") or "").strip().lower() == "true":
            continue
        # Skip site navbar/header logos when falling back to full <body> without <article>/<main>.
        if inside_body_fallback and img.find_parent("header") is not None and img.find_parent("figure") is None:
            continue

        attr_w = _parse_html_dim(img.get("width"))
        attr_h = _parse_html_dim(img.get("height"))
        if (attr_w is not None and attr_w < MIN_HTML_ATTR_DIM) or (
            attr_h is not None and attr_h < MIN_HTML_ATTR_DIM
        ):
            continue

        resolved = _resolve_img_url(img, base_url)
        if not resolved or resolved in seen_urls:
            continue
        seen_urls.add(resolved)

        caption, anchor_text, has_figcaption = _extract_caption_and_anchor(img)
        raw_items.append((resolved, caption, anchor_text, has_figcaption))

    total = len(raw_items)
    return [
        _HtmlImageCandidate(
            url=u,
            caption=cap,
            anchor_text=anc,
            order_index=idx,
            total_candidates=total,
            has_figcaption=has_fc,
        )
        for idx, (u, cap, anc, has_fc) in enumerate(raw_items)
    ]


async def _fetch_public_image_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    dns_resolver: Callable[[str], list[str]] | None = None,
) -> tuple[bytes, str] | None:
    """Download an image with manual SSRF-checked redirects and strict byte cap."""
    current_url = url
    for _ in range(MAX_HTML_IMAGE_REDIRECTS + 1):
        safe_url = await _validate_public_image_url(current_url, dns_resolver=dns_resolver)
        if safe_url is None:
            return None
        try:
            async with client.stream(
                "GET",
                safe_url,
                follow_redirects=False,
                timeout=HTML_IMAGE_PER_REQUEST_TIMEOUT_S,
            ) as resp:
                if resp.status_code in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("location")
                    if not loc:
                        return None
                    current_url = urljoin(safe_url, loc.strip())
                    continue
                if resp.status_code != 200:
                    return None
                ct = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ct and any(ct.startswith(prefix) for prefix in _REJECTED_CONTENT_TYPE_PREFIXES):
                    return None
                cl_header = resp.headers.get("content-length")
                if cl_header:
                    try:
                        if int(cl_header) > MAX_HTML_IMAGE_DOWNLOAD_BYTES:
                            return None
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                total_len = 0
                async for chunk in resp.aiter_bytes():
                    total_len += len(chunk)
                    if total_len > MAX_HTML_IMAGE_DOWNLOAD_BYTES:
                        return None
                    chunks.append(chunk)
                data = b"".join(chunks)
                if not data:
                    return None
                return data, ct
        except Exception:
            return None
    return None


def _normalize_raster_image(
    raw_bytes: bytes,
    *,
    min_width: int = MIN_EXTRACTED_IMAGE_WIDTH,
    min_height: int = MIN_EXTRACTED_IMAGE_HEIGHT,
) -> tuple[bytes, str, int, int] | None:
    """Decode (PNG/JPEG/WebP/GIF/etc.), filter tiny/banner images, resize, and encode PNG/JPEG."""
    try:
        from PIL import Image
    except Exception:
        logger.debug("Pillow unavailable; cannot normalize HTML figure bytes.")
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            orig_w, orig_h = img.size
            if orig_w < min_width or orig_h < min_height:
                return None
            if orig_w * orig_h > MAX_HTML_IMAGE_PIXELS:
                return None
            aspect = max(orig_w / orig_h, orig_h / orig_w)
            if aspect > MAX_HTML_IMAGE_ASPECT_RATIO:
                return None

            orig_format = (img.format or "").upper()
            img.load()

            # Composite transparency onto white so dark-line scientific diagrams stay legible.
            if img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                rgb = bg
            elif img.mode != "RGB":
                rgb = img.convert("RGB")
            else:
                rgb = img.copy()

            if max(rgb.width, rgb.height) > MAX_HTML_IMAGE_DIM:
                scale = MAX_HTML_IMAGE_DIM / float(max(rgb.width, rgb.height))
                new_size = (
                    max(1, int(round(rgb.width * scale))),
                    max(1, int(round(rgb.height * scale))),
                )
                rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

            out_w, out_h = rgb.size
            if orig_format == "JPEG":
                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85, optimize=True)
                final_bytes = buf.getvalue()
                mime = "image/jpeg"
            else:
                buf = io.BytesIO()
                rgb.save(buf, format="PNG", optimize=True)
                final_bytes = buf.getvalue()
                mime = "image/png"
                if len(final_bytes) > PNG_PREFERRED_MAX_BYTES:
                    jbuf = io.BytesIO()
                    rgb.save(jbuf, format="JPEG", quality=85, optimize=True)
                    jpg_bytes = jbuf.getvalue()
                    if len(jpg_bytes) < len(final_bytes):
                        final_bytes = jpg_bytes
                        mime = "image/jpeg"

            if len(final_bytes) > MAX_VISUAL_ASSET_BYTES:
                return None
            return final_bytes, mime, out_w, out_h
    except Exception:
        return None


def _match_candidate_page(
    candidate: _HtmlImageCandidate,
    norm_page_texts: list[tuple[int, str]],
) -> int:
    if not norm_page_texts:
        return 1

    # Try caption / anchor substring match against logical pages (figcaption text is in page.text).
    probe = _clean_inline_text(candidate.anchor_text or candidate.caption).lower()
    if len(probe) >= 16:
        for needle in (probe[:64], probe[-64:]):
            if len(needle) < 16:
                continue
            for page_num, norm_text in norm_page_texts:
                if needle in norm_text:
                    return page_num

    # Proportional fallback preserving reading order across logical pages.
    if len(norm_page_texts) == 1:
        return norm_page_texts[0][0]
    ratio = (candidate.order_index + 0.5) / max(1, candidate.total_candidates)
    idx = min(len(norm_page_texts) - 1, max(0, int(ratio * len(norm_page_texts))))
    return norm_page_texts[idx][0]


def _build_html_page_blocks(
    pages: list[PaperPage],
    assets_by_page: dict[int, list[PaperVisualAsset]],
) -> dict[int, list[PaperPageBlock]]:
    """Build interleaved paragraph + figure_image blocks for HTML pages containing visuals."""
    blocks_by_page: dict[int, list[PaperPageBlock]] = {}
    for page in pages:
        page_assets = assets_by_page.get(page.page_number)
        if not page_assets:
            continue
        raw_paras = [p.strip() for p in re.split(r"\n{2,}", page.text or "") if p.strip()]
        if len(raw_paras) <= 1 and "\n" in (page.text or ""):
            raw_paras = [line.strip() for line in (page.text or "").splitlines() if line.strip()]

        # Match each asset to the paragraph containing its caption so the figure appears inline above it.
        insert_before: dict[int, list[PaperVisualAsset]] = {}
        unmatched: list[PaperVisualAsset] = []
        norm_paras = [_clean_inline_text(p).lower() for p in raw_paras]
        for asset in page_assets:
            cap_probe = _clean_inline_text(asset.caption).lower()[:60]
            placed = False
            if len(cap_probe) >= 14:
                for p_idx, np in enumerate(norm_paras):
                    if cap_probe in np:
                        insert_before.setdefault(p_idx, []).append(asset)
                        placed = True
                        break
            if not placed:
                unmatched.append(asset)

        page_blocks: list[PaperPageBlock] = []
        for p_idx, para in enumerate(raw_paras):
            for asset in insert_before.get(p_idx, []):
                page_blocks.append(
                    PaperPageBlock(
                        block_type="figure_image",
                        asset_id=asset.asset_id,
                        caption=asset.caption,
                    )
                )
            page_blocks.append(PaperPageBlock(block_type="paragraph", text=para))
        for asset in unmatched:
            page_blocks.append(
                PaperPageBlock(
                    block_type="figure_image",
                    asset_id=asset.asset_id,
                    caption=asset.caption,
                )
            )
        if page_blocks:
            blocks_by_page[page.page_number] = page_blocks
    return blocks_by_page


async def extract_html_visual_assets_and_blocks(
    raw_bytes: bytes,
    *,
    base_url: str = "",
    paper_id: str,
    pages: list[PaperPage] | None = None,
    max_assets: int = MAX_VISUAL_ASSETS_PER_PAPER,
    min_width: int = MIN_EXTRACTED_IMAGE_WIDTH,
    min_height: int = MIN_EXTRACTED_IMAGE_HEIGHT,
    http_client: httpx.AsyncClient | None = None,
    dns_resolver: Callable[[str], list[str]] | None = None,
    total_budget_seconds: float = HTML_IMAGE_TOTAL_BUDGET_S,
) -> tuple[list[tuple[PaperVisualAsset, bytes]], dict[int, list[PaperPageBlock]]]:
    """Extract, download (SSRF-safe), normalize, and map figures from an HTML article."""
    if not raw_bytes:
        return [], {}

    cap = max(1, int(max_assets))
    candidates = _discover_html_image_candidates(
        raw_bytes,
        base_url=base_url,
        max_candidates=min(cap * 2, 32),
    )
    if not candidates:
        return [], {}

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=False,
        timeout=HTML_IMAGE_PER_REQUEST_TIMEOUT_S,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; paper-qa-agent/1.0)",
            "Accept": "image/png,image/jpeg,image/webp,image/*;q=0.8",
        },
    )

    sem = asyncio.Semaphore(HTML_IMAGE_FETCH_CONCURRENCY)

    async def _fetch_one(cand: _HtmlImageCandidate) -> tuple[_HtmlImageCandidate, bytes | None]:
        async with sem:
            fetched = await _fetch_public_image_bytes(client, cand.url, dns_resolver=dns_resolver)
            return cand, (fetched[0] if fetched else None)

    try:
        tasks = [asyncio.create_task(_fetch_one(c)) for c in candidates]
        done, pending = await asyncio.wait(tasks, timeout=total_budget_seconds)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    finally:
        if owns_client:
            await client.aclose()

    fetched_by_order: dict[int, tuple[_HtmlImageCandidate, bytes]] = {}
    for task in done:
        if task.cancelled():
            continue
        try:
            cand, img_raw = task.result()
        except Exception:
            continue
        if img_raw:
            fetched_by_order[cand.order_index] = (cand, img_raw)

    if not fetched_by_order:
        return [], {}

    page_list = list(pages or [])
    norm_page_texts = [(p.page_number, _clean_inline_text(p.text).lower()) for p in page_list]

    extracted: list[tuple[PaperVisualAsset, bytes]] = []
    assets_by_page: dict[int, list[PaperVisualAsset]] = {}
    seen_hashes: set[str] = set()

    for order_idx in sorted(fetched_by_order):
        if len(extracted) >= cap:
            break
        cand, img_raw = fetched_by_order[order_idx]
        normalized = await asyncio.to_thread(
            _normalize_raster_image,
            img_raw,
            min_width=min_width,
            min_height=min_height,
        )
        if normalized is None:
            continue
        final_bytes, mime, width, height = normalized
        digest = hashlib.sha256(final_bytes).hexdigest()[:16]
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        page_num = _match_candidate_page(cand, norm_page_texts)
        page_seq = len(assets_by_page.get(page_num, [])) + 1
        caption = cand.caption or f"Embedded figure {len(extracted) + 1} on page {page_num}"
        asset = PaperVisualAsset(
            asset_id=f"p{page_num}_img{page_seq}_{digest[:8]}",
            paper_id=paper_id,
            page_number=page_num,
            kind="embedded_image",
            mime_type="image/jpeg" if mime == "image/jpeg" else "image/png",
            width=width,
            height=height,
            caption=caption,
        )
        extracted.append((asset, final_bytes))
        assets_by_page.setdefault(page_num, []).append(asset)

    blocks_by_page = _build_html_page_blocks(page_list, assets_by_page) if page_list else {}
    return extracted, blocks_by_page

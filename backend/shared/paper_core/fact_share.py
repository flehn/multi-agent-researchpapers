"""Shareable fact helpers for the Python BFF (parity with Rust Edge BFF)."""

from __future__ import annotations

import html as html_lib
import os
import re
import time
from typing import Any

from paper_core.feed import FeedFactCard, PaperFact, UserInterestProfile
from paper_core.models import PaperMetadata

OG_WIDTH = 1200
OG_HEIGHT = 630

_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9.:-]+$")


def evidence_label(rating: int) -> str:
    if rating >= 4:
        return "Strong Evidence"
    if rating == 3:
        return "Moderate Evidence"
    return "Low Evidence"


def challenge_label(status: str | None) -> str | None:
    mapping = {
        "weakened": "Weakened",
        "contested": "Contested",
        "nuanced": "Nuanced",
        "robust": "Stress-tested",
    }
    return mapping.get((status or "").strip().lower())


def truncate_chars(text: str, max_chars: int) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    target = max(1, max_chars - 1)
    cut = cleaned[:target]
    space_idx = cut.rfind(" ")
    if space_idx > target // 2:
        cut = cut[:space_idx]
    return f"{cut.rstrip(' ,;:.')}…"


def sanitize_public_study(
    meta: PaperMetadata,
    *,
    role: str,
    citation_pages: list[int] | None = None,
) -> dict[str, Any]:
    """Return safe public bibliographic study metadata with uploader/internal keys stripped."""
    analysis = meta.analysis
    raw_ref = (meta.source_ref or "").strip()
    source_url = raw_ref if raw_ref.startswith(("https://", "http://")) else ""
    return {
        "paper_id": meta.paper_id,
        "role": role,
        "title": (meta.title or (analysis.title if analysis else "") or "").strip(),
        "authors": list((analysis.authors if analysis else [])[:12]),
        "journal": (analysis.journal if analysis else "").strip(),
        "publication_year": analysis.publication_year if analysis else None,
        "doi": (meta.doi or "").strip(),
        "arxiv_id": (meta.arxiv_id or "").strip(),
        "source_url": source_url,
        "page_count": int(meta.page_count or 0),
        "summary": (analysis.summary if analysis else "").strip(),
        "study_type": (analysis.study_type if analysis else "").strip(),
        "sample_size": (analysis.sample_size if analysis else "").strip(),
        "main_approach": (analysis.main_approach if analysis else "").strip(),
        "key_findings": list((analysis.key_findings if analysis else [])[:6]),
        "limitations": list((analysis.limitations if analysis else [])[:4]),
        "topics": list((analysis.topics if analysis else [])[:6]),
        "citation_pages": list(citation_pages or []),
    }


def collect_study_refs(fact: PaperFact) -> list[tuple[str, str, list[int]]]:
    """Return deduplicated (paper_id, role, citation_pages) tuples in display order."""
    seen: set[str] = set()
    refs: list[tuple[str, str, list[int]]] = []

    primary_id = (fact.paper_id or "").strip()
    if primary_id and primary_id not in seen:
        seen.add(primary_id)
        refs.append((primary_id, "primary", list(fact.citation_pages or [])))

    for pid in fact.supporting_paper_ids or []:
        cleaned = (pid or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            refs.append((cleaned, "supporting", []))

    for pid in fact.contradicting_paper_ids or []:
        cleaned = (pid or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            refs.append((cleaned, "contradicting", []))

    for ch in fact.challenges or []:
        cleaned = (ch.paper_id or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            refs.append((cleaned, "contradicting", []))

    return refs


def build_fact_card(
    fact: PaperFact,
    profile: UserInterestProfile | None = None,
) -> FeedFactCard:
    normalized = fact.ensure_defaults()
    saved_ids = set(profile.saved_fact_ids) if profile else set()
    liked_ids = set(profile.liked_fact_ids) if profile else set()
    saved_versions = dict(profile.saved_fact_versions) if profile else {}
    is_saved = normalized.fact_id in saved_ids
    seen_ver = saved_versions.get(normalized.fact_id)
    evidence_updated = bool(
        is_saved and seen_ver is not None and normalized.challenge_version > seen_ver
    )
    visual_url = (
        f"/api/papers/{normalized.paper_id}/visuals/{normalized.visual_asset_id}"
        if normalized.visual_asset_id
        else ""
    )
    return FeedFactCard(
        **normalized.model_dump(),
        relevance_score=0.0,
        matched_interests=[],
        saved=is_saved,
        liked=normalized.fact_id in liked_ids,
        evidence_updated=evidence_updated,
        visual_image_url=visual_url,
    )


_PAPER_ROLE_ORDER: dict[str, int] = {
    "primary": 0,
    "supporting": 1,
    "contradicting": 2,
}


def list_related_facts_for_paper(
    paper_id: str,
    all_facts: list[PaperFact],
    profile: UserInterestProfile | None = None,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return verified, non-superseded facts linked to paper_id as primary/supporting/contradicting."""
    target = (paper_id or "").strip()
    if not target:
        return []
    capped = max(1, min(int(limit or 50), 100))
    matched: list[tuple[int, int, str, PaperFact, str]] = []
    for raw in all_facts:
        fact = raw.ensure_defaults()
        if fact.verification_status != "verified":
            continue
        if fact.fact_status == "superseded":
            continue
        role: str | None = None
        for ref_pid, ref_role, _ in collect_study_refs(fact):
            if ref_pid == target:
                role = ref_role
                break
        if role is None:
            continue
        matched.append((_PAPER_ROLE_ORDER.get(role, 9), fact.created_at_ms, fact.fact_id, fact, role))

    # Primary facts first, then supporting, then contradicting; newest first within each role.
    matched.sort(key=lambda item: (-item[0], item[1], item[2]), reverse=True)
    items: list[dict[str, Any]] = []
    for _, _, _, fact, role in matched[:capped]:
        card_dict = build_fact_card(fact, profile).model_dump()
        card_dict["paper_role"] = role
        items.append(card_dict)
    return items


def resolve_public_origin(headers: dict[str, str], configured_base_url: str = "") -> str:
    configured = (configured_base_url or os.getenv("PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if configured.startswith(("https://", "http://")):
        return configured

    lower_headers = {k.lower(): v for k, v in headers.items()}
    proto = (lower_headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    for key in ("x-forwarded-host", "host"):
        raw = (lower_headers.get(key) or "").split(",")[0].strip()
        if raw and len(raw) <= 253 and _SAFE_HOST_RE.match(raw):
            if proto in {"http", "https"}:
                scheme = proto
            elif raw.startswith(("localhost", "127.0.0.1")):
                scheme = "http"
            else:
                scheme = "https"
            return f"{scheme}://{raw}"
    return ""


def share_headline(fact: PaperFact) -> str:
    """Headline of a shared fact: its plain question, or the finding for facts without one."""
    return (fact.intro_question or "").strip() or (fact.claim_text or "").strip() or "Research finding"


def share_summary(fact: PaperFact) -> str:
    """The answer below the headline, in the simplest wording the fact has."""
    options = [fact.plain_description, fact.key_caveat]
    if (fact.intro_question or "").strip():
        options = [fact.simple_finding, fact.claim_text, *options]
    return next((text.strip() for text in options if (text or "").strip()), "")


def build_meta_description(fact: PaperFact, study_count: int) -> str:
    parts = [evidence_label(int(fact.evidence_rating or 3))]
    if (fact.study_design_label or "").strip():
        parts.append(fact.study_design_label.strip())
    if (fact.sample_size or "").strip():
        parts.append(fact.sample_size.strip())
    if study_count > 1:
        parts.append(f"{study_count} studies")
    labels = " · ".join(parts)
    summary = share_summary(fact) or (fact.paper_title or "").strip()
    if not summary:
        return truncate_chars(labels, 220)
    # Apps cut long descriptions, so the plain sentence comes before the labels.
    return truncate_chars(f"{truncate_chars(summary, 160)} ({labels})", 220)


def render_fact_share_html(
    *,
    spa_template: str | None,
    fact: PaperFact | None,
    studies: list[dict[str, Any]],
    fact_id: str,
    public_origin: str,
) -> str:
    share_path = f"/facts/{fact_id}"
    share_url = f"{public_origin}{share_path}" if public_origin else share_path
    og_image_url = (
        f"{public_origin}/api/feed/{fact_id}/og-image.png"
        if public_origin
        else f"/api/feed/{fact_id}/og-image.png"
    )

    if fact is not None:
        normalized = fact.ensure_defaults()
        short_claim = truncate_chars(share_headline(normalized), 96)
        study_count = max(len(studies), len(collect_study_refs(normalized)), 1)
        meta_desc = build_meta_description(normalized, study_count)
        page_title = f"{short_claim} — Paper Q&A"
        e_url = html_lib.escape(share_url, quote=True)
        e_title = html_lib.escape(short_claim, quote=True)
        e_desc = html_lib.escape(meta_desc, quote=True)
        e_img = html_lib.escape(og_image_url, quote=True)
        og_block = (
            f'    <link rel="canonical" href="{e_url}" />\n'
            f'    <meta property="og:type" content="article" />\n'
            f'    <meta property="og:site_name" content="Paper Q&amp;A" />\n'
            f'    <meta property="og:url" content="{e_url}" />\n'
            f'    <meta property="og:title" content="{e_title}" />\n'
            f'    <meta property="og:description" content="{e_desc}" />\n'
            f'    <meta property="og:image" content="{e_img}" />\n'
            f'    <meta property="og:image:secure_url" content="{e_img}" />\n'
            f'    <meta property="og:image:type" content="image/png" />\n'
            f'    <meta property="og:image:width" content="{OG_WIDTH}" />\n'
            f'    <meta property="og:image:height" content="{OG_HEIGHT}" />\n'
            f'    <meta property="og:image:alt" content="{e_title}" />\n'
            f'    <meta name="twitter:card" content="summary_large_image" />\n'
            f'    <meta name="twitter:title" content="{e_title}" />\n'
            f'    <meta name="twitter:description" content="{e_desc}" />\n'
            f'    <meta name="twitter:image" content="{e_img}" />\n'
        )
        paper_title = normalized.paper_title or ""
    else:
        page_title = "Finding not found — Paper Q&A"
        short_claim = page_title
        meta_desc = "This shared research finding could not be found on Paper Q&A."
        e_title = html_lib.escape(page_title, quote=True)
        e_desc = html_lib.escape(meta_desc, quote=True)
        og_block = (
            '    <meta property="og:type" content="website" />\n'
            '    <meta property="og:site_name" content="Paper Q&amp;A" />\n'
            f'    <meta property="og:title" content="{e_title}" />\n'
            f'    <meta property="og:description" content="{e_desc}" />\n'
        )
        paper_title = ""

    if spa_template:
        rendered = re.sub(
            r"<title>.*?</title>",
            f"<title>{html_lib.escape(page_title)}</title>",
            spa_template,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        )
        rendered = re.sub(
            r'<meta\s+name="description"[^>]*>',
            f'<meta name="description" content="{html_lib.escape(meta_desc, quote=True)}" />',
            rendered,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if "</head>" in rendered:
            rendered = rendered.replace("</head>", f"{og_block}  </head>", 1)
        return rendered

    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "  <head>\n"
        '    <meta charset="UTF-8" />\n'
        '    <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"    <title>{html_lib.escape(page_title)}</title>\n"
        f'    <meta name="description" content="{html_lib.escape(meta_desc, quote=True)}" />\n'
        f"{og_block}"
        "  </head>\n"
        '  <body style="font-family: Georgia, serif; background:#f3f1ec; color:#141413; max-width:720px; margin:48px auto; padding:24px;">\n'
        '    <p style="font-family: system-ui, sans-serif; font-size:12px; letter-spacing:0.12em; text-transform:uppercase; color:#5f5c55;">Paper Q&amp;A · Verified Finding</p>\n'
        f"    <h1>{html_lib.escape(short_claim)}</h1>\n"
        f"    <p>{html_lib.escape(meta_desc)}</p>\n"
        f"    <p>{html_lib.escape(paper_title)}</p>\n"
        "  </body>\n"
        "</html>\n"
    )


def render_fact_og_png(fact: PaperFact, study_count: int) -> bytes:
    """Render a 1200x630 editorial Open Graph PNG card via PyMuPDF."""
    import pymupdf

    normalized = fact.ensure_defaults()
    doc = pymupdf.open()
    page = doc.new_page(width=OG_WIDTH, height=OG_HEIGHT)

    # Warm alabaster background + editorial card
    page.draw_rect(pymupdf.Rect(0, 0, OG_WIDTH, OG_HEIGHT), fill=(0.953, 0.945, 0.925), color=None)
    card = pymupdf.Rect(44, 38, OG_WIDTH - 44, OG_HEIGHT - 38)
    page.draw_rect(card, fill=(0.984, 0.980, 0.973), color=(0.831, 0.812, 0.776), width=2)
    page.draw_rect(
        pymupdf.Rect(44, 38, OG_WIDTH - 44, 45),
        fill=(0.078, 0.078, 0.075),
        color=None,
    )

    # Brand header
    page.insert_text(
        pymupdf.Point(92, 92),
        "PAPER Q&A  ·  VERIFIED RESEARCH FINDING",
        fontsize=16,
        fontname="helv",
        color=(0.37, 0.36, 0.33),
    )

    rating = int(normalized.evidence_rating or 3)
    ev_text = evidence_label(rating)
    if rating >= 4:
        ev_color = (0.176, 0.353, 0.263)
    elif rating == 3:
        ev_color = (0.549, 0.337, 0.173)
    else:
        ev_color = (0.557, 0.173, 0.196)

    badge_line = ev_text
    if normalized.study_design_label:
        badge_line += f"  ·  {normalized.study_design_label}"
    ch = challenge_label(normalized.challenge_status)
    if ch:
        badge_line += f"  ·  {ch}"
    page.insert_text(pymupdf.Point(92, 130), badge_line, fontsize=18, fontname="hebo", color=ev_color)

    page.draw_line(
        pymupdf.Point(92, 152),
        pymupdf.Point(OG_WIDTH - 92, 152),
        color=(0.898, 0.886, 0.855),
        width=1,
    )

    claim = truncate_chars(share_headline(normalized), 210)
    page.insert_textbox(
        pymupdf.Rect(92, 174, OG_WIDTH - 92, 390),
        claim,
        fontsize=38 if len(claim) > 120 else 44,
        fontname="tibo",
        color=(0.078, 0.078, 0.075),
    )

    subtitle = share_summary(normalized)
    if subtitle:
        page.insert_textbox(
            pymupdf.Rect(92, 396, OG_WIDTH - 92, 476),
            truncate_chars(subtitle, 165),
            fontsize=20,
            fontname="helv",
            color=(0.282, 0.275, 0.255),
        )

    page.draw_line(
        pymupdf.Point(92, 492),
        pymupdf.Point(OG_WIDTH - 92, 492),
        color=(0.898, 0.886, 0.855),
        width=1,
    )
    study_word = "study" if study_count == 1 else "studies"
    source_title = truncate_chars(normalized.paper_title or "Research Library", 68)
    page.insert_text(
        pymupdf.Point(92, 534),
        source_title,
        fontsize=19,
        fontname="hebo",
        color=(0.078, 0.078, 0.075),
    )
    meta_line = f"{study_count} {study_word}"
    if (normalized.sample_size or "").strip():
        meta_line += f"  ·  {normalized.sample_size.strip()}"
    page.insert_text(
        pymupdf.Point(92, 564),
        truncate_chars(meta_line, 70),
        fontsize=16,
        fontname="helv",
        color=(0.37, 0.36, 0.33),
    )

    pix = page.get_pixmap(alpha=False)
    png_bytes = bytes(pix.tobytes("png"))
    doc.close()
    return png_bytes


class SpaHtmlCache:
    """Short-TTL cache for SPA index.html stored in S3."""

    def __init__(self, ttl_seconds: float = 30.0) -> None:
        self._ttl = ttl_seconds
        self._html: str | None = None
        self._expires_at: float = 0.0

    def get(self, bucket: str) -> str | None:
        cleaned = (bucket or "").strip()
        if not cleaned:
            return None
        now = time.monotonic()
        if self._html is not None and now < self._expires_at:
            return self._html
        try:
            import boto3

            obj = boto3.client("s3").get_object(Bucket=cleaned, Key="index.html")
            body = obj["Body"].read().decode("utf-8")
            self._html = body
            self._expires_at = now + self._ttl
            return body
        except Exception:
            return None

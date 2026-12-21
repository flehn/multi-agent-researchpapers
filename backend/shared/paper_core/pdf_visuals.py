"""Spatial clustering and caption-anchored cropping for PDF vector figures.

PyMuPDF exposes vector graphics (matplotlib, TikZ, ggplot2, Illustrator plots) via
``page.get_drawings()``. A naive page-wide union of all drawing bounding boxes gets
polluted by decorative title bars, footnote rules, and multi-column layouts, producing
nearly full-page renders instead of individual cropped charts.

This module:
1. Filters out isolated page-wide horizontal/vertical rules and chrome.
2. Clusters remaining drawings into tightly connected spatial components (keeping
   two-column gutters intact), then merges stacked/side-by-side subplots belonging to
   the same figure.
3. Matches each figure cluster to its nearest column-consistent ``Figure N`` caption.
4. Expands each cluster to include adjacent axis labels, tick marks, subplot titles,
   and legends while respecting hard barriers formed by neighboring prose columns and
   captions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

Rect = tuple[float, float, float, float]
TextBlock = tuple[Rect, str]

_SECTION_HEADING_RE = re.compile(
    r"^(?:abstract|introduction|background|related\s+work|method(?:s|ology)?|"
    r"experiments?|results?|discussion|conclusion(?:s)?|references|appendix|"
    r"\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{1,60})$",
    re.IGNORECASE,
)
# A real caption ("Figure 1 | What", "Fig. 2: ..."), not a sentence such as "Figure 3 shows ...".
_FIGURE_CAPTION_START_RE = re.compile(
    r"^\s*(?:[Ff]igure|FIGURE|[Ff]ig\.?|FIG\.?)\s*\d+[A-Za-z]?\s*(?:[:.|\-–—]|[A-Z])"
)


@dataclass
class VectorFigureRegion:
    """A cropped vector figure region on a PDF page with its matched caption."""

    bbox: Rect
    caption: str
    drawing_count: int


def _rect_overlap_ratio(inner: Rect, outer: Rect) -> float:
    ix0 = max(inner[0], outer[0])
    iy0 = max(inner[1], outer[1])
    ix1 = min(inner[2], outer[2])
    iy1 = min(inner[3], outer[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    inner_area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter_area / inner_area


def _pad_rect(r: Rect, pad: float) -> Rect:
    return (r[0] - pad, r[1] - pad, r[2] + pad, r[3] + pad)


def _x_overlap(a: Rect, b: Rect) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _y_overlap(a: Rect, b: Rect) -> float:
    return max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _rects_close(a: Rect, b: Rect, *, gap_x: float, gap_y: float) -> bool:
    return not (
        a[2] + gap_x < b[0]
        or b[2] + gap_x < a[0]
        or a[3] + gap_y < b[1]
        or b[3] + gap_y < a[1]
    )


def _union_rects(rects: list[Rect]) -> Rect:
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _is_prose_block(
    rect: Rect,
    text: str,
    *,
    fig_caption_re: re.Pattern[str],
    table_caption_re: re.Pattern[str],
) -> bool:
    """Return True for multi-sentence body prose paragraphs (e.g., Abstract, Introduction)."""
    if fig_caption_re.search(text) or table_caption_re.search(text):
        return False
    if len(text) >= 120:
        return True
    # Also catch narrow-column prose blocks with >= 18 words and reasonable height.
    return len(text.split()) >= 18 and (rect[3] - rect[1]) >= 30.0


DrawingItem = tuple[Rect, int]


def _filter_figure_drawings(
    raw_drawings: list[DrawingItem],
    *,
    page_rect: Rect,
    excluded_rects: list[Rect],
) -> list[DrawingItem]:
    """Remove page chrome, table/image overlaps, and isolated page-wide rules."""
    page_w = max(1.0, page_rect[2] - page_rect[0])
    page_h = max(1.0, page_rect[3] - page_rect[1])

    candidates: list[DrawingItem] = []
    for dr, weight in raw_drawings:
        w = dr[2] - dr[0]
        h = dr[3] - dr[1]
        if w < 0.1 and h < 0.1:
            continue
        # Ignore header/footer chrome near top and bottom margins.
        if dr[1] < page_rect[1] + page_h * 0.04 or dr[3] > page_rect[1] + page_h * 0.94:
            continue
        # Ignore full-page background/border rectangles.
        if w >= page_w * 0.85 and h >= page_h * 0.80:
            continue
        # Ignore drawings inside already-extracted tables or embedded raster images.
        # Table rules have zero height, so give them area before measuring overlap, and pad the
        # excluded box because find_tables() can stop a few points short of the outer rules.
        if any(
            _rect_overlap_ratio(_pad_rect(dr, 0.5), _pad_rect(ex, 6.0)) >= 0.5
            for ex in excluded_rects
        ):
            continue
        candidates.append((dr, max(1, int(weight))))

    if not candidates:
        return []

    def _is_long_thin_hrule(r: Rect) -> bool:
        return (r[3] - r[1]) <= 4.0 and (r[2] - r[0]) >= page_w * 0.50

    def _is_long_thin_vrule(r: Rect) -> bool:
        return (r[2] - r[0]) <= 4.0 and (r[3] - r[1]) >= page_h * 0.50

    non_rules = [r for r, _ in candidates if not (_is_long_thin_hrule(r) or _is_long_thin_vrule(r))]

    kept: list[DrawingItem] = []
    for r, weight in candidates:
        if _is_long_thin_hrule(r):
            # Keep a wide horizontal line only if it is an axis/gridline touching real plot shapes.
            neighbors = sum(
                1
                for nr in non_rules
                if _x_overlap(r, nr) > 0.0 and not (nr[3] + 16.0 < r[1] or nr[1] - 16.0 > r[3])
            )
            if neighbors < 2:
                continue
        elif _is_long_thin_vrule(r):
            neighbors = sum(
                1
                for nr in non_rules
                if _y_overlap(r, nr) > 0.0 and not (nr[2] + 16.0 < r[0] or nr[0] - 16.0 > r[2])
            )
            if neighbors < 2:
                continue
        kept.append((r, weight))

    return kept


def _cluster_rects(
    items: list[DrawingItem],
    *,
    gap_x: float = 14.0,
    gap_y: float = 18.0,
) -> list[tuple[Rect, int]]:
    """Group nearby drawing rects into connected components without bridging column gutters."""
    n = len(items)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    # Sort by x0 for a fast sweep-line neighbor check (avoids O(n^2) on dense scatter plots).
    order = sorted(range(n), key=lambda idx: items[idx][0][0])
    for pos_a in range(n):
        idx_a = order[pos_a]
        ra = items[idx_a][0]
        max_x = ra[2] + gap_x
        for pos_b in range(pos_a + 1, n):
            idx_b = order[pos_b]
            rb = items[idx_b][0]
            if rb[0] > max_x:
                break
            if _rects_close(ra, rb, gap_x=gap_x, gap_y=gap_y):
                union(idx_a, idx_b)

    groups: dict[int, list[DrawingItem]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(items[i])

    clusters: list[tuple[Rect, int]] = []
    for members in groups.values():
        bbox = _union_rects([r for r, _ in members])
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        count = sum(wt for _, wt in members)
        # Drop isolated thin rules (e.g., footnote separator bars) and stray single dots.
        if (h <= 5.0 and count <= 2) or (w <= 5.0 and count <= 2):
            continue
        if w < 12.0 and h < 12.0 and count < 3:
            continue
        clusters.append((bbox, count))

    return clusters


def _has_block_between_vertically(top_rect: Rect, bottom_rect: Rect, blocks: list[Rect]) -> bool:
    band_y0 = top_rect[3]
    band_y1 = bottom_rect[1]
    if band_y1 <= band_y0:
        return False
    band_x0 = min(top_rect[0], bottom_rect[0])
    band_x1 = max(top_rect[2], bottom_rect[2])
    band_w = max(1.0, band_x1 - band_x0)
    for br in blocks:
        cy = 0.5 * (br[1] + br[3])
        if not (band_y0 <= cy <= band_y1):
            continue
        xo = max(0.0, min(br[2], band_x1) - max(br[0], band_x0))
        if xo / min(band_w, max(1.0, br[2] - br[0])) >= 0.3:
            return True
    return False


def _has_block_between_horizontally(left_rect: Rect, right_rect: Rect, blocks: list[Rect]) -> bool:
    band_x0 = left_rect[2]
    band_x1 = right_rect[0]
    if band_x1 <= band_x0:
        return False
    band_y0 = min(left_rect[1], right_rect[1])
    band_y1 = max(left_rect[3], right_rect[3])
    band_h = max(1.0, band_y1 - band_y0)
    for br in blocks:
        cx = 0.5 * (br[0] + br[2])
        if not (band_x0 <= cx <= band_x1):
            continue
        yo = max(0.0, min(br[3], band_y1) - max(br[1], band_y0))
        if yo / min(band_h, max(1.0, br[3] - br[1])) >= 0.3:
            return True
    return False


def _merge_subplot_clusters(
    clusters: list[tuple[Rect, int]],
    *,
    page_rect: Rect,
    caption_rects: list[Rect],
    prose_rects: list[Rect],
) -> list[tuple[Rect, int]]:
    """Merge stacked or side-by-side subplots belonging to the same figure."""
    if len(clusters) <= 1:
        return clusters

    page_h = max(1.0, page_rect[3] - page_rect[1])
    blocking_rects = caption_rects + prose_rects
    merged = list(clusters)

    changed = True
    while changed:
        changed = False
        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                ra, ca = merged[i]
                rb, cb = merged[j]
                union_box = _union_rects([ra, rb])
                if (union_box[3] - union_box[1]) > page_h * 0.78:
                    continue

                wa = max(1.0, ra[2] - ra[0])
                wb = max(1.0, rb[2] - rb[0])
                ha = max(1.0, ra[3] - ra[1])
                hb = max(1.0, rb[3] - rb[1])

                # Case 1: Vertically stacked subplots in the same column (e.g. top/bottom panels).
                top_r, bot_r = (ra, rb) if ra[1] <= rb[1] else (rb, ra)
                v_gap = bot_r[1] - top_r[3]
                x_ov_ratio = _x_overlap(ra, rb) / min(wa, wb)
                if (
                    -5.0 <= v_gap <= 65.0
                    and x_ov_ratio >= 0.45
                    and not _has_block_between_vertically(top_r, bot_r, blocking_rects)
                ):
                    merged[i] = (union_box, ca + cb)
                    merged.pop(j)
                    changed = True
                    break

                # Case 2: Side-by-side subfigures (a)/(b) sharing a figure caption.
                left_r, right_r = (ra, rb) if ra[0] <= rb[0] else (rb, ra)
                h_gap = right_r[0] - left_r[2]
                y_ov_ratio = _y_overlap(ra, rb) / min(ha, hb)
                if (
                    -5.0 <= h_gap <= 45.0
                    and y_ov_ratio >= 0.50
                    and not _has_block_between_horizontally(left_r, right_r, prose_rects)
                ):
                    shared_caption = any(
                        _x_overlap(cr, left_r) > 0.0
                        and _x_overlap(cr, right_r) > 0.0
                        and (
                            (0.0 <= cr[1] - union_box[3] <= 95.0)
                            or (0.0 <= union_box[1] - cr[3] <= 55.0)
                        )
                        for cr in caption_rects
                    )
                    if shared_caption or (h_gap <= 28.0 and len(caption_rects) <= 1):
                        merged[i] = (union_box, ca + cb)
                        merged.pop(j)
                        changed = True
                        break
            if changed:
                break

    return merged


def _match_caption_to_cluster(
    cluster_bbox: Rect,
    caption_blocks: list[TextBlock],
) -> TextBlock | None:
    """Find the closest column-consistent Figure caption for ``cluster_bbox``."""
    best: tuple[float, TextBlock] | None = None
    cx0, cy0, cx1, cy1 = cluster_bbox
    # Allow left slack for y-axis labels that sit between the column edge and the vector axes.
    expanded_x0 = cx0 - 70.0
    expanded_x1 = cx1 + 25.0

    for cap_rect, cap_text in caption_blocks:
        tx0, ty0, tx1, ty1 = cap_rect
        if ty0 >= cy1 - 6.0:
            v_dist = max(0.0, ty0 - cy1)
            max_v = 105.0
        elif ty1 <= cy0 + 6.0:
            v_dist = max(0.0, cy0 - ty1)
            max_v = 60.0
        else:
            v_dist = 0.0
            max_v = 60.0
        if v_dist > max_v:
            continue

        x_ov = max(0.0, min(tx1, expanded_x1) - max(tx0, expanded_x0))
        if x_ov <= 0.0:
            # Penalize captions in a different column.
            h_gap = min(abs(tx0 - cx1), abs(cx0 - tx1))
            score = v_dist + 200.0 + h_gap
        else:
            # Prefer captions below the figure slightly over captions above it.
            above_penalty = 10.0 if ty1 <= cy0 + 6.0 else 0.0
            score = v_dist + above_penalty

        if best is None or score < best[0]:
            best = (score, (cap_rect, cap_text))

    if best is not None and best[0] < 180.0:
        return best[1]
    return None


def _expand_cluster_with_labels(
    cluster_bbox: Rect,
    *,
    page_rect: Rect,
    raw_text_blocks: list[TextBlock],
    prose_rects: list[Rect],
    matched_caption: TextBlock | None,
    other_cluster_bboxes: list[Rect],
    separator_rects: list[Rect],
    fig_caption_re: re.Pattern[str],
    table_caption_re: re.Pattern[str],
) -> Rect:
    """Expand a vector cluster bbox to include plot axis/legend labels without bleeding into prose."""
    cx0, cy0, cx1, cy1 = cluster_bbox
    page_w = max(1.0, page_rect[2] - page_rect[0])
    page_mid_x = 0.5 * (page_rect[0] + page_rect[2])
    is_single_col = (cx1 - cx0) < page_w * 0.52

    left_barrier = page_rect[0]
    right_barrier = page_rect[2]
    top_barrier = page_rect[1]
    bottom_barrier = page_rect[3]

    # Neighboring prose paragraphs establish hard column and vertical boundaries.
    for pr in prose_rects:
        if _y_overlap(pr, cluster_bbox) > 0.0:
            if pr[2] <= cx0 + 4.0:
                left_barrier = max(left_barrier, pr[2] + 3.0)
            elif pr[0] >= cx1 - 4.0:
                right_barrier = min(right_barrier, pr[0] - 3.0)
        if _x_overlap(pr, cluster_bbox) > 0.0:
            if pr[3] <= cy0 + 4.0:
                top_barrier = max(top_barrier, pr[3] + 2.0)
            elif pr[1] >= cy1 - 4.0:
                bottom_barrier = min(bottom_barrier, pr[1] - 2.0)

    # Other figure clusters on the same page also act as boundaries.
    for ob in other_cluster_bboxes:
        if _x_overlap(ob, cluster_bbox) > 0.0:
            if ob[3] <= cy0:
                top_barrier = max(top_barrier, ob[3] + 2.0)
            elif ob[1] >= cy1:
                bottom_barrier = min(bottom_barrier, ob[1] - 2.0)
        if _y_overlap(ob, cluster_bbox) > 0.0:
            if ob[2] <= cx0:
                left_barrier = max(left_barrier, ob[2] + 2.0)
            elif ob[0] >= cx1:
                right_barrier = min(right_barrier, ob[0] - 2.0)

    # Page-wide rules that are not part of a plot (running-header/footer/title rules) are hard
    # vertical boundaries, so header text above such a rule is never mistaken for a plot label.
    for sr in separator_rects:
        if _x_overlap(sr, cluster_bbox) > 0.0:
            if sr[3] <= cy0:
                top_barrier = max(top_barrier, sr[3] + 2.0)
            elif sr[1] >= cy1:
                bottom_barrier = min(bottom_barrier, sr[1] - 2.0)

    # Matched caption bounds the vertical edge and hints the figure's column span.
    cap_x0: float | None = None
    cap_x1: float | None = None
    if matched_caption is not None:
        cap_rect, _ = matched_caption
        cap_x0, cap_y0, cap_x1, cap_y1 = cap_rect
        if cap_y0 >= cy1 - 6.0:
            bottom_barrier = min(bottom_barrier, cap_y0 - 2.0)
        elif cap_y1 <= cy0 + 6.0:
            top_barrier = max(top_barrier, cap_y1 + 2.0)

    ex0, ey0, ex1, ey1 = cx0, cy0, cx1, cy1
    # Allow wider horizontal search when a caption defines the exact column extent.
    search_left = min(cx0 - 95.0, (cap_x0 - 8.0) if cap_x0 is not None else (cx0 - 95.0))
    search_right = max(cx1 + 75.0, (cap_x1 + 8.0) if cap_x1 is not None else (cx1 + 75.0))

    for tr, text in raw_text_blocks:
        tx0, ty0, tx1, ty1 = tr
        if fig_caption_re.search(text) or table_caption_re.search(text):
            continue
        if len(text) > 100 or _SECTION_HEADING_RE.match(text.strip()):
            continue
        # Respect hard barriers (never cross into adjacent prose columns or past caption).
        if tx0 < left_barrier - 2.0 or tx1 > right_barrier + 2.0:
            continue
        if ty0 < top_barrier - 2.0 or ty1 > bottom_barrier + 2.0:
            continue
        # Never pull full-width page title/author blocks into a single-column figure.
        if is_single_col and tx0 < page_mid_x - 20.0 and tx1 > page_mid_x + 20.0:
            continue

        # Left/right axis & legend labels (vertically aligned with the plot).
        vert_aligned = ty1 >= cy0 - 12.0 and ty0 <= cy1 + 12.0
        horiz_adjacent = tx0 >= search_left and tx1 <= search_right
        if vert_aligned and horiz_adjacent:
            ex0 = min(ex0, tx0)
            ey0 = min(ey0, ty0)
            ex1 = max(ex1, tx1)
            ey1 = max(ey1, ty1)
            continue

        # Top subplot title/legend or bottom x-axis ticks/title (horizontally aligned with plot/column).
        horiz_aligned = tx1 >= max(left_barrier, search_left) and tx0 <= min(right_barrier, search_right)
        near_top = 0.0 <= cy0 - ty1 <= 30.0 or (ty0 < cy0 and ty1 >= cy0 - 6.0)
        near_bottom = 0.0 <= ty0 - cy1 <= 48.0 or (ty1 > cy1 and ty0 <= cy1 + 6.0)
        if horiz_aligned and (near_top or near_bottom):
            ex0 = min(ex0, tx0)
            ey0 = min(ey0, ty0)
            ex1 = max(ex1, tx1)
            ey1 = max(ey1, ty1)

    pad = 8.0
    final_x0 = max(page_rect[0], left_barrier, ex0 - pad)
    final_y0 = max(page_rect[1], top_barrier, ey0 - pad)
    final_x1 = min(page_rect[2], right_barrier, ex1 + pad)
    final_y1 = min(page_rect[3], bottom_barrier, ey1 + pad)
    return (final_x0, final_y0, final_x1, final_y1)


def _separator_rules(
    raw_drawings: list[DrawingItem], kept: list[DrawingItem], *, page_rect: Rect
) -> list[Rect]:
    """Return page-wide horizontal rules that were rejected as plot content."""
    min_w = max(1.0, page_rect[2] - page_rect[0]) * 0.50
    kept_rects = {r for r, _ in kept}
    return [
        r
        for r, _ in raw_drawings
        if (r[3] - r[1]) <= 4.0 and (r[2] - r[0]) >= min_w and r not in kept_rects
    ]


def find_caption_anchored_regions(
    *,
    page_rect: Rect,
    raw_drawings: list[DrawingItem],
    image_rects: list[Rect],
    raw_text_blocks: list[TextBlock],
    excluded_rects: list[Rect],
    fig_caption_re: re.Pattern[str],
    table_caption_re: re.Pattern[str],
) -> list[VectorFigureRegion]:
    """Crop graphics sitting directly above a real figure caption.

    Used when neither clustering nor raster extraction found a figure (e.g. sparse drawings or an
    image split into tiles). Returns nothing rather than a full page when no graphics are found.
    """
    page_h = max(1.0, page_rect[3] - page_rect[1])
    kept = _filter_figure_drawings(
        raw_drawings, page_rect=page_rect, excluded_rects=excluded_rects
    )
    separators = _separator_rules(raw_drawings, kept, page_rect=page_rect)
    graphics = [r for r, _ in kept] + [
        r for r in image_rects if (r[3] - r[1]) <= page_h * 0.80
    ]
    captions = [(r, t) for r, t in raw_text_blocks if _FIGURE_CAPTION_START_RE.match(t)]
    prose = [
        r
        for r, t in raw_text_blocks
        if _is_prose_block(r, t, fig_caption_re=fig_caption_re, table_caption_re=table_caption_re)
    ]
    barriers = prose + [
        r
        for r, t in raw_text_blocks
        if fig_caption_re.search(t) or table_caption_re.search(t)
    ]

    regions: list[VectorFigureRegion] = []
    for cap_rect, cap_text in captions:
        top = max(
            (b[3] for b in barriers if b[3] <= cap_rect[1] and _x_overlap(b, cap_rect) > 0.0),
            default=page_rect[1],
        )
        members = [
            g
            for g in graphics
            if g[1] >= top - 4.0 and g[3] <= cap_rect[1] + 6.0 and _x_overlap(g, cap_rect) > 0.0
        ]
        if not members:
            continue
        bbox = _union_rects(members)
        # A figure is often wider than its caption: add side-by-side panels that no prose column
        # separates and that don't sit above another figure's caption.
        for g in graphics:
            left, right = (g, bbox) if g[0] <= bbox[0] else (bbox, g)
            if (
                g not in members
                and _y_overlap(g, bbox) >= 0.5 * (g[3] - g[1])
                and g[1] >= top - 4.0
                and g[3] <= cap_rect[1] + 6.0
                and not _has_block_between_horizontally(left, right, prose)
                and not any(_x_overlap(g, r) > 0.0 for r, _ in captions if r != cap_rect)
            ):
                members.append(g)
        bbox = _union_rects(members)
        if (bbox[2] - bbox[0]) < 60.0 or not 40.0 <= (bbox[3] - bbox[1]) <= page_h * 0.80:
            continue
        expanded = _expand_cluster_with_labels(
            bbox,
            page_rect=page_rect,
            raw_text_blocks=raw_text_blocks,
            prose_rects=prose,
            matched_caption=(cap_rect, cap_text),
            other_cluster_bboxes=[],
            separator_rects=separators,
            fig_caption_re=fig_caption_re,
            table_caption_re=table_caption_re,
        )
        regions.append(VectorFigureRegion(expanded, cap_text[:240], len(members)))
    regions.sort(key=lambda reg: (round(reg.bbox[1], 1), round(reg.bbox[0], 1)))
    return regions


def find_vector_figure_regions(
    *,
    page_rect: Rect,
    raw_drawings: list[DrawingItem],
    raw_text_blocks: list[TextBlock],
    excluded_rects: list[Rect],
    fig_caption_re: re.Pattern[str],
    table_caption_re: re.Pattern[str],
    in_references_section: bool = False,
) -> list[VectorFigureRegion]:
    """Locate individual cropped vector figure regions on a single PDF page.

    Returns regions sorted in top-to-bottom, left-to-right reading order.
    """
    filtered = _filter_figure_drawings(
        raw_drawings,
        page_rect=page_rect,
        excluded_rects=excluded_rects,
    )
    if not filtered:
        return []
    separators = _separator_rules(raw_drawings, filtered, page_rect=page_rect)

    caption_blocks: list[TextBlock] = [
        (r, t) for r, t in raw_text_blocks if fig_caption_re.search(t)
    ]
    caption_rects = [r for r, _ in caption_blocks]
    prose_rects = [
        r
        for r, t in raw_text_blocks
        if _is_prose_block(
            r,
            t,
            fig_caption_re=fig_caption_re,
            table_caption_re=table_caption_re,
        )
    ]

    clusters = _cluster_rects(filtered, gap_x=14.0, gap_y=18.0)
    clusters = _merge_subplot_clusters(
        clusters,
        page_rect=page_rect,
        caption_rects=caption_rects,
        prose_rects=prose_rects,
    )

    page_h = max(1.0, page_rect[3] - page_rect[1])
    valid_clusters: list[tuple[Rect, int]] = []
    for bbox, count in clusters:
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if w < 80.0 or h < 50.0:
            continue
        if h > page_h * 0.80:
            continue
        if count < 4 and not (w >= 120.0 and h >= 80.0 and count >= 2):
            continue
        valid_clusters.append((bbox, count))

    if not valid_clusters:
        return []

    regions: list[VectorFigureRegion] = []
    all_bboxes = [b for b, _ in valid_clusters]
    for idx, (bbox, count) in enumerate(valid_clusters):
        matched = _match_caption_to_cluster(bbox, caption_blocks)
        if in_references_section and matched is None:
            continue
        other_bboxes = [b for j, b in enumerate(all_bboxes) if j != idx]
        expanded = _expand_cluster_with_labels(
            bbox,
            page_rect=page_rect,
            raw_text_blocks=raw_text_blocks,
            prose_rects=prose_rects,
            matched_caption=matched,
            other_cluster_bboxes=other_bboxes,
            separator_rects=separators,
            fig_caption_re=fig_caption_re,
            table_caption_re=table_caption_re,
        )
        # Sanity check: reject degenerate boxes after clamping.
        if (expanded[2] - expanded[0]) < 60.0 or (expanded[3] - expanded[1]) < 40.0:
            continue
        regions.append(
            VectorFigureRegion(
                bbox=expanded,
                caption=matched[1][:240] if matched is not None else "",
                drawing_count=count,
            )
        )

    # Label expansion can grow one cluster over a neighbor; keep only the crop that contains both.
    regions = [
        reg
        for i, reg in enumerate(regions)
        if not any(
            _rect_overlap_ratio(reg.bbox, other.bbox) >= 0.9
            and (_rect_overlap_ratio(other.bbox, reg.bbox) < 0.9 or j < i)
            for j, other in enumerate(regions)
            if j != i
        )
    ]
    regions.sort(key=lambda reg: (round(reg.bbox[1], 1), round(reg.bbox[0], 1)))
    return regions

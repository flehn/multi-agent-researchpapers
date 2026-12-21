"""Regression tests for clustered, caption-anchored PDF vector figure extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.models import PaperVisualAsset
from paper_core.parser import extract_pdf_visual_assets_and_blocks, parse_paper_bytes


def _build_two_column_page1_with_rules_and_stacked_chart() -> bytes:
    """Reproduce an ICML/arXiv page-1 layout with title rules, footnote rule, abstract, and Figure 1."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Full-width top and bottom title rules (the exact vector drawings that polluted the old union).
    page.draw_line((72, 68), (540, 68), color=(0, 0, 0), width=1.8)
    page.insert_text((95, 92), "Decentralized Agent Swarms: How Do Agents Communicate?", fontsize=13)
    page.draw_line((72, 108), (540, 108), color=(0, 0, 0), width=1.0)
    page.insert_text((150, 134), "Haizhou Shi, Srijan Bansal, Zeyu Liu, Shrey Pandit", fontsize=9)

    # Left column: Abstract prose paragraph + footnote separator rule at bottom.
    page.insert_text((155, 192), "Abstract", fontsize=11)
    abstract_rect = pymupdf.Rect(72, 204, 292, 660)
    abstract_text = (
        "Agent swarms promise to scale inference-time compute through parallel exploration, "
        "mutual verification, and cumulative collaboration. Yet it remains unclear when swarms "
        "outperform individual agents, and which design choices enable effective collaboration. "
        "We systematically disentangle communication, workspace, and integration mechanisms across "
        "swarms of up to eight coding agents, two frontier and two open-weight models, five "
        "benchmarks, and two harnesses. We find that increased parallel activity does not "
        "necessarily translate into cumulative progress."
    )
    page.insert_textbox(abstract_rect, abstract_text, fontsize=9)
    page.draw_line((72, 700), (185, 700), color=(0, 0, 0), width=0.6)
    page.insert_text((72, 714), "Equal contribution. Salesforce AI Research.", fontsize=7)

    # Right column: Stacked two-panel vector chart (x in [380, 536]) + y-axis labels (x in [314, 374]).
    page.insert_text((380, 186), "n = n agents", fontsize=8)
    page.insert_text((482, 186), "Qwen3.8-27B", fontsize=8)

    # Panel 1 (y in [196, 286])
    shape1 = page.new_shape()
    shape1.draw_line((382, 196), (382, 286))
    shape1.draw_line((382, 286), (536, 286))
    for gx in (413, 444, 475, 506, 536):
        shape1.draw_line((gx, 196), (gx, 286))
    for idx, (y_pos, x_mid) in enumerate([(210, 460), (242, 435), (272, 445)]):
        shape1.draw_line((x_mid - 16, y_pos), (x_mid + 16, y_pos))
        shape1.draw_circle((x_mid, y_pos), 4)
        if idx == 1:
            shape1.draw_rect(pymupdf.Rect(382, 228, 536, 256))
    shape1.finish(color=(0.1, 0.5, 0.45), width=1.0)
    shape1.commit()
    page.insert_text((346, 212), "TB2.1", fontsize=8)
    page.insert_text((314, 244), "NL2RepoBench", fontsize=8)
    page.insert_text((312, 274), "Doc2RepoBench", fontsize=8)

    # Panel 2 (y in [326, 416], 40 pt vertical gap below Panel 1 for subplot header)
    page.insert_text((478, 316), "GLM-5.3-Flash", fontsize=8)
    shape2 = page.new_shape()
    shape2.draw_line((382, 326), (382, 416))
    shape2.draw_line((382, 416), (536, 416))
    for gx in (413, 444, 475, 506, 536):
        shape2.draw_line((gx, 326), (gx, 416))
    for y_pos, x_mid in [(342, 430), (372, 418), (402, 440)]:
        shape2.draw_line((x_mid - 14, y_pos), (x_mid + 14, y_pos))
        shape2.draw_circle((x_mid, y_pos), 4)
    shape2.finish(color=(0.6, 0.3, 0.1), width=1.0)
    shape2.commit()
    page.insert_text((346, 344), "TB2.1", fontsize=8)
    page.insert_text((314, 374), "NL2RepoBench", fontsize=8)
    page.insert_text((316, 404), "ProgramBench", fontsize=8)

    # X-axis ticks & title
    page.insert_text((380, 429), "0     +15     +30     +45     +60     +75", fontsize=7)
    page.insert_text((374, 443), "Relative improvement (%) over single-worker", fontsize=8)

    # Figure 1 caption in right column
    cap_rect = pymupdf.Rect(312, 462, 540, 545)
    page.insert_textbox(
        cap_rect,
        "Figure 1. Swarm gains depend on task headroom beyond a single worker. "
        "Qwen3.8-27B (top) continues to improve up to eight workers on every benchmark.",
        fontsize=8,
    )

    raw = doc.tobytes()
    doc.close()
    return raw


def _build_two_figures_on_same_page() -> bytes:
    """Create a page with two distinct vector charts separated by prose and separate captions."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)

    # Top Figure 2
    s1 = page.new_shape()
    s1.draw_line((90, 180), (500, 180))
    s1.draw_line((90, 90), (90, 180))
    for i in range(10):
        x0 = 105 + i * 36
        s1.draw_rect(pymupdf.Rect(x0, 170 - i * 7, x0 + 20, 180))
    s1.finish(color=(0.1, 0.3, 0.7), fill=(0.7, 0.85, 0.95), width=1.0)
    s1.commit()
    page.insert_text((90, 205), "Figure 2: Throughput scaling across batch sizes.", fontsize=9)

    # Middle prose paragraph separating the two figures
    page.insert_textbox(
        pymupdf.Rect(72, 240, 540, 355),
        "As shown in Figure 2, throughput increases linearly up to batch size 32 before memory "
        "bandwidth saturates. In contrast, Figure 3 illustrates tail latency behavior under "
        "concurrent multi-agent workloads where queueing delay dominates end-to-end latency.",
        fontsize=10,
    )

    # Bottom Figure 3
    s2 = page.new_shape()
    s2.draw_line((90, 520), (500, 520))
    s2.draw_line((90, 420), (90, 520))
    for i in range(10):
        x0 = 105 + i * 36
        s2.draw_rect(pymupdf.Rect(x0, 510 - i * 8, x0 + 20, 520))
    s2.finish(color=(0.7, 0.2, 0.2), fill=(0.95, 0.8, 0.8), width=1.0)
    s2.commit()
    page.insert_text((90, 545), "Figure 3: Tail latency p95 under concurrent agent load.", fontsize=9)

    raw = doc.tobytes()
    doc.close()
    return raw


def test_two_column_page1_crops_only_figure1_and_excludes_title_abstract_and_footnote() -> None:
    pdf_bytes = _build_two_column_page1_with_rules_and_stacked_chart()
    assets, blocks_by_page = extract_pdf_visual_assets_and_blocks(pdf_bytes, paper_id="paper-swarms")

    fig_assets = [a for a, _ in assets if a.kind == "figure_page"]
    assert len(fig_assets) == 1
    fig = fig_assets[0]

    assert fig.asset_id.startswith("p1_fig1_")
    assert fig.caption.startswith("Figure 1.")

    x0, y0, x1, y1 = fig.bbox
    # Must stay strictly in the right column (never bleed into the left Abstract column ending at x=292).
    assert x0 >= 292.0, f"Crop bled into left column: bbox={fig.bbox}"
    # Must include the y-axis labels (NL2RepoBench starts at x~312, left of the vector axis at x=382).
    assert x0 <= 320.0, f"Crop clipped off y-axis labels: bbox={fig.bbox}"
    # Must exclude the top title rules (y=68..108) and author line (y=134).
    assert y0 >= 160.0, f"Crop included title/authors: bbox={fig.bbox}"
    # Must cover both stacked subplots (Qwen3.8-27B + GLM-5.3-Flash) and x-axis label,
    # while stopping above the Figure 1 caption (y=462) and footnote rule (y=700).
    assert y1 >= 435.0, f"Crop missed bottom subplot or x-axis label: bbox={fig.bbox}"
    assert y1 <= 466.0, f"Crop bled past Figure 1 caption or into footnote: bbox={fig.bbox}"
    assert x1 >= 530.0

    # Reading-order blocks on page 1 should still include the Abstract prose untouched.
    p1_blocks = blocks_by_page.get(1) or []
    assert any(b.block_type == "paragraph" and "Agent swarms promise" in b.text for b in p1_blocks)
    assert any(b.block_type == "figure_image" and b.asset_id == fig.asset_id for b in p1_blocks)


def test_extracts_multiple_vector_figures_on_same_page_with_distinct_captions() -> None:
    pdf_bytes = _build_two_figures_on_same_page()
    assets, _ = extract_pdf_visual_assets_and_blocks(pdf_bytes, paper_id="paper-multi")

    fig_assets = [a for a, _ in assets if a.kind == "figure_page"]
    assert len(fig_assets) == 2

    assert fig_assets[0].asset_id.startswith("p1_fig1_")
    assert "Figure 2" in fig_assets[0].caption
    assert fig_assets[0].bbox[3] <= 210.0

    assert fig_assets[1].asset_id.startswith("p1_fig2_")
    assert "Figure 3" in fig_assets[1].caption
    assert fig_assets[1].bbox[1] >= 355.0
    assert fig_assets[1].bbox[3] <= 550.0


@pytest.mark.asyncio
async def test_abackfill_pdf_visuals_upgrades_legacy_figure_page_once(tmp_path: Path) -> None:
    pdf_bytes = _build_two_column_page1_with_rules_and_stacked_chart()
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    doc = parse_paper_bytes(pdf_bytes, filename="swarms.pdf", content_type="application/pdf")
    doc.metadata.added_by_user_ids = ["user-1"]
    saved = await store.asave(doc, raw_bytes=pdf_bytes, raw_filename="swarms.pdf")
    paper_id = saved.metadata.paper_id

    # Freshly ingested PDFs already have indexed p1_fig1_* IDs -> backfill is a no-op.
    assert await store.abackfill_pdf_visuals(paper_id) == 0

    # Simulate a legacy paper stored before clustered vector cropping (unindexed p1_fig_<8hex>).
    loaded = await store.aget(paper_id)
    assert loaded is not None
    loaded.visual_assets = [
        PaperVisualAsset(
            asset_id="p1_fig_deadbeef",
            paper_id=paper_id,
            page_number=1,
            kind="figure_page",
            mime_type="image/png",
            width=800,
            height=1024,
            caption="Figure 1. Swarm gains depend on task headroom.",
            bbox=[0.0, 0.0, 612.0, 792.0],
        )
    ]
    await store.catalog_storage.write(
        store._doc_key(paper_id),
        loaded.model_dump_json().encode("utf-8"),
    )

    upgraded_count = await store.abackfill_pdf_visuals(paper_id)
    assert upgraded_count == 1

    upgraded = await store.aget(paper_id)
    assert upgraded is not None
    assert upgraded.metadata.added_by_user_ids == ["user-1"]
    assert len(upgraded.visual_assets) == 1
    assert upgraded.visual_assets[0].asset_id.startswith("p1_fig1_")
    assert upgraded.visual_assets[0].bbox[0] >= 292.0
    assert upgraded.visual_assets[0].bbox[3] <= 466.0

    # Second call is a strict no-op once upgraded.
    assert await store.abackfill_pdf_visuals(paper_id) == 0

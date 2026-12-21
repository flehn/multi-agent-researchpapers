"""Regression tests for clustered, caption-anchored PDF vector figure extraction."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest
from paper_core.dynamodb_store import DynamoDBPaperStore, create_local_dynamodb_paper_store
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


PROSE = (
    "In a controlled setting we compare published single-agent and multi-agent optimizers on "
    "three benchmarks and report the mean difference in test score across several backbones. "
) * 2


def _bars(page: Any, x0: float, y0: float, x1: float, y1: float) -> None:
    page.draw_line((x0, y1), (x1, y1))
    page.draw_line((x0, y0), (x0, y1))
    shape = page.new_shape()
    for i in range(8):
        left = x0 + 10 + i * 30
        shape.draw_rect(pymupdf.Rect(left, y1 - 10 - i * 8, left + 18, y1))
    shape.finish(color=(0.1, 0.3, 0.7), fill=(0.7, 0.85, 0.95))
    shape.commit()


def _extract(doc: Any) -> list[PaperVisualAsset]:
    raw = doc.tobytes()
    doc.close()
    return [a for a, _ in extract_pdf_visual_assets_and_blocks(raw, paper_id="p")[0]]


def test_running_header_above_page_rule_is_not_part_of_the_crop() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((140, 62), "A Running Header Repeated On Every Page", fontsize=8)
    page.draw_line((62, 66), (533, 66))
    _bars(page, 90, 86, 400, 230)
    page.insert_text((62, 262), "Figure 1 | What additional agents buy.", fontsize=9)

    (fig,) = _extract(doc)
    assert fig.bbox[1] >= 66.0
    assert fig.bbox[1] <= 86.0


def test_table_rules_do_not_become_a_figure() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((62, 90), "Table 2 | Optimized systems.", fontsize=9)
    # Booktabs-style table: only horizontal rules, all with zero height.
    for y in (100, 118, 180, 240, 300):
        page.draw_line((124, y), (470, y))
    for row in range(10):
        for col in range(4):
            page.insert_text((130 + col * 85, 113 + row * 19), f"v{row}{col}", fontsize=8)
            page.draw_line((130 + col * 85, 116 + row * 19), (150 + col * 85, 116 + row * 19))
    raw_tables = [[124.0, 100.0, 470.0, 296.0]]
    drawings = [(tuple(d["rect"]), len(d["items"])) for d in page.get_drawings()]
    from paper_core.parser import _FIG_ONLY_CAPTION_RE, _TABLE_CAPTION_RE
    from paper_core.pdf_visuals import find_vector_figure_regions

    regions = find_vector_figure_regions(
        page_rect=(0.0, 0.0, 595.0, 842.0),
        raw_drawings=drawings,
        raw_text_blocks=[],
        excluded_rects=[tuple(t) for t in raw_tables],
        fig_caption_re=_FIG_ONLY_CAPTION_RE,
        table_caption_re=_TABLE_CAPTION_RE,
    )
    assert regions == []


@pytest.mark.parametrize(
    "line",
    [
        "Table 11 in Appendix C.3).",
        "Figure 3 shows that latency grows with load.",
        "Figure 4: A caption whose graphics cannot be located.",
    ],
)
def test_page_without_locatable_graphics_never_becomes_a_full_page_figure(line: str) -> None:
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(62, 90, 533, 200), PROSE, fontsize=10)
    page.insert_text((62, 230), line, fontsize=10)
    assert _extract(doc) == []


def test_sparse_drawing_is_cropped_above_its_caption() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(62, 90, 533, 170), PROSE, fontsize=10)
    # Too few shapes for clustering to accept on their own.
    page.draw_rect(pymupdf.Rect(150, 220, 230, 290))
    page.draw_rect(pymupdf.Rect(330, 220, 410, 290))
    page.insert_text((150, 320), "Figure 1: Two components of the system.", fontsize=9)

    (fig,) = _extract(doc)
    assert fig.caption.startswith("Figure 1:")
    assert fig.bbox[0] <= 150 and fig.bbox[2] >= 410
    assert fig.bbox[1] >= 170 and fig.bbox[3] <= 320


def test_crop_contained_in_another_crop_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    from paper_core import pdf_visuals

    # Simulate label expansion growing the top panel over the bottom one.
    boxes = iter([(64.0, 64.0, 528.0, 357.0), (64.0, 177.0, 528.0, 357.0)])
    monkeypatch.setattr(pdf_visuals, "_expand_cluster_with_labels", lambda *_a, **_k: next(boxes))
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    _bars(page, 90, 90, 400, 170)
    _bars(page, 90, 400, 400, 480)
    assert [a.bbox for a in _extract(doc)] == [[64.0, 64.0, 528.0, 357.0]]


async def _save_legacy_paper(store: DynamoDBPaperStore) -> str:
    """Save a paper, then rewrite it as an old extractor stored it: one full-page figure."""
    pdf_bytes = _build_two_column_page1_with_rules_and_stacked_chart()
    doc = parse_paper_bytes(pdf_bytes, filename="swarms.pdf", content_type="application/pdf")
    doc.metadata.added_by_user_ids = ["user-1"]
    saved = await store.asave(doc, raw_bytes=pdf_bytes, raw_filename="swarms.pdf")
    paper_id = saved.metadata.paper_id
    assert await store.abackfill_pdf_visuals(paper_id) == 0  # New papers are already current.

    loaded = await store.aget(paper_id)
    assert loaded is not None
    old_keys = [
        store._memory_key_for(store._visual_passage_text(loaded, a)) for a in loaded.visual_assets
    ]
    await store._delete_passages(paper_id, old_keys)
    legacy = PaperVisualAsset(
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
    embedded = await store._embed_visual_passages(loaded, [(legacy, None)], skip_keys=set())
    await store._upsert_passages(paper_id, embedded)
    await store.catalog_storage.write(store._visual_key(paper_id, legacy.asset_id), b"old-image")
    loaded.visual_assets = [legacy]
    loaded.metadata.visual_extraction_version = 0
    for key, model in (
        (store._doc_key(paper_id), loaded),
        (store._meta_key(paper_id), loaded.metadata),
    ):
        await store.catalog_storage.write(key, model.model_dump_json().encode("utf-8"))
    return paper_id


async def _memkeys(store: DynamoDBPaperStore, paper_id: str) -> set[str]:
    raw = await store.catalog_storage.read(store._memkeys_key(paper_id))
    assert raw is not None
    return set(json.loads(raw))


@pytest.mark.asyncio
async def test_backfill_replaces_only_visuals_and_runs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    paper_id = await _save_legacy_paper(store)
    fact = SimpleNamespace(fact_id="f1", claim_text="Swarms help when tasks have headroom.")
    assert await store.aindex_facts_for_paper(paper_id, [fact]) == 1
    fact_keys_raw = await store.catalog_storage.read(store._fact_memkeys_key(paper_id))
    assert fact_keys_raw is not None
    before = await _memkeys(store, paper_id)

    async def _no_text_reembedding(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("backfill must not re-embed text")

    monkeypatch.setattr(store, "_embed_passages", _no_text_reembedding)
    # An owner added after the document was written must survive the upgrade.
    await store.aadd_owner_if_missing(paper_id, "user-2")

    assert await store.abackfill_pdf_visuals(paper_id) == 1

    upgraded = await store.aget(paper_id)
    meta = await store.aget_meta(paper_id)
    assert upgraded is not None and meta is not None
    (fig,) = upgraded.visual_assets
    assert fig.asset_id.startswith("p1_fig1_")
    assert fig.bbox[0] >= 292.0 and fig.bbox[3] <= 466.0
    assert meta.added_by_user_ids == ["user-1", "user-2"]

    after = await _memkeys(store, paper_id)
    assert len(before - after) == 1 and len(after - before) == 1
    # Verified facts stay indexed, and images linked from saved chats still load.
    assert await store.catalog_storage.read(store._fact_memkeys_key(paper_id)) == fact_keys_raw
    for key in json.loads(fact_keys_raw):
        assert await store.memory_storage.read(key) is not None
    assert await store.aget_visual_bytes(paper_id, "p1_fig_deadbeef") is not None

    assert await store.abackfill_pdf_visuals(paper_id) == 0


@pytest.mark.asyncio
async def test_backfill_keeps_visuals_when_pdf_is_unreadable(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    paper_id = await _save_legacy_paper(store)
    await store.catalog_storage.write(store._raw_key(paper_id), b"not a pdf")

    summary = await store.abackfill_pdf_visuals_batch()
    assert summary["papers_upgraded"] == 0
    assert summary["errors"] == [f"{paper_id}: PDF missing or unreadable"]
    doc = await store.aget(paper_id)
    assert doc is not None and doc.visual_assets[0].asset_id == "p1_fig_deadbeef"


@pytest.mark.asyncio
async def test_backfill_batch_dry_run_then_apply(tmp_path: Path) -> None:
    store = create_local_dynamodb_paper_store(tmp_path, dimensions=64)
    paper_id = await _save_legacy_paper(store)

    dry = await store.abackfill_pdf_visuals_batch(dry_run=True)
    assert (dry["papers_outdated"], dry["papers_upgraded"]) == (1, 0)
    doc = await store.aget(paper_id)
    assert doc is not None and doc.visual_assets[0].asset_id == "p1_fig_deadbeef"

    applied = await store.abackfill_pdf_visuals_batch(limit=1)
    assert (applied["papers_upgraded"], applied["errors"]) == (1, [])
    assert (await store.abackfill_pdf_visuals_batch())["papers_outdated"] == 0


def test_backfill_script_follows_cursor_and_honours_max_papers() -> None:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "backfill_pdf_visuals.py"
    spec = importlib.util.spec_from_file_location("backfill_pdf_visuals", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    sent: list[dict[str, Any]] = []

    class FakeClient:
        def invoke_agent_runtime(self, **kwargs: Any) -> dict[str, Any]:
            meta = json.loads(kwargs["payload"])["metadata"]
            sent.append(meta)
            batch = {
                "papers_outdated": meta["limit"],
                "papers_upgraded": meta["limit"],
                "visuals_stored": 1,
                "errors": [],
                "next_cursor": f"c{len(sent)}",
            }
            return {"response": io.BytesIO(json.dumps({"visual_backfill": batch}).encode())}

    totals = script.run(FakeClient(), "arn", apply=True, batch_size=5, max_papers=7)
    assert [(m["limit"], m["cursor"], m["dry_run"]) for m in sent] == [
        (5, "", False),
        (2, "c1", False),
    ]
    assert totals["papers_upgraded"] == 7

"""Track 1: Deterministic Retrieval & Multimodal Visual IR Evaluation Harness.

Builds a realistic multi-paper corpus (including a real multi-page PyMuPDF PDF with
embedded raster diagram, vector-drawn chart + caption, and deep body pages beyond 12k chars),
ingests it into DynamoDBPaperStore, and evaluates Recall@5, Recall@10, MRR@10, nDCG@10,
PDF-Body Recall@10, Visual-Figure Recall@5, and Filtered-Scope Recall@5 across
vector-only, keyword-only, and hybrid retrieval modes.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra in (REPO_ROOT, REPO_ROOT / "backend" / "shared", REPO_ROOT / "backend" / "agent"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import pymupdf  # noqa: E402
from paper_core.dynamodb_store import create_local_dynamodb_paper_store  # noqa: E402
from paper_core.models import PaperAnalysis  # noqa: E402
from paper_core.parser import parse_paper_bytes  # noqa: E402

DATASET_PATH = REPO_ROOT / "evals" / "datasets" / "retrieval_qrels.jsonl"


def _make_sample_png(width: int = 240, height: int = 160) -> bytes:
    """Create a valid raster PNG chart image using PyMuPDF Pixmap (zero extra deps)."""
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.clear_with(245)
    return pix.tobytes("png")


def _build_multimodal_research_pdf() -> bytes:
    """Create a multi-page PDF with deep text, an embedded raster diagram, and a vector graph."""
    doc = pymupdf.open()

    # Page 1: Abstract + vector-drawn latency scaling graph (Figure 1)
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (50, 60),
        "Sub-100ms Multimodal Hybrid Retrieval for Scientific Literature\n\n"
        "Abstract: We evaluate hybrid dense-sparse retrieval with INT8 quantization and\n"
        "multimodal figure indexing across 100,000 research papers.",
        fontsize=11,
    )
    # Draw >= 18 vector shapes to represent a plotted scaling chart
    shape = p1.new_shape()
    shape.draw_line((80, 340), (480, 340))
    shape.draw_line((80, 160), (80, 340))
    for i in range(16):
        x0 = 90 + i * 24
        y0 = 330 - i * 8
        shape.draw_rect(pymupdf.Rect(x0, y0, x0 + 14, 340))
    shape.finish(color=(0.15, 0.35, 0.75), fill=(0.65, 0.8, 0.95), width=1.2)
    shape.commit()
    p1.insert_text(
        (80, 365),
        "Figure 1: Neural latency scaling curve chart across batch sizes showing p95 under 45 ms.",
        fontsize=10,
    )

    # Page 2: Embedded raster PNG architectural diagram (Figure 2)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 60), "2. System Architecture & Multimodal Pipeline", fontsize=12)
    p2.insert_image(pymupdf.Rect(80, 100, 440, 320), stream=_make_sample_png(320, 200))
    p2.insert_text(
        (80, 345),
        "Figure 2: Architectural diagram comparing dense and sparse retrieval throughput on GPUs.",
        fontsize=10,
    )

    # Pages 3-5: Filler methodology text pushing deep body content past 12,000 chars
    filler = (
        "Methodology details covering index sharding, memory-mapped HNSW traversal, "
        "quantization error bounds, and reproducible evaluation benchmarks. "
    ) * 45
    for page_num in range(3, 6):
        p = doc.new_page(width=595, height=842)
        p.insert_text((50, 60), f"{page_num}. Experimental Details\n\n" + filler[:3600], fontsize=9)

    # Page 6: Deep body ablation & appendix details
    p6 = doc.new_page(width=595, height=842)
    p6.insert_text(
        (50, 60),
        "Section 6: Long-Horizon Ablations & Supplemental Protocol\n\n"
        "In Section 6 long-horizon ablation temperature tau=0.07 calibration drift remained\n"
        "below 0.012 across 50,000 queries.\n\n"
        "Supplemental Protocol Z-994 acoustic stimulation phase lock latency 14.2 ms was\n"
        "verified across 64 channels.\n\n"
        "Appendix Table 9 sensitivity analysis excluding shift workers yielded HR 0.91\n"
        "(95% CI 0.85-0.97, p=0.004).",
        fontsize=10,
    )

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


async def _populate_corpus(store: Any) -> dict[str, Any]:
    """Ingest synthetic text papers + real multimodal PyMuPDF PDF into store."""
    papers_spec = [
        (
            "p-rct-sleep",
            "magnesium_sleep_rct.txt",
            (
                b"Trial ID RCT-4821 and protocol BMR-7742: A double-blind crossover placebo washout "
                b"randomized controlled trial (n=184) testing magnesium L-threonate hippocampus "
                b"synaptic plasticity and slow-wave deep sleep duration. Participants receiving "
                b"magnesium L-threonate showed a +22 minute increase in slow-wave sleep (p=0.003)."
            ),
            "text/plain",
            PaperAnalysis(
                title="Magnesium L-Threonate Randomized Controlled Trial on Deep Sleep (RCT-4821)",
                authors=["Chen et al."],
                summary="Double-blind crossover RCT showing causal improvement in deep sleep.",
                key_findings=["Magnesium L-threonate increased slow-wave sleep by 22 minutes."],
                topics=["sleep", "magnesium", "RCT"],
                study_type="Randomized Controlled Trial",
                sample_size="n=184",
            ),
        ),
        (
            "p-flash3",
            "flashattention3.txt",
            (
                b"FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision. "
                b"We introduce warp-specialized Hopper FP8 kernels that overlap asynchronous GEMM "
                b"and softmax tile scheduling to accelerate GPU attention kernels up to 740 TFLOPS."
            ),
            "text/plain",
            PaperAnalysis(
                title="FlashAttention-3: Warp-Specialized Hopper FP8 Attention",
                authors=["Shah et al."],
                summary="Overlapping tile scheduling accelerates GPU attention kernels on Hopper.",
                key_findings=["Achieves 1.5-2.0x speedup over FlashAttention-2 with FP8."],
                topics=["GPU", "attention", "Hopper", "FP8"],
                study_type="Empirical Benchmark",
                sample_size="H100 benchmarks",
            ),
        ),
        (
            "p-coffee-obs",
            "coffee_longevity_cohort.txt",
            (
                b"Prospective observational cohort study (n=42,000) examining coffee consumption "
                b"and all-cause mortality over 12 years. Moderate coffee intake was associated with "
                b"lower mortality (HR 0.88), but observational confounding prevents causal proof."
            ),
            "text/plain",
            PaperAnalysis(
                title="Observational Cohort of Coffee Consumption and Longevity",
                authors=["Martinez et al."],
                summary="Observational association between coffee and lower mortality; not causal.",
                key_findings=["HR 0.88 for 2-3 cups/day; residual confounding remains."],
                topics=["coffee", "longevity", "observational"],
                study_type="Observational Cohort",
                sample_size="n=42,000",
            ),
        ),
        (
            "p-fasting-meta",
            "intermittent_fasting_meta.txt",
            (
                b"Systematic Review and Meta-Analysis of 27 randomized trials (total n=2,150) "
                b"evaluating intermittent fasting on metabolic biomarkers and HbA1c. Pooled random-"
                b"effects analysis reduced HbA1c by -0.34% (95% CI -0.49 to -0.19)."
            ),
            "text/plain",
            PaperAnalysis(
                title="Meta-Analysis of Intermittent Fasting Trials on HbA1c",
                authors=["Patel et al."],
                summary="Meta-analysis combining randomized trials of intermittent fasting on HbA1c.",
                key_findings=["Mean HbA1c reduction of -0.34% across 27 RCTs."],
                topics=["fasting", "HbA1c", "meta-analysis", "metabolic"],
                study_type="Meta-Analysis",
                sample_size="27 RCTs (n=2,150)",
            ),
        ),
    ]

    for pid, fname, raw, ctype, analysis in papers_spec:
        doc = parse_paper_bytes(
            raw,
            filename=fname,
            content_type=ctype,
            source_type="upload",
            source_ref=fname,
            title_override=analysis.title,
        )
        doc.metadata.paper_id = pid
        doc.metadata.analysis = analysis
        doc.metadata.status = "processed"
        await store.asave(doc, raw_bytes=raw, raw_filename=fname)

    # Real multimodal PDF with vector graph + embedded PNG + deep page 6 body text
    pdf_bytes = _build_multimodal_research_pdf()
    pdf_doc = parse_paper_bytes(
        pdf_bytes,
        filename="multimodal_hybrid_retrieval.pdf",
        content_type="application/pdf",
        source_type="upload",
        source_ref="multimodal_hybrid_retrieval.pdf",
        title_override="Sub-100ms Multimodal Hybrid Retrieval for Scientific Literature",
    )
    pdf_doc.metadata.paper_id = "p-pdf-multimodal"
    pdf_doc.metadata.analysis = PaperAnalysis(
        title="Sub-100ms Multimodal Hybrid Retrieval for Scientific Literature",
        authors=["Lehn et al."],
        summary="Hybrid dense-sparse retrieval with multimodal figure indexing.",
        key_findings=["Sub-45ms p95 latency and full visual figure indexing."],
        topics=["retrieval", "multimodal", "GPU", "scaling"],
        study_type="Empirical Benchmark",
        sample_size="100,000 papers",
    )
    pdf_doc.metadata.status = "processed"
    await store.asave(pdf_doc, raw_bytes=pdf_bytes, raw_filename="multimodal_hybrid_retrieval.pdf")
    return {
        "pdf_pages": len(pdf_doc.pages),
        "pdf_visual_assets": len(pdf_doc.visual_assets),
    }


def _dcg(rels: list[int]) -> float:
    return sum((2**r - 1) / math.log2(idx + 2) for idx, r in enumerate(rels))


SCOPED_FILTER_EVAL_CASES: list[dict[str, Any]] = [
    {
        "query_id": "scope-single-01",
        "slice": "filtered_scope",
        "query": "slow-wave deep sleep duration and placebo crossover protocol",
        "relevant_paper_ids": ["p-rct-sleep"],
        "allowed_paper_ids": ["p-rct-sleep"],
        "mode": "hybrid",
    },
    {
        "query_id": "scope-single-02",
        "slice": "filtered_scope",
        "query": "observational confounding and mortality association",
        "relevant_paper_ids": ["p-coffee-obs"],
        "allowed_paper_ids": ["p-coffee-obs"],
        "mode": "hybrid",
    },
    {
        "query_id": "scope-multi-exclude-01",
        "slice": "filtered_scope",
        "query": "GPU throughput scaling benchmarks and multimodal indexing",
        "relevant_paper_ids": ["p-pdf-multimodal"],
        "allowed_paper_ids": ["p-pdf-multimodal", "p-rct-sleep"],
        "excluded_paper_ids": ["p-flash3"],
        "mode": "hybrid",
    },
]


async def run_retrieval_eval(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    qrels = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing_ids = {row.get("query_id") for row in qrels}
    for extra_case in SCOPED_FILTER_EVAL_CASES:
        if extra_case["query_id"] not in existing_ids:
            qrels.append(extra_case)

    from evals.harnesses.in_memory_qdrant import InMemoryQdrantHybridEngine

    with tempfile.TemporaryDirectory(prefix="eval_retrieval_") as tmpdir:
        store = create_local_dynamodb_paper_store(
            tmpdir,
            retrieval_mode="hybrid",
            search_engine=InMemoryQdrantHybridEngine(),
        )
        corpus_stats = await _populate_corpus(store)

        ablation_results: dict[str, dict[str, float]] = {}
        for mode in ("semantic", "keyword", "hybrid"):
            recall5_scores: list[float] = []
            recall10_scores: list[float] = []
            mrr10_scores: list[float] = []
            ndcg10_scores: list[float] = []
            body_recalls: list[float] = []
            visual_recalls: list[float] = []
            filtered_recalls: list[float] = []

            for row in qrels:
                relevant = set(row["relevant_paper_ids"])
                allowed = set(row.get("allowed_paper_ids") or [])
                excluded = set(row.get("excluded_paper_ids") or [])
                entries = await store.asearch_memory(
                    row["query"],
                    max_search_results=10,
                    allowed_paper_ids=row.get("allowed_paper_ids"),
                    excluded_paper_ids=row.get("excluded_paper_ids"),
                    mode=mode,
                )
                ranked_pids: list[str] = []
                for e in entries:
                    pid = str((e.metadata or {}).get("paper_id") or "")
                    if pid and pid not in ranked_pids:
                        ranked_pids.append(pid)

                r5 = len(relevant & set(ranked_pids[:5])) / max(1, len(relevant))
                r10 = len(relevant & set(ranked_pids[:10])) / max(1, len(relevant))
                recall5_scores.append(r5)
                recall10_scores.append(r10)

                rr = 0.0
                for idx, pid in enumerate(ranked_pids[:10]):
                    if pid in relevant:
                        rr = 1.0 / (idx + 1)
                        break
                mrr10_scores.append(rr)

                rels_bin = [1 if pid in relevant else 0 for pid in ranked_pids[:10]]
                idcg = _dcg([1] * min(len(relevant), 10))
                ndcg10_scores.append(_dcg(rels_bin) / idcg if idcg > 0 else 0.0)

                if row["slice"] == "pdf_body":
                    body_recalls.append(r10)
                if row["slice"] == "visual_figure":
                    has_visual_hit = any(
                        (e.metadata or {}).get("chunk_type") == "visual_figure"
                        and (e.metadata or {}).get("paper_id") in relevant
                        for e in entries[:5]
                    )
                    visual_recalls.append(1.0 if has_visual_hit else 0.0)
                if row["slice"] == "filtered_scope":
                    leaked_excluded = any(pid in excluded for pid in ranked_pids)
                    leaked_outside_allowed = bool(allowed) and any(
                        pid not in allowed for pid in ranked_pids
                    )
                    filtered_recalls.append(
                        0.0 if (leaked_excluded or leaked_outside_allowed) else r5
                    )

            ablation_results[mode] = {
                "recall_at_5": round(sum(recall5_scores) / len(recall5_scores), 4),
                "recall_at_10": round(sum(recall10_scores) / len(recall10_scores), 4),
                "mrr_at_10": round(sum(mrr10_scores) / len(mrr10_scores), 4),
                "ndcg_at_10": round(sum(ndcg10_scores) / len(ndcg10_scores), 4),
                "pdf_body_recall_at_10": round(
                    sum(body_recalls) / max(1, len(body_recalls)), 4
                ),
                "visual_figure_recall_at_5": round(
                    sum(visual_recalls) / max(1, len(visual_recalls)), 4
                ),
                "filtered_scope_recall_at_5": round(
                    sum(filtered_recalls) / max(1, len(filtered_recalls)), 4
                ),
            }

        return {
            "corpus": corpus_stats,
            "query_count": len(qrels),
            "ablation": ablation_results,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track 1 Retrieval & Visual IR evaluation.")
    parser.add_argument("--gate", action="store_true", help="Exit non-zero if CI gates fail.")
    args = parser.parse_args()

    report = asyncio.run(run_retrieval_eval())
    print(json.dumps(report, indent=2))

    if args.gate:
        hybrid = report["ablation"]["hybrid"]
        checks = [
            ("recall_at_5", hybrid["recall_at_5"], 0.85),
            ("mrr_at_10", hybrid["mrr_at_10"], 0.75),
            ("ndcg_at_10", hybrid["ndcg_at_10"], 0.75),
            ("pdf_body_recall_at_10", hybrid["pdf_body_recall_at_10"], 0.85),
            ("visual_figure_recall_at_5", hybrid["visual_figure_recall_at_5"], 0.80),
            ("filtered_scope_recall_at_5", hybrid["filtered_scope_recall_at_5"], 1.0),
        ]
        failures = [
            f"{name}={val} < {threshold}" for name, val, threshold in checks if val < threshold
        ]
        if failures:
            print("RETRIEVAL GATE FAILED:", "; ".join(failures), file=sys.stderr)
            return 1
        print("RETRIEVAL GATE PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

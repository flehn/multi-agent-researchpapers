"""Track 2: Scale & Sub-100 ms Retrieval Latency Benchmark Harness.

Benchmarks the production Qdrant sparse vectorizer (``text_to_sparse_vector``) and
inverted-bucket IDF lookup (both unfiltered and pre-filtered) and computes p50/p95/p99
query latency and peak memory footprint across configurable corpus sizes (default 10,000
chunks; supports 50k–100k+ for stress testing).
"""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for extra in (REPO_ROOT, REPO_ROOT / "backend" / "shared"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from paper_core.search_engine import SearchChunk  # noqa: E402

from evals.harnesses.in_memory_qdrant import InMemoryQdrantHybridEngine  # noqa: E402

VOCAB = [
    "transformer", "attention", "quantization", "hopper", "fp8", "retrieval", "bm25",
    "hnsw", "qdrant", "multimodal", "figure", "latency", "randomized", "controlled",
    "placebo", "cohort", "biomarker", "hba1c", "magnesium", "hippocampus", "synaptic",
    "neuroplasticity", "meta-analysis", "confounding", "causation", "correlation",
    "calibration", "ablation", "sensitivity", "throughput", "sharding", "vector",
    "sparse", "dense", "embedding", "chunking", "citation", "grounding", "protocol",
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def run_benchmark(num_chunks: int = 10_000, num_queries: int = 50) -> dict[str, Any]:
    rng = random.Random(42)
    t_build_start = time.perf_counter()
    chunks: list[SearchChunk] = []
    papers_count = max(1, num_chunks // 20)
    for i in range(num_chunks):
        pid = f"paper-{i % papers_count:05d}"
        words = rng.choices(VOCAB, k=24)
        content = f"Paper {pid} Section {i % 8}: " + " ".join(words) + f" token-{i % 500}"
        chunks.append(
            SearchChunk(
                key=f"memory/papers/chunk-{i}",
                paper_id=pid,
                content=content,
                vector=[],
                metadata={"paper_id": pid, "chunk_type": "text_chunk"},
            )
        )
    engine = InMemoryQdrantHybridEngine()
    engine.upsert_chunks_sync(chunks)
    build_ms = (time.perf_counter() - t_build_start) * 1000.0

    unfiltered_latencies: list[float] = []
    filtered_latencies: list[float] = []
    for q_idx in range(num_queries):
        q_terms = rng.sample(VOCAB, k=4)
        query = " ".join(q_terms) + f" token-{q_idx % 500}"

        t0 = time.perf_counter()
        _ = engine.search_sparse_sync(query=query, top_k=20)
        unfiltered_latencies.append((time.perf_counter() - t0) * 1000.0)

        allowed = {f"paper-{(q_idx + j) % papers_count:05d}" for j in range(5)}
        t1 = time.perf_counter()
        _ = engine.search_sparse_sync(query=query, top_k=20, allowed_paper_ids=allowed)
        filtered_latencies.append((time.perf_counter() - t1) * 1000.0)

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return {
        "chunks": num_chunks,
        "papers": papers_count,
        "queries": num_queries,
        "index_build_ms": round(build_ms, 2),
        "peak_rss_mb": rss_mb,
        "unfiltered_sparse_ms": {
            "p50": _percentile(unfiltered_latencies, 50),
            "p95": _percentile(unfiltered_latencies, 95),
            "p99": _percentile(unfiltered_latencies, 99),
        },
        "filtered_sparse_ms": {
            "p50": _percentile(filtered_latencies, 50),
            "p95": _percentile(filtered_latencies, 95),
            "p99": _percentile(filtered_latencies, 99),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark sub-100ms retrieval latency & scale.")
    parser.add_argument("--chunks", type=int, default=10_000, help="Number of chunks to index.")
    parser.add_argument("--queries", type=int, default=50, help="Number of queries to time.")
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=100.0,
        help="Maximum allowed p95 latency in ms.",
    )
    args = parser.parse_args()

    report = run_benchmark(num_chunks=args.chunks, num_queries=args.queries)
    print(json.dumps(report, indent=2))

    p95 = max(
        report["unfiltered_sparse_ms"]["p95"],
        report["filtered_sparse_ms"]["p95"],
    )
    if p95 > args.max_p95_ms:
        print(
            f"LATENCY SLO FAILED: p95={p95} ms > {args.max_p95_ms} ms",
            file=sys.stderr,
        )
        return 1
    print(f"LATENCY SLO PASSED: p95={p95} ms <= {args.max_p95_ms} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

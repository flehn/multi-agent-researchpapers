# Evaluation & Optimization Pipeline (`evals/`)

This directory implements a 4-track evaluation and offline optimization pipeline for the research-paper agent platform.

## Tracks & Quality Gates

| Track | Command | Runs in CI? | Key Metrics & Gates |
| :--- | :--- | :--- | :--- |
| **1. Retrieval & Multimodal Visual IR** | `make eval-retrieval` | Yes (PR gate) | `Recall@5 >= 0.85`, `MRR@10 >= 0.75`, `nDCG@10 >= 0.75`, `PDF-Body Recall@10 >= 0.85`, `Visual-Figure Recall@5 >= 0.80`, `Filtered-Scope Recall@5 == 1.0` |
| **2. Sub-100 ms Scale & Latency** | `make bench-latency` | Yes (PR gate) | In-memory sparse retrieval using the Qdrant vectorizer, with and without paper filters. Both must reach `p95 <= 100 ms` at 10k chunks by default (`--chunks`). |
| **3. Decision Model Calibration** | `make eval-decisions` (`--live` for Gemini) | Offline in CI, Live nightly | Ingestion Gate Macro-F1 `>= 0.90`, Prompt-Injection FNR `== 0%`, Router Macro-F1 `>= 0.85`, ECE `< 0.08`, Brier `< 0.12` |
| **4. End-to-End Agent & Prompt Optimization** | `make eval-agent` / `evals/optimization/optimize_paper_agent.py` | Nightly / manual | `StructuredAnswer` completeness, causation-vs-correlation accuracy, visual evidence attachment, citation grounding, readability |

## Quick Start

```bash
# Deterministic offline retrieval + multimodal figure/graph IR evaluation (with CI gates)
uv run python evals/harnesses/eval_retrieval.py --gate

# Scale & sub-100ms retrieval latency benchmark
uv run python evals/harnesses/bench_latency_scale.py --chunks 10000 --queries 50 --max-p95-ms 100

# Decision model evaluation (add --live with GEMINI_API_KEY set)
uv run python evals/harnesses/eval_decisions.py --gate

# End-to-end agent evaluator (20 golden cases; add --live to run live agent)
uv run python evals/harnesses/eval_agent_strands.py --gate
```

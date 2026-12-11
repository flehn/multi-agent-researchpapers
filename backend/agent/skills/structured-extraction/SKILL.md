---
name: structured-extraction
description: Systematically extract structured datasets, metrics, hyperparameters, cohorts, or experimental protocols from papers into clean JSON, CSV, or Markdown tables with page provenance.
---

# Structured Data Extraction

Activate this skill when the user asks to extract tables, JSON, CSV, benchmarks, hyperparameters, clinical cohorts, or structured attributes from one or more papers.

## Workflow
1. Identify target papers via `search_papers` (use `mode="keyword"` for exact dataset/benchmark/metric names).
2. Inspect exact pages containing tables or methods via `read_paper(paper_id, pages=...)` or inspect figure/table images via `read_paper(paper_id, asset_id=...)` (or full PDF via `read_paper(paper_id)` for dense multi-column tables).
3. Record every extracted row with explicit provenance (`paper_id`, `paper_title`, `page_number` or `table_ref`).
4. Mark missing fields explicitly as `null` or `"Not reported"` — never interpolate or guess unreported numbers.
5. Present the extracted dataset in the requested format (JSON code block, CSV block, or Markdown table) and validate numeric totals in `python_repl` when available.

---
name: structured-extraction
description: Extract structured tables, datasets, metrics, cohorts, or protocols from papers into clean JSON, CSV, or Markdown with page provenance.
---

# Structured Data Extraction

Activate this skill when the user asks to extract tables, JSON, CSV, benchmarks, hyperparameters, clinical cohorts, or structured attributes from one or more papers.

## Workflow
1. **Locate target papers**: Run `search_papers` (`mode="keyword"` for exact dataset, benchmark, drug, or metric names).
2. **Inspect primary sources directly**: Use `read_paper(paper_id, pages=...)` for pages containing tables/methods, `read_paper(paper_id, asset_id=...)` for figure/table images, or `read_paper(paper_id)` for dense multi-column tables.
3. **Record strict provenance & missing values**:
   - Attach explicit provenance (`paper_id`, `paper_title`, `page_number` or `table_ref`) to every row.
   - Mark unreported fields as `null` (JSON) or `"Not reported"` (tables/CSV)—never interpolate, estimate, or guess missing values, and distinguish `0` from missing.
   - If the paper's prose and a table report slightly different numbers, flag the discrepancy explicitly instead of silently picking one.
4. **Make the output immediately readable**:
   - Open with a 1–2 sentence plain-English key explaining what each extracted column, unit, and abbreviated metric (e.g., `SMD`, `HR`, `EM`, `IQR`) means.
   - Deliver the dataset in the exact requested format (JSON code block, CSV block, or Markdown table) and verify derived totals or percentages in `python_repl` when available.

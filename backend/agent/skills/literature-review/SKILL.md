---
name: literature-review
description: Synthesize multiple research papers into a structured literature review, thematic comparison table, methodological critique, and formatted citations/BibTeX.
---

# Literature Review Synthesis

Activate this skill when the user asks for a literature review, survey, state-of-the-art comparison, annotated bibliography, or BibTeX export across multiple papers.

## Workflow
1. Run `search_papers` with context-augmented queries across sub-topics in the stored library (using `exclude_paper_ids` to broaden coverage across retrieved papers). When broader external literature discovery or citation tracing is helpful, also query external academic databases via the `paper_search_*` MCP tools (`paper_search_search_papers`, `paper_search_search_arxiv`, `paper_search_search_pubmed`, `paper_search_search_semantic`, `paper_search_search_openalex`, `paper_search_search_crossref`, `paper_search_search_biorxiv`, `paper_search_search_medrxiv`, etc.) and clearly label which papers are in the user's library vs. discovered externally.
2. Use `notebook` to build a paper-by-paper comparison matrix (authors/year, study design, sample/dataset, main metric, limitations).
3. Use `read_paper(paper_id, pages=...)` to inspect key methods/results pages or `read_paper(paper_id, asset_id=...)` to inspect relevant figures and tables.
4. Structure the output clearly into:
   - **Executive Synthesis** (consensus vs. open debates)
   - **Thematic Comparison Table** (Markdown table with study design, sample size, key quantitative results, and limitations)
   - **Methodological Gaps & Future Directions**
   - **Citations / BibTeX** (only include verified titles/authors from the library or web search; never fabricate DOIs or publication years).
5. When appropriate for UI rendering, populate `present_answer` with `short_answer`, `confidence_level`, `confidence_summary`, `caveats`, `glossary`, and verified `paper_evaluations` (using exact `paper_id` and `paper_title` from tool results; do not attach unrequested `visuals`).

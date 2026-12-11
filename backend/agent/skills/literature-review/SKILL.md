---
name: literature-review
description: Synthesize multiple research papers into a structured literature review, thematic comparison table, methodological critique, and formatted citations/BibTeX.
---

# Literature Review Synthesis

Activate this skill when the user asks for a literature review, survey, state-of-the-art comparison, annotated bibliography, or BibTeX export across multiple papers.

## Workflow
1. Run `search_papers` across sub-topics (using `exclude_paper_ids` to broaden coverage beyond the initial pre-selected papers).
2. Use `notebook` to build a paper-by-paper comparison matrix (authors/year, study design, sample/dataset, main metric, limitations).
3. Use `read_paper(paper_id, pages=...)` to inspect key methods/results pages or `read_paper(paper_id, asset_id=...)` to inspect relevant figures and tables.
4. Structure the output clearly into:
   - **Executive Synthesis** (consensus vs. open debates)
   - **Thematic Comparison Table** (Markdown table with study design, sample size, key quantitative results, and limitations)
   - **Methodological Gaps & Future Directions**
   - **Citations / BibTeX** (only include verified titles/authors from the library or web search; never fabricate DOIs or publication years).
5. When appropriate for UI rendering, also populate `present_answer` with `paper_evaluations` and any relevant `visuals`.

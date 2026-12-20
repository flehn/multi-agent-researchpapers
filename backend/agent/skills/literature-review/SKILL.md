---
name: literature-review
description: Synthesize multiple papers into a plain-English literature review, thematic comparison table, methodological critique, and verified BibTeX citations.
---

# Literature Review Synthesis

Activate this skill when the user asks for a literature review, survey, state-of-the-art comparison, annotated bibliography, or BibTeX export across multiple papers.

## Workflow
1. **Gather broad, verified coverage**: Run `search_papers` with context-augmented queries across sub-topics (using `exclude_paper_ids` to widen coverage). When external discovery or citation tracing helps, query external academic databases via `paper_search_*` MCP tools — preferring fast, verified open sources (`openalex,arxiv,pubmed,crossref,europepmc`) and omitting key-gated sources (`semantic`, `core`, `unpaywall`) unless configured — and clearly distinguish **stored library papers** from **externally discovered papers**.
2. **Verify details directly**: Use `read_paper(paper_id, pages=...)` for key methods/results pages and `read_paper(paper_id, asset_id=...)` for figures or tables. Use `notebook` when comparing 4+ papers to maintain a clean working matrix (authors/year, study design, sample/dataset, main metric, limitations).
3. **Structure clearly for both beginners and experts**:
   - **Plain-English Executive Synthesis**: Start with a concise overview explaining the big picture, where studies agree, where they disagree, and why it matters—defining any recurring domain acronyms on first use.
   - **Thematic Comparison Table**: Markdown table comparing Paper/Year, Study Design & Causation (clearly distinguishing causal trials vs. observational/benchmark studies), Sample/Dataset, Key Quantitative Result, and Main Limitation.
   - **Methodological Gaps & Open Questions**: Summarize recurring weaknesses and what stronger future studies would need to test.
   - **Key Terms Glossary** (if specialized terms or metrics appear in the review).
   - **Verified Citations / BibTeX**: Include only verified titles, authors, and years from retrieved library papers or external search results—never fabricate DOIs, venues, or publication years.
4. **UI presentation**: When appropriate, populate `present_answer` with `short_answer`, `confidence_level`, `confidence_summary`, `caveats`, `glossary`, and verified `paper_evaluations` (exact `paper_id` and `paper_title`; no unrequested `visuals`).

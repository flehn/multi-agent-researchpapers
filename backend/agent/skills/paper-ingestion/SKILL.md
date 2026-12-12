---
name: paper-ingestion
description: Verify whether an uploaded file, image, or URL is a complete research paper; if not (e.g., poster, slide, screenshot, reading list), find and download the actual full paper PDF before saving it.
---

# Paper Ingestion & Acquisition

Follow this workflow whenever a file, image, or URL is submitted for ingestion into the paper library.

## Step 1 — Check: Is this actually a complete research paper?
- Inspect the submitted PDF, text, webpage, or image carefully.
- If it is **not** related to a research or technical paper (e.g., shopping page, generic news, meme, personal photo, login screen, broken link): do **not** save it—explain clearly why it was rejected.
- If it is a **complete research paper** (full PDF or full-text paper): verify its content and proceed directly to Step 4.

## Step 2 — If it is NOT a complete paper, find where to get the actual paper
- A **conference/academic poster, slide, paper screenshot, abstract page, or reading list** is **not** a complete paper—the poster or excerpt alone is not enough.
- Check whether the image or webpage describes **where to get the actual paper from** (title, authors, venue, URL, QR code, arXiv ID, DOI, or bibliography list).
- For each distinct paper referenced (up to 8):
  1. Look up the paper and an open-access full PDF using the `paper_search_*` MCP tools (e.g., `paper_search_search_papers`, `paper_search_search_arxiv`, `paper_search_search_pubmed`, `paper_search_search_semantic`, `paper_search_search_openalex`, `paper_search_get_crossref_paper_by_doi`, `paper_search_search_unpaywall`), `lookup_open_access_pdf(query=..., doi=...)`, `inspect_webpage(url)`, and/or web search.
  2. Download and inspect the full PDF via `download_and_preview_paper(pdf_url)`.
  3. Never bypass paywalls. If the full paper is paywalled or cannot be found, do **not** save the poster or abstract alone—explain clearly what you tried and ask the user to upload the full PDF or provide an open-access link.
- Only save an image directly if it is a standalone original scientific figure, chart, table, or equation sheet with no underlying full paper to download.

## Step 3 — Track multi-step work in `notebook`
- If multiple steps are needed to acquire the paper(s) (e.g., resolving a poster title to arXiv/OpenAlex, handling multiple papers from a reading list, or retrying failed URLs), use `notebook` to write down and update:
  - Your **todo list / steps**
  - **Assumptions** (e.g., matched paper title/authors/version)
  - **Issues encountered** (e.g., paywalls, broken links, missing DOIs)

## Step 4 — Save the verified paper
- Only after verifying the full paper, call `save_paper` with complete metadata covering the entire paper:
  - `title`, `authors`, `summary` (in plain English), `key_findings`, `topics`, `sections`, `page_count`
  - `study_type` (e.g., Randomized Controlled Trial, Correlational Study, Meta-Analysis, Empirical Benchmark), `sample_size`, `main_approach`, and `limitations`.

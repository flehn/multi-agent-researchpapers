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

## Step 2 — If it is NOT a complete paper, plan ALL papers first and delegate concurrently
- A **conference/academic poster, slide, paper screenshot, abstract page, conference schedule, or reading list** is **not** a complete paper—the poster or excerpt alone is not enough.
- Check whether the image or webpage lists **where to get the actual paper(s) from** (titles, authors, venue, URL, QR code, arXiv ID, DOI, or schedule/bibliography list).
- **Create the full checklist first**: Before downloading anything, call `todo_write` with **every distinct paper** you identified (no artificial 8-paper cap — include all of them as `pending` items so the user immediately sees the full checklist in the UI).
- **Delegate concurrently to `acquire_paper` (dedicated `paper_download_agent`) when available**:
  - Call `acquire_paper(title=..., url=..., authors=..., doi=...)` **in parallel** for all distinct papers! Each call runs in an isolated `paper_download_agent` context that inspects the website, downloads the full PDF into Stash, verifies Page 1 (reading deeper from Stash only if Page 1 looks incomplete/non-paper), saves the paper, and returns a compact summary.
  - As results return, update `todo_write` to mark saved/resolved papers `completed`.
- **Fallback (if `acquire_paper` is not available)**:
  1. Look up open-access full PDFs **in parallel** using the `paper_search_*` MCP tools (e.g., `paper_search_search_papers`, `paper_search_search_arxiv`, `paper_search_search_pubmed`, `paper_search_search_semantic`, `paper_search_search_openalex`, `paper_search_get_crossref_paper_by_doi`, `paper_search_search_unpaywall`), `lookup_open_access_pdf(query=..., doi=...)`, and/or `inspect_webpage(url)`.
  2. **Paywall / inaccessible fallback (Sci-Hub MCP)**: ONLY when the other tools above reported that the paper is behind a paywall or not accessible, use the `scihub_*` MCP tools (`scihub_search_scihub_by_doi`, `scihub_search_scihub_by_title`, `scihub_search_scihub_by_keyword`, `scihub_get_paper_metadata`, `scihub_download_scihub_pdf`) to locate and retrieve the full PDF. If downloaded to disk via `scihub_download_scihub_pdf`, save inside your Stash workspace directory and call `download_and_preview_paper(local_pdf_path=..., title=..., doi=...)` so it is staged for Page-1 verification and `save_paper`.
  3. Call `download_and_preview_paper(url=..., title=...)` (or `download_and_preview_paper(local_pdf_path=..., title=...)`) **in parallel** — full PDFs are offloaded to **Stash** under `paper_key` and only Page 1 is returned.
  4. Verify from Page 1 by default; only call `read` on `stash_full_text_path` if Page 1 looks suspicious, incomplete, or non-paper.
  5. If a full paper is still paywalled or cannot be found after checking fallback tools, do **not** save the poster or abstract alone—note it clearly and move on to the remaining papers.
- Only save an image directly if it is a standalone original scientific figure, chart, table, or equation sheet with no underlying full paper to download.

## Step 3 — Keep the checklist updated as papers are saved
- Update `todo_write` as you progress through the papers (marking completed papers as `completed` and the current batch as `in_progress`).
- Use `notebook` optionally for assumptions, paywall notes, or issues encountered.

## Step 4 — Save every verified paper by `paper_key` (when saving directly)
- If saving directly (not via `acquire_paper`), call `save_paper(paper_key=..., ...)` with complete metadata:
  - `paper_key` (exact key returned by `download_and_preview_paper`, required when multiple papers are staged)
  - `title`, `authors`, `summary` (in plain English), `key_findings`, `topics`, `sections`, `page_count`
  - `study_type` (e.g., Randomized Controlled Trial, Correlational Study, Meta-Analysis, Empirical Benchmark, Theoretical Analysis), `sample_size`, `main_approach`, and `limitations`.

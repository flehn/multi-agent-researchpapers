---
name: paper-ingestion
description: Verify uploaded papers or delegate external paper downloads to paper_download_agent via acquire_paper (1) or enqueue_paper_downloads (2+).
---

# Paper Ingestion & Acquisition

Follow this workflow whenever a file, image, or URL is submitted for ingestion or when the user asks to download papers into the library.

## Step 1 — Check: Is this already a complete uploaded research paper?
- Inspect the submitted PDF, text, or image carefully.
- If it is **not** related to a research or technical paper (e.g., shopping page, generic news, meme, personal photo, login screen, broken link): do **not** save it — explain clearly why it was rejected.
- If it is a **complete research paper** (full PDF or full-text document already uploaded directly by the user): verify its content and call `save_paper(...)` directly (Step 3).
- Only save an uploaded image directly via `save_paper` if it is a standalone original scientific figure, chart, table, or equation sheet with no underlying full paper to download.

## Step 2 — Delegate ALL external paper downloads to `paper_download_agent`
Only the dedicated **`paper_download_agent`** downloads papers (one paper per isolated run). Never try to download external papers directly in the main chat context.

- **Conference poster, slide, paper screenshot, abstract page, schedule, reading list, or chat download request**:
  - Extract every distinct paper's metadata (`title`, `url`, `doi`, `arxiv_id`, `authors`, `notes`).
  - **1 paper**: Call `acquire_paper(title=..., url=..., authors=..., doi=...)`. It runs an isolated `paper_download_agent` (open-access first, Sci-Hub fallback only on paywalls, Page-1 verification, atomic save + indexing) and returns a compact result.
  - **2 or more papers** (e.g., online search results to download, reading list, or multi-paper photo/schedule): Call **`enqueue_paper_downloads(papers=[...], source_label=...)`** ONCE with the complete list! It deduplicates against the Knowledge Base, creates a tracked Ingestion Job, and fans out one isolated `paper_download_agent` run per paper in the background via SQS without bloating context or timing out the request.
  - Use `todo_write` only if coordinating a multi-step workflow; after `enqueue_paper_downloads` returns a `job_id`, report the queued papers, already-stored duplicates, and `job_id` cleanly to the user.

## Step 3 — Direct `save_paper` (only for already-uploaded complete files/figures)
- When saving a complete uploaded PDF/text/standalone figure directly, call `save_paper(...)` with:
  - `title`, `authors`, `summary` (in plain English), `key_findings`, `topics`, `sections`, `page_count`
  - `study_type`, `sample_size`, `main_approach`, and `limitations` when visible.

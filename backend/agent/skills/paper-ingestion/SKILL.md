---
name: paper-ingestion
description: Verify uploaded papers or delegate external paper downloads to paper_download_agent via acquire_paper (1) or enqueue_paper_downloads (2+).
---

# Paper Ingestion & Acquisition

Follow this workflow whenever a file, image, or URL is submitted for ingestion or when the user asks to download papers into the library.

## Step 1 — Check: Is this already a complete uploaded research paper?
- Inspect the submitted PDF, text, or image carefully.
- If it is **not** related to a research or technical paper (e.g., shopping page, generic news, meme, personal photo, login screen, broken link): do **not** save it—explain clearly in plain English why it was rejected.
- If it is a **complete research paper** (full PDF or full-text document already uploaded directly by the user): verify its content and call `save_paper(...)` directly (Step 3).
- Save an uploaded image directly via `save_paper` only if it is a standalone original scientific figure, chart, table, or equation sheet with no underlying full paper to download.

## Step 2 — Delegate ALL external paper downloads to `paper_download_agent`
Only the dedicated **`paper_download_agent`** downloads external papers (one paper per isolated run). The Main Agent must never try to download external papers directly in the main chat context.

- **Conference poster, slide, paper screenshot, abstract page, schedule, reading list, or chat download request**:
  - Extract every distinct paper's metadata (`title`, `url`, `doi`, `arxiv_id`, `authors`, `notes`).
  - **1 paper**: Call `acquire_paper(title=..., url=..., authors=..., doi=...)`. It runs an isolated `paper_download_agent` (open-access first, Sci-Hub fallback only on paywalls, Page-1 verification, atomic save + indexing) and returns a compact result.
  - **2 or more papers** (e.g., search results to download, reading list, or multi-paper photo/schedule): Call **`enqueue_paper_downloads(papers=[...], source_label=...)`** ONCE with the full list. It deduplicates against the Knowledge Base, creates a tracked Background Job, and fans out one isolated `paper_download_agent` run per paper via SQS without bloating context or timing out. Once `enqueue_paper_downloads` returns a `job_id`, **never** call `acquire_paper` inline to re-download or poll those same papers in the chat turn.
  - Crucial, understand the user intend and then store goals, plans, or checklists with `todo_write` (never in `notebook`). When `enqueue_paper_downloads` queues async background SQS downloads and returns a `job_id`, keep any post-download verification step `in_progress` in `todo_write` with the `job_id` noted (e.g., `"Verify saved papers once background job <job_id> finishes"`) rather than falsely marking it `completed` before downloads finish, then give a crisp summary listing saved/queued papers, already-in-library duplicates, any rejected/paywalled items, and the `job_id`.

## Step 3 — Direct `save_paper` (only for already-uploaded complete files/figures)
- Call `save_paper(...)` with:
  - `title`, `authors`, `topics`, `sections`, `page_count`
  - `summary`: 2–3 clear, standalone plain-English sentences explaining what the paper found and why it matters (never vague phrasing like "This paper studies...")
  - `key_findings`: concrete, standalone plain-English empirical takeaways (expanding specialized acronyms on first use)
  - `study_type`, `sample_size`, `main_approach`, and `limitations` when visible.

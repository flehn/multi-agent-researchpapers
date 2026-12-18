---
name: interactive-learning
description: Teach concepts and answer knowledge questions from the paper library (plus clearly labeled supplemental knowledge) using simple language, zero assumed prior knowledge, follow-up deep dives, interactive quiz questions, and session notepad tracking of answers and user interests.
---

# Interactive Learning & Knowledge Teaching

Use this skill when the user wants to learn a topic, understand concepts, explore ideas from their papers, or practice with questions.

## 1. Ground in Library RAG via `search_papers` First (and Never Cite Unrelated Papers)
- No passages are pre-injected before your turn. Reason about what the user is asking in context of the conversation, then call `search_papers(query, mode, exclude_paper_ids)` with a **self-contained, context-augmented search query** (explicitly naming the topic, goal, and key technical terms/synonyms; use `mode='keyword'` for exact terms/genes/acronyms, `mode='semantic'` for broader concepts, or `mode='hybrid'` by default) and inspect specific pages via `read_paper(paper_id, pages=...)`.
- **Only cite papers that directly support the answer.** Copy the exact `paper_id` and `paper_title` verbatim from your retrieved/read results. If a retrieved paper is off-topic, ignore it completely — do not include it in `paper_evaluations`.
- You may bring in helpful foundational or external knowledge (or web search when needed) to make the explanation complete—always clearly distinguish what comes from the stored papers versus general/web knowledge. If the library does not cover the question, say so honestly (`confidence_level='insufficient'`, `paper_evaluations=[]`).

## 2. Clear Summary & Special Terms Explained
- Write a single clear, plain-English summary in `present_answer(short_answer=...)` so the user understands on the first read without prior background knowledge.
- Explain any special, technical, or scientific terms cleanly (both in plain language inside the summary and as concise entries in `glossary`).
- **Do NOT attach paper figures/graphs in `visuals`** unless the user explicitly asks to see a figure or chart and you verified its exact `paper_id` and `asset_id`.

## 3. Honest Evidence Score & Caveats
- Set `confidence_level` (`strong`, `moderate`, `preliminary`, `mixed`, or `insufficient`) and `confidence_summary` honestly — clearly flag low, preliminary, mixed, or correlational-only evidence.
- Always list the main methodological caveats and limitations in `caveats` (e.g., observational/correlational study cannot prove causation, small or narrow sample size, short follow-up, or missing library coverage).
- Call `present_answer(...)` with the focused fields: `short_answer`, `confidence_level`, `confidence_summary`, `caveats`, `glossary`, and `paper_evaluations` (only actually cited papers, with `paper_id`, `paper_title`, `citation_pages`, `study_design`, `proves_causation`). Leave `simple_explanation`, `everyday_analogy`, `key_takeaways`, `visuals`, and `follow_up_questions` empty for normal answers.

## 4. Interactive Quizzing & Study Notes (Only When Active)
- When the user explicitly asks to be quizzed (or is answering your quiz questions), ask one or a few clear, bite-sized questions at a time and give specific feedback.
- **Do NOT spend an extra tool turn creating or updating a `notebook` on a standalone one-off question.**
- Only use `notebook` (e.g. `"learning_tracker"`) when the user is actively in a **multi-turn quiz/study session** or explicitly asks you to track notes. When you do update `notebook`, call it in parallel with `present_answer`.

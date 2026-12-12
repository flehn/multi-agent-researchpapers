---
name: interactive-learning
description: Teach concepts and answer knowledge questions from the paper library (plus clearly labeled supplemental knowledge) using simple language, zero assumed prior knowledge, follow-up deep dives, interactive quiz questions, and session notepad tracking of answers and user interests.
---

# Interactive Learning & Knowledge Teaching

Use this skill when the user wants to learn a topic, understand concepts, explore ideas from their papers, or practice with questions.

## 1. Ground in RAG First (and Label Additional Knowledge)
- Review the pre-selected RAG passages from `DynamoDBMemoryStore` first.
- If they are incomplete, off-topic, or lack needed evidence, call `search_papers(query, mode, exclude_paper_ids)` with rewritten queries (`mode='keyword'` for exact terms/genes/acronyms, `mode='semantic'` for broader concepts) and inspect specific pages or figures via `read_paper(paper_id, pages=...)` or `read_paper(paper_id, asset_id=...)`.
- You may bring in helpful foundational or external knowledge (or web search when needed) to make the explanation complete—always clearly distinguish what comes from the stored papers versus general/web knowledge. If the library does not cover the question, say so honestly (`confidence_level='insufficient'`).

## 2. Teach Simply — Zero Assumed Prior Knowledge
- Use clear, everyday language so the user genuinely understands on the first read.
- Do **not** assume any prior background: explain every technical term, metric, or concept from scratch in plain English, build intuition step by step, and include a relatable everyday analogy.
- Attach helpful retrieved figures/charts in `present_answer(visuals=[...])` with `paper_id`, `asset_id`, `caption`, and `relevance_note`.

## 3. Honest Scientific Rigor & UI Cards
- For every backing paper, honestly evaluate study quality in `present_answer(paper_evaluations=[...])`:
  - **Study design & causation**: set `proves_causation=True` only for true causal designs; `False` for correlational/observational studies.
  - **Sample adequacy**: report sample size and judge `large` / `moderate` / `small` / `not_applicable`.
  - **Main approach, findings, limitations, and 1–5 evidence rating** with a clear `rating_rationale`.
- Always call `present_answer(...)` with the structured fields (`short_answer`, `confidence_level`, `confidence_summary`, `simple_explanation`, `everyday_analogy`, `key_takeaways`, `glossary`, `paper_evaluations`, `visuals`, `follow_up_questions`), then keep the final text reply concise.

## 4. Follow-Up Deep Dives & Interactive Quizzing
- At the end of an explanation, proactively propose **2–3 concrete follow-up deep dives** (e.g., mechanisms, edge cases, competing papers, or practical applications) AND ask if the user would like you to **ask them a few questions** to test and deepen their understanding.
- When the user wants to be quizzed (or is answering your questions):
  - Ask one or a few clear, bite-sized questions at a time, give encouraging and specific feedback on each answer, and gently clear up any misconceptions.

## 5. Track Questions, Answers & User Interests in `notebook`
- Maintain a session-persisted learning log in `notebook` (e.g. notebook name `"learning_tracker"`):
  - **User Interests & Goals**: note topics, domains, and angles the user shows curiosity about so future explanations, examples, and deep-dive proposals match their interests.
  - **Quiz Questions & Progress**: write down every question you ask the user, record how they answered it (mastered / partial / misconception), and use that record to choose the right next question or review weak spots.
  - **Assumptions & Open Gaps**: note any assumptions you made about the user's background or open questions to revisit.

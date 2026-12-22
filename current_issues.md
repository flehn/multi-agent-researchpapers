# Current Open Issues

Shared live tracker of **unresolved issues** discovered by coding agents across separate VMs.
See [AGENTS.md](AGENTS.md) (§5.1) for the full workflow.

## Rules

- **Only currently open or in-progress issues belong here.** Keep this file concise and scannable.
- **Found an issue you are not fixing right now?** Add a section below and push it to `main` so other agents on other VMs see it immediately.
- **Fixed or closed an issue?** Remove its section from this file in the same commit **and** record the resolution in the DynamoDB Agent Changelog (`uv run python scripts/agent_changelog.py add --kind issue_resolved ...`). Historical issues and changes live in DynamoDB (`paper-qa-prod-agent-changelog`), **not** on GitHub.
- **Never paste secrets, tokens, credentials, or user PII here.**

### Entry format

```markdown
### ISS-YYYYMMDD-<short-slug> — <Short title>
- **Severity:** P0 | P1 | P2 | P3
- **Status:** open | in-progress
- **Area:** agent | bff | worker | rag | feed | facts | frontend | infra | evals | security | docs
- **Found:** YYYY-MM-DD (commit `<short-sha>`, optional agent/VM note)
- **Symptoms & evidence:** Concise error message, CloudWatch log hint, repro steps, or affected file paths.
- **Next steps / hypotheses:** Concrete starting point for the next agent; label unverified hypotheses explicitly.
```

---

## Open Issues

### ISS-20261221-gemini-spending-cap — Gemini project is over its monthly spending cap, so `gemini-decision-2` never runs
- **Severity:** P2
- **Status:** open (needs the owner: Google AI Studio billing)
- **Area:** agent
- **Found:** 2026-12-21 (3,546 failures in prod CloudWatch, 07:00Z–22:00Z)
- **Symptoms & evidence:** `POST /v1beta/decisions` returns 429 "Your project has exceeded its monthly spending cap" (seen with a development key; prod shows the same symptom). The latest 120 prod traces hold 210 `typesafe/jev-1.16` fallback decisions and no `gemini-decision-2` ones. SDK retries used to hide the 429 behind a 10 s `TimeoutError`; they are now disabled.
- **Next steps / hypotheses:** Owner raises the cap at https://aistudio.google.com/spend or makes `typesafe/jev-1.16` the primary model. Confirm the prod key hits the same cap from the `Gemini decision model ... failed` warnings, which now include the real error.

### ISS-20261222-challenge-chat-not-saved — "Challenge Fact in Chat" does not update the fact (owner decision)
- **Severity:** P3
- **Status:** open (needs an owner decision; not a code defect)
- **Area:** facts
- **Found:** 2026-12-22 (fact `2dfc17be777548`, trace `7b45cba7-b836-458c-b54f-0ab8b2eb1e86`)
- **Symptoms & evidence:** `challenge_mode` in `orchestrator.py` only records `FactChallengeChatTriggered` and adds prompt guidance. No tool or later step writes to the fact store. Commit `784088e` replaced the button that called `POST /api/feed/{fact_id}/challenge` (which saves for everyone) with this chat flow; `2e8b4c8` then removed the unused client helper. The endpoint still exists but the UI no longer calls it. Nothing in the UI says that the chat result is not saved.
- **Next steps / hypotheses:** Owner chooses: keep as is and say so in the UI; bring back a separate "Re-check" button on the existing endpoint; or save chat results privately or for review. Do not write chat verdicts straight to the shared fact.

### ISS-20261222-study-design-experiment-substring — "with experimental validation" is labelled as a randomized trial
- **Severity:** P2
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-22 (all 4 facts of paper `a5dd43388d5d`)
- **Symptoms & evidence:** `_normalize_study_design` (`paper_core/models.py`) matches the substring `experiment` before `computational`/`theoretical`, so "Theoretical / computational framework with experimental validation" becomes `causal_experiment`. When both extraction LLMs fail (here OpenRouter 402 and Gemini 429), `_build_fallback_facts` turns that into "Randomized Trial", `proves_causation=true` and rating 4 ("Strong Evidence").
- **Next steps / hypotheses:** Require explicit trial wording before `causal_experiment`, and do not let fallback facts claim causation. Add a regression test with the string above. Then correct the 4 stored facts. Other affected papers were not counted.

### ISS-20261222-challenge-failure-marked-robust — Failed fact challenges are saved as "Stress-tested"
- **Severity:** P2
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-22 (fact `e7649accc48a46`)
- **Symptoms & evidence:** In `challenge_single_fact`, `proposed_status` starts as `robust` and stays so when the adjudicator LLM returns nothing. At 2026-12-22T07:01:13Z both adjudicator providers failed for this fact (402, 429), yet the 07:01:01Z check is stored as `robust` with "Scanned 18 candidate(s)". The UI shows that as "Stress-tested".
- **Next steps / hypotheses:** When candidates were shortlisted but `parsed` is not a dict, keep the previous status, record the failure in `challenge_history` and retry later. Add a regression test. Existing `robust` facts checked during the outages may need a re-check; not counted.

### ISS-20261222-challenge-chat-external-sources — Challenge answers lose external sources and can contradict themselves
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-22 (trace `7b45cba7-b836-458c-b54f-0ab8b2eb1e86`)
- **Symptoms & evidence:** The text cites 3 external papers with DOIs. The model passed 3 `paper_evaluations`, and `_ground_structured_answer` kept 1 and dropped 2, because it only accepts papers stored in the library. The body says no opposite-effect study was found, while `confidence_summary` says external models show the effect "reverses or vanishes"; the OpenAlex abstracts of the 3 papers do not report a reversal. `extract_verifiable_claims_from_structured_answer` never checks `confidence_summary` or `caveats`, and evidence is limited to library papers.
- **Next steps / hypotheses:** Track the title, DOI and URL of external search results per turn, and show matching ones in a separate "External sources (not in library)" list. Include `confidence_summary` in claim verification. Keep dropping citations that no tool returned.

### ISS-20261222-openrouter-credits — Paper downloads fail with OpenRouter 402 because the account is out of credits
- **Severity:** P1
- **Status:** open (needs the owner: OpenRouter billing)
- **Area:** agent
- **Found:** 2026-12-22 (commit `fc899a6`; first logged in the changelog as CHG-20261221-233245-014ccd)
- **Symptoms & evidence:** `download_agent` on `meta/muse-ember-1.1`, then its fallback `thinkingmachines/inkling-2-mini`, gets `402 This request would exceed your available credits given your current in-flight requests`. AgentCore logs hold 197 of these (196 download agent, 1 reference crawler) in two bursts: 2026-12-21 23:00Z hour (107) and 2026-12-22 06:00–07:00Z (90). 179 `ingest_link` traces ended in 402. No download has run since 07:00Z, so it is unknown whether it would fail now. `GET /api/v1/credits` from an agent VM shows 20.13 USD used of 20.00; that this is the prod account is assumed, not verified.
- **Contributing causes:** The bursts began about 20 minutes after worker concurrency went to 10+10 (`64eaaeb`); holds are shared across the account, so parallel calls add up. Download calls also set no `max_tokens`, so OpenRouter held its own default cap per call. A cap of 8192 is in the commit before this entry; it lowers the holds but cannot help an empty balance.
- **Retries:** SQS does not retry these (the worker records `failed`). Each 402 on the primary restarts the download on the fallback model, which draws on the same credits, so at most two attempts per paper.
- **Next steps / hypotheses:** Owner adds credits or lowers crawl concurrency, then re-queues failed papers. Follow-ups: skip the fallback on account-level 402s; show "download service is out of credits" instead of the raw provider error now stored as the job item message; set `max_tokens` for the reference crawler and fact extractor, which are also uncapped. Separately, `limit_turns` / `limit_total_tokens` stops are common in downloads (107 error traces from 2026-12-21 21:20Z to 24:00Z) and are not caused by credits.

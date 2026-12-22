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

### ISS-20261221-fact-omits-condition — "Verified" facts can drop a condition that changes the meaning
- **Severity:** P2
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-21 (commit `7db1a9d`)
- **Symptoms & evidence:** Prod facts `5daaaafe3e5645` (verified, p=0.96) and `82409c90c7234e` (verified, p=0.77) for paper `25b152b22bf9` say 82% chose "a sure 2,400 over a 33% chance of 2,500". In the paper (Problem 1) that gamble also has a 66% chance of 2,400 and a 1% chance of 0. A fresh local ingest of the same PDF produced the same error (verified, p=0.98), and the Challenge flow repeated it. Related: `evidence_quote` can be verbatim but not support the claim (`a4519a62239349`, `ab435a701b8747`), and all 8 facts of this survey-based paper are labelled `theoretical_review`.
- **Next steps / hypotheses:** In `fact_extractor.py`, require every branch/condition of a compared option in the claim, and ask the verifier whether the claim omits a material condition and whether the quote itself supports it. Hypothesis: the verifier scores only what is stated, so omissions pass.

### ISS-20261221-claim-check-truncated — Chat claim verification silently stops after 12 claims
- **Severity:** P2
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-21 (commit `7db1a9d`, local run with real models)
- **Symptoms & evidence:** `MAX_CLAIMS_TO_VERIFY = 12` (`decisions.py:30`) takes the first 12 segments in order. An answer that reversed the certainty effect ("people overweight outcomes that are merely probable") had that sentence after the cutoff, so it was never scored, while the UI showed "10/12 supported". Lead-ins such as "Preferring B over A in Problem 1 means:" used up slots.
- **Next steps / hypotheses:** Skip segments ending in ":", verify in batches or prioritise conclusions, and expose the number of unchecked claims in the trace and UI.

### ISS-20261221-request-log-gap — User actions cannot be identified in CloudWatch
- **Severity:** P3
- **Status:** open
- **Area:** bff
- **Found:** 2026-12-21 (commit `7db1a9d`)
- **Symptoms & evidence:** The Rust BFF logs no method, route, status or request id per request, only Lambda START/END/REPORT. The agent logs `invocation_start action=ask` but no `invocation_done` for `ask`, so chat duration and outcome are not in the logs.
- **Next steps / hypotheses:** Add one INFO line per request (method, route template, status, ms, trace id; no bodies or tokens) and an `invocation_done` for `ask`. Estimate the CloudWatch ingestion cost first.

### ISS-20261221-security-gate-label — Blocked runs show the wrong model and description
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-21 (commit `7db1a9d`)
- **Symptoms & evidence:** `_routing_block_reason` (`orchestrator.py`) says "Gemini Decision 2 security gate", but the security gate model is `perplexity/guardian-1-decider`. Observability also describes a blocked question as "searched your library, read relevant papers, and wrote a grounded answer".
- **Next steps / hypotheses:** Use the configured security model id in the message and an outcome-aware description in the trace view.

### ISS-20261222-template-fact-labels — Template fact cards claim strong causal evidence when the extraction model fails

- **Severity:** P1
- **Status:** open
- **Area:** facts
- **Symptoms / evidence:** `_build_fallback_facts` (`backend/agent/app/agents/fact_extractor.py:975`) builds cards from a template when extraction fails or returns too few facts. It gives every `causal_experiment` or `meta_analysis` paper rating 4 and `proves_causation=true`. On 2026-12-22, 28 live cards from 8 papers matched the template text; 7 claim cause and effect. Example: `2dfc17be777548` is labelled a randomized trial, but its paper (PMC12484930) is a computational framework. All 28 are `verified`, because only `claim_text` is checked.
- **Next steps:** Do not publish template cards; retry extraction later. Re-extract the existing 28.

### ISS-20261222-facts-too-dense — Fact cards assume prior knowledge of the topic

- **Severity:** P2
- **Status:** open
- **Area:** facts, feed, frontend
- **Symptoms / evidence:** Over 5,301 live facts on 2026-12-22: median claim 36 words, median 221 words of card text visible before any click, and 4,749 claims contain a term from the card's own glossary. No field introduces the topic (`framing` describes the study). The 20 newest facts came from 4 papers.
- **Next steps:** Add an everyday question, a short background and a plain finding above the exact claim, check the plain finding against the paper too, and limit cards per paper in a row.

### ISS-20261222-wrong-source-doi — Some facts link to a different paper

- **Severity:** P2
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-22, read-only comparison of stored DOIs with OpenAlex titles
- **Symptoms & evidence:** 7 of 330 resolvable paper/DOI pairs (12 live facts) point to another paper, e.g. "Effective Harnesses for Long-Running Agents" has 10.48550/arxiv.2604.25850. `backend/agent/app/agents/fact_challenger.py:484-505` searches OpenAlex by title and takes the first hit without comparing titles. The same hit sets the retraction flag, so an unrelated retraction could be attached. The blueberry review (5 facts) may have another cause: not checked.
- **Next steps / hypotheses:** Require a title match before using the hit; clear the 7 wrong DOIs.

### ISS-20261222-fact-scope-and-design — Facts overstate scope and study design labels do not fit

- **Severity:** P2
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-22, 424 facts from 101 papers checked against public full texts by two models
- **Symptoms & evidence:** Both models called 17 facts wrong (13 of them stored as `verified`); on review 15 hold up, mostly a result for one model, dataset or animal stated for all, e.g. `691357f3fe634b`, `ae30514089124f`, `2fba6ed687f64f`. Both also rejected the design label on 93 facts, often real-robot experiments labelled `benchmark_simulation` and mathematical proofs labelled `theoretical_review`. The sample is mostly AI papers.
- **Next steps / hypotheses:** Ask the verifier specifically about scope and conditions; add labels for real-world experiments and mathematical proofs.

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

### ISS-20261222-chat-challenge-reviewer — Pending chat challenges have no reviewer yet
- **Severity:** P3
- **Status:** open (planned follow-up, owner asked for it to come later)
- **Area:** facts
- **Found:** 2026-12-22
- **Symptoms & evidence:** Challenge chats save justified challenges under `PK=FACT_CHAT_CHALLENGE#PENDING` in the sessions table (`paper_core/chat_challenges.py`), but nothing reads them yet, so facts are not updated.
- **Next steps / hypotheses:** Build an agent that reads `FactStore.list_pending_chat_challenges()`, checks each record's evidence again (always when `quote_verified` is false), compares the stored `fact_version`/`challenge_version` with the current fact, then updates the fact and moves the record out of the pending partition. Treat the record text as untrusted model output.

### ISS-20261222-stored-facts-wrong-design — Stored facts still carry unsupported "Randomized Trial" labels (owner decision)
- **Severity:** P2
- **Status:** open (needs the owner's approval to rewrite production facts)
- **Area:** facts
- **Found:** 2026-12-22 (read-only survey of all 5,129 visible facts)
- **Symptoms & evidence:** New extractions are fixed, but stored facts keep their old label. 157 facts from 58 papers would change: 154 of 338 "Randomized Trial" facts state no random assignment, and 3 template facts of a meta-controller paper say "Meta-Analysis". The 154 become Controlled Experiment (80), Quasi-Experimental (54), Benchmark / Simulation (12), Observational (6) or Review / Theory (2). Includes papers `a5dd43388d5d` and `6096cafcaa76`. 28 visible facts from 8 papers are template cards; all 7 that claim causation are among the 157.
  7 papers also have generic template text stored as their own `main_approach` (`18c7757dabf5`, `2285902f6dcc`, `6fc006996b67`, `7e5e25626d81`, `8bcf21b3ba5b`, `a5dd43388d5d`, `ac83cf617173`).
- **Next steps / hypotheses:** Owner chooses: relabel in place with `_resolve_study_design` (keeps fact ids; also clear the template method text and "Randomized controlled trial" glossary term), or re-extract the 58 papers (new fact ids, LLM cost). Re-extraction is the better fit for the 8 template papers.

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

### ISS-20261222-agent-image-no-bytecode — Agent image has no compiled Python bytecode, which slows cold starts
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-22 (while investigating `McpToolsConnected` in trace `7b45cba7-b836-458c-b54f-0ab8b2eb1e86`)
- **Symptoms & evidence:** `backend/agent/Dockerfile` sets `PYTHONDONTWRITEBYTECODE=1` and runs `uv pip install` without `--compile-bytecode`, so each new process compiles its imports. On an agent VM, `import paper_search_mcp.server` took 2.9-3.8 s without bytecode and 1.0-1.2 s with it. Questions that need external search still waited 17-21 s for that server in production.
- **Next steps / hypotheses:** Add `--compile-bytecode` to the install and run `python -m compileall` on `/app`, then compare `McpToolsConnected` and session start times. How much of the 17-21 s this explains is unverified; image loading and CPU limits may matter more.

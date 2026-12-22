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
- **Next steps / hypotheses:** Build an agent that reads `FactStore.list_pending_chat_challenges()`, checks each record's evidence again (always when `quote_verified` is false), compares the stored `fact_version`/`challenge_version` with the current fact, then updates the fact and moves the record out of the pending partition. Treat the record text as untrusted model output. Two records from the first live test have no `proposed_change` (`91513b8b4f4b49b85a064a7f`, `d980da435b072d72ae2b7026`); the second lists only ordinary limitations and should be rejected. Agents have no `DeleteItem` on this table.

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

### ISS-20261222-agent-image-no-bytecode — Agent image has no compiled Python bytecode, which slows cold starts
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-22 (while investigating `McpToolsConnected` in trace `7b45cba7-b836-458c-b54f-0ab8b2eb1e86`)
- **Symptoms & evidence:** `backend/agent/Dockerfile` sets `PYTHONDONTWRITEBYTECODE=1` and runs `uv pip install` without `--compile-bytecode`, so each new process compiles its imports. On an agent VM, `import paper_search_mcp.server` took 2.9-3.8 s without bytecode and 1.0-1.2 s with it. In production the server took 16.6-21.3 s to connect in five new sessions (and 4.9 s in a sixth) before 2026-12-22T19:15Z, 8.7 s about a minute after a deploy, and 2.5-3.4 s in five new sessions two to three minutes later.
- **Next steps / hypotheses:** Add `--compile-bytecode` to the install and run `python -m compileall` on `/app`, then compare `McpToolsConnected` and session start times. Bytecode can explain only a few seconds of that. The spread suggests (unverified) that loading the container image on a cold host matters more, so measure after an idle period.

### ISS-20261222-flaky-image-deadline-test — Image deadline test fails on a busy machine
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-22 (commit `f206743`)
- **Symptoms & evidence:** `test_image_agent.py::test_orchestrator_invoke_and_stream_extend_deadline_for_image_iterations` failed once with "Timed out after 0.2s" while three pytest processes ran in parallel. It passed 5 of 5 times alone, and in CI.
- **Next steps / hypotheses:** Make the test use a controlled clock or a less tight deadline.

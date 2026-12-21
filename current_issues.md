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

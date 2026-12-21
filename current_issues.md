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

### ISS-20261221-gemini-decision-timeouts — `gemini-decision-2` calls routinely time out and slow background jobs
- **Severity:** P2
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-21 (prod CloudWatch, 18:19Z–21:49Z)
- **Symptoms & evidence:** AgentCore runtime logs show 739 `Gemini decision model 'gemini-decision-2' failed (TimeoutError: ); falling back to 'typesafe/jev-1.16'` warnings in 3.5 h, about 10 per `cross_paper_synthesis` run. `_create_decision_with_model` waits up to 10 s for Gemini before each fallback; those runs average 142 s.
- **Next steps / hypotheses:** Check whether any Gemini decision calls succeed in prod, then fix the cause (unverified: quota, latency or payload size) or skip Gemini for a cooldown after consecutive timeouts.

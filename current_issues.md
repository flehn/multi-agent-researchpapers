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

### ISS-20261221-agentcore-runtime-init-timeout — Batch worker `cross_paper_synthesis` fails with AgentCore 120s runtime initialization timeout
- **Severity:** P1
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-21 (observed in prod CloudWatch logs at `10:34:44Z`, `10:45:02Z`, `10:45:31Z`, `10:45:36Z`, `10:49:20Z`; commit `977dde0`, antigravity)
- **Symptoms & evidence:** `/aws/lambda/paper-qa-prod-batch-ingestion-worker` logs repeated errors in `backend/worker/ingestion_worker.py` (`_process_cross_paper_synthesis_record`, line 943): `botocore.errorfactory.RuntimeClientError: An error occurred (RuntimeClientError) when calling the InvokeAgentRuntime operation: Runtime initialization time exceeded. Please make sure that initialization completes in 120s.` (seen on `paper_id=97c2af611dd1`, `b8b146e4449e`, `b9003523cf92`, `cbebc34a3c6e`, `2c80b2976cbc`). Pre-existing before `b7fb3db`/`977dde0`.
- **Next steps / hypotheses:** Inspect `/aws/bedrock-agentcore/runtimes/paper_qa_prod_runtime-B4s3gS6aak-DEFAULT` startup logs around `10:32Z–10:50Z` and check `backend/agent/app/main.py` startup / lifespan work (unverified hypothesis: cold-start container boot, model/MCP initialization, or `/ping` readiness is exceeding AgentCore's 120s init limit under concurrent worker sessions). Check SQS DLQ depth for retried `cross_paper_synthesis` messages.


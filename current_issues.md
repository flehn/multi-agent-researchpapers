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
- **Update 2026-12-22:** Deployed (`ea7ced5`): `gemini-decision-2` is called through OpenRouter, where it works, so this cap no longer affects decisions. It still breaks the direct Gemini fallback of the fact extractor.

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
- **Status:** in progress
- **Area:** facts
- **Symptoms / evidence:** `_build_fallback_facts` (`backend/agent/app/agents/fact_extractor.py:975`) builds cards from a template when extraction fails or returns too few facts. It gives every `causal_experiment` or `meta_analysis` paper rating 4 and `proves_causation=true`. On 2026-12-22, 28 live cards from 8 papers matched the template text; 7 claim cause and effect. Example: `2dfc17be777548` is labelled a randomized trial, but its paper (PMC12484930) is a computational framework. All 28 are `verified`, because only `claim_text` is checked.
- **Next steps:** Do not publish template cards; retry extraction later. Re-extract the existing 28.
- **Update 2026-12-22:** Deployed (`ea7ced5`): a failed extraction now publishes nothing and leaves the paper open for backfill. The 28 stored template cards still need re-extraction.

### ISS-20261222-facts-too-dense — Fact cards assume prior knowledge of the topic

- **Severity:** P2
- **Status:** in progress
- **Area:** facts, feed, frontend
- **Symptoms / evidence:** Over 5,301 live facts on 2026-12-22: median claim 36 words, median 221 words of card text visible before any click, and 4,749 claims contain a term from the card's own glossary. No field introduces the topic (`framing` describes the study). The 20 newest facts came from 4 papers.
- **Next steps:** Add an everyday question, a short background and a plain finding above the exact claim, check the plain finding against the paper too, and limit cards per paper in a row.
- **Update 2026-12-22:** Deployed (`ea7ced5`): `fact_intro.py` writes a question, background and plain finding, and the decision model checks them against the paper (`fact_intro_check.py`). Final test on 29 unused papers with `google/gemini-4-neon` as judge: 119 of 135 published facts got an opening and 5 of the 119 were judged wrong. The limit on cards per paper in a row is not built.

### ISS-20261223-fact-openings-oversimplified — Fact card openings hide what was studied

- **Severity:** P2
- **Status:** in progress (new cards fixed on `main`; stored openings still need rewriting)
- **Area:** facts
- **Found:** 2026-12-23, owner feedback plus all 17 openings among 100 feed cards
- **Symptoms & evidence:** Openings call vision models, language models and agents "AI program" and rename terms: "shared learning part" for adapter (`7fbc9da67e4d43`), "seeking, offering and content signals" for query, key and value (`bdcec55972dc4c`), "sampled photo changes" for perturbation steps (`848933b831ba41`). The prompt asked for this ("left school at 16", no method names) and the check only flagged technical words, never the opposite.
- **Next steps:** New cards keep field terms and explains them for a reader with a bachelor's degree in another subject. Real run on 5 papers (3 AI, neuroscience, medicine; 24 facts, 0.25 USD): all 24 got an opening, none says "AI program". The new `oversimplified` check flags 16 of the 17 live openings and 1 of 24 new ones; the reworded `jargon` check flags none of the 17. Some AI openings still show a model size such as ViT-B/16. After the deploy, read the first new cards and `flag_counts` in the `FactIntros` trace. Stored openings are unchanged; an admin can refresh one paper at a time with "Extract facts again" in the Library.

### ISS-20261222-wrong-source-doi — Some facts link to a different paper

- **Severity:** P2
- **Status:** in progress
- **Area:** facts
- **Found:** 2026-12-22, read-only comparison of stored DOIs with OpenAlex titles
- **Symptoms & evidence:** 7 of 330 resolvable paper/DOI pairs (12 live facts) point to another paper, e.g. "Effective Harnesses for Long-Running Agents" has 10.48550/arxiv.2604.25850. `backend/agent/app/agents/fact_challenger.py:484-505` searches OpenAlex by title and takes the first hit without comparing titles. The same hit sets the retraction flag, so an unrelated retraction could be attached. The blueberry review (5 facts) may have another cause: not checked.
- **Next steps / hypotheses:** Require a title match before using the hit; clear the 7 wrong DOIs.
- **Update 2026-12-22:** Deployed (`ea7ced5`): a title search now needs a matching title, and a hit for another paper is ignored. The 7 stored DOIs still need clearing.

### ISS-20261222-fact-scope-and-design — Facts overstate scope and study design labels do not fit

- **Severity:** P2
- **Status:** in progress
- **Area:** facts
- **Found:** 2026-12-22, 424 facts from 101 papers checked against public full texts by two models
- **Symptoms & evidence:** Both models called 17 facts wrong (13 of them stored as `verified`); on review 15 hold up, mostly a result for one model, dataset or animal stated for all, e.g. `691357f3fe634b`, `ae30514089124f`, `2fba6ed687f64f`. Both also rejected the design label on 93 facts, often real-robot experiments labelled `benchmark_simulation` and mathematical proofs labelled `theoretical_review`. The sample is mostly AI papers.
- **Next steps / hypotheses:** Ask the verifier specifically about scope and conditions; add labels for real-world experiments and mathematical proofs.
- **Update 2026-12-22:** Deployed (`ea7ced5`): added the labels `real_world_experiment` and `mathematical_proof`. The extraction prompt now asks for the exact scope, and five narrow questions reject or hold back doubtful claims. In the 29-paper test the 3 rejected facts were judged wrong, and so were 5 of the 135 kept ones, mostly for scope. Stored facts are unchanged.

### ISS-20261222-chat-challenge-reviewer — Pending chat challenges have no reviewer yet
- **Severity:** P3
- **Status:** open (planned follow-up, owner asked for it to come later)
- **Area:** facts
- **Found:** 2026-12-22
- **Symptoms & evidence:** Challenge chats save justified challenges under `PK=FACT_CHAT_CHALLENGE#PENDING` in the sessions table (`paper_core/chat_challenges.py`), but nothing reads them yet, so facts are not updated.
- **Next steps / hypotheses:** Build an agent that reads `FactStore.list_pending_chat_challenges()`, checks each record's evidence again (always when `quote_verified` is false), compares the stored `fact_version`/`challenge_version` with the current fact, then updates the fact and moves the record out of the pending partition. Treat the record text as untrusted model output. Two records from the first live test have no `proposed_change` (`91513b8b4f4b49b85a064a7f`, `d980da435b072d72ae2b7026`); the second lists only ordinary limitations and should be rejected. Agents have no `DeleteItem` on this table.

### ISS-20261222-study-design-experiment-substring — "with experimental validation" is labelled as a randomized trial
- **Severity:** P2
- **Status:** in progress
- **Area:** facts
- **Found:** 2026-12-22 (all 4 facts of paper `a5dd43388d5d`)
- **Symptoms & evidence:** `_normalize_study_design` (`paper_core/models.py`) matches the substring `experiment` before `computational`/`theoretical`, so "Theoretical / computational framework with experimental validation" becomes `causal_experiment`. When both extraction LLMs fail (here OpenRouter 402 and Gemini 429), `_build_fallback_facts` turns that into "Randomized Trial", `proves_causation=true` and rating 4 ("Strong Evidence").
- **Next steps / hypotheses:** Require explicit trial wording before `causal_experiment`, and do not let fallback facts claim causation. Add a regression test with the string above. Then correct the 4 stored facts. Other affected papers were not counted.
- **Update 2026-12-22:** Deployed (`ea7ced5`): the string above now maps to `benchmark_simulation`, with a regression test. The 4 stored facts are unchanged.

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

### ISS-20261225-stored-similar-facts — Stored papers still show near-identical fact cards
- **Severity:** P2
- **Status:** open (new extractions are fixed by `fact_merge.py`; stored cards are unchanged)
- **Area:** facts
- **Found:** 2026-12-25 (owner feedback on paper `7e0621905113`)
- **Symptoms & evidence:** Among the 160 papers with the newest facts, 14 have cards that split one comparison by outcome. Among the newest 70, 28 show a card of their own next to a combined card that repeats it. Scored by the decision model; the pairs near the cutoffs were read by hand.
- **Next steps:** After the deploy, use "Extract facts again" on affected papers. For the whole library, pick papers with the checks in `fact_merge.py` and `fact_matching._repeats_card` first; re-extracting everything costs about 0.03 USD per paper.

### ISS-20261225-agent-build-cold — Building the agent takes 2-2.5 s in new sessions
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-25 (commit `df00036`)
- **Symptoms & evidence:** In two new sessions 1.9 s and 2.5 s passed between routing and the start of the paper-search process, inside `_build_agent_with_mcp`; with warm files 0.5 s. Python then needed 1.0-1.2 s to start that process (0.05 s warm). The process itself lists its tools within 3 ms.
- **Next steps / hypotheses:** Building the agent takes 0.02 s locally with local storage, but it loads at least 24 modules on first use, and in production it also restores the chat from DynamoDB. Log the time of each part first. Then prepare the slow part while the router runs. Not measured: whether questions answered from the library wait just as long.

### ISS-20261222-flaky-image-deadline-test — Image deadline test fails on a busy machine
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-22 (commit `f206743`)
- **Symptoms & evidence:** `test_image_agent.py::test_orchestrator_invoke_and_stream_extend_deadline_for_image_iterations` failed once with "Timed out after 0.2s" while three pytest processes ran in parallel. It passed 5 of 5 times alone, and in CI. One cause is fixed: a 0.5 s garbage collection inside the test (measured 2026-12-23), so it now runs without collection. A busy machine can still break the 0.25 s and 0.35 s deadlines.
- **Next steps / hypotheses:** Make the test use a controlled clock or a less tight deadline.

### ISS-20261222-claim-check-truncated — Claim check rejects correct facts from later pages

- **Severity:** P2
- **Status:** in progress
- **Area:** facts
- **Found:** 2026-12-22 (branch `claude/adoring-heisenberg-v13p01`)
- **Symptoms & evidence:** The extractor reads up to 80,000 characters, but the claim check got at most 40,000 (text) or 60,000 (PDF). On 12 papers it rejected 9 of 54 facts; a second model found none of the 9 wrong. With the full excerpt it rejected 1 of 55.
- **Next steps / hypotheses:** Fixed and deployed (`ea7ced5`) with a regression test. Facts already rejected in production were not rechecked. Checks across several papers still cut each paper at 40,000 characters.

### ISS-20261222-extraction-timeout — One paper never yields facts because extraction times out

- **Severity:** P3
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-22, local runs of the pipeline
- **Symptoms & evidence:** Paper `cc4233de8cd7` (42,457 characters) failed in 3 of 3 runs. OpenRouter answers with status 200 after 3 s, but no result arrives before the pipeline falls back to the direct Gemini API, which is over its spending cap. The run ended after 74 s.
- **Next steps / hypotheses:** Unverified: the model reasons past the 60 s limit. Log the timeout, then try a lower reasoning effort or a retry.

### ISS-20261222-extract-button-timeout — The feed's Extract button shows an error although extraction succeeds

- **Severity:** P3
- **Status:** open
- **Area:** bff, feed
- **Found:** 2026-12-22, production check after deploying `ea7ced5`
- **Symptoms & evidence:** `POST /api/feed/backfill` for one paper returned 504 after 61 s; CloudFront's origin read timeout is 60 s (`infra/stacks/edge_stack.py`). The agent finished after 71 s and saved all facts. Not checked: how often this happened before the deploy. The feedback loop took 6 s of this run.
- **Next steps / hypotheses:** Enqueue `extract_facts` through SQS and return at once.

### ISS-20261222-stored-combined-fact-repeats — The library still holds repeated and loosely combined facts from before the new checks
- **Severity:** P3
- **Status:** open
- **Area:** facts
- **Found:** 2026-12-22 (in a copy of the live facts)
- **Symptoms & evidence:** 85 groups of papers have more than one current combined fact, some nearly word for word ("Anchoring and availability bias are repeatedly among the most reported biases..." appears three times). New facts are checked (`backend/agent/app/agents/fact_matching.py`), stored ones are not. Two papers processed at the same moment can also still write the same combined fact, because neither sees the other's.
- **Next steps / hypotheses:** Run `find_repeats` and `find_loose_lists` over the stored combined facts and mark hits as superseded, after a backup and the owner's approval.

### ISS-20261223-superseded-deploy-lost — A replaced deploy run never ships its changes
- **Severity:** P2
- **Status:** open
- **Area:** infra
- **Found:** 2026-12-23 (run 51352817979 for `c845fcb` cancelled while waiting, replaced by run 51353283749 for `ed64161`)
- **Symptoms & evidence:** The newer run diffs only its own push (`github.event.before`), so it planned `agent=false` although `c845fcb` changed the agent and the worker. All runs looked fine, but both kept the old code. AGENTS.md §4 says the newer run contains the change; for the deploy plan that is not true.
- **Next steps / hypotheses:** In "Detect changed paths", diff against the commit of the last successful deploy on `main` instead of `github.event.before`. Until then, after a cancelled run check that the newer run's `Plan ->` line covers your paths.

### ISS-20261223-reference-papers-unlabelled — "My papers" still lists papers from the old automatic crawls
- **Severity:** P2
- **Status:** open (needs the owner: AWS permission). The crawl jobs start to expire on 2026-12-28 12:33 UTC, after which their papers can no longer be recognized.
- **Area:** infra
- **Found:** 2026-12-23 (commit `3356881`)
- **Symptoms & evidence:** `scripts/mark_reference_papers.py --apply` fails with `AccessDeniedException` on `dynamodb:PutItem` for `paper-qa-prod-agent-storage`; nothing was written. The dry run finds 825 of 1,134 papers to mark. Until then the test account sees 253 papers instead of 35, and older papers have no reference count.
- **Next steps / hypotheses:** Run the script with credentials that may write to that table: `--region eu-north-1 --bucket <paper bucket> --crawled-before 2026-12-23T09:59:04+00:00 --apply`. Use the version of `references.py` that splits "P. Bartlett, D. Foster" style lists, or the stored counts are too low.

### ISS-20261223-llm-budget-low — The AI budget shared by production and development is almost used up
- **Severity:** P1
- **Status:** open (needs the owner: OpenRouter workspace budget)
- **Area:** agent
- **Found:** 2026-12-23 (commit `39f70a8`, capacity analysis)
- **Symptoms & evidence:** `GET /api/v1/key` showed 9.92 USD of the 150 USD workspace budget left until 2027-01-01. When it runs out, chat fails closed for everyone, as on 2026-12-22 (CHG-20261222-204525-2320db). Rough use: 0.005 USD per longer chat answer with the default model (from trace tokens and list prices, decision models not included) and 0.03 USD per paper for facts (`frontend/src/lib/myPapers.ts`).
- **Next steps / hypotheses:** Owner raises the budget and gives development its own workspace. Add a warning before the budget is empty.

### ISS-20261223-no-user-limits — Signed-in users have no limit on chats or uploads
- **Severity:** P2
- **Status:** open
- **Area:** bff
- **Found:** 2026-12-23 (commit `39f70a8`, capacity analysis)
- **Symptoms & evidence:** `unauthenticated_rate_limit_middleware` (`backend/bff-rs/src/routes/mod.rs`) only counts requests without a valid token, and per Lambda instance. `WAF_AUTHENTICATED_RATE_LIMIT` is only displayed: `enable_waf` is false and the web ACL exists only in the ECS setup. Reference crawls are admin-only since 2026-12-23, but reading-list uploads (up to 500 papers) are open to everyone. One account can use up the AI budget and the worker slots.
- **Next steps / hypotheses:** Add per-user counters in DynamoDB (atomic update with TTL) for asks and uploads, with limits in config.

### ISS-20261223-feed-full-read — Feed and library read whole DynamoDB partitions, which limits concurrent users
- **Severity:** P2
- **Status:** open
- **Area:** feed, bff
- **Found:** 2026-12-23 (commit `39f70a8`, measured with `ReturnConsumedCapacity`)
- **Symptoms & evidence:** `list_all_facts` reads all 6,533 facts under `FACT#GLOBAL`: 3,317 read units in 27 pages, per Lambda instance and about once a minute while in use. DynamoDB allows about 3,000 per second per partition. `list_all_papers_meta` reads 1,136 papers (248 units, not cached) on every `/papers` and `/workspace` request. Estimate, not load tested: throttling from about 50 busy instances, earlier in a sudden rush. No throttling seen yet; the peak was 18 concurrent BFF executions. The cost grows with every fact.
- **Next steps / hypotheses:** Write one prepared, compressed feed snapshot (for example to S3) when facts change and let instances load that; cache paper metadata the same way.

### ISS-20261223-chat-burst — A burst of new chats would fail instead of waiting
- **Severity:** P2
- **Status:** open
- **Area:** bff, infra
- **Found:** 2026-12-23 (commit `39f70a8`, from code and AWS default quotas, not load tested)
- **Symptoms & evidence:** AgentCore starts 25 new sessions per second per account by default. `invoke_stream_channel` (`backend/bff-rs/src/agentcore.rs`) has only the SDK's default retries and then sends an error. Each chat also holds one BFF Lambda for the whole answer (mean 24 s over 53 production asks), sharing the account's concurrency (owner reports 1,000) with the feed and the workers. 1,000 chats at once would therefore mostly fail and block other requests.
- **Next steps / hypotheses:** Retry throttled starts with jitter for about 60 s and show a waiting status. Confirm the real quotas, then request increases. Consider reserved concurrency for the worker. Load test in `dev` with 50, 200 and 500 users.

### ISS-20261223-signup-email-limit — Only about 50 people can register per day
- **Severity:** P2
- **Status:** open (needs the owner: a verified Amazon SES sender)
- **Area:** infra
- **Found:** 2026-12-23 (commit `39f70a8`, from code and AWS documentation)
- **Symptoms & evidence:** `infra/stacks/auth_stack.py` sets no email sender, so Cognito uses its built-in one, limited to 50 emails per day per account (not adjustable). Verification and password reset emails share it. The live pool setting was not checked.
- **Next steps / hypotheses:** Verify a domain in SES, leave the SES sandbox, and set `email=UserPoolEmail.with_ses(...)`. Check with `cdk diff` that the user pool is updated and not replaced.

### ISS-20261225-pubmed-parse-errors — PubMed searches sometimes fail with an XML error
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-25 (chat traces from 2026-12-21 to 12-25)
- **Symptoms & evidence:** 5 of 18 `paper_search_search_pubmed` calls failed with "not well-formed (invalid token)", at line 1 column 0 or line 34 column 194. Five parallel searches from a development machine all worked.
- **Next steps / hypotheses:** Line 1 column 0 fits a rate-limit reply that is not XML (NCBI allows 3 requests per second without a key); not confirmed. A free NCBI API key would raise the limit, if the server supports one.

### ISS-20261225-security-model-rate-limit — Safety checks hit the provider's rate limit
- **Severity:** P3
- **Status:** open
- **Area:** agent
- **Found:** 2026-12-25 (AgentCore log, commit `d4944b5`)
- **Symptoms & evidence:** `perplexity/guardian-1-decider` answered HTTP 429 in 26 checks between 11:00 and 13:00 UTC, mostly during live tests with many parallel tool calls, and 4 times on 2026-12-21 and 12-22. Each check then ran on the fallback `typesafe/jev-1.16`, so nothing went unchecked. If the fallback fails as well, the gate blocks the question.
- **Next steps / hypotheses:** Every tool result is screened with its own call. Screen the results of one step in a single call, or limit parallel checks.

### ISS-20261229-open-access-reported-paywalled — Open-access Elsevier papers are not downloaded and are called paywalled
- **Severity:** P2
- **Status:** open (part needs the owner: Elsevier API key entitlement)
- **Area:** agent, rag
- **Found:** 2026-12-29 (commit `f16615e`, prod traces `91361c236ed3`, `1b839a1ff011`, `09d39ee085be`, `f7aa3616573a`, `dd4cd17a9725`)
- **Symptoms & evidence:** Screenshots of 2026-12-29 were identified correctly, but 4 papers were not saved. Two are open access per OpenAlex and Crossref: `10.1016/j.jht.2025.12.015` (CC BY-NC-ND) and `10.1016/j.msksp.2026.103659` (CC BY). The Elsevier API returns 403 `AUTHENTICATION_ERROR` for every article tried since the key was added, and the journal PDF links return 403 with `cf-mitigated: challenge` (Cloudflare bot check). `search_open_access_pdf` (`paper_core/parser.py`) drops OpenAlex locations without `pdf_url`, so the open repository copy of the second paper (hdl.handle.net/11250/5567061, published PDF listed as an open file) was never offered. `_classify_uncommitted_outcome` (`orchestrator.py`) returns `paywalled` whenever the agent's text contains "paywall", "subscribe" or "access".
- **Related:** Without a DOI, `lookup_open_access_pdf` returned only unrelated arXiv papers for `10.1027/1614-0001.29.1.35`, and the download agent then guessed DOIs; one guess (`10.1016/j.paid.2005.07.012`) belongs to another paper. This did not change the outcome, because that paper is closed access.
- **Next steps / hypotheses:** Owner asks Elsevier API Support to enable Article Retrieval for the key. Return open landing pages as candidates and resolve their PDF; pass OpenAlex `is_oa` and license through and report "open access, but the publisher blocked the download" with the link; look up the DOI by title (Crossref) before downloading and drop arXiv hits whose title does not match.

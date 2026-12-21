# Code audit — multi-agent-researchpapers (2026-12-21)

Scope: the whole repository at `784088e` (origin/main): Python backend (agent, shared `paper_core`,
worker), Python BFF, Rust BFF, CDK infra, CI/CD, React frontend, evals.
Size: ~97k lines of Python/TS plus ~15k lines of Rust.

How the audit was done: read the architecture, infra wiring and hot paths; ran `ruff`, the full
`pytest` suite, all four eval gates, `npm run build`, `vulture` (Python dead code) and `knip`
(TypeScript dead exports). Every finding below cites the file it comes from. Nothing was checked
against the live AWS account (no AWS credentials in the audit environment).

## Fix status (branch `audit/code-audit-2026-12-21`)

All fixes are commits on the audit branch, on top of `784088e`. Nothing has been merged to `main`
or deployed yet. Each was checked with ruff, pytest, the infra stack tests, all four eval gates,
`cargo clippy -D warnings` + `cargo test`, and `npm run build` + `npm test`.

| Finding | Status | Commit(s) |
|---|---|---|
| H1 three APIs | **Fixed.** Python BFF, its ECS/ALB/WAF path and the paper_core modules only it used were deleted. Rust ownership tests were added for jobs. | `1df2ac5` |
| H2 public Function URL | **Fixed, rolls out in report mode.** CDK generates the origin secret in Secrets Manager and CloudFront sends it as `X-Origin-Verify`. The BFF logs mismatches while `origin_verify_mode=report` (the default). Switch to `-c origin_verify_mode=enforce` after one deploy shows no mismatches. Cost is about $0.40/month. | `bf41c74` |
| H3 fail-open auth | **Fixed.** The BFF returns 401 when no Cognito pool is configured, unless `ALLOW_INSECURE_DEV_AUTH=true`. | `5f01db3` |
| H4 god modules / duplicated paths | **Not done, deferred.** See the H4 note below. | — |
| M1 single-partition GSIs | **Fixed for traces.** Writes spread over 4 GSI shards and reads merge newest-first, in both Python and Rust. Older items under the legacy `TRACES` key are still read. The other GSIs are not sharded yet. | `6611409` |
| M2 per-instance rate limits | **Documented only**, as the owner decided (no WAF, for cost). Notes are in AGENTS.md and on `SlidingWindowRateLimiter`. | `6cf7198` |
| M3 `_run_sync` | **Fixed.** It now raises instead of blocking a running loop. Six tests that called the sync wrappers from async code now use the async API. | `8388af7` |
| M4 config drift | **Fixed.** Deploy context moved into `cdk.json`, and the OpenRouter model ID was restored to its canonical form. | `7a49781`, `96f4321` |
| M5 docs drift | **Fixed** in AGENTS.md and the README. | `6cf7198`, `1df2ac5` |
| M6 frontend | **Partly fixed.** AdminPanel is lazy-loaded (main chunk 1,041 kB → 743 kB). A CSP ships as *Report-Only* through a custom CloudFront headers policy. Vitest runs in CI. **Not done:** ESLint, a router, and moving the refresh token out of `localStorage` (that needs a BFF cookie design). Make the CSP enforcing once production shows no reports. | `6f14a35`, `ec0c884`, `2110ab1` |
| M7 test gaps | **Fixed.** The flaky worker assertion was replaced with a deterministic test, and the `paper_core/auth.py` case went away with H1. | `08809f9` |
| L1 action pinning | **Fixed.** All actions are pinned to commit SHAs. | `9dc3209` |
| L2 `UV_NATIVE_TLS` | **No change needed.** The variable is set only in the audit container, not in the repo or CI. | — |
| L3 formatting | **Deliberately not done.** A mass reformat would conflict with every parallel agent. | — |
| L4 JWT error echo | **Fixed.** Clients get a generic message and the detail is logged. | `5f01db3` |
| L5 `sqs_only` | **Fixed.** The unused parameter was removed. | `f770a1b` |
| Dead code | **Mostly removed** (see below). | `c3d079e`, `1df2ac5`, `9099ffd` |

### H4 note: why the stream/non-stream merge was not done here
`invoke` cannot simply drain `invoke_stream` without behaviour changes:
- `invoke` **re-raises** on failure. `invoke_stream` yields an `error` event, and the `/invocations`
  handler maps the two to different HTTP results.
- `invoke` returns typed objects (`TraceEntry`, `PaperMetadata`). The `done` event carries
  serialized dicts.
- The router-rejection early return and the `stop_reason` mapping differ.

This is a roughly 1,250-line rewrite of the hottest file in the repo, and the part that matters
most is how it behaves against live AgentCore, which the eval gates don't fully cover. It should
be its own focused change, verified in production as AGENTS.md §4.1 requires. The steps:
1. Extract the shared preparation code (routing, prompt build, sandbox/MCP selection) into one
   helper that both methods call.
2. Then make `invoke` drain the stream, converting `error` events back into exceptions.
3. Only after that, split `orchestrator.py`.

## Baseline health (before the fixes)

| Check | Result |
|---|---|
| `ruff check` | clean |
| `pytest` (181 tests) | green; 1 intermittent failure seen once in 8 full runs (see M7) |
| Eval gates (retrieval, latency p95 < 100 ms, decisions, agent) | all pass |
| `npm run build` (tsc strict) | passes; single 1.04 MB JS chunk (293 kB gzip) |
| Rust BFF | not built here; CI runs `clippy -D warnings` and `cargo test` |

The codebase has solid foundations: strict TS, ruff, eval gates in CI, OIDC deploy role (no
long-lived AWS keys), RS256/JWKS verification with issuer + client checks, constant-time secret
comparison, a bounded SQS retry policy (`max_receive_count=3`) and a consistent timeout chain
(worker read 240 s < Lambda 300 s < SQS visibility 360 s). The main problems are **duplication of
whole subsystems**, **very large modules**, and a few **fail-open defaults** in edge security.

---

## Critical / High

### H1. Three parallel HTTP API implementations; only one is deployed
- **Rust BFF** `backend/bff-rs/` (~15k lines) — what prod runs (`bff_compute_mode: "lambda"` in
  `infra/cdk.json`, built from `bff-rs/Dockerfile` in `infra/stacks/edge_stack.py:371`).
- **Python BFF** `backend/bff/app/` (`main.py` alone is 3.3k lines) — only used when
  `bff_compute_mode == "ecs"`, which no environment sets.
- **Agent runtime REST routes** `backend/agent/app/main.py` — 37 routes (`/papers`, `/feed`,
  `/chats`, `/traces`, `/interests`, …). AgentCore only forwards `/invocations` and `/ping`, so in
  AWS these are unreachable; locally they are what `make run-frontend` talks to (`vite.config.ts`
  proxies to `:8080`).

Impact: every feature is implemented two or three times (e.g. commit `659b699` adds fact sharing to
`bff-rs/src/fact_share.rs` (1.2k lines) **and** `bff/app/main.py` **and** `paper_core/fact_share.py`).
Behaviour drifts. Local development never exercises the production auth/ownership layer.
`backend/tests/test_bff_api.py` (1.3k lines) tests the Python BFF that isn't deployed, while the
deployed Rust BFF has ~11 tests.

Recommendation: pick one BFF. Since prod runs Rust, either
(a) delete `backend/bff/` and the ECS code path in `edge_stack.py`, port the ownership/"other user"
tests from `test_bff_api.py` to `bff-rs/tests/`, and run `bff-rs` locally (`cargo run`) in front
of the agent; or
(b) go back to the Python BFF on Lambda and delete `bff-rs`.
Either way, strip the agent's REST routes down to `/ping`, `/invocations`, `/invocations/stream`
and let local dev go through the BFF. This is the biggest maintainability win available.

### H2. Lambda Function URL is public and the origin secret is optional
`edge_stack.py:427` creates the BFF Function URL with `FunctionUrlAuthType.NONE` and outputs the
URL. `verify_origin_secret` returns `Ok` when the secret is empty (`bff-rs/src/auth.rs:263`), and
the deploy workflow never passes `-c origin_verify_secret=…`. Anyone who learns the URL can skip
CloudFront (and any future WAF / edge rate limit) and call the API directly. JWT checks still apply,
so this is a bypass of edge controls, not of authentication.

When the secret *is* set, it travels as a plain CDK context value into the CloudFormation template
and Lambda env (`edge_stack.py:319`), which conflicts with AGENTS.md §7 (secrets only via Secrets
Manager).

Recommendation: use CloudFront Origin Access Control for Lambda Function URLs (`AWS_IAM` auth type).
Note that with OAC, POST/PUT bodies need the `x-amz-content-sha256` header from the client, so test
uploads and SSE. Otherwise, make the origin secret mandatory in prod (fail startup if missing) and
source it from Secrets Manager.

### H3. Authentication fails open when the Cognito pool ID is missing
Both auth layers accept **unsigned** JWTs when `COGNITO_USER_POOL_ID` is empty:
`bff-rs/src/auth.rs:155` (`decode_unverified_jwt_claims`) and `paper_core/auth.py:115`
(`jwt.decode(..., verify_signature=False)`). The Python path even falls back to
`user_id="anonymous"` for any token. Today CDK always sets the pool ID, but one bad env/config
change turns this into full impersonation (forge any `sub`). This breaks the "fail closed for
security" rule in AGENTS.md §6.

Recommendation: allow the unverified path only when `ENVIRONMENT` is `local`/`test` **and** an
explicit `ALLOW_INSECURE_DEV_AUTH=true` is set; otherwise refuse to start.

### H4. God modules and duplicated streaming / non-streaming paths
- `agents/orchestrator.py`: 6.9k lines, 90 functions in one class. `invoke_stream` is 792 lines and
  `invoke` is 465 lines (lines 5491 and 6065). Same for `ingest_upload`/`ingest_upload_stream`
  (350/540) and `ingest_link_stream` (552).
- Also large: `dynamodb_store.py` 2.9k, `feed.py` 2.3k, `fact_extractor.py` 2.4k,
  `decisions.py` 2.1k, `frontend/src/lib/api.ts` 3.2k, `App.tsx` 2.7k.

AGENTS.md itself warns that stream and non-stream paths must stay in parity; two 500–800-line
copies make that a manual and error-prone job, and these files are the merge-conflict hot spots for
the parallel agents.

Recommendation: implement each non-streaming method as "drain the stream and return the final
event", so only one code path exists. Then split `orchestrator.py` by responsibility (Q&A
pipeline, ingestion pipeline, context/memory, trace recording) into modules under
`agents/`. Split `api.ts` per domain (`papers.ts`, `feed.ts`, `traces.ts` …), re-exported from
`api.ts` so imports don't change.

---

## Medium

### M1. Scalability: single-partition GSIs
Several item types write a constant GSI partition key: `GSI1PK = "TRACES"` (`traces.py:354`, written
on every request), `"PAPERS"` (`store.py:319`), `"BATCHJOBS"` (`batch_jobs.py:564`),
`"USER_DIR"`/`"ADMIN_*"` (`admins.py`). A DynamoDB partition tops out around 1,000 WCU / 3,000 RCU,
so traces become the first throughput ceiling under load. Fine at today's scale; plan for it now.
Fix: shard the key (`TRACES#<0..N>` and fan out reads) or key by user (`TRACES#<user_id>`), which
also makes per-user trace listing a direct query.

### M2. Per-instance in-memory rate limiting on Lambda
`SlidingWindowRateLimiter` (`bff-rs/src/auth.rs:303`) keeps counters in process memory. On Lambda
each concurrent execution environment has its own counters and they reset on cold starts, so the
effective limit grows with concurrency. WAF is off (`enable_waf: false`). Use WAF rate-based rules
on the CloudFront distribution, or a DynamoDB/ElastiCache counter, if the limit matters.

### M3. `_run_sync` blocks the event loop
`dynamodb_store.py:175`: when called inside a running loop it starts a thread, runs a *new* event
loop there and blocks the caller with `.result()`. Any sync store method called from async code
stalls the whole server for that I/O and creates a fresh loop (and aioboto3 clients) per call.
There are 12 such wrappers. Fix: make callers use the `a*` methods. Keep the sync wrappers only
for scripts, or delete them (several were already unused, see "Dead code").

### M4. Configuration drift and hardcoded values
- Model ID differs between `infra/cdk.json:28` (`meta/muse-ember-1.1`) and the deploy workflow
  (`ci-cd.yml:370`, `meta/muse-ember-1.1:free`). The workflow overrides 29 context values
  inline. Keep them in one place (a `cdk.json` per-environment block or `cdk.context.<env>.json`).
- `cdk.json` sets `"environment": "dev"`, but resource names and secret names say `prod`.
- `enable_alb` actually means "enable the edge BFF" (`config.py:103`); with Lambda mode no ALB is
  created. The workflow input text says "Deploy ALB + WAF + ECS Fargate BFF". Rename to
  `enable_edge_bff` (config key only, not construct IDs).
- The Qdrant cluster URL and CloudFront domain are committed in `cdk.json`. Not secrets, but they
  are environment data and belong in per-env config.

### M5. Documentation contradicts the deployed architecture
AGENTS.md still describes an ECS Fargate BFF (log group `/aws/ecs/paper-qa-prod-bff`), an OpenSearch
domain as the top cost driver, and "Min 2 tasks in prod". The code deploys a Lambda Rust BFF and
Qdrant Cloud, and `infra/tests/test_stacks.py` even asserts there is no OpenSearch domain and no NAT gateway. Agents that follow AGENTS.md §4.2 will tail a log
group that gets no traffic. Update the log-group table and the cost table.

### M6. Frontend: no tests, no linter, no code splitting, no router
- No test runner or ESLint in `frontend/package.json`. 25+ components and 3.2k-line `api.ts` are
  covered only by `tsc`.
- One 1.04 MB bundle: heavy admin/observability pages (`ObservabilityDashboard`, `RagEvalsPage`,
  `ArchitecturePage`, `AgentLoopVisualizer`, `ExecutionStoryView`, ~9k lines) load for every user.
  Use `React.lazy` per page.
- Routing is hand-rolled in `App.tsx` (39 `useState`s, 32 effects/history touches).
- Refresh token stored in `localStorage` (`lib/auth.ts:68`) and the CloudFront policy is the managed
  `SECURITY_HEADERS` one, which has **no Content-Security-Policy** (`edge_stack.py:920`). Any XSS
  could steal a long-lived refresh token. Add a strict CSP; consider keeping the refresh token
  in memory only or in an HttpOnly cookie through the BFF.

### M7. Test-suite gaps
- The deployed Rust BFF has ~11 tests; the "other user" ownership tests required by AGENTS.md §8
  exist only for the undeployed Python BFF (see H1).
- `test_batch_and_crawler.py::test_worker_scalable_atomic_dedup_budget_release_and_catalog_precheck`
  failed once in 8 full-suite runs and never in isolation, so it is likely order- or timing-dependent.
- 114 bare `except Exception:` blocks in `backend/`, 12 of them `pass`. Most are justified "fail
  open for side effects" cases, but e.g. `paper_core/auth.py:123` swallows errors on an auth
  path. Log at least at DEBUG and narrow the exception type where you can.

---

## Low

- **L1** GitHub Actions are pinned by tag (`@v4`), not commit SHA. Pin third-party actions
  (`dtolnay/rust-toolchain@stable`, `Swatinem/rust-cache`, `astral-sh/setup-uv`) to SHAs.
- **L2** `uv` warns that `UV_NATIVE_TLS` is deprecated; switch to `UV_SYSTEM_CERTS`.
- **L3** 73 Python files aren't `ruff format`-clean. Don't mass-reformat (hot-file conflicts);
  either adopt `ruff format` in a one-off coordinated commit or leave formatting out of CI.
- **L4** The Rust JWT error message echoes the library error to the client
  (`auth.rs:194`, `Invalid or expired JWT: {e}`). Return a generic message and log the detail.
- **L5** `orchestrator.py:932` parameter `sqs_only` is accepted and passed by a caller but never
  read. Either implement it or remove it from both sides.

---

## Dead code

### Removed in this audit (commit `c3d079e`, branch `audit/code-audit-2026-12-21`)
These had no references anywhere in backend, tests, evals or frontend (checked with vulture plus a
repo-wide grep). ruff, pytest and all eval gates pass after removal.

`decisions._choice_values`, `decisions.MAX_PAPERS_FOR_SELECTION`,
`fact_extractor._call_llm_for_fact_candidates`, `AgentSystemFactory._make_memory_sinks`,
`orchestrator.MAX_RETURNED_VISUALS`, `mcp.DEFAULT_PAPER_SEARCH_ALLOWED_TOOLS`,
`parser.extract_pdf_visual_assets` (superseded by `extract_pdf_visual_assets_and_blocks`),
`DynamoDBPaperStore.search_memory_with_trace`, `DynamoDBPaperStore.analyze_bm25_query`,
`RagEvalSearchStore.list_search_traces`, `AwsPaperStore.get_object_bytes`.

Also removed later on this branch:
- The Python BFF, `_build_alb_layer` and the BFF-only `paper_core` modules (`1df2ac5`).
- The frontend helpers `uploadPaper`, `triggerPaperReferenceCrawl`, `listRagEvalSearches`,
  `challengeFeedFact`, `getInterests` and `updateInterest`, plus the `ChallengeFactResponse`
  type (`9099ffd`).

### Still open
- `PaperStore.update_analysis` (abstract + implementations): only the async `aupdate_analysis`
  is called in runtime code. Removing it touches every store backend, so it should be a separate
  change.
- Sync variants that only tests call (`drain_background_tasks`, `start_prefetch_search`,
  `build_memory_manager`, `list_rag_searches`, `list_due_fact_watches`). Moving those tests to
  the async API first would let these go.
- `startCognitoLogout` (`frontend/src/lib/auth.ts`) is unused. The app logs out by clearing the
  local session only, so the Cognito session is never ended. Before deleting the helper, the owner
  should decide whether logout should end the Cognito session; if so, wire the helper up instead.
- `formatCognitoTimestamp` and `NEMOTRON_SUPER_VL_MODEL_ID` are used inside their own modules.
  Only their `export` is unused, so they stay.
- The "BFF ECS" timeline label still appears in Rust, Python and the frontend. It is a display
  string inside trace data, and renaming it would split old traces from new ones, so it was left
  as is.

---

## Suggested order of work

1. H3 (auth fail-closed) and H2 (origin protection): small, security-relevant.
2. M5 (fix AGENTS.md log group and cost tables) so other agents observe the right resources.
3. H1 (choose one BFF, remove the others): largest cleanup; do it as a sequence of commits.
4. H4 (stream/non-stream unification, then orchestrator split).
5. M1–M3 scalability items before traffic grows; M6/M7 alongside feature work.

## Limits of this audit
- No AWS access: CloudWatch logs, Cost Explorer, the DynamoDB agent changelog and the live site
  weren't checked.
- The Rust BFF was read for auth, rate-limit and origin logic only, not line by line, and wasn't
  compiled here.
- Dead-code detection is static: code reached only via `getattr`/string dispatch could be missed;
  every removal above was grep-verified.

# Paper Q&A System

Combines **AWS Bedrock AgentCore Infrastructure** (`aws-agent-infrastructure-`) with the **Strands Multi-Agent architecture** (`multi-agent-setup`) into a production system for ingesting research papers (PDFs, images/posters, or URLs), surfacing verified plain-English research facts for each paper, and answering questions with extracted figures, causal & study-rigor ratings, Qdrant Cloud hybrid RAG inspection, and full end-to-end observability.

---

## Architecture

```mermaid
flowchart TB
    subgraph Edge["Client, Auth & Serverless Edge Layer"]
        UI["React SPA (CloudFront + CF Function SPA Rewrite + S3 OAC)\nHome · My library · Chat · Stealth Admin Console (Admins Only)"]
        Cognito["Amazon Cognito\nOAuth 2.0 PKCE · Self-Signup · admin Group\nAuto-Logout on Token Expiry"]
        FnUrl["Lambda Function URL\nHTTPS · RESPONSE_STREAM · Zero Idle Cost"]
        BFF["Serverless Edge BFF (Rust/Axum · AWS Lambda ARM64, 512 MiB · LWA)\nRS256 JWKS Auth · Admin Role Guards · SSE Streaming\nPresigned S3 URLs · Ownership Guards"]
    end

    subgraph Compute["Amazon Bedrock AgentCore Runtime (ARM64, PUBLIC · 180s Idle) & Async Workers"]
        Runtime["Strands VLM Main Agent (paper_agent)\nAgentSkills · search_papers · read_paper · save_paper\npresent_answer · LocalStagingWorkspace · notebook · python_repl"]
        SQS["Amazon SQS (IngestionQueue + DLQ)\nAsync Batch Ingestion · Reference Crawl · Async Fact Extraction"]
        Worker["Batch Ingestion Worker (AWS Lambda Python 3.12)\nDedup · Bounded Crawl Dispatch · extract_facts · StopRuntimeSession"]
        KeepAlive["Qdrant Keep-Alive (EventBridge rate 3 days -> Lambda)\nPrevents Qdrant Cloud Free Tier 7-day suspension"]
    end

    subgraph Data["Storage & Hybrid Retrieval"]
        SearchEngine["Qdrant Cloud (INT8 HNSW Dense + IDF Sparse, 2048-d)\nNative Metadata Pre-Filtering & RRF Fusion"]
        AgentDDB["AgentStorageTable (strands-dynamodb-storage)\nDynamoDBStorage (pk/sk: papers, facts, figures, sessions)"]
        S3["Amazon S3 (PapersBucket)\nDirect Presigned Uploads (staging/)\n+ Auto Offload (>380 KB)"]
        TracesDDB["SessionsTable (Amazon DynamoDB)\nExecution Traces (GSI1 + TTL), Crawl Jobs & Admin Roles"]
        ChangelogDDB["AgentChangelogTable (Amazon DynamoDB)\nPermanent Coding-Agent Changelog & Resolved-Issue History (GSI1/GSI2)"]
    end

    subgraph Models["Model & Embedding APIs"]
        VLM["OpenRouter / Gemini 4 Neon\nor Amazon Bedrock Claude"]
        Decision["gemini-decision-2\nIngestion Gatekeeper · Query Router\nIn-Loop Safety Guard · Claim Verifier"]
        Embed["Embeddings (2048-d)\nnvidia/nemotron-3.5-embed-1b (OpenRouter)"]
    end

    UI <-->|"PKCE Sign-in / Sign-up / Logout"| Cognito
    UI -->|"/api/* (HTTPS Bearer JWT + SSE)"| FnUrl --> BFF
    UI -.->|"Direct PUT (presigned URL)"| S3
    BFF -->|"Verify RS256 JWKS"| Cognito
    BFF -->|"InvokeAgentRuntime (IAM SigV4)\nask / ingest_staged / ingest_link / extract_facts"| Runtime
    BFF -->|"Hybrid Search (HTTPS API Key)"| SearchEngine
    BFF -->|"Direct reads: papers, feed, visuals, rag_evals"| AgentDDB
    BFF -->|"Presigned upload URLs"| S3
    BFF -->|"Traces, Jobs & CloudWatch Logs (BFF + AgentCore + Worker)"| TracesDDB
    BFF -->|"Enqueue batch / crawl jobs"| SQS

    Runtime -->|"Hybrid Search & Indexing (HTTPS API Key)"| SearchEngine
    Runtime -->|"Full PDF / image read & session state"| AgentDDB
    Runtime -->|"Enqueue async extract_facts"| SQS
    SQS --> Worker -->|"InvokeAgentRuntime + StopRuntimeSession (IAM SigV4)"| Runtime
    KeepAlive -->|"POST /points/count (every 3 days)"| SearchEngine
    AgentDDB -->|"Offload >380 KB"| S3
    Runtime -->|"Write execution traces"| TracesDDB

    Runtime --> VLM
    Runtime --> Decision
    Runtime --> Embed
    BFF -.->|"Interactive rag_evals search"| Embed
```

> **Configurable toggles** (in `infra/cdk.json` / `infra/config.py`):
> - **Serverless Edge BFF** (`bff_compute_mode=lambda` by default, Rust/Axum 512 MiB ARM64 Docker Lambda + AWS Lambda Web Adapter + Function URL `RESPONSE_STREAM` behind CloudFront, `nat_gateways=0`, `agentcore_network_mode=PUBLIC`, 180s AgentCore idle timeout); set `-c bff_compute_mode=ecs -c enable_waf=true -c nat_gateways=1` to run the always-on ECS Fargate + ALB + WAFv2 edge tier instead.
> - **Hybrid search engine** (`search_engine_backend=qdrant` by default) using Qdrant Cloud (`INT8` HNSW dense + IDF sparse hybrid search, `on_disk_payload=true`, API key via AWS Secrets Manager, plus an EventBridge `rate(3 days)` keep-alive Lambda outside VPC); set `-c search_engine_backend=dynamodb` for local dev without an external search engine.
> - **Async SQS ingestion & fact extraction** (`enable_async_ingestion=true`, `ASYNC_FACT_EXTRACTION=true`) with DLQ, immediate `StopRuntimeSession` cleanup, and bounded reference crawling (`crawl_max_depth=1`, `crawl_max_papers=200`, `crawl_max_refs_per_paper=200`, `crawl_max_active_jobs=2`).
> - **Isolated Python REPL sandbox** (`SANDBOX_BACKEND=agentcore|docker|ssh`) using AgentCore Code Interpreter, Docker, or SSH.

---

## How It Works

1. **Auth, Serverless Edge & Direct Uploads**:
   - The React SPA is served via CloudFront + S3 OAC with a **CloudFront Function (`VIEWER_REQUEST`)** attached strictly to the default S3 SPA behavior so extensionless deep links (`/feed`, `/chat`, `/papers`, `/admin`) rewrite to `/index.html` while `/api/*` HTTP 401/403/404 responses pass through untouched.
   - Authentication uses **Amazon Cognito OAuth 2.0 Authorization Code + PKCE** (with self-signup, optional TOTP MFA, Cognito `admin` group, and automatic logout on token expiry).
   - The **Serverless Edge BFF** (`backend/bff-rs/`, Rust/Axum ARM64 container on AWS Lambda, 512 MiB, 15-minute timeout, AWS Lambda Web Adapter in `RESPONSE_STREAM` mode behind CloudFront `/api/*`) cryptographically verifies Cognito RS256 JWTs via JWKS, enforces per-user ownership checks on jobs and deletions, gates internal ops endpoints strictly to admins (returning HTTP 404 to non-admins), issues presigned S3 upload URLs (`POST /api/papers/upload-url`), streams SSE chunks with keepalives, and invokes `PUBLIC` AgentCore Runtime over IAM SigV4 with sub-second cold starts and zero idle compute cost.
   - **Follow-up messages while the agent works**: `POST /api/invocations/follow-up` sends an `add_follow_up` action to the same AgentCore session. `FollowUpHook` (`backend/agent/app/loop/follow_ups.py`) screens each message and adds it before the next model call. A message that arrives after the last model call is sent by the UI as the next question.

2. **Unified Multimodal Paper Ingestion, Async Fact Extraction & Bounded Discovery**:
   - Every URL, direct upload, or S3 staged upload is screened by **`gemini-decision-2`** (ingestion gatekeeper, called through OpenRouter) and evaluated by the multimodal VLM agent.
   - `save_paper(...)` extracts overlapping text chunks and embedded PDF figures/pages via PyMuPDF, persists documents, visuals, and raw bytes via **`strands-dynamodb-storage` (`DynamoDBStorage` with automatic S3 offload >380 KB)**, indexes dense + sparse chunks into **Qdrant Cloud** (or local DynamoDB semantic fallback in dev), and stages temporary full-text files via a lightweight, self-cleaning `LocalStagingWorkspace` (no `StrandsStash` dependency).
   - Post-ingest **verified fact extraction** runs asynchronously via SQS (`task_type="extract_facts"` -> `BatchIngestionWorker` -> AgentCore `extract_facts`), keeping upload latency fast while populating the curated Feed with verbatim-grounded findings and cross-paper synthesis. Admins can queue a new extraction that overwrites a paper's facts with **Extract facts again** in the Library (`POST /api/admin/papers/{paper_id}/reextract-facts`).
   - A paper gets 1 to 5 facts, each about a different question. The decision model compares the new facts of a paper with each other, and facts about the same comparison (for example lean mass, fat mass and body water after the same diet) are merged into one card (`fact_merge.py`).
   - Before saving, the decision model checks each fact (claim, study type, causation label, evidence rating, limits, method). Facts with an objection go back to the writer once, with the objections, and a new version is kept only if a second check finds fewer problems (`fact_repair.py`). Facts that combine several papers go through the same loop, which also asks for each paper whether the claim reports something from it.
   - Combined facts start from a search over the facts and passages of all other papers (`fact_matching.py`). The decision model scores whether each hit addresses the same question as a new fact, and every new fact gets its best matches in turn. A written fact is dropped if it is a loose list of results, repeats an existing one, contradicts one of its papers, or counts a paper that only cites the other as a second study. Papers the claim reports nothing from are taken off the card and out of its texts; if that is the new paper, the fact is dropped. Older versions, single facts it fully includes, and facts of the new paper that it repeats are marked as superseded.
   - A justified **"Challenge Fact in Chat"** is saved by `submit_fact_challenge` as a pending record (`PK=FACT_CHAT_CHALLENGE#PENDING` in the sessions table) with its evidence. The shared fact stays unchanged; a future reviewer agent can read the records with `FactStore.list_pending_chat_challenges()`.
   - Adding a paper does not pull in its references (`AUTO_CRAWL_REFERENCES=false`). An admin starts **reference discovery** for a paper and picks how many papers to add. It runs through the same SQS worker with strict per-user active job caps (`CRAWL_MAX_ACTIVE_JOBS=2`) and bounded fan-out (`depth=1`, `max_papers=200`, `max_refs=200`) plus cancellation support.

3. **Hybrid Qdrant Retrieval & Q&A**:
   - **Hybrid retrieval** (`SEARCH_ENGINE_BACKEND=qdrant`, `RETRIEVAL_MODE=hybrid`): queries embed via **`nvidia/nemotron-3.5-embed-1b`** (with 10-minute LRU cache) and tokenize locally into blake2b hashed sparse vectors, then execute parallel IDF-weighted sparse search and 2048-d INT8 HNSW cosine search (with float32 rescoring) over `paper_chunks` in Qdrant Cloud with native metadata pre-filtering and Reciprocal Rank Fusion (RRF, k=60).
   - **Direct reading, routing & verification**: `gemini-decision-2` routes each query (`metadata_only`, `single_paper_low_thinking`, `deep_multimodal_high_thinking`, or `web_research`). The agent discovers papers via `search_papers`, reads full PDFs/images via `read_paper`, keeps notes (`notebook`), and returns structured plain-English answer cards (`present_answer`) backed by post-answer **`gemini-decision-2` claim verification**.

4. **Frontend Views**:
   - **Consumer Workspace**: **Home** with a paper search and the five newest papers with their facts (closed until opened); a public, shareable page for each paper (`/paper/{id}`) with its AI summary and facts; **My library** with the papers a user added, their facts, and saved facts; **Chat** with streaming answers, page-accurate citation links, and figure gallery; **Papers** library with sorting, filtering, and direct PDF/parsed-text page navigation.
   - **Admin Console (Visible Only to Admins)**: Invisible to standard users and guests. Consolidates **Agent Loops** (interactive per-agent Strands loop visualizer with iteration stepper, context size trajectory, `ctx` & memory options, model I/O, and tool execution/storage lineage), **Observability**, **RAG Evals**, **Architecture**, **Message Queues** (live SQS + DLQ metrics, SNS/EventBridge/Streams audit, timeout invariants, and event schemas), and **Users & Access** (promote/demote admins with immediate Role Store + Cognito sync).

---

## One copy of each paper

A save first claims the paper's file hash, DOI, arXiv ID and link (`paper_core/paper_claims.py`, `pk=papers/claims` in the storage table), so that two downloads at once store it once. Two copies that exist anyway can be merged by an admin with `POST /api/admin/papers/{id}/merge/{extra_id}`. The worker hands it to the agent (`app/agents/paper_merge.py`), which moves owners, projects, My library entries and combined facts to the first paper and deletes the extra copy with its own facts. The old id then leads to the kept paper (`alias/<id>` in the catalog).

## My library and projects

"My library" (formerly "My papers", still at `/my-papers` too) is each user's private selection from the shared library. Its search covers the user's own papers or the whole library, and adding or removing a paper there never changes the library itself.

A project groups papers of My library on one subject, such as an agent harness or sauna, with their facts and the chats about them. A question in a project's chat searches only its papers unless the user switches to the whole library. Each project is one item in the sessions table (`PK=USER#<id>`, `SK=PROJECT#<id>`) with its paper and chat ids as string sets. The API is `/api/projects` (`backend/bff-rs/src/routes/projects.rs`). Limits: 100 projects per user, 200 papers and 500 chats per project. A paper added to a project also joins My library, and a paper removed from My library leaves every project.

My library always shows a chat beside the list and the opened paper (`frontend/src/components/LibraryChat.tsx`). It asks about the open project, or about the whole library when no project is open, and "Ask about this paper" narrows it to that paper. A project's chat stays with that project: opening another project shows an empty chat, and the earlier one is listed on the project page and on the Chat page.

## Public papers

These calls need no sign-in and return only public study details and facts, never uploader ids or the paper's text:

- `GET /api/public/papers/recent?limit=5`: the papers added last that have verified facts.
- `GET /api/public/papers/search?q=`: keyword search. Signed-in users get the hybrid search (`/api/papers/search`), which costs an embedding call per request.
- `GET /api/public/papers/{id}`: summary and facts of one paper.
- `/paper/{id}` and `/api/public/papers/{id}/og-image.png`: shared page with link preview, cached at the edge like `/facts/{id}`. Only the Rust BFF builds the preview.

## Feed topics and ordering

The app uses `GET /api/feed` for the saved facts in My library; the start page uses the public paper calls above.


`GET /api/feed` returns facts by publication year, newest first, then by when they were added, with descending fact ID breaking ties. The year is the newest one in the fact's citations, capped at the current year; facts without a year come last. This applies to search, saved items, and every topic. Each paper appears once, with its best matching fact and a link that opens its other facts; the saved list shows every saved fact. Interest matches still annotate cards. Cards show both the study's year and the date the finding was added.

Omit `category` for All, or use `health` (medicine, nutrition, psychology), `ai`, `neuroscience`, or `others` (remaining themes). Each card gets one category from its existing visual theme, inferred from topics, title and claim when needed. No backfill is required. Category filtering happens before pagination and combines with the existing `topic`, `theme`, `q` and `saved_only` filters. Start a new cursor when changing filters.

## Quick Start

```bash
cp .env.example .env
make install
make frontend-install
make check
make frontend-build
npm --prefix frontend test

# Terminal 1: AgentCore + Paper API on http://localhost:8080
make run-agent

# Terminal 2: React SPA on http://localhost:5173
make run-frontend
```

## Evaluations & Benchmarks

`make check` runs linting (`ruff`), unit/integration tests (`pytest`), and the full offline evaluation suite (see [evals/README.md](evals/README.md)):

```bash
make eval-retrieval   # Hybrid Qdrant dense + sparse RRF quality gate
make bench-latency    # 10k-chunk sparse lookup p95 latency benchmark (<100 ms)
make eval-decisions   # gemini-decision-2 gatekeeper & router evals
make eval-agent       # End-to-end Strands Main Agent (paper_agent) golden cases
```

## Deploy to AWS

Static deployment settings live in `infra/cdk.json`. The deployment workflow overrides
`environment`, `bedrock_model_id`, `enable_frontend`, and `enable_alb` for each run.

```bash
cd infra && npx aws-cdk bootstrap && npx aws-cdk deploy --all
```

### Upgrading figures of stored papers

Figures are cropped once, at ingestion. After improving extraction, bump
`PDF_VISUAL_EXTRACTION_VERSION` in `paper_core/parser.py`, deploy, then upgrade stored PDFs with AWS
credentials that can invoke the agent runtime (`AgentRuntimeArn` stack output). Only visuals change:
text chunks and verified facts stay indexed, and unchanged visuals are not embedded again.

```bash
uv run python scripts/backfill_pdf_visuals.py --runtime-arn "$ARN"                         # count only
uv run python scripts/backfill_pdf_visuals.py --runtime-arn "$ARN" --apply --max-papers 5  # trial
uv run python scripts/backfill_pdf_visuals.py --runtime-arn "$ARN" --apply                 # all, resumable
```

### CloudFront rollout

When the frontend uses a Lambda API without an explicit origin secret, CDK creates a
Secrets Manager secret. CloudFront sends its value in `X-Origin-Verify`. Lambda reads it
at startup and fails to start if the configured secret is unavailable. Existing explicit
secrets keep their enforcement behavior.

The generated secret starts in `report` mode. Requests with missing or mismatched
headers still reach the API. Check the BFF logs for `X-Origin-Verify` warnings while
testing both `/api/*` and `/facts/*` through CloudFront. Once legitimate requests pass,
set `origin_verify_mode` to `enforce` in the CDK context and redeploy the edge stack.
Use `report` to roll back enforcement. Coordinate secret rotation with a CloudFront
origin update and a Lambda restart because both cache the resolved value.

The SPA and shared fact pages also send a report-only Content Security Policy.
Check the browser console for violations during sign-in, uploads, chat and sharing.

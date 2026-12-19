# Paper Q&A System

Combines **AWS Bedrock AgentCore Infrastructure** (`aws-agent-infrastructure-`) with the **Strands Multi-Agent architecture** (`multi-agent-setup`) into a production system for ingesting research papers (PDFs, images/posters, or URLs), surfacing verified plain-English research facts in a curated Feed, and answering questions with extracted figures, causal & study-rigor ratings, hybrid OpenSearch RAG inspection, and full end-to-end observability.

---

## Architecture

```mermaid
flowchart TB
    subgraph Edge["Client, Auth & Edge Layer"]
        UI["React SPA (CloudFront + CF Function SPA Rewrite + S3 OAC)\nFeed · Chat · Papers · Stealth Admin Console (Admins Only)"]
        Cognito["Amazon Cognito\nOAuth 2.0 PKCE · Self-Signup · admin Group\nAuto-Logout on Token Expiry"]
        WAF["AWS WAFv2 + ALB"]
        BFF["Edge BFF (ECS Fargate ARM64, 512 CPU / 2048 MiB, HA min=2 in prod)\nRS256 JWKS Auth · Admin Role Guards · SSE Keepalives\nPresigned S3 URLs · Ownership Guards"]
    end

    subgraph Compute["Amazon Bedrock AgentCore Runtime (ARM64, In-VPC) & Async Workers"]
        Runtime["Strands VLM Main Agent (paper_agent)\nAgentSkills · search_papers · read_paper · save_paper\npresent_answer · LocalStagingWorkspace · notebook · python_repl"]
        SQS["Amazon SQS (IngestionQueue + DLQ)\nAsync Batch Ingestion · Reference Crawl · Async Fact Extraction"]
        Worker["Batch Ingestion Worker (AWS Lambda Python 3.12)\nDedup · Bounded Crawl Dispatch · extract_facts"]
    end

    subgraph Data["Storage & Hybrid Retrieval (In-VPC)"]
        OpenSearch["Amazon OpenSearch Service 2.17 (In-VPC, SigV4)\nSub-100ms Hybrid BM25 + HNSW k-NN (2048-d)\nSG restricted to AgentCore + BFF (TCP 443)"]
        AgentDDB["AgentStorageTable (strands-dynamodb-storage)\nDynamoDBStorage (pk/sk: papers, chunks, facts,\nfigures, sessions) + Fallback Vector Index"]
        S3["Amazon S3 (PapersBucket)\nDirect Presigned Uploads (staging/)\n+ Auto Offload (>380 KB)"]
        TracesDDB["SessionsTable (Amazon DynamoDB)\nExecution Traces (GSI1 + TTL), Crawl Jobs & Admin Roles"]
    end

    subgraph Models["Model, Embedding & Reranking APIs"]
        VLM["OpenRouter / Gemini 4 Neon\nor Amazon Bedrock Claude"]
        Decision["gemini-decision-2\nIngestion Gatekeeper · Query Router\nIn-Loop Safety Guard · Claim Verifier"]
        Embed["Embeddings (2048-d)\nnvidia/nemotron-3.5-embed-1b (OpenRouter)"]
        Rerank["Two-Stage Reranker Chain\nPrimary: Amazon Bedrock Cohere Rerank v3.5\nFallback: Gemma / Gemini Embedding (google/gemini-embedding-2)"]
    end

    UI <-->|"PKCE Sign-in / Sign-up / Logout"| Cognito
    UI -->|"/api/* (Bearer JWT + SSE)"| WAF --> BFF
    UI -.->|"Direct PUT (presigned URL)"| S3
    BFF -->|"Verify RS256 JWKS"| Cognito
    BFF -->|"InvokeAgentRuntime (IAM SigV4)\nask / ingest_staged / ingest_link / extract_facts"| Runtime
    BFF -->|"Hybrid Search (SigV4 HTTPS)"| OpenSearch
    BFF -->|"Direct reads: papers, feed, visuals, rag_evals"| AgentDDB
    BFF -->|"Presigned upload URLs"| S3
    BFF -->|"Traces, Jobs & CloudWatch Logs (BFF + AgentCore + Worker)"| TracesDDB
    BFF -->|"Enqueue batch / crawl jobs"| SQS

    Runtime -->|"Hybrid Search & Indexing (SigV4 HTTPS)"| OpenSearch
    Runtime -->|"Full PDF / image read & session state"| AgentDDB
    Runtime -->|"Enqueue async extract_facts"| SQS
    SQS --> Worker -->|"InvokeAgentRuntime (IAM SigV4)"| Runtime
    AgentDDB -->|"Offload >380 KB"| S3
    Runtime -->|"Write execution traces"| TracesDDB

    Runtime --> VLM
    Runtime --> Decision
    Runtime --> Embed
    Runtime --> Rerank
    BFF -.->|"Interactive rag_evals search"| Embed
    BFF -.->|"Interactive rag_evals rerank"| Rerank
```

> **Configurable toggles** (in `infra/cdk.json` / `infra/config.py`):
> - **In-VPC Amazon OpenSearch Service** (`search_engine_backend=opensearch`, `enable_opensearch=true` by default) for sub-100ms hybrid BM25 + HNSW k-NN retrieval; set `-c search_engine_backend=dynamodb` to run without OpenSearch.
> - **Async SQS ingestion & fact extraction** (`enable_async_ingestion=true`, `ASYNC_FACT_EXTRACTION=true`) with DLQ and bounded reference crawling (`crawl_max_depth=1`, `crawl_max_papers=200`, `crawl_max_refs_per_paper=200`, `crawl_max_active_jobs=2`).
> - **Isolated Python REPL sandbox** (`SANDBOX_BACKEND=agentcore|docker|ssh`) using AgentCore Code Interpreter, Docker, or SSH.

---

## How It Works

1. **Auth, Edge & Direct Uploads**:
   - The React SPA is served via CloudFront + S3 OAC with a **CloudFront Function (`VIEWER_REQUEST`)** attached strictly to the default S3 SPA behavior so extensionless deep links (`/feed`, `/chat`, `/papers`, `/admin`) rewrite to `/index.html` while `/api/*` HTTP 401/403/404 responses pass through untouched.
   - Authentication uses **Amazon Cognito OAuth 2.0 Authorization Code + PKCE** (with self-signup, optional TOTP MFA, Cognito `admin` group, and automatic logout on token expiry).
   - The **Edge BFF** (ECS Fargate ARM64, 512 CPU / 2048 MiB, min 2 tasks in prod behind CloudFront + WAFv2 + ALB) cryptographically verifies Cognito RS256 JWTs via JWKS, enforces per-user ownership checks on jobs and deletions, gates internal ops endpoints strictly to admins (returning HTTP 404 to non-admins), issues presigned S3 upload URLs (`POST /api/papers/upload-url`), emits SSE keepalives, and invokes AgentCore Runtime over IAM SigV4.

2. **Unified Multimodal Paper Ingestion, Async Fact Extraction & Bounded Discovery**:
   - Every URL, direct upload, or S3 staged upload is screened by **`gemini-decision-2`** (ingestion gatekeeper) and evaluated by the multimodal VLM agent.
   - `save_paper(...)` extracts overlapping text chunks and embedded PDF figures/pages via PyMuPDF, persists documents, visuals, and raw bytes via **`strands-dynamodb-storage` (`DynamoDBStorage` with automatic S3 offload >380 KB)**, indexes dense + lexical chunks into **Amazon OpenSearch Service** (reusing existing vectors or skipping reference-only dense embeddings), and stages temporary full-text files via a lightweight, self-cleaning `LocalStagingWorkspace` (no `StrandsStash` dependency).
   - Post-ingest **verified fact extraction** runs asynchronously via SQS (`task_type="extract_facts"` -> `BatchIngestionWorker` -> AgentCore `extract_facts`), keeping upload latency fast while populating the curated Feed with verbatim-grounded findings and cross-paper synthesis.
   - Optional post-upload **reference discovery** runs through the same SQS worker with strict per-user active job caps (`CRAWL_MAX_ACTIVE_JOBS=2`) and bounded fan-out (`depth=1`, `max_papers=200`, `max_refs=200`) plus cancellation support.

3. **Hybrid OpenSearch Retrieval, Cohere + Gemma/Gemini Reranking & Q&A**:
   - **Hybrid retrieval** (`SEARCH_ENGINE_BACKEND=opensearch`, `RETRIEVAL_MODE=hybrid`): queries run parallel BM25 keyword search and 2048-d HNSW cosine k-NN search over `paper_chunks` in Amazon OpenSearch Service (with SigV4 auth and metadata pre-filtering), or fall back cleanly to the slimmed DynamoDB-native hybrid engine for local development.
   - **Two-stage reranking chain**: fused candidates are re-scored by **Amazon Bedrock Cohere Rerank v3.5 (`cohere.rerank-v3-5:0`)** (auto-mapping unsupported regions like `eu-north-1` to `eu-central-1`, 2000 ms budget, pre-boost skip margin `0.12`). If Bedrock Rerank is unavailable or throttled, `ChainedReranker` transparently falls back to **`EmbeddingReranker`** using **`google/gemini-embedding-2`** (or `google/embeddinggemma-300m`).
   - **Direct reading, routing & verification**: `gemini-decision-2` routes each query (`metadata_only`, `single_paper_low_thinking`, `deep_multimodal_high_thinking`, or `web_research`). The agent discovers papers via `search_papers`, reads full PDFs/images via `read_paper`, keeps notes (`notebook`), and returns structured plain-English answer cards (`present_answer`) backed by post-answer **`gemini-decision-2` claim verification**.

4. **Frontend Views**:
   - **Consumer Workspace**: Curated **Feed** with cursor pagination, figure thumbnails, and verbatim-verified findings; **Chat** with streaming answers, page-accurate citation links, and figure gallery; **Papers** library with sorting, filtering, and direct PDF/parsed-text page navigation.
   - **Admin Console (Visible Only to Admins)**: Invisible to standard users and guests. Consolidates **Agent Loops** (interactive per-agent Strands loop visualizer with iteration stepper, context size trajectory, `ctx` & memory options, model I/O, and tool execution/storage lineage), **Observability**, **RAG Evals**, **Architecture**, **Message Queues** (live SQS + DLQ metrics, SNS/EventBridge/Streams audit, timeout invariants, and event schemas), and **Users & Access** (promote/demote admins with immediate Role Store + Cognito sync).

---

## Quick Start

```bash
cp .env.example .env
make install
make frontend-install
make check
make frontend-build

# Terminal 1: AgentCore + Paper API on http://localhost:8080
make run-agent

# Terminal 2: React SPA on http://localhost:5173
make run-frontend
```

## Evaluations & Benchmarks

`make check` runs linting (`ruff`), unit/integration tests (`pytest`), and the full offline evaluation suite (see [evals/README.md](evals/README.md)):

```bash
make eval-retrieval   # Hybrid BM25 + vector + reranker quality gate
make bench-latency    # 10k-chunk p95 latency benchmark (<100 ms)
make eval-decisions   # gemini-decision-2 gatekeeper & router evals
make eval-agent       # End-to-end Strands Main Agent (paper_agent) golden cases
```

## Deploy to AWS

```bash
cd infra && npx aws-cdk bootstrap && npx aws-cdk deploy --all
```

To backfill existing DynamoDB paper chunks/vectors into a newly provisioned OpenSearch domain without re-embedding:

```bash
uv run python scripts/backfill_opensearch.py --dry-run
uv run python scripts/backfill_opensearch.py
```

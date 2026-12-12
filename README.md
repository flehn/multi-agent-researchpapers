# Paper Q&A System

Combines **AWS Bedrock AgentCore Infrastructure** (`aws-agent-infrastructure-`) with the **Strands Multi-Agent architecture** (`multi-agent-setup`) into a production system for ingesting research papers (PDFs, images/posters, or URLs) and answering questions with plain-English explanations, extracted figures, causal & study-rigor ratings, hybrid RAG inspection, and full execution observability.

---

## Architecture

```mermaid
flowchart TB
    subgraph Edge["Client, Auth & Edge Layer"]
        UI["React SPA (CloudFront + S3 OAC)\nWorkspace · rag_evals · Observability"]
        Cognito["Amazon Cognito\nOAuth 2.0 PKCE · Self-Signup\nAuto-Logout on Token Expiry"]
        WAF["AWS WAFv2 + ALB"]
        BFF["Edge BFF (ECS Fargate ARM64)\nRS256 JWKS Auth · SSE Streaming\nPresigned S3 URLs · Direct Reads"]
    end

    subgraph Compute["Amazon Bedrock AgentCore Runtime (ARM64)"]
        Runtime["Strands VLM Paper Agent (paper_agent)\nAgentSkills · search_papers · read_paper\nsave_paper · present_answer · GoogleSearch\nweb_fetch · notebook · optional python_repl"]
    end

    subgraph Data["Storage & Hybrid Retrieval"]
        AgentDDB["AgentStorageTable (strands-dynamodb-storage)\nDynamoDBStorage (pk/sk: papers, chunks,\nfigures, BM25 lexical index, sessions)\n+ DynamoDBMemoryStore (2048-d COSINE Vector Index)"]
        S3["Amazon S3 (PapersBucket)\nDirect Presigned Uploads (staging/)\n+ Auto Offload (>380 KB)"]
        TracesDDB["SessionsTable (Amazon DynamoDB)\nExecution Traces (GSI1 + TTL)"]
    end

    subgraph Models["Model & Embedding APIs"]
        VLM["Gemini 4 Neon (default)\nor Amazon Bedrock Claude"]
        Decision["gemini-decision-1\nIngestion Gatekeeper\nQuery Router · Claim Verifier"]
        Embed["OpenRouter API (or Bedrock / NIM / SageMaker)\ngoogle/gemini-embedding-2 (2048-d Multimodal)\nnvidia/nemotron-3.5-rerank-8b:free (Reranker)"]
    end

    UI <-->|"PKCE Sign-in / Sign-up / Logout"| Cognito
    UI -->|"/api/* (Bearer JWT + SSE)"| WAF --> BFF
    UI -.->|"Direct PUT (presigned URL)"| S3
    BFF -->|"Verify RS256 JWKS"| Cognito
    BFF -->|"InvokeAgentRuntime (IAM SigV4)\nask / ingest_staged / ingest_link"| Runtime
    BFF -->|"Direct reads: papers, visuals, traces, rag_evals"| AgentDDB
    BFF -->|"Presigned upload URLs"| S3
    BFF -->|"Read execution traces"| TracesDDB

    Runtime -->|"Hybrid Search (BM25 + SearchVectors)\n+ MemoryManager injection"| AgentDDB
    Runtime -->|"Full PDF / image read & session state"| AgentDDB
    AgentDDB -->|"Offload >380 KB"| S3
    Runtime -->|"Write execution traces"| TracesDDB

    Runtime --> VLM
    Runtime --> Decision
    AgentDDB --> Embed
    BFF -.->|"Interactive rag_evals search"| Embed
```

> **Optional scaling extensions** (configurable in `infra/cdk.json` / `infra/config.py`):
> - **In-VPC hybrid search engine** (`SEARCH_ENGINE_BACKEND=qdrant|opensearch`) for 100k+ document collections alongside the default DynamoDB-native hybrid engine.
> - **Async SQS ingestion** (`enable_async_ingestion=true`, `POST /api/papers/ingest-async` with DLQ).
> - **Isolated Python REPL sandbox** (`SANDBOX_BACKEND=agentcore|docker|ssh`) using AgentCore Code Interpreter, Docker, or SSH.

---

## How It Works

1. **Auth, Edge & Direct Uploads**:
   - The React SPA authenticates via **Amazon Cognito OAuth 2.0 Authorization Code + PKCE** (with self-signup, optional TOTP MFA, and automatic logout when an access token expires—proactively via JWT `exp` timer / tab-focus check and reactively on HTTP `401`).
   - The **Edge BFF** (ECS Fargate behind CloudFront + WAFv2 + ALB) cryptographically verifies Cognito RS256 JWTs against the User Pool JWKS endpoint, issues presigned S3 upload URLs (`POST /api/papers/upload-url`) so large PDFs/images bypass ALB/WAF body limits, streams live SSE progress for both ingestion and chat, and invokes AgentCore Runtime over IAM SigV4.

2. **Unified Multimodal Paper Ingestion (`paper_agent`)**:
   - Every URL (`POST /api/papers/link/stream`), direct upload (`POST /api/papers/upload/stream`), or S3 staged upload (`POST /api/papers/ingest-staged/stream`) is screened by **`gemini-decision-1`** (ingestion gatekeeper) and evaluated directly by the multimodal VLM agent.
   - `save_paper(...)` extracts text chunks and embedded PDF figures/pages via PyMuPDF, persists metadata, parsed documents, visuals, and raw PDF/image bytes via **`strands-dynamodb-storage` (`DynamoDBStorage` with automatic S3 offload >380 KB)**, and indexes searchable paper profiles, overlapping text chunks, and multimodal figure embeddings into **`DynamoDBMemoryStore`** using **`google/gemini-embedding-2`** via OpenRouter (2048-dim COSINE vector index, with automatic text-only fallback on multimodal 503 errors).

3. **Hybrid Retrieval, Query Refinement & Q&A**:
   - The agent has no `list_papers` tool and receives no full catalog dump from the router. It discovers relevant papers strictly through **`DynamoDBMemoryStore`** (`search_papers` + Strands `MemoryManager` injection) over DynamoDB's native `SearchVectors` index (or optional Qdrant/OpenSearch).
   - **Hybrid retrieval** (`RETRIEVAL_MODE=hybrid`, default): every query runs **BM25 keyword search** and **`google/gemini-embedding-2` vector search** in parallel over the same passages. Results are unioned, deduplicated by storage key, fused with Reciprocal Rank Fusion (RRF), and re-scored by a second-stage reranker (**`nvidia/nemotron-3.5-rerank-8b:free`** via OpenRouter, or Amazon Bedrock Rerank; falls back to RRF if disabled/unavailable). BM25 passages live in `AgentStorageTable` (`papers/catalog/lexical/`), cached in-process and invalidated across AgentCore and BFF via a version marker. Set `RETRIEVAL_MODE=vector` to disable BM25.
   - **Agent-driven query refinement**: initial papers are pre-selected automatically via `MemoryManager`. If the agent needs better coverage, it calls **`search_papers(query, mode, max_results, exclude_paper_ids, reason)`** (`hybrid`, `semantic`, or `keyword`), reporting `new_paper_ids`, `previous_queries`, and `searches_remaining`, skipping repeat queries, enforcing UI paper scope, and capping at `MAX_PAPER_SEARCHES_PER_TURN` (default 6).
   - **No tool-name conflicts**: `MemoryManager`'s built-in `search_memory` tool is disabled so `search_papers` is the single search tool, and [`assert_unique_tool_names`](backend/agent/app/agents/tool_names.py) runs on every agent build to fail fast on duplicates.
   - **Direct reading, routing & verification**: `gemini-decision-1` routes each query (`metadata_only`, `single_paper_low_thinking`, `deep_multimodal_high_thinking`, or `web_research`). The agent reads full PDFs/images via `read_paper(paper_id)`, optionally searches the web (`GoogleSearch` / `web_fetch`), keeps notes (`notebook`), and returns structured plain-English answer cards (`present_answer`) with visual figures, causal/rigor ratings, and post-answer **`gemini-decision-1` multimodal claim verification**.

4. **Frontend Views**:
   - **Workspace**: Paper library with search and PDF/image viewer, live streaming upload/link ingestion, multimodal chat with image attachments, extracted figure gallery, and structured plain-English answers with study-rigor ratings.
   - **`rag_evals`**: Live DynamoDB/chunk/BM25 index inspector and interactive hybrid search debugger (`/api/rag-evals/*`).
   - **Observability**: Execution traces (system prompt, activated `AgentSkills`, model thinking steps, `gemini-decision-1` routing & claim-verification steps, tool calls), runtime config, and client API call log.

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
make eval-decisions   # gemini-decision-1 gatekeeper & router evals
make eval-agent       # End-to-end Strands paper_agent golden cases
```

## Deploy to AWS

```bash
cd infra && npx aws-cdk bootstrap && npx aws-cdk deploy --all
```

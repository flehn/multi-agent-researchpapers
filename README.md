# Paper Q&A System

Combines **AWS Bedrock AgentCore Infrastructure** (`aws-agent-infrastructure-`) with the **Strands Multi-Agent architecture** (`multi-agent-setup`) into a minimal, functional system for ingesting research papers (file upload or any URL) and asking questions about them via direct agentic reading.

---

## Architecture

```mermaid
flowchart LR
    UI["React SPA\n(Upload / Link / Paper Q&A)"] -->|"/api/*"| BFF["Edge BFF (ECS Fargate)\nCognito Auth"]
    BFF -->|"InvokeAgentRuntime\n(ingest_link / ingest_upload / ask)"| Runtime["Bedrock AgentCore Runtime\nStrands VLM Paper Agent"]
    Runtime -->|"Semantic Discovery ONLY\n(search_papers + MemoryManager)"| Mem["strands-dynamodb-storage\nDynamoDBMemoryStore\n(2048-d COSINE Vector Index)"]
    Runtime -->|"Full PDF/Doc Read ONLY\n(read_paper)"| Store["strands-dynamodb-storage\nDynamoDBStorage (pk/sk)\n+ Auto S3 Offload (>380 KB)"]
    Mem -->|"Nemotron-3.5-Embed-1B + Rerank-8B"| Embed["OpenRouter API\n(or NIM / vLLM / SageMaker)"]
    Store -->|"Offload >380 KB"| S3["Amazon S3 (PapersBucket)"]
    Runtime -->|"Sessions"| Store
    Runtime -->|"Traces"| TracesDDB["Amazon DynamoDB\nTraces Table"]
    Runtime --> VLM["Gemini 4 Neon / Bedrock VLM"]
```

---

## How It Works

1. **Unified Paper Ingestion (`paper_agent`)**:
   - Every link (`POST /papers/link`), uploaded file (`POST /papers/upload`), or S3 staged upload is screened by `gemini-decision-1` and evaluated directly by the multimodal VLM agent.
   - For valid papers, `save_paper(...)` persists metadata, parsed documents, and raw PDF/image bytes via **`strands-dynamodb-storage` (`DynamoDBStorage` with automatic S3 offload >380 KB)** AND indexes searchable paper profiles (plus text chunks and multimodal image embeddings) into **`DynamoDBMemoryStore`** using **`nvidia/nemotron-3.5-embed-1b:free`** via OpenRouter (2048-dim COSINE vector index).

2. **Paper Retrieval & Q&A (EXCLUSIVELY via `strands-dynamodb-storage`)**:
   - The agent has no `list_papers` tool and receives no catalog dump from Decision 1.
   - It discovers relevant papers strictly through **`DynamoDBMemoryStore`** (`search_papers` + Strands `MemoryManager` injection) over DynamoDB's native `SearchVectors` vector index, optionally re-scored by a second-stage reranker (**`nvidia/nemotron-3.5-rerank-8b:free`** via OpenRouter, or Amazon Bedrock Rerank).
   - **Hybrid retrieval** (`RETRIEVAL_MODE=hybrid`, default): every query runs **BM25 keyword search** and **Nemotron vector search** (DynamoDB `SearchVectors`) in parallel over the same passages. Results are unioned, deduplicated by storage key, ordered by Reciprocal Rank Fusion, and then the **reranker merges** the combined pool into the final top-k. If the reranker is disabled or unavailable, the RRF order is used. BM25 passages are persisted in the same `DynamoDBStorage` table (`papers/catalog/lexical/`), cached in-process, and invalidated across the AgentCore runtime and BFF through a version marker; papers indexed before hybrid search are backfilled automatically. Set `RETRIEVAL_MODE=vector` to disable BM25. Tune pool sizes with `BM25_CANDIDATES` and `RERANKER_CANDIDATES`.
   - **Agent-driven query refinement**: the initial papers are pre-selected automatically (Strands `MemoryManager` injection runs the hybrid pipeline on the user's question). If the agent is not satisfied, it calls **`search_papers(query, mode, max_results, exclude_paper_ids, reason)`** to rerun retrieval with a rewritten query, a different mode (`hybrid`, `semantic`, or `keyword` for exact gene/drug/acronym names), or with already-seen papers excluded. The tool reports `new_paper_ids`, `previous_queries`, and `searches_remaining`, skips identical repeat queries, always enforces the UI paper scope, and is capped by `MAX_PAPER_SEARCHES_PER_TURN` (default 6).
   - **No tool-name conflicts**: the `MemoryManager` built-in `search_memory` tool is disabled so `search_papers` is the single search tool, and our tools never use names owned by Strands Stash (`search`, `status`, `save_note`). `assert_unique_tool_names` ([tool_names.py](backend/agent/app/agents/tool_names.py)) runs on every agent build and fails fast on any duplicate.
   - It opens full raw PDFs, images, or text strictly through **`DynamoDBStorage.read`** (`read_paper(paper_id)`), returning structured UI cards (`present_answer`), rigor ratings, and execution traces.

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

Deploy to AWS:
```bash
cd infra && npx aws-cdk bootstrap && npx aws-cdk deploy --all
```

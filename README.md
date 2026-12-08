# Paper Q&A System

Combines **AWS Bedrock AgentCore Infrastructure** (`aws-agent-infrastructure-`) with the **Strands Multi-Agent architecture** (`multi-agent-setup`) into a minimal, functional system for ingesting research papers (file upload or any URL) and asking questions about them via direct agentic reading.

---

## Architecture

```mermaid
flowchart LR
    UI["React SPA\n(Upload / Link / Paper Q&A)"] -->|"/api/*"| BFF["Edge BFF (ECS Fargate)\nCognito Auth"]
    BFF -->|"InvokeAgentRuntime\n(ingest_link / ingest_upload / ask)"| Runtime["Bedrock AgentCore Runtime\nStrands Multi-Agent FastAPI"]
    Runtime -->|"First Touchpoint (VLM)"| Ingest["ingestion_agent\ninspect_webpage / lookup_open_access_pdf\ndownload_and_preview_paper -> save_paper"]
    Runtime -->|"Q&A"| Reader["Main Orchestrator -> paper_reader_agent\nlist_papers / get_paper_overview\ngrep_paper / read_paper_pages"]
    Ingest -->|"Valid paper only"| S3["Amazon S3 (PapersBucket)\nRaw PDFs + Parsed Documents"]
    Ingest -->|"META + Analysis"| DDB["Amazon DynamoDB\nPaper Catalog + Sessions"]
    Reader --> S3
    Reader --> DDB
    Runtime --> Bedrock["Amazon Bedrock\nClaude VLM"]
```

---

## How It Works

1. **Unified Paper Ingestion (`ingestion_agent`)**:
   - Every link (`POST /papers/link`) or uploaded file (`POST /papers/upload`) goes directly to a single multimodal VLM agent (`ingestion_agent`).
   - For links, the agent inspects the webpage, checks legitimate open-access sources (OpenAlex / arXiv) if paywalled, and downloads/previews the PDF (or HTML fallback) **in memory** first.
   - It verifies that the document is actually a valid research/technical paper. Non-papers, paywalled pages with no open-access copy, or broken links are rejected (`HTTP 422`) without writing anything to S3 or DynamoDB.
   - For valid papers (including image-only PDFs read directly via Bedrock's native multimodal PDF `document` block—no OCR pipeline), the agent calls `save_paper(...)` to store the raw file and parsed document in **S3 (`PapersBucket`)** and lightweight catalog metadata + analysis in **DynamoDB**.

2. **Paper Q&A (`Main Orchestrator` → `paper_reader_agent`)**:
   - Answers questions directly from stored papers using `list_papers`, `get_paper_overview`, `grep_paper`, and `read_paper_pages`, returning cited answers (`[Paper Title, p. X]`), source excerpts, and loop traces.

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

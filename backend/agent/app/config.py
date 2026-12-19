"""Application settings for the AgentCore + Strands Paper Q&A runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from paper_core.models import (
    AVAILABLE_MAIN_MODELS,
    DEFAULT_MAIN_MODEL_ID,
    GEMINI_NEON_MODEL_ID,
    ModelProviderName,
    canonicalize_model_id,
    infer_provider_for_model_id,
)
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_BUNDLED_SKILLS_DIR = Path(__file__).resolve().parents[1] / "skills"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    aws_region: str = "us-east-1"
    environment: str = "dev"
    model_provider: ModelProviderName = "openrouter"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model_id: str = DEFAULT_MAIN_MODEL_ID
    gemini_model_id: str = GEMINI_NEON_MODEL_ID
    gemini_thinking_level: str = "low"
    gemini_decision_model_id: str = "gemini-decision-2"
    enable_decision_model: bool = True
    enable_model_input_safety_guard: bool = True
    safety_guard_fail_closed: bool = True
    safety_guard_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    safety_guard_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    enable_web_search: bool = True
    enable_web_fetch: bool = True
    enable_notebook: bool = True
    notebook_max_size_bytes: int = Field(default=64 * 1024, ge=1024, le=1024 * 1024)
    enable_python_repl: bool = True

    # External academic paper search MCP server (openags/paper-search-mcp)
    enable_paper_search_mcp: bool = True
    paper_search_mcp_transport: Literal["stdio", "http"] = "stdio"
    paper_search_mcp_url: str = ""
    paper_search_mcp_command: str = ""
    paper_search_mcp_args: str = "-m paper_search_mcp.server"
    paper_search_mcp_prefix: str = "paper_search"
    paper_search_mcp_allowed_tools: str = (
        "search_papers,search_arxiv,search_pubmed,search_biorxiv,search_medrxiv,"
        "search_semantic,search_openalex,search_crossref,get_crossref_paper_by_doi,"
        "search_europepmc,search_pmc,search_dblp,search_core,search_doaj,"
        "search_unpaywall,search_openreview,get_citing_papers,get_referenced_papers"
    )
    paper_search_mcp_startup_timeout: int = Field(default=30, ge=5, le=120)

    # Fallback Sci-Hub MCP server (https://github.com/flehn/sci-hub-mcp-server)
    enable_scihub_mcp: bool = True
    scihub_mcp_transport: Literal["stdio", "http"] = "stdio"
    scihub_mcp_url: str = ""
    scihub_mcp_command: str = ""
    scihub_mcp_args: str = "-m app.mcp_servers.scihub.sci_hub_server"
    scihub_mcp_prefix: str = "scihub"
    scihub_mcp_allowed_tools: str = (
        "search_scihub_by_doi,search_scihub_by_title,search_scihub_by_keyword,"
        "download_scihub_pdf,get_paper_metadata"
    )
    scihub_mcp_startup_timeout: int = Field(default=30, ge=5, le=120)

    # Pluggable Strands Sandbox (python_repl is ONLY attached when an isolated sandbox is active)
    sandbox_backend: Literal["none", "agentcore", "docker", "ssh"] = "none"
    sandbox_agentcore_code_interpreter_id: str = "aws.codeinterpreter.v1"
    sandbox_agentcore_session_timeout_seconds: int = Field(default=900, ge=60, le=28800)
    enable_python_repl_guard: bool = True
    sandbox_max_output_file_bytes: int = Field(
        default=50 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024
    )
    sandbox_max_output_files_per_turn: int = Field(default=4, ge=1, le=20)
    sandbox_docker_container: str | None = None
    sandbox_docker_working_dir: str | None = None
    sandbox_docker_user: str | None = None
    sandbox_ssh_host: str | None = None
    sandbox_ssh_working_dir: str = "/tmp"
    sandbox_ssh_identity_file: str | None = None
    sandbox_ssh_port: int = Field(default=22, ge=1, le=65535)

    decision_timeout_seconds: float = Field(default=15.0, gt=0.1)
    gemini_api_key: str = ""
    gemini_api_key_secret_arn: str = ""
    bedrock_model_id: str = "us.anthropic.claude-sonnet-4-6"

    # Paper storage & retrieval (DynamoDBStorage + optional in-VPC Qdrant/OpenSearch hybrid engine)
    paper_store_backend: Literal["local", "aws"] = "local"
    data_dir: str = "./data"
    agent_storage_table_name: str = "paper-qa-dev-agent-storage"
    dynamodb_table_name: str = "paper-qa-dev-sessions"
    papers_s3_bucket: str = ""

    # Production 100k+ docs / sub-100ms in-VPC hybrid search engine ("dynamodb" | "qdrant" | "opensearch")
    search_engine_backend: Literal["dynamodb", "qdrant", "opensearch"] = "dynamodb"
    search_engine_url: str = ""
    search_engine_collection: str = "paper_chunks"
    search_engine_api_key: str = ""
    search_engine_api_key_secret_arn: str = ""

    # Structure-aware overlapping chunking (applied to PyMuPDF-extracted PDFs, HTML, and text)
    chunk_chars: int = Field(default=1400, ge=200, le=8000)
    chunk_overlap_chars: int = Field(default=220, ge=0, le=2000)
    max_chunks_per_paper: int = Field(default=500, ge=1, le=5000)

    # Semantic vector index + multimodal embeddings (default: nvidia/nemotron-3.5-embed-1b via OpenRouter)
    embedding_provider: Literal["nemotron", "bedrock", "local"] = "nemotron"
    embedding_dimensions: int = Field(default=2048, ge=128, le=4096)
    vector_index_name: str = "vector_index"
    nemotron_embed_url: str = "https://openrouter.ai/api/v1/embeddings"
    nemotron_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    openrouter_api_key: str = ""
    nemotron_api_key: str = ""
    nemotron_api_key_secret_arn: str = ""
    nemotron_sagemaker_endpoint: str = ""
    memory_top_k: int = Field(default=5, ge=1, le=20)

    # Second-stage post-retrieval reranker (NVIDIA Nemotron 3.5 Rerank 8B via OpenRouter)
    reranker_provider: Literal["openrouter", "bedrock", "embedding", "none"] = "openrouter"
    reranker_url: str = "https://openrouter.ai/api/v1/rerank"
    reranker_model_id: str = "nvidia/nemotron-3.5-rerank-8b"
    reranker_aws_region: str = ""
    reranker_fallback_embed_model: str = ""
    reranker_candidates: int = Field(default=20, ge=2, le=100)
    reranker_budget_ms: float = Field(default=2000.0, ge=0.0)
    reranker_skip_margin: float = Field(default=0.0, ge=0.0, le=1.0)

    # Hybrid retrieval: inverted-index BM25 + vector search, merged by RRF and budgeted reranker
    retrieval_mode: Literal["hybrid", "vector"] = "hybrid"
    bm25_candidates: int = Field(default=20, ge=1, le=100)
    max_paper_searches_per_turn: int = Field(default=6, ge=1, le=20)

    # Post-answer claim verification via Gemini Decision 1 (fail-open, bounded timeout)
    enable_claim_verification: bool = True
    claim_verification_timeout_seconds: float = Field(default=15.0, gt=0.5)

    # Async post-ingest fact extraction & batch worker observability correlation
    async_fact_extraction: bool = True
    ingestion_queue_url: str = ""
    batch_worker_log_group_name: str = ""
    crawl_max_active_jobs: int = Field(default=2, ge=1, le=50)

    # Strands session storage backend (shares AgentStorageTable when "dynamodb")
    session_storage_backend: Literal["memory", "dynamodb", "s3"] = "dynamodb"
    s3_session_prefix: str = "sessions/"

    # Agent loop limits, context budget injection & Strands auto-summary context compaction
    orchestrator_max_turns: int = Field(default=8, ge=1, le=200)
    max_total_tokens: int = Field(default=320000, ge=256)
    max_tool_calls_per_invocation: int = Field(default=200, ge=1, le=1000)
    request_timeout_seconds: float = Field(default=120.0, gt=0.1)
    model_context_window_limit: int = Field(default=128000, ge=4096, le=2000000)
    context_compression_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    context_compaction_advisory_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    summary_preserve_recent_messages: int = Field(default=6, ge=2, le=50)

    # Post-model-call decision-model goal completion loop & Deep / Long-Running mode budgets
    enable_goal_completion_check: bool = True
    goal_completion_max_attempts: int = Field(default=3, ge=1, le=20)
    deep_mode_max_turns: int = Field(default=80, ge=10, le=200)
    deep_mode_max_total_tokens: int = Field(default=1200000, ge=10000)
    deep_mode_max_tool_calls: int = Field(default=400, ge=20, le=1000)
    deep_mode_request_timeout_seconds: float = Field(default=280.0, gt=1.0)
    deep_mode_goal_max_attempts: int = Field(default=8, ge=1, le=30)

    # Multi-paper ingestion loop budgets (reading lists, conference schedules, multi-paper posters)
    ingestion_max_turns: int = Field(default=20, ge=1, le=50)
    ingestion_max_tool_calls: int = Field(default=200, ge=1, le=500)
    ingestion_max_total_tokens: int = Field(default=256000, ge=256)
    ingestion_request_timeout_seconds: float = Field(default=300.0, gt=1.0)

    # Ephemeral local staging workspace (replaces Strands Stash; auto-cleaned after each request)
    enable_stash: bool = False
    stash_mount_name: str = "papers"
    stash_storage_prefix: str = ""
    enable_todos: bool = True

    # Dedicated Paper Download Specialist Agent (OpenRouter primary + fallback)
    enable_download_agent: bool = True
    download_agent_provider: Literal["openrouter", "default"] = "openrouter"
    download_agent_base_url: str = "https://openrouter.ai/api/v1"
    download_agent_model_id: str = DEFAULT_MAIN_MODEL_ID
    download_agent_fallback_model_id: str = "thinkingmachines/inkling-2-mini"
    download_agent_max_turns: int = Field(default=8, ge=1, le=20)
    download_agent_max_tool_calls: int = Field(default=16, ge=1, le=50)
    download_agent_max_total_tokens: int = Field(default=64000, ge=256)
    download_agent_timeout_seconds: float = Field(default=90.0, gt=1.0)

    # Dedicated Reference Crawler Agent (OpenRouter meta/muse-ember-1.1 + local staging + Todos)
    enable_reference_crawler: bool = True
    reference_crawler_provider: Literal["openrouter", "default"] = "openrouter"
    reference_crawler_base_url: str = "https://openrouter.ai/api/v1"
    reference_crawler_model_id: str = DEFAULT_MAIN_MODEL_ID
    reference_crawler_fallback_model_id: str = "thinkingmachines/inkling-2-mini"
    reference_crawler_max_depth: int = Field(default=1, ge=1, le=6)
    reference_crawler_max_papers: int = Field(default=200, ge=1, le=500)
    reference_crawler_max_refs_per_paper: int = Field(default=200, ge=1, le=500)
    reference_crawler_max_turns: int = Field(default=12, ge=1, le=30)
    reference_crawler_max_tool_calls: int = Field(default=40, ge=1, le=120)
    reference_crawler_max_total_tokens: int = Field(default=96000, ge=256)
    reference_crawler_timeout_seconds: float = Field(default=150.0, gt=1.0)

    # Dedicated Image Generation Specialist Agent (VLM critic + OpenRouter FLUX 3 tool)
    enable_image_agent: bool = True
    image_agent_openrouter_url: str = "https://openrouter.ai/api/v1/images"
    image_agent_flux_model_id: str = "black-forest-labs/flux-3-image"
    image_agent_model_id: str = ""
    image_agent_default_resolution: str = "1K"
    image_agent_default_aspect_ratio: str = "16:9"
    image_agent_default_output_format: Literal["webp", "png", "jpeg"] = "webp"
    image_agent_max_iterations: int = Field(default=3, ge=1, le=6)
    image_agent_max_turns: int = Field(default=10, ge=1, le=20)
    image_agent_max_tool_calls: int = Field(default=12, ge=1, le=30)
    image_agent_max_total_tokens: int = Field(default=96000, ge=256)
    image_agent_timeout_seconds: float = Field(default=90.0, gt=0.1)

    # Background post-ingestion cross-paper fact synthesis (SQS worker in AWS; detached asyncio task locally)
    background_cross_paper_synthesis: bool = True

    # Bundled + custom skill directories for Strands AgentSkills
    enable_default_skills: bool = True
    agent_skills_dirs: str = ""

    # CORS origins for local frontend development
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @field_validator(
        "openrouter_model_id",
        "download_agent_model_id",
        "reference_crawler_model_id",
        mode="before",
    )
    @classmethod
    def _canonicalize_openrouter_model(cls, value: object) -> object:
        if isinstance(value, str):
            return canonicalize_model_id(value)
        return value

    @property
    def active_model_id(self) -> str:
        if self.model_provider == "openrouter":
            return self.openrouter_model_id
        if self.model_provider == "gemini":
            return self.gemini_model_id
        return self.bedrock_model_id

    def resolve_model(self, model_id_override: str | None = None) -> tuple[ModelProviderName, str]:
        """Resolve (provider, model_id) honoring an optional per-request model override."""
        cleaned = canonicalize_model_id(model_id_override)
        if not cleaned:
            return self.model_provider, self.active_model_id
        provider = infer_provider_for_model_id(cleaned, default_provider=self.model_provider)
        return provider, cleaned

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def paper_search_mcp_allowed_tools_list(self) -> list[str]:
        return [t.strip() for t in self.paper_search_mcp_allowed_tools.split(",") if t.strip()]

    @property
    def scihub_mcp_allowed_tools_list(self) -> list[str]:
        return [t.strip() for t in self.scihub_mcp_allowed_tools.split(",") if t.strip()]

    @property
    def agent_skills_dirs_list(self) -> list[str]:
        dirs = [p.strip() for p in self.agent_skills_dirs.split(",") if p.strip()]
        if self.enable_default_skills and DEFAULT_BUNDLED_SKILLS_DIR.is_dir():
            default_str = str(DEFAULT_BUNDLED_SKILLS_DIR)
            if default_str not in dirs:
                dirs.insert(0, default_str)
        return dirs

    def public_config(self) -> dict[str, dict[str, object]]:
        """Non-secret runtime & infrastructure variables for the Observability Dashboard."""
        return {
            "model_and_agent": {
                "model_provider": self.model_provider,
                "active_model_id": self.active_model_id,
                "openrouter_model_id": self.openrouter_model_id,
                "gemini_model_id": self.gemini_model_id,
                "available_models": [opt.model_dump() for opt in AVAILABLE_MAIN_MODELS],
                "gemini_thinking_level": self.gemini_thinking_level,
                "decision_model_enabled": self.enable_decision_model,
                "gemini_decision_model_id": self.gemini_decision_model_id,
                "decision_capabilities": (
                    "ingestion_gatekeeper, query_router, multimodal_claim_verifier"
                    if self.enable_decision_model
                    else "disabled"
                ),
                "web_search": (
                    "native Strands GeminiModel GoogleSearch (when Gemini 4 Neon selected)"
                    if self.enable_web_search
                    else "disabled"
                ),
                "web_fetch": (
                    "native Strands vended_tools.web_fetch (markdown)"
                    if self.enable_web_fetch
                    else "disabled"
                ),
                "paper_search_mcp": (
                    f"openags/paper-search-mcp ({self.paper_search_mcp_transport}, "
                    f"prefix={self.paper_search_mcp_prefix}, "
                    f"{len(self.paper_search_mcp_allowed_tools_list)} allowed tools)"
                    if self.enable_paper_search_mcp
                    and (
                        self.paper_search_mcp_transport == "stdio"
                        or bool(self.paper_search_mcp_url.strip())
                    )
                    else "disabled"
                ),
                "scihub_mcp": (
                    f"flehn/sci-hub-mcp-server ({self.scihub_mcp_transport}, "
                    f"prefix={self.scihub_mcp_prefix}, "
                    f"{len(self.scihub_mcp_allowed_tools_list)} allowed tools)"
                    if self.enable_scihub_mcp
                    and (
                        self.scihub_mcp_transport == "stdio"
                        or bool(self.scihub_mcp_url.strip())
                    )
                    else "disabled"
                ),
                "notebook": (
                    f"native Strands vended_tools.notebook (max {self.notebook_max_size_bytes} bytes, session-persisted)"
                    if self.enable_notebook
                    else "disabled"
                ),
                "todos": (
                    "native Strands vended_plugins.todos (live todo_write checklist)"
                    if self.enable_todos
                    else "disabled"
                ),
                "staging_workspace": "ephemeral local TemporaryDirectory (auto-cleaned per request)",
                "claim_verification": (
                    f"enabled (timeout={self.claim_verification_timeout_seconds}s)"
                    if self.enable_claim_verification and self.enable_decision_model
                    else "disabled"
                ),
                "async_fact_extraction": (
                    "enabled (SQS async worker)"
                    if self.async_fact_extraction and bool(self.ingestion_queue_url.strip())
                    else "synchronous fallback"
                ),
                "download_agent": (
                    f"dedicated paper_download_agent ({self.download_agent_provider}: "
                    f"{self.download_agent_model_id}, fallback={self.download_agent_fallback_model_id})"
                    if self.enable_download_agent
                    else "disabled"
                ),
                "reference_crawler": (
                    f"dedicated reference_crawler_agent ({self.reference_crawler_provider}: "
                    f"{self.reference_crawler_model_id}, fallback={self.reference_crawler_fallback_model_id}, "
                    f"depth<={self.reference_crawler_max_depth}, max_papers={self.reference_crawler_max_papers}, "
                    f"max_refs={self.reference_crawler_max_refs_per_paper}, max_active_jobs={self.crawl_max_active_jobs})"
                    if self.enable_reference_crawler
                    else "disabled"
                ),
                "image_agent": (
                    f"dedicated image_generation_agent (critic={self.image_agent_model_id or self.active_model_id}, "
                    f"generator={self.image_agent_flux_model_id}, max_iterations={self.image_agent_max_iterations})"
                    if self.enable_image_agent
                    else "disabled"
                ),
                "python_repl": (
                    f"native Strands vended_tools.python_repl (sandbox={self.sandbox_backend})"
                    if self.enable_python_repl and self.sandbox_backend != "none"
                    else "disabled (requires isolated sandbox)"
                ),
                "sandbox_backend": self.sandbox_backend,
                "sandbox_agentcore_code_interpreter_id": (
                    self.sandbox_agentcore_code_interpreter_id
                    if self.sandbox_backend == "agentcore"
                    else "(not active)"
                ),
                "agent_skills_dirs": (
                    ", ".join(self.agent_skills_dirs_list)
                    if self.agent_skills_dirs_list
                    else "(none)"
                ),
                "gemini_api_key_source": (
                    "env:GEMINI_API_KEY"
                    if self.gemini_api_key
                    else (
                        f"secretsmanager:{self.gemini_api_key_secret_arn}"
                        if self.gemini_api_key_secret_arn
                        else "not_configured"
                    )
                ),
                "bedrock_model_id": self.bedrock_model_id,
                "agent_architecture": "single-agent (paper_agent) + AgentSkills + multimodal hybrid RAG + gemini-decision-2",
                "paper_retrieval": (
                    f"search_engine={self.search_engine_backend} "
                    f"(chunk={self.chunk_chars}c/{self.chunk_overlap_chars}c overlap, multimodal PDF figures)"
                ),
                "pdf_ingestion_mode": "pymupdf-text+figures-multimodal-embed + raw-bytes-direct-vlm",
                "conversation_manager": (
                    f"SummarizingConversationManager("
                    f"proactive_threshold={self.context_compression_threshold}, "
                    f"preserve_recent={self.summary_preserve_recent_messages}, "
                    f"context_window_limit={self.model_context_window_limit})"
                ),
                "model_context_window_limit": self.model_context_window_limit,
                "context_compression_threshold": self.context_compression_threshold,
                "context_compaction_advisory_threshold": self.context_compaction_advisory_threshold,
                "orchestrator_max_turns": self.orchestrator_max_turns,
                "max_total_tokens": self.max_total_tokens,
                "max_tool_calls_per_invocation": self.max_tool_calls_per_invocation,
                "request_timeout_seconds": self.request_timeout_seconds,
                "enable_goal_completion_check": self.enable_goal_completion_check,
                "goal_completion_max_attempts": self.goal_completion_max_attempts,
                "deep_mode_max_turns": self.deep_mode_max_turns,
                "deep_mode_max_total_tokens": self.deep_mode_max_total_tokens,
                "deep_mode_max_tool_calls": self.deep_mode_max_tool_calls,
                "deep_mode_request_timeout_seconds": self.deep_mode_request_timeout_seconds,
                "deep_mode_goal_max_attempts": self.deep_mode_goal_max_attempts,
            },
            "aws_infrastructure": {
                "environment": self.environment,
                "aws_region": self.aws_region,
                "paper_store_backend": self.paper_store_backend,
                "search_engine_backend": self.search_engine_backend,
                "search_engine_url": self.search_engine_url or "(dynamodb-native)",
                "search_engine_collection": self.search_engine_collection,
                "agent_storage_table_name": self.agent_storage_table_name,
                "vector_index_name": self.vector_index_name,
                "embedding_provider": self.embedding_provider,
                "embedding_model": self.nemotron_embed_model
                if self.embedding_provider == "nemotron"
                else self.embedding_provider,
                "embedding_dimensions": self.embedding_dimensions,
                "nemotron_endpoint": self.nemotron_sagemaker_endpoint or self.nemotron_embed_url,
                "reranker_provider": self.reranker_provider,
                "reranker_model": self.reranker_model_id if self.reranker_provider != "none" else "disabled",
                "reranker_aws_region": self.reranker_aws_region or "(auto)",
                "reranker_fallback_embed_model": self.reranker_fallback_embed_model or "(none)",
                "reranker_budget_ms": self.reranker_budget_ms,
                "reranker_skip_margin": self.reranker_skip_margin,
                "papers_s3_bucket": self.papers_s3_bucket or "(local)",
                "traces_dynamodb_table_name": self.dynamodb_table_name,
                "session_storage_backend": self.session_storage_backend,
                "batch_worker_log_group_name": self.batch_worker_log_group_name or "(not configured)",
                "cross_paper_synthesis_mode": (
                    "background_sqs"
                    if (self.background_cross_paper_synthesis and self.ingestion_queue_url.strip())
                    else (
                        "background_async"
                        if self.background_cross_paper_synthesis
                        else "inline"
                    )
                ),
            },
        }

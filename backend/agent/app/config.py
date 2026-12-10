"""Application settings for the AgentCore + Strands multi-agent Paper Q&A runtime."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    aws_region: str = "us-east-1"
    environment: str = "dev"
    model_provider: Literal["gemini", "bedrock"] = "gemini"
    gemini_model_id: str = "gemini-4-neon"
    gemini_thinking_level: str = "low"
    gemini_decision_model_id: str = "gemini-decision-1"
    enable_decision_model: bool = True
    enable_web_search: bool = True
    enable_web_fetch: bool = True
    enable_notebook: bool = True
    notebook_max_size_bytes: int = Field(default=64 * 1024, ge=1024, le=1024 * 1024)
    enable_python_repl: bool = True

    # Pluggable Strands Sandbox (python_repl is ONLY attached when an isolated sandbox is active)
    sandbox_backend: Literal["none", "agentcore", "docker", "ssh"] = "none"
    sandbox_agentcore_code_interpreter_id: str = "aws.codeinterpreter.v1"
    sandbox_agentcore_session_timeout_seconds: int = Field(default=900, ge=60, le=28800)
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
    subagent_model_id: str = "us.anthropic.claude-sonnet-4-6"

    # Paper storage backend
    paper_store_backend: Literal["local", "aws"] = "local"
    data_dir: str = "./data"
    dynamodb_table_name: str = "paper-qa-dev-sessions"
    papers_s3_bucket: str = ""

    # Strands session storage backend
    session_storage_backend: Literal["memory", "dynamodb", "s3"] = "memory"
    s3_session_prefix: str = "sessions/"

    # Agent loop limits & Strands auto-summary context compaction
    orchestrator_max_turns: int = Field(default=8, ge=1, le=30)
    subagent_max_turns: int = Field(default=6, ge=1, le=30)
    max_total_tokens: int = Field(default=128000, ge=256)
    max_tool_calls_per_invocation: int = Field(default=16, ge=1, le=100)
    request_timeout_seconds: float = Field(default=120.0, gt=0.1)
    context_compression_threshold: float = Field(default=0.15, gt=0.0, le=1.0)
    summary_preserve_recent_messages: int = Field(default=6, ge=2, le=50)

    # Optional comma-separated skill directories / SKILL.md paths for Strands AgentSkills
    agent_skills_dirs: str = ""

    # CORS origins for local frontend development
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def active_model_id(self) -> str:
        return self.gemini_model_id if self.model_provider == "gemini" else self.bedrock_model_id

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def agent_skills_dirs_list(self) -> list[str]:
        return [p.strip() for p in self.agent_skills_dirs.split(",") if p.strip()]

    def public_config(self) -> dict[str, dict[str, object]]:
        """Non-secret runtime & infrastructure variables for the Observability Dashboard."""
        return {
            "model_and_agent": {
                "model_provider": self.model_provider,
                "active_model_id": self.active_model_id,
                "gemini_model_id": self.gemini_model_id,
                "gemini_thinking_level": self.gemini_thinking_level,
                "decision_model_enabled": self.enable_decision_model,
                "gemini_decision_model_id": self.gemini_decision_model_id,
                "decision_capabilities": (
                    "ingestion_gatekeeper, query_router, paper_selector, multimodal_claim_verifier"
                    if self.enable_decision_model
                    else "disabled"
                ),
                "web_search": (
                    "native Strands GeminiModel GoogleSearch"
                    if self.enable_web_search and self.model_provider == "gemini"
                    else "disabled"
                ),
                "web_fetch": (
                    "native Strands vended_tools.web_fetch (markdown)"
                    if self.enable_web_fetch
                    else "disabled"
                ),
                "notebook": (
                    f"native Strands vended_tools.notebook (max {self.notebook_max_size_bytes} bytes, session-persisted)"
                    if self.enable_notebook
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
                "agent_architecture": "single-agent (paper_agent) + gemini-decision-1 control plane",
                "pdf_ingestion_mode": "raw-bytes-direct-vlm (no pypdf)",
                "conversation_manager": (
                    f"SummarizingConversationManager("
                    f"proactive_threshold={self.context_compression_threshold}, "
                    f"preserve_recent={self.summary_preserve_recent_messages})"
                ),
                "orchestrator_max_turns": self.orchestrator_max_turns,
                "max_total_tokens": self.max_total_tokens,
                "max_tool_calls_per_invocation": self.max_tool_calls_per_invocation,
                "request_timeout_seconds": self.request_timeout_seconds,
            },
            "aws_infrastructure": {
                "environment": self.environment,
                "aws_region": self.aws_region,
                "paper_store_backend": self.paper_store_backend,
                "papers_s3_bucket": self.papers_s3_bucket or "(local)",
                "dynamodb_table_name": self.dynamodb_table_name,
                "session_storage_backend": self.session_storage_backend,
                "s3_session_prefix": self.s3_session_prefix,
            },
        }

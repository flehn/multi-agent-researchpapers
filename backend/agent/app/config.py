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
    bedrock_model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0"
    subagent_model_id: str = "us.anthropic.claude-sonnet-4-20250514-v1:0"

    # Paper storage backend
    paper_store_backend: Literal["local", "aws"] = "local"
    data_dir: str = "./data"
    dynamodb_table_name: str = "paper-qa-dev-sessions"
    papers_s3_bucket: str = ""

    # Strands session storage backend
    session_storage_backend: Literal["memory", "dynamodb", "s3"] = "memory"
    s3_session_prefix: str = "sessions/"

    # Agent loop limits
    orchestrator_max_turns: int = Field(default=8, ge=1, le=30)
    subagent_max_turns: int = Field(default=6, ge=1, le=30)
    max_total_tokens: int = Field(default=64000, ge=256)
    max_tool_calls_per_invocation: int = Field(default=16, ge=1, le=100)
    request_timeout_seconds: float = Field(default=120.0, gt=0.1)

    # CORS origins for local frontend development
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

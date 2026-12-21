from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from constructs import Construct


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_str_tuple(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        parsed = tuple(str(v).strip() for v in value if str(v).strip())
        return parsed or default
    parsed = tuple(v.strip() for v in str(value).split(",") if v.strip())
    return parsed or default


@dataclass(frozen=True)
class PlatformConfig:
    """Centralized, toggleable configuration for all AWS CDK stacks."""

    project_name: str = "paper-qa"
    environment: str = "dev"

    enable_frontend: bool = True
    # Legacy name kept for cdk.json / workflow compatibility: enables the edge BFF
    # (Rust Lambda + Function URL). No ALB is created any more.
    enable_alb: bool = True
    waf_unauthenticated_rate_limit: int = 100
    waf_authenticated_rate_limit: int = 2000
    enable_agentcore_memory: bool = False
    enable_agentcore_gateway: bool = False
    enable_async_ingestion: bool = False
    async_ingestion_max_concurrency: int = 3
    auto_crawl_references: bool = True
    crawl_max_depth: int = 1
    crawl_max_papers: int = 200
    crawl_max_refs_per_paper: int = 200
    crawl_max_active_jobs: int = 2
    enable_code_interpreter: bool = True
    code_interpreter_id: str = "aws.codeinterpreter.v1"
    enable_vpc_endpoints: bool = False

    max_azs: int = 2
    nat_gateways: int = 1
    bff_lambda_memory_mib: int = 512
    agentcore_network_mode: str = "PUBLIC"
    agentcore_idle_session_timeout_sec: int = 180
    agentcore_max_lifetime_sec: int = 3600
    model_provider: str = "openrouter"
    openrouter_model_id: str = "meta/muse-ember-1.1"
    gemini_model_id: str = "gemini-4-neon"
    gemini_thinking_level: str = "low"
    gemini_secret_name: str = "prod_gemini_api_key_research_papers"
    bedrock_model_id: str = "us.anthropic.claude-sonnet-4-6"

    embedding_provider: str = "nemotron"
    embedding_dimensions: int = 2048
    vector_index_name: str = "vector_index"
    nemotron_embed_url: str = "https://openrouter.ai/api/v1/embeddings"
    nemotron_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    nemotron_secret_name: str = "prod_openrouter_api_key_research_papers"
    nemotron_sagemaker_endpoint: str = ""

    retrieval_mode: str = "hybrid"
    bm25_candidates: int = 20
    search_engine_backend: str = "qdrant"
    search_engine_url: str = ""
    search_engine_collection: str = "paper_chunks"
    search_engine_secret_name: str = ""

    auth_callback_urls: tuple[str, ...] = ("https://localhost:5173",)
    auth_logout_urls: tuple[str, ...] = ("https://localhost:5173",)
    cors_allowed_origins: tuple[str, ...] = ()
    # "report" logs requests that skip CloudFront; "enforce" rejects them (403).
    # Roll out as report first, confirm the header arrives, then switch to enforce.
    origin_verify_mode: str = "report"

    agent_image_uri: str = ""
    bff_image_uri: str = ""
    admin_emails: str = ""
    agent_changelog_writer_principals: tuple[str, ...] = ()

    @property
    def is_prod(self) -> bool:
        return self.environment.lower() == "prod"

    @property
    def use_lambda_bff(self) -> bool:
        return self.enable_alb

    @property
    def prefix(self) -> str:
        return f"{self.project_name}-{self.environment}"

    @property
    def safe_underscore_prefix(self) -> str:
        sanitized = "".join(ch if ch.isalnum() else "_" for ch in self.prefix)
        if not sanitized or not sanitized[0].isalpha():
            sanitized = f"ac_{sanitized}"
        return sanitized[:40]

    @classmethod
    def from_context(cls, scope: Construct) -> PlatformConfig:
        env_name = str(scope.node.try_get_context("environment") or "dev")
        is_prod = env_name.lower() == "prod"

        search_engine_backend = str(
            scope.node.try_get_context("search_engine_backend") or "qdrant"
        ).lower()
        return cls(
            project_name=str(scope.node.try_get_context("project_name") or "paper-qa"),
            environment=env_name,
            enable_frontend=_as_bool(scope.node.try_get_context("enable_frontend"), True),
            enable_alb=_as_bool(scope.node.try_get_context("enable_alb"), True),
            waf_unauthenticated_rate_limit=max(
                10,
                int(scope.node.try_get_context("waf_unauthenticated_rate_limit") or 100),
            ),
            waf_authenticated_rate_limit=max(
                10,
                int(scope.node.try_get_context("waf_authenticated_rate_limit") or 2000),
            ),
            enable_agentcore_memory=_as_bool(
                scope.node.try_get_context("enable_agentcore_memory"), False
            ),
            enable_agentcore_gateway=_as_bool(
                scope.node.try_get_context("enable_agentcore_gateway"), False
            ),
            enable_async_ingestion=_as_bool(
                scope.node.try_get_context("enable_async_ingestion"), is_prod
            ),
            async_ingestion_max_concurrency=max(
                2, min(50, int(scope.node.try_get_context("async_ingestion_max_concurrency") or 3))
            ),
            auto_crawl_references=_as_bool(
                scope.node.try_get_context("auto_crawl_references"), True
            ),
            crawl_max_depth=max(
                1, min(6, int(scope.node.try_get_context("crawl_max_depth") or 1))
            ),
            crawl_max_papers=max(
                1, min(500, int(scope.node.try_get_context("crawl_max_papers") or 200))
            ),
            crawl_max_refs_per_paper=max(
                1, min(500, int(scope.node.try_get_context("crawl_max_refs_per_paper") or 200))
            ),
            crawl_max_active_jobs=max(
                1, min(20, int(scope.node.try_get_context("crawl_max_active_jobs") or 2))
            ),
            enable_code_interpreter=_as_bool(
                scope.node.try_get_context("enable_code_interpreter"), True
            ),
            code_interpreter_id=str(
                scope.node.try_get_context("code_interpreter_id") or "aws.codeinterpreter.v1"
            ),
            enable_vpc_endpoints=_as_bool(
                scope.node.try_get_context("enable_vpc_endpoints"), is_prod
            ),
            max_azs=int(scope.node.try_get_context("max_azs") or (3 if is_prod else 2)),
            nat_gateways=int(
                scope.node.try_get_context("nat_gateways")
                if scope.node.try_get_context("nat_gateways") is not None
                else (2 if is_prod else 1)
            ),
            bff_lambda_memory_mib=max(
                256,
                min(
                    10240,
                    int(scope.node.try_get_context("bff_lambda_memory_mib") or 512),
                ),
            ),
            agentcore_network_mode=str(
                scope.node.try_get_context("agentcore_network_mode") or "PUBLIC"
            ).upper(),
            agentcore_idle_session_timeout_sec=max(
                60,
                min(
                    28800,
                    int(scope.node.try_get_context("agentcore_idle_session_timeout_sec") or 180),
                ),
            ),
            agentcore_max_lifetime_sec=max(
                60,
                min(
                    28800,
                    int(scope.node.try_get_context("agentcore_max_lifetime_sec") or 3600),
                ),
            ),
            model_provider=str(
                scope.node.try_get_context("model_provider") or "openrouter"
            ).lower(),
            openrouter_model_id=str(
                scope.node.try_get_context("openrouter_model_id") or "meta/muse-ember-1.1"
            ),
            gemini_model_id=str(
                scope.node.try_get_context("gemini_model_id") or "gemini-4-neon"
            ),
            gemini_thinking_level=str(
                scope.node.try_get_context("gemini_thinking_level") or "low"
            ).lower(),
            gemini_secret_name=str(
                scope.node.try_get_context("gemini_secret_name")
                or "prod_gemini_api_key_research_papers"
            ),
            bedrock_model_id=str(
                scope.node.try_get_context("bedrock_model_id")
                or "us.anthropic.claude-sonnet-4-6"
            ),
            embedding_provider=str(
                scope.node.try_get_context("embedding_provider") or "nemotron"
            ).lower(),
            embedding_dimensions=int(
                scope.node.try_get_context("embedding_dimensions") or 2048
            ),
            vector_index_name=str(
                scope.node.try_get_context("vector_index_name") or "vector_index"
            ),
            nemotron_embed_url=str(
                scope.node.try_get_context("nemotron_embed_url")
                or "https://openrouter.ai/api/v1/embeddings"
            ),
            nemotron_embed_model=str(
                scope.node.try_get_context("nemotron_embed_model")
                or "nvidia/nemotron-3.5-embed-1b"
            ),
            nemotron_secret_name=str(
                scope.node.try_get_context("nemotron_secret_name")
                if scope.node.try_get_context("nemotron_secret_name") is not None
                else "prod_openrouter_api_key_research_papers"
            ),
            nemotron_sagemaker_endpoint=str(
                scope.node.try_get_context("nemotron_sagemaker_endpoint") or ""
            ),
            retrieval_mode=str(
                scope.node.try_get_context("retrieval_mode") or "hybrid"
            ).lower(),
            bm25_candidates=int(scope.node.try_get_context("bm25_candidates") or 20),
            search_engine_backend=search_engine_backend,
            search_engine_url=str(scope.node.try_get_context("search_engine_url") or ""),
            search_engine_collection=str(
                scope.node.try_get_context("search_engine_collection") or "paper_chunks"
            ),
            search_engine_secret_name=str(
                scope.node.try_get_context("search_engine_secret_name") or ""
            ).strip(),
            auth_callback_urls=_as_str_tuple(
                scope.node.try_get_context("auth_callback_urls"),
                ("https://localhost:5173",),
            ),
            auth_logout_urls=_as_str_tuple(
                scope.node.try_get_context("auth_logout_urls"),
                ("https://localhost:5173",),
            ),
            cors_allowed_origins=_as_str_tuple(
                scope.node.try_get_context("cors_allowed_origins"),
                (),
            ),
            origin_verify_mode=(
                "enforce"
                if str(scope.node.try_get_context("origin_verify_mode") or "report").strip().lower()
                == "enforce"
                else "report"
            ),
            agent_image_uri=str(scope.node.try_get_context("agent_image_uri") or ""),
            bff_image_uri=str(scope.node.try_get_context("bff_image_uri") or ""),
            admin_emails=str(scope.node.try_get_context("admin_emails") or "").strip(),
            agent_changelog_writer_principals=_as_str_tuple(
                scope.node.try_get_context("agent_changelog_writer_principals"),
                (),
            ),
        )

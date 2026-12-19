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
    enable_alb: bool = True
    enable_waf: bool = True
    waf_unauthenticated_rate_limit: int = 100
    waf_unauthenticated_rate_window_sec: int = 60
    waf_authenticated_rate_limit: int = 2000
    waf_authenticated_rate_window_sec: int = 300
    enable_agentcore_memory: bool = False
    enable_agentcore_gateway: bool = False
    enable_async_ingestion: bool = False
    async_ingestion_max_concurrency: int = 10
    auto_crawl_references: bool = True
    crawl_max_depth: int = 1
    crawl_max_papers: int = 200
    crawl_max_refs_per_paper: int = 200
    crawl_max_active_jobs: int = 2
    enable_code_interpreter: bool = True
    code_interpreter_id: str = "aws.codeinterpreter.v1"
    enable_vpc_endpoints: bool = False
    enable_container_insights: bool = False

    max_azs: int = 2
    nat_gateways: int = 1
    bff_cpu: int = 512
    bff_memory_mib: int = 2048
    bff_min_capacity: int = 1
    agentcore_network_mode: str = "VPC"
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

    reranker_provider: str = "openrouter"
    reranker_url: str = "https://openrouter.ai/api/v1/rerank"
    reranker_model_id: str = "nvidia/nemotron-3.5-rerank-8b"
    reranker_aws_region: str = ""
    reranker_fallback_embed_model: str = ""
    reranker_candidates: int = 20
    reranker_budget_ms: int = 2000
    reranker_skip_margin: float = 0.0

    retrieval_mode: str = "hybrid"
    bm25_candidates: int = 20
    search_engine_backend: str = "opensearch"
    search_engine_url: str = ""
    search_engine_collection: str = "paper_chunks"
    search_engine_secret_name: str = ""
    enable_opensearch: bool = True
    opensearch_instance_type: str = "t3.medium.search"
    opensearch_volume_size_gb: int = 30
    opensearch_data_nodes: int = 1

    auth_callback_urls: tuple[str, ...] = ("https://localhost:5173",)
    auth_logout_urls: tuple[str, ...] = ("https://localhost:5173",)
    cors_allowed_origins: tuple[str, ...] = ()
    origin_verify_secret: str = ""
    cloudfront_prefix_list_id: str = ""

    agent_image_uri: str = ""
    bff_image_uri: str = ""
    admin_emails: str = ""

    @property
    def is_prod(self) -> bool:
        return self.environment.lower() == "prod"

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
            scope.node.try_get_context("search_engine_backend") or "opensearch"
        ).lower()
        enable_opensearch = _as_bool(
            scope.node.try_get_context("enable_opensearch"),
            search_engine_backend == "opensearch",
        )
        raw_fallback_embed = scope.node.try_get_context("reranker_fallback_embed_model")
        reranker_fallback_embed_model = (
            str(raw_fallback_embed).strip()
            if raw_fallback_embed is not None
            else ""
        )

        valid_waf_windows = {60, 120, 300, 600}
        raw_unauth_window = int(
            scope.node.try_get_context("waf_unauthenticated_rate_window_sec") or 60
        )
        waf_unauth_window = raw_unauth_window if raw_unauth_window in valid_waf_windows else 60
        raw_auth_window = int(
            scope.node.try_get_context("waf_authenticated_rate_window_sec") or 300
        )
        waf_auth_window = raw_auth_window if raw_auth_window in valid_waf_windows else 300

        return cls(
            project_name=str(scope.node.try_get_context("project_name") or "paper-qa"),
            environment=env_name,
            enable_frontend=_as_bool(scope.node.try_get_context("enable_frontend"), True),
            enable_alb=_as_bool(scope.node.try_get_context("enable_alb"), True),
            enable_waf=_as_bool(scope.node.try_get_context("enable_waf"), True),
            waf_unauthenticated_rate_limit=max(
                10,
                int(scope.node.try_get_context("waf_unauthenticated_rate_limit") or 100),
            ),
            waf_unauthenticated_rate_window_sec=waf_unauth_window,
            waf_authenticated_rate_limit=max(
                10,
                int(scope.node.try_get_context("waf_authenticated_rate_limit") or 2000),
            ),
            waf_authenticated_rate_window_sec=waf_auth_window,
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
                2, min(50, int(scope.node.try_get_context("async_ingestion_max_concurrency") or 10))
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
            enable_container_insights=_as_bool(
                scope.node.try_get_context("enable_container_insights"), False
            ),
            max_azs=int(scope.node.try_get_context("max_azs") or (3 if is_prod else 2)),
            nat_gateways=int(scope.node.try_get_context("nat_gateways") or (2 if is_prod else 1)),
            bff_cpu=int(scope.node.try_get_context("bff_cpu") or 512),
            bff_memory_mib=int(scope.node.try_get_context("bff_memory_mib") or 2048),
            bff_min_capacity=max(
                1,
                int(
                    scope.node.try_get_context("bff_min_capacity")
                    or (2 if is_prod else 1)
                ),
            ),
            agentcore_network_mode=str(
                scope.node.try_get_context("agentcore_network_mode") or "VPC"
            ).upper(),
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
            reranker_provider=str(
                scope.node.try_get_context("reranker_provider") or "openrouter"
            ).lower(),
            reranker_url=str(
                scope.node.try_get_context("reranker_url")
                or "https://openrouter.ai/api/v1/rerank"
            ),
            reranker_model_id=str(
                scope.node.try_get_context("reranker_model_id")
                or "nvidia/nemotron-3.5-rerank-8b"
            ),
            reranker_aws_region=str(
                scope.node.try_get_context("reranker_aws_region") or ""
            ).strip(),
            reranker_fallback_embed_model=reranker_fallback_embed_model,
            reranker_candidates=int(
                scope.node.try_get_context("reranker_candidates") or 20
            ),
            reranker_budget_ms=int(
                scope.node.try_get_context("reranker_budget_ms")
                if scope.node.try_get_context("reranker_budget_ms") is not None
                else 2000
            ),
            reranker_skip_margin=float(
                scope.node.try_get_context("reranker_skip_margin")
                if scope.node.try_get_context("reranker_skip_margin") is not None
                else 0.0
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
            enable_opensearch=enable_opensearch,
            opensearch_instance_type=str(
                scope.node.try_get_context("opensearch_instance_type") or "t3.medium.search"
            ),
            opensearch_volume_size_gb=max(
                10, int(scope.node.try_get_context("opensearch_volume_size_gb") or 30)
            ),
            opensearch_data_nodes=max(
                1, int(scope.node.try_get_context("opensearch_data_nodes") or 1)
            ),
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
            origin_verify_secret=str(scope.node.try_get_context("origin_verify_secret") or ""),
            cloudfront_prefix_list_id=str(
                scope.node.try_get_context("cloudfront_prefix_list_id") or ""
            ),
            agent_image_uri=str(scope.node.try_get_context("agent_image_uri") or ""),
            bff_image_uri=str(scope.node.try_get_context("bff_image_uri") or ""),
            admin_emails=str(scope.node.try_get_context("admin_emails") or "").strip(),
        )

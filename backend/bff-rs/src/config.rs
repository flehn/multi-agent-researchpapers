use std::env;
use std::sync::Arc;
use tokio::sync::RwLock;

#[derive(Debug, Clone)]
pub struct BffConfig {
    pub port: u16,
    pub aws_region: String,
    pub environment: String,
    pub bff_compute_mode: String,

    pub agent_runtime_arn: String,
    pub agent_storage_table_name: String,
    pub sessions_table_name: String,
    pub papers_s3_bucket: String,
    pub frontend_s3_bucket: String,
    pub public_base_url: String,
    pub s3_offload_prefix: String,

    pub ingestion_queue_url: String,
    pub ingestion_dlq_url: String,
    pub reference_crawl_queue_url: String,
    pub async_ingestion_max_concurrency: usize,
    pub crawl_worker_max_concurrency: usize,
    pub auto_crawl_references: bool,
    pub crawl_max_depth: i64,
    pub crawl_max_papers: i64,
    pub crawl_max_refs_per_paper: i64,
    pub crawl_max_active_jobs_per_user: usize,
    pub crawl_max_active_jobs_global: usize,

    pub require_auth: bool,
    pub cognito_user_pool_id: String,
    /// Local/test only: accept unsigned JWTs when no Cognito pool is configured.
    /// Never set in AWS; without it a missing pool ID rejects every token.
    pub allow_insecure_dev_auth: bool,
    pub cognito_client_id: String,
    pub cognito_domain: String,
    pub origin_verify_secret: String,
    /// Secrets Manager ARN holding the CloudFront X-Origin-Verify value (preferred over the
    /// plaintext ORIGIN_VERIFY_SECRET). Resolved once at startup.
    pub origin_verify_secret_arn: String,
    /// `enforce` (default): reject requests without the header. `report`: log and allow
    /// (used for one deploy while CloudFront starts sending the header).
    pub origin_verify_report_only: bool,
    pub unauth_rate_limit_per_min: usize,
    pub waf_authenticated_rate_limit: usize,
    pub trusted_proxy_hops: usize,

    pub admin_group_name: String,
    pub admin_emails: Vec<String>,
    pub admin_user_ids: Vec<String>,

    pub bff_read_timeout_s: u64,
    pub sse_keepalive_interval_s: f64,
    pub feed_cache_ttl_s: f64,

    pub search_engine_backend: String,
    pub search_engine_url: String,
    pub search_engine_collection: String,
    pub search_engine_api_key: String,
    pub search_engine_api_key_secret_arn: String,

    pub embedding_provider: String,
    pub embedding_dimensions: usize,
    pub vector_index_name: String,
    pub nemotron_embed_url: String,
    pub nemotron_embed_model: String,
    pub nemotron_api_key: String,
    pub nemotron_api_key_secret_arn: String,
    pub nemotron_sagemaker_endpoint: String,
    pub retrieval_mode: String,
    pub bm25_candidates: usize,

    pub model_provider: String,
    pub openrouter_model_id: String,
    pub gemini_model_id: String,
    pub gemini_thinking_level: String,
    pub gemini_api_key_secret_name: String,
    pub bedrock_model_id: String,
    pub agentcore_network_mode: String,
    pub enable_waf: bool,
    pub enable_frontend: bool,

    pub bff_log_group_name: String,
    pub batch_worker_log_group_name: String,
    pub agentcore_log_group_prefix: String,
}

fn env_str(key: &str, default: &str) -> String {
    env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => default,
    }
}

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_i64(key: &str, default: i64) -> i64 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(default)
}

fn env_f64(key: &str, default: f64) -> f64 {
    env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .unwrap_or(default)
}

fn env_csv_lower(key: &str) -> Vec<String> {
    env::var(key)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn env_csv(key: &str) -> Vec<String> {
    env::var(key)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

impl BffConfig {
    pub fn from_env() -> Self {
        // 0 = unlimited pending crawl jobs (queued in dedicated SQS queue, drained by bounded workers).
        let crawl_per_user = env_usize("CRAWL_MAX_ACTIVE_JOBS", 0);
        let crawl_global = if let Ok(raw) = env::var("CRAWL_MAX_ACTIVE_JOBS_GLOBAL")
            && let Ok(parsed) = raw.trim().parse::<usize>()
        {
            if crawl_per_user > 0 && parsed > 0 {
                parsed.max(crawl_per_user)
            } else {
                parsed
            }
        } else if crawl_per_user == 0 {
            0
        } else {
            (crawl_per_user + 1).max(3)
        };

        let nemotron_api_key = env_str("OPENROUTER_API_KEY", "");
        let nemotron_api_key = if nemotron_api_key.is_empty() {
            env_str("NEMOTRON_API_KEY", "")
        } else {
            nemotron_api_key
        };

        let search_engine_api_key = env_str("SEARCH_ENGINE_API_KEY", "");
        let search_engine_api_key = if search_engine_api_key.is_empty() {
            env_str("QDRANT_API_KEY", "")
        } else {
            search_engine_api_key
        };

        Self {
            port: env_usize("PORT", 8080) as u16,
            aws_region: env_str("AWS_REGION", "eu-north-1"),
            environment: env_str("ENVIRONMENT", "dev"),
            bff_compute_mode: env_str("BFF_COMPUTE_MODE", "lambda"),

            agent_runtime_arn: env_str("AGENT_RUNTIME_ARN", ""),
            agent_storage_table_name: env_str("AGENT_STORAGE_TABLE_NAME", ""),
            sessions_table_name: env_str("DYNAMODB_TABLE_NAME", ""),
            papers_s3_bucket: env_str("PAPERS_S3_BUCKET", ""),
            frontend_s3_bucket: env_str("FRONTEND_S3_BUCKET", ""),
            public_base_url: env_str("PUBLIC_BASE_URL", ""),
            s3_offload_prefix: "agent-storage/".to_string(),

            ingestion_queue_url: env_str("INGESTION_QUEUE_URL", ""),
            ingestion_dlq_url: env_str("INGESTION_DLQ_URL", ""),
            reference_crawl_queue_url: env_str("REFERENCE_CRAWL_QUEUE_URL", ""),
            async_ingestion_max_concurrency: env_usize("ASYNC_INGESTION_MAX_CONCURRENCY", 3),
            crawl_worker_max_concurrency: env_usize("CRAWL_WORKER_MAX_CONCURRENCY", 2).clamp(2, 50),
            auto_crawl_references: env_bool("AUTO_CRAWL_REFERENCES", false),
            crawl_max_depth: env_i64("CRAWL_MAX_DEPTH", 1).clamp(1, 6),
            crawl_max_papers: env_i64("CRAWL_MAX_PAPERS", 200).clamp(1, 500),
            crawl_max_refs_per_paper: env_i64("CRAWL_MAX_REFS_PER_PAPER", 200).clamp(1, 500),
            crawl_max_active_jobs_per_user: crawl_per_user,
            crawl_max_active_jobs_global: crawl_global,

            require_auth: env_bool("REQUIRE_AUTH_HEADER", true),
            cognito_user_pool_id: env_str("COGNITO_USER_POOL_ID", ""),
            allow_insecure_dev_auth: env_bool("ALLOW_INSECURE_DEV_AUTH", false)
                && env::var_os("AWS_LAMBDA_FUNCTION_NAME").is_none(),
            cognito_client_id: env_str("COGNITO_CLIENT_ID", ""),
            cognito_domain: env_str("COGNITO_DOMAIN", ""),
            origin_verify_secret: env_str("ORIGIN_VERIFY_SECRET", ""),
            origin_verify_secret_arn: env_str("ORIGIN_VERIFY_SECRET_ARN", ""),
            origin_verify_report_only: env_str("ORIGIN_VERIFY_MODE", "enforce")
                .trim()
                .eq_ignore_ascii_case("report"),
            unauth_rate_limit_per_min: env_usize("UNAUTH_RATE_LIMIT_PER_MIN", 100),
            waf_authenticated_rate_limit: env_usize("WAF_AUTHENTICATED_RATE_LIMIT", 2000),
            trusted_proxy_hops: env_usize("TRUSTED_PROXY_HOPS", 1),

            admin_group_name: env_str("ADMIN_GROUP_NAME", "admin"),
            admin_emails: env_csv_lower("ADMIN_EMAILS"),
            admin_user_ids: env_csv("ADMIN_USER_IDS"),

            bff_read_timeout_s: (env_usize("BFF_READ_TIMEOUT_SECONDS", 300).max(30)) as u64,
            sse_keepalive_interval_s: env_f64("SSE_KEEPALIVE_INTERVAL_SECONDS", 20.0).max(0.01),
            feed_cache_ttl_s: env_f64("FEED_CACHE_TTL_SECONDS", 60.0).max(0.0),

            search_engine_backend: env_str("SEARCH_ENGINE_BACKEND", "qdrant"),
            search_engine_url: env_str("SEARCH_ENGINE_URL", ""),
            search_engine_collection: env_str("SEARCH_ENGINE_COLLECTION", "paper_chunks"),
            search_engine_api_key,
            search_engine_api_key_secret_arn: env_str("SEARCH_ENGINE_API_KEY_SECRET_ARN", ""),

            embedding_provider: env_str("EMBEDDING_PROVIDER", "nemotron"),
            embedding_dimensions: env_usize("EMBEDDING_DIMENSIONS", 2048).clamp(128, 3072),
            vector_index_name: env_str("VECTOR_INDEX_NAME", "vector_index"),
            nemotron_embed_url: env_str(
                "NEMOTRON_EMBED_URL",
                "https://openrouter.ai/api/v1/embeddings",
            ),
            nemotron_embed_model: env_str("NEMOTRON_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b"),
            nemotron_api_key,
            nemotron_api_key_secret_arn: env_str("NEMOTRON_API_KEY_SECRET_ARN", ""),
            nemotron_sagemaker_endpoint: env_str("NEMOTRON_SAGEMAKER_ENDPOINT", ""),
            retrieval_mode: env_str("RETRIEVAL_MODE", "hybrid"),
            bm25_candidates: env_usize("BM25_CANDIDATES", 20),

            model_provider: env_str("MODEL_PROVIDER", "openrouter"),
            openrouter_model_id: env_str("OPENROUTER_MODEL_ID", "meta/muse-ember-1.1"),
            gemini_model_id: env_str("GEMINI_MODEL_ID", "gemini-4-neon"),
            gemini_thinking_level: env_str("GEMINI_THINKING_LEVEL", "low"),
            gemini_api_key_secret_name: env_str(
                "GEMINI_API_KEY_SECRET_NAME",
                "prod_gemini_api_key_research_papers",
            ),
            bedrock_model_id: env_str("BEDROCK_MODEL_ID", "eu.anthropic.claude-sonnet-4-6"),
            agentcore_network_mode: env_str("AGENTCORE_NETWORK_MODE", "PUBLIC"),
            enable_waf: env_bool("ENABLE_WAF", false),
            enable_frontend: env_bool("ENABLE_FRONTEND", true),

            bff_log_group_name: env_str("BFF_LOG_GROUP_NAME", ""),
            batch_worker_log_group_name: env_str("BATCH_WORKER_LOG_GROUP_NAME", ""),
            agentcore_log_group_prefix: env_str(
                "AGENTCORE_LOG_GROUP_PREFIX",
                "/aws/bedrock-agentcore/runtimes/",
            ),
        }
    }
}

/// Lazily resolves API keys from AWS Secrets Manager and caches them in-process.
#[derive(Clone)]
pub struct SecretResolver {
    client: Option<aws_sdk_secretsmanager::Client>,
    cache: Arc<RwLock<std::collections::HashMap<String, String>>>,
}

const PLACEHOLDER_KEY: &str = "PLACEHOLDER_SET_IN_SECRETS_MANAGER";

pub fn parse_secret_string(raw: &str, json_keys: &[&str]) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == PLACEHOLDER_KEY {
        return None;
    }
    let resolved = if trimmed.starts_with('{') {
        let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(trimmed)
        else {
            return None;
        };
        let normalized: std::collections::HashMap<String, String> = map
            .into_iter()
            .filter_map(|(k, v)| {
                let s = match v {
                    serde_json::Value::String(s) => s.trim().to_string(),
                    other if !other.is_null() => other.to_string().trim().to_string(),
                    _ => return None,
                };
                if s.is_empty() {
                    None
                } else {
                    Some((k.trim().to_ascii_lowercase(), s))
                }
            })
            .collect();
        let mut selected = None;
        for k in json_keys {
            if let Some(val) = normalized.get(&k.to_ascii_lowercase()) {
                selected = Some(val.clone());
                break;
            }
        }
        if selected.is_none() && normalized.len() == 1 {
            selected = normalized.into_values().next();
        }
        selected?
    } else {
        trimmed.to_string()
    };
    if resolved.is_empty() || resolved == PLACEHOLDER_KEY {
        None
    } else {
        Some(resolved)
    }
}

impl SecretResolver {
    pub fn new(client: Option<aws_sdk_secretsmanager::Client>) -> Self {
        Self {
            client,
            cache: Arc::new(RwLock::new(std::collections::HashMap::new())),
        }
    }

    pub async fn resolve(
        &self,
        direct_value: &str,
        secret_arn: &str,
        json_keys: &[&str],
    ) -> Option<String> {
        let trimmed = direct_value.trim();
        if !trimmed.is_empty() && trimmed != PLACEHOLDER_KEY {
            return Some(trimmed.to_string());
        }
        let arn = secret_arn.trim();
        if arn.is_empty() {
            return None;
        }
        if let Some(cached) = self.cache.read().await.get(arn).cloned() {
            return Some(cached);
        }
        let client = self.client.as_ref()?;
        let out = client
            .get_secret_value()
            .secret_id(arn)
            .send()
            .await
            .ok()?;
        let raw = out.secret_string()?;
        let resolved = parse_secret_string(raw, json_keys)?;
        self.cache
            .write()
            .await
            .insert(arn.to_string(), resolved.clone());
        Some(resolved)
    }
}

pub fn sanitize_url_for_config(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(mut parsed) = url::Url::parse(trimmed) {
        let _ = parsed.set_username("");
        let _ = parsed.set_password(None);
        parsed.set_query(None);
        parsed.set_fragment(None);
        return parsed.to_string().trim_end_matches('/').to_string();
    }
    trimmed.to_string()
}

pub fn canonicalize_model_id(raw: Option<&str>) -> String {
    let cleaned = raw.unwrap_or("").trim();
    if cleaned.is_empty() {
        return String::new();
    }
    match cleaned.to_lowercase().as_str() {
        "meta/muse-ember-1.1"
        | "https://openrouter.ai/meta/muse-ember-1.1"
        | "meta/muse-ember-1.1:free"
        | "https://openrouter.ai/meta/muse-ember-1.1:free" => "meta/muse-ember-1.1".to_string(),
        "nvidia/nemotron-3.5-super-vl"
        | "https://openrouter.ai/nvidia/nemotron-3.5-super-vl"
        | "nvidia/nemotron-3.5-super-vl:free"
        | "https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free"
        | "nvidia/nemotron-3-ultra-550b-a55b"
        | "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b"
        | "nvidia/nemotron-3-ultra-550b-a55b:free"
        | "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free" => {
            "nvidia/nemotron-3.5-super-vl".to_string()
        }
        "gemini-4-neon" => "gemini-4-neon".to_string(),
        _ => cleaned.to_string(),
    }
}

pub fn normalize_selectable_model_id(raw: Option<&str>) -> Result<Option<String>, String> {
    let cleaned = raw.unwrap_or("").trim();
    if cleaned.is_empty() {
        return Ok(None);
    }
    let canonical = canonicalize_model_id(Some(cleaned));
    if matches!(
        canonical.as_str(),
        "meta/muse-ember-1.1" | "nvidia/nemotron-3.5-super-vl" | "gemini-4-neon"
    ) {
        Ok(Some(canonical))
    } else {
        Err(format!(
            "Unsupported model_id '{}'. Allowed models: meta/muse-ember-1.1, nvidia/nemotron-3.5-super-vl, gemini-4-neon.",
            cleaned
        ))
    }
}

pub const DEFAULT_MAIN_MODEL_ID: &str = "meta/muse-ember-1.1";

pub struct SelectableModelOption {
    pub id: &'static str,
    pub label: &'static str,
    pub provider: &'static str,
    pub summary: &'static str,
}

pub const AVAILABLE_MAIN_MODELS: &[SelectableModelOption] = &[
    SelectableModelOption {
        id: "meta/muse-ember-1.1",
        label: "Muse Ember 1.1",
        provider: "openrouter",
        summary: "Default OpenRouter model for fast grounded research synthesis.",
    },
    SelectableModelOption {
        id: "nvidia/nemotron-3.5-super-vl",
        label: "Nemotron 3.5 Super VL",
        provider: "openrouter",
        summary: "High-capacity multimodal OpenRouter model for complex paper analysis.",
    },
    SelectableModelOption {
        id: "gemini-4-neon",
        label: "Gemini 4 Neon",
        provider: "gemini",
        summary: "Native Google Gemini model with dynamic thinking and web search.",
    },
];

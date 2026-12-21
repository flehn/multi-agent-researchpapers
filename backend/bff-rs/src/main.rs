use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use aws_config::BehaviorVersion;
use aws_sdk_bedrockagentcore::Client as AgentCoreSdkClient;
use aws_sdk_cloudwatchlogs::Client as LogsClient;
use aws_sdk_cognitoidentityprovider::Client as CognitoClient;
use aws_sdk_dynamodb::Client as DdbClient;
use aws_sdk_s3::Client as S3Client;
use aws_sdk_secretsmanager::Client as SecretsClient;
use aws_sdk_sqs::Client as SqsClient;
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use tracing_subscriber::EnvFilter;

use paper_qa_bff::agentcore::{AgentCoreProxy, build_agentcore_client_config};
use paper_qa_bff::auth::{CognitoJwtVerifier, SlidingWindowRateLimiter};
use paper_qa_bff::config::{BffConfig, SecretResolver};
use paper_qa_bff::ddb_storage::{AdminService, AgentStorageClient, SessionsClient};
use paper_qa_bff::fact_share::SpaHtmlCache;
use paper_qa_bff::feed::FeedSnapshotCache;
use paper_qa_bff::qdrant::QdrantHybridClient;
use paper_qa_bff::routes::{AppState, build_router};

#[tokio::main]
async fn main() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("paper_qa_bff=info,warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();

    let mut cfg = BffConfig::from_env();
    if cfg.agent_runtime_arn.is_empty() {
        tracing::error!("AGENT_RUNTIME_ARN must be configured for the Edge BFF service.");
        std::process::exit(1);
    }

    let region = aws_config::Region::new(cfg.aws_region.clone());
    let shared_aws = aws_config::defaults(BehaviorVersion::latest())
        .region(region)
        .load()
        .await;

    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .pool_idle_timeout(Duration::from_secs(60))
        .build()
        .expect("failed to build reqwest client");

    let ddb = DdbClient::new(&shared_aws);
    let s3 = S3Client::new(&shared_aws);
    let secrets_client = SecretsClient::new(&shared_aws);
    let secrets = SecretResolver::new(Some(secrets_client));

    // Fail closed: if an origin-verify secret ARN is configured it must resolve, otherwise
    // the BFF would silently stop checking that traffic came through CloudFront.
    if !cfg.origin_verify_secret_arn.is_empty() {
        match secrets
            .resolve("", &cfg.origin_verify_secret_arn, &["value", "secret"])
            .await
        {
            Some(value) => cfg.origin_verify_secret = value,
            None => {
                tracing::error!("ORIGIN_VERIFY_SECRET_ARN is set but the secret could not be read.");
                std::process::exit(1);
            }
        }
    }
    let cfg = Arc::new(cfg);

    let cognito = if cfg.cognito_user_pool_id.is_empty() {
        None
    } else {
        Some(CognitoClient::new(&shared_aws))
    };
    let sqs = if cfg.ingestion_queue_url.is_empty() && cfg.reference_crawl_queue_url.is_empty() {
        None
    } else {
        Some(SqsClient::new(&shared_aws))
    };
    let logs = Some(LogsClient::new(&shared_aws));

    let agentcore_cfg = build_agentcore_client_config(&shared_aws, cfg.bff_read_timeout_s);
    let agentcore_sdk = AgentCoreSdkClient::from_conf(agentcore_cfg);
    let agentcore = Arc::new(AgentCoreProxy::new(
        agentcore_sdk,
        cfg.agent_runtime_arn.clone(),
        cfg.sse_keepalive_interval_s,
    ));

    let verifier = Arc::new(CognitoJwtVerifier::new(&cfg, http.clone()));
    let rate_limiter = Arc::new(SlidingWindowRateLimiter::new(cfg.unauth_rate_limit_per_min));
    let agent_storage = Arc::new(AgentStorageClient::new(ddb.clone(), s3, &cfg));
    let sessions = Arc::new(SessionsClient::new(ddb.clone(), &cfg));
    let admins = Arc::new(AdminService::new((*sessions).clone(), cognito, &cfg));
    let qdrant = Arc::new(QdrantHybridClient::new(&cfg, http, secrets));
    let feed_cache = Arc::new(FeedSnapshotCache::new(cfg.feed_cache_ttl_s));
    let spa_html_cache = Arc::new(SpaHtmlCache::new());

    let state = AppState {
        cfg: Arc::clone(&cfg),
        verifier,
        rate_limiter,
        agentcore,
        agent_storage,
        sessions,
        admins,
        qdrant,
        sqs,
        logs,
        feed_cache,
        spa_html_cache,
        agents_cache: Arc::new(RwLock::new(None)),
    };

    let app = build_router(state);
    let addr = SocketAddr::from(([0, 0, 0, 0], cfg.port));
    let listener = TcpListener::bind(addr)
        .await
        .expect("failed to bind TCP listener");
    tracing::info!(
        addr = %addr,
        env = %cfg.environment,
        region = %cfg.aws_region,
        compute_mode = %cfg.bff_compute_mode,
        "paper-qa Rust Edge BFF listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .expect("HTTP server failed");
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("Shutdown signal received; draining connections");
}

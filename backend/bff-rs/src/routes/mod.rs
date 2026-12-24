pub mod admin;
pub mod chats;
pub mod fact_reextraction;
pub mod feed;
pub mod follow_ups;
pub mod invocations;
pub mod jobs;
pub mod paper_merge;
pub mod papers;
pub mod projects;
pub mod public_papers;
pub mod workspace;

use std::sync::Arc;
use std::time::Instant;

use aws_sdk_cloudwatchlogs::Client as LogsClient;
use aws_sdk_sqs::Client as SqsClient;
use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{delete, get, patch, post};
use serde_json::Value;
use tokio::sync::RwLock;

use crate::agentcore::AgentCoreProxy;
use crate::auth::{
    AuthenticatedUser, CognitoJwtVerifier, SlidingWindowRateLimiter, extract_client_ip,
    check_origin, has_bearer_auth, rate_limit_429_response,
};
use crate::config::BffConfig;
use crate::ddb_storage::{AdminService, AgentStorageClient, SessionsClient};
use crate::error::{ApiError, ApiResult};
use crate::fact_share::{self, SpaHtmlCache};
use crate::feed::FeedSnapshotCache;
use crate::qdrant::QdrantHybridClient;

pub struct AgentsCacheEntry {
    pub expires_at: Instant,
    pub data: Value,
}

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<BffConfig>,
    pub verifier: Arc<CognitoJwtVerifier>,
    pub rate_limiter: Arc<SlidingWindowRateLimiter>,
    pub agentcore: Arc<AgentCoreProxy>,
    pub agent_storage: Arc<AgentStorageClient>,
    pub sessions: Arc<SessionsClient>,
    pub admins: Arc<AdminService>,
    pub qdrant: Arc<QdrantHybridClient>,
    pub sqs: Option<SqsClient>,
    pub logs: Option<LogsClient>,
    pub feed_cache: Arc<FeedSnapshotCache>,
    pub spa_html_cache: Arc<SpaHtmlCache>,
    pub agents_cache: Arc<RwLock<Option<AgentsCacheEntry>>>,
}

impl AppState {
    pub async fn authenticate(&self, headers: &HeaderMap) -> ApiResult<AuthenticatedUser> {
        check_origin(headers, &self.cfg)?;
        let auth_header = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        self.verifier.authenticate(auth_header).await
    }

    pub async fn authenticate_optional(
        &self,
        headers: &HeaderMap,
    ) -> ApiResult<Option<AuthenticatedUser>> {
        check_origin(headers, &self.cfg)?;
        let auth_header = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match auth_header {
            None => Ok(None),
            Some(h) => self.verifier.authenticate(Some(h)).await.map(Some),
        }
    }

    /// Enforce admin access; returns HTTP 404 (not 403) to authenticated non-admins so internal
    /// ops routes stay invisible.
    pub async fn require_admin(&self, headers: &HeaderMap) -> ApiResult<AuthenticatedUser> {
        let user = self.authenticate(headers).await?;
        if !self.admins.is_admin(&user).await {
            return Err(ApiError::not_found("Not found."));
        }
        Ok(user)
    }
}

async fn unauthenticated_rate_limit_middleware(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Response {
    if !state.rate_limiter.enabled() || req.uri().path() == "/ping" {
        return next.run(req).await;
    }

    let ip = extract_client_ip(req.headers(), state.cfg.trusted_proxy_hops);
    let bearer_present = has_bearer_auth(req.headers());

    if !bearer_present
        && let Err(retry_after) = state.rate_limiter.check_and_record(&ip)
    {
        return rate_limit_429_response(state.rate_limiter.limit(), retry_after);
    }

    let resp = next.run(req).await;

    // 401 feedback: forged/invalid Bearer tokens count against the IP's unauthenticated rate limit.
    if bearer_present
        && resp.status() == StatusCode::UNAUTHORIZED
        && let Err(retry_after) = state.rate_limiter.check_and_record(&ip)
    {
        return rate_limit_429_response(state.rate_limiter.limit(), retry_after);
    }

    resp
}

fn api_routes() -> Router<AppState> {
    Router::new()
        // Invocations & generated images
        .route("/invocations", post(invocations::invoke_agent))
        .route("/invocations/stream", post(invocations::invoke_agent_stream))
        .route("/invocations/follow-up", post(follow_ups::add_follow_up))
        .route("/images/generate", post(invocations::generate_image))
        .route("/images/{image_id}", get(invocations::get_generated_image))
        // Papers CRUD, search, document/file/visuals, upload/link/staged ingestion
        .route("/workspace", get(workspace::get_workspace))
        .route(
            "/workspace/papers/{paper_id}",
            post(workspace::add_workspace_paper).delete(workspace::remove_workspace_paper),
        )
        .route(
            "/projects",
            get(projects::list_projects).post(projects::create_project),
        )
        .route(
            "/projects/{project_id}",
            patch(projects::rename_project).delete(projects::delete_project),
        )
        .route(
            "/projects/{project_id}/papers/{paper_id}",
            post(projects::add_project_paper).delete(projects::remove_project_paper),
        )
        .route("/projects/{project_id}/chats", get(projects::list_project_chats))
        .route(
            "/projects/{project_id}/chats/{session_id}",
            post(projects::add_project_chat),
        )
        .route("/papers", get(papers::list_papers))
        .route("/papers/search", get(papers::search_papers))
        .route("/papers/upload-url", post(papers::create_upload_url))
        .route("/papers/ingest-async", post(papers::enqueue_async_ingestion))
        .route("/papers/ingest-staged", post(papers::ingest_staged_paper))
        .route(
            "/papers/ingest-staged/stream",
            post(papers::ingest_staged_paper_stream),
        )
        .route("/papers/upload", post(papers::upload_paper))
        .route("/papers/upload/stream", post(papers::upload_paper_stream))
        .route("/papers/link", post(papers::add_paper_link))
        .route("/papers/link/stream", post(papers::add_paper_link_stream))
        .route("/papers/ingest-batch", post(jobs::ingest_batch_reading_list))
        .route("/papers/upload-batch", post(jobs::upload_batch_reading_list))
        .route("/papers/{paper_id}", delete(papers::delete_paper))
        .route("/papers/{paper_id}/document", get(papers::get_paper_document))
        .route("/papers/{paper_id}/facts", get(feed::get_paper_facts))
        .route("/papers/{paper_id}/file", get(papers::get_paper_file))
        .route(
            "/papers/{paper_id}/visuals/{asset_id}",
            get(papers::get_paper_visual),
        )
        .route(
            "/papers/{paper_id}/crawl-references",
            post(jobs::trigger_paper_reference_crawl),
        )
        // Papers without sign-in: start page and shared papers
        .route("/public/papers/recent", get(public_papers::list_recent_papers))
        .route("/public/papers/search", get(public_papers::search_public_papers))
        .route("/public/papers/{paper_id}", get(public_papers::get_public_paper))
        .route(
            "/public/papers/{paper_id}/og-image.png",
            get(public_papers::get_paper_og_image),
        )
        // Ingestion jobs
        .route("/ingestion-jobs", get(jobs::list_ingestion_jobs))
        .route("/ingestion-jobs/{job_id}", get(jobs::get_ingestion_job))
        .route(
            "/ingestion-jobs/{job_id}/cancel",
            post(jobs::cancel_ingestion_job),
        )
        // Feed & user interests
        .route("/feed", get(feed::get_feed))
        .route("/feed/backfill", post(feed::backfill_feed_facts))
        .route("/feed/{fact_id}", get(fact_share::get_feed_fact))
        .route(
            "/feed/{fact_id}/og-image.png",
            get(fact_share::get_fact_og_image),
        )
        .route("/feed/{fact_id}/feedback", post(feed::feed_fact_feedback))
        .route("/feed/{fact_id}/challenge", post(feed::challenge_feed_fact))
        .route("/interests", get(feed::get_interests).post(feed::add_interest))
        .route(
            "/interests/{slug}",
            patch(feed::update_interest).delete(feed::delete_interest),
        )
        // Chats & Account
        .route("/chats", get(chats::list_chats))
        .route(
            "/chats/{session_id}",
            get(chats::get_chat).delete(chats::delete_chat),
        )
        .route("/account/me", get(chats::get_account_me))
        .route("/account/data", delete(chats::delete_account_data))
        // Admin & Observability (stealth 404 for non-admins)
        .route("/admin/users", get(admin::list_admin_users))
        .route(
            "/admin/users/{user_id}/promote",
            post(admin::promote_user_to_admin),
        )
        .route(
            "/admin/users/{user_id}/demote",
            post(admin::demote_admin_user),
        )
        .route(
            "/admin/users/grant-by-email",
            post(admin::grant_admin_by_email),
        )
        .route("/admin/queues", get(admin::get_admin_queues))
        .route(
            "/admin/papers/{paper_id}/merge/{extra_paper_id}",
            post(paper_merge::merge_papers),
        )
        .route(
            "/admin/papers/{paper_id}/reextract-facts",
            post(fact_reextraction::reextract_paper_facts),
        )
        .route(
            "/admin/traces/{trace_id}/loop",
            get(admin::get_admin_trace_agent_loop),
        )
        .route("/agents", get(admin::get_agents_overview))
        .route("/traces", get(admin::list_traces))
        .route("/traces/{trace_id}", get(admin::get_trace))
        .route(
            "/traces/{trace_id}/timeline",
            get(admin::get_trace_timeline),
        )
        .route("/rag-evals/overview", get(admin::get_rag_evals_overview))
        .route("/rag-evals/searches", get(admin::list_rag_eval_searches))
        .route("/rag-evals/search", post(admin::run_rag_eval_search))
        .route("/rag-evals/bm25/tokenize", post(admin::tokenize_bm25_query))
        .route("/config", get(admin::get_runtime_config))
        .route("/observability/config", get(admin::get_runtime_config))
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/ping", get(invocations::ping))
        .route("/facts/{fact_id}", get(fact_share::get_fact_share_page))
        .route("/paper/{paper_id}", get(public_papers::get_paper_share_page))
        .nest("/api", api_routes())
        .merge(api_routes())
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            unauthenticated_rate_limit_middleware,
        ))
        .with_state(state)
}

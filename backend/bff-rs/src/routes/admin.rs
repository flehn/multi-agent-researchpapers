use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::HeaderMap;
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::agent_loop::{
    TraceAgentLoopsResponse, build_trace_agent_loops, canonicalize_agent_name,
    extract_agents_from_trace,
};
use crate::agentcore::normalize_runtime_session_id;
use crate::config::{
    AVAILABLE_MAIN_MODELS, DEFAULT_MAIN_MODEL_ID, canonicalize_model_id, sanitize_url_for_config,
};
use crate::ddb_storage::now_ms;
use crate::error::{ApiError, ApiResult};
use crate::qdrant::{blake2b_4byte_bucket, encode_sparse_vector, tokenize_with_breakdown};
use crate::queues::{MessageQueuesOverviewResponse, build_message_queues_overview};
use crate::routes::{AgentsCacheEntry, AppState};
use crate::timeline::{TraceTimelineResponse, build_trace_timeline};

#[derive(Debug, Deserialize)]
pub struct GrantAdminByEmailRequest {
    pub email: String,
}

#[derive(Debug, Deserialize)]
pub struct AgentsQuery {
    #[serde(default)]
    pub refresh: bool,
}

#[derive(Debug, Deserialize)]
pub struct ListTracesQuery {
    #[serde(default = "default_traces_limit")]
    pub limit: usize,
    pub agent: Option<String>,
    pub action: Option<String>,
    pub status: Option<String>,
    pub job_id: Option<String>,
    pub user_id: Option<String>,
}

fn default_traces_limit() -> usize {
    50
}

#[derive(Debug, Deserialize)]
pub struct TimelineQuery {
    #[serde(default = "default_true")]
    pub include_cloudwatch: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct RagOverviewQuery {
    pub paper_id: Option<String>,
    #[serde(default = "default_search_limit")]
    pub search_limit: usize,
    #[serde(default = "default_true")]
    pub include_chunks: bool,
    pub chunk_limit: Option<usize>,
    #[serde(default)]
    pub include_vectors: bool,
    #[serde(default)]
    pub compact_searches: bool,
}

fn default_search_limit() -> usize {
    40
}

#[derive(Debug, Deserialize)]
pub struct ListRagSearchesQuery {
    #[serde(default = "default_rag_searches_limit")]
    pub limit: usize,
}

fn default_rag_searches_limit() -> usize {
    50
}

#[derive(Debug, Deserialize)]
pub struct RagEvalSearchRequest {
    pub query: String,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub paper_ids: Option<Vec<String>>,
    #[serde(default)]
    pub excluded_paper_ids: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub record: bool,
}

fn default_mode() -> String {
    "hybrid".into()
}
fn default_top_k() -> usize {
    8
}

#[derive(Debug, Deserialize)]
pub struct Bm25TokenizeRequest {
    #[serde(default)]
    pub text: String,
}

// ---------------------------------------------------------------------------
// Admin Users
// ---------------------------------------------------------------------------

pub async fn list_admin_users(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Vec<Value>>> {
    let admin = state.require_admin(&headers).await?;
    let users = state.admins.list_users(&admin.user_id).await?;
    Ok(Json(users))
}

pub async fn promote_user_to_admin(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(user_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let admin = state.require_admin(&headers).await?;
    let record = state.admins.promote_user(&user_id, &admin.user_id).await?;
    Ok(Json(record))
}

pub async fn demote_admin_user(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(user_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let admin = state.require_admin(&headers).await?;
    let updated = state.admins.demote_user(&user_id, &admin.user_id).await?;
    Ok(Json(json!({
        "revoked": true,
        "user": updated,
    })))
}

pub async fn grant_admin_by_email(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<GrantAdminByEmailRequest>,
) -> ApiResult<Json<Value>> {
    let admin = state.require_admin(&headers).await?;
    let cleaned = payload.email.trim().to_ascii_lowercase();
    let valid_email = cleaned
        .split_once('@')
        .map(|(l, r)| !l.is_empty() && r.contains('.'))
        .unwrap_or(false);
    if !valid_email {
        return Err(ApiError::bad_request("Please enter a valid email address."));
    }
    let record = state.admins.grant_by_email(&cleaned, &admin.user_id).await?;
    Ok(Json(record))
}

// ---------------------------------------------------------------------------
// Queues & Trace Agent Loop
// ---------------------------------------------------------------------------

pub async fn get_admin_queues(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<MessageQueuesOverviewResponse>> {
    state.require_admin(&headers).await?;
    let overview = build_message_queues_overview(
        &state.cfg.environment,
        &state.cfg.aws_region,
        &state.cfg.ingestion_queue_url,
        &state.cfg.ingestion_dlq_url,
        state.cfg.async_ingestion_max_concurrency,
        state.sqs.as_ref(),
        &state.sessions,
    )
    .await;
    Ok(Json(overview))
}

pub async fn get_admin_trace_agent_loop(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(trace_id): Path<String>,
) -> ApiResult<Json<TraceAgentLoopsResponse>> {
    state.require_admin(&headers).await?;
    let Some(record) = state.sessions.get_trace(&trace_id).await? else {
        return Err(ApiError::not_found(format!(
            "Trace '{trace_id}' not found."
        )));
    };
    Ok(Json(build_trace_agent_loops(&record)))
}

// ---------------------------------------------------------------------------
// Agents Overview (60s TTL cache)
// ---------------------------------------------------------------------------

pub async fn get_agents_overview(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AgentsQuery>,
) -> ApiResult<Json<Value>> {
    let user = state.require_admin(&headers).await?;
    let now = Instant::now();
    if !query.refresh {
        let guard = state.agents_cache.read().await;
        if let Some(entry) = guard.as_ref()
            && now < entry.expires_at
        {
            return Ok(Json(entry.data.clone()));
        }
    }

    let session_id = normalize_runtime_session_id(Some(&format!(
        "agents-catalog-{}",
        &Uuid::new_v4().simple().to_string()[..12]
    )));
    let resp = state
        .agentcore
        .invoke_sync(
            &json!({
                "action": "list_agents",
                "user_id": user.user_id,
                "session_id": session_id,
            }),
            Some(&session_id),
        )
        .await?;

    let overview = if let Some(ov) = resp.get("agents_overview").filter(|v| v.is_object()) {
        ov.clone()
    } else if resp.get("agents").and_then(|v| v.as_array()).is_some() {
        resp
    } else {
        return Err(ApiError::bad_gateway(
            "AgentCore Runtime did not return an agents overview payload.",
        ));
    };

    let mut guard = state.agents_cache.write().await;
    *guard = Some(AgentsCacheEntry {
        expires_at: Instant::now() + Duration::from_secs(60),
        data: overview.clone(),
    });
    Ok(Json(overview))
}

// ---------------------------------------------------------------------------
// Traces & Timeline
// ---------------------------------------------------------------------------

fn extract_trace_job_id(record: &Value) -> String {
    if let Some(s) = record
        .get("metrics")
        .and_then(|m| m.get("job_id"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return s.to_string();
    }
    if let Some(s) = record
        .get("session_state")
        .and_then(|m| m.get("job_id"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return s.to_string();
    }
    let sid = record
        .get("session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if let Some(rest) = sid.strip_prefix("job:") {
        let cand = rest.split(':').next().unwrap_or(rest).trim();
        if !cand.is_empty() && cand != "single" {
            return cand.to_string();
        }
    }
    for prefix in ["crawl-", "batch-", "facts-"] {
        if let Some(rest) = sid.strip_prefix(prefix)
            && let Some((cand, _)) = rest.split_once('-')
        {
            let trimmed = cand.trim();
            if !trimmed.is_empty() && trimmed != "single" {
                return trimmed.to_string();
            }
        }
    }
    String::new()
}

fn trace_matches_filters(
    record: &Value,
    action: &str,
    agent: &str,
    status: &str,
    job_id: &str,
    user_id: &str,
) -> bool {
    if !action.is_empty() {
        let mut allowed = HashSet::new();
        for part in action.split(',') {
            let p = part.trim().to_ascii_lowercase();
            if p == "ingestion" {
                allowed.insert("ingest_link".to_string());
                allowed.insert("ingest_upload".to_string());
            } else if !p.is_empty() {
                allowed.insert(p);
            }
        }
        let rec_act = record
            .get("action")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !allowed.contains(&rec_act) {
            return false;
        }
    }
    if !agent.is_empty() {
        let wanted = canonicalize_agent_name(Some(agent));
        let (primary, participating) = extract_agents_from_trace(record);
        if wanted != primary && !participating.iter().any(|p| p == &wanted) {
            return false;
        }
    }
    if !status.is_empty() {
        let rec_st = record
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !rec_st.eq_ignore_ascii_case(status) {
            return false;
        }
    }
    if !job_id.is_empty() {
        let sid = record
            .get("session_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let inp = record
            .get("input_summary")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let extracted = extract_trace_job_id(record);
        let matched = extracted == job_id
            || sid == format!("job:{job_id}")
            || sid.starts_with(&format!("job:{job_id}:"))
            || sid.starts_with(&format!("job:{job_id}-"))
            || sid.starts_with(&format!("crawl-{job_id}-"))
            || sid.starts_with(&format!("batch-{job_id}-"))
            || sid.starts_with(&format!("facts-{job_id}-"))
            || sid.contains(job_id)
            || inp.contains(job_id);
        if !matched {
            return false;
        }
    }
    if !user_id.is_empty() {
        let rec_uid = record
            .get("user_id")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if rec_uid != user_id {
            return false;
        }
    }
    true
}

pub async fn list_traces(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ListTracesQuery>,
) -> ApiResult<Json<Vec<Value>>> {
    state.require_admin(&headers).await?;
    let capped = query.limit.clamp(1, 100);
    let clean = |opt: Option<String>| -> String {
        let s = opt.unwrap_or_default().trim().to_string();
        if s.eq_ignore_ascii_case("all") {
            String::new()
        } else {
            s
        }
    };
    let agent = clean(query.agent);
    let action = clean(query.action);
    let status = clean(query.status);
    let job_id = query.job_id.unwrap_or_default().trim().to_string();
    let user_id = clean(query.user_id);

    let has_filters = !agent.is_empty()
        || !action.is_empty()
        || !status.is_empty()
        || !job_id.is_empty()
        || !user_id.is_empty();
    let scan_limit = if has_filters { 1200 } else { capped };
    let items = state.sessions.list_traces(scan_limit, 1200).await?;

    let mut filtered = Vec::with_capacity(capped);
    for rec in items {
        if trace_matches_filters(&rec, &action, &agent, &status, &job_id, &user_id) {
            filtered.push(rec);
            if filtered.len() >= capped {
                break;
            }
        }
    }
    Ok(Json(filtered))
}

pub async fn get_trace(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(trace_id): Path<String>,
) -> ApiResult<Json<Value>> {
    state.require_admin(&headers).await?;
    let Some(record) = state.sessions.get_trace(&trace_id).await? else {
        return Err(ApiError::not_found(format!(
            "Trace '{trace_id}' not found."
        )));
    };
    Ok(Json(record))
}

pub async fn get_trace_timeline(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(trace_id): Path<String>,
    Query(query): Query<TimelineQuery>,
) -> ApiResult<Json<TraceTimelineResponse>> {
    state.require_admin(&headers).await?;
    let Some(record) = state.sessions.get_trace(&trace_id).await? else {
        return Err(ApiError::not_found(format!(
            "Trace '{trace_id}' not found."
        )));
    };
    let resp = build_trace_timeline(
        &record,
        state.logs.as_ref(),
        &state.cfg.bff_log_group_name,
        &state.cfg.agentcore_log_group_prefix,
        &state.cfg.batch_worker_log_group_name,
        &state.cfg.agent_runtime_arn,
        query.include_cloudwatch,
    )
    .await;
    Ok(Json(resp))
}

// ---------------------------------------------------------------------------
// RAG Evals
// ---------------------------------------------------------------------------

fn round2(ms: f64) -> f64 {
    (ms * 100.0).round() / 100.0
}

fn summarize_search_latencies(searches: &[Value]) -> Value {
    let mut vals: Vec<f64> = searches
        .iter()
        .filter_map(|s| {
            s.get("latency")
                .or_else(|| s.get("latencies_ms"))
                .and_then(|l| l.get("total_ms"))
                .and_then(|v| v.as_f64())
        })
        .collect();
    if vals.is_empty() {
        return json!({
            "count": 0,
            "avg_total_ms": 0.0,
            "p50_total_ms": 0.0,
            "p95_total_ms": 0.0,
            "max_total_ms": 0.0,
        });
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    let avg = vals.iter().sum::<f64>() / n as f64;
    let p50 = vals[n / 2];
    let p95 = vals[((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1)];
    let max = *vals.last().unwrap_or(&0.0);
    json!({
        "count": n,
        "avg_total_ms": round2(avg),
        "p50_total_ms": round2(p50),
        "p95_total_ms": round2(p95),
        "max_total_ms": round2(max),
    })
}

fn compact_search_trace(mut trace: Value) -> Value {
    if let Some(obj) = trace.as_object_mut() {
        obj.insert("vector_results".into(), json!([]));
        obj.insert("bm25_results".into(), json!([]));
        obj.insert("rrf_results".into(), json!([]));
        obj.insert("reranked_results".into(), json!([]));
    }
    trace
}

pub async fn get_rag_evals_overview(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<RagOverviewQuery>,
) -> ApiResult<Json<Value>> {
    state.require_admin(&headers).await?;
    let t_total = Instant::now();
    let filter_paper_id = query
        .paper_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let search_limit = query.search_limit.clamp(1, 100);
    let chunk_limit = query.chunk_limit.map(|c| c.clamp(1, 2000)).unwrap_or(200);

    let (catalog_res, counts_res, stats_res, searches_res, search_keys_res) = tokio::join!(
        async {
            let t0 = Instant::now();
            let (papers, meta_keys, doc_keys, raw_keys, mem_keys) = tokio::try_join!(
                state.agent_storage.list_all_papers_meta(),
                state.agent_storage.list_sk_prefix("papers/catalog", "meta/"),
                state.agent_storage.list_sk_prefix("papers/catalog", "doc/"),
                state.agent_storage.list_sk_prefix("papers/catalog", "raw/"),
                state
                    .agent_storage
                    .list_sk_prefix("papers/catalog", "memkeys/"),
            )?;
            Ok::<_, ApiError>((
                papers,
                meta_keys,
                doc_keys,
                raw_keys,
                mem_keys,
                round2(t0.elapsed().as_secs_f64() * 1000.0),
            ))
        },
        async {
            let t0 = Instant::now();
            let counts = if state.qdrant.is_configured() {
                state.qdrant.facet_paper_counts(1000).await.ok()
            } else {
                None
            };
            (counts, round2(t0.elapsed().as_secs_f64() * 1000.0))
        },
        async {
            let t0 = Instant::now();
            let stats = if state.qdrant.is_configured() {
                state.qdrant.index_stats().await.ok()
            } else {
                None
            };
            (stats, round2(t0.elapsed().as_secs_f64() * 1000.0))
        },
        async {
            let t0 = Instant::now();
            let list = state
                .agent_storage
                .list_rag_search_traces(search_limit)
                .await
                .unwrap_or_default();
            (list, round2(t0.elapsed().as_secs_f64() * 1000.0))
        },
        async {
            state
                .agent_storage
                .list_sk_prefix("papers/rag_evals", "searches/")
                .await
                .unwrap_or_default()
        }
    );

    let (papers, meta_keys, doc_keys, raw_keys, mem_keys, catalog_list_ms) = catalog_res?;
    let (engine_paper_counts, mut memory_inspect_ms) = counts_res;
    let (search_engine_stats, bm25_load_ms) = stats_res;
    let (recent_searches, searches_load_ms) = searches_res;
    let search_keys = search_keys_res;

    let papers_by_id: HashMap<String, &Value> = papers
        .iter()
        .filter_map(|p| {
            p.get("paper_id")
                .and_then(|v| v.as_str())
                .map(|id| (id.to_string(), p))
        })
        .collect();

    let per_paper_counts = engine_paper_counts.clone().unwrap_or_default();
    let mut per_paper_chunk_chars: HashMap<String, usize> = HashMap::new();
    let os_doc_count = search_engine_stats
        .as_ref()
        .and_then(|s| s.get("doc_count"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let matching_chunk_count = if let Some(pid) = &filter_paper_id {
        per_paper_counts.get(pid).copied().unwrap_or(0) as usize
    } else if os_doc_count > 0 {
        os_doc_count
    } else {
        per_paper_counts.values().map(|v| *v as usize).sum()
    };
    let total_vector_chunks = matching_chunk_count;
    let total_lexical_chunks = matching_chunk_count;
    let mut chunks = Vec::new();
    let mut chunks_truncated = false;

    if state.qdrant.is_configured() && query.include_chunks {
        let t_chunks = Instant::now();
        if let Ok(mut raw_chunks) = state
            .qdrant
            .scroll_chunks(filter_paper_id.as_deref(), chunk_limit)
            .await
        {
            memory_inspect_ms = round2(memory_inspect_ms + t_chunks.elapsed().as_secs_f64() * 1000.0);
            let total_hits = if matching_chunk_count > 0 {
                matching_chunk_count
            } else {
                raw_chunks.len()
            };
            chunks_truncated = total_hits > raw_chunks.len();

            raw_chunks.sort_by(|a, b| {
                let key = |row: &crate::qdrant::QdrantSearchHit| {
                    let ctype = row
                        .metadata
                        .get("chunk_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown");
                    let is_prof = if ctype.contains("profile") { 0u8 } else { 1u8 };
                    let cidx = row
                        .metadata
                        .get("chunk_index")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(-1);
                    (row.paper_id.clone(), is_prof, cidx, row.key.clone())
                };
                key(a).cmp(&key(b))
            });

            let idx_name = search_engine_stats
                .as_ref()
                .and_then(|s| s.get("index_name"))
                .and_then(|v| v.as_str())
                .unwrap_or(&state.cfg.search_engine_collection);

            for row in raw_chunks {
                let meta = row.metadata;
                let pid = row.paper_id;
                let content = row.content;
                let key = row.key;
                if !pid.is_empty() && !content.is_empty() {
                    *per_paper_chunk_chars.entry(pid.clone()).or_insert(0) += content.len();
                }
                let title = meta
                    .get("title")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        papers_by_id
                            .get(&pid)
                            .and_then(|p| p.get("title"))
                            .and_then(|v| v.as_str())
                    })
                    .unwrap_or("")
                    .to_string();

                chunks.push(json!({
                    "key": key,
                    "full_key": format!("{idx_name}/{key}"),
                    "pk": idx_name,
                    "sk": key,
                    "paper_id": pid,
                    "title": title,
                    "chunk_type": meta.get("chunk_type").and_then(|v| v.as_str()).unwrap_or("unknown"),
                    "page_number": meta.get("page_number").cloned().unwrap_or(Value::Null),
                    "chunk_index": meta.get("chunk_index").cloned().unwrap_or(Value::Null),
                    "content": content,
                    "char_count": content.chars().count(),
                    "word_count": content.split_whitespace().count(),
                    "metadata": meta,
                    "vector_indexed": true,
                    "vector_dimensions": state.cfg.embedding_dimensions,
                    "vector_l2_norm": null,
                    "vector_preview": [],
                    "stored_bytes": content.len(),
                    "compressed": false,
                    "s3_offloaded": false,
                    "lexical_indexed": true,
                    "bm25": null,
                }));
            }
        }
    }

    let documents_payload: Vec<Value> = papers
        .iter()
        .map(|p| {
            let pid = p.get("paper_id").and_then(|v| v.as_str()).unwrap_or("");
            let vec_cnt = per_paper_counts.get(pid).copied().unwrap_or(0);
            let in_sync = if engine_paper_counts.is_some() {
                vec_cnt > 0
            } else {
                true
            };
            let mut obj = p.clone();
            if let Some(m) = obj.as_object_mut() {
                m.insert("vector_chunk_count".into(), json!(vec_cnt));
                m.insert("lexical_chunk_count".into(), json!(vec_cnt));
                m.insert(
                    "total_chunk_chars".into(),
                    json!(per_paper_chunk_chars.get(pid).copied().unwrap_or(0)),
                );
                m.insert("in_sync".into(), json!(in_sync));
            }
            obj
        })
        .collect();

    let table_name = if state.cfg.agent_storage_table_name.is_empty() {
        "(local)"
    } else {
        &state.cfg.agent_storage_table_name
    };
    let s3_bucket = if state.cfg.papers_s3_bucket.is_empty() {
        "(local-offload)"
    } else {
        &state.cfg.papers_s3_bucket
    };
    let idx_name = search_engine_stats
        .as_ref()
        .and_then(|s| s.get("index_name"))
        .and_then(|v| v.as_str())
        .unwrap_or(&state.cfg.search_engine_collection);

    let mut database_structure = json!({
        "storage_engine": format!("Qdrant Cloud ({}) Hybrid Search + strands-dynamodb-storage", state.cfg.search_engine_backend),
        "table_name": table_name,
        "vector_index": {
            "index_name": idx_name,
            "vector_attribute": "vector",
            "distance_function": "COSINE (INT8 quantized HNSW with float32 rescore)",
            "dimensions": state.cfg.embedding_dimensions,
            "partition_key": idx_name,
            "projection": "INT8 HNSW Dense + IDF Sparse",
        },
        "s3_offload": {
            "bucket": s3_bucket,
            "prefix": "agent-storage/",
            "threshold_bytes": 380_000,
            "compression": "gzip",
        },
        "retrieval_pipeline": {
            "backend": state.cfg.search_engine_backend,
            "retrieval_mode": state.cfg.retrieval_mode,
            "default_search_results": 8,
            "rerank_candidates": 0,
            "bm25_candidates": state.cfg.bm25_candidates,
            "rrf_k": 60,
            "text_chunk_chars": 2200,
            "max_text_chunks_per_paper": 80,
            "skip_reference_embeddings": true,
            "embedder": {
                "class": "NemotronHttpEmbedder",
                "provider": state.cfg.embedding_provider,
                "model_id": state.cfg.nemotron_embed_model,
                "dimensions": state.cfg.embedding_dimensions,
                "endpoint_url": state.cfg.nemotron_embed_url,
            },
            "reranker": {
                "enabled": false,
                "class": "None",
                "model_id": "(removed)",
                "endpoint_url": "",
            },
        },
        "item_attributes": [
            {"name": "pk", "type": "S (HASH)", "description": "Partition key (first 2 key path segments, e.g. 'papers/catalog', 'library/papers')"},
            {"name": "sk", "type": "S (RANGE)", "description": "Sort key (remainder of key path, e.g. 'memory/papers/<sha256[:32]>')"},
            {"name": "k", "type": "S", "description": "Full normalized storage key"},
            {"name": "data", "type": "B", "description": "Inline payload bytes (gzip-compressed when smaller)"},
            {"name": "s3", "type": "BOOL", "description": "True when payload > 380 KB and offloaded to S3"},
            {"name": "z", "type": "BOOL", "description": "True when payload is gzip-compressed"},
            {"name": "vector", "type": "L<N>", "description": "Inline embedding vector indexed by DynamoDB native vector_index"},
            {"name": "meta", "type": "M", "description": "Flat chunk metadata map (paper_id, title, chunk_type, page_number, ...)"},
            {"name": "expireAt", "type": "N", "description": "Optional epoch-seconds TTL attribute"},
        ],
        "namespaces": [
            {
                "namespace": "papers/catalog",
                "pk": "papers/catalog",
                "prefix": "meta/",
                "purpose": "Lightweight PaperMetadata JSON catalog records",
                "item_count": meta_keys.len(),
                "sample_keys": meta_keys.iter().take(5).cloned().collect::<Vec<_>>(),
            },
            {
                "namespace": "papers/catalog",
                "pk": "papers/catalog",
                "prefix": "doc/",
                "purpose": "Full PaperDocument JSON (metadata + extracted logical pages)",
                "item_count": doc_keys.len(),
                "sample_keys": doc_keys.iter().take(5).cloned().collect::<Vec<_>>(),
            },
            {
                "namespace": "papers/catalog",
                "pk": "papers/catalog",
                "prefix": "raw/",
                "purpose": "Raw uploaded PDF / image / text bytes (S3-offloaded if >380 KB)",
                "item_count": raw_keys.len(),
                "sample_keys": raw_keys.iter().take(5).cloned().collect::<Vec<_>>(),
            },
            {
                "namespace": "papers/catalog",
                "pk": "papers/catalog",
                "prefix": "memkeys/",
                "purpose": "Local DynamoDB per-paper manifest of vector memory keys",
                "item_count": mem_keys.len(),
                "sample_keys": mem_keys.iter().take(5).cloned().collect::<Vec<_>>(),
            },
            {
                "namespace": idx_name,
                "pk": format!("qdrant:{idx_name}"),
                "prefix": "INT8 HNSW + IDF Sparse",
                "purpose": "Active Qdrant Cloud hybrid collection storing INT8 dense vectors and IDF sparse lexical vectors",
                "item_count": os_doc_count,
                "sample_keys": chunks.iter().take(5).filter_map(|c| c.get("key").and_then(|v| v.as_str()).map(|s| s.to_string())).collect::<Vec<_>>(),
            },
            {
                "namespace": "papers/rag_evals",
                "pk": "papers/rag_evals",
                "prefix": "searches/",
                "purpose": "Persisted RAG search evaluation traces (dense, sparse, RRF, latencies)",
                "item_count": search_keys.len(),
                "sample_keys": search_keys.iter().take(5).cloned().collect::<Vec<_>>(),
            },
        ],
    });
    if let Some(stats) = &search_engine_stats
        && let Some(obj) = database_structure.as_object_mut()
    {
        obj.insert("search_engine".into(), stats.clone());
    }

    let bm25_index = json!({
        "algorithm": "Qdrant Cloud IDF Sparse + INT8 HNSW Dense (RRF)",
        "managed_by": search_engine_stats.as_ref().and_then(|s| s.get("backend")).and_then(|v| v.as_str()).unwrap_or("qdrant"),
        "search_engine_stats": search_engine_stats,
        "parameters": {
            "idf_formula": "Qdrant server-side IDF modifier on hashed sparse buckets",
            "score_formula": "Sparse dot-product (TF * IDF) fused with INT8 cosine via RRF (k=60)",
            "analyzer": "paper_core.bm25.tokenize_detailed -> blake2b hashed sparse indices",
            "fields": "title + content",
            "stopword_count": 69,
            "stopwords_sample": ["a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "been", "between", "both", "but", "by", "can", "could", "did", "do", "does", "during", "each", "for"],
            "hybrid_mode": "Parallel Qdrant INT8 HNSW Dense + IDF Sparse -> RRF (k=60)",
        },
        "corpus_stats": {
            "doc_count": os_doc_count,
            "deleted_count": search_engine_stats.as_ref().and_then(|s| s.get("deleted_count")).and_then(|v| v.as_u64()).unwrap_or(0),
            "store_size_bytes": search_engine_stats.as_ref().and_then(|s| s.get("store_size_bytes")).and_then(|v| v.as_u64()).unwrap_or(0),
            "indexed_papers": per_paper_counts.len(),
            "vocab_size": 0,
            "total_tokens": 0,
            "avg_doc_len": 0.0,
            "min_doc_len": 0,
            "max_doc_len": 0,
        },
        "top_terms": [],
        "lexical_version": "qdrant-managed",
        "load_latency_ms": bm25_load_ms,
    });

    let latency_summary = summarize_search_latencies(&recent_searches);
    let serialized_searches: Vec<Value> = recent_searches
        .into_iter()
        .enumerate()
        .map(|(idx, s)| {
            if query.compact_searches && idx > 0 {
                compact_search_trace(s)
            } else {
                s
            }
        })
        .collect();

    let total_ms = round2(t_total.elapsed().as_secs_f64() * 1000.0);
    let total_chunks_reported = if filter_paper_id.is_none() && matching_chunk_count == 0 {
        os_doc_count
    } else {
        matching_chunk_count
    };

    Ok(Json(json!({
        "measured_at_ms": now_ms(),
        "filter_paper_id": filter_paper_id,
        "latency_ms": {
            "catalog_list_ms": catalog_list_ms,
            "memory_inspect_ms": memory_inspect_ms,
            "bm25_load_ms": bm25_load_ms,
            "searches_load_ms": searches_load_ms,
            "total_ms": total_ms,
        },
        "database_structure": database_structure,
        "documents": documents_payload,
        "total_chunks": total_chunks_reported,
        "total_vector_chunks": total_vector_chunks,
        "total_lexical_chunks": total_lexical_chunks,
        "chunks_truncated": chunks_truncated,
        "chunks": chunks,
        "bm25_index": bm25_index,
        "search_latency_summary": latency_summary,
        "recent_searches": serialized_searches,
    })))
}

pub async fn list_rag_eval_searches(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ListRagSearchesQuery>,
) -> ApiResult<Json<Vec<Value>>> {
    state.require_admin(&headers).await?;
    let capped = query.limit.clamp(1, 100);
    let list = state.agent_storage.list_rag_search_traces(capped).await?;
    Ok(Json(list))
}

pub async fn run_rag_eval_search(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<RagEvalSearchRequest>,
) -> ApiResult<Json<Value>> {
    state.require_admin(&headers).await?;
    let cleaned = payload.query.trim();
    if cleaned.is_empty() {
        return Err(ApiError::bad_request("query must not be empty."));
    }
    if !matches!(payload.mode.as_str(), "hybrid" | "semantic" | "keyword") {
        return Err(ApiError::unprocessable(
            "mode must be one of: hybrid, semantic, keyword.",
        ));
    }
    let trace = state
        .qdrant
        .execute_rag_search_trace(
            cleaned,
            &payload.mode,
            payload.top_k.clamp(1, 30),
            payload.paper_ids.as_deref(),
            payload.excluded_paper_ids.as_deref(),
            "rag_eval_playground",
        )
        .await?;
    if payload.record {
        let _ = state.agent_storage.save_rag_search_trace(&trace).await;
    }
    Ok(Json(trace))
}

pub async fn tokenize_bm25_query(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<Bm25TokenizeRequest>,
) -> ApiResult<Json<Value>> {
    state.require_admin(&headers).await?;
    let t0 = Instant::now();
    let (tokens, raw_token_count, removed_stopwords, expanded_sub_tokens) =
        tokenize_with_breakdown(&payload.text);
    let mut unique_tokens = Vec::new();
    let mut seen = HashSet::new();
    for tok in &tokens {
        if seen.insert(tok.clone()) {
            unique_tokens.push(tok.clone());
        }
    }
    let sparse = encode_sparse_vector(&payload.text);
    let matched_terms: Vec<Value> = unique_tokens
        .iter()
        .map(|tok| {
            let tf = tokens.iter().filter(|t| *t == tok).count();
            json!({
                "term": tok,
                "tf": tf,
                "bucket_id": blake2b_4byte_bucket(tok),
                "weight": ((1.0 + (tf as f64).ln()) * 100_000.0).round() / 100_000.0,
            })
        })
        .collect();
    let analyze_ms = round2(t0.elapsed().as_secs_f64() * 1000.0);
    Ok(Json(json!({
        "raw_query": payload.text,
        "backend": if state.qdrant.is_configured() { "qdrant_sparse" } else { "local_tokenizer" },
        "analyzer": "paper_core.bm25.tokenize_detailed -> blake2b_4byte",
        "raw_token_count": raw_token_count,
        "tokens": tokens,
        "unique_tokens": unique_tokens,
        "removed_stopwords": removed_stopwords,
        "expanded_sub_tokens": expanded_sub_tokens,
        "sparse_indices": sparse.indices,
        "sparse_values": sparse.values,
        "matched_terms": matched_terms,
        "oov_terms": [],
        "corpus_doc_count": 0,
        "load_ms": 0.0,
        "analyze_ms": analyze_ms,
    })))
}

// ---------------------------------------------------------------------------
// Runtime Config (/api/config, /config, /api/observability/config, /observability/config)
// ---------------------------------------------------------------------------

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn env_flag(key: &str, default: bool) -> bool {
    match std::env::var(key) {
        Ok(v) => v.trim().eq_ignore_ascii_case("true"),
        Err(_) => default,
    }
}

pub async fn get_runtime_config(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    state.require_admin(&headers).await?;
    let cfg = &state.cfg;
    let provider = cfg.model_provider.to_ascii_lowercase();
    let openrouter_model = {
        let c = canonicalize_model_id(Some(&cfg.openrouter_model_id));
        if c.is_empty() {
            DEFAULT_MAIN_MODEL_ID.to_string()
        } else {
            c
        }
    };
    let active_model = match provider.as_str() {
        "openrouter" => openrouter_model.clone(),
        "gemini" => cfg.gemini_model_id.clone(),
        _ => cfg.bedrock_model_id.clone(),
    };

    let available_models: Vec<Value> = AVAILABLE_MAIN_MODELS
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "label": m.label,
                "provider": m.provider,
                "summary": m.summary,
            })
        })
        .collect();

    let sandbox_backend = env_or("SANDBOX_BACKEND", "agentcore");
    let agent_skills_dirs = env_or("AGENT_SKILLS_DIRS", "(bundled default)");
    let search_url_sanitized = sanitize_url_for_config(&cfg.search_engine_url);
    let search_url_display = if search_url_sanitized.is_empty() {
        "(not set)".to_string()
    } else {
        search_url_sanitized
    };

    Ok(Json(json!({
        "model_and_agent": {
            "model_provider": provider,
            "active_model_id": active_model,
            "openrouter_model_id": openrouter_model,
            "gemini_model_id": cfg.gemini_model_id,
            "available_models": available_models,
            "gemini_thinking_level": cfg.gemini_thinking_level,
            "gemini_decision_model_id": env_or("GEMINI_DECISION_MODEL_ID", "gemini-decision-2"),
            "decision_model_enabled": env_or("ENABLE_DECISION_MODEL", "true"),
            "decision_capabilities": "ingestion_gatekeeper, query_router, multimodal_claim_verifier",
            "web_search": if env_flag("ENABLE_WEB_SEARCH", true) { "native Strands GeminiModel GoogleSearch" } else { "disabled" },
            "web_fetch": if env_flag("ENABLE_WEB_FETCH", true) { "native Strands vended_tools.web_fetch (markdown)" } else { "disabled" },
            "notebook": if env_flag("ENABLE_NOTEBOOK", true) { "native Strands vended_tools.notebook (session-persisted)" } else { "disabled" },
            "python_repl": if env_flag("ENABLE_PYTHON_REPL", true) && !sandbox_backend.eq_ignore_ascii_case("none") {
                format!("native Strands vended_tools.python_repl (sandbox={sandbox_backend})")
            } else {
                "disabled".into()
            },
            "sandbox_backend": sandbox_backend,
            "agent_skills_dirs": agent_skills_dirs,
            "gemini_api_key_secret": if cfg.gemini_api_key_secret_name.is_empty() { "(not set)" } else { &cfg.gemini_api_key_secret_name },
            "bedrock_model_id": cfg.bedrock_model_id,
            "agent_architecture": "single-agent (paper_agent) + bundled AgentSkills + hybrid retrieval + gemini-decision-2",
            "paper_retrieval": format!("search_engine={} + DynamoDBStorage S3 offload", cfg.search_engine_backend),
            "pdf_ingestion_mode": "pymupdf-text-chunks + raw-bytes-direct-vlm",
            "conversation_manager": "SummarizingConversationManager (proactive_threshold=0.15, preserve_recent=6)",
            "agent_runtime_arn": cfg.agent_runtime_arn,
        },
        "aws_infrastructure": {
            "environment": cfg.environment,
            "aws_region": cfg.aws_region,
            "agentcore_network_mode": cfg.agentcore_network_mode,
            "enable_waf": cfg.enable_waf,
            "enable_frontend": cfg.enable_frontend,
            "async_ingestion_queue": if cfg.ingestion_queue_url.is_empty() { "disabled" } else { "enabled" },
            "batch_worker_log_group_name": if cfg.batch_worker_log_group_name.is_empty() { "(not set)" } else { &cfg.batch_worker_log_group_name },
            "bff_read_timeout_s": cfg.bff_read_timeout_s,
            "sse_keepalive_interval_s": cfg.sse_keepalive_interval_s,
            "alb_idle_timeout_s": 300,
            "cloudfront_read_timeout_s": 60,
            "auto_crawl_references": cfg.auto_crawl_references,
            "auto_crawl_defaults": {
                "enabled": cfg.auto_crawl_references,
                "max_depth": cfg.crawl_max_depth,
                "max_papers": cfg.crawl_max_papers,
                "max_refs_per_paper": cfg.crawl_max_refs_per_paper,
                "max_active_jobs_per_user": cfg.crawl_max_active_jobs_per_user,
                "max_active_jobs_global": cfg.crawl_max_active_jobs_global,
            },
        },
        "storage_and_sessions": {
            "paper_store_backend": env_or("PAPER_STORE_BACKEND", "aws"),
            "search_engine_backend": cfg.search_engine_backend,
            "search_engine_url": search_url_display,
            "search_engine_collection": cfg.search_engine_collection,
            "agent_storage_table_name": if cfg.agent_storage_table_name.is_empty() { "(local)" } else { &cfg.agent_storage_table_name },
            "vector_index_name": cfg.vector_index_name,
            "embedding_provider": cfg.embedding_provider,
            "embedding_model": cfg.nemotron_embed_model,
            "embedding_dimensions": cfg.embedding_dimensions,
            "nemotron_endpoint": if cfg.nemotron_sagemaker_endpoint.is_empty() { &cfg.nemotron_embed_url } else { &cfg.nemotron_sagemaker_endpoint },
            "retrieval_mode": cfg.retrieval_mode,
            "papers_s3_bucket": if cfg.papers_s3_bucket.is_empty() { "(local)" } else { &cfg.papers_s3_bucket },
            "traces_dynamodb_table_name": if cfg.sessions_table_name.is_empty() { "(local)" } else { &cfg.sessions_table_name },
            "session_storage_backend": env_or("SESSION_STORAGE_BACKEND", "dynamodb"),
        },
        "auth_and_edge": {
            "bff_compute_mode": cfg.bff_compute_mode,
            "bff_runtime": "rust",
            "require_auth_header": state.verifier.enforce_auth(),
            "jwt_cryptographic_verification": state.verifier.verifies_cryptographically(),
            "origin_header_verification": !cfg.origin_verify_secret.is_empty(),
            "unauthenticated_rate_limit_per_min": cfg.unauth_rate_limit_per_min,
            "authenticated_rate_limit_default": cfg.waf_authenticated_rate_limit,
            "cognito_user_pool_id": if cfg.cognito_user_pool_id.is_empty() { "(frontend-configured)" } else { &cfg.cognito_user_pool_id },
            "cognito_client_id": if cfg.cognito_client_id.is_empty() { "(frontend-configured)" } else { &cfg.cognito_client_id },
            "cognito_domain": if cfg.cognito_domain.is_empty() { "(frontend-configured)" } else { &cfg.cognito_domain },
        },
    })))
}

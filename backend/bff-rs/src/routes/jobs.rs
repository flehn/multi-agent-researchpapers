use std::collections::{HashMap, HashSet};

use aws_sdk_sqs::types::SendMessageBatchRequestEntry;
use axum::Json;
use axum::extract::{Multipart, Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::auth::AuthenticatedUser;
use crate::ddb_storage::{now_ms, recompute_batch_job_summary};
use crate::error::{ApiError, ApiResult};
use crate::reading_list::{
    extract_reading_list_candidates, normalize_arxiv_id, normalize_doi,
};
use crate::routes::AppState;

#[derive(Debug, Deserialize)]
pub struct BatchIngestRequest {
    #[serde(default)]
    pub s3_key: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default = "default_rl_filename")]
    pub filename: String,
    #[serde(default)]
    pub max_items: Option<usize>,
}

fn default_rl_filename() -> String {
    "reading-list.md".into()
}

#[derive(Debug, Deserialize)]
pub struct ListJobsQuery {
    #[serde(default = "default_jobs_limit")]
    pub limit: usize,
    #[serde(default)]
    pub include_all: bool,
}

fn default_jobs_limit() -> usize {
    10
}

#[derive(Debug, Default, Deserialize)]
pub struct ReferenceCrawlRequest {
    #[serde(default)]
    pub max_depth: Option<i64>,
    #[serde(default)]
    pub max_papers: Option<i64>,
    #[serde(default)]
    pub max_refs_per_paper: Option<i64>,
}

pub fn normalize_title(raw: &str) -> String {
    raw.to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn assert_job_owner(job: &Value, user: &AuthenticatedUser, enforce_auth: bool) -> ApiResult<()> {
    if !enforce_auth {
        return Ok(());
    }
    let owner = job
        .get("user_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !owner.is_empty() && owner != user.user_id {
        return Err(ApiError::forbidden(
            "Forbidden: you do not have access to this ingestion job.",
        ));
    }
    Ok(())
}

fn build_batch_job_payload_for_sqs(job: &Value, item: &Value) -> String {
    json!({
        "task_type": "acquire_paper",
        "job_type": job.get("job_type").and_then(|v| v.as_str()).unwrap_or("reading_list"),
        "job_id": job.get("job_id").and_then(|v| v.as_str()).unwrap_or(""),
        "item_id": item.get("item_id").and_then(|v| v.as_str()).unwrap_or(""),
        "index": item.get("index").and_then(|v| v.as_i64()).unwrap_or(0),
        "user_id": job.get("user_id").and_then(|v| v.as_str()).unwrap_or(""),
        "url": item.get("url").and_then(|v| v.as_str()).unwrap_or(""),
        "title": item.get("title").and_then(|v| v.as_str()).unwrap_or(""),
        "doi": item.get("doi").and_then(|v| v.as_str()).unwrap_or(""),
        "arxiv_id": item.get("arxiv_id").and_then(|v| v.as_str()).unwrap_or(""),
        "notes": item.get("notes").and_then(|v| v.as_str()).unwrap_or(""),
        "depth": item.get("depth").and_then(|v| v.as_i64()).unwrap_or(0),
        "max_depth": job.get("max_depth").and_then(|v| v.as_i64()).unwrap_or(0),
        "max_papers": job.get("max_papers").and_then(|v| v.as_i64()).unwrap_or(500),
        "max_refs_per_paper": job.get("max_refs_per_paper").and_then(|v| v.as_i64()).unwrap_or(200),
        "parent_paper_id": item.get("parent_paper_id").and_then(|v| v.as_str()).unwrap_or(""),
        "parent_title": item.get("parent_title").and_then(|v| v.as_str()).unwrap_or(""),
        "enqueued_at_ms": now_ms(),
    })
    .to_string()
}

fn build_crawl_references_payload_for_sqs(
    job: &Value,
    paper_id: &str,
    paper_title: &str,
    depth: i64,
) -> String {
    json!({
        "task_type": "crawl_references",
        "job_type": "reference_crawl",
        "job_id": job.get("job_id").and_then(|v| v.as_str()).unwrap_or(""),
        "user_id": job.get("user_id").and_then(|v| v.as_str()).unwrap_or(""),
        "paper_id": paper_id,
        "paper_title": paper_title,
        "depth": depth,
        "max_depth": job.get("max_depth").and_then(|v| v.as_i64()).unwrap_or(1),
        "max_papers": job.get("max_papers").and_then(|v| v.as_i64()).unwrap_or(200),
        "max_refs_per_paper": job.get("max_refs_per_paper").and_then(|v| v.as_i64()).unwrap_or(200),
        "enqueued_at_ms": now_ms(),
    })
    .to_string()
}

pub async fn create_and_enqueue_batch_job(
    state: &AppState,
    text: &str,
    filename: &str,
    user_id: &str,
    max_items: usize,
) -> ApiResult<Value> {
    let extraction = extract_reading_list_candidates(text, max_items.clamp(1, 500));
    if extraction.candidates.is_empty() {
        return Err(ApiError::unprocessable(
            "No research paper links, DOIs, or arXiv IDs were found in this document.",
        ));
    }

    let existing_papers = state
        .agent_storage
        .list_all_papers_meta()
        .await
        .unwrap_or_default();
    let mut by_doi: HashMap<String, Value> = HashMap::new();
    let mut by_arxiv: HashMap<String, Value> = HashMap::new();
    let mut by_url: HashMap<String, Value> = HashMap::new();
    let mut by_title: HashMap<String, Value> = HashMap::new();

    for meta in existing_papers {
        let m_doi_raw = meta.get("doi").and_then(|v| v.as_str()).unwrap_or("");
        let m_src_raw = meta.get("source_ref").and_then(|v| v.as_str()).unwrap_or("");
        let m_arxiv_raw = meta.get("arxiv_id").and_then(|v| v.as_str()).unwrap_or("");
        let m_title_raw = meta.get("title").and_then(|v| v.as_str()).unwrap_or("");

        let d = {
            let x = normalize_doi(m_doi_raw);
            if !x.is_empty() { x } else { normalize_doi(m_src_raw) }
        };
        if !d.is_empty() {
            by_doi.entry(d).or_insert_with(|| meta.clone());
        }

        let a = {
            let x = normalize_arxiv_id(m_arxiv_raw);
            if !x.is_empty() {
                x
            } else {
                let y = normalize_arxiv_id(m_doi_raw);
                if !y.is_empty() {
                    y
                } else {
                    normalize_arxiv_id(m_src_raw)
                }
            }
        };
        if !a.is_empty() {
            by_arxiv.entry(a).or_insert_with(|| meta.clone());
        }

        let norm_src = m_src_raw.trim().trim_end_matches('/').to_ascii_lowercase();
        if !norm_src.is_empty() {
            by_url.entry(norm_src).or_insert_with(|| meta.clone());
        }

        let norm_t = normalize_title(m_title_raw);
        if norm_t.len() >= 12 {
            by_title.entry(norm_t).or_insert(meta);
        }
    }

    let ts = now_ms();
    let mut items = Vec::with_capacity(extraction.candidates.len());
    let mut queued_items = Vec::new();

    for (idx, cand) in extraction.candidates.into_iter().enumerate() {
        let existing = if !cand.doi.is_empty() {
            by_doi.get(&cand.doi)
        } else {
            None
        }
        .or_else(|| {
            if !cand.arxiv_id.is_empty() {
                by_arxiv.get(&cand.arxiv_id)
            } else {
                None
            }
        })
        .or_else(|| {
            let u = cand.url.trim().trim_end_matches('/').to_ascii_lowercase();
            if !u.is_empty() { by_url.get(&u) } else { None }
        })
        .or_else(|| {
            let nt = normalize_title(&cand.title);
            if nt.len() >= 12 { by_title.get(&nt) } else { None }
        });

        let item_id = Uuid::new_v4().simple().to_string()[..12].to_string();
        if let Some(ex) = existing {
            let ex_id = ex
                .get("paper_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let ex_title = ex
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let title = if cand.title.is_empty() {
                ex_title.clone()
            } else {
                cand.title
            };
            items.push(json!({
                "item_id": item_id,
                "index": idx,
                "url": cand.url,
                "title": title,
                "doi": cand.doi,
                "arxiv_id": cand.arxiv_id,
                "notes": cand.notes,
                "depth": 0,
                "parent_paper_id": "",
                "parent_title": "",
                "status": "duplicate",
                "paper_id": ex_id,
                "saved_title": ex_title,
                "message": "Already in paper library (skipped download).",
                "updated_at_ms": ts,
            }));
        } else {
            let item = json!({
                "item_id": item_id,
                "index": idx,
                "url": cand.url,
                "title": cand.title,
                "doi": cand.doi,
                "arxiv_id": cand.arxiv_id,
                "notes": cand.notes,
                "depth": 0,
                "parent_paper_id": "",
                "parent_title": "",
                "status": "queued",
                "paper_id": null,
                "saved_title": null,
                "message": "Queued for download...",
                "updated_at_ms": ts,
            });
            queued_items.push(item.clone());
            items.push(item);
        }
    }

    let job_id = Uuid::new_v4().simple().to_string()[..16].to_string();
    let mut job = json!({
        "job_id": job_id,
        "user_id": user_id,
        "filename": filename,
        "job_type": "reading_list",
        "seed_paper_id": "",
        "seed_paper_title": "",
        "max_depth": 0,
        "max_papers": 500,
        "max_refs_per_paper": 200,
        "crawled_paper_ids": [],
        "cancelled": false,
        "status": "queued",
        "max_concurrency": state.cfg.async_ingestion_max_concurrency,
        "skipped_non_paper_count": extraction.skipped_non_paper_count,
        "truncated_count": extraction.truncated_count,
        "created_at_ms": ts,
        "updated_at_ms": ts,
        "items": items,
    });
    recompute_batch_job_summary(&mut job);
    state.sessions.create_batch_job(&job).await?;

    if !queued_items.is_empty()
        && let Some(sqs) = &state.sqs
        && !state.cfg.ingestion_queue_url.is_empty()
    {
        for chunk in queued_items.chunks(10) {
            let mut entries = Vec::with_capacity(chunk.len());
            for it in chunk {
                let idx = it.get("index").and_then(|v| v.as_i64()).unwrap_or(0);
                let body = build_batch_job_payload_for_sqs(&job, it);
                if let Ok(entry) = SendMessageBatchRequestEntry::builder()
                    .id(format!("item-{idx}"))
                    .message_body(body)
                    .build()
                {
                    entries.push(entry);
                }
            }
            if !entries.is_empty() {
                sqs.send_message_batch()
                    .queue_url(&state.cfg.ingestion_queue_url)
                    .set_entries(Some(entries))
                    .send()
                    .await
                    .map_err(|e| ApiError::internal(format!("SQS send_message_batch failed: {e}")))?;
            }
        }
        tracing::info!(
            job_id = %job_id,
            queued = queued_items.len(),
            "batch_job_enqueued_sqs"
        );
    }

    Ok(job)
}

#[allow(clippy::too_many_arguments)]
pub async fn start_reference_crawl_job(
    state: &AppState,
    paper_id: &str,
    paper_title: &str,
    user_id: &str,
    max_depth: Option<i64>,
    max_papers: Option<i64>,
    max_refs_per_paper: Option<i64>,
    extra_seed_papers: &[(String, String)],
    raise_on_cap: bool,
) -> ApiResult<Option<Value>> {
    let cap_user = state.cfg.crawl_max_active_jobs_per_user;
    let cap_global = state.cfg.crawl_max_active_jobs_global;
    if cap_user > 0 || cap_global > 0 {
        let active_user = if cap_user > 0 {
            state
                .sessions
                .count_active_jobs(Some(user_id), Some("reference_crawl"))
                .await
                .unwrap_or(0)
        } else {
            0
        };
        let active_global = if cap_global > 0 {
            state
                .sessions
                .count_active_jobs(None, Some("reference_crawl"))
                .await
                .unwrap_or(0)
        } else {
            0
        };

        if (cap_user > 0 && active_user >= cap_user)
            || (cap_global > 0 && active_global >= cap_global)
        {
            tracing::warn!(
                user_id = %user_id,
                paper_id = %paper_id,
                active_user = active_user,
                active_global = active_global,
                "reference_crawl_skipped_active_cap"
            );
            if raise_on_cap {
                return Err(ApiError::new(
                    StatusCode::TOO_MANY_REQUESTS,
                    format!(
                        "Active reference crawl limit reached ({active_user}/{cap_user} for user, {active_global}/{cap_global} global). Cancel or wait for an active crawl to finish."
                    ),
                ));
            }
            return Ok(None);
        }
    }

    let eff_depth = max_depth
        .unwrap_or(state.cfg.crawl_max_depth)
        .clamp(1, 6);
    let eff_papers = max_papers
        .unwrap_or(state.cfg.crawl_max_papers)
        .clamp(1, 500);
    let eff_refs = max_refs_per_paper
        .unwrap_or(state.cfg.crawl_max_refs_per_paper)
        .clamp(1, 500);

    let mut seeds: Vec<(String, String)> = Vec::new();
    let mut seen_ids = HashSet::new();
    for (sid, stitle) in std::iter::once((paper_id.to_string(), paper_title.to_string()))
        .chain(extra_seed_papers.iter().cloned())
    {
        let clean_id = sid.trim().to_string();
        if !clean_id.is_empty() && seen_ids.insert(clean_id.clone()) {
            seeds.push((clean_id, stitle.trim().to_string()));
        }
    }

    let (primary_id, primary_title) = seeds
        .first()
        .cloned()
        .unwrap_or_else(|| (paper_id.to_string(), paper_title.to_string()));
    let label = if seeds.len() > 1 {
        let base: String = if primary_title.is_empty() {
            primary_id.clone()
        } else {
            primary_title.chars().take(75).collect()
        };
        format!("References: {base} (+{} more)", seeds.len() - 1)
    } else if !primary_title.is_empty() {
        format!(
            "References: {}",
            primary_title.chars().take(90).collect::<String>()
        )
    } else {
        format!("References: {primary_id}")
    };

    let ts = now_ms();
    let job_id = Uuid::new_v4().simple().to_string()[..16].to_string();
    let mut job = json!({
        "job_id": job_id,
        "user_id": user_id,
        "filename": label,
        "job_type": "reference_crawl",
        "seed_paper_id": primary_id,
        "seed_paper_title": primary_title,
        "max_depth": eff_depth,
        "max_papers": eff_papers,
        "max_refs_per_paper": eff_refs,
        "crawled_paper_ids": [],
        "cancelled": false,
        "status": "running",
        "max_concurrency": state.cfg.crawl_worker_max_concurrency,
        "skipped_non_paper_count": 0,
        "truncated_count": 0,
        "created_at_ms": ts,
        "updated_at_ms": ts,
        "items": [],
    });
    recompute_batch_job_summary(&mut job);
    state.sessions.create_batch_job(&job).await?;

    let target_queue_url = if !state.cfg.reference_crawl_queue_url.is_empty() {
        &state.cfg.reference_crawl_queue_url
    } else {
        &state.cfg.ingestion_queue_url
    };

    if let Some(sqs) = &state.sqs
        && !target_queue_url.is_empty()
    {
        let bodies: Vec<String> = seeds
            .iter()
            .map(|(sid, stitle)| build_crawl_references_payload_for_sqs(&job, sid, stitle, 0))
            .collect();
        if bodies.len() == 1 {
            sqs.send_message()
                .queue_url(target_queue_url)
                .message_body(&bodies[0])
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("SQS send_message failed: {e}")))?;
        } else {
            for (chunk_idx, chunk) in bodies.chunks(10).enumerate() {
                let mut entries = Vec::with_capacity(chunk.len());
                for (off, body) in chunk.iter().enumerate() {
                    if let Ok(entry) = SendMessageBatchRequestEntry::builder()
                        .id(format!("seed-{}", chunk_idx * 10 + off))
                        .message_body(body)
                        .build()
                    {
                        entries.push(entry);
                    }
                }
                if !entries.is_empty() {
                    let resp = sqs
                        .send_message_batch()
                        .queue_url(target_queue_url)
                        .set_entries(Some(entries.clone()))
                        .send()
                        .await
                        .map_err(|e| {
                            ApiError::internal(format!("SQS send_message_batch failed: {e}"))
                        })?;
                    let failed_ids: HashSet<&str> =
                        resp.failed().iter().map(|f| f.id()).collect();
                    if !failed_ids.is_empty() {
                        for entry in &entries {
                            if failed_ids.contains(entry.id()) {
                                let _ = sqs
                                    .send_message()
                                    .queue_url(target_queue_url)
                                    .message_body(entry.message_body())
                                    .send()
                                    .await;
                            }
                        }
                    }
                }
            }
        }
        tracing::info!(
            job_id = %job_id,
            seed_paper = %primary_id,
            seeds = seeds.len(),
            dedicated_crawl_queue = !state.cfg.reference_crawl_queue_url.is_empty(),
            "reference_crawl_enqueued_sqs"
        );
    }

    Ok(Some(job))
}

pub async fn ingest_batch_reading_list(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<BatchIngestRequest>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let user = state.authenticate(&headers).await?;
    let mut text = payload.text.unwrap_or_default();
    if text.is_empty()
        && let Some(s3_key) = payload.s3_key.as_deref()
    {
        if !s3_key.starts_with("staging/") {
            return Err(ApiError::bad_request("Invalid staged S3 key."));
        }
        if state.cfg.papers_s3_bucket.is_empty() {
            return Err(ApiError::not_implemented(
                "Staged S3 reads are not enabled.",
            ));
        }
        let raw_opt = state.agent_storage.read_s3_object(s3_key).await;
        state.agent_storage.delete_s3_object(s3_key).await;
        let raw = raw_opt?.ok_or_else(|| ApiError::not_found("Staged S3 object not found."))?;
        text = String::from_utf8_lossy(&raw).into_owned();
    }
    if text.trim().is_empty() {
        return Err(ApiError::bad_request(
            "Either text or a valid staged s3_key is required.",
        ));
    }
    let job = create_and_enqueue_batch_job(
        &state,
        &text,
        &payload.filename,
        &user.user_id,
        payload.max_items.unwrap_or(500),
    )
    .await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub async fn upload_batch_reading_list(
    State(state): State<AppState>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let user = state.authenticate(&headers).await?;
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename = "reading-list.md".to_string();
    let mut max_items = 500usize;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("Invalid multipart payload: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "file" {
            if let Some(fname) = field.file_name()
                && !fname.is_empty()
            {
                filename = fname.to_string();
            }
            let bytes = field
                .bytes()
                .await
                .map_err(|e| ApiError::bad_request(format!("Failed reading upload: {e}")))?;
            file_bytes = Some(bytes.to_vec());
        } else if name == "max_items"
            && let Ok(txt) = field.text().await
            && let Ok(n) = txt.trim().parse::<usize>()
        {
            max_items = n.clamp(1, 500);
        }
    }

    let raw = file_bytes.ok_or_else(|| ApiError::unprocessable("Missing required 'file' field."))?;
    if raw.is_empty() {
        return Err(ApiError::bad_request("Uploaded file is empty."));
    }
    let text = String::from_utf8_lossy(&raw);
    let job =
        create_and_enqueue_batch_job(&state, &text, &filename, &user.user_id, max_items).await?;
    Ok((StatusCode::ACCEPTED, Json(job)))
}

pub async fn list_ingestion_jobs(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ListJobsQuery>,
) -> ApiResult<Json<Vec<Value>>> {
    let user = state.authenticate(&headers).await?;
    let capped = query.limit.clamp(1, 50);
    let jobs = if !state.verifier.enforce_auth() {
        let uid = if query.include_all {
            None
        } else {
            Some(user.user_id.as_str())
        };
        state.sessions.list_batch_jobs(capped, uid).await?
    } else {
        state
            .sessions
            .list_batch_jobs(capped, Some(&user.user_id))
            .await?
    };
    Ok(Json(jobs))
}

pub async fn get_ingestion_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let Some(job) = state.sessions.get_batch_job(&job_id, true).await? else {
        return Err(ApiError::not_found(format!(
            "Ingestion job '{job_id}' not found."
        )));
    };
    assert_job_owner(&job, &user, state.verifier.enforce_auth())?;
    Ok(Json(job))
}

pub async fn cancel_ingestion_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(job_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let Some(existing) = state.sessions.get_batch_job(&job_id, false).await? else {
        return Err(ApiError::not_found(format!(
            "Ingestion job '{job_id}' not found."
        )));
    };
    assert_job_owner(&existing, &user, state.verifier.enforce_auth())?;
    let Some(job) = state.sessions.cancel_batch_job(&job_id).await? else {
        return Err(ApiError::not_found(format!(
            "Ingestion job '{job_id}' not found."
        )));
    };
    Ok(Json(job))
}

pub async fn trigger_paper_reference_crawl(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
    body: Option<Json<ReferenceCrawlRequest>>,
) -> ApiResult<Json<Value>> {
    let user = state.require_admin(&headers).await?;
    let Some(doc) = state.agent_storage.get_paper_doc(&paper_id).await? else {
        return Err(ApiError::not_found(format!(
            "Paper '{paper_id}' not found."
        )));
    };
    let meta = doc.get("metadata").unwrap_or(&doc);
    let resolved_id = meta
        .get("paper_id")
        .and_then(|v| v.as_str())
        .unwrap_or(&paper_id);
    let resolved_title = meta.get("title").and_then(|v| v.as_str()).unwrap_or("");
    let req = body.map(|b| b.0).unwrap_or_default();
    let Some(job) = start_reference_crawl_job(
        &state,
        resolved_id,
        resolved_title,
        &user.user_id,
        req.max_depth,
        req.max_papers,
        req.max_refs_per_paper,
        &[],
        true,
    )
    .await?
    else {
        return Err(ApiError::internal("Failed to create reference crawl job."));
    };
    Ok(Json(job))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(id: &str) -> AuthenticatedUser {
        AuthenticatedUser {
            user_id: id.to_string(),
            email: String::new(),
            username: id.to_string(),
            groups: Vec::new(),
        }
    }

    #[test]
    fn job_owner_can_access_own_job() {
        let job = json!({"job_id": "j1", "user_id": "alice"});
        assert!(assert_job_owner(&job, &user("alice"), true).is_ok());
    }

    #[test]
    fn other_user_is_forbidden_from_someone_elses_job() {
        let job = json!({"job_id": "j1", "user_id": "alice"});
        let err = assert_job_owner(&job, &user("bob"), true).unwrap_err();
        assert_eq!(err.status, axum::http::StatusCode::FORBIDDEN);
    }
}

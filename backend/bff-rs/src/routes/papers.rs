use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use axum::Json;
use axum::extract::{Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as BASE64_STD, URL_SAFE};
use bytes::Bytes;
use futures::stream::{self, StreamExt};
use regex::Regex;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::agentcore::{batch_job_sse_response, sse_response_from_receiver};
use crate::auth::AuthenticatedUser;
use crate::ddb_storage::{now_ms, sanitize_paper_for_user};
use crate::error::{ApiError, ApiResult};
use crate::reading_list::{is_reading_list_document, is_text_reading_list_file};
use crate::routes::AppState;
use crate::routes::workspace::present_paper;
use crate::routes::jobs::{create_and_enqueue_batch_job, start_reference_crawl_job};

fn safe_filename_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^A-Za-z0-9._-]").expect("valid regex"))
}

#[derive(Debug, Deserialize)]
pub struct ListPapersQuery {
    #[serde(default = "default_papers_limit")]
    pub limit: usize,
    pub cursor: Option<String>,
    #[serde(default = "default_scope")]
    pub scope: String,
}

fn default_papers_limit() -> usize {
    100
}
fn default_scope() -> String {
    "all".into()
}

#[derive(Debug, Deserialize)]
pub struct SearchPapersQuery {
    #[serde(default)]
    pub q: String,
    #[serde(default = "default_search_limit")]
    pub limit: usize,
    #[serde(default = "default_scope")]
    pub scope: String,
    /// Leaves one paper out, to find papers related to it.
    #[serde(default)]
    pub exclude_paper_id: Option<String>,
}

fn default_search_limit() -> usize {
    10
}

#[derive(Debug, Deserialize)]
pub struct AutoCrawlQuery {
    pub auto_crawl: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct PresignedUploadRequest {
    pub filename: String,
    #[serde(default = "default_pdf_ct")]
    pub content_type: String,
}

fn default_pdf_ct() -> String {
    "application/pdf".into()
}

#[derive(Debug, Deserialize)]
pub struct AsyncIngestRequest {
    pub s3_key: Option<String>,
    pub url: Option<String>,
    #[serde(default = "default_paper_filename")]
    pub filename: String,
    pub content_type: Option<String>,
    pub title: Option<String>,
    pub auto_crawl: Option<bool>,
}

fn default_paper_filename() -> String {
    "paper.pdf".into()
}

#[derive(Debug, Deserialize)]
pub struct IngestStagedRequest {
    pub s3_key: String,
    pub filename: String,
    pub content_type: Option<String>,
    pub title: Option<String>,
    pub auto_crawl: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct BffPaperLinkRequest {
    pub url: String,
    pub title: Option<String>,
    pub auto_crawl: Option<bool>,
}

fn parse_optional_bool(raw: Option<&str>) -> Option<bool> {
    let text = raw?.trim().to_ascii_lowercase();
    match text.as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Reading a paper's references costs a model run per paper, so only an admin can ask for it.
/// Anyone else gets the server's setting; their own paper is still added.
async fn crawl_after_ingest(
    state: &AppState,
    user: &AuthenticatedUser,
    query_override: Option<bool>,
    body_override: Option<bool>,
) -> bool {
    match query_override.or(body_override) {
        Some(true) => state.cfg.auto_crawl_references || state.admins.is_admin(user).await,
        Some(false) => false,
        None => state.cfg.auto_crawl_references,
    }
}

fn safe_download_filename(meta: &Value) -> String {
    let raw = meta
        .get("filename")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| meta.get("title").and_then(|v| v.as_str()))
        .unwrap_or("paper");
    let leaf = raw.rsplit('/').next().unwrap_or(raw);
    let cleaned = safe_filename_re().replace_all(leaf, "_").to_string();
    let trimmed = cleaned.trim_matches('_');
    let base = if trimmed.is_empty() { "paper" } else { trimmed };
    let has_pdf = meta
        .get("has_raw_pdf")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if has_pdf && !base.to_ascii_lowercase().ends_with(".pdf") {
        format!("{base}.pdf")
    } else {
        base.to_string()
    }
}

fn extract_crawlable_papers(payload: &Value) -> Vec<(String, String)> {
    let mut raw_candidates = Vec::new();
    for key in ["papers", "ingested_papers"] {
        if let Some(arr) = payload.get(key).and_then(|v| v.as_array()) {
            for p in arr {
                if p.is_object() {
                    raw_candidates.push(p);
                }
            }
        }
    }
    if let Some(single) = payload.get("paper").filter(|v| v.is_object()) {
        raw_candidates.push(single);
    }

    let mut seen = HashSet::new();
    let mut seeds = Vec::new();
    for p in raw_candidates {
        let pid = p
            .get("paper_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if pid.is_empty() || !seen.insert(pid.to_string()) {
            continue;
        }
        let ct = p
            .get("content_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ct.starts_with("image/") {
            continue;
        }
        let title = p
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        seeds.push((pid.to_string(), title));
    }
    seeds
}

fn decode_papers_cursor(cursor: Option<&str>) -> usize {
    let raw = cursor.unwrap_or("").trim();
    if raw.is_empty() {
        return 0;
    }
    if let Ok(n) = raw.parse::<usize>() {
        return n;
    }
    let pad = (4 - (raw.len() % 4)) % 4;
    let padded = format!("{raw}{}", "=".repeat(pad));
    if let Ok(bytes) = URL_SAFE.decode(padded.as_bytes())
        && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
        && let Some(off) = val.get("offset").and_then(|v| v.as_u64())
    {
        return off as usize;
    }
    0
}

fn encode_papers_cursor(offset: usize) -> String {
    URL_SAFE.encode(format!(r#"{{"offset":{offset}}}"#).as_bytes())
}

fn invoke_upload_stream_with_auto_crawl(
    state: AppState,
    payload: Value,
    session_id: String,
    user_id: String,
    should_crawl: bool,
) -> Response {
    let mut upstream_rx = state
        .agentcore
        .invoke_stream_channel(payload, Some(&session_id));
    let (tx, rx) = mpsc::channel::<Bytes>(64);

    tokio::spawn(async move {
        let mut buffer = String::new();
        let mut crawl_handled = false;

        while let Some(chunk) = upstream_rx.recv().await {
            let text = String::from_utf8_lossy(&chunk);
            buffer.push_str(&text);

            while let Some(pos) = buffer.find("\n\n") {
                let frame = buffer[..pos].to_string();
                buffer.drain(..pos + 2);
                if frame.trim().is_empty() {
                    continue;
                }
                let data_lines: Vec<&str> = frame
                    .lines()
                    .filter_map(|ln| ln.strip_prefix("data:").map(str::trim_start))
                    .collect();

                let mut emitted_modified = false;
                if !data_lines.is_empty() && !crawl_handled {
                    let joined = data_lines.join("\n");
                    if let Ok(mut parsed) = serde_json::from_str::<Value>(&joined)
                        && parsed.get("type").and_then(|v| v.as_str()) == Some("done")
                        && parsed.get("status").and_then(|v| v.as_str()) == Some("ingested")
                    {
                        state.feed_cache.invalidate().await;
                        crawl_handled = true;
                        let seeds = if should_crawl {
                            extract_crawlable_papers(&parsed)
                        } else {
                            Vec::new()
                        };
                        if let Some((primary_id, primary_title)) = seeds.first() {
                            match start_reference_crawl_job(
                                &state,
                                primary_id,
                                primary_title,
                                &user_id,
                                None,
                                None,
                                None,
                                &seeds[1..],
                                false,
                            )
                            .await
                            {
                                Ok(Some(crawl_job)) => {
                                    let created_ev = json!({
                                        "type": "batch_job_created",
                                        "job": crawl_job,
                                        "timestamp_ms": now_ms(),
                                    });
                                    let _ = tx
                                        .send(Bytes::from(format!(
                                            "event: batch_job_created\ndata: {created_ev}\n\n"
                                        )))
                                        .await;
                                    if let Some(obj) = parsed.as_object_mut() {
                                        obj.insert("batch_job".into(), crawl_job);
                                    }
                                    let _ = tx
                                        .send(Bytes::from(format!(
                                            "event: done\ndata: {parsed}\n\n"
                                        )))
                                        .await;
                                    emitted_modified = true;
                                }
                                Ok(None) => {
                                    let notice_msg = format!(
                                        "Background reference crawl skipped: maximum active crawl limit ({} per user / {} global) reached.",
                                        state.cfg.crawl_max_active_jobs_per_user,
                                        state.cfg.crawl_max_active_jobs_global
                                    );
                                    let notice_ev = json!({
                                        "type": "crawl_skipped",
                                        "reason": "max_active_jobs_reached",
                                        "message": notice_msg,
                                        "max_active_per_user": state.cfg.crawl_max_active_jobs_per_user,
                                        "max_active_global": state.cfg.crawl_max_active_jobs_global,
                                        "timestamp_ms": now_ms(),
                                    });
                                    let _ = tx
                                        .send(Bytes::from(format!(
                                            "event: crawl_skipped\ndata: {notice_ev}\n\n"
                                        )))
                                        .await;
                                    if let Some(obj) = parsed.as_object_mut() {
                                        let mut warnings = obj
                                            .get("warnings")
                                            .and_then(|v| v.as_array())
                                            .cloned()
                                            .unwrap_or_default();
                                        warnings.push(Value::String(notice_msg));
                                        obj.insert("warnings".into(), Value::Array(warnings));
                                    }
                                    let _ = tx
                                        .send(Bytes::from(format!(
                                            "event: done\ndata: {parsed}\n\n"
                                        )))
                                        .await;
                                    emitted_modified = true;
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        paper_id = %primary_id,
                                        err = %err.detail,
                                        "auto_reference_crawl_trigger_failed"
                                    );
                                }
                            }
                        }
                    }
                }
                if !emitted_modified && tx.send(Bytes::from(format!("{frame}\n\n"))).await.is_err()
                {
                    return;
                }
            }
        }
        if !buffer.trim().is_empty() {
            let _ = tx.send(Bytes::from(buffer)).await;
        }
    });

    sse_response_from_receiver(rx)
}

pub async fn create_upload_url(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<PresignedUploadRequest>,
) -> ApiResult<Json<Value>> {
    state.authenticate(&headers).await?;
    if state.cfg.papers_s3_bucket.is_empty() {
        return Err(ApiError::not_implemented(
            "Direct S3 presigned upload is only enabled on AWS storage.",
        ));
    }
    let leaf = payload
        .filename
        .rsplit('/')
        .next()
        .unwrap_or(&payload.filename);
    let safe_name = {
        let cleaned = safe_filename_re().replace_all(leaf, "_").to_string();
        if cleaned.is_empty() {
            "paper.pdf".into()
        } else {
            cleaned
        }
    };
    let s3_key = format!("staging/{}/{safe_name}", Uuid::new_v4().simple());
    let ct = if payload.content_type.trim().is_empty() {
        "application/pdf".to_string()
    } else {
        payload.content_type
    };
    let upload_url = state
        .agent_storage
        .create_presigned_put(&s3_key, &ct, 900)
        .await?;
    Ok(Json(json!({
        "upload_url": upload_url,
        "s3_key": s3_key,
        "content_type": ct,
    })))
}

pub async fn enqueue_async_ingestion(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    Json(payload): Json<AsyncIngestRequest>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let user = state.authenticate(&headers).await?;
    if payload.s3_key.as_deref().unwrap_or("").is_empty()
        && payload.url.as_deref().unwrap_or("").is_empty()
    {
        return Err(ApiError::bad_request("Either s3_key or url is required."));
    }
    let Some(sqs) = &state.sqs else {
        return Err(ApiError::not_implemented(
            "Async ingestion queue (INGESTION_QUEUE_URL) is not enabled in this environment.",
        ));
    };
    if state.cfg.ingestion_queue_url.is_empty() {
        return Err(ApiError::not_implemented(
            "Async ingestion queue (INGESTION_QUEUE_URL) is not enabled in this environment.",
        ));
    }
    let job_id = Uuid::new_v4().simple().to_string();
    let effective_auto_crawl =
        crawl_after_ingest(&state, &user, query.auto_crawl, payload.auto_crawl).await;
    let body = json!({
        "job_id": job_id,
        "user_id": user.user_id,
        "s3_key": payload.s3_key,
        "url": payload.url,
        "filename": payload.filename,
        "content_type": payload.content_type,
        "title": payload.title,
        "auto_crawl": effective_auto_crawl,
        "enqueued_at_ms": now_ms(),
    })
    .to_string();
    sqs.send_message()
        .queue_url(&state.cfg.ingestion_queue_url)
        .message_body(body)
        .send()
        .await
        .map_err(|e| ApiError::internal(format!("SQS send_message failed: {e}")))?;

    Ok((
        StatusCode::ACCEPTED,
        Json(json!({ "status": "queued", "job_id": job_id })),
    ))
}

pub async fn ingest_staged_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    Json(payload): Json<IngestStagedRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    if !payload.s3_key.starts_with("staging/") {
        return Err(ApiError::bad_request("Invalid staged S3 key."));
    }
    let sid = format!("ingest-{}", Uuid::new_v4());
    let resp = state
        .agentcore
        .invoke_sync(
            &json!({
                "action": "ingest_s3",
                "user_id": user.user_id,
                "s3_key": payload.s3_key,
                "filename": payload.filename,
                "content_type": payload.content_type,
                "title": payload.title,
            }),
            Some(&sid),
        )
        .await?;
    let ing_status = resp
        .get("ingestion")
        .and_then(|i| i.get("status"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let Some(paper) = resp.get("paper").filter(|v| v.is_object()) else {
        let detail = resp
            .get("ingestion")
            .and_then(|i| i.get("message"))
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Upload ingestion failed.");
        return Err(ApiError::unprocessable(detail));
    };
    if ing_status != "ingested" {
        let detail = resp
            .get("ingestion")
            .and_then(|i| i.get("message"))
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Upload ingestion failed.");
        return Err(ApiError::unprocessable(detail));
    }

    state.feed_cache.invalidate().await;
    let saved_meta = sanitize_paper_for_user(paper.clone(), &user.user_id);
    if crawl_after_ingest(&state, &user, query.auto_crawl, payload.auto_crawl).await {
        let seeds = extract_crawlable_papers(&resp);
        if let Some((pid, title)) = seeds.first() {
            let _ = start_reference_crawl_job(
                &state,
                pid,
                title,
                &user.user_id,
                None,
                None,
                None,
                &seeds[1..],
                false,
            )
            .await;
        }
    }
    Ok(Json(saved_meta))
}

pub async fn ingest_staged_paper_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    Json(payload): Json<IngestStagedRequest>,
) -> ApiResult<Response> {
    let user = state.authenticate(&headers).await?;
    if !payload.s3_key.starts_with("staging/") {
        return Err(ApiError::bad_request("Invalid staged S3 key."));
    }
    if is_text_reading_list_file(&payload.filename, payload.content_type.as_deref())
        && !state.cfg.papers_s3_bucket.is_empty()
        && let Ok(Some(raw)) = state.agent_storage.read_s3_object(&payload.s3_key).await
    {
        let decoded = String::from_utf8_lossy(&raw);
        let (is_list, _) = is_reading_list_document(
            &decoded,
            &payload.filename,
            payload.content_type.as_deref(),
        );
        if is_list {
            state.agent_storage.delete_s3_object(&payload.s3_key).await;
            let job =
                create_and_enqueue_batch_job(&state, &decoded, &payload.filename, &user.user_id, 500)
                    .await?;
            return Ok(batch_job_sse_response(job));
        }
    }

    let should_crawl =
        crawl_after_ingest(&state, &user, query.auto_crawl, payload.auto_crawl).await;
    Ok(invoke_upload_stream_with_auto_crawl(
        state,
        json!({
            "action": "ingest_s3",
            "user_id": user.user_id,
            "s3_key": payload.s3_key,
            "filename": payload.filename,
            "content_type": payload.content_type,
            "title": payload.title,
        }),
        format!("ingest-{}", Uuid::new_v4()),
        user.user_id,
        should_crawl,
    ))
}

async fn read_upload_multipart(
    mut multipart: Multipart,
) -> ApiResult<(Vec<u8>, String, Option<String>, Option<String>, Option<bool>)> {
    let mut raw_bytes: Option<Vec<u8>> = None;
    let mut filename = "paper.pdf".to_string();
    let mut content_type: Option<String> = None;
    let mut title: Option<String> = None;
    let mut form_auto_crawl: Option<bool> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(format!("Invalid multipart payload: {e}")))?
    {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(f) = field.file_name()
                    && !f.is_empty()
                {
                    filename = f.to_string();
                }
                content_type = field.content_type().map(|s| s.to_string());
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError::bad_request(format!("Failed reading upload: {e}")))?;
                raw_bytes = Some(bytes.to_vec());
            }
            "title" => {
                if let Ok(t) = field.text().await
                    && !t.is_empty()
                {
                    title = Some(t);
                }
            }
            "auto_crawl" => {
                if let Ok(t) = field.text().await {
                    form_auto_crawl = parse_optional_bool(Some(&t));
                }
            }
            _ => {}
        }
    }

    let bytes = raw_bytes.ok_or_else(|| ApiError::unprocessable("Missing required 'file' field."))?;
    if bytes.is_empty() {
        return Err(ApiError::bad_request("Uploaded paper content is empty."));
    }
    Ok((bytes, filename, content_type, title, form_auto_crawl))
}

pub async fn upload_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    multipart: Multipart,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let (raw_bytes, filename, content_type, title, form_auto_crawl) =
        read_upload_multipart(multipart).await?;
    let sid = format!("upload-{}", Uuid::new_v4());
    let resp = state
        .agentcore
        .invoke_sync(
            &json!({
                "action": "ingest_upload",
                "user_id": user.user_id,
                "filename": filename,
                "content_type": content_type,
                "title": title,
                "file_b64": BASE64_STD.encode(&raw_bytes),
            }),
            Some(&sid),
        )
        .await?;
    let ing_status = resp
        .get("ingestion")
        .and_then(|i| i.get("status"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let Some(paper) = resp.get("paper").filter(|v| v.is_object()) else {
        let detail = resp
            .get("ingestion")
            .and_then(|i| i.get("message"))
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Upload ingestion failed.");
        return Err(ApiError::unprocessable(detail));
    };
    if ing_status != "ingested" {
        let detail = resp
            .get("ingestion")
            .and_then(|i| i.get("message"))
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Upload ingestion failed.");
        return Err(ApiError::unprocessable(detail));
    }

    state.feed_cache.invalidate().await;
    let saved_meta = sanitize_paper_for_user(paper.clone(), &user.user_id);
    if crawl_after_ingest(&state, &user, query.auto_crawl, form_auto_crawl).await {
        let seeds = extract_crawlable_papers(&resp);
        if let Some((pid, stitle)) = seeds.first() {
            let _ = start_reference_crawl_job(
                &state,
                pid,
                stitle,
                &user.user_id,
                None,
                None,
                None,
                &seeds[1..],
                false,
            )
            .await;
        }
    }
    Ok(Json(saved_meta))
}

pub async fn upload_paper_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    multipart: Multipart,
) -> ApiResult<Response> {
    let user = state.authenticate(&headers).await?;
    let (raw_bytes, filename, content_type, title, form_auto_crawl) =
        read_upload_multipart(multipart).await?;

    if is_text_reading_list_file(&filename, content_type.as_deref()) {
        let decoded = String::from_utf8_lossy(&raw_bytes);
        let (is_list, _) = is_reading_list_document(&decoded, &filename, content_type.as_deref());
        if is_list {
            let job =
                create_and_enqueue_batch_job(&state, &decoded, &filename, &user.user_id, 500).await?;
            return Ok(batch_job_sse_response(job));
        }
    }

    let should_crawl =
        crawl_after_ingest(&state, &user, query.auto_crawl, form_auto_crawl).await;
    Ok(invoke_upload_stream_with_auto_crawl(
        state,
        json!({
            "action": "ingest_upload",
            "user_id": user.user_id,
            "filename": filename,
            "content_type": content_type,
            "title": title,
            "file_b64": BASE64_STD.encode(&raw_bytes),
        }),
        format!("upload-{}", Uuid::new_v4()),
        user.user_id,
        should_crawl,
    ))
}

pub async fn add_paper_link(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    Json(payload): Json<BffPaperLinkRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    if payload.url.len() < 8 || payload.url.len() > 2048 {
        return Err(ApiError::unprocessable(
            "url must be between 8 and 2048 characters.",
        ));
    }
    let sid = format!("link-{}", Uuid::new_v4());
    let resp = state
        .agentcore
        .invoke_sync(
            &json!({
                "action": "ingest_link",
                "user_id": user.user_id,
                "url": payload.url,
                "title": payload.title,
            }),
            Some(&sid),
        )
        .await?;
    let ing_status = resp
        .get("ingestion")
        .and_then(|i| i.get("status"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let Some(paper) = resp.get("paper").filter(|v| v.is_object()) else {
        let detail = resp
            .get("ingestion")
            .and_then(|i| i.get("message"))
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Link ingestion failed.");
        return Err(ApiError::unprocessable(detail));
    };
    if ing_status != "ingested" {
        let detail = resp
            .get("ingestion")
            .and_then(|i| i.get("message"))
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Link ingestion failed.");
        return Err(ApiError::unprocessable(detail));
    }

    state.feed_cache.invalidate().await;
    let saved_meta = sanitize_paper_for_user(paper.clone(), &user.user_id);
    if crawl_after_ingest(&state, &user, query.auto_crawl, payload.auto_crawl).await {
        let seeds = extract_crawlable_papers(&resp);
        if let Some((pid, stitle)) = seeds.first() {
            let _ = start_reference_crawl_job(
                &state,
                pid,
                stitle,
                &user.user_id,
                None,
                None,
                None,
                &seeds[1..],
                false,
            )
            .await;
        }
    }
    Ok(Json(saved_meta))
}

pub async fn add_paper_link_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AutoCrawlQuery>,
    Json(payload): Json<BffPaperLinkRequest>,
) -> ApiResult<Response> {
    let user = state.authenticate(&headers).await?;
    if payload.url.len() < 8 || payload.url.len() > 2048 {
        return Err(ApiError::unprocessable(
            "url must be between 8 and 2048 characters.",
        ));
    }
    let should_crawl =
        crawl_after_ingest(&state, &user, query.auto_crawl, payload.auto_crawl).await;
    Ok(invoke_upload_stream_with_auto_crawl(
        state,
        json!({
            "action": "ingest_link",
            "user_id": user.user_id,
            "url": payload.url,
            "title": payload.title,
        }),
        format!("link-{}", Uuid::new_v4()),
        user.user_id,
        should_crawl,
    ))
}

pub async fn list_papers(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ListPapersQuery>,
) -> ApiResult<Response> {
    let user = state.authenticate(&headers).await?;
    let (mut all_papers, choices) = tokio::try_join!(
        state.agent_storage.list_all_papers_meta(),
        state.sessions.list_workspace_choices(&user.user_id),
    )?;
    let total_all = all_papers.len();

    if query.scope == "mine" {
        all_papers.retain(|p| {
            p.get("added_by_user_ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().any(|x| x.as_str() == Some(user.user_id.as_str())))
                .unwrap_or(false)
        });
    }

    let limit = query.limit.clamp(1, 500);
    let offset = decode_papers_cursor(query.cursor.as_deref());
    let has_more = all_papers.len() > offset + limit;
    let page: Vec<Value> = all_papers
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|p| present_paper(p, &user.user_id, &choices))
        .collect();

    let mut resp_headers = HeaderMap::new();
    if has_more
        && let Ok(val) = HeaderValue::from_str(&encode_papers_cursor(offset + limit))
    {
        resp_headers.insert(HeaderName::from_static("x-next-cursor"), val);
    }
    if query.scope == "all"
        && let Ok(val) = HeaderValue::from_str(&total_all.to_string())
    {
        resp_headers.insert(HeaderName::from_static("x-total-count"), val);
    }

    Ok((StatusCode::OK, resp_headers, Json(page)).into_response())
}

/// The best matching papers in order. Several passages of one paper count once, so a long paper
/// cannot crowd out the others.
pub fn distinct_paper_ids(hits: &[Value], limit: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    hits.iter()
        .filter_map(|hit| hit.get("paper_id").and_then(Value::as_str))
        .filter(|id| !id.is_empty() && seen.insert(*id))
        .take(limit)
        .map(str::to_string)
        .collect()
}

pub async fn search_papers(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<SearchPapersQuery>,
) -> ApiResult<Json<Vec<Value>>> {
    let user = state.authenticate(&headers).await?;
    let max_results = query.limit.clamp(1, 50);
    let cleaned = query.q.trim();
    let choices = state
        .sessions
        .list_workspace_choices(&user.user_id)
        .await?;

    if cleaned.is_empty() {
        let mut all = state.agent_storage.list_all_papers_meta().await?;
        if query.scope == "mine" {
            all.retain(|p| {
                p.get("added_by_user_ids")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().any(|x| x.as_str() == Some(user.user_id.as_str())))
                    .unwrap_or(false)
            });
        }
        let results: Vec<Value> = all
            .into_iter()
            .take(max_results)
            .map(|p| {
                json!({
                    "paper": present_paper(p, &user.user_id, &choices),
                    "match_field": "",
                    "snippet": "",
                })
            })
            .collect();
        return Ok(Json(results));
    }

    let trace = state
        .qdrant
        .execute_rag_search_trace(
            cleaned,
            "hybrid",
            max_results,
            None,
            query.exclude_paper_id.as_ref().map(std::slice::from_ref),
            "ui_search",
        )
        .await?;
    let hits: Vec<Value> = trace
        .get("rrf_results")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    // Other users' papers are dropped further down, so "mine" must not be cut short here.
    let wanted = if query.scope == "mine" { usize::MAX } else { max_results };
    let ordered_ids = distinct_paper_ids(&hits, wanted);
    if ordered_ids.is_empty() {
        return Ok(Json(Vec::new()));
    }

    let storage = state.agent_storage.clone();
    let fetched: Vec<Option<Value>> = stream::iter(ordered_ids)
        .map(move |pid: String| {
            let st = storage.clone();
            async move { st.get_paper_meta(&pid).await.ok().flatten() }
        })
        .buffer_unordered(16)
        .collect()
        .await;

    let mut by_id: HashMap<String, Value> = HashMap::new();
    for meta in fetched.into_iter().flatten() {
        if let Some(pid) = meta.get("paper_id").and_then(|v| v.as_str()) {
            by_id.insert(pid.to_string(), meta);
        }
    }

    let mut sanitized = Vec::new();
    let mut emitted = HashSet::new();
    for hit in hits {
        let pid = hit
            .get("paper_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if pid.is_empty() || !emitted.insert(pid.clone()) {
            continue;
        }
        let Some(paper) = by_id.get(&pid) else {
            continue;
        };
        if query.scope == "mine" {
            let is_mine = paper
                .get("added_by_user_ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().any(|x| x.as_str() == Some(user.user_id.as_str())))
                .unwrap_or(false);
            if !is_mine {
                continue;
            }
        }
        let content = hit
            .get("snippet")
            .or_else(|| hit.get("content_preview"))
            .or_else(|| hit.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let compact = content.split_whitespace().collect::<Vec<_>>().join(" ");
        let snippet = if compact.chars().count() > 220 {
            format!("{}...", compact.chars().take(220).collect::<String>())
        } else {
            compact
        };
        let chunk_type = hit
            .get("chunk_type")
            .and_then(|v| v.as_str())
            .unwrap_or("semantic_vector");
        let sources = hit
            .get("sources")
            .or_else(|| hit.get("retrieval_sources"))
            .cloned()
            .unwrap_or_else(|| json!(["vector"]));
        let score = hit
            .get("rrf_score")
            .or_else(|| hit.get("score"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        sanitized.push(json!({
            "paper": present_paper(paper.clone(), &user.user_id, &choices),
            "match_field": chunk_type,
            "retrieval_sources": sources,
            "snippet": snippet,
            "score": score,
        }));
    }

    Ok(Json(sanitized))
}

pub async fn get_paper_document(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let Some(doc) = state.agent_storage.get_paper_doc(&paper_id).await? else {
        return Err(ApiError::not_found(format!(
            "Paper '{paper_id}' not found."
        )));
    };
    let meta = doc.get("metadata").cloned().unwrap_or_else(|| json!({}));
    let filename = safe_download_filename(&meta);
    let raw_key = meta
        .get("raw_storage_key")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let content_type = meta
        .get("content_type")
        .and_then(|v| v.as_str())
        .unwrap_or("application/pdf")
        .to_string();
    let has_raw_pdf = meta
        .get("has_raw_pdf")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let has_raw_file = !raw_key.is_empty() || has_raw_pdf;

    let download_url = if !raw_key.is_empty() && !state.cfg.papers_s3_bucket.is_empty() {
        state
            .agent_storage
            .create_presigned_get(&raw_key, &content_type, &filename, 900)
            .await
            .ok()
    } else {
        None
    };

    let pid = meta
        .get("paper_id")
        .and_then(|v| v.as_str())
        .unwrap_or(&paper_id)
        .to_string();
    let visual_assets: Vec<Value> = doc
        .get("visual_assets")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|a| {
                    let aid = a.get("asset_id").and_then(|v| v.as_str()).unwrap_or("");
                    json!({
                        "asset_id": aid,
                        "paper_id": pid,
                        "page_number": a.get("page_number").cloned().unwrap_or(json!(1)),
                        "kind": a.get("kind").cloned().unwrap_or(json!("figure")),
                        "mime_type": a.get("mime_type").cloned().unwrap_or(json!("image/png")),
                        "width": a.get("width").cloned().unwrap_or(json!(0)),
                        "height": a.get("height").cloned().unwrap_or(json!(0)),
                        "caption": a.get("caption").cloned().unwrap_or(json!("")),
                        "bbox": a.get("bbox").cloned().unwrap_or(json!([])),
                        "markdown_table": a.get("markdown_table").cloned().unwrap_or(json!("")),
                        "image_url": format!("/api/papers/{pid}/visuals/{aid}"),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let pages: Vec<Value> = doc
        .get("pages")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|p| {
                    json!({
                        "page_number": p.get("page_number").cloned().unwrap_or(json!(1)),
                        "text": p.get("text").cloned().unwrap_or(json!("")),
                        "blocks": p.get("blocks").cloned().unwrap_or(json!([])),
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let sanitized_meta = sanitize_paper_for_user(meta, &user.user_id);

    Ok(Json(json!({
        "metadata": sanitized_meta,
        "filename": filename,
        "content_type": content_type,
        "has_raw_file": has_raw_file,
        "has_raw_pdf": has_raw_pdf,
        "download_url": download_url,
        "pages": pages,
        "visual_assets": visual_assets,
        "full_text": doc.get("full_text").cloned().unwrap_or(json!("")),
    })))
}

pub async fn get_paper_file(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Response> {
    state.authenticate(&headers).await?;
    let Some(doc) = state.agent_storage.get_paper_doc(&paper_id).await? else {
        return Err(ApiError::not_found(format!(
            "Paper '{paper_id}' not found."
        )));
    };
    let meta = doc.get("metadata").unwrap_or(&doc);
    let filename = safe_download_filename(meta)
        .replace(['"', '\r', '\n'], "");
    let has_raw_pdf = meta
        .get("has_raw_pdf")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let media_type = meta
        .get("content_type")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(if has_raw_pdf {
            "application/pdf"
        } else {
            "text/plain; charset=utf-8"
        });
    let raw_key = meta
        .get("raw_storage_key")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    if !raw_key.is_empty() && !state.cfg.papers_s3_bucket.is_empty() {
        match state
            .agent_storage
            .create_presigned_get(raw_key, media_type, &filename, 300)
            .await
        {
            Ok(presigned_url) => {
                return Ok((
                    StatusCode::TEMPORARY_REDIRECT,
                    [
                        (header::LOCATION, presigned_url),
                        (header::CACHE_CONTROL, "private, no-store".to_string()),
                    ],
                )
                    .into_response());
            }
            Err(err) => {
                tracing::warn!(
                    paper_id = %paper_id,
                    err = %err.detail,
                    "presigned_file_redirect_failed; falling back to raw bytes"
                );
            }
        }
    }

    // The id of a merged copy leads to the record of the paper that was kept.
    let stored_id = meta
        .get("paper_id")
        .and_then(|v| v.as_str())
        .unwrap_or(&paper_id);
    if let Some(raw_bytes) = state.agent_storage.get_paper_raw_bytes(stored_id).await? {
        return Ok((
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, media_type.to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("inline; filename=\"{filename}\""),
                ),
                (header::CACHE_CONTROL, "private, max-age=300".to_string()),
            ],
            raw_bytes,
        )
            .into_response());
    }

    let full_text = doc
        .get("full_text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .as_bytes()
        .to_vec();
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/plain; charset=utf-8".to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("inline; filename=\"{filename}\""),
            ),
            (header::CACHE_CONTROL, "private, max-age=300".to_string()),
        ],
        full_text,
    )
        .into_response())
}

pub async fn get_paper_visual(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((paper_id, asset_id)): Path<(String, String)>,
) -> ApiResult<Response> {
    state.authenticate(&headers).await?;
    let Some(bytes) = state
        .agent_storage
        .get_visual_bytes(&paper_id, &asset_id)
        .await?
    else {
        return Err(ApiError::not_found(format!(
            "Visual asset '{asset_id}' for paper '{paper_id}' not found."
        )));
    };
    let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        "image/jpeg"
    } else if bytes.starts_with(b"RIFF") && bytes.len() >= 12 && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else {
        "image/png"
    };
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, mime),
            (header::CACHE_CONTROL, "private, max-age=3600"),
        ],
        bytes,
    )
        .into_response())
}

pub async fn delete_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let Some(meta) = state.agent_storage.get_paper_meta(&paper_id).await? else {
        return Err(ApiError::not_found(format!(
            "Paper '{paper_id}' not found."
        )));
    };

    if state.verifier.enforce_auth() {
        let mut owners = HashSet::new();
        if let Some(arr) = meta.get("added_by_user_ids").and_then(|v| v.as_array()) {
            for uid in arr {
                if let Some(s) = uid.as_str() {
                    let t = s.trim();
                    if !t.is_empty() {
                        owners.insert(t.to_string());
                    }
                }
            }
        }
        for attr in ["uploaded_by", "user_id"] {
            if let Some(s) = meta.get(attr).and_then(|v| v.as_str()) {
                let t = s.trim();
                if !t.is_empty() {
                    owners.insert(t.to_string());
                }
            }
        }
        if !owners.is_empty() && !owners.contains(&user.user_id) {
            return Err(ApiError::forbidden(
                "Forbidden: only the user who added this paper can delete it.",
            ));
        }
    }

    state
        .agent_storage
        .delete_paper_records(&paper_id, &meta)
        .await?;
    let _ = state.qdrant.delete_paper(&paper_id).await;
    let _ = state.sessions.delete_facts_for_paper(&paper_id).await;
    state.feed_cache.invalidate().await;

    Ok(Json(json!({
        "deleted": true,
        "paper_id": paper_id,
    })))
}

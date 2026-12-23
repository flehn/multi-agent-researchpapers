use std::collections::HashSet;

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::agentcore::normalize_runtime_session_id;
use crate::ddb_storage::default_interest_profile;
use crate::error::{ApiError, ApiResult};
use crate::feed::{
    FeedCategory, RankFeedOptions, apply_fact_feedback, apply_topic_signals,
    compute_available_domains, decode_feed_cursor, encode_feed_cursor, extract_topics_from_paper,
    rank_feed_facts, remove_interest_from_profile, update_interest_in_profile,
};
use crate::routes::AppState;

#[derive(Debug, Deserialize)]
pub struct FeedQuery {
    pub topic: Option<String>,
    pub theme: Option<String>,
    pub domain: Option<String>,
    pub category: Option<FeedCategory>,
    pub q: Option<String>,
    #[serde(default)]
    pub saved_only: bool,
    pub include_unverified: Option<bool>,
    #[serde(default)]
    pub include_superseded: bool,
    #[serde(default = "default_feed_limit")]
    pub limit: usize,
    pub cursor: Option<String>,
    #[serde(default)]
    pub refresh: bool,
}

fn default_feed_limit() -> usize {
    20
}

#[derive(Debug, Deserialize)]
pub struct BackfillFactsRequest {
    #[serde(default)]
    pub paper_ids: Option<Vec<String>>,
    #[serde(default = "default_backfill_limit")]
    pub limit: i64,
    #[serde(default)]
    pub force: bool,
}

fn default_backfill_limit() -> i64 {
    25
}

#[derive(Debug, Deserialize)]
pub struct FactFeedbackRequest {
    pub action: String,
}

#[derive(Debug, Deserialize)]
pub struct AddInterestRequest {
    pub label: String,
    #[serde(default)]
    pub pinned: bool,
}

#[derive(Debug, Deserialize)]
pub struct UpdateInterestRequest {
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub muted: Option<bool>,
}

pub async fn get_feed(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<FeedQuery>,
) -> ApiResult<Response> {
    let user = state.authenticate_optional(&headers).await?;
    let snap = state
        .feed_cache
        .get_or_refresh(&state.agent_storage, &state.sessions, query.refresh)
        .await?;

    let (cache_control, profile) = if let Some(u) = &user {
        let mut prof = state.sessions.get_interest_profile(&u.user_id).await?;
        let has_interests = prof
            .get("interests")
            .and_then(|v| v.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        if !has_interests && !snap.paper_ids.is_empty()
            && let Ok(papers) = state.agent_storage.list_all_papers_meta().await {
                let mut seed_topics = Vec::new();
                let mut seen = HashSet::new();
                for p in papers.iter().take(12) {
                    let is_mine = p
                        .get("added_by_user_ids")
                        .and_then(|v| v.as_array())
                        .map(|a| a.iter().any(|x| x.as_str() == Some(u.user_id.as_str())))
                        .unwrap_or(false);
                    if is_mine {
                        for t in extract_topics_from_paper(p) {
                            if seen.insert(t.clone()) {
                                seed_topics.push(t);
                            }
                        }
                    }
                }
                if !seed_topics.is_empty() {
                    seed_topics.truncate(10);
                    prof = apply_topic_signals(&prof, &seed_topics, "paper", 0.9, None, None);
                    let _ = state.sessions.save_interest_profile(&u.user_id, &prof).await;
                }
            }
        ("private, no-store", prof)
    } else {
        (
            "public, max-age=15, stale-while-revalidate=60",
            default_interest_profile(),
        )
    };

    let verified_count = snap
        .facts
        .iter()
        .filter(|f| {
            let v_ok = f
                .get("verification_status")
                .and_then(|v| v.as_str())
                == Some("verified");
            let status_ok = query.include_superseded
                || f.get("fact_status").and_then(|v| v.as_str()).unwrap_or("active") != "superseded";
            v_ok && status_ok
        })
        .count();

    let papers_with_facts_ids: HashSet<&str> = snap
        .facts
        .iter()
        .filter_map(|f| f.get("paper_id").and_then(|v| v.as_str()))
        .collect();
    let papers_with_facts = snap
        .paper_ids
        .iter()
        .filter(|pid| papers_with_facts_ids.contains(pid.as_str()))
        .count();
    let effective_include_unverified = query.include_unverified.unwrap_or(verified_count == 0);
    let available_domains = compute_available_domains(
        &snap.facts,
        effective_include_unverified,
        query.include_superseded,
    );

    let cleaned_theme = query.theme.as_deref().unwrap_or("").trim().to_ascii_lowercase();
    let filtered_facts: Vec<Value>;
    let candidates: &[Value] = if !cleaned_theme.is_empty() && cleaned_theme != "all" {
        filtered_facts = snap
            .facts
            .iter()
            .filter(|f| {
                f.get("visual_theme")
                    .and_then(|v| v.as_str())
                    .map(|s| s.eq_ignore_ascii_case(&cleaned_theme))
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        &filtered_facts
    } else {
        snap.facts.as_slice()
    };

    let page_size = query.limit.clamp(1, 100);
    let offset = decode_feed_cursor(query.cursor.as_deref())?;
    let ranked = rank_feed_facts(
        candidates,
        &profile,
        &RankFeedOptions {
            domain: query.domain.as_deref(),
            category: query.category,
            topic_filter: query.topic.as_deref(),
            query: query.q.as_deref(),
            saved_only: if user.is_some() { query.saved_only } else { false },
            include_unverified: effective_include_unverified,
            include_superseded: query.include_superseded,
            // Someone who saved two facts of a paper expects to find both.
            one_per_paper: !(query.saved_only && user.is_some()),
            limit: offset + page_size + 1,
            now_ms: snap.fetched_at_ms,
        },
    );

    let has_more = ranked.len() > offset + page_size;
    let page_items: Vec<Value> = ranked.into_iter().skip(offset).take(page_size).collect();
    let next_cursor = if has_more {
        Some(encode_feed_cursor(offset + page_size))
    } else {
        None
    };

    let body = json!({
        "items": page_items,
        "profile": profile,
        "available_domains": available_domains,
        "total_verified_facts": verified_count,
        "papers_total": snap.paper_ids.len(),
        "papers_with_facts": papers_with_facts,
        "papers_needing_backfill": snap.paper_ids.len().saturating_sub(papers_with_facts),
        "next_cursor": next_cursor,
        "has_more": has_more,
    });

    Ok((
        StatusCode::OK,
        [(header::CACHE_CONTROL, cache_control)],
        Json(body),
    )
        .into_response())
}

#[derive(Debug, Deserialize)]
pub struct PaperFactsQuery {
    #[serde(default = "default_paper_facts_limit")]
    pub limit: usize,
    #[serde(default)]
    pub refresh: bool,
    /// Signed-in users only: also read the paper's own stored facts, bypassing the feed cache.
    #[serde(default)]
    pub live: bool,
}

fn default_paper_facts_limit() -> usize {
    50
}

pub async fn get_paper_facts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
    Query(query): Query<PaperFactsQuery>,
) -> ApiResult<Response> {
    let cleaned = paper_id.trim();
    if cleaned.is_empty() || cleaned.len() > 128 {
        return Err(ApiError::bad_request("Invalid paper_id."));
    }
    let user = state.authenticate_optional(&headers).await?;
    let snap = state
        .feed_cache
        .get_or_refresh(&state.agent_storage, &state.sessions, query.refresh)
        .await?;
    let (cache_control, profile) = if let Some(u) = &user {
        let prof = state.sessions.get_interest_profile(&u.user_id).await?;
        ("private, no-store", Some(prof))
    } else {
        ("public, max-age=15, stale-while-revalidate=60", None)
    };
    // Includes rejected facts, so a count above zero means that extraction has finished.
    let mut stored_fact_count = None;
    let live_facts = if query.live && user.is_some() {
        let stored = state.sessions.list_facts_for_paper(cleaned).await?;
        stored_fact_count = Some(stored.len());
        Some(crate::fact_share::merge_facts(stored, &snap.facts))
    } else {
        None
    };
    let items = crate::fact_share::list_related_facts_for_paper(
        cleaned,
        live_facts.as_deref().unwrap_or(&snap.facts),
        profile.as_ref(),
        query.limit,
    );
    let body = json!({
        "paper_id": cleaned,
        "total": items.len(),
        "items": items,
        "stored_fact_count": stored_fact_count,
    });
    Ok((
        StatusCode::OK,
        [(header::CACHE_CONTROL, cache_control)],
        Json(body),
    )
        .into_response())
}

pub async fn backfill_feed_facts(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Option<Json<BackfillFactsRequest>>,
) -> ApiResult<Json<Value>> {
    let req = body.map(|b| b.0).unwrap_or(BackfillFactsRequest {
        paper_ids: None,
        limit: 25,
        force: false,
    });
    // Overwriting facts that everyone sees is for admins only.
    let user = if req.force {
        state.require_admin(&headers).await?
    } else {
        state.authenticate(&headers).await?
    };
    let session_id = normalize_runtime_session_id(Some(&format!(
        "backfill-{}",
        &Uuid::new_v4().simple().to_string()[..12]
    )));
    let resp = state
        .agentcore
        .invoke_sync(
            &json!({
                "action": "backfill_facts",
                "user_id": user.user_id,
                "session_id": session_id,
                "paper_ids": req.paper_ids,
                "metadata": {
                    "limit": req.limit.clamp(1, 200),
                    "force": req.force,
                },
            }),
            Some(&session_id),
        )
        .await?;
    if let Some(err) = resp.get("error").and_then(|v| v.as_str())
        && !err.is_empty()
    {
        return Err(ApiError::bad_gateway(err));
    }
    state.feed_cache.invalidate().await;
    if let Some(bf) = resp.get("backfill").filter(|v| v.is_object()) {
        return Ok(Json(bf.clone()));
    }
    Ok(Json(json!({
        "papers_scanned": 0,
        "papers_processed": 0,
        "papers_skipped_existing": 0,
        "facts_created": 0,
        "facts_verified": 0,
        "facts_rejected": 0,
        "errors": [],
    })))
}

pub async fn feed_fact_feedback(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(fact_id): Path<String>,
    Json(payload): Json<FactFeedbackRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    if !matches!(
        payload.action.as_str(),
        "save" | "unsave" | "like" | "unlike" | "dismiss"
    ) {
        return Err(ApiError::unprocessable("Invalid feedback action."));
    }
    let Some(fact) = state.sessions.get_fact(&fact_id).await? else {
        return Err(ApiError::not_found(format!("Fact '{fact_id}' not found.")));
    };
    state.feed_cache.invalidate().await;
    let profile = state.sessions.get_interest_profile(&user.user_id).await?;
    let updated = apply_fact_feedback(&profile, &fact, &payload.action);
    state
        .sessions
        .save_interest_profile(&user.user_id, &updated)
        .await?;
    Ok(Json(updated))
}

#[derive(Debug, Deserialize)]
pub struct ChallengeFactRequest {
    #[serde(default = "default_true")]
    pub include_external: bool,
}

fn default_true() -> bool {
    true
}

pub async fn challenge_feed_fact(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(fact_id): Path<String>,
    body: Option<Json<ChallengeFactRequest>>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let Some(_existing) = state.sessions.get_fact(&fact_id).await? else {
        return Err(ApiError::not_found(format!("Fact '{fact_id}' not found.")));
    };
    let include_external = body.map(|b| b.0.include_external).unwrap_or(true);
    let session_id = normalize_runtime_session_id(Some(&format!(
        "challenge-{}-{}",
        fact_id.chars().take(12).collect::<String>(),
        &Uuid::new_v4().simple().to_string()[..8]
    )));
    let resp = state
        .agentcore
        .invoke_sync(
            &json!({
                "action": "challenge_facts",
                "fact_id": fact_id,
                "user_id": user.user_id,
                "session_id": session_id,
                "metadata": {
                    "include_external": include_external,
                    "trigger": "user_requested",
                },
            }),
            Some(&session_id),
        )
        .await?;
    if let Some(err) = resp.get("error").and_then(|v| v.as_str())
        && !err.is_empty()
    {
        return Err(ApiError::bad_gateway(err));
    }
    state.feed_cache.invalidate().await;
    if let Some(ch) = resp.get("challenge_facts").filter(|v| v.is_object()) {
        return Ok(Json(ch.clone()));
    }
    Ok(Json(json!({
        "fact_id": fact_id,
        "facts_checked": 0,
        "facts_updated": 0,
        "new_challenges_added": 0,
    })))
}

pub async fn get_interests(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let profile = state.sessions.get_interest_profile(&user.user_id).await?;
    Ok(Json(profile))
}

pub async fn add_interest(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<AddInterestRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let len = payload.label.trim().len();
    if !(2..=64).contains(&len) {
        return Err(ApiError::unprocessable(
            "label length must be between 2 and 64 characters.",
        ));
    }
    let profile = state.sessions.get_interest_profile(&user.user_id).await?;
    let updated = apply_topic_signals(
        &profile,
        &[payload.label],
        "explicit",
        2.0,
        Some(payload.pinned),
        Some(false),
    );
    state
        .sessions
        .save_interest_profile(&user.user_id, &updated)
        .await?;
    Ok(Json(updated))
}

pub async fn update_interest(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(slug): Path<String>,
    Json(payload): Json<UpdateInterestRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let profile = state.sessions.get_interest_profile(&user.user_id).await?;
    let updated = update_interest_in_profile(&profile, &slug, payload.pinned, payload.muted);
    state
        .sessions
        .save_interest_profile(&user.user_id, &updated)
        .await?;
    Ok(Json(updated))
}

pub async fn delete_interest(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(slug): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let profile = state.sessions.get_interest_profile(&user.user_id).await?;
    let updated = remove_interest_from_profile(&profile, &slug);
    state
        .sessions
        .save_interest_profile(&user.user_id, &updated)
        .await?;
    Ok(Json(updated))
}

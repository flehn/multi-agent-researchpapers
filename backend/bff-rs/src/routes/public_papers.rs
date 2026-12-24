//! Papers as anyone can see them, signed in or not: the start page's newest papers and search, and
//! the shared page of one paper. Only `sanitize_public_study` fields leave here, never uploader ids
//! or passages of the full text.

use std::collections::{HashMap, HashSet};

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::future::try_join_all;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::auth::check_origin;
use crate::error::{ApiError, ApiResult};
use crate::fact_share::{
    collect_study_refs, fact_count_label, inject_share_head, list_related_facts_for_paper,
    merge_facts, render_paper_og_png, resolve_public_origin, sanitize_public_study, share_headline,
    share_meta_block, study_byline, trimmed_field, truncate_chars,
};
use crate::routes::AppState;
use crate::routes::papers::distinct_paper_ids;

const MAX_RECENT: usize = 20;
/// Papers read at once while looking for the newest ones, and the most that are read in total.
const RECENT_BATCH: usize = 10;
const RECENT_MAX_READ: usize = 60;
const MAX_FACTS: usize = 50;
const MAX_QUERY_CHARS: usize = 200;
/// Passages asked for: several can come from one paper.
const SEARCH_PASSAGES: usize = 30;

const PUBLIC_CACHE: &str = "public, max-age=30, stale-while-revalidate=120";

/// A fact as one line in a paper's list: its question with the short answer, or its exact claim.
fn fact_row(fact: &Value) -> Value {
    let answer = trimmed_field(fact, "intro_question")
        .and_then(|_| trimmed_field(fact, "simple_finding").or(trimmed_field(fact, "claim_text")));
    json!({
        "fact_id": trimmed_field(fact, "fact_id").unwrap_or(""),
        "headline": share_headline(fact),
        "answer": answer.unwrap_or(""),
    })
}

pub fn fact_rows(paper_id: &str, facts: &[Value]) -> Vec<Value> {
    list_related_facts_for_paper(paper_id, facts, None, MAX_FACTS)
        .iter()
        .map(fact_row)
        .collect()
}

fn number(value: &Value, key: &str) -> i64 {
    value.get(key).and_then(Value::as_i64).unwrap_or(0)
}

/// Papers with a shown fact and the time of their newest one, newest first.
pub fn papers_by_newest_fact(facts: &[Value]) -> Vec<(String, i64)> {
    let mut newest: HashMap<&str, i64> = HashMap::new();
    for fact in facts {
        if trimmed_field(fact, "verification_status") != Some("verified")
            || trimmed_field(fact, "fact_status") == Some("superseded")
        {
            continue;
        }
        if let Some(paper_id) = trimmed_field(fact, "paper_id") {
            let time = newest.entry(paper_id).or_default();
            *time = (*time).max(number(fact, "created_at_ms"));
        }
    }
    let mut papers: Vec<(String, i64)> =
        newest.into_iter().map(|(id, time)| (id.to_string(), time)).collect();
    papers.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    papers
}

/// True when no unread paper can be newer than the wanted ones. A paper's facts are written after
/// the paper, so a paper is never newer than its newest fact.
pub fn newest_are_found(found: &[Value], wanted: usize, next_fact_time: i64) -> bool {
    found.len() >= wanted && number(&found[wanted - 1], "created_at_ms") >= next_fact_time
}

#[derive(Debug, Deserialize)]
pub struct RecentQuery {
    #[serde(default = "default_recent")]
    pub limit: usize,
}

fn default_recent() -> usize {
    5
}

/// The papers added last that have facts. Reads single papers instead of the whole library.
pub async fn list_recent_papers(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<RecentQuery>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let wanted = query.limit.clamp(1, MAX_RECENT);
    let snapshot = state
        .feed_cache
        .get_or_refresh(&state.agent_storage, &state.sessions, false)
        .await?;
    let candidates = papers_by_newest_fact(&snapshot.facts);
    let mut found: Vec<Value> = Vec::new();
    for batch in candidates[..candidates.len().min(RECENT_MAX_READ)].chunks(RECENT_BATCH) {
        if newest_are_found(&found, wanted, batch[0].1) {
            break;
        }
        let metas =
            try_join_all(batch.iter().map(|(id, _)| state.agent_storage.get_paper_meta(id))).await?;
        found.extend(metas.into_iter().flatten());
        found.sort_by_key(|paper| std::cmp::Reverse(number(paper, "created_at_ms")));
    }
    found.truncate(wanted);

    let ids: HashSet<&str> = found.iter().filter_map(|p| trimmed_field(p, "paper_id")).collect();
    let facts: Vec<Value> = snapshot
        .facts
        .iter()
        .filter(|fact| {
            collect_study_refs(fact).iter().any(|(id, _, _)| ids.contains(id.as_str()))
        })
        .cloned()
        .collect();
    let items: Vec<Value> = found
        .iter()
        .map(|paper| {
            json!({
                "paper": sanitize_public_study(paper, "primary", &[]),
                "added_at_ms": number(paper, "created_at_ms"),
                "facts": fact_rows(trimmed_field(paper, "paper_id").unwrap_or(""), &facts),
            })
        })
        .collect();
    Ok(public_json(json!({ "items": items })))
}

#[derive(Debug, Deserialize)]
pub struct PublicSearchQuery {
    #[serde(default)]
    pub q: String,
}

/// Search for visitors. Keywords only: a semantic search would cost an AI call for each request.
pub async fn search_public_papers(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<PublicSearchQuery>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let wanted = query.q.trim();
    if wanted.is_empty() || wanted.chars().count() > MAX_QUERY_CHARS {
        return Err(ApiError::bad_request(format!(
            "The search text must have 1 to {MAX_QUERY_CHARS} characters."
        )));
    }
    let trace = state
        .qdrant
        .execute_rag_search_trace(wanted, "keyword", SEARCH_PASSAGES, None, None, "public_search")
        .await?;
    let hits = trace.get("rrf_results").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let ids = distinct_paper_ids(hits, SEARCH_PASSAGES);
    let metas = try_join_all(ids.iter().map(|id| state.agent_storage.get_paper_meta(id))).await?;
    let papers: Vec<Value> = metas
        .iter()
        .flatten()
        .map(|paper| sanitize_public_study(paper, "primary", &[]))
        .collect();
    Ok(public_json(json!({ "papers": papers })))
}

/// Public details and fact rows of a paper. Ids of merged copies lead to the paper that was kept.
async fn load_public_paper(state: &AppState, paper_id: &str) -> ApiResult<Option<(Value, Vec<Value>)>> {
    let wanted = paper_id.trim();
    if wanted.is_empty() || wanted.len() > 128 {
        return Ok(None);
    }
    let Some(meta) = state.agent_storage.get_paper_meta(wanted).await? else {
        return Ok(None);
    };
    let study = sanitize_public_study(&meta, "primary", &[]);
    let id = trimmed_field(&study, "paper_id").unwrap_or(wanted);
    // The stored facts are read as well, because the feed's copy may be some minutes old.
    let (stored, snapshot) = tokio::try_join!(
        state.sessions.list_facts_for_paper(id),
        state.feed_cache.get_or_refresh(&state.agent_storage, &state.sessions, false),
    )?;
    let rows = fact_rows(id, &merge_facts(stored, &snapshot.facts));
    Ok(Some((study, rows)))
}

pub async fn get_public_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let Some((paper, facts)) = load_public_paper(&state, &paper_id).await? else {
        return Err(ApiError::not_found(format!("Paper '{paper_id}' not found.")));
    };
    Ok(public_json(json!({ "paper": paper, "facts": facts })))
}

pub async fn get_paper_og_image(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let Some((paper, facts)) = load_public_paper(&state, &paper_id).await? else {
        return Err(ApiError::not_found(format!("Paper '{paper_id}' not found.")));
    };
    let png = tokio::task::spawn_blocking(move || render_paper_og_png(&paper, facts.len()))
        .await
        .map_err(|e| ApiError::internal(format!("OG image rendering failed: {e}")))?;
    Ok((
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=300, stale-while-revalidate=3600"),
        ],
        png,
    )
        .into_response())
}

/// The app's page with the link preview of a paper, or of a missing paper.
pub fn render_paper_share_html(
    template: &str,
    paper: Option<(&Value, usize)>,
    paper_id: &str,
    origin: &str,
) -> String {
    let Some((study, fact_count)) = paper else {
        return inject_share_head(
            template,
            "Paper not found — Paper Q&A",
            "This shared paper could not be found on Paper Q&A.",
            "",
        );
    };
    let title = truncate_chars(trimmed_field(study, "title").unwrap_or("Research paper"), 96);
    let mut labels = vec![study_byline(study)];
    if fact_count > 0 {
        labels.push(fact_count_label(fact_count));
    }
    labels.retain(|label| !label.is_empty());
    let labels = labels.join(" · ");
    let description = match trimmed_field(study, "summary") {
        Some(summary) if labels.is_empty() => truncate_chars(summary, 220),
        Some(summary) => {
            truncate_chars(&format!("{} ({labels})", truncate_chars(summary, 160)), 220)
        }
        None => labels,
    };
    // The id comes from the store here, so it is safe in a link.
    let id = trimmed_field(study, "paper_id").unwrap_or(paper_id);
    let block = share_meta_block(
        &format!("{origin}/paper/{id}"),
        &format!("{origin}/api/public/papers/{id}/og-image.png"),
        &title,
        &description,
    );
    inject_share_head(template, &format!("{title} — Paper Q&A"), &description, &block)
}

const BARE_PAGE: &str = "<!doctype html><html lang=\"en\"><head><meta charset=\"UTF-8\" />\
    <title>Paper Q&amp;A</title><meta name=\"description\" content=\"\" /></head>\
    <body><a href=\"/\">Open Paper Q&amp;A</a></body></html>";

pub async fn get_paper_share_page(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let origin = resolve_public_origin(&headers, &state.cfg.public_base_url);
    let template = state
        .spa_html_cache
        .get_index_html(&state.agent_storage.s3, &state.cfg.frontend_s3_bucket)
        .await;
    let found = load_public_paper(&state, &paper_id).await?;
    let html = render_paper_share_html(
        template.as_deref().unwrap_or(BARE_PAGE),
        found.as_ref().map(|(study, facts)| (study, facts.len())),
        &paper_id,
        &origin,
    );
    let (status, cache) = if found.is_some() {
        (StatusCode::OK, "public, max-age=60, stale-while-revalidate=300")
    } else {
        (StatusCode::NOT_FOUND, "no-store")
    };
    Ok((
        status,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, cache),
        ],
        html,
    )
        .into_response())
}

fn public_json(body: Value) -> Response {
    ([(header::CACHE_CONTROL, PUBLIC_CACHE)], Json(body)).into_response()
}

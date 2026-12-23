//! A user's "My papers" workspace: the papers they added, grouped by topic, and their facts.
//!
//! Adding a library paper here never makes the user an owner: owners may delete a paper for everyone.

use std::collections::{BTreeMap, HashMap, HashSet};

use axum::Json;
use axum::extract::{Path, State};
use axum::http::HeaderMap;
use serde_json::{Value, json};

use crate::ddb_storage::sanitize_paper_for_user;
use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("").trim()
}

/// The user's own choice wins. Otherwise papers they added are in, except the ones that the former
/// automatic reference crawl brought in without being asked.
pub fn in_workspace(paper: &Value, user_id: &str, choices: &HashMap<String, bool>) -> bool {
    if let Some(choice) = choices.get(text(paper, "paper_id")) {
        return *choice;
    }
    let added = paper
        .get("added_by_user_ids")
        .and_then(Value::as_array)
        .is_some_and(|ids| ids.iter().any(|id| id.as_str() == Some(user_id)));
    let automatic = paper
        .get("reference_parent_by_user")
        .is_some_and(|marks| marks.get(user_id).is_some());
    added && !automatic
}

pub fn present_paper(paper: Value, user_id: &str, choices: &HashMap<String, bool>) -> Value {
    let included = in_workspace(&paper, user_id, choices);
    let mut out = sanitize_paper_for_user(paper, user_id);
    if let Some(obj) = out.as_object_mut() {
        obj.insert("in_my_papers".into(), Value::Bool(included));
    }
    out
}

fn fact_topic(fact: &Value) -> &str {
    fact.get("domains")
        .and_then(Value::as_array)
        .and_then(|d| d.first())
        .and_then(Value::as_str)
        .unwrap_or("other")
}

pub fn build_workspace(
    papers: Vec<Value>,
    facts: &[Value],
    user_id: &str,
    choices: &HashMap<String, bool>,
) -> Value {
    let mine: Vec<Value> = papers
        .into_iter()
        .filter(|p| in_workspace(p, user_id, choices))
        .collect();
    let ids: HashSet<String> = mine.iter().map(|p| text(p, "paper_id").to_string()).collect();
    let mut topics: HashMap<&str, BTreeMap<&str, usize>> = HashMap::new();
    let mut rows = Vec::new();
    for fact in facts {
        if text(fact, "verification_status") != "verified"
            || text(fact, "fact_status") == "superseded"
        {
            continue;
        }
        let paper_id = text(fact, "paper_id");
        let topic = fact_topic(fact);
        if ids.contains(paper_id) {
            *topics.entry(paper_id).or_default().entry(topic).or_default() += 1;
        }
        // A combined fact may be led by a foreign paper; list it under the user's supporting one.
        let supporting = fact.get("supporting_paper_ids").and_then(Value::as_array);
        let own_paper = std::iter::once(paper_id)
            .chain(supporting.into_iter().flatten().filter_map(Value::as_str))
            .find(|id| ids.contains(*id));
        if let Some(own_paper) = own_paper {
            let question = text(fact, "intro_question");
            rows.push(json!({
                "fact_id": text(fact, "fact_id"),
                "paper_id": own_paper,
                "title": if question.is_empty() { text(fact, "claim_text") } else { question },
                "topic": topic,
            }));
        }
    }
    let presented: Vec<Value> = mine
        .into_iter()
        .map(|paper| {
            // The most common topic of its facts; the alphabetically first one on a tie.
            let topic = topics.get(text(&paper, "paper_id")).and_then(|counts| {
                counts
                    .iter()
                    .rev()
                    .max_by_key(|(_, n)| **n)
                    .map(|(t, _)| t.to_string())
            });
            let mut out = present_paper(paper, user_id, choices);
            if let Some(obj) = out.as_object_mut() {
                obj.insert("topic".into(), json!(topic));
            }
            out
        })
        .collect();
    json!({ "papers": presented, "facts": rows })
}

pub async fn get_workspace(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let (papers, choices, snapshot) = tokio::try_join!(
        state.agent_storage.list_all_papers_meta(),
        state.sessions.list_workspace_choices(&user.user_id),
        state
            .feed_cache
            .get_or_refresh(&state.agent_storage, &state.sessions, false),
    )?;
    Ok(Json(build_workspace(
        papers,
        &snapshot.facts,
        &user.user_id,
        &choices,
    )))
}

pub async fn add_workspace_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Json<Value>> {
    set_choice(&state, &headers, &paper_id, true).await
}

pub async fn remove_workspace_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<Json<Value>> {
    set_choice(&state, &headers, &paper_id, false).await
}

async fn set_choice(
    state: &AppState,
    headers: &HeaderMap,
    paper_id: &str,
    included: bool,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(headers).await?;
    if state.agent_storage.get_paper_meta(paper_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Paper '{paper_id}' not found.")));
    }
    state
        .sessions
        .set_workspace_choice(&user.user_id, paper_id, included)
        .await?;
    if !included {
        state
            .sessions
            .remove_paper_from_projects(&user.user_id, paper_id)
            .await?;
    }
    Ok(Json(json!({ "paper_id": paper_id, "in_my_papers": included })))
}

//! A user's projects: named sets of papers from "My papers", with the chats held about them.
//!
//! Each project is one item under the user's own key in the sessions table, so nobody can reach a
//! foreign project. Papers and chats are string sets: parallel additions cannot overwrite each other.

use std::collections::HashMap;

use aws_sdk_dynamodb::types::{AttributeValue, Select};
use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use futures::stream::{self, StreamExt};
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::ddb_storage::{SessionsClient, now_ms};
use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

const PROJECT_PREFIX: &str = "PROJECT#";
const MAX_NAME_CHARS: usize = 80;
const MAX_PROJECTS: usize = 100;
/// Every paper id of a project goes into the prompt of each question, so the number is bounded.
const MAX_PAPERS: usize = 200;
/// Keeps the item far below DynamoDB's 400 KB limit.
const MAX_CHATS: usize = 500;

#[derive(Debug, Deserialize)]
pub struct ProjectBody {
    pub name: String,
}

#[derive(Clone, Copy)]
enum Member {
    Paper,
    Chat,
}

impl Member {
    fn attribute(self) -> &'static str {
        match self {
            Member::Paper => "paper_ids",
            Member::Chat => "session_ids",
        }
    }
    fn limit(self) -> usize {
        match self {
            Member::Paper => MAX_PAPERS,
            Member::Chat => MAX_CHATS,
        }
    }
}

/// Collapses white space; None when the name is empty or too long.
pub fn clean_name(name: &str) -> Option<String> {
    let cleaned = name.split_whitespace().collect::<Vec<_>>().join(" ");
    (!cleaned.is_empty() && cleaned.chars().count() <= MAX_NAME_CHARS).then_some(cleaned)
}

pub fn project_from_item(item: &HashMap<String, AttributeValue>) -> Option<Value> {
    let id = item.get("SK")?.as_s().ok()?.strip_prefix(PROJECT_PREFIX)?;
    let set = |key: &str| -> Vec<String> {
        let mut values = item
            .get(key)
            .and_then(|v| v.as_ss().ok())
            .cloned()
            .unwrap_or_default();
        values.sort();
        values
    };
    let created: i64 = item
        .get("created_at_ms")
        .and_then(|v| v.as_n().ok())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    Some(json!({
        "project_id": id,
        "name": item.get("name")?.as_s().ok()?,
        "created_at_ms": created,
        "paper_ids": set("paper_ids"),
        "session_ids": set("session_ids"),
    }))
}

fn failed(what: &str, err: impl std::fmt::Display) -> ApiError {
    ApiError::internal(format!("DynamoDB {what} failed: {err}"))
}

fn not_found() -> ApiError {
    ApiError::not_found("Project not found.")
}

fn pk(user_id: &str) -> AttributeValue {
    AttributeValue::S(format!("USER#{user_id}"))
}

fn sk(project_id: &str) -> AttributeValue {
    AttributeValue::S(format!("{PROJECT_PREFIX}{project_id}"))
}

impl SessionsClient {
    /// The user's projects, newest first.
    pub async fn list_projects(&self, user_id: &str) -> ApiResult<Vec<Value>> {
        let mut projects = Vec::new();
        if self.table_name.is_empty() {
            return Ok(projects);
        }
        let mut start = None;
        loop {
            let out = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("PK = :pk AND begins_with(SK, :skp)")
                .expression_attribute_values(":pk", pk(user_id))
                .expression_attribute_values(":skp", AttributeValue::S(PROJECT_PREFIX.into()))
                .select(Select::AllAttributes)
                .consistent_read(true)
                .set_exclusive_start_key(start)
                .send()
                .await
                .map_err(|e| failed("list projects", e))?;
            projects.extend(out.items.unwrap_or_default().iter().filter_map(project_from_item));
            start = out.last_evaluated_key;
            if start.is_none() {
                projects.sort_by_key(|p| std::cmp::Reverse(p["created_at_ms"].as_i64()));
                return Ok(projects);
            }
        }
    }

    async fn get_project(&self, user_id: &str, project_id: &str) -> ApiResult<Value> {
        let out = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("PK", pk(user_id))
            .key("SK", sk(project_id))
            .consistent_read(true)
            .send()
            .await
            .map_err(|e| failed("get project", e))?;
        out.item.as_ref().and_then(project_from_item).ok_or_else(not_found)
    }

    /// Changes an existing project; a deleted one is never brought back.
    async fn update_project(
        &self,
        user_id: &str,
        project_id: &str,
        expression: &str,
        field: &str,
        value: AttributeValue,
    ) -> ApiResult<Value> {
        let out = self
            .ddb
            .update_item()
            .table_name(&self.table_name)
            .key("PK", pk(user_id))
            .key("SK", sk(project_id))
            .condition_expression("attribute_exists(PK)")
            .update_expression(expression)
            .expression_attribute_names("#f", field)
            .expression_attribute_values(":v", value)
            .return_values(aws_sdk_dynamodb::types::ReturnValue::AllNew)
            .send()
            .await
            .map_err(|e| match e.as_service_error() {
                Some(s) if s.is_conditional_check_failed_exception() => not_found(),
                _ => failed("update project", e),
            })?;
        out.attributes.as_ref().and_then(project_from_item).ok_or_else(not_found)
    }

    async fn change_member(
        &self,
        user_id: &str,
        project_id: &str,
        member: Member,
        id: &str,
        included: bool,
    ) -> ApiResult<Value> {
        let field = member.attribute();
        if included {
            let project = self.get_project(user_id, project_id).await?;
            let ids = project[field].as_array().map(Vec::as_slice).unwrap_or_default();
            if ids.iter().any(|v| v == id) {
                return Ok(project);
            }
            if ids.len() >= member.limit() {
                return Err(ApiError::new(
                    StatusCode::CONFLICT,
                    format!("This project is full: it holds at most {}.", member.limit()),
                ));
            }
        }
        let expression = if included { "ADD #f :v" } else { "DELETE #f :v" };
        let value = AttributeValue::Ss(vec![id.to_string()]);
        self.update_project(user_id, project_id, expression, field, value).await
    }

    /// Projects only hold papers of "My papers", so a paper taken out there leaves them too.
    pub async fn remove_paper_from_projects(&self, user_id: &str, paper_id: &str) -> ApiResult<()> {
        for project in self.list_projects(user_id).await? {
            let holds = project["paper_ids"]
                .as_array()
                .is_some_and(|ids| ids.iter().any(|v| v == paper_id));
            if holds && let Some(id) = project["project_id"].as_str() {
                self.change_member(user_id, id, Member::Paper, paper_id, false).await?;
            }
        }
        Ok(())
    }

    pub async fn delete_project(&self, user_id: &str, project_id: &str) -> ApiResult<()> {
        self.ddb
            .delete_item()
            .table_name(&self.table_name)
            .key("PK", pk(user_id))
            .key("SK", sk(project_id))
            .send()
            .await
            .map_err(|e| failed("delete project", e))?;
        Ok(())
    }

    pub async fn delete_all_projects(&self, user_id: &str) -> ApiResult<()> {
        for project in self.list_projects(user_id).await? {
            if let Some(id) = project["project_id"].as_str() {
                self.delete_project(user_id, id).await?;
            }
        }
        Ok(())
    }

    /// Only the summary of a chat, without its messages.
    async fn get_chat_summary(&self, user_id: &str, session_id: &str) -> ApiResult<Option<Value>> {
        let out = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("USER_CHAT#{user_id}")))
            .key("SK", AttributeValue::S(format!("CHAT#{session_id}")))
            .projection_expression("summary_json")
            .send()
            .await
            .map_err(|e| failed("get chat summary", e))?;
        let mut summary: Option<Value> = out
            .item
            .and_then(|row| row.get("summary_json")?.as_s().ok().cloned())
            .and_then(|raw| serde_json::from_str(&raw).ok());
        if let Some(obj) = summary.as_mut().and_then(Value::as_object_mut) {
            obj.remove("user_id");
        }
        Ok(summary)
    }
}

fn checked_name(body: &ProjectBody) -> ApiResult<String> {
    clean_name(&body.name).ok_or_else(|| {
        ApiError::unprocessable(format!("A project name has 1 to {MAX_NAME_CHARS} characters."))
    })
}

pub async fn list_projects(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Vec<Value>>> {
    let user = state.authenticate(&headers).await?;
    Ok(Json(state.sessions.list_projects(&user.user_id).await?))
}

pub async fn create_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<ProjectBody>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let name = checked_name(&body)?;
    if state.sessions.table_name.is_empty() {
        return Err(ApiError::not_implemented("Sessions table not configured"));
    }
    if state.sessions.list_projects(&user.user_id).await?.len() >= MAX_PROJECTS {
        return Err(ApiError::new(
            StatusCode::CONFLICT,
            format!("You can have at most {MAX_PROJECTS} projects."),
        ));
    }
    let item = HashMap::from([
        ("PK".to_string(), pk(&user.user_id)),
        ("SK".to_string(), sk(&Uuid::new_v4().simple().to_string())),
        ("name".to_string(), AttributeValue::S(name)),
        ("created_at_ms".to_string(), AttributeValue::N(now_ms().to_string())),
    ]);
    let project = project_from_item(&item).ok_or_else(not_found)?;
    state
        .sessions
        .ddb
        .put_item()
        .table_name(&state.sessions.table_name)
        .set_item(Some(item))
        .send()
        .await
        .map_err(|e| failed("create project", e))?;
    Ok(Json(project))
}

pub async fn rename_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(project_id): Path<String>,
    Json(body): Json<ProjectBody>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let name = AttributeValue::S(checked_name(&body)?);
    let project = state
        .sessions
        .update_project(&user.user_id, &project_id, "SET #f = :v", "name", name)
        .await?;
    Ok(Json(project))
}

/// Deletes the project only: its papers stay in "My papers" and its chats in the chat list.
pub async fn delete_project(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(project_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    state.sessions.delete_project(&user.user_id, &project_id).await?;
    Ok(Json(json!({ "deleted": true, "project_id": project_id })))
}

/// Adds a library paper to the project, and to "My papers" when it is not there yet.
pub async fn add_project_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((project_id, paper_id)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    if state.agent_storage.get_paper_meta(&paper_id).await?.is_none() {
        return Err(ApiError::not_found(format!("Paper '{paper_id}' not found.")));
    }
    let project = state
        .sessions
        .change_member(&user.user_id, &project_id, Member::Paper, &paper_id, true)
        .await?;
    state
        .sessions
        .set_workspace_choice(&user.user_id, &paper_id, true)
        .await?;
    Ok(Json(project))
}

pub async fn remove_project_paper(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((project_id, paper_id)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let project = state
        .sessions
        .change_member(&user.user_id, &project_id, Member::Paper, &paper_id, false)
        .await?;
    Ok(Json(project))
}

/// The project's chats, last used first. Chats that were deleted or never saved are left out.
pub async fn list_project_chats(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(project_id): Path<String>,
) -> ApiResult<Json<Vec<Value>>> {
    let user = state.authenticate(&headers).await?;
    let project = state.sessions.get_project(&user.user_id, &project_id).await?;
    let ids: Vec<String> = serde_json::from_value(project["session_ids"].clone())
        .map_err(|e| failed("read project chats", e))?;
    let (sessions, user_id) = (&state.sessions, user.user_id.as_str());
    let found: Vec<ApiResult<Option<Value>>> = stream::iter(ids)
        .map(|id| async move { sessions.get_chat_summary(user_id, &id).await })
        .buffer_unordered(16)
        .collect()
        .await;
    let mut chats: Vec<Value> = found
        .into_iter()
        .collect::<ApiResult<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    chats.sort_by_key(|c| std::cmp::Reverse(c["updated_at_ms"].as_i64()));
    Ok(Json(chats))
}

pub async fn add_project_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((project_id, session_id)): Path<(String, String)>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    if session_id.len() > 128 {
        return Err(ApiError::unprocessable("The chat id is too long."));
    }
    let project = state
        .sessions
        .change_member(&user.user_id, &project_id, Member::Chat, &session_id, true)
        .await?;
    Ok(Json(project))
}

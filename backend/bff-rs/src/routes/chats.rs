use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::HeaderMap;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

#[derive(Debug, Deserialize)]
pub struct ListChatsQuery {
    #[serde(default = "default_chats_limit")]
    pub limit: usize,
}

fn default_chats_limit() -> usize {
    50
}

pub async fn list_chats(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ListChatsQuery>,
) -> ApiResult<Json<Vec<Value>>> {
    let user = state.authenticate(&headers).await?;
    let capped = query.limit.clamp(1, 100);
    let chats = state.sessions.list_chats(&user.user_id, capped).await?;
    Ok(Json(chats))
}

pub async fn get_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(session_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let Some(chat) = state.sessions.get_chat(&user.user_id, &session_id).await? else {
        return Err(ApiError::not_found(format!(
            "Chat '{session_id}' not found."
        )));
    };
    Ok(Json(chat))
}

pub async fn delete_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(session_id): Path<String>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let deleted = state
        .sessions
        .delete_chat(&user.user_id, &session_id)
        .await?;
    if !deleted {
        return Err(ApiError::not_found(format!(
            "Chat '{session_id}' not found."
        )));
    }
    Ok(Json(json!({
        "deleted": true,
        "session_id": session_id,
    })))
}

/// Return signed-in user identity. Admin capabilities are omitted completely for non-admin users.
pub async fn get_account_me(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let (email, _) = state.admins.resolve_user_identity(&user).await;
    let mut payload = Map::new();
    payload.insert("user_id".into(), Value::String(user.user_id.clone()));
    payload.insert("email".into(), Value::String(email));
    if state.admins.is_admin(&user).await {
        payload.insert("capabilities".into(), json!(["admin_console"]));
    }
    Ok(Json(Value::Object(payload)))
}

/// Delete the signed-in user's private chat history, interest profile, workspace choices and projects.
pub async fn delete_account_data(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let deleted_chats = state.sessions.delete_all_chats(&user.user_id).await?;
    let deleted_interests = state
        .sessions
        .delete_interest_profile(&user.user_id)
        .await?;
    state
        .sessions
        .delete_workspace_choices(&user.user_id)
        .await?;
    state.sessions.delete_all_projects(&user.user_id).await?;
    Ok(Json(json!({
        "deleted": true,
        "deleted_chats": deleted_chats,
        "deleted_interests": deleted_interests,
    })))
}

//! Messages the user sends while the agent is still answering in the same chat session.

use axum::Json;
use axum::extract::State;
use axum::http::HeaderMap;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

#[derive(Debug, Deserialize)]
pub struct FollowUpRequest {
    pub session_id: String,
    pub follow_up_id: String,
    pub prompt: String,
}

/// Build the AgentCore payload. The owner always comes from the verified token, and the agent
/// only matches a running answer on owner plus session, so users can't write into other chats.
fn prepare_follow_up_payload(
    payload: FollowUpRequest,
    user_id: &str,
) -> ApiResult<(Value, String)> {
    let prompt = payload.prompt.trim();
    if prompt.is_empty() {
        return Err(ApiError::bad_request("prompt is required."));
    }
    if prompt.len() > 32_000 {
        return Err(ApiError::unprocessable("prompt exceeds 32000 characters."));
    }
    if payload.follow_up_id.is_empty() || payload.follow_up_id.len() > 64 {
        return Err(ApiError::unprocessable(
            "follow_up_id must be 1-64 characters.",
        ));
    }
    // The id must be the running session's exact AgentCore id. Padding a short one, as new
    // questions do, would start a different session.
    let session_id = payload.session_id;
    if !(33..=256).contains(&session_id.len()) {
        return Err(ApiError::unprocessable(
            "session_id must be 33-256 characters.",
        ));
    }
    let body = json!({
        "action": "add_follow_up",
        "prompt": prompt,
        "follow_up_id": payload.follow_up_id,
        "user_id": user_id,
        "session_id": session_id,
    });
    Ok((body, session_id))
}

/// Hand a message to the running answer. `accepted: false` means nothing is running any more and
/// the client should send it as a normal question.
pub async fn add_follow_up(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<FollowUpRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let (body, session_id) = prepare_follow_up_payload(payload, &user.user_id)?;
    let resp = state
        .agentcore
        .invoke_sync(&body, Some(&session_id))
        .await?;
    let accepted = resp.get("follow_up_accepted") == Some(&Value::Bool(true));
    Ok(Json(json!({ "accepted": accepted })))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(session_id: &str, prompt: &str) -> FollowUpRequest {
        FollowUpRequest {
            session_id: session_id.into(),
            follow_up_id: "f-1".into(),
            prompt: prompt.into(),
        }
    }

    #[test]
    fn payload_uses_the_authenticated_owner_and_exact_session() {
        let sid = "a".repeat(36);
        let (body, session_id) =
            prepare_follow_up_payload(request(&sid, " also dose? "), "user-b").unwrap();
        assert_eq!(session_id, sid);
        assert_eq!(body["action"], "add_follow_up");
        assert_eq!(body["user_id"], "user-b");
        assert_eq!(body["session_id"], sid.as_str());
        assert_eq!(body["prompt"], "also dose?");
    }

    #[test]
    fn client_supplied_user_id_is_ignored() {
        let sid = "a".repeat(36);
        let parsed: FollowUpRequest = serde_json::from_value(json!({
            "session_id": sid, "follow_up_id": "f-1", "prompt": "hi", "user_id": "victim",
        }))
        .unwrap();
        let (body, _) = prepare_follow_up_payload(parsed, "user-b").unwrap();
        assert_eq!(body["user_id"], "user-b");
    }

    #[test]
    fn invalid_requests_are_rejected() {
        let sid = "a".repeat(36);
        assert!(prepare_follow_up_payload(request("short", "hi"), "u").is_err());
        assert!(prepare_follow_up_payload(request(&sid, "  "), "u").is_err());
        assert!(prepare_follow_up_payload(request(&sid, &"x".repeat(32_001)), "u").is_err());
    }
}

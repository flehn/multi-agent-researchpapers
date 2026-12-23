//! Admin route that queues a new fact extraction for one paper.

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use serde_json::{Value, json};

use crate::ddb_storage::now_ms;
use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

/// Queue it: an extraction takes longer than a request may.
pub async fn reextract_paper_facts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(paper_id): Path<String>,
) -> ApiResult<(StatusCode, Json<Value>)> {
    let user = state.require_admin(&headers).await?;
    let queue = state
        .sqs
        .as_ref()
        .filter(|_| !state.cfg.ingestion_queue_url.is_empty());
    let Some(sqs) = queue else {
        return Err(ApiError::not_implemented(
            "The ingestion queue is not enabled in this environment.",
        ));
    };
    if state.agent_storage.get_paper_meta(&paper_id).await?.is_none() {
        return Err(ApiError::not_found(format!(
            "Paper '{paper_id}' not found."
        )));
    }
    let requested_at_ms = now_ms();
    sqs.send_message()
        .queue_url(&state.cfg.ingestion_queue_url)
        .message_body(extract_message(&paper_id, &user.user_id, requested_at_ms).to_string())
        .send()
        .await
        .map_err(|e| ApiError::internal(format!("SQS send_message failed: {e}")))?;
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({
            "status": "queued",
            "paper_id": paper_id,
            "requested_at_ms": requested_at_ms,
        })),
    ))
}

pub fn extract_message(paper_id: &str, user_id: &str, requested_at_ms: i64) -> Value {
    json!({
        "task_type": "extract_facts",
        "paper_id": paper_id,
        "user_id": user_id,
        "force": true,
        "requested_at_ms": requested_at_ms,
    })
}

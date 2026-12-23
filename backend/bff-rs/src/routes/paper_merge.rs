//! Admin route that queues the merge of two stored copies of one paper.

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use serde_json::{Value, json};

use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

/// The agent checks that both are the same paper; it holds the rules and the search index.
pub async fn merge_papers(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((paper_id, extra_paper_id)): Path<(String, String)>,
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
    let body = json!({
        "task_type": "merge_papers",
        "paper_id": paper_id,
        "extra_paper_id": extra_paper_id,
        "user_id": user.user_id,
    });
    sqs.send_message()
        .queue_url(&state.cfg.ingestion_queue_url)
        .message_body(body.to_string())
        .send()
        .await
        .map_err(|e| ApiError::internal(format!("SQS send_message failed: {e}")))?;
    Ok((
        StatusCode::ACCEPTED,
        Json(json!({
            "status": "queued",
            "paper_id": paper_id,
            "extra_paper_id": extra_paper_id,
        })),
    ))
}

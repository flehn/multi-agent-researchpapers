use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::agentcore::normalize_runtime_session_id;
use crate::config::normalize_selectable_model_id;
use crate::ddb_storage::now_secs;
use crate::error::{ApiError, ApiResult};
use crate::routes::AppState;

#[derive(Debug, Deserialize)]
pub struct ChatImageAttachment {
    #[serde(default = "default_img_filename")]
    pub filename: String,
    #[serde(default = "default_img_content_type")]
    pub content_type: String,
    pub data_b64: String,
}

fn default_img_filename() -> String {
    "image.png".into()
}
fn default_img_content_type() -> String {
    "image/png".into()
}

#[derive(Debug, Deserialize)]
pub struct BffInvocationRequest {
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub paper_ids: Option<Vec<String>>,
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub deep_mode: bool,
    #[serde(default)]
    pub images: Vec<ChatImageAttachment>,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    #[serde(default = "default_img_style")]
    pub style: String,
    #[serde(default = "default_img_aspect")]
    pub aspect_ratio: String,
    #[serde(default = "default_img_resolution")]
    pub resolution: String,
    #[serde(default = "default_img_format")]
    pub output_format: String,
    #[serde(default)]
    pub context: String,
    #[serde(default = "default_max_iter")]
    pub max_iterations: i64,
    #[serde(default)]
    pub include_b64: bool,
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub user_id: Option<String>,
}

fn default_img_style() -> String {
    "scientific_diagram".into()
}
fn default_img_aspect() -> String {
    "16:9".into()
}
fn default_img_resolution() -> String {
    "2K".into()
}
fn default_img_format() -> String {
    "png".into()
}
fn default_max_iter() -> i64 {
    2
}

pub async fn ping() -> Json<Value> {
    Json(json!({
        "status": "Healthy",
        "time_of_last_update": now_secs(),
    }))
}

fn prepare_ask_payload(
    payload: BffInvocationRequest,
    user_id: &str,
) -> ApiResult<(Value, String)> {
    if payload.prompt.len() > 32_000 {
        return Err(ApiError::unprocessable("prompt exceeds 32000 characters."));
    }
    if payload.images.len() > 4 {
        return Err(ApiError::unprocessable("At most 4 image attachments are allowed."));
    }
    if payload.prompt.trim().is_empty() && payload.images.is_empty() {
        return Err(ApiError::bad_request(
            "Either prompt or at least one image attachment is required.",
        ));
    }

    let mut normalized_images = Vec::with_capacity(payload.images.len());
    for img in payload.images {
        if img.data_b64.len() < 4 {
            return Err(ApiError::unprocessable("Image data_b64 is too short."));
        }
        let mut ct = img
            .content_type
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if ct == "image/jpg" {
            ct = "image/jpeg".into();
        }
        if ct != "image/png" && ct != "image/jpeg" {
            return Err(ApiError::bad_request(format!(
                "Unsupported image type '{}'. Allowed: image/png, image/jpeg.",
                img.content_type
            )));
        }
        normalized_images.push(json!({
            "filename": img.filename,
            "content_type": ct,
            "data_b64": img.data_b64,
        }));
    }

    let raw_model = payload.model_id.as_deref().or_else(|| {
        payload
            .metadata
            .get("model_id")
            .and_then(|v| v.as_str())
    });
    let selected_model_id =
        normalize_selectable_model_id(raw_model).map_err(ApiError::bad_request)?;
    let session_id = normalize_runtime_session_id(payload.session_id.as_deref());
    let deep_mode = payload.deep_mode
        || payload
            .metadata
            .get("deep_mode")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

    let body = json!({
        "action": "ask",
        "prompt": payload.prompt,
        "user_id": user_id,
        "session_id": session_id,
        "paper_ids": payload.paper_ids,
        "model_id": selected_model_id,
        "deep_mode": deep_mode,
        "images": normalized_images,
        "metadata": Value::Object(payload.metadata),
    });

    Ok((body, session_id))
}

pub async fn invoke_agent(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<BffInvocationRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let (body, session_id) = prepare_ask_payload(payload, &user.user_id)?;
    let resp = state.agentcore.invoke_sync(&body, Some(&session_id)).await?;
    if let Some(err) = resp.get("error").and_then(|v| v.as_str())
        && !err.is_empty()
    {
        return Err(ApiError::bad_gateway(err));
    }
    Ok(Json(resp))
}

pub async fn invoke_agent_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<BffInvocationRequest>,
) -> ApiResult<Response> {
    let user = state.authenticate(&headers).await?;
    let (body, session_id) = prepare_ask_payload(payload, &user.user_id)?;
    Ok(state.agentcore.stream_response(body, Some(&session_id)))
}

pub async fn generate_image(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<ImageGenerationRequest>,
) -> ApiResult<Json<Value>> {
    let user = state.authenticate(&headers).await?;
    let session_id = payload
        .session_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("img-{}", Uuid::new_v4()));
    let effective_uid = payload
        .user_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(user.user_id);

    let body = json!({
        "action": "generate_image",
        "user_id": effective_uid,
        "session_id": session_id,
        "prompt": payload.prompt,
        "style": payload.style,
        "aspect_ratio": payload.aspect_ratio,
        "resolution": payload.resolution,
        "output_format": payload.output_format,
        "context": payload.context,
        "max_iterations": payload.max_iterations,
        "include_b64": payload.include_b64,
    });

    let resp = state.agentcore.invoke_sync(&body, Some(&session_id)).await?;
    let Some(generated) = resp.get("generated_image").filter(|v| v.is_object()) else {
        let detail = resp
            .get("error")
            .or_else(|| resp.get("response"))
            .and_then(|v| v.as_str())
            .unwrap_or("Image generation failed.");
        return Err(ApiError::bad_gateway(detail));
    };
    if generated.get("status").and_then(|v| v.as_str()) != Some("generated") {
        let detail = generated
            .get("error")
            .or_else(|| generated.get("message"))
            .and_then(|v| v.as_str())
            .unwrap_or("Image generation failed.");
        return Err(ApiError::bad_gateway(detail));
    }
    Ok(Json(generated.clone()))
}

pub async fn get_generated_image(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(image_id): Path<String>,
) -> ApiResult<Response> {
    state.authenticate(&headers).await?;
    let Some((raw_bytes, media_type)) = state.agent_storage.get_generated_image(&image_id).await?
    else {
        return Err(ApiError::not_found(format!(
            "Generated image '{image_id}' not found."
        )));
    };
    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, media_type),
            (
                header::CACHE_CONTROL,
                "public, max-age=31536000, immutable".to_string(),
            ),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff".to_string()),
        ],
        raw_bytes,
    )
        .into_response())
}

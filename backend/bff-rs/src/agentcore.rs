use std::error::Error as StdError;
use std::time::Duration;

use aws_config::SdkConfig;
use aws_config::stalled_stream_protection::StalledStreamProtectionConfig;
use aws_config::timeout::TimeoutConfig;
use aws_sdk_bedrockagentcore::Client as AgentCoreSdkClient;
use aws_sdk_bedrockagentcore::primitives::Blob;
use axum::body::Body;
use axum::http::header;
use axum::response::Response;
use bytes::Bytes;
use futures::stream::StreamExt;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::ddb_storage::now_ms;
use crate::error::{ApiError, ApiResult};

/// Build an AgentCore SDK client config suitable for long-lived SSE streams.
///
/// AWS SDK for Rust enables stalled-stream protection by default with a 5-second grace period,
/// which aborts SSE streams whenever AgentCore pauses >5s between chunks (e.g. parsing/cropping
/// PDFs, initializing MCP tools, or waiting for an LLM turn). Disabling stalled-stream protection
/// here keeps SSE streams open while `read_timeout` still bounds genuinely hung connections.
pub fn build_agentcore_client_config(
    sdk_config: &SdkConfig,
    read_timeout_s: u64,
) -> aws_sdk_bedrockagentcore::Config {
    let timeouts = TimeoutConfig::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(read_timeout_s.max(30)))
        .build();
    aws_sdk_bedrockagentcore::config::Builder::from(sdk_config)
        .timeout_config(timeouts)
        .stalled_stream_protection(StalledStreamProtectionConfig::disabled())
        .build()
}

/// Format an error together with its causal source chain so opaque wrapper messages
/// (such as `ByteStreamError`'s bare `"streaming error"`) include the underlying reason.
pub fn format_error_chain(err: &(dyn StdError + 'static)) -> String {
    let mut parts = vec![err.to_string()];
    let mut current = err.source();
    while let Some(cause) = current {
        let msg = cause.to_string();
        if !msg.is_empty() && parts.last().map(|p| p != &msg).unwrap_or(true) {
            parts.push(msg);
        }
        current = cause.source();
    }
    parts.join(": ")
}

/// Normalize a session ID to Bedrock AgentCore's [33..256] character requirement.
pub fn normalize_runtime_session_id(session_id: Option<&str>) -> String {
    let sid = session_id.unwrap_or("").trim();
    if sid.len() >= 33 {
        sid.chars().take(256).collect()
    } else if !sid.is_empty() {
        format!("{}-{}", sid, uuid::Uuid::new_v4())
            .chars()
            .take(256)
            .collect()
    } else {
        uuid::Uuid::new_v4().to_string()
    }
}

#[derive(Clone)]
pub struct AgentCoreProxy {
    pub client: AgentCoreSdkClient,
    pub runtime_arn: String,
    pub keepalive_interval: Duration,
}

impl AgentCoreProxy {
    pub fn new(client: AgentCoreSdkClient, runtime_arn: String, keepalive_s: f64) -> Self {
        Self {
            client,
            runtime_arn,
            keepalive_interval: Duration::from_secs_f64(keepalive_s.max(0.01)),
        }
    }

    pub async fn invoke_sync(&self, payload: &Value, session_id: Option<&str>) -> ApiResult<Value> {
        if self.runtime_arn.is_empty() {
            return Err(ApiError::bad_gateway("AGENT_RUNTIME_ARN is not configured."));
        }
        let runtime_session_id = normalize_runtime_session_id(session_id);
        let body = serde_json::to_vec(payload)
            .map_err(|e| ApiError::internal(format!("Failed to encode AgentCore payload: {e}")))?;

        let out = self
            .client
            .invoke_agent_runtime()
            .agent_runtime_arn(&self.runtime_arn)
            .runtime_session_id(&runtime_session_id)
            .content_type("application/json")
            .accept("application/json")
            .payload(Blob::new(body))
            .send()
            .await
            .map_err(|e| {
                let detail = format_error_chain(&e);
                tracing::error!(
                    session_id = %runtime_session_id,
                    error = %detail,
                    "AgentCore Runtime sync invocation failed"
                );
                ApiError::bad_gateway(format!("AgentCore Runtime invocation failed: {detail}"))
            })?;

        let collected = out.response.collect().await.map_err(|e| {
            let detail = format_error_chain(&e);
            tracing::error!(
                session_id = %runtime_session_id,
                error = %detail,
                "AgentCore Runtime sync response read failed"
            );
            ApiError::bad_gateway(format!("AgentCore response read failed: {detail}"))
        })?;
        let bytes = collected.into_bytes();
        let text = String::from_utf8_lossy(&bytes);
        let decoded = serde_json::from_str::<Value>(&text)
            .unwrap_or_else(|_| json!({ "response": text.to_string() }));
        Ok(decoded)
    }

    /// Spawn a background producer reading raw unbuffered chunks from AgentCore `ByteStream`
    /// and emitting `: keepalive\n\n` comments whenever idle for `keepalive_interval`.
    pub fn invoke_stream_channel(
        &self,
        mut payload: Value,
        session_id: Option<&str>,
    ) -> mpsc::Receiver<Bytes> {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("stream".to_string(), Value::Bool(true));
        }
        let runtime_session_id = normalize_runtime_session_id(session_id);
        let (tx, rx) = mpsc::channel::<Bytes>(64);
        let client = self.client.clone();
        let runtime_arn = self.runtime_arn.clone();
        let keepalive = self.keepalive_interval;

        tokio::spawn(async move {
            let body = match serde_json::to_vec(&payload) {
                Ok(b) => b,
                Err(e) => {
                    let frame = sse_error_frame(
                        &format!("AgentCore payload serialization failed: {e}"),
                        &runtime_session_id,
                    );
                    let _ = tx.send(Bytes::from(frame)).await;
                    return;
                }
            };

            let invoke_fut = client
                .invoke_agent_runtime()
                .agent_runtime_arn(&runtime_arn)
                .runtime_session_id(&runtime_session_id)
                .content_type("application/json")
                .accept("text/event-stream")
                .payload(Blob::new(body))
                .send();
            tokio::pin!(invoke_fut);

            let out = loop {
                tokio::select! {
                    res = &mut invoke_fut => {
                        match res {
                            Ok(o) => break o,
                            Err(e) => {
                                let detail = format_error_chain(&e);
                                tracing::error!(
                                    session_id = %runtime_session_id,
                                    error = %detail,
                                    "AgentCore Runtime streaming start failed"
                                );
                                let frame = sse_error_frame(
                                    &format!("AgentCore Runtime streaming failed: {detail}"),
                                    &runtime_session_id,
                                );
                                let _ = tx.send(Bytes::from(frame)).await;
                                return;
                            }
                        }
                    }
                    _ = tokio::time::sleep(keepalive) => {
                        if tx.send(Bytes::from_static(b": keepalive\n\n")).await.is_err() {
                            return;
                        }
                    }
                }
            };

            let content_type = out.content_type.to_lowercase();
            let mut byte_stream = out.response;

            if !content_type.contains("text/event-stream") && content_type.contains("application/json") {
                match byte_stream.collect().await {
                    Ok(all) => {
                        let txt = String::from_utf8_lossy(&all.into_bytes()).to_string();
                        let trimmed = txt.trim_start();
                        if trimmed.starts_with("data:")
                            || trimmed.starts_with("event:")
                            || trimmed.starts_with(':')
                        {
                            let _ = tx.send(Bytes::from(txt)).await;
                        } else {
                            let decoded = serde_json::from_str::<Value>(&txt)
                                .unwrap_or_else(|_| json!({ "response": txt }));
                            let mut done_obj = match decoded {
                                Value::Object(m) => m,
                                other => {
                                    let mut m = serde_json::Map::new();
                                    m.insert("response".to_string(), other);
                                    m
                                }
                            };
                            done_obj.insert("type".to_string(), Value::String("done".to_string()));
                            let frame = format!(
                                "event: done\ndata: {}\n\n",
                                Value::Object(done_obj)
                            );
                            let _ = tx.send(Bytes::from(frame)).await;
                        }
                    }
                    Err(e) => {
                        let detail = format_error_chain(&e);
                        tracing::error!(
                            session_id = %runtime_session_id,
                            error = %detail,
                            "AgentCore Runtime JSON response stream interrupted"
                        );
                        let frame = sse_error_frame(
                            &format!("AgentCore Runtime stream interrupted: {detail}"),
                            &runtime_session_id,
                        );
                        let _ = tx.send(Bytes::from(frame)).await;
                    }
                }
                return;
            }

            loop {
                tokio::select! {
                    next_chunk = byte_stream.next() => {
                        match next_chunk {
                            Some(Ok(chunk)) => {
                                if !chunk.is_empty() && tx.send(chunk).await.is_err() {
                                    return;
                                }
                            }
                            Some(Err(e)) => {
                                let detail = format_error_chain(&e);
                                tracing::error!(
                                    session_id = %runtime_session_id,
                                    error = %detail,
                                    "AgentCore Runtime SSE stream interrupted"
                                );
                                let frame = sse_error_frame(
                                    &format!("AgentCore Runtime stream interrupted: {detail}"),
                                    &runtime_session_id,
                                );
                                let _ = tx.send(Bytes::from(frame)).await;
                                return;
                            }
                            None => return,
                        }
                    }
                    _ = tokio::time::sleep(keepalive) => {
                        if tx.send(Bytes::from_static(b": keepalive\n\n")).await.is_err() {
                            return;
                        }
                    }
                }
            }
        });

        rx
    }

    pub fn stream_response(&self, payload: Value, session_id: Option<&str>) -> Response {
        let rx = self.invoke_stream_channel(payload, session_id);
        sse_response_from_receiver(rx)
    }
}

pub fn sse_error_frame(message: &str, session_id: &str) -> String {
    let body = json!({
        "type": "error",
        "error": message,
        "session_id": session_id,
        "timestamp_ms": now_ms(),
    });
    format!("event: error\ndata: {body}\n\n")
}

pub fn sse_response_from_receiver(rx: mpsc::Receiver<Bytes>) -> Response {
    let stream = ReceiverStream::new(rx).map(Ok::<Bytes, std::io::Error>);
    Response::builder()
        .status(200)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("connection", "keep-alive")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(stream))
        .unwrap()
}

pub fn batch_job_sse_response(job: Value) -> Response {
    let (tx, rx) = mpsc::channel::<Bytes>(8);
    tokio::spawn(async move {
        let ts = now_ms();
        let total = job.get("total_items").and_then(|v| v.as_i64()).unwrap_or(0);
        let f1 = format!(
            "data: {}\n\n",
            json!({
                "type": "stage",
                "stage": "batch_queued",
                "progress": 100,
                "message": format!("Queued {total} paper(s) for background ingestion."),
                "timestamp_ms": ts,
            })
        );
        let f2 = format!(
            "data: {}\n\n",
            json!({
                "type": "batch_job_created",
                "job": job,
                "timestamp_ms": ts,
            })
        );
        let f3 = format!(
            "data: {}\n\n",
            json!({
                "type": "done",
                "status": "queued",
                "method": "batch_queue",
                "batch_job": job,
                "timestamp_ms": ts,
            })
        );
        let _ = tx.send(Bytes::from(f1)).await;
        let _ = tx.send(Bytes::from(f2)).await;
        let _ = tx.send(Bytes::from(f3)).await;
    });
    sse_response_from_receiver(rx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt;

    #[derive(Debug)]
    struct InnerErr(&'static str);

    impl fmt::Display for InnerErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }

    impl StdError for InnerErr {}

    #[derive(Debug)]
    struct WrapperErr {
        msg: &'static str,
        source: InnerErr,
    }

    impl fmt::Display for WrapperErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.msg)
        }
    }

    impl StdError for WrapperErr {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            Some(&self.source)
        }
    }

    #[test]
    fn agentcore_client_config_disables_stalled_stream_protection() {
        let sdk = SdkConfig::builder()
            .behavior_version(aws_config::BehaviorVersion::latest())
            .region(aws_config::Region::new("eu-north-1"))
            .build();
        let conf = build_agentcore_client_config(&sdk, 300);

        let ssp = conf
            .stalled_stream_protection()
            .expect("stalled_stream_protection must be explicitly configured");
        assert!(
            !ssp.is_enabled(),
            "stalled-stream protection must be disabled for long-lived SSE streams"
        );
        let timeouts = conf
            .timeout_config()
            .expect("timeout_config must be configured");
        assert_eq!(timeouts.connect_timeout(), Some(Duration::from_secs(10)));
        assert_eq!(timeouts.read_timeout(), Some(Duration::from_secs(300)));

        // Lower bound guard still enforces >= 30s read_timeout.
        let clamped = build_agentcore_client_config(&sdk, 5);
        assert_eq!(
            clamped.timeout_config().and_then(|t| t.read_timeout()),
            Some(Duration::from_secs(30))
        );
    }

    #[test]
    fn format_error_chain_includes_nested_cause() {
        let err = WrapperErr {
            msg: "streaming error",
            source: InnerErr("minimum throughput was specified at 1 B/s, but 0 B/s was observed"),
        };
        assert_eq!(
            format_error_chain(&err),
            "streaming error: minimum throughput was specified at 1 B/s, but 0 B/s was observed"
        );
    }
}


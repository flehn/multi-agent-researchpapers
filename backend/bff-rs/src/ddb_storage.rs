use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aws_sdk_cognitoidentityprovider::Client as CognitoClient;
use aws_sdk_dynamodb::primitives::Blob;
use aws_sdk_dynamodb::types::AttributeValue;
use aws_sdk_dynamodb::Client as DdbClient;
use aws_sdk_s3::presigning::PresigningConfig;
use aws_sdk_s3::Client as S3Client;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use futures::stream::{self, StreamExt};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::sync::RwLock;

use crate::auth::AuthenticatedUser;
use crate::config::BffConfig;
use crate::error::{ApiError, ApiResult};

pub const S3_OFFLOAD_THRESHOLD: usize = 380_000;
const SENTINEL_SK: &str = "\u{0000}";

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

pub fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

pub fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

/// Normalize a strands-dynamodb-storage key and split into (pk, sk, full).
pub fn split_agent_storage_key(namespace: &str, rel_key: &str) -> ApiResult<(String, String, String)> {
    let ns_parts: Vec<&str> = namespace.split('/').filter(|s| !s.is_empty()).collect();
    let rel_parts: Vec<&str> = rel_key.split('/').filter(|s| !s.is_empty()).collect();
    let mut segs = Vec::with_capacity(ns_parts.len() + rel_parts.len());
    for s in ns_parts.into_iter().chain(rel_parts) {
        if s == ".." {
            return Err(ApiError::bad_request("Invalid storage key segment '..'"));
        }
        segs.push(s);
    }
    if segs.is_empty() {
        return Err(ApiError::bad_request("Empty storage key"));
    }
    let full = segs.join("/");
    let (pk, sk) = if segs.len() <= 1 {
        (segs[0].to_string(), SENTINEL_SK.to_string())
    } else {
        let pk = format!("{}/{}", segs[0], segs[1]);
        let sk = if segs.len() > 2 {
            segs[2..].join("/")
        } else {
            SENTINEL_SK.to_string()
        };
        (pk, sk)
    };
    Ok((pk, sk, full))
}

/// Wire-compatible client for AgentStorageTable (strands-dynamodb-storage v0.3.0) + PapersBucket.
#[derive(Clone)]
pub struct AgentStorageClient {
    pub ddb: DdbClient,
    pub s3: S3Client,
    pub table_name: String,
    pub s3_bucket: String,
    pub s3_prefix: String,
}

impl AgentStorageClient {
    pub fn new(ddb: DdbClient, s3: S3Client, cfg: &BffConfig) -> Self {
        Self {
            ddb,
            s3,
            table_name: cfg.agent_storage_table_name.clone(),
            s3_bucket: cfg.papers_s3_bucket.clone(),
            s3_prefix: cfg.s3_offload_prefix.clone(),
        }
    }

    pub fn is_configured(&self) -> bool {
        !self.table_name.is_empty() && !self.s3_bucket.is_empty()
    }

    pub fn s3_key_for(&self, full: &str) -> String {
        format!("{}{}", self.s3_prefix, full)
    }

    pub async fn read_bytes(&self, namespace: &str, rel_key: &str) -> ApiResult<Option<Vec<u8>>> {
        if self.table_name.is_empty() {
            return Ok(None);
        }
        let (pk, sk, full) = split_agent_storage_key(namespace, rel_key)?;
        let resp = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("pk", AttributeValue::S(pk))
            .key("sk", AttributeValue::S(sk))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB get_item failed: {e}")))?;

        let Some(item) = resp.item else {
            return Ok(None);
        };
        self.decode_item_bytes(&item, &full).await
    }

    pub async fn decode_item_bytes(
        &self,
        item: &HashMap<String, AttributeValue>,
        fallback_full: &str,
    ) -> ApiResult<Option<Vec<u8>>> {
        let compressed = matches!(item.get("z"), Some(AttributeValue::Bool(true)));
        let offloaded = matches!(item.get("s3"), Some(AttributeValue::Bool(true)));
        let raw = if offloaded {
            let full = item
                .get("k")
                .and_then(|v| v.as_s().ok())
                .map(|s| s.as_str())
                .unwrap_or(fallback_full);
            let s3_key = self.s3_key_for(full);
            let obj = self
                .s3
                .get_object()
                .bucket(&self.s3_bucket)
                .key(&s3_key)
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("S3 offload read failed ({s3_key}): {e}")))?;
            let data = obj
                .body
                .collect()
                .await
                .map_err(|e| ApiError::internal(format!("S3 offload stream read failed: {e}")))?;
            data.into_bytes().to_vec()
        } else if let Some(AttributeValue::B(blob)) = item.get("data") {
            blob.as_ref().to_vec()
        } else {
            return Ok(None);
        };

        if compressed {
            let mut decoder = GzDecoder::new(&raw[..]);
            let mut out = Vec::new();
            decoder
                .read_to_end(&mut out)
                .map_err(|e| ApiError::internal(format!("Gzip decompress failed: {e}")))?;
            Ok(Some(out))
        } else {
            Ok(Some(raw))
        }
    }

    pub async fn write_bytes(&self, namespace: &str, rel_key: &str, raw: &[u8]) -> ApiResult<()> {
        if self.table_name.is_empty() {
            return Err(ApiError::not_implemented("AgentStorageTable not configured"));
        }
        let (pk, sk, full) = split_agent_storage_key(namespace, rel_key)?;
        // Gzip compress only if smaller (matches strands-dynamodb-storage compression="gzip")
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        let _ = encoder.write_all(raw);
        let gz = encoder.finish().unwrap_or_default();
        let (payload, is_gz) = if !gz.is_empty() && gz.len() < raw.len() {
            (gz, true)
        } else {
            (raw.to_vec(), false)
        };

        let mut req = self
            .ddb
            .put_item()
            .table_name(&self.table_name)
            .item("pk", AttributeValue::S(pk))
            .item("sk", AttributeValue::S(sk))
            .item("k", AttributeValue::S(full.clone()));

        if is_gz {
            req = req.item("z", AttributeValue::Bool(true));
        }

        if payload.len() > S3_OFFLOAD_THRESHOLD && !self.s3_bucket.is_empty() {
            let s3_key = self.s3_key_for(&full);
            self.s3
                .put_object()
                .bucket(&self.s3_bucket)
                .key(&s3_key)
                .body(payload.into())
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("S3 offload put failed: {e}")))?;
            req = req.item("s3", AttributeValue::Bool(true));
        } else {
            req = req.item("data", AttributeValue::B(Blob::new(payload)));
        }

        req.send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB put_item failed: {e}")))?;
        Ok(())
    }

    pub async fn delete_key(&self, namespace: &str, rel_key: &str) -> ApiResult<()> {
        if self.table_name.is_empty() {
            return Ok(());
        }
        let (pk, sk, full) = split_agent_storage_key(namespace, rel_key)?;
        let resp = self
            .ddb
            .delete_item()
            .table_name(&self.table_name)
            .key("pk", AttributeValue::S(pk))
            .key("sk", AttributeValue::S(sk))
            .return_values(aws_sdk_dynamodb::types::ReturnValue::AllOld)
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB delete_item failed: {e}")))?;
        if let Some(old) = resp.attributes
            && matches!(old.get("s3"), Some(AttributeValue::Bool(true))) && !self.s3_bucket.is_empty() {
                let s3_key = self.s3_key_for(&full);
                let _ = self
                    .s3
                    .delete_object()
                    .bucket(&self.s3_bucket)
                    .key(&s3_key)
                    .send()
                    .await;
            }
        Ok(())
    }

    /// List sort keys (`sk`) under a 2-segment partition (`namespace`, e.g. `"papers/catalog"`) with `sk` prefix.
    pub async fn list_sk_prefix(&self, pk: &str, sk_prefix: &str) -> ApiResult<Vec<String>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let mut keys = Vec::new();
        let mut eks = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("pk = :pk AND begins_with(sk, :skp)")
                .expression_attribute_values(":pk", AttributeValue::S(pk.to_string()))
                .expression_attribute_values(":skp", AttributeValue::S(sk_prefix.to_string()))
                .projection_expression("sk");
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB query list_sk_prefix failed: {e}")))?;
            for item in out.items.unwrap_or_default() {
                if let Some(sk) = item.get("sk").and_then(|v| v.as_s().ok()) {
                    keys.push(sk.clone());
                }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        Ok(keys)
    }

    /// Return all paper IDs by listing only `meta/` sort keys under `papers/catalog`.
    pub async fn list_paper_ids(&self) -> ApiResult<Vec<String>> {
        let keys = self.list_sk_prefix("papers/catalog", "meta/").await?;
        let mut ids = Vec::with_capacity(keys.len());
        for sk in keys {
            if let Some(stem) = sk
                .strip_prefix("meta/")
                .and_then(|s| s.strip_suffix(".json"))
                && !stem.is_empty()
            {
                ids.push(stem.to_string());
            }
        }
        Ok(ids)
    }

    /// Read all metadata JSON items under `papers/catalog` with `sk` prefix `meta/`.
    pub async fn list_all_papers_meta(&self) -> ApiResult<Vec<Value>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let mut raw_items = Vec::new();
        let mut eks = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("pk = :pk AND begins_with(sk, :skp)")
                .expression_attribute_values(":pk", AttributeValue::S("papers/catalog".to_string()))
                .expression_attribute_values(":skp", AttributeValue::S("meta/".to_string()));
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB query papers meta failed: {e}")))?;
            raw_items.extend(out.items.unwrap_or_default());
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }

        // Decode inline/offloaded items with bounded concurrency (16)
        let client = self.clone();
        let decoded: Vec<Option<Value>> = stream::iter(raw_items)
            .map(move |item| {
                let c = client.clone();
                async move {
                    let sk = item
                        .get("sk")
                        .and_then(|v| v.as_s().ok())
                        .cloned()
                        .unwrap_or_default();
                    let full = format!("papers/catalog/{sk}");
                    let bytes = c.decode_item_bytes(&item, &full).await.ok()??;
                    serde_json::from_slice::<Value>(&bytes).ok()
                }
            })
            .buffer_unordered(16)
            .collect()
            .await;

        let mut papers: Vec<Value> = decoded.into_iter().flatten().collect();
        papers.sort_by(|a, b| {
            let ta = a.get("created_at_ms").and_then(|v| v.as_i64()).unwrap_or(0);
            let tb = b.get("created_at_ms").and_then(|v| v.as_i64()).unwrap_or(0);
            tb.cmp(&ta)
        });
        Ok(papers)
    }

    /// Read a paper's record, or the one of the paper it was merged into.
    async fn read_paper(&self, kind: &str, paper_id: &str) -> ApiResult<Option<Vec<u8>>> {
        const CATALOG: &str = "papers/catalog";
        let own = self.read_bytes(CATALOG, &format!("{kind}/{paper_id}.json")).await?;
        if own.is_some() {
            return Ok(own);
        }
        let Some(target) = self.read_bytes(CATALOG, &format!("alias/{paper_id}")).await? else {
            return Ok(None);
        };
        let target = String::from_utf8_lossy(&target);
        self.read_bytes(CATALOG, &format!("{kind}/{target}.json")).await
    }

    pub async fn get_paper_meta(&self, paper_id: &str) -> ApiResult<Option<Value>> {
        let Some(bytes) = self.read_paper("meta", paper_id).await?
        else {
            return Ok(None);
        };
        let val = serde_json::from_slice(&bytes)
            .map_err(|e| ApiError::internal(format!("Corrupt paper meta JSON: {e}")))?;
        Ok(Some(val))
    }

    pub async fn get_paper_doc(&self, paper_id: &str) -> ApiResult<Option<Value>> {
        let Some(bytes) = self.read_paper("doc", paper_id).await?
        else {
            return Ok(None);
        };
        let val = serde_json::from_slice(&bytes)
            .map_err(|e| ApiError::internal(format!("Corrupt paper doc JSON: {e}")))?;
        Ok(Some(val))
    }

    pub async fn get_paper_raw_bytes(&self, paper_id: &str) -> ApiResult<Option<Vec<u8>>> {
        self.read_bytes("papers/catalog", &format!("raw/{paper_id}"))
            .await
    }

    pub async fn get_visual_bytes(&self, paper_id: &str, asset_id: &str) -> ApiResult<Option<Vec<u8>>> {
        self.read_bytes("papers/catalog", &format!("visual/{paper_id}/{asset_id}"))
            .await
    }

    pub async fn create_presigned_put(
        &self,
        s3_key: &str,
        content_type: &str,
        expires_secs: u64,
    ) -> ApiResult<String> {
        if self.s3_bucket.is_empty() {
            return Err(ApiError::not_implemented("S3 staged upload is not configured."));
        }
        let cfg = PresigningConfig::expires_in(Duration::from_secs(expires_secs))
            .map_err(|e| ApiError::internal(format!("Invalid presign duration: {e}")))?;
        let presigned = self
            .s3
            .put_object()
            .bucket(&self.s3_bucket)
            .key(s3_key)
            .content_type(content_type)
            .presigned(cfg)
            .await
            .map_err(|e| ApiError::internal(format!("Failed to generate presigned PUT URL: {e}")))?;
        Ok(presigned.uri().to_string())
    }

    pub async fn create_presigned_get(
        &self,
        s3_key: &str,
        content_type: &str,
        filename: &str,
        expires_secs: u64,
    ) -> ApiResult<String> {
        if self.s3_bucket.is_empty() {
            return Err(ApiError::not_implemented("S3 bucket is not configured."));
        }
        let safe_name = filename.replace(['"', '\r', '\n'], "");
        let cfg = PresigningConfig::expires_in(Duration::from_secs(expires_secs))
            .map_err(|e| ApiError::internal(format!("Invalid presign duration: {e}")))?;
        let presigned = self
            .s3
            .get_object()
            .bucket(&self.s3_bucket)
            .key(s3_key)
            .response_content_type(content_type)
            .response_content_disposition(format!("inline; filename=\"{safe_name}\""))
            .presigned(cfg)
            .await
            .map_err(|e| ApiError::internal(format!("Failed to generate presigned GET URL: {e}")))?;
        Ok(presigned.uri().to_string())
    }

    pub async fn read_s3_object(&self, s3_key: &str) -> ApiResult<Option<Vec<u8>>> {
        if self.s3_bucket.is_empty() {
            return Ok(None);
        }
        match self
            .s3
            .get_object()
            .bucket(&self.s3_bucket)
            .key(s3_key)
            .send()
            .await
        {
            Ok(out) => {
                let data = out
                    .body
                    .collect()
                    .await
                    .map_err(|e| ApiError::internal(format!("S3 read body failed: {e}")))?;
                Ok(Some(data.into_bytes().to_vec()))
            }
            Err(_) => Ok(None),
        }
    }

    pub async fn delete_s3_object(&self, s3_key: &str) {
        if !self.s3_bucket.is_empty() {
            let _ = self
                .s3
                .delete_object()
                .bucket(&self.s3_bucket)
                .key(s3_key)
                .send()
                .await;
        }
    }

    /// Fetch a generated image from `generated-images/<stem>.<ext>`.
    pub async fn get_generated_image(&self, image_id: &str) -> ApiResult<Option<(Vec<u8>, String)>> {
        if self.s3_bucket.is_empty() {
            return Ok(None);
        }
        let cleaned = image_id.trim();
        let (stem, explicit_ext) = if let Some(s) = cleaned.strip_suffix(".webp") {
            (s, Some("webp"))
        } else if let Some(s) = cleaned.strip_suffix(".png") {
            (s, Some("png"))
        } else if let Some(s) = cleaned.strip_suffix(".jpg") {
            (s, Some("jpg"))
        } else if let Some(s) = cleaned.strip_suffix(".jpeg") {
            (s, Some("jpg"))
        } else {
            (cleaned, None)
        };
        if stem.is_empty()
            || stem.len() > 128
            || !stem
                .chars()
                .next()
                .map(|c| c.is_ascii_alphanumeric())
                .unwrap_or(false)
            || !stem
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Ok(None);
        }
        let exts: Vec<&str> = match explicit_ext {
            Some(e) => vec![e],
            None => vec!["webp", "png", "jpg"],
        };
        for ext in exts {
            let key = format!("generated-images/{stem}.{ext}");
            if let Some(bytes) = self.read_s3_object(&key).await? {
                let ct = match ext {
                    "png" => "image/png",
                    "jpg" => "image/jpeg",
                    _ => "image/webp",
                };
                return Ok(Some((bytes, ct.to_string())));
            }
        }
        Ok(None)
    }

    /// Delete all catalog/doc/raw/visual/dedup records for a paper.
    pub async fn delete_paper_records(&self, paper_id: &str, meta: &Value) -> ApiResult<()> {
        let _ = self.delete_key("papers/catalog", &format!("meta/{paper_id}.json")).await;
        let _ = self.delete_key("papers/catalog", &format!("doc/{paper_id}.json")).await;
        let _ = self.delete_key("papers/catalog", &format!("raw/{paper_id}")).await;
        let _ = self.delete_key("papers/catalog", &format!("memkeys/{paper_id}.json")).await;
        let _ = self.delete_key("papers/catalog", &format!("factmemkeys/{paper_id}.json")).await;

        if let Some(sha) = meta.get("content_sha256").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            let _ = self
                .delete_key("papers/catalog", &format!("sha256/{}", sha.to_lowercase()))
                .await;
        }
        if let Some(doi) = meta.get("doi").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            let norm = crate::reading_list::normalize_doi(doi);
            if !norm.is_empty() {
                let _ = self
                    .delete_key("papers/catalog", &format!("doi/{}", sha256_hex(&norm)))
                    .await;
            }
        }
        if let Some(ax) = meta.get("arxiv_id").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            let norm = crate::reading_list::normalize_arxiv_id(ax);
            if !norm.is_empty() {
                let _ = self.delete_key("papers/catalog", &format!("arxiv/{norm}")).await;
            }
        }
        if let Some(raw_s3) = meta.get("raw_storage_key").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
            self.delete_s3_object(raw_s3).await;
        }
        let visual_keys = self
            .list_sk_prefix("papers/catalog", &format!("visual/{paper_id}/"))
            .await
            .unwrap_or_default();
        for vk in visual_keys {
            let _ = self.delete_key("papers/catalog", &vk).await;
        }
        Ok(())
    }

    pub async fn save_rag_search_trace(&self, trace: &Value) -> ApiResult<()> {
        if self.table_name.is_empty() {
            return Ok(());
        }
        let ts = trace
            .get("timestamp_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or_else(now_ms);
        let tid = trace
            .get("search_id")
            .and_then(|v| v.as_str())
            .unwrap_or("search");
        let safe_id: String = tid
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
            .take(24)
            .collect();
        let inv = (9_999_999_999_999i64 - ts).max(0);
        let key = format!("run/{inv:013}_{safe_id}.json");
        let bytes = serde_json::to_vec(trace)
            .map_err(|e| ApiError::internal(format!("Failed to serialize RAG search trace: {e}")))?;
        self.write_bytes("rag/searches", &key, &bytes).await?;

        // Best-effort trim to 100 entries
        if let Ok(keys) = self.list_sk_prefix("rag/searches", "run/").await
            && keys.len() > 100 {
                for stale in keys.into_iter().skip(100) {
                    let _ = self.delete_key("rag/searches", &stale).await;
                }
            }
        Ok(())
    }

    pub async fn list_rag_search_traces(&self, limit: usize) -> ApiResult<Vec<Value>> {
        let capped = limit.clamp(1, 100);
        let keys = self.list_sk_prefix("rag/searches", "run/").await?;
        let selected: Vec<String> = keys.into_iter().take(capped).collect();
        let client = self.clone();
        let decoded: Vec<Option<Value>> = stream::iter(selected)
            .map(move |k| {
                let c = client.clone();
                async move {
                    let bytes = c.read_bytes("rag/searches", &k).await.ok()??;
                    serde_json::from_slice::<Value>(&bytes).ok()
                }
            })
            .buffer_unordered(12)
            .collect()
            .await;
        let mut items: Vec<Value> = decoded.into_iter().flatten().collect();
        items.sort_by(|a, b| {
            let ta = a.get("timestamp_ms").and_then(|v| v.as_i64()).unwrap_or(0);
            let tb = b.get("timestamp_ms").and_then(|v| v.as_i64()).unwrap_or(0);
            tb.cmp(&ta)
        });
        Ok(items)
    }
}

/// Sanitize a PaperMetadata JSON object for a user: compute `added_by_me` and strip `added_by_user_ids`.
const WORKSPACE_PREFIX: &str = "WORKSPACE#PAPER#";

pub fn sanitize_paper_for_user(mut paper: Value, user_id: &str) -> Value {
    if let Some(obj) = paper.as_object_mut() {
        let added_by_me = obj
            .get("added_by_user_ids")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().any(|u| u.as_str() == Some(user_id)))
            .unwrap_or(false)
            || obj
                .get("added_by_me")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        obj.insert("added_by_me".to_string(), Value::Bool(added_by_me));
        obj.insert("added_by_user_ids".to_string(), Value::Array(Vec::new()));
        obj.remove("reference_parent_by_user");
    }
    paper
}

/// Wire-compatible client for SessionsTable (PK/SK/GSI1):
/// Traces, BatchIngestionJobs, Chats, Feed Facts, User Interests, and Admin Roles.
#[derive(Clone)]
pub struct SessionsClient {
    pub ddb: DdbClient,
    pub table_name: String,
}

impl SessionsClient {
    pub fn new(ddb: DdbClient, cfg: &BffConfig) -> Self {
        Self {
            ddb,
            table_name: cfg.sessions_table_name.clone(),
        }
    }

    pub fn is_configured(&self) -> bool {
        !self.table_name.is_empty()
    }

    // ---------- Traces ----------

    pub async fn get_trace(&self, trace_id: &str) -> ApiResult<Option<Value>> {
        if self.table_name.is_empty() {
            return Ok(None);
        }
        let out = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("TRACE#{trace_id}")))
            .key("SK", AttributeValue::S("META".to_string()))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB get_trace failed: {e}")))?;
        let Some(item) = out.item else {
            return Ok(None);
        };
        let Some(raw) = item.get("trace_json").and_then(|v| v.as_s().ok()) else {
            return Ok(None);
        };
        Ok(serde_json::from_str(raw).ok())
    }

    pub async fn list_traces(&self, limit: usize, max_scan: usize) -> ApiResult<Vec<Value>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = Vec::new();
        let mut eks = None;
        let mut pages = 0usize;
        let mut scanned = 0usize;
        while results.len() < max_scan && pages < 15 && scanned < 1200 {
            let page_limit = (max_scan - results.len()).clamp(1, 100) as i32;
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S("TRACES".to_string()))
                .scan_index_forward(false)
                .limit(page_limit);
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB list_traces failed: {e}")))?;
            pages += 1;
            for item in out.items.unwrap_or_default() {
                scanned += 1;
                if let Some(raw) = item.get("trace_json").and_then(|v| v.as_s().ok())
                    && let Ok(parsed) = serde_json::from_str::<Value>(raw) {
                        results.push(parsed);
                    }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() || (limit == max_scan && results.len() >= limit) {
                break;
            }
        }
        Ok(results)
    }

    // ---------- Chats ----------

    pub async fn list_chats(&self, user_id: &str, limit: usize) -> ApiResult<Vec<Value>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let capped = limit.clamp(1, 100) as i32;
        let out = self
            .ddb
            .query()
            .table_name(&self.table_name)
            .index_name("GSI1")
            .key_condition_expression("GSI1PK = :pk")
            .expression_attribute_values(":pk", AttributeValue::S(format!("USER_CHATS#{user_id}")))
            .scan_index_forward(false)
            .limit(capped)
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB list_chats failed: {e}")))?;
        let mut items = Vec::new();
        for row in out.items.unwrap_or_default() {
            if let Some(raw) = row.get("summary_json").and_then(|v| v.as_s().ok())
                && let Ok(mut v) = serde_json::from_str::<Value>(raw) {
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("user_id");
                    }
                    items.push(v);
                }
        }
        Ok(items)
    }

    pub async fn get_chat(&self, user_id: &str, session_id: &str) -> ApiResult<Option<Value>> {
        if self.table_name.is_empty() {
            return Ok(None);
        }
        let out = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("USER_CHAT#{user_id}")))
            .key("SK", AttributeValue::S(format!("CHAT#{session_id}")))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB get_chat failed: {e}")))?;
        let Some(item) = out.item else {
            return Ok(None);
        };
        let Some(raw) = item.get("chat_json").and_then(|v| v.as_s().ok()) else {
            return Ok(None);
        };
        Ok(serde_json::from_str(raw).ok())
    }

    pub async fn delete_chat(&self, user_id: &str, session_id: &str) -> ApiResult<bool> {
        if self.table_name.is_empty() {
            return Ok(false);
        }
        let out = self
            .ddb
            .delete_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("USER_CHAT#{user_id}")))
            .key("SK", AttributeValue::S(format!("CHAT#{session_id}")))
            .return_values(aws_sdk_dynamodb::types::ReturnValue::AllOld)
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB delete_chat failed: {e}")))?;
        Ok(out.attributes.is_some())
    }

    pub async fn delete_all_chats(&self, user_id: &str) -> ApiResult<usize> {
        if self.table_name.is_empty() {
            return Ok(0);
        }
        let mut deleted = 0usize;
        let mut eks = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("PK = :pk AND begins_with(SK, :skp)")
                .expression_attribute_values(":pk", AttributeValue::S(format!("USER_CHAT#{user_id}")))
                .expression_attribute_values(":skp", AttributeValue::S("CHAT#".to_string()))
                .projection_expression("PK, SK");
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB query user chats failed: {e}")))?;
            for item in out.items.unwrap_or_default() {
                if let Some(sk) = item.get("SK").and_then(|v| v.as_s().ok()) {
                    let _ = self
                        .ddb
                        .delete_item()
                        .table_name(&self.table_name)
                        .key("PK", AttributeValue::S(format!("USER_CHAT#{user_id}")))
                        .key("SK", AttributeValue::S(sk.clone()))
                        .send()
                        .await;
                    deleted += 1;
                }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        Ok(deleted)
    }

    // ---------- Facts ----------

    /// Every stored fact of one paper, including rejected ones, read directly from the table index.
    pub async fn list_facts_for_paper(&self, paper_id: &str) -> ApiResult<Vec<Value>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let mut facts = Vec::new();
        let mut eks = None;
        loop {
            let out = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S(format!("PAPER_FACT#{paper_id}")))
                .set_exclusive_start_key(eks)
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB list paper facts failed: {e}")))?;
            facts.extend(
                out.items
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|row| row.get("payload")?.as_s().ok())
                    .filter_map(|raw| serde_json::from_str::<Value>(raw).ok()),
            );
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        Ok(facts)
    }

    pub async fn list_all_facts(&self) -> ApiResult<Vec<Value>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let mut facts = Vec::new();
        let mut eks = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("PK = :pk AND begins_with(SK, :skp)")
                .expression_attribute_values(":pk", AttributeValue::S("FACT#GLOBAL".to_string()))
                .expression_attribute_values(":skp", AttributeValue::S("FACT#".to_string()))
                .scan_index_forward(false);
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB list_all_facts failed: {e}")))?;
            for row in out.items.unwrap_or_default() {
                if let Some(raw) = row.get("payload").and_then(|v| v.as_s().ok())
                    && let Ok(v) = serde_json::from_str::<Value>(raw) {
                        facts.push(v);
                    }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        Ok(facts)
    }

    async fn get_fact_by_index(&self, fact_id: &str) -> ApiResult<Option<Value>> {
        let fail = |e: String| ApiError::internal(format!("DynamoDB fact index failed: {e}"));
        let out = self
            .ddb
            .query()
            .table_name(&self.table_name)
            .index_name("FactIdIndex")
            .key_condition_expression("fact_id = :fid AND PK = :pk")
            .expression_attribute_values(":fid", AttributeValue::S(fact_id.to_string()))
            .expression_attribute_values(":pk", AttributeValue::S("FACT#GLOBAL".to_string()))
            .limit(1)
            .send()
            .await
            .map_err(|e| fail(format!("{e:?}")))?;
        let items = out.items.unwrap_or_default();
        let Some((pk, sk)) = items.first().and_then(|row| Some((row.get("PK")?, row.get("SK")?)))
        else {
            return Ok(None);
        };
        let row = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("PK", pk.clone())
            .key("SK", sk.clone())
            .send()
            .await
            .map_err(|e| fail(format!("{e:?}")))?;
        let payload = row.item.as_ref().and_then(|item| item.get("payload")?.as_s().ok());
        Ok(payload.and_then(|raw| serde_json::from_str(raw).ok()))
    }

    pub async fn get_fact(&self, fact_id: &str) -> ApiResult<Option<Value>> {
        let target = fact_id.trim();
        if target.is_empty() || self.table_name.is_empty() {
            return Ok(None);
        }
        // The index is missing until its first deployment has filled it; then read the whole list.
        match self.get_fact_by_index(target).await {
            Ok(found) => return Ok(found),
            Err(e) => tracing::warn!("fact index lookup failed, scanning instead: {e:?}"),
        }
        let mut eks = None;
        let mut scanned = 0usize;
        while scanned < 20_000 {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("PK = :pk AND begins_with(SK, :skp)")
                .expression_attribute_values(":pk", AttributeValue::S("FACT#GLOBAL".to_string()))
                .expression_attribute_values(":skp", AttributeValue::S("FACT#".to_string()))
                .scan_index_forward(false)
                .limit(500);
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB get_fact failed: {e}")))?;
            let items = out.items.unwrap_or_default();
            scanned += items.len();
            for row in items {
                let row_fid = row.get("fact_id").and_then(|v| v.as_s().ok()).map(|s| s.as_str()).unwrap_or("");
                if !row_fid.is_empty() && row_fid != target {
                    continue;
                }
                if let Some(raw) = row.get("payload").and_then(|v| v.as_s().ok()) {
                    if row_fid.is_empty() && !raw.contains(target) {
                        continue;
                    }
                    if let Ok(v) = serde_json::from_str::<Value>(raw)
                        && v.get("fact_id").and_then(|f| f.as_str()) == Some(target)
                    {
                        return Ok(Some(v));
                    }
                }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        Ok(None)
    }

    pub async fn delete_facts_for_paper(&self, paper_id: &str) -> ApiResult<usize> {
        if self.table_name.is_empty() {
            return Ok(0);
        }
        let mut deleted = 0usize;
        let mut eks = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S(format!("PAPER_FACT#{paper_id}")));
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB query paper facts failed: {e}")))?;
            for row in out.items.unwrap_or_default() {
                if let (Some(pk), Some(sk)) = (
                    row.get("PK").and_then(|v| v.as_s().ok()),
                    row.get("SK").and_then(|v| v.as_s().ok()),
                ) {
                    let _ = self
                        .ddb
                        .delete_item()
                        .table_name(&self.table_name)
                        .key("PK", AttributeValue::S(pk.clone()))
                        .key("SK", AttributeValue::S(sk.clone()))
                        .send()
                        .await;
                    deleted += 1;
                }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        Ok(deleted)
    }

    // ---------- User Interest Profiles ----------

    pub async fn get_interest_profile(&self, user_id: &str) -> ApiResult<Value> {
        if self.table_name.is_empty() {
            return Ok(default_interest_profile());
        }
        let out = self
            .ddb
            .get_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("USER#{user_id}")))
            .key("SK", AttributeValue::S("PROFILE#INTERESTS".to_string()))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB get_interest_profile failed: {e}")))?;
        if let Some(item) = out.item
            && let Some(raw) = item.get("payload").and_then(|v| v.as_s().ok())
                && let Ok(v) = serde_json::from_str::<Value>(raw) {
                    return Ok(v);
                }
        Ok(default_interest_profile())
    }

    pub async fn save_interest_profile(&self, user_id: &str, profile: &Value) -> ApiResult<()> {
        if self.table_name.is_empty() {
            return Ok(());
        }
        let ts = now_ms();
        let payload = serde_json::to_string(profile)
            .map_err(|e| ApiError::internal(format!("Serialize interest profile failed: {e}")))?;
        self.ddb
            .put_item()
            .table_name(&self.table_name)
            .item("PK", AttributeValue::S(format!("USER#{user_id}")))
            .item("SK", AttributeValue::S("PROFILE#INTERESTS".to_string()))
            .item("updated_at_ms", AttributeValue::N(ts.to_string()))
            .item("payload", AttributeValue::S(payload))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB save_interest_profile failed: {e}")))?;
        Ok(())
    }

    pub async fn delete_interest_profile(&self, user_id: &str) -> ApiResult<bool> {
        if self.table_name.is_empty() {
            return Ok(false);
        }
        let out = self
            .ddb
            .delete_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("USER#{user_id}")))
            .key("SK", AttributeValue::S("PROFILE#INTERESTS".to_string()))
            .return_values(aws_sdk_dynamodb::types::ReturnValue::AllOld)
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB delete_interest_profile failed: {e}")))?;
        Ok(out.attributes.is_some())
    }

    // ---------- "My papers" workspace ----------

    /// Papers the user added to (true) or removed from (false) their workspace by hand.
    pub async fn list_workspace_choices(&self, user_id: &str) -> ApiResult<HashMap<String, bool>> {
        let mut choices = HashMap::new();
        if self.table_name.is_empty() {
            return Ok(choices);
        }
        let mut eks = None;
        loop {
            let out = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("PK = :pk AND begins_with(SK, :skp)")
                .expression_attribute_values(":pk", AttributeValue::S(format!("USER#{user_id}")))
                .expression_attribute_values(":skp", AttributeValue::S(WORKSPACE_PREFIX.into()))
                .set_exclusive_start_key(eks)
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB list workspace failed: {e}")))?;
            for row in out.items.unwrap_or_default() {
                if let (Some(Ok(sk)), Some(Ok(included))) = (
                    row.get("SK").map(AttributeValue::as_s),
                    row.get("included").map(AttributeValue::as_bool),
                ) {
                    choices.insert(sk[WORKSPACE_PREFIX.len()..].to_string(), *included);
                }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                return Ok(choices);
            }
        }
    }

    pub async fn set_workspace_choice(
        &self,
        user_id: &str,
        paper_id: &str,
        included: bool,
    ) -> ApiResult<()> {
        if self.table_name.is_empty() {
            return Err(ApiError::not_implemented("Sessions table not configured"));
        }
        self.ddb
            .put_item()
            .table_name(&self.table_name)
            .item("PK", AttributeValue::S(format!("USER#{user_id}")))
            .item("SK", AttributeValue::S(format!("{WORKSPACE_PREFIX}{paper_id}")))
            .item("included", AttributeValue::Bool(included))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB save workspace failed: {e}")))?;
        Ok(())
    }

    pub async fn delete_workspace_choices(&self, user_id: &str) -> ApiResult<usize> {
        let choices = self.list_workspace_choices(user_id).await?;
        for paper_id in choices.keys() {
            self.ddb
                .delete_item()
                .table_name(&self.table_name)
                .key("PK", AttributeValue::S(format!("USER#{user_id}")))
                .key("SK", AttributeValue::S(format!("{WORKSPACE_PREFIX}{paper_id}")))
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB delete workspace failed: {e}")))?;
        }
        Ok(choices.len())
    }

    // ---------- Batch Ingestion / Reference Crawl Jobs ----------

    pub async fn create_batch_job(&self, job: &Value) -> ApiResult<()> {
        if self.table_name.is_empty() {
            return Ok(());
        }
        let job_id = job.get("job_id").and_then(|v| v.as_str()).unwrap_or("");
        let user_id = job.get("user_id").and_then(|v| v.as_str()).unwrap_or("anonymous");
        let created_at_ms = job
            .get("created_at_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or_else(now_ms);
        let items = job
            .get("items")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let max_papers = job.get("max_papers").and_then(|v| v.as_i64()).unwrap_or(200);
        let max_depth = job.get("max_depth").and_then(|v| v.as_i64()).unwrap_or(1);
        let max_refs = job
            .get("max_refs_per_paper")
            .and_then(|v| v.as_i64())
            .unwrap_or(200);
        let expires_at = now_secs() + 14 * 86400;

        let mut meta_only = job.clone();
        if let Some(obj) = meta_only.as_object_mut() {
            obj.insert("items".to_string(), Value::Array(Vec::new()));
        }
        let meta_json = serde_json::to_string(&meta_only).unwrap_or_else(|_| "{}".to_string());

        let crawled_av: Vec<AttributeValue> = job
            .get("crawled_paper_ids")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(|s| AttributeValue::S(s.to_string())))
                    .collect()
            })
            .unwrap_or_default();

        self.ddb
            .put_item()
            .table_name(&self.table_name)
            .item("PK", AttributeValue::S(format!("BATCHJOB#{job_id}")))
            .item("SK", AttributeValue::S("META".to_string()))
            .item("GSI1PK", AttributeValue::S("BATCHJOBS".to_string()))
            .item(
                "GSI1SK",
                AttributeValue::S(format!("TS#{created_at_ms:013}#{job_id}")),
            )
            .item("job_id", AttributeValue::S(job_id.to_string()))
            .item("user_id", AttributeValue::S(user_id.to_string()))
            .item("cancelled", AttributeValue::Bool(false))
            .item("crawled_paper_ids", AttributeValue::L(crawled_av))
            .item("next_index", AttributeValue::N(items.len().to_string()))
            .item("active_count", AttributeValue::N(items.len().to_string()))
            .item("total_dispatched", AttributeValue::N(items.len().to_string()))
            .item("max_papers", AttributeValue::N(max_papers.to_string()))
            .item("max_depth", AttributeValue::N(max_depth.to_string()))
            .item("max_refs_per_paper", AttributeValue::N(max_refs.to_string()))
            .item("expires_at", AttributeValue::N(expires_at.to_string()))
            .item("job_meta_json", AttributeValue::S(meta_json))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB create_batch_job failed: {e}")))?;

        for item in items {
            let item_id = item.get("item_id").and_then(|v| v.as_str()).unwrap_or("");
            let idx = item.get("index").and_then(|v| v.as_i64()).unwrap_or(0);
            let status = item.get("status").and_then(|v| v.as_str()).unwrap_or("queued");
            let item_json = serde_json::to_string(&item).unwrap_or_else(|_| "{}".to_string());
            self.ddb
                .put_item()
                .table_name(&self.table_name)
                .item("PK", AttributeValue::S(format!("BATCHJOB#{job_id}")))
                .item("SK", AttributeValue::S(format!("ITEM#{idx:05}#{item_id}")))
                .item("job_id", AttributeValue::S(job_id.to_string()))
                .item("item_id", AttributeValue::S(item_id.to_string()))
                .item("index", AttributeValue::N(idx.to_string()))
                .item("status", AttributeValue::S(status.to_string()))
                .item("expires_at", AttributeValue::N(expires_at.to_string()))
                .item("item_json", AttributeValue::S(item_json))
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB put batch item failed: {e}")))?;
        }
        Ok(())
    }

    pub async fn get_batch_job(&self, job_id: &str, include_items: bool) -> ApiResult<Option<Value>> {
        if self.table_name.is_empty() {
            return Ok(None);
        }
        if !include_items {
            let out = self
                .ddb
                .get_item()
                .table_name(&self.table_name)
                .key("PK", AttributeValue::S(format!("BATCHJOB#{job_id}")))
                .key("SK", AttributeValue::S("META".to_string()))
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB get_batch_job failed: {e}")))?;
            let Some(row) = out.item else {
                return Ok(None);
            };
            return Ok(parse_batch_job_rows(&row, &[]));
        }

        let mut rows = Vec::new();
        let mut eks = None;
        loop {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .key_condition_expression("PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S(format!("BATCHJOB#{job_id}")));
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB query batch job failed: {e}")))?;
            rows.extend(out.items.unwrap_or_default());
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }
        let mut meta_row = None;
        let mut item_rows = Vec::new();
        for row in rows {
            match row.get("SK").and_then(|v| v.as_s().ok()).map(String::as_str) {
                Some("META") => meta_row = Some(row),
                Some(sk) if sk.starts_with("ITEM#") => item_rows.push(row),
                _ => {}
            }
        }
        let Some(meta_row) = meta_row else {
            return Ok(None);
        };
        Ok(parse_batch_job_rows(&meta_row, &item_rows))
    }

    pub async fn list_batch_jobs(
        &self,
        limit: usize,
        user_id: Option<&str>,
    ) -> ApiResult<Vec<Value>> {
        if self.table_name.is_empty() {
            return Ok(Vec::new());
        }
        let capped = limit.clamp(1, 50);
        let mut job_ids = Vec::new();
        let mut eks = None;
        while job_ids.len() < capped {
            let mut q = self
                .ddb
                .query()
                .table_name(&self.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S("BATCHJOBS".to_string()))
                .scan_index_forward(false)
                .limit((capped * 2).min(100) as i32);
            if let Some(start) = eks {
                q = q.set_exclusive_start_key(Some(start));
            }
            let out = q
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("DynamoDB list_batch_jobs failed: {e}")))?;
            for row in out.items.unwrap_or_default() {
                if let Some(uid_filter) = user_id {
                    let row_uid = row
                        .get("user_id")
                        .and_then(|v| v.as_s().ok())
                        .map(String::as_str)
                        .unwrap_or("");
                    if row_uid != uid_filter {
                        continue;
                    }
                }
                if let Some(jid) = row.get("job_id").and_then(|v| v.as_s().ok()) {
                    job_ids.push(jid.clone());
                    if job_ids.len() >= capped {
                        break;
                    }
                }
            }
            eks = out.last_evaluated_key;
            if eks.is_none() {
                break;
            }
        }

        let client = self.clone();
        let jobs: Vec<Option<Value>> = stream::iter(job_ids)
            .map(move |jid| {
                let c = client.clone();
                async move { c.get_batch_job(&jid, true).await.ok().flatten() }
            })
            .buffered(8)
            .collect()
            .await;
        Ok(jobs.into_iter().flatten().collect())
    }

    pub async fn cancel_batch_job(&self, job_id: &str) -> ApiResult<Option<Value>> {
        if self.table_name.is_empty() {
            return Ok(None);
        }
        let ts = now_ms();
        self.ddb
            .update_item()
            .table_name(&self.table_name)
            .key("PK", AttributeValue::S(format!("BATCHJOB#{job_id}")))
            .key("SK", AttributeValue::S("META".to_string()))
            .update_expression("SET cancelled = :c, updated_at_ms = :ts")
            .expression_attribute_values(":c", AttributeValue::Bool(true))
            .expression_attribute_values(":ts", AttributeValue::N(ts.to_string()))
            .send()
            .await
            .map_err(|e| ApiError::internal(format!("DynamoDB cancel_batch_job failed: {e}")))?;

        // Mark queued items cancelled
        if let Some(job) = self.get_batch_job(job_id, true).await?
            && let Some(items) = job.get("items").and_then(|v| v.as_array()) {
                for it in items {
                    let st = it.get("status").and_then(|v| v.as_str()).unwrap_or("");
                    if st == "queued" {
                        let idx = it.get("index").and_then(|v| v.as_i64()).unwrap_or(0);
                        let iid = it.get("item_id").and_then(|v| v.as_str()).unwrap_or("");
                        let _ = self
                            .ddb
                            .update_item()
                            .table_name(&self.table_name)
                            .key("PK", AttributeValue::S(format!("BATCHJOB#{job_id}")))
                            .key("SK", AttributeValue::S(format!("ITEM#{idx:05}#{iid}")))
                            .update_expression("SET #st = :st, #msg = :msg, updated_at_ms = :ts")
                            .expression_attribute_names("#st", "status")
                            .expression_attribute_names("#msg", "message")
                            .expression_attribute_values(":st", AttributeValue::S("cancelled".to_string()))
                            .expression_attribute_values(
                                ":msg",
                                AttributeValue::S("Crawl stopped by user.".to_string()),
                            )
                            .expression_attribute_values(":ts", AttributeValue::N(ts.to_string()))
                            .send()
                            .await;
                    }
                }
            }
        self.get_batch_job(job_id, true).await
    }

    pub async fn count_active_jobs(
        &self,
        user_id: Option<&str>,
        job_type: Option<&str>,
    ) -> ApiResult<usize> {
        let jobs = self.list_batch_jobs(50, user_id).await?;
        let mut count = 0usize;
        for job in jobs {
            if let Some(jt) = job_type
                && job.get("job_type").and_then(|v| v.as_str()) != Some(jt)
            {
                continue;
            }
            let cancelled = job.get("cancelled").and_then(|v| v.as_bool()).unwrap_or(false);
            let status = job.get("status").and_then(|v| v.as_str()).unwrap_or("");
            if !cancelled && matches!(status, "queued" | "running") {
                count += 1;
            }
        }
        Ok(count)
    }
}

pub fn default_interest_profile() -> Value {
    json!({
        "interests": [],
        "saved_fact_ids": [],
        "saved_fact_versions": {},
        "liked_fact_ids": [],
        "dismissed_fact_ids": [],
        "updated_at_ms": now_ms(),
    })
}

pub fn recompute_batch_job_summary(job: &mut Value) {
    let Some(obj) = job.as_object_mut() else {
        return;
    };
    let cancelled = obj.get("cancelled").and_then(|v| v.as_bool()).unwrap_or(false);
    let job_type = obj
        .get("job_type")
        .and_then(|v| v.as_str())
        .unwrap_or("reading_list")
        .to_string();
    let items = obj
        .get("items")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let mut queued = 0i64;
    let mut processing = 0i64;
    let mut saved = 0i64;
    let mut duplicate = 0i64;
    let mut paywalled = 0i64;
    let mut rejected = 0i64;
    let mut failed = 0i64;
    let mut cancelled_cnt = 0i64;

    for it in &items {
        match it.get("status").and_then(|v| v.as_str()).unwrap_or("queued") {
            "queued" => queued += 1,
            "processing" => processing += 1,
            "saved" => saved += 1,
            "duplicate" => duplicate += 1,
            "paywalled" => paywalled += 1,
            "rejected" => rejected += 1,
            "failed" => failed += 1,
            "cancelled" => cancelled_cnt += 1,
            _ => queued += 1,
        }
    }
    let total = items.len() as i64;
    let completed = saved + duplicate + paywalled + rejected + failed + cancelled_cnt;
    let status = if cancelled {
        "cancelled"
    } else if total == 0 {
        if job_type == "reference_crawl" {
            let crawled_len = obj
                .get("crawled_paper_ids")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            if crawled_len > 0 {
                "completed"
            } else {
                "running"
            }
        } else {
            "completed"
        }
    } else if queued == 0 && processing == 0 {
        "completed"
    } else if processing > 0 || completed > 0 {
        "running"
    } else {
        "queued"
    };

    let created_ms = obj.get("created_at_ms").and_then(|v| v.as_i64()).unwrap_or(0);
    let updated_ms = obj
        .get("updated_at_ms")
        .and_then(|v| v.as_i64())
        .unwrap_or(created_ms);
    let seed_paper_title = obj
        .get("seed_paper_title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    obj.insert("status".to_string(), Value::String(status.to_string()));
    obj.insert("total_items".to_string(), json!(total));
    obj.insert("total_dispatched".to_string(), json!(total));
    obj.insert("queued_count".to_string(), json!(queued));
    obj.insert("processing_count".to_string(), json!(processing));
    obj.insert("saved_count".to_string(), json!(saved));
    obj.insert("duplicate_count".to_string(), json!(duplicate));
    obj.insert("paywalled_count".to_string(), json!(paywalled));
    obj.insert("rejected_count".to_string(), json!(rejected));
    obj.insert("failed_count".to_string(), json!(failed));
    obj.insert("cancelled_count".to_string(), json!(cancelled_cnt));
    obj.insert("seed_title".to_string(), Value::String(seed_paper_title));
    obj.insert("created_at".to_string(), json!(created_ms));
    obj.insert("updated_at".to_string(), json!(updated_ms));
}

fn parse_batch_job_rows(
    meta_row: &HashMap<String, AttributeValue>,
    item_rows: &[HashMap<String, AttributeValue>],
) -> Option<Value> {
    let raw = meta_row.get("job_meta_json")?.as_s().ok()?;
    let mut job: Value = serde_json::from_str(raw).ok()?;
    if let Some(obj) = job.as_object_mut() {
        if let Some(AttributeValue::Bool(c)) = meta_row.get("cancelled") {
            obj.insert("cancelled".to_string(), Value::Bool(*c));
        }
        if let Some(AttributeValue::N(ts_s)) = meta_row.get("updated_at_ms")
            && let Ok(ts) = ts_s.parse::<i64>() {
                obj.insert("updated_at_ms".to_string(), json!(ts));
            }
        if let Some(AttributeValue::L(list)) = meta_row.get("crawled_paper_ids") {
            let mut seen = HashSet::new();
            let mut deduped = Vec::new();
            for v in list {
                if let Ok(s) = v.as_s()
                    && seen.insert(s.clone()) {
                        deduped.push(Value::String(s.clone()));
                    }
            }
            obj.insert("crawled_paper_ids".to_string(), Value::Array(deduped));
        }

        let mut parsed_items = Vec::new();
        for row in item_rows {
            if let Some(raw_it) = row.get("item_json").and_then(|v| v.as_s().ok())
                && let Ok(mut it) = serde_json::from_str::<Value>(raw_it) {
                    if let Some(io) = it.as_object_mut() {
                        if let Some(s) = row.get("status").and_then(|v| v.as_s().ok()) {
                            io.insert("status".to_string(), Value::String(s.clone()));
                        }
                        if let Some(s) = row.get("message").and_then(|v| v.as_s().ok()) {
                            io.insert("message".to_string(), Value::String(s.clone()));
                        }
                        if let Some(s) = row.get("paper_id").and_then(|v| v.as_s().ok()) {
                            io.insert("paper_id".to_string(), Value::String(s.clone()));
                        }
                        if let Some(s) = row.get("saved_title").and_then(|v| v.as_s().ok()) {
                            io.insert("saved_title".to_string(), Value::String(s.clone()));
                        }
                        if let Some(n) = row.get("updated_at_ms").and_then(|v| v.as_n().ok())
                            && let Ok(ts) = n.parse::<i64>() {
                                io.insert("updated_at_ms".to_string(), json!(ts));
                            }
                    }
                    parsed_items.push(it);
                }
        }
        parsed_items.sort_by_key(|it| it.get("index").and_then(|v| v.as_i64()).unwrap_or(0));
        obj.insert("items".to_string(), Value::Array(parsed_items));
    }
    recompute_batch_job_summary(&mut job);
    Some(job)
}

// ---------- Admin Service (Cognito + SessionsTable) ----------

#[derive(Clone)]
pub struct AdminService {
    pub sessions: SessionsClient,
    pub cognito: Option<CognitoClient>,
    pub user_pool_id: String,
    pub admin_group_name: String,
    pub bootstrap_emails: HashSet<String>,
    pub bootstrap_user_ids: HashSet<String>,
    pub enforce_auth: bool,
    cache: Arc<RwLock<HashMap<String, (bool, Instant)>>>,
}

impl AdminService {
    pub fn new(
        sessions: SessionsClient,
        cognito: Option<CognitoClient>,
        cfg: &BffConfig,
    ) -> Self {
        Self {
            sessions,
            cognito,
            user_pool_id: cfg.cognito_user_pool_id.clone(),
            admin_group_name: cfg.admin_group_name.clone(),
            bootstrap_emails: cfg.admin_emails.iter().cloned().collect(),
            bootstrap_user_ids: cfg.admin_user_ids.iter().cloned().collect(),
            enforce_auth: cfg.require_auth,
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn invalidate_cache(&self) {
        self.cache.write().await.clear();
    }

    pub async fn resolve_user_identity(&self, user: &AuthenticatedUser) -> (String, String) {
        let mut email = user.email.trim().to_lowercase();
        let mut username = user.username.clone();
        if email.is_empty() && !self.user_pool_id.is_empty()
            && let Some(ref cog) = self.cognito
                && let Ok(out) = cog
                    .list_users()
                    .user_pool_id(&self.user_pool_id)
                    .filter(format!("sub = \"{}\"", user.user_id))
                    .limit(1)
                    .send()
                    .await
                    && let Some(u) = out.users().first() {
                        if let Some(un) = u.username() {
                            username = un.to_string();
                        }
                        for attr in u.attributes() {
                            if attr.name() == "email"
                                && let Some(val) = attr.value() {
                                    email = val.trim().to_lowercase();
                                }
                        }
                    }
        // Best-effort record last_seen in USER_DIR#
        if self.sessions.is_configured() && !user.user_id.is_empty() && user.user_id != "anonymous" {
            let _ = self
                .sessions
                .ddb
                .put_item()
                .table_name(&self.sessions.table_name)
                .item("PK", AttributeValue::S(format!("USER_DIR#{}", user.user_id)))
                .item("SK", AttributeValue::S("META".to_string()))
                .item("GSI1PK", AttributeValue::S("USER_DIR".to_string()))
                .item("GSI1SK", AttributeValue::S(format!("USER#{}", user.user_id)))
                .item("user_id", AttributeValue::S(user.user_id.clone()))
                .item("email", AttributeValue::S(email.clone()))
                .item("username", AttributeValue::S(username.clone()))
                .item("last_seen_at_ms", AttributeValue::N(now_ms().to_string()))
                .send()
                .await;
        }
        (email, username)
    }

    pub async fn is_admin(&self, user: &AuthenticatedUser) -> bool {
        if !self.enforce_auth {
            return true;
        }
        let cache_key = format!("{}|{}", user.user_id, user.email.to_lowercase());
        {
            let guard = self.cache.read().await;
            if let Some((val, at)) = guard.get(&cache_key)
                && at.elapsed() < Duration::from_secs(30) {
                    return *val;
                }
        }

        let is_adm = self.compute_is_admin(user).await;
        self.cache
            .write()
            .await
            .insert(cache_key, (is_adm, Instant::now()));
        is_adm
    }

    async fn compute_is_admin(&self, user: &AuthenticatedUser) -> bool {
        if self.bootstrap_user_ids.contains(&user.user_id) {
            return true;
        }
        if user
            .groups
            .iter()
            .any(|g| g.eq_ignore_ascii_case(&self.admin_group_name))
        {
            return true;
        }
        let (email, username) = self.resolve_user_identity(user).await;
        if !email.is_empty() && self.bootstrap_emails.contains(&email) {
            return true;
        }
        if self.sessions.is_configured() {
            // Check ADMIN_ROLE#<uid>
            if let Ok(out) = self
                .sessions
                .ddb
                .get_item()
                .table_name(&self.sessions.table_name)
                .key("PK", AttributeValue::S(format!("ADMIN_ROLE#{}", user.user_id)))
                .key("SK", AttributeValue::S("META".to_string()))
                .send()
                .await
                && out.item.is_some() {
                    return true;
                }
            // Check ADMIN_EMAIL#<email>
            if !email.is_empty()
                && let Ok(out) = self
                    .sessions
                    .ddb
                    .get_item()
                    .table_name(&self.sessions.table_name)
                    .key("PK", AttributeValue::S(format!("ADMIN_EMAIL#{email}")))
                    .key("SK", AttributeValue::S("META".to_string()))
                    .send()
                    .await
                    && let Some(item) = out.item {
                        let bound_uid = item
                            .get("user_id")
                            .and_then(|v| v.as_s().ok())
                            .map(String::as_str)
                            .unwrap_or("");
                        if bound_uid.is_empty() {
                            let granted_by = item
                                .get("granted_by")
                                .and_then(|v| v.as_s().ok())
                                .cloned()
                                .unwrap_or_else(|| "email_grant".to_string());
                            let _ = self
                                .grant_admin_rows(&user.user_id, &email, &granted_by)
                                .await;
                        }
                        return true;
                    }
        }
        // Cognito admin_list_groups_for_user fallback
        if !self.user_pool_id.is_empty() && !username.is_empty()
            && let Some(ref cog) = self.cognito
                && let Ok(out) = cog
                    .admin_list_groups_for_user()
                    .user_pool_id(&self.user_pool_id)
                    .username(&username)
                    .send()
                    .await
                    && out.groups().iter().any(|g| {
                        g.group_name()
                            .map(|n| n.eq_ignore_ascii_case(&self.admin_group_name))
                            .unwrap_or(false)
                    }) {
                        return true;
                    }
        false
    }

    pub async fn grant_admin_rows(
        &self,
        user_id: &str,
        email: &str,
        granted_by: &str,
    ) -> ApiResult<()> {
        if !self.sessions.is_configured() {
            return Ok(());
        }
        let ts = now_ms();
        let norm_email = email.trim().to_lowercase();
        if !user_id.is_empty() && !user_id.starts_with("email:") {
            self.sessions
                .ddb
                .put_item()
                .table_name(&self.sessions.table_name)
                .item("PK", AttributeValue::S(format!("ADMIN_ROLE#{user_id}")))
                .item("SK", AttributeValue::S("META".to_string()))
                .item("GSI1PK", AttributeValue::S("ADMIN_ROLES".to_string()))
                .item("GSI1SK", AttributeValue::S(format!("USER#{user_id}")))
                .item("user_id", AttributeValue::S(user_id.to_string()))
                .item("email", AttributeValue::S(norm_email.clone()))
                .item("granted_by", AttributeValue::S(granted_by.to_string()))
                .item("granted_at_ms", AttributeValue::N(ts.to_string()))
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("Failed to write ADMIN_ROLE: {e}")))?;
        }
        if !norm_email.is_empty() {
            self.sessions
                .ddb
                .put_item()
                .table_name(&self.sessions.table_name)
                .item("PK", AttributeValue::S(format!("ADMIN_EMAIL#{norm_email}")))
                .item("SK", AttributeValue::S("META".to_string()))
                .item("GSI1PK", AttributeValue::S("ADMIN_EMAILS".to_string()))
                .item("GSI1SK", AttributeValue::S(format!("EMAIL#{norm_email}")))
                .item(
                    "user_id",
                    AttributeValue::S(if user_id.starts_with("email:") {
                        String::new()
                    } else {
                        user_id.to_string()
                    }),
                )
                .item("email", AttributeValue::S(norm_email))
                .item("granted_by", AttributeValue::S(granted_by.to_string()))
                .item("granted_at_ms", AttributeValue::N(ts.to_string()))
                .send()
                .await
                .map_err(|e| ApiError::internal(format!("Failed to write ADMIN_EMAIL: {e}")))?;
        }
        self.invalidate_cache().await;
        Ok(())
    }

    pub async fn list_users(&self, acting_user_id: &str) -> ApiResult<Vec<Value>> {
        let mut by_uid: HashMap<String, Value> = HashMap::new();
        let mut cognito_admin_usernames = HashSet::new();

        // 1. Cognito users & admin group members
        if !self.user_pool_id.is_empty()
            && let Some(ref cog) = self.cognito {
                if let Ok(out) = cog
                    .list_users_in_group()
                    .user_pool_id(&self.user_pool_id)
                    .group_name(&self.admin_group_name)
                    .send()
                    .await
                {
                    for u in out.users() {
                        if let Some(un) = u.username() {
                            cognito_admin_usernames.insert(un.to_string());
                        }
                    }
                }
                if let Ok(out) = cog
                    .list_users()
                    .user_pool_id(&self.user_pool_id)
                    .limit(60)
                    .send()
                    .await
                {
                    for u in out.users() {
                        let uname = u.username().unwrap_or("").to_string();
                        let mut sub = uname.clone();
                        let mut email = String::new();
                        for attr in u.attributes() {
                            if attr.name() == "sub" {
                                if let Some(v) = attr.value() {
                                    sub = v.to_string();
                                }
                            } else if attr.name() == "email"
                                && let Some(v) = attr.value() {
                                    email = v.trim().to_lowercase();
                                }
                        }
                        let in_group = cognito_admin_usernames.contains(&uname);
                        let is_boot = self.bootstrap_user_ids.contains(&sub)
                            || (!email.is_empty() && self.bootstrap_emails.contains(&email));
                        let (is_admin, source) = if is_boot {
                            (true, "bootstrap_env")
                        } else if in_group {
                            (true, "cognito_group")
                        } else {
                            (false, "none")
                        };
                        let created_ms = u
                            .user_create_date()
                            .map(|d| d.secs() * 1000)
                            .unwrap_or(0);
                        by_uid.insert(
                            sub.clone(),
                            json!({
                                "user_id": sub,
                                "email": email,
                                "username": uname,
                                "status": u.user_status().map(|s| s.as_str()).unwrap_or("CONFIRMED"),
                                "enabled": u.enabled(),
                                "is_admin": is_admin,
                                "admin_source": source,
                                "granted_by": "",
                                "granted_at_ms": 0,
                                "created_at_ms": created_ms,
                                "last_seen_at_ms": 0,
                                "can_demote": false,
                            }),
                        );
                    }
                }
            }

        // 2. Overlay USER_DIR, ADMIN_ROLES, ADMIN_EMAILS from SessionsTable
        if self.sessions.is_configured() {
            if let Ok(out) = self
                .sessions
                .ddb
                .query()
                .table_name(&self.sessions.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S("USER_DIR".to_string()))
                .send()
                .await
            {
                for row in out.items.unwrap_or_default() {
                    let uid = row.get("user_id").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    if uid.is_empty() {
                        continue;
                    }
                    let em = row.get("email").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    let un = row.get("username").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    let ls = row.get("last_seen_at_ms").and_then(|v| v.as_n().ok()).and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
                    let entry = by_uid.entry(uid.clone()).or_insert_with(|| {
                        json!({
                            "user_id": uid,
                            "email": em,
                            "username": un,
                            "status": "ACTIVE",
                            "enabled": true,
                            "is_admin": false,
                            "admin_source": "none",
                            "granted_by": "",
                            "granted_at_ms": 0,
                            "created_at_ms": 0,
                            "last_seen_at_ms": ls,
                            "can_demote": false,
                        })
                    });
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert("last_seen_at_ms".to_string(), json!(ls));
                        if obj.get("email").and_then(|v| v.as_str()).unwrap_or("").is_empty() && !em.is_empty() {
                            obj.insert("email".to_string(), Value::String(em));
                        }
                    }
                }
            }

            if let Ok(out) = self
                .sessions
                .ddb
                .query()
                .table_name(&self.sessions.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S("ADMIN_ROLES".to_string()))
                .send()
                .await
            {
                for row in out.items.unwrap_or_default() {
                    let uid = row.get("user_id").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    if uid.is_empty() {
                        continue;
                    }
                    let em = row.get("email").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    let gb = row.get("granted_by").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    let gat = row.get("granted_at_ms").and_then(|v| v.as_n().ok()).and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
                    let entry = by_uid.entry(uid.clone()).or_insert_with(|| {
                        json!({
                            "user_id": uid,
                            "email": em,
                            "username": "",
                            "status": "ACTIVE",
                            "enabled": true,
                            "is_admin": true,
                            "admin_source": "role_store",
                            "granted_by": gb,
                            "granted_at_ms": gat,
                            "created_at_ms": 0,
                            "last_seen_at_ms": 0,
                            "can_demote": false,
                        })
                    });
                    if let Some(obj) = entry.as_object_mut() {
                        obj.insert("is_admin".to_string(), Value::Bool(true));
                        if obj.get("admin_source").and_then(|v| v.as_str()) == Some("none") {
                            obj.insert("admin_source".to_string(), Value::String("role_store".to_string()));
                        }
                        obj.insert("granted_by".to_string(), Value::String(gb));
                        obj.insert("granted_at_ms".to_string(), json!(gat));
                    }
                }
            }

            if let Ok(out) = self
                .sessions
                .ddb
                .query()
                .table_name(&self.sessions.table_name)
                .index_name("GSI1")
                .key_condition_expression("GSI1PK = :pk")
                .expression_attribute_values(":pk", AttributeValue::S("ADMIN_EMAILS".to_string()))
                .send()
                .await
            {
                for row in out.items.unwrap_or_default() {
                    let em = row.get("email").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default().to_lowercase();
                    if em.is_empty() {
                        continue;
                    }
                    let gb = row.get("granted_by").and_then(|v| v.as_s().ok()).cloned().unwrap_or_default();
                    let gat = row.get("granted_at_ms").and_then(|v| v.as_n().ok()).and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
                    let mut matched = false;
                    for entry in by_uid.values_mut() {
                        if entry.get("email").and_then(|v| v.as_str()).map(|s| s.eq_ignore_ascii_case(&em)).unwrap_or(false) {
                            matched = true;
                            if let Some(obj) = entry.as_object_mut() {
                                obj.insert("is_admin".to_string(), Value::Bool(true));
                                if obj.get("admin_source").and_then(|v| v.as_str()) == Some("none") {
                                    obj.insert("admin_source".to_string(), Value::String("role_store".to_string()));
                                }
                                obj.insert("granted_by".to_string(), Value::String(gb.clone()));
                                obj.insert("granted_at_ms".to_string(), json!(gat));
                            }
                        }
                    }
                    if !matched {
                        let key = format!("email:{em}");
                        by_uid.insert(
                            key.clone(),
                            json!({
                                "user_id": key,
                                "email": em,
                                "username": "",
                                "status": "PRE_AUTHORIZED",
                                "enabled": true,
                                "is_admin": true,
                                "admin_source": "role_store",
                                "granted_by": gb,
                                "granted_at_ms": gat,
                                "created_at_ms": 0,
                                "last_seen_at_ms": 0,
                                "can_demote": false,
                            }),
                        );
                    }
                }
            }
        }

        let admin_count = by_uid
            .values()
            .filter(|v| v.get("is_admin").and_then(|b| b.as_bool()).unwrap_or(false))
            .count();

        let mut list: Vec<Value> = by_uid
            .into_values()
            .map(|mut v| {
                let uid = v.get("user_id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let is_adm = v.get("is_admin").and_then(|x| x.as_bool()).unwrap_or(false);
                let src = v.get("admin_source").and_then(|x| x.as_str()).unwrap_or("none");
                let can_demote =
                    is_adm && uid != acting_user_id && src != "bootstrap_env" && admin_count > 1;
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("can_demote".to_string(), Value::Bool(can_demote));
                }
                v
            })
            .collect();

        list.sort_by(|a, b| {
            let aa = a.get("is_admin").and_then(|v| v.as_bool()).unwrap_or(false);
            let ba = b.get("is_admin").and_then(|v| v.as_bool()).unwrap_or(false);
            ba.cmp(&aa).then_with(|| {
                let ea = a.get("email").and_then(|v| v.as_str()).unwrap_or("");
                let eb = b.get("email").and_then(|v| v.as_str()).unwrap_or("");
                ea.cmp(eb)
            })
        });
        Ok(list)
    }

    pub async fn promote_user(&self, target_uid: &str, acting_user_id: &str) -> ApiResult<Value> {
        let users = self.list_users(acting_user_id).await?;
        let existing = users
            .iter()
            .find(|u| u.get("user_id").and_then(|v| v.as_str()) == Some(target_uid));
        let email = existing
            .and_then(|u| u.get("email").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        let username = existing
            .and_then(|u| u.get("username").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();

        self.grant_admin_rows(target_uid, &email, acting_user_id)
            .await?;

        if !self.user_pool_id.is_empty() && !username.is_empty()
            && let Some(ref cog) = self.cognito {
                let _ = cog
                    .admin_add_user_to_group()
                    .user_pool_id(&self.user_pool_id)
                    .username(&username)
                    .group_name(&self.admin_group_name)
                    .send()
                    .await;
            }
        let refreshed = self.list_users(acting_user_id).await?;
        Ok(refreshed
            .into_iter()
            .find(|u| u.get("user_id").and_then(|v| v.as_str()) == Some(target_uid))
            .unwrap_or_else(|| {
                json!({
                    "user_id": target_uid,
                    "email": email,
                    "username": username,
                    "status": "ACTIVE",
                    "enabled": true,
                    "is_admin": true,
                    "admin_source": "role_store",
                    "granted_by": acting_user_id,
                    "granted_at_ms": now_ms(),
                    "created_at_ms": 0,
                    "last_seen_at_ms": 0,
                    "can_demote": target_uid != acting_user_id,
                })
            }))
    }

    pub async fn demote_user(&self, target_uid: &str, acting_user_id: &str) -> ApiResult<Value> {
        if target_uid == acting_user_id {
            return Err(ApiError::bad_request("You cannot demote yourself."));
        }
        let users = self.list_users(acting_user_id).await?;
        let Some(target) = users
            .iter()
            .find(|u| u.get("user_id").and_then(|v| v.as_str()) == Some(target_uid))
            .cloned()
        else {
            return Err(ApiError::not_found("User not found."));
        };
        if target.get("admin_source").and_then(|v| v.as_str()) == Some("bootstrap_env") {
            return Err(ApiError::bad_request(
                "Bootstrap admin configured via ADMIN_EMAILS cannot be demoted.",
            ));
        }
        let admin_count = users
            .iter()
            .filter(|u| u.get("is_admin").and_then(|v| v.as_bool()).unwrap_or(false))
            .count();
        if target.get("is_admin").and_then(|v| v.as_bool()).unwrap_or(false) && admin_count <= 1 {
            return Err(ApiError::bad_request("Cannot demote the last remaining admin."));
        }

        let email = target
            .get("email")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase();
        let username = target
            .get("username")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        if self.sessions.is_configured() {
            if !target_uid.starts_with("email:") {
                let _ = self
                    .sessions
                    .ddb
                    .delete_item()
                    .table_name(&self.sessions.table_name)
                    .key("PK", AttributeValue::S(format!("ADMIN_ROLE#{target_uid}")))
                    .key("SK", AttributeValue::S("META".to_string()))
                    .send()
                    .await;
            }
            if !email.is_empty() {
                let _ = self
                    .sessions
                    .ddb
                    .delete_item()
                    .table_name(&self.sessions.table_name)
                    .key("PK", AttributeValue::S(format!("ADMIN_EMAIL#{email}")))
                    .key("SK", AttributeValue::S("META".to_string()))
                    .send()
                    .await;
            }
        }
        if !self.user_pool_id.is_empty() && !username.is_empty()
            && let Some(ref cog) = self.cognito {
                let _ = cog
                    .admin_remove_user_from_group()
                    .user_pool_id(&self.user_pool_id)
                    .username(username)
                    .group_name(&self.admin_group_name)
                    .send()
                    .await;
            }
        self.invalidate_cache().await;
        let refreshed = self.list_users(acting_user_id).await?;
        let updated = refreshed
            .into_iter()
            .find(|u| u.get("user_id").and_then(|v| v.as_str()) == Some(target_uid));
        Ok(json!({ "revoked": true, "user": updated }))
    }

    pub async fn grant_by_email(&self, raw_email: &str, acting_user_id: &str) -> ApiResult<Value> {
        let cleaned = raw_email.trim().to_lowercase();
        let valid = cleaned
            .split_once('@')
            .map(|(l, d)| !l.is_empty() && d.contains('.'))
            .unwrap_or(false);
        if !valid {
            return Err(ApiError::bad_request("Please provide a valid email address."));
        }
        let users = self.list_users(acting_user_id).await?;
        if let Some(existing) = users.iter().find(|u| {
            u.get("email")
                .and_then(|v| v.as_str())
                .map(|s| s.eq_ignore_ascii_case(&cleaned))
                .unwrap_or(false)
        })
            && let Some(uid) = existing.get("user_id").and_then(|v| v.as_str()) {
                return self.promote_user(uid, acting_user_id).await;
            }
        let uid = format!("email:{cleaned}");
        self.grant_admin_rows(&uid, &cleaned, acting_user_id)
            .await?;
        Ok(json!({
            "user_id": uid,
            "email": cleaned,
            "username": "",
            "status": "PRE_AUTHORIZED",
            "enabled": true,
            "is_admin": true,
            "admin_source": "role_store",
            "granted_by": acting_user_id,
            "granted_at_ms": now_ms(),
            "created_at_ms": 0,
            "last_seen_at_ms": 0,
            "can_demote": true,
        }))
    }
}

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::config::{BffConfig, SecretResolver};
use crate::ddb_storage::now_ms;
use crate::error::{ApiError, ApiResult};

pub const SPARSE_HASH_SPACE: u32 = 1 << 20; // 1_048_576
const RRF_K: f64 = 60.0;

/// Keep the tokenizer and the admin overview aligned with paper_core.bm25.
const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its",
    "may", "more", "most", "no", "not", "of", "on", "or", "our", "over", "so", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "too",
    "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will",
    "with", "would", "you", "your",
];

fn stopword_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| STOPWORDS.iter().copied().collect())
}

fn token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*").unwrap())
}

/// Report the tokenizer used by this server so the UI needs no analyzer defaults.
pub(crate) fn sparse_index_parameters() -> Value {
    json!({
        "idf_formula": "Qdrant server-side IDF modifier on hashed sparse buckets",
        "score_formula": "Sparse dot product with IDF weighting",
        "analyzer": "BLAKE2b hashed sparse indices",
        "tokenizer_regex": token_re().as_str(),
        "fields": "chunk content",
        "stopword_count": STOPWORDS.len(),
        // Mirror the sample size in paper_core.rag_evals.
        "stopwords_sample": &STOPWORDS[..STOPWORDS.len().min(25)],
        "hybrid_mode": format!("Dense and sparse Qdrant results combined by RRF (k={RRF_K})"),
    })
}

/// Tokenization matching `paper_core.bm25.tokenize`.
pub fn tokenize_with_breakdown(text: &str) -> (Vec<String>, usize, Vec<String>, Vec<String>) {
    let lower = text.to_lowercase();
    let sw = stopword_set();
    let mut raw_count = 0usize;
    let mut tokens = Vec::new();
    let mut removed_stopwords = Vec::new();
    let mut expanded_sub_tokens = Vec::new();

    for m in token_re().find_iter(&lower) {
        raw_count += 1;
        let raw = m.as_str();
        if sw.contains(raw) {
            removed_stopwords.push(raw.to_string());
            continue;
        }
        tokens.push(raw.to_string());
        if raw.contains('-') || raw.contains('.') {
            for part in raw.split(['-', '.']) {
                if !part.is_empty() && !sw.contains(part) {
                    tokens.push(part.to_string());
                    expanded_sub_tokens.push(part.to_string());
                }
            }
        }
    }
    (tokens, raw_count, removed_stopwords, expanded_sub_tokens)
}

pub fn tokenize(text: &str) -> Vec<String> {
    tokenize_with_breakdown(text).0
}

/// Exact 4-byte BLAKE2b sparse vector encoding matching `paper_core.search_engine.encode_sparse_vector`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseVector {
    pub indices: Vec<u32>,
    pub values: Vec<f64>,
}

pub fn blake2b_4byte_bucket(token: &str) -> u32 {
    let mut hasher = Blake2bVar::new(4).expect("valid 4-byte blake2b output size");
    hasher.update(token.as_bytes());
    let mut buf = [0u8; 4];
    hasher.finalize_variable(&mut buf).expect("4-byte finalize");
    u32::from_le_bytes(buf) % SPARSE_HASH_SPACE
}

pub fn encode_sparse_vector(text: &str) -> SparseVector {
    let tokens = tokenize(text);
    if tokens.is_empty() {
        return SparseVector {
            indices: Vec::new(),
            values: Vec::new(),
        };
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in tokens {
        *counts.entry(t).or_insert(0) += 1;
    }
    let mut buckets: HashMap<u32, f64> = HashMap::new();
    for (tok, tf) in counts {
        let idx = blake2b_4byte_bucket(&tok);
        let weight = 1.0 + (tf as f64).ln();
        *buckets.entry(idx).or_insert(0.0) += weight;
    }
    let mut pairs: Vec<(u32, f64)> = buckets.into_iter().collect();
    pairs.sort_by_key(|(idx, _)| *idx);
    let indices = pairs.iter().map(|(i, _)| *i).collect();
    let values = pairs
        .iter()
        .map(|(_, w)| (w * 100_000.0).round() / 100_000.0)
        .collect();
    SparseVector { indices, values }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QdrantSearchHit {
    pub key: String,
    pub paper_id: String,
    pub content: String,
    pub score: f64,
    pub metadata: Value,
}

type QueryEmbeddingCache = Arc<RwLock<HashMap<String, (Vec<f64>, Instant)>>>;

#[derive(Clone)]
pub struct QdrantHybridClient {
    pub http: reqwest::Client,
    pub url: String,
    pub collection: String,
    pub direct_api_key: String,
    pub secret_arn: String,
    pub embed_url: String,
    pub embed_model: String,
    pub embed_dimensions: usize,
    pub embed_direct_key: String,
    pub embed_secret_arn: String,
    pub secrets: SecretResolver,
    query_cache: QueryEmbeddingCache,
}

impl QdrantHybridClient {
    pub fn new(cfg: &BffConfig, http: reqwest::Client, secrets: SecretResolver) -> Self {
        Self {
            http,
            url: cfg.search_engine_url.trim_end_matches('/').to_string(),
            collection: cfg.search_engine_collection.clone(),
            direct_api_key: cfg.search_engine_api_key.clone(),
            secret_arn: cfg.search_engine_api_key_secret_arn.clone(),
            embed_url: cfg.nemotron_embed_url.clone(),
            embed_model: cfg.nemotron_embed_model.clone(),
            embed_dimensions: cfg.embedding_dimensions,
            embed_direct_key: cfg.nemotron_api_key.clone(),
            embed_secret_arn: cfg.nemotron_api_key_secret_arn.clone(),
            secrets,
            query_cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn is_configured(&self) -> bool {
        !self.url.is_empty()
    }

    async fn qdrant_api_key(&self) -> Option<String> {
        self.secrets
            .resolve(
                &self.direct_api_key,
                &self.secret_arn,
                &["qdrant_api_key", "search_engine_api_key", "api_key", "key"],
            )
            .await
    }

    async fn embed_api_key(&self) -> Option<String> {
        self.secrets
            .resolve(
                &self.embed_direct_key,
                &self.embed_secret_arn,
                &["openrouter_api_key", "nemotron_api_key", "api_key", "key"],
            )
            .await
    }

    pub async fn embed_query(&self, text: &str) -> ApiResult<Vec<f64>> {
        let normalized: String = text
            .trim()
            .to_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let cache_key = format!("{}:{}:{}", self.embed_model, self.embed_dimensions, normalized);
        {
            let guard = self.query_cache.read().await;
            if let Some((vec, at)) = guard.get(&cache_key)
                && at.elapsed() < Duration::from_secs(600) {
                    return Ok(vec.clone());
                }
        }

        let api_key = self
            .embed_api_key()
            .await
            .ok_or_else(|| ApiError::bad_gateway("Embedding API key not configured."))?;
        let is_openrouter = self.embed_url.contains("openrouter.ai");
        let input_type = if self.embed_model.starts_with("google/") || self.embed_model.starts_with("cohere/") {
            "search_query"
        } else {
            "query"
        };
        let mut body = json!({
            "model": self.embed_model,
            "input": [text],
            "input_type": input_type,
            "encoding_format": "float",
            "dimensions": self.embed_dimensions,
        });
        if is_openrouter {
            body["provider"] = json!({"allow_fallbacks": true});
        } else {
            body["truncate"] = json!("END");
        }

        let resp = self
            .http
            .post(&self.embed_url)
            .bearer_auth(&api_key)
            .json(&body)
            .timeout(Duration::from_secs(20))
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    ApiError::gateway_timeout(format!("Embedding API timed out: {e}"))
                } else {
                    ApiError::bad_gateway(format!("Embedding API request failed: {e}"))
                }
            })?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(ApiError::bad_gateway(format!(
                "Embedding API returned {status}: {}",
                txt.chars().take(240).collect::<String>()
            )));
        }
        let payload: Value = resp
            .json()
            .await
            .map_err(|e| ApiError::bad_gateway(format!("Invalid embedding JSON: {e}")))?;
        let raw_vec = payload
            .pointer("/data/0/embedding")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ApiError::bad_gateway("Embedding response missing data[0].embedding"))?;

        let mut vec: Vec<f64> = raw_vec.iter().filter_map(|v| v.as_f64()).collect();
        if vec.len() > self.embed_dimensions {
            vec.truncate(self.embed_dimensions);
        }
        if vec.len() != self.embed_dimensions {
            return Err(ApiError::bad_gateway(format!(
                "Embedding dimension mismatch: expected {}, got {}",
                self.embed_dimensions,
                vec.len()
            )));
        }
        let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in &mut vec {
                *v /= norm;
            }
        }
        {
            let mut guard = self.query_cache.write().await;
            if guard.len() >= 1024 {
                guard.clear();
            }
            guard.insert(cache_key, (vec.clone(), Instant::now()));
        }
        Ok(vec)
    }

    fn build_filter(
        allowed_paper_ids: Option<&[String]>,
        excluded_paper_ids: Option<&[String]>,
    ) -> Option<Value> {
        let mut must = Vec::new();
        let mut must_not = Vec::new();
        if let Some(allowed) = allowed_paper_ids
            && !allowed.is_empty() {
                must.push(json!({"key": "paper_id", "match": {"any": allowed}}));
            }
        if let Some(excl) = excluded_paper_ids
            && !excl.is_empty() {
                must_not.push(json!({"key": "paper_id", "match": {"any": excl}}));
            }
        if must.is_empty() && must_not.is_empty() {
            return None;
        }
        let mut obj = serde_json::Map::new();
        if !must.is_empty() {
            obj.insert("must".to_string(), Value::Array(must));
        }
        if !must_not.is_empty() {
            obj.insert("must_not".to_string(), Value::Array(must_not));
        }
        Some(Value::Object(obj))
    }

    async fn qdrant_post(&self, path: &str, body: &Value) -> ApiResult<Value> {
        if self.url.is_empty() {
            return Err(ApiError::not_implemented("Qdrant search engine URL not configured."));
        }
        let endpoint = format!("{}{}", self.url, path);
        let mut req = self
            .http
            .post(&endpoint)
            .header("content-type", "application/json")
            .header("accept", "application/json")
            .json(body)
            .timeout(Duration::from_secs(15));
        if let Some(key) = self.qdrant_api_key().await {
            req = req.header("api-key", key);
        }
        let resp = req.send().await.map_err(|e| {
            if e.is_timeout() {
                ApiError::gateway_timeout(format!("Qdrant request timed out: {e}"))
            } else {
                ApiError::bad_gateway(format!("Qdrant request failed: {e}"))
            }
        })?;
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(ApiError::bad_gateway(format!(
                "Qdrant {path} returned {st}: {}",
                txt.chars().take(240).collect::<String>()
            )));
        }
        resp.json()
            .await
            .map_err(|e| ApiError::bad_gateway(format!("Invalid Qdrant JSON response: {e}")))
    }

    async fn qdrant_get(&self, path: &str) -> ApiResult<Value> {
        if self.url.is_empty() {
            return Err(ApiError::not_implemented("Qdrant search engine URL not configured."));
        }
        let endpoint = format!("{}{}", self.url, path);
        let mut req = self
            .http
            .get(&endpoint)
            .header("accept", "application/json")
            .timeout(Duration::from_secs(15));
        if let Some(key) = self.qdrant_api_key().await {
            req = req.header("api-key", key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| ApiError::bad_gateway(format!("Qdrant GET {path} failed: {e}")))?;
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            return Err(ApiError::bad_gateway(format!(
                "Qdrant GET {path} returned {st}: {}",
                txt.chars().take(240).collect::<String>()
            )));
        }
        resp.json()
            .await
            .map_err(|e| ApiError::bad_gateway(format!("Invalid Qdrant JSON: {e}")))
    }

    fn parse_points(data: &Value) -> Vec<QdrantSearchHit> {
        let points = data
            .pointer("/result/points")
            .and_then(|v| v.as_array())
            .or_else(|| data.get("result").and_then(|v| v.as_array()));
        let Some(points) = points else {
            return Vec::new();
        };
        let mut hits = Vec::with_capacity(points.len());
        for pt in points {
            let score = pt.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let mut payload = pt.get("payload").cloned().unwrap_or_else(|| json!({}));
            let content = payload
                .as_object_mut()
                .and_then(|m| m.remove("content"))
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_default();
            let key = payload
                .get("_key")
                .and_then(|v| v.as_str())
                .map(String::from)
                .unwrap_or_else(|| {
                    pt.get("id")
                        .map(|v| v.to_string().trim_matches('"').to_string())
                        .unwrap_or_default()
                });
            let paper_id = payload
                .get("paper_id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            hits.push(QdrantSearchHit {
                key,
                paper_id,
                content,
                score,
                metadata: payload,
            });
        }
        hits
    }

    pub async fn search_dense(
        &self,
        query_vector: &[f64],
        top_k: usize,
        allowed_paper_ids: Option<&[String]>,
        excluded_paper_ids: Option<&[String]>,
    ) -> ApiResult<Vec<QdrantSearchHit>> {
        let mut body = json!({
            "query": query_vector,
            "using": "dense",
            "limit": top_k.max(1),
            "with_payload": true,
            "params": {
                "hnsw_ef": 64,
                "quantization": { "rescore": true }
            }
        });
        if let Some(flt) = Self::build_filter(allowed_paper_ids, excluded_paper_ids) {
            body["filter"] = flt;
        }
        let data = self
            .qdrant_post(&format!("/collections/{}/points/query", self.collection), &body)
            .await?;
        Ok(Self::parse_points(&data))
    }

    pub async fn search_sparse(
        &self,
        query_text: &str,
        top_k: usize,
        allowed_paper_ids: Option<&[String]>,
        excluded_paper_ids: Option<&[String]>,
    ) -> ApiResult<Vec<QdrantSearchHit>> {
        let sparse = encode_sparse_vector(query_text);
        if sparse.indices.is_empty() {
            return Ok(Vec::new());
        }
        let mut body = json!({
            "query": sparse,
            "using": "lexical",
            "limit": top_k.max(1),
            "with_payload": true,
        });
        if let Some(flt) = Self::build_filter(allowed_paper_ids, excluded_paper_ids) {
            body["filter"] = flt;
        }
        let data = self
            .qdrant_post(&format!("/collections/{}/points/query", self.collection), &body)
            .await?;
        Ok(Self::parse_points(&data))
    }

    pub async fn delete_paper(&self, paper_id: &str) -> ApiResult<()> {
        if self.url.is_empty() {
            return Ok(());
        }
        let body = json!({
            "filter": {
                "must": [{ "key": "paper_id", "match": { "value": paper_id } }]
            }
        });
        let _ = self
            .qdrant_post(
                &format!("/collections/{}/points/delete?wait=true", self.collection),
                &body,
            )
            .await?;
        Ok(())
    }

    pub async fn index_stats(&self) -> ApiResult<Value> {
        let data = self
            .qdrant_get(&format!("/collections/{}", self.collection))
            .await?;
        let res = data.get("result").cloned().unwrap_or_else(|| json!({}));
        let points_count = res.get("points_count").and_then(|v| v.as_u64()).unwrap_or(0);
        let indexed_vectors_count = res
            .get("indexed_vectors_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(points_count);
        let status = res
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("green");
        Ok(json!({
            "backend": "qdrant",
            "collection": self.collection,
            "status": status,
            "doc_count": points_count,
            "points_count": points_count,
            "indexed_vectors_count": indexed_vectors_count,
        }))
    }

    pub async fn facet_paper_counts(&self, max_papers: usize) -> ApiResult<HashMap<String, u64>> {
        let body = json!({
            "key": "paper_id",
            "limit": max_papers.max(1),
            "exact": true,
        });
        let data = self
            .qdrant_post(&format!("/collections/{}/facet", self.collection), &body)
            .await?;
        let mut counts = HashMap::new();
        if let Some(hits) = data.pointer("/result/hits").and_then(|v| v.as_array()) {
            for h in hits {
                if let (Some(pid), Some(cnt)) = (
                    h.get("value").and_then(|v| v.as_str()),
                    h.get("count").and_then(|v| v.as_u64()),
                ) {
                    counts.insert(pid.to_string(), cnt);
                }
            }
        }
        Ok(counts)
    }

    pub async fn scroll_chunks(
        &self,
        paper_id: Option<&str>,
        limit: usize,
    ) -> ApiResult<Vec<QdrantSearchHit>> {
        let mut body = json!({
            "limit": limit.clamp(1, 2000),
            "with_payload": true,
            "with_vector": false,
        });
        if let Some(pid) = paper_id
            && !pid.is_empty() {
                body["filter"] = json!({
                    "must": [{ "key": "paper_id", "match": { "value": pid } }]
                });
            }
        let data = self
            .qdrant_post(&format!("/collections/{}/points/scroll", self.collection), &body)
            .await?;
        Ok(Self::parse_points(&data))
    }

    /// Execute staged hybrid/semantic/keyword search and return a RagSearchTrace JSON object.
    pub async fn execute_rag_search_trace(
        &self,
        query: &str,
        mode: &str,
        top_k: usize,
        paper_ids: Option<&[String]>,
        excluded_paper_ids: Option<&[String]>,
        trace_source: &str,
    ) -> ApiResult<Value> {
        let t_total = Instant::now();
        let top_k = top_k.clamp(1, 30);
        let stage_limit = (top_k * 2).max(20);
        let query_lower = query.to_lowercase();
        let visual_requested = query_lower.contains("figure")
            || query_lower.contains("fig.")
            || query_lower.contains("chart")
            || query_lower.contains("plot")
            || query_lower.contains("graph")
            || query_lower.contains("table")
            || query_lower.contains("diagram")
            || query_lower.contains("image");

        let (embed_ms, dense_ms, bm25_ms, vector_hits, bm25_hits) = match mode {
            "keyword" => {
                let ts = Instant::now();
                let sparse = self
                    .search_sparse(query, stage_limit, paper_ids, excluded_paper_ids)
                    .await?;
                (0.0, 0.0, ts.elapsed().as_secs_f64() * 1000.0, Vec::new(), sparse)
            }
            "semantic" => {
                let te = Instant::now();
                let vec = self.embed_query(query).await?;
                let ems = te.elapsed().as_secs_f64() * 1000.0;
                let td = Instant::now();
                let dense = self
                    .search_dense(&vec, stage_limit, paper_ids, excluded_paper_ids)
                    .await?;
                (ems, td.elapsed().as_secs_f64() * 1000.0, 0.0, dense, Vec::new())
            }
            _ => {
                // Run embedding + dense concurrently with sparse lexical search
                let dense_fut = async {
                    let te = Instant::now();
                    let vec = self.embed_query(query).await?;
                    let ems = te.elapsed().as_secs_f64() * 1000.0;
                    let td = Instant::now();
                    let hits = self
                        .search_dense(&vec, stage_limit, paper_ids, excluded_paper_ids)
                        .await?;
                    Ok::<_, ApiError>((ems, td.elapsed().as_secs_f64() * 1000.0, hits))
                };
                let sparse_fut = async {
                    let ts = Instant::now();
                    let hits = self
                        .search_sparse(query, stage_limit, paper_ids, excluded_paper_ids)
                        .await?;
                    Ok::<_, ApiError>((ts.elapsed().as_secs_f64() * 1000.0, hits))
                };
                let (d_res, s_res) = tokio::join!(dense_fut, sparse_fut);
                let (ems, dms, dhits) = d_res?;
                let (sms, shits) = s_res?;
                (ems, dms, sms, dhits, shits)
            }
        };

        let t_rrf = Instant::now();
        // RRF fusion (k=60) + chunk-type modifiers matching dynamodb_store.py:348-392
        struct FusedEntry {
            hit: QdrantSearchHit,
            rrf_score: f64,
            vector_rank: Option<usize>,
            bm25_rank: Option<usize>,
            vector_score: Option<f64>,
            bm25_score: Option<f64>,
            sources: Vec<String>,
        }
        let mut by_key: HashMap<String, FusedEntry> = HashMap::new();

        for (idx, h) in vector_hits.iter().enumerate() {
            let rank = idx + 1;
            let contrib = 1.0 / (RRF_K + rank as f64);
            by_key
                .entry(h.key.clone())
                .and_modify(|e| {
                    e.rrf_score += contrib;
                    e.vector_rank = Some(rank);
                    e.vector_score = Some(h.score);
                    if !e.sources.iter().any(|s| s == "vector") {
                        e.sources.push("vector".to_string());
                    }
                })
                .or_insert(FusedEntry {
                    hit: h.clone(),
                    rrf_score: contrib,
                    vector_rank: Some(rank),
                    bm25_rank: None,
                    vector_score: Some(h.score),
                    bm25_score: None,
                    sources: vec!["vector".to_string()],
                });
        }
        for (idx, h) in bm25_hits.iter().enumerate() {
            let rank = idx + 1;
            let contrib = 1.0 / (RRF_K + rank as f64);
            by_key
                .entry(h.key.clone())
                .and_modify(|e| {
                    e.rrf_score += contrib;
                    e.bm25_rank = Some(rank);
                    e.bm25_score = Some(h.score);
                    if !e.sources.iter().any(|s| s == "bm25") {
                        e.sources.push("bm25".to_string());
                    }
                })
                .or_insert(FusedEntry {
                    hit: h.clone(),
                    rrf_score: contrib,
                    vector_rank: None,
                    bm25_rank: Some(rank),
                    vector_score: None,
                    bm25_score: Some(h.score),
                    sources: vec!["bm25".to_string()],
                });
        }

        let mut fused: Vec<FusedEntry> = by_key.into_values().collect();
        for entry in &mut fused {
            let meta = &entry.hit.metadata;
            let chunk_type = meta.get("chunk_type").and_then(|v| v.as_str()).unwrap_or("");
            let is_ref = meta
                .get("is_reference")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let fact_status = meta
                .get("fact_status")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if is_ref || (chunk_type == "visual_figure" && !visual_requested) {
                entry.rrf_score *= 0.35;
            } else if chunk_type == "verified_fact" {
                if fact_status == "superseded" {
                    entry.rrf_score *= 0.1;
                } else {
                    entry.rrf_score *= 1.18;
                }
            }
        }
        fused.sort_by(|a, b| {
            b.rrf_score
                .partial_cmp(&a.rrf_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let rrf_ms = t_rrf.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        let overlap_count = fused
            .iter()
            .filter(|e| e.vector_rank.is_some() && e.bm25_rank.is_some())
            .count();
        let vector_only_count = fused
            .iter()
            .filter(|e| e.vector_rank.is_some() && e.bm25_rank.is_none())
            .count();
        let bm25_only_count = fused
            .iter()
            .filter(|e| e.vector_rank.is_none() && e.bm25_rank.is_some())
            .count();

        let format_hit = |h: &QdrantSearchHit, rank: usize, score: f64, srcs: &[String]| -> Value {
            let m = &h.metadata;
            json!({
                "key": h.key,
                "paper_id": h.paper_id,
                "title": m.get("title").and_then(|v| v.as_str()).unwrap_or(""),
                "chunk_type": m.get("chunk_type").and_then(|v| v.as_str()).unwrap_or("page"),
                "page_number": m.get("page_number").and_then(|v| v.as_i64()),
                "section": m.get("section").and_then(|v| v.as_str()).unwrap_or(""),
                "rank": rank,
                "score": (score * 1_000_000.0).round() / 1_000_000.0,
                "sources": srcs,
                "snippet": h.content.chars().take(300).collect::<String>(),
                "metadata": m,
            })
        };

        let vector_json: Vec<Value> = vector_hits
            .iter()
            .enumerate()
            .map(|(i, h)| format_hit(h, i + 1, h.score, &["vector".to_string()]))
            .collect();
        let bm25_json: Vec<Value> = bm25_hits
            .iter()
            .enumerate()
            .map(|(i, h)| format_hit(h, i + 1, h.score, &["bm25".to_string()]))
            .collect();
        let rrf_json: Vec<Value> = fused
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut v = format_hit(&e.hit, i + 1, e.rrf_score, &e.sources);
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("vector_rank".to_string(), json!(e.vector_rank));
                    obj.insert("bm25_rank".to_string(), json!(e.bm25_rank));
                    obj.insert("vector_score".to_string(), json!(e.vector_score));
                    obj.insert("bm25_score".to_string(), json!(e.bm25_score));
                    obj.insert("rrf_score".to_string(), json!((e.rrf_score * 1_000_000.0).round() / 1_000_000.0));
                }
                v
            })
            .collect();
        let final_results: Vec<Value> = rrf_json.iter().take(top_k).cloned().collect();

        let search_id = format!("rag-{}", &uuid::Uuid::new_v4().simple().to_string()[..12]);
        let round2 = |v: f64| (v * 100.0).round() / 100.0;

        Ok(json!({
            "search_id": search_id,
            "timestamp_ms": now_ms(),
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "trace_source": trace_source,
            "paper_ids": paper_ids.unwrap_or(&[]),
            "excluded_paper_ids": excluded_paper_ids.unwrap_or(&[]),
            "reranker_used": false,
            "reranker_model": "",
            "latency": {
                "vector_ms": round2(embed_ms + dense_ms),
                "embed_ms": round2(embed_ms),
                "dense_ms": round2(dense_ms),
                "bm25_ms": round2(bm25_ms),
                "bm25_index_load_ms": 0.0,
                "bm25_score_ms": round2(bm25_ms),
                "rrf_ms": round2(rrf_ms),
                "rerank_ms": 0.0,
                "total_ms": round2(total_ms),
            },
            "counts": {
                "vector_hits": vector_hits.len(),
                "bm25_hits": bm25_hits.len(),
                "rrf_candidates": fused.len(),
                "overlap_count": overlap_count,
                "vector_only_count": vector_only_count,
                "bm25_only_count": bm25_only_count,
                "reranked_hits": final_results.len(),
            },
            "vector_results": vector_json,
            "bm25_results": bm25_json,
            "rrf_results": rrf_json,
            "reranked_results": final_results,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reported_stopwords_match_the_live_tokenizer() {
        let params = sparse_index_parameters();
        let sample = params["stopwords_sample"].as_array().unwrap();
        assert!(!sample.is_empty());
        assert_eq!(params["stopword_count"], stopword_set().len());
        for word in sample {
            let (tokens, _, removed, _) = tokenize_with_breakdown(word.as_str().unwrap());
            assert!(tokens.is_empty());
            assert_eq!(removed, [word.as_str().unwrap()]);
        }
    }
}

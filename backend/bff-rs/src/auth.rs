use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::{HeaderMap, StatusCode};
use base64::Engine as _;
use jsonwebtoken::{decode, decode_header, Algorithm, DecodingKey, Validation};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::sync::RwLock;

use crate::config::BffConfig;
use crate::error::{ApiError, ApiResult};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthenticatedUser {
    pub user_id: String,
    pub email: String,
    pub username: String,
    pub groups: Vec<String>,
}

impl AuthenticatedUser {
    pub fn anonymous() -> Self {
        Self {
            user_id: "anonymous".to_string(),
            email: String::new(),
            username: "anonymous".to_string(),
            groups: Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct JwksResponse {
    keys: Vec<JwkKey>,
}

#[derive(Debug, Deserialize, Clone)]
struct JwkKey {
    kid: String,
    n: String,
    e: String,
    #[serde(default)]
    kty: String,
}

#[derive(Debug, Deserialize)]
struct JwtClaims {
    sub: Option<String>,
    email: Option<String>,
    #[serde(rename = "cognito:username")]
    cognito_username: Option<String>,
    username: Option<String>,
    #[serde(rename = "cognito:groups", default)]
    cognito_groups: Vec<String>,
    token_use: Option<String>,
    client_id: Option<String>,
    aud: Option<serde_json::Value>,
    iss: Option<String>,
    #[allow(dead_code)]
    exp: Option<u64>,
}

struct CachedJwks {
    keys: HashMap<String, JwkKey>,
    fetched_at: Instant,
}

#[derive(Clone)]
pub struct CognitoJwtVerifier {
    region: String,
    user_pool_id: String,
    client_id: String,
    enforce_auth: bool,
    allow_insecure_dev_auth: bool,
    http: reqwest::Client,
    jwks_cache: Arc<RwLock<Option<CachedJwks>>>,
}

impl CognitoJwtVerifier {
    pub fn new(cfg: &BffConfig, http: reqwest::Client) -> Self {
        Self {
            region: cfg.aws_region.clone(),
            user_pool_id: cfg.cognito_user_pool_id.clone(),
            client_id: cfg.cognito_client_id.clone(),
            enforce_auth: cfg.require_auth,
            allow_insecure_dev_auth: cfg.allow_insecure_dev_auth
                && matches!(cfg.environment.as_str(), "dev" | "local" | "test"),
            http,
            jwks_cache: Arc::new(RwLock::new(None)),
        }
    }

    pub fn verifies_cryptographically(&self) -> bool {
        !self.user_pool_id.is_empty()
    }

    pub fn enforce_auth(&self) -> bool {
        self.enforce_auth
    }

    fn issuer(&self) -> String {
        format!(
            "https://cognito-idp.{}.amazonaws.com/{}",
            self.region, self.user_pool_id
        )
    }

    async fn get_jwk(&self, kid: &str) -> ApiResult<JwkKey> {
        {
            let guard = self.jwks_cache.read().await;
            if let Some(cached) = guard.as_ref()
                && cached.fetched_at.elapsed() < Duration::from_secs(3600)
                    && let Some(key) = cached.keys.get(kid) {
                        return Ok(key.clone());
                    }
        }
        let jwks_url = format!("{}/.well-known/jwks.json", self.issuer());
        let resp = self
            .http
            .get(&jwks_url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| ApiError::unauthorized(format!("Unable to fetch JWKS: {e}")))?;
        if !resp.status().is_success() {
            return Err(ApiError::unauthorized("Unable to fetch Cognito JWKS."));
        }
        let body: JwksResponse = resp
            .json()
            .await
            .map_err(|_| ApiError::unauthorized("Invalid Cognito JWKS payload."))?;
        let mut map = HashMap::new();
        for k in body.keys {
            if k.kty.is_empty() || k.kty == "RSA" {
                map.insert(k.kid.clone(), k);
            }
        }
        let found = map.get(kid).cloned();
        *self.jwks_cache.write().await = Some(CachedJwks {
            keys: map,
            fetched_at: Instant::now(),
        });
        found.ok_or_else(|| ApiError::unauthorized("Unknown JWT signing key (kid)."))
    }

    pub async fn authenticate(&self, authorization: Option<&str>) -> ApiResult<AuthenticatedUser> {
        let token = extract_bearer_token(authorization);
        let Some(token) = token else {
            if self.enforce_auth {
                return Err(ApiError::unauthorized("Missing Authorization Bearer token."));
            }
            return Ok(AuthenticatedUser::anonymous());
        };

        if self.user_pool_id.is_empty() {
            // Fail closed: without a Cognito pool there is nothing to verify signatures
            // against. Unsigned tokens are only accepted when local dev explicitly opts in.
            if !self.allow_insecure_dev_auth {
                tracing::error!("COGNITO_USER_POOL_ID is not configured; rejecting Bearer token.");
                return Err(ApiError::unauthorized("Authentication is not configured."));
            }
            if let Some(claims) = decode_unverified_jwt_claims(token) {
                let sub = claims.sub.unwrap_or_else(|| "anonymous".to_string());
                let email = claims.email.unwrap_or_default().trim().to_lowercase();
                let username = claims
                    .cognito_username
                    .or(claims.username)
                    .unwrap_or_else(|| sub.clone());
                return Ok(AuthenticatedUser {
                    user_id: sub,
                    email,
                    username,
                    groups: claims.cognito_groups,
                });
            }
            if self.enforce_auth {
                return Err(ApiError::unauthorized("Invalid Bearer token."));
            }
            return Ok(AuthenticatedUser::anonymous());
        }

        let header = decode_header(token)
            .map_err(|_| ApiError::unauthorized("Invalid JWT header."))?;
        if header.alg != Algorithm::RS256 {
            return Err(ApiError::unauthorized("Unsupported JWT algorithm."));
        }
        let kid = header
            .kid
            .ok_or_else(|| ApiError::unauthorized("JWT missing kid header."))?;
        let jwk = self.get_jwk(&kid).await?;
        let decoding_key = DecodingKey::from_rsa_components(&jwk.n, &jwk.e)
            .map_err(|_| ApiError::unauthorized("Invalid RSA JWKS key."))?;

        let mut validation = Validation::new(Algorithm::RS256);
        validation.validate_aud = false;
        validation.validate_exp = true;
        validation.set_issuer(&[self.issuer()]);

        let token_data = decode::<JwtClaims>(token, &decoding_key, &validation)
            .map_err(|e| {
                tracing::warn!(error = %e, "Cognito JWT verification failed");
                ApiError::unauthorized("Invalid or expired JWT.")
            })?;
        let claims = token_data.claims;

        if let Some(ref iss) = claims.iss
            && iss != &self.issuer() {
                return Err(ApiError::unauthorized("JWT issuer mismatch."));
            }
        if let Some(ref tu) = claims.token_use
            && tu != "access" && tu != "id" {
                return Err(ApiError::unauthorized("Unsupported Cognito token_use."));
            }
        if !self.client_id.is_empty() {
            let claim_client = claims.client_id.as_deref().or_else(|| {
                claims.aud.as_ref().and_then(|v| v.as_str())
            });
            if claim_client != Some(self.client_id.as_str()) {
                return Err(ApiError::unauthorized("JWT client_id/aud mismatch."));
            }
        }
        let sub = claims
            .sub
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ApiError::unauthorized("JWT missing sub claim."))?;
        let email = claims.email.unwrap_or_default().trim().to_lowercase();
        let username = claims
            .cognito_username
            .or(claims.username)
            .unwrap_or_else(|| sub.clone());

        Ok(AuthenticatedUser {
            user_id: sub,
            email,
            username,
            groups: claims.cognito_groups,
        })
    }
}

fn decode_unverified_jwt_claims(token: &str) -> Option<JwtClaims> {
    let mut parts = token.split('.');
    let _header = parts.next()?;
    let payload_b64 = parts.next()?;
    let _sig = parts.next()?;
    let decoded = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload_b64)
        .ok()?;
    serde_json::from_slice(&decoded).ok()
}

pub fn extract_bearer_token(authorization: Option<&str>) -> Option<&str> {
    let raw = authorization?.trim();
    let mut split = raw.split_whitespace();
    let scheme = split.next()?;
    let token = split.next()?;
    if scheme.eq_ignore_ascii_case("bearer") && !token.is_empty() {
        Some(token)
    } else {
        None
    }
}

pub fn has_bearer_auth(headers: &HeaderMap) -> bool {
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok());
    extract_bearer_token(auth).is_some()
}

/// Origin check driven by config: enforces the shared CloudFront header, or only logs a
/// mismatch while `ORIGIN_VERIFY_MODE=report` during rollout.
pub fn check_origin(headers: &HeaderMap, cfg: &BffConfig) -> ApiResult<()> {
    match verify_origin_secret(headers, &cfg.origin_verify_secret) {
        Err(_) if cfg.origin_verify_report_only => {
            tracing::warn!("Request without a valid X-Origin-Verify header (report-only mode).");
            Ok(())
        }
        other => other,
    }
}

pub fn verify_origin_secret(headers: &HeaderMap, expected: &str) -> ApiResult<()> {
    let expected = expected.trim();
    if expected.is_empty() {
        return Ok(());
    }
    let provided = headers
        .get("x-origin-verify")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    let ok = provided.len() == expected.len()
        && bool::from(provided.as_bytes().ct_eq(expected.as_bytes()));
    if !ok {
        return Err(ApiError::forbidden("Forbidden origin request."));
    }
    Ok(())
}

pub fn extract_client_ip(headers: &HeaderMap, trusted_proxy_hops: usize) -> String {
    if trusted_proxy_hops > 0
        && let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
            let parts: Vec<&str> = xff
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if !parts.is_empty() {
                let idx = parts.len().saturating_sub(trusted_proxy_hops);
                return parts[idx].to_string();
            }
        }
    "unknown".to_string()
}

struct RateLimiterInner {
    buckets: HashMap<String, VecDeque<Instant>>,
    order: VecDeque<String>,
}

#[derive(Clone)]
/// In-memory, per-process limiter. On Lambda every concurrent execution environment has its
/// own counters (reset on cold start), so this damps abuse but is not a global quota.
pub struct SlidingWindowRateLimiter {
    limit: usize,
    window: Duration,
    max_keys: usize,
    inner: Arc<Mutex<RateLimiterInner>>,
}

impl SlidingWindowRateLimiter {
    pub fn new(limit_per_min: usize) -> Self {
        Self {
            limit: limit_per_min,
            window: Duration::from_secs(60),
            max_keys: 10_000,
            inner: Arc::new(Mutex::new(RateLimiterInner {
                buckets: HashMap::new(),
                order: VecDeque::new(),
            })),
        }
    }

    pub fn enabled(&self) -> bool {
        self.limit > 0
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn check_and_record(&self, key: &str) -> Result<(), u64> {
        if self.limit == 0 {
            return Ok(());
        }
        let now = Instant::now();
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let is_new = !guard.buckets.contains_key(key);
        if is_new && guard.buckets.len() >= self.max_keys {
            while guard.buckets.len() >= self.max_keys {
                if let Some(old_k) = guard.order.pop_front() {
                    guard.buckets.remove(&old_k);
                } else {
                    break;
                }
            }
        }
        if is_new {
            guard.order.push_back(key.to_string());
        }
        let bucket = guard.buckets.entry(key.to_string()).or_default();
        while let Some(&front) = bucket.front() {
            if now.duration_since(front) >= self.window {
                bucket.pop_front();
            } else {
                break;
            }
        }
        if bucket.len() >= self.limit {
            let oldest = *bucket.front().unwrap_or(&now);
            let elapsed = now.duration_since(oldest);
            let remaining = self.window.saturating_sub(elapsed).as_secs_f64().ceil() as u64;
            return Err(remaining.max(1));
        }
        bucket.push_back(now);
        Ok(())
    }

    pub fn rate_limit_error(&self, retry_after: u64) -> ApiError {
        ApiError::too_many_requests(
            format!(
                "Rate limit exceeded ({} requests per minute for unauthenticated users). Sign in for higher limits.",
                self.limit
            ),
            Some(retry_after),
        )
    }
}

pub fn rate_limit_429_response(limit: usize, retry_after: u64) -> axum::response::Response {
    use axum::response::IntoResponse;
    ApiError {
        status: StatusCode::TOO_MANY_REQUESTS,
        detail: format!(
            "Rate limit exceeded ({limit} requests per minute for unauthenticated users). Sign in for higher limits."
        ),
        retry_after: Some(retry_after),
    }
    .into_response()
}

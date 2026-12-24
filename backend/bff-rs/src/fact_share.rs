use std::collections::HashSet;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ab_glyph::{Font, FontArc, GlyphId, PxScale, ScaleFont, point};
use aws_sdk_s3::Client as S3Client;
use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures::stream::{self, StreamExt};
use serde_json::{Value, json};
use tokio::sync::RwLock;

use crate::auth::check_origin;
use crate::error::{ApiError, ApiResult};
use crate::feed::{FeedCategory, ensure_fact_defaults};
use crate::routes::AppState;

const OG_WIDTH: u32 = 1200;
const OG_HEIGHT: u32 = 630;
const SPA_HTML_CACHE_TTL: Duration = Duration::from_secs(30);

// ---------------------------------------------------------------------------
// S3 SPA index.html Cache (for /facts/{fact_id} SSR Open Graph injection)
// ---------------------------------------------------------------------------

struct SpaHtmlEntry {
    html: String,
    expires_at: Instant,
}

pub struct SpaHtmlCache {
    inner: RwLock<Option<SpaHtmlEntry>>,
}

impl Default for SpaHtmlCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SpaHtmlCache {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(None),
        }
    }

    pub async fn get_index_html(&self, s3: &S3Client, bucket: &str) -> Option<String> {
        let trimmed = bucket.trim();
        if trimmed.is_empty() {
            return None;
        }
        {
            let guard = self.inner.read().await;
            if let Some(entry) = guard.as_ref()
                && Instant::now() < entry.expires_at
            {
                return Some(entry.html.clone());
            }
        }

        let obj = s3
            .get_object()
            .bucket(trimmed)
            .key("index.html")
            .send()
            .await
            .ok()?;
        let bytes = obj.body.collect().await.ok()?.into_bytes();
        let html = String::from_utf8(bytes.to_vec()).ok()?;
        {
            let mut guard = self.inner.write().await;
            *guard = Some(SpaHtmlEntry {
                html: html.clone(),
                expires_at: Instant::now() + SPA_HTML_CACHE_TTL,
            });
        }
        Some(html)
    }
}

// ---------------------------------------------------------------------------
// Public Study & Fact Card Builders
// ---------------------------------------------------------------------------

/// Strip private/internal metadata and return safe public bibliographic study details.
pub fn sanitize_public_study(meta: &Value, role: &str, citation_pages: &[i64]) -> Value {
    let analysis = meta.get("analysis").filter(|v| v.is_object());
    let str_field = |obj: Option<&Value>, key: &str| -> String {
        obj.and_then(|o| o.get(key))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let str_vec = |obj: Option<&Value>, key: &str, max_items: usize| -> Vec<String> {
        obj.and_then(|o| o.get(key))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .take(max_items)
                    .collect()
            })
            .unwrap_or_default()
    };

    let paper_id = str_field(Some(meta), "paper_id");
    let title = {
        let t = str_field(Some(meta), "title");
        if t.is_empty() {
            str_field(analysis, "title")
        } else {
            t
        }
    };
    let authors = str_vec(analysis, "authors", 12);
    let journal = str_field(analysis, "journal");
    let publication_year = analysis
        .and_then(|a| a.get("publication_year"))
        .and_then(|v| v.as_i64());
    let doi = str_field(Some(meta), "doi");
    let arxiv_id = str_field(Some(meta), "arxiv_id");
    let source_url = {
        let u = str_field(Some(meta), "source_url");
        if u.starts_with("https://") || u.starts_with("http://") {
            u
        } else {
            let r = str_field(Some(meta), "source_ref");
            if r.starts_with("https://") || r.starts_with("http://") {
                r
            } else {
                String::new()
            }
        }
    };
    let page_count = meta.get("page_count").and_then(|v| v.as_i64()).unwrap_or(0);
    let summary = str_field(analysis, "summary");
    let study_type = str_field(analysis, "study_type");
    let sample_size = str_field(analysis, "sample_size");
    let main_approach = str_field(analysis, "main_approach");
    let key_findings = str_vec(analysis, "key_findings", 6);
    let limitations = str_vec(analysis, "limitations", 4);
    let topics = str_vec(analysis, "topics", 6);

    json!({
        "paper_id": paper_id,
        "role": role,
        "title": title,
        "authors": authors,
        "journal": journal,
        "publication_year": publication_year,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "source_url": source_url,
        "page_count": page_count,
        "summary": summary,
        "study_type": study_type,
        "sample_size": sample_size,
        "main_approach": main_approach,
        "key_findings": key_findings,
        "limitations": limitations,
        "topics": topics,
        "citation_pages": citation_pages,
    })
}

pub fn build_fact_card(raw_fact: Value, profile: Option<&Value>) -> Value {
    let mut fact = ensure_fact_defaults(raw_fact);
    let category = FeedCategory::from_fact(&fact);
    let fid = fact
        .get("fact_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let pid = fact
        .get("paper_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let visual_url = match fact.get("visual_asset_id").and_then(|v| v.as_str()) {
        Some(aid) if !aid.is_empty() => format!("/api/papers/{pid}/visuals/{aid}"),
        _ => String::new(),
    };

    let (is_saved, is_liked, evidence_updated) = if let Some(prof) = profile {
        let contains_id = |field: &str| -> bool {
            prof.get(field)
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().any(|v| v.as_str() == Some(fid.as_str())))
                .unwrap_or(false)
        };
        let saved = contains_id("saved_fact_ids");
        let liked = contains_id("liked_fact_ids");
        let current_ch_ver = fact
            .get("challenge_version")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let seen_ver = prof
            .get("saved_fact_versions")
            .and_then(|v| v.get(&fid))
            .and_then(|v| v.as_i64());
        let updated = saved && seen_ver.map(|v| current_ch_ver > v).unwrap_or(false);
        (saved, liked, updated)
    } else {
        (false, false, false)
    };

    if let Some(obj) = fact.as_object_mut() {
        obj.insert("category".into(), json!(category));
        obj.insert("relevance_score".into(), json!(0.0));
        obj.insert("matched_interests".into(), json!([]));
        obj.insert("saved".into(), json!(is_saved));
        obj.insert("liked".into(), json!(is_liked));
        obj.insert("evidence_updated".into(), json!(evidence_updated));
        obj.insert("visual_image_url".into(), json!(visual_url));
    }
    fact
}

fn paper_role_rank(role: &str) -> u8 {
    match role {
        "primary" => 0,
        "supporting" => 1,
        "contradicting" => 2,
        _ => 9,
    }
}

/// Freshly read facts of one paper followed by the cached facts they do not replace.
pub fn merge_facts(fresh: Vec<Value>, cached: &[Value]) -> Vec<Value> {
    let fresh_ids: HashSet<String> = fresh
        .iter()
        .filter_map(|f| f.get("fact_id")?.as_str().map(str::to_string))
        .collect();
    let mut merged = fresh;
    merged.extend(
        cached
            .iter()
            .filter(|f| {
                f.get("fact_id")
                    .and_then(Value::as_str)
                    .is_none_or(|id| !fresh_ids.contains(id))
            })
            .cloned(),
    );
    merged
}

pub fn list_related_facts_for_paper(
    paper_id: &str,
    all_facts: &[Value],
    profile: Option<&Value>,
    limit: usize,
) -> Vec<Value> {
    let target = paper_id.trim();
    if target.is_empty() {
        return Vec::new();
    }
    let capped = limit.clamp(1, 100);
    let mut matched: Vec<(u8, i64, String, Value, &'static str)> = Vec::new();

    for raw in all_facts {
        let fact = ensure_fact_defaults(raw.clone());
        let vstatus = fact
            .get("verification_status")
            .and_then(Value::as_str)
            .unwrap_or("unverified");
        if vstatus != "verified" {
            continue;
        }
        let fstatus = fact
            .get("fact_status")
            .and_then(Value::as_str)
            .unwrap_or("active");
        if fstatus == "superseded" {
            continue;
        }
        let role = collect_study_refs(&fact)
            .into_iter()
            .find(|(pid, _, _)| pid == target)
            .map(|(_, r, _)| r);
        let Some(role) = role else {
            continue;
        };
        let created_at_ms = fact
            .get("created_at_ms")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let fid = fact
            .get("fact_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        matched.push((paper_role_rank(role), created_at_ms, fid, fact, role));
    }

    matched.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    matched
        .into_iter()
        .take(capped)
        .map(|(_, _, _, fact, role)| {
            let mut card = build_fact_card(fact, profile);
            if let Some(obj) = card.as_object_mut() {
                obj.insert("paper_role".into(), json!(role));
            }
            card
        })
        .collect()
}

pub fn collect_study_refs(fact: &Value) -> Vec<(String, &'static str, Vec<i64>)> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut refs: Vec<(String, &'static str, Vec<i64>)> = Vec::new();

    let citation_pages: Vec<i64> = fact
        .get("citation_pages")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|v| v.as_i64()).collect())
        .unwrap_or_default();

    if let Some(pid) = fact
        .get("paper_id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        && seen.insert(pid.to_string())
    {
        refs.push((pid.to_string(), "primary", citation_pages));
    }

    if let Some(arr) = fact.get("supporting_paper_ids").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(pid) = item.as_str().map(str::trim).filter(|s| !s.is_empty())
                && seen.insert(pid.to_string())
            {
                refs.push((pid.to_string(), "supporting", Vec::new()));
            }
        }
    }

    if let Some(arr) = fact
        .get("contradicting_paper_ids")
        .and_then(|v| v.as_array())
    {
        for item in arr {
            if let Some(pid) = item.as_str().map(str::trim).filter(|s| !s.is_empty())
                && seen.insert(pid.to_string())
            {
                refs.push((pid.to_string(), "contradicting", Vec::new()));
            }
        }
    }

    if let Some(arr) = fact.get("challenges").and_then(|v| v.as_array()) {
        for ch in arr {
            if let Some(pid) = ch
                .get("paper_id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                && seen.insert(pid.to_string())
            {
                refs.push((pid.to_string(), "contradicting", Vec::new()));
            }
        }
    }

    refs
}

fn count_fact_studies(fact: &Value) -> usize {
    collect_study_refs(fact).len().max(1)
}

async fn find_public_fact(state: &AppState, fact_id: &str) -> ApiResult<Option<Value>> {
    let trimmed = fact_id.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Ok(None);
    }
    let raw = if let Some(cached) = state.feed_cache.find_in_snapshot(trimmed).await {
        Some(cached)
    } else {
        state.sessions.get_fact(trimmed).await?
    };
    let Some(fact) = raw else {
        return Ok(None);
    };
    let status = fact
        .get("verification_status")
        .and_then(|v| v.as_str())
        .unwrap_or("verified");
    if status == "rejected" {
        return Ok(None);
    }
    Ok(Some(ensure_fact_defaults(fact)))
}

async fn fetch_public_studies(state: &AppState, fact: &Value) -> Vec<Value> {
    let study_refs = collect_study_refs(fact);
    if study_refs.is_empty() {
        return Vec::new();
    }
    let owned_refs: Vec<(usize, String, String, Vec<i64>)> = study_refs
        .into_iter()
        .enumerate()
        .map(|(idx, (pid, role, pages))| (idx, pid, role.to_string(), pages))
        .collect();
    let storage = Arc::clone(&state.agent_storage);
    let results: Vec<Option<(usize, Value)>> = stream::iter(owned_refs)
        .map(move |(idx, pid, role, pages)| {
            let st = Arc::clone(&storage);
            async move {
                let meta = st.get_paper_meta(&pid).await.ok()??;
                Some((idx, sanitize_public_study(&meta, &role, &pages)))
            }
        })
        .buffer_unordered(8)
        .collect()
        .await;

    let mut ordered: Vec<(usize, Value)> = results.into_iter().flatten().collect();
    ordered.sort_by_key(|(idx, _)| *idx);
    ordered.into_iter().map(|(_, v)| v).collect()
}

// ---------------------------------------------------------------------------
// HTML Escaping & Open Graph Injection
// ---------------------------------------------------------------------------

pub fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn sanitize_host(raw: &str) -> Option<String> {
    let first = raw.split(',').next().unwrap_or("").trim();
    if first.is_empty() || first.len() > 253 {
        return None;
    }
    if first
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':'))
    {
        Some(first.to_string())
    } else {
        None
    }
}

pub fn resolve_public_origin(headers: &HeaderMap, configured_base_url: &str) -> String {
    let configured = configured_base_url.trim().trim_end_matches('/');
    if !configured.is_empty()
        && (configured.starts_with("https://") || configured.starts_with("http://"))
    {
        return configured.to_string();
    }

    let proto_header = headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.split(',').next().unwrap_or("").trim().to_ascii_lowercase());

    if let Some(host) = headers
        .get("x-forwarded-host")
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_host)
    {
        let scheme = match proto_header.as_deref() {
            Some("http") => "http",
            Some("https") => "https",
            _ if host.starts_with("localhost") || host.starts_with("127.0.0.1") => "http",
            _ => "https",
        };
        return format!("{scheme}://{host}");
    }

    if let Some(host) = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_host)
    {
        let scheme = if host.starts_with("localhost") || host.starts_with("127.0.0.1") {
            "http"
        } else {
            "https"
        };
        return format!("{scheme}://{host}");
    }

    String::new()
}

pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    let cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.chars().count() <= max_chars {
        return cleaned;
    }
    let target = max_chars.saturating_sub(1);
    let mut cut: String = cleaned.chars().take(target).collect();
    if let Some(pos) = cut.rfind(' ')
        && pos > target / 2
    {
        cut.truncate(pos);
    }
    format!("{}…", cut.trim_end_matches([' ', ',', ';', ':', '.']))
}

fn evidence_label(rating: i64) -> &'static str {
    if rating >= 4 {
        "Strong Evidence"
    } else if rating == 3 {
        "Moderate Evidence"
    } else {
        "Low Evidence"
    }
}

fn challenge_label(status: &str) -> Option<&'static str> {
    match status {
        "weakened" => Some("Weakened"),
        "contested" => Some("Contested"),
        "nuanced" => Some("Nuanced"),
        "robust" => Some("Stress-tested"),
        _ => None,
    }
}

/// Headline of a shared fact: its plain question, or the finding for facts without one.
pub(crate) fn share_headline(fact: &Value) -> &str {
    trimmed_field(fact, "intro_question")
        .or_else(|| trimmed_field(fact, "claim_text"))
        .unwrap_or("Research finding")
}

/// The answer below the headline, in the simplest wording the fact has.
fn share_summary(fact: &Value) -> &str {
    let answer = trimmed_field(fact, "intro_question")
        .and_then(|_| trimmed_field(fact, "simple_finding").or_else(|| trimmed_field(fact, "claim_text")));
    answer
        .or_else(|| trimmed_field(fact, "plain_description"))
        .or_else(|| trimmed_field(fact, "key_caveat"))
        .unwrap_or("")
}

pub(crate) fn trimmed_field<'a>(fact: &'a Value, key: &str) -> Option<&'a str> {
    fact.get(key)?.as_str().map(str::trim).filter(|s| !s.is_empty())
}

fn build_meta_description(fact: &Value, study_count: usize) -> String {
    let rating = fact
        .get("evidence_rating")
        .and_then(|v| v.as_i64())
        .unwrap_or(3);
    let design = fact
        .get("study_design_label")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let sample = fact
        .get("sample_size")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    let mut prefix_parts = vec![evidence_label(rating).to_string()];
    if !design.is_empty() {
        prefix_parts.push(design.to_string());
    }
    if !sample.is_empty() {
        prefix_parts.push(sample.to_string());
    }
    if study_count > 1 {
        prefix_parts.push(format!("{study_count} studies"));
    }

    let labels = prefix_parts.join(" · ");
    let summary = match share_summary(fact) {
        "" => trimmed_field(fact, "paper_title").unwrap_or(""),
        text => text,
    };
    if summary.is_empty() {
        return truncate_chars(&labels, 220);
    }
    // Apps cut long descriptions, so the plain sentence comes before the labels.
    truncate_chars(&format!("{} ({labels})", truncate_chars(summary, 160)), 220)
}

/// Link preview tags of a shared page.
pub fn share_meta_block(share_url: &str, image_url: &str, title: &str, description: &str) -> String {
    format!(
        concat!(
            "    <link rel=\"canonical\" href=\"{url}\" />\n",
            "    <meta property=\"og:type\" content=\"article\" />\n",
            "    <meta property=\"og:site_name\" content=\"Paper Q&amp;A\" />\n",
            "    <meta property=\"og:url\" content=\"{url}\" />\n",
            "    <meta property=\"og:title\" content=\"{og_title}\" />\n",
            "    <meta property=\"og:description\" content=\"{desc}\" />\n",
            "    <meta property=\"og:image\" content=\"{img}\" />\n",
            "    <meta property=\"og:image:secure_url\" content=\"{img}\" />\n",
            "    <meta property=\"og:image:type\" content=\"image/png\" />\n",
            "    <meta property=\"og:image:width\" content=\"{w}\" />\n",
            "    <meta property=\"og:image:height\" content=\"{h}\" />\n",
            "    <meta property=\"og:image:alt\" content=\"{og_title}\" />\n",
            "    <meta name=\"twitter:card\" content=\"summary_large_image\" />\n",
            "    <meta name=\"twitter:title\" content=\"{og_title}\" />\n",
            "    <meta name=\"twitter:description\" content=\"{desc}\" />\n",
            "    <meta name=\"twitter:image\" content=\"{img}\" />\n"
        ),
        url = html_escape(share_url),
        og_title = html_escape(title),
        desc = html_escape(description),
        img = html_escape(image_url),
        w = OG_WIDTH,
        h = OG_HEIGHT,
    )
}

/// Puts a shared page's title, description and preview tags into the app's index.html.
pub fn inject_share_head(
    template: &str,
    page_title: &str,
    description: &str,
    meta_block: &str,
) -> String {
    let mut html = template.to_string();
    if let (Some(start), Some(end)) = (html.find("<title>"), html.find("</title>"))
        && start < end
    {
        html.replace_range(
            start..end + "</title>".len(),
            &format!("<title>{}</title>", html_escape(page_title)),
        );
    }
    // Replace existing <meta name="description" ... /> if present
    if let Some(meta_start) = html.find("<meta\n      name=\"description\"")
        .or_else(|| html.find("<meta name=\"description\""))
        && let Some(rel_end) = html[meta_start..].find('>')
    {
        html.replace_range(
            meta_start..meta_start + rel_end + 1,
            &format!(
                "<meta name=\"description\" content=\"{}\" />",
                html_escape(description)
            ),
        );
    }
    if let Some(head_close) = html.find("</head>") {
        html.insert_str(head_close, meta_block);
    }
    html
}

pub fn render_fact_share_html(
    spa_template: Option<&str>,
    fact: Option<&Value>,
    studies: &[Value],
    fact_id: &str,
    public_origin: &str,
) -> String {
    let share_path = format!("/facts/{fact_id}");
    let share_url = if public_origin.is_empty() {
        share_path.clone()
    } else {
        format!("{public_origin}{share_path}")
    };
    let og_image_url = if public_origin.is_empty() {
        format!("/api/feed/{fact_id}/og-image.png")
    } else {
        format!("{public_origin}/api/feed/{fact_id}/og-image.png")
    };

    let (page_title, og_title, meta_desc, og_block) = if let Some(f) = fact {
        let short_claim = truncate_chars(share_headline(f), 96);
        let study_count = studies.len().max(count_fact_studies(f));
        let desc = build_meta_description(f, study_count);
        let title_full = format!("{short_claim} — Paper Q&A");

        let block = share_meta_block(&share_url, &og_image_url, &short_claim, &desc);
        (title_full, short_claim, desc, block)
    } else {
        let title_full = "Finding not found — Paper Q&A".to_string();
        let desc = "This shared research finding could not be found on Paper Q&A.".to_string();
        let block = format!(
            concat!(
                "    <meta property=\"og:type\" content=\"website\" />\n",
                "    <meta property=\"og:site_name\" content=\"Paper Q&amp;A\" />\n",
                "    <meta property=\"og:title\" content=\"{title}\" />\n",
                "    <meta property=\"og:description\" content=\"{desc}\" />\n"
            ),
            title = html_escape(&title_full),
            desc = html_escape(&desc),
        );
        (title_full.clone(), title_full, desc, block)
    };

    if let Some(template) = spa_template {
        return inject_share_head(template, &page_title, &meta_desc, &og_block);
    }

    // Fallback self-contained HTML when S3 SPA template is unavailable (e.g., local dev / unit tests)
    let paper_title = fact
        .and_then(|f| f.get("paper_title"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    format!(
        concat!(
            "<!doctype html>\n",
            "<html lang=\"en\">\n",
            "  <head>\n",
            "    <meta charset=\"UTF-8\" />\n",
            "    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />\n",
            "    <title>{title}</title>\n",
            "    <meta name=\"description\" content=\"{desc}\" />\n",
            "{og_block}",
            "  </head>\n",
            "  <body style=\"font-family: Georgia, serif; background:#f3f1ec; color:#141413; max-width:720px; margin:48px auto; padding:24px;\">\n",
            "    <p style=\"font-family: system-ui, sans-serif; font-size:12px; letter-spacing:0.12em; text-transform:uppercase; color:#5f5c55;\">Paper Q&amp;A · Verified Finding</p>\n",
            "    <h1 style=\"font-size:32px; line-height:1.25;\">{og_title}</h1>\n",
            "    <p style=\"font-family: system-ui, sans-serif; font-size:16px; line-height:1.6; color:#484641;\">{desc}</p>\n",
            "    <p style=\"font-family: system-ui, sans-serif; font-size:14px; color:#5f5c55;\">{paper}</p>\n",
            "  </body>\n",
            "</html>\n"
        ),
        title = html_escape(&page_title),
        og_title = html_escape(&og_title),
        desc = html_escape(&meta_desc),
        og_block = og_block,
        paper = html_escape(paper_title),
    )
}

// ---------------------------------------------------------------------------
// 1200x630 Editorial Open Graph PNG Renderer (pure Rust: ab_glyph + png)
// ---------------------------------------------------------------------------

struct OgFonts {
    serif_bold: Option<FontArc>,
    sans_regular: Option<FontArc>,
    sans_bold: Option<FontArc>,
}

fn load_first_font(paths: &[&str]) -> Option<FontArc> {
    for path in paths {
        if let Ok(bytes) = std::fs::read(path)
            && let Ok(font) = FontArc::try_from_vec(bytes)
        {
            return Some(font);
        }
    }
    None
}

fn og_fonts() -> &'static OgFonts {
    static FONTS: OnceLock<OgFonts> = OnceLock::new();
    FONTS.get_or_init(|| OgFonts {
        serif_bold: load_first_font(&[
            "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
        ]),
        sans_regular: load_first_font(&[
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]),
        sans_bold: load_first_font(&[
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]),
    })
}

struct Canvas {
    width: u32,
    height: u32,
    pixels: Vec<u8>, // RGBA
}

#[derive(Clone, Copy)]
struct PillStyle {
    bg: [u8; 3],
    border: [u8; 3],
    fg: [u8; 3],
}

impl Canvas {
    fn new(width: u32, height: u32, bg: [u8; 4]) -> Self {
        let mut pixels = vec![0u8; (width * height * 4) as usize];
        for chunk in pixels.as_chunks_mut::<4>().0 {
            *chunk = bg;
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn blend_pixel(&mut self, x: i32, y: i32, color: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 || alpha <= 0.001 {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let idx = ((y as u32 * self.width + x as u32) * 4) as usize;
        let inv = 1.0 - a;
        self.pixels[idx] = (color[0] as f32 * a + self.pixels[idx] as f32 * inv).round() as u8;
        self.pixels[idx + 1] =
            (color[1] as f32 * a + self.pixels[idx + 1] as f32 * inv).round() as u8;
        self.pixels[idx + 2] =
            (color[2] as f32 * a + self.pixels[idx + 2] as f32 * inv).round() as u8;
        self.pixels[idx + 3] = 255;
    }

    fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 3]) {
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.width as i32);
        let y1 = (y + h).min(self.height as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py as u32 * self.width + px as u32) * 4) as usize;
                self.pixels[idx] = color[0];
                self.pixels[idx + 1] = color[1];
                self.pixels[idx + 2] = color[2];
                self.pixels[idx + 3] = 255;
            }
        }
    }

    fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, thickness: i32, color: [u8; 3]) {
        self.fill_rect(x, y, w, thickness, color);
        self.fill_rect(x, y + h - thickness, w, thickness, color);
        self.fill_rect(x, y, thickness, h, color);
        self.fill_rect(x + w - thickness, y, thickness, h, color);
    }

    fn measure_text(font: &FontArc, size: f32, text: &str) -> f32 {
        let scale = PxScale::from(size);
        let scaled = font.as_scaled(scale);
        let mut width = 0.0f32;
        let mut prev: Option<GlyphId> = None;
        for ch in text.chars() {
            let gid = scaled.glyph_id(ch);
            if let Some(p) = prev {
                width += scaled.kern(p, gid);
            }
            width += scaled.h_advance(gid);
            prev = Some(gid);
        }
        width
    }

    fn draw_text(&mut self, font: &FontArc, size: f32, x: f32, baseline_y: f32, text: &str, color: [u8; 3]) {
        let scale = PxScale::from(size);
        let scaled = font.as_scaled(scale);
        let mut cursor_x = x;
        let mut prev: Option<GlyphId> = None;
        for ch in text.chars() {
            let gid = scaled.glyph_id(ch);
            if let Some(p) = prev {
                cursor_x += scaled.kern(p, gid);
            }
            let glyph = gid.with_scale_and_position(scale, point(cursor_x, baseline_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bounds = outlined.px_bounds();
                let ox = bounds.min.x.floor() as i32;
                let oy = bounds.min.y.floor() as i32;
                outlined.draw(|gx, gy, cov| {
                    self.blend_pixel(ox + gx as i32, oy + gy as i32, color, cov);
                });
            }
            cursor_x += scaled.h_advance(gid);
            prev = Some(gid);
        }
    }

    fn draw_pill(
        &mut self,
        font: &FontArc,
        size: f32,
        x: i32,
        y: i32,
        text: &str,
        style: PillStyle,
    ) -> i32 {
        let pad_x = 16;
        let height = 36;
        let text_w = Self::measure_text(font, size, text).ceil() as i32;
        let width = text_w + pad_x * 2;
        self.fill_rect(x, y, width, height, style.bg);
        self.stroke_rect(x, y, width, height, 1, style.border);
        let baseline_y = y as f32 + 24.0;
        self.draw_text(font, size, (x + pad_x) as f32, baseline_y, text, style.fg);
        width
    }

    fn encode_png(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 * 1024);
        // Messaging apps skip large pictures: the card is opaque, so the alpha channel is dropped.
        let rgb: Vec<u8> = self.pixels.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let mut encoder = png::Encoder::new(&mut out, self.width, self.height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Default);
        if let Ok(mut writer) = encoder.write_header() {
            let _ = writer.write_image_data(&rgb);
        }
        out
    }
}

fn wrap_text(font: &FontArc, size: f32, text: &str, max_width: f32, max_lines: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() || max_lines == 0 {
        return Vec::new();
    }
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut idx = 0;

    while idx < words.len() {
        let word = words[idx];
        let candidate = if current.is_empty() {
            word.to_string()
        } else {
            format!("{current} {word}")
        };
        if Canvas::measure_text(font, size, &candidate) <= max_width || current.is_empty() {
            current = candidate;
            idx += 1;
        } else {
            lines.push(current);
            current = String::new();
            if lines.len() == max_lines {
                break;
            }
        }
    }

    if !current.is_empty() && lines.len() < max_lines {
        lines.push(current);
    }

    // If there are leftover words, append ellipsis to the last line and trim to fit.
    if idx < words.len()
        && let Some(last) = lines.last_mut()
    {
        while !last.is_empty()
            && Canvas::measure_text(font, size, &format!("{last}…")) > max_width
        {
            if let Some(sp) = last.rfind(' ') {
                last.truncate(sp);
            } else {
                last.pop();
            }
        }
        *last = format!("{}…", last.trim_end_matches([' ', ',', ';', ':', '.']));
    }
    lines
}

struct SharePill<'a> {
    text: &'a str,
    bold: bool,
    style: PillStyle,
}

/// Texts of a preview picture. Facts and papers share its layout.
struct ShareCard<'a> {
    kicker: &'a str,
    pills: Vec<SharePill<'a>>,
    headline: &'a str,
    summary: &'a str,
    source: &'a str,
    meta: String,
    button: &'a str,
}

const NEUTRAL_PILL: PillStyle = PillStyle {
    bg: [0xEF, 0xED, 0xE8],
    border: [0xD4, 0xCF, 0xC6],
    fg: [0x48, 0x46, 0x41],
};

fn render_share_card(card: &ShareCard) -> Vec<u8> {
    // Palette matches frontend/src/styles.css editorial tokens
    let bg_alabaster = [0xF3, 0xF1, 0xEC, 0xFF];
    let card_paper = [0xFB, 0xFA, 0xF8];
    let border_hair = [0xD4, 0xCF, 0xC6];
    let divider_soft = [0xE5, 0xE2, 0xDA];
    let obsidian = [0x14, 0x14, 0x13];
    let text_secondary = [0x48, 0x46, 0x41];
    let muted = [0x5F, 0x5C, 0x55];

    let mut canvas = Canvas::new(OG_WIDTH, OG_HEIGHT, bg_alabaster);

    // Main editorial card frame
    let card_x = 44;
    let card_y = 38;
    let card_w = (OG_WIDTH as i32) - 88;
    let card_h = (OG_HEIGHT as i32) - 76;
    canvas.fill_rect(card_x, card_y, card_w, card_h, card_paper);
    canvas.stroke_rect(card_x, card_y, card_w, card_h, 2, border_hair);
    // Matte obsidian editorial top bar
    canvas.fill_rect(card_x, card_y, card_w, 7, obsidian);

    let fonts = og_fonts();
    let Some(sans_reg) = fonts.sans_regular.as_ref().or(fonts.serif_bold.as_ref()) else {
        return canvas.encode_png();
    };
    let sans_bold = fonts.sans_bold.as_ref().unwrap_or(sans_reg);
    let serif_bold = fonts.serif_bold.as_ref().unwrap_or(sans_bold);

    let pad_l = card_x + 48;
    let content_w = (card_w - 96) as f32;

    // Header row: Brand wordmark + Evidence/Design/Challenge pills
    canvas.draw_text(
        sans_bold,
        20.0,
        pad_l as f32,
        (card_y + 58) as f32,
        "PAPER Q&A",
        obsidian,
    );
    let brand_w = Canvas::measure_text(sans_bold, 20.0, "PAPER Q&A");
    canvas.draw_text(
        sans_reg,
        18.0,
        pad_l as f32 + brand_w + 14.0,
        (card_y + 58) as f32,
        &format!("·  {}", card.kicker),
        muted,
    );

    let mut pill_x = pad_l;
    for pill in &card.pills {
        let font = if pill.bold { sans_bold } else { sans_reg };
        pill_x += canvas.draw_pill(font, 17.0, pill_x, card_y + 82, pill.text, pill.style) + 12;
    }

    // Header divider
    canvas.fill_rect(pad_l, card_y + 136, card_w - 96, 1, divider_soft);

    let claim = card.headline;
    let headline_size = if claim.chars().count() > 140 {
        38.0
    } else if claim.chars().count() > 95 {
        42.0
    } else {
        46.0
    };
    let line_step = headline_size * 1.24;
    let claim_lines = wrap_text(serif_bold, headline_size, claim, content_w, 4);

    let mut cur_y = (card_y + 196) as f32;
    for line in &claim_lines {
        canvas.draw_text(serif_bold, headline_size, pad_l as f32, cur_y, line, obsidian);
        cur_y += line_step;
    }

    let subtitle = card.summary;
    let footer_div_y = card_y + card_h - 102;
    if !subtitle.is_empty() && (cur_y as i32) + 28 < footer_div_y {
        cur_y += 8.0;
        // One line per 30 px that fits above the footer.
        let max_sub_lines = ((footer_div_y - cur_y as i32 - 4) / 30).clamp(1, 3) as usize;
        let sub_lines = wrap_text(sans_reg, 22.0, subtitle, content_w, max_sub_lines);
        for line in &sub_lines {
            canvas.draw_text(sans_reg, 22.0, pad_l as f32, cur_y, line, text_secondary);
            cur_y += 30.0;
        }
    }

    // Footer divider & study attribution
    canvas.fill_rect(pad_l, footer_div_y, card_w - 96, 1, divider_soft);

    let cta_label = card.button;
    let cta_text_w = Canvas::measure_text(sans_bold, 17.0, cta_label).ceil() as i32;
    let cta_w = cta_text_w + 32;
    let cta_x = card_x + card_w - 48 - cta_w;
    let cta_y = footer_div_y + 30;
    canvas.draw_pill(
        sans_bold,
        17.0,
        cta_x,
        cta_y,
        cta_label,
        PillStyle {
            bg: obsidian,
            border: obsidian,
            fg: card_paper,
        },
    );

    let max_source_w = ((cta_x - pad_l - 28).max(240)) as f32;
    let source_lines = wrap_text(sans_bold, 20.0, card.source, max_source_w, 1);
    if let Some(src) = source_lines.first() {
        canvas.draw_text(
            sans_bold,
            20.0,
            pad_l as f32,
            (footer_div_y + 42) as f32,
            src,
            obsidian,
        );
    }
    canvas.draw_text(
        sans_reg,
        17.0,
        pad_l as f32,
        (footer_div_y + 72) as f32,
        &truncate_chars(&card.meta, 64),
        muted,
    );

    canvas.encode_png()
}

pub fn render_fact_og_png(fact: &Value, study_count: usize) -> Vec<u8> {
    let red = PillStyle {
        bg: [0xFA, 0xF0, 0xF1],
        border: [0xE6, 0xC6, 0xC8],
        fg: [0x8E, 0x2C, 0x32],
    };
    let amber = PillStyle {
        bg: [0xF8, 0xF2, 0xEB],
        border: [0xE4, 0xD2, 0xBF],
        fg: [0x8C, 0x56, 0x2C],
    };
    let green = PillStyle {
        bg: [0xEE, 0xF4, 0xF0],
        border: [0xCA, 0xDC, 0xD0],
        fg: [0x2D, 0x5A, 0x43],
    };
    let blue = PillStyle {
        bg: [0xEF, 0xF3, 0xF6],
        border: [0xCC, 0xD7, 0xE2],
        fg: [0x36, 0x49, 0x5C],
    };

    let rating = fact
        .get("evidence_rating")
        .and_then(|v| v.as_i64())
        .unwrap_or(3);
    let mut pills = vec![SharePill {
        text: evidence_label(rating),
        bold: true,
        style: match rating {
            4.. => green,
            3 => amber,
            _ => red,
        },
    }];
    if let Some(design) = trimmed_field(fact, "study_design_label") {
        pills.push(SharePill { text: design, bold: false, style: NEUTRAL_PILL });
    }
    if let Some(status) = trimmed_field(fact, "challenge_status")
        && let Some(text) = challenge_label(status)
    {
        let style = match status {
            "contested" | "weakened" => red,
            "nuanced" => amber,
            _ => blue,
        };
        pills.push(SharePill { text, bold: true, style });
    }

    let study_word = if study_count == 1 { "study" } else { "studies" };
    let mut meta = format!("{study_count} {study_word}");
    if let Some(sample) = trimmed_field(fact, "sample_size") {
        meta.push_str(&format!("  ·  {sample}"));
    }
    render_share_card(&ShareCard {
        kicker: "VERIFIED RESEARCH FINDING",
        pills,
        headline: share_headline(fact),
        summary: share_summary(fact),
        source: trimmed_field(fact, "paper_title").unwrap_or("Research Library"),
        meta,
        button: "View finding & studies  ->",
    })
}

/// Preview picture of a shared paper, from its public study details.
pub fn render_paper_og_png(study: &Value, fact_count: usize) -> Vec<u8> {
    let facts = fact_count_label(fact_count);
    let study_type = trimmed_field(study, "study_type").map(|t| truncate_chars(t, 48));
    let byline = study_byline(study);
    let pills = [(fact_count > 0).then_some(facts.as_str()), study_type.as_deref()]
        .into_iter()
        .flatten()
        .map(|text| SharePill { text, bold: false, style: NEUTRAL_PILL })
        .collect();
    render_share_card(&ShareCard {
        kicker: "PAPER SUMMARY & FACTS",
        pills,
        headline: trimmed_field(study, "title").unwrap_or("Research paper"),
        summary: trimmed_field(study, "summary").unwrap_or(""),
        source: if byline.is_empty() { "Research Library" } else { &byline },
        meta: trimmed_field(study, "journal").unwrap_or("").to_string(),
        button: "Read summary & facts  ->",
    })
}

pub fn fact_count_label(count: usize) -> String {
    format!("{count} {}", if count == 1 { "fact" } else { "facts" })
}

/// "A. Smith and others, 2025"
pub fn study_byline(study: &Value) -> String {
    let authors: Vec<&str> = study
        .get("authors")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let names = match authors.as_slice() {
        [] => String::new(),
        [first, _, _, ..] => format!("{first} and others"),
        few => few.join(" and "),
    };
    let year = study
        .get("publication_year")
        .and_then(Value::as_i64)
        .map(|y| y.to_string())
        .unwrap_or_default();
    [names, year]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------------------
// Axum Route Handlers
// ---------------------------------------------------------------------------

pub async fn get_feed_fact(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(fact_id): Path<String>,
) -> ApiResult<Response> {
    let user = state.authenticate_optional(&headers).await?;
    let Some(raw_fact) = find_public_fact(&state, &fact_id).await? else {
        return Err(ApiError::not_found(format!("Fact '{fact_id}' not found.")));
    };

    let (cache_control, profile) = if let Some(u) = &user {
        let prof = state.sessions.get_interest_profile(&u.user_id).await.ok();
        ("private, no-store", prof)
    } else {
        ("public, max-age=30, stale-while-revalidate=120", None)
    };

    let card = build_fact_card(raw_fact, profile.as_ref());
    let studies = fetch_public_studies(&state, &card).await;
    let resolved_id = card
        .get("fact_id")
        .and_then(|v| v.as_str())
        .unwrap_or(&fact_id)
        .to_string();

    let body = json!({
        "fact": card,
        "studies": studies,
        "share_path": format!("/facts/{resolved_id}"),
        "og_image_path": format!("/api/feed/{resolved_id}/og-image.png"),
    });

    Ok((
        StatusCode::OK,
        [(header::CACHE_CONTROL, cache_control)],
        Json(body),
    )
        .into_response())
}

pub async fn get_fact_og_image(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(fact_id): Path<String>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let Some(fact) = find_public_fact(&state, &fact_id).await? else {
        return Err(ApiError::not_found(format!("Fact '{fact_id}' not found.")));
    };
    let study_count = count_fact_studies(&fact);
    let png_bytes = tokio::task::spawn_blocking(move || render_fact_og_png(&fact, study_count))
        .await
        .map_err(|e| ApiError::internal(format!("OG image rendering failed: {e}")))?;

    Ok((
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (
                header::CACHE_CONTROL,
                "public, max-age=300, stale-while-revalidate=3600",
            ),
        ],
        png_bytes,
    )
        .into_response())
}

pub async fn get_fact_share_page(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(fact_id): Path<String>,
) -> ApiResult<Response> {
    check_origin(&headers, &state.cfg)?;
    let public_origin = resolve_public_origin(&headers, &state.cfg.public_base_url);
    let spa_template = state
        .spa_html_cache
        .get_index_html(&state.agent_storage.s3, &state.cfg.frontend_s3_bucket)
        .await;

    let fact = find_public_fact(&state, &fact_id).await?;
    let (status, cache_control, studies) = if let Some(ref f) = fact {
        let studies = fetch_public_studies(&state, f).await;
        (
            StatusCode::OK,
            "public, max-age=60, stale-while-revalidate=300",
            studies,
        )
    } else {
        (StatusCode::NOT_FOUND, "no-store", Vec::new())
    };

    let html = render_fact_share_html(
        spa_template.as_deref(),
        fact.as_ref(),
        &studies,
        &fact_id,
        &public_origin,
    );

    Ok((
        status,
        [
            (header::CONTENT_TYPE, "text/html; charset=utf-8"),
            (header::CACHE_CONTROL, cache_control),
        ],
        html,
    )
        .into_response())
}

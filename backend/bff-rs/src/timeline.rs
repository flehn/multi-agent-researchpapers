use std::sync::OnceLock;

use aws_sdk_cloudwatchlogs::Client as LogsClient;
use chrono::{DateTime, Utc};
use regex::Regex;
use serde::Serialize;
use serde_json::Value;

const SKIP_TRACE_EVENTS: &[&str] = &[
    "BeforeInvocationEvent",
    "MessageAddedEvent",
    "BeforeModelCallEvent",
    "AfterModelCallEvent",
    "BeforeToolsEvent",
    "BeforeToolCallEvent",
    "AfterToolCallEvent",
    "AfterToolsEvent",
    "ThinkingStep",
];

const PING_PATTERNS: &[&str] = &["\"GET /ping", "GET /ping HTTP", "/ping HTTP/1.1"];

const NOISE_LOG_PATTERNS: &[&str] = &[
    "No CORE API key provided",
    "be rate-limited or return limited",
    "No DOAJ API key provided",
    "use public access with rate limits",
    "requests/hour). Get a free API key at:",
    "https://doaj.org/apply-for-api-key",
    "PAPER_SEARCH_MCP_UNPAYWALL_EMAIL",
    "PAYWALL_EMAIL not configured",
    "Unpaywall fallback will be skipped",
    "You can request free access at",
    "https://unpaywall.org/products/api",
    "Processing request of type",
    "ListToolsRequest",
    "Creating Strands MetricsClient",
    "Invalid HTTP request received",
    "httpx2: HTTP Request:",
    "UserWarning: context_window_limit",
    "warnings.warn(",
    "\"GET /api/traces",
    "\"GET /api/ingestion-jobs",
    "\"GET /api/rag-evals",
    "\"GET /api/config",
    "\"GET /api/feed",
];

fn http_error_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#""\s+(5\d{2}|4\d{2})\s+"#).expect("valid regex"))
}

fn traceback_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"^(Traceback \(most recent call last\):|\s+File\s+"|\s+\^+|  \s+)"#)
            .expect("valid regex")
    })
}

fn uvicorn_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^INFO:\s+\d+\.\d+\.\d+\.\d+:\d+\s+-\s+").expect("valid regex"))
}

#[derive(Debug, Clone, Serialize)]
pub struct TimelineEntry {
    pub timestamp_ms: i64,
    pub time_utc: String,
    pub offset_ms: i64,
    pub source: String,
    pub level: String,
    pub event: String,
    pub details: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceTimelineResponse {
    pub trace_id: String,
    pub action: String,
    pub status: String,
    pub started_at_ms: i64,
    pub duration_ms: i64,
    pub cloudwatch_enabled: bool,
    pub cloudwatch_log_groups: Vec<String>,
    pub cloudwatch_error: Option<String>,
    pub entries: Vec<TimelineEntry>,
}

fn format_utc(ms: i64) -> String {
    let dt = DateTime::<Utc>::from_timestamp_millis(ms).unwrap_or_else(Utc::now);
    dt.format("%H:%M:%S%.3f").to_string()
}

fn extract_runtime_id_from_arn(arn: &str) -> Option<String> {
    let trimmed = arn.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (_, after) = trimmed.split_once(":runtime/")?;
    let id = after.split('/').next().unwrap_or("").trim();
    if id.is_empty() {
        None
    } else {
        Some(id.to_string())
    }
}

fn format_with_commas(n: i64) -> String {
    let s = n.to_string();
    let negative = s.starts_with('-');
    let digits = if negative { &s[1..] } else { &s[..] };
    let mut out = String::new();
    for (idx, ch) in digits.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if negative {
        out.push('-');
    }
    out.chars().rev().collect()
}

fn trace_event_to_entry(
    started_at_ms: i64,
    trace_status: &str,
    ev: &Value,
    cycle: &mut i64,
) -> Option<TimelineEntry> {
    let name = ev.get("event_name").and_then(|v| v.as_str()).unwrap_or("");
    let d = ev.get("details").and_then(|v| v.as_object());
    if SKIP_TRACE_EVENTS.contains(&name) {
        let has_exc = d
            .and_then(|m| m.get("has_exception"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let st = d
            .and_then(|m| m.get("status"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !has_exc && st != "error" {
            return None;
        }
    }

    let offset_ms = ev
        .get("timestamp_ms")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        .round() as i64;
    let ts_ms = started_at_ms + offset_ms;
    let agent_name = ev.get("agent_name").and_then(|v| v.as_str()).unwrap_or("");
    let layer = ev.get("layer").and_then(|v| v.as_str()).unwrap_or("");

    let d_str = |k: &str| -> &str {
        d.and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
            .unwrap_or("")
    };
    let d_f64 = |k: &str| -> Option<f64> { d.and_then(|m| m.get(k)).and_then(|v| v.as_f64()) };
    let d_i64 = |k: &str| -> i64 {
        d.and_then(|m| m.get(k))
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
    };

    if name == "FactVerification" || name == "FactVerificationFallback" {
        let model_id = {
            let m = d_str("model_id");
            if m.is_empty() { "gemini-decision-2" } else { m }
        };
        let lat_str = d_f64("latency_ms")
            .map(|l| format!(", {:.2}s", l / 1000.0))
            .unwrap_or_default();
        let ctx = d_str("context").trim();
        let ctx_str = if ctx.is_empty() {
            String::new()
        } else {
            format!(" [{}]", ctx.chars().take(60).collect::<String>())
        };
        if name == "FactVerificationFallback" {
            let err = {
                let e = d_str("error");
                if e.is_empty() {
                    "verification unavailable"
                } else {
                    e
                }
            };
            let err_short: String = err.chars().take(180).collect();
            return Some(TimelineEntry {
                timestamp_ms: ts_ms,
                time_utc: format_utc(ts_ms),
                offset_ms,
                source: "Decision 1".into(),
                level: "warn".into(),
                event: format!("FactVerificationFallback{ctx_str}: {err_short}"),
                details: None,
            });
        }
        let verified = d_i64("verified_count");
        let total = d_i64("total_claims");
        let rejected = d_i64("rejected_count");
        let avg_str = d_f64("avg_support_probability")
            .map(|p| format!(", avg_p={p:.2}"))
            .unwrap_or_default();
        let rej_str = if rejected != 0 {
            format!(", {rejected} rejected")
        } else {
            String::new()
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Decision 1".into(),
            level: "info".into(),
            event: format!(
                "FactVerification ({model_id}{lat_str}){ctx_str}: {verified}/{total} verified{rej_str}{avg_str}"
            ),
            details: None,
        });
    }

    if name == "FactExtraction" {
        let created = d_i64("facts_created");
        let verified = d_i64("facts_verified");
        let rejected = d_i64("facts_rejected");
        let title_raw = {
            let t = d_str("title");
            if !t.is_empty() {
                t
            } else {
                let pid = d_str("paper_id");
                if !pid.is_empty() { pid } else { "paper" }
            }
        };
        let title: String = title_raw.chars().take(80).collect();
        let lat_str = d_f64("latency_ms")
            .map(|l| format!(", {:.2}s", l / 1000.0))
            .unwrap_or_default();
        let rej_str = if rejected != 0 {
            format!(", {rejected} rejected")
        } else {
            String::new()
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: "info".into(),
            event: format!(
                "FactExtraction: {created} fact(s) extracted ({verified} verified{rej_str}) for '{title}'{lat_str}"
            ),
            details: None,
        });
    }

    if name == "FactExtractionEnqueued" {
        let title_raw = {
            let t = d_str("title");
            if !t.is_empty() {
                t
            } else {
                let pid = d_str("paper_id");
                if !pid.is_empty() { pid } else { "paper" }
            }
        };
        let title: String = title_raw.chars().take(80).collect();
        let pid = d_str("paper_id");
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: "info".into(),
            event: format!("FactExtractionEnqueued: queued async extraction for '{title}' ({pid})"),
            details: None,
        });
    }

    if name == "CrossPaperFactSynthesis" {
        let combined = d_i64("combined_facts_created");
        let other_cnt = d
            .and_then(|m| m.get("other_papers_considered"))
            .and_then(|v| v.as_array())
            .map(|a| a.len() as i64)
            .unwrap_or_else(|| d_i64("retrieved_candidate_count"));
        let sup_cnt = d
            .and_then(|m| m.get("superseded_fact_ids"))
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        let lat_str = d_f64("latency_ms")
            .map(|l| format!(" ({:.2}s)", l / 1000.0))
            .unwrap_or_default();
        let sup_str = if sup_cnt > 0 {
            format!(", {sup_cnt} superseded")
        } else {
            String::new()
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: "info".into(),
            event: format!(
                "CrossPaperFactSynthesis: {combined} combined fact(s) across {other_cnt} related paper(s){sup_str}{lat_str}"
            ),
            details: None,
        });
    }

    if name == "ReferenceCrawlDiscovered" {
        let count = d_i64("discovered_count");
        let seed_raw = {
            let t = d_str("seed_paper_title");
            if !t.is_empty() {
                t
            } else {
                let id = d_str("seed_paper_id");
                if !id.is_empty() { id } else { "paper" }
            }
        };
        let seed: String = seed_raw.chars().take(80).collect();
        let mut bits = Vec::new();
        if let Some(dep) = d.and_then(|m| m.get("depth")).and_then(|v| v.as_i64()) {
            bits.push(format!("depth={dep}"));
        }
        if let Some(l) = d_f64("latency_ms") {
            bits.push(format!("{:.2}s", l / 1000.0));
        }
        let suffix = if bits.is_empty() {
            String::new()
        } else {
            format!(" ({})", bits.join(", "))
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: "info".into(),
            event: format!(
                "ReferenceCrawlDiscovered: {count} reference(s) found from '{seed}'{suffix}"
            ),
            details: None,
        });
    }

    if agent_name == "decision_model"
        || name.starts_with("IngestionGate")
        || name.starts_with("QueryRouter")
        || name.starts_with("ClaimVerification")
    {
        let verdict = {
            let v = d_str("verdict");
            if !v.is_empty() {
                v
            } else {
                let r = d_str("route");
                if !r.is_empty() { r } else { d_str("action") }
            }
        };
        let model_id = {
            let m = d_str("model_id");
            if m.is_empty() { "gemini-decision-2" } else { m }
        };
        let lat_str = d_f64("latency_ms")
            .map(|l| format!(", {:.2}s", l / 1000.0))
            .unwrap_or_default();
        let mut parts = Vec::new();
        if let Some(p) = d_f64("is_research_paper_prob") {
            parts.push(format!("is_research_paper={p:.2}"));
        }
        if let Some(p) = d_f64("is_paywalled_prob") {
            parts.push(format!("paywalled={p:.2}"));
        }
        let src = d_str("source_name");
        if !src.is_empty() {
            parts.push(format!("source={src}"));
        }
        if let Some(p) = d_f64("prompt_injection_prob") {
            parts.push(format!("injection={p:.2}"));
        }
        if let Some(p) = d_f64("harmful_behavior_prob") {
            parts.push(format!("harmful={p:.2}"));
        }
        if let (Some(sc), Some(tc)) = (
            d.and_then(|m| m.get("supported_count"))
                .and_then(|v| v.as_i64()),
            d.and_then(|m| m.get("total_claims"))
                .and_then(|v| v.as_i64()),
        ) {
            parts.push(format!("supported={sc}/{tc}"));
        }
        let ik = d_str("image_kind");
        if !ik.is_empty() {
            parts.push(format!("image_kind={ik}"));
        }
        let extra = if parts.is_empty() {
            String::new()
        } else {
            format!(" ({})", parts.join(", "))
        };
        let verdict_str = if verdict.is_empty() {
            String::new()
        } else {
            format!(" -> {verdict}")
        };
        let low = name.to_ascii_lowercase();
        let is_warn = low.contains("fallback")
            || low.contains("blocked")
            || matches!(
                verdict,
                "reject"
                    | "reject_not_paper"
                    | "reject_paywalled"
                    | "reject_prompt_injection"
                    | "reject_harmful"
                    | "error_blocked"
            );
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Decision 1".into(),
            level: if is_warn { "warn" } else { "info" }.into(),
            event: format!("{name} ({model_id}{lat_str}){verdict_str}{extra}"),
            details: None,
        });
    }

    if name == "InvokeModelStage.Start" {
        *cycle += 1;
        let c = *cycle;
        let mut meta = Vec::new();
        if let Some(tc) = d.and_then(|m| m.get("tool_count")).and_then(|v| v.as_i64()) {
            meta.push(format!("{tc} tools"));
        }
        if let Some(sc) = d
            .and_then(|m| m.get("system_prompt_chars"))
            .and_then(|v| v.as_i64())
        {
            meta.push(format!("{}-char system prompt", format_with_commas(sc)));
        }
        let suffix = if meta.is_empty() {
            String::new()
        } else {
            format!(" ({})", meta.join(", "))
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "AgentCore".into(),
            level: "info".into(),
            event: format!("Cycle {c} InvokeModelStage.Start{suffix}"),
            details: None,
        });
    }

    if name == "InvokeModelStage.End" {
        let c = (*cycle).max(1);
        let dur_str = d_f64("duration_ms")
            .map(|ms| format!(" ({:.2}s)", ms / 1000.0))
            .unwrap_or_default();
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "AgentCore".into(),
            level: "info".into(),
            event: format!("Cycle {c} InvokeModelStage.End{dur_str}"),
            details: None,
        });
    }

    if name == "ExecuteToolStage.Start" {
        let tname = {
            let t = d_str("tool_name");
            if t.is_empty() { "tool" } else { t }
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: "info".into(),
            event: format!("{tname} tool started"),
            details: None,
        });
    }

    if name == "ExecuteToolStage.End" {
        let tname = {
            let t = d_str("tool_name");
            if t.is_empty() { "tool" } else { t }
        };
        let dur_str = d_f64("duration_ms")
            .map(|ms| format!(" ({:.2}s)", ms / 1000.0))
            .unwrap_or_default();
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: "info".into(),
            event: format!("{tname} completed{dur_str}"),
            details: None,
        });
    }

    if layer == "tool" {
        let warn_cnt = d_i64("warnings");
        let mut summary = Vec::new();
        let pid = d_str("paper_id");
        if !pid.is_empty() {
            summary.push(format!("paper_id={pid}"));
        }
        if let Some(va) = d.and_then(|m| m.get("visual_assets"))
            && !va.is_null()
        {
            summary.push(format!("visual_assets={va}"));
        }
        if warn_cnt > 0 {
            summary.push(format!("warnings={warn_cnt}"));
        }
        let t = d_str("title");
        if !t.is_empty() {
            let short: String = t.chars().take(80).collect();
            summary.push(format!("title={short}"));
        }
        let suffix = if summary.is_empty() {
            String::new()
        } else {
            format!(" ({})", summary.join(", "))
        };
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "Tool".into(),
            level: if warn_cnt > 0 { "warn" } else { "info" }.into(),
            event: format!("{name}{suffix}"),
            details: None,
        });
    }

    if name == "AfterInvocationEvent" {
        let stop = d_str("stop_reason");
        return Some(TimelineEntry {
            timestamp_ms: ts_ms,
            time_utc: format_utc(ts_ms),
            offset_ms,
            source: "AgentCore".into(),
            level: if trace_status == "error" {
                "error"
            } else {
                "info"
            }
            .into(),
            event: if stop.is_empty() {
                "AfterInvocationEvent".into()
            } else {
                format!("AfterInvocationEvent ({stop})")
            },
            details: None,
        });
    }

    let is_err = d
        .and_then(|m| m.get("has_exception"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || d_str("status") == "error";
    let event = match d {
        Some(m) if !m.is_empty() => format!("{name}: {}", Value::Object(m.clone())),
        _ => name.to_string(),
    };
    Some(TimelineEntry {
        timestamp_ms: ts_ms,
        time_utc: format_utc(ts_ms),
        offset_ms,
        source: "Trace".into(),
        level: if is_err { "error" } else { "info" }.into(),
        event,
        details: None,
    })
}

fn classify_log_level(msg: &str) -> &'static str {
    let lower = msg.to_ascii_lowercase();
    if [
        "traceback",
        "storageerror",
        "exception",
        "error:",
        "critical",
        "fatal",
    ]
    .iter()
    .any(|k| lower.contains(k))
    {
        return "error";
    }
    if let Some(caps) = http_error_re().captures(msg)
        && let Some(m) = caps.get(1)
        && let Ok(code) = m.as_str().parse::<u16>()
    {
        return if code >= 500 { "error" } else { "warn" };
    }
    if [
        "warning",
        "shutting down",
        "fallback",
        "falling back",
        "temporarily unavailable",
        "503",
        "502",
        "504",
    ]
    .iter()
    .any(|k| lower.contains(k))
    {
        return "warn";
    }
    "info"
}

fn is_noisy_cloudwatch_line(msg: &str) -> bool {
    let stripped = msg.trim();
    if stripped.is_empty() || matches!(stripped, "results." | "INFO" | "WARNING") {
        return true;
    }
    if PING_PATTERNS.iter().any(|p| stripped.contains(p)) {
        return true;
    }
    NOISE_LOG_PATTERNS.iter().any(|p| stripped.contains(p))
}

fn parse_cloudwatch_events(
    raw_events: &[(i64, String)],
    source: &str,
    started_at_ms: i64,
) -> Vec<TimelineEntry> {
    let mut entries = Vec::new();
    let mut i = 0usize;
    let n = raw_events.len();
    while i < n {
        let (ts_ms, raw_msg) = &raw_events[i];
        let msg = raw_msg.trim();
        if is_noisy_cloudwatch_line(msg) {
            i += 1;
            continue;
        }

        if i + 1 < n
            && raw_events[i + 1]
                .1
                .starts_with("Traceback (most recent call last):")
        {
            let mut tb_lines = vec![msg.to_string()];
            let mut j = i + 1;
            while j < n {
                let (nxt_ts, nxt_raw) = &raw_events[j];
                if (nxt_ts - ts_ms).abs() > 2000 {
                    break;
                }
                let nxt = nxt_raw.trim_end();
                tb_lines.push(nxt.to_string());
                j += 1;
                if j > i + 2 && !traceback_line_re().is_match(nxt) && !nxt.trim().is_empty() {
                    break;
                }
            }
            let headline = tb_lines
                .last()
                .map(|s| s.trim())
                .unwrap_or(msg);
            let combined = if headline != msg {
                format!("{msg} -> {headline}")
            } else {
                msg.to_string()
            };
            entries.push(TimelineEntry {
                timestamp_ms: *ts_ms,
                time_utc: format_utc(*ts_ms),
                offset_ms: ts_ms - started_at_ms,
                source: source.into(),
                level: if msg.to_ascii_lowercase().contains("falling back") {
                    "warn"
                } else {
                    "error"
                }
                .into(),
                event: combined.chars().take(320).collect(),
                details: Some(tb_lines.join("\n").chars().take(4000).collect()),
            });
            i = j;
            continue;
        }

        if msg.starts_with("Traceback (most recent call last):") {
            let mut tb_lines = vec![msg.to_string()];
            let mut j = i + 1;
            while j < n {
                let (nxt_ts, nxt_raw) = &raw_events[j];
                if (nxt_ts - ts_ms).abs() > 2000 {
                    break;
                }
                let nxt = nxt_raw.trim_end();
                tb_lines.push(nxt.to_string());
                j += 1;
                if !traceback_line_re().is_match(nxt) && !nxt.trim().is_empty() {
                    break;
                }
            }
            let headline = tb_lines.last().map(|s| s.trim()).unwrap_or(msg);
            entries.push(TimelineEntry {
                timestamp_ms: *ts_ms,
                time_utc: format_utc(*ts_ms),
                offset_ms: ts_ms - started_at_ms,
                source: source.into(),
                level: "error".into(),
                event: headline.chars().take(320).collect(),
                details: Some(tb_lines.join("\n").chars().take(4000).collect()),
            });
            i = j;
            continue;
        }

        if matches!(
            msg,
            "INFO:     Waiting for application shutdown."
                | "INFO:     Finished server process [1]"
        ) {
            i += 1;
            continue;
        }

        let clean = uvicorn_prefix_re().replace(msg, "");
        entries.push(TimelineEntry {
            timestamp_ms: *ts_ms,
            time_utc: format_utc(*ts_ms),
            offset_ms: ts_ms - started_at_ms,
            source: source.into(),
            level: classify_log_level(msg).into(),
            event: clean.chars().take(320).collect(),
            details: if msg.len() > 320 {
                Some(msg.to_string())
            } else {
                None
            },
        });
        i += 1;
    }
    entries
}

pub async fn build_trace_timeline(
    trace: &Value,
    logs_client: Option<&LogsClient>,
    bff_log_group: &str,
    agentcore_log_group_prefix: &str,
    batch_worker_log_group: &str,
    agent_runtime_arn: &str,
    include_cloudwatch: bool,
) -> TraceTimelineResponse {
    let trace_id = trace
        .get("trace_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let action = trace
        .get("action")
        .and_then(|v| v.as_str())
        .unwrap_or("ask")
        .to_string();
    let status = trace
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("ok")
        .to_string();
    let started_at_ms = trace
        .get("started_at_ms")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let duration_ms = trace
        .get("duration_ms")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);

    let mut entries = vec![TimelineEntry {
        timestamp_ms: started_at_ms,
        time_utc: format_utc(started_at_ms),
        offset_ms: 0,
        source: "AgentCore".into(),
        level: "info".into(),
        event: format!("Trace {trace_id} started ({action})"),
        details: None,
    }];

    let mut cycle = 0i64;
    if let Some(arr) = trace.get("events").and_then(|v| v.as_array()) {
        for ev in arr {
            if let Some(entry) = trace_event_to_entry(started_at_ms, &status, ev, &mut cycle) {
                entries.push(entry);
            }
        }
    }

    let mut cw_enabled = false;
    let mut cw_groups = Vec::new();
    let mut cw_error = None;

    let wants_cw = include_cloudwatch
        && logs_client.is_some()
        && (!bff_log_group.is_empty()
            || !agentcore_log_group_prefix.is_empty()
            || !batch_worker_log_group.is_empty());

    if wants_cw && let Some(client) = logs_client {
        let win_start = (started_at_ms - 15_000).max(0);
        let win_end = started_at_ms + duration_ms.max(1000) + 30_000;
        let mut targets: Vec<(String, &'static str)> = Vec::new();
        if !bff_log_group.is_empty() {
            targets.push((bff_log_group.to_string(), "BFF ECS"));
        }
        if !agentcore_log_group_prefix.is_empty() {
            let search_prefix = match extract_runtime_id_from_arn(agent_runtime_arn) {
                Some(rid) => format!("{}/{rid}", agentcore_log_group_prefix.trim_end_matches('/')),
                None => agentcore_log_group_prefix.to_string(),
            };
            if let Ok(resp) = client
                .describe_log_groups()
                .log_group_name_prefix(search_prefix)
                .limit(10)
                .send()
                .await
            {
                for g in resp.log_groups().iter().take(3) {
                    if let Some(name) = g.log_group_name() {
                        targets.push((name.to_string(), "AgentCore"));
                    }
                }
            }
        }
        if !batch_worker_log_group.is_empty() {
            targets.push((batch_worker_log_group.to_string(), "Batch Worker"));
        }

        for (lg_name, src) in targets {
            match client
                .filter_log_events()
                .log_group_name(&lg_name)
                .start_time(win_start)
                .end_time(win_end)
                .limit(150)
                .send()
                .await
            {
                Ok(resp) => {
                    cw_enabled = true;
                    cw_groups.push(lg_name);
                    let raw_events: Vec<(i64, String)> = resp
                        .events()
                        .iter()
                        .map(|e| {
                            (
                                e.timestamp().unwrap_or(started_at_ms),
                                e.message().unwrap_or("").to_string(),
                            )
                        })
                        .collect();
                    entries.extend(parse_cloudwatch_events(&raw_events, src, started_at_ms));
                }
                Err(err) => {
                    cw_error = Some(format!("{lg_name}: {err}"));
                }
            }
        }
    }

    entries.sort_by_key(|e| (e.timestamp_ms, if e.source == "BFF ECS" { 0 } else { 1 }));

    TraceTimelineResponse {
        trace_id,
        action,
        status,
        started_at_ms,
        duration_ms,
        cloudwatch_enabled: cw_enabled,
        cloudwatch_log_groups: cw_groups,
        cloudwatch_error: cw_error,
        entries,
    }
}

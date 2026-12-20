use std::collections::HashSet;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use url::Url;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadingListCandidate {
    pub url: String,
    pub title: String,
    pub doi: String,
    pub arxiv_id: String,
    pub notes: String,
}

#[derive(Debug, Clone)]
pub struct ReadingListResult {
    pub candidates: Vec<ReadingListCandidate>,
    pub skipped_non_paper_count: usize,
    pub truncated_count: usize,
}

const NON_PAPER_HOSTS: &[&str] = &[
    "youtube.com",
    "youtu.be",
    "m.youtube.com",
    "vimeo.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "tiktok.com",
    "facebook.com",
    "linkedin.com",
    "reddit.com",
    "old.reddit.com",
    "spotify.com",
    "open.spotify.com",
    "podcasts.apple.com",
    "amazon.com",
    "amazon.de",
    "amazon.co.uk",
    "amzn.to",
    "goodreads.com",
    "wikipedia.org",
    "en.wikipedia.org",
    "de.wikipedia.org",
    "imgur.com",
    "giphy.com",
];

const NON_PAPER_EXTENSIONS: &[&str] = &[
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".mp4", ".mp3", ".wav", ".mov",
    ".zip", ".tar.gz",
];

const ACADEMIC_HOST_HINTS: &[&str] = &[
    "arxiv.org",
    "doi.org",
    "pubmed",
    "ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "biorxiv.org",
    "medrxiv.org",
    "psyarxiv.com",
    "osf.io",
    "ssrn.com",
    "semanticscholar.org",
    "scholar.google",
    "openreview.net",
    "aclanthology.org",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "springer.com",
    "link.springer.com",
    "wiley.com",
    "onlinelibrary.wiley.com",
    "tandfonline.com",
    "sagepub.com",
    "oup.com",
    "academic.oup.com",
    "cambridge.org",
    "frontiersin.org",
    "plos.org",
    "journals.plos.org",
    "mdpi.com",
    "cell.com",
    "thelancet.com",
    "bmj.com",
    "nejm.org",
    "jamanetwork.com",
    "pnas.org",
    "ieee.org",
    "ieeexplore.ieee.org",
    "acm.org",
    "dl.acm.org",
    "jmlr.org",
    "proceedings.mlr.press",
    "neurips.cc",
    "nips.cc",
    "icml.cc",
    "cvf.com",
    "thecvf.com",
    "researchgate.net",
    "apa.org",
    "psycnet.apa.org",
    "jstor.org",
    "europepmc.org",
    "hal.science",
    "openalex.org",
    "crossref.org",
    "elifesciences.org",
];

const GENERIC_LABELS: &[&str] = &[
    "link",
    "paper",
    "pdf",
    "source",
    "study",
    "article",
    "url",
    "here",
    "full text",
];

fn md_link_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\[([^\]]{1,240})\]\((https?://[^\s<>()]+(?:\([^\s<>()]*\)[^\s<>()]*)*)\)")
            .unwrap()
    })
}

fn bare_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"https?://[^\s<>"'\)\]]+"#).unwrap())
}

fn doi_in_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:doi[:\s]+|https?://(?:dx\.)?doi\.org/)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
            .unwrap()
    })
}

fn doi_any_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)").unwrap())
}

fn arxiv_in_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\barxiv[:\s]+(\d{4}\.\d{4,5})(?:v\d+)?\b").unwrap())
}

fn arxiv_doi_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)10\.48550/arxiv\.(\d{4}\.\d{4,5})(?:v\d+)?").unwrap())
}

fn arxiv_url_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:arxiv[:/\s]+|arxiv\.org/(?:abs|pdf|html)/)(\d{4}\.\d{4,5})(?:v\d+)?")
            .unwrap()
    })
}

fn arxiv_bare_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^(\d{4}\.\d{4,5})(?:v\d+)?$").unwrap())
}

fn heading_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s{0,3}#{1,6}\s+(.+?)\s*$").unwrap())
}

fn list_marker_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:[-*+•]|\d+[.)])\s+").unwrap())
}

pub fn normalize_doi(raw: &str) -> String {
    if let Some(cap) = doi_any_re().captures(raw)
        && let Some(m) = cap.get(1) {
            return m
                .as_str()
                .trim_end_matches(['.', ',', ';', ':', ')'])
                .to_lowercase();
        }
    String::new()
}

pub fn normalize_arxiv_id(raw: &str) -> String {
    let trimmed = raw.trim();
    for re in [arxiv_doi_re(), arxiv_url_re(), arxiv_bare_re()] {
        if let Some(cap) = re.captures(trimmed)
            && let Some(m) = cap.get(1) {
                return m.as_str().to_lowercase();
            }
    }
    String::new()
}

pub fn is_text_reading_list_file(filename: &str, content_type: Option<&str>) -> bool {
    let lower = filename.trim().to_lowercase();
    if lower.ends_with(".md")
        || lower.ends_with(".markdown")
        || lower.ends_with(".txt")
        || lower.ends_with(".rst")
    {
        return true;
    }
    if let Some(ct) = content_type {
        let base = ct.split(';').next().unwrap_or("").trim().to_lowercase();
        if matches!(base.as_str(), "text/markdown" | "text/x-markdown" | "text/plain") {
            return true;
        }
    }
    false
}

fn clean_url(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_end_matches(['.', ',', ';', ':', '!', '?', '\'', '"', '`', '>'])
        .to_string();
    while s.ends_with(')') && s.matches(')').count() > s.matches('(').count() {
        s.pop();
    }
    s
}

fn is_non_paper_url(url_str: &str) -> bool {
    let Ok(parsed) = Url::parse(url_str) else {
        return true;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return true;
    }
    let Some(host) = parsed.host_str() else {
        return true;
    };
    let host_lower = host.to_lowercase();
    let host_no_www = host_lower.strip_prefix("www.").unwrap_or(&host_lower);
    for blocked in NON_PAPER_HOSTS {
        if host_no_www == *blocked || host_no_www.ends_with(&format!(".{blocked}")) {
            return true;
        }
    }
    let path_lower = parsed.path().to_lowercase();
    for ext in NON_PAPER_EXTENSIONS {
        if path_lower.ends_with(ext) {
            return true;
        }
    }
    false
}

pub fn canonical_url_key(url_str: &str) -> String {
    if let Ok(parsed) = Url::parse(url_str) {
        let host = parsed
            .host_str()
            .unwrap_or("")
            .to_lowercase();
        let host = host.strip_prefix("www.").unwrap_or(&host);
        let path = parsed.path().trim_end_matches('/');
        if let Some(q) = parsed.query() {
            return format!("{host}{path}?{q}");
        }
        return format!("{host}{path}");
    }
    url_str.trim().to_lowercase()
}

fn clean_title_hint(raw: &str, url_str: &str) -> String {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let stripped = list_marker_re().replace(&collapsed, "");
    let cleaned: String = stripped
        .chars()
        .filter(|c| !matches!(c, '*' | '_' | '`'))
        .collect();
    let cleaned = cleaned
        .trim()
        .trim_matches(|c: char| matches!(c, ' ' | '-' | ':' | '—' | '–' | '|'))
        .trim();
    if cleaned.is_empty() {
        return String::new();
    }
    let lower = cleaned.to_lowercase();
    if GENERIC_LABELS.contains(&lower.as_str())
        || lower.starts_with("http://")
        || lower.starts_with("https://")
        || cleaned == url_str
    {
        return String::new();
    }
    cleaned.chars().take(240).collect()
}

fn extract_line_context_title(line: &str, url_str: &str) -> String {
    let without_url = line.replace(url_str, " ");
    clean_title_hint(&without_url, url_str)
}

pub fn extract_reading_list_candidates(text: &str, max_items: usize) -> ReadingListResult {
    let max_items = max_items.clamp(1, 500);
    let mut candidates = Vec::new();
    let mut seen_urls = HashSet::new();
    let mut seen_dois = HashSet::new();
    let mut seen_arxiv = HashSet::new();
    let mut skipped_non_paper_count = 0usize;
    let mut truncated_count = 0usize;
    let mut current_heading = String::new();

    let mut try_add = |cand: ReadingListCandidate| {
        if is_non_paper_url(&cand.url) {
            skipped_non_paper_count += 1;
            return;
        }
        let ukey = canonical_url_key(&cand.url);
        if seen_urls.contains(&ukey)
            || (!cand.doi.is_empty() && seen_dois.contains(&cand.doi))
            || (!cand.arxiv_id.is_empty() && seen_arxiv.contains(&cand.arxiv_id))
        {
            return;
        }
        if candidates.len() >= max_items {
            truncated_count += 1;
            return;
        }
        seen_urls.insert(ukey);
        if !cand.doi.is_empty() {
            seen_dois.insert(cand.doi.clone());
        }
        if !cand.arxiv_id.is_empty() {
            seen_arxiv.insert(cand.arxiv_id.clone());
        }
        candidates.push(cand);
    };

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(cap) = heading_re().captures(line) {
            let h: String = cap[1]
                .chars()
                .filter(|c| !matches!(c, '*' | '_' | '`' | '#'))
                .collect();
            current_heading = h.trim().chars().take(160).collect();
            continue;
        }

        let notes = if current_heading.is_empty() {
            String::new()
        } else {
            format!("Section: {current_heading}")
                .chars()
                .take(300)
                .collect()
        };

        let mut md_spans: Vec<(usize, usize)> = Vec::new();
        let mut line_had_url = false;

        for cap in md_link_re().captures_iter(line) {
            let full = cap.get(0).unwrap();
            md_spans.push((full.start(), full.end()));
            let label = cap.get(1).map(|m| m.as_str()).unwrap_or("");
            let url = clean_url(cap.get(2).map(|m| m.as_str()).unwrap_or(""));
            if url.is_empty() {
                continue;
            }
            line_had_url = true;
            let doi = {
                let d = normalize_doi(&url);
                if d.is_empty() {
                    normalize_doi(line)
                } else {
                    d
                }
            };
            let arxiv_id = normalize_arxiv_id(&url);
            let title = {
                let t = clean_title_hint(label, &url);
                if t.is_empty() {
                    extract_line_context_title(line, &url)
                } else {
                    t
                }
            };
            try_add(ReadingListCandidate {
                url,
                title,
                doi,
                arxiv_id,
                notes: notes.clone(),
            });
        }

        for m in bare_url_re().find_iter(line) {
            if md_spans
                .iter()
                .any(|(s, e)| m.start() >= *s && m.end() <= *e)
            {
                continue;
            }
            let url = clean_url(m.as_str());
            if url.is_empty() {
                continue;
            }
            line_had_url = true;
            let doi = normalize_doi(&url);
            let arxiv_id = normalize_arxiv_id(&url);
            let title = extract_line_context_title(line, &url);
            try_add(ReadingListCandidate {
                url,
                title,
                doi,
                arxiv_id,
                notes: notes.clone(),
            });
        }

        if !line_had_url {
            if let Some(cap) = doi_in_line_re().captures(line) {
                let doi = normalize_doi(&cap[1]);
                if !doi.is_empty() {
                    let url = format!("https://doi.org/{doi}");
                    let title = extract_line_context_title(line, &cap[0]);
                    try_add(ReadingListCandidate {
                        url,
                        title,
                        doi,
                        arxiv_id: String::new(),
                        notes: notes.clone(),
                    });
                    continue;
                }
            }
            if let Some(cap) = arxiv_in_line_re().captures(line) {
                let arxiv_id = cap[1].to_lowercase();
                let url = format!("https://arxiv.org/abs/{arxiv_id}");
                let title = extract_line_context_title(line, &cap[0]);
                try_add(ReadingListCandidate {
                    url,
                    title,
                    doi: String::new(),
                    arxiv_id,
                    notes,
                });
            }
        }
    }

    ReadingListResult {
        candidates,
        skipped_non_paper_count,
        truncated_count,
    }
}

pub fn is_reading_list_document(
    text: &str,
    filename: &str,
    content_type: Option<&str>,
) -> (bool, ReadingListResult) {
    let result = extract_reading_list_candidates(text, 500);
    if !is_text_reading_list_file(filename, content_type) {
        return (false, result);
    }
    let count = result.candidates.len();
    if count < 2 {
        return (false, result);
    }
    let chars_per_link = (text.trim().chars().count().max(1) as f64) / (count as f64);
    let academic_count = result
        .candidates
        .iter()
        .filter(|c| {
            !c.doi.is_empty()
                || !c.arxiv_id.is_empty()
                || ACADEMIC_HOST_HINTS
                    .iter()
                    .any(|h| c.url.to_lowercase().contains(h))
        })
        .count();
    let is_list = (count >= 5 && chars_per_link <= 2500.0)
        || (count >= 2 && chars_per_link <= 1200.0)
        || (count >= 8 && academic_count >= 3);
    (is_list, result)
}

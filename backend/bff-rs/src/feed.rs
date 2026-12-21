use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{Mutex, RwLock};

use crate::ddb_storage::{AgentStorageClient, SessionsClient, now_ms};
use crate::error::{ApiError, ApiResult};

const MAX_USER_INTERESTS: usize = 60;
const MAX_FEEDBACK_IDS: usize = 500;

const STOPWORDS: &[&str] = &[
    "about",
    "across",
    "after",
    "again",
    "against",
    "also",
    "among",
    "analysis",
    "and",
    "another",
    "answer",
    "approach",
    "are",
    "based",
    "between",
    "both",
    "can",
    "compare",
    "could",
    "data",
    "does",
    "effect",
    "effects",
    "english",
    "evaluate",
    "everyday",
    "evidence",
    "explain",
    "finding",
    "findings",
    "for",
    "from",
    "give",
    "have",
    "here",
    "how",
    "idea",
    "impact",
    "into",
    "limitations",
    "main",
    "many",
    "method",
    "methods",
    "model",
    "more",
    "most",
    "only",
    "other",
    "over",
    "paper",
    "papers",
    "plain",
    "please",
    "question",
    "research",
    "result",
    "results",
    "review",
    "sample",
    "show",
    "simple",
    "size",
    "some",
    "strong",
    "studies",
    "study",
    "summarize",
    "summary",
    "tell",
    "than",
    "that",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "under",
    "using",
    "very",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
    "your",
];

const KNOWN_DOMAIN_PHRASES: &[&str] = &[
    "nutrition",
    "protein",
    "blood sugar",
    "glycemic control",
    "metabolic health",
    "intermittent fasting",
    "gut microbiome",
    "longevity",
    "sleep",
    "cardiovascular health",
    "exercise physiology",
    "strength training",
    "neuroscience",
    "cognitive health",
    "mental health",
    "clinical trials",
    "machine learning",
    "large language models",
    "multi-agent systems",
    "retrieval augmented generation",
    "reinforcement learning",
    "ai safety",
    "climate science",
    "renewable energy",
    "biotechnology",
    "genomics",
    "immunology",
    "oncology",
    "psychology",
    "behavioral science",
];

fn stopwords_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| STOPWORDS.iter().copied().collect())
}

fn non_alnum_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[^a-z0-9]+").expect("valid regex"))
}

fn match_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9]{3,}").expect("valid regex"))
}

fn query_term_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[a-z0-9]+").expect("valid regex"))
}

fn compiled_theme_patterns() -> &'static Vec<(&'static str, Vec<Regex>)> {
    static PATS: OnceLock<Vec<(&'static str, Vec<Regex>)>> = OnceLock::new();
    PATS.get_or_init(|| {
        let defs: &[(&str, &[&str])] = &[
            (
                "ai",
                &[
                    r"\bllm(?:s)?\b",
                    r"\blanguage model(?:s|ing)?\b",
                    r"\bvision[- ]language(?:[- ]action)?\b",
                    r"\bvla(?:s)?\b",
                    r"\bvlm(?:s)?\b",
                    r"\btransformer(?:s)?\b",
                    r"\bmachine learning\b",
                    r"\bdeep learning\b",
                    r"\breinforcement learning\b",
                    r"\bimitation learning\b",
                    r"\bbehavio(?:u)?r(?:al)? cloning\b",
                    r"\bself[- ]?supervised\b",
                    r"\brepresentation learning\b",
                    r"\bcontrastive learning\b",
                    r"\bmulti-?agent\b",
                    r"\bagentic\b",
                    r"\bai agent(?:s)?\b",
                    r"\bcoding agent(?:s)?\b",
                    r"\bretrieval(?:-augmented)?\b",
                    r"\brag\b",
                    r"\bembedding(?:s)?\b",
                    r"\b(?:denoising|latent|score[- ]based|text[- ]to[- ]image|video|action)\s+diffusion\b",
                    r"\bdiffusion polic(?:y|ies)\b",
                    r"\bneural network(?:s)?\b",
                    r"\bdeep neural\b",
                    r"\bconvolutional\b",
                    r"\bcnn(?:s)?\b",
                    r"\brnn(?:s)?\b",
                    r"\blstm(?:s)?\b",
                    r"\bgated recurrent\b",
                    r"\bstate space model(?:s)?\b",
                    r"\bmamba\b",
                    r"\befficientnet\b",
                    r"\bwavenet\b",
                    r"\bresnet\b",
                    r"\bvit(?:[- ](?:base|small|large|huge))?\b",
                    r"\bdinov?2?\b",
                    r"\bsiglip\b",
                    r"\bpaligemma\b",
                    r"\bclip\b",
                    r"\bjepa\b",
                    r"\bgpt(?:[- ]?\d)?\b",
                    r"\bbert\b",
                    r"\bllama\b",
                    r"\bqwen\b",
                    r"\brobot(?:s|ic|ics)?\b",
                    r"\bvisuomotor\b",
                    r"\bembodied (?:ai|reasoning|agent(?:s)?)\b",
                    r"\bhumanoid\b",
                    r"\bbimanual\b",
                    r"\bworld model(?:s)?\b",
                    r"\b(?:libero|simplerenv|simpler[- ]widowx|calvin|aloha|open[- ]x[- ]embodiment|droid)\b",
                    r"\bvision encoder(?:s)?\b",
                    r"\bvisual encoder(?:s)?\b",
                    r"\bcomputer vision\b",
                    r"\bimage (?:classification|segmentation|synthesis|recognition|generation)\b",
                    r"\bvideo (?:classification|segmentation|action|pretraining|generation)\b",
                    r"\bobject (?:detection|recognition)\b",
                    r"\baction recognition\b",
                    r"\b(?:imagenet|cifar|kinetics)\b",
                    r"\bspeech (?:synthesis|recognition)\b",
                    r"\baudio generation\b",
                    r"\bgenerative model(?:s)?\b",
                    r"\bfoundation model(?:s)?\b",
                    r"\bpre[- ]?train(?:ing|ed)\b",
                    r"\bfine[- ]?tun(?:ing|ed)\b",
                    r"\b(?:self|cross|axial|sliding window)[- ]attention\b",
                    r"\battention sink(?:s)?\b",
                    r"\bkv cache\b",
                    r"\bcontext window\b",
                    r"\bchain[- ]of[- ]thought\b",
                    r"\b(?:grpo|rlhf|dpo)\b",
                    r"\bzero[- ]offload\b",
                    r"\b(?:adam optimizer|sgd|back-?prop(?:agation)?|gradient (?:boosting|descent|vanishing))\b",
                    r"\b(?:xgboost|random forest(?:s)?|deep ensemble(?:s)?)\b",
                    r"\bconformal (?:inference|prediction)\b",
                    r"\b(?:natural language|mmlu|mt[- ]?bench|winogrande|piqa)\b",
                    r"\bartificial intelligence\b",
                    r"\bai\b",
                    r"\bnlp\b",
                    r"\bmultimodal\b",
                    r"\bquantization\b",
                    r"\btoken(?:s|izer|ization)?\b",
                ],
            ),
            (
                "nutrition",
                &[
                    r"\bnutrition(?:al)?\b",
                    r"\bprotein(?:s)?\b",
                    r"\bdiet(?:s|ary)?\b",
                    r"\bmeal(?:s)?\b",
                    r"\bglucose\b",
                    r"\bblood sugar\b",
                    r"\bglycemic\b",
                    r"\bmetabolic\b",
                    r"\bmetabolism\b",
                    r"\bfasting\b",
                    r"\bmicronutrient(?:s)?\b",
                    r"\bvitamin(?:s)?\b",
                    r"\bsupplement(?:s|ation)?\b",
                    r"\bgut\b",
                    r"\bmicrobiome\b",
                    r"\bfiber\b",
                    r"\bcalorie(?:s|ic)?\b",
                    r"\blipid(?:s)?\b",
                    r"\binsulin\b",
                    r"\bfood(?:s)?\b",
                    r"\bcaffeine\b",
                    r"\bcreatine\b",
                    r"\bomega-?[369]?\b",
                    r"\bmagnesium\b",
                    r"\bsodium\b",
                    r"\bpolyphenol(?:s)?\b",
                    r"\banthocyanin(?:s)?\b",
                ],
            ),
            (
                "neuroscience",
                &[
                    r"\bneuroscience\b",
                    r"\bbrain(?:s)?\b",
                    r"\bneuronal\b",
                    r"\bneuron(?:s)?\b",
                    r"\bneural (?:underpinnings|systems?|circuits?|correlates?|activity|mechanisms?|pathways?|basis)\b",
                    r"\bcognitive\b",
                    r"\bcognition\b",
                    r"\bsleep\b",
                    r"\binsomnia\b",
                    r"\b(?:episodic|working|long-term|spatial)\s+memory\b",
                    r"\bdopamine\b",
                    r"\bserotonin\b",
                    r"\bsynap(?:se|ses|tic)\b",
                    r"\bcortex\b",
                    r"\bcortical\b",
                    r"\bhippocamp(?:us|al)\b",
                    r"\bprefrontal\b",
                    r"\bamygdala\b",
                    r"\bstriat(?:um|al)\b",
                    r"\binsula\b",
                    r"\bcerebr(?:al|ovascular|ellum)\b",
                    r"\bbasal ganglia\b",
                    r"\bconnectom(?:e|ics)\b",
                    r"\balzheimer(?:'s)?\b",
                    r"\bdementia\b",
                    r"\bneuro(?:logy|logical|imaging|degenerat\w*|plastic\w*|biolog\w*|anatom\w*|protect\w*|trophic|economic\w*|dynamic\w*|psychiatr\w*)\b",
                    r"\bcircadian\b",
                    r"\bfmri\b",
                    r"\bfnirs\b",
                    r"\beeg\b",
                    r"\belectroencephalograph(?:y|ic)\b",
                    r"\bmagnetoencephalograph(?:y|ic)\b",
                    r"\bpolysomnograph(?:y|ic)\b",
                    r"\bmultiple sclerosis\b",
                    r"\binteroception\b",
                ],
            ),
            (
                "medicine",
                &[
                    r"\b(?:medicine|medical|fitness)\b",
                    r"\bclinical\b",
                    r"\bpatient(?:s)?\b",
                    r"\bcardiovascular\b",
                    r"\bcardiopulmonary\b",
                    r"\bheart rate\b",
                    r"\bhrv\b",
                    r"\bblood pressure\b",
                    r"\bstroke\b",
                    r"\bsauna\b",
                    r"\bcancer\b",
                    r"\boncology\b",
                    r"\btherap(?:y|ies|eutic)\b",
                    r"\bdrug(?:s)?\b",
                    r"\bvaccine(?:s)?\b",
                    r"\blongevity\b",
                    r"\baging\b",
                    r"\bageing\b",
                    r"\bbiomarker(?:s)?\b",
                    r"\bhospital(?:s)?\b",
                    r"\bmortality\b",
                    r"\bdisease(?:s)?\b",
                    r"\bdiabetes\b",
                    r"\bhypertension\b",
                    r"\bobesity\b",
                    r"\boverweight\b",
                    r"\bimmun(?:e|ity|ology|otherapy)\b",
                    r"\bhealth(?:care)?\b",
                    r"\bexercise\b",
                    r"\bresistance training\b",
                    r"\bvo2\b",
                    r"\bepidemiolog(?:y|ical)\b",
                    r"\bautonomic nervous\b",
                    r"\bphotoplethysmograph(?:y|ic)\b",
                    r"\belectrocardiograph(?:y|ic)\b",
                    r"\becg\b",
                ],
            ),
            (
                "climate",
                &[
                    r"\bclimate\b",
                    r"\bcarbon\b",
                    r"\bgreenhouse gas\b",
                    r"\bsolar\b",
                    r"\bbattery\b",
                    r"\brenewable(?:s)?\b",
                    r"\benergy\b",
                    r"\bemission(?:s)?\b",
                    r"\bocean(?:s|ic)?\b",
                    r"\batmospher(?:e|ic)\b",
                    r"\becology\b",
                    r"\bsustainability\b",
                ],
            ),
            (
                "psychology",
                &[
                    r"\bpsycholog(?:y|ical)\b",
                    r"\bpsychiatr(?:y|ic)\b",
                    r"\bpsychometric\b",
                    r"\bbehavioral (?:science|economics|therapy|health|intervention)\b",
                    r"\bhabit(?:s)?\b",
                    r"\bstress\b",
                    r"\banxiety\b",
                    r"\bdepression\b",
                    r"\bdepressive\b",
                    r"\bwell-?being\b",
                    r"\bmotivation\b",
                    r"\bmindfulness\b",
                    r"\bbreathwork\b",
                    r"\bslow breathing\b",
                    r"\bmental health\b",
                    r"\badhd\b",
                    r"\bptsd\b",
                    r"\bmisophonia\b",
                    r"\bmetacognit(?:ion|ive)\b",
                    r"\bemotion(?:al|s)?\b",
                ],
            ),
            (
                "biology",
                &[
                    r"\bgenomic(?:s)?\b",
                    r"\bgene(?:s|tic|tics)?\b",
                    r"\bcrispr\b",
                    r"\brna\b",
                    r"\bdna\b",
                    r"\bcells?\b",
                    r"\bcellular\b",
                    r"\bprotein folding\b",
                    r"\bmolecular\b",
                    r"\bmicrobiology\b",
                    r"\bevolutionary\b",
                    r"\bbiolog(?:y|ical)\b",
                ],
            ),
            (
                "physics",
                &[
                    r"\bquantum\b",
                    r"\bphysics\b",
                    r"\bmaterial(?:s)?\s+science\b",
                    r"\bsuperconduct(?:or|ors|ivity|ing)\b",
                    r"\bphoton(?:s|ic|ics)?\b",
                    r"\bastrophysics\b",
                    r"\bsemiconductor(?:s)?\b",
                    r"\bthermodynamic(?:s)?\b",
                    r"\bhilbert space\b",
                ],
            ),
        ];
        defs.iter()
            .map(|(theme, pats)| {
                let compiled = pats
                    .iter()
                    .map(|p| Regex::new(&format!("(?i){p}")).expect("valid theme regex"))
                    .collect();
                (*theme, compiled)
            })
            .collect()
    })
}

pub fn encode_feed_cursor(offset: usize) -> String {
    let payload = format!(r#"{{"offset":{offset}}}"#);
    URL_SAFE.encode(payload.as_bytes())
}

pub fn decode_feed_cursor(cursor: Option<&str>) -> ApiResult<usize> {
    let raw = cursor.unwrap_or("").trim();
    if raw.is_empty() {
        return Ok(0);
    }
    if raw.chars().all(|c| c.is_ascii_digit()) {
        return raw
            .parse::<usize>()
            .map_err(|_| ApiError::bad_request("Invalid feed cursor."));
    }
    let pad = (4 - (raw.len() % 4)) % 4;
    let padded = format!("{raw}{}", "=".repeat(pad));
    let bytes = URL_SAFE
        .decode(padded.as_bytes())
        .map_err(|_| ApiError::bad_request("Invalid feed cursor."))?;
    let val: Value =
        serde_json::from_slice(&bytes).map_err(|_| ApiError::bad_request("Invalid feed cursor."))?;
    if let Some(off) = val.get("offset").and_then(|v| v.as_i64())
        && off >= 0
    {
        return Ok(off as usize);
    }
    Err(ApiError::bad_request("Invalid feed cursor."))
}

pub fn normalize_topic_slug(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let replaced = non_alnum_re().replace_all(&lower, "-");
    let cleaned = replaced.trim_matches('-');
    if cleaned.len() <= 64 {
        return cleaned.to_string();
    }
    let prefix = &cleaned[..65];
    let trimmed = if let Some((head, _)) = prefix.rsplit_once('-') {
        head
    } else {
        &cleaned[..64]
    };
    trimmed.trim_matches('-').to_string()
}

pub fn prettify_topic_label(raw: &str) -> String {
    let replaced = raw.replace(['_', '-'], " ");
    let text = replaced.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        return String::new();
    }
    let acronyms: HashSet<&str> = [
        "ai", "llm", "llms", "rag", "ml", "nlp", "rct", "rcts", "dna", "rna", "vo2", "mri", "glp",
    ]
    .into_iter()
    .collect();
    let mut words = Vec::new();
    for tok in text.split_whitespace() {
        let low = tok.to_ascii_lowercase();
        if acronyms.contains(low.as_str()) {
            words.push(low.to_ascii_uppercase());
        } else if tok.chars().skip(1).any(|c| c.is_uppercase()) {
            words.push(tok.to_string());
        } else {
            let mut chars = tok.chars();
            let cap = match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str().to_lowercase()),
                None => String::new(),
            };
            words.push(cap);
        }
    }
    let joined = words.join(" ");
    if joined.len() <= 64 {
        return joined;
    }
    let slice: String = joined.chars().take(65).collect();
    let cut = if let Some((head, _)) = slice.rsplit_once(' ') {
        head.to_string()
    } else {
        joined.chars().take(64).collect()
    };
    cut.trim_end_matches([' ', ',', ';', ':', '-']).to_string()
}

pub fn infer_visual_theme_with_title(topics: &[String], title: &str, text: &str) -> String {
    let mut primary = topics.join(" ");
    if !title.is_empty() {
        if !primary.is_empty() {
            primary.push(' ');
        }
        primary.push_str(title);
    }
    let mut best_theme = "editorial";
    let mut best_score = 0usize;
    for (theme, pats) in compiled_theme_patterns() {
        let mut score = 0usize;
        for pat in pats {
            if !primary.is_empty() && pat.is_match(&primary) {
                score += 2;
            } else if !text.is_empty() && pat.is_match(text) {
                score += 1;
            }
        }
        if score > best_score {
            best_score = score;
            best_theme = theme;
        }
    }
    best_theme.to_string()
}

pub fn infer_visual_theme(topics: &[String], text: &str) -> String {
    infer_visual_theme_with_title(topics, "", text)
}

pub fn extract_topics_from_paper(paper: &Value) -> Vec<String> {
    let mut topics = Vec::new();
    let mut seen = HashSet::new();
    if let Some(arr) = paper
        .get("analysis")
        .and_then(|a| a.get("topics"))
        .and_then(|t| t.as_array())
    {
        for raw in arr.iter().take(8) {
            if let Some(s) = raw.as_str() {
                let slug = normalize_topic_slug(s);
                if slug.len() >= 2 && seen.insert(slug) {
                    topics.push(prettify_topic_label(s));
                }
            }
        }
    }
    if topics.len() < 2
        && let Some(title) = paper.get("title").and_then(|t| t.as_str())
    {
        let lower_title = title.to_ascii_lowercase();
        for phrase in KNOWN_DOMAIN_PHRASES {
            if lower_title.contains(phrase) {
                let slug = normalize_topic_slug(phrase);
                if seen.insert(slug) {
                    topics.push(prettify_topic_label(phrase));
                }
            }
        }
    }
    topics.truncate(6);
    topics
}

fn study_design_label(design: &str) -> &'static str {
    match design {
        "meta_analysis" => "Meta-Analysis",
        "causal_experiment" => "Randomized Trial",
        "quasi_experimental" => "Quasi-Experimental",
        "correlational" => "Observational",
        "benchmark_simulation" => "Benchmark / Simulation",
        "qualitative_case_study" => "Case Study",
        "theoretical_review" => "Review / Theory",
        _ => "Research Study",
    }
}

fn design_rigor_bonus(design: &str) -> f64 {
    match design {
        "meta_analysis" => 1.0,
        "causal_experiment" => 0.9,
        "quasi_experimental" => 0.65,
        "benchmark_simulation" => 0.55,
        "correlational" => 0.4,
        "theoretical_review" => 0.35,
        "qualitative_case_study" => 0.25,
        _ => 0.4,
    }
}

pub fn ensure_fact_defaults(mut fact: Value) -> Value {
    let Some(obj) = fact.as_object_mut() else {
        return fact;
    };
    let design = obj
        .get("study_design")
        .and_then(|v| v.as_str())
        .unwrap_or("correlational")
        .to_string();
    let label_empty = obj
        .get("study_design_label")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().is_empty())
        .unwrap_or(true);
    if label_empty {
        obj.insert(
            "study_design_label".into(),
            Value::String(study_design_label(&design).to_string()),
        );
    }

    let topics: Vec<String> = obj
        .get("topics")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    let paper_title = obj
        .get("paper_title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let claim_text = obj
        .get("claim_text")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let theme = obj
        .get("visual_theme")
        .and_then(|v| v.as_str())
        .unwrap_or("editorial");
    let has_signal_text = topics.iter().any(|t| !t.trim().is_empty())
        || !paper_title.trim().is_empty()
        || !claim_text.trim().is_empty();
    if has_signal_text {
        let inferred = infer_visual_theme_with_title(&topics, &paper_title, &claim_text);
        obj.insert("visual_theme".into(), Value::String(inferred));
    } else if theme.is_empty() {
        obj.insert("visual_theme".into(), Value::String("editorial".into()));
    }

    if !obj.contains_key("fact_status") {
        obj.insert("fact_status".into(), Value::String("active".into()));
    }
    if !obj.contains_key("verification_status") {
        obj.insert(
            "verification_status".into(),
            Value::String("unverified".into()),
        );
    }

    // Ensure supporting_paper_ids includes paper_id
    let paper_id = obj
        .get("paper_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut sup_ids: Vec<String> = Vec::new();
    let mut seen_ids = HashSet::new();
    if !paper_id.is_empty() && seen_ids.insert(paper_id.clone()) {
        sup_ids.push(paper_id);
    }
    if let Some(arr) = obj.get("supporting_paper_ids").and_then(|v| v.as_array()) {
        for v in arr {
            if let Some(s) = v.as_str()
                && !s.is_empty()
                && seen_ids.insert(s.to_string())
            {
                sup_ids.push(s.to_string());
            }
        }
    }
    obj.insert("supporting_paper_ids".into(), json!(sup_ids));

    fact
}

fn tokenize_for_match(text: &str) -> HashSet<String> {
    let lower = text.to_ascii_lowercase();
    let sw = stopwords_set();
    match_token_re()
        .find_iter(&lower)
        .map(|m| m.as_str())
        .filter(|tok| !sw.contains(tok))
        .map(|s| s.to_string())
        .collect()
}

fn effective_interest_weight(interest: &Value, now: i64) -> f64 {
    if interest
        .get("muted")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        return 0.0;
    }
    let weight = interest
        .get("weight")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let pinned = interest
        .get("pinned")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let source = interest
        .get("source")
        .and_then(|v| v.as_str())
        .unwrap_or("explicit");
    if pinned || source == "explicit" {
        return weight * if pinned { 1.35 } else { 1.0 };
    }
    let updated_at = interest
        .get("updated_at_ms")
        .and_then(|v| v.as_i64())
        .unwrap_or(now);
    let age_days = ((now - updated_at) as f64 / 86_400_000.0).max(0.0);
    let decay = 0.5_f64.powf(age_days / 45.0);
    weight * decay
}

fn score_fact_search_match(fact: &Value, query: &str) -> f64 {
    let q_clean = query
        .to_ascii_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if q_clean.is_empty() {
        return 0.0;
    }
    let mut terms: Vec<String> = query_term_re()
        .find_iter(&q_clean)
        .map(|m| m.as_str().to_string())
        .collect();
    if terms.is_empty() {
        terms = q_clean.split_whitespace().map(|s| s.to_string()).collect();
    }
    if terms.is_empty() {
        return 0.0;
    }

    let get_s = |k: &str| fact.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let claim_blob = [
        get_s("claim_text"),
        get_s("highlight_phrase"),
        get_s("framing"),
    ]
    .into_iter()
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
    .to_ascii_lowercase();

    let context_blob = [
        get_s("plain_description"),
        get_s("key_caveat"),
        get_s("methodology_summary"),
        get_s("evidence_quote"),
        get_s("revision_note"),
        get_s("sample_size"),
        get_s("study_design_label"),
    ]
    .into_iter()
    .filter(|s| !s.is_empty())
    .collect::<Vec<_>>()
    .join(" ")
    .to_ascii_lowercase();

    let mut meta_parts: Vec<String> = Vec::new();
    if let Some(arr) = fact.get("topics").and_then(|v| v.as_array()) {
        for t in arr {
            if let Some(s) = t.as_str() {
                meta_parts.push(s.to_string());
            }
        }
    }
    if let Some(arr) = fact.get("glossary").and_then(|v| v.as_array()) {
        for g in arr {
            if let Some(t) = g.get("term").and_then(|v| v.as_str())
                && !t.is_empty()
            {
                meta_parts.push(t.to_string());
            }
            if let Some(m) = g.get("plain_meaning").and_then(|v| v.as_str())
                && !m.is_empty()
            {
                meta_parts.push(m.to_string());
            }
        }
    }
    let meta_blob = meta_parts.join(" ").to_ascii_lowercase();
    let combined = format!("{claim_blob}\n{context_blob}\n{meta_blob}");
    if !terms.iter().all(|t| combined.contains(t.as_str())) {
        return 0.0;
    }

    let mut score = 0.5_f64;
    if claim_blob.contains(&q_clean) {
        score += 6.0;
    } else if context_blob.contains(&q_clean) {
        score += 3.5;
    } else if meta_blob.contains(&q_clean) {
        score += 2.5;
    }
    let denom = terms.len().max(1) as f64;
    let claim_hits = terms
        .iter()
        .filter(|t| claim_blob.contains(t.as_str()))
        .count() as f64;
    let context_hits = terms
        .iter()
        .filter(|t| context_blob.contains(t.as_str()))
        .count() as f64;
    let meta_hits = terms
        .iter()
        .filter(|t| meta_blob.contains(t.as_str()))
        .count() as f64;
    score += 2.5 * (claim_hits / denom);
    score += 1.2 * (context_hits / denom);
    score += 0.8 * (meta_hits / denom);
    (score * 10_000.0).round() / 10_000.0
}

/// Derived from the existing visual theme, matching paper_core.feed.feed_category.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FeedCategory {
    Health,
    Ai,
    Neuroscience,
    Others,
}

impl FeedCategory {
    pub(crate) fn from_fact(fact: &Value) -> Self {
        match fact.get("visual_theme").and_then(Value::as_str) {
            Some("nutrition" | "medicine" | "psychology") => Self::Health,
            Some("ai") => Self::Ai,
            Some("neuroscience") => Self::Neuroscience,
            _ => Self::Others,
        }
    }
}

pub struct RankFeedOptions<'a> {
    pub category: Option<FeedCategory>,
    pub topic_filter: Option<&'a str>,
    pub query: Option<&'a str>,
    pub saved_only: bool,
    pub include_unverified: bool,
    pub include_superseded: bool,
    pub limit: usize,
    pub now_ms: i64,
}

pub fn rank_feed_facts(facts: &[Value], profile: &Value, opts: &RankFeedOptions<'_>) -> Vec<Value> {
    let now = opts.now_ms;
    let str_set = |field: &str| -> HashSet<String> {
        profile
            .get(field)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default()
    };
    let saved_set = str_set("saved_fact_ids");
    let liked_set = str_set("liked_fact_ids");
    let dismissed_set = str_set("dismissed_fact_ids");
    let saved_versions: HashMap<String, i64> = profile
        .get("saved_fact_versions")
        .and_then(|v| v.as_object())
        .map(|obj| {
            obj.iter()
                .filter_map(|(k, v)| v.as_i64().map(|n| (k.clone(), n)))
                .collect()
        })
        .unwrap_or_default();

    let mut muted_slugs = HashSet::new();
    let mut active_interest_specs: Vec<(String, String, f64, HashSet<String>)> = Vec::new();
    if let Some(arr) = profile.get("interests").and_then(|v| v.as_array()) {
        for interest in arr {
            let slug = interest
                .get("slug")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let label = interest
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if interest
                .get("muted")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                if !slug.is_empty() {
                    muted_slugs.insert(slug);
                }
                continue;
            }
            let eff_w = effective_interest_weight(interest, now);
            if eff_w <= 0.0 {
                continue;
            }
            let toks = tokenize_for_match(&label);
            active_interest_specs.push((slug, label, eff_w, toks));
        }
    }

    let filter_slug = normalize_topic_slug(opts.topic_filter.unwrap_or(""));
    let filter_tokens = if !filter_slug.is_empty() {
        tokenize_for_match(opts.topic_filter.unwrap_or(""))
    } else {
        HashSet::new()
    };
    let cleaned_query = opts
        .query
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let need_slugs = !filter_slug.is_empty()
        || !active_interest_specs.is_empty()
        || (!muted_slugs.is_empty() && !opts.saved_only && cleaned_query.is_empty());
    let need_tokens = !filter_tokens.is_empty() || !active_interest_specs.is_empty();

    let mut scored: Vec<(f64, i64, Value, Vec<String>)> = Vec::new();

    for raw_fact in facts {
        let fact = ensure_fact_defaults(raw_fact.clone());
        if opts.category.is_some_and(|group| FeedCategory::from_fact(&fact) != group) {
            continue;
        }
        let fid = fact
            .get("fact_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if dismissed_set.contains(&fid) && !opts.saved_only {
            continue;
        }
        let fstatus = fact
            .get("fact_status")
            .and_then(|v| v.as_str())
            .unwrap_or("active");
        if fstatus == "superseded" && !opts.saved_only && !opts.include_superseded {
            continue;
        }
        let vstatus = fact
            .get("verification_status")
            .and_then(|v| v.as_str())
            .unwrap_or("unverified");
        if vstatus == "rejected" {
            continue;
        }
        if !opts.include_unverified && vstatus != "verified" {
            continue;
        }
        if opts.saved_only && !saved_set.contains(&fid) {
            continue;
        }

        let query_score = if !cleaned_query.is_empty() {
            let qs = score_fact_search_match(&fact, &cleaned_query);
            if qs <= 0.0 {
                continue;
            }
            qs
        } else {
            0.0
        };

        let fact_slugs: HashSet<String> = if need_slugs {
            let mut s = HashSet::new();
            if let Some(arr) = fact.get("topics").and_then(|v| v.as_array()) {
                for t in arr {
                    if let Some(ts) = t.as_str() {
                        let sl = normalize_topic_slug(ts);
                        if !sl.is_empty() {
                            s.insert(sl);
                        }
                    }
                }
            }
            if let Some(vt) = fact.get("visual_theme").and_then(|v| v.as_str()) {
                let sl = normalize_topic_slug(vt);
                if !sl.is_empty() {
                    s.insert(sl);
                }
            }
            s
        } else {
            HashSet::new()
        };

        let fact_tokens: HashSet<String> = if need_tokens {
            let topics_str = fact
                .get("topics")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .unwrap_or_default();
            let blob = format!(
                "{} {} {} {}",
                topics_str,
                fact.get("paper_title")
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
                fact.get("claim_text")
                    .and_then(|v| v.as_str())
                    .unwrap_or(""),
                fact.get("framing").and_then(|v| v.as_str()).unwrap_or("")
            );
            tokenize_for_match(&blob)
        } else {
            HashSet::new()
        };

        if !filter_slug.is_empty()
            && !fact_slugs.contains(&filter_slug)
            && !(!filter_tokens.is_empty() && filter_tokens.is_subset(&fact_tokens))
        {
            continue;
        }

        if !muted_slugs.is_empty()
            && !opts.saved_only
            && filter_slug.is_empty()
            && cleaned_query.is_empty()
            && fact_slugs.iter().any(|sl| muted_slugs.contains(sl))
        {
            continue;
        }

        let mut interest_score = 0.0_f64;
        let mut matched_labels = Vec::new();
        for (i_slug, i_label, eff_w, i_tokens) in &active_interest_specs {
            if fact_slugs.contains(i_slug) {
                interest_score += eff_w * 2.2;
                matched_labels.push(i_label.clone());
            } else if !i_tokens.is_empty() {
                let common = i_tokens.intersection(&fact_tokens).count();
                if common > 0 {
                    let overlap = common as f64 / i_tokens.len().max(1) as f64;
                    if overlap >= 0.5 {
                        interest_score += eff_w * (1.2 * overlap);
                        matched_labels.push(i_label.clone());
                    }
                }
            }
        }

        let rating = fact
            .get("evidence_rating")
            .and_then(|v| v.as_f64())
            .unwrap_or(3.0);
        let design = fact
            .get("study_design")
            .and_then(|v| v.as_str())
            .unwrap_or("correlational");
        let ver_prob = fact
            .get("verification_probability")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let rigor_score =
            (rating / 5.0) * 1.1 + design_rigor_bonus(design) * 0.7 + (ver_prob * 0.6);

        let created_at_ms = fact
            .get("created_at_ms")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let age_days = ((now - created_at_ms) as f64 / 86_400_000.0).max(0.0);
        let freshness_score = 0.5_f64.powf(age_days / 21.0) * 0.85;
        let saved_boost = if saved_set.contains(&fid) { 0.25 } else { 0.0 };

        let raw_total = if !cleaned_query.is_empty() {
            query_score + (interest_score * 0.25) + rigor_score + freshness_score + saved_boost
        } else {
            interest_score + rigor_score + freshness_score + saved_boost
        };
        let total_score = (raw_total * 10_000.0).round() / 10_000.0;

        scored.push((total_score, created_at_ms, fact, matched_labels));
    }

    // Match the descending DynamoDB sort key even when a batch shares one timestamp.
    scored.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2["fact_id"].as_str().cmp(&a.2["fact_id"].as_str()))
    });

    let to_card = |total_score: f64, mut fact: Value, matched_labels: Vec<String>| -> Value {
        let mut dedup_matched = Vec::new();
        let mut seen = HashSet::new();
        for l in matched_labels {
            if seen.insert(l.clone()) {
                dedup_matched.push(l);
                if dedup_matched.len() >= 3 {
                    break;
                }
            }
        }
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
        let is_saved = saved_set.contains(&fid);
        let current_ch_ver = fact
            .get("challenge_version")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let evidence_updated = is_saved
            && saved_versions
                .get(&fid)
                .map(|&seen_ver| current_ch_ver > seen_ver)
                .unwrap_or(false);
        let category = FeedCategory::from_fact(&fact);
        if let Some(obj) = fact.as_object_mut() {
            obj.insert("category".into(), json!(category));
            obj.insert("relevance_score".into(), json!(total_score));
            obj.insert("matched_interests".into(), json!(dedup_matched));
            obj.insert("saved".into(), json!(is_saved));
            obj.insert("liked".into(), json!(liked_set.contains(&fid)));
            obj.insert("evidence_updated".into(), json!(evidence_updated));
            obj.insert("visual_image_url".into(), json!(visual_url));
        }
        fact
    };

    scored
        .into_iter()
        .take(opts.limit)
        .map(|(score, _, fact, labels)| to_card(score, fact, labels))
        .collect()
}

// ---------------------------------------------------------------------------
// Interest Profile Mutations
// ---------------------------------------------------------------------------

pub fn apply_topic_signals(
    profile: &Value,
    topics: &[String],
    source: &str,
    weight_delta: f64,
    pinned: Option<bool>,
    muted: Option<bool>,
) -> Value {
    let now = now_ms();
    let mut by_slug: HashMap<String, Value> = HashMap::new();
    if let Some(arr) = profile.get("interests").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(slug) = item.get("slug").and_then(|v| v.as_str()) {
                by_slug.insert(slug.to_string(), item.clone());
            }
        }
    }

    for raw in topics {
        let slug = normalize_topic_slug(raw);
        let label = prettify_topic_label(raw);
        if slug.is_empty() || label.is_empty() {
            continue;
        }
        if let Some(existing) = by_slug.get(&slug).cloned() {
            let old_w = existing
                .get("weight")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            let new_w = ((old_w + weight_delta).clamp(0.1, 20.0) * 1000.0).round() / 1000.0;
            let old_src = existing
                .get("source")
                .and_then(|v| v.as_str())
                .unwrap_or("explicit");
            let new_src = if old_src == "explicit" || source == "explicit" {
                "explicit"
            } else {
                source
            };
            let new_label = if source == "explicit" {
                label
            } else {
                existing
                    .get("label")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&label)
                    .to_string()
            };
            let old_pinned = existing
                .get("pinned")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let old_muted = existing
                .get("muted")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let sig_count = existing
                .get("signal_count")
                .and_then(|v| v.as_i64())
                .unwrap_or(1)
                + 1;
            let created = existing
                .get("created_at_ms")
                .and_then(|v| v.as_i64())
                .unwrap_or(now);
            by_slug.insert(
                slug.clone(),
                json!({
                    "slug": slug,
                    "label": new_label,
                    "source": new_src,
                    "weight": new_w,
                    "pinned": pinned.unwrap_or(old_pinned),
                    "muted": muted.unwrap_or(old_muted),
                    "signal_count": sig_count,
                    "created_at_ms": created,
                    "updated_at_ms": now,
                }),
            );
        } else {
            let init_w = ((if weight_delta > 0.0 {
                weight_delta
            } else {
                0.5
            })
            .clamp(0.25, 20.0)
                * 1000.0)
                .round()
                / 1000.0;
            by_slug.insert(
                slug.clone(),
                json!({
                    "slug": slug,
                    "label": label,
                    "source": source,
                    "weight": init_w,
                    "pinned": pinned.unwrap_or(false),
                    "muted": muted.unwrap_or(false),
                    "signal_count": 1,
                    "created_at_ms": now,
                    "updated_at_ms": now,
                }),
            );
        }
    }

    let mut items: Vec<Value> = by_slug.into_values().collect();
    items.sort_by(|a, b| {
        let key = |it: &Value| {
            let not_muted = if it.get("muted").and_then(|v| v.as_bool()).unwrap_or(false) {
                0u8
            } else {
                1u8
            };
            let is_pinned = if it.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false) {
                1u8
            } else {
                0u8
            };
            let is_explicit =
                if it.get("source").and_then(|v| v.as_str()).unwrap_or("") == "explicit" {
                    1u8
                } else {
                    0u8
                };
            let eff_w = effective_interest_weight(it, now);
            let upd = it
                .get("updated_at_ms")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            (not_muted, is_pinned, is_explicit, eff_w, upd)
        };
        let ka = key(a);
        let kb = key(b);
        kb.0.cmp(&ka.0)
            .then_with(|| kb.1.cmp(&ka.1))
            .then_with(|| kb.2.cmp(&ka.2))
            .then_with(|| kb.3.partial_cmp(&ka.3).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| kb.4.cmp(&ka.4))
    });

    if items.len() > MAX_USER_INTERESTS {
        let mut protected = Vec::new();
        let mut passive = Vec::new();
        for it in items {
            let keep = it.get("pinned").and_then(|v| v.as_bool()).unwrap_or(false)
                || it.get("muted").and_then(|v| v.as_bool()).unwrap_or(false)
                || it.get("source").and_then(|v| v.as_str()).unwrap_or("") == "explicit";
            if keep {
                protected.push(it);
            } else {
                passive.push(it);
            }
        }
        let slots = MAX_USER_INTERESTS.saturating_sub(protected.len());
        protected.truncate(MAX_USER_INTERESTS);
        passive.truncate(slots);
        protected.extend(passive);
        items = protected;
    }

    let mut out = profile.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("interests".into(), Value::Array(items));
        obj.insert("updated_at_ms".into(), json!(now));
    }
    out
}

pub fn update_interest_in_profile(
    profile: &Value,
    slug: &str,
    pinned: Option<bool>,
    muted: Option<bool>,
) -> Value {
    let norm_slug = normalize_topic_slug(slug);
    let now = now_ms();
    let mut new_items = Vec::new();
    if let Some(arr) = profile.get("interests").and_then(|v| v.as_array()) {
        for item in arr {
            let mut copy = item.clone();
            if copy.get("slug").and_then(|v| v.as_str()) == Some(norm_slug.as_str())
                && let Some(obj) = copy.as_object_mut()
            {
                if let Some(p) = pinned {
                    obj.insert("pinned".into(), json!(p));
                }
                if let Some(m) = muted {
                    obj.insert("muted".into(), json!(m));
                }
                obj.insert("updated_at_ms".into(), json!(now));
            }
            new_items.push(copy);
        }
    }
    let mut out = profile.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("interests".into(), Value::Array(new_items));
        obj.insert("updated_at_ms".into(), json!(now));
    }
    out
}

pub fn remove_interest_from_profile(profile: &Value, slug: &str) -> Value {
    let norm_slug = normalize_topic_slug(slug);
    let now = now_ms();
    let remaining: Vec<Value> = profile
        .get("interests")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|it| it.get("slug").and_then(|v| v.as_str()) != Some(norm_slug.as_str()))
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    let mut out = profile.clone();
    if let Some(obj) = out.as_object_mut() {
        obj.insert("interests".into(), Value::Array(remaining));
        obj.insert("updated_at_ms".into(), json!(now));
    }
    out
}

pub fn apply_fact_feedback(profile: &Value, fact: &Value, action: &str) -> Value {
    let fid = fact
        .get("fact_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let read_list = |k: &str| -> Vec<String> {
        profile
            .get(k)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default()
    };
    let mut saved = read_list("saved_fact_ids");
    let mut liked = read_list("liked_fact_ids");
    let mut dismissed = read_list("dismissed_fact_ids");
    let mut saved_versions: serde_json::Map<String, Value> = profile
        .get("saved_fact_versions")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let fact_ch_ver = fact
        .get("challenge_version")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let mut topic_delta = 0.0_f64;

    match action {
        "save" => {
            if !saved.contains(&fid) {
                saved.insert(0, fid.clone());
            }
            saved_versions.insert(fid.clone(), json!(fact_ch_ver));
            dismissed.retain(|x| x != &fid);
            topic_delta = 0.65;
        }
        "unsave" => {
            saved.retain(|x| x != &fid);
            if !liked.contains(&fid) {
                saved_versions.remove(&fid);
            }
        }
        "like" => {
            if !liked.contains(&fid) {
                liked.insert(0, fid.clone());
            }
            saved_versions.insert(fid.clone(), json!(fact_ch_ver));
            dismissed.retain(|x| x != &fid);
            topic_delta = 0.55;
        }
        "unlike" => {
            liked.retain(|x| x != &fid);
            if !saved.contains(&fid) {
                saved_versions.remove(&fid);
            }
        }
        "dismiss" => {
            if !dismissed.contains(&fid) {
                dismissed.insert(0, fid.clone());
            }
            liked.retain(|x| x != &fid);
            topic_delta = -0.35;
        }
        _ => {}
    }

    saved.truncate(MAX_FEEDBACK_IDS);
    liked.truncate(MAX_FEEDBACK_IDS);
    dismissed.truncate(MAX_FEEDBACK_IDS);
    let kept_ids: HashSet<&String> = saved.iter().chain(liked.iter()).collect();
    saved_versions.retain(|k, _| kept_ids.contains(k));

    let mut updated = profile.clone();
    if let Some(obj) = updated.as_object_mut() {
        obj.insert("saved_fact_ids".into(), json!(saved));
        obj.insert("saved_fact_versions".into(), Value::Object(saved_versions));
        obj.insert("liked_fact_ids".into(), json!(liked));
        obj.insert("dismissed_fact_ids".into(), json!(dismissed));
        obj.insert("updated_at_ms".into(), json!(now_ms()));
    }

    let fact_topics: Vec<String> = fact
        .get("topics")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .take(4)
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();

    if topic_delta != 0.0 && !fact_topics.is_empty() {
        updated = apply_topic_signals(&updated, &fact_topics, "feedback", topic_delta, None, None);
    }
    updated
}

// ---------------------------------------------------------------------------
// SWR Feed Snapshot Cache
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct FeedSnapshot {
    pub paper_ids: Arc<Vec<String>>,
    pub facts: Arc<Vec<Value>>,
    pub fetched_at_ms: i64,
}

struct FeedCacheInner {
    version: u64,
    expires_at: Option<Instant>,
    stale_until: Option<Instant>,
    snapshot: Option<FeedSnapshot>,
    refreshing: bool,
}

pub struct FeedSnapshotCache {
    ttl: Duration,
    stale_ttl: Duration,
    inner: Arc<RwLock<FeedCacheInner>>,
    refresh_lock: Arc<Mutex<()>>,
}

impl FeedSnapshotCache {
    pub fn new(ttl_seconds: f64) -> Self {
        let clamped = ttl_seconds.max(0.0);
        let stale = if clamped > 0.0 {
            (clamped * 5.0).max(300.0)
        } else {
            0.0
        };
        Self {
            ttl: Duration::from_secs_f64(clamped),
            stale_ttl: Duration::from_secs_f64(stale),
            inner: Arc::new(RwLock::new(FeedCacheInner {
                version: 0,
                expires_at: None,
                stale_until: None,
                snapshot: None,
                refreshing: false,
            })),
            refresh_lock: Arc::new(Mutex::new(())),
        }
    }

    pub async fn invalidate(&self) {
        let mut g = self.inner.write().await;
        g.version = g.version.wrapping_add(1);
        g.expires_at = None;
        g.stale_until = None;
        g.snapshot = None;
    }

    pub async fn find_in_snapshot(&self, fact_id: &str) -> Option<Value> {
        let target = fact_id.trim();
        if target.is_empty() || self.ttl.is_zero() {
            return None;
        }
        let g = self.inner.read().await;
        if let Some(snap) = &g.snapshot
            && g.expires_at.map(|e| Instant::now() < e).unwrap_or(false)
        {
            return snap
                .facts
                .iter()
                .find(|f| f.get("fact_id").and_then(|v| v.as_str()) == Some(target))
                .cloned();
        }
        None
    }

    pub async fn get_or_refresh(
        &self,
        agent_storage: &Arc<AgentStorageClient>,
        sessions: &Arc<SessionsClient>,
        force_refresh: bool,
    ) -> ApiResult<FeedSnapshot> {
        let now = Instant::now();
        if !force_refresh && !self.ttl.is_zero() {
            let should_bg_refresh;
            {
                let g = self.inner.read().await;
                if let Some(snap) = &g.snapshot {
                    if g.expires_at.map(|e| now < e).unwrap_or(false) {
                        return Ok(snap.clone());
                    }
                    if g.stale_until.map(|s| now < s).unwrap_or(false) {
                        should_bg_refresh = !g.refreshing;
                        let cloned = snap.clone();
                        drop(g);
                        if should_bg_refresh {
                            self.spawn_bg_refresh(Arc::clone(agent_storage), Arc::clone(sessions))
                                .await;
                        }
                        return Ok(cloned);
                    }
                }
            }
        }

        let _guard = self.refresh_lock.lock().await;
        if !force_refresh && !self.ttl.is_zero() {
            let g = self.inner.read().await;
            if let Some(snap) = &g.snapshot
                && g.expires_at.map(|e| Instant::now() < e).unwrap_or(false)
            {
                return Ok(snap.clone());
            }
        }
        self.refresh_locked(agent_storage, sessions).await
    }

    async fn spawn_bg_refresh(
        &self,
        agent_storage: Arc<AgentStorageClient>,
        sessions: Arc<SessionsClient>,
    ) {
        {
            let mut g = self.inner.write().await;
            if g.refreshing {
                return;
            }
            g.refreshing = true;
        }
        let inner = Arc::clone(&self.inner);
        let refresh_lock = Arc::clone(&self.refresh_lock);
        let ttl = self.ttl;
        let stale_ttl = self.stale_ttl;
        tokio::spawn(async move {
            let _guard = refresh_lock.lock().await;
            let version = inner.read().await.version;
            if let Ok((paper_ids, facts)) =
                tokio::try_join!(agent_storage.list_paper_ids(), sessions.list_all_facts())
            {
                let snap = FeedSnapshot {
                    paper_ids: Arc::new(paper_ids),
                    facts: Arc::new(facts.into_iter().map(ensure_fact_defaults).collect()),
                    fetched_at_ms: now_ms(),
                };
                let mut g = inner.write().await;
                if g.version == version && !ttl.is_zero() {
                    let now = Instant::now();
                    g.snapshot = Some(snap);
                    g.expires_at = Some(now + ttl);
                    g.stale_until = Some(now + stale_ttl);
                }
            }
            let mut g = inner.write().await;
            g.refreshing = false;
        });
    }

    async fn refresh_locked(
        &self,
        agent_storage: &AgentStorageClient,
        sessions: &SessionsClient,
    ) -> ApiResult<FeedSnapshot> {
        let version = self.inner.read().await.version;
        let (paper_ids, raw_facts) =
            tokio::try_join!(agent_storage.list_paper_ids(), sessions.list_all_facts())?;
        let snap = FeedSnapshot {
            paper_ids: Arc::new(paper_ids),
            facts: Arc::new(raw_facts.into_iter().map(ensure_fact_defaults).collect()),
            fetched_at_ms: now_ms(),
        };
        if !self.ttl.is_zero() {
            let mut g = self.inner.write().await;
            if g.version == version {
                let now = Instant::now();
                g.snapshot = Some(snap.clone());
                g.expires_at = Some(now + self.ttl);
                g.stale_until = Some(now + self.stale_ttl);
            }
        }
        Ok(snap)
    }
}

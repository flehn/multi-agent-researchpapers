use std::sync::Arc;

use aws_config::BehaviorVersion;
use aws_sdk_bedrockagentcore::Client as AgentCoreSdkClient;
use aws_sdk_dynamodb::Client as DdbClient;
use aws_sdk_s3::Client as S3Client;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::RwLock;
use tower::ServiceExt;

use paper_qa_bff::agent_loop::{build_trace_agent_loops, describe_tool_lineage};
use paper_qa_bff::agentcore::normalize_runtime_session_id;
use paper_qa_bff::auth::{
    CognitoJwtVerifier, SlidingWindowRateLimiter, extract_client_ip, verify_origin_secret,
};
use paper_qa_bff::config::{
    BffConfig, SecretResolver, canonicalize_model_id, normalize_selectable_model_id,
    sanitize_url_for_config,
};
use paper_qa_bff::ddb_storage::{
    AdminService, AgentStorageClient, SessionsClient, default_interest_profile,
    recompute_batch_job_summary, sanitize_paper_for_user, split_agent_storage_key,
};
use paper_qa_bff::feed::{
    FeedCategory, RankFeedOptions, apply_fact_feedback, apply_topic_signals,
    compute_available_domains, decode_feed_cursor, encode_feed_cursor, normalize_domains,
    normalize_topic_slug, prettify_topic_label, rank_feed_facts,
};
use paper_qa_bff::qdrant::encode_sparse_vector;
use paper_qa_bff::reading_list::{
    extract_reading_list_candidates, is_reading_list_document, normalize_arxiv_id, normalize_doi,
};
use paper_qa_bff::routes::{AppState, build_router};

#[test]
fn qdrant_sparse_vector_matches_python_bit_for_bit() {
    let cases: &[(&str, &[u32], &[f64])] = &[
        (
            "Attention Is All You Need",
            &[56969, 176069, 201951],
            &[1.0, 1.0, 1.0],
        ),
        (
            "meta-analysis of GLP-1 receptor agonists & post-meal glucose AUC (2024)",
            &[
                48171, 52125, 361444, 370605, 393214, 427720, 494807, 593576, 626328, 805930,
                824572, 844888, 852131, 896604,
            ],
            &[
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            ],
        ),
        (
            "arXiv:2401.12345 multi-agent RAG retrieval_v2.1 transformer transformer",
            &[
                67801, 143190, 197878, 301017, 362855, 464894, 796493, 796531, 824572, 832157,
                950631, 969977, 1046587,
            ],
            &[
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.69315, 1.0,
            ],
        ),
        ("the and of to in a", &[], &[]),
    ];

    for (text, exp_indices, exp_values) in cases {
        let got = encode_sparse_vector(text);
        assert_eq!(got.indices, *exp_indices, "indices mismatch for: {text}");
        assert_eq!(got.values, *exp_values, "values mismatch for: {text}");
    }
}

#[test]
fn agent_storage_key_split_matches_strands_ddb_storage() {
    let (pk, sk, full) = split_agent_storage_key("papers/catalog", "meta/p-123.json").unwrap();
    assert_eq!(pk, "papers/catalog");
    assert_eq!(sk, "meta/p-123.json");
    assert_eq!(full, "papers/catalog/meta/p-123.json");

    let (pk2, sk2, full2) =
        split_agent_storage_key("papers/rag_evals", "searches/001.json").unwrap();
    assert_eq!(pk2, "papers/rag_evals");
    assert_eq!(sk2, "searches/001.json");
    assert_eq!(full2, "papers/rag_evals/searches/001.json");
}

#[test]
fn runtime_session_id_is_within_bedrock_bounds() {
    let empty = normalize_runtime_session_id(None);
    assert!(empty.len() >= 33 && empty.len() <= 256);

    let short = normalize_runtime_session_id(Some("chat-1"));
    assert!(short.starts_with("chat-1-"));
    assert!(short.len() >= 33 && short.len() <= 256);

    let long = "x".repeat(300);
    let capped = normalize_runtime_session_id(Some(&long));
    assert_eq!(capped.len(), 256);
}

#[test]
fn client_ip_and_origin_secret_and_models() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-forwarded-for",
        HeaderValue::from_static("1.2.3.4, 10.0.0.1, 10.0.0.2"),
    );
    assert_eq!(extract_client_ip(&headers, 0), "unknown");
    assert_eq!(extract_client_ip(&headers, 1), "10.0.0.2");
    assert_eq!(extract_client_ip(&headers, 2), "10.0.0.1");
    assert_eq!(extract_client_ip(&headers, 3), "1.2.3.4");

    headers.insert("x-origin-verify", HeaderValue::from_static("s3cr3t"));
    assert!(verify_origin_secret(&headers, "s3cr3t").is_ok());
    assert!(verify_origin_secret(&headers, "wrong").is_err());

    assert_eq!(
        canonicalize_model_id(Some("meta/muse-ember-1.1:free")),
        "meta/muse-ember-1.1"
    );
    assert_eq!(
        normalize_selectable_model_id(Some("gemini-4-neon")).unwrap(),
        Some("gemini-4-neon".into())
    );
    assert!(normalize_selectable_model_id(Some("invalid/model")).is_err());
    assert_eq!(
        sanitize_url_for_config("https://user:pass@qdrant.example.com:6333/path?k=v"),
        "https://qdrant.example.com:6333/path"
    );

    assert_eq!(
        paper_qa_bff::config::parse_secret_string(
            r#"{"OPENROUTER_API_KEY": "sk-or-test-123"}"#,
            &["openrouter_api_key", "api_key"],
        ),
        Some("sk-or-test-123".into())
    );
    assert_eq!(
        paper_qa_bff::config::parse_secret_string(
            r#"{"CUSTOM_SECRET_FIELD": "sk-single-456"}"#,
            &["openrouter_api_key", "api_key"],
        ),
        Some("sk-single-456".into())
    );
    assert_eq!(
        paper_qa_bff::config::parse_secret_string("PLACEHOLDER_SET_IN_SECRETS_MANAGER", &["api_key"]),
        None
    );
}

#[test]
fn reading_list_extraction_and_normalization() {
    assert_eq!(normalize_doi("https://doi.org/10.1038/s41586-020-2649-2."), "10.1038/s41586-020-2649-2");
    assert_eq!(normalize_arxiv_id("https://arxiv.org/abs/2401.12345v2"), "2401.12345");

    let doc = "# Reading List\n\
        - [Attention Is All You Need](https://arxiv.org/abs/1706.03762)\n\
        - [AlphaFold](https://doi.org/10.1038/s41586-021-03819-2)\n\
        - https://youtube.com/watch?v=dQw4w9WgXcQ\n";
    let (is_list, res) = is_reading_list_document(doc, "reading.md", Some("text/markdown"));
    assert!(is_list);
    assert_eq!(res.candidates.len(), 2);
    assert_eq!(res.skipped_non_paper_count, 1);
    assert_eq!(res.candidates[0].arxiv_id, "1706.03762");
    assert_eq!(res.candidates[1].doi, "10.1038/s41586-021-03819-2");

    let res2 = extract_reading_list_candidates(doc, 1);
    assert_eq!(res2.candidates.len(), 1);
    assert_eq!(res2.truncated_count, 1);
}

#[test]
fn feed_cursor_chronology_categories_and_feedback() {
    let cur = encode_feed_cursor(40);
    assert_eq!(decode_feed_cursor(Some(&cur)).unwrap(), 40);
    assert_eq!(decode_feed_cursor(Some("15")).unwrap(), 15);
    assert!(decode_feed_cursor(Some("not-valid-base64!!!")).is_err());

    assert_eq!(normalize_topic_slug("Large Language Models (LLMs)"), "large-language-models-llms");
    assert_eq!(prettify_topic_label("llm_rag-evals"), "LLM RAG Evals");
    assert_eq!(
        normalize_domains(&["AI & Robotics".into(), "Neuroscience".into()], None),
        vec!["ai".to_string(), "neuroscience".to_string()]
    );
    assert_eq!(normalize_domains(&[], Some("nutrition")), vec!["nutrition".to_string()]);
    assert_eq!(normalize_domains(&[], Some("editorial")), vec!["other".to_string()]);

    let now = 1_750_000_000_000i64;
    let facts = vec![
        json!({
            "fact_id": "f1",
            "paper_id": "p1",
            "paper_title": "Protein Timing Trial",
            "claim_text": "Protein before carbs reduces post-meal glucose spikes.",
            "study_design": "causal_experiment",
            "evidence_rating": 5,
            "verification_status": "verified",
            "verification_probability": 0.95,
            "topics": ["Nutrition", "Glucose"],
            "domains": ["nutrition"],
            "visual_theme": "nutrition",
            "created_at_ms": now,
        }),
        json!({
            "fact_id": "f2",
            "paper_id": "p1",
            "paper_title": "Protein Timing Trial",
            "claim_text": "Fiber slows gastric emptying.",
            "study_design": "causal_experiment",
            "evidence_rating": 4,
            "verification_status": "verified",
            "verification_probability": 0.9,
            "topics": ["Nutrition"],
            "domains": ["nutrition"],
            "visual_theme": "nutrition",
            "created_at_ms": now - 1000,
        }),
        json!({
            "fact_id": "f3",
            "paper_id": "p2",
            "paper_title": "Transformer Scaling",
            "claim_text": "Sparse attention reduces memory usage.",
            "study_design": "benchmark_simulation",
            "evidence_rating": 4,
            "verification_status": "verified",
            "verification_probability": 0.92,
            "topics": ["AI", "Transformers"],
            "domains": ["ai"],
            "visual_theme": "ai",
            "created_at_ms": now - 2000,
        }),
    ];

    let avail = compute_available_domains(&facts, false, false);
    assert_eq!(avail.len(), 2);
    assert_eq!(avail[0].slug, "nutrition");
    assert_eq!(avail[0].count, 2);
    assert_eq!(avail[1].slug, "ai");
    assert_eq!(avail[1].count, 1);

    let mut prof = default_interest_profile();
    prof = apply_topic_signals(&prof, &["Nutrition".into()], "explicit", 2.0, Some(true), Some(false));
    let mut opts = RankFeedOptions {
        domain: None,
        category: None,
        topic_filter: None,
        query: None,
        saved_only: false,
        include_unverified: false,
        include_superseded: false,
        one_per_paper: false,
        limit: 10,
        now_ms: now,
    };
    let ranked = rank_feed_facts(&facts, &prof, &opts);
    // Two newer findings from the same paper must stay together.
    assert_eq!(ranked.len(), 3);
    assert_eq!(ranked[0]["fact_id"], "f1");
    assert_eq!(ranked[1]["fact_id"], "f2");
    assert_eq!(ranked[2]["fact_id"], "f3");
    assert_eq!(ranked[0]["category"], "health");
    assert_eq!(ranked[2]["category"], "ai");

    // Publication year comes first, then the date added. Unknown years go last.
    let mut dated = facts.clone();
    dated[0]["citation_short"] = json!("LEE ET AL., NEURIPS 2024, 2019");
    dated[1]["supporting_citations"] = json!(["KIM ET AL., 2015", "PARK ET AL., CELL, 2023"]);
    let order: Vec<_> = rank_feed_facts(&dated, &prof, &opts)
        .iter()
        .map(|f| (f["fact_id"].as_str().unwrap().to_string(), f["published_year"].clone()))
        .collect();
    let expected = [("f2", 2023), ("f1", 2019), ("f3", 0)];
    assert_eq!(order, expected.map(|(id, year)| (id.to_string(), json!(year))));
    // A venue in the future counts as this year, so the date added decides.
    dated[2]["citation_short"] = json!("VARDI ET AL., ICLR, 2099");
    dated[1]["supporting_citations"] = json!(["PARK ET AL., 2098"]);
    let capped = rank_feed_facts(&dated, &prof, &opts);
    assert_eq!(capped[0]["fact_id"], "f2");
    assert_eq!(capped[0]["published_year"], capped[1]["published_year"]);

    // The feed shows the best fact of each paper and says how many more there are.
    opts.one_per_paper = true;
    let mut rated = facts.clone();
    rated[0]["evidence_rating"] = json!(1);
    let grouped: Vec<_> = rank_feed_facts(&rated, &prof, &opts)
        .iter()
        .map(|f| (f["fact_id"].clone(), f["related_count"].clone()))
        .collect();
    assert_eq!(grouped, [(json!("f2"), json!(1)), (json!("f3"), json!(0))]);
    opts.one_per_paper = false;

    opts.limit = 1;
    opts.category = Some(FeedCategory::Ai);
    assert_eq!(rank_feed_facts(&facts, &prof, &opts)[0]["fact_id"], "f3");

    let mut mixed = facts.clone();
    mixed[0]["domains"] = json!(["medicine"]);
    mixed[0]["visual_theme"] = json!("medicine");
    mixed[1]["domains"] = json!(["psychology"]);
    mixed[1]["visual_theme"] = json!("psychology");
    mixed[2]["created_at_ms"] = json!(now);
    mixed[2]["domains"] = json!(["neuroscience"]);
    mixed[2]["visual_theme"] = json!("neuroscience");
    opts.category = None;
    // The pinned health interest cannot override the ID tie-breaker.
    assert_eq!(rank_feed_facts(&mixed, &prof, &opts)[0]["fact_id"], "f3");
    opts.category = Some(FeedCategory::Neuroscience);
    assert_eq!(rank_feed_facts(&mixed, &prof, &opts)[0]["category"], "neuroscience");
    opts.category = Some(FeedCategory::Health);
    opts.limit = 10;
    assert_eq!(rank_feed_facts(&mixed, &prof, &opts).len(), 2);
    mixed[2]["domains"] = json!(["physics"]);
    mixed[2]["visual_theme"] = json!("physics");
    opts.category = Some(FeedCategory::Others);
    assert_eq!(rank_feed_facts(&mixed, &prof, &opts)[0]["category"], "others");

    // Multi-label LLM-assigned domains match both domains without read-time regex overrides.
    let multi_label = vec![json!({
        "fact_id": "vla-neuro-bridge",
        "paper_id": "p-bridge-1",
        "paper_title": "Decoding fMRI Brain Scans with Multimodal Language Models",
        "claim_text": "Multimodal LLMs decoded visual concepts from cortical fMRI recordings.",
        "topics": ["LLMs", "fMRI"],
        "domains": ["ai", "neuroscience"],
        "verification_status": "verified",
        "created_at_ms": now,
    })];
    opts.category = None;
    opts.domain = Some("ai");
    assert_eq!(rank_feed_facts(&multi_label, &prof, &opts).len(), 1);
    opts.domain = Some("neuroscience");
    assert_eq!(rank_feed_facts(&multi_label, &prof, &opts).len(), 1);
    opts.domain = Some("medicine");
    assert!(rank_feed_facts(&multi_label, &prof, &opts).is_empty());

    let prof_after = apply_fact_feedback(&prof, &facts[0], "save");
    assert_eq!(prof_after["saved_fact_ids"], json!(["f1"]));
}

#[test]
fn sanitize_paper_and_batch_job_summary_and_agent_loop() {
    let paper = json!({
        "paper_id": "p1",
        "title": "Demo",
        "added_by_user_ids": ["u1", "u2"],
        "reference_parent_by_user": {"u2": "seed"},
    });
    let other = sanitize_paper_for_user(paper.clone(), "u1");
    assert!(other.get("reference_parent_by_user").is_none());
    let san = sanitize_paper_for_user(paper, "u2");
    assert!(san.get("reference_parent_by_user").is_none());
    assert_eq!(san["added_by_me"], json!(true));
    assert_eq!(san["added_by_user_ids"], json!([]));

    let mut job = json!({
        "job_id": "j1",
        "seed_paper_title": "Seed Title",
        "created_at_ms": 100,
        "updated_at_ms": 200,
        "items": [
            {"status": "saved"},
            {"status": "duplicate"},
            {"status": "queued"},
        ],
    });
    recompute_batch_job_summary(&mut job);
    assert_eq!(job["total_items"], json!(3));
    assert_eq!(job["saved_count"], json!(1));
    assert_eq!(job["duplicate_count"], json!(1));
    assert_eq!(job["queued_count"], json!(1));
    assert_eq!(job["seed_title"], json!("Seed Title"));
    assert_eq!(job["status"], json!("running"));

    let lineage = describe_tool_lineage("search_papers", None);
    assert_eq!(lineage.execution_category, "search_and_rerank");

    let trace = json!({
        "trace_id": "t-1",
        "action": "ask",
        "status": "ok",
        "started_at_ms": 1000,
        "duration_ms": 500,
        "primary_agent": "paper_agent",
        "events": [
            {"event_name": "InvokeModelStage.Start", "agent_name": "paper_agent", "timestamp_ms": 10.0, "details": {"tokens_used": 1200, "context_window_limit": 100000}},
            {"event_name": "BeforeToolCallEvent", "agent_name": "paper_agent", "timestamp_ms": 50.0, "details": {"tool_name": "search_papers", "tool_use_id": "tu1"}},
            {"event_name": "AfterToolCallEvent", "agent_name": "paper_agent", "timestamp_ms": 120.0, "details": {"tool_name": "search_papers", "tool_use_id": "tu1", "status": "success"}},
            {"event_name": "InvokeModelStage.End", "agent_name": "paper_agent", "timestamp_ms": 200.0, "details": {"duration_ms": 190.0}}
        ]
    });
    let loops = build_trace_agent_loops(&trace);
    assert_eq!(loops.primary_agent, "paper_agent");
    assert_eq!(loops.agents.len(), 1);
    assert_eq!(loops.agents[0].iterations.len(), 1);
    assert_eq!(loops.agents[0].total_tool_calls, 1);
}

async fn make_test_state(
    require_auth: bool,
    origin_secret: &str,
    admin_user_ids: Vec<String>,
    rate_limit: usize,
) -> AppState {
    let mut cfg = BffConfig::from_env();
    cfg.require_auth = require_auth;
    cfg.cognito_user_pool_id = String::new();
    cfg.environment = "test".into();
    cfg.allow_insecure_dev_auth = true;
    cfg.cognito_client_id = String::new();
    cfg.origin_verify_secret = origin_secret.to_string();
    cfg.admin_user_ids = admin_user_ids;
    cfg.admin_emails = Vec::new();
    cfg.agent_storage_table_name = String::new();
    cfg.sessions_table_name = String::new();
    cfg.papers_s3_bucket = String::new();
    cfg.search_engine_url = String::new();
    cfg.ingestion_queue_url = String::new();
    cfg.unauth_rate_limit_per_min = rate_limit;
    cfg.bff_compute_mode = "lambda".to_string();

    let cfg = Arc::new(cfg);
    let aws_cfg = aws_config::defaults(BehaviorVersion::latest())
        .region(aws_config::Region::new("us-east-1"))
        .load()
        .await;
    let ddb = DdbClient::new(&aws_cfg);
    let s3 = S3Client::new(&aws_cfg);
    let http = reqwest::Client::new();
    let sessions = Arc::new(SessionsClient::new(ddb.clone(), &cfg));
    let agent_storage = Arc::new(AgentStorageClient::new(ddb, s3, &cfg));
    let admins = Arc::new(AdminService::new((*sessions).clone(), None, &cfg));
    let verifier = Arc::new(CognitoJwtVerifier::new(&cfg, http.clone()));
    let qdrant = Arc::new(paper_qa_bff::qdrant::QdrantHybridClient::new(
        &cfg,
        http,
        SecretResolver::new(None),
    ));
    let agentcore = Arc::new(paper_qa_bff::agentcore::AgentCoreProxy::new(
        AgentCoreSdkClient::new(&aws_cfg),
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/test".into(),
        20.0,
    ));

    AppState {
        cfg: Arc::clone(&cfg),
        verifier,
        rate_limiter: Arc::new(SlidingWindowRateLimiter::new(rate_limit)),
        agentcore,
        agent_storage,
        sessions,
        admins,
        qdrant,
        sqs: None,
        logs: None,
        feed_cache: Arc::new(paper_qa_bff::feed::FeedSnapshotCache::new(0.0)),
        spa_html_cache: Arc::new(paper_qa_bff::fact_share::SpaHtmlCache::new()),
        agents_cache: Arc::new(RwLock::new(None)),
    }
}

#[tokio::test]
async fn router_ping_auth_stealth_admin_and_rate_limit_401_feedback() {
    // 1. Ping & origin secret & stealth admin 404 vs admin 200
    let state = make_test_state(true, "edge-secret", vec!["admin-user".into()], 100).await;
    let app = build_router(state);

    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/ping").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["status"], "Healthy");

    // Wrong origin secret -> 403
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/config")
                .header("x-origin-verify", "bad")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);

    // Valid origin secret, missing Bearer -> 401
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/config")
                .header("x-origin-verify", "edge-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // Dev fallback (no Cognito pool) with non-admin user -> stealth 404 on admin routes & no capabilities in /account/me
    let state_non_admin = make_test_state(true, "", vec!["real-admin".into()], 100).await;
    let app_na = build_router(state_non_admin);

    // Create unsigned JWT with sub="regular-user" (accepted when cognito_user_pool_id is empty)
    let hdr = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        r#"{"alg":"none"}"#,
    );
    let pay_user = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        r#"{"sub":"regular-user","email":"user@example.com"}"#,
    );
    let user_tok = format!("Bearer {hdr}.{pay_user}.sig");

    for path in [
        "/api/config",
        "/config",
        "/api/observability/config",
        "/api/admin/users",
        "/api/admin/queues",
        "/api/traces",
        "/api/rag-evals/overview",
    ] {
        let resp = app_na
            .clone()
            .oneshot(
                Request::builder()
                    .uri(path)
                    .header("authorization", &user_tok)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::NOT_FOUND,
            "non-admin must receive stealth 404 on {path}"
        );
    }

    let me_user = app_na
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/account/me")
                .header("authorization", &user_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(me_user.status(), StatusCode::OK);
    let me_body: Value =
        serde_json::from_slice(&me_user.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(me_body["user_id"], "regular-user");
    assert!(me_body.get("capabilities").is_none());

    // Admin user gets capabilities + 200 on /api/config with bff_runtime="rust"
    let pay_admin = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        r#"{"sub":"real-admin","email":"admin@example.com"}"#,
    );
    let admin_tok = format!("Bearer {hdr}.{pay_admin}.sig");

    let me_admin = app_na
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/account/me")
                .header("authorization", &admin_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(me_admin.status(), StatusCode::OK);
    let me_admin_body: Value =
        serde_json::from_slice(&me_admin.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(me_admin_body["capabilities"], json!(["admin_console"]));

    // Overwriting a paper's facts: hidden from non-admins, open to admins (who then learn that
    // this test environment has no queue).
    let post = |path: &'static str, token: String, body: &'static str| {
        app_na.clone().oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("authorization", token)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap(),
        )
    };
    let reextract = "/api/admin/papers/p-1/reextract-facts";
    let resp = post(reextract, user_tok.clone(), "").await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let resp = post("/api/feed/backfill", user_tok.clone(), r#"{"force":true}"#)
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    // Adding a paper's references is hidden from non-admins, too.
    let resp = post("/api/papers/p-1/crawl-references", user_tok.clone(), "{}")
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["detail"], "Not found.");
    let resp = post(reextract, admin_tok.clone(), "").await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    let merge = "/api/admin/papers/p-1/merge/p-2";
    let resp = post(merge, user_tok.clone(), "").await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let resp = post(merge, admin_tok.clone(), "").await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);

    let cfg_resp = app_na
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/config")
                .header("authorization", &admin_tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cfg_resp.status(), StatusCode::OK);
    let cfg_body: Value =
        serde_json::from_slice(&cfg_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(cfg_body["auth_and_edge"]["bff_runtime"], "rust");
    assert_eq!(cfg_body["auth_and_edge"]["bff_compute_mode"], "lambda");

    // 2. Rate limiter 401 feedback: 2 forged Bearer requests allowed (return 401), 3rd returns 429
    let rl_state = make_test_state(true, "", vec![], 2).await;
    let rl_app = build_router(rl_state);
    for expected in [StatusCode::UNAUTHORIZED, StatusCode::UNAUTHORIZED, StatusCode::TOO_MANY_REQUESTS] {
        let resp = rl_app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/api/papers")
                    .header("x-forwarded-for", "203.0.113.5")
                    .header("authorization", "Bearer ")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), expected);
    }
}

#[tokio::test]
async fn fact_share_sanitizes_studies_injects_og_html_and_renders_png() {
    use paper_qa_bff::fact_share::{
        collect_study_refs, render_fact_og_png, render_fact_share_html, resolve_public_origin,
        sanitize_public_study,
    };

    // 1. Public study sanitization strips internal/uploader fields
    let meta = json!({
        "paper_id": "p-1",
        "title": "High-Protein Breakfast Trial",
        "doi": "10.1000/test.1",
        "source_url": "https://example.org/paper.pdf",
        "page_count": 12,
        "added_by_user_ids": ["secret-user-123"],
        "raw_storage_key": "s3://private/raw/p-1.pdf",
        "analysis": {
            "authors": ["A. Smith", "B. Doe"],
            "journal": "Journal of Nutrition",
            "publication_year": 2025,
            "summary": "Randomized crossover trial of 40g vs 15g protein.",
            "study_type": "Randomized Controlled Trial",
            "sample_size": "n=120 adults",
            "key_findings": ["Reduced post-meal glucose AUC by 22%"],
            "limitations": ["8-week duration"],
            "topics": ["Nutrition", "Glucose"]
        }
    });
    let pub_study = sanitize_public_study(&meta, "primary", &[3, 4]);
    assert_eq!(pub_study["paper_id"], "p-1");
    assert_eq!(pub_study["role"], "primary");
    assert_eq!(pub_study["citation_pages"], json!([3, 4]));
    assert!(pub_study.get("added_by_user_ids").is_none());
    assert!(pub_study.get("raw_storage_key").is_none());

    // 2. Study reference deduplication preserves primary -> supporting -> contradicting order
    let fact = json!({
        "fact_id": "fact-abc",
        "paper_id": "p-1",
        "paper_title": "High-Protein Breakfast Trial",
        "claim_text": "Eating 35g of protein at breakfast lowers midday glucose spikes by 22% <script>alert(1)</script>",
        "plain_description": "Adults eating a higher-protein breakfast had steadier afternoon blood sugar.",
        "study_design": "causal_experiment",
        "study_design_label": "Randomized Trial",
        "evidence_rating": 5,
        "sample_size": "n=120 adults",
        "citation_pages": [3],
        "supporting_paper_ids": ["p-1", "p-2"],
        "contradicting_paper_ids": ["p-3"],
        "challenge_status": "nuanced",
        "challenges": [
            {"challenge_id": "c-1", "paper_id": "p-4", "title": "Counter study"}
        ]
    });
    let refs = collect_study_refs(&fact);
    let ids: Vec<(&str, &str)> = refs.iter().map(|(id, role, _)| (id.as_str(), *role)).collect();
    assert_eq!(
        ids,
        vec![
            ("p-1", "primary"),
            ("p-2", "supporting"),
            ("p-3", "contradicting"),
            ("p-4", "contradicting"),
        ]
    );

    // 3. Public origin resolution prefers X-Forwarded-Host (CloudFront) over Host
    let mut hdrs = HeaderMap::new();
    hdrs.insert("host", HeaderValue::from_static("internal.lambda-url.eu-north-1.on.aws"));
    hdrs.insert("x-forwarded-host", HeaderValue::from_static("d2ul6zs0y8ad0a.cloudfront.net"));
    assert_eq!(
        resolve_public_origin(&hdrs, ""),
        "https://d2ul6zs0y8ad0a.cloudfront.net"
    );

    // 4. SSR HTML injection replaces <title>, injects OG/Twitter tags, and escapes XSS
    let spa_tpl = "<!doctype html><html><head><title>Paper Q&amp;A</title><meta name=\"description\" content=\"old\" /></head><body><div id=\"root\"></div></body></html>";
    let html = render_fact_share_html(
        Some(spa_tpl),
        Some(&fact),
        &[pub_study],
        "fact-abc",
        "https://d2ul6zs0y8ad0a.cloudfront.net",
    );
    assert!(html.contains("property=\"og:image\" content=\"https://d2ul6zs0y8ad0a.cloudfront.net/api/feed/fact-abc/og-image.png\""));
    assert!(html.contains("property=\"og:url\" content=\"https://d2ul6zs0y8ad0a.cloudfront.net/facts/fact-abc\""));
    assert!(html.contains("name=\"twitter:card\" content=\"summary_large_image\""));
    assert!(html.contains("Strong Evidence"));
    assert!(!html.contains("<script>alert(1)</script>"));
    assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));

    // Facts with a plain question are shared with that question and its simple answer.
    let mut simple = fact.clone();
    simple["intro_question"] = json!("Does protein at breakfast steady blood sugar?");
    simple["simple_finding"] = json!("Yes, sugar peaks at midday were 22% lower.");
    let html = render_fact_share_html(None, Some(&simple), &[], "fact-abc", "https://x.test");
    assert!(html.contains("og:title\" content=\"Does protein at breakfast steady blood sugar?\""));
    assert!(html.contains("og:description\" content=\"Yes, sugar peaks at midday were 22% lower. (Strong"));

    // 5. Dynamic OG PNG card renders a valid 1200x630 PNG
    let png_bytes = render_fact_og_png(&fact, 4);
    assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(png_bytes.len() < 150_000, "messaging apps skip large pictures: {}", png_bytes.len());
    let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
    let reader = decoder.read_info().expect("valid PNG header");
    assert_eq!(reader.info().width, 1200);
    assert_eq!(reader.info().height, 630);

    // 6. Router serves /facts/{fact_id} and enforces x-origin-verify without requiring Bearer auth
    let state = make_test_state(true, "edge-secret", vec![], 100).await;
    let app = build_router(state);
    let resp_forbidden = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/facts/nonexistent-id")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_forbidden.status(), StatusCode::FORBIDDEN);

    let resp_not_found = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/facts/nonexistent-id")
                .header("x-origin-verify", "edge-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_not_found.status(), StatusCode::NOT_FOUND);
    let ct = resp_not_found
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(ct.contains("text/html"));
}


#[tokio::test]
async fn unsigned_jwt_rejected_without_cognito_pool_unless_dev_opt_in() {
    // Regression: an empty COGNITO_USER_POOL_ID must not turn into "accept any unsigned token".
    let hdr = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        r#"{"alg":"none"}"#,
    );
    let pay = base64::Engine::encode(
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
        r#"{"sub":"forged-user"}"#,
    );
    let tok = format!("Bearer {hdr}.{pay}.sig");

    let mut state = make_test_state(true, "", Vec::new(), 100).await;
    let mut cfg = (*state.cfg).clone();
    cfg.environment = "prod".into();
    let prod = CognitoJwtVerifier::new(&cfg, reqwest::Client::new());
    let err = prod.authenticate(Some(&tok)).await.unwrap_err();
    assert_eq!(err.status, StatusCode::UNAUTHORIZED);

    cfg.environment = "dev".into();
    cfg.allow_insecure_dev_auth = false;
    let cfg = Arc::new(cfg);
    state.verifier = Arc::new(CognitoJwtVerifier::new(&cfg, reqwest::Client::new()));
    state.cfg = cfg;
    let app = build_router(state);

    let resp = app
        .oneshot(
            Request::builder()
                .uri("/api/account/me")
                .header("authorization", &tok)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[test]
fn origin_check_enforces_by_default_and_allows_in_report_mode() {
    let mut cfg = BffConfig::from_env();
    cfg.origin_verify_secret = "edge-secret".into();
    cfg.origin_verify_report_only = false;
    let missing = axum::http::HeaderMap::new();
    assert!(paper_qa_bff::auth::check_origin(&missing, &cfg).is_err());

    let mut ok = axum::http::HeaderMap::new();
    ok.insert("x-origin-verify", "edge-secret".parse().unwrap());
    assert!(paper_qa_bff::auth::check_origin(&ok, &cfg).is_ok());

    cfg.origin_verify_report_only = true;
    assert!(paper_qa_bff::auth::check_origin(&missing, &cfg).is_ok());
}

#[test]
fn list_related_facts_for_paper_orders_roles_and_excludes_inactive() {
    let all_facts = vec![
        json!({
            "fact_id": "f-contra",
            "paper_id": "p-other-2",
            "paper_title": "Other Study 2",
            "claim_text": "Conflicting finding about protein timing.",
            "contradicting_paper_ids": ["p-target"],
            "topics": ["Nutrition"],
            "verification_status": "verified",
            "created_at_ms": 5000,
        }),
        json!({
            "fact_id": "f-support",
            "paper_id": "p-other-1",
            "paper_title": "Other Study 1",
            "claim_text": "Supporting finding confirmed by target paper.",
            "supporting_paper_ids": ["p-target"],
            "topics": ["Nutrition"],
            "verification_status": "verified",
            "created_at_ms": 4000,
        }),
        json!({
            "fact_id": "f-primary",
            "paper_id": "p-target",
            "paper_title": "Target Protein Trial",
            "claim_text": "Protein before carbs lowered glucose spikes.",
            "topics": ["Nutrition", "Glucose"],
            "domains": ["nutrition"],
            "verification_status": "verified",
            "created_at_ms": 3000,
        }),
        json!({
            "fact_id": "f-superseded",
            "paper_id": "p-target",
            "paper_title": "Target Protein Trial",
            "claim_text": "Old superseded estimate.",
            "topics": ["Nutrition"],
            "verification_status": "verified",
            "fact_status": "superseded",
            "created_at_ms": 6000,
        }),
        json!({
            "fact_id": "f-rejected",
            "paper_id": "p-target",
            "paper_title": "Target Protein Trial",
            "claim_text": "Rejected finding.",
            "topics": ["Nutrition"],
            "verification_status": "rejected",
            "created_at_ms": 7000,
        }),
    ];

    let items = paper_qa_bff::fact_share::list_related_facts_for_paper(
        "p-target",
        &all_facts,
        None,
        50,
    );
    let ids: Vec<&str> = items
        .iter()
        .filter_map(|v| v.get("fact_id").and_then(|x| x.as_str()))
        .collect();
    let roles: Vec<&str> = items
        .iter()
        .filter_map(|v| v.get("paper_role").and_then(|x| x.as_str()))
        .collect();
    assert_eq!(ids, vec!["f-primary", "f-support", "f-contra"]);
    assert_eq!(roles, vec!["primary", "supporting", "contradicting"]);
    assert_eq!(items[0]["category"], "health");
}

#[tokio::test]
async fn queues_overview_includes_dedicated_reference_crawl_queue() {
    let shared_aws = aws_config::defaults(BehaviorVersion::latest())
        .region(aws_config::Region::new("eu-north-1"))
        .load()
        .await;
    let ddb = DdbClient::new(&shared_aws);
    let mut cfg = BffConfig::from_env();
    cfg.sessions_table_name = String::new();
    let sessions = SessionsClient::new(ddb, &cfg);

    let overview = paper_qa_bff::queues::build_message_queues_overview(
        "prod",
        "eu-north-1",
        "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-ingestion-queue",
        "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-ingestion-dlq",
        "https://sqs.eu-north-1.amazonaws.com/123456789012/paper-qa-prod-reference-crawl-queue",
        3,
        2,
        None,
        &sessions,
    )
    .await;

    assert_eq!(overview.async_mode, "sqs_lambda");
    let crawl_q = overview
        .queues
        .iter()
        .find(|q| q.queue_id == "reference_crawl_queue")
        .expect("reference_crawl_queue should be present");
    assert_eq!(crawl_q.name, "paper-qa-prod-reference-crawl-queue");
    assert_eq!(crawl_q.status, "active");
    assert_eq!(crawl_q.configured_retention_days, Some(14));
    assert!(crawl_q.concurrency_note.contains("max_concurrency=2"));
    let crawl_tasks: Vec<&str> = crawl_q
        .event_types
        .iter()
        .map(|e| e.task_type.as_str())
        .collect();
    assert_eq!(crawl_tasks, vec!["crawl_references", "acquire_paper"]);

    let main_q = overview
        .queues
        .iter()
        .find(|q| q.queue_id == "ingestion_queue")
        .expect("ingestion_queue should be present");
    assert!(main_q.concurrency_note.contains("max_concurrency=3"));
    assert!(
        main_q
            .event_types
            .iter()
            .all(|e| e.task_type != "crawl_references")
    );
}


#[test]
fn freshly_read_paper_facts_replace_cached_ones() {
    let cached = [
        json!({"fact_id": "a", "v": 1}),
        json!({"fact_id": "b", "v": 1}),
    ];
    let merged = paper_qa_bff::fact_share::merge_facts(vec![json!({"fact_id": "a", "v": 2})], &cached);
    assert_eq!(
        merged,
        vec![json!({"fact_id": "a", "v": 2}), json!({"fact_id": "b", "v": 1})]
    );
}

#[test]
fn workspace_groups_papers_by_topic_and_respects_the_users_choice() {
    use paper_qa_bff::routes::workspace::build_workspace;
    let paper = |id: &str, owner: &str, marks: serde_json::Value| {
        json!({"paper_id": id, "title": id, "added_by_user_ids": [owner],
               "reference_parent_by_user": marks})
    };
    let papers = vec![
        paper("own", "u1", json!({})),
        paper("automatic", "u1", json!({"u1": "own"})),
        paper("removed", "u1", json!({})),
        paper("picked", "u2", json!({})),
        paper("foreign", "u2", json!({})),
    ];
    let fact = |id: &str, paper: &str, topic: &str, status: &str, support: &str| {
        json!({"fact_id": id, "paper_id": paper, "claim_text": "Claim", "intro_question": "Why?",
               "domains": [topic], "verification_status": status, "fact_status": "active",
               "supporting_paper_ids": [support]})
    };
    let facts = vec![
        fact("f1", "own", "neuroscience", "verified", ""),
        fact("f2", "own", "neuroscience", "verified", ""),
        fact("f3", "own", "ai", "verified", ""),
        fact("f4", "own", "ai", "rejected", ""),
        fact("f5", "foreign", "ai", "verified", "own"),
        fact("f6", "foreign", "ai", "verified", ""),
    ];
    let choices = std::collections::HashMap::from([("removed".to_string(), false), ("picked".to_string(), true)]);
    let out = build_workspace(papers, &facts, "u1", &choices);
    let shown: Vec<_> = out["papers"].as_array().unwrap().iter()
        .map(|p| (p["paper_id"].as_str().unwrap(), p["topic"].as_str())).collect();
    assert_eq!(shown, [("own", Some("neuroscience")), ("picked", None)]);
    // A picked library paper is not owned: its owner stays the only one who can delete it.
    assert_eq!(out["papers"][1]["added_by_me"], json!(false));
    assert_eq!(out["papers"][1]["in_my_papers"], json!(true));
    let ids: Vec<_> = out["facts"].as_array().unwrap().iter()
        .map(|f| f["fact_id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["f1", "f2", "f3", "f5"]);
    assert_eq!(out["facts"][0]["title"], json!("Why?"));
    assert_eq!(out["facts"][3]["paper_id"], json!("own"));
}

#[test]
fn projects_are_read_from_their_item_and_names_are_checked() {
    use aws_sdk_dynamodb::types::AttributeValue as Av;
    use paper_qa_bff::routes::projects::{clean_name, project_from_item};
    assert_eq!(clean_name("  Agent \n harness "), Some("Agent harness".to_string()));
    assert_eq!(clean_name("   "), None);
    assert_eq!(clean_name(&"ä".repeat(80)), Some("ä".repeat(80)));
    assert_eq!(clean_name(&"ä".repeat(81)), None);

    let mut item = std::collections::HashMap::from([
        ("PK".to_string(), Av::S("USER#u1".into())),
        ("SK".to_string(), Av::S("PROJECT#abc".into())),
        ("name".to_string(), Av::S("Sauna".into())),
        ("created_at_ms".to_string(), Av::N("7".into())),
    ]);
    // DynamoDB drops a set when its last value is removed.
    let empty = json!({"project_id": "abc", "name": "Sauna", "created_at_ms": 7,
                       "paper_ids": [], "session_ids": []});
    assert_eq!(project_from_item(&item), Some(empty));
    item.insert("paper_ids".into(), Av::Ss(vec!["p2".into(), "p1".into()]));
    assert_eq!(project_from_item(&item).unwrap()["paper_ids"], json!(["p1", "p2"]));
}

#[test]
fn paper_search_counts_papers_instead_of_passages() {
    let hits: Vec<_> = ["a", "a", "a", "", "b", "a", "c"].iter().map(|id| json!({"paper_id": id})).collect();
    let ids = |n| paper_qa_bff::routes::papers::distinct_paper_ids(&hits, n);
    assert_eq!(ids(2), ["a", "b"]);
    assert_eq!(ids(usize::MAX), ["a", "b", "c"]);
}

#[test]
fn newest_papers_come_from_their_shown_facts() {
    use paper_qa_bff::routes::public_papers::{fact_rows, newest_are_found, papers_by_newest_fact};

    let facts = vec![
        json!({"fact_id": "f1", "paper_id": "old", "verification_status": "verified", "created_at_ms": 100, "claim_text": "Exact claim."}),
        json!({"fact_id": "f2", "paper_id": "old", "verification_status": "verified", "created_at_ms": 300, "claim_text": "Exact claim 2.",
               "intro_question": "Does it work?", "simple_finding": "Yes."}),
        json!({"fact_id": "f3", "paper_id": "new", "verification_status": "verified", "created_at_ms": 400, "claim_text": "New claim."}),
        json!({"fact_id": "f4", "paper_id": "hidden", "verification_status": "rejected", "created_at_ms": 900, "claim_text": "Wrong."}),
        json!({"fact_id": "f5", "paper_id": "gone", "verification_status": "verified", "fact_status": "superseded", "created_at_ms": 900, "claim_text": "Old."}),
    ];
    assert_eq!(papers_by_newest_fact(&facts), vec![("new".into(), 400), ("old".into(), 300)]);

    // An old paper with new facts must not end the search before newer papers were read.
    let found = vec![json!({"created_at_ms": 250}), json!({"created_at_ms": 50})];
    assert!(!newest_are_found(&found, 2, 200));
    assert!(newest_are_found(&found, 1, 200));
    assert!(!newest_are_found(&found, 3, 0));

    let rows = fact_rows("old", &facts);
    assert_eq!(
        rows,
        vec![
            json!({"fact_id": "f2", "headline": "Does it work?", "answer": "Yes."}),
            json!({"fact_id": "f1", "headline": "Exact claim.", "answer": ""}),
        ]
    );
}

#[tokio::test]
async fn shared_papers_have_a_preview_and_need_no_sign_in() {
    use paper_qa_bff::fact_share::render_paper_og_png;
    use paper_qa_bff::routes::public_papers::render_paper_share_html;

    let study = json!({
        "paper_id": "p1",
        "title": "Sleep & <b>memory</b>",
        "summary": "People who slept remembered more.",
        "authors": ["A. Smith", "B. Doe", "C. Lee"],
        "publication_year": 2025,
        "study_type": "Randomized trial",
    });
    let template = "<html><head><title>x</title><meta name=\"description\" content=\"old\" /></head><body></body></html>";
    let html = render_paper_share_html(template, Some((&study, 1)), "p1", "https://x.test");
    assert!(html.contains("og:url\" content=\"https://x.test/paper/p1\""));
    assert!(html.contains("og:image\" content=\"https://x.test/api/public/papers/p1/og-image.png\""));
    assert!(html.contains("People who slept remembered more. (A. Smith and others, 2025 · 1 fact)"));
    assert!(html.contains("Sleep &amp; &lt;b&gt;memory&lt;/b&gt;"));
    assert!(!html.contains("<b>memory"));

    let png = render_paper_og_png(&study, 1);
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n") && png.len() < 150_000);

    let missing = render_paper_share_html(template, None, "\"><script>", "https://x.test");
    assert!(missing.contains("Paper not found") && !missing.contains("<script>"));

    let app = build_router(make_test_state(true, "edge-secret", vec![], 100).await);
    for (uri, secret, expected) in [
        ("/paper/none", "", StatusCode::FORBIDDEN),
        ("/paper/none", "edge-secret", StatusCode::NOT_FOUND),
        ("/api/public/papers/none", "", StatusCode::FORBIDDEN),
        ("/api/public/papers/none", "edge-secret", StatusCode::NOT_FOUND),
        ("/api/public/papers/recent", "edge-secret", StatusCode::OK),
        ("/api/public/papers/search?q=%20", "edge-secret", StatusCode::BAD_REQUEST),
        // The full search and the paper's text still need an account.
        ("/api/papers/search?q=x", "edge-secret", StatusCode::UNAUTHORIZED),
        ("/api/papers/none/document", "edge-secret", StatusCode::UNAUTHORIZED),
    ] {
        let request = Request::builder()
            .uri(uri)
            .header("x-origin-verify", secret)
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), expected, "{uri}");
    }
}

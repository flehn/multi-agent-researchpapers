use std::collections::BTreeMap;

use aws_sdk_sqs::Client as SqsClient;
use aws_sdk_sqs::types::QueueAttributeName;
use serde::Serialize;
use serde_json::Value;

use crate::ddb_storage::{SessionsClient, now_ms};

#[derive(Debug, Clone, Serialize)]
pub struct QueueEventTypeSpec {
    pub task_type: String,
    pub display_name: String,
    pub description: String,
    pub producers: Vec<String>,
    pub consumer: String,
    pub target_agent: String,
    pub target_action: String,
    pub idempotency: String,
    pub retry_policy: String,
    pub chains_to: Vec<String>,
    pub payload_schema: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct QueueLiveMetrics {
    pub available: bool,
    pub messages_visible: Option<i64>,
    pub messages_in_flight: Option<i64>,
    pub messages_delayed: Option<i64>,
    pub visibility_timeout_s: Option<i64>,
    pub retention_period_s: Option<i64>,
    pub delay_seconds: Option<i64>,
    pub max_receive_count: Option<i64>,
    pub redrive_target_arn: Option<String>,
    pub queue_arn: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MessageQueueSpec {
    pub queue_id: String,
    pub name: String,
    pub service: String,
    pub kind: String,
    pub status: String,
    pub description: String,
    pub queue_url: String,
    pub encryption: String,
    pub configured_visibility_timeout_s: Option<i64>,
    pub configured_retention_days: Option<i64>,
    pub configured_max_receive_count: Option<i64>,
    pub dlq_id: Option<String>,
    pub producers: Vec<String>,
    pub consumers: Vec<String>,
    pub concurrency_note: String,
    pub event_types: Vec<QueueEventTypeSpec>,
    pub live_metrics: QueueLiveMetrics,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimeoutChainStep {
    pub component: String,
    pub setting: String,
    pub timeout_s: i64,
    pub role: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecentQueueJobSummary {
    pub job_id: String,
    pub job_type: String,
    pub status: String,
    pub user_id: String,
    pub seed_title: String,
    pub total: i64,
    pub queued: i64,
    pub running: i64,
    pub completed: i64,
    pub failed: i64,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MessageQueuesOverviewResponse {
    pub generated_at_ms: i64,
    pub environment: String,
    pub aws_region: String,
    pub async_mode: String,
    pub queues: Vec<MessageQueueSpec>,
    pub timeout_chain: Vec<TimeoutChainStep>,
    pub recent_jobs: Vec<RecentQueueJobSummary>,
}

fn derive_dlq_url(ingestion_queue_url: &str, explicit_dlq_url: &str) -> String {
    let exp = explicit_dlq_url.trim();
    if !exp.is_empty() {
        return exp.to_string();
    }
    let base = ingestion_queue_url.trim();
    if let Some(stem) = base.strip_suffix("-ingestion-queue") {
        return format!("{stem}-ingestion-dlq");
    }
    String::new()
}

async fn read_sqs_attributes(sqs: Option<&SqsClient>, queue_url: &str) -> QueueLiveMetrics {
    let Some(client) = sqs else {
        return QueueLiveMetrics::default();
    };
    if queue_url.is_empty() {
        return QueueLiveMetrics::default();
    }
    match client
        .get_queue_attributes()
        .queue_url(queue_url)
        .attribute_names(QueueAttributeName::All)
        .send()
        .await
    {
        Ok(resp) => {
            let attrs = resp.attributes();
            let get_s = |k: QueueAttributeName| -> Option<&str> {
                attrs.and_then(|m| m.get(&k)).map(|s| s.as_str())
            };
            let get_i = |k: QueueAttributeName| -> Option<i64> { get_s(k).and_then(|s| s.parse().ok()) };

            let mut max_receive_count = None;
            let mut redrive_target_arn = None;
            if let Some(raw_redrive) = get_s(QueueAttributeName::RedrivePolicy)
                && let Ok(parsed) = serde_json::from_str::<Value>(raw_redrive)
            {
                max_receive_count = parsed.get("maxReceiveCount").and_then(|v| v.as_i64());
                redrive_target_arn = parsed
                    .get("deadLetterTargetArn")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string());
            }

            QueueLiveMetrics {
                available: true,
                messages_visible: Some(
                    get_i(QueueAttributeName::ApproximateNumberOfMessages).unwrap_or(0),
                ),
                messages_in_flight: Some(
                    get_i(QueueAttributeName::ApproximateNumberOfMessagesNotVisible).unwrap_or(0),
                ),
                messages_delayed: Some(
                    get_i(QueueAttributeName::ApproximateNumberOfMessagesDelayed).unwrap_or(0),
                ),
                visibility_timeout_s: get_i(QueueAttributeName::VisibilityTimeout),
                retention_period_s: get_i(QueueAttributeName::MessageRetentionPeriod),
                delay_seconds: get_i(QueueAttributeName::DelaySeconds),
                max_receive_count,
                redrive_target_arn,
                queue_arn: get_s(QueueAttributeName::QueueArn)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string()),
                error: None,
            }
        }
        Err(err) => {
            tracing::warn!("Failed reading SQS attributes for {queue_url}: {err}");
            QueueLiveMetrics {
                available: false,
                error: Some(err.to_string()),
                ..Default::default()
            }
        }
    }
}

fn schema_map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub async fn build_message_queues_overview(
    environment: &str,
    aws_region: &str,
    ingestion_queue_url: &str,
    ingestion_dlq_url: &str,
    reference_crawl_queue_url: &str,
    max_concurrency: usize,
    crawl_max_concurrency: usize,
    sqs_client: Option<&SqsClient>,
    sessions: &SessionsClient,
) -> MessageQueuesOverviewResponse {
    let env_label = {
        let trimmed = environment.trim();
        if trimmed.is_empty() { "dev" } else { trimmed }
    };
    let prefix = format!("paper-qa-{env_label}");
    let main_url = ingestion_queue_url.trim().to_string();
    let crawl_url = reference_crawl_queue_url.trim().to_string();
    let dlq_url = derive_dlq_url(&main_url, ingestion_dlq_url);
    let is_sqs_active = !main_url.is_empty();
    let is_crawl_sqs_active = !crawl_url.is_empty();

    let (main_metrics, crawl_metrics, dlq_metrics) = tokio::join!(
        async {
            if is_sqs_active {
                read_sqs_attributes(sqs_client, &main_url).await
            } else {
                QueueLiveMetrics::default()
            }
        },
        async {
            if is_crawl_sqs_active {
                read_sqs_attributes(sqs_client, &crawl_url).await
            } else {
                QueueLiveMetrics::default()
            }
        },
        async {
            if !dlq_url.is_empty() {
                read_sqs_attributes(sqs_client, &dlq_url).await
            } else {
                QueueLiveMetrics::default()
            }
        }
    );

    let worker_name = format!("Batch Ingestion Worker Lambda ({prefix}-batch-ingestion-worker)");

    let main_events = vec![
        QueueEventTypeSpec {
            task_type: "acquire_paper".into(),
            display_name: "Acquire & Ingest Paper (Fast Lane)".into(),
            description: "Downloads, verifies Page 1 via Gemini Decision 2, parses PDF/text, chunks & embeds into Qdrant Cloud + DynamoDB + S3, and saves a single research paper for direct async uploads/links and reading-list batch items without waiting behind long reference-crawl backlogs.".into(),
            producers: vec![
                "Edge BFF (Rust Lambda — /papers/ingest-async, /papers/ingest-batch)".into(),
                "AgentCore Runtime (enqueue_paper_downloads tool)".into(),
            ],
            consumer: worker_name.clone(),
            target_agent: "paper_download_agent".into(),
            target_action: "acquire_paper".into(),
            idempotency: "O(1) library duplicate check (DOI/arXiv/title) + conditional DynamoDB ITEM# status update + atomic active_count release on failed/rejected/paywalled/duplicate terminal states.".into(),
            retry_policy: "Transient AWS/LLM throttling errors return batchItemFailures for SQS retry (up to 3 receives before DLQ). Non-transient paper failures mark the job item failed and ack the message.".into(),
            chains_to: vec![
                "extract_facts (on newly saved paper via ingestion_queue)".into(),
                "crawl_references (when depth < max_depth via reference_crawl_queue)".into(),
            ],
            payload_schema: schema_map(&[
                ("task_type", "\"acquire_paper\""),
                ("job_id", "string (BatchIngestionJob ID)"),
                ("item_id", "string (BatchPaperItem ID)"),
                ("user_id", "string (Cognito sub)"),
                ("url", "string (optional PDF or landing URL)"),
                ("title", "string (paper title)"),
                ("authors", "string (optional authors)"),
                ("doi", "string (optional DOI)"),
                ("depth", "int (0 for seed/batch)"),
                ("job_type", "\"batch_download\""),
            ]),
        },
        QueueEventTypeSpec {
            task_type: "extract_facts".into(),
            display_name: "Extract & Verify Paper Facts".into(),
            description: "Runs asynchronous fact extraction and Gemini Decision 2 claim verification on a newly ingested paper so the Research Feed gets grounded, verifiable insight cards without blocking the user's paper upload/link request.".into(),
            producers: vec![
                "AgentCore Runtime (enqueued after save_paper / ingest_upload / ingest_link)".into(),
                "Edge BFF (async ingestion pipeline)".into(),
                "Admin button \"Extract facts again\" in the Library (force=true)".into(),
            ],
            consumer: worker_name.clone(),
            target_agent: "fact_extractor".into(),
            target_action: "extract_facts".into(),
            idempotency: "Skips papers that already have extracted facts unless force=true; persists deterministic fact records keyed by paper_id in DynamoDB sessions_table.".into(),
            retry_policy: "Transient throttling/timeouts return batchItemFailures for SQS redelivery (max 3 receives before DLQ).".into(),
            chains_to: vec!["cross_paper_synthesis (triggered after verified facts are saved)".into()],
            payload_schema: schema_map(&[
                ("task_type", "\"extract_facts\""),
                ("paper_id", "string (newly saved paper ID)"),
                ("user_id", "string (Cognito sub)"),
                ("force", "bool (default false)"),
                ("requested_at_ms", "int (with force: skip if newer facts exist)"),
                ("job_id", "string (optional parent batch job ID)"),
            ]),
        },
        QueueEventTypeSpec {
            task_type: "merge_papers".into(),
            display_name: "Merge Two Copies of a Paper".into(),
            description: "Moves owners, projects, My papers entries and combined facts from an extra copy of a paper to the copy that stays, then deletes the extra copy. Old links lead to the kept paper.".into(),
            producers: vec!["Admin route POST /api/admin/papers/{id}/merge/{extra_id}".into()],
            consumer: worker_name.clone(),
            target_agent: "none (no model call)".into(),
            target_action: "merge_papers".into(),
            idempotency: "Every step can run again; once the extra copy is gone nothing happens.".into(),
            retry_policy: "Transient throttling/timeouts return batchItemFailures for SQS redelivery (max 3 receives before DLQ).".into(),
            chains_to: vec![],
            payload_schema: schema_map(&[
                ("task_type", "\"merge_papers\""),
                ("paper_id", "string (copy that stays)"),
                ("extra_paper_id", "string (copy that is merged and deleted)"),
                ("user_id", "string (Cognito sub)"),
            ]),
        },
        QueueEventTypeSpec {
            task_type: "cross_paper_synthesis".into(),
            display_name: "Cross-Paper Fact Synthesis".into(),
            description: "Retrieves related papers in the shared library and synthesizes multi-paper consensus, contradiction, and evolution facts in an isolated AgentCore Runtime session without sharing compute or blocking active user chat sessions.".into(),
            producers: vec!["AgentCore Runtime (enqueued after extract_facts completes)".into()],
            consumer: worker_name.clone(),
            target_agent: "fact_synthesizer".into(),
            target_action: "cross_paper_synthesis".into(),
            idempotency: "Runs in a fresh runtimeSessionId per message; updates superseded_fact_ids and writes versioned combined facts idempotently.".into(),
            retry_policy: "Transient upstream failures return batchItemFailures for SQS redelivery (max 3 receives before DLQ).".into(),
            chains_to: vec!["challenge_facts (for high-tier external adversarial check)".into()],
            payload_schema: schema_map(&[
                ("task_type", "\"cross_paper_synthesis\""),
                ("paper_id", "string (newly extracted paper ID)"),
                ("user_id", "string (Cognito sub)"),
                ("parent_trace_id", "string (originating trace ID)"),
                ("trigger", "\"fact_extraction\" | \"background_worker\""),
            ]),
        },
        QueueEventTypeSpec {
            task_type: "challenge_facts".into(),
            display_name: "Adversarial Fact Challenge".into(),
            description: "Stress-tests a single PaperFact or a paper's facts against internal library papers and external scholarly APIs (OpenAlex, EuropePMC, Crossref), batch-screens candidates with Gemini Decision 2, adjudicates rigor/preprints/endpoints, and grounds each challenge.".into(),
            producers: vec![
                "AgentCore Runtime (queued for high-tier facts after cross_paper_synthesis)".into(),
                "Fact Challenge Delta Sweeper Lambda (weekly EventBridge check on FACT_WATCH#DUE)".into(),
                "Edge BFF (on-demand user re-challenge via POST /api/feed/{fact_id}/challenge)".into(),
            ],
            consumer: worker_name.clone(),
            target_agent: "fact_challenger".into(),
            target_action: "challenge_facts".into(),
            idempotency: "Runs in a fresh runtimeSessionId per message; deduplicates FactChallengeEntry items by paper_id/DOI/title and advances next_challenge_after_ms in FACT_WATCH#DUE.".into(),
            retry_policy: "Transient upstream failures return batchItemFailures for SQS redelivery (max 3 receives before DLQ).".into(),
            chains_to: Vec::new(),
            payload_schema: schema_map(&[
                ("task_type", "\"challenge_facts\""),
                ("fact_id", "string (optional single fact ID)"),
                ("paper_id", "string (optional paper ID when challenging a paper)"),
                ("user_id", "string (Cognito sub or background)"),
                ("include_external", "bool (default true)"),
                ("trigger", "\"initial\" | \"new_library_paper\" | \"scheduled_delta\" | \"user_requested\""),
                ("delta_only", "bool (default false; true for scheduled delta checks)"),
            ]),
        },
    ];

    let crawl_events = vec![
        QueueEventTypeSpec {
            task_type: "crawl_references".into(),
            display_name: "Crawl Paper References".into(),
            description: "Extracts cited papers from a newly ingested seed paper using reference_crawler_agent, filters out papers already in the shared library, atomically deduplicates against BATCHJOB_DEDUP#<job_id>, reserves active_count budget slots, persists ITEM# rows, and fans out staggered acquire_paper messages onto this dedicated crawl queue. Unlimited crawl jobs can be queued without skipping.".into(),
            producers: vec![
                "Edge BFF (/papers/{id}/crawl-references, started by the user)".into(),
                "Batch Ingestion Worker Lambda (next hop after acquire_paper saves a paper at depth < max_depth)".into(),
            ],
            consumer: worker_name.clone(),
            target_agent: "reference_crawler_agent".into(),
            target_action: "crawl_references".into(),
            idempotency: "Atomic claim via PK=BATCHJOB_CRAWLED#<job_id> (ConditionExpression: attribute_not_exists) + PK=BATCHJOB_DEDUP#<job_id> per normalized DOI/arXiv/URL/title + cancellation/budget short-circuit.".into(),
            retry_policy: "Releases claim on transient failures so SQS retry can re-run cleanly; marks skipped on cancelled/budget-exhausted jobs; max 3 receives before shared DLQ.".into(),
            chains_to: vec!["acquire_paper (1 staggered message on reference_crawl_queue per newly discovered paper)".into()],
            payload_schema: schema_map(&[
                ("task_type", "\"crawl_references\""),
                ("job_id", "string (BatchIngestionJob ID)"),
                ("paper_id", "string (seed paper ID)"),
                ("user_id", "string (Cognito sub)"),
                ("depth", "int (current hop depth)"),
                ("max_depth", "int (configured hop cap, default 1)"),
                ("max_papers", "int (job paper budget, default 200)"),
                ("max_refs_per_paper", "int (per-paper ref cap, default 200)"),
            ]),
        },
        QueueEventTypeSpec {
            task_type: "acquire_paper".into(),
            display_name: "Acquire Crawled Reference Paper".into(),
            description: "Downloads, verifies Page 1 via Gemini Decision 2, parses PDF/text, chunks & embeds into Qdrant Cloud + DynamoDB + S3 for a paper discovered by crawl_references. Runs on the dedicated 2-worker crawl lane so deep backlogs never block fast-lane fact extraction or new uploads.".into(),
            producers: vec![
                "Batch Ingestion Worker Lambda (staggered 12s fan-out from crawl_references)".into(),
            ],
            consumer: worker_name.clone(),
            target_agent: "paper_download_agent".into(),
            target_action: "acquire_paper".into(),
            idempotency: "O(1) library duplicate check (DOI/arXiv/title) + conditional DynamoDB ITEM# status update + atomic active_count release on failed/rejected/paywalled/duplicate terminal states.".into(),
            retry_policy: "Transient AWS/LLM throttling errors return batchItemFailures for SQS retry (up to 3 receives before shared DLQ). Non-transient paper failures mark the job item failed and ack the message.".into(),
            chains_to: vec![
                "crawl_references (when depth < max_depth on reference_crawl_queue)".into(),
                "extract_facts (on newly saved paper via fast-lane ingestion_queue)".into(),
            ],
            payload_schema: schema_map(&[
                ("task_type", "\"acquire_paper\""),
                ("job_id", "string (BatchIngestionJob ID)"),
                ("item_id", "string (BatchPaperItem ID)"),
                ("user_id", "string (Cognito sub)"),
                ("url", "string (optional PDF or landing URL)"),
                ("title", "string (paper title)"),
                ("authors", "string (optional authors)"),
                ("doi", "string (optional DOI)"),
                ("depth", "int (1..N for crawled references)"),
                ("job_type", "\"reference_crawl\""),
            ]),
        },
    ];

    let dlq_events = vec![QueueEventTypeSpec {
        task_type: "dead_letter_message".into(),
        display_name: "Failed Ingestion / Crawl Message (3+ Retries)".into(),
        description: "Any SQS message from the fast-lane ingestion queue or dedicated reference crawl queue (acquire_paper, crawl_references, extract_facts, cross_paper_synthesis, or challenge_facts) that failed processing 3 consecutive times (for example due to persistent downstream outage, malformed payload, or repeated Lambda timeouts). Retained for 14 days for forensic inspection and replay.".into(),
        producers: vec![
            format!("Amazon SQS Redrive Policy ({prefix}-ingestion-queue after maxReceiveCount=3)"),
            format!("Amazon SQS Redrive Policy ({prefix}-reference-crawl-queue after maxReceiveCount=3)"),
        ],
        consumer: "Manual operator inspection / redrive (no automated consumer)".into(),
        target_agent: "n/a".into(),
        target_action: "n/a".into(),
        idempotency: "Retained 14 days (1,209,600 s); safe to redrive because all worker handlers are idempotent.".into(),
        retry_policy: "Terminal dead-letter queue — messages expire after 14 days unless redriven.".into(),
        chains_to: Vec::new(),
        payload_schema: schema_map(&[
            ("original_body", "JSON payload of acquire_paper | crawl_references | extract_facts | cross_paper_synthesis | challenge_facts"),
            ("ApproximateReceiveCount", "string (>= 3)"),
        ]),
    }];

    let queues = vec![
        MessageQueueSpec {
            queue_id: "ingestion_queue".into(),
            name: format!("{prefix}-ingestion-queue"),
            service: "SQS".into(),
            kind: "sqs_standard".into(),
            status: if is_sqs_active { "active" } else { "local_fallback" }.into(),
            description: "Fast-lane asynchronous work queue for single-paper uploads/links, reading-list batches, async fact extraction, cross-paper synthesis, and adversarial fact challenges — isolated from reference-crawl backlogs.".into(),
            queue_url: main_url,
            encryption: "SQS-managed SSE + HTTPS enforced (enforce_ssl=True)".into(),
            configured_visibility_timeout_s: Some(360),
            configured_retention_days: Some(4),
            configured_max_receive_count: Some(3),
            dlq_id: Some("ingestion_dlq".into()),
            producers: vec![
                "Edge BFF (Rust Lambda)".into(),
                "AgentCore Runtime (paper_agent / tools)".into(),
                "Fact Challenge Delta Sweeper Lambda".into(),
            ],
            consumers: vec![worker_name.clone()],
            concurrency_note: format!("EventSourceMapping: batch_size=1, max_concurrency={max_concurrency}, report_batch_item_failures=True (partial batch retry)."),
            event_types: main_events,
            live_metrics: main_metrics,
        },
        MessageQueueSpec {
            queue_id: "reference_crawl_queue".into(),
            name: format!("{prefix}-reference-crawl-queue"),
            service: "SQS".into(),
            kind: "sqs_standard".into(),
            status: if is_crawl_sqs_active { "active" } else { "local_fallback" }.into(),
            description: format!("Dedicated unbounded backlog queue for reference-crawl jobs and crawl-discovered paper acquisitions. Accepts unlimited pending crawl jobs (14-day retention) and drains them steadily through {crawl_max_concurrency} concurrent Lambda workers without starving fast-lane ingestion or fact extraction."),
            queue_url: crawl_url,
            encryption: "SQS-managed SSE + HTTPS enforced (enforce_ssl=True)".into(),
            configured_visibility_timeout_s: Some(360),
            configured_retention_days: Some(14),
            configured_max_receive_count: Some(3),
            dlq_id: Some("ingestion_dlq".into()),
            producers: vec![
                "Edge BFF (/papers/{id}/crawl-references, started by the user)".into(),
                worker_name.clone(),
            ],
            consumers: vec![worker_name],
            concurrency_note: format!("EventSourceMapping: batch_size=1, max_concurrency={crawl_max_concurrency}, report_batch_item_failures=True — unlimited pending jobs queued in SQS (14-day retention)."),
            event_types: crawl_events,
            live_metrics: crawl_metrics,
        },
        MessageQueueSpec {
            queue_id: "ingestion_dlq".into(),
            name: format!("{prefix}-ingestion-dlq"),
            service: "SQS".into(),
            kind: "sqs_dlq".into(),
            status: if is_sqs_active || is_crawl_sqs_active { "active" } else { "local_fallback" }.into(),
            description: "Shared Dead-Letter Queue capturing any fast-lane ingestion or reference-crawl message that failed 3 consecutive processing attempts. Monitors for retry storms and allows safe manual replay after root-cause fixes.".into(),
            queue_url: dlq_url,
            encryption: "SQS-managed SSE + HTTPS enforced (enforce_ssl=True)".into(),
            configured_visibility_timeout_s: None,
            configured_retention_days: Some(14),
            configured_max_receive_count: None,
            dlq_id: None,
            producers: vec![
                format!("Redrive policy from {prefix}-ingestion-queue (maxReceiveCount=3)"),
                format!("Redrive policy from {prefix}-reference-crawl-queue (maxReceiveCount=3)"),
            ],
            consumers: vec!["Operator inspection & redrive (no automated consumer)".into()],
            concurrency_note: "Zero automated polling; zero idle compute cost.".into(),
            event_types: dlq_events,
            live_metrics: dlq_metrics,
        },
        MessageQueueSpec {
            queue_id: "sns_topics".into(),
            name: "Amazon SNS Topics".into(),
            service: "SNS".into(),
            kind: "sns_topic".into(),
            status: "not_provisioned".into(),
            description: "No SNS topics are provisioned in this stack. All background fan-out dispatches directly to Amazon SQS to avoid extra pub/sub hops and keep AWS spend minimal.".into(),
            queue_url: String::new(),
            encryption: String::new(),
            configured_visibility_timeout_s: None,
            configured_retention_days: None,
            configured_max_receive_count: None,
            dlq_id: None,
            producers: Vec::new(),
            consumers: Vec::new(),
            concurrency_note: "0 topics deployed.".into(),
            event_types: Vec::new(),
            live_metrics: QueueLiveMetrics::default(),
        },
        MessageQueueSpec {
            queue_id: "eventbridge_buses".into(),
            name: "Amazon EventBridge Buses".into(),
            service: "EventBridge".into(),
            kind: "eventbridge_bus".into(),
            status: "not_provisioned".into(),
            description: "No custom EventBridge event buses or scheduled rules are provisioned. All async pipelines are explicitly triggered by user actions or worker hops via SQS.".into(),
            queue_url: String::new(),
            encryption: String::new(),
            configured_visibility_timeout_s: None,
            configured_retention_days: None,
            configured_max_receive_count: None,
            dlq_id: None,
            producers: Vec::new(),
            consumers: Vec::new(),
            concurrency_note: "0 custom buses / rules deployed.".into(),
            event_types: Vec::new(),
            live_metrics: QueueLiveMetrics::default(),
        },
        MessageQueueSpec {
            queue_id: "dynamodb_streams".into(),
            name: "Amazon DynamoDB Streams".into(),
            service: "DynamoDB Streams".into(),
            kind: "dynamodb_stream".into(),
            status: "not_provisioned".into(),
            description: "DynamoDB Streams are intentionally disabled on both paper-qa tables (StreamSpecification absent) so ingestion and fact-extraction triggers stay explicit, idempotent, and bounded on SQS.".into(),
            queue_url: String::new(),
            encryption: String::new(),
            configured_visibility_timeout_s: None,
            configured_retention_days: None,
            configured_max_receive_count: None,
            dlq_id: None,
            producers: Vec::new(),
            consumers: Vec::new(),
            concurrency_note: "0 streams enabled.".into(),
            event_types: Vec::new(),
            live_metrics: QueueLiveMetrics::default(),
        },
    ];

    let timeout_chain = vec![
        TimeoutChainStep {
            component: "AgentCore Action".into(),
            setting: "download / crawl action deadline".into(),
            timeout_s: 220,
            role: "Innermost LLM + PDF acquisition deadline inside AgentCore Runtime.".into(),
        },
        TimeoutChainStep {
            component: "Worker HTTP Client".into(),
            setting: "botocore read_timeout".into(),
            timeout_s: 240,
            role: "Lambda boto3 read timeout waiting for AgentCore Runtime response.".into(),
        },
        TimeoutChainStep {
            component: "Lambda Worker".into(),
            setting: "Function Timeout".into(),
            timeout_s: 300,
            role: "AWS Lambda execution limit (leaves 60s headroom for DynamoDB cleanup & SQS fan-out).".into(),
        },
        TimeoutChainStep {
            component: "SQS Visibility Timeout".into(),
            setting: "VisibilityTimeout".into(),
            timeout_s: 360,
            role: "Outermost lease window (>= Lambda timeout) preventing duplicate in-flight delivery.".into(),
        },
    ];

    let mut recent_jobs = Vec::new();
    if let Ok(jobs) = sessions.list_batch_jobs(25, None).await {
        for job in jobs {
            let get_i = |k: &str| job.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
            let get_s = |k: &str| job.get(k).and_then(|v| v.as_str()).unwrap_or("");
            let completed = get_i("saved_count") + get_i("duplicate_count");
            let failed = get_i("failed_count") + get_i("rejected_count") + get_i("paywalled_count");
            let seed_title = {
                let s = get_s("seed_paper_title");
                if !s.is_empty() {
                    s
                } else {
                    get_s("filename")
                }
            };
            recent_jobs.push(RecentQueueJobSummary {
                job_id: get_s("job_id").to_string(),
                job_type: {
                    let jt = get_s("job_type");
                    if jt.is_empty() { "reading_list" } else { jt }.to_string()
                },
                status: get_s("status").to_string(),
                user_id: get_s("user_id").to_string(),
                seed_title: seed_title.to_string(),
                total: get_i("total_items"),
                queued: get_i("queued_count"),
                running: get_i("processing_count"),
                completed,
                failed,
                created_at_ms: get_i("created_at_ms"),
                updated_at_ms: get_i("updated_at_ms"),
            });
        }
    }

    MessageQueuesOverviewResponse {
        generated_at_ms: now_ms(),
        environment: env_label.to_string(),
        aws_region: aws_region.to_string(),
        async_mode: if is_sqs_active {
            "sqs_lambda"
        } else {
            "local_background_tasks"
        }
        .into(),
        queues,
        timeout_chain,
        recent_jobs,
    }
}

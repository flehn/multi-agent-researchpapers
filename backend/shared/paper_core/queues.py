"""Live message queue topology, SQS attributes, and event/task schema catalog for the Admin Panel."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from paper_core.batch_jobs import BatchJobStore

logger = logging.getLogger(__name__)

QueueKind = Literal["sqs_standard", "sqs_dlq", "sns_topic", "eventbridge_bus", "dynamodb_stream"]
QueueStatus = Literal["active", "local_fallback", "not_provisioned", "error"]


class QueueEventTypeSpec(BaseModel):
    """Schema and operational documentation for a single event/task type carried on a queue."""

    task_type: str
    display_name: str
    description: str
    producers: list[str] = Field(default_factory=list)
    consumer: str
    target_agent: str = ""
    target_action: str = ""
    idempotency: str = ""
    retry_policy: str = ""
    chains_to: list[str] = Field(default_factory=list)
    payload_schema: dict[str, str] = Field(default_factory=dict)


class QueueLiveMetrics(BaseModel):
    """Real-time attributes fetched from AWS SQS ``GetQueueAttributes`` (never fabricated)."""

    available: bool = False
    messages_visible: int | None = None
    messages_in_flight: int | None = None
    messages_delayed: int | None = None
    visibility_timeout_s: int | None = None
    retention_period_s: int | None = None
    delay_seconds: int | None = None
    max_receive_count: int | None = None
    redrive_target_arn: str | None = None
    queue_arn: str | None = None
    error: str | None = None


class MessageQueueSpec(BaseModel):
    """Complete descriptor for one message queue or messaging service in the platform."""

    queue_id: str
    name: str
    service: Literal["SQS", "SNS", "EventBridge", "DynamoDB Streams"]
    kind: QueueKind
    status: QueueStatus
    description: str
    queue_url: str = ""
    encryption: str = ""
    configured_visibility_timeout_s: int | None = None
    configured_retention_days: int | None = None
    configured_max_receive_count: int | None = None
    dlq_id: str | None = None
    producers: list[str] = Field(default_factory=list)
    consumers: list[str] = Field(default_factory=list)
    concurrency_note: str = ""
    event_types: list[QueueEventTypeSpec] = Field(default_factory=list)
    live_metrics: QueueLiveMetrics = Field(default_factory=QueueLiveMetrics)


class TimeoutChainStep(BaseModel):
    """One rung in the async processing timeout chain invariant."""

    component: str
    setting: str
    timeout_s: int
    role: str


class RecentQueueJobSummary(BaseModel):
    """Recent batch / crawl job processed through the ingestion queue."""

    job_id: str
    job_type: str
    status: str
    user_id: str = ""
    seed_title: str = ""
    total: int = 0
    queued: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    created_at_ms: int = 0
    updated_at_ms: int = 0


class MessageQueuesOverviewResponse(BaseModel):
    """Top-level payload for the Admin Panel Message Queues visualizer."""

    generated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    environment: str = "dev"
    aws_region: str = "us-east-1"
    async_mode: Literal["sqs_lambda", "local_background_tasks"] = "local_background_tasks"
    queues: list[MessageQueueSpec] = Field(default_factory=list)
    timeout_chain: list[TimeoutChainStep] = Field(default_factory=list)
    recent_jobs: list[RecentQueueJobSummary] = Field(default_factory=list)


INGESTION_QUEUE_EVENT_TYPES: list[QueueEventTypeSpec] = [
    QueueEventTypeSpec(
        task_type="acquire_paper",
        display_name="Acquire & Ingest Paper (Fast Lane)",
        description=(
            "Downloads, verifies Page 1 via Gemini Decision 2, parses PDF/text, chunks & embeds "
            "into Qdrant Cloud + DynamoDB + S3, and saves a single research paper for direct "
            "async uploads/links and reading-list batch items without waiting behind long "
            "reference-crawl backlogs."
        ),
        producers=[
            "Edge BFF (Rust Lambda — /papers/ingest-async, /papers/ingest-batch)",
            "AgentCore Runtime (enqueue_paper_downloads tool)",
        ],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="paper_download_agent",
        target_action="acquire_paper",
        idempotency=(
            "O(1) library duplicate check (DOI/arXiv/title) + conditional DynamoDB ITEM# status update "
            "+ atomic active_count release on failed/rejected/paywalled/duplicate terminal states."
        ),
        retry_policy=(
            "Transient AWS/LLM throttling errors return batchItemFailures for SQS retry (up to 3 receives "
            "before DLQ). Non-transient paper failures mark the job item failed and ack the message."
        ),
        chains_to=[
            "extract_facts (on newly saved paper via ingestion_queue)",
            "crawl_references (when depth < max_depth via reference_crawl_queue)",
        ],
        payload_schema={
            "task_type": '"acquire_paper"',
            "job_id": "string (BatchIngestionJob ID)",
            "item_id": "string (BatchPaperItem ID)",
            "user_id": "string (Cognito sub)",
            "url": "string (optional PDF or landing URL)",
            "title": "string (paper title)",
            "authors": "string (optional authors)",
            "doi": "string (optional DOI)",
            "depth": "int (0 for seed/batch)",
            "job_type": '"batch_download"',
        },
    ),
    QueueEventTypeSpec(
        task_type="extract_facts",
        display_name="Extract & Verify Paper Facts",
        description=(
            "Runs asynchronous fact extraction and Gemini Decision 2 claim verification on a newly "
            "ingested paper so the Research Feed gets grounded, verifiable insight cards without "
            "blocking the user's paper upload/link request."
        ),
        producers=[
            "AgentCore Runtime (enqueued after save_paper / ingest_upload / ingest_link)",
            "Edge BFF (async ingestion pipeline)",
            'Admin button "Extract facts again" in the Library (force=true)',
        ],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="fact_extractor",
        target_action="extract_facts",
        idempotency=(
            "Skips papers that already have extracted facts unless force=true; persists deterministic "
            "fact records keyed by paper_id in DynamoDB sessions_table."
        ),
        retry_policy=(
            "Transient throttling/timeouts return batchItemFailures for SQS redelivery (max 3 receives "
            "before DLQ)."
        ),
        chains_to=["cross_paper_synthesis (triggered after verified facts are saved)"],
        payload_schema={
            "task_type": '"extract_facts"',
            "paper_id": "string (newly saved paper ID)",
            "user_id": "string (Cognito sub)",
            "force": "bool (default false)",
            "requested_at_ms": "int (with force: skip if newer facts exist)",
            "job_id": "string (optional parent batch job ID)",
        },
    ),
    QueueEventTypeSpec(
        task_type="merge_papers",
        display_name="Merge Two Copies of a Paper",
        description=(
            "Moves owners, projects, My papers entries and combined facts from an extra copy of a "
            "paper to the copy that stays, then deletes the extra copy. Old links lead to the kept "
            "paper."
        ),
        producers=["Admin route POST /api/admin/papers/{id}/merge/{extra_id}"],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="none (no model call)",
        target_action="merge_papers",
        idempotency="Every step can run again; once the extra copy is gone nothing happens.",
        retry_policy=(
            "Transient throttling/timeouts return batchItemFailures for SQS redelivery (max 3 receives "
            "before DLQ)."
        ),
        chains_to=[],
        payload_schema={
            "task_type": '"merge_papers"',
            "paper_id": "string (copy that stays)",
            "extra_paper_id": "string (copy that is merged and deleted)",
            "user_id": "string (Cognito sub)",
        },
    ),
    QueueEventTypeSpec(
        task_type="cross_paper_synthesis",
        display_name="Cross-Paper Fact Synthesis",
        description=(
            "Retrieves related papers in the shared library and synthesizes multi-paper consensus, "
            "contradiction, and evolution facts in an isolated AgentCore Runtime session without "
            "sharing compute or blocking active user chat sessions."
        ),
        producers=[
            "AgentCore Runtime (enqueued after extract_facts completes)",
        ],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="fact_synthesizer",
        target_action="cross_paper_synthesis",
        idempotency=(
            "Runs in a fresh runtimeSessionId per message; updates superseded_fact_ids and writes "
            "versioned combined facts idempotently."
        ),
        retry_policy=(
            "Transient upstream failures return batchItemFailures for SQS redelivery (max 3 receives "
            "before DLQ)."
        ),
        chains_to=["challenge_facts (for high-tier external adversarial check)"],
        payload_schema={
            "task_type": '"cross_paper_synthesis"',
            "paper_id": "string (newly extracted paper ID)",
            "user_id": "string (Cognito sub)",
            "parent_trace_id": "string (originating trace ID)",
            "trigger": '"fact_extraction" | "background_worker"',
        },
    ),
    QueueEventTypeSpec(
        task_type="challenge_facts",
        display_name="Adversarial Fact Challenge",
        description=(
            "Stress-tests a single PaperFact or a paper's facts against internal library papers "
            "and external scholarly APIs (OpenAlex, EuropePMC, Crossref), batch-screens candidates "
            "with Gemini Decision 2, adjudicates rigor/preprints/endpoints, and grounds each challenge."
        ),
        producers=[
            "AgentCore Runtime (queued for high-tier facts after cross_paper_synthesis)",
            "Fact Challenge Delta Sweeper Lambda (weekly EventBridge check on FACT_WATCH#DUE)",
            "Edge BFF (on-demand user re-challenge via POST /api/feed/{fact_id}/challenge)",
        ],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="fact_challenger",
        target_action="challenge_facts",
        idempotency=(
            "Runs in a fresh runtimeSessionId per message; deduplicates FactChallengeEntry items "
            "by paper_id/DOI/title and advances next_challenge_after_ms in FACT_WATCH#DUE."
        ),
        retry_policy=(
            "Transient upstream failures return batchItemFailures for SQS redelivery (max 3 receives "
            "before DLQ)."
        ),
        chains_to=[],
        payload_schema={
            "task_type": '"challenge_facts"',
            "fact_id": "string (optional single fact ID)",
            "paper_id": "string (optional paper ID when challenging a paper)",
            "user_id": "string (Cognito sub or background)",
            "include_external": "bool (default true)",
            "trigger": '"initial" | "new_library_paper" | "scheduled_delta" | "user_requested"',
            "delta_only": "bool (default false; true for scheduled delta checks)",
        },
    ),
]


REFERENCE_CRAWL_QUEUE_EVENT_TYPES: list[QueueEventTypeSpec] = [
    QueueEventTypeSpec(
        task_type="crawl_references",
        display_name="Crawl Paper References",
        description=(
            "Extracts cited papers from a newly ingested seed paper using reference_crawler_agent, "
            "filters out papers already in the shared library, atomically deduplicates against "
            "BATCHJOB_DEDUP#<job_id>, reserves active_count budget slots, persists ITEM# rows, "
            "and fans out staggered acquire_paper messages onto this dedicated crawl queue. "
            "Unlimited crawl jobs can be queued without skipping."
        ),
        producers=[
            "Edge BFF (auto-crawl after paper upload/link, or manual /papers/{id}/crawl-references)",
            "Batch Ingestion Worker Lambda (next hop after acquire_paper saves a paper at depth < max_depth)",
        ],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="reference_crawler_agent",
        target_action="crawl_references",
        idempotency=(
            "Atomic claim via PK=BATCHJOB_CRAWLED#<job_id> (ConditionExpression: attribute_not_exists) "
            "+ PK=BATCHJOB_DEDUP#<job_id> per normalized DOI/arXiv/URL/title + cancellation/budget short-circuit."
        ),
        retry_policy=(
            "Releases claim on transient failures so SQS retry can re-run cleanly; marks skipped on "
            "cancelled/budget-exhausted jobs; max 3 receives before shared DLQ."
        ),
        chains_to=["acquire_paper (1 staggered message on reference_crawl_queue per newly discovered paper)"],
        payload_schema={
            "task_type": '"crawl_references"',
            "job_id": "string (BatchIngestionJob ID)",
            "paper_id": "string (seed paper ID)",
            "user_id": "string (Cognito sub)",
            "depth": "int (current hop depth)",
            "max_depth": "int (configured hop cap, default 1)",
            "max_papers": "int (job paper budget, default 200)",
            "max_refs_per_paper": "int (per-paper ref cap, default 200)",
        },
    ),
    QueueEventTypeSpec(
        task_type="acquire_paper",
        display_name="Acquire Crawled Reference Paper",
        description=(
            "Downloads, verifies Page 1 via Gemini Decision 2, parses PDF/text, chunks & embeds "
            "into Qdrant Cloud + DynamoDB + S3 for a paper discovered by crawl_references. Runs on "
            "the dedicated 2-worker crawl lane so deep backlogs never block fast-lane fact extraction "
            "or new uploads."
        ),
        producers=[
            "Batch Ingestion Worker Lambda (staggered 12s fan-out from crawl_references)",
        ],
        consumer="Batch Ingestion Worker Lambda (paper-qa-{env}-batch-ingestion-worker)",
        target_agent="paper_download_agent",
        target_action="acquire_paper",
        idempotency=(
            "O(1) library duplicate check (DOI/arXiv/title) + conditional DynamoDB ITEM# status update "
            "+ atomic active_count release on failed/rejected/paywalled/duplicate terminal states."
        ),
        retry_policy=(
            "Transient AWS/LLM throttling errors return batchItemFailures for SQS retry (up to 3 receives "
            "before shared DLQ). Non-transient paper failures mark the job item failed and ack the message."
        ),
        chains_to=[
            "crawl_references (when depth < max_depth on reference_crawl_queue)",
            "extract_facts (on newly saved paper via fast-lane ingestion_queue)",
        ],
        payload_schema={
            "task_type": '"acquire_paper"',
            "job_id": "string (BatchIngestionJob ID)",
            "item_id": "string (BatchPaperItem ID)",
            "user_id": "string (Cognito sub)",
            "url": "string (optional PDF or landing URL)",
            "title": "string (paper title)",
            "authors": "string (optional authors)",
            "doi": "string (optional DOI)",
            "depth": "int (1..N for crawled references)",
            "job_type": '"reference_crawl"',
        },
    ),
]


DLQ_EVENT_TYPES: list[QueueEventTypeSpec] = [
    QueueEventTypeSpec(
        task_type="dead_letter_message",
        display_name="Failed Ingestion / Crawl Message (3+ Retries)",
        description=(
            "Any SQS message from the fast-lane ingestion queue or dedicated reference crawl queue "
            "(acquire_paper, crawl_references, extract_facts, cross_paper_synthesis, or challenge_facts) "
            "that failed processing 3 consecutive times (for example due to persistent downstream outage, "
            "malformed payload, or repeated Lambda timeouts). Retained for 14 days for forensic inspection and replay."
        ),
        producers=[
            "Amazon SQS Redrive Policy (paper-qa-{env}-ingestion-queue after maxReceiveCount=3)",
            "Amazon SQS Redrive Policy (paper-qa-{env}-reference-crawl-queue after maxReceiveCount=3)",
        ],
        consumer="Manual operator inspection / redrive (no automated consumer)",
        target_agent="n/a",
        target_action="n/a",
        idempotency="Retained 14 days (1,209,600 s); safe to redrive because all worker handlers are idempotent.",
        retry_policy="Terminal dead-letter queue — messages expire after 14 days unless redriven.",
        chains_to=[],
        payload_schema={
            "original_body": "JSON payload of acquire_paper | crawl_references | extract_facts | cross_paper_synthesis | challenge_facts",
            "ApproximateReceiveCount": "string (>= 3)",
        },
    ),
]


def _read_sqs_attributes(sqs_client: Any | None, queue_url: str) -> QueueLiveMetrics:
    if not sqs_client or not queue_url:
        return QueueLiveMetrics(available=False)
    try:
        resp = sqs_client.get_queue_attributes(
            QueueUrl=queue_url,
            AttributeNames=["All"],
        )
        attrs = resp.get("Attributes") or {}
        max_receive_count: int | None = None
        redrive_target_arn: str | None = None
        raw_redrive = attrs.get("RedrivePolicy")
        if isinstance(raw_redrive, str) and raw_redrive.strip():
            try:
                parsed = json.loads(raw_redrive)
                if isinstance(parsed, dict):
                    if parsed.get("maxReceiveCount") is not None:
                        max_receive_count = int(parsed["maxReceiveCount"])
                    if parsed.get("deadLetterTargetArn"):
                        redrive_target_arn = str(parsed["deadLetterTargetArn"])
            except Exception:
                pass
        return QueueLiveMetrics(
            available=True,
            messages_visible=int(attrs.get("ApproximateNumberOfMessages", 0)),
            messages_in_flight=int(attrs.get("ApproximateNumberOfMessagesNotVisible", 0)),
            messages_delayed=int(attrs.get("ApproximateNumberOfMessagesDelayed", 0)),
            visibility_timeout_s=(
                int(attrs["VisibilityTimeout"]) if "VisibilityTimeout" in attrs else None
            ),
            retention_period_s=(
                int(attrs["MessageRetentionPeriod"]) if "MessageRetentionPeriod" in attrs else None
            ),
            delay_seconds=int(attrs["DelaySeconds"]) if "DelaySeconds" in attrs else None,
            max_receive_count=max_receive_count,
            redrive_target_arn=redrive_target_arn,
            queue_arn=str(attrs.get("QueueArn") or "") or None,
        )
    except Exception as exc:
        logger.warning("Failed reading SQS attributes for %s: %s", queue_url, exc)
        return QueueLiveMetrics(available=False, error=f"{type(exc).__name__}: {exc}")


def _derive_dlq_url(ingestion_queue_url: str, explicit_dlq_url: str = "") -> str:
    if explicit_dlq_url.strip():
        return explicit_dlq_url.strip()
    base = (ingestion_queue_url or "").strip()
    if base.endswith("-ingestion-queue"):
        return f"{base[:-len('-ingestion-queue')]}-ingestion-dlq"
    return ""


def build_message_queues_overview(
    *,
    environment: str,
    aws_region: str,
    ingestion_queue_url: str = "",
    ingestion_dlq_url: str = "",
    reference_crawl_queue_url: str = "",
    max_concurrency: int = 3,
    crawl_max_concurrency: int = 2,
    sqs_client: Any | None = None,
    batch_jobs: BatchJobStore | None = None,
) -> MessageQueuesOverviewResponse:
    """Build the complete live Message Queues topology and event catalog."""
    env_label = (environment or "dev").strip() or "dev"
    prefix = f"paper-qa-{env_label}"
    main_url = (ingestion_queue_url or "").strip()
    crawl_url = (reference_crawl_queue_url or "").strip()
    dlq_url = _derive_dlq_url(main_url, ingestion_dlq_url)
    is_sqs_active = bool(main_url)
    is_crawl_sqs_active = bool(crawl_url)

    main_metrics = _read_sqs_attributes(sqs_client, main_url) if is_sqs_active else QueueLiveMetrics()
    crawl_metrics = (
        _read_sqs_attributes(sqs_client, crawl_url) if is_crawl_sqs_active else QueueLiveMetrics()
    )
    dlq_metrics = _read_sqs_attributes(sqs_client, dlq_url) if dlq_url else QueueLiveMetrics()

    # Format consumer label with active environment
    formatted_main_events = [
        ev.model_copy(
            update={"consumer": ev.consumer.replace("{env}", env_label)}
        )
        for ev in INGESTION_QUEUE_EVENT_TYPES
    ]
    formatted_crawl_events = [
        ev.model_copy(
            update={"consumer": ev.consumer.replace("{env}", env_label)}
        )
        for ev in REFERENCE_CRAWL_QUEUE_EVENT_TYPES
    ]
    formatted_dlq_events = [
        ev.model_copy(
            update={
                "producers": [p.replace("{env}", env_label) for p in ev.producers],
            }
        )
        for ev in DLQ_EVENT_TYPES
    ]

    queues: list[MessageQueueSpec] = [
        MessageQueueSpec(
            queue_id="ingestion_queue",
            name=f"{prefix}-ingestion-queue",
            service="SQS",
            kind="sqs_standard",
            status="active" if is_sqs_active else "local_fallback",
            description=(
                "Fast-lane asynchronous work queue for single-paper uploads/links, "
                "reading-list batches, async fact extraction, cross-paper synthesis, "
                "and adversarial fact challenges — isolated from reference-crawl backlogs."
            ),
            queue_url=main_url,
            encryption="SQS-managed SSE + HTTPS enforced (enforce_ssl=True)",
            configured_visibility_timeout_s=360,
            configured_retention_days=4,
            configured_max_receive_count=3,
            dlq_id="ingestion_dlq",
            producers=[
                "Edge BFF (Rust Lambda)",
                "AgentCore Runtime (paper_agent / tools)",
                "Fact Challenge Delta Sweeper Lambda",
            ],
            consumers=[
                f"Batch Ingestion Worker Lambda ({prefix}-batch-ingestion-worker)",
            ],
            concurrency_note=(
                f"EventSourceMapping: batch_size=1, max_concurrency={max_concurrency}, "
                "report_batch_item_failures=True (partial batch retry)."
            ),
            event_types=formatted_main_events,
            live_metrics=main_metrics,
        ),
        MessageQueueSpec(
            queue_id="reference_crawl_queue",
            name=f"{prefix}-reference-crawl-queue",
            service="SQS",
            kind="sqs_standard",
            status="active" if is_crawl_sqs_active else "local_fallback",
            description=(
                "Dedicated unbounded backlog queue for reference-crawl jobs and crawl-discovered "
                "paper acquisitions. Accepts unlimited pending crawl jobs (14-day retention) and "
                f"drains them steadily through {crawl_max_concurrency} concurrent Lambda workers "
                "without starving fast-lane ingestion or fact extraction."
            ),
            queue_url=crawl_url,
            encryption="SQS-managed SSE + HTTPS enforced (enforce_ssl=True)",
            configured_visibility_timeout_s=360,
            configured_retention_days=14,
            configured_max_receive_count=3,
            dlq_id="ingestion_dlq",
            producers=[
                "Edge BFF (auto-crawl & manual /papers/{id}/crawl-references)",
                f"Batch Ingestion Worker Lambda ({prefix}-batch-ingestion-worker)",
            ],
            consumers=[
                f"Batch Ingestion Worker Lambda ({prefix}-batch-ingestion-worker)",
            ],
            concurrency_note=(
                f"EventSourceMapping: batch_size=1, max_concurrency={crawl_max_concurrency}, "
                "report_batch_item_failures=True — unlimited pending jobs queued in SQS (14-day retention)."
            ),
            event_types=formatted_crawl_events,
            live_metrics=crawl_metrics,
        ),
        MessageQueueSpec(
            queue_id="ingestion_dlq",
            name=f"{prefix}-ingestion-dlq",
            service="SQS",
            kind="sqs_dlq",
            status="active" if (is_sqs_active or is_crawl_sqs_active) else "local_fallback",
            description=(
                "Shared Dead-Letter Queue capturing any fast-lane ingestion or reference-crawl "
                "message that failed 3 consecutive processing attempts. Monitors for retry storms "
                "and allows safe manual replay after root-cause fixes."
            ),
            queue_url=dlq_url,
            encryption="SQS-managed SSE + HTTPS enforced (enforce_ssl=True)",
            configured_retention_days=14,
            producers=[
                f"Redrive policy from {prefix}-ingestion-queue (maxReceiveCount=3)",
                f"Redrive policy from {prefix}-reference-crawl-queue (maxReceiveCount=3)",
            ],
            consumers=["Operator inspection & redrive (no automated consumer)"],
            concurrency_note="Zero automated polling; zero idle compute cost.",
            event_types=formatted_dlq_events,
            live_metrics=dlq_metrics,
        ),
        MessageQueueSpec(
            queue_id="sns_topics",
            name="Amazon SNS Topics",
            service="SNS",
            kind="sns_topic",
            status="not_provisioned",
            description=(
                "No SNS topics are provisioned in this stack. All background fan-out dispatches "
                "directly to Amazon SQS to avoid extra pub/sub hops and keep AWS spend minimal."
            ),
            producers=[],
            consumers=[],
            concurrency_note="0 topics deployed.",
            event_types=[],
        ),
        MessageQueueSpec(
            queue_id="eventbridge_buses",
            name="Amazon EventBridge Buses",
            service="EventBridge",
            kind="eventbridge_bus",
            status="not_provisioned",
            description=(
                "No custom EventBridge event buses or scheduled rules are provisioned. "
                "All async pipelines are explicitly triggered by user actions or worker hops via SQS."
            ),
            producers=[],
            consumers=[],
            concurrency_note="0 custom buses / rules deployed.",
            event_types=[],
        ),
        MessageQueueSpec(
            queue_id="dynamodb_streams",
            name="Amazon DynamoDB Streams",
            service="DynamoDB Streams",
            kind="dynamodb_stream",
            status="not_provisioned",
            description=(
                "DynamoDB Streams are intentionally disabled on both paper-qa tables "
                "(StreamSpecification absent) so ingestion and fact-extraction triggers stay "
                "explicit, idempotent, and bounded on SQS."
            ),
            producers=[],
            consumers=[],
            concurrency_note="0 streams enabled.",
            event_types=[],
        ),
    ]

    timeout_chain = [
        TimeoutChainStep(
            component="AgentCore Action",
            setting="download / crawl action deadline",
            timeout_s=220,
            role="Innermost LLM + PDF acquisition deadline inside AgentCore Runtime.",
        ),
        TimeoutChainStep(
            component="Worker HTTP Client",
            setting="botocore read_timeout",
            timeout_s=240,
            role="Lambda boto3 read timeout waiting for AgentCore Runtime response.",
        ),
        TimeoutChainStep(
            component="Lambda Worker",
            setting="Function Timeout",
            timeout_s=300,
            role="AWS Lambda execution limit (leaves 60s headroom for DynamoDB cleanup & SQS fan-out).",
        ),
        TimeoutChainStep(
            component="SQS Visibility Timeout",
            setting="VisibilityTimeout",
            timeout_s=360,
            role="Outermost lease window (>= Lambda timeout) preventing duplicate in-flight delivery.",
        ),
    ]

    recent_jobs: list[RecentQueueJobSummary] = []
    if batch_jobs is not None:
        try:
            jobs = batch_jobs.list_jobs(limit=25)
            for job in jobs:
                completed_count = int(getattr(job, "saved_count", 0) or 0) + int(
                    getattr(job, "duplicate_count", 0) or 0
                )
                failed_count = (
                    int(getattr(job, "failed_count", 0) or 0)
                    + int(getattr(job, "rejected_count", 0) or 0)
                    + int(getattr(job, "paywalled_count", 0) or 0)
                )
                recent_jobs.append(
                    RecentQueueJobSummary(
                        job_id=job.job_id,
                        job_type=str(getattr(job, "job_type", "reading_list") or "reading_list"),
                        status=str(job.status),
                        user_id=str(getattr(job, "user_id", "") or ""),
                        seed_title=str(
                            getattr(job, "seed_paper_title", "")
                            or getattr(job, "filename", "")
                            or ""
                        ),
                        total=int(getattr(job, "total_items", 0) or 0),
                        queued=int(getattr(job, "queued_count", 0) or 0),
                        running=int(getattr(job, "processing_count", 0) or 0),
                        completed=completed_count,
                        failed=failed_count,
                        created_at_ms=int(job.created_at_ms),
                        updated_at_ms=int(job.updated_at_ms),
                    )
                )
        except Exception as exc:
            logger.warning("Failed loading recent queue jobs: %s", exc)

    return MessageQueuesOverviewResponse(
        environment=env_label,
        aws_region=aws_region,
        async_mode="sqs_lambda" if is_sqs_active else "local_background_tasks",
        queues=queues,
        timeout_chain=timeout_chain,
        recent_jobs=recent_jobs,
    )


__all__ = [
    "MessageQueueSpec",
    "MessageQueuesOverviewResponse",
    "QueueEventTypeSpec",
    "QueueLiveMetrics",
    "RecentQueueJobSummary",
    "TimeoutChainStep",
    "build_message_queues_overview",
]

"""Unified End-to-End Timeline merging ExecutionTraceRecord events with CloudWatch Logs."""

from __future__ import annotations

import datetime
import re
from typing import Any, Literal

import boto3
from pydantic import BaseModel, Field

from paper_core.traces import ExecutionTraceRecord

TimelineSource = Literal["BFF ECS", "AgentCore", "Batch Worker", "Decision 1", "Tool", "Trace"]
TimelineLevel = Literal["info", "warn", "error"]

_PING_PATTERNS = ('"GET /ping', "GET /ping HTTP", "/ping HTTP/1.1")
_HTTP_ERROR_RE = re.compile(r'"\s+(5\d{2}|4\d{2})\s+')
_TRACEBACK_LINE_RE = re.compile(r'^(Traceback \(most recent call last\):|\s+File\s+"|\s+\^+|  \s+)')
_SKIP_TRACE_EVENTS = {
    "BeforeInvocationEvent",
    "MessageAddedEvent",
    "BeforeModelCallEvent",
    "AfterModelCallEvent",
    "BeforeToolsEvent",
    "BeforeToolCallEvent",
    "AfterToolCallEvent",
    "AfterToolsEvent",
    "ThinkingStep",
}


class TimelineEntry(BaseModel):
    """Single row in the unified End-to-End Timeline (Trace + CloudWatch Logs)."""

    timestamp_ms: int
    time_utc: str
    offset_ms: int
    source: TimelineSource
    level: TimelineLevel = "info"
    event: str
    details: str | None = None


class TraceTimelineResponse(BaseModel):
    """Unified chronological timeline for a single execution trace."""

    trace_id: str
    action: str
    status: str
    started_at_ms: int
    duration_ms: int
    cloudwatch_enabled: bool = False
    cloudwatch_log_groups: list[str] = Field(default_factory=list)
    cloudwatch_error: str | None = None
    entries: list[TimelineEntry] = Field(default_factory=list)


def _format_utc(ms: int) -> str:
    dt = datetime.datetime.fromtimestamp(ms / 1000.0, tz=datetime.UTC)
    return dt.strftime("%H:%M:%S.%f")[:-3]


def _extract_runtime_id_from_arn(agent_runtime_arn: str) -> str | None:
    """Extract the runtime ID segment from an AgentCore runtime ARN, if present."""
    arn = (agent_runtime_arn or "").strip()
    if not arn:
        return None
    if ":runtime/" in arn:
        return arn.split(":runtime/", 1)[1].split("/", 1)[0].strip() or None
    return None


def _trace_event_to_entry(
    trace: ExecutionTraceRecord, ev: dict[str, Any], cycle_counter: dict[str, int]
) -> TimelineEntry | None:
    name = str(ev.get("event_name") or "")
    if name in _SKIP_TRACE_EVENTS:
        # Surface model/tool exceptions even on skipped hook events.
        details_dict = ev.get("details") or {}
        if not details_dict.get("has_exception") and details_dict.get("status") != "error":
            return None

    offset_ms = int(round(float(ev.get("timestamp_ms") or 0)))
    ts_ms = trace.started_at_ms + offset_ms
    agent_name = str(ev.get("agent_name") or "")
    layer = str(ev.get("layer") or "")
    d = ev.get("details") or {}

    if name in ("FactVerification", "FactVerificationFallback"):
        model_id = d.get("model_id") or "gemini-decision-2"
        lat_ms = d.get("latency_ms")
        lat_str = f", {lat_ms / 1000:.2f}s" if isinstance(lat_ms, (int, float)) else ""
        ctx = str(d.get("context") or "").strip()
        ctx_str = f" [{ctx[:60]}]" if ctx else ""
        if name == "FactVerificationFallback":
            err = str(d.get("error") or "verification unavailable")[:180]
            return TimelineEntry(
                timestamp_ms=ts_ms,
                time_utc=_format_utc(ts_ms),
                offset_ms=offset_ms,
                source="Decision 1",
                level="warn",
                event=f"FactVerificationFallback{ctx_str}: {err}",
            )
        verified = int(d.get("verified_count") or 0)
        total = int(d.get("total_claims") or 0)
        rejected = int(d.get("rejected_count") or 0)
        avg_p = d.get("avg_support_probability")
        avg_str = f", avg_p={float(avg_p):.2f}" if isinstance(avg_p, (int, float)) else ""
        rej_str = f", {rejected} rejected" if rejected else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Decision 1",
            level="info",
            event=f"FactVerification ({model_id}{lat_str}){ctx_str}: {verified}/{total} verified{rej_str}{avg_str}",
        )

    if name == "FactExtraction":
        created = int(d.get("facts_created") or 0)
        verified = int(d.get("facts_verified") or 0)
        rejected = int(d.get("facts_rejected") or 0)
        title = str(d.get("title") or d.get("paper_id") or "paper")[:80]
        lat_ms = d.get("latency_ms")
        lat_str = f", {lat_ms / 1000:.2f}s" if isinstance(lat_ms, (int, float)) else ""
        rej_str = f", {rejected} rejected" if rejected else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="info",
            event=f"FactExtraction: {created} fact(s) extracted ({verified} verified{rej_str}) for '{title}'{lat_str}",
        )

    if name == "FactExtractionEnqueued":
        title = str(d.get("title") or d.get("paper_id") or "paper")[:80]
        pid = str(d.get("paper_id") or "")
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="info",
            event=f"FactExtractionEnqueued: queued async extraction for '{title}' ({pid})",
        )

    if name == "CrossPaperFactSynthesis":
        combined = int(d.get("combined_facts_created") or 0)
        others = d.get("other_papers_considered") or []
        other_cnt = len(others) if isinstance(others, list) else int(d.get("retrieved_candidate_count") or 0)
        superseded = d.get("superseded_fact_ids") or []
        sup_cnt = len(superseded) if isinstance(superseded, list) else 0
        lat_ms = d.get("latency_ms")
        lat_str = f" ({lat_ms / 1000:.2f}s)" if isinstance(lat_ms, (int, float)) else ""
        sup_str = f", {sup_cnt} superseded" if sup_cnt else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="info",
            event=f"CrossPaperFactSynthesis: {combined} combined fact(s) across {other_cnt} related paper(s){sup_str}{lat_str}",
        )

    if name == "ReferenceCrawlDiscovered":
        count = int(d.get("discovered_count") or 0)
        seed_title = str(d.get("seed_paper_title") or d.get("seed_paper_id") or "paper")[:80]
        depth = d.get("depth")
        depth_str = f"depth={depth}" if depth is not None else ""
        lat_ms = d.get("latency_ms")
        lat_str = f"{lat_ms / 1000:.2f}s" if isinstance(lat_ms, (int, float)) else ""
        meta_bits = ", ".join(b for b in (depth_str, lat_str) if b)
        suffix = f" ({meta_bits})" if meta_bits else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="info",
            event=f"ReferenceCrawlDiscovered: {count} reference(s) found from '{seed_title}'{suffix}",
        )

    if agent_name == "decision_model" or name.startswith(("IngestionGate", "QueryRouter", "ClaimVerification")):
        verdict = d.get("verdict") or d.get("route") or d.get("action") or ""
        model_id = d.get("model_id") or "gemini-decision-2"
        lat_ms = d.get("latency_ms")
        lat_str = f", {lat_ms / 1000:.2f}s" if isinstance(lat_ms, (int, float)) else ""
        parts: list[str] = []
        if isinstance(d.get("is_research_paper_prob"), (int, float)):
            parts.append(f"is_research_paper={d['is_research_paper_prob']:.2f}")
        if isinstance(d.get("is_paywalled_prob"), (int, float)):
            parts.append(f"paywalled={d['is_paywalled_prob']:.2f}")
        if d.get("source_name"):
            parts.append(f"source={d['source_name']}")
        if isinstance(d.get("prompt_injection_prob"), (int, float)):
            parts.append(f"injection={d['prompt_injection_prob']:.2f}")
        if isinstance(d.get("harmful_behavior_prob"), (int, float)):
            parts.append(f"harmful={d['harmful_behavior_prob']:.2f}")
        if isinstance(d.get("supported_count"), int) and isinstance(d.get("total_claims"), int):
            parts.append(f"supported={d['supported_count']}/{d['total_claims']}")
        if d.get("image_kind"):
            parts.append(f"image_kind={d['image_kind']}")
        extra = f" ({', '.join(parts)})" if parts else ""
        verdict_str = f" -> {verdict}" if verdict else ""
        level: TimelineLevel = (
            "warn"
            if "fallback" in name.lower()
            or "blocked" in name.lower()
            or verdict
            in (
                "reject",
                "reject_not_paper",
                "reject_paywalled",
                "reject_prompt_injection",
                "reject_harmful",
                "error_blocked",
            )
            else "info"
        )
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Decision 1",
            level=level,
            event=f"{name} ({model_id}{lat_str}){verdict_str}{extra}",
        )

    if name == "InvokeModelStage.Start":
        cycle_counter["cycle"] += 1
        c = cycle_counter["cycle"]
        tool_cnt = d.get("tool_count")
        sys_chars = d.get("system_prompt_chars")
        meta = []
        if tool_cnt is not None:
            meta.append(f"{tool_cnt} tools")
        if sys_chars is not None:
            meta.append(f"{int(sys_chars):,}-char system prompt")
        suffix = f" ({', '.join(meta)})" if meta else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="AgentCore",
            level="info",
            event=f"Cycle {c} InvokeModelStage.Start{suffix}",
        )

    if name == "InvokeModelStage.End":
        c = max(1, cycle_counter["cycle"])
        dur_ms = d.get("duration_ms")
        dur_str = f" ({dur_ms / 1000:.2f}s)" if isinstance(dur_ms, (int, float)) else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="AgentCore",
            level="info",
            event=f"Cycle {c} InvokeModelStage.End{dur_str}",
        )

    if name == "ExecuteToolStage.Start":
        tname = d.get("tool_name") or "tool"
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="info",
            event=f"{tname} tool started",
        )

    if name == "ExecuteToolStage.End":
        tname = d.get("tool_name") or "tool"
        dur_ms = d.get("duration_ms")
        dur_str = f" ({dur_ms / 1000:.2f}s)" if isinstance(dur_ms, (int, float)) else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="info",
            event=f"{tname} completed{dur_str}",
        )

    if layer == "tool":
        warn_cnt = int(d.get("warnings") or 0)
        summary_parts = []
        if d.get("paper_id"):
            summary_parts.append(f"paper_id={d['paper_id']}")
        if d.get("visual_assets") is not None:
            summary_parts.append(f"visual_assets={d['visual_assets']}")
        if warn_cnt:
            summary_parts.append(f"warnings={warn_cnt}")
        if d.get("title"):
            summary_parts.append(f"title={str(d['title'])[:80]}")
        suffix = f" ({', '.join(summary_parts)})" if summary_parts else ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="Tool",
            level="warn" if warn_cnt > 0 else "info",
            event=f"{name}{suffix}",
        )

    if name == "AfterInvocationEvent":
        stop = d.get("stop_reason") or ""
        return TimelineEntry(
            timestamp_ms=ts_ms,
            time_utc=_format_utc(ts_ms),
            offset_ms=offset_ms,
            source="AgentCore",
            level="error" if trace.status == "error" else "info",
            event=f"AfterInvocationEvent ({stop})" if stop else "AfterInvocationEvent",
        )

    level_fallback: TimelineLevel = "error" if d.get("has_exception") or d.get("status") == "error" else "info"
    return TimelineEntry(
        timestamp_ms=ts_ms,
        time_utc=_format_utc(ts_ms),
        offset_ms=offset_ms,
        source="Trace",
        level=level_fallback,
        event=f"{name}: {d}" if d else name,
    )


def _classify_log_level(msg: str) -> TimelineLevel:
    lower = msg.lower()
    if any(k in lower for k in ("traceback", "storageerror", "exception", "error:", "critical", "fatal")):
        return "error"
    m = _HTTP_ERROR_RE.search(msg)
    if m:
        code = int(m.group(1))
        return "error" if code >= 500 else "warn"
    if any(k in lower for k in ("warning", "shutting down", "fallback", "falling back", "temporarily unavailable", "503", "502", "504")):
        return "warn"
    return "info"


_NOISE_LOG_PATTERNS = (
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
    '"GET /api/traces',
    '"GET /api/ingestion-jobs',
    '"GET /api/rag-evals',
    '"GET /api/config',
    '"GET /api/feed',
)


def _is_noisy_cloudwatch_line(msg: str) -> bool:
    stripped = msg.strip()
    if not stripped or stripped in ("results.", "INFO", "WARNING"):
        return True
    if any(pat in stripped for pat in _PING_PATTERNS):
        return True
    return any(pat in stripped for pat in _NOISE_LOG_PATTERNS)


def _parse_cloudwatch_events(
    raw_events: list[dict[str, Any]],
    *,
    source: TimelineSource,
    started_at_ms: int,
) -> list[TimelineEntry]:
    """Convert raw CloudWatch filter_log_events entries into grouped TimelineEntries."""
    entries: list[TimelineEntry] = []
    i = 0
    n = len(raw_events)
    while i < n:
        ev = raw_events[i]
        msg = str(ev.get("message") or "").strip()
        ts_ms = int(ev.get("timestamp") or started_at_ms)
        if _is_noisy_cloudwatch_line(msg):
            i += 1
            continue

        # Collapse multi-line Python tracebacks emitted as consecutive log events at ~the same ms
        if i + 1 < n and str(raw_events[i + 1].get("message") or "").startswith("Traceback (most recent call last):"):
            tb_lines = [msg]
            j = i + 1
            while j < n:
                nxt = str(raw_events[j].get("message") or "").rstrip()
                nxt_ts = int(raw_events[j].get("timestamp") or ts_ms)
                if abs(nxt_ts - ts_ms) > 2000:
                    break
                tb_lines.append(nxt)
                j += 1
                # Stop once we reach the final exception line (non-indented line after Traceback)
                if j > i + 2 and not _TRACEBACK_LINE_RE.match(nxt) and nxt.strip():
                    break
            headline = tb_lines[-1].strip() if len(tb_lines) > 1 else msg
            combined_event = f"{msg} -> {headline}" if headline != msg else msg
            entries.append(
                TimelineEntry(
                    timestamp_ms=ts_ms,
                    time_utc=_format_utc(ts_ms),
                    offset_ms=ts_ms - started_at_ms,
                    source=source,
                    level="error" if "falling back" not in msg.lower() else "warn",
                    event=combined_event[:320],
                    details="\n".join(tb_lines)[:4000],
                )
            )
            i = j
            continue

        # Skip standalone traceback frames if already orphaned
        if msg.startswith("Traceback (most recent call last):"):
            tb_lines = [msg]
            j = i + 1
            while j < n:
                nxt = str(raw_events[j].get("message") or "").rstrip()
                nxt_ts = int(raw_events[j].get("timestamp") or ts_ms)
                if abs(nxt_ts - ts_ms) > 2000:
                    break
                tb_lines.append(nxt)
                j += 1
                if not _TRACEBACK_LINE_RE.match(nxt) and nxt.strip():
                    break
            entries.append(
                TimelineEntry(
                    timestamp_ms=ts_ms,
                    time_utc=_format_utc(ts_ms),
                    offset_ms=ts_ms - started_at_ms,
                    source=source,
                    level="error",
                    event=tb_lines[-1].strip()[:320],
                    details="\n".join(tb_lines)[:4000],
                )
            )
            i = j
            continue

        # Collapse uvicorn shutdown sequence into one concise warning
        if msg in ("INFO:     Waiting for application shutdown.", "INFO:     Finished server process [1]"):
            i += 1
            continue

        # Clean up uvicorn INFO prefix for readability
        clean = re.sub(r"^INFO:\s+\d+\.\d+\.\d+\.\d+:\d+\s+-\s+", "", msg)
        entries.append(
            TimelineEntry(
                timestamp_ms=ts_ms,
                time_utc=_format_utc(ts_ms),
                offset_ms=ts_ms - started_at_ms,
                source=source,
                level=_classify_log_level(msg),
                event=clean[:320],
                details=msg if len(msg) > 320 else None,
            )
        )
        i += 1
    return entries


def _resolve_agentcore_log_groups(
    logs_client: Any,
    *,
    prefix: str,
    agent_runtime_arn: str,
) -> list[str]:
    runtime_id = _extract_runtime_id_from_arn(agent_runtime_arn)
    search_prefix = f"{prefix.rstrip('/')}/{runtime_id}" if (prefix and runtime_id) else prefix
    if not search_prefix:
        return []
    try:
        resp = logs_client.describe_log_groups(logGroupNamePrefix=search_prefix, limit=10)
    except Exception:
        return []
    groups = [
        str(g["logGroupName"])
        for g in resp.get("logGroups", [])
        if g.get("logGroupName")
    ]
    return groups[:3]


def build_trace_timeline(
    trace: ExecutionTraceRecord,
    *,
    logs_client: Any | None = None,
    region_name: str = "us-east-1",
    bff_log_group: str = "",
    agentcore_log_group_prefix: str = "",
    batch_worker_log_group: str = "",
    agent_runtime_arn: str = "",
    include_cloudwatch: bool = True,
    pre_window_ms: int = 15_000,
    post_window_ms: int = 30_000,
) -> TraceTimelineResponse:
    """Build a unified End-to-End Timeline merging trace events and CloudWatch Logs."""
    import os

    effective_batch_worker_lg = (
        batch_worker_log_group or os.getenv("BATCH_WORKER_LOG_GROUP_NAME", "")
    ).strip()

    entries: list[TimelineEntry] = [
        TimelineEntry(
            timestamp_ms=trace.started_at_ms,
            time_utc=_format_utc(trace.started_at_ms),
            offset_ms=0,
            source="AgentCore",
            level="info",
            event=f"Trace {trace.trace_id} started ({trace.action})",
        )
    ]

    cycle_counter = {"cycle": 0}
    for ev in trace.events:
        mapped = _trace_event_to_entry(trace, ev, cycle_counter)
        if mapped is not None:
            entries.append(mapped)

    cw_enabled = False
    cw_groups: list[str] = []
    cw_error: str | None = None

    wants_cw = include_cloudwatch and bool(
        bff_log_group or agentcore_log_group_prefix or effective_batch_worker_lg
    )
    if wants_cw:
        try:
            client = logs_client or boto3.client("logs", region_name=region_name)
            win_start = max(0, trace.started_at_ms - pre_window_ms)
            win_end = trace.started_at_ms + max(trace.duration_ms, 1000) + post_window_ms

            targets: list[tuple[str, TimelineSource]] = []
            if bff_log_group:
                targets.append((bff_log_group, "BFF ECS"))
            if agentcore_log_group_prefix:
                for lg in _resolve_agentcore_log_groups(
                    client,
                    prefix=agentcore_log_group_prefix,
                    agent_runtime_arn=agent_runtime_arn,
                ):
                    targets.append((lg, "AgentCore"))
            if effective_batch_worker_lg:
                targets.append((effective_batch_worker_lg, "Batch Worker"))

            for lg_name, src in targets:
                try:
                    resp = client.filter_log_events(
                        logGroupName=lg_name,
                        startTime=win_start,
                        endTime=win_end,
                        limit=150,
                    )
                    cw_enabled = True
                    cw_groups.append(lg_name)
                    entries.extend(
                        _parse_cloudwatch_events(
                            resp.get("events", []),
                            source=src,
                            started_at_ms=trace.started_at_ms,
                        )
                    )
                except Exception as exc:
                    cw_error = f"{lg_name}: {exc}"
        except Exception as exc:
            cw_error = str(exc)

    entries.sort(key=lambda e: (e.timestamp_ms, 0 if e.source == "BFF ECS" else 1))

    return TraceTimelineResponse(
        trace_id=trace.trace_id,
        action=trace.action,
        status=trace.status,
        started_at_ms=trace.started_at_ms,
        duration_ms=trace.duration_ms,
        cloudwatch_enabled=cw_enabled,
        cloudwatch_log_groups=cw_groups,
        cloudwatch_error=cw_error,
        entries=entries,
    )

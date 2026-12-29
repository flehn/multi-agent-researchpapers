import { DragEvent, FormEvent, RefObject, useEffect, useState } from "react";
import {
  BatchIngestionJob,
  BatchPaperItem,
  IngestionStreamEvent,
  IngestionTodoItem,
  PaperMetadata,
} from "../lib/api";
import { InlineMarkdown } from "./MarkdownText";

export type IngestionStepStatus = "pending" | "active" | "done" | "error";

export interface IngestionStep {
  id: "transfer" | "screen" | "analyze" | "index";
  label: string;
  status: IngestionStepStatus;
  detail?: string;
}

export interface IngestionToolEvent {
  id: string;
  name: string;
  label: string;
  detail?: string;
  status: "running" | "ok" | "error";
}

export interface IngestionLogEntry {
  id: string;
  timestampMs: number;
  message: string;
  tone?: "info" | "warn" | "ok" | "error";
}

export interface IngestionJobState {
  id: string;
  kind: "file" | "link";
  label: string;
  subtitle?: string;
  fileTypeBadge: string;
  previewUrl?: string;
  file?: File;
  url?: string;
  startedAtMs: number;
  finishedAtMs?: number;
  status: "running" | "queued" | "ingested" | "rejected" | "paywalled" | "failed" | "cancelled";
  progress: number;
  headline: string;
  subDetail?: string;
  uploadBytes?: { loaded: number; total: number; percent: number };
  steps: IngestionStep[];
  todos: IngestionTodoItem[];
  tools: IngestionToolEvent[];
  thinkingText: string;
  logs: IngestionLogEntry[];
  warnings: string[];
  savedPapers: PaperMetadata[];
  partial?: boolean;
  message?: string;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

function formatElapsed(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function getFileTypeBadge(file: File): string {
  const lower = file.name.toLowerCase();
  if (file.type === "application/pdf" || lower.endsWith(".pdf")) return "PDF";
  if (file.type.startsWith("image/") || /\.(png|jpe?g)$/.test(lower)) return "IMG";
  if (lower.endsWith(".md")) return "MD";
  if (lower.endsWith(".html") || lower.endsWith(".htm")) return "HTML";
  return "TXT";
}

function formatUrlHost(url: string): string {
  try {
    const parsed = new URL(url);
    return parsed.hostname.replace(/^www\./, "");
  } catch {
    return url.slice(0, 40);
  }
}

export function createInitialIngestionJob(
  params:
    | { kind: "file"; file: File; previewUrl?: string }
    | { kind: "link"; url: string }
): IngestionJobState {
  const now = Date.now();
  if (params.kind === "file") {
    return {
      id: crypto.randomUUID(),
      kind: "file",
      label: params.file.name,
      subtitle: formatBytes(params.file.size),
      fileTypeBadge: getFileTypeBadge(params.file),
      previewUrl: params.previewUrl,
      file: params.file,
      startedAtMs: now,
      status: "running",
      progress: 4,
      headline: "Preparing file upload...",
      steps: [
        { id: "transfer", label: "Upload", status: "active" },
        { id: "screen", label: "Parse & Screen", status: "pending" },
        { id: "analyze", label: "VLM Analysis", status: "pending" },
        { id: "index", label: "Save & Index", status: "pending" },
      ],
      todos: [],
      tools: [],
      thinkingText: "",
      logs: [{ id: crypto.randomUUID(), timestampMs: now, message: `Selected ${params.file.name} (${formatBytes(params.file.size)})` }],
      warnings: [],
      savedPapers: [],
    };
  }
  return {
    id: crypto.randomUUID(),
    kind: "link",
    label: formatUrlHost(params.url),
    subtitle: params.url,
    fileTypeBadge: "URL",
    url: params.url,
    startedAtMs: now,
    status: "running",
    progress: 8,
    headline: "Inspecting paper link...",
    steps: [
      { id: "transfer", label: "Inspect URL", status: "active" },
      { id: "screen", label: "Gatekeeper", status: "pending" },
      { id: "analyze", label: "Read & Analyze", status: "pending" },
      { id: "index", label: "Save & Index", status: "pending" },
    ],
    todos: [],
    tools: [],
    thinkingText: "",
    logs: [{ id: crypto.randomUUID(), timestampMs: now, message: `Inspecting ${params.url}` }],
    warnings: [],
    savedPapers: [],
  };
}

function advanceSteps(
  steps: IngestionStep[],
  activeId: IngestionStep["id"],
  detail?: string
): IngestionStep[] {
  const order: IngestionStep["id"][] = ["transfer", "screen", "analyze", "index"];
  const activeIdx = order.indexOf(activeId);
  return steps.map((step) => {
    const idx = order.indexOf(step.id);
    if (idx < activeIdx) {
      return { ...step, status: step.status === "error" ? "error" : "done" };
    }
    if (idx === activeIdx) {
      return {
        ...step,
        status: "active",
        detail: detail ?? step.detail,
      };
    }
    return step;
  });
}

function mapBackendStageToStep(stage: string): IngestionStep["id"] {
  if (stage === "uploading" || stage === "downloading_staged") return "transfer";
  if (stage === "parsing" || stage === "screening") return "screen";
  if (stage === "analyzing") return "analyze";
  return "index";
}

function appendLog(
  logs: IngestionLogEntry[],
  message: string,
  tone: IngestionLogEntry["tone"] = "info",
  timestampMs?: number
): IngestionLogEntry[] {
  const cleaned = message.trim();
  if (!cleaned) return logs;
  if (logs.length > 0 && logs[logs.length - 1].message === cleaned) {
    return logs;
  }
  return [
    ...logs.slice(-24),
    {
      id: crypto.randomUUID(),
      timestampMs: timestampMs ?? Date.now(),
      message: cleaned,
      tone,
    },
  ];
}

export function applyIngestionStreamEvent(
  job: IngestionJobState,
  ev: IngestionStreamEvent
): IngestionJobState {
  if (ev.type === "upload_progress") {
    return {
      ...job,
      uploadBytes: { loaded: ev.loaded, total: ev.total, percent: ev.percent },
      headline: `Uploading file (${ev.percent}%)...`,
      subDetail: `${formatBytes(ev.loaded)} / ${formatBytes(ev.total)}`,
      steps: job.steps.map((s) =>
        s.id === "transfer"
          ? { ...s, status: "active", detail: `${ev.percent}% (${formatBytes(ev.loaded)} / ${formatBytes(ev.total)})` }
          : s
      ),
    };
  }

  if (ev.type === "stage") {
    const nextProgress =
      typeof ev.progress === "number" ? Math.max(job.progress, Math.min(100, ev.progress)) : job.progress;
    const isComplete = ev.stage === "complete";
    const stepId = mapBackendStageToStep(ev.stage);
    const nextSteps = isComplete
      ? job.steps.map((s) => ({ ...s, status: "done" as const }))
      : advanceSteps(job.steps, stepId, ev.detail);
    const isUploadTick = ev.stage === "uploading" && job.uploadBytes !== undefined;
    const logTone: IngestionLogEntry["tone"] =
      ev.stage === "embedding_fallback" ? "warn" : isComplete ? "ok" : "info";

    return {
      ...job,
      progress: nextProgress,
      headline: ev.message,
      subDetail: ev.detail ?? job.subDetail,
      steps: nextSteps,
      logs: isUploadTick ? job.logs : appendLog(job.logs, ev.message, logTone, ev.timestamp_ms),
    };
  }

  if (ev.type === "gate_result") {
    const ok = ev.verdict === "allow" || ev.verdict === "proceed";
    const kindNote = ev.image_kind ? ` (${ev.image_kind.replace(/_/g, " ")})` : "";
    const timing = ev.latency_ms ? ` · ${Math.round(ev.latency_ms)} ms` : "";
    const summary = ok
      ? `Approved${kindNote}${timing}`
      : `${ev.verdict.replace(/_/g, " ")}${timing}`;
    return {
      ...job,
      steps: job.steps.map((s) =>
        s.id === "screen" ? { ...s, status: ok ? "done" : "error", detail: summary } : s
      ),
      logs: appendLog(
        job.logs,
        `Gatekeeper: ${ev.reason || summary}`,
        ok ? "ok" : "warn",
        ev.timestamp_ms
      ),
    };
  }

  if (ev.type === "thinking") {
    return {
      ...job,
      progress: Math.max(job.progress, 58),
      headline: ev.message,
      steps: advanceSteps(job.steps, "analyze"),
      logs: appendLog(job.logs, ev.message, "info", ev.timestamp_ms),
    };
  }

  if (ev.type === "thinking_delta") {
    return {
      ...job,
      thinkingText: job.thinkingText + ev.delta,
    };
  }

  if (ev.type === "tool_start") {
    const exists = job.tools.some((t) => t.id === ev.tool_use_id);
    const nextTools = exists
      ? job.tools.map((t) =>
          t.id === ev.tool_use_id
            ? { ...t, label: ev.label, detail: ev.detail ?? t.detail, status: "running" as const }
            : t
        )
      : [
          ...job.tools,
          {
            id: ev.tool_use_id,
            name: ev.tool_name,
            label: ev.label,
            detail: ev.detail,
            status: "running" as const,
          },
        ];
    const stepId: IngestionStep["id"] = ev.tool_name === "save_paper" ? "index" : "analyze";
    const minProg = ev.tool_name === "save_paper" ? 74 : 62;
    return {
      ...job,
      progress: Math.max(job.progress, minProg),
      headline: ev.detail || ev.label,
      steps: advanceSteps(job.steps, stepId, ev.detail),
      tools: nextTools,
      logs: appendLog(job.logs, ev.detail || ev.label, "info", ev.timestamp_ms),
    };
  }

  if (ev.type === "tool_update") {
    return {
      ...job,
      headline: ev.detail || job.headline,
      tools: job.tools.map((t) =>
        t.id === ev.tool_use_id ? { ...t, detail: ev.detail } : t
      ),
    };
  }

  if (ev.type === "tool_end") {
    return {
      ...job,
      tools: job.tools.map((t) =>
        t.id === ev.tool_use_id ? { ...t, status: ev.status } : t
      ),
    };
  }

  if (ev.type === "todos") {
    const doneCount = ev.todos.filter((t) => t.status === "completed").length;
    const total = ev.todos.length;
    const progressPct =
      total > 0 ? Math.min(95, Math.max(job.progress, 55 + Math.round((doneCount / total) * 38))) : job.progress;
    return {
      ...job,
      todos: ev.todos,
      progress: progressPct,
      logs: appendLog(
        job.logs,
        `Checklist updated (${doneCount}/${total} completed)`,
        "info",
        ev.timestamp_ms
      ),
    };
  }

  if (ev.type === "warning") {
    const nextWarnings = job.warnings.includes(ev.message)
      ? job.warnings
      : [...job.warnings, ev.message];
    return {
      ...job,
      warnings: nextWarnings,
      logs: appendLog(job.logs, ev.message, "warn", ev.timestamp_ms),
    };
  }

  if (ev.type === "paper_saved") {
    const exists = job.savedPapers.some((p) => p.paper_id === ev.paper.paper_id);
    const nextSaved = exists
      ? job.savedPapers.map((p) => (p.paper_id === ev.paper.paper_id ? ev.paper : p))
      : [...job.savedPapers, ev.paper];
    return {
      ...job,
      progress: Math.max(job.progress, 97),
      headline: `Saved '${ev.paper.title}'`,
      savedPapers: nextSaved,
      logs: appendLog(job.logs, `Saved '${ev.paper.title}' to Knowledge Base`, "ok", ev.timestamp_ms),
    };
  }

  if (ev.type === "batch_job_created") {
    return {
      ...job,
      status: "queued",
      progress: 100,
      finishedAtMs: ev.timestamp_ms ?? Date.now(),
      headline: `Queued ${ev.job.queued_count} paper(s) for background processing`,
      subDetail: `${ev.job.total_items} links found · up to ${ev.job.max_concurrency} concurrent workers`,
      steps: job.steps.map((s) => ({ ...s, status: "done" })),
      logs: appendLog(
        job.logs,
        `Queued ${ev.job.queued_count} paper(s) from ${ev.job.filename} (${ev.job.duplicate_count} already in library)`,
        "ok",
        ev.timestamp_ms
      ),
    };
  }

  if (ev.type === "done") {
    if (ev.status === "queued") {
      return {
        ...job,
        status: "queued",
        finishedAtMs: ev.timestamp_ms ?? Date.now(),
        progress: 100,
        headline: ev.message || "Reading list queued for concurrent processing",
        message: ev.message,
        steps: job.steps.map((s) => ({ ...s, status: "done" })),
      };
    }
    const ok = ev.status === "ingested";
    const isPartial = Boolean(ev.partial);
    const mergedPapers =
      ev.papers && ev.papers.length > 0
        ? ev.papers
        : ev.paper
          ? [ev.paper]
          : job.savedPapers;
    const mergedWarnings =
      ev.warnings && ev.warnings.length > 0
        ? Array.from(new Set([...job.warnings, ...ev.warnings]))
        : job.warnings;
    const todoTotal = job.todos.length;
    const partialSuffix =
      isPartial && todoTotal > mergedPapers.length
        ? ` (${mergedPapers.length} of ${todoTotal} — stopped early)`
        : isPartial
          ? " (partial — stopped early)"
          : "";
    return {
      ...job,
      status: ev.status,
      partial: isPartial,
      finishedAtMs: ev.timestamp_ms ?? Date.now(),
      progress: ok ? (isPartial && todoTotal > 0 ? Math.min(95, Math.round((mergedPapers.length / todoTotal) * 100)) : 100) : job.progress,
      headline: ok
        ? mergedPapers.length > 1
          ? `Added ${mergedPapers.length} papers to Knowledge Base${partialSuffix}`
          : `Added '${mergedPapers[0]?.title ?? job.label}'${partialSuffix}`
        : ev.status === "rejected"
          ? "Upload was not added"
          : ev.status === "paywalled"
            ? "Paper appears to be paywalled"
            : ev.reason === "open_access_blocked"
              ? "Open access, but the publisher blocked the download"
              : "Processing failed",
      message: ev.message,
      savedPapers: mergedPapers,
      warnings: mergedWarnings,
      tools: job.tools.map((t) => (t.status === "running" ? { ...t, status: ok ? "ok" : "error" } : t)),
      steps: job.steps.map((s) => {
        if (ok) return { ...s, status: "done" };
        if (s.status === "active") return { ...s, status: "error" };
        return s;
      }),
    };
  }

  if (ev.type === "error") {
    return {
      ...job,
      status: ev.status ?? "failed",
      finishedAtMs: ev.timestamp_ms ?? Date.now(),
      headline: ev.status === "rejected" ? "Upload rejected" : "Processing failed",
      message: ev.error,
      tools: job.tools.map((t) => (t.status === "running" ? { ...t, status: "error" } : t)),
      steps: job.steps.map((s) => (s.status === "active" ? { ...s, status: "error" } : s)),
      logs: appendLog(job.logs, ev.error, "error", ev.timestamp_ms),
    };
  }

  return job;
}

interface IngestionPanelProps {
  job: IngestionJobState | null;
  batchJobs?: BatchIngestionJob[];
  onDismissBatchJob?: (jobId: string) => void;
  onCancelBatchJob?: (jobId: string) => void;
  linkUrl: string;
  onLinkUrlChange: (url: string) => void;
  fileInputRef: RefObject<HTMLInputElement | null>;
  onFileSelected: (file: File) => void;
  onLinkSubmit: (event: FormEvent) => void;
  onCancel: () => void;
  onRetry: () => void;
  onDismiss: () => void;
  onOpenPaper: (paperId: string) => void;
  onAskPaper: (paperId: string) => void;
}

export function IngestionPanel({
  job,
  batchJobs = [],
  onDismissBatchJob,
  onCancelBatchJob,
  linkUrl,
  onLinkUrlChange,
  fileInputRef,
  onFileSelected,
  onLinkSubmit,
  onCancel,
  onRetry,
  onDismiss,
  onOpenPaper,
  onAskPaper,
}: IngestionPanelProps) {
  const [dragOver, setDragOver] = useState(false);
  const [showDetails, setShowDetails] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const isRunning = job?.status === "running";

  useEffect(() => {
    if (!isRunning) return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, [isRunning, job?.id]);

  // Collapse verbose activity log once finished; keep open if user toggled it.
  useEffect(() => {
    if (job?.status === "running") {
      setShowDetails(false);
    }
  }, [job?.id, job?.status]);

  function handleDragOver(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    if (!isRunning) setDragOver(true);
  }

  function handleDragLeave(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    setDragOver(false);
  }

  function handleDrop(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    setDragOver(false);
    if (isRunning) return;
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) {
      onFileSelected(dropped);
    }
  }

  const elapsedMs = job ? (job.finishedAtMs ?? nowMs) - job.startedAtMs : 0;

  return (
    <div className="ingest-box">
      <label
        className={`upload-dropzone${dragOver ? " is-drag-over" : ""}${isRunning ? " is-busy" : ""}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <div className="upload-dropzone-top">
          <span className="upload-dropzone-icon" aria-hidden="true">
            {isRunning ? (
              <span className="mini-spinner" />
            ) : (
              <svg viewBox="0 0 18 18" width="16" height="16" fill="none">
                <path
                  d="M9 12V3.5M9 3.5L5.75 6.75M9 3.5L12.25 6.75M3 13.5V14.25C3 14.94 3.56 15.5 4.25 15.5H13.75C14.44 15.5 15 14.94 15 14.25V13.5"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            )}
          </span>
          <div className="upload-dropzone-copy">
            <span className="upload-dropzone-title">
              {isRunning
                ? "Processing upload..."
                : dragOver
                  ? "Drop file to ingest"
                  : "Drop a paper or click to upload"}
            </span>
            <span className="upload-dropzone-hint">PDF, poster/screenshot (PNG, JPG), MD, TXT</span>
          </div>
        </div>
        <input
          id="input-paper-file"
          ref={fileInputRef}
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.txt,.md,.html,.htm"
          disabled={isRunning}
          onChange={(e) => {
            const chosen = e.target.files?.[0];
            if (chosen) onFileSelected(chosen);
          }}
        />
      </label>

      <form className="link-form" onSubmit={onLinkSubmit}>
        <input
          id="input-paper-url"
          type="url"
          placeholder="Paste any paper URL..."
          value={linkUrl}
          onChange={(e) => onLinkUrlChange(e.target.value)}
          disabled={isRunning}
          required
        />
        <button
          id="btn-add-link"
          type="submit"
          className="btn primary"
          disabled={isRunning || !linkUrl.trim()}
        >
          Add
        </button>
      </form>

      {job && (
        <div
          className={`ingest-job-card status-${job.status}`}
          role={isRunning ? "status" : undefined}
          aria-live={isRunning ? "polite" : undefined}
        >
          <div className="ingest-job-head">
            <div className="ingest-job-identity">
              {job.previewUrl ? (
                <img
                  src={job.previewUrl}
                  alt={job.label}
                  className="ingest-job-thumb"
                />
              ) : (
                <span className="ingest-type-badge">{job.fileTypeBadge}</span>
              )}
              <div className="ingest-job-titles">
                <div className="ingest-job-name" title={job.label}>
                  {job.label}
                </div>
                <div className="ingest-job-meta">
                  {job.subtitle && <span className="ingest-job-sub">{job.subtitle}</span>}
                  <span className="ingest-job-timer">{formatElapsed(elapsedMs)}</span>
                </div>
              </div>
            </div>

            <div className="ingest-job-actions">
              {isRunning ? (
                <>
                  <span className="live-tag">Live</span>
                  <button
                    type="button"
                    className="ingest-mini-btn"
                    onClick={onCancel}
                    title="Cancel upload"
                  >
                    Cancel
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  className="icon-btn"
                  onClick={onDismiss}
                  title="Dismiss status"
                  aria-label="Dismiss upload status"
                >
                  ×
                </button>
              )}
            </div>
          </div>

          {/* Progress bar + live headline */}
          <div className="ingest-progress-wrap">
            <div className="ingest-progress-track" aria-hidden="true">
              <div
                className={`ingest-progress-fill status-${job.status}${isRunning ? " is-animated" : ""}`}
                style={{ width: `${Math.max(4, Math.min(100, job.progress))}%` }}
              />
            </div>
            <div className="ingest-progress-caption">
              <span className="ingest-headline-text">{job.headline}</span>
              <span className="ingest-pct">{Math.round(job.progress)}%</span>
            </div>
          </div>

          {/* 4-Stage Pipeline Stepper */}
          <ol className="ingest-steps">
            {job.steps.map((step) => (
              <li key={step.id} className={`ingest-step step-${step.status}`}>
                <span className="ingest-step-dot" aria-hidden="true">
                  {step.status === "active" ? (
                    <span className="mini-spinner" />
                  ) : step.status === "done" ? (
                    <svg viewBox="0 0 14 14" width="11" height="11" fill="none">
                      <path
                        d="M3 7.3L5.6 9.9L11 4.2"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  ) : step.status === "error" ? (
                    <svg viewBox="0 0 14 14" width="11" height="11" fill="none">
                      <path
                        d="M4 4L10 10M10 4L4 10"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                      />
                    </svg>
                  ) : (
                    <span className="ingest-step-idle-dot" />
                  )}
                </span>
                <div className="ingest-step-body">
                  <span className="ingest-step-label">{step.label}</span>
                  {step.detail && <span className="ingest-step-detail">{step.detail}</span>}
                </div>
              </li>
            ))}
          </ol>

          {/* Live paper checklist from Strands Todos */}
          {job.todos.length > 0 && (
            <div className="ingest-todos">
              <div className="ingest-todos-head">
                <span>Paper checklist</span>
                <span>
                  {job.todos.filter((t) => t.status === "completed").length}/{job.todos.length}
                </span>
              </div>
              <ul className="ingest-todos-list">
                {job.todos.map((item, idx) => (
                  <li key={idx} className={`ingest-todo-row status-${item.status}`}>
                    <span className="ingest-todo-dot" aria-hidden="true">
                      {item.status === "in_progress" ? (
                        <span className="mini-spinner" />
                      ) : item.status === "completed" ? (
                        "✓"
                      ) : (
                        "○"
                      )}
                    </span>
                    <span
                      className="ingest-todo-text"
                      title={item.status === "in_progress" ? item.activeForm : item.content}
                    >
                      {item.status === "in_progress" ? item.activeForm : item.content}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Live tool calls while running (or when expanded) */}
          {job.tools.length > 0 && (isRunning || showDetails) && (
            <div className="ingest-tools">
              {job.tools.map((tool) => (
                <div key={tool.id} className={`ingest-tool-row status-${tool.status}`}>
                  <span className="ingest-tool-dot" aria-hidden="true">
                    {tool.status === "running" ? (
                      <span className="mini-spinner" />
                    ) : tool.status === "ok" ? (
                      "✓"
                    ) : (
                      "!"
                    )}
                  </span>
                  <span className="ingest-tool-text" title={tool.detail || tool.label}>
                    {tool.detail || tool.label}
                  </span>
                  <code className="ingest-tool-code">{tool.name}</code>
                </div>
              ))}
            </div>
          )}

          {/* Non-blocking warnings (e.g., multimodal -> text embedding fallback) */}
          {job.warnings.length > 0 && (
            <div className="ingest-warning-box">
              {job.warnings.map((w, idx) => (
                <p key={idx}>{w}</p>
              ))}
            </div>
          )}

          {/* Success quick actions */}
          {job.status === "ingested" && job.savedPapers.length > 0 && (
            <div className="ingest-success-box">
              {job.savedPapers.map((p) => (
                <div key={p.paper_id} className="ingest-saved-row">
                  <span className="ingest-saved-title" title={p.title}>
                    {p.title}
                  </span>
                  <div className="ingest-saved-btns">
                    <button
                      type="button"
                      className="ingest-mini-btn"
                      onClick={() => onOpenPaper(p.paper_id)}
                    >
                      Open
                    </button>
                    <button
                      type="button"
                      className="ingest-mini-btn accent"
                      onClick={() => onAskPaper(p.paper_id)}
                    >
                      Ask
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Clean formatted error / rejection box with Retry */}
          {(job.status === "failed" ||
            job.status === "rejected" ||
            job.status === "paywalled" ||
            job.status === "cancelled") && (
            <div className={`ingest-error-box tone-${job.status}`}>
              {job.message && (
                <p className="ingest-error-msg">
                  <InlineMarkdown text={job.message} />
                </p>
              )}
              <div className="ingest-error-actions">
                {(job.file || job.url) && (
                  <button
                    type="button"
                    className="ingest-mini-btn accent"
                    onClick={onRetry}
                  >
                    Retry
                  </button>
                )}
                <button
                  type="button"
                  className="ingest-mini-btn"
                  onClick={onDismiss}
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}

          {/* Expandable live event log & VLM thoughts */}
          {(job.logs.length > 1 || job.thinkingText.trim().length > 0) && (
            <div className="ingest-log-section">
              <button
                type="button"
                className="text-toggle-btn ingest-log-toggle"
                onClick={() => setShowDetails((v) => !v)}
              >
                {showDetails
                  ? "Hide live log"
                  : `Activity log (${job.logs.length} ${job.logs.length === 1 ? "event" : "events"})`}
              </button>
              {showDetails && (
                <div className="ingest-log-body">
                  <ul className="ingest-log-list">
                    {job.logs.map((entry) => (
                      <li key={entry.id} className={`ingest-log-item tone-${entry.tone ?? "info"}`}>
                        <span className="ingest-log-time">
                          +{formatElapsed(Math.max(0, entry.timestampMs - job.startedAtMs))}
                        </span>
                        <span>{entry.message}</span>
                      </li>
                    ))}
                  </ul>
                  {job.thinkingText.trim().length > 0 && (
                    <pre className="ingest-thinking-preview">{job.thinkingText.trim()}</pre>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {batchJobs.length > 0 && (
        <div className="batch-jobs-stack" style={{ display: "flex", flexDirection: "column", gap: "12px", marginTop: "12px" }}>
          {batchJobs.map((bj) => (
            <BatchJobQueueCard
              key={bj.job_id}
              batchJob={bj}
              onOpenPaper={onOpenPaper}
              onAskPaper={onAskPaper}
              onCancel={onCancelBatchJob ? () => onCancelBatchJob(bj.job_id) : undefined}
              onDismiss={onDismissBatchJob ? () => onDismissBatchJob(bj.job_id) : undefined}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function BatchJobQueueCard({
  batchJob,
  onOpenPaper,
  onAskPaper,
  onCancel,
  onDismiss,
}: {
  batchJob: BatchIngestionJob;
  onOpenPaper: (paperId: string) => void;
  onAskPaper: (paperId: string) => void;
  onCancel?: () => void;
  onDismiss?: () => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [filter, setFilter] = useState<"all" | "active" | "saved" | "issues">("all");

  const isRefCrawl = batchJob.job_type === "reference_crawl";
  const cancelledCount = batchJob.cancelled_count ?? 0;
  const finishedCount =
    batchJob.saved_count +
    batchJob.duplicate_count +
    batchJob.paywalled_count +
    batchJob.rejected_count +
    batchJob.failed_count +
    cancelledCount;
  const isActive = batchJob.status === "queued" || batchJob.status === "running";
  const pct =
    batchJob.total_items > 0
      ? Math.min(100, Math.round((finishedCount / batchJob.total_items) * 100))
      : isActive
        ? 8
        : 100;

  const filteredItems = batchJob.items.filter((item: BatchPaperItem) => {
    if (filter === "active") return item.status === "processing" || item.status === "queued";
    if (filter === "saved") return item.status === "saved" || item.status === "duplicate";
    if (filter === "issues") {
      return (
        item.status === "paywalled" ||
        item.status === "rejected" ||
        item.status === "failed" ||
        item.status === "cancelled"
      );
    }
    return true;
  });

  const statusTone = isActive
    ? "running"
    : batchJob.status === "failed" || batchJob.status === "cancelled"
      ? "failed"
      : "ingested";

  return (
    <div className={`ingest-card status-${statusTone}`}>
      <div className="ingest-card-head">
        <div className="ingest-card-title-row">
          <span className="ingest-type-badge">{isRefCrawl ? "REF CRAWL" : "QUEUE"}</span>
          <div className="ingest-card-titles">
            <div className="ingest-card-label" title={batchJob.filename}>
              {batchJob.filename}
            </div>
            <div className="ingest-card-sub">
              {isRefCrawl ? (
                <>
                  {batchJob.status === "cancelled"
                    ? "Crawl stopped"
                    : batchJob.total_items === 0 && isActive
                      ? "Extracting references with meta/muse-ember-1.1..."
                      : `${finishedCount} / ${batchJob.total_items} processed`}
                  {` · Depth ${batchJob.current_depth ?? 0}/${batchJob.max_depth ?? 3} · max ${batchJob.max_papers ?? 50} papers`}
                </>
              ) : (
                <>
                  {finishedCount} / {batchJob.total_items} processed · {batchJob.max_concurrency} concurrent workers
                  {batchJob.skipped_non_paper_count > 0
                    ? ` · ${batchJob.skipped_non_paper_count} non-paper skipped`
                    : ""}
                </>
              )}
            </div>
          </div>
        </div>
        <div className="ingest-card-actions">
          <span className="ingest-elapsed">{pct}%</span>
          {isActive && onCancel && (
            <button
              type="button"
              className="ingest-mini-btn"
              onClick={onCancel}
              aria-label={isRefCrawl ? "Stop reference crawl" : "Stop batch queue"}
            >
              {isRefCrawl ? "Stop Crawl" : "Stop"}
            </button>
          )}
          {!isActive && onDismiss && (
            <button
              type="button"
              className="ingest-mini-btn"
              onClick={onDismiss}
              aria-label="Dismiss batch queue"
            >
              Dismiss
            </button>
          )}
        </div>
      </div>

      <div className="ingest-progress-track" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
        <div className="ingest-progress-fill" style={{ width: `${Math.max(isActive ? 4 : pct, pct)}%` }} />
      </div>

      <div
        className="batch-job-counters"
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: "6px",
          marginTop: "8px",
          fontSize: "12px",
        }}
      >
        <span className="ingest-mini-btn" style={{ cursor: "default" }}>
          Saved: {batchJob.saved_count}
        </span>
        {batchJob.processing_count > 0 && (
          <span className="ingest-mini-btn accent" style={{ cursor: "default" }}>
            Processing: {batchJob.processing_count}
          </span>
        )}
        {batchJob.queued_count > 0 && (
          <span className="ingest-mini-btn" style={{ cursor: "default" }}>
            Queued: {batchJob.queued_count}
          </span>
        )}
        {batchJob.duplicate_count > 0 && (
          <span className="ingest-mini-btn" style={{ cursor: "default" }}>
            Already in library: {batchJob.duplicate_count}
          </span>
        )}
        {batchJob.paywalled_count > 0 && (
          <span className="ingest-mini-btn" style={{ cursor: "default" }}>
            Paywalled: {batchJob.paywalled_count}
          </span>
        )}
        {batchJob.rejected_count + batchJob.failed_count > 0 && (
          <span className="ingest-mini-btn" style={{ cursor: "default" }}>
            Failed/Rejected: {batchJob.rejected_count + batchJob.failed_count}
          </span>
        )}
        {cancelledCount > 0 && (
          <span className="ingest-mini-btn" style={{ cursor: "default" }}>
            Cancelled: {cancelledCount}
          </span>
        )}
      </div>

      <div className="ingest-log-section" style={{ marginTop: "8px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
          <button
            type="button"
            className="text-toggle-btn ingest-log-toggle"
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded
              ? "Hide queued papers"
              : `Inspect ${batchJob.total_items} papers in queue`}
          </button>
          {expanded && (
            <div style={{ display: "flex", gap: "4px" }}>
              {(["all", "active", "saved", "issues"] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  className={`ingest-mini-btn${filter === tab ? " accent" : ""}`}
                  onClick={() => setFilter(tab)}
                >
                  {tab === "all"
                    ? "All"
                    : tab === "active"
                      ? "Active"
                      : tab === "saved"
                        ? "Saved"
                        : "Issues"}
                </button>
              ))}
            </div>
          )}
        </div>

        {expanded && (
          <div
            className="ingest-log-body"
            style={{ maxHeight: "280px", overflowY: "auto", marginTop: "8px" }}
          >
            <ul className="ingest-log-list">
              {filteredItems.map((item) => {
                const displayTitle = item.saved_title || item.title || item.url || item.doi || `Paper #${item.index + 1}`;
                const badge =
                  item.status === "saved"
                    ? "SAVED"
                    : item.status === "processing"
                      ? "RUNNING"
                      : item.status === "queued"
                        ? "QUEUED"
                        : item.status === "duplicate"
                          ? "EXISTS"
                          : item.status.toUpperCase();
                return (
                  <li
                    key={item.item_id}
                    className="ingest-log-item"
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: "8px",
                      padding: "4px 0",
                    }}
                  >
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <span className="ingest-type-badge" style={{ marginRight: "6px" }}>
                        {badge}
                      </span>
                      <span title={item.url || displayTitle}>{displayTitle}</span>
                      {item.message && item.status !== "queued" && (
                        <div style={{ fontSize: "11px", opacity: 0.72, marginTop: "2px" }}>
                          <InlineMarkdown text={item.message} />
                        </div>
                      )}
                    </div>
                    {item.paper_id && (
                      <div className="ingest-saved-btns" style={{ flexShrink: 0 }}>
                        <button
                          type="button"
                          className="ingest-mini-btn"
                          onClick={() => onOpenPaper(item.paper_id!)}
                        >
                          Open
                        </button>
                        <button
                          type="button"
                          className="ingest-mini-btn accent"
                          onClick={() => onAskPaper(item.paper_id!)}
                        >
                          Ask
                        </button>
                      </div>
                    )}
                  </li>
                );
              })}
              {filteredItems.length === 0 && (
                <li className="ingest-log-item" style={{ opacity: 0.7 }}>
                  No papers in this filter.
                </li>
              )}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}

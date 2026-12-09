export interface PaperAnalysis {
  title?: string | null;
  authors: string[];
  summary: string;
  key_findings: string[];
  topics: string[];
  sections: string[];
}

export interface PaperMetadata {
  paper_id: string;
  title: string;
  source_type: "upload" | "link";
  source_ref: string;
  content_type: string;
  page_count: number;
  char_count: number;
  has_raw_pdf: boolean;
  status: "parsed" | "processed" | "failed";
  analysis?: PaperAnalysis | null;
  created_at_ms: number;
}

export interface SourceEvidence {
  paper_id: string;
  paper_title: string;
  page_number: number;
  excerpt: string;
}

export interface LoopEvent {
  timestamp_ms: number;
  agent_name: string;
  layer: string;
  event_name: string;
  details: Record<string, unknown>;
}

export interface QueryRoutingDecision {
  route:
    | "metadata_only"
    | "single_paper_low_thinking"
    | "deep_multimodal_high_thinking"
    | "web_research";
  route_confidence: number;
  thinking_level: "low" | "high";
  route_probabilities: Record<string, number>;
  selected_paper_ids: string[];
  paper_scores: Record<string, number>;
  latency_ms: number;
  model_id: string;
}

export interface ClaimVerificationItem {
  claim: string;
  supported_probability: number;
  confidence: number;
  verdict: "supported" | "uncertain" | "unsupported";
}

export interface ClaimVerificationSummary {
  total_claims: number;
  supported_count: number;
  uncertain_count: number;
  unsupported_count: number;
  avg_support_probability: number;
  paper_ids: string[];
  latency_ms: number;
  model_id: string;
  claims: ClaimVerificationItem[];
}

export interface InvocationDecisions {
  routing?: QueryRoutingDecision;
  claim_verification?: ClaimVerificationSummary;
}

export interface ChatImageAttachment {
  filename: string;
  content_type: "image/png" | "image/jpeg";
  data_b64: string;
}

export interface InvocationResult {
  response: string;
  session_id: string;
  model_id: string;
  sources: SourceEvidence[];
  loop_trace: LoopEvent[];
  metrics: Record<string, unknown>;
  decisions?: InvocationDecisions;
  ingested_papers?: PaperMetadata[];
  timestamp_ms: number;
}

export interface ExecutionTraceRecord {
  trace_id: string;
  action: "ask" | "ingest_link" | "ingest_upload";
  status: "ok" | "rejected" | "paywalled" | "error";
  started_at_ms: number;
  duration_ms: number;
  session_id: string;
  user_id: string;
  input_summary: string;
  output_summary: string;
  error?: string | null;
  sources: SourceEvidence[];
  events: LoopEvent[];
  metrics: Record<string, unknown>;
}

export interface ApiCallLog {
  id: string;
  timestampMs: number;
  method: string;
  path: string;
  status: number | "NETWORK_ERROR";
  ok: boolean;
  durationMs: number;
  requestPreview?: string;
  responsePreview?: string;
  error?: string;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api";

const MAX_API_LOGS = 200;
let apiLogs: ApiCallLog[] = [];
const listeners = new Set<() => void>();

function notifyListeners(): void {
  listeners.forEach((fn) => fn());
}

export function getApiCallLogs(): ApiCallLog[] {
  return apiLogs;
}

export function clearApiCallLogs(): void {
  apiLogs = [];
  notifyListeners();
}

export function subscribeApiCallLogs(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function recordApiLog(entry: ApiCallLog): void {
  apiLogs = [entry, ...apiLogs].slice(0, MAX_API_LOGS);
  notifyListeners();
}

function authHeaders(token: string | null, extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

function extractErrorMessage(text: string, status: number): string {
  try {
    const parsed = JSON.parse(text) as { detail?: string };
    return parsed.detail ?? (text || `HTTP ${status}`);
  } catch {
    return text || `HTTP ${status}`;
  }
}

async function tracedFetch<T>(
  path: string,
  init: RequestInit,
  requestPreview?: string
): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const started = performance.now();
  const id = crypto.randomUUID();
  const timestampMs = Date.now();

  try {
    const res = await fetch(`${API_BASE}${path}`, init);
    const rawText = await res.text();
    const durationMs = Math.round(performance.now() - started);

    if (!res.ok) {
      const errMsg = extractErrorMessage(rawText, res.status);
      recordApiLog({
        id,
        timestampMs,
        method,
        path,
        status: res.status,
        ok: false,
        durationMs,
        requestPreview,
        responsePreview: rawText.slice(0, 1500),
        error: errMsg,
      });
      throw new Error(errMsg);
    }

    let parsed: T | undefined;
    if (rawText) {
      try {
        parsed = JSON.parse(rawText) as T;
      } catch {
        const errMsg = `Expected JSON from ${path} (HTTP ${res.status}), got: ${rawText.slice(0, 120)}`;
        recordApiLog({
          id,
          timestampMs,
          method,
          path,
          status: res.status,
          ok: false,
          durationMs,
          requestPreview,
          responsePreview: rawText.slice(0, 1500),
          error: errMsg,
        });
        throw new Error(errMsg);
      }
    }

    recordApiLog({
      id,
      timestampMs,
      method,
      path,
      status: res.status,
      ok: true,
      durationMs,
      requestPreview,
      responsePreview: rawText.slice(0, 1500),
    });

    return parsed as T;
  } catch (err) {
    if (err instanceof TypeError) {
      const durationMs = Math.round(performance.now() - started);
      recordApiLog({
        id,
        timestampMs,
        method,
        path,
        status: "NETWORK_ERROR",
        ok: false,
        durationMs,
        requestPreview,
        error: err.message,
      });
    }
    throw err;
  }
}

export async function listPapers(token: string | null): Promise<PaperMetadata[]> {
  return tracedFetch<PaperMetadata[]>("/papers", { headers: authHeaders(token) });
}

function inferUploadContentType(file: File): string {
  const lower = file.name.toLowerCase();
  if (file.type === "image/jpg") return "image/jpeg";
  if (file.type) return file.type;
  if (lower.endsWith(".png")) return "image/png";
  if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
  if (lower.endsWith(".md")) return "text/markdown";
  if (lower.endsWith(".html") || lower.endsWith(".htm")) return "text/html";
  if (lower.endsWith(".txt")) return "text/plain";
  return "application/pdf";
}

export async function uploadPaper(
  file: File,
  token: string | null,
  title?: string
): Promise<PaperMetadata> {
  const contentType = inferUploadContentType(file);

  // 1. Try direct S3 presigned upload (handles large 25MB+ PDFs cleanly on AWS)
  const presignStarted = performance.now();
  const presignRes = await fetch(`${API_BASE}/papers/upload-url`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ filename: file.name, content_type: contentType }),
  });

  const presignContentType = presignRes.headers.get("content-type") ?? "";
  if (presignRes.ok && presignContentType.includes("application/json")) {
    const presignData = (await presignRes.json()) as {
      upload_url: string;
      s3_key: string;
      content_type: string;
    };
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs: Date.now(),
      method: "POST",
      path: "/papers/upload-url",
      status: presignRes.status,
      ok: true,
      durationMs: Math.round(performance.now() - presignStarted),
      requestPreview: `filename=${file.name} (${file.size} bytes)`,
      responsePreview: `s3_key=${presignData.s3_key}`,
    });

    // 2. PUT raw PDF bytes directly to S3 PapersBucket
    const putStarted = performance.now();
    try {
      const s3Res = await fetch(presignData.upload_url, {
        method: "PUT",
        headers: { "Content-Type": presignData.content_type },
        body: file,
      });
      const putDuration = Math.round(performance.now() - putStarted);
      if (!s3Res.ok) {
        const errText = await s3Res.text();
        recordApiLog({
          id: crypto.randomUUID(),
          timestampMs: Date.now(),
          method: "PUT",
          path: `s3://${presignData.s3_key}`,
          status: s3Res.status,
          ok: false,
          durationMs: putDuration,
          requestPreview: `${file.name} (${file.size} bytes)`,
          responsePreview: errText.slice(0, 1000),
          error: `S3 upload failed (${s3Res.status})`,
        });
        throw new Error(`Direct S3 upload failed (${s3Res.status}).`);
      }
      recordApiLog({
        id: crypto.randomUUID(),
        timestampMs: Date.now(),
        method: "PUT",
        path: `s3://${presignData.s3_key}`,
        status: s3Res.status,
        ok: true,
        durationMs: putDuration,
        requestPreview: `${file.name} (${file.size} bytes)`,
      });
    } catch (err) {
      if (err instanceof TypeError) {
        recordApiLog({
          id: crypto.randomUUID(),
          timestampMs: Date.now(),
          method: "PUT",
          path: `s3://${presignData.s3_key}`,
          status: "NETWORK_ERROR",
          ok: false,
          durationMs: Math.round(performance.now() - putStarted),
          requestPreview: `${file.name} (${file.size} bytes)`,
          error: err.message,
        });
      }
      throw err;
    }

    // 3. Invoke AgentCore Runtime to verify, analyze, and persist paper from S3 staging
    const ingestBody = JSON.stringify({
      s3_key: presignData.s3_key,
      filename: file.name,
      content_type: presignData.content_type,
      title: title?.trim() || undefined,
    });
    return tracedFetch<PaperMetadata>(
      "/papers/ingest-staged",
      {
        method: "POST",
        headers: authHeaders(token, { "Content-Type": "application/json" }),
        body: ingestBody,
      },
      ingestBody
    );
  }

  // Fallback for local dev without S3 (501/404)
  if (presignRes.status !== 501 && presignRes.status !== 404) {
    const rawText = await presignRes.text();
    const errMsg = extractErrorMessage(rawText, presignRes.status);
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs: Date.now(),
      method: "POST",
      path: "/papers/upload-url",
      status: presignRes.status,
      ok: false,
      durationMs: Math.round(performance.now() - presignStarted),
      responsePreview: rawText.slice(0, 1500),
      error: errMsg,
    });
    throw new Error(errMsg);
  }

  const form = new FormData();
  form.append("file", file);
  if (title?.trim()) form.append("title", title.trim());

  return tracedFetch<PaperMetadata>(
    "/papers/upload",
    {
      method: "POST",
      headers: authHeaders(token),
      body: form,
    },
    `file=${file.name} (${file.size} bytes)`
  );
}

export async function addPaperLink(
  url: string,
  token: string | null,
  title?: string
): Promise<PaperMetadata> {
  const body = JSON.stringify({ url: url.trim(), title: title?.trim() || undefined });
  return tracedFetch<PaperMetadata>(
    "/papers/link",
    {
      method: "POST",
      headers: authHeaders(token, { "Content-Type": "application/json" }),
      body,
    },
    body
  );
}

export async function deletePaper(paperId: string, token: string | null): Promise<void> {
  await tracedFetch<unknown>(`/papers/${encodeURIComponent(paperId)}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
}

export async function askPapers(params: {
  prompt: string;
  sessionId: string;
  paperIds?: string[];
  images?: ChatImageAttachment[];
  token: string | null;
}): Promise<InvocationResult> {
  const payload = {
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: params.paperIds && params.paperIds.length > 0 ? params.paperIds : undefined,
    images: params.images && params.images.length > 0 ? params.images : undefined,
  };
  const body = JSON.stringify(payload);
  const logPreview = JSON.stringify({
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: payload.paper_ids,
    images: params.images?.map((i) => ({
      filename: i.filename,
      content_type: i.content_type,
      b64_chars: i.data_b64.length,
    })),
  });
  return tracedFetch<InvocationResult>(
    "/invocations",
    {
      method: "POST",
      headers: authHeaders(params.token, { "Content-Type": "application/json" }),
      body,
    },
    logPreview
  );
}

export type RuntimeConfigMap = Record<string, Record<string, unknown>>;

export async function listTraces(
  token: string | null,
  limit = 50
): Promise<ExecutionTraceRecord[]> {
  return tracedFetch<ExecutionTraceRecord[]>(`/traces?limit=${limit}`, {
    headers: authHeaders(token),
  });
}

export async function getRuntimeConfig(token: string | null): Promise<RuntimeConfigMap> {
  return tracedFetch<RuntimeConfigMap>("/config", {
    headers: authHeaders(token),
  });
}

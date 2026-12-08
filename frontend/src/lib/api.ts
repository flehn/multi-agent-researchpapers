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

export interface InvocationResult {
  response: string;
  session_id: string;
  model_id: string;
  sources: SourceEvidence[];
  loop_trace: LoopEvent[];
  metrics: Record<string, unknown>;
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

    return (rawText ? JSON.parse(rawText) : undefined) as T;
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

export async function uploadPaper(
  file: File,
  token: string | null,
  title?: string
): Promise<PaperMetadata> {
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
  token: string | null;
}): Promise<InvocationResult> {
  const body = JSON.stringify({
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: params.paperIds && params.paperIds.length > 0 ? params.paperIds : undefined,
  });
  return tracedFetch<InvocationResult>(
    "/invocations",
    {
      method: "POST",
      headers: authHeaders(params.token, { "Content-Type": "application/json" }),
      body,
    },
    body
  );
}

export async function listTraces(
  token: string | null,
  limit = 50
): Promise<ExecutionTraceRecord[]> {
  return tracedFetch<ExecutionTraceRecord[]>(`/traces?limit=${limit}`, {
    headers: authHeaders(token),
  });
}

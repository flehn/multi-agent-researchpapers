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

export interface InvocationResult {
  response: string;
  session_id: string;
  model_id: string;
  sources: SourceEvidence[];
  loop_trace: Array<{
    timestamp_ms: number;
    agent_name: string;
    layer: string;
    event_name: string;
    details: Record<string, unknown>;
  }>;
  metrics: Record<string, unknown>;
  timestamp_ms: number;
}

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api";

function authHeaders(token: string | null, extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

async function parseError(res: Response): Promise<string> {
  const text = await res.text();
  try {
    const parsed = JSON.parse(text) as { detail?: string };
    return parsed.detail ?? text;
  } catch {
    return text || `HTTP ${res.status}`;
  }
}

export async function listPapers(token: string | null): Promise<PaperMetadata[]> {
  const res = await fetch(`${API_BASE}/papers`, { headers: authHeaders(token) });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as PaperMetadata[];
}

export async function uploadPaper(
  file: File,
  token: string | null,
  title?: string
): Promise<PaperMetadata> {
  const form = new FormData();
  form.append("file", file);
  if (title?.trim()) form.append("title", title.trim());

  const res = await fetch(`${API_BASE}/papers/upload`, {
    method: "POST",
    headers: authHeaders(token),
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as PaperMetadata;
}

export async function addPaperLink(
  url: string,
  token: string | null,
  title?: string
): Promise<PaperMetadata> {
  const res = await fetch(`${API_BASE}/papers/link`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ url: url.trim(), title: title?.trim() || undefined }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as PaperMetadata;
}

export async function deletePaper(paperId: string, token: string | null): Promise<void> {
  const res = await fetch(`${API_BASE}/papers/${encodeURIComponent(paperId)}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function askPapers(params: {
  prompt: string;
  sessionId: string;
  paperIds?: string[];
  token: string | null;
}): Promise<InvocationResult> {
  const res = await fetch(`${API_BASE}/invocations`, {
    method: "POST",
    headers: authHeaders(params.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      prompt: params.prompt,
      session_id: params.sessionId,
      paper_ids: params.paperIds && params.paperIds.length > 0 ? params.paperIds : undefined,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return (await res.json()) as InvocationResult;
}

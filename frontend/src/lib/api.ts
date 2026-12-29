import {
  expireSession,
  getStoredAccessToken,
  hasValidRefreshSession,
  refreshAccessToken,
} from "./auth";

export type EvidenceLevel = "strong" | "moderate" | "preliminary" | "mixed" | "insufficient";

export type CausalStrength =
  | "causal_experiment"
  | "quasi_experimental"
  | "correlational"
  | "meta_analysis"
  | "benchmark_simulation"
  | "qualitative_case_study"
  | "theoretical_review"
  | "real_world_experiment"
  | "mathematical_proof";

export type SampleAdequacy = "large" | "moderate" | "small" | "not_applicable";

export type ClaimStance = "supports" | "partially_supports" | "contradicts" | "contextual";

export interface PaperAnalysis {
  title?: string | null;
  authors: string[];
  publication_year?: number | null;
  summary: string;
  key_findings: string[];
  topics: string[];
  sections: string[];
  study_type?: string;
  sample_size?: string;
  main_approach?: string;
  limitations?: string[];
}

export interface ExplanationStep {
  title: string;
  explanation: string;
}

export interface GlossaryTerm {
  term: string;
  plain_meaning: string;
}

export interface PaperEvidenceEvaluation {
  paper_id: string;
  paper_title: string;
  authors_or_year: string;
  relevance_stance: ClaimStance;
  evidence_rating: number;
  evidence_rating_label: string;
  study_design: CausalStrength;
  study_design_label: string;
  proves_causation: boolean;
  sample_size: string;
  sample_adequacy: SampleAdequacy;
  sample_adequacy_note: string;
  main_approach: string;
  main_findings: string[];
  limitations: string[];
  rating_rationale: string;
  citation_pages: string[];
  citation_quote?: string;
}

export interface VisualEvidence {
  paper_id: string;
  paper_title: string;
  asset_id: string;
  page_number: number;
  caption: string;
  kind: "embedded_image" | "figure_page" | "uploaded_image" | "generated_plot" | string;
  mime_type?: string;
  image_url: string;
  image_data_url: string;
  relevance_note: string;
}

export interface StructuredAnswer {
  short_answer: string;
  confidence_level: EvidenceLevel;
  confidence_summary: string;
  caveats?: string[];
  simple_explanation: ExplanationStep[];
  everyday_analogy: string;
  key_takeaways: string[];
  glossary: GlossaryTerm[];
  paper_evaluations: PaperEvidenceEvaluation[];
  visuals?: VisualEvidence[];
  follow_up_questions: string[];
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
  visual_asset_count?: number;
  fact_count?: number;
  added_by_me?: boolean;
  /** In the signed-in user's "My papers" workspace. */
  in_my_papers?: boolean;
  /** References found in the text; null for papers stored before this was counted. */
  reference_count?: number | null;
  status: "parsed" | "processed" | "failed";
  analysis?: PaperAnalysis | null;
  created_at_ms: number;
}

export type ModelProviderName = "openrouter" | "gemini" | "bedrock";

export interface SelectableModelOption {
  id: string;
  label: string;
  provider: ModelProviderName;
  badge: string;
  description: string;
  is_default?: boolean;
}

export const DEFAULT_MAIN_MODEL_ID = "meta/muse-ember-1.1";
export const NEMOTRON_SUPER_VL_MODEL_ID = "nvidia/nemotron-3.5-super-vl";

export const AVAILABLE_MAIN_MODELS: SelectableModelOption[] = [
  {
    id: DEFAULT_MAIN_MODEL_ID,
    label: "Muse Ember 1.1",
    provider: "openrouter",
    badge: "OpenRouter · Default",
    description: "Default fast OpenRouter model for paper Q&A and synthesis.",
    is_default: true,
  },
  {
    id: NEMOTRON_SUPER_VL_MODEL_ID,
    label: "Nemotron 3.5 Super VL",
    provider: "openrouter",
    badge: "OpenRouter · Multimodal · 120B",
    description: "NVIDIA Nemotron 3.5 Super VL (120B-A12B) multimodal reasoning model via OpenRouter.",
  },
  {
    id: "gemini-4-neon",
    label: "Gemini 4 Neon",
    provider: "gemini",
    badge: "Google Gemini · Multimodal PDF",
    description: "Multimodal Gemini 4 Neon with native PDF inspection and Google Search.",
  },
];

const LEGACY_MAIN_MODEL_ALIASES: Record<string, string> = {
  "meta/muse-ember-1.1:free": DEFAULT_MAIN_MODEL_ID,
  "nvidia/nemotron-3.5-super-vl:free": NEMOTRON_SUPER_VL_MODEL_ID,
  "nvidia/nemotron-3-ultra-550b-a55b": NEMOTRON_SUPER_VL_MODEL_ID,
  "nvidia/nemotron-3-ultra-550b-a55b:free": NEMOTRON_SUPER_VL_MODEL_ID,
};

export function normalizeMainModelId(raw: string | null | undefined): string {
  const cleaned = (raw ?? "").trim();
  if (!cleaned) {
    return DEFAULT_MAIN_MODEL_ID;
  }
  const canonical = LEGACY_MAIN_MODEL_ALIASES[cleaned.toLowerCase()] ?? cleaned;
  if (AVAILABLE_MAIN_MODELS.some((m) => m.id === canonical)) {
    return canonical;
  }
  return DEFAULT_MAIN_MODEL_ID;
}

export type InterestSource = "explicit" | "paper" | "chat" | "feedback";
export type FactVerificationStatus = "verified" | "unverified" | "rejected";
export type VisualTheme =
  | "nutrition"
  | "medicine"
  | "neuroscience"
  | "ai"
  | "climate"
  | "psychology"
  | "biology"
  | "physics"
  | "editorial";

export interface UserInterest {
  slug: string;
  label: string;
  source: InterestSource;
  weight: number;
  pinned: boolean;
  muted: boolean;
  signal_count: number;
  created_at_ms: number;
  updated_at_ms: number;
}

export interface UserInterestProfile {
  interests: UserInterest[];
  saved_fact_ids: string[];
  liked_fact_ids: string[];
  dismissed_fact_ids: string[];
  updated_at_ms: number;
}

export interface FactGlossaryTerm {
  term: string;
  plain_meaning: string;
}

export type ChallengeStatus =
  | "unchallenged"
  | "robust"
  | "nuanced"
  | "contested"
  | "weakened";

export type ChallengeType =
  | "direct_contradiction"
  | "methodological_critique"
  | "scope_boundary"
  | "different_outcome"
  | "newer_consensus"
  | "integrity_alert";

export type RelativeStrength = "stronger" | "comparable" | "weaker" | "different_scope";

export interface FactChallengeEntry {
  challenge_id: string;
  challenge_type: ChallengeType;
  source_scope: "in_library" | "external_abstract";
  trigger?: string;
  detected_at_ms?: number;
  paper_id?: string | null;
  title: string;
  citation_short?: string;
  doi?: string;
  openalex_id?: string;
  publication_year?: number | null;
  study_design?: CausalStrength;
  sample_size?: string;
  is_preprint?: boolean;
  open_access_url?: string;
  why_it_challenges: string;
  why_they_differ?: string;
  relative_strength?: RelativeStrength;
  evidence_snippet?: string;
  grounding_probability?: number;
}

export type FeedCategory = "health" | "ai" | "neuroscience" | "others";
export type FeedDomain =
  | "ai"
  | "neuroscience"
  | "nutrition"
  | "medicine"
  | "psychology"
  | "biology"
  | "physics"
  | "climate"
  | "economics"
  | "other";

export const FEED_DOMAIN_LABELS: Record<FeedDomain, string> = {
  ai: "AI & Robotics",
  neuroscience: "Neuroscience",
  nutrition: "Nutrition & Metabolism",
  medicine: "Medicine & Clinical",
  psychology: "Psychology & Behavior",
  biology: "Biology & Genetics",
  physics: "Physics & Engineering",
  climate: "Climate & Energy",
  economics: "Economics & Policy",
  other: "Other",
};

export interface FeedDomainCount {
  slug: FeedDomain;
  label: string;
  count: number;
}

export function formatFactDomains(
  fact: {
    domains?: string[];
    visual_theme?: string;
    category?: string;
  },
  max = 2
): string {
  const raw = Array.isArray(fact.domains) && fact.domains.length > 0
    ? fact.domains
    : fact.visual_theme && fact.visual_theme !== "editorial"
      ? [fact.visual_theme]
      : ["other"];
  const labels = raw
    .slice(0, max)
    .map((slug) => FEED_DOMAIN_LABELS[slug as FeedDomain] ?? slug)
    .filter(Boolean);
  return labels.length > 0 ? labels.join(" · ") : "Other";
}

export interface FeedFactCard {
  /** Newest publication year behind the fact, 0 when unknown. The feed is sorted by it. */
  published_year?: number;
  /** How many other facts of the same paper the feed left out. */
  related_count?: number;
  category: FeedCategory;
  domains?: FeedDomain[];
  fact_id: string;
  paper_id: string;
  paper_title: string;
  framing: string;
  claim_text: string;
  highlight_phrase: string;
  intro_question?: string;
  intro_background?: string;
  simple_finding?: string;
  plain_description?: string;
  methodology_summary?: string;
  glossary?: FactGlossaryTerm[];
  citation_short: string;
  supporting_paper_ids?: string[];
  supporting_citations?: string[];
  study_design: CausalStrength;
  study_design_label: string;
  evidence_rating: number;
  proves_causation: boolean;
  sample_size: string;
  key_caveat: string;
  evidence_quote: string;
  citation_pages: number[];
  topics: string[];
  visual_asset_id?: string | null;
  visual_theme: VisualTheme;
  verification_status: FactVerificationStatus;
  verification_probability: number;
  verification_confidence: number;
  verification_model_id: string;
  fact_status?: "active" | "updated" | "contested" | "superseded";
  version?: number;
  supersedes_fact_id?: string | null;
  superseded_by_fact_id?: string | null;
  contradicting_paper_ids?: string[];
  revision_note?: string;
  challenge_status?: ChallengeStatus;
  challenge_scope?: "none" | "library_only" | "library_and_external";
  challenge_version?: number;
  challenges?: FactChallengeEntry[];
  reconciled_takeaway?: string;
  last_challenged_at_ms?: number | null;
  status_changed_at_ms?: number | null;
  evidence_updated?: boolean;
  created_at_ms: number;
  relevance_score: number;
  matched_interests: string[];
  saved: boolean;
  liked: boolean;
  visual_image_url: string;
}

export interface FeedResponse {
  items: FeedFactCard[];
  profile: UserInterestProfile;
  available_domains?: FeedDomainCount[];
  total_verified_facts: number;
  papers_total: number;
  papers_with_facts: number;
  papers_needing_backfill: number;
  next_cursor?: string | null;
  has_more?: boolean;
}

export interface PublicStudySummary {
  paper_id: string;
  role: "primary" | "supporting" | "contradicting" | string;
  title: string;
  authors: string[];
  journal: string;
  publication_year?: number | null;
  doi: string;
  arxiv_id: string;
  source_url: string;
  page_count: number;
  summary: string;
  study_type: string;
  sample_size: string;
  main_approach: string;
  key_findings: string[];
  limitations: string[];
  topics: string[];
  citation_pages: number[];
}

export interface FactDetailResponse {
  fact: FeedFactCard;
  studies: PublicStudySummary[];
  share_path: string;
  og_image_path: string;
}

export interface PaperRelatedFactCard extends FeedFactCard {
  paper_role?: "primary" | "supporting" | "contradicting";
}

export interface PaperFactsResponse {
  paper_id: string;
  total: number;
  items: PaperRelatedFactCard[];
  /** Only with `live`: all stored facts of the paper, including rejected ones. */
  stored_fact_count?: number | null;
}

export type PaperScope = "all" | "mine";

export interface ChatMessageRecord {
  id: string;
  role: "user" | "assistant";
  content: string;
  structured_answer?: StructuredAnswer | null;
  visuals?: VisualEvidence[];
  trace_count?: number | null;
  model_id?: string | null;
  decisions?: InvocationDecisions | null;
  created_at_ms: number;
}

export interface ChatSummary {
  session_id: string;
  title: string;
  message_count: number;
  created_at_ms: number;
  updated_at_ms: number;
  last_message_preview: string;
}

export interface ChatDetail extends ChatSummary {
  messages: ChatMessageRecord[];
  notebooks?: Record<string, string>;
  session_state?: Record<string, unknown>;
  stash?: Record<string, unknown>;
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
  route?:
    | "metadata_only"
    | "single_paper_low_thinking"
    | "deep_multimodal_high_thinking"
    | "web_research";
  route_confidence?: number;
  thinking_level?: "low" | "high";
  route_probabilities?: Record<string, number>;
  selected_paper_ids?: string[];
  paper_scores?: Record<string, number>;
  needs_rag?: boolean;
  needs_rag_prob?: number;
  needs_external_search?: boolean;
  needs_external_search_prob?: number;
  needs_skills?: boolean;
  selected_skills?: string[];
  skill_scores?: Record<string, number>;
  prompt_injection_prob?: number;
  prompt_injection_confidence?: number;
  is_prompt_injection?: boolean;
  harmful_behavior_prob?: number;
  harmful_behavior_confidence?: number;
  is_harmful_behavior?: boolean;
  load_learning_skill?: boolean;
  learning_skill_prob?: number;
  latency_ms: number;
  model_id: string;
}

export interface IngestionGateDecision {
  verdict: string;
  is_research_paper_prob: number;
  is_research_paper_confidence: number;
  is_paywalled_prob: number;
  is_paywalled_confidence: number;
  prompt_injection_prob: number;
  prompt_injection_confidence: number;
  primary_field: string;
  image_kind?: string | null;
  reason: string;
  latency_ms: number;
  model_id: string;
}

export interface SafetyGuardCheckRecord {
  agent?: string;
  verdict: string;
  is_blocked?: boolean;
  prompt_injection_prob?: number;
  prompt_injection_confidence?: number;
  is_prompt_injection?: boolean;
  harmful_behavior_prob?: number;
  harmful_behavior_confidence?: number;
  is_harmful_behavior?: boolean;
  source_kind?: string;
  source_name?: string;
  reason?: string;
  error?: string;
  latency_ms?: number;
  model_id?: string;
}

export interface SafetyGuardSummary {
  total_checks: number;
  allowed_count: number;
  blocked_count: number;
  error_blocked_count?: number;
  total_latency_ms?: number;
  checks: SafetyGuardCheckRecord[];
}

export interface FactVerificationRecord {
  context?: string;
  model_id?: string;
  total_claims: number;
  verified_count: number;
  unverified_count?: number;
  rejected_count?: number;
  avg_support_probability?: number;
  latency_ms?: number;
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

export interface GoalCompletionCheckRecord {
  accomplished: boolean;
  accomplished_prob: number;
  accomplished_confidence: number;
  unaddressed_work_prob: number;
  unaddressed_work_confidence: number;
  open_tasks: string[];
  task_scores?: Record<string, number>;
  reason: string;
  attempt: number;
  latency_ms: number;
  model_id: string;
}

export interface GoalCompletionSummary {
  attempts: number;
  final_accomplished: boolean;
  resumes_triggered: number;
  total_latency_ms: number;
  checks: GoalCompletionCheckRecord[];
}

export interface ContextBudgetSnapshot {
  tokens_used: number;
  context_window_limit: number;
  utilization_ratio?: number;
  utilization_pct: number;
  remaining_tokens: number;
  message_count?: number;
  turn: number;
  max_turns: number;
  deep_mode?: boolean;
  advisory_threshold_pct?: number;
  auto_compaction_threshold_pct?: number;
  ctx_archive_index?: Record<string, string>;
  notebooks?: string[];
  todos_summary?: {
    total: number;
    completed: number;
    in_progress: number;
    pending: number;
    open_tasks?: string[];
  };
}

export interface ModelTodoItem {
  content: string;
  activeForm?: string;
  status: "pending" | "in_progress" | "completed" | string;
}

export type SuggestedActionKind = "search_internet" | "search_academic_papers";
export type SearchFollowUpMode = "web" | "academic";

export interface SuggestedAction {
  action_id: string;
  kind: SuggestedActionKind;
  label: string;
  description: string;
  prompt: string;
  search_mode: SearchFollowUpMode;
  probability: number;
  confidence: number;
}

export interface AnswerSufficiencyDecision {
  sufficient: boolean;
  sufficient_prob: number;
  sufficient_confidence: number;
  missing_from_library: boolean;
  missing_from_library_prob: number;
  missing_from_library_confidence: number;
  suggest_web_search: boolean;
  suggest_web_search_prob: number;
  suggest_web_search_confidence: number;
  suggest_academic_search: boolean;
  suggest_academic_search_prob: number;
  suggest_academic_search_confidence: number;
  suggested_actions: SuggestedAction[];
  reason: string;
  latency_ms: number;
  model_id: string;
}

export interface InvocationDecisions {
  ingestion_gate?: IngestionGateDecision;
  routing?: QueryRoutingDecision;
  claim_verification?: ClaimVerificationSummary;
  fact_verification?: FactVerificationRecord[];
  safety_guard?: SafetyGuardSummary;
  goal_completion?: GoalCompletionSummary;
  answer_sufficiency?: AnswerSufficiencyDecision;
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
  structured_answer?: StructuredAnswer | null;
  visuals?: VisualEvidence[];
  sources: SourceEvidence[];
  loop_trace: LoopEvent[];
  metrics: Record<string, unknown>;
  decisions?: InvocationDecisions;
  notebooks?: Record<string, string>;
  session_state?: Record<string, unknown>;
  stash?: Record<string, unknown>;
  ingested_papers?: PaperMetadata[];
  timestamp_ms: number;
}

export interface TraceSkillRecord {
  name: string;
  description: string;
  status: "activated" | "available";
  source?: string;
  allowed_tools?: string[];
  instructions?: string;
}

export interface TraceThinkingStep {
  step: number;
  cycle: number;
  agent_name: string;
  phase: string;
  timestamp_ms: number;
  text: string;
  stop_reason?: string | null;
  next_tools?: string[];
  redacted?: boolean;
}

export interface ExecutionTraceRecord {
  trace_id: string;
  action:
    | "ask"
    | "ingest_link"
    | "ingest_upload"
    | "backfill_facts"
    | "extract_facts"
    | "cross_paper_synthesis"
    | "crawl_references"
    | "generate_image"
    | string;
  status: "ok" | "rejected" | "paywalled" | "error";
  started_at_ms: number;
  duration_ms: number;
  session_id: string;
  user_id: string;
  job_id?: string | null;
  primary_agent?: string;
  agents?: string[];
  input_summary: string;
  output_summary: string;
  error?: string | null;
  stop_reason?: string | null;
  system_prompt?: string;
  loaded_skills?: TraceSkillRecord[];
  thinking_steps?: TraceThinkingStep[];
  notebooks?: Record<string, string>;
  session_state?: Record<string, unknown>;
  stash?: Record<string, unknown>;
  sources: SourceEvidence[];
  events: LoopEvent[];
  metrics: Record<string, unknown>;
}

export type AgentRole = "orchestrator" | "specialist" | "pipeline" | "control_plane";

export type AgentToolCategory =
  | "library"
  | "ingestion"
  | "subagent"
  | "vended"
  | "mcp"
  | "control_plane"
  | "pipeline";

export interface AgentToolSpec {
  name: string;
  description: string;
  category: AgentToolCategory;
  enabled: boolean;
  disabled_reason?: string;
  delegates_to_agent?: string | null;
  source?: string;
}

export interface AgentSkillSpec {
  name: string;
  description: string;
  instructions: string;
  allowed_tools: string[];
  source: string;
  attached_agents: string[];
}

export interface AgentDefinitionSpec {
  agent_id: string;
  display_name: string;
  role: AgentRole;
  summary: string;
  enabled: boolean;
  model_id: string;
  provider: string;
  fallback_model_id?: string;
  secondary_model_id?: string;
  actions: string[];
  invoked_by: string[];
  system_prompt: string;
  dynamic_prompt_notes: string[];
  tools: AgentToolSpec[];
  skill_names: string[];
  skill_notes: string;
  plugins: string[];
  limits: Record<string, unknown>;
}

export interface AgentsOverviewResponse {
  generated_at_ms: number;
  agents: AgentDefinitionSpec[];
  skills: AgentSkillSpec[];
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
  // Prefer the latest refreshed access token in storage if a React callback held a rotated token.
  const activeToken = token ? (getStoredAccessToken() ?? token) : null;
  if (activeToken) {
    headers.Authorization = `Bearer ${activeToken}`;
  }
  return headers;
}

async function fetchWithAutoRefresh(url: string, init: RequestInit): Promise<Response> {
  const headers = new Headers(init.headers);
  const hadAuth = headers.has("Authorization");

  if (hadAuth && !getStoredAccessToken() && hasValidRefreshSession()) {
    const fresh = await refreshAccessToken();
    if (fresh) {
      headers.set("Authorization", `Bearer ${fresh}`);
    }
  }

  const res = await fetch(url, { ...init, headers });
  if (res.status !== 401 || !hadAuth) {
    return res;
  }

  const refreshed = await refreshAccessToken();
  if (!refreshed) {
    return res;
  }

  const retryHeaders = new Headers(headers);
  retryHeaders.set("Authorization", `Bearer ${refreshed}`);
  return fetch(url, { ...init, headers: retryHeaders });
}

export class UnauthorizedError extends Error {
  constructor(message = "Your session has expired. Please sign in again.") {
    super(message);
    this.name = "UnauthorizedError";
  }
}

function toApiError(status: number, errMsg: string, hadAuth = true): Error {
  if (status === 401) {
    if (!hadAuth) {
      return new UnauthorizedError(errMsg || "Authentication required.");
    }
    const expiredMessage = "Your session has expired. Please sign in again.";
    expireSession(expiredMessage);
    return new UnauthorizedError(expiredMessage);
  }
  return new Error(errMsg);
}

function extractErrorMessage(text: string, status: number): string {
  try {
    const parsed = JSON.parse(text) as { detail?: string };
    return parsed.detail ?? (text || `HTTP ${status}`);
  } catch {
    const trimmed = text.trim();
    if (/^<!doctype\s+html|^<html[\s>]/i.test(trimmed)) {
      const titleMatch = trimmed.match(/<title[^>]*>([^<]+)<\/title>/i);
      const heading = titleMatch?.[1]?.trim();
      if (status === 504) {
        return "Request timed out while contacting the server (504 Gateway Time-out). Please retry in a few seconds.";
      }
      if (status === 502 || status === 503) {
        return `The server is temporarily unavailable (${heading || `HTTP ${status}`}). Please retry in a few seconds.`;
      }
      return heading ? `${heading} (HTTP ${status})` : `HTTP ${status}`;
    }
    return trimmed || `HTTP ${status}`;
  }
}

async function tracedFetchWithHeaders<T>(
  path: string,
  init: RequestInit,
  requestPreview?: string
): Promise<{ data: T; headers: Headers }> {
  const method = (init.method ?? "GET").toUpperCase();
  const hadAuth = new Headers(init.headers).has("Authorization");
  const started = performance.now();
  const id = crypto.randomUUID();
  const timestampMs = Date.now();

  try {
    const res = await fetchWithAutoRefresh(`${API_BASE}${path}`, init);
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
      throw toApiError(res.status, errMsg, hadAuth);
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

    return { data: parsed as T, headers: res.headers };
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

async function tracedFetch<T>(
  path: string,
  init: RequestInit,
  requestPreview?: string
): Promise<T> {
  const { data } = await tracedFetchWithHeaders<T>(path, init, requestPreview);
  return data;
}

const LIST_PAPERS_PAGE_LIMIT = 200;
const LIST_PAPERS_MAX_PAGES = 50;

export async function listPapers(
  token: string | null,
  scope: PaperScope = "all"
): Promise<PaperMetadata[]> {
  const byId = new Map<string, PaperMetadata>();
  const seenCursors = new Set<string>();
  let cursor: string | null = null;

  for (let page = 0; page < LIST_PAPERS_MAX_PAGES; page += 1) {
    const params = new URLSearchParams();
    params.set("limit", String(LIST_PAPERS_PAGE_LIMIT));
    if (scope === "mine") {
      params.set("scope", "mine");
    }
    if (cursor) {
      params.set("cursor", cursor);
    }
    const { data, headers } = await tracedFetchWithHeaders<PaperMetadata[]>(
      `/papers?${params.toString()}`,
      { headers: authHeaders(token) }
    );
    for (const item of data ?? []) {
      byId.set(item.paper_id, item);
    }
    const nextCursor = headers.get("X-Next-Cursor")?.trim() || null;
    if (!nextCursor || seenCursors.has(nextCursor)) {
      break;
    }
    seenCursors.add(nextCursor);
    cursor = nextCursor;
  }

  return Array.from(byId.values()).sort(
    (a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0)
  );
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

export type IngestionStreamEvent =
  | {
      type: "upload_progress";
      loaded: number;
      total: number;
      percent: number;
      message: string;
      timestamp_ms?: number;
    }
  | {
      type: "stage";
      stage: string;
      progress?: number | null;
      message: string;
      detail?: string;
      timestamp_ms?: number;
    }
  | {
      type: "gate_result";
      verdict: string;
      image_kind?: string;
      reason: string;
      latency_ms?: number;
      timestamp_ms?: number;
    }
  | { type: "thinking"; cycle?: number; message: string; timestamp_ms?: number }
  | { type: "thinking_delta"; delta: string; timestamp_ms?: number }
  | {
      type: "tool_start";
      tool_use_id: string;
      tool_name: string;
      label: string;
      detail?: string;
      timestamp_ms?: number;
    }
  | {
      type: "tool_update";
      tool_use_id: string;
      tool_name: string;
      detail: string;
      timestamp_ms?: number;
    }
  | {
      type: "tool_end";
      tool_use_id: string;
      tool_name: string;
      status: "ok" | "error";
      timestamp_ms?: number;
    }
  | {
      type: "todos";
      todos: IngestionTodoItem[];
      timestamp_ms?: number;
    }
  | { type: "warning"; message: string; timestamp_ms?: number }
  | { type: "paper_saved"; paper: PaperMetadata; count: number; timestamp_ms?: number }
  | { type: "batch_job_created"; job: BatchIngestionJob; timestamp_ms?: number }
  | {
      type: "done";
      status: "ingested" | "queued" | "rejected" | "paywalled" | "failed";
      reason?: string;
      paper?: PaperMetadata | null;
      papers?: PaperMetadata[];
      batch_job?: BatchIngestionJob | null;
      resolved_url?: string | null;
      method?: string;
      message?: string;
      warnings?: string[];
      stop_reason?: string | null;
      partial?: boolean;
      duration_ms?: number;
      timestamp_ms?: number;
    }
  | {
      type: "error";
      status?: "rejected" | "paywalled" | "failed";
      error: string;
      timestamp_ms?: number;
    };

export type BatchPaperItemStatus =
  | "queued"
  | "processing"
  | "saved"
  | "duplicate"
  | "paywalled"
  | "rejected"
  | "failed"
  | "cancelled";

export interface BatchPaperItem {
  item_id: string;
  index: number;
  url: string;
  title: string;
  doi: string;
  arxiv_id: string;
  notes: string;
  depth?: number;
  parent_paper_id?: string | null;
  parent_title?: string;
  status: BatchPaperItemStatus;
  paper_id?: string | null;
  saved_title?: string | null;
  message: string;
  updated_at_ms: number;
}

export interface BatchIngestionJob {
  job_id: string;
  user_id: string;
  filename: string;
  job_type?: "reading_list" | "reference_crawl" | string;
  seed_paper_id?: string | null;
  seed_paper_title?: string;
  seed_title?: string;
  max_depth?: number;
  max_papers?: number;
  max_refs_per_paper?: number;
  current_depth?: number;
  cancelled?: boolean;
  crawled_paper_ids?: string[];
  status:
    | "queued"
    | "running"
    | "completed"
    | "completed_with_errors"
    | "failed"
    | "cancelled";
  created_at_ms: number;
  updated_at_ms: number;
  created_at?: number | string;
  updated_at?: number | string;
  max_concurrency: number;
  total_items: number;
  total_dispatched?: number;
  queued_count: number;
  processing_count: number;
  saved_count: number;
  duplicate_count: number;
  paywalled_count: number;
  rejected_count: number;
  failed_count: number;
  cancelled_count?: number;
  skipped_non_paper_count: number;
  truncated_count: number;
  items: BatchPaperItem[];
}

export interface IngestionTodoItem {
  content: string;
  activeForm: string;
  status: "pending" | "in_progress" | "completed";
}

export interface IngestionStreamResult {
  status: "ingested" | "queued" | "rejected" | "paywalled" | "failed";
  paper: PaperMetadata | null;
  papers: PaperMetadata[];
  batchJob?: BatchIngestionJob | null;
  message: string;
  warnings: string[];
  durationMs?: number;
}

function formatByteSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

function putFileWithProgress(
  uploadUrl: string,
  file: File,
  contentType: string,
  opts: {
    onProgress?: (loaded: number, total: number, percent: number) => void;
    signal?: AbortSignal;
  }
): Promise<{ status: number; responseText: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const onAbort = () => {
      xhr.abort();
    };
    if (opts.signal) {
      if (opts.signal.aborted) {
        reject(new DOMException("Upload cancelled", "AbortError"));
        return;
      }
      opts.signal.addEventListener("abort", onAbort, { once: true });
    }

    xhr.upload.onprogress = (ev) => {
      const total = ev.lengthComputable && ev.total > 0 ? ev.total : file.size;
      const loaded = Math.min(ev.loaded, total);
      const percent = total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0;
      opts.onProgress?.(loaded, total, percent);
    };

    xhr.onload = () => {
      opts.signal?.removeEventListener("abort", onAbort);
      resolve({ status: xhr.status, responseText: xhr.responseText ?? "" });
    };
    xhr.onerror = () => {
      opts.signal?.removeEventListener("abort", onAbort);
      reject(new TypeError("Network error while uploading file to S3."));
    };
    xhr.onabort = () => {
      opts.signal?.removeEventListener("abort", onAbort);
      reject(new DOMException("Upload cancelled", "AbortError"));
    };

    xhr.open("PUT", uploadUrl, true);
    xhr.setRequestHeader("Content-Type", contentType);
    xhr.send(file);
  });
}

async function consumeIngestionSseStream(params: {
  res: Response;
  path: string;
  started: number;
  timestampMs: number;
  requestPreview: string;
  onEvent: (event: IngestionStreamEvent) => void;
}): Promise<IngestionStreamResult> {
  const { res, path, started, timestampMs, requestPreview, onEvent } = params;
  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();

  if (!contentType.includes("text/event-stream") || !res.body) {
    const raw = (await res.json()) as PaperMetadata & {
      status?: string;
      paper?: PaperMetadata | null;
      papers?: PaperMetadata[];
      ingestion?: { status?: string; message?: string; warnings?: string[] };
      message?: string;
      warnings?: string[];
    };
    const isMeta = typeof raw.paper_id === "string" && raw.paper_id.length > 0;
    const paper = isMeta ? (raw as PaperMetadata) : (raw.paper ?? null);
    const papers = raw.papers && raw.papers.length > 0 ? raw.papers : paper ? [paper] : [];
    const status = (
      isMeta ? "ingested" : (raw.ingestion?.status ?? raw.status ?? (paper ? "ingested" : "failed"))
    ) as IngestionStreamResult["status"];
    const message = raw.ingestion?.message ?? raw.message ?? (paper ? `Saved '${paper.title}'` : "");
    const warnings = raw.ingestion?.warnings ?? raw.warnings ?? [];
    const result: IngestionStreamResult = { status, paper, papers, message, warnings };
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path,
      status: res.status,
      ok: status === "ingested",
      durationMs: Math.round(performance.now() - started),
      requestPreview,
      responsePreview: JSON.stringify(raw).slice(0, 1500),
      error: status === "ingested" ? undefined : message,
    });
    onEvent({
      type: "done",
      status,
      paper,
      papers,
      message,
      warnings,
      timestamp_ms: Date.now(),
    });
    return result;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let eventCount = 0;
  let finalResult: IngestionStreamResult | null = null;
  let streamError: { message: string; status: IngestionStreamResult["status"] } | null = null;
  const collectedPapers: PaperMetadata[] = [];
  const collectedWarnings: string[] = [];

  const processFrame = (rawFrame: string) => {
    const lines = rawFrame.split("\n");
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const payloadStr = dataLines.join("\n").trim();
    if (!payloadStr) return;

    let parsed: IngestionStreamEvent;
    try {
      parsed = JSON.parse(payloadStr) as IngestionStreamEvent;
    } catch {
      return;
    }
    eventCount += 1;

    if (parsed.type === "paper_saved" && parsed.paper) {
      if (!collectedPapers.some((p) => p.paper_id === parsed.paper.paper_id)) {
        collectedPapers.push(parsed.paper);
      }
    } else if (parsed.type === "warning" && parsed.message) {
      if (!collectedWarnings.includes(parsed.message)) {
        collectedWarnings.push(parsed.message);
      }
    } else if (parsed.type === "done") {
      const donePapers =
        parsed.papers && parsed.papers.length > 0
          ? parsed.papers
          : parsed.paper
            ? [parsed.paper]
            : collectedPapers;
      const donePaper = parsed.paper ?? donePapers[0] ?? null;
      const doneWarnings =
        parsed.warnings && parsed.warnings.length > 0 ? parsed.warnings : collectedWarnings;
      finalResult = {
        status: parsed.status ?? (donePaper ? "ingested" : "failed"),
        paper: donePaper,
        papers: donePapers,
        batchJob: parsed.batch_job ?? null,
        message: parsed.message ?? "",
        warnings: doneWarnings,
        durationMs: parsed.duration_ms,
      };
    } else if (parsed.type === "error") {
      streamError = {
        message: parsed.error || "Ingestion stream failed",
        status: parsed.status ?? "failed",
      };
    }
    onEvent(parsed);
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let sepIndex = buffer.indexOf("\n\n");
      while (sepIndex !== -1) {
        const frame = buffer.slice(0, sepIndex);
        buffer = buffer.slice(sepIndex + 2);
        if (frame.trim()) processFrame(frame);
        sepIndex = buffer.indexOf("\n\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) processFrame(buffer);
  } catch (err) {
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path,
      status: res.status,
      ok: false,
      durationMs: Math.round(performance.now() - started),
      requestPreview,
      error: err instanceof Error ? err.message : "Ingestion SSE stream interrupted",
    });
    throw err;
  }

  if (streamError) {
    const errObj = streamError as { message: string; status: IngestionStreamResult["status"] };
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path,
      status: res.status,
      ok: false,
      durationMs: Math.round(performance.now() - started),
      requestPreview,
      error: errObj.message,
    });
    return {
      status: errObj.status,
      paper: null,
      papers: [],
      message: errObj.message,
      warnings: collectedWarnings,
    };
  }

  const resolved: IngestionStreamResult = finalResult ?? {
    status: collectedPapers.length > 0 ? "ingested" : "failed",
    paper: collectedPapers[0] ?? null,
    papers: collectedPapers,
    message:
      collectedPapers.length > 0
        ? `Saved '${collectedPapers[0].title}'`
        : "Ingestion stream ended without a completion event.",
    warnings: collectedWarnings,
  };

  recordApiLog({
    id: crypto.randomUUID(),
    timestampMs,
    method: "POST",
    path,
    status: res.status,
    ok: resolved.status === "ingested",
    durationMs: Math.round(performance.now() - started),
    requestPreview,
    responsePreview: `SSE ingestion (${eventCount} events, status=${resolved.status}): ${resolved.message.slice(0, 300)}`,
    error: resolved.status === "ingested" ? undefined : resolved.message,
  });

  return resolved;
}

export async function uploadPaperStream(params: {
  file: File;
  token: string | null;
  title?: string;
  onEvent: (event: IngestionStreamEvent) => void;
  signal?: AbortSignal;
}): Promise<IngestionStreamResult> {
  const { file, token, title, onEvent, signal } = params;
  const contentType = inferUploadContentType(file);
  const sizeLabel = formatByteSize(file.size);

  onEvent({
    type: "stage",
    stage: "uploading",
    progress: 4,
    message: `Preparing upload for ${file.name} (${sizeLabel})...`,
    timestamp_ms: Date.now(),
  });

  // 1. Try direct S3 presigned upload (AWS mode)
  const presignStarted = performance.now();
  const presignRes = await fetchWithAutoRefresh(`${API_BASE}/papers/upload-url`, {
    method: "POST",
    headers: authHeaders(token, { "Content-Type": "application/json" }),
    body: JSON.stringify({ filename: file.name, content_type: contentType }),
    signal,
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

    // 2. PUT bytes directly to S3 with live XHR upload progress
    const putStarted = performance.now();
    try {
      const s3Res = await putFileWithProgress(presignData.upload_url, file, presignData.content_type, {
        signal,
        onProgress: (loaded, total, pct) => {
          const mappedProgress = Math.min(25, 5 + Math.round((pct / 100) * 20));
          onEvent({
            type: "upload_progress",
            loaded,
            total,
            percent: pct,
            message: `Uploading to cloud storage (${formatByteSize(loaded)} / ${formatByteSize(total)} · ${pct}%)`,
            timestamp_ms: Date.now(),
          });
          onEvent({
            type: "stage",
            stage: "uploading",
            progress: mappedProgress,
            message: `Uploading file (${pct}%)...`,
            detail: `${formatByteSize(loaded)} / ${formatByteSize(total)}`,
            timestamp_ms: Date.now(),
          });
        },
      });
      const putDuration = Math.round(performance.now() - putStarted);
      if (s3Res.status < 200 || s3Res.status >= 300) {
        recordApiLog({
          id: crypto.randomUUID(),
          timestampMs: Date.now(),
          method: "PUT",
          path: `s3://${presignData.s3_key}`,
          status: s3Res.status,
          ok: false,
          durationMs: putDuration,
          requestPreview: `${file.name} (${file.size} bytes)`,
          responsePreview: s3Res.responseText.slice(0, 1000),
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

    onEvent({
      type: "stage",
      stage: "downloading_staged",
      progress: 26,
      message: "Upload complete — handing off to ingestion agent...",
      timestamp_ms: Date.now(),
    });

    // 3. Stream live ingestion progress from /papers/ingest-staged/stream
    const ingestBody = JSON.stringify({
      s3_key: presignData.s3_key,
      filename: file.name,
      content_type: presignData.content_type,
      title: title?.trim() || undefined,
    });
    const streamPath = "/papers/ingest-staged/stream";
    const started = performance.now();
    const timestampMs = Date.now();
    const streamRes = await fetchWithAutoRefresh(`${API_BASE}${streamPath}`, {
      method: "POST",
      headers: authHeaders(token, {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      }),
      body: ingestBody,
      signal,
    });

    if (streamRes.status === 404 || streamRes.status === 405) {
      const paper = await tracedFetch<PaperMetadata>(
        "/papers/ingest-staged",
        {
          method: "POST",
          headers: authHeaders(token, { "Content-Type": "application/json" }),
          body: ingestBody,
          signal,
        },
        ingestBody
      );
      onEvent({ type: "paper_saved", paper, count: 1, timestamp_ms: Date.now() });
      onEvent({
        type: "done",
        status: "ingested",
        paper,
        papers: [paper],
        message: `Saved '${paper.title}'`,
        warnings: [],
        timestamp_ms: Date.now(),
      });
      return { status: "ingested", paper, papers: [paper], message: `Saved '${paper.title}'`, warnings: [] };
    }

    if (!streamRes.ok) {
      const rawText = await streamRes.text();
      const errMsg = extractErrorMessage(rawText, streamRes.status);
      recordApiLog({
        id: crypto.randomUUID(),
        timestampMs,
        method: "POST",
        path: streamPath,
        status: streamRes.status,
        ok: false,
        durationMs: Math.round(performance.now() - started),
        requestPreview: ingestBody,
        responsePreview: rawText.slice(0, 1500),
        error: errMsg,
      });
      throw toApiError(streamRes.status, errMsg);
    }

    return consumeIngestionSseStream({
      res: streamRes,
      path: streamPath,
      started,
      timestampMs,
      requestPreview: ingestBody,
      onEvent,
    });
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
    throw toApiError(presignRes.status, errMsg);
  }

  onEvent({
    type: "stage",
    stage: "uploading",
    progress: 18,
    message: `Uploading ${file.name} (${sizeLabel})...`,
    timestamp_ms: Date.now(),
  });

  const form = new FormData();
  form.append("file", file);
  if (title?.trim()) form.append("title", title.trim());

  const streamPath = "/papers/upload/stream";
  const started = performance.now();
  const timestampMs = Date.now();
  const reqPreview = `file=${file.name} (${file.size} bytes)`;
  const streamRes = await fetchWithAutoRefresh(`${API_BASE}${streamPath}`, {
    method: "POST",
    headers: authHeaders(token, { Accept: "text/event-stream" }),
    body: form,
    signal,
  });

  if (streamRes.status === 404 || streamRes.status === 405) {
    const fallbackForm = new FormData();
    fallbackForm.append("file", file);
    if (title?.trim()) fallbackForm.append("title", title.trim());
    const paper = await tracedFetch<PaperMetadata>(
      "/papers/upload",
      {
        method: "POST",
        headers: authHeaders(token),
        body: fallbackForm,
        signal,
      },
      reqPreview
    );
    onEvent({ type: "paper_saved", paper, count: 1, timestamp_ms: Date.now() });
    onEvent({
      type: "done",
      status: "ingested",
      paper,
      papers: [paper],
      message: `Saved '${paper.title}'`,
      warnings: [],
      timestamp_ms: Date.now(),
    });
    return { status: "ingested", paper, papers: [paper], message: `Saved '${paper.title}'`, warnings: [] };
  }

  if (!streamRes.ok) {
    const rawText = await streamRes.text();
    const errMsg = extractErrorMessage(rawText, streamRes.status);
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path: streamPath,
      status: streamRes.status,
      ok: false,
      durationMs: Math.round(performance.now() - started),
      requestPreview: reqPreview,
      responsePreview: rawText.slice(0, 1500),
      error: errMsg,
    });
    throw toApiError(streamRes.status, errMsg);
  }

  return consumeIngestionSseStream({
    res: streamRes,
    path: streamPath,
    started,
    timestampMs,
    requestPreview: reqPreview,
    onEvent,
  });
}

export async function addPaperLinkStream(params: {
  url: string;
  token: string | null;
  title?: string;
  onEvent: (event: IngestionStreamEvent) => void;
  signal?: AbortSignal;
}): Promise<IngestionStreamResult> {
  const { url, token, title, onEvent, signal } = params;
  const body = JSON.stringify({ url: url.trim(), title: title?.trim() || undefined });
  const streamPath = "/papers/link/stream";
  const started = performance.now();
  const timestampMs = Date.now();

  onEvent({
    type: "stage",
    stage: "parsing",
    progress: 10,
    message: "Connecting to paper link...",
    detail: url.trim(),
    timestamp_ms: Date.now(),
  });

  const streamRes = await fetchWithAutoRefresh(`${API_BASE}${streamPath}`, {
    method: "POST",
    headers: authHeaders(token, {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    }),
    body,
    signal,
  });

  if (streamRes.status === 404 || streamRes.status === 405) {
    const paper = await addPaperLink(url, token, title);
    onEvent({ type: "paper_saved", paper, count: 1, timestamp_ms: Date.now() });
    onEvent({
      type: "done",
      status: "ingested",
      paper,
      papers: [paper],
      message: `Saved '${paper.title}'`,
      warnings: [],
      timestamp_ms: Date.now(),
    });
    return { status: "ingested", paper, papers: [paper], message: `Saved '${paper.title}'`, warnings: [] };
  }

  if (!streamRes.ok) {
    const rawText = await streamRes.text();
    const errMsg = extractErrorMessage(rawText, streamRes.status);
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path: streamPath,
      status: streamRes.status,
      ok: false,
      durationMs: Math.round(performance.now() - started),
      requestPreview: body,
      responsePreview: rawText.slice(0, 1500),
      error: errMsg,
    });
    throw toApiError(streamRes.status, errMsg);
  }

  return consumeIngestionSseStream({
    res: streamRes,
    path: streamPath,
    started,
    timestampMs,
    requestPreview: body,
    onEvent,
  });
}

export async function listIngestionJobs(
  token: string | null,
  limit = 10
): Promise<BatchIngestionJob[]> {
  return tracedFetch<BatchIngestionJob[]>(
    `/ingestion-jobs?limit=${encodeURIComponent(String(limit))}`,
    {
      method: "GET",
      headers: authHeaders(token),
    }
  );
}

export async function getIngestionJob(
  jobId: string,
  token: string | null
): Promise<BatchIngestionJob> {
  return tracedFetch<BatchIngestionJob>(
    `/ingestion-jobs/${encodeURIComponent(jobId)}`,
    {
      method: "GET",
      headers: authHeaders(token),
    }
  );
}

export async function cancelIngestionJob(
  jobId: string,
  token: string | null
): Promise<BatchIngestionJob> {
  return tracedFetch<BatchIngestionJob>(
    `/ingestion-jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: "POST",
      headers: authHeaders(token),
    }
  );
}

/** Adds up to `maxPapers` papers from the paper's own reference list, in the background. */
export async function addPaperReferences(
  paperId: string,
  maxPapers: number,
  token: string | null
): Promise<BatchIngestionJob> {
  const body = JSON.stringify({
    max_depth: 1,
    max_papers: maxPapers,
    max_refs_per_paper: maxPapers,
  });
  return tracedFetch<BatchIngestionJob>(
    `/papers/${encodeURIComponent(paperId)}/crawl-references`,
    {
      method: "POST",
      headers: authHeaders(token, { "Content-Type": "application/json" }),
      body,
    },
    body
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

export interface PaperSearchHit {
  paper: PaperMetadata;
  match_field: string;
  snippet: string;
}

export interface PaperPageBlock {
  block_type: "paragraph" | "figure_image" | "table_image" | string;
  text?: string;
  asset_id?: string;
  caption?: string;
  markdown_table?: string;
  bbox?: number[];
}

export interface PaperDocumentVisualAsset {
  asset_id: string;
  paper_id: string;
  page_number: number;
  kind: "embedded_image" | "figure_page" | "table_image" | "uploaded_image" | string;
  mime_type: string;
  width?: number;
  height?: number;
  caption: string;
  bbox?: number[];
  markdown_table?: string;
  image_url: string;
}

export interface PaperDocumentPage {
  page_number: number;
  text: string;
  blocks?: PaperPageBlock[];
}

export interface PaperDocumentView {
  metadata: PaperMetadata;
  filename: string;
  content_type: string;
  has_raw_file: boolean;
  has_raw_pdf: boolean;
  download_url?: string | null;
  pages: PaperDocumentPage[];
  visual_assets?: PaperDocumentVisualAsset[];
  full_text: string;
}

export type AgentStreamEvent =
  | { type: "status"; phase?: string; message: string; session_id?: string; timestamp_ms?: number }
  | { type: "thinking"; cycle?: number; message: string; timestamp_ms?: number }
  | { type: "thinking_delta"; delta: string; timestamp_ms?: number }
  | {
      type: "tool_start";
      tool_use_id: string;
      tool_name: string;
      label: string;
      detail?: string;
      timestamp_ms?: number;
    }
  | {
      type: "tool_update";
      tool_use_id: string;
      tool_name: string;
      detail: string;
      timestamp_ms?: number;
    }
  | {
      type: "tool_end";
      tool_use_id: string;
      tool_name: string;
      status: "ok" | "error";
      timestamp_ms?: number;
    }
  | { type: "structured_answer"; structured_answer: StructuredAnswer; timestamp_ms?: number }
  | {
      type: "session_state";
      notebooks?: Record<string, string>;
      session_state?: Record<string, unknown>;
      stash?: Record<string, unknown>;
      timestamp_ms?: number;
    }
  | {
      type: "context_budget";
      context_budget: ContextBudgetSnapshot;
      timestamp_ms?: number;
    }
  | {
      type: "goal_check";
      goal_completion: GoalCompletionSummary;
      will_resume?: boolean;
      timestamp_ms?: number;
    }
  | {
      type: "follow_up";
      id: string;
      status: "applied" | "rejected";
      text: string;
      reason?: string | null;
      timestamp_ms?: number;
    }
  | { type: "text_delta"; delta: string; timestamp_ms?: number }
  | ({ type: "done" } & InvocationResult)
  | { type: "error"; error: string; session_id?: string; timestamp_ms?: number };

/** Add a message to the answer that is still running; false means it can no longer take one. */
export async function sendFollowUp(params: {
  sessionId: string;
  followUpId: string;
  prompt: string;
  token: string | null;
}): Promise<boolean> {
  const { accepted } = await tracedFetch<{ accepted: boolean }>("/invocations/follow-up", {
    method: "POST",
    headers: authHeaders(params.token, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      session_id: params.sessionId,
      follow_up_id: params.followUpId,
      prompt: params.prompt,
    }),
  });
  return accepted;
}

export async function searchPapers(
  query: string,
  token: string | null,
  scope: PaperScope = "all",
  limit?: number
): Promise<PaperSearchHit[]> {
  const scopeParam = scope === "mine" ? "&scope=mine" : "";
  const limitParam = limit ? `&limit=${limit}` : "";
  return tracedFetch<PaperSearchHit[]>(
    `/papers/search?q=${encodeURIComponent(query)}${scopeParam}${limitParam}`,
    {
      headers: authHeaders(token),
    }
  );
}

export interface WorkspacePaper extends PaperMetadata {
  /** Main topic of the paper's facts; null while it has none. */
  topic: string | null;
}

export interface WorkspaceFact {
  fact_id: string;
  /** The user's paper that the fact comes from or draws on. */
  paper_id: string;
  title: string;
  topic: string;
}

export interface Workspace {
  papers: WorkspacePaper[];
  facts: WorkspaceFact[];
}

/** The user's own papers and the titles of their facts. */
export async function getWorkspace(token: string | null): Promise<Workspace> {
  return tracedFetch<Workspace>("/workspace", { headers: authHeaders(token) });
}

/** Adds a library paper to "My papers", or takes a paper out without deleting it. */
export async function setInMyPapers(
  paperId: string,
  included: boolean,
  token: string | null
): Promise<void> {
  await tracedFetch(`/workspace/papers/${encodeURIComponent(paperId)}`, {
    method: included ? "POST" : "DELETE",
    headers: authHeaders(token),
  });
}

/** A named set of the user's papers, with the chats held about them. */
export interface Project {
  project_id: string;
  name: string;
  created_at_ms: number;
  paper_ids: string[];
  session_ids: string[];
}

function projectRequest<T>(
  path: string,
  method: string,
  token: string | null,
  body?: unknown
): Promise<T> {
  return tracedFetch<T>(`/projects${path}`, {
    method,
    headers: authHeaders(token, body ? { "Content-Type": "application/json" } : undefined),
    body: body ? JSON.stringify(body) : undefined,
  });
}

export function listProjects(token: string | null): Promise<Project[]> {
  return projectRequest("", "GET", token);
}

export function createProject(name: string, token: string | null): Promise<Project> {
  return projectRequest("", "POST", token, { name });
}

export function renameProject(id: string, name: string, token: string | null): Promise<Project> {
  return projectRequest(`/${encodeURIComponent(id)}`, "PATCH", token, { name });
}

/** Keeps the project's papers in "My papers" and its chats in the chat list. */
export async function deleteProject(id: string, token: string | null): Promise<void> {
  await projectRequest(`/${encodeURIComponent(id)}`, "DELETE", token);
}

/** Adding a paper to a project also adds it to "My papers". */
export function setInProject(
  id: string,
  paperId: string,
  included: boolean,
  token: string | null
): Promise<Project> {
  const path = `/${encodeURIComponent(id)}/papers/${encodeURIComponent(paperId)}`;
  return projectRequest(path, included ? "POST" : "DELETE", token);
}

export function listProjectChats(id: string, token: string | null): Promise<ChatSummary[]> {
  return projectRequest(`/${encodeURIComponent(id)}/chats`, "GET", token);
}

export function addProjectChat(
  id: string,
  sessionId: string,
  token: string | null
): Promise<Project> {
  const path = `/${encodeURIComponent(id)}/chats/${encodeURIComponent(sessionId)}`;
  return projectRequest(path, "POST", token);
}

/** Library papers on a similar topic, best match first, without the paper itself. */
export async function findRelatedPapers(
  paper: PaperMetadata,
  count: number,
  token: string | null
): Promise<PaperMetadata[]> {
  const params = new URLSearchParams({
    q: [paper.title, ...(paper.analysis?.topics ?? [])].join(", ").slice(0, 400),
    // Several hits can come from one paper, so ask for more hits than papers.
    limit: "30",
    exclude_paper_id: paper.paper_id,
  });
  const hits = await tracedFetch<PaperSearchHit[]>(`/papers/search?${params.toString()}`, {
    headers: authHeaders(token),
  });
  return hits.map((hit) => hit.paper).slice(0, count);
}

export async function listChats(
  token: string | null,
  limit = 50
): Promise<ChatSummary[]> {
  return tracedFetch<ChatSummary[]>(`/chats?limit=${limit}`, {
    headers: authHeaders(token),
  });
}

export async function getChat(
  sessionId: string,
  token: string | null
): Promise<ChatDetail> {
  return tracedFetch<ChatDetail>(`/chats/${encodeURIComponent(sessionId)}`, {
    headers: authHeaders(token),
  });
}

export async function deleteChat(
  sessionId: string,
  token: string | null
): Promise<void> {
  await tracedFetch(`/chats/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
    headers: authHeaders(token),
  });
}

export async function deleteAccountData(
  token: string | null
): Promise<{ deleted: boolean; deleted_chats: number; deleted_interests: boolean }> {
  return tracedFetch<{ deleted: boolean; deleted_chats: number; deleted_interests: boolean }>(
    "/account/data",
    {
      method: "DELETE",
      headers: authHeaders(token),
    }
  );
}

export async function getPaperDocument(
  paperId: string,
  token: string | null
): Promise<PaperDocumentView> {
  return tracedFetch<PaperDocumentView>(`/papers/${encodeURIComponent(paperId)}/document`, {
    headers: authHeaders(token),
  });
}

/** `live` reads the paper's stored facts directly instead of waiting for the feed cache. */
export async function getPaperFacts(
  paperId: string,
  token: string | null,
  options: { live?: boolean } = {}
): Promise<PaperFactsResponse> {
  const query = options.live ? "?live=true" : "";
  return tracedFetch<PaperFactsResponse>(`/papers/${encodeURIComponent(paperId)}/facts${query}`, {
    headers: authHeaders(token),
  });
}

/** Admins only. Queues a new extraction that overwrites the paper's stored facts. */
export async function reextractPaperFacts(
  paperId: string,
  token: string | null
): Promise<{ requested_at_ms: number }> {
  return tracedFetch<{ requested_at_ms: number }>(
    `/admin/papers/${encodeURIComponent(paperId)}/reextract-facts`,
    { method: "POST", headers: authHeaders(token) }
  );
}

export async function fetchPaperFileBlob(
  paperId: string,
  token: string | null
): Promise<{ blob: Blob; contentType: string }> {
  const path = `/papers/${encodeURIComponent(paperId)}/file`;
  const started = performance.now();
  const res = await fetchWithAutoRefresh(`${API_BASE}${path}`, {
    headers: authHeaders(token),
  });
  const durationMs = Math.round(performance.now() - started);
  if (!res.ok) {
    const rawText = await res.text();
    const errMsg = extractErrorMessage(rawText, res.status);
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs: Date.now(),
      method: "GET",
      path,
      status: res.status,
      ok: false,
      durationMs,
      error: errMsg,
    });
    throw toApiError(res.status, errMsg);
  }
  const blob = await res.blob();
  const contentType = res.headers.get("content-type") || blob.type || "application/octet-stream";
  recordApiLog({
    id: crypto.randomUUID(),
    timestampMs: Date.now(),
    method: "GET",
    path,
    status: res.status,
    ok: true,
    durationMs,
    responsePreview: `${contentType} (${blob.size} bytes)`,
  });
  return { blob, contentType };
}

export async function fetchVisualAssetBlobUrl(
  imageUrl: string,
  token: string | null
): Promise<string> {
  const normalizedUrl = imageUrl.startsWith("http")
    ? imageUrl
    : imageUrl.startsWith("/api/")
      ? `${API_BASE}${imageUrl.slice(4)}`
      : `${API_BASE}${imageUrl.startsWith("/") ? imageUrl : `/${imageUrl}`}`;
  const headers = authHeaders(token ?? getStoredAccessToken());
  const hadAuth = Boolean(headers.Authorization);
  const res = await fetchWithAutoRefresh(normalizedUrl, { headers });
  if (!res.ok) {
    throw toApiError(res.status, `Failed to fetch visual (${res.status})`, hadAuth);
  }
  const blob = await res.blob();
  return URL.createObjectURL(blob);
}

export async function askPapers(params: {
  prompt: string;
  sessionId: string;
  paperIds?: string[];
  modelId?: string;
  deepMode?: boolean;
  metadata?: Record<string, unknown>;
  images?: ChatImageAttachment[];
  token: string | null;
}): Promise<InvocationResult> {
  const payload = {
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: params.paperIds && params.paperIds.length > 0 ? params.paperIds : undefined,
    model_id: params.modelId || undefined,
    deep_mode: Boolean(params.deepMode),
    metadata: params.metadata && Object.keys(params.metadata).length > 0 ? params.metadata : undefined,
    images: params.images && params.images.length > 0 ? params.images : undefined,
  };
  const body = JSON.stringify(payload);
  const logPreview = JSON.stringify({
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: payload.paper_ids,
    model_id: payload.model_id,
    deep_mode: payload.deep_mode,
    metadata: payload.metadata,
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

export async function askPapersStream(params: {
  prompt: string;
  sessionId: string;
  paperIds?: string[];
  modelId?: string;
  deepMode?: boolean;
  metadata?: Record<string, unknown>;
  images?: ChatImageAttachment[];
  token: string | null;
  onEvent: (event: AgentStreamEvent) => void;
  signal?: AbortSignal;
}): Promise<InvocationResult> {
  const path = "/invocations/stream";
  const payload = {
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: params.paperIds && params.paperIds.length > 0 ? params.paperIds : undefined,
    model_id: params.modelId || undefined,
    deep_mode: Boolean(params.deepMode),
    metadata: params.metadata && Object.keys(params.metadata).length > 0 ? params.metadata : undefined,
    images: params.images && params.images.length > 0 ? params.images : undefined,
  };
  const body = JSON.stringify(payload);
  const logPreview = JSON.stringify({
    prompt: params.prompt,
    session_id: params.sessionId,
    paper_ids: payload.paper_ids,
    model_id: payload.model_id,
    deep_mode: payload.deep_mode,
    metadata: payload.metadata,
    images: params.images?.map((i) => ({
      filename: i.filename,
      content_type: i.content_type,
      b64_chars: i.data_b64.length,
    })),
  });

  const started = performance.now();
  const timestampMs = Date.now();
  const res = await fetchWithAutoRefresh(`${API_BASE}${path}`, {
    method: "POST",
    headers: authHeaders(params.token, {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    }),
    body,
    signal: params.signal,
  });

  if (res.status === 404 || res.status === 405) {
    return askPapers({
      prompt: params.prompt,
      sessionId: params.sessionId,
      paperIds: params.paperIds,
      modelId: params.modelId,
      deepMode: params.deepMode,
      metadata: params.metadata,
      images: params.images,
      token: params.token,
    });
  }

  if (!res.ok) {
    const rawText = await res.text();
    const errMsg = extractErrorMessage(rawText, res.status);
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path,
      status: res.status,
      ok: false,
      durationMs: Math.round(performance.now() - started),
      requestPreview: logPreview,
      responsePreview: rawText.slice(0, 1500),
      error: errMsg,
    });
    throw toApiError(res.status, errMsg);
  }

  const contentType = (res.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType.includes("text/event-stream") || !res.body) {
    const json = (await res.json()) as InvocationResult;
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path,
      status: res.status,
      ok: true,
      durationMs: Math.round(performance.now() - started),
      requestPreview: body,
      responsePreview: JSON.stringify(json).slice(0, 1500),
    });
    params.onEvent({ type: "done", ...json });
    return json;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  const streamState: {
    finalResult: InvocationResult | null;
    accumulatedText: string;
    latestStructured: StructuredAnswer | null;
    eventCount: number;
  } = {
    finalResult: null,
    accumulatedText: "",
    latestStructured: null,
    eventCount: 0,
  };

  const processFrame = (rawFrame: string) => {
    const lines = rawFrame.split("\n");
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith(":")) continue;
      if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const payloadStr = dataLines.join("\n").trim();
    if (!payloadStr) return;

    let parsed: AgentStreamEvent;
    try {
      parsed = JSON.parse(payloadStr) as AgentStreamEvent;
    } catch {
      return;
    }
    streamState.eventCount += 1;
    if (parsed.type === "text_delta") {
      streamState.accumulatedText += parsed.delta;
    } else if (parsed.type === "structured_answer") {
      streamState.latestStructured = parsed.structured_answer;
    } else if (parsed.type === "done") {
      streamState.finalResult = parsed;
    } else if (parsed.type === "error") {
      throw new Error(parsed.error || "Agent streaming error");
    }
    params.onEvent(parsed);
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let sepIndex = buffer.indexOf("\n\n");
      while (sepIndex !== -1) {
        const frame = buffer.slice(0, sepIndex);
        buffer = buffer.slice(sepIndex + 2);
        if (frame.trim()) {
          processFrame(frame);
        }
        sepIndex = buffer.indexOf("\n\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      processFrame(buffer);
    }
  } catch (err) {
    recordApiLog({
      id: crypto.randomUUID(),
      timestampMs,
      method: "POST",
      path,
      status: res.status,
      ok: false,
      durationMs: Math.round(performance.now() - started),
      requestPreview: body,
      error: err instanceof Error ? err.message : "SSE stream interrupted",
    });
    throw err;
  }

  const result: InvocationResult = streamState.finalResult ?? {
    response: streamState.accumulatedText || streamState.latestStructured?.short_answer || "",
    session_id: params.sessionId,
    model_id: "",
    structured_answer: streamState.latestStructured,
    sources: [],
    loop_trace: [],
    metrics: {},
    timestamp_ms: Date.now(),
  };

  recordApiLog({
    id: crypto.randomUUID(),
    timestampMs,
    method: "POST",
    path,
    status: res.status,
    ok: true,
    durationMs: Math.round(performance.now() - started),
    requestPreview: body,
    responsePreview: `SSE stream completed (${streamState.eventCount} events): ${result.response.slice(0, 300)}`,
  });

  return result;
}

export type RuntimeConfigMap = Record<string, Record<string, unknown>>;

export interface ListTracesOptions {
  limit?: number;
  agent?: string;
  action?: string;
  status?: string;
  jobId?: string;
}

export async function listTraces(
  token: string | null,
  limitOrOpts: number | ListTracesOptions = 50,
  agent?: string
): Promise<ExecutionTraceRecord[]> {
  const opts: ListTracesOptions =
    typeof limitOrOpts === "number" ? { limit: limitOrOpts, agent } : limitOrOpts;
  const params = new URLSearchParams({ limit: String(opts.limit ?? 50) });
  if (opts.agent && opts.agent !== "all") {
    params.set("agent", opts.agent);
  }
  if (opts.action && opts.action !== "all") {
    params.set("action", opts.action);
  }
  if (opts.status && opts.status !== "all") {
    params.set("status", opts.status);
  }
  if (opts.jobId && opts.jobId.trim()) {
    params.set("job_id", opts.jobId.trim());
  }
  return tracedFetch<ExecutionTraceRecord[]>(`/traces?${params.toString()}`, {
    headers: authHeaders(token),
  });
}

export interface TimelineEntry {
  timestamp_ms: number;
  time_utc: string;
  offset_ms: number;
  source: "BFF ECS" | "AgentCore" | "Batch Worker" | "Decision 1" | "Tool" | "Trace" | string;
  level: "info" | "warn" | "error";
  event: string;
  details?: string | null;
}

export interface TraceTimelineResponse {
  trace_id: string;
  action: string;
  status: string;
  started_at_ms: number;
  duration_ms: number;
  cloudwatch_enabled: boolean;
  cloudwatch_log_groups: string[];
  cloudwatch_error?: string | null;
  entries: TimelineEntry[];
}

export async function getTraceTimeline(
  token: string | null,
  traceId: string,
  includeCloudwatch = true
): Promise<TraceTimelineResponse> {
  return tracedFetch<TraceTimelineResponse>(
    `/traces/${encodeURIComponent(traceId)}/timeline?include_cloudwatch=${includeCloudwatch ? "true" : "false"}`,
    {
      headers: authHeaders(token),
    }
  );
}

export async function getRuntimeConfig(token: string | null): Promise<RuntimeConfigMap> {
  return tracedFetch<RuntimeConfigMap>("/config", {
    headers: authHeaders(token),
  });
}

export async function getAgentsOverview(
  token: string | null,
  refresh = false
): Promise<AgentsOverviewResponse> {
  const qs = refresh ? "?refresh=true" : "";
  return tracedFetch<AgentsOverviewResponse>(`/agents${qs}`, {
    headers: authHeaders(token),
  });
}

export interface RagSearchLatency {
  vector_ms: number;
  embed_ms?: number;
  dense_ms?: number;
  bm25_ms: number;
  bm25_index_load_ms: number;
  bm25_score_ms: number;
  rrf_ms: number;
  rerank_ms: number;
  total_ms: number;
}

export interface Bm25TermContribution {
  term: string;
  tf: number;
  df: number;
  idf: number;
  score: number;
}

export interface Bm25HitExplanation {
  doc_len: number;
  avg_doc_len: number;
  length_norm: number;
  matched_terms: Bm25TermContribution[];
}

export interface RagSearchHit {
  rank: number;
  key: string;
  paper_id: string;
  title: string;
  chunk_type: string;
  page_number?: number | null;
  chunk_index?: number | null;
  content: string;
  char_count: number;
  metadata: Record<string, unknown>;
  vector_distance?: number | null;
  vector_similarity?: number | null;
  bm25_score?: number | null;
  bm25_explanation?: Bm25HitExplanation | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
  retrieval_sources: string[];
  vector_rank?: number | null;
  bm25_rank?: number | null;
  rrf_rank?: number | null;
  rank_delta_from_rrf?: number | null;
}

export interface Bm25QueryAnalysis {
  raw_query?: string;
  analyzer?: string;
  backend?: string;
  tokens?: string[];
  unique_tokens?: string[];
  removed_stopwords?: string[];
  expanded_sub_tokens?: string[];
  sparse_bucket_count?: number;
  sparse_indices?: number[];
  matched_terms?: {
    term: string;
    tf?: number;
    bucket_id?: number;
    weight?: number;
    df?: number;
    corpus_tf?: number;
    idf?: number;
  }[];
  oov_terms?: string[];
  corpus_doc_count?: number;
  load_ms?: number;
  analyze_ms?: number;
}

export interface RagSearchTrace {
  search_id: string;
  timestamp_ms: number;
  source:
    | "memory_injection"
    | "search_papers_tool"
    | "ui_search"
    | "rag_eval_playground"
    | "fact_synthesis"
    | "direct";
  query: string;
  mode: string;
  top_k: number;
  allowed_paper_ids?: string[] | null;
  excluded_paper_ids?: string[] | null;
  session_id: string;
  trace_id: string;
  embedding_model: string;
  embedding_dimensions?: number | null;
  reranker_model: string;
  reranker_used: boolean;
  rrf_k: number;
  bm25_query_analysis: Bm25QueryAnalysis;
  latency: RagSearchLatency;
  counts: {
    vector_hits?: number;
    bm25_hits?: number;
    rrf_candidates?: number;
    overlap_count?: number;
    vector_only_count?: number;
    bm25_only_count?: number;
    reranked_hits?: number;
  };
  vector_results: RagSearchHit[];
  bm25_results: RagSearchHit[];
  rrf_results: RagSearchHit[];
  reranked_results: RagSearchHit[];
}

export interface RagEvalDocument extends PaperMetadata {
  raw_size_bytes?: number;
  has_raw_image?: boolean;
  raw_storage_key?: string | null;
  document_storage_key?: string | null;
  vector_chunk_count: number;
  lexical_chunk_count: number;
  total_chunk_chars: number;
  in_sync: boolean;
}

export interface RagEvalChunk {
  key: string;
  full_key: string;
  pk: string;
  sk: string;
  paper_id: string;
  title: string;
  chunk_type: string;
  page_number?: number | null;
  chunk_index?: number | null;
  content: string;
  char_count: number;
  word_count: number;
  metadata: Record<string, unknown>;
  vector_indexed: boolean;
  vector_dimensions: number;
  vector_l2_norm?: number | null;
  vector_preview: number[];
  stored_bytes: number;
  compressed: boolean;
  s3_offloaded: boolean;
  lexical_indexed: boolean;
}

export interface RagEvalDatabaseStructure {
  storage_engine: string;
  table_name: string;
  vector_index: {
    index_name: string;
    vector_attribute: string;
    distance_function: string;
    dimensions?: number | null;
    partition_key: string;
    projection: string;
  };
  s3_offload: {
    bucket: string;
    prefix: string;
    threshold_bytes: number;
    compression: string;
  };
  retrieval_pipeline: {
    backend?: string;
    retrieval_mode: string;
    default_search_results: number;
    rerank_candidates: number;
    bm25_candidates: number;
    rrf_k: number;
    text_chunk_chars: number;
    max_text_chunks_per_paper: number;
    embedder: {
      class: string;
      model_id: string;
      dimensions?: number | null;
      endpoint_url: string;
      api_format: string;
      supports_multimodal: boolean;
    };
    reranker: {
      enabled: boolean;
      class: string;
      model_id: string;
      endpoint_url: string;
    };
  };
  item_attributes: { name: string; type: string; description: string }[];
  namespaces: {
    namespace: string;
    pk: string;
    prefix: string;
    purpose: string;
    item_count: number;
    sample_keys: string[];
  }[];
  search_engine?: Record<string, unknown>;
}

export interface RagEvalBm25Index {
  algorithm: string;
  managed_by?: string;
  lexical_version: string;
  load_latency_ms: number;
  search_engine_stats?: Record<string, unknown>;
  parameters: {
    idf_formula?: string;
    score_formula?: string;
    analyzer?: string;
    fields?: string;
    hybrid_mode?: string;
    tokenizer_regex?: string;
    stopword_count?: number;
    stopwords_sample?: string[];
  };
  corpus_stats: {
    doc_count: number;
    deleted_count?: number;
    store_size_bytes?: number;
    indexed_papers?: number;
  };
}

export interface RagEvalOverview {
  measured_at_ms: number;
  filter_paper_id?: string | null;
  latency_ms: {
    catalog_list_ms: number;
    memory_inspect_ms: number;
    bm25_load_ms: number;
    searches_load_ms: number;
    total_ms: number;
  };
  database_structure: RagEvalDatabaseStructure;
  documents: RagEvalDocument[];
  total_chunks?: number;
  total_vector_chunks?: number;
  total_lexical_chunks?: number;
  chunks_truncated?: boolean;
  chunks: RagEvalChunk[];
  bm25_index: RagEvalBm25Index;
  search_latency_summary: {
    total_searches: number;
    avg_total_ms: number;
    p50_total_ms: number;
    p95_total_ms: number;
    avg_vector_ms: number;
    avg_bm25_ms: number;
    avg_rrf_ms: number;
    avg_rerank_ms: number;
    by_mode: Record<string, number>;
    by_source: Record<string, number>;
  };
  recent_searches: RagSearchTrace[];
}

export async function getRagEvalsOverview(
  token: string | null,
  opts?: {
    paperId?: string;
    searchLimit?: number;
    includeChunks?: boolean;
    chunkLimit?: number;
    includeVectors?: boolean;
    compactSearches?: boolean;
  }
): Promise<RagEvalOverview> {
  const params = new URLSearchParams();
  if (opts?.paperId) params.set("paper_id", opts.paperId);
  if (opts?.searchLimit) params.set("search_limit", String(opts.searchLimit));
  if (opts?.includeChunks !== undefined) {
    params.set("include_chunks", opts.includeChunks ? "true" : "false");
  }
  if (opts?.chunkLimit) params.set("chunk_limit", String(opts.chunkLimit));
  if (opts?.includeVectors !== undefined) {
    params.set("include_vectors", opts.includeVectors ? "true" : "false");
  }
  if (opts?.compactSearches !== undefined) {
    params.set("compact_searches", opts.compactSearches ? "true" : "false");
  }
  const qs = params.toString() ? `?${params.toString()}` : "";
  return tracedFetch<RagEvalOverview>(`/rag-evals/overview${qs}`, {
    headers: authHeaders(token),
  });
}

export async function runRagEvalSearch(params: {
  query: string;
  mode?: "hybrid" | "semantic" | "keyword";
  topK?: number;
  paperIds?: string[];
  excludedPaperIds?: string[];
  record?: boolean;
  token: string | null;
}): Promise<RagSearchTrace> {
  const body = JSON.stringify({
    query: params.query.trim(),
    mode: params.mode ?? "hybrid",
    top_k: params.topK ?? 8,
    paper_ids: params.paperIds && params.paperIds.length > 0 ? params.paperIds : undefined,
    excluded_paper_ids:
      params.excludedPaperIds && params.excludedPaperIds.length > 0
        ? params.excludedPaperIds
        : undefined,
    record: params.record ?? true,
  });
  return tracedFetch<RagSearchTrace>(
    "/rag-evals/search",
    {
      method: "POST",
      headers: authHeaders(params.token, { "Content-Type": "application/json" }),
      body,
    },
    body
  );
}

export async function tokenizeBm25Query(
  text: string,
  token: string | null
): Promise<Bm25QueryAnalysis> {
  const body = JSON.stringify({ text });
  return tracedFetch<Bm25QueryAnalysis>(
    "/rag-evals/bm25/tokenize",
    {
      method: "POST",
      headers: authHeaders(token, { "Content-Type": "application/json" }),
      body,
    },
    body
  );
}

export async function getFeed(
  token: string | null,
  opts?: {
    topic?: string | null;
    domain?: string | null;
    category?: FeedCategory | null;
    theme?: string | null;
    query?: string | null;
    savedOnly?: boolean;
    includeUnverified?: boolean;
    limit?: number;
    cursor?: string | null;
  }
): Promise<FeedResponse> {
  const params = new URLSearchParams();
  if (opts?.topic) params.set("topic", opts.topic);
  if (opts?.domain) params.set("domain", opts.domain);
  if (opts?.category) params.set("category", opts.category);
  if (opts?.theme) params.set("theme", opts.theme);
  if (opts?.query && opts.query.trim()) params.set("q", opts.query.trim());
  if (opts?.savedOnly) params.set("saved_only", "true");
  if (typeof opts?.includeUnverified === "boolean") {
    params.set("include_unverified", opts.includeUnverified ? "true" : "false");
  }
  if (opts?.limit) params.set("limit", String(opts.limit));
  if (opts?.cursor) params.set("cursor", opts.cursor);
  const qs = params.toString() ? `?${params.toString()}` : "";
  return tracedFetch<FeedResponse>(`/feed${qs}`, {
    headers: authHeaders(token),
  });
}

/** Every fact the user saved. */
export async function getSavedFacts(token: string | null): Promise<FeedFactCard[]> {
  const facts: FeedFactCard[] = [];
  let cursor: string | null | undefined;
  do {
    const page = await getFeed(token, { savedOnly: true, limit: 100, cursor });
    facts.push(...page.items);
    cursor = page.next_cursor;
  } while (cursor);
  return facts;
}

export async function sendFactFeedback(
  factId: string,
  action: "save" | "unsave" | "like" | "unlike" | "dismiss",
  token: string | null
): Promise<UserInterestProfile> {
  const body = JSON.stringify({ action });
  return tracedFetch<UserInterestProfile>(
    `/feed/${encodeURIComponent(factId)}/feedback`,
    {
      method: "POST",
      headers: authHeaders(token, { "Content-Type": "application/json" }),
      body,
    },
    body
  );
}

export function buildFactShareUrl(factId: string): string {
  const path = `/facts/${encodeURIComponent(factId)}`;
  if (typeof window === "undefined") return path;
  return `${window.location.origin}${path}`;
}

/** Headline of a shared fact, as its preview shows it. */
export function factShareTitle(fact: Pick<FeedFactCard, "intro_question" | "claim_text">): string {
  return fact.intro_question?.trim() || fact.claim_text;
}

/** Loads a link's preview page and picture, so messaging apps find both ready at the edge. */
function warmPreview(urls: string[]): void {
  for (const url of urls) {
    // Sharing works without this; the preview is only slower.
    void fetch(url, { credentials: "omit", cache: "no-store" }).catch(() => undefined);
  }
}

export function warmSharePreview(factId: string): void {
  const id = encodeURIComponent(factId);
  warmPreview([`/facts/${id}`, `${API_BASE}/feed/${id}/og-image.png`]);
}

export function buildPaperShareUrl(paperId: string): string {
  return `${window.location.origin}/paper/${encodeURIComponent(paperId)}`;
}

export function warmPaperSharePreview(paperId: string): void {
  const id = encodeURIComponent(paperId);
  warmPreview([`/paper/${id}`, `${API_BASE}/public/papers/${id}/og-image.png`]);
}

/** A fact as one line in a paper's list. */
export interface PaperFactRow {
  fact_id: string;
  headline: string;
  /** Short answer to the headline; empty when the headline is the claim itself. */
  answer: string;
}

export interface PublicPaper {
  paper: PublicStudySummary;
  facts: PaperFactRow[];
}

export interface RecentPaper extends PublicPaper {
  added_at_ms: number;
}

/** The papers added last that have facts. These three calls need no sign-in. */
export async function getRecentPapers(limit: number): Promise<RecentPaper[]> {
  return (await tracedFetch<{ items: RecentPaper[] }>(`/public/papers/recent?limit=${limit}`, {})).items;
}

export async function getPublicPaper(paperId: string): Promise<PublicPaper> {
  return tracedFetch<PublicPaper>(`/public/papers/${encodeURIComponent(paperId)}`, {});
}

export async function searchPublicPapers(query: string): Promise<PublicStudySummary[]> {
  const found = await tracedFetch<{ papers: PublicStudySummary[] }>(
    `/public/papers/search?q=${encodeURIComponent(query)}`,
    {}
  );
  return found.papers;
}

export async function getFactDetail(
  factId: string,
  token: string | null
): Promise<FactDetailResponse> {
  return tracedFetch<FactDetailResponse>(`/feed/${encodeURIComponent(factId)}`, {
    headers: authHeaders(token),
  });
}

export interface AccountSessionInfo {
  user_id: string;
  email: string;
  capabilities?: string[];
}

export type AdminSource = "cognito_group" | "role_store" | "bootstrap_env" | "local_dev" | "none";

export interface AdminUserRecord {
  user_id: string;
  email: string;
  username: string;
  status: string;
  enabled: boolean;
  is_admin: boolean;
  admin_source: AdminSource;
  granted_by: string;
  granted_at_ms?: number | null;
  created_at_ms?: number | null;
  last_seen_at_ms?: number | null;
  can_demote: boolean;
}

export interface QueueEventTypeSpec {
  task_type: string;
  display_name: string;
  description: string;
  producers: string[];
  consumer: string;
  target_agent: string;
  target_action: string;
  idempotency: string;
  retry_policy: string;
  chains_to: string[];
  payload_schema: Record<string, string>;
}

export interface QueueLiveMetrics {
  available: boolean;
  messages_visible?: number | null;
  messages_in_flight?: number | null;
  messages_delayed?: number | null;
  visibility_timeout_s?: number | null;
  retention_period_s?: number | null;
  delay_seconds?: number | null;
  max_receive_count?: number | null;
  redrive_target_arn?: string | null;
  queue_arn?: string | null;
  error?: string | null;
}

export interface MessageQueueSpec {
  queue_id: string;
  name: string;
  service: "SQS" | "SNS" | "EventBridge" | "DynamoDB Streams";
  kind: "sqs_standard" | "sqs_dlq" | "sns_topic" | "eventbridge_bus" | "dynamodb_stream";
  status: "active" | "local_fallback" | "not_provisioned" | "error";
  description: string;
  queue_url: string;
  encryption: string;
  configured_visibility_timeout_s?: number | null;
  configured_retention_days?: number | null;
  configured_max_receive_count?: number | null;
  dlq_id?: string | null;
  producers: string[];
  consumers: string[];
  concurrency_note: string;
  event_types: QueueEventTypeSpec[];
  live_metrics: QueueLiveMetrics;
}

export interface TimeoutChainStep {
  component: string;
  setting: string;
  timeout_s: number;
  role: string;
}

export interface RecentQueueJobSummary {
  job_id: string;
  job_type: string;
  status: string;
  user_id: string;
  seed_title: string;
  total: number;
  queued: number;
  running: number;
  completed: number;
  failed: number;
  created_at_ms: number;
  updated_at_ms: number;
}

export interface MessageQueuesOverviewResponse {
  generated_at_ms: number;
  environment: string;
  aws_region: string;
  async_mode: "sqs_lambda" | "local_background_tasks";
  queues: MessageQueueSpec[];
  timeout_chain: TimeoutChainStep[];
  recent_jobs: RecentQueueJobSummary[];
}

export interface MemoryOptionStatus {
  memory_id: string;
  name: string;
  tier: "active_context" | "in_session" | "session_state_ctx" | "long_term" | "external_index";
  backing_store: string;
  description: string;
  available: boolean;
  populated: boolean;
  item_count?: number | null;
  summary: string;
  keys: string[];
}

export interface LoopContextSize {
  tokens_used?: number | null;
  context_window_limit?: number | null;
  utilization_pct?: number | null;
  remaining_tokens?: number | null;
  delta_tokens?: number | null;
  message_count?: number | null;
  system_prompt_chars?: number | null;
  tool_count?: number | null;
  source: "context_budget" | "middleware_estimate" | "projected_hook" | "unavailable";
}

export interface LoopToolCallDetail {
  tool_use_id: string;
  tool_name: string;
  status: string;
  start_ms?: number | null;
  duration_ms?: number | null;
  input?: unknown;
  result_preview: string;
  safety_verdict?: string | null;
  safety_reason?: string | null;
  execution_location: string;
  execution_category: string;
  response_storage: string[];
}

export interface LoopHookAnnotation {
  event_name: string;
  layer: string;
  timestamp_ms: number;
  summary: string;
  details: Record<string, unknown>;
}

export interface AgentLoopIteration {
  cycle: number;
  start_ms?: number | null;
  end_ms?: number | null;
  duration_ms?: number | null;
  model_id: string;
  context_size: LoopContextSize;
  before_model_hooks: LoopHookAnnotation[];
  available_tools: string[];
  messages_preview: Array<{
    role?: string;
    blocks?: string[];
    chars?: number;
    preview?: string;
  }>;
  injected_context_budget?: Record<string, unknown> | null;
  ctx_snapshot: Record<string, unknown>;
  working_memory_snapshot: Record<string, unknown>;
  model_output_text: string;
  thinking_steps: Array<Record<string, unknown>>;
  tool_uses_requested: Array<{
    tool_use_id?: string;
    name?: string;
    input?: unknown;
  }>;
  stop_reason: string;
  has_exception: boolean;
  has_tool_use: boolean;
  tools_called: LoopToolCallDetail[];
  after_tools_end_turn: boolean;
  compaction_event?: Record<string, unknown> | null;
  loop_decision:
    | "continue_loop"
    | "final_answer"
    | "end_turn_hook"
    | "goal_loop_resume"
    | "error"
    | "unknown";
  loop_decision_reason: string;
}

export interface AgentLoopTimeline {
  agent_id: string;
  is_primary: boolean;
  loop_kind: "strands_event_loop" | "control_plane" | "pipeline";
  model_id: string;
  sandbox?: string | null;
  system_prompt: string;
  system_prompt_chars: number;
  loaded_skills: Array<Record<string, unknown>>;
  initial_message_count: number;
  initial_user_message: string;
  available_tools: string[];
  iterations: AgentLoopIteration[];
  memory_options: MemoryOptionStatus[];
  final_stop_reason: string;
  final_output_summary: string;
  total_tool_calls: number;
  peak_context_tokens?: number | null;
  peak_context_pct?: number | null;
  context_window_limit?: number | null;
  non_loop_events: LoopHookAnnotation[];
}

export interface TraceAgentLoopsResponse {
  trace_id: string;
  action: string;
  status: string;
  started_at_ms: number;
  duration_ms: number;
  session_id: string;
  user_id: string;
  primary_agent: string;
  agents: AgentLoopTimeline[];
}

export async function getAccountMe(token: string | null): Promise<AccountSessionInfo> {
  return tracedFetch<AccountSessionInfo>("/account/me", {
    headers: authHeaders(token),
  });
}

export async function listAdminUsers(token: string | null): Promise<AdminUserRecord[]> {
  return tracedFetch<AdminUserRecord[]>("/admin/users", {
    headers: authHeaders(token),
  });
}

export async function promoteUserToAdmin(
  userId: string,
  token: string | null
): Promise<AdminUserRecord> {
  return tracedFetch<AdminUserRecord>(
    `/admin/users/${encodeURIComponent(userId)}/promote`,
    {
      method: "POST",
      headers: authHeaders(token),
    }
  );
}

export async function demoteAdminUser(
  userId: string,
  token: string | null
): Promise<{ revoked: boolean; user: AdminUserRecord | null }> {
  return tracedFetch<{ revoked: boolean; user: AdminUserRecord | null }>(
    `/admin/users/${encodeURIComponent(userId)}/demote`,
    {
      method: "POST",
      headers: authHeaders(token),
    }
  );
}

export async function grantAdminByEmail(
  email: string,
  token: string | null
): Promise<AdminUserRecord> {
  const body = JSON.stringify({ email: email.trim() });
  return tracedFetch<AdminUserRecord>(
    "/admin/users/grant-by-email",
    {
      method: "POST",
      headers: authHeaders(token, { "Content-Type": "application/json" }),
      body,
    },
    body
  );
}

export async function getAdminQueues(
  token: string | null
): Promise<MessageQueuesOverviewResponse> {
  return tracedFetch<MessageQueuesOverviewResponse>("/admin/queues", {
    headers: authHeaders(token),
  });
}

export async function getTraceAgentLoop(
  traceId: string,
  token: string | null
): Promise<TraceAgentLoopsResponse> {
  return tracedFetch<TraceAgentLoopsResponse>(
    `/admin/traces/${encodeURIComponent(traceId)}/loop`,
    {
      headers: authHeaders(token),
    }
  );
}



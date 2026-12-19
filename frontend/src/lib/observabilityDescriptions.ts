import type {
  AgentDefinitionSpec,
  AgentRole,
  BatchIngestionJob,
  BatchPaperItemStatus,
  ExecutionTraceRecord,
  LoopEvent,
  TimelineEntry,
} from "./api";

export type SemanticTone = "ok" | "warn" | "bad" | "neutral" | "info";

export const AGENT_NAME_ALIASES: Record<string, string> = {
  reference_crawler: "reference_crawler_agent",
  download_agent: "paper_download_agent",
  image_agent: "image_generation_agent",
};

export const ACTION_DEFAULT_AGENT: Record<string, string> = {
  ask: "paper_agent",
  ingest_upload: "paper_agent",
  ingest_link: "paper_agent",
  extract_facts: "fact_extractor",
  backfill_facts: "fact_extractor",
  cross_paper_synthesis: "fact_synthesizer",
  crawl_references: "reference_crawler_agent",
  generate_image: "image_generation_agent",
};

export const AGENT_DISPLAY_FALLBACKS: Record<string, string> = {
  paper_agent: "Main Agent",
  paper_download_agent: "Paper Download Specialist",
  reference_crawler_agent: "Reference Crawler Specialist",
  image_generation_agent: "Image Generation Specialist",
  fact_extractor: "Paper Fact Extractor",
  fact_synthesizer: "Cross-Paper Fact Synthesizer",
  decision_model: "Decision Model",
};

export const AGENT_SHORT_DESCRIPTIONS: Record<string, string> = {
  paper_agent: "Your primary AI research assistant that answers questions and coordinates specialists.",
  paper_download_agent: "Finds open-access PDFs, verifies Page 1, and saves papers into your library.",
  reference_crawler_agent: "Reads paper bibliographies to discover and queue cited studies.",
  image_generation_agent: "Generates explanatory diagrams and artwork, then inspects quality visually.",
  fact_extractor: "Extracts plain-English takeaways from each paper for the Knowledge Feed.",
  fact_synthesizer: "Compares new papers against existing library facts to link or refine insights.",
  decision_model: "Fast automated gatekeeper for safety screening, skill routing, and claim checking.",
};

export function canonicalizeAgentName(name: string | null | undefined): string {
  const cleaned = (name ?? "").trim();
  if (!cleaned) return "";
  return AGENT_NAME_ALIASES[cleaned] ?? cleaned;
}

export function formatAgentLabel(
  agentId: string | null | undefined,
  agentsById?: Map<string, AgentDefinitionSpec>
): string {
  const canon = canonicalizeAgentName(agentId);
  if (!canon) return "System";
  if (canon === "paper_agent") {
    return "Main Agent";
  }
  const spec = agentsById?.get(canon);
  if (spec?.display_name) {
    if (spec.display_name.trim().toLowerCase() === "paper research agent") {
      return "Main Agent";
    }
    return spec.display_name;
  }
  if (AGENT_DISPLAY_FALLBACKS[canon]) {
    return AGENT_DISPLAY_FALLBACKS[canon];
  }
  return canon
    .split("_")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function formatDurationHuman(ms: number | null | undefined): string {
  if (typeof ms !== "number" || Number.isNaN(ms) || ms < 0) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  const mins = Math.floor(ms / 60_000);
  const secs = Math.round((ms % 60_000) / 1000);
  return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
}

export function formatPct(prob: number | undefined | null): string {
  if (typeof prob !== "number" || Number.isNaN(prob)) return "—";
  return `${Math.round(prob * 100)}%`;
}

export function formatTimeShort(ms: number): string {
  if (!ms || Number.isNaN(ms)) return "—";
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function formatTokensCompact(n: number | null | undefined): string {
  if (typeof n !== "number" || Number.isNaN(n)) return "—";
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(Math.round(n));
}

function clipText(val: unknown, max = 72): string {
  const s = String(val ?? "").replace(/\s+/g, " ").trim();
  if (!s) return "";
  return s.length > max ? `${s.slice(0, max - 1)}…` : s;
}

export interface TabExplainer {
  id: "traces" | "jobs" | "decisions" | "agents" | "api";
  label: string;
  shortLabel: string;
  description: string;
}

export const OBS_TAB_EXPLAINERS: Record<TabExplainer["id"], TabExplainer> = {
  traces: {
    id: "traces",
    label: "Activity & Traces",
    shortLabel: "Activity",
    description:
      "A step-by-step history of every question you asked, paper you imported, and background task the AI ran. Pick any run on the left to see what happened.",
  },
  jobs: {
    id: "jobs",
    label: "Background Jobs",
    shortLabel: "Jobs",
    description:
      "Live progress of multi-paper Reading List downloads and automatic Reference Crawls running quietly in the background.",
  },
  decisions: {
    id: "decisions",
    label: "Safety & Routing",
    shortLabel: "Safety",
    description:
      "Fast automated checks (~200 ms) that block unsafe inputs, decide which agent skills to load, and verify factual claims against source PDFs.",
  },
  agents: {
    id: "agents",
    label: "Agents & Skills",
    shortLabel: "Agents",
    description:
      "Meet the AI assistants, specialist workers, tools, and skill guides powering this workspace.",
  },
  api: {
    id: "api",
    label: "Browser API Calls",
    shortLabel: "API Log",
    description:
      "Recent network requests sent from this browser tab to the server — helpful for spotting slow endpoints or connection errors.",
  },
};

export const DETAIL_TAB_EXPLAINERS: Record<
  "story" | "timeline" | "context" | "raw",
  { label: string; description: string }
> = {
  story: {
    label: "Step-by-Step Story",
    description:
      "Plain-English walkthrough of each safety check, AI turn, and tool call during this run.",
  },
  timeline: {
    label: "Server Logs",
    description:
      "Chronological log combining application trace events with live AWS CloudWatch server logs.",
  },
  context: {
    label: "Prompt & Memory",
    description:
      "Active skills, AI reasoning notes, scratchpad notebooks, and session memory used in this run.",
  },
  raw: {
    label: "Technical Data",
    description:
      "Full low-level event stream, raw metrics JSON, and exact retrieved source excerpts.",
  },
};

export interface ActionMeta {
  label: string;
  shortLabel: string;
  description: string;
}

export const ACTION_META: Record<string, ActionMeta> = {
  ask: {
    label: "Answered a Question",
    shortLabel: "Question (Q&A)",
    description:
      "The Main Agent searched your library, read relevant papers, and wrote a grounded answer.",
  },
  ingest_upload: {
    label: "Processed Uploaded File",
    shortLabel: "File Upload",
    description:
      "Checked an uploaded PDF, image, or reading list for safety and saved valid papers into your library.",
  },
  ingest_link: {
    label: "Imported Paper Link",
    shortLabel: "Link Import",
    description:
      "Inspected a web link, arXiv ID, or DOI, downloaded the open-access PDF, and added it to your library.",
  },
  extract_facts: {
    label: "Extracted Feed Facts",
    shortLabel: "Fact Extraction",
    description:
      "Pulled key plain-English takeaways from a paper and verified each claim against the source.",
  },
  backfill_facts: {
    label: "Backfilled Library Facts",
    shortLabel: "Fact Backfill",
    description:
      "Scanned library papers that were missing verified Knowledge Feed facts and extracted them.",
  },
  cross_paper_synthesis: {
    label: "Linked Facts Across Papers",
    shortLabel: "Cross-Paper Link",
    description:
      "Compared a newly added paper against related studies in your library to combine corroborating or conflicting facts.",
  },
  crawl_references: {
    label: "Crawled Cited References",
    shortLabel: "Reference Crawl",
    description:
      "Read a paper's bibliography to discover cited open-access papers and queue them for download.",
  },
  generate_image: {
    label: "Generated Visual",
    shortLabel: "Image Generation",
    description:
      "Created a diagram or editorial artwork with FLUX and reviewed its quality visually before saving.",
  },
  acquire_paper: {
    label: "Downloaded Paper",
    shortLabel: "Paper Download",
    description:
      "The Paper Download Specialist located an open-access PDF, checked Page 1, and saved it.",
  },
};

export function getActionMeta(action: string): ActionMeta {
  const key = (action || "").trim().toLowerCase();
  if (ACTION_META[key]) return ACTION_META[key];
  const pretty = key
    .split("_")
    .filter(Boolean)
    .map((p) => p.charAt(0).toUpperCase() + p.slice(1))
    .join(" ");
  return {
    label: pretty || "Agent Run",
    shortLabel: pretty || "Run",
    description: "Automated task executed by the research assistant backend.",
  };
}

export const TRACE_STATUS_META: Record<
  string,
  { label: string; description: string; tone: SemanticTone }
> = {
  ok: {
    label: "Succeeded",
    description: "Completed normally without errors.",
    tone: "ok",
  },
  rejected: {
    label: "Blocked / Rejected",
    description:
      "Stopped because the content wasn't a valid research paper or triggered a safety check.",
    tone: "warn",
  },
  paywalled: {
    label: "Paywalled",
    description:
      "The publisher requires a paid subscription and no free open-access PDF was found.",
    tone: "warn",
  },
  error: {
    label: "Error",
    description: "Stopped early because of a timeout, tool error, or upstream service issue.",
    tone: "bad",
  },
};

export function getTraceStatusMeta(status: string) {
  const key = (status || "").toLowerCase();
  return (
    TRACE_STATUS_META[key] ?? {
      label: status || "Unknown",
      description: "Run outcome.",
      tone: "neutral" as SemanticTone,
    }
  );
}

export const JOB_TYPE_META: Record<
  string,
  { label: string; description: string }
> = {
  reference_crawl: {
    label: "Reference Crawl",
    description:
      "Automatically reads citations from a seed paper and downloads open-access references.",
  },
  reading_list: {
    label: "Reading List Batch",
    description:
      "Downloads and indexes multiple papers from a reading list you uploaded in parallel.",
  },
};

export const JOB_STATUS_META: Record<
  BatchIngestionJob["status"],
  { label: string; description: string; tone: SemanticTone }
> = {
  queued: {
    label: "Queued",
    description: "Waiting for an available background worker to start.",
    tone: "info",
  },
  running: {
    label: "In Progress",
    description: "Actively downloading and indexing papers in the background.",
    tone: "info",
  },
  completed: {
    label: "Completed",
    description: "Finished processing every paper in this job.",
    tone: "ok",
  },
  completed_with_errors: {
    label: "Completed with Skips",
    description: "Finished, though some papers failed, were paywalled, or were skipped.",
    tone: "warn",
  },
  failed: {
    label: "Failed",
    description: "The background job stopped due to an error.",
    tone: "bad",
  },
  cancelled: {
    label: "Cancelled",
    description: "Stopped early before all papers finished.",
    tone: "warn",
  },
};

export const JOB_ITEM_STATUS_META: Record<
  BatchPaperItemStatus,
  { label: string; description: string; tone: SemanticTone }
> = {
  queued: { label: "Queued", description: "Waiting in line for a worker.", tone: "neutral" },
  processing: { label: "Downloading", description: "Currently fetching and verifying PDF.", tone: "info" },
  saved: { label: "Saved", description: "Added to your research library.", tone: "ok" },
  duplicate: { label: "Already in Library", description: "Skipped because you already have this paper.", tone: "ok" },
  paywalled: { label: "Paywalled", description: "No free open-access PDF found.", tone: "warn" },
  rejected: { label: "Rejected", description: "Not a research paper or failed safety screening.", tone: "warn" },
  failed: { label: "Failed", description: "Could not download or parse this paper.", tone: "bad" },
  cancelled: { label: "Cancelled", description: "Skipped because the job was cancelled.", tone: "neutral" },
};

export const AGENT_ROLE_META: Record<
  AgentRole,
  { label: string; description: string; pillClass: string }
> = {
  orchestrator: {
    label: "Main Coordinator",
    description: "Talks with you directly and delegates specialized work to other agents.",
    pillClass: "skill-activated",
  },
  specialist: {
    label: "Specialist Worker",
    description: "Focused expert called by the Main Agent for one specific job (downloads, crawls, visuals).",
    pillClass: "tool",
  },
  pipeline: {
    label: "Background Pipeline",
    description: "Runs automatically after papers are added to build and link Knowledge Feed facts.",
    pillClass: "middleware",
  },
  control_plane: {
    label: "Safety & Routing",
    description: "Ultra-fast decision model checking safety, picking skills, and verifying factual claims.",
    pillClass: "decision",
  },
};

export const PLUGIN_DISPLAY_MAP: Record<
  string,
  { label: string; description: string }
> = {
  AgentLoopTracerPlugin: {
    label: "Execution Tracer",
    description: "Records every step, tool call, and timing metric shown in Observability.",
  },
  ToolQuotaHook: {
    label: "Tool Call Limit",
    description: "Caps how many tool calls an agent can make so runs never loop forever.",
  },
  McpToolResultCompactorHook: {
    label: "Search Result Compactor",
    description: "Trims oversized external search responses before they fill the AI context window.",
  },
  SummarizingConversationManager: {
    label: "Conversation Summarizer",
    description: "Condenses older chat messages so long sessions stay within the model's memory limit.",
  },
  SnapshotSessionManager: {
    label: "Session Memory",
    description: "Saves and restores your chat history and notebooks across turns.",
  },
  ModelInputSafetyGuardHook: {
    label: "Prompt-Injection Guard",
    description: "Screens every tool output and input for prompt injection or harmful instructions.",
  },
  PythonReplGuardHook: {
    label: "Python Sandbox Guard",
    description: "Blocks shell access or unsafe OS inspection inside the Python code runner.",
  },
  Todos: {
    label: "Live Task Checklist",
    description: "Streams multi-step progress checklists to the chat interface.",
  },
};

export function formatPluginDisplay(raw: string): { label: string; raw: string; description: string } {
  const trimmed = raw.trim();
  if (PLUGIN_DISPLAY_MAP[trimmed]) {
    return { ...PLUGIN_DISPLAY_MAP[trimmed], raw: trimmed };
  }
  if (trimmed.startsWith("AgentSkills")) {
    return {
      label: trimmed.replace("AgentSkills", "Agent Skills"),
      raw: trimmed,
      description: "Loads specialized SKILL.md guides when needed.",
    };
  }
  if (trimmed.startsWith("LocalStagingWorkspace")) {
    return {
      label: "Temp File Workspace",
      raw: trimmed,
      description: "Ephemeral scratch folder for downloading and inspecting PDFs safely.",
    };
  }
  if (trimmed.startsWith("GeneratedImageStore")) {
    return {
      label: "Image Storage",
      raw: trimmed,
      description: "Saves generated diagrams and artwork to cloud or local storage.",
    };
  }
  if (trimmed.startsWith("Gemini Decisions API")) {
    return {
      label: "Gemini Decisions API",
      raw: trimmed,
      description: "Zero-output-token classifier endpoint used for fast safety and routing checks.",
    };
  }
  return {
    label: trimmed.replace(/([a-z])([A-Z])/g, "$1 $2"),
    raw: trimmed,
    description: "Runtime plugin attached to this agent.",
  };
}

export function describeStopReason(reason: string | null | undefined): string {
  const r = (reason ?? "").trim().toLowerCase();
  if (!r) return "";
  if (r === "end_turn" || r === "stop") return "Finished answering";
  if (r === "tool_use" || r === "tool_calls") return "Requested a tool";
  if (r === "max_tokens" || r === "length") return "Reached response length limit";
  if (r === "guardrail_intervened") return "Stopped by safety guard";
  if (r === "limit_turns") return "Reached max reasoning turns";
  if (r === "limit_total_tokens") return "Reached token budget";
  if (r === "error") return "Stopped due to an error";
  return reason ?? "";
}

export interface DescribedToolCall {
  title: string;
  summary: string;
  category: "tool" | "safety" | "pipeline" | "error";
}

export function describeToolCall(
  toolName: string,
  input?: Record<string, unknown> | null,
  resultPreview?: string,
  status?: string
): DescribedToolCall {
  const name = (toolName || "tool").trim();
  const inp = input ?? {};
  const isErr = (status ?? "").toLowerCase() === "error";

  if (name === "search_papers") {
    const q = clipText(inp.query, 68);
    return {
      title: "Searched Your Library",
      summary: q
        ? `Searched stored papers for "${q}" using hybrid semantic + keyword search.`
        : "Searched your stored research papers for relevant passages and figures.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "read_paper") {
    const pid = clipText(inp.paper_id, 24);
    const pages = clipText(inp.pages, 24);
    const asset = clipText(inp.asset_id, 24);
    if (asset) {
      return {
        title: "Inspected Paper Figure",
        summary: `Loaded figure/chart ${asset}${pid ? ` from paper ${pid}` : ""} to examine visually.`,
        category: isErr ? "error" : "tool",
      };
    }
    return {
      title: "Read Paper Content",
      summary: pages
        ? `Opened pages ${pages}${pid ? ` of paper ${pid}` : ""} to verify exact details.`
        : `Opened${pid ? ` paper ${pid}` : " a paper"} directly to read its text, tables, or PDF.`,
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "present_answer") {
    const conf = clipText(inp.confidence_level, 24);
    return {
      title: "Built Final Answer Card",
      summary: conf
        ? `Formatted the structured answer card (evidence confidence: ${conf}).`
        : "Formatted the structured answer card with takeaways, glossary, and paper evaluations.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "save_paper") {
    const title = clipText(inp.title || inp.paper_key, 64);
    return {
      title: "Saved Paper to Library",
      summary: title
        ? `Saved "${title}" into your library and indexed it for search.`
        : "Validated, indexed, and saved the paper into your research library.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "inspect_webpage") {
    const url = clipText(inp.url, 64);
    return {
      title: "Checked Webpage for PDF",
      summary: url
        ? `Inspected ${url} for direct PDF links, paper metadata, or paywalls.`
        : "Inspected a webpage for open-access PDF download links or paywall markers.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "lookup_open_access_pdf") {
    const q = clipText(inp.title || inp.query || inp.doi, 64);
    return {
      title: "Looked Up Free PDF",
      summary: q
        ? `Searched arXiv and OpenAlex for an open-access PDF matching "${q}".`
        : "Searched arXiv and OpenAlex for a free open-access copy of the paper.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "download_and_preview_paper") {
    const url = clipText(inp.url, 60);
    return {
      title: "Downloaded & Previewed PDF",
      summary: url
        ? `Downloaded PDF from ${url} to temporary staging and checked Page 1.`
        : "Downloaded the candidate PDF into temporary staging and verified Page 1.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "acquire_paper") {
    const target = clipText(inp.title || inp.url || inp.doi, 64);
    return {
      title: "Delegated Paper Download",
      summary: target
        ? `Handed "${target}" to the Paper Download Specialist to locate, verify, and save.`
        : "Handed a paper to the Paper Download Specialist to locate and save.",
      category: isErr ? "error" : "pipeline",
    };
  }
  if (name === "enqueue_paper_downloads") {
    return {
      title: "Queued Background Batch Download",
      summary: "Created a tracked background job to download multiple papers in parallel.",
      category: isErr ? "error" : "pipeline",
    };
  }
  if (name === "load_paper_references") {
    return {
      title: "Extracted Bibliography",
      summary: "Pulled the references section from the paper to find cited studies.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "record_discovered_references") {
    return {
      title: "Queued Discovered Citations",
      summary: "Saved the selected cited papers to the background crawl queue.",
      category: isErr ? "error" : "pipeline",
    };
  }
  if (name === "generate_image") {
    const style = clipText(inp.style || inp.archetype, 24);
    return {
      title: "Delegated Visual Creation",
      summary: style
        ? `Asked the Image Generation Specialist to create a ${style} visual.`
        : "Asked the Image Generation Specialist to design and review an explanatory visual.",
      category: isErr ? "error" : "pipeline",
    };
  }
  if (name === "generate_flux_image") {
    return {
      title: "Rendered Draft Image (FLUX)",
      summary: "Generated a candidate diagram/illustration using FLUX for visual quality review.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "select_final_image") {
    const score = inp.quality_score;
    return {
      title: "Approved Final Visual",
      summary:
        typeof score === "number"
          ? `Selected the best generated image after visual review (quality score: ${score}/5).`
          : "Selected and saved the best generated image after visual critique.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "skills") {
    const skillName = clipText(inp.skill_name || inp.name, 40);
    return {
      title: "Activated Agent Skill",
      summary: skillName
        ? `Loaded the "${skillName}" workflow guide to follow specialized instructions.`
        : "Loaded a specialized SKILL.md workflow guide for this task.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "web_fetch") {
    const url = clipText(inp.url, 64);
    return {
      title: "Fetched Webpage Text",
      summary: url ? `Downloaded readable page text from ${url}.` : "Fetched readable webpage content.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "notebook") {
    const nb = clipText(inp.name || inp.action, 32);
    return {
      title: "Updated Working Notes",
      summary: nb
        ? `Updated the session scratchpad notebook (${nb}).`
        : "Saved working notes to the session scratchpad.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "todo_write") {
    return {
      title: "Updated Task Checklist",
      summary: "Updated the live step-by-step progress checklist shown during multi-step work.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "read") {
    const path = clipText(inp.path || inp.file_path, 52);
    return {
      title: "Read Staged File",
      summary: path
        ? `Read temporary file "${path}" from the isolated staging workspace.`
        : "Read a staged paper text file from temporary storage.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "python_repl") {
    return {
      title: "Ran Python Analysis",
      summary: "Executed Python code in an isolated sandbox to verify calculations or plot data.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name === "google_search") {
    const q = clipText(inp.query, 64);
    return {
      title: "Searched the Web",
      summary: q ? `Ran a Google Search for "${q}".` : "Ran a live Google Search for up-to-date context.",
      category: isErr ? "error" : "tool",
    };
  }
  if (name.startsWith("paper_search_")) {
    const source = name.replace(/^paper_search_/, "").replace(/_/g, " ");
    const q = clipText(inp.query || inp.title || inp.doi || inp.paper_id, 60);
    return {
      title: `External Academic Search (${source})`,
      summary: q
        ? `Queried external academic database (${source}) for "${q}".`
        : `Queried external academic database via ${source}.`,
      category: isErr ? "error" : "tool",
    };
  }
  if (name.startsWith("scihub_")) {
    const action = name.replace(/^scihub_/, "").replace(/_/g, " ");
    return {
      title: `Fallback Paper Lookup (${action})`,
      summary: "Attempted fallback academic PDF lookup after open-access sources didn't have a copy.",
      category: isErr ? "error" : "tool",
    };
  }

  const pretty = name.replace(/_/g, " ");
  const preview = clipText(resultPreview, 90);
  return {
    title: pretty.charAt(0).toUpperCase() + pretty.slice(1),
    summary: isErr
      ? `Tool "${name}" returned an error.${preview ? ` (${preview})` : ""}`
      : `Executed tool "${name}" to gather or process information.`,
    category: isErr ? "error" : "tool",
  };
}

export interface DescribedEvent {
  title: string;
  summary: string;
  category: "safety" | "routing" | "model" | "tool" | "pipeline" | "system" | "error";
  tone: SemanticTone;
  badgeLabel: string;
  isPlumbing: boolean;
}

export function describeTraceEvent(ev: LoopEvent): DescribedEvent {
  const name = ev.event_name || "";
  const d = (ev.details ?? {}) as Record<string, unknown>;

  if (name === "IngestionGate") {
    const verdict = String(d.verdict || "allow");
    const paperPct = formatPct(typeof d.is_research_paper_prob === "number" ? d.is_research_paper_prob : undefined);
    const injPct = formatPct(typeof d.prompt_injection_prob === "number" ? d.prompt_injection_prob : undefined);
    const tone: SemanticTone = verdict === "allow" ? "ok" : verdict === "escalate" ? "warn" : "bad";
    const verdictText =
      verdict === "allow"
        ? `Approved as a genuine research paper (${paperPct} likely, prompt-injection risk ${injPct}).`
        : verdict === "reject_not_paper"
          ? `Rejected — did not look like a research paper (${paperPct} likely).`
          : verdict === "reject_prompt_injection"
            ? `Blocked — detected prompt-injection attempt (${injPct} risk).`
            : verdict === "reject_paywalled"
              ? "Stopped — detected a publisher paywall."
              : `Borderline (${paperPct} likely paper) — handed to the Main Agent for closer review.`;
    return {
      title: "Checked Upload / Link Safety",
      summary: verdictText,
      category: "safety",
      tone,
      badgeLabel: verdict === "allow" ? "Approved" : verdict === "escalate" ? "Escalated" : "Blocked",
      isPlumbing: false,
    };
  }

  if (name === "IngestionGateFallback") {
    return {
      title: "Upload Gate Skipped (Fallback)",
      summary: `Fast upload gatekeeper was unavailable (${clipText(d.error, 80) || "timeout"}); passed to the main model instead.`,
      category: "safety",
      tone: "warn",
      badgeLabel: "Fallback",
      isPlumbing: false,
    };
  }

  if (name === "QueryRouter") {
    const blocked = Boolean(d.is_prompt_injection || d.is_harmful_behavior);
    const skills = Array.isArray(d.selected_skills) ? (d.selected_skills as string[]) : [];
    const ext = Boolean(d.needs_external_search);
    const parts: string[] = [];
    if (blocked) {
      parts.push(
        d.is_prompt_injection
          ? "Blocked — detected a prompt-injection attempt."
          : "Blocked — detected a harmful request."
      );
    } else {
      parts.push("Safety check passed.");
      parts.push(
        ext
          ? "Enabled external academic search tools."
          : "Using your stored paper library only."
      );
      if (skills.length > 0) {
        parts.push(`Activated skill${skills.length === 1 ? "" : "s"}: ${skills.join(", ")}.`);
      }
    }
    return {
      title: "Screened Question & Picked Tools",
      summary: parts.join(" "),
      category: "routing",
      tone: blocked ? "bad" : "ok",
      badgeLabel: blocked ? "Blocked" : skills.length > 0 ? `${skills.length} skill${skills.length === 1 ? "" : "s"}` : "Cleared",
      isPlumbing: false,
    };
  }

  if (name === "QueryRouterFallback") {
    return {
      title: "Question Routing Skipped (Fallback)",
      summary: `Fast router was unavailable (${clipText(d.error, 80) || "timeout"}); continued with default Main Agent setup.`,
      category: "routing",
      tone: "warn",
      badgeLabel: "Fallback",
      isPlumbing: false,
    };
  }

  if (name === "ClaimVerification") {
    const sup = Number(d.supported_count ?? 0);
    const total = Number(d.total_claims ?? 0);
    const unsup = Number(d.unsupported_count ?? 0);
    const avg = formatPct(typeof d.avg_support_probability === "number" ? d.avg_support_probability : undefined);
    return {
      title: "Verified Answer Claims",
      summary: `Checked ${total} factual claim${total === 1 ? "" : "s"} directly against source PDFs: ${sup} supported${unsup > 0 ? `, ${unsup} unsupported` : ""} (avg ${avg} support).`,
      category: "safety",
      tone: unsup > 0 ? "bad" : sup < total ? "warn" : "ok",
      badgeLabel: `${sup}/${total} supported`,
      isPlumbing: false,
    };
  }

  if (name === "ClaimVerificationFallback") {
    return {
      title: "Claim Verification Skipped (Fallback)",
      summary: `Could not verify answer claims against source PDFs (${clipText(d.error, 90) || "unavailable"}).`,
      category: "safety",
      tone: "warn",
      badgeLabel: "Skipped",
      isPlumbing: false,
    };
  }

  if (name === "AnswerSufficiencyDecision") {
    const actions = Array.isArray(d.suggested_actions) ? d.suggested_actions : [];
    const sufficient = Boolean(d.sufficient);
    const missing = Boolean(d.missing_from_library);
    const labels = actions
      .map((a) => (a && typeof a === "object" ? String((a as { label?: string }).label ?? "") : ""))
      .filter(Boolean);
    const actionText = labels.length > 0 ? ` Suggested: ${labels.join(", ")}.` : "";
    return {
      title: "Checked Answer Sufficiency & Follow-Up Actions",
      summary: `${
        missing
          ? "Detected missing library coverage."
          : sufficient
            ? "Answer sufficiently addressed the user's question."
            : "Detected a potential information gap in the answer."
      }${actionText}`,
      category: "routing",
      tone: missing || !sufficient ? "info" : "ok",
      badgeLabel: labels.length > 0 ? `${labels.length} action${labels.length === 1 ? "" : "s"}` : sufficient ? "Sufficient" : "Checked",
      isPlumbing: false,
    };
  }

  if (name === "AnswerSufficiencyFallback") {
    return {
      title: "Answer Sufficiency Check Skipped (Fallback)",
      summary: `Could not run post-answer sufficiency check (${clipText(d.error, 90) || "unavailable"}).`,
      category: "routing",
      tone: "warn",
      badgeLabel: "Skipped",
      isPlumbing: false,
    };
  }

  if (name === "FactVerification") {
    const ver = Number(d.verified_count ?? 0);
    const total = Number(d.total_claims ?? 0);
    const rej = Number(d.rejected_count ?? 0);
    const avg = formatPct(typeof d.avg_support_probability === "number" ? d.avg_support_probability : undefined);
    return {
      title: "Verified Extracted Facts",
      summary: `Checked ${total} feed fact${total === 1 ? "" : "s"} against the original paper: ${ver} verified${rej > 0 ? `, ${rej} rejected` : ""} (avg ${avg} support).`,
      category: "safety",
      tone: rej > 0 && ver === 0 ? "bad" : rej > 0 ? "warn" : "ok",
      badgeLabel: `${ver}/${total} verified`,
      isPlumbing: false,
    };
  }

  if (name === "FactVerificationFallback") {
    return {
      title: "Fact Verification Skipped (Fallback)",
      summary: `Could not verify extracted facts (${clipText(d.error, 90) || "unavailable"}).`,
      category: "safety",
      tone: "warn",
      badgeLabel: "Fallback",
      isPlumbing: false,
    };
  }

  if (name === "ToolOutputSafetyChecked") {
    const src = clipText(d.source_name, 40) || "a tool";
    return {
      title: `Screened Output of ${src}`,
      summary: `Checked data returned by "${src}" for hidden prompt injection or harmful instructions — safe to pass to the AI.`,
      category: "safety",
      tone: "ok",
      badgeLabel: "Safe",
      isPlumbing: false,
    };
  }

  if (name === "ToolOutputSafetyBlocked" || name === "ToolOutputSafetyErrorBlocked") {
    const src = clipText(d.source_name, 40) || "a tool";
    const reason = clipText(d.reason || d.error, 110);
    return {
      title: `Blocked Unsafe Output from ${src}`,
      summary: reason
        ? `Withheld output from "${src}" before the AI read it: ${reason}`
        : `Withheld untrusted output from "${src}" for safety.`,
      category: "safety",
      tone: "bad",
      badgeLabel: "Blocked",
      isPlumbing: false,
    };
  }

  if (name === "ToolOutputSafetyFallback") {
    const src = clipText(d.source_name, 40) || "a tool";
    return {
      title: `Tool Safety Check Fallback (${src})`,
      summary: `Safety screening for "${src}" errored (${clipText(d.error, 80) || "unavailable"}).`,
      category: "safety",
      tone: "warn",
      badgeLabel: "Fallback",
      isPlumbing: false,
    };
  }

  if (name === "ModelInputSafetyChecked") {
    const agent = formatAgentLabel(String(d.agent || ev.agent_name || ""));
    return {
      title: "Screened Model Input",
      summary: `Verified the prompt and context entering ${agent} are free of prompt injection or harmful requests.`,
      category: "safety",
      tone: "ok",
      badgeLabel: "Safe",
      isPlumbing: false,
    };
  }

  if (name === "ModelInputSafetyBlocked" || name === "ModelInputSafetyErrorBlocked") {
    const reason = clipText(d.reason || d.error, 110);
    return {
      title: "Blocked Unsafe Model Input",
      summary: reason
        ? `Cancelled the AI call before execution: ${reason}`
        : "Cancelled the AI call because the input failed safety screening.",
      category: "safety",
      tone: "bad",
      badgeLabel: "Blocked",
      isPlumbing: false,
    };
  }

  if (name === "ModelInputSafetyFallback") {
    return {
      title: "Input Safety Check Fallback",
      summary: `Pre-model safety check errored (${clipText(d.error, 80) || "unavailable"}).`,
      category: "safety",
      tone: "warn",
      badgeLabel: "Fallback",
      isPlumbing: false,
    };
  }

  if (name === "McpToolsConnected") {
    const lat = typeof d.latency_ms === "number" ? formatDurationHuman(d.latency_ms) : "";
    const cnt = typeof d.tool_count === "number" ? d.tool_count : null;
    return {
      title: "Connected External Search Servers",
      summary: `Started external academic search tools${cnt !== null ? ` (${cnt} tools)` : ""}${lat ? ` in ${lat}` : ""} so the AI can look up papers outside your library.`,
      category: "system",
      tone: "info",
      badgeLabel: lat || "Connected",
      isPlumbing: false,
    };
  }

  if (name === "CitationGrounding") {
    const kept = Number(d.kept_papers ?? 0);
    const dropped = Number(d.dropped_papers ?? 0);
    return {
      title: "Checked Citation Accuracy",
      summary:
        dropped > 0
          ? `Kept ${kept} verified paper citation${kept === 1 ? "" : "s"} and removed ${dropped} ungrounded reference${dropped === 1 ? "" : "s"}.`
          : `Confirmed all ${kept} cited paper${kept === 1 ? "" : "s"} match documents actually read in this run.`,
      category: "safety",
      tone: dropped > 0 ? "warn" : "ok",
      badgeLabel: dropped > 0 ? `${dropped} trimmed` : "Grounded",
      isPlumbing: false,
    };
  }

  if (name === "python_repl_blocked") {
    return {
      title: "Blocked Unsafe Python Code",
      summary: `Stopped a Python snippet from running in the sandbox (${clipText(d.reason, 90) || "restricted operation"}).`,
      category: "safety",
      tone: "bad",
      badgeLabel: "Blocked",
      isPlumbing: false,
    };
  }

  if (name === "sandbox_output_file_skipped") {
    return {
      title: "Skipped Oversized Sandbox File",
      summary: `Ignored file "${clipText(d.name, 40) || "output"}" because it exceeded safety size/count limits (${clipText(d.reason, 40)}).`,
      category: "safety",
      tone: "warn",
      badgeLabel: "Skipped",
      isPlumbing: false,
    };
  }

  if (name === "FactExtractionEnqueued") {
    const title = clipText(d.title || d.paper_id, 64);
    return {
      title: "Queued Fact Extraction",
      summary: `Sent "${title || "paper"}" to a background worker to extract Knowledge Feed takeaways.`,
      category: "pipeline",
      tone: "info",
      badgeLabel: "Queued",
      isPlumbing: false,
    };
  }

  if (name === "FactExtractionSkipped") {
    const title = clipText(d.title || d.paper_id, 64);
    const reason = clipText(d.reason, 60) || "facts already exist";
    return {
      title: "Skipped Duplicate Fact Extraction",
      summary: `Skipped "${title || "paper"}" because ${reason} — no extra AI call needed.`,
      category: "pipeline",
      tone: "neutral",
      badgeLabel: "Skipped",
      isPlumbing: false,
    };
  }

  if (name === "FactExtraction") {
    const title = clipText(d.title || d.paper_id, 60);
    const created = Number(d.facts_created ?? 0);
    const verified = Number(d.facts_verified ?? 0);
    const rejected = Number(d.facts_rejected ?? 0);
    return {
      title: "Extracted Paper Facts",
      summary: `Created ${created} fact${created === 1 ? "" : "s"} for "${title}" (${verified} verified${rejected > 0 ? `, ${rejected} rejected` : ""}).`,
      category: "pipeline",
      tone: verified > 0 ? "ok" : "warn",
      badgeLabel: `${verified}/${created} verified`,
      isPlumbing: false,
    };
  }

  if (name === "CrossPaperSynthesisScheduled") {
    const title = clipText(d.title || d.paper_id, 60);
    return {
      title: "Scheduled Cross-Paper Check",
      summary: `Queued a background job to compare "${title}" with related papers already in your library.`,
      category: "pipeline",
      tone: "info",
      badgeLabel: "Scheduled",
      isPlumbing: false,
    };
  }

  if (name === "CrossPaperFactSynthesis") {
    const title = clipText(d.title || d.paper_id, 56);
    const combined = Number(d.combined_facts_created ?? 0);
    const others = Array.isArray(d.other_papers_considered)
      ? d.other_papers_considered.length
      : Number(d.retrieved_candidate_count ?? 0);
    return {
      title: "Compared Across Related Papers",
      summary:
        combined > 0
          ? `Compared "${title}" with ${others} related paper${others === 1 ? "" : "s"} and created ${combined} combined fact${combined === 1 ? "" : "s"}.`
          : `Compared "${title}" with ${others} related paper${others === 1 ? "" : "s"}; no facts needed merging.`,
      category: "pipeline",
      tone: "ok",
      badgeLabel: combined > 0 ? `${combined} combined` : "No merge",
      isPlumbing: false,
    };
  }

  if (name === "ReferenceCrawlDiscovered") {
    const count = Number(d.discovered_count ?? 0);
    const seed = clipText(d.seed_paper_title || d.seed_paper_id, 56);
    const depth = d.depth !== undefined ? ` at depth ${d.depth}` : "";
    return {
      title: "Discovered Cited Papers",
      summary: `Found ${count} cited paper${count === 1 ? "" : "s"} from "${seed}"${depth} and added them to the crawl queue.`,
      category: "pipeline",
      tone: count > 0 ? "ok" : "neutral",
      badgeLabel: `${count} found`,
      isPlumbing: false,
    };
  }

  if (name === "acquire_paper") {
    const status = String(d.status || "ok");
    const target = clipText(d.title || d.url || d.doi, 60);
    return {
      title: "Paper Download Finished",
      summary: `Paper Download Specialist finished "${target || "paper"}" with status "${status}".`,
      category: "pipeline",
      tone: status === "saved" || status === "ingested" || status === "duplicate" ? "ok" : "warn",
      badgeLabel: status,
      isPlumbing: false,
    };
  }

  if (name === "acquire_paper_error" || name === "generate_image_failed" || name === "generate_image_error" || name === "generate_flux_image_error" || name === "stash_write_error") {
    return {
      title: name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()),
      summary: `Step failed: ${clipText(d.error, 120) || "unexpected error"}.`,
      category: "error",
      tone: "bad",
      badgeLabel: "Error",
      isPlumbing: false,
    };
  }

  if (name === "generate_image_timeout_fallback") {
    return {
      title: "Visual Generation Timeout Fallback",
      summary: `Reached time limit after ${d.attempts ?? 1} attempt(s); returned the best completed image so far.`,
      category: "pipeline",
      tone: "warn",
      badgeLabel: "Timeout fallback",
      isPlumbing: false,
    };
  }

  if (name === "BeforeToolCallEvent") {
    const tName = String(d.tool_name || "tool");
    const desc = describeToolCall(tName, (d.tool_input as Record<string, unknown>) ?? null);
    return {
      title: `Started: ${desc.title}`,
      summary: desc.summary,
      category: "tool",
      tone: "info",
      badgeLabel: tName,
      isPlumbing: true,
    };
  }

  if (name === "AfterToolCallEvent") {
    const tName = String(d.tool_name || "tool");
    const st = String(d.status || "ok");
    const dur = typeof d.duration_s === "number" ? formatDurationHuman(d.duration_s * 1000) : "";
    const desc = describeToolCall(tName, null, String(d.result_preview || ""), st);
    return {
      title: `Finished: ${desc.title}`,
      summary: `${desc.summary}${dur ? ` (${dur})` : ""}`,
      category: st === "error" ? "error" : "tool",
      tone: st === "error" ? "bad" : "ok",
      badgeLabel: st === "error" ? "Error" : dur || "Done",
      isPlumbing: true,
    };
  }

  if (name === "BeforeInvocationEvent") {
    const skills = Number(d.loaded_skills_count ?? 0);
    return {
      title: "Started Agent Run",
      summary: `Initialized ${formatAgentLabel(ev.agent_name)} with ${skills} available skill${skills === 1 ? "" : "s"}.`,
      category: "system",
      tone: "neutral",
      badgeLabel: "Start",
      isPlumbing: true,
    };
  }

  if (name === "AfterInvocationEvent") {
    const stop = describeStopReason(String(d.stop_reason || ""));
    return {
      title: "Finished Agent Run",
      summary: stop ? `Agent run completed (${stop}).` : "Agent run completed.",
      category: "system",
      tone: "ok",
      badgeLabel: "Done",
      isPlumbing: true,
    };
  }

  if (name === "BeforeModelCallEvent") {
    const tok = typeof d.projected_input_tokens === "number" ? formatTokensCompact(d.projected_input_tokens) : "";
    return {
      title: "Prepared AI Model Call",
      summary: tok
        ? `Packed ~${tok} input tokens of conversation and evidence for the language model.`
        : "Prepared conversation context for the language model.",
      category: "model",
      tone: "neutral",
      badgeLabel: tok ? `${tok} tok` : "Prep",
      isPlumbing: true,
    };
  }

  if (name === "InvokeModelStage.Start") {
    const tools = typeof d.tool_count === "number" ? d.tool_count : null;
    return {
      title: "Called AI Model",
      summary: `Sent prompt to ${formatAgentLabel(ev.agent_name)}${tools !== null ? ` with ${tools} tools available` : ""}.`,
      category: "model",
      tone: "info",
      badgeLabel: "Thinking",
      isPlumbing: true,
    };
  }

  if (name === "InvokeModelStage.End") {
    const dur = typeof d.duration_ms === "number" ? formatDurationHuman(d.duration_ms) : "";
    return {
      title: "Received AI Response",
      summary: dur ? `Language model finished responding in ${dur}.` : "Language model finished responding.",
      category: "model",
      tone: "ok",
      badgeLabel: dur || "Replied",
      isPlumbing: true,
    };
  }

  if (name === "AfterModelCallEvent") {
    const stop = describeStopReason(String(d.stop_reason || ""));
    const hasErr = Boolean(d.has_exception);
    return {
      title: hasErr ? "AI Model Call Errored" : "Model Turn Finished",
      summary: hasErr
        ? "The language model call raised an error."
        : stop
          ? `Turn outcome: ${stop}.`
          : "Completed a model inference turn.",
      category: hasErr ? "error" : "model",
      tone: hasErr ? "bad" : "neutral",
      badgeLabel: hasErr ? "Error" : stop || "Done",
      isPlumbing: true,
    };
  }

  if (name === "BeforeToolsEvent") {
    const tools = Array.isArray(d.tools) ? (d.tools as string[]) : [];
    return {
      title: "Dispatching Tool Calls",
      summary:
        tools.length > 0
          ? `Running ${tools.length} tool${tools.length === 1 ? "" : "s"} requested by the AI: ${tools.join(", ")}.`
          : "Running tools requested by the AI.",
      category: "tool",
      tone: "info",
      badgeLabel: `${tools.length || 1} tool${tools.length === 1 ? "" : "s"}`,
      isPlumbing: true,
    };
  }

  if (name === "AfterToolsEvent") {
    return {
      title: "Tool Batch Completed",
      summary: d.end_turn
        ? "Tools finished and ended the turn directly (answer card ready)."
        : "Tools finished and returned results back to the AI for the next turn.",
      category: "tool",
      tone: "ok",
      badgeLabel: d.end_turn ? "End turn" : "Returned",
      isPlumbing: true,
    };
  }

  if (name === "ExecuteToolStage.Start" || name === "ExecuteToolStage.End") {
    const tName = String(d.tool_name || "tool");
    const dur = typeof d.duration_ms === "number" ? formatDurationHuman(d.duration_ms) : "";
    return {
      title: name.endsWith(".Start") ? `Running ${tName}` : `Completed ${tName}`,
      summary: name.endsWith(".Start")
        ? `Started executing tool "${tName}".`
        : `Finished tool "${tName}"${dur ? ` in ${dur}` : ""}.`,
      category: "tool",
      tone: "neutral",
      badgeLabel: dur || (name.endsWith(".Start") ? "Start" : "End"),
      isPlumbing: true,
    };
  }

  if (name === "MessageAddedEvent") {
    const role = String(d.role || "message");
    return {
      title: `Conversation Updated (${role})`,
      summary: `Appended a ${role} message to the agent's working conversation.`,
      category: "system",
      tone: "neutral",
      badgeLabel: role,
      isPlumbing: true,
    };
  }

  if (name === "ThinkingStep") {
    const phase = String(d.phase || "reasoning").replace(/_/g, " ");
    return {
      title: "AI Reasoning Note",
      summary: `Captured internal reasoning during ${phase}.`,
      category: "model",
      tone: "neutral",
      badgeLabel: phase,
      isPlumbing: true,
    };
  }

  // Domain tool event logged directly with layer === "tool" or "subagent"
  if (ev.layer === "tool" || ev.layer === "subagent") {
    const desc = describeToolCall(name, d, undefined, d.error ? "error" : "ok");
    return {
      title: desc.title,
      summary: desc.summary,
      category: desc.category,
      tone: d.error ? "bad" : "ok",
      badgeLabel: d.error ? "Error" : "Done",
      isPlumbing: false,
    };
  }

  return {
    title: name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/_/g, " ") || "Event",
    summary: `Recorded "${name}" on ${formatAgentLabel(ev.agent_name)}.`,
    category: ev.layer === "error" ? "error" : "system",
    tone: ev.layer === "error" ? "bad" : "neutral",
    badgeLabel: ev.layer || "event",
    isPlumbing: false,
  };
}

export function formatTimelineSource(source: string): {
  label: string;
  cssClass: string;
  tooltip: string;
} {
  if (source === "Decision 1" || source === "Decision Model") {
    return {
      label: "Decision Model",
      cssClass: "decision",
      tooltip: "Fast automated safety, routing, and claim-verification model.",
    };
  }
  if (source === "BFF ECS") {
    return {
      label: "Web API Server",
      cssClass: "middleware",
      tooltip: "Edge backend handling authentication, API routing, and streaming.",
    };
  }
  if (source === "AgentCore") {
    return {
      label: "AI Runtime",
      cssClass: "thinking",
      tooltip: "Bedrock AgentCore container running the AI agents.",
    };
  }
  if (source === "Batch Worker") {
    return {
      label: "Background Worker",
      cssClass: "skill",
      tooltip: "AWS Lambda worker processing queued downloads, crawls, and fact extraction.",
    };
  }
  if (source === "Tool") {
    return {
      label: "Tool",
      cssClass: "tool",
      tooltip: "A tool invoked by the AI (search, PDF reader, downloader, etc.).",
    };
  }
  return {
    label: source || "Trace",
    cssClass: "thinking",
    tooltip: "Recorded execution trace event.",
  };
}

export function explainTimelineEntryText(entry: TimelineEntry): string {
  const raw = (entry.event || "").trim();
  if (!raw) return "Event recorded.";

  // Replace stale "Decision 1" wording if present
  const cleaned = raw.replace(/\bDecision 1\b/g, "Decision Model");

  const startMatch = cleaned.match(/^Cycle (\d+) InvokeModelStage\.Start(?:\s*\(([^)]+)\))?/);
  if (startMatch) {
    return `AI Turn ${startMatch[1]} started${startMatch[2] ? ` (${startMatch[2]})` : ""} — sending context to the language model.`;
  }
  const endMatch = cleaned.match(/^Cycle (\d+) InvokeModelStage\.End(?:\s*\(([^)]+)\))?/);
  if (endMatch) {
    return `AI Turn ${endMatch[1]} finished${endMatch[2] ? ` in ${endMatch[2]}` : ""}.`;
  }
  if (cleaned.startsWith("AfterInvocationEvent")) {
    const m = cleaned.match(/\(([^)]+)\)/);
    const stop = m ? describeStopReason(m[1]) : "";
    return stop ? `Agent run finished (${stop}).` : "Agent run finished.";
  }
  if (cleaned.startsWith("QueryRouter")) {
    return `Question safety & skill router ran: ${cleaned.replace(/^QueryRouter\s*/, "")}`;
  }
  if (cleaned.startsWith("IngestionGate")) {
    return `Upload/link safety gate checked content: ${cleaned.replace(/^IngestionGate\s*/, "")}`;
  }
  if (cleaned.startsWith("ClaimVerification")) {
    return `Verified answer claims against source PDFs: ${cleaned.replace(/^ClaimVerification\s*/, "")}`;
  }
  if (cleaned.startsWith("FactVerification")) {
    return `Verified extracted feed facts against the paper: ${cleaned.replace(/^FactVerification\s*/, "")}`;
  }
  if (cleaned.startsWith("ToolOutputSafetyChecked")) {
    return `Screened a tool result for prompt injection — cleared safe. ${cleaned.replace(/^ToolOutputSafetyChecked\s*/, "")}`;
  }
  if (cleaned.startsWith("ModelInputSafetyChecked")) {
    return `Screened context entering the AI model — cleared safe. ${cleaned.replace(/^ModelInputSafetyChecked\s*/, "")}`;
  }
  return cleaned;
}

export function describeTraceFailureHeadline(
  trace: ExecutionTraceRecord,
  rawReason: string | null
): { title: string; summary: string } | null {
  if (trace.status === "ok" && !rawReason) return null;
  if (trace.status === "paywalled") {
    return {
      title: "Stopped at a Publisher Paywall",
      summary:
        "This paper appears to require a subscription and no free open-access PDF was found automatically.",
    };
  }
  if (trace.status === "rejected") {
    return {
      title: "Blocked by Automated Screening",
      summary:
        "The upload or request was stopped because it did not look like a research paper or triggered a safety rule.",
    };
  }
  const lower = (rawReason || "").toLowerCase();
  if (lower.includes("timeout") || lower.includes("timed out")) {
    return {
      title: "Run Timed Out",
      summary:
        "The task took longer than the allowed time limit before finishing. Check the Server Logs tab for which step stalled.",
    };
  }
  if (lower.includes("429") || lower.includes("rate limit")) {
    return {
      title: "Temporary AI Provider Rate Limit",
      summary:
        "An upstream model or academic search API asked us to slow down. Retrying in a moment usually succeeds.",
    };
  }
  return {
    title: "Run Ended with an Error",
    summary:
      "Something failed before the agent could finish. Expand the technical details below to see the exact error message.",
  };
}

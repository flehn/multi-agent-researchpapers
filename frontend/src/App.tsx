import {
  ClipboardEvent,
  FormEvent,
  KeyboardEvent as ReactKeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { AgentActivityFeed, AgentActivityState } from "./components/AgentActivityFeed";
import { AnswerView } from "./components/AnswerView";
import { ArchitecturePage } from "./components/ArchitecturePage";
import { AuthMode, AuthView } from "./components/AuthView";
import { FeedPage } from "./components/FeedPage";
import {
  IngestionJobState,
  applyIngestionStreamEvent,
  createInitialIngestionJob,
} from "./components/IngestionPanel";
import { MarkdownText } from "./components/MarkdownText";
import { ObservabilityDashboard } from "./components/ObservabilityDashboard";
import { PaperViewer } from "./components/PaperViewer";
import { PapersPage } from "./components/PapersPage";
import { ProfilePage } from "./components/ProfilePage";
import { RagEvalsPage } from "./components/RagEvalsPage";
import { SessionStateDrawer } from "./components/SessionStateDrawer";
import { VisualGallery } from "./components/VisualGallery";
import {
  AVAILABLE_MAIN_MODELS,
  AgentStreamEvent,
  BatchIngestionJob,
  ChatImageAttachment,
  ChatSummary,
  DEFAULT_MAIN_MODEL_ID,
  FeedFactCard,
  InvocationDecisions,
  PaperMetadata,
  StructuredAnswer,
  VisualEvidence,
  addPaperLinkStream,
  askPapersStream,
  cancelIngestionJob,
  deleteAccountData,
  deleteChat,
  deletePaper,
  getApiCallLogs,
  normalizeMainModelId,
  getChat,
  getIngestionJob,
  listChats,
  listIngestionJobs,
  listPapers,
  subscribeApiCallLogs,
  uploadPaperStream,
} from "./lib/api";
import {
  clearSession,
  expireSession,
  getAuthConfig,
  getStoredAccessToken,
  handleOAuthCallback,
  isCognitoConfigured,
  isDirectCognitoConfigured,
  scheduleTokenExpiration,
  subscribeSessionExpired,
} from "./lib/auth";
import { cognitoGlobalSignOut } from "./lib/cognitoIdp";

const MAX_CHAT_IMAGES = 4;
const MAX_CHAT_IMAGE_BYTES = 6 * 1024 * 1024;

interface PendingChatImage extends ChatImageAttachment {
  id: string;
  previewUrl: string;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  images?: { filename: string; previewUrl: string }[];
  structuredAnswer?: StructuredAnswer | null;
  visuals?: VisualEvidence[];
  traceCount?: number;
  modelId?: string;
  decisions?: InvocationDecisions;
  activity?: AgentActivityState;
}

const STARTER_PROMPTS = [
  "Explain the main idea of my papers in simple everyday English",
  "How strong is the evidence here — causal experiments or only correlations?",
  "What are the biggest limitations and sample-size caveats across these studies?",
];

function readImageAsAttachment(file: File): Promise<PendingChatImage> {
  return new Promise((resolve, reject) => {
    const lower = file.name.toLowerCase();
    const isPng = file.type === "image/png" || lower.endsWith(".png");
    const isJpeg =
      file.type === "image/jpeg" ||
      file.type === "image/jpg" ||
      lower.endsWith(".jpg") ||
      lower.endsWith(".jpeg");
    if (!isPng && !isJpeg) {
      reject(new Error(`Unsupported image '${file.name}'. Allowed formats: .png, .jpg, .jpeg.`));
      return;
    }
    if (file.size > MAX_CHAT_IMAGE_BYTES) {
      reject(new Error(`Image '${file.name}' exceeds the 6 MB chat attachment limit.`));
      return;
    }
    const contentType: "image/png" | "image/jpeg" = isPng ? "image/png" : "image/jpeg";
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`Failed to read image '${file.name}'.`));
    reader.onload = () => {
      const dataUrl = typeof reader.result === "string" ? reader.result : "";
      const commaIdx = dataUrl.indexOf(",");
      if (commaIdx === -1) {
        reject(new Error(`Invalid image encoding for '${file.name}'.`));
        return;
      }
      resolve({
        id: crypto.randomUUID(),
        filename: file.name || (isPng ? "screenshot.png" : "photo.jpg"),
        content_type: contentType,
        data_b64: dataUrl.slice(commaIdx + 1),
        previewUrl: dataUrl,
      });
    };
    reader.readAsDataURL(file);
  });
}

function applyStreamEventToMessage(msg: ChatMessage, ev: AgentStreamEvent): ChatMessage {
  const prevActivity: AgentActivityState = msg.activity ?? {
    statusMessage: "Thinking...",
    thinkingText: "",
    tools: [],
    streaming: true,
  };

  if (ev.type === "status") {
    return {
      ...msg,
      activity: { ...prevActivity, statusMessage: ev.message, streaming: true },
    };
  }

  if (ev.type === "thinking") {
    return {
      ...msg,
      activity: { ...prevActivity, statusMessage: ev.message, streaming: true },
    };
  }

  if (ev.type === "thinking_delta") {
    return {
      ...msg,
      activity: {
        ...prevActivity,
        statusMessage: "Thinking...",
        thinkingText: prevActivity.thinkingText + ev.delta,
        streaming: true,
      },
    };
  }

  if (ev.type === "tool_start") {
    const exists = prevActivity.tools.some((t) => t.id === ev.tool_use_id);
    const nextTools = exists
      ? prevActivity.tools.map((t) =>
          t.id === ev.tool_use_id
            ? { ...t, label: ev.label, detail: ev.detail ?? t.detail, status: "running" as const }
            : t
        )
      : [
          ...prevActivity.tools,
          {
            id: ev.tool_use_id,
            name: ev.tool_name,
            label: ev.label,
            detail: ev.detail,
            status: "running" as const,
          },
        ];
    return {
      ...msg,
      activity: {
        ...prevActivity,
        statusMessage: ev.detail || ev.label,
        tools: nextTools,
        streaming: true,
      },
    };
  }

  if (ev.type === "tool_update") {
    const nextTools = prevActivity.tools.map((t) =>
      t.id === ev.tool_use_id ? { ...t, detail: ev.detail } : t
    );
    return {
      ...msg,
      activity: {
        ...prevActivity,
        statusMessage: ev.detail || prevActivity.statusMessage,
        tools: nextTools,
        streaming: true,
      },
    };
  }

  if (ev.type === "tool_end") {
    const nextTools = prevActivity.tools.map((t) =>
      t.id === ev.tool_use_id ? { ...t, status: ev.status } : t
    );
    return {
      ...msg,
      activity: {
        ...prevActivity,
        tools: nextTools,
        streaming: true,
      },
    };
  }

  if (ev.type === "structured_answer") {
    return {
      ...msg,
      structuredAnswer: ev.structured_answer,
      visuals:
        ev.structured_answer.visuals && ev.structured_answer.visuals.length > 0
          ? ev.structured_answer.visuals
          : msg.visuals,
      content: msg.content || ev.structured_answer.short_answer,
      activity: { ...prevActivity, statusMessage: "Finalizing answer..." },
    };
  }

  if (ev.type === "text_delta") {
    return {
      ...msg,
      content: msg.content + ev.delta,
      activity: { ...prevActivity, statusMessage: "Writing response..." },
    };
  }

  if (ev.type === "done") {
    const resolvedVisuals =
      ev.visuals && ev.visuals.length > 0
        ? ev.visuals
        : ev.structured_answer?.visuals && ev.structured_answer.visuals.length > 0
          ? ev.structured_answer.visuals
          : msg.visuals;
    return {
      ...msg,
      content: ev.response || msg.content,
      structuredAnswer: ev.structured_answer ?? msg.structuredAnswer ?? null,
      visuals: resolvedVisuals,
      traceCount: ev.loop_trace?.length ?? msg.traceCount,
      modelId: ev.model_id || msg.modelId,
      decisions: ev.decisions ?? msg.decisions,
      activity: {
        ...prevActivity,
        tools: prevActivity.tools.map((t) =>
          t.status === "running" ? { ...t, status: "ok" as const } : t
        ),
        streaming: false,
      },
    };
  }

  return msg;
}

type AppView =
  | "workspace"
  | "feed"
  | "papers"
  | "rag_evals"
  | "observability"
  | "architecture"
  | "profile"
  | "login"
  | "register"
  | "forgot_password";

const MODEL_STORAGE_KEY = "paper_qa_selected_model_id";

function readInitialModelId(): string {
  try {
    const saved = window.localStorage.getItem(MODEL_STORAGE_KEY);
    if (saved) {
      const normalized = normalizeMainModelId(saved);
      if (normalized !== saved) {
        window.localStorage.setItem(MODEL_STORAGE_KEY, normalized);
      }
      return normalized;
    }
  } catch {
    // ignore storage access errors
  }
  return DEFAULT_MAIN_MODEL_ID;
}

function resolveViewFromLocation(): AppView {
  const path = window.location.pathname.replace(/\/+$/, "").toLowerCase();
  const hash = window.location.hash.replace(/^#\/?/, "").toLowerCase();
  const queryPage = new URLSearchParams(window.location.search).get("page")?.toLowerCase() ?? "";
  if (path === "/login" || hash === "login" || queryPage === "login") {
    return "login";
  }
  if (
    path === "/register" ||
    path === "/signup" ||
    hash === "register" ||
    hash === "signup" ||
    queryPage === "register"
  ) {
    return "register";
  }
  if (
    path === "/forgot-password" ||
    path === "/forgot_password" ||
    hash === "forgot-password" ||
    hash === "forgot_password" ||
    queryPage === "forgot_password"
  ) {
    return "forgot_password";
  }
  if (path === "/profile" || hash === "profile" || queryPage === "profile") {
    return "profile";
  }
  if (
    path === "/chat" ||
    path === "/workspace" ||
    hash === "chat" ||
    hash === "workspace" ||
    queryPage === "chat" ||
    queryPage === "workspace"
  ) {
    return "workspace";
  }
  if (path === "/feed" || path === "/timeline" || hash === "feed" || hash === "timeline" || queryPage === "feed") {
    return "feed";
  }
  if (path === "/papers" || hash === "papers" || queryPage === "papers") {
    return "papers";
  }
  if (path === "/rag_evals" || hash === "rag_evals" || queryPage === "rag_evals") {
    return "rag_evals";
  }
  if (path === "/observability" || hash === "observability" || queryPage === "observability") {
    return "observability";
  }
  if (path === "/architecture" || hash === "architecture" || queryPage === "architecture") {
    return "architecture";
  }
  return "feed";
}

function formatChatTime(ms: number): string {
  if (!ms) return "";
  const date = new Date(ms);
  const now = new Date();
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();
  if (sameDay) {
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString([], { month: "short", day: "numeric" });
}

const AUTH_GATE_COPY: Record<
  "workspace" | "papers" | "observability" | "rag_evals" | "profile",
  { kicker: string; title: string; description: string; bullets: string[] }
> = {
  workspace: {
    kicker: "Private Research Workspace",
    title: "Sign in to chat with the research library",
    description:
      "Ask plain-English questions across all indexed papers, attach figures or screenshots, and keep private multi-turn chat history with claim-level verification.",
    bullets: [
      "Stream live answers grounded in source PDFs and figures",
      "Switch models and scope conversations to specific papers",
      "Inspect agent notebooks and verification scores per turn",
    ],
  },
  papers: {
    kicker: "Research Papers Library",
    title: "Sign in to browse, search, and upload papers",
    description:
      "Upload PDFs, arXiv links, or reading lists to build the shared research archive and open full source documents with citation page jumps.",
    bullets: [
      "Upload PDFs, journal URLs, or Markdown reading lists",
      "Search full paper text and filter by study design or topic",
      "Open original PDFs and trigger automatic fact extraction",
    ],
  },
  observability: {
    kicker: "Lab / Ops · Telemetry",
    title: "Sign in to inspect traces and background crawls",
    description:
      "View AgentCore execution traces, CloudWatch timelines, Decision 1 routing steps, and live background reference-crawl jobs.",
    bullets: [
      "Filter server-side traces by action, agent, status, or crawl job",
      "Monitor and cancel active background reference crawls",
      "Inspect retrieval latency SLOs, token usage, and error reasons",
    ],
  },
  rag_evals: {
    kicker: "Lab / Ops · Retrieval Diagnostics",
    title: "Sign in to open the RAG Evals workbench",
    description:
      "Run live hybrid search queries, inspect OpenSearch and BM25 rankings, compare reranker scores, and audit chunk-level index coverage.",
    bullets: [
      "Benchmark hybrid, semantic, and keyword retrieval side-by-side",
      "Inspect Cohere Rerank v3.5 and embedding fallback behavior",
      "Audit indexed documents and recent retrieval search traces",
    ],
  },
  profile: {
    kicker: "Account & Security",
    title: "Sign in to manage your profile settings",
    description:
      "Update your email address, change your password, or permanently delete your account and private session data.",
    bullets: [
      "Change your email address with six-digit Cognito verification",
      "Rotate your password with live security-policy checks",
      "Permanently delete your account and private chat history",
    ],
  },
};

function AuthGateCard({
  section,
  onSignIn,
  onRegister,
  onExploreFeed,
}: {
  section: "workspace" | "papers" | "observability" | "rag_evals" | "profile";
  onSignIn: () => void;
  onRegister: () => void;
  onExploreFeed: () => void;
}) {
  const copy = AUTH_GATE_COPY[section];
  return (
    <main className="auth-gate-page" aria-label={copy.title}>
      <section className="auth-gate-card">
        <div className="auth-gate-lock-badge" aria-hidden="true">
          <svg viewBox="0 0 20 20" width="16" height="16" fill="none">
            <rect
              x="4"
              y="9"
              width="12"
              height="8.5"
              rx="1.5"
              stroke="currentColor"
              strokeWidth="1.5"
            />
            <path
              d="M6.75 9V6.5a3.25 3.25 0 0 1 6.5 0V9"
              stroke="currentColor"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          <span>Sign in required</span>
        </div>
        <span className="auth-gate-kicker">{copy.kicker}</span>
        <h2 className="auth-gate-title">{copy.title}</h2>
        <p className="auth-gate-desc">{copy.description}</p>
        <ul className="auth-gate-bullets">
          {copy.bullets.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <div className="auth-gate-actions">
          <button type="button" className="btn primary" onClick={onSignIn}>
            Sign in
          </button>
          <button type="button" className="btn secondary" onClick={onRegister}>
            Create account
          </button>
          <button type="button" className="text-toggle-btn" onClick={onExploreFeed}>
            Browse public Research Briefings →
          </button>
        </div>
      </section>
    </main>
  );
}

export function App() {
  const [view, setViewState] = useState<AppView>(() => resolveViewFromLocation());
  const [selectedModelId, setSelectedModelIdState] = useState<string>(() => readInitialModelId());
  const setSelectedModelId = useCallback((nextModelId: string) => {
    setSelectedModelIdState(nextModelId);
    try {
      window.localStorage.setItem(MODEL_STORAGE_KEY, nextModelId);
    } catch {
      // ignore storage errors
    }
  }, []);
  const setView = useCallback((next: AppView) => {
    setViewState(next);
    const hashSegment =
      next === "forgot_password" ? "forgot-password" : next === "workspace" ? "chat" : next;
    const targetHash = next === "feed" ? "" : `#/${hashSegment}`;
    if (window.location.hash !== targetHash) {
      window.history.replaceState(
        null,
        "",
        `${window.location.pathname}${window.location.search}${targetHash}`
      );
    }
  }, []);

  useEffect(() => {
    const onRouteChange = () => setViewState(resolveViewFromLocation());
    window.addEventListener("hashchange", onRouteChange);
    window.addEventListener("popstate", onRouteChange);
    return () => {
      window.removeEventListener("hashchange", onRouteChange);
      window.removeEventListener("popstate", onRouteChange);
    };
  }, []);

  const [apiErrorCount, setApiErrorCount] = useState<number>(
    () => getApiCallLogs().filter((l) => !l.ok).length
  );

  const [papers, setPapers] = useState<PaperMetadata[]>([]);
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [viewingPaperId, setViewingPaperId] = useState<string | null>(null);
  const [viewingPaperPage, setViewingPaperPage] = useState<number | undefined>(undefined);

  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [chatsLoading, setChatsLoading] = useState(false);
  const [loadingChatId, setLoadingChatId] = useState<string | null>(null);
  const [confirmDeleteChatId, setConfirmDeleteChatId] = useState<string | null>(null);
  const [chatSearch, setChatSearch] = useState("");

  const [sessionNotebooks, setSessionNotebooks] = useState<Record<string, string>>({});
  const [sessionState, setSessionState] = useState<Record<string, unknown>>({});
  const [sessionStash, setSessionStash] = useState<Record<string, unknown>>({});
  const [sideWindowOpen, setSideWindowOpen] = useState<boolean>(
    () => typeof window !== "undefined" && window.innerWidth >= 1440
  );
  const prevNotebookCountRef = useRef<number>(0);

  const [linkUrl, setLinkUrl] = useState("");
  const [ingestionJob, setIngestionJob] = useState<IngestionJobState | null>(null);
  const [batchJobs, setBatchJobs] = useState<BatchIngestionJob[]>([]);
  const ingesting = ingestionJob?.status === "running";

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [prompt, setPrompt] = useState("");
  const [pendingImages, setPendingImages] = useState<PendingChatImage[]>([]);
  const [sessionId, setSessionId] = useState<string>(() => crypto.randomUUID());
  const [accessToken, setAccessToken] = useState<string | null>(() => getStoredAccessToken());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [labMenuOpen, setLabMenuOpen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatImageInputRef = useRef<HTMLInputElement | null>(null);
  const questionInputRef = useRef<HTMLTextAreaElement | null>(null);
  const messagesContainerRef = useRef<HTMLDivElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const shouldAutoScrollRef = useRef<boolean>(true);
  const labMenuRef = useRef<HTMLDivElement | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const ingestionAbortRef = useRef<AbortController | null>(null);
  const ingestionPreviewUrlRef = useRef<string | null>(null);
  const cognitoReady = isCognitoConfigured();

  useEffect(() => {
    const nbCount = Object.keys(sessionNotebooks).length;
    if (
      nbCount > 0 &&
      prevNotebookCountRef.current === 0 &&
      typeof window !== "undefined" &&
      window.innerWidth >= 1100
    ) {
      setSideWindowOpen(true);
    }
    prevNotebookCountRef.current = nbCount;
  }, [sessionNotebooks]);

  useEffect(() => {
    const el = questionInputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [prompt]);

  useEffect(() => {
    if (!labMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (labMenuRef.current && !labMenuRef.current.contains(e.target as Node)) {
        setLabMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLabMenuOpen(false);
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [labMenuOpen]);

  useEffect(() => {
    if (!mobileDrawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMobileDrawerOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [mobileDrawerOpen]);

  useEffect(() => {
    return subscribeApiCallLogs(() => {
      setApiErrorCount(getApiCallLogs().filter((l) => !l.ok).length);
    });
  }, []);

  const handleMessagesScroll = useCallback(() => {
    const el = messagesContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    shouldAutoScrollRef.current = distanceFromBottom <= 80;
  }, []);

  useEffect(() => {
    if (!shouldAutoScrollRef.current) return;
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, loading]);

  const refreshPapers = useCallback(async (token: string | null) => {
    try {
      const items = await listPapers(token);
      setPapers(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load papers");
    }
  }, []);

  const refreshChats = useCallback(async (token: string | null) => {
    setChatsLoading(true);
    try {
      const items = await listChats(token);
      setChats(items);
    } catch {
      // Keep existing chat list on transient errors
    } finally {
      setChatsLoading(false);
    }
  }, []);

  const handleNewChat = useCallback(() => {
    streamAbortRef.current?.abort();
    setMessages([]);
    setPendingImages([]);
    setSessionNotebooks({});
    setSessionState({});
    setSessionStash({});
    setSessionId(crypto.randomUUID());
    setError(null);
    setView("workspace");
    setTimeout(() => questionInputRef.current?.focus(), 40);
  }, [setView]);

  const handleSelectChat = useCallback(
    async (targetSessionId: string) => {
      if (loadingChatId === targetSessionId) return;
      streamAbortRef.current?.abort();
      setLoading(false);
      setError(null);
      setLoadingChatId(targetSessionId);
      try {
        const detail = await getChat(targetSessionId, accessToken);
        setSessionId(detail.session_id);
        setMessages(
          detail.messages.map((m) => ({
            id: m.id,
            role: m.role,
            content: m.content,
            structuredAnswer: m.structured_answer ?? null,
            visuals: m.visuals ?? undefined,
            traceCount: m.trace_count ?? undefined,
            modelId: m.model_id ?? undefined,
            decisions: m.decisions ?? undefined,
          }))
        );
        setSessionNotebooks(detail.notebooks ?? {});
        setSessionState(detail.session_state ?? {});
        setSessionStash(detail.stash ?? {});
        setPendingImages([]);
        setView("workspace");
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load chat");
      } finally {
        setLoadingChatId(null);
      }
    },
    [accessToken, loadingChatId, setView]
  );

  const handleDeleteChat = useCallback(
    async (targetSessionId: string) => {
      setError(null);
      try {
        await deleteChat(targetSessionId, accessToken);
        setChats((prev) => prev.filter((c) => c.session_id !== targetSessionId));
        setConfirmDeleteChatId((curr) => (curr === targetSessionId ? null : curr));
        if (sessionId === targetSessionId) {
          streamAbortRef.current?.abort();
          setMessages([]);
          setPendingImages([]);
          setSessionNotebooks({});
          setSessionState({});
          setSessionStash({});
          setSessionId(crypto.randomUUID());
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to delete chat");
      }
    },
    [accessToken, sessionId]
  );

  useEffect(() => {
    return subscribeSessionExpired((reason) => {
      streamAbortRef.current?.abort();
      ingestionAbortRef.current?.abort();
      setAccessToken(null);
      setPapers([]);
      setChats([]);
      setSessionNotebooks({});
      setSessionState({});
      setSessionStash({});
      setSelectedPaperIds([]);
      setViewingPaperId(null);
      setViewingPaperPage(undefined);
      setLoading(false);
      setError(reason);
    });
  }, []);

  useEffect(() => {
    if (!accessToken) return;
    return scheduleTokenExpiration(accessToken, () => {
      expireSession("Your session has expired. Please sign in again.");
    });
  }, [accessToken]);

  useEffect(() => {
    handleOAuthCallback()
      .then((token) => {
        const activeToken = token ?? getStoredAccessToken();
        setAccessToken(activeToken);
        if (activeToken) setError(null);
        if (!cognitoReady || activeToken) {
          void refreshPapers(activeToken);
          void refreshChats(activeToken);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Authentication callback failed");
      });
  }, [cognitoReady, refreshPapers, refreshChats]);

  const filteredChats = useMemo(() => {
    const q = chatSearch.trim().toLowerCase();
    if (!q) return chats;
    return chats.filter(
      (c) =>
        c.title.toLowerCase().includes(q) ||
        c.last_message_preview.toLowerCase().includes(q)
    );
  }, [chats, chatSearch]);

  const viewingPaper = useMemo(
    () => papers.find((p) => p.paper_id === viewingPaperId) ?? null,
    [papers, viewingPaperId]
  );

  function openPaperAtPage(paperId: string, initialPage?: number) {
    setViewingPaperId(paperId);
    setViewingPaperPage(initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined);
  }

  function openPaperByIdOrTitle(paperId: string, paperTitle: string, initialPage?: number) {
    const cleanPage = initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined;
    if (paperId && papers.some((p) => p.paper_id === paperId)) {
      openPaperAtPage(paperId, cleanPage);
      return;
    }
    const lowerTitle = paperTitle.trim().toLowerCase();
    const matched = papers.find(
      (p) =>
        p.title.trim().toLowerCase() === lowerTitle ||
        p.title.toLowerCase().includes(lowerTitle) ||
        lowerTitle.includes(p.title.toLowerCase())
    );
    if (matched) {
      openPaperAtPage(matched.paper_id, cleanPage);
    } else if (paperId) {
      openPaperAtPage(paperId, cleanPage);
    } else {
      setError(`Could not find paper "${paperTitle}" in your library.`);
    }
  }

  const clearIngestionPreviewUrl = useCallback(() => {
    if (ingestionPreviewUrlRef.current) {
      URL.revokeObjectURL(ingestionPreviewUrlRef.current);
      ingestionPreviewUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      ingestionAbortRef.current?.abort();
      clearIngestionPreviewUrl();
    };
  }, [clearIngestionPreviewUrl]);

  // Load recent batch reading-list jobs so active queues survive page refreshes.
  useEffect(() => {
    if (cognitoReady && !accessToken) return;
    let cancelled = false;
    listIngestionJobs(accessToken, 5)
      .then((jobs) => {
        if (cancelled) return;
        const activeOrRecent = jobs.filter(
          (j) =>
            j.status === "queued" ||
            j.status === "running" ||
            Date.now() - j.updated_at_ms < 30 * 60 * 1000
        );
        if (activeOrRecent.length > 0) {
          setBatchJobs(activeOrRecent);
        }
      })
      .catch(() => {
        // Non-critical: ignore when backend doesn't support batch jobs yet
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, cognitoReady]);

  const activeBatchJobIds = useMemo(
    () =>
      batchJobs
        .filter((j) => j.status === "queued" || j.status === "running")
        .map((j) => j.job_id)
        .join(","),
    [batchJobs]
  );

  // Poll active batch jobs every 3 seconds and refresh papers as new ones finish saving.
  useEffect(() => {
    if (!activeBatchJobIds) return;
    const ids = activeBatchJobIds.split(",").filter(Boolean);
    let cancelled = false;
    const timer = window.setInterval(() => {
      void Promise.all(
        ids.map((id) => getIngestionJob(id, accessToken).catch(() => null))
      ).then((updatedList) => {
        if (cancelled) return;
        const valid = updatedList.filter((j): j is BatchIngestionJob => j !== null);
        if (valid.length === 0) return;
        let savedIncreased = false;
        setBatchJobs((prev) =>
          prev.map((existing) => {
            const fresh = valid.find((u) => u.job_id === existing.job_id);
            if (!fresh) return existing;
            if (fresh.saved_count > existing.saved_count) {
              savedIncreased = true;
            }
            return fresh;
          })
        );
        if (savedIncreased) {
          void refreshPapers(accessToken);
        }
      });
    }, 3000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeBatchJobIds, accessToken, refreshPapers]);

  async function handleFileUpload(file: File | undefined) {
    if (!file || ingesting) return;
    setError(null);
    clearIngestionPreviewUrl();

    const lower = file.name.toLowerCase();
    const isImage = file.type.startsWith("image/") || /\.(png|jpe?g)$/.test(lower);
    const previewUrl = isImage ? URL.createObjectURL(file) : undefined;
    if (previewUrl) ingestionPreviewUrlRef.current = previewUrl;

    const initialJob = createInitialIngestionJob({ kind: "file", file, previewUrl });
    setIngestionJob(initialJob);

    const controller = new AbortController();
    ingestionAbortRef.current = controller;

    try {
      const outcome = await uploadPaperStream({
        file,
        token: accessToken,
        signal: controller.signal,
        onEvent: (ev) => {
          setIngestionJob((prev) =>
            prev && prev.id === initialJob.id ? applyIngestionStreamEvent(prev, ev) : prev
          );
          if (ev.type === "paper_saved" && ev.paper) {
            const saved = ev.paper;
            setPapers((prev) => [saved, ...prev.filter((p) => p.paper_id !== saved.paper_id)]);
          }
          if (ev.type === "batch_job_created" && ev.job) {
            const created = ev.job;
            setBatchJobs((prev) => [created, ...prev.filter((j) => j.job_id !== created.job_id)]);
          }
        },
      });
      if (outcome.status === "queued" && outcome.batchJob) {
        const created = outcome.batchJob;
        setBatchJobs((prev) => [created, ...prev.filter((j) => j.job_id !== created.job_id)]);
        // Hand off display cleanly to the durable Batch Queue card
        setIngestionJob(null);
      } else if (outcome.status === "ingested" && outcome.paper) {
        const primary = outcome.paper;
        setPapers((prev) => [primary, ...prev.filter((p) => p.paper_id !== primary.paper_id)]);
        if (outcome.batchJob) {
          const crawlJob = outcome.batchJob;
          setBatchJobs((prev) => [crawlJob, ...prev.filter((j) => j.job_id !== crawlJob.job_id)]);
        }
        // Refresh catalog so multi-paper extractions (e.g. from a screenshot of URLs) all appear
        await refreshPapers(accessToken);
      }
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === "AbortError";
      setIngestionJob((prev) => {
        if (!prev || prev.id !== initialJob.id) return prev;
        if (isAbort) {
          return {
            ...prev,
            status: "cancelled",
            finishedAtMs: Date.now(),
            headline: "Upload cancelled",
            message: "You cancelled this upload before it finished.",
          };
        }
        return applyIngestionStreamEvent(prev, {
          type: "error",
          status: "failed",
          error: err instanceof Error ? err.message : "Upload failed",
          timestamp_ms: Date.now(),
        });
      });
    } finally {
      ingestionAbortRef.current = null;
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function submitLinkIngestion(rawUrl: string) {
    const url = rawUrl.trim();
    if (!url || ingesting) return;
    setError(null);
    clearIngestionPreviewUrl();

    const initialJob = createInitialIngestionJob({ kind: "link", url });
    setIngestionJob(initialJob);

    const controller = new AbortController();
    ingestionAbortRef.current = controller;

    try {
      const outcome = await addPaperLinkStream({
        url,
        token: accessToken,
        signal: controller.signal,
        onEvent: (ev) => {
          setIngestionJob((prev) =>
            prev && prev.id === initialJob.id ? applyIngestionStreamEvent(prev, ev) : prev
          );
          if (ev.type === "paper_saved" && ev.paper) {
            const saved = ev.paper;
            setPapers((prev) => [saved, ...prev.filter((p) => p.paper_id !== saved.paper_id)]);
          }
          if (ev.type === "batch_job_created" && ev.job) {
            const created = ev.job;
            setBatchJobs((prev) => [created, ...prev.filter((j) => j.job_id !== created.job_id)]);
          }
        },
      });
      if (outcome.status === "ingested" && outcome.paper) {
        setLinkUrl("");
        const primary = outcome.paper;
        setPapers((prev) => [primary, ...prev.filter((p) => p.paper_id !== primary.paper_id)]);
        if (outcome.batchJob) {
          const crawlJob = outcome.batchJob;
          setBatchJobs((prev) => [crawlJob, ...prev.filter((j) => j.job_id !== crawlJob.job_id)]);
        }
        await refreshPapers(accessToken);
      }
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === "AbortError";
      setIngestionJob((prev) => {
        if (!prev || prev.id !== initialJob.id) return prev;
        if (isAbort) {
          return {
            ...prev,
            status: "cancelled",
            finishedAtMs: Date.now(),
            headline: "Link import cancelled",
            message: "You cancelled this link import before it finished.",
          };
        }
        return applyIngestionStreamEvent(prev, {
          type: "error",
          status: "failed",
          error: err instanceof Error ? err.message : "Adding paper link failed",
          timestamp_ms: Date.now(),
        });
      });
    } finally {
      ingestionAbortRef.current = null;
    }
  }

  async function handleLinkSubmit(event: FormEvent) {
    event.preventDefault();
    await submitLinkIngestion(linkUrl);
  }

  function handleCancelIngestion() {
    ingestionAbortRef.current?.abort();
  }

  function handleRetryIngestion() {
    if (!ingestionJob || ingesting) return;
    if (ingestionJob.kind === "file" && ingestionJob.file) {
      void handleFileUpload(ingestionJob.file);
    } else if (ingestionJob.kind === "link" && ingestionJob.url) {
      void submitLinkIngestion(ingestionJob.url);
    }
  }

  function handleDismissIngestion() {
    if (ingesting) return;
    clearIngestionPreviewUrl();
    setIngestionJob(null);
  }

  async function handleDeletePaper(paperId: string) {
    setError(null);
    try {
      await deletePaper(paperId, accessToken);
      setPapers((prev) => prev.filter((p) => p.paper_id !== paperId));
      setSelectedPaperIds((prev) => prev.filter((id) => id !== paperId));
      if (viewingPaperId === paperId) setViewingPaperId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete paper");
    }
  }

  function togglePaperSelection(paperId: string) {
    setSelectedPaperIds((prev) =>
      prev.includes(paperId) ? prev.filter((id) => id !== paperId) : [...prev, paperId]
    );
  }

  async function addChatImageFiles(files: File[]) {
    if (files.length === 0) return;
    setError(null);
    const remainingSlots = MAX_CHAT_IMAGES - pendingImages.length;
    if (remainingSlots <= 0) {
      setError(`You can attach up to ${MAX_CHAT_IMAGES} images per message.`);
      return;
    }
    const toProcess = files.slice(0, remainingSlots);
    try {
      const loaded = await Promise.all(toProcess.map(readImageAsAttachment));
      setPendingImages((prev) => [...prev, ...loaded].slice(0, MAX_CHAT_IMAGES));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to attach image");
    }
  }

  function handleComposerPaste(event: ClipboardEvent<HTMLTextAreaElement>) {
    const items = Array.from(event.clipboardData?.items ?? []);
    const imageFiles = items
      .filter((item) => item.kind === "file" && /^image\/(png|jpeg|jpg)$/i.test(item.type))
      .map((item) => item.getAsFile())
      .filter((f): f is File => f !== null);
    if (imageFiles.length > 0) {
      event.preventDefault();
      void addChatImageFiles(imageFiles);
    }
  }

  function handleComposerKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      if ((prompt.trim() || pendingImages.length > 0) && !loading) {
        void submitQuestion(prompt, pendingImages);
      }
    }
  }

  function handleStopStreaming() {
    streamAbortRef.current?.abort();
  }

  async function submitQuestion(
    questionText: string,
    attachedImages: PendingChatImage[] = [],
    paperIdsOverride?: string[]
  ) {
    const trimmed = questionText.trim();
    if ((!trimmed && attachedImages.length === 0) || loading) return;

    const effectivePaperIds = paperIdsOverride ?? selectedPaperIds;
    const displayText =
      trimmed ||
      `Analyze ${attachedImages.length} attached image${attachedImages.length > 1 ? "s" : ""}`;

    shouldAutoScrollRef.current = true;
    setError(null);
    setPrompt("");
    setPendingImages([]);

    const userMsgId = crypto.randomUUID();
    const assistantMsgId = crypto.randomUUID();

    setMessages((prev) => [
      ...prev,
      {
        id: userMsgId,
        role: "user",
        content: displayText,
        images: attachedImages.map((img) => ({
          filename: img.filename,
          previewUrl: img.previewUrl,
        })),
      },
      {
        id: assistantMsgId,
        role: "assistant",
        content: "",
        structuredAnswer: null,
        activity: {
          statusMessage: "Connecting to research agent...",
          thinkingText: "",
          tools: [],
          streaming: true,
        },
      },
    ]);
    setLoading(true);

    const controller = new AbortController();
    streamAbortRef.current = controller;

    try {
      const data = await askPapersStream({
        prompt: trimmed,
        sessionId,
        paperIds: effectivePaperIds,
        modelId: selectedModelId,
        images: attachedImages.map(({ filename, content_type, data_b64 }) => ({
          filename,
          content_type,
          data_b64,
        })),
        token: accessToken,
        signal: controller.signal,
        onEvent: (ev) => {
          if (ev.type === "status" && ev.session_id) {
            setSessionId(ev.session_id);
          }
          if (ev.type === "session_state") {
            if (ev.notebooks) setSessionNotebooks(ev.notebooks);
            if (ev.session_state) setSessionState(ev.session_state);
            if (ev.stash) setSessionStash(ev.stash);
          }
          if (ev.type === "done") {
            if (ev.session_id) setSessionId(ev.session_id);
            if (ev.notebooks) setSessionNotebooks(ev.notebooks);
            if (ev.session_state) setSessionState(ev.session_state);
            if (ev.stash) setSessionStash(ev.stash);
          }
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantMsgId ? applyStreamEventToMessage(m, ev) : m))
          );
        },
      });
      setSessionId(data.session_id);
      if (data.notebooks) setSessionNotebooks(data.notebooks);
      if (data.session_state) setSessionState(data.session_state);
      if (data.stash) setSessionStash(data.stash);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? applyStreamEventToMessage(m, { type: "done", ...data })
            : m
        )
      );
      if (data.ingested_papers && data.ingested_papers.length > 0) {
        void refreshPapers(accessToken);
      }
      void refreshChats(accessToken);
    } catch (err) {
      const isAbort = err instanceof DOMException && err.name === "AbortError";
      if (isAbort) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? {
                  ...m,
                  content: m.content || "Generation stopped.",
                  activity: m.activity
                    ? { ...m.activity, statusMessage: "Stopped", streaming: false }
                    : undefined,
                }
              : m
          )
        );
      } else {
        const errText = err instanceof Error ? err.message : "Question invocation failed";
        setError(errText);
        setMessages((prev) =>
          prev.filter((m) => m.id !== assistantMsgId || Boolean(m.content || m.structuredAnswer))
        );
      }
    } finally {
      streamAbortRef.current = null;
      setLoading(false);
    }
  }

  async function handleAsk(event: FormEvent) {
    event.preventDefault();
    await submitQuestion(prompt, pendingImages);
  }

  function handleAuthenticated(token: string) {
    setAccessToken(token);
    setError(null);
    setView("feed");
    void refreshPapers(token);
    void refreshChats(token);
  }

  function resetLocalAuthState() {
    streamAbortRef.current?.abort();
    ingestionAbortRef.current?.abort();
    clearSession();
    setAccessToken(null);
    setPapers([]);
    setChats([]);
    setMessages([]);
    setSessionNotebooks({});
    setSessionState({});
    setSessionStash({});
    setSelectedPaperIds([]);
    setViewingPaperId(null);
    setError(null);
  }

  function handleSignOut() {
    const tokenToRevoke = accessToken;
    resetLocalAuthState();
    void cognitoGlobalSignOut(getAuthConfig(), tokenToRevoke);
    setView("feed");
  }

  function handleAccountDeleted() {
    resetLocalAuthState();
    setView("feed");
  }

  if (view === "login" || view === "register" || view === "forgot_password") {
    return (
      <AuthView
        mode={view as AuthMode}
        brandName="Paper Q&A"
        brandSubtitle="Plain-English Research Archive"
        onModeChange={(nextMode) => setView(nextMode)}
        onAuthenticated={handleAuthenticated}
        onBack={() => setView("feed")}
      />
    );
  }

  const authAvailable = cognitoReady || isDirectCognitoConfigured();
  const isGuest = authAvailable && !accessToken;
  const isLabView =
    view === "observability" || view === "rag_evals" || view === "architecture";

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-left">
          <button
            id="btn-mobile-menu"
            type="button"
            className="mobile-menu-btn"
            aria-label="Open navigation and chats menu"
            aria-expanded={mobileDrawerOpen}
            onClick={() => setMobileDrawerOpen(true)}
          >
            <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
              <path
                d="M3 5.5H17M3 10H17M3 14.5H17"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
          </button>
          <div
            className="brand-block"
            role="button"
            tabIndex={0}
            style={{ cursor: "pointer" }}
            onClick={() => setView("feed")}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                setView("feed");
              }
            }}
          >
            <div className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="18" height="18" fill="none">
                <path
                  d="M4 5.5C4 4.67 4.67 4 5.5 4H10.5C11.88 4 13 5.12 13 6.5V19.5C13 18.67 12.33 18 11.5 18H5.5C4.67 18 4 17.33 4 16.5V5.5Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
                <path
                  d="M20 5.5C20 4.67 19.33 4 18.5 4H13.5C12.12 4 11 5.12 11 6.5V19.5C11 18.67 11.67 18 12.5 18H18.5C19.33 18 20 17.33 20 16.5V5.5Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div>
              <h1>Paper Q&amp;A</h1>
              <p className="subtitle">Plain-English Research Archive</p>
            </div>
          </div>
        </div>
        <div className="topbar-actions">
          <div className="seg-group topbar-desktop-nav" role="tablist" aria-label="Primary navigation">
            <button
              id="tab-feed"
              type="button"
              className={view === "feed" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("feed")}
            >
              Feed
            </button>
            <button
              id="tab-workspace"
              type="button"
              className={view === "workspace" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("workspace")}
            >
              Chat
            </button>
            <button
              id="tab-papers"
              type="button"
              className={view === "papers" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("papers")}
            >
              Papers
              {papers.length > 0 && <span className="tab-count-badge">{papers.length}</span>}
            </button>
          </div>

          <div ref={labMenuRef} className="lab-ops-menu-wrap topbar-desktop-nav">
            <button
              id="btn-lab-ops-menu"
              type="button"
              className={isLabView ? "lab-ops-trigger active" : "lab-ops-trigger"}
              aria-haspopup="menu"
              aria-expanded={labMenuOpen}
              onClick={() => setLabMenuOpen((prev) => !prev)}
            >
              <span>
                {view === "observability"
                  ? "Lab / Ops · Observability"
                  : view === "rag_evals"
                    ? "Lab / Ops · RAG Evals"
                    : view === "architecture"
                      ? "Lab / Ops · Architecture"
                      : "Lab / Ops"}
              </span>
              {apiErrorCount > 0 && <span className="err-badge">{apiErrorCount}</span>}
              <span className="lab-ops-chevron" aria-hidden="true">
                ▾
              </span>
            </button>
            {labMenuOpen && (
              <div className="lab-ops-dropdown" role="menu" aria-label="Developer and operations views">
                <button
                  id="tab-observability"
                  type="button"
                  role="menuitem"
                  className={view === "observability" ? "lab-ops-item active" : "lab-ops-item"}
                  onClick={() => {
                    setView("observability");
                    setLabMenuOpen(false);
                  }}
                >
                  <span className="lab-ops-item-title">
                    Observability
                    {apiErrorCount > 0 && <span className="err-badge">{apiErrorCount}</span>}
                  </span>
                  <span className="lab-ops-item-sub">Traces, CloudWatch &amp; background crawls</span>
                </button>
                <button
                  id="tab-rag-evals"
                  type="button"
                  role="menuitem"
                  className={view === "rag_evals" ? "lab-ops-item active" : "lab-ops-item"}
                  onClick={() => {
                    setView("rag_evals");
                    setLabMenuOpen(false);
                  }}
                >
                  <span className="lab-ops-item-title">RAG Evals</span>
                  <span className="lab-ops-item-sub">Hybrid search, reranker &amp; index audit</span>
                </button>
                <button
                  id="tab-architecture"
                  type="button"
                  role="menuitem"
                  className={view === "architecture" ? "lab-ops-item active" : "lab-ops-item"}
                  onClick={() => {
                    setView("architecture");
                    setLabMenuOpen(false);
                  }}
                >
                  <span className="lab-ops-item-title">Architecture</span>
                  <span className="lab-ops-item-sub">Interactive AWS &amp; OpenSearch flow diagram</span>
                </button>
              </div>
            )}
          </div>

          {accessToken ? (
            <>
              <button
                id="btn-open-profile"
                type="button"
                className={
                  view === "profile"
                    ? "btn primary hide-mobile-xs"
                    : "btn secondary hide-mobile-xs"
                }
                onClick={() => setView("profile")}
              >
                Profile
              </button>
              <button type="button" className="btn secondary hide-mobile-xs" onClick={handleSignOut}>
                Sign out
              </button>
            </>
          ) : (
            <>
              <button
                id="btn-open-register"
                type="button"
                className="btn secondary hide-mobile-xs"
                onClick={() => setView("register")}
              >
                Register
              </button>
              <button
                id="btn-open-login"
                type="button"
                className={authAvailable ? "btn primary" : "btn secondary"}
                onClick={() => setView("login")}
              >
                Sign in
              </button>
            </>
          )}

          {view === "workspace" && !isGuest && (
            <button
              id="btn-new-chat"
              type="button"
              className="btn secondary"
              onClick={handleNewChat}
            >
              <span className="label-desktop">New Chat</span>
              <span className="label-mobile">+ New</span>
            </button>
          )}
        </div>
      </header>

      {error && (view === "workspace" || view === "papers") && !isGuest && (
        <div className="banner-error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="banner-error-close"
            onClick={() => setError(null)}
            aria-label="Dismiss error"
            title="Dismiss"
          >
            ×
          </button>
        </div>
      )}

      {view === "profile" ? (
        isGuest ? (
          <AuthGateCard
            section="profile"
            onSignIn={() => setView("login")}
            onRegister={() => setView("register")}
            onExploreFeed={() => setView("feed")}
          />
        ) : (
          <ProfilePage
            accessToken={accessToken}
            onBack={() => setView("feed")}
            onSignOut={handleSignOut}
            onRequireSignIn={() => setView("login")}
            onBeforeDeleteAccount={async () => {
              await deleteAccountData(accessToken);
            }}
            onAccountDeleted={handleAccountDeleted}
            deleteDataNotice="Permanently delete your Amazon Cognito account, revoke all active sessions, and erase your private chat history and feed interest preferences. Shared research library papers remain available. This action cannot be undone."
          />
        )
      ) : view === "architecture" ? (
        <ArchitecturePage />
      ) : view === "observability" ? (
        isGuest ? (
          <AuthGateCard
            section="observability"
            onSignIn={() => setView("login")}
            onRegister={() => setView("register")}
            onExploreFeed={() => setView("feed")}
          />
        ) : (
          <ObservabilityDashboard accessToken={accessToken} cognitoReady={cognitoReady} />
        )
      ) : view === "rag_evals" ? (
        isGuest ? (
          <AuthGateCard
            section="rag_evals"
            onSignIn={() => setView("login")}
            onRegister={() => setView("register")}
            onExploreFeed={() => setView("feed")}
          />
        ) : (
          <RagEvalsPage
            accessToken={accessToken}
            cognitoReady={cognitoReady}
            onOpenPaper={(pid) => openPaperAtPage(pid)}
          />
        )
      ) : view === "feed" ? (
        <FeedPage
          accessToken={accessToken}
          cognitoReady={cognitoReady}
          onRequireAuth={() => setView("login")}
          onOpenPaper={(pid, page) => {
            if (isGuest) {
              setView("login");
              return;
            }
            openPaperAtPage(pid, page);
          }}
          onAskAgentAboutFact={(fact: FeedFactCard) => {
            if (isGuest) {
              setView("login");
              return;
            }
            setSelectedPaperIds([fact.paper_id]);
            setView("workspace");
            const deepDivePrompt = `Explain this finding from "${fact.paper_title}" in plain English, including the methodology, strength of evidence, and practical limitations: "${fact.claim_text}"`;
            void submitQuestion(deepDivePrompt, [], [fact.paper_id]);
          }}
        />
      ) : view === "papers" ? (
        isGuest ? (
          <AuthGateCard
            section="papers"
            onSignIn={() => setView("login")}
            onRegister={() => setView("register")}
            onExploreFeed={() => setView("feed")}
          />
        ) : (
          <PapersPage
            papers={papers}
            selectedPaperIds={selectedPaperIds}
            accessToken={accessToken}
            cognitoReady={cognitoReady}
            ingestionJob={ingestionJob}
            batchJobs={batchJobs}
            onDismissBatchJob={(jobId) =>
              setBatchJobs((prev) => prev.filter((j) => j.job_id !== jobId))
            }
            onCancelBatchJob={(jobId) => {
              void cancelIngestionJob(jobId, accessToken)
                .then((updated) => {
                  setBatchJobs((prev) =>
                    prev.map((j) => (j.job_id === updated.job_id ? updated : j))
                  );
                })
                .catch(() => {
                  /* ignore transient cancel failure; next poll reconciles */
                });
            }}
            linkUrl={linkUrl}
            fileInputRef={fileInputRef}
            onLinkUrlChange={setLinkUrl}
            onFileSelected={(file) => void handleFileUpload(file)}
            onLinkSubmit={handleLinkSubmit}
            onCancelIngestion={handleCancelIngestion}
            onRetryIngestion={handleRetryIngestion}
            onDismissIngestion={handleDismissIngestion}
            onTogglePaperSelection={togglePaperSelection}
            onClearSelection={() => setSelectedPaperIds([])}
            onOpenPaper={(pid) => openPaperAtPage(pid)}
            onAskPapers={(pids) => {
              setSelectedPaperIds(pids);
              setView("workspace");
              setTimeout(() => questionInputRef.current?.focus(), 60);
            }}
            onDeletePaper={handleDeletePaper}
          />
        )
      ) : isGuest ? (
        <AuthGateCard
          section="workspace"
          onSignIn={() => setView("login")}
          onRegister={() => setView("register")}
          onExploreFeed={() => setView("feed")}
        />
      ) : (
        <main className={sideWindowOpen ? "workspace with-sidewindow" : "workspace"}>
          <aside className="sidebar" aria-label="Your Chats">
            <div className="sidebar-head">
              <h2>Chats</h2>
              <button
                type="button"
                className="btn secondary btn-sm"
                onClick={handleNewChat}
                title="Start a new chat"
              >
                + New
              </button>
            </div>

            <div className="paper-search-box">
              <svg
                className="paper-search-icon"
                viewBox="0 0 18 18"
                width="14"
                height="14"
                fill="none"
                aria-hidden="true"
              >
                <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.25" />
                <path
                  d="M12.2 12.2L15.5 15.5"
                  stroke="currentColor"
                  strokeWidth="1.25"
                  strokeLinecap="round"
                />
              </svg>
              <input
                id="input-chat-search"
                type="text"
                placeholder="Search chats..."
                value={chatSearch}
                onChange={(e) => setChatSearch(e.target.value)}
                aria-label="Search chats"
              />
              {chatSearch && (
                <button
                  type="button"
                  className="search-clear-btn"
                  onClick={() => setChatSearch("")}
                  aria-label="Clear chat filter"
                >
                  ×
                </button>
              )}
            </div>

            <div className="chat-list">
              {chatsLoading && chats.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">Loading your chats...</p>
                </div>
              ) : chats.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">
                    No previous chats yet. Ask a question to start your first private conversation.
                  </p>
                </div>
              ) : filteredChats.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">No chats match "{chatSearch.trim()}".</p>
                  <button
                    type="button"
                    className="text-toggle-btn"
                    onClick={() => setChatSearch("")}
                  >
                    Clear filter
                  </button>
                </div>
              ) : (
                filteredChats.map((chat) => {
                  const isActive = chat.session_id === sessionId;
                  const isLoadingThis = loadingChatId === chat.session_id;
                  const isConfirmingDelete = confirmDeleteChatId === chat.session_id;
                  return (
                    <div
                      key={chat.session_id}
                      className={isActive ? "chat-item active" : "chat-item"}
                    >
                      <button
                        type="button"
                        className="chat-item-btn"
                        disabled={isLoadingThis}
                        onClick={() => void handleSelectChat(chat.session_id)}
                        title={chat.title}
                      >
                        <span className="chat-item-title">
                          {isLoadingThis ? "Loading..." : chat.title}
                        </span>
                        <span className="chat-item-meta">
                          <span>{formatChatTime(chat.updated_at_ms)}</span>
                          <span>
                            {Math.max(1, Math.floor(chat.message_count / 2))}{" "}
                            {Math.floor(chat.message_count / 2) === 1 ? "turn" : "turns"}
                          </span>
                        </span>
                      </button>
                      {isConfirmingDelete ? (
                        <div className="chat-confirm-inline" role="alert">
                          <button
                            type="button"
                            className="chat-confirm-btn danger"
                            onClick={() => void handleDeleteChat(chat.session_id)}
                          >
                            Delete
                          </button>
                          <button
                            type="button"
                            className="chat-confirm-btn"
                            onClick={() => setConfirmDeleteChatId(null)}
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="icon-btn chat-delete-btn"
                          onClick={() => setConfirmDeleteChatId(chat.session_id)}
                          title="Delete chat"
                          aria-label={`Delete chat ${chat.title}`}
                        >
                          ×
                        </button>
                      )}
                    </div>
                  );
                })
              )}
            </div>

            <div className="sidebar-library-footer">
              <div className="sidebar-library-info">
                <strong>Paper Library</strong>
                <span className="muted-sm">
                  {selectedPaperIds.length > 0
                    ? `${selectedPaperIds.length} selected · ${papers.length} available`
                    : `${papers.length} papers available`}
                </span>
              </div>
              <button
                type="button"
                className="btn secondary btn-sm"
                onClick={() => setView("papers")}
              >
                Browse / Add →
              </button>
            </div>
          </aside>

          <section className="chat-pane" aria-label="Knowledge Q&A">
            <div className="chat-scope">
              <div className="scope-left">
                <span className="scope-dot" aria-hidden="true" />
                <span>
                  Searching:{" "}
                  <strong>
                    {selectedPaperIds.length === 0
                      ? `All papers (${papers.length})`
                      : `${selectedPaperIds.length} selected ${
                          selectedPaperIds.length === 1 ? "paper" : "papers"
                        }`}
                  </strong>
                </span>
              </div>
              <div className="scope-right">
                {selectedPaperIds.length > 0 && (
                  <button
                    type="button"
                    className="text-toggle-btn"
                    onClick={() => setSelectedPaperIds([])}
                  >
                    Clear selection
                  </button>
                )}
                <button
                  id="btn-toggle-sidewindow"
                  type="button"
                  className={
                    sideWindowOpen
                      ? "btn secondary btn-sm sidewindow-toggle active"
                      : "btn secondary btn-sm sidewindow-toggle"
                  }
                  onClick={() => setSideWindowOpen((prev) => !prev)}
                  title="Toggle Notebook & Session State side window"
                >
                  Notebook &amp; State
                  {Object.keys(sessionNotebooks).length > 0 && (
                    <span className="tab-count-badge">
                      {Object.keys(sessionNotebooks).length}
                    </span>
                  )}
                </button>
              </div>
            </div>

            <div
              ref={messagesContainerRef}
              className="messages"
              onScroll={handleMessagesScroll}
            >
              {messages.length === 0 ? (
                <div className="editorial-welcome">
                  <div className="editorial-hero">
                    <img
                      src="/images/hero-atelier.jpg"
                      alt="Minimalist architectural study gallery bathed in afternoon light"
                      className="editorial-hero-img"
                    />
                    <div className="editorial-hero-scrim" aria-hidden="true" />

                    <div className="editorial-hero-top">
                      <div className="editorial-hero-copy">
                        <span className="editorial-kicker">Plain-English Science Reader</span>
                        <h2 className="editorial-hero-title">
                          Ask any question.
                          <br />
                          <em>See how solid the science really is.</em>
                        </h2>
                        <p className="editorial-hero-lead">
                          Clear everyday explanations streamed live from your research library,
                          paired with study-rigor appraisals distinguishing causation from
                          correlation.
                        </p>
                      </div>

                      <button
                        type="button"
                        className="editorial-circle-cta"
                        onClick={() => setView("papers")}
                        title="Open Research Papers Library"
                        aria-label="Open Research Papers Library"
                      >
                        <svg viewBox="0 0 24 24" width="20" height="20" fill="none">
                          <path
                            d="M7 17L17 7M17 7H9M17 7V15"
                            stroke="currentColor"
                            strokeWidth="1.25"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                          />
                        </svg>
                      </button>
                    </div>

                    <div className="editorial-glass-bar">
                      <button
                        type="button"
                        className="editorial-glass-tile"
                        onClick={() => questionInputRef.current?.focus()}
                      >
                        <span className="editorial-glass-tile-left">
                          <span className="editorial-glass-icon" aria-hidden="true">
                            <svg viewBox="0 0 18 18" width="13" height="13" fill="none">
                              <path
                                d="M5.5 4L14 9L5.5 14V4Z"
                                stroke="currentColor"
                                strokeWidth="1.25"
                                strokeLinejoin="round"
                              />
                            </svg>
                          </span>
                          <span>
                            <span className="editorial-glass-title">Start an Inquiry</span>
                            <span className="editorial-glass-sub">
                              Ask a question or paste a figure below
                            </span>
                          </span>
                        </span>
                        <span className="editorial-glass-arrow" aria-hidden="true">
                          →
                        </span>
                      </button>

                      <button
                        type="button"
                        className="editorial-glass-tile"
                        onClick={() => setView("papers")}
                      >
                        <span className="editorial-glass-tile-left">
                          <span className="editorial-glass-icon" aria-hidden="true">
                            <svg viewBox="0 0 18 18" width="13" height="13" fill="none">
                              <path
                                d="M3.5 4.5H14.5M3.5 9H14.5M3.5 13.5H10"
                                stroke="currentColor"
                                strokeWidth="1.25"
                                strokeLinecap="round"
                              />
                            </svg>
                          </span>
                          <span>
                            <span className="editorial-glass-title">Research Library</span>
                            <span className="editorial-glass-sub">
                              {papers.length} {papers.length === 1 ? "paper" : "papers"} indexed ·
                              Browse or add
                            </span>
                          </span>
                        </span>
                        <span className="editorial-glass-arrow" aria-hidden="true">
                          →
                        </span>
                      </button>
                    </div>
                  </div>

                  <div className="editorial-inquiries">
                    <div className="editorial-section-label">
                      <span>Suggested Inquiries</span>
                      <span>
                        {papers.length > 0
                          ? `Grounded in ${papers.length} ${papers.length === 1 ? "paper" : "papers"}`
                          : "Add papers or ask directly"}
                      </span>
                    </div>
                    <div className="editorial-prompt-grid">
                      {STARTER_PROMPTS.map((starter, idx) => (
                        <button
                          key={starter}
                          type="button"
                          className="editorial-prompt-tile"
                          disabled={loading}
                          onClick={() => {
                            if (papers.length > 0) {
                              void submitQuestion(starter);
                            } else {
                              setPrompt(starter);
                              questionInputRef.current?.focus();
                            }
                          }}
                        >
                          <span className="editorial-prompt-num">0{idx + 1}</span>
                          <span className="editorial-prompt-text">{starter}</span>
                          <span className="editorial-prompt-foot">
                            <span>{papers.length > 0 ? "Ask now" : "Use prompt"}</span>
                            <span aria-hidden="true">↗</span>
                          </span>
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="editorial-pillars">
                    <div className="editorial-pillar">
                      <span className="editorial-pillar-index">01</span>
                      <strong>Simple English First</strong>
                      <span>
                        Step-by-step walkthroughs, everyday analogies, and a plain-English glossary.
                      </span>
                    </div>
                    <div className="editorial-pillar">
                      <span className="editorial-pillar-index">02</span>
                      <strong>Causal vs. Correlational</strong>
                      <span>
                        Clear methodological rigor ratings showing whether studies test cause or
                        only association.
                      </span>
                    </div>
                    <div className="editorial-pillar">
                      <span className="editorial-pillar-index">03</span>
                      <strong>Primary Source Verification</strong>
                      <span>
                        Inspect original figures, full text, and claim-level verification against
                        your documents.
                      </span>
                    </div>
                  </div>
                </div>
              ) : (
                messages.map((msg) => {
                  if (msg.role === "user") {
                    return (
                      <div key={msg.id} className="msg-row user">
                        <div className="user-bubble">
                          {msg.images && msg.images.length > 0 && (
                            <div className="bubble-images">
                              {msg.images.map((img, iIdx) => (
                                <img
                                  key={iIdx}
                                  src={img.previewUrl}
                                  alt={img.filename}
                                  title={img.filename}
                                  className="bubble-thumb"
                                />
                              ))}
                            </div>
                          )}
                          <div>{msg.content}</div>
                        </div>
                      </div>
                    );
                  }

                  const routing = msg.decisions?.routing;
                  const verify = msg.decisions?.claim_verification;
                  const verifyTone =
                    verify && verify.unsupported_count > 0
                      ? "bad"
                      : verify && verify.uncertain_count > 0
                        ? "warn"
                        : "ok";

                  return (
                    <div key={msg.id} className="msg-row assistant">
                      <div className="assistant-stack">
                        {msg.activity && <AgentActivityFeed activity={msg.activity} />}

                        {(routing || (verify && verify.total_claims > 0)) && (
                          <div className="decision-strip">
                            {routing && (
                              <span
                                className="decision-pill"
                                title={`Gemini Decision 1 (${Math.round((routing.route_confidence ?? 1) * 100)}% conf, ${routing.latency_ms} ms)`}
                              >
                                {typeof routing.needs_rag === "boolean"
                                  ? `RAG: ${routing.needs_rag ? "on" : "off"}`
                                  : (routing.route ?? "default").replace(/_/g, " ")}
                                {routing.selected_skills && routing.selected_skills.length > 0
                                  ? ` · skills: ${routing.selected_skills.join(", ")}`
                                  : routing.thinking_level
                                    ? ` · thinking: ${routing.thinking_level}`
                                    : ""}
                              </span>
                            )}
                            {verify && verify.total_claims > 0 && (
                              <span
                                className={`verify-pill ${verifyTone}`}
                                title={`Verified against ${verify.paper_ids.length} raw paper(s) by ${verify.model_id} in ${verify.latency_ms} ms`}
                              >
                                {verify.supported_count}/{verify.total_claims} claims verified (
                                {Math.round(verify.avg_support_probability * 100)}%)
                              </span>
                            )}
                          </div>
                        )}

                        {msg.structuredAnswer ? (
                          <AnswerView
                            answer={msg.structuredAnswer}
                            visuals={msg.visuals}
                            accessToken={accessToken}
                            fallbackText={msg.content}
                            traceCount={msg.traceCount}
                            modelId={msg.modelId}
                            disabled={loading}
                            onFollowUp={(q) => void submitQuestion(q)}
                            onOpenPaper={openPaperByIdOrTitle}
                          />
                        ) : msg.content ? (
                          <div className="fallback-card">
                            <div className="bubble-header">
                              <span className="role">Answer</span>
                              {msg.activity?.streaming && (
                                <span className="live-tag">Streaming</span>
                              )}
                              {typeof msg.traceCount === "number" && (
                                <span className="muted-sm">{msg.traceCount} agent steps</span>
                              )}
                            </div>
                            <MarkdownText content={msg.content} className="bubble-text" />
                            {msg.visuals && msg.visuals.length > 0 && (
                              <VisualGallery
                                visuals={msg.visuals}
                                accessToken={accessToken}
                                onOpenPaper={openPaperByIdOrTitle}
                              />
                            )}
                          </div>
                        ) : null}

                        {verify && verify.claims.length > 0 && (
                          <details className="verification-panel">
                            <summary>
                              Multimodal claim verification ({verify.supported_count}/
                              {verify.total_claims} supported · {verify.latency_ms} ms)
                            </summary>
                            <ul className="verification-list">
                              {verify.claims.map((item, cIdx) => (
                                <li key={cIdx} className="verification-item">
                                  <span className={`claim-score ${item.verdict}`}>
                                    {Math.round(item.supported_probability * 100)}% {item.verdict}
                                  </span>
                                  <span>{item.claim}</span>
                                </li>
                              ))}
                            </ul>
                          </details>
                        )}
                      </div>
                    </div>
                  );
                })
              )}
              <div ref={messagesEndRef} />
            </div>

            <div className="composer-wrap">
              <div className="composer-model-bar" aria-label="Main model selection">
                <span className="composer-model-label">Model</span>
                <div className="composer-model-pills" role="radiogroup" aria-label="Choose model">
                  {AVAILABLE_MAIN_MODELS.map((opt) => {
                    const active = selectedModelId === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        className={active ? "model-pill active" : "model-pill"}
                        disabled={loading}
                        title={`${opt.id} — ${opt.description}`}
                        onClick={() => setSelectedModelId(opt.id)}
                      >
                        <span className="model-pill-name">{opt.label}</span>
                        <span className="model-pill-provider">
                          {opt.provider === "openrouter" ? "OpenRouter" : "Gemini"}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {pendingImages.length > 0 && (
                <div className="composer-attachments">
                  {pendingImages.map((img) => (
                    <div key={img.id} className="attachment-chip">
                      <img src={img.previewUrl} alt={img.filename} />
                      <span className="attachment-name">{img.filename}</span>
                      <button
                        type="button"
                        className="icon-btn"
                        title="Remove image"
                        onClick={() =>
                          setPendingImages((prev) => prev.filter((item) => item.id !== img.id))
                        }
                      >
                        ×
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <form className="composer" onSubmit={handleAsk}>
                <label
                  className={`btn secondary attach-btn${
                    loading || pendingImages.length >= MAX_CHAT_IMAGES ? " disabled" : ""
                  }`}
                  title="Attach PNG/JPEG screenshot or photo (up to 4)"
                >
                  <span>Image</span>
                  <input
                    ref={chatImageInputRef}
                    type="file"
                    accept="image/png,image/jpeg,.png,.jpg,.jpeg"
                    multiple
                    disabled={loading || pendingImages.length >= MAX_CHAT_IMAGES}
                    onChange={(e) => {
                      const files = Array.from(e.target.files ?? []);
                      void addChatImageFiles(files);
                      if (chatImageInputRef.current) chatImageInputRef.current.value = "";
                    }}
                  />
                </label>

                <textarea
                  id="input-question"
                  ref={questionInputRef}
                  rows={1}
                  className="composer-textarea"
                  placeholder="Ask a knowledge question or paste a screenshot... (Shift+Enter for newline)"
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  onKeyDown={handleComposerKeyDown}
                  onPaste={handleComposerPaste}
                  disabled={loading}
                  aria-label="Ask a knowledge question"
                />

                {loading ? (
                  <button
                    id="btn-stop"
                    type="button"
                    className="btn secondary"
                    onClick={handleStopStreaming}
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    id="btn-ask"
                    type="submit"
                    className="btn primary ask-btn"
                    disabled={!prompt.trim() && pendingImages.length === 0}
                  >
                    Ask
                  </button>
                )}
              </form>
            </div>
          </section>

          {sideWindowOpen && (
            <>
              <div
                className="sidewindow-backdrop"
                aria-hidden="true"
                onClick={() => setSideWindowOpen(false)}
              />
              <SessionStateDrawer
                sessionId={sessionId}
                selectedPaperCount={selectedPaperIds.length}
                totalPaperCount={papers.length}
                messageCount={messages.length}
                notebooks={sessionNotebooks}
                sessionState={sessionState}
                stash={sessionStash}
                onClose={() => setSideWindowOpen(false)}
              />
            </>
          )}
        </main>
      )}

      {/* Mobile Slide-Out Navigation & Chat History Drawer */}
      {mobileDrawerOpen && (
        <div
          className="mobile-drawer-backdrop"
          aria-hidden="true"
          onClick={() => setMobileDrawerOpen(false)}
        />
      )}
      <aside
        className={mobileDrawerOpen ? "mobile-nav-drawer is-open" : "mobile-nav-drawer"}
        aria-label="Mobile navigation and chats"
        aria-hidden={!mobileDrawerOpen}
      >
        <div className="mobile-drawer-head">
          <div className="brand-block">
            <div className="brand-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none">
                <path
                  d="M4 5.5C4 4.67 4.67 4 5.5 4H10.5C11.88 4 13 5.12 13 6.5V19.5C13 18.67 12.33 18 11.5 18H5.5C4.67 18 4 17.33 4 16.5V5.5Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
                <path
                  d="M20 5.5C20 4.67 19.33 4 18.5 4H13.5C12.12 4 11 5.12 11 6.5V19.5C11 18.67 11.67 18 12.5 18H18.5C19.33 18 20 17.33 20 16.5V5.5Z"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <span className="mobile-drawer-title">Paper Q&amp;A</span>
          </div>
          <button
            type="button"
            className="mobile-drawer-close"
            aria-label="Close navigation menu"
            onClick={() => setMobileDrawerOpen(false)}
          >
            ×
          </button>
        </div>

        <nav className="mobile-drawer-nav" aria-label="All sections">
          <span className="mobile-drawer-kicker">Explore</span>
          {(
            [
              { id: "feed", label: "Feed" },
              { id: "workspace", label: "Chat" },
              { id: "papers", label: "Papers", count: papers.length },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              className={view === item.id ? "mobile-drawer-link active" : "mobile-drawer-link"}
              onClick={() => {
                setView(item.id);
                setMobileDrawerOpen(false);
              }}
            >
              <span>{item.label}</span>
              {"count" in item && item.count > 0 && (
                <span className="tab-count-badge">{item.count}</span>
              )}
            </button>
          ))}

          <span className="mobile-drawer-kicker mobile-drawer-kicker-ops">Lab / Ops</span>
          {(
            [
              { id: "observability", label: "Observability", errors: apiErrorCount },
              { id: "rag_evals", label: "RAG Evals" },
              { id: "architecture", label: "Architecture" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              className={view === item.id ? "mobile-drawer-link active" : "mobile-drawer-link"}
              onClick={() => {
                setView(item.id);
                setMobileDrawerOpen(false);
              }}
            >
              <span>{item.label}</span>
              {"errors" in item && item.errors > 0 && (
                <span className="err-badge">{item.errors}</span>
              )}
            </button>
          ))}
        </nav>

        {!isGuest && (
          <div className="mobile-drawer-chats">
            <div className="sidebar-head">
              <h2>Chats</h2>
              <button
                type="button"
                className="btn secondary btn-sm"
                onClick={() => {
                  handleNewChat();
                  setMobileDrawerOpen(false);
                }}
              >
                + New
              </button>
            </div>
            <div className="paper-search-box">
              <svg
                className="paper-search-icon"
                viewBox="0 0 18 18"
                width="14"
                height="14"
                fill="none"
                aria-hidden="true"
              >
                <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.25" />
                <path
                  d="M12.2 12.2L15.5 15.5"
                  stroke="currentColor"
                  strokeWidth="1.25"
                  strokeLinecap="round"
                />
              </svg>
              <input
                type="text"
                placeholder="Search chats..."
                value={chatSearch}
                onChange={(e) => setChatSearch(e.target.value)}
                aria-label="Search chats"
              />
              {chatSearch && (
                <button
                  type="button"
                  className="search-clear-btn"
                  onClick={() => setChatSearch("")}
                  aria-label="Clear chat filter"
                >
                  ×
                </button>
              )}
            </div>
            <div className="chat-list mobile-drawer-chat-list">
              {chatsLoading && chats.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">Loading your chats...</p>
                </div>
              ) : filteredChats.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">
                    {chats.length === 0
                      ? "No previous chats yet."
                      : `No chats match "${chatSearch.trim()}".`}
                  </p>
                </div>
              ) : (
                filteredChats.map((chat) => {
                  const isActive = chat.session_id === sessionId;
                  const isLoadingThis = loadingChatId === chat.session_id;
                  const isConfirmingDelete = confirmDeleteChatId === chat.session_id;
                  return (
                    <div
                      key={chat.session_id}
                      className={isActive ? "chat-item active" : "chat-item"}
                    >
                      <button
                        type="button"
                        className="chat-item-btn"
                        disabled={isLoadingThis}
                        onClick={() => {
                          setMobileDrawerOpen(false);
                          void handleSelectChat(chat.session_id);
                        }}
                      >
                        <span className="chat-item-title">
                          {isLoadingThis ? "Loading..." : chat.title}
                        </span>
                        <span className="chat-item-meta">
                          <span>{formatChatTime(chat.updated_at_ms)}</span>
                          <span>
                            {Math.max(1, Math.floor(chat.message_count / 2))}{" "}
                            {Math.floor(chat.message_count / 2) === 1 ? "turn" : "turns"}
                          </span>
                        </span>
                      </button>
                      {isConfirmingDelete ? (
                        <div className="chat-confirm-inline" role="alert">
                          <button
                            type="button"
                            className="chat-confirm-btn danger"
                            onClick={() => void handleDeleteChat(chat.session_id)}
                          >
                            Delete
                          </button>
                          <button
                            type="button"
                            className="chat-confirm-btn"
                            onClick={() => setConfirmDeleteChatId(null)}
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="icon-btn chat-delete-btn"
                          onClick={() => setConfirmDeleteChatId(chat.session_id)}
                          aria-label={`Delete chat ${chat.title}`}
                        >
                          ×
                        </button>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </div>
        )}

        <div className="mobile-drawer-footer">
          {accessToken ? (
            <div className="mobile-drawer-auth">
              <button
                id="btn-mobile-open-profile"
                type="button"
                className={view === "profile" ? "btn primary" : "btn secondary"}
                onClick={() => {
                  setMobileDrawerOpen(false);
                  setView("profile");
                }}
              >
                Profile
              </button>
              <button
                type="button"
                className="btn secondary"
                onClick={() => {
                  setMobileDrawerOpen(false);
                  handleSignOut();
                }}
              >
                Sign out
              </button>
            </div>
          ) : (
            <div className="mobile-drawer-auth">
              <button
                type="button"
                className={authAvailable ? "btn primary" : "btn secondary"}
                onClick={() => {
                  setMobileDrawerOpen(false);
                  setView("login");
                }}
              >
                Sign in
              </button>
              <button
                type="button"
                className="btn secondary"
                onClick={() => {
                  setMobileDrawerOpen(false);
                  setView("register");
                }}
              >
                Register
              </button>
            </div>
          )}
        </div>
      </aside>

      {/* Compact Mobile Bottom Navigation Bar */}
      <nav className="mobile-bottom-nav" aria-label="Primary navigation">
        <button
          type="button"
          className={view === "feed" ? "mobile-bottom-btn active" : "mobile-bottom-btn"}
          onClick={() => setView("feed")}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
            <rect x="3.5" y="4" width="13" height="12" rx="1.5" stroke="currentColor" strokeWidth="1.4" />
            <path d="M6.5 8H13.5M6.5 11.5H11" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
          </svg>
          <span>Feed</span>
        </button>
        <button
          type="button"
          className={view === "workspace" ? "mobile-bottom-btn active" : "mobile-bottom-btn"}
          onClick={() => setView("workspace")}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
            <path
              d="M4 5.5C4 4.67 4.67 4 5.5 4H14.5C15.33 4 16 4.67 16 5.5V12.5C16 13.33 15.33 14 14.5 14H8.2L4.5 16.8V14H5.5C4.67 14 4 13.33 4 12.5V5.5Z"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinejoin="round"
            />
          </svg>
          <span>Chat</span>
        </button>
        <button
          type="button"
          className={view === "papers" ? "mobile-bottom-btn active" : "mobile-bottom-btn"}
          onClick={() => setView("papers")}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
            <path
              d="M3.5 5C3.5 4.45 3.95 4 4.5 4H8.5C9.33 4 10 4.67 10 5.5V16C10 15.45 9.55 15 9 15H4.5C3.95 15 3.5 14.55 3.5 14V5Z"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinejoin="round"
            />
            <path
              d="M16.5 5C16.5 4.45 16.05 4 15.5 4H11.5C10.67 4 10 4.67 10 5.5V16C10 15.45 10.45 15 11 15H15.5C16.05 15 16.5 14.55 16.5 14V5Z"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinejoin="round"
            />
          </svg>
          <span>
            Papers{papers.length > 0 ? ` (${papers.length})` : ""}
          </span>
        </button>
        <button
          type="button"
          className={
            view === "rag_evals" || view === "observability" || view === "architecture"
              ? "mobile-bottom-btn active"
              : "mobile-bottom-btn"
          }
          onClick={() => setMobileDrawerOpen(true)}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
            <circle cx="5" cy="10" r="1.4" fill="currentColor" />
            <circle cx="10" cy="10" r="1.4" fill="currentColor" />
            <circle cx="15" cy="10" r="1.4" fill="currentColor" />
          </svg>
          <span>Lab / Ops</span>
          {apiErrorCount > 0 && <span className="mobile-bottom-dot" aria-hidden="true" />}
        </button>
      </nav>

      {viewingPaperId && (
        <PaperViewer
          paperId={viewingPaperId}
          initialPaper={viewingPaper}
          accessToken={accessToken}
          initialSearchQuery=""
          initialPage={viewingPaperPage}
          onClose={() => {
            setViewingPaperId(null);
            setViewingPaperPage(undefined);
          }}
          onAskAboutPaper={(pid) => {
            setSelectedPaperIds([pid]);
            setView("workspace");
            setTimeout(() => questionInputRef.current?.focus(), 60);
          }}
        />
      )}
    </div>
  );
}

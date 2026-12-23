import {
  ClipboardEvent,
  FormEvent,
  KeyboardEvent as ReactKeyboardEvent,
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { AdminSection } from "./components/AdminPanel";
import { AgentActivityFeed, AgentActivityState } from "./components/AgentActivityFeed";
import { AnswerView } from "./components/AnswerView";
import { AuthMode, AuthView } from "./components/AuthView";
import { FactDetailPage } from "./components/FactDetailPage";
import { FeedPage } from "./components/FeedPage";
import {
  IngestionJobState,
  applyIngestionStreamEvent,
  createInitialIngestionJob,
} from "./components/IngestionPanel";
import { MarkdownText } from "./components/MarkdownText";
import {
  ModelContextGoalsStrip,
  extractModelContextAndGoals,
} from "./components/ModelContextGoals";
import { PaperViewer } from "./components/PaperViewer";
import { useProjects } from "./lib/useProjects";
import { MyPapersPage } from "./components/MyPapersPage";
import { PapersPage } from "./components/PapersPage";
import { ProfilePage } from "./components/ProfilePage";
import { QueuedFollowUps } from "./components/QueuedFollowUps";
import { SessionStateDrawer } from "./components/SessionStateDrawer";
import { SuggestedActionsBar } from "./components/SuggestedActionsBar";
import { VisualGallery } from "./components/VisualGallery";
import {
  AVAILABLE_MAIN_MODELS,
  AgentStreamEvent,
  BatchIngestionJob,
  ChatImageAttachment,
  ChatSummary,
  ContextBudgetSnapshot,
  DEFAULT_MAIN_MODEL_ID,
  GoalCompletionSummary,
  FeedFactCard,
  InvocationDecisions,
  PaperMetadata,
  StructuredAnswer,
  SuggestedAction,
  VisualEvidence,
  addPaperLinkStream,
  askPapersStream,
  cancelIngestionJob,
  deleteAccountData,
  deleteChat,
  deletePaper,
  getAccountMe,
  getApiCallLogs,
  normalizeMainModelId,
  getChat,
  listChats,
  listIngestionJobs,
  listPapers,
  sendFollowUp,
  subscribeApiCallLogs,
  uploadPaperStream,
} from "./lib/api";
import {
  mergePolledBatchJobs,
  startBatchJobPolling,
} from "./lib/batchJobPolling";
import { FollowUpQueue, QueuedFollowUp } from "./lib/followUpQueue";
import {
  clearSession,
  expireSession,
  getAuthConfig,
  getStoredAccessToken,
  getTokenSubject,
  handleOAuthCallback,
  hasValidRefreshSession,
  isCognitoConfigured,
  isDirectCognitoConfigured,
  scheduleTokenExpiration,
  subscribeSessionExpired,
  subscribeSessionStorageSync,
  subscribeTokenRefreshed,
} from "./lib/auth";
import { cognitoGlobalSignOut } from "./lib/cognitoIdp";

// Admin-only pages (observability, RAG evals, architecture) are ~9k lines; load them on demand
// so regular users never download them.
const AdminPanel = lazy(() =>
  import("./components/AdminPanel").then((m) => ({ default: m.AdminPanel })),
);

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
  | "fact"
  | "my_papers"
  | "papers"
  | "admin"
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

function resolveFactIdFromLocation(): string | null {
  const rawPath = window.location.pathname.replace(/\/+$/, "");
  const pathMatch = /^\/facts\/([^/]+)$/i.exec(rawPath);
  if (pathMatch && pathMatch[1]) {
    try {
      return decodeURIComponent(pathMatch[1]).trim() || null;
    } catch {
      return pathMatch[1].trim() || null;
    }
  }
  const rawHash = window.location.hash.replace(/^#\/?/, "").replace(/\/+$/, "");
  const hashMatch = /^facts\/([^/]+)$/i.exec(rawHash);
  if (hashMatch && hashMatch[1]) {
    try {
      return decodeURIComponent(hashMatch[1]).trim() || null;
    } catch {
      return hashMatch[1].trim() || null;
    }
  }
  const queryFact = new URLSearchParams(window.location.search).get("fact")?.trim();
  return queryFact || null;
}

function resolveAdminSectionFromLocation(): AdminSection {
  const path = window.location.pathname.replace(/\/+$/, "").toLowerCase();
  const hash = window.location.hash.replace(/^#\/?/, "").toLowerCase();
  const queryPage = new URLSearchParams(window.location.search).get("page")?.toLowerCase() ?? "";
  const combined = `${path} ${hash} ${queryPage}`;
  if (combined.includes("rag_evals") || combined.includes("rag-evals")) return "rag_evals";
  if (combined.includes("observability")) return "observability";
  if (combined.includes("architecture")) return "architecture";
  if (combined.includes("queue")) return "queues";
  if (combined.includes("users")) return "users";
  return "agent_loops";
}

function resolveViewFromLocation(): AppView {
  if (resolveFactIdFromLocation()) {
    return "fact";
  }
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
  if (path === "/my-papers" || hash === "my-papers" || queryPage === "my-papers") {
    return "my_papers";
  }
  if (path === "/papers" || hash === "papers" || queryPage === "papers") {
    return "papers";
  }
  if (
    path === "/admin" ||
    path.startsWith("/admin/") ||
    path === "/rag_evals" ||
    path === "/rag-evals" ||
    path === "/observability" ||
    path === "/architecture" ||
    path === "/agent-loop" ||
    path === "/agent-loops" ||
    path === "/queues" ||
    hash === "admin" ||
    hash.startsWith("admin/") ||
    hash === "rag_evals" ||
    hash === "rag-evals" ||
    hash === "observability" ||
    hash === "architecture" ||
    hash === "queues" ||
    queryPage === "admin" ||
    queryPage === "rag_evals" ||
    queryPage === "rag-evals" ||
    queryPage === "observability" ||
    queryPage === "architecture" ||
    queryPage === "queues"
  ) {
    return "admin";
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

type AuthGateSection = "workspace" | "my_papers" | "papers" | "profile";

const AUTH_GATE_COPY: Record<
  AuthGateSection,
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
  my_papers: {
    kicker: "My Papers",
    title: "Sign in to add your own papers",
    description:
      "Paste a link or upload a PDF, and the app shows you what the paper found in plain words.",
    bullets: [
      "See the facts of your papers in one place",
      "Ask questions about a single paper",
      "Find related papers and add the references you want",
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
  section: AuthGateSection;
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
  const [activeFactId, setActiveFactId] = useState<string | null>(() =>
    resolveFactIdFromLocation()
  );
  const [challengedFact, setChallengedFact] = useState<FeedFactCard | null>(null);
  const [loadedFact, setLoadedFact] = useState<FeedFactCard | null>(null);
  const returnFactIdRef = useRef<string | null>(null);
  const [selectedModelId, setSelectedModelIdState] = useState<string>(() => readInitialModelId());
  const setSelectedModelId = useCallback((nextModelId: string) => {
    setSelectedModelIdState(nextModelId);
    try {
      window.localStorage.setItem(MODEL_STORAGE_KEY, nextModelId);
    } catch {
      // ignore storage errors
    }
  }, []);
  const [deepMode, setDeepModeState] = useState<boolean>(() => {
    try {
      return window.localStorage.getItem("paper_qa_deep_mode") === "1";
    } catch {
      return false;
    }
  });
  const toggleDeepMode = useCallback(() => {
    setDeepModeState((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("paper_qa_deep_mode", next ? "1" : "0");
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, []);
  const setView = useCallback((next: AppView) => {
    setViewState(next);
    if (next !== "fact") {
      setActiveFactId(null);
      const hashSegment =
        next === "workspace" ? "chat" : next.replaceAll("_", "-");
      const targetHash = next === "feed" ? "" : `#/${hashSegment}`;
      const basePath = window.location.pathname.startsWith("/facts/")
        ? "/"
        : window.location.pathname;
      const targetUrl = `${basePath}${window.location.search}${targetHash}`;
      if (`${window.location.pathname}${window.location.search}${window.location.hash}` !== targetUrl) {
        window.history.replaceState(null, "", targetUrl);
      }
    }
  }, []);

  const openFactDetail = useCallback((factId: string) => {
    const cleaned = factId.trim();
    if (!cleaned) return;
    setActiveFactId(cleaned);
    setViewState("fact");
    const targetPath = `/facts/${encodeURIComponent(cleaned)}`;
    if (window.location.pathname !== targetPath || window.location.hash) {
      window.history.pushState(null, "", targetPath);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  useEffect(() => {
    const onRouteChange = () => {
      setActiveFactId(resolveFactIdFromLocation());
      setViewState(resolveViewFromLocation());
    };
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
  const [viewingPaperQuote, setViewingPaperQuote] = useState<string>("");

  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [chatsLoading, setChatsLoading] = useState(false);
  const [loadingChatId, setLoadingChatId] = useState<string | null>(null);
  const [confirmDeleteChatId, setConfirmDeleteChatId] = useState<string | null>(null);
  const [chatSearch, setChatSearch] = useState("");

  const [sessionNotebooks, setSessionNotebooks] = useState<Record<string, string>>({});
  const [sessionState, setSessionState] = useState<Record<string, unknown>>({});
  const [sessionStash, setSessionStash] = useState<Record<string, unknown>>({});
  const [liveContextBudget, setLiveContextBudget] = useState<ContextBudgetSnapshot | null>(null);
  const [liveGoalCompletion, setLiveGoalCompletion] = useState<GoalCompletionSummary | null>(null);
  const [sideWindowOpen, setSideWindowOpen] = useState<boolean>(false);
  const prevNotebookCountRef = useRef<number>(0);

  const modelContextGoals = useMemo(
    () => extractModelContextAndGoals(sessionState, liveContextBudget, liveGoalCompletion),
    [sessionState, liveContextBudget, liveGoalCompletion]
  );

  const [linkUrl, setLinkUrl] = useState("");
  const [ingestionJob, setIngestionJob] = useState<IngestionJobState | null>(null);
  const [batchJobs, setBatchJobs] = useState<BatchIngestionJob[]>([]);
  const ingesting = ingestionJob?.status === "running";

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [prompt, setPrompt] = useState("");
  const [pendingImages, setPendingImages] = useState<PendingChatImage[]>([]);
  const [sessionId, setSessionId] = useState<string>(() => crypto.randomUUID());
  const [accessToken, setAccessToken] = useState<string | null>(() => getStoredAccessToken());
  const projects = useProjects(accessToken);
  /** The project shown in "My papers", and the one the open chat belongs to. */
  const [openProjectId, setOpenProjectId] = useState<string | null>(null);
  const [chatProjectId, setChatProjectId] = useState<string | null>(null);
  const [searchWholeLibrary, setSearchWholeLibrary] = useState(false);
  const uploadProjectRef = useRef<string | null>(null);
  const chatProject =
    projects.list?.find((p) => p.project_id === chatProjectId) ??
    projects.list?.find((p) => p.session_ids.includes(sessionId)) ??
    null;
  /** Papers picked by hand win; otherwise a project's chat searches the project. */
  const scopePaperIds =
    chatProject && selectedPaperIds.length === 0 && !searchWholeLibrary
      ? chatProject.paper_ids
      : selectedPaperIds;
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mobileDrawerOpen, setMobileDrawerOpen] = useState(false);
  const [isAdmin, setIsAdmin] = useState(false);
  const [adminChecked, setAdminChecked] = useState(false);
  const [currentUserId, setCurrentUserId] = useState<string>("");
  const [adminSection, setAdminSection] = useState<AdminSection>(() =>
    resolveAdminSectionFromLocation()
  );

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatImageInputRef = useRef<HTMLInputElement | null>(null);
  const questionInputRef = useRef<HTMLTextAreaElement | null>(null);
  const messagesContainerRef = useRef<HTMLDivElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const shouldAutoScrollRef = useRef<boolean>(true);
  const streamAbortRef = useRef<AbortController | null>(null);
  const accessTokenRef = useRef(accessToken);
  accessTokenRef.current = accessToken;
  const [queuedFollowUps, setQueuedFollowUps] = useState<QueuedFollowUp[]>([]);
  const [followUpQueue] = useState(
    () =>
      new FollowUpQueue(
        (targetSessionId, item) =>
          sendFollowUp({
            sessionId: targetSessionId,
            followUpId: item.id,
            prompt: item.text,
            token: accessTokenRef.current,
          }),
        setQueuedFollowUps
      )
  );
  /** Drop the running answer and its queued follow-ups when the user leaves this chat. */
  const abandonAnswer = useCallback(() => {
    followUpQueue.takeAll();
    followUpQueue.runEnded();
    streamAbortRef.current?.abort();
  }, [followUpQueue]);
  const ingestionAbortRef = useRef<AbortController | null>(null);
  const ingestionPreviewUrlRef = useRef<string | null>(null);
  const cognitoReady = isCognitoConfigured();

  useEffect(() => {
    const authConfigured = cognitoReady || isDirectCognitoConfigured();
    if (authConfigured && !accessToken) {
      setIsAdmin(false);
      setCurrentUserId("");
      setAdminChecked(true);
      return;
    }
    let cancelled = false;
    setAdminChecked(false);
    getAccountMe(accessToken)
      .then((me) => {
        if (cancelled) return;
        const hasAdmin = Boolean(me.capabilities?.includes("admin_console"));
        setIsAdmin(hasAdmin);
        setCurrentUserId(me.user_id || "");
        setAdminChecked(true);
      })
      .catch(() => {
        if (cancelled) return;
        setIsAdmin(false);
        setCurrentUserId("");
        setAdminChecked(true);
      });
    return () => {
      cancelled = true;
    };
  }, [accessToken, cognitoReady]);

  useEffect(() => {
    if (view === "admin" && adminChecked && !isAdmin) {
      setView("feed");
      if (window.location.pathname !== "/") {
        window.history.replaceState({}, document.title, "/");
      }
    }
  }, [view, adminChecked, isAdmin]);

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

  /** Shown under a chat's title when the chat belongs to a project. */
  const chatProjectName = (id: string) => {
    const owner = projects.list?.find((p) => p.session_ids.includes(id));
    return owner && <span>{owner.name}</span>;
  };

  const handleNewChat = useCallback(() => {
    abandonAnswer();
    setMessages([]);
    setPendingImages([]);
    setChallengedFact(null);
    setLoadedFact(null);
    setSessionNotebooks({});
    setSessionState({});
    setSessionStash({});
    setLiveContextBudget(null);
    setLiveGoalCompletion(null);
    setSessionId(crypto.randomUUID());
    setChatProjectId(null);
    setSearchWholeLibrary(false);
    setError(null);
    setView("workspace");
    setTimeout(() => questionInputRef.current?.focus(), 40);
  }, [setView]);

  const startProjectChat = useCallback(
    (projectId: string) => {
      handleNewChat();
      setSelectedPaperIds([]);
      setChatProjectId(projectId);
    },
    [handleNewChat]
  );

  /** A chat belongs to one project at most, so asking from elsewhere starts a new one. */
  const enterChatOf = (projectId: string | null) => {
    if (projectId === (chatProject?.project_id ?? null)) return;
    handleNewChat();
    setChatProjectId(projectId);
  };

  const handleSelectChat = useCallback(
    async (targetSessionId: string) => {
      if (loadingChatId === targetSessionId) return;
      abandonAnswer();
      setLoading(false);
      setError(null);
      setChallengedFact(null);
      setLoadedFact(null);
      setLoadingChatId(targetSessionId);
      try {
        const detail = await getChat(targetSessionId, accessToken);
        setSessionId(detail.session_id);
        const owner = projects.list?.find((p) => p.session_ids.includes(detail.session_id));
        setChatProjectId(owner?.project_id ?? null);
        setSearchWholeLibrary(false);
        if (owner) setSelectedPaperIds([]);
        const mappedMessages = detail.messages.map((m) => ({
          id: m.id,
          role: m.role,
          content: m.content,
          structuredAnswer: m.structured_answer ?? null,
          visuals: m.visuals ?? undefined,
          traceCount: m.trace_count ?? undefined,
          modelId: m.model_id ?? undefined,
          decisions: m.decisions ?? undefined,
        }));
        setMessages(mappedMessages);
        setSessionNotebooks(detail.notebooks ?? {});
        setSessionState(detail.session_state ?? {});
        setSessionStash(detail.stash ?? {});
        setLiveContextBudget(null);
        const lastWithGoal = [...mappedMessages]
          .reverse()
          .find((m) => Boolean(m.decisions?.goal_completion));
        setLiveGoalCompletion(lastWithGoal?.decisions?.goal_completion ?? null);
        setPendingImages([]);
        setView("workspace");
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load chat");
      } finally {
        setLoadingChatId(null);
      }
    },
    [accessToken, loadingChatId, setView, projects.list]
  );

  const handleDeleteChat = useCallback(
    async (targetSessionId: string) => {
      setError(null);
      try {
        await deleteChat(targetSessionId, accessToken);
        setChats((prev) => prev.filter((c) => c.session_id !== targetSessionId));
        setConfirmDeleteChatId((curr) => (curr === targetSessionId ? null : curr));
        if (sessionId === targetSessionId) {
          abandonAnswer();
          setMessages([]);
          setPendingImages([]);
          setSessionNotebooks({});
          setSessionState({});
          setSessionStash({});
          setLiveContextBudget(null);
          setLiveGoalCompletion(null);
          setSessionId(crypto.randomUUID());
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to delete chat");
      }
    },
    [accessToken, sessionId]
  );

  useEffect(() => {
    const unsubExpired = subscribeSessionExpired((reason) => {
      abandonAnswer();
      ingestionAbortRef.current?.abort();
      setAccessToken(null);
      setPapers([]);
      setChats([]);
      setSessionNotebooks({});
      setSessionState({});
      setSessionStash({});
      setSelectedPaperIds([]);
      setOpenProjectId(null);
      setChatProjectId(null);
      setViewingPaperId(null);
      setViewingPaperPage(undefined);
      setLoading(false);
      setError(reason);
    });
    const unsubRefreshed = subscribeTokenRefreshed((freshToken) => {
      setAccessToken(freshToken);
    });
    const unsubStorage = subscribeSessionStorageSync((syncedToken) => {
      if (!syncedToken && !hasValidRefreshSession()) {
        setAccessToken(null);
      } else if (syncedToken) {
        setAccessToken(syncedToken);
      }
    });
    return () => {
      unsubExpired();
      unsubRefreshed();
      unsubStorage();
    };
  }, []);

  useEffect(() => {
    if (!accessToken) return;
    return scheduleTokenExpiration(
      accessToken,
      () => {
        expireSession("Your session has expired. Please sign in again.");
      },
      undefined,
      (freshToken) => {
        setAccessToken(freshToken);
      }
    );
  }, [accessToken]);

  const workspaceHydratedRef = useRef<string | null>(null);
  const [authReady, setAuthReady] = useState(false);

  useEffect(() => {
    handleOAuthCallback()
      .then((token) => {
        const activeToken = token ?? getStoredAccessToken();
        setAccessToken(activeToken);
        setAuthReady(true);
        if (activeToken) setError(null);
      })
      .catch((err) => {
        setAuthReady(true);
        setError(err instanceof Error ? err.message : "Authentication callback failed");
      });
  }, []);

  useEffect(() => {
    if (!authReady) return;
    if (cognitoReady && !accessToken) {
      workspaceHydratedRef.current = null;
      return;
    }
    // Defer 400+ paper pagination and chat history fetches while a view does not need them.
    if ((view === "feed" || view === "my_papers") && !viewingPaperId) return;
    const tokenKey = accessToken
      ? `user:${getTokenSubject(accessToken) ?? "authenticated"}`
      : "__public__";
    if (workspaceHydratedRef.current === tokenKey) return;
    workspaceHydratedRef.current = tokenKey;
    void refreshPapers(accessToken);
    void refreshChats(accessToken);
  }, [authReady, accessToken, cognitoReady, view, viewingPaperId, refreshPapers, refreshChats]);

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

  function openPaperAtPage(paperId: string, initialPage?: number, initialQuote?: string) {
    setViewingPaperId(paperId);
    setViewingPaperPage(initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined);
    setViewingPaperQuote((initialQuote || "").trim());
  }

  function openPaperByIdOrTitle(
    paperId: string,
    paperTitle: string,
    initialPage?: number,
    initialQuote?: string
  ) {
    const cleanPage = initialPage && initialPage > 0 ? Math.floor(initialPage) : undefined;
    if (paperId && papers.some((p) => p.paper_id === paperId)) {
      openPaperAtPage(paperId, cleanPage, initialQuote);
      return;
    }
    const normalizedTitle = paperTitle.trim().replace(/\s+/g, " ").toLowerCase();
    const matched = normalizedTitle
      ? papers.find((p) => p.title.trim().replace(/\s+/g, " ").toLowerCase() === normalizedTitle)
      : undefined;
    if (matched) {
      openPaperAtPage(matched.paper_id, cleanPage, initialQuote);
    } else if (paperId) {
      openPaperAtPage(paperId, cleanPage, initialQuote);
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
    listIngestionJobs(accessToken, 20)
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

  const activeBatchJobCount = useMemo(
    () =>
      batchJobs.filter((j) => j.status === "queued" || j.status === "running").length,
    [batchJobs]
  );

  // Poll active batch/crawl jobs with one single listIngestionJobs request on a
  // non-overlapping timer (paused when tab is hidden) so large crawl queues
  // never fan out into N simultaneous BFF Lambda invocations.
  useEffect(() => {
    if (activeBatchJobCount === 0) return;
    const seenSavedCounts = new Map<string, number>();
    return startBatchJobPolling({
      activeJobCount: activeBatchJobCount,
      fetchJobs: (limit) => listIngestionJobs(accessToken, limit),
      onJobs: (fresh) => {
        let savedIncreased = false;
        for (const job of fresh) {
          const prevSaved = seenSavedCounts.get(job.job_id);
          if (prevSaved !== undefined && job.saved_count > prevSaved) {
            savedIncreased = true;
          }
          seenSavedCounts.set(job.job_id, job.saved_count);
        }
        setBatchJobs((prev) => mergePolledBatchJobs(prev, fresh).next);
        if (savedIncreased) {
          void refreshPapers(accessToken);
        }
      },
    });
  }, [activeBatchJobCount, accessToken, refreshPapers]);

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

  function handleCancelBatchJob(jobId: string) {
    void cancelIngestionJob(jobId, accessToken)
      .then((updated) => {
        setBatchJobs((prev) => prev.map((j) => (j.job_id === updated.job_id ? updated : j)));
      })
      .catch(() => {
        /* ignore transient cancel failure; next poll reconciles */
      });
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
      if (loading) {
        setError("You can attach images once the current answer is finished.");
        return;
      }
      void addChatImageFiles(imageFiles);
    }
  }

  function handleComposerKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      sendComposerMessage();
    }
  }

  function sendComposerMessage() {
    if (!loading) {
      void submitQuestion(prompt, pendingImages);
    } else if (prompt.trim()) {
      followUpQueue.add(prompt.trim());
      setPrompt("");
    }
  }

  function handleStopStreaming() {
    streamAbortRef.current?.abort();
  }

  async function submitQuestion(
    questionText: string,
    attachedImages: PendingChatImage[] = [],
    paperIdsOverride?: string[],
    metadata?: Record<string, unknown>,
    options?: { sessionIdOverride?: string; resetMessages?: boolean }
  ) {
    const trimmed = questionText.trim();
    if ((!trimmed && attachedImages.length === 0) || (loading && !options?.resetMessages)) return;

    const effectivePaperIds = paperIdsOverride ?? scopePaperIds;
    // Challenging a fact always happens in a chat of its own.
    const linkedProjectId = metadata?.challenge_mode ? null : (chatProject?.project_id ?? null);
    const linkedSessions = [...(chatProject?.session_ids ?? [])];
    const effectiveSessionId = options?.sessionIdOverride ?? sessionId;
    const effectiveMetadata: Record<string, unknown> | undefined =
      loadedFact && !metadata?.challenge_mode
        ? {
            ...(metadata ?? {}),
            loaded_fact: {
              fact_id: loadedFact.fact_id,
              claim_text: loadedFact.claim_text,
              paper_id: loadedFact.paper_id,
              paper_title: loadedFact.paper_title,
              study_design_label: loadedFact.study_design_label,
              sample_size: loadedFact.sample_size,
              key_caveat: loadedFact.key_caveat,
              evidence_quote: loadedFact.evidence_quote,
            },
          }
        : metadata;
    const displayText =
      trimmed ||
      `Analyze ${attachedImages.length} attached image${attachedImages.length > 1 ? "s" : ""}`;

    shouldAutoScrollRef.current = true;
    setError(null);
    setPrompt("");
    setPendingImages([]);
    if (options?.sessionIdOverride) {
      setSessionId(options.sessionIdOverride);
    }

    const userMsgId = crypto.randomUUID();
    const assistantMsgId = crypto.randomUUID();
    const nextPair: ChatMessage[] = [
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
          statusMessage: metadata?.challenge_mode
            ? "Searching library and external literature for counter-evidence..."
            : "Connecting to research agent...",
          thinkingText: "",
          tools: [],
          streaming: true,
        },
      },
    ];

    setMessages((prev) => (options?.resetMessages ? nextPair : [...prev, ...nextPair]));
    setLoading(true);

    const controller = new AbortController();
    streamAbortRef.current = controller;

    try {
      const data = await askPapersStream({
        prompt: trimmed,
        sessionId: effectiveSessionId,
        paperIds: effectivePaperIds,
        modelId: selectedModelId,
        deepMode,
        metadata: effectiveMetadata,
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
            followUpQueue.runStarted(ev.session_id);
            if (linkedProjectId && !linkedSessions.includes(ev.session_id)) {
              linkedSessions.push(ev.session_id);
              projects
                .addChat(linkedProjectId, ev.session_id)
                .catch(() => setError("This chat could not be added to the project."));
            }
          }
          if (ev.type === "follow_up") {
            followUpQueue.settle(ev.id);
            if (ev.status === "applied") {
              const followUp: ChatMessage = { id: ev.id, role: "user", content: ev.text };
              setMessages((prev) =>
                prev.flatMap((m) => (m.id === assistantMsgId ? [followUp, m] : [m]))
              );
            } else {
              setError(ev.reason || "Your follow-up message was blocked.");
            }
          }
          if (ev.type === "context_budget") {
            setLiveContextBudget(ev.context_budget);
          }
          if (ev.type === "goal_check") {
            setLiveGoalCompletion(ev.goal_completion);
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
            if (ev.decisions?.goal_completion) {
              setLiveGoalCompletion(ev.decisions.goal_completion);
            }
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
      if (data.decisions?.goal_completion) {
        setLiveGoalCompletion(data.decisions.goal_completion);
      }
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
      // Hand unsent follow-ups back to the composer instead of retrying after a stop or failure.
      if (streamAbortRef.current === controller) {
        const unsent = followUpQueue.takeAll();
        if (unsent) setPrompt((draft) => [unsent, draft].filter(Boolean).join("\n\n"));
      }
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
      // A newer question may already be running (e.g. challenging a fact mid-answer).
      if (streamAbortRef.current === controller) {
        followUpQueue.runEnded();
        streamAbortRef.current = null;
        setLoading(false);
      }
    }
  }

  // Follow-ups that arrived too late for the finished answer become the next question.
  useEffect(() => {
    if (!loading && queuedFollowUps.length > 0) {
      void submitQuestion(followUpQueue.takeAll());
    }
  });

  function handleAsk(event: FormEvent) {
    event.preventDefault();
    sendComposerMessage();
  }

  function handleLoadPapersIntoChat(paperIds: string[], projectId: string | null = null) {
    enterChatOf(projectId);
    const uniqueIds = Array.from(
      new Set(paperIds.map((id) => id.trim()).filter(Boolean))
    );
    setChallengedFact(null);
    setLoadedFact(null);
    setSelectedPaperIds(uniqueIds);
    setView("workspace");
    setTimeout(() => questionInputRef.current?.focus(), 60);
  }

  function handleLoadFactIntoChat(fact: FeedFactCard, projectId: string | null = null) {
    const authConfigured = cognitoReady || isDirectCognitoConfigured();
    if (authConfigured && !accessToken) {
      returnFactIdRef.current = fact.fact_id;
      setView("login");
      return;
    }
    const factPaperIds = Array.from(
      new Set([fact.paper_id, ...(fact.supporting_paper_ids ?? [])].map((id) => id.trim()).filter(Boolean))
    );
    enterChatOf(projectId);
    setChallengedFact(null);
    setLoadedFact(fact);
    setSelectedPaperIds(factPaperIds);
    setView("workspace");
    setTimeout(() => questionInputRef.current?.focus(), 60);
  }

  function handleChallengeFactInChat(fact: FeedFactCard) {
    const authConfigured = cognitoReady || isDirectCognitoConfigured();
    if (authConfigured && !accessToken) {
      returnFactIdRef.current = fact.fact_id;
      setView("login");
      return;
    }
    abandonAnswer();
    const freshSessionId = crypto.randomUUID();
    setSessionNotebooks({});
    setSessionState({});
    setSessionStash({});
    setLiveContextBudget(null);
    setLiveGoalCompletion(null);
    setSelectedPaperIds([]);
    setChatProjectId(null);
    setLoadedFact(null);
    setChallengedFact(fact);
    setView("workspace");

    const contextParts = [
      fact.paper_title ? `Source study: "${fact.paper_title}"` : "",
      fact.study_design_label ? `Study design: ${fact.study_design_label}` : "",
      fact.sample_size ? `Sample size: ${fact.sample_size}` : "",
      fact.key_caveat ? `Noted caveat: ${fact.key_caveat}` : "",
    ].filter(Boolean);

    const challengePrompt =
      `Challenge this research finding and actively search for counter-evidence, contradicting studies, failed replications, methodological critiques, and boundary conditions across both our paper library and external scholarly literature:\n\n` +
      `"${fact.claim_text}"` +
      (contextParts.length > 0 ? `\n\n(${contextParts.join(" · ")})` : "");

    void submitQuestion(
      challengePrompt,
      [],
      [],
      {
        challenge_mode: true,
        challenge_fact_id: fact.fact_id,
        search_mode: "academic",
      },
      { sessionIdOverride: freshSessionId, resetMessages: true }
    );
  }

  function handleAuthenticated(token: string) {
    setAccessToken(token);
    setError(null);
    const returnFactId = returnFactIdRef.current;
    returnFactIdRef.current = null;
    if (returnFactId) {
      openFactDetail(returnFactId);
    } else {
      setView("feed");
    }
    void refreshPapers(token);
    void refreshChats(token);
  }

  function resetLocalAuthState() {
    abandonAnswer();
    ingestionAbortRef.current?.abort();
    clearSession();
    setAccessToken(null);
    setIsAdmin(false);
    setCurrentUserId("");
    setPapers([]);
    setChats([]);
    setMessages([]);
    setChallengedFact(null);
    setLoadedFact(null);
    setSessionNotebooks({});
    setSessionState({});
    setSessionStash({});
    setSelectedPaperIds([]);
    setOpenProjectId(null);
    setChatProjectId(null);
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
  const isGuest = authAvailable && !accessToken && (authReady || !hasValidRefreshSession());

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
              id="tab-my-papers"
              type="button"
              className={view === "my_papers" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("my_papers")}
            >
              My papers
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
              Library
              {papers.length > 0 && <span className="tab-count-badge">{papers.length}</span>}
            </button>
          </div>

          {isAdmin && (
            <button
              id="btn-admin-console"
              type="button"
              className={
                view === "admin"
                  ? "lab-ops-trigger active topbar-desktop-nav"
                  : "lab-ops-trigger topbar-desktop-nav"
              }
              onClick={() => setView("admin")}
            >
              <span>Admin</span>
              {apiErrorCount > 0 && <span className="err-badge">{apiErrorCount}</span>}
            </button>
          )}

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
      ) : view === "admin" && isAdmin ? (
        <Suspense fallback={<div className="admin-loading">Loading admin console…</div>}>
          <AdminPanel
            accessToken={accessToken}
            cognitoReady={cognitoReady}
            currentUserId={currentUserId}
            apiErrorCount={apiErrorCount}
            initialSection={adminSection}
            onSectionChange={(sec) => setAdminSection(sec)}
            onOpenPaper={(pid) => openPaperAtPage(pid)}
          />
        </Suspense>
      ) : view === "fact" && activeFactId ? (
        <FactDetailPage
          factId={activeFactId}
          accessToken={accessToken}
          cognitoReady={cognitoReady}
          onBack={() => setView("feed")}
          onRequireAuth={() => {
            returnFactIdRef.current = activeFactId;
            setView("login");
          }}
          onOpenPaper={(pid, page, quote) => {
            if (isGuest) {
              returnFactIdRef.current = activeFactId;
              setView("login");
              return;
            }
            openPaperAtPage(pid, page, quote);
          }}
          onAskAgentAboutFact={handleLoadFactIntoChat}
          onChallengeFactInChat={handleChallengeFactInChat}
        />
      ) : view === "feed" || view === "admin" ? (
        <FeedPage
          accessToken={accessToken}
          cognitoReady={cognitoReady}
          onRequireAuth={() => setView("login")}
          onOpenFact={openFactDetail}
          onOpenPaper={(pid, page, quote) => {
            if (isGuest) {
              setView("login");
              return;
            }
            openPaperAtPage(pid, page, quote);
          }}
          onAskAgentAboutFact={handleLoadFactIntoChat}
          onChallengeFactInChat={handleChallengeFactInChat}
        />
      ) : view === "my_papers" ? (
        isGuest ? (
          <AuthGateCard
            section="my_papers"
            onSignIn={() => setView("login")}
            onRegister={() => setView("register")}
            onExploreFeed={() => setView("feed")}
          />
        ) : (
          <MyPapersPage
            isAdmin={isAdmin}
            accessToken={accessToken}
            projects={projects}
            projectId={openProjectId}
            onProjectChange={setOpenProjectId}
            uploadProjectRef={uploadProjectRef}
            libraryCount={papers.length}
            onAskProject={startProjectChat}
            onOpenChat={(id) => void handleSelectChat(id)}
            ingestionJob={ingestionJob}
            batchJobs={batchJobs}
            onDismissBatchJob={(jobId) =>
              setBatchJobs((prev) => prev.filter((j) => j.job_id !== jobId))
            }
            onCancelBatchJob={handleCancelBatchJob}
            linkUrl={linkUrl}
            fileInputRef={fileInputRef}
            onLinkUrlChange={setLinkUrl}
            onFileSelected={(file) => {
              uploadProjectRef.current = openProjectId;
              void handleFileUpload(file);
            }}
            onLinkSubmit={(event) => {
              uploadProjectRef.current = openProjectId;
              return handleLinkSubmit(event);
            }}
            onCancelIngestion={handleCancelIngestion}
            onRetryIngestion={handleRetryIngestion}
            onDismissIngestion={handleDismissIngestion}
            onReferencesStarted={(job) =>
              setBatchJobs((prev) => [job, ...prev.filter((j) => j.job_id !== job.job_id)])
            }
            onAskPaper={(pid) => handleLoadPapersIntoChat([pid], openProjectId)}
            onOpenPaper={openPaperAtPage}
            onAskAgentAboutFact={(fact) => handleLoadFactIntoChat(fact, openProjectId)}
            onChallengeFactInChat={handleChallengeFactInChat}
            onRequireAuth={() => setView("login")}
          />
        )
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
            isAdmin={isAdmin}
            ingestionJob={ingestionJob}
            batchJobs={batchJobs}
            onDismissBatchJob={(jobId) =>
              setBatchJobs((prev) => prev.filter((j) => j.job_id !== jobId))
            }
            onCancelBatchJob={handleCancelBatchJob}
            linkUrl={linkUrl}
            fileInputRef={fileInputRef}
            onLinkUrlChange={setLinkUrl}
            onFileSelected={(file) => {
              uploadProjectRef.current = null;
              void handleFileUpload(file);
            }}
            onLinkSubmit={(event) => {
              uploadProjectRef.current = null;
              return handleLinkSubmit(event);
            }}
            onCancelIngestion={handleCancelIngestion}
            onRetryIngestion={handleRetryIngestion}
            onDismissIngestion={handleDismissIngestion}
            onTogglePaperSelection={togglePaperSelection}
            onClearSelection={() => setSelectedPaperIds([])}
            onOpenPaper={(pid) => openPaperAtPage(pid)}
            onAskPapers={handleLoadPapersIntoChat}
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

            <div className="chat-list-stage">
              <div className="chat-list-backdrop" aria-hidden="true" />
              <div className="chat-list-glass" aria-hidden="true" />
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
                            {chatProjectName(chat.session_id)}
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
            {chatProject && (
              <div className="chat-project-bar">
                <span>
                  Project: <strong>{chatProject.name}</strong>
                </span>
                <div className="chat-project-actions">
                  {chatProject.paper_ids.length > 0 && selectedPaperIds.length === 0 && (
                    <div className="seg-group" role="group" aria-label="Papers to search">
                      {[false, true].map((whole) => (
                        <button
                          key={String(whole)}
                          type="button"
                          aria-pressed={searchWholeLibrary === whole}
                          className={searchWholeLibrary === whole ? "seg-btn active" : "seg-btn"}
                          onClick={() => setSearchWholeLibrary(whole)}
                        >
                          {whole ? "Whole library" : "This project"}
                        </button>
                      ))}
                    </div>
                  )}
                  <button
                    type="button"
                    className="btn secondary btn-sm"
                    onClick={() => {
                      setOpenProjectId(chatProject.project_id);
                      setView("my_papers");
                    }}
                  >
                    Open project
                  </button>
                  <button
                    type="button"
                    className="btn secondary btn-sm chat-project-new"
                    onClick={() => startProjectChat(chatProject.project_id)}
                  >
                    New project chat
                  </button>
                </div>
              </div>
            )}
            <div className="chat-scope">
              <div className="scope-left">
                <span className="scope-dot" aria-hidden="true" />
                <span>
                  Searching:{" "}
                  <strong>
                    {scopePaperIds.length === 0
                      ? `All papers (${papers.length})`
                      : `${scopePaperIds.length} ${
                          selectedPaperIds.length > 0 ? "selected" : "project"
                        } ${scopePaperIds.length === 1 ? "paper" : "papers"}`}
                  </strong>
                </span>
              </div>
              <div className="scope-right">
                {selectedPaperIds.length > 0 && (
                  <button
                    type="button"
                    className="text-toggle-btn"
                    onClick={() => {
                      setSelectedPaperIds([]);
                      setLoadedFact(null);
                    }}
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
                  title="Toggle Model Context, Goals, Notebook & Session State inspector"
                >
                  Context &amp; Goals
                  {modelContextGoals.budget ? (
                    <span className="tab-count-badge">
                      {Math.round(modelContextGoals.budget.utilization_pct)}%
                    </span>
                  ) : Object.keys(sessionNotebooks).length > 0 ? (
                    <span className="tab-count-badge">
                      {Object.keys(sessionNotebooks).length}
                    </span>
                  ) : null}
                </button>
              </div>
            </div>

            {challengedFact && (
              <div
                className="chat-challenged-fact-banner"
                role="region"
                aria-label="Challenged finding"
              >
                <div className="chat-challenged-fact-body">
                  <span className="chat-challenged-fact-kicker">
                    Challenging finding · Searching for counter-evidence
                  </span>
                  <p className="chat-challenged-fact-claim">“{challengedFact.claim_text}”</p>
                  {challengedFact.paper_title && (
                    <span className="chat-challenged-fact-source">
                      Source: {challengedFact.paper_title}
                    </span>
                  )}
                </div>
                <div className="chat-challenged-fact-actions">
                  <button
                    type="button"
                    className="btn secondary btn-sm"
                    onClick={() => openFactDetail(challengedFact.fact_id)}
                  >
                    View finding
                  </button>
                  <button
                    type="button"
                    className="icon-btn"
                    aria-label="Dismiss challenged finding banner"
                    onClick={() => setChallengedFact(null)}
                  >
                    ×
                  </button>
                </div>
              </div>
            )}

            {!challengedFact && (loadedFact || selectedPaperIds.length > 0) && (
              <div
                className="chat-loaded-context-banner"
                role="status"
                aria-label="Loaded chat context"
              >
                {loadedFact ? (
                  <>
                    <div className="chat-loaded-context-body">
                      <span className="chat-loaded-context-kicker">
                        Loaded finding into context
                      </span>
                      <p className="chat-loaded-context-title">“{loadedFact.claim_text}”</p>
                      {loadedFact.paper_title && (
                        <span className="chat-loaded-context-sub">
                          Paper loaded: {loadedFact.paper_title} · Ask anything below
                        </span>
                      )}
                    </div>
                    <div className="chat-loaded-context-actions">
                      <button
                        type="button"
                        className="btn secondary btn-sm"
                        onClick={() => openFactDetail(loadedFact.fact_id)}
                      >
                        View finding
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label="Remove loaded finding from context"
                        onClick={() => {
                          setLoadedFact(null);
                          setSelectedPaperIds([]);
                        }}
                      >
                        ×
                      </button>
                    </div>
                  </>
                ) : selectedPaperIds.length === 1 ? (
                  (() => {
                    const pid = selectedPaperIds[0];
                    const paperObj = papers.find((p) => p.paper_id === pid);
                    const paperTitle = paperObj?.title || pid;
                    return (
                      <>
                        <div className="chat-loaded-context-body">
                          <span className="chat-loaded-context-kicker">
                            Loaded paper into context
                          </span>
                          <p className="chat-loaded-context-title">“{paperTitle}”</p>
                          <span className="chat-loaded-context-sub">
                            Ask anything about this paper below
                          </span>
                        </div>
                        <div className="chat-loaded-context-actions">
                          <button
                            type="button"
                            className="btn secondary btn-sm"
                            onClick={() => openPaperAtPage(pid)}
                          >
                            Open paper
                          </button>
                          <button
                            type="button"
                            className="icon-btn"
                            aria-label="Remove loaded paper from context"
                            onClick={() => setSelectedPaperIds([])}
                          >
                            ×
                          </button>
                        </div>
                      </>
                    );
                  })()
                ) : (
                  <>
                    <div className="chat-loaded-context-body">
                      <span className="chat-loaded-context-kicker">
                        Loaded {selectedPaperIds.length} papers into context
                      </span>
                      <div className="chat-loaded-paper-chips">
                        {selectedPaperIds.map((pid) => {
                          const paperTitle =
                            papers.find((p) => p.paper_id === pid)?.title || pid;
                          return (
                            <span key={pid} className="chat-loaded-paper-chip">
                              <span className="chat-loaded-paper-chip-label">{paperTitle}</span>
                              <button
                                type="button"
                                className="chat-loaded-paper-chip-remove"
                                aria-label={`Remove ${paperTitle} from context`}
                                onClick={() =>
                                  setSelectedPaperIds((prev) => prev.filter((id) => id !== pid))
                                }
                              >
                                ×
                              </button>
                            </span>
                          );
                        })}
                      </div>
                    </div>
                    <div className="chat-loaded-context-actions">
                      <button
                        type="button"
                        className="btn secondary btn-sm"
                        onClick={() => setSelectedPaperIds([])}
                      >
                        Clear all
                      </button>
                    </div>
                  </>
                )}
              </div>
            )}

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
                        <span className="editorial-kicker">Research Assistant</span>
                        <h2 className="editorial-hero-title">
                          {chatProject
                            ? `Ask a question about ${chatProject.name}.`
                            : "Ask a question about your papers."}
                        </h2>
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
                              {papers.length} {papers.length === 1 ? "paper" : "papers"}
                            </span>
                          </span>
                        </span>
                        <span className="editorial-glass-arrow" aria-hidden="true">
                          →
                        </span>
                      </button>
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

                  const verify = msg.decisions?.claim_verification;
                  const verifyTone =
                    verify && verify.unsupported_count > 0
                      ? "bad"
                      : verify && verify.uncertain_count > 0
                        ? "warn"
                        : "ok";
                  const generatedFallbackVisuals = (msg.visuals ?? []).filter(
                    (v) => v.kind === "generated_plot" || v.kind === "generated_image"
                  );

                  return (
                    <div key={msg.id} className="msg-row assistant">
                      <div className="assistant-stack">
                        {msg.activity && <AgentActivityFeed activity={msg.activity} />}

                        {verify && verify.total_claims > 0 && (
                          <div className="decision-strip">
                            <span
                              className={`verify-pill ${verifyTone}`}
                              title={`Verified against ${verify.paper_ids.length} raw paper(s) by ${verify.model_id} in ${verify.latency_ms} ms`}
                            >
                              {verify.supported_count}/{verify.total_claims} claims verified (
                              {Math.round(verify.avg_support_probability * 100)}%)
                            </span>
                          </div>
                        )}

                        {msg.structuredAnswer ? (
                          <AnswerView
                            answer={msg.structuredAnswer}
                            visuals={msg.visuals}
                            accessToken={accessToken}
                            traceCount={msg.traceCount}
                            modelId={msg.modelId}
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
                                <span className="muted-sm">{msg.traceCount} steps</span>
                              )}
                            </div>
                            <MarkdownText
                              content={msg.content}
                              className="bubble-text"
                              visuals={msg.visuals}
                              accessToken={accessToken}
                              onOpenPaper={openPaperByIdOrTitle}
                            />
                            {generatedFallbackVisuals.length > 0 && (
                              <VisualGallery
                                visuals={generatedFallbackVisuals}
                                accessToken={accessToken}
                                onOpenPaper={openPaperByIdOrTitle}
                              />
                            )}
                          </div>
                        ) : null}

                        {!msg.activity?.streaming && (
                          <SuggestedActionsBar
                            decision={msg.decisions?.answer_sufficiency}
                            disabled={loading}
                            onSelectAction={(action: SuggestedAction) => {
                              void submitQuestion(action.prompt, [], undefined, {
                                search_mode: action.search_mode,
                              });
                            }}
                          />
                        )}

                        {verify && verify.claims.length > 0 && (
                          <details className="verification-panel">
                            <summary>
                              Claim verification ({verify.supported_count}/
                              {verify.total_claims} supported)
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

            <ModelContextGoalsStrip
              data={modelContextGoals}
              streaming={loading}
              onInspectDetails={() => setSideWindowOpen(true)}
            />

            <div className="composer-wrap">
              <div className="composer-model-bar" aria-label="Main model and mode selection">
                <div className="composer-model-group">
                  <label htmlFor="select-main-model" className="composer-model-label">
                    Model
                  </label>
                  <select
                    id="select-main-model"
                    className="composer-model-select"
                    value={selectedModelId}
                    disabled={loading}
                    aria-label="Choose model"
                    onChange={(e) => setSelectedModelId(e.target.value)}
                  >
                    {AVAILABLE_MAIN_MODELS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label} ({opt.provider === "openrouter" ? "OpenRouter" : "Gemini"})
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  id="btn-deep-mode-toggle"
                  type="button"
                  role="switch"
                  aria-checked={deepMode}
                  disabled={loading}
                  className={
                    deepMode ? "composer-deep-toggle active" : "composer-deep-toggle"
                  }
                  title="Deep / Long-Running Mode: up to 80 turns, live context budget + compaction, and post-turn Decision Model verification of open goal tasks"
                  onClick={toggleDeepMode}
                >
                  <span className="composer-deep-dot" aria-hidden="true" />
                  <span>Deep Mode</span>
                  <span className="composer-deep-meta">
                    {deepMode ? "ON · 80 turns" : "OFF"}
                  </span>
                </button>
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

              {queuedFollowUps.length > 0 && <QueuedFollowUps items={queuedFollowUps} />}

              <form className="composer" onSubmit={handleAsk}>
                <label
                  className={`btn secondary attach-btn${
                    loading || pendingImages.length >= MAX_CHAT_IMAGES ? " disabled" : ""
                  }`}
                  title="Attach PNG/JPEG image (up to 4)"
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
                  placeholder={
                    loading
                      ? "Add a message while the agent works..."
                      : loadedFact
                      ? "Ask anything about this loaded finding..."
                      : selectedPaperIds.length === 1
                        ? (() => {
                            const title = papers.find(
                              (p) => p.paper_id === selectedPaperIds[0]
                            )?.title;
                            return title
                              ? `Ask anything about "${title.length > 48 ? `${title.slice(0, 47).trimEnd()}…` : title}"...`
                              : "Ask anything about this loaded paper...";
                          })()
                        : selectedPaperIds.length > 1
                          ? `Ask anything about the ${selectedPaperIds.length} loaded papers...`
                          : chatProject
                            ? `Ask about ${chatProject.name}...`
                            : "Ask a question about your papers..."
                  }
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  onKeyDown={handleComposerKeyDown}
                  onPaste={handleComposerPaste}
                  aria-label="Ask a question about your papers"
                />

                {loading && (
                  <button
                    id="btn-stop"
                    type="button"
                    className="btn secondary"
                    onClick={handleStopStreaming}
                  >
                    Stop
                  </button>
                )}
                {(!loading || prompt.trim()) && (
                  <button
                    id="btn-ask"
                    type="submit"
                    className="btn primary ask-btn"
                    disabled={!prompt.trim() && pendingImages.length === 0}
                  >
                    {loading ? "Send" : "Ask"}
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
                contextGoals={modelContextGoals}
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
              { id: "my_papers", label: "My papers" },
              { id: "workspace", label: "Chat" },
              { id: "papers", label: "Library", count: papers.length },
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

          {isAdmin && (
            <>
              <span className="mobile-drawer-kicker mobile-drawer-kicker-ops">Admin Console</span>
              {(
                [
                  { id: "agent_loops", label: "Agent Loops" },
                  { id: "observability", label: "Observability", errors: apiErrorCount },
                  { id: "rag_evals", label: "RAG Evals" },
                  { id: "architecture", label: "Architecture" },
                  { id: "queues", label: "Message Queues" },
                  { id: "users", label: "Users & Access" },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={
                    view === "admin" && adminSection === item.id
                      ? "mobile-drawer-link active"
                      : "mobile-drawer-link"
                  }
                  onClick={() => {
                    setAdminSection(item.id);
                    setView("admin");
                    setMobileDrawerOpen(false);
                  }}
                >
                  <span>{item.label}</span>
                  {"errors" in item && item.errors > 0 && (
                    <span className="err-badge">{item.errors}</span>
                  )}
                </button>
              ))}
            </>
          )}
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
            <div className="chat-list-stage">
              <div className="chat-list-backdrop" aria-hidden="true" />
              <div className="chat-list-glass" aria-hidden="true" />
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
                            {chatProjectName(chat.session_id)}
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
          className={view === "my_papers" ? "mobile-bottom-btn active" : "mobile-bottom-btn"}
          onClick={() => setView("my_papers")}
        >
          <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
            <path
              d="M5 3.5H12L15.5 7V16.5H5V3.5ZM10.2 8.5V13.5M7.7 11H12.7"
              stroke="currentColor"
              strokeWidth="1.4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
          <span>My papers</span>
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
          <span>Library</span>
        </button>
        {isAdmin && (
          <button
            type="button"
            className={view === "admin" ? "mobile-bottom-btn active" : "mobile-bottom-btn"}
            onClick={() => setView("admin")}
          >
            <svg viewBox="0 0 20 20" width="18" height="18" fill="none" aria-hidden="true">
              <circle cx="5" cy="10" r="1.4" fill="currentColor" />
              <circle cx="10" cy="10" r="1.4" fill="currentColor" />
              <circle cx="15" cy="10" r="1.4" fill="currentColor" />
            </svg>
            <span>Admin</span>
            {apiErrorCount > 0 && <span className="mobile-bottom-dot" aria-hidden="true" />}
          </button>
        )}
      </nav>

      {viewingPaperId && (
        <PaperViewer
          isAdmin={isAdmin}
          paperId={viewingPaperId}
          initialPaper={viewingPaper}
          accessToken={accessToken}
          initialSearchQuery=""
          initialPage={viewingPaperPage}
          initialQuote={viewingPaperQuote}
          onClose={() => {
            setViewingPaperId(null);
            setViewingPaperPage(undefined);
            setViewingPaperQuote("");
          }}
          onAskAboutPaper={(pid) => {
            setViewingPaperId(null);
            setViewingPaperPage(undefined);
            setViewingPaperQuote("");
            handleLoadPapersIntoChat([pid]);
          }}
          onOpenFact={(factId) => {
            setViewingPaperId(null);
            setViewingPaperPage(undefined);
            setViewingPaperQuote("");
            openFactDetail(factId);
          }}
          onAskFact={(fact) => {
            setViewingPaperId(null);
            setViewingPaperPage(undefined);
            setViewingPaperQuote("");
            handleLoadFactIntoChat(fact);
          }}
          onChallengeFact={(fact) => {
            setViewingPaperId(null);
            setViewingPaperPage(undefined);
            setViewingPaperQuote("");
            handleChallengeFactInChat(fact);
          }}
        />
      )}
    </div>
  );
}

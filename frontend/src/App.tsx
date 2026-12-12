import { ClipboardEvent, FormEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AgentActivityFeed, AgentActivityState } from "./components/AgentActivityFeed";
import { AnswerView } from "./components/AnswerView";
import {
  IngestionJobState,
  IngestionPanel,
  applyIngestionStreamEvent,
  createInitialIngestionJob,
} from "./components/IngestionPanel";
import { ObservabilityDashboard } from "./components/ObservabilityDashboard";
import { PaperViewer } from "./components/PaperViewer";
import { RagEvalsPage } from "./components/RagEvalsPage";
import { VisualGallery } from "./components/VisualGallery";
import {
  AgentStreamEvent,
  ChatImageAttachment,
  InvocationDecisions,
  PaperMetadata,
  PaperSearchHit,
  StructuredAnswer,
  VisualEvidence,
  addPaperLinkStream,
  askPapersStream,
  deletePaper,
  getApiCallLogs,
  listPapers,
  searchPapers,
  subscribeApiCallLogs,
  uploadPaperStream,
} from "./lib/api";
import {
  expireSession,
  getStoredAccessToken,
  handleOAuthCallback,
  isCognitoConfigured,
  scheduleTokenExpiration,
  startCognitoLogin,
  startCognitoLogout,
  startCognitoSignup,
  subscribeSessionExpired,
} from "./lib/auth";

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

function matchesPaperLocally(paper: PaperMetadata, query: string): boolean {
  const cleaned = query.trim().toLowerCase();
  if (!cleaned) return true;
  const terms = cleaned.split(/\s+/).filter(Boolean);
  const haystack = [
    paper.title,
    paper.source_ref,
    paper.analysis?.summary ?? "",
    paper.analysis?.study_type ?? "",
    paper.analysis?.sample_size ?? "",
    paper.analysis?.main_approach ?? "",
    ...(paper.analysis?.authors ?? []),
    ...(paper.analysis?.topics ?? []),
    ...(paper.analysis?.key_findings ?? []),
    ...(paper.analysis?.limitations ?? []),
  ]
    .join("\n")
    .toLowerCase();
  return terms.every((t) => haystack.includes(t));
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

type AppView = "workspace" | "rag_evals" | "observability";

function resolveViewFromLocation(): AppView {
  const path = window.location.pathname.replace(/\/+$/, "").toLowerCase();
  const hash = window.location.hash.replace(/^#\/?/, "").toLowerCase();
  const queryPage = new URLSearchParams(window.location.search).get("page")?.toLowerCase() ?? "";
  if (path === "/rag_evals" || hash === "rag_evals" || queryPage === "rag_evals") {
    return "rag_evals";
  }
  if (path === "/observability" || hash === "observability" || queryPage === "observability") {
    return "observability";
  }
  return "workspace";
}

export function App() {
  const [view, setViewState] = useState<AppView>(() => resolveViewFromLocation());
  const setView = useCallback((next: AppView) => {
    setViewState(next);
    const targetHash = next === "workspace" ? "" : `#/${next}`;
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
  const [paperSearch, setPaperSearch] = useState("");
  const [serverSearchHits, setServerSearchHits] = useState<PaperSearchHit[] | null>(null);
  const [searchingPapers, setSearchingPapers] = useState(false);

  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [expandedPaperId, setExpandedPaperId] = useState<string | null>(null);
  const [viewingPaperId, setViewingPaperId] = useState<string | null>(null);

  const [linkUrl, setLinkUrl] = useState("");
  const [ingestionJob, setIngestionJob] = useState<IngestionJobState | null>(null);
  const ingesting = ingestionJob?.status === "running";

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [prompt, setPrompt] = useState("");
  const [pendingImages, setPendingImages] = useState<PendingChatImage[]>([]);
  const [sessionId, setSessionId] = useState<string>(() => crypto.randomUUID());
  const [accessToken, setAccessToken] = useState<string | null>(() => getStoredAccessToken());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const chatImageInputRef = useRef<HTMLInputElement | null>(null);
  const questionInputRef = useRef<HTMLInputElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const ingestionAbortRef = useRef<AbortController | null>(null);
  const ingestionPreviewUrlRef = useRef<string | null>(null);
  const cognitoReady = isCognitoConfigured();

  useEffect(() => {
    return subscribeApiCallLogs(() => {
      setApiErrorCount(getApiCallLogs().filter((l) => !l.ok).length);
    });
  }, []);

  useEffect(() => {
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

  useEffect(() => {
    return subscribeSessionExpired((reason) => {
      streamAbortRef.current?.abort();
      ingestionAbortRef.current?.abort();
      setAccessToken(null);
      setPapers([]);
      setSelectedPaperIds([]);
      setServerSearchHits(null);
      setViewingPaperId(null);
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
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Authentication callback failed");
      });
  }, [cognitoReady, refreshPapers]);

  // Debounced server-side full-text paper search (supplements instant client-side filtering)
  useEffect(() => {
    const q = paperSearch.trim();
    if (!q) {
      setServerSearchHits(null);
      setSearchingPapers(false);
      return;
    }
    if (cognitoReady && !accessToken) return;

    let cancelled = false;
    setSearchingPapers(true);
    const timer = window.setTimeout(() => {
      searchPapers(q, accessToken)
        .then((hits) => {
          if (!cancelled) setServerSearchHits(hits);
        })
        .catch(() => {
          if (!cancelled) setServerSearchHits(null);
        })
        .finally(() => {
          if (!cancelled) setSearchingPapers(false);
        });
    }, 220);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [paperSearch, accessToken, cognitoReady]);

  const displayedPapers = useMemo(() => {
    const q = paperSearch.trim();
    if (!q) {
      return papers.map((paper) => ({ paper, matchField: "", snippet: "" }));
    }
    if (serverSearchHits !== null) {
      return serverSearchHits.map((hit) => ({
        paper: hit.paper,
        matchField: hit.match_field,
        snippet: hit.snippet,
      }));
    }
    return papers
      .filter((p) => matchesPaperLocally(p, q))
      .map((paper) => ({ paper, matchField: "", snippet: "" }));
  }, [papers, paperSearch, serverSearchHits]);

  const viewingPaper = useMemo(
    () => papers.find((p) => p.paper_id === viewingPaperId) ?? null,
    [papers, viewingPaperId]
  );

  function openPaperByIdOrTitle(paperId: string, paperTitle: string) {
    if (paperId && papers.some((p) => p.paper_id === paperId)) {
      setViewingPaperId(paperId);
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
      setViewingPaperId(matched.paper_id);
    } else if (paperId) {
      setViewingPaperId(paperId);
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
            setExpandedPaperId(saved.paper_id);
          }
        },
      });
      if (outcome.status === "ingested" && outcome.paper) {
        const primary = outcome.paper;
        setPapers((prev) => [primary, ...prev.filter((p) => p.paper_id !== primary.paper_id)]);
        setExpandedPaperId(primary.paper_id);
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
            setExpandedPaperId(saved.paper_id);
          }
        },
      });
      if (outcome.status === "ingested" && outcome.paper) {
        setLinkUrl("");
        const primary = outcome.paper;
        setPapers((prev) => [primary, ...prev.filter((p) => p.paper_id !== primary.paper_id)]);
        setExpandedPaperId(primary.paper_id);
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

  function handleComposerPaste(event: ClipboardEvent<HTMLInputElement>) {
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

  function handleStopStreaming() {
    streamAbortRef.current?.abort();
  }

  async function submitQuestion(questionText: string, attachedImages: PendingChatImage[] = []) {
    const trimmed = questionText.trim();
    if ((!trimmed && attachedImages.length === 0) || loading) return;

    const displayText =
      trimmed ||
      `Analyze ${attachedImages.length} attached image${attachedImages.length > 1 ? "s" : ""}`;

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
        paperIds: selectedPaperIds,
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
          if (ev.type === "done" && ev.session_id) {
            setSessionId(ev.session_id);
          }
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantMsgId ? applyStreamEventToMessage(m, ev) : m))
          );
        },
      });
      setSessionId(data.session_id);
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

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand-block">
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
            <p className="subtitle">
              Plain-English explanations backed by your research library · Causal &amp; study-rigor
              ratings
            </p>
          </div>
        </div>
        <div className="topbar-actions">
          <div className="seg-group" role="tablist" aria-label="View">
            <button
              id="tab-workspace"
              type="button"
              className={view === "workspace" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("workspace")}
            >
              Workspace
            </button>
            <button
              id="tab-rag-evals"
              type="button"
              className={view === "rag_evals" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("rag_evals")}
            >
              rag_evals
            </button>
            <button
              id="tab-observability"
              type="button"
              className={view === "observability" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("observability")}
            >
              Observability
              {apiErrorCount > 0 && <span className="err-badge">{apiErrorCount}</span>}
            </button>
          </div>

          {cognitoReady &&
            (accessToken ? (
              <button type="button" className="btn secondary" onClick={startCognitoLogout}>
                Sign out
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="btn secondary"
                  onClick={() => void startCognitoSignup()}
                >
                  Sign up
                </button>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => void startCognitoLogin()}
                >
                  Sign in
                </button>
              </>
            ))}

          {view === "workspace" && (
            <button
              id="btn-new-chat"
              type="button"
              className="btn secondary"
              onClick={() => {
                streamAbortRef.current?.abort();
                setMessages([]);
                setPendingImages([]);
                setSessionId(crypto.randomUUID());
                setError(null);
              }}
            >
              New Chat
            </button>
          )}
        </div>
      </header>

      {error && view === "workspace" && (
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

      {view === "observability" ? (
        <ObservabilityDashboard accessToken={accessToken} cognitoReady={cognitoReady} />
      ) : view === "rag_evals" ? (
        <RagEvalsPage
          accessToken={accessToken}
          cognitoReady={cognitoReady}
          onOpenPaper={(pid) => setViewingPaperId(pid)}
        />
      ) : (
        <main className="workspace">
          <aside className="sidebar" aria-label="Paper Knowledge Base">
            <div className="sidebar-head">
              <h2>Knowledge Base</h2>
              <span className="count-pill">
                {paperSearch.trim()
                  ? `${displayedPapers.length} / ${papers.length}`
                  : papers.length}
              </span>
            </div>

            {/* Paper Text Search */}
            <div className="paper-search-box">
              <svg
                className="paper-search-icon"
                viewBox="0 0 18 18"
                width="14"
                height="14"
                fill="none"
                aria-hidden="true"
              >
                <circle cx="8" cy="8" r="5.5" stroke="currentColor" strokeWidth="1.6" />
                <path
                  d="M12.2 12.2L15.5 15.5"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
              </svg>
              <input
                id="input-paper-search"
                type="text"
                placeholder="Search title, topic, or text..."
                value={paperSearch}
                onChange={(e) => setPaperSearch(e.target.value)}
                aria-label="Search papers"
              />
              {paperSearch && (
                <button
                  type="button"
                  className="search-clear-btn"
                  onClick={() => setPaperSearch("")}
                  aria-label="Clear search"
                >
                  ×
                </button>
              )}
            </div>

            <IngestionPanel
              job={ingestionJob}
              linkUrl={linkUrl}
              onLinkUrlChange={setLinkUrl}
              fileInputRef={fileInputRef}
              onFileSelected={(file) => void handleFileUpload(file)}
              onLinkSubmit={handleLinkSubmit}
              onCancel={handleCancelIngestion}
              onRetry={handleRetryIngestion}
              onDismiss={handleDismissIngestion}
              onOpenPaper={(pid) => setViewingPaperId(pid)}
              onAskPaper={(pid) => {
                setSelectedPaperIds([pid]);
                setTimeout(() => questionInputRef.current?.focus(), 60);
              }}
            />

            <div className="paper-list">
              {papers.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">
                    No papers in your knowledge base yet. Upload a PDF, screenshot of paper links,
                    or paste a research paper URL above.
                  </p>
                </div>
              ) : displayedPapers.length === 0 ? (
                <div className="sidebar-empty">
                  <p className="muted">
                    {searchingPapers
                      ? "Searching paper library..."
                      : `No papers match "${paperSearch.trim()}".`}
                  </p>
                  {!searchingPapers && (
                    <button
                      type="button"
                      className="text-toggle-btn"
                      onClick={() => setPaperSearch("")}
                    >
                      Clear search
                    </button>
                  )}
                </div>
              ) : (
                displayedPapers.map(({ paper, matchField, snippet }) => {
                  const isSelected = selectedPaperIds.includes(paper.paper_id);
                  const isExpanded = expandedPaperId === paper.paper_id;
                  return (
                    <div
                      key={paper.paper_id}
                      className={isSelected ? "paper-card selected" : "paper-card"}
                    >
                      <div className="paper-card-head">
                        <input
                          type="checkbox"
                          checked={isSelected}
                          onChange={() => togglePaperSelection(paper.paper_id)}
                          title="Scope questions to this paper"
                          aria-label={`Scope questions to ${paper.title}`}
                        />
                        <button
                          type="button"
                          className="paper-title-btn"
                          onClick={() =>
                            setExpandedPaperId(isExpanded ? null : paper.paper_id)
                          }
                        >
                          {paper.title}
                        </button>
                        <button
                          type="button"
                          className="icon-btn"
                          onClick={() => void handleDeletePaper(paper.paper_id)}
                          title="Delete paper"
                          aria-label={`Delete ${paper.title}`}
                        >
                          ×
                        </button>
                      </div>
                      <div className="paper-meta-row">
                        <div className="paper-meta">
                          <span>{paper.page_count} pages</span>
                          <span className={`pill ${paper.status}`}>{paper.status}</span>
                          {paper.analysis?.study_type && (
                            <span className="study-type-chip">{paper.analysis.study_type}</span>
                          )}
                        </div>
                        <button
                          type="button"
                          className="paper-open-btn"
                          onClick={() => setViewingPaperId(paper.paper_id)}
                          title="Open actual paper document"
                        >
                          <svg
                            viewBox="0 0 16 16"
                            width="12"
                            height="12"
                            fill="none"
                            aria-hidden="true"
                          >
                            <path
                              d="M3 2.5H9.5L13 6V13.5H3V2.5Z"
                              stroke="currentColor"
                              strokeWidth="1.4"
                              strokeLinejoin="round"
                            />
                            <path d="M9 2.5V6.5H13" stroke="currentColor" strokeWidth="1.4" />
                          </svg>
                          Open Paper
                        </button>
                      </div>

                      {snippet && (
                        <div className="search-snippet">
                          <span className="snippet-field">{matchField.replace("_", " ")}:</span>{" "}
                          {snippet}
                        </div>
                      )}

                      {isExpanded && paper.analysis && (
                        <div className="paper-details">
                          {paper.analysis.summary && <p>{paper.analysis.summary}</p>}
                          {paper.analysis.sample_size && (
                            <div className="paper-detail-kv">
                              <strong>Sample:</strong> {paper.analysis.sample_size}
                            </div>
                          )}
                          {paper.analysis.main_approach && (
                            <div className="paper-detail-kv">
                              <strong>Approach:</strong> {paper.analysis.main_approach}
                            </div>
                          )}
                          {paper.analysis.key_findings.length > 0 && (
                            <div className="paper-detail-block">
                              <strong>Key findings</strong>
                              <ul>
                                {paper.analysis.key_findings.map((finding, idx) => (
                                  <li key={idx}>{finding}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {paper.analysis.limitations && paper.analysis.limitations.length > 0 && (
                            <div className="paper-detail-block limitations">
                              <strong>Limitations</strong>
                              <ul>
                                {paper.analysis.limitations.map((lim, idx) => (
                                  <li key={idx}>{lim}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {paper.analysis.topics.length > 0 && (
                            <div className="topics">
                              {paper.analysis.topics.map((topic) => (
                                <span key={topic} className="topic-tag">
                                  {topic}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  );
                })
              )}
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
              {selectedPaperIds.length > 0 && (
                <button
                  type="button"
                  className="text-toggle-btn"
                  onClick={() => setSelectedPaperIds([])}
                >
                  Clear selection
                </button>
              )}
            </div>

            <div className="messages">
              {messages.length === 0 ? (
                <div className="welcome-state">
                  <div className="welcome-kicker">Plain-English Science Reader</div>
                  <h2 className="welcome-title">
                    Ask any question. Get a clear answer — and see how solid the science really is.
                  </h2>
                  <p className="welcome-copy">
                    Every answer is written in simple everyday English with zero assumed background
                    knowledge, streamed live as the agent thinks and reads your papers, and paired
                    with visual study-quality cards rating causation vs. correlation, participant
                    count, approach, findings, and limitations.
                  </p>

                  <div className="welcome-pillars">
                    <div className="pillar-item">
                      <strong>Simple English First</strong>
                      <span>Step-by-step walkthroughs, analogies, and plain-English glossary.</span>
                    </div>
                    <div className="pillar-item">
                      <strong>Causal vs. Correlational</strong>
                      <span>Clear badges showing whether studies prove cause or only a link.</span>
                    </div>
                    <div className="pillar-item">
                      <strong>Search &amp; Read Originals</strong>
                      <span>Search your library by text and open the actual paper document.</span>
                    </div>
                  </div>

                  {papers.length > 0 ? (
                    <div className="starter-prompts">
                      <span className="starter-label">Try asking about your library:</span>
                      <div className="followup-chips">
                        {STARTER_PROMPTS.map((starter) => (
                          <button
                            key={starter}
                            type="button"
                            className="followup-chip"
                            disabled={loading}
                            onClick={() => void submitQuestion(starter)}
                          >
                            <span>{starter}</span>
                            <svg
                              viewBox="0 0 16 16"
                              width="13"
                              height="13"
                              fill="none"
                              aria-hidden="true"
                            >
                              <path
                                d="M3.5 8H12.5M9 4.5L12.5 8L9 11.5"
                                stroke="currentColor"
                                strokeWidth="1.5"
                                strokeLinecap="round"
                                strokeLinejoin="round"
                              />
                            </svg>
                          </button>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <p className="welcome-hint">
                      Start by uploading a PDF or screenshot on the left, pasting a paper link, or
                      pasting an image right into chat below.
                    </p>
                  )}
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
                                title={`Gemini Decision 1 route (${Math.round(routing.route_confidence * 100)}% conf, ${routing.latency_ms} ms)`}
                              >
                                {routing.route.replace(/_/g, " ")} · thinking:{" "}
                                {routing.thinking_level}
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
                            <p className="bubble-text">{msg.content}</p>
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

                <input
                  id="input-question"
                  ref={questionInputRef}
                  type="text"
                  placeholder="Ask a knowledge question or paste a screenshot..."
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  onPaste={handleComposerPaste}
                  disabled={loading}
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
        </main>
      )}

      {viewingPaperId && (
        <PaperViewer
          paperId={viewingPaperId}
          initialPaper={viewingPaper}
          accessToken={accessToken}
          initialSearchQuery={paperSearch}
          onClose={() => setViewingPaperId(null)}
          onAskAboutPaper={(pid) => {
            setSelectedPaperIds([pid]);
            setTimeout(() => questionInputRef.current?.focus(), 60);
          }}
        />
      )}
    </div>
  );
}

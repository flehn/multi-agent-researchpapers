import { FormEvent, useCallback, useEffect, useRef, useState } from "react";
import { ObservabilityDashboard } from "./components/ObservabilityDashboard";
import {
  InvocationDecisions,
  PaperMetadata,
  addPaperLink,
  askPapers,
  deletePaper,
  getApiCallLogs,
  listPapers,
  subscribeApiCallLogs,
  uploadPaper,
} from "./lib/api";
import {
  getStoredAccessToken,
  handleOAuthCallback,
  isCognitoConfigured,
  startCognitoLogin,
  startCognitoLogout,
  startCognitoSignup,
} from "./lib/auth";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  traceCount?: number;
  decisions?: InvocationDecisions;
}

export function App() {
  const [view, setView] = useState<"workspace" | "observability">("workspace");
  const [apiErrorCount, setApiErrorCount] = useState<number>(
    () => getApiCallLogs().filter((l) => !l.ok).length
  );

  const [papers, setPapers] = useState<PaperMetadata[]>([]);
  const [selectedPaperIds, setSelectedPaperIds] = useState<string[]>([]);
  const [expandedPaperId, setExpandedPaperId] = useState<string | null>(null);

  const [linkUrl, setLinkUrl] = useState("");
  const [ingesting, setIngesting] = useState(false);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [prompt, setPrompt] = useState("");
  const [sessionId, setSessionId] = useState<string>(() => crypto.randomUUID());
  const [accessToken, setAccessToken] = useState<string | null>(() => getStoredAccessToken());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cognitoReady = isCognitoConfigured();

  useEffect(() => {
    return subscribeApiCallLogs(() => {
      setApiErrorCount(getApiCallLogs().filter((l) => !l.ok).length);
    });
  }, []);

  const refreshPapers = useCallback(async (token: string | null) => {
    try {
      const items = await listPapers(token);
      setPapers(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load papers");
    }
  }, []);

  useEffect(() => {
    handleOAuthCallback()
      .then((token) => {
        const activeToken = token ?? getStoredAccessToken();
        if (token) setAccessToken(token);
        if (!cognitoReady || activeToken) {
          void refreshPapers(activeToken);
        }
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Authentication callback failed");
      });
  }, [cognitoReady, refreshPapers]);

  async function handleFileUpload(file: File | undefined) {
    if (!file || ingesting) return;
    setError(null);
    setIngesting(true);
    try {
      const created = await uploadPaper(file, accessToken);
      setPapers((prev) => [created, ...prev.filter((p) => p.paper_id !== created.paper_id)]);
      setExpandedPaperId(created.paper_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed");
    } finally {
      setIngesting(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  async function handleLinkSubmit(event: FormEvent) {
    event.preventDefault();
    const url = linkUrl.trim();
    if (!url || ingesting) return;
    setError(null);
    setIngesting(true);
    try {
      const created = await addPaperLink(url, accessToken);
      setLinkUrl("");
      setPapers((prev) => [created, ...prev.filter((p) => p.paper_id !== created.paper_id)]);
      setExpandedPaperId(created.paper_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Adding paper link failed");
    } finally {
      setIngesting(false);
    }
  }

  async function handleDeletePaper(paperId: string) {
    setError(null);
    try {
      await deletePaper(paperId, accessToken);
      setPapers((prev) => prev.filter((p) => p.paper_id !== paperId));
      setSelectedPaperIds((prev) => prev.filter((id) => id !== paperId));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete paper");
    }
  }

  function togglePaperSelection(paperId: string) {
    setSelectedPaperIds((prev) =>
      prev.includes(paperId) ? prev.filter((id) => id !== paperId) : [...prev, paperId]
    );
  }

  async function handleAsk(event: FormEvent) {
    event.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed || loading) return;

    setError(null);
    setPrompt("");
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setLoading(true);

    try {
      const data = await askPapers({
        prompt: trimmed,
        sessionId,
        paperIds: selectedPaperIds,
        token: accessToken,
      });
      setSessionId(data.session_id);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: data.response,
          traceCount: data.loop_trace.length,
          decisions: data.decisions,
        },
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Question invocation failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>Paper Q&amp;A</h1>
          <p className="subtitle">
            Bedrock AgentCore + Strands VLM Agents · S3 Paper Library · Direct Agentic Reading
          </p>
        </div>
        <div className="topbar-actions">
          <div className="seg-group" role="tablist" aria-label="View">
            <button
              type="button"
              className={view === "workspace" ? "seg-btn active" : "seg-btn"}
              onClick={() => setView("workspace")}
            >
              Workspace
            </button>
            <button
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
              type="button"
              className="btn secondary"
              onClick={() => {
                setMessages([]);
                setSessionId(crypto.randomUUID());
                setError(null);
              }}
            >
              New Chat
            </button>
          )}
        </div>
      </header>

      {error && view === "workspace" && <div className="banner-error">{error}</div>}

      {view === "observability" ? (
        <ObservabilityDashboard accessToken={accessToken} cognitoReady={cognitoReady} />
      ) : (
        <div className="workspace">
        <aside className="sidebar">
          <h2>Papers ({papers.length})</h2>

          <div className="ingest-box">
            <label className="upload-label">
              <span>{ingesting ? "Agent inspecting & saving..." : "Upload PDF / MD / TXT"}</span>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.txt,.md,.html,.htm"
                disabled={ingesting}
                onChange={(e) => void handleFileUpload(e.target.files?.[0])}
              />
            </label>

            <form className="link-form" onSubmit={handleLinkSubmit}>
              <input
                type="url"
                placeholder="Paste any paper URL..."
                value={linkUrl}
                onChange={(e) => setLinkUrl(e.target.value)}
                disabled={ingesting}
                required
              />
              <button type="submit" className="btn primary" disabled={ingesting || !linkUrl.trim()}>
                Add Link
              </button>
            </form>
          </div>

          <div className="paper-list">
            {papers.length === 0 ? (
              <p className="muted">
                No papers ingested yet. Upload a PDF/text file or pass a paper URL above.
              </p>
            ) : (
              papers.map((paper) => {
                const isSelected = selectedPaperIds.includes(paper.paper_id);
                const isExpanded = expandedPaperId === paper.paper_id;
                return (
                  <div key={paper.paper_id} className="paper-card">
                    <div className="paper-card-head">
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => togglePaperSelection(paper.paper_id)}
                        title="Scope questions to this paper"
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
                      >
                        ×
                      </button>
                    </div>
                    <div className="paper-meta">
                      <span>{paper.page_count} pages</span>
                      <span className={`pill ${paper.status}`}>{paper.status}</span>
                    </div>

                    {isExpanded && paper.analysis && (
                      <div className="paper-details">
                        {paper.analysis.summary && <p>{paper.analysis.summary}</p>}
                        {paper.analysis.key_findings.length > 0 && (
                          <ul>
                            {paper.analysis.key_findings.map((finding, idx) => (
                              <li key={idx}>{finding}</li>
                            ))}
                          </ul>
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

        <section className="chat-pane">
          <div className="chat-scope">
            Scope:{" "}
            <strong>
              {selectedPaperIds.length === 0
                ? "All ingested papers"
                : `${selectedPaperIds.length} selected paper(s)`}
            </strong>
          </div>

          <div className="messages">
            {messages.length === 0 ? (
              <div className="empty">
                Upload a file or paste a paper link on the left, then ask questions here.
              </div>
            ) : (
              messages.map((msg, idx) => {
                const routing = msg.decisions?.routing;
                const verify = msg.decisions?.claim_verification;
                const verifyTone =
                  verify && verify.unsupported_count > 0
                    ? "bad"
                    : verify && verify.uncertain_count > 0
                      ? "warn"
                      : "ok";
                return (
                  <div key={idx} className={`bubble ${msg.role}`}>
                    <div className="bubble-header">
                      <span className="role">{msg.role}</span>
                      {typeof msg.traceCount === "number" && (
                        <span className="muted-sm">{msg.traceCount} loop events</span>
                      )}
                      {routing && (
                        <span
                          className="decision-pill"
                          title={`Gemini Decision 1 route (${Math.round(routing.route_confidence * 100)}% conf, ${routing.latency_ms} ms)`}
                        >
                          {routing.route.replace(/_/g, " ")} · thinking: {routing.thinking_level}
                        </span>
                      )}
                      {verify && verify.total_claims > 0 && (
                        <span
                          className={`verify-pill ${verifyTone}`}
                          title={`Verified against ${verify.paper_ids.length} raw PDF(s) by ${verify.model_id} in ${verify.latency_ms} ms`}
                        >
                          {verify.supported_count}/{verify.total_claims} claims verified (
                          {Math.round(verify.avg_support_probability * 100)}%)
                        </span>
                      )}
                    </div>
                    <p className="bubble-text">{msg.content}</p>
                    {verify && verify.claims.length > 0 && (
                      <details className="verification-panel">
                        <summary>
                          Multimodal PDF claim verification ({verify.supported_count}/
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
                );
              })
            )}
            {loading && <div className="bubble assistant">Reading papers...</div>}
          </div>

          <form className="composer" onSubmit={handleAsk}>
            <input
              type="text"
              placeholder="Ask a question about your papers..."
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              disabled={loading}
            />
            <button type="submit" className="btn primary" disabled={loading || !prompt.trim()}>
              Ask
            </button>
          </form>
        </section>
        </div>
      )}
    </div>
  );
}

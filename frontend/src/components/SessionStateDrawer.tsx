import { useState } from "react";
import { MarkdownText } from "./MarkdownText";

interface SessionStateDrawerProps {
  sessionId: string;
  selectedPaperCount: number;
  totalPaperCount: number;
  messageCount: number;
  notebooks: Record<string, string>;
  sessionState: Record<string, unknown>;
  stash: Record<string, unknown>;
  onClose: () => void;
}

function formatLabel(key: string): string {
  return key
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function SessionStateDrawer({
  sessionId,
  selectedPaperCount,
  totalPaperCount,
  messageCount,
  notebooks,
  sessionState,
  stash,
  onClose,
}: SessionStateDrawerProps) {
  const [tab, setTab] = useState<"notebook" | "state">("notebook");
  const [rawNotebook, setRawNotebook] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const notebookEntries = Object.entries(notebooks);
  const stateEntries = Object.entries(sessionState);
  const stashEntries = Object.entries(stash);

  async function handleCopy(key: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((curr) => (curr === key ? null : curr));
      }, 1600);
    } catch {
      // Clipboard may be unavailable
    }
  }

  return (
    <aside className="sidewindow" aria-label="Notebook and Session State">
      <div className="sidewindow-head">
        <div className="seg-group sidewindow-tabs" role="tablist" aria-label="Side panel tabs">
          <button
            id="sidewindow-tab-notebook"
            type="button"
            role="tab"
            aria-selected={tab === "notebook"}
            className={tab === "notebook" ? "seg-btn active" : "seg-btn"}
            onClick={() => setTab("notebook")}
          >
            Notebook
            {notebookEntries.length > 0 && (
              <span className="tab-count-badge">{notebookEntries.length}</span>
            )}
          </button>
          <button
            id="sidewindow-tab-state"
            type="button"
            role="tab"
            aria-selected={tab === "state"}
            className={tab === "state" ? "seg-btn active" : "seg-btn"}
            onClick={() => setTab("state")}
          >
            Session State
            {stateEntries.length + stashEntries.length > 0 && (
              <span className="tab-count-badge">
                {stateEntries.length + stashEntries.length}
              </span>
            )}
          </button>
        </div>
        <button
          type="button"
          className="icon-btn"
          onClick={onClose}
          title="Hide side window"
          aria-label="Hide notebook and session state"
        >
          ×
        </button>
      </div>

      <div className="sidewindow-body">
        {tab === "notebook" ? (
          notebookEntries.length === 0 ? (
            <div className="sidewindow-empty">
              <strong>Agent Notebook</strong>
              <p className="muted-sm">
                No notes written in this session yet. When the research agent plans multi-step
                comparisons, tracks assumptions, or guides a learning session, its live{" "}
                <code>notebook</code> appears here.
              </p>
            </div>
          ) : (
            <div className="sidewindow-stack">
              <div className="sidewindow-subbar">
                <span className="muted-sm">
                  {notebookEntries.length}{" "}
                  {notebookEntries.length === 1 ? "notebook" : "notebooks"}
                </span>
                <button
                  type="button"
                  className="text-toggle-btn"
                  onClick={() => setRawNotebook((v) => !v)}
                >
                  {rawNotebook ? "Rendered" : "Raw"}
                </button>
              </div>
              {notebookEntries.map(([name, content]) => (
                <div key={name} className="sidewindow-card">
                  <div className="sidewindow-card-head">
                    <code className="trace-skill-name">{name}</code>
                    <div className="sidewindow-card-actions">
                      <span className="muted-sm">{content.split("\n").length} lines</span>
                      <button
                        type="button"
                        className="text-toggle-btn"
                        onClick={() => void handleCopy(name, content)}
                      >
                        {copiedKey === name ? "Copied!" : "Copy"}
                      </button>
                    </div>
                  </div>
                  {rawNotebook ? (
                    <pre className="code-block sidewindow-code">{content || "(empty)"}</pre>
                  ) : (
                    <div className="sidewindow-markdown">
                      <MarkdownText content={content || "(empty)"} />
                    </div>
                  )}
                </div>
              ))}
            </div>
          )
        ) : (
          <div className="sidewindow-stack">
            <div className="sidewindow-card obsidian-card">
              <div className="sidewindow-card-head">
                <span className="layer-pill">Session</span>
                <span className="muted-sm">
                  {Math.floor(messageCount / 2)}{" "}
                  {Math.floor(messageCount / 2) === 1 ? "turn" : "turns"}
                </span>
              </div>
              <dl className="sidewindow-kv">
                <div>
                  <dt>Session ID</dt>
                  <dd>
                    <code>{sessionId}</code>
                  </dd>
                </div>
                <div>
                  <dt>Paper Scope</dt>
                  <dd>
                    {selectedPaperCount > 0
                      ? `${selectedPaperCount} selected of ${totalPaperCount}`
                      : `All ${totalPaperCount} available`}
                  </dd>
                </div>
              </dl>
            </div>

            {stateEntries.length === 0 && stashEntries.length === 0 ? (
              <div className="sidewindow-empty">
                <p className="muted-sm">
                  Send a message or load an older chat to inspect live Strands{" "}
                  <code>agent.state</code>, invocation context (<code>ctx</code>), and working
                  memory / stash variables.
                </p>
              </div>
            ) : (
              <>
                {stateEntries.map(([sectionKey, value]) => (
                  <details key={sectionKey} className="sidewindow-card" open>
                    <summary className="sidewindow-card-head sidewindow-summary">
                      <span className="layer-pill middleware">{formatLabel(sectionKey)}</span>
                    </summary>
                    <pre className="code-block sidewindow-code">
                      {JSON.stringify(value, null, 2)}
                    </pre>
                  </details>
                ))}

                {stashEntries.length > 0 && (
                  <details className="sidewindow-card" open>
                    <summary className="sidewindow-card-head sidewindow-summary">
                      <span className="layer-pill tool">
                        Stash / Working Memory ({stashEntries.length})
                      </span>
                    </summary>
                    <div className="sidewindow-stash-list">
                      {stashEntries.map(([varName, rawEntry]) => {
                        const isWrapped =
                          rawEntry !== null &&
                          typeof rawEntry === "object" &&
                          "value" in (rawEntry as Record<string, unknown>);
                        const author = isWrapped
                          ? String((rawEntry as { author?: unknown }).author ?? "")
                          : "";
                        const val = isWrapped
                          ? (rawEntry as { value?: unknown }).value
                          : rawEntry;
                        return (
                          <div key={varName} className="sidewindow-stash-item">
                            <div className="sidewindow-card-head">
                              <code className="trace-skill-name">{varName}</code>
                              {author && <span className="topic-tag">by {author}</span>}
                            </div>
                            <pre className="code-block sidewindow-code">
                              {typeof val === "string" ? val : JSON.stringify(val, null, 2)}
                            </pre>
                          </div>
                        );
                      })}
                    </div>
                  </details>
                )}
              </>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}

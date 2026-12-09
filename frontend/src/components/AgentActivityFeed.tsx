import { useState } from "react";

export interface LiveToolCall {
  id: string;
  name: string;
  label: string;
  detail?: string;
  status: "running" | "ok" | "error";
}

export interface AgentActivityState {
  statusMessage: string;
  thinkingText: string;
  tools: LiveToolCall[];
  streaming: boolean;
}

interface AgentActivityFeedProps {
  activity: AgentActivityState;
}

export function AgentActivityFeed({ activity }: AgentActivityFeedProps) {
  const [expandedWhenDone, setExpandedWhenDone] = useState(false);
  const [showThoughts, setShowThoughts] = useState(true);

  const isExpanded = activity.streaming || expandedWhenDone;
  const toolCount = activity.tools.length;
  const runningTool = activity.tools.find((t) => t.status === "running");

  const headline = activity.streaming
    ? runningTool
      ? runningTool.detail || runningTool.label
      : activity.statusMessage || "Thinking..."
    : toolCount > 0
      ? `Completed ${toolCount} tool ${toolCount === 1 ? "step" : "steps"}`
      : "Agent reasoning complete";

  return (
    <div
      className={`activity-panel ${activity.streaming ? "is-streaming" : "is-done"}`}
      role={activity.streaming ? "status" : undefined}
      aria-live={activity.streaming ? "polite" : undefined}
    >
      <button
        type="button"
        className="activity-header"
        onClick={() => {
          if (!activity.streaming) setExpandedWhenDone((v) => !v);
        }}
        aria-expanded={isExpanded}
      >
        <div className="activity-header-left">
          {activity.streaming ? (
            <span className="activity-spinner" aria-hidden="true" />
          ) : (
            <span className="activity-done-icon" aria-hidden="true">
              <svg viewBox="0 0 16 16" width="13" height="13" fill="none">
                <path
                  d="M3.5 8.5L6.5 11.5L12.5 4.5"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </span>
          )}
          <span className="activity-headline">{headline}</span>
          {activity.streaming && <span className="live-tag">Live</span>}
        </div>

        {!activity.streaming && (
          <span className="activity-toggle-text">
            {isExpanded ? "Hide steps" : "Inspect thinking & tools"}
          </span>
        )}
      </button>

      {isExpanded && (
        <div className="activity-body">
          {activity.tools.length > 0 && (
            <div className="activity-tools">
              {activity.tools.map((tool) => (
                <div key={tool.id} className={`tool-step-pill ${tool.status}`}>
                  <span className="tool-step-icon" aria-hidden="true">
                    {tool.status === "running" ? (
                      <span className="mini-spinner" />
                    ) : tool.status === "ok" ? (
                      <svg viewBox="0 0 14 14" width="12" height="12" fill="none">
                        <path
                          d="M3 7.3L5.6 9.9L11 4.2"
                          stroke="currentColor"
                          strokeWidth="1.8"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    ) : (
                      <svg viewBox="0 0 14 14" width="12" height="12" fill="none">
                        <path
                          d="M4 4L10 10M10 4L4 10"
                          stroke="currentColor"
                          strokeWidth="1.8"
                          strokeLinecap="round"
                        />
                      </svg>
                    )}
                  </span>
                  <div className="tool-step-text">
                    <span className="tool-step-label">{tool.label}</span>
                    {tool.detail && <span className="tool-step-detail">{tool.detail}</span>}
                  </div>
                  <code className="tool-step-name">{tool.name}</code>
                </div>
              ))}
            </div>
          )}

          {activity.thinkingText.trim().length > 0 && (
            <div className="thinking-box">
              <div className="thinking-box-head">
                <span className="thinking-label">Agent thinking</span>
                <button
                  type="button"
                  className="text-toggle-btn"
                  onClick={() => setShowThoughts((v) => !v)}
                >
                  {showThoughts ? "Hide" : "Show"}
                </button>
              </div>
              {showThoughts && <pre className="thinking-stream">{activity.thinkingText}</pre>}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

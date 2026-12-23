import type {
  InvocationDecisions,
  StructuredAnswer,
  SuggestedAction,
  VisualEvidence,
} from "../lib/api";
import { AgentActivityFeed, AgentActivityState } from "./AgentActivityFeed";
import { AnswerView } from "./AnswerView";
import { MarkdownText } from "./MarkdownText";
import { SuggestedActionsBar } from "./SuggestedActionsBar";
import { VisualGallery } from "./VisualGallery";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  /** Set when the question was asked on the page of a paper in "My papers". */
  startedOnPaperId?: string;
  images?: { filename: string; previewUrl: string }[];
  structuredAnswer?: StructuredAnswer | null;
  visuals?: VisualEvidence[];
  traceCount?: number;
  modelId?: string;
  decisions?: InvocationDecisions;
  activity?: AgentActivityState;
}

interface ChatThreadProps {
  messages: ChatMessage[];
  accessToken: string | null;
  loading: boolean;
  onOpenPaper: (paperId: string, paperTitle: string, page?: number, quote?: string) => void;
  onSuggestedAction: (action: SuggestedAction) => void;
}

/** The questions and answers of one chat. */
export function ChatThread({
  messages,
  accessToken,
  loading,
  onOpenPaper,
  onSuggestedAction,
}: ChatThreadProps) {
  return (
    <>
      {messages.map((msg) => {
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
                  onOpenPaper={onOpenPaper}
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
                    onOpenPaper={onOpenPaper}
                  />
                  {generatedFallbackVisuals.length > 0 && (
                    <VisualGallery
                      visuals={generatedFallbackVisuals}
                      accessToken={accessToken}
                      onOpenPaper={onOpenPaper}
                    />
                  )}
                </div>
              ) : null}

              {!msg.activity?.streaming && (
                <SuggestedActionsBar
                  decision={msg.decisions?.answer_sufficiency}
                  disabled={loading}
                  onSelectAction={onSuggestedAction}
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
      })}
    </>
  );
}

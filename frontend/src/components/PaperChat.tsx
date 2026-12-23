import type { ReactNode, RefObject } from "react";

interface PaperChatProps {
  /** Null until a question was asked on this page. */
  thread: ReactNode;
  composer: ReactNode;
  error: string | null;
  onDismissError: () => void;
  onOpenInChat: () => void;
  endRef: RefObject<HTMLDivElement | null>;
}

/** The chat at the end of a paper's page. Its question field stays at the bottom of the screen. */
export function PaperChat({
  thread,
  composer,
  error,
  onDismissError,
  onOpenInChat,
  endRef,
}: PaperChatProps) {
  return (
    <>
      {thread && (
        <section className="paper-chat" aria-label="Chat about this paper">
          <div className="paper-chat-head">
            <h3>Chat</h3>
            <button type="button" className="my-paper-link" onClick={onOpenInChat}>
              Open in Chat
            </button>
          </div>
          {thread}
        </section>
      )}
      <div className="paper-chat-composer">
        {error && (
          <p className="my-papers-error" role="alert">
            {error}{" "}
            <button type="button" className="text-toggle-btn" onClick={onDismissError}>
              Dismiss
            </button>
          </p>
        )}
        {composer}
      </div>
      <div ref={endRef} className="paper-chat-end" />
    </>
  );
}

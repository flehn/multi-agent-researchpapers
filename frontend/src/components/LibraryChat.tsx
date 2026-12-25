import type { ReactNode, RefObject, UIEvent } from "react";

interface LibraryChatProps {
  /** What the next question searches, e.g. "the 8 papers in this project". */
  scope: string;
  /** Widens a search narrowed to some papers; null when there is nothing to change. */
  onChangeScope: (() => void) | null;
  changeScopeLabel: string;
  /** Null until a question was asked here. */
  thread: ReactNode;
  emptyHint: string;
  composer: ReactNode;
  error: string | null;
  onDismissError: () => void;
  /** Null while there is no chat to leave. */
  onNewChat: (() => void) | null;
  onOpenInChat: (() => void) | null;
  onScroll: (event: UIEvent<HTMLElement>) => void;
  endRef: RefObject<HTMLDivElement | null>;
}

/** The chat beside My library: about the open project, or a paper of it, or the whole library. */
export function LibraryChat({
  scope,
  onChangeScope,
  changeScopeLabel,
  thread,
  emptyHint,
  composer,
  error,
  onDismissError,
  onNewChat,
  onOpenInChat,
  onScroll,
  endRef,
}: LibraryChatProps) {
  return (
    <div className="library-chat">
      <header className="library-chat-head">
        <h2>Chat</h2>
        {(onNewChat || onOpenInChat) && (
          <p className="library-chat-links">
            {onNewChat && (
              <button type="button" className="my-paper-link" onClick={onNewChat}>
                New chat
              </button>
            )}
            {onOpenInChat && (
              <button type="button" className="my-paper-link" onClick={onOpenInChat}>
                Open in Chat
              </button>
            )}
          </p>
        )}
      </header>
      <p className="library-chat-scope">
        Searching {scope}.
        {onChangeScope && (
          <>
            {" "}
            <button type="button" className="my-paper-link" onClick={onChangeScope}>
              {changeScopeLabel}
            </button>
          </>
        )}
      </p>
      <div className="library-chat-messages" onScroll={onScroll}>
        {thread ?? <p className="my-papers-note">{emptyHint}</p>}
        <div ref={endRef} />
      </div>
      <div className="library-chat-composer">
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
    </div>
  );
}

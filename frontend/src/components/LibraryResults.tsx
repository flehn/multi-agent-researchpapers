import { useEffect, useState } from "react";
import { PaperMetadata, searchPapers } from "../lib/api";

const TYPING_PAUSE_MS = 350;
/** The server's limit. Several hits can come from one paper, so fewer papers are shown. */
const HITS_WANTED = 50;

/** Papers of the whole library that match the search, each with a button to add or remove it. */
export function LibraryResults({
  query,
  accessToken,
  activeId,
  targetName,
  isIncluded,
  onOpen,
  onChange,
}: {
  query: string;
  accessToken: string | null;
  activeId: string | null;
  /** Where papers are added: "my papers" or the name of the open project. */
  targetName: string;
  isIncluded: (paper: PaperMetadata) => boolean;
  onOpen: (paper: PaperMetadata) => void;
  onChange: (paper: PaperMetadata, included: boolean) => Promise<void>;
}) {
  const [found, setFound] = useState<{ query: string; papers: PaperMetadata[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const wanted = query.trim();

  useEffect(() => {
    setError(null);
    if (!wanted) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      searchPapers(wanted, accessToken, "all", HITS_WANTED)
        .then((hits) => {
          if (!cancelled) setFound({ query: wanted, papers: hits.map((hit) => hit.paper) });
        })
        .catch((err) => {
          if (!cancelled) setError(err instanceof Error ? err.message : "The search failed.");
        });
    }, TYPING_PAUSE_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [wanted, accessToken]);

  async function change(paper: PaperMetadata, included: boolean) {
    setBusyId(paper.paper_id);
    setError(null);
    try {
      await onChange(paper, included);
    } catch (err) {
      setError(err instanceof Error ? err.message : "The change could not be saved.");
    } finally {
      setBusyId(null);
    }
  }

  const papers = found?.query === wanted ? found.papers : null;
  return (
    <div className="my-topics library-results" aria-live="polite">
      {error && (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      )}
      {!wanted && (
        <p className="my-papers-note">Type a topic or title to search every paper in the library.</p>
      )}
      {wanted && !papers && !error && <p className="my-papers-note">Searching the library…</p>}
      {wanted && papers?.length === 0 && (
        <p className="my-papers-note">Nothing in the library matches &quot;{wanted}&quot;.</p>
      )}
      {wanted && papers && papers.length > 0 && (
        <ul>
          {papers.map((paper) => {
            const included = isIncluded(paper);
            return (
              <li key={paper.paper_id}>
                <button
                  type="button"
                  aria-current={activeId === paper.paper_id || undefined}
                  onClick={() => onOpen(paper)}
                >
                  <span title={paper.title}>{paper.title}</span>
                </button>
                <button
                  type="button"
                  className="library-result-action"
                  disabled={busyId !== null}
                  aria-label={`${included ? "Remove from" : "Add to"} ${targetName}: ${paper.title}`}
                  onClick={() => void change(paper, !included)}
                >
                  {included ? `✓ In ${targetName} · Remove` : `+ Add to ${targetName}`}
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

import { useCallback, useEffect, useState } from "react";
import {
  buildPaperShareUrl,
  getPublicPaper,
  PublicPaper,
  warmPaperSharePreview,
} from "../lib/api";
import { externalStudyLink, paperByline } from "../lib/study";
import { AddToMyPapers } from "./AddToMyPapers";
import { FactRows } from "./FactRows";
import { ShareLinks } from "./ShareLinks";

interface PaperPageProps {
  paperId: string;
  accessToken: string | null;
  isGuest: boolean;
  onBack: () => void;
  onOpenFact: (factId: string) => void;
  onReadPaper: (paperId: string) => void;
  onAskPaper: (paperId: string) => void;
  onRequireAuth: () => void;
}

/** The public page of a paper: its summary and facts, open to anyone with the link. */
export function PaperPage({
  paperId,
  accessToken,
  isGuest,
  onBack,
  onOpenFact,
  onReadPaper,
  onAskPaper,
  onRequireAuth,
}: PaperPageProps) {
  const [data, setData] = useState<PublicPaper | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    let cancelled = false;
    setData(null);
    setError(null);
    getPublicPaper(paperId)
      .then((found) => {
        if (!cancelled) setData(found);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "The paper did not load.");
      });
    return () => {
      cancelled = true;
    };
  }, [paperId]);
  useEffect(load, [load]);

  const title = data?.paper.title;
  useEffect(() => {
    if (!title) return;
    const previous = document.title;
    document.title = `${title} — Paper Q&A`;
    return () => {
      document.title = previous;
    };
  }, [title]);

  const paper = data?.paper;
  const link = paper && externalStudyLink(paper);
  const byline =
    paper &&
    [paperByline(paper.authors, paper.publication_year), paper.journal].filter(Boolean).join(" · ");

  return (
    <main className="fact-detail-page" aria-label={title ?? "Paper"}>
      <div className="fact-detail-shell">
        <div className="fact-detail-nav">
          <button type="button" className="btn secondary btn-sm" onClick={onBack}>
            ← Home
          </button>
          {paper && (
            <ShareLinks
              url={buildPaperShareUrl(paper.paper_id)}
              title={paper.title}
              onShare={() => warmPaperSharePreview(paper.paper_id)}
            />
          )}
        </div>

        {!data && !error && (
          <div className="simple-feed-card skeleton" aria-busy="true" aria-label="Loading paper">
            <div className="skeleton-line title" />
            <div className="skeleton-line body" />
            <div className="skeleton-line body" />
          </div>
        )}
        {error && (
          <div className="simple-feed-empty" role="alert">
            <p>
              {/not found/i.test(error)
                ? "This paper could not be found. It may have been removed."
                : `The paper could not be loaded: ${error}`}
            </p>
            <button type="button" className="btn secondary" onClick={load}>
              Try again
            </button>
          </div>
        )}

        {paper && (
          <article className="paper-page">
            <header>
              <h1>{paper.title}</h1>
              {byline && <p className="my-paper-byline">{byline}</p>}
            </header>
            {paper.summary && (
              <section>
                <span className="simple-feed-label">AI summary</span>
                <p className="my-paper-summary">{paper.summary}</p>
              </section>
            )}
            <p className="my-paper-links">
              {!isGuest && (
                <>
                  <button
                    type="button"
                    className="my-paper-link"
                    onClick={() => onReadPaper(paper.paper_id)}
                  >
                    Read the paper
                  </button>
                  <button
                    type="button"
                    className="my-paper-link"
                    onClick={() => onAskPaper(paper.paper_id)}
                  >
                    Ask about this paper
                  </button>
                  <AddToMyPapers
                    paper={paper}
                    accessToken={accessToken}
                    className="my-paper-link"
                  />
                </>
              )}
              {isGuest && (
                <button type="button" className="my-paper-link" onClick={onRequireAuth}>
                  Sign in to read the paper or ask about it
                </button>
              )}
              {link && (
                <a className="my-paper-link" href={link.href} target="_blank" rel="noreferrer">
                  {link.label} ↗
                </a>
              )}
            </p>

            <h2>Facts</h2>
            {data.facts.length > 0 ? (
              <FactRows facts={data.facts} onOpenFact={onOpenFact} />
            ) : (
              <p className="my-papers-note">There are no facts for this paper yet.</p>
            )}
          </article>
        )}
      </div>
    </main>
  );
}

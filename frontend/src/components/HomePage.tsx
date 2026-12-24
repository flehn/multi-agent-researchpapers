import { ReactNode, useEffect, useState } from "react";
import {
  getRecentPapers,
  PublicStudySummary,
  RecentPaper,
  searchPapers,
  searchPublicPapers,
} from "../lib/api";
import { paperByline } from "../lib/study";
import { AppLink } from "./AppLink";
import { FactRows } from "./FactRows";

const RECENT_PAPERS = 5;
const RESULTS_WANTED = 20;
const TYPING_PAUSE_MS = 350;

const addedDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });

interface HomePageProps {
  accessToken: string | null;
  isGuest: boolean;
  /** Kept by the app, so that the results are still there after a paper was opened. */
  query: string;
  onQueryChange: (query: string) => void;
  adding: boolean;
  onAddingChange: (adding: boolean) => void;
  /** The form for a new paper, shown while `adding`. */
  addForm: ReactNode;
  onOpenPaper: (paperId: string) => void;
  onOpenFact: (factId: string) => void;
  onOpenMyPapers: () => void;
  onBrowseLibrary: () => void;
}

/** The start page: a search field, and the papers added last further down. */
export function HomePage(props: HomePageProps) {
  const { accessToken, isGuest, query, adding, onOpenPaper, onOpenFact } = props;
  const wanted = query.trim();
  return (
    <main className="home-page" aria-label="Home">
      <section className={`home-top${wanted || adding ? " open" : ""}`} aria-label="Search">
        <div className="paper-search-box home-search">
          <svg
            className="paper-search-icon"
            viewBox="0 0 18 18"
            width="18"
            height="18"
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
            id="input-home-search"
            type="text"
            maxLength={200}
            placeholder="Search papers..."
            aria-label="Search papers"
            value={query}
            onChange={(e) => props.onQueryChange(e.target.value)}
          />
          {query && (
            <button
              type="button"
              className="search-clear-btn"
              onClick={() => props.onQueryChange("")}
              aria-label="Clear search"
            >
              ×
            </button>
          )}
        </div>
        <p className="home-actions">
          <button
            id="btn-home-add-paper"
            type="button"
            className="my-paper-link"
            aria-expanded={adding}
            onClick={() => props.onAddingChange(!adding)}
          >
            {adding ? "Hide" : "Add a paper to extract facts"}
          </button>
          {!isGuest && (
            <button type="button" className="my-paper-link" onClick={props.onOpenMyPapers}>
              My papers and their facts
            </button>
          )}
        </p>
        {adding && <div className="home-add">{props.addForm}</div>}
      </section>

      {wanted ? (
        <SearchResults
          query={wanted}
          accessToken={accessToken}
          isGuest={isGuest}
          onOpenPaper={onOpenPaper}
        />
      ) : (
        <RecentPapers onOpenPaper={onOpenPaper} onOpenFact={onOpenFact} />
      )}
      {!isGuest && (
        <button type="button" className="my-paper-link home-library" onClick={props.onBrowseLibrary}>
          Browse all papers
        </button>
      )}
    </main>
  );
}

type FoundPaper = Pick<
  PublicStudySummary,
  "paper_id" | "title" | "authors" | "publication_year" | "summary"
>;

async function findPapers(query: string, token: string | null): Promise<FoundPaper[]> {
  if (!token) return (await searchPublicPapers(query)).slice(0, RESULTS_WANTED);
  const hits = await searchPapers(query, token, "all", RESULTS_WANTED);
  return hits.map(({ paper }) => ({
    paper_id: paper.paper_id,
    title: paper.title,
    authors: paper.analysis?.authors ?? [],
    publication_year: paper.analysis?.publication_year,
    summary: paper.analysis?.summary ?? "",
  }));
}

function SearchResults({
  query,
  accessToken,
  isGuest,
  onOpenPaper,
}: {
  query: string;
  accessToken: string | null;
  isGuest: boolean;
  onOpenPaper: (paperId: string) => void;
}) {
  const [found, setFound] = useState<{ query: string; papers: FoundPaper[] } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    const timer = window.setTimeout(() => {
      findPapers(query, accessToken)
        .then((papers) => {
          if (!cancelled) setFound({ query, papers });
        })
        .catch((err) => {
          if (!cancelled) setError(err instanceof Error ? err.message : "The search failed.");
        });
    }, TYPING_PAUSE_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [query, accessToken]);

  const papers = found?.query === query ? found.papers : null;
  return (
    <section className="home-list" aria-label="Search results" aria-live="polite">
      {error ? (
        <p className="my-papers-error" role="alert">
          {error}
        </p>
      ) : !papers ? (
        <p className="my-papers-note">Searching…</p>
      ) : papers.length === 0 ? (
        <p className="my-papers-note">No paper matches &quot;{query}&quot;.</p>
      ) : (
        <ul className="fact-rows">
          {papers.map((paper) => {
            const byline = paperByline(paper.authors, paper.publication_year);
            return (
              <li key={paper.paper_id}>
                <AppLink
                  href={`/paper/${encodeURIComponent(paper.paper_id)}`}
                  onOpen={() => onOpenPaper(paper.paper_id)}
                >
                  <span className="home-paper-title">{paper.title}</span>
                  {byline && <span className="home-paper-meta">{byline}</span>}
                  {paper.summary && <span className="home-paper-summary">{paper.summary}</span>}
                </AppLink>
              </li>
            );
          })}
        </ul>
      )}
      {isGuest && papers && (
        <p className="my-papers-note">
          Without an account, only papers that contain your words are found. Sign in to search by
          meaning.
        </p>
      )}
    </section>
  );
}

function RecentPapers({
  onOpenPaper,
  onOpenFact,
}: {
  onOpenPaper: (paperId: string) => void;
  onOpenFact: (factId: string) => void;
}) {
  const [items, setItems] = useState<RecentPaper[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    getRecentPapers(RECENT_PAPERS)
      .then((found) => {
        if (!cancelled) setItems(found);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Please try again.");
      });
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  return (
    <section className="home-list" aria-labelledby="home-recent-title">
      <h2 id="home-recent-title">Recently added</h2>
      {error && (
        <p className="my-papers-error" role="alert">
          The newest papers could not be loaded: {error}{" "}
          <button
            type="button"
            className="text-toggle-btn"
            onClick={() => setAttempt((n) => n + 1)}
          >
            Try again
          </button>
        </p>
      )}
      {!items && !error && (
        <div aria-busy="true" aria-label="Loading the newest papers">
          {Array.from({ length: RECENT_PAPERS }, (_, n) => (
            <div key={n} className="home-skeleton skeleton">
              <div className="skeleton-line body" />
            </div>
          ))}
        </div>
      )}
      {items?.length === 0 && <p className="my-papers-note">No papers have been added yet.</p>}
      {items?.map(({ paper, added_at_ms, facts }) => (
        <details key={paper.paper_id} className="home-paper">
          <summary>
            <span className="home-paper-title">{paper.title}</span>
            <span className="home-paper-meta">
              {[
                paperByline(paper.authors, paper.publication_year),
                `${facts.length} ${facts.length === 1 ? "fact" : "facts"}`,
                added_at_ms > 0 ? `Added ${addedDate.format(new Date(added_at_ms))}` : "",
              ]
                .filter(Boolean)
                .join(" · ")}
            </span>
          </summary>
          <FactRows facts={facts} onOpenFact={onOpenFact} />
          <AppLink
            className="my-paper-link"
            href={`/paper/${encodeURIComponent(paper.paper_id)}`}
            onOpen={() => onOpenPaper(paper.paper_id)}
          >
            Open the paper with its summary
          </AppLink>
        </details>
      ))}
    </section>
  );
}

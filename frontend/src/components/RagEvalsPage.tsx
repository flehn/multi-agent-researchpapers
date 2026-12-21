import { FormEvent, useCallback, useEffect, useMemo, useState } from "react";
import {
  Bm25QueryAnalysis,
  RagEvalChunk,
  RagEvalDocument,
  RagEvalOverview,
  RagSearchHit,
  RagSearchTrace,
  getRagEvalsOverview,
  runRagEvalSearch,
  tokenizeBm25Query,
} from "../lib/api";

interface Props {
  accessToken: string | null;
  cognitoReady: boolean;
  onOpenPaper?: (paperId: string) => void;
}

type RagSubTab = "searches" | "chunks" | "database" | "bm25";

function formatBytes(bytes: number | undefined): string {
  if (!bytes || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatMs(ms: number | undefined | null): string {
  if (typeof ms !== "number" || Number.isNaN(ms)) return "—";
  if (ms < 1 && ms > 0) return `${ms.toFixed(2)} ms`;
  return `${ms.toFixed(1)} ms`;
}

function formatNum(val: number | undefined | null, digits = 4): string {
  if (typeof val !== "number" || Number.isNaN(val)) return "—";
  return val.toFixed(digits);
}

function formatTime(ms: number): string {
  return new Date(ms).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function formatSourceLabel(source: RagSearchTrace["source"]): string {
  const labels: Record<RagSearchTrace["source"], string> = {
    memory_injection: "Chat Auto-RAG",
    search_papers_tool: "Agent Tool",
    ui_search: "Library Search",
    rag_eval_playground: "Eval Playground",
    fact_synthesis: "Fact Synthesis",
    direct: "Direct",
  };
  return labels[source] ?? source;
}

function QueryTerm({ term }: { term: NonNullable<Bm25QueryAnalysis["matched_terms"]>[number] }) {
  return (
    <span className="rag-term-chip">
      <strong>{term.term}</strong>
      {term.bucket_id != null && ` · bucket ${term.bucket_id}`}
      {term.tf != null && ` · tf=${term.tf}`}
      {term.weight != null && ` · weight=${term.weight}`}
      {term.df != null && term.df > 0 && ` · df=${term.df.toLocaleString()}`}
      {term.idf != null && term.idf > 0 && ` · idf=${term.idf}`}
      {term.corpus_tf != null && term.corpus_tf > 0 && ` · corpus tf=${term.corpus_tf.toLocaleString()}`}
    </span>
  );
}

function LatencyWaterfall({ trace }: { trace: RagSearchTrace }) {
  const { latency } = trace;
  const maxStage = Math.max(
    latency.total_ms || 0.01,
    latency.vector_ms,
    latency.bm25_ms,
    latency.rerank_ms,
    0.01
  );

  const hasEmbedDenseSplit =
    typeof latency.embed_ms === "number" &&
    typeof latency.dense_ms === "number" &&
    (latency.embed_ms > 0 || latency.dense_ms > 0);
  const vectorSub = hasEmbedDenseSplit
    ? `embed ${formatMs(latency.embed_ms)} · kNN ${formatMs(latency.dense_ms)}`
    : trace.embedding_model || "vector_index";

  // The trace API still calls the sparse branch "bm25" for compatibility.
  const sparseSub =
    trace.mode === "semantic"
      ? "skipped (semantic mode)"
      : latency.bm25_index_load_ms > 0
        ? `load ${formatMs(latency.bm25_index_load_ms)} · score ${formatMs(latency.bm25_score_ms)}`
        : latency.bm25_score_ms > 0
          ? `score ${formatMs(latency.bm25_score_ms)}`
          : "";

  const rerankSub = trace.reranker_used
    ? trace.reranker_model || "active"
    : trace.mode === "keyword"
      ? "skipped (keyword mode)"
      : "skipped / disabled";

  const stages = [
    {
      label: "Embedding + Vector Search",
      ms: latency.vector_ms,
      tone: "vector",
      sub: vectorSub,
    },
    {
      label: "Sparse Search",
      ms: latency.bm25_ms,
      tone: "bm25",
      sub: sparseSub,
    },
    {
      label: "RRF Fusion",
      ms: latency.rrf_ms,
      tone: "rrf",
      sub: `k=${trace.rrf_k} · overlap ${trace.counts.overlap_count ?? 0}`,
    },
    {
      label: "Reranker",
      ms: latency.rerank_ms,
      tone: "rerank",
      sub: rerankSub,
    },
  ];

  return (
    <div className="rag-waterfall">
      <div className="rag-waterfall-head">
        <strong>Stage Latency Breakdown</strong>
        <span className="rag-total-pill">Total: {formatMs(latency.total_ms)}</span>
      </div>
      <div className="rag-waterfall-bars">
        {stages.map((st) => {
          const pct = st.ms > 0 ? Math.max(3, Math.min(100, (st.ms / maxStage) * 100)) : 0;
          return (
            <div key={st.label} className="rag-wf-row">
              <div className="rag-wf-label">
                <span>{st.label}</span>
                <span className="muted-sm">{st.sub}</span>
              </div>
              <div className="rag-wf-track">
                <div className={`rag-wf-fill ${st.tone}`} style={{ width: `${pct}%` }} />
              </div>
              <span className="rag-wf-val">{formatMs(st.ms)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function SearchHitCard({
  hit,
  column,
  onOpenPaper,
}: {
  hit: RagSearchHit;
  column: "vector" | "bm25" | "rerank" | "rrf";
  onOpenPaper?: (paperId: string) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const metaEntries = Object.entries(hit.metadata || {});
  const preview =
    hit.content.length > 260 && !expanded ? `${hit.content.slice(0, 260)}...` : hit.content;

  return (
    <div className={`rag-hit-card rag-hit-${column}`}>
      <div className="rag-hit-head">
        <div className="rag-hit-rank-group">
          <span className="rag-rank-badge">#{hit.rank}</span>
          {column === "vector" && (
            <>
              {hit.vector_similarity !== null && hit.vector_similarity !== undefined && (
                <span className="rag-score-pill vector" title="Cosine similarity">
                  sim {formatNum(hit.vector_similarity, 4)}
                </span>
              )}
              {hit.vector_distance !== null && hit.vector_distance !== undefined && (
                <span className="muted-sm">dist {formatNum(hit.vector_distance, 4)}</span>
              )}
            </>
          )}
          {column === "bm25" && (
            <span className="rag-score-pill bm25">Sparse {formatNum(hit.bm25_score, 4)}</span>
          )}
          {column === "rrf" && (
            <>
              <span className="rag-score-pill rrf">RRF {formatNum(hit.rrf_score, 5)}</span>
              {hit.bm25_score !== null && hit.bm25_score !== undefined && (
                <span className="muted-sm">Sparse {formatNum(hit.bm25_score, 2)}</span>
              )}
            </>
          )}
          {column === "rerank" && (
            <>
              {hit.rerank_score !== null && hit.rerank_score !== undefined ? (
                <span className="rag-score-pill rerank">
                  rerank {formatNum(hit.rerank_score, 4)}
                </span>
              ) : hit.bm25_score !== null &&
                hit.bm25_score !== undefined &&
                hit.vector_rank === null ? (
                <span className="rag-score-pill bm25">Sparse {formatNum(hit.bm25_score, 4)}</span>
              ) : (
                <span className="rag-score-pill rrf">RRF {formatNum(hit.rrf_score, 5)}</span>
              )}
              {typeof hit.rank_delta_from_rrf === "number" && hit.rank_delta_from_rrf !== 0 && (
                <span
                  className={`rag-delta-pill ${hit.rank_delta_from_rrf > 0 ? "up" : "down"}`}
                  title={`Moved from RRF #${hit.rrf_rank} to #${hit.rank}`}
                >
                  {hit.rank_delta_from_rrf > 0
                    ? `↑+${hit.rank_delta_from_rrf}`
                    : `↓${hit.rank_delta_from_rrf}`}
                </span>
              )}
            </>
          )}
        </div>

        <div className="rag-hit-badges">
          {hit.chunk_type && <span className="layer-pill">{hit.chunk_type}</span>}
          {hit.page_number !== null && hit.page_number !== undefined && (
            <span className="layer-pill">p.{hit.page_number}</span>
          )}
        </div>
      </div>

      <div className="rag-hit-title-row">
        <strong className="rag-hit-title">{hit.title || hit.paper_id || "(untitled)"}</strong>
        {hit.paper_id && onOpenPaper && (
          <button
            type="button"
            className="text-toggle-btn"
            onClick={() => onOpenPaper(hit.paper_id)}
          >
            Open
          </button>
        )}
      </div>

      {(column === "rerank" || column === "rrf") && (
        <div className="rag-origin-row">
          {hit.retrieval_sources.map((src) => (
            <span key={src} className={`rag-src-pill ${src}`}>
              {src}
            </span>
          ))}
          {hit.vector_rank !== null && hit.vector_rank !== undefined && (
            <span className="muted-sm">Vec #{hit.vector_rank}</span>
          )}
          {hit.bm25_rank !== null && hit.bm25_rank !== undefined && (
            <span className="muted-sm">Sparse #{hit.bm25_rank}</span>
          )}
          {column === "rerank" && hit.rrf_rank !== null && hit.rrf_rank !== undefined && (
            <span className="muted-sm">RRF #{hit.rrf_rank}</span>
          )}
        </div>
      )}

      {hit.bm25_explanation && hit.bm25_explanation.matched_terms.length > 0 && (
        <div className="rag-bm25-terms-strip">
          {hit.bm25_explanation.matched_terms.slice(0, 6).map((t) => (
            <span
              key={t.term}
              className="rag-term-chip"
              title={`tf=${t.tf}, df=${t.df}, idf=${t.idf}, score=${t.score}`}
            >
              <strong>{t.term}</strong> +{t.score.toFixed(2)} (tf={t.tf})
            </span>
          ))}
        </div>
      )}

      <p className="rag-hit-content">{preview}</p>
      {hit.content.length > 260 && (
        <button
          type="button"
          className="text-toggle-btn"
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? "Show less" : `Show full chunk (${hit.char_count} chars)`}
        </button>
      )}

      <details className="rag-hit-meta-details">
        <summary>
          All metadata ({metaEntries.length}) · <code>{hit.key}</code>
        </summary>
        <dl className="infra-kv-list rag-meta-kv">
          <div className="infra-kv-row">
            <dt>storage_key</dt>
            <dd>{hit.key}</dd>
          </div>
          <div className="infra-kv-row">
            <dt>char_count</dt>
            <dd>{hit.char_count}</dd>
          </div>
          {metaEntries.map(([k, v]) => (
            <div key={k} className="infra-kv-row">
              <dt>{k}</dt>
              <dd>{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
            </div>
          ))}
        </dl>
      </details>
    </div>
  );
}

function ChunkCard({
  chunk,
  onOpenPaper,
}: {
  chunk: RagEvalChunk;
  onOpenPaper?: (paperId: string) => void;
}) {
  const [showFullText, setShowFullText] = useState(false);
  const metaEntries = Object.entries(chunk.metadata || {});
  const textDisplay =
    chunk.content.length > 420 && !showFullText
      ? `${chunk.content.slice(0, 420)}...`
      : chunk.content;

  return (
    <div className="rag-chunk-card">
      <div className="rag-chunk-head">
        <div>
          <div className="rag-chunk-title-row">
            <span className="layer-pill tool">{chunk.chunk_type}</span>
            {chunk.page_number !== null && chunk.page_number !== undefined && (
              <span className="layer-pill">Page {chunk.page_number}</span>
            )}
            {chunk.chunk_index !== null && chunk.chunk_index !== undefined && (
              <span className="layer-pill">Chunk #{chunk.chunk_index}</span>
            )}
            <strong>{chunk.title || chunk.paper_id || "(untitled)"}</strong>
            {chunk.paper_id && onOpenPaper && (
              <button
                type="button"
                className="text-toggle-btn"
                onClick={() => onOpenPaper(chunk.paper_id)}
              >
                Open Paper
              </button>
            )}
          </div>
          <div className="rag-chunk-keys">
            <span>
              pk: <code>{chunk.pk}</code>
            </span>
            <span>
              sk: <code>{chunk.sk}</code>
            </span>
            <span>{chunk.char_count.toLocaleString()} chars</span>
            <span>{chunk.word_count.toLocaleString()} words</span>
            <span>{formatBytes(chunk.stored_bytes)}</span>
          </div>
        </div>

        <div className="rag-chunk-flags">
          <span className={`status-pill ${chunk.vector_indexed ? "ok" : "error"}`}>
            {chunk.vector_indexed ? `Vector ${chunk.vector_dimensions}d` : "No Vector"}
          </span>
          <span className={`status-pill ${chunk.lexical_indexed ? "ok" : "rejected"}`}>
            {chunk.lexical_indexed ? "Sparse vector" : "No sparse vector"}
          </span>
          {chunk.compressed && <span className="layer-pill">gzip</span>}
          {chunk.s3_offloaded && <span className="layer-pill middleware">S3 offload</span>}
        </div>
      </div>

      <div className="rag-chunk-body-grid">
        <div className="rag-chunk-text-col">
          <div className="rag-subhead">Text Chunk Content</div>
          <pre className="code-block rag-chunk-pre">{textDisplay || "(empty)"}</pre>
          {chunk.content.length > 420 && (
            <button
              type="button"
              className="text-toggle-btn"
              onClick={() => setShowFullText((v) => !v)}
            >
              {showFullText
                ? "Collapse text"
                : `Expand full chunk (${chunk.char_count.toLocaleString()} chars)`}
            </button>
          )}
        </div>

        <div className="rag-chunk-meta-col">
          <div className="rag-subhead">All Chunk Metadata ({metaEntries.length} fields)</div>
          <dl className="infra-kv-list rag-meta-kv">
            {metaEntries.map(([k, v]) => (
              <div key={k} className="infra-kv-row">
                <dt>{k}</dt>
                <dd>{typeof v === "object" ? JSON.stringify(v) : String(v)}</dd>
              </div>
            ))}
            <div className="infra-kv-row">
              <dt>full_storage_key</dt>
              <dd>{chunk.full_key}</dd>
            </div>
            {chunk.vector_l2_norm !== null && chunk.vector_l2_norm !== undefined && (
              <div className="infra-kv-row">
                <dt>vector_l2_norm</dt>
                <dd>{chunk.vector_l2_norm}</dd>
              </div>
            )}
            {chunk.vector_preview.length > 0 && (
              <div className="infra-kv-row">
                <dt>vector[:8]</dt>
                <dd>[{chunk.vector_preview.join(", ")} ...]</dd>
              </div>
            )}
          </dl>
        </div>
      </div>
    </div>
  );
}

export function RagEvalsPage({ accessToken, cognitoReady, onOpenPaper }: Props) {
  const [subTab, setSubTab] = useState<RagSubTab>("searches");
  const [overview, setOverview] = useState<RagEvalOverview | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Search tab state
  const [selectedSearchId, setSelectedSearchId] = useState<string | null>(null);
  const [searchHistoryFilter, setSearchHistoryFilter] = useState("");
  const [rightColMode, setRightColMode] = useState<"rerank" | "rrf">("rerank");
  const [evalQuery, setEvalQuery] = useState("");
  const [evalMode, setEvalMode] = useState<"hybrid" | "semantic" | "keyword">("hybrid");
  const [evalTopK, setEvalTopK] = useState(8);
  const [evalPaperScope, setEvalPaperScope] = useState<string>("all");
  const [runningSearch, setRunningSearch] = useState(false);

  // Chunks tab state
  const [chunkPaperFilter, setChunkPaperFilter] = useState<string>("all");
  const [chunkTypeFilter, setChunkTypeFilter] = useState<string>("all");
  const [chunkSearch, setChunkSearch] = useState("");
  const [chunksLoading, setChunksLoading] = useState(false);
  const [loadedChunkScope, setLoadedChunkScope] = useState<string | null>(null);

  // Documents tab state
  const [docSearch, setDocSearch] = useState("");
  const [docSyncFilter, setDocSyncFilter] = useState<"all" | "synced" | "missing">("all");

  // Sparse index tab state
  const [tokInput, setTokInput] = useState("agent loop BRCA1 covid-19 randomized trial");
  const [tokResult, setTokResult] = useState<Bm25QueryAnalysis | null>(null);
  const [tokLoading, setTokLoading] = useState(false);
  const bucketCount = tokResult?.sparse_bucket_count ?? tokResult?.sparse_indices?.length;

  const refreshOverview = useCallback(async () => {
    if (cognitoReady && !accessToken) return;
    setLoading(true);
    setError(null);
    try {
      const data = await getRagEvalsOverview(accessToken, {
        searchLimit: 25,
        includeChunks: false,
        compactSearches: true,
      });
      setOverview(data);
      setLoadedChunkScope(null);
      setSelectedSearchId((prev) => prev ?? data.recent_searches[0]?.search_id ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load RAG evals overview");
    } finally {
      setLoading(false);
    }
  }, [accessToken, cognitoReady]);

  useEffect(() => {
    void refreshOverview();
  }, [refreshOverview]);

  useEffect(() => {
    if (subTab !== "chunks") return;
    if (cognitoReady && !accessToken) return;
    if (loadedChunkScope === chunkPaperFilter) return;
    let cancelled = false;
    setChunksLoading(true);
    void getRagEvalsOverview(accessToken, {
      paperId: chunkPaperFilter !== "all" ? chunkPaperFilter : undefined,
      searchLimit: 1,
      includeChunks: true,
      chunkLimit: chunkPaperFilter !== "all" ? 500 : 250,
    })
      .then((data) => {
        if (cancelled) return;
        setOverview((prev) =>
          prev
            ? {
                ...prev,
                chunks: data.chunks,
                chunks_truncated: data.chunks_truncated,
                total_chunks:
                  chunkPaperFilter === "all"
                    ? (data.total_chunks ?? data.chunks.length)
                    : (prev.total_chunks ?? data.total_chunks ?? data.chunks.length),
                total_vector_chunks:
                  chunkPaperFilter === "all"
                    ? (data.total_vector_chunks ?? prev.total_vector_chunks)
                    : prev.total_vector_chunks,
                total_lexical_chunks:
                  chunkPaperFilter === "all"
                    ? (data.total_lexical_chunks ?? prev.total_lexical_chunks)
                    : prev.total_lexical_chunks,
              }
            : data
        );
        setLoadedChunkScope(chunkPaperFilter);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load embedding chunks");
        }
      })
      .finally(() => {
        if (!cancelled) setChunksLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [subTab, chunkPaperFilter, loadedChunkScope, accessToken, cognitoReady]);

  async function handleRunEvalSearch(event: FormEvent) {
    event.preventDefault();
    const cleaned = evalQuery.trim();
    if (!cleaned || runningSearch) return;
    setRunningSearch(true);
    setError(null);
    try {
      const trace = await runRagEvalSearch({
        query: cleaned,
        mode: evalMode,
        topK: evalTopK,
        paperIds: evalPaperScope !== "all" ? [evalPaperScope] : undefined,
        record: true,
        token: accessToken,
      });
      setOverview((prev) =>
        prev
          ? {
              ...prev,
              recent_searches: [
                trace,
                ...prev.recent_searches.filter((s) => s.search_id !== trace.search_id),
              ],
            }
          : prev
      );
      setSelectedSearchId(trace.search_id);
      void refreshOverview();
    } catch (err) {
      setError(err instanceof Error ? err.message : "RAG eval search failed");
    } finally {
      setRunningSearch(false);
    }
  }

  async function handleTestTokenizer(event?: FormEvent) {
    event?.preventDefault();
    setTokLoading(true);
    setError(null);
    try {
      const res = await tokenizeBm25Query(tokInput, accessToken);
      setTokResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Tokenization failed");
    } finally {
      setTokLoading(false);
    }
  }

  const filteredSearches = useMemo(() => {
    const list = overview?.recent_searches ?? [];
    const q = searchHistoryFilter.trim().toLowerCase();
    if (!q) return list;
    return list.filter((s) =>
      `${s.query} ${s.mode} ${s.source} ${s.search_id} ${s.session_id}`.toLowerCase().includes(q)
    );
  }, [overview, searchHistoryFilter]);

  const selectedSearch = useMemo(
    () =>
      filteredSearches.find((s) => s.search_id === selectedSearchId) ?? filteredSearches[0] ?? null,
    [filteredSearches, selectedSearchId]
  );

  const filteredChunks = useMemo(() => {
    const list = overview?.chunks ?? [];
    const q = chunkSearch.trim().toLowerCase();
    return list.filter((c) => {
      if (chunkPaperFilter !== "all" && c.paper_id !== chunkPaperFilter) return false;
      if (chunkTypeFilter !== "all" && c.chunk_type !== chunkTypeFilter) return false;
      if (q) {
        const hay = `${c.title} ${c.paper_id} ${c.key} ${c.chunk_type} ${c.content} ${JSON.stringify(c.metadata)}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [overview, chunkPaperFilter, chunkTypeFilter, chunkSearch]);

  const docs: RagEvalDocument[] = overview?.documents ?? [];
  const filteredDocs = useMemo(() => {
    const q = docSearch.trim().toLowerCase();
    return docs.filter((d) => {
      if (docSyncFilter === "synced" && !d.in_sync) return false;
      if (docSyncFilter === "missing" && d.in_sync) return false;
      if (q) {
        const topics = (d.analysis?.topics ?? []).join(" ");
        const hay = `${d.title} ${d.paper_id} ${d.source_ref} ${topics}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [docs, docSearch, docSyncFilter]);

  const isQdrantBackend =
    overview?.bm25_index.managed_by === "qdrant" ||
    overview?.database_structure.retrieval_pipeline.backend === "qdrant";

  const totalVectorChunks = useMemo(() => {
    if (typeof overview?.total_vector_chunks === "number") return overview.total_vector_chunks;
    return (overview?.chunks ?? []).filter((c) => c.vector_indexed).length;
  }, [overview]);

  const totalLexicalChunks = useMemo(() => {
    if (typeof overview?.total_lexical_chunks === "number") return overview.total_lexical_chunks;
    return (overview?.chunks ?? []).filter((c) => c.lexical_indexed).length;
  }, [overview]);

  const syncedDocsCount = docs.filter((d) => d.in_sync).length;

  function jumpToPaperChunks(paperId: string) {
    setChunkPaperFilter(paperId);
    setSubTab("chunks");
  }

  return (
    <div className="rag-root">
      {/* KPI & Latency Summary Strip */}
      <div className="obs-kpis">
        <div className="kpi-card">
          <span className="kpi-label">Documents in DB</span>
          <strong className="kpi-value">
            {docs.length.toLocaleString()}
            {docs.length > 0 && (
              <span className="kpi-sub">
                {" "}
                · {syncedDocsCount}/{docs.length} indexed
              </span>
            )}
          </strong>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Dense / Sparse Chunks</span>
          <strong className="kpi-value">
            {(overview?.total_chunks ?? overview?.chunks.length ?? 0).toLocaleString()}
            <span className="kpi-sub">
              {" "}
              · D:{totalVectorChunks.toLocaleString()} · S:{totalLexicalChunks.toLocaleString()}
            </span>
          </strong>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Search Engine</span>
          <strong className="kpi-value">
            {isQdrantBackend ? (
              <>
                Qdrant Cloud
                <span className="kpi-sub"> · INT8 HNSW · IDF Sparse</span>
              </>
            ) : (
              overview?.database_structure.retrieval_pipeline.backend ?? "—"
            )}
          </strong>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Avg RAG Search Latency</span>
          <strong className="kpi-value">
            {formatMs(overview?.search_latency_summary.avg_total_ms)}
            {overview && overview.search_latency_summary.total_searches > 0 && (
              <span className="kpi-sub">
                {" "}
                · p95 {formatMs(overview.search_latency_summary.p95_total_ms)}
              </span>
            )}
          </strong>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">Stage Avg (Dense / Sparse / Rerank)</span>
          <strong className="kpi-value rag-kpi-compact">
            <span>{formatMs(overview?.search_latency_summary.avg_vector_ms)}</span>
            <span className="kpi-sub"> / </span>
            <span>{formatMs(overview?.search_latency_summary.avg_bm25_ms)}</span>
            <span className="kpi-sub"> / </span>
            <span>{formatMs(overview?.search_latency_summary.avg_rerank_ms)}</span>
          </strong>
        </div>

        <div className="kpi-card">
          <span className="kpi-label">DB Inspection Latency</span>
          <strong className="kpi-value">
            {formatMs(overview?.latency_ms.total_ms)}
            {overview && (
              <span className="kpi-sub"> · Index {formatMs(overview.latency_ms.bm25_load_ms)}</span>
            )}
          </strong>
        </div>
      </div>

      {/* Sub-tab navigation + Refresh */}
      <div className="obs-toolbar">
        <div className="seg-group" role="tablist" aria-label="RAG evals sections">
          <button
            id="rag-tab-searches"
            type="button"
            className={subTab === "searches" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("searches")}
          >
            RAG Searches ({overview?.recent_searches.length ?? 0})
          </button>
          <button
            id="rag-tab-chunks"
            type="button"
            className={subTab === "chunks" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("chunks")}
          >
            Embedding Chunks &amp; Metadata (
            {(overview?.total_chunks ?? overview?.chunks.length ?? 0).toLocaleString()})
          </button>
          <button
            id="rag-tab-database"
            type="button"
            className={subTab === "database" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("database")}
          >
            Documents &amp; DB Structure ({docs.length})
          </button>
          <button
            id="rag-tab-bm25"
            type="button"
            className={subTab === "bm25" ? "seg-btn active" : "seg-btn"}
            onClick={() => setSubTab("bm25")}
          >
            Sparse Index &amp; Tokenizer
          </button>
        </div>

        <div className="obs-filters">
          {overview && (
            <span className="layer-pill tool">
              {overview.database_structure.retrieval_pipeline.backend
                ? `${overview.database_structure.retrieval_pipeline.backend} · `
                : ""}
              {overview.database_structure.retrieval_pipeline.retrieval_mode} ·{" "}
              {overview.database_structure.retrieval_pipeline.embedder.model_id}
            </span>
          )}
          <button
            id="btn-refresh-rag-evals"
            type="button"
            className="btn secondary"
            disabled={loading}
            onClick={() => void refreshOverview()}
          >
            {loading ? "Refreshing..." : "Refresh"}
          </button>
        </div>
      </div>

      {error && <div className="banner-error">{error}</div>}

      {/* TAB 1: RAG SEARCHES & RERANK COMPARISON */}
      {subTab === "searches" && (
        <div className="rag-searches-view">
          {/* Interactive Live RAG Eval Query Runner */}
          <form className="rag-runner-bar" onSubmit={handleRunEvalSearch}>
            <input
              id="input-rag-eval-query"
              type="text"
              placeholder="Run a live RAG eval query to compare dense, sparse and fused results..."
              value={evalQuery}
              onChange={(e) => setEvalQuery(e.target.value)}
              disabled={runningSearch}
            />
            <select
              aria-label="Search mode"
              value={evalMode}
              onChange={(e) => setEvalMode(e.target.value as "hybrid" | "semantic" | "keyword")}
              disabled={runningSearch}
            >
              <option value="hybrid">hybrid (dense + sparse)</option>
              <option value="semantic">semantic (dense only)</option>
              <option value="keyword">keyword (sparse only)</option>
            </select>
            <select
              aria-label="Top K"
              value={evalTopK}
              onChange={(e) => setEvalTopK(Number(e.target.value))}
              disabled={runningSearch}
            >
              {[3, 5, 8, 10, 15, 20].map((k) => (
                <option key={k} value={k}>
                  top_k={k}
                </option>
              ))}
            </select>
            <select
              aria-label="Scope paper"
              value={evalPaperScope}
              onChange={(e) => setEvalPaperScope(e.target.value)}
              disabled={runningSearch}
            >
              <option value="all">All papers ({docs.length})</option>
              {docs.map((d) => (
                <option key={d.paper_id} value={d.paper_id}>
                  {d.title.slice(0, 40)} ({d.paper_id})
                </option>
              ))}
            </select>
            <button
              id="btn-run-rag-search"
              type="submit"
              className="btn primary"
              disabled={runningSearch || !evalQuery.trim()}
            >
              {runningSearch ? "Searching..." : "Run RAG Search"}
            </button>
          </form>

          <div className="rag-search-split">
            {/* Recorded Search Feed */}
            <aside className="trace-list rag-search-list">
              <div className="rag-list-head">
                <strong>Recorded RAG Searches</strong>
                <input
                  type="search"
                  placeholder="Filter queries..."
                  value={searchHistoryFilter}
                  onChange={(e) => setSearchHistoryFilter(e.target.value)}
                />
              </div>
              {filteredSearches.length === 0 ? (
                <p className="muted">
                  No RAG searches recorded yet. Ask a question in Workspace, search papers, or run a
                  live query above.
                </p>
              ) : (
                filteredSearches.map((s) => (
                  <button
                    key={s.search_id}
                    type="button"
                    className={
                      selectedSearch?.search_id === s.search_id ? "trace-row active" : "trace-row"
                    }
                    onClick={() => setSelectedSearchId(s.search_id)}
                  >
                    <div className="trace-row-top">
                      <span className="layer-pill tool">{formatSourceLabel(s.source)}</span>
                      <span className="layer-pill middleware">{s.mode}</span>
                      <span className="muted-sm">{formatMs(s.latency.total_ms)}</span>
                    </div>
                    <div className="trace-row-input" title={s.query}>
                      {s.query}
                    </div>
                    <div className="trace-row-meta">
                      <span>{formatTime(s.timestamp_ms)}</span>
                      <span>
                        D:{s.counts.vector_hits ?? s.vector_results.length} · S:
                        {s.counts.bm25_hits ?? s.bm25_results.length} · R:
                        {s.counts.reranked_hits ?? s.reranked_results.length}
                      </span>
                    </div>
                  </button>
                ))
              )}
            </aside>

            {/* Selected Search Detail */}
            <section className="trace-detail rag-search-detail">
              {!selectedSearch ? (
                <p className="muted">
                  Select a RAG search on the left or run a live query above to compare dense,
                  sparse and fused results side by side.
                </p>
              ) : (
                <>
                  <div className="trace-detail-head">
                    <div>
                      <h3>&ldquo;{selectedSearch.query}&rdquo;</h3>
                      <p className="muted-sm">
                        {new Date(selectedSearch.timestamp_ms).toLocaleString()} ·{" "}
                        {formatSourceLabel(selectedSearch.source)} · mode:{" "}
                        <code>{selectedSearch.mode}</code> · top_k={selectedSearch.top_k} · Embedder:{" "}
                        <code>{selectedSearch.embedding_model || "—"}</code> · Reranker:{" "}
                        <code>
                          {selectedSearch.reranker_used
                            ? selectedSearch.reranker_model || "enabled"
                            : "disabled / skipped"}
                        </code>
                      </p>
                    </div>
                    <div className="rag-overlap-badges">
                      <span className="rag-src-pill both">
                        Both: {selectedSearch.counts.overlap_count ?? 0}
                      </span>
                      <span className="rag-src-pill vector">
                        Dense only: {selectedSearch.counts.vector_only_count ?? 0}
                      </span>
                      <span className="rag-src-pill bm25">
                        Sparse only: {selectedSearch.counts.bm25_only_count ?? 0}
                      </span>
                    </div>
                  </div>

                  <LatencyWaterfall trace={selectedSearch} />

                  {/* Query tokenization summary */}
                  {selectedSearch.bm25_query_analysis &&
                    (selectedSearch.bm25_query_analysis.matched_terms?.length ||
                      selectedSearch.bm25_query_analysis.oov_terms?.length ||
                      selectedSearch.bm25_query_analysis.unique_tokens?.length ||
                      selectedSearch.bm25_query_analysis.removed_stopwords?.length) && (
                      <div className="rag-query-tokens-box">
                        <span className="muted-sm">Query terms</span>
                        {(selectedSearch.bm25_query_analysis.matched_terms ?? []).map((t) => (
                          <QueryTerm key={t.term} term={t} />
                        ))}
                        {(selectedSearch.bm25_query_analysis.matched_terms ?? []).length === 0 &&
                          (selectedSearch.bm25_query_analysis.unique_tokens ?? []).map((tok) => (
                            <span key={tok} className="rag-term-chip">
                              <strong>{tok}</strong>
                            </span>
                          ))}
                        {(selectedSearch.bm25_query_analysis.oov_terms ?? []).map((term) => (
                          <span key={term} className="rag-term-chip oov" title="Not in sparse index">
                            {term} (OOV)
                          </span>
                        ))}
                        {(selectedSearch.bm25_query_analysis.removed_stopwords ?? []).length >
                          0 && (
                          <span className="muted-sm">
                            stopwords dropped:{" "}
                            {selectedSearch.bm25_query_analysis.removed_stopwords?.join(", ")}
                          </span>
                        )}
                      </div>
                    )}

                  {/* 3-Column Side-by-Side Comparison */}
                  <div className="rag-compare-grid">
                    {/* Column 1: Embedding / Vector */}
                    <div className="rag-compare-col">
                      <div className="rag-col-header vector">
                        <div>
                          <h4>Dense Search</h4>
                          <span className="muted-sm">
                            {selectedSearch.vector_results.length} hits ·{" "}
                            {formatMs(selectedSearch.latency.vector_ms)}
                          </span>
                        </div>
                        <span className="layer-pill middleware">COSINE</span>
                      </div>
                      <div className="rag-col-body">
                        {selectedSearch.vector_results.length === 0 ? (
                          <p className="muted">No vector hits (mode={selectedSearch.mode}).</p>
                        ) : (
                          selectedSearch.vector_results.map((hit) => (
                            <SearchHitCard
                              key={`v-${hit.rank}-${hit.key}`}
                              hit={hit}
                              column="vector"
                              onOpenPaper={onOpenPaper}
                            />
                          ))
                        )}
                      </div>
                    </div>

                    {/* Column 2: Sparse */}
                    <div className="rag-compare-col">
                      <div className="rag-col-header bm25">
                        <div>
                          <h4>Sparse Search</h4>
                          <span className="muted-sm">
                            {selectedSearch.bm25_results.length} hits ·{" "}
                            {formatMs(selectedSearch.latency.bm25_ms)}
                          </span>
                        </div>
                        <span className="layer-pill">
                          {isQdrantBackend ? "Qdrant IDF Sparse" : "Sparse Lexical"}
                        </span>
                      </div>
                      <div className="rag-col-body">
                        {selectedSearch.bm25_results.length === 0 ? (
                          <p className="muted">
                            {selectedSearch.mode === "semantic"
                              ? "Skipped (mode=semantic)."
                              : "No sparse hits for this query."}
                          </p>
                        ) : (
                          selectedSearch.bm25_results.map((hit) => (
                            <SearchHitCard
                              key={`b-${hit.rank}-${hit.key}`}
                              hit={hit}
                              column="bm25"
                              onOpenPaper={onOpenPaper}
                            />
                          ))
                        )}
                      </div>
                    </div>

                    {/* Column 3: Reranked Final List (with toggle for RRF Pool) */}
                    <div className="rag-compare-col">
                      <div className="rag-col-header rerank">
                        <div>
                          <h4>
                            {rightColMode === "rerank"
                              ? selectedSearch.reranker_used
                                ? "Reranked Final List"
                                : "Final Ranked List"
                              : "RRF Fused Pool"}
                          </h4>
                          <span className="muted-sm">
                            {rightColMode === "rerank"
                              ? `${selectedSearch.reranked_results.length} returned · ${formatMs(
                                  selectedSearch.latency.rerank_ms
                                )}`
                              : `${selectedSearch.rrf_results.length} fused · ${formatMs(
                                  selectedSearch.latency.rrf_ms
                                )}`}
                          </span>
                        </div>
                        <div className="seg-group rag-mini-seg">
                          <button
                            type="button"
                            className={rightColMode === "rerank" ? "seg-btn active" : "seg-btn"}
                            onClick={() => setRightColMode("rerank")}
                          >
                            Reranked ({selectedSearch.reranked_results.length})
                          </button>
                          <button
                            type="button"
                            className={rightColMode === "rrf" ? "seg-btn active" : "seg-btn"}
                            onClick={() => setRightColMode("rrf")}
                          >
                            RRF ({selectedSearch.rrf_results.length})
                          </button>
                        </div>
                      </div>
                      <div className="rag-col-body">
                        {(rightColMode === "rerank"
                          ? selectedSearch.reranked_results
                          : selectedSearch.rrf_results
                        ).length === 0 ? (
                          <p className="muted">No results.</p>
                        ) : (
                          (rightColMode === "rerank"
                            ? selectedSearch.reranked_results
                            : selectedSearch.rrf_results
                          ).map((hit) => (
                            <SearchHitCard
                              key={`${rightColMode}-${hit.rank}-${hit.key}`}
                              hit={hit}
                              column={rightColMode}
                              onOpenPaper={onOpenPaper}
                            />
                          ))
                        )}
                      </div>
                    </div>
                  </div>
                </>
              )}
            </section>
          </div>
        </div>
      )}

      {/* TAB 2: EMBEDDING CHUNKS & ALL METADATA */}
      {subTab === "chunks" && (
        <div className="rag-scroll-panel">
          <div className="rag-filter-bar">
            <select
              aria-label="Filter chunks by document"
              value={chunkPaperFilter}
              onChange={(e) => setChunkPaperFilter(e.target.value)}
            >
              <option value="all">All documents ({docs.length})</option>
              {docs.map((d) => (
                <option key={d.paper_id} value={d.paper_id}>
                  {d.title} ({d.paper_id})
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by chunk type"
              value={chunkTypeFilter}
              onChange={(e) => setChunkTypeFilter(e.target.value)}
            >
              <option value="all">All chunk types</option>
              <option value="profile">profile</option>
              <option value="multimodal_profile">multimodal_profile</option>
              <option value="page">page</option>
              <option value="visual_figure">visual_figure</option>
              <option value="verified_fact">verified_fact</option>
            </select>

            <input
              type="search"
              placeholder="Search chunk text, metadata, storage keys..."
              value={chunkSearch}
              onChange={(e) => setChunkSearch(e.target.value)}
            />

            <span className="muted-sm">
              {chunksLoading
                ? "Loading chunks…"
                : `Showing ${filteredChunks.length} of ${overview?.chunks.length ?? 0} loaded` +
                  (overview?.chunks_truncated
                    ? ` (${overview.total_chunks ?? 0} total — select a paper to inspect all)`
                    : "")}
            </span>
          </div>

          {chunksLoading && filteredChunks.length === 0 ? (
            <p className="muted">Loading embedding chunks…</p>
          ) : filteredChunks.length === 0 ? (
            <p className="muted">
              No embedding chunks match the current filter. Ingest a paper in Workspace to see its
              embedded profile &amp; page chunks here.
            </p>
          ) : (
            <div className="rag-chunks-stack">
              {filteredChunks.map((chunk) => (
                <ChunkCard key={chunk.key} chunk={chunk} onOpenPaper={onOpenPaper} />
              ))}
            </div>
          )}
        </div>
      )}

      {/* TAB 3: DOCUMENTS & DATABASE STRUCTURE */}
      {subTab === "database" && overview && (
        <div className="rag-scroll-panel">
          <div className="rag-section-card">
            <div className="rag-section-head">
              <h3>
                Documents in Database ({filteredDocs.length}
                {filteredDocs.length !== docs.length ? ` / ${docs.length}` : ""})
              </h3>
              <span className="muted-sm">
                Catalog query: {formatMs(overview.latency_ms.catalog_list_ms)} · Index counts:{" "}
                {formatMs(overview.latency_ms.memory_inspect_ms)}
              </span>
            </div>
            <div className="rag-filter-bar rag-doc-filter-bar">
              <input
                type="search"
                placeholder="Filter documents by title, paper ID, URL, or topic..."
                value={docSearch}
                onChange={(e) => setDocSearch(e.target.value)}
              />
              <select
                aria-label="Filter by index sync status"
                value={docSyncFilter}
                onChange={(e) =>
                  setDocSyncFilter(e.target.value as "all" | "synced" | "missing")
                }
              >
                <option value="all">All ({docs.length})</option>
                <option value="synced">Indexed ({syncedDocsCount})</option>
                <option value="missing">Not indexed ({docs.length - syncedDocsCount})</option>
              </select>
            </div>
            {filteredDocs.length === 0 ? (
              <p className="muted">No documents match the current filter.</p>
            ) : (
              <div className="rag-table-wrap">
                <table className="rag-table rag-docs-table">
                  <thead>
                    <tr>
                      <th>Document</th>
                      <th>Format &amp; Size</th>
                      <th>Pages / Chars</th>
                      <th>Dense / Sparse Chunks</th>
                      <th>Sync</th>
                      <th>Status</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredDocs.map((doc) => (
                      <tr key={doc.paper_id}>
                        <td className="rag-doc-cell">
                          <div className="rag-doc-title">{doc.title}</div>
                          <div className="muted-sm rag-doc-source">
                            <code>{doc.paper_id}</code> · {doc.source_type}: {doc.source_ref}
                          </div>
                          {doc.analysis?.topics && doc.analysis.topics.length > 0 && (
                            <div className="rag-inline-tags">
                              {doc.analysis.topics.slice(0, 5).map((t) => (
                                <span key={t} className="topic-tag">
                                  {t}
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                        <td className="rag-nowrap-cell">
                          <code>{doc.content_type}</code>
                          <div className="muted-sm">{formatBytes(doc.raw_size_bytes)}</div>
                        </td>
                        <td className="rag-nowrap-cell">
                          {doc.page_count} pages
                          <div className="muted-sm">
                            {doc.char_count.toLocaleString()} parsed
                            {doc.total_chunk_chars > 0
                              ? ` · ${doc.total_chunk_chars.toLocaleString()} indexed`
                              : ""}
                          </div>
                        </td>
                        <td className="rag-nowrap-cell">
                          <strong>{doc.vector_chunk_count}</strong> dense ·{" "}
                          <strong>{doc.lexical_chunk_count}</strong> sparse
                        </td>
                        <td className="rag-nowrap-cell">
                          <span className={`status-pill ${doc.in_sync ? "ok" : "rejected"}`}>
                            {doc.in_sync ? "In Sync" : "Missing"}
                          </span>
                        </td>
                        <td className="rag-nowrap-cell">
                          <span
                            className={`status-pill ${doc.status === "processed" ? "ok" : "rejected"}`}
                          >
                            {doc.status}
                          </span>
                        </td>
                        <td className="rag-nowrap-cell">
                          <div className="rag-row-actions">
                            <button
                              type="button"
                              className="text-toggle-btn"
                              onClick={() => jumpToPaperChunks(doc.paper_id)}
                            >
                              Chunks
                            </button>
                            {onOpenPaper && (
                              <button
                                type="button"
                                className="text-toggle-btn"
                                onClick={() => onOpenPaper(doc.paper_id)}
                              >
                                Open
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="rag-section-card">
            <div className="rag-section-head">
              <h3>Database Structure ({overview.database_structure.table_name})</h3>
              <span className="layer-pill middleware">
                {overview.database_structure.storage_engine}
              </span>
            </div>

            <div className="infra-config-grid rag-db-grid">
              <div className="infra-config-group">
                <h4>Vector Index</h4>
                <dl className="infra-kv-list">
                  {Object.entries(overview.database_structure.vector_index).map(([k, v]) => (
                    <div key={k} className="infra-kv-row">
                      <dt>{k}</dt>
                      <dd>{String(v ?? "—")}</dd>
                    </div>
                  ))}
                </dl>
              </div>

              <div className="infra-config-group">
                <h4>S3 Offload &amp; Compression</h4>
                <dl className="infra-kv-list">
                  {Object.entries(overview.database_structure.s3_offload).map(([k, v]) => (
                    <div key={k} className="infra-kv-row">
                      <dt>{k}</dt>
                      <dd>{String(v ?? "—")}</dd>
                    </div>
                  ))}
                </dl>
              </div>

              <div className="infra-config-group">
                <h4>Embedder &amp; Reranker</h4>
                <dl className="infra-kv-list">
                  <div className="infra-kv-row">
                    <dt>embedder_class</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.embedder.class}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>embedder_model</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.embedder.model_id}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>multimodal</dt>
                    <dd>
                      {String(
                        overview.database_structure.retrieval_pipeline.embedder.supports_multimodal
                      )}
                    </dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>reranker_enabled</dt>
                    <dd>{String(overview.database_structure.retrieval_pipeline.reranker.enabled)}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>reranker_model</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.reranker.model_id}</dd>
                  </div>
                </dl>
              </div>

              <div className="infra-config-group">
                <h4>Chunking &amp; Retrieval Params</h4>
                <dl className="infra-kv-list">
                  <div className="infra-kv-row">
                    <dt>retrieval_mode</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.retrieval_mode}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>rerank_candidates</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.rerank_candidates}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>sparse candidates</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.bm25_candidates}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>rrf_k</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.rrf_k}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>text_chunk_chars</dt>
                    <dd>{overview.database_structure.retrieval_pipeline.text_chunk_chars}</dd>
                  </div>
                  <div className="infra-kv-row">
                    <dt>max_chunks_per_paper</dt>
                    <dd>
                      {overview.database_structure.retrieval_pipeline.max_text_chunks_per_paper}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>

            <div className="rag-subgrid-2">
              <div>
                <h4 className="rag-subhead">Live Partitions &amp; Key Prefixes</h4>
                <div className="rag-table-wrap">
                  <table className="rag-table">
                    <thead>
                      <tr>
                        <th>Partition (pk)</th>
                        <th>Sort Key Prefix</th>
                        <th>Items</th>
                        <th>Purpose &amp; Sample Keys</th>
                      </tr>
                    </thead>
                    <tbody>
                      {overview.database_structure.namespaces.map((ns) => (
                        <tr key={`${ns.pk}-${ns.prefix}`}>
                          <td>
                            <code>{ns.pk}</code>
                          </td>
                          <td>
                            <code>{ns.prefix}</code>
                          </td>
                          <td>
                            <strong>{ns.item_count}</strong>
                          </td>
                          <td>
                            <div>{ns.purpose}</div>
                            {ns.sample_keys.length > 0 && (
                              <div className="muted-sm rag-sample-keys">
                                {ns.sample_keys.slice(0, 3).map((sk) => (
                                  <code key={sk}>{sk}</code>
                                ))}
                              </div>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div>
                <h4 className="rag-subhead">Single-Table DynamoDB Item Schema</h4>
                <div className="rag-table-wrap">
                  <table className="rag-table">
                    <thead>
                      <tr>
                        <th>Attribute</th>
                        <th>Type</th>
                        <th>Role</th>
                      </tr>
                    </thead>
                    <tbody>
                      {overview.database_structure.item_attributes.map((attr) => (
                        <tr key={attr.name}>
                          <td>
                            <code>{attr.name}</code>
                          </td>
                          <td>
                            <code>{attr.type}</code>
                          </td>
                          <td>{attr.description}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: SPARSE INDEX & TOKENIZER EXPLORER */}
      {subTab === "bm25" && overview && (() => {
        const indexParams = overview.bm25_index.parameters ?? {};
        const indexStats = overview.bm25_index.corpus_stats;
        const stopwordsSample = Array.isArray(indexParams.stopwords_sample)
          ? indexParams.stopwords_sample
          : [];
        return (
          <div className="rag-scroll-panel">
            <div className="rag-section-card">
              <div className="rag-section-head">
                <h3>{overview.bm25_index.algorithm}</h3>
                <span className="muted-sm">
                  Version: <code>{overview.bm25_index.lexical_version}</code> · Stats:{" "}
                  {formatMs(overview.bm25_index.load_latency_ms)}
                </span>
              </div>

              <div className="infra-config-grid rag-db-grid">
                <div className="infra-config-group">
                  <h4>Scoring</h4>
                  <dl className="infra-kv-list">
                    {overview.bm25_index.managed_by === "none" && (
                      <div className="infra-kv-row">
                        <dt>Sparse search</dt>
                        <dd>Disabled</dd>
                      </div>
                    )}
                    {indexParams.fields && (
                      <div className="infra-kv-row">
                        <dt>searched fields</dt>
                        <dd>{indexParams.fields}</dd>
                      </div>
                    )}
                    {indexParams.hybrid_mode && (
                      <div className="infra-kv-row">
                        <dt>hybrid execution</dt>
                        <dd>{indexParams.hybrid_mode}</dd>
                      </div>
                    )}
                    {indexParams.idf_formula && (
                      <div className="infra-kv-row">
                        <dt>IDF</dt>
                        <dd>{indexParams.idf_formula}</dd>
                      </div>
                    )}
                    {indexParams.score_formula && (
                      <div className="infra-kv-row">
                        <dt>Sparse score</dt>
                        <dd>{indexParams.score_formula}</dd>
                      </div>
                    )}
                  </dl>
                </div>

                <div className="infra-config-group">
                  <h4>Tokenizer &amp; Stopwords</h4>
                  <dl className="infra-kv-list">
                    {indexParams.analyzer && (
                      <div className="infra-kv-row">
                        <dt>analyzer</dt>
                        <dd>{indexParams.analyzer}</dd>
                      </div>
                    )}
                    {indexParams.tokenizer_regex && (
                      <div className="infra-kv-row">
                        <dt>tokenizer</dt>
                        <dd><code>{indexParams.tokenizer_regex}</code></dd>
                      </div>
                    )}
                    <div className="infra-kv-row">
                      <dt>stopword count</dt>
                      <dd>{indexParams.stopword_count ?? stopwordsSample.length}</dd>
                    </div>
                    {stopwordsSample.length > 0 && (
                      <div className="infra-kv-row">
                        <dt>stopwords sample</dt>
                        <dd>{stopwordsSample.slice(0, 18).join(", ")} ...</dd>
                      </div>
                    )}
                  </dl>
                </div>

                <div className="infra-config-group">
                  <h4>Corpus Statistics</h4>
                  <dl className="infra-kv-list">
                    <div className="infra-kv-row">
                      <dt>indexed passages (N)</dt>
                      <dd>{(indexStats.doc_count ?? 0).toLocaleString()}</dd>
                    </div>
                    <div className="infra-kv-row">
                      <dt>indexed papers</dt>
                      <dd>
                        {(indexStats.indexed_papers ?? syncedDocsCount).toLocaleString()} /{" "}
                        {docs.length.toLocaleString()}
                      </dd>
                    </div>
                    {isQdrantBackend && (
                      <div className="infra-kv-row">
                        <dt>quantization</dt>
                        <dd>INT8 scalar (float32 rescore)</dd>
                      </div>
                    )}
                  </dl>
                </div>
              </div>
            </div>

            {/* Live Sparse Tokenizer Playground */}
            <div className="rag-section-card">
              <div className="rag-section-head">
                <h3>Live Tokenizer Inspector</h3>
                <span className="muted-sm">
                  {isQdrantBackend
                    ? "Inspect the tokens and hashed buckets used for Qdrant sparse search"
                    : "See how query tokenization splits compounds and drops stopwords"}
                </span>
              </div>
              <form className="rag-runner-bar" onSubmit={handleTestTokenizer}>
                <input
                  id="input-bm25-tokenize"
                  type="text"
                  value={tokInput}
                  onChange={(e) => setTokInput(e.target.value)}
                  placeholder="Type any query or passage snippet to inspect sparse tokenization..."
                />
                <button
                  id="btn-bm25-tokenize"
                  type="submit"
                  className="btn primary"
                  disabled={tokLoading}
                >
                  {tokLoading ? "Inspecting..." : "Inspect Tokens"}
                </button>
              </form>

              {tokResult && (
                <div className="rag-tok-result">
                  <div className="rag-tok-meta muted-sm">
                    {tokResult.backend && (
                      <span>
                        Backend: <code>{tokResult.backend}</code>
                      </span>
                    )}
                    {tokResult.analyzer && (
                      <span>
                        Analyzer: <code>{tokResult.analyzer}</code>
                      </span>
                    )}
                    {bucketCount != null && <span>Sparse buckets · {bucketCount}</span>}
                    {tokResult.corpus_doc_count != null && tokResult.corpus_doc_count > 0 && (
                      <span>
                        Corpus: <strong>{tokResult.corpus_doc_count.toLocaleString()}</strong>{" "}
                        passages
                      </span>
                    )}
                    {typeof tokResult.load_ms === "number" &&
                      typeof tokResult.analyze_ms === "number" && (
                        <span>
                          Latency: {formatMs(tokResult.load_ms + tokResult.analyze_ms)}
                        </span>
                      )}
                  </div>
                  <div className="rag-tok-row">
                    <strong>Indexed Tokens ({tokResult.tokens?.length ?? 0}):</strong>
                    <div className="rag-token-stream">
                      {(tokResult.tokens ?? []).map((tok, i) => (
                        <code key={`${tok}-${i}`} className="rag-tok">
                          {tok}
                        </code>
                      ))}
                    </div>
                  </div>
                  {(tokResult.expanded_sub_tokens ?? []).length > 0 && (
                    <div className="rag-tok-row">
                      <strong>Expanded Compound Sub-tokens:</strong>
                      <div className="rag-token-stream">
                        {(tokResult.expanded_sub_tokens ?? []).map((tok, i) => (
                          <code key={`sub-${tok}-${i}`} className="rag-tok sub">
                            {tok}
                          </code>
                        ))}
                      </div>
                    </div>
                  )}
                  {(tokResult.removed_stopwords ?? []).length > 0 && (
                    <div className="rag-tok-row">
                      <strong>Dropped Stopwords:</strong>
                      <span className="muted-sm">{tokResult.removed_stopwords?.join(", ")}</span>
                    </div>
                  )}
                  {Boolean(tokResult.matched_terms?.length) && (
                    <div className="rag-tok-row">
                      <strong>Query terms</strong>
                      <div className="rag-bm25-terms-strip">
                        {tokResult.matched_terms?.map((term) => (
                          <QueryTerm key={term.term} term={term} />
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        );
      })()}
    </div>
  );
}

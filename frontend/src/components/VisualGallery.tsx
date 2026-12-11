import { useEffect, useState } from "react";
import { VisualEvidence, fetchVisualAssetBlobUrl } from "../lib/api";

interface VisualGalleryProps {
  visuals: VisualEvidence[];
  accessToken?: string | null;
  onOpenPaper?: (paperId: string, paperTitle: string) => void;
}

const KIND_LABELS: Record<string, string> = {
  embedded_image: "Figure",
  figure_page: "Graph / Chart",
  uploaded_image: "Uploaded Image",
  generated_plot: "Generated Plot",
};

function VisualCardImage({
  visual,
  accessToken,
  onZoom,
}: {
  visual: VisualEvidence;
  accessToken?: string | null;
  onZoom: (src: string, visual: VisualEvidence) => void;
}) {
  const [src, setSrc] = useState<string | null>(visual.image_data_url || null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (visual.image_data_url) {
      setSrc(visual.image_data_url);
      setFailed(false);
      return;
    }
    if (!visual.image_url) {
      setFailed(true);
      return;
    }
    let active = true;
    let objectUrl: string | null = null;
    fetchVisualAssetBlobUrl(visual.image_url, accessToken ?? null)
      .then((url) => {
        if (!active) {
          URL.revokeObjectURL(url);
          return;
        }
        objectUrl = url;
        setSrc(url);
        setFailed(false);
      })
      .catch(() => {
        if (active) setFailed(true);
      });

    return () => {
      active = false;
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
      }
    };
  }, [visual.image_data_url, visual.image_url, accessToken]);

  if (failed) {
    return (
      <div className="visual-card-placeholder">
        <span>Preview unavailable</span>
      </div>
    );
  }
  if (!src) {
    return (
      <div className="visual-card-placeholder">
        <span>Loading visual…</span>
      </div>
    );
  }

  return (
    <button
      type="button"
      className="visual-img-btn"
      onClick={() => onZoom(src, visual)}
      title="Click to enlarge figure"
    >
      <img
        src={src}
        alt={visual.caption || visual.paper_title || "Paper figure"}
        className="visual-card-img"
        loading="lazy"
      />
    </button>
  );
}

export function VisualGallery({ visuals, accessToken, onOpenPaper }: VisualGalleryProps) {
  const [zoomed, setZoomed] = useState<{ src: string; visual: VisualEvidence } | null>(null);

  if (!visuals || visuals.length === 0) return null;

  return (
    <section className="answer-section visual-gallery-section" aria-label="Figures and graphs">
      <div className="section-heading-row">
        <div className="section-label">Figures, Graphs &amp; Visual Evidence</div>
        <span className="summary-stat">
          {visuals.length} {visuals.length === 1 ? "visual" : "visuals"}
        </span>
      </div>

      <div className="visual-gallery-grid">
        {visuals.map((visual, idx) => {
          const kindLabel = KIND_LABELS[visual.kind] ?? "Visual";
          const pillTone =
            visual.kind === "figure_page" || visual.kind === "generated_plot"
              ? "graph_page"
              : "figure";
          return (
            <figure
              key={`${visual.paper_id}-${visual.asset_id}-${idx}`}
              className="visual-card"
            >
              <VisualCardImage
                visual={visual}
                accessToken={accessToken}
                onZoom={(src, v) => setZoomed({ src, visual: v })}
              />
              <figcaption className="visual-card-meta">
                <div className="visual-card-badges">
                  <span className={`visual-kind-pill ${pillTone}`}>{kindLabel}</span>
                  {visual.page_number > 0 && visual.kind !== "generated_plot" && (
                    <span className="visual-page-pill">Page {visual.page_number}</span>
                  )}
                </div>
                {visual.caption && <p className="visual-caption">{visual.caption}</p>}
                {visual.relevance_note && (
                  <p className="visual-note">{visual.relevance_note}</p>
                )}
                {visual.paper_id && onOpenPaper && (
                  <button
                    type="button"
                    className="link-inline-btn visual-open-btn"
                    onClick={() =>
                      onOpenPaper(visual.paper_id, visual.paper_title || visual.paper_id)
                    }
                  >
                    Open {visual.paper_title || "source paper"} →
                  </button>
                )}
              </figcaption>
            </figure>
          );
        })}
      </div>

      {zoomed && (
        <div
          className="visual-lightbox-backdrop"
          role="dialog"
          aria-modal="true"
          aria-label="Enlarged figure preview"
          onClick={() => setZoomed(null)}
        >
          <div className="visual-lightbox-content" onClick={(e) => e.stopPropagation()}>
            <div className="visual-lightbox-header">
              <div>
                <strong>{zoomed.visual.paper_title || "Visual Evidence"}</strong>
                {zoomed.visual.page_number > 0 && zoomed.visual.kind !== "generated_plot" && (
                  <span className="muted-sm"> · Page {zoomed.visual.page_number}</span>
                )}
              </div>
              <button
                type="button"
                className="text-toggle-btn"
                onClick={() => setZoomed(null)}
              >
                Close
              </button>
            </div>
            <img
              src={zoomed.src}
              alt={zoomed.visual.caption || "Enlarged figure"}
              className="visual-lightbox-img"
            />
            {zoomed.visual.caption && (
              <p className="visual-lightbox-caption">{zoomed.visual.caption}</p>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

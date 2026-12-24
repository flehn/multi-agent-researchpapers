import type { PublicStudySummary } from "./api";

/** "A. Smith and others, 2025" */
export function paperByline(
  authors: string[] | undefined,
  year: number | string | null | undefined
): string {
  const names = authors ?? [];
  return [
    names.length > 2 ? `${names[0]} and others` : names.join(" and "),
    year ? String(year) : "",
  ]
    .filter(Boolean)
    .join(", ");
}

/** Where the original paper can be found outside this app. */
export function externalStudyLink(
  study: Pick<PublicStudySummary, "doi" | "arxiv_id" | "source_url">
): { label: string; href: string } | null {
  const doi = (study.doi ?? "").trim();
  if (doi) {
    const href = doi.startsWith("http") ? doi : `https://doi.org/${doi.replace(/^doi:\s*/i, "")}`;
    return { label: `DOI: ${doi.replace(/^https?:\/\/doi\.org\//i, "")}`, href };
  }
  const arxiv = (study.arxiv_id ?? "").trim();
  if (arxiv) {
    return { label: `arXiv:${arxiv}`, href: `https://arxiv.org/abs/${encodeURIComponent(arxiv)}` };
  }
  const src = (study.source_url ?? "").trim();
  if (src.startsWith("https://") || src.startsWith("http://")) {
    return { label: "Original paper", href: src };
  }
  return null;
}

/** The id in a shared link such as /paper/abc. */
export function paperIdFromPath(pathname: string): string | null {
  const id = /^\/paper\/([^/]+)\/*$/i.exec(pathname)?.[1];
  if (!id) return null;
  try {
    return decodeURIComponent(id).trim() || null;
  } catch {
    return null;
  }
}

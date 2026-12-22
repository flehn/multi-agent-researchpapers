import type { PaperDocumentView } from "./api";

/**
 * Text of the raw file for a non-PDF paper, or null when the document already has
 * parsed pages or full text to show. The raw file is only a last resort: fetching it
 * when it isn't needed would let a failed download hide a readable document.
 */
export async function loadRawTextFallback(
  doc: Pick<PaperDocumentView, "pages" | "full_text" | "has_raw_file">,
  fetchRawFile: () => Promise<{ blob: Blob }>
): Promise<string | null> {
  if (doc.pages.length > 0 || doc.full_text || !doc.has_raw_file) return null;
  const { blob } = await fetchRawFile();
  return blob.text();
}

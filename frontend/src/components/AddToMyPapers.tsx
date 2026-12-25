import { useState } from "react";
import { PaperMetadata, setInMyPapers } from "../lib/api";

/** Puts a library paper into the user's own list on the "My papers" page. */
export function AddToMyPapers({
  paper,
  accessToken,
  onAdded,
  className = "text-toggle-btn",
}: {
  paper: Pick<PaperMetadata, "paper_id" | "in_my_papers">;
  accessToken: string | null;
  onAdded?: () => Promise<void>;
  className?: string;
}) {
  const [state, setState] = useState<"idle" | "saving" | "added" | "failed">("idle");
  if (paper.in_my_papers || state === "added") {
    return <span className="my-papers-note">In my library</span>;
  }
  async function add() {
    setState("saving");
    try {
      await setInMyPapers(paper.paper_id, true, accessToken);
      setState("added");
      await onAdded?.();
    } catch {
      setState("failed");
    }
  }
  return (
    <button
      type="button"
      className={className}
      disabled={state === "saving"}
      onClick={() => void add()}
    >
      {state === "failed" ? "Not added, try again" : "Add to my library"}
    </button>
  );
}

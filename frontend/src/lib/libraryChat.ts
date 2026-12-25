/** Wording of the chat beside My library: what its questions search, and what to ask. */

export interface LibraryChatScopeInput {
  /** Papers the questions are narrowed to; empty for all of the project, or the library. */
  picked: string[];
  titleOf: (paperId: string) => string | undefined;
  /** The project open in My library. */
  project: { name: string; paper_ids: string[] } | null;
  /** The project's chat was switched to the whole library (on the Chat page). */
  wholeLibrary: boolean;
  /** The claim of a fact loaded into the chat. */
  factClaim: string | null;
}

export interface LibraryChatScope {
  /** Follows "Searching ", e.g. "the 8 papers in Agents". */
  scope: string;
  /** "widen": back to all of the project or library; "project": back to only the project. */
  change: "widen" | "project" | null;
  changeLabel: string;
  emptyHint: string;
  placeholder: string;
}

export function libraryChatScope(input: LibraryChatScopeInput): LibraryChatScope {
  const { picked, project, factClaim } = input;
  const projectPapers = project?.paper_ids.length ?? 0;
  // A project without papers searches the whole library, as its chat on the Chat page does.
  const wholeLibrary = !project || projectPapers === 0 || input.wholeLibrary;
  const title = picked.length === 1 ? input.titleOf(picked[0]) : undefined;
  const scope =
    picked.length === 1
      ? title
        ? `\u201c${title}\u201d`
        : "the chosen paper"
      : picked.length > 1
        ? `${picked.length} chosen papers`
        : wholeLibrary
          ? "the whole library"
          : `the ${projectPapers} ${projectPapers === 1 ? "paper" : "papers"} in ${project.name}`;
  const change =
    picked.length > 0 ? "widen" : project && projectPapers > 0 && input.wholeLibrary ? "project" : null;
  return {
    scope,
    change,
    changeLabel:
      change === "project"
        ? `Search only ${project?.name}`
        : project
          ? "Search the whole project"
          : "Search the whole library",
    emptyHint: factClaim
      ? `Ask a question about the fact \u201c${factClaim}\u201d.`
      : picked.length === 1
        ? "Ask a question about this paper."
        : project
          ? `Ask a question about the papers in ${project.name}.`
          : "Ask a question about the papers in the library.",
    placeholder:
      picked.length === 1
        ? "Ask about this paper..."
        : project
          ? // Short: the line above names the project, and long names wrap in the field.
            "Ask about this project..."
          : "Ask about the papers...",
  };
}

import type { AnswerSufficiencyDecision, SuggestedAction } from "../lib/api";

interface SuggestedActionsBarProps {
  decision?: AnswerSufficiencyDecision | null;
  disabled?: boolean;
  onSelectAction: (action: SuggestedAction) => void;
}

function GlobeIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="9.5" />
      <path d="M2.5 12h19" />
      <path d="M12 2.5a14.5 14.5 0 0 1 0 19a14.5 14.5 0 0 1 0-19" />
    </svg>
  );
}

function AcademicBookIcon() {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20" />
      <path d="M9 7h6" />
      <path d="M9 11h4" />
    </svg>
  );
}

export function SuggestedActionsBar({
  decision,
  disabled = false,
  onSelectAction,
}: SuggestedActionsBarProps) {
  const actions = decision?.suggested_actions ?? [];
  if (actions.length === 0) {
    return null;
  }

  const heading = decision?.missing_from_library
    ? "Not found in your library — continue searching externally:"
    : !decision?.sufficient
      ? "Want a more complete answer? Try searching externally:"
      : "Explore additional sources:";

  return (
    <div
      className="suggested-actions-bar"
      role="region"
      aria-label="Suggested follow-up search actions"
    >
      <div className="suggested-actions-header">
        <span className="suggested-actions-kicker">{heading}</span>
      </div>
      <div className="suggested-actions-buttons">
        {actions.map((action) => {
          const isWeb = action.kind === "search_internet";
          return (
            <button
              key={action.action_id}
              type="button"
              className={`suggested-action-btn ${isWeb ? "is-web" : "is-academic"}`}
              disabled={disabled}
              onClick={() => onSelectAction(action)}
              title={action.description || action.label}
              data-action-kind={action.kind}
            >
              <span className="suggested-action-icon">
                {isWeb ? <GlobeIcon /> : <AcademicBookIcon />}
              </span>
              <span className="suggested-action-copy">
                <span className="suggested-action-label">{action.label}</span>
                {action.description && (
                  <span className="suggested-action-desc">{action.description}</span>
                )}
              </span>
              <span className="suggested-action-arrow" aria-hidden="true">
                →
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

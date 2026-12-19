import { useEffect, useState } from "react";
import { AdminUsersPanel } from "./AdminUsersPanel";
import { AgentLoopVisualizer } from "./AgentLoopVisualizer";
import { ArchitecturePage } from "./ArchitecturePage";
import { MessageQueuesPage } from "./MessageQueuesPage";
import { ObservabilityDashboard } from "./ObservabilityDashboard";
import { RagEvalsPage } from "./RagEvalsPage";

export type AdminSection =
  | "agent_loops"
  | "observability"
  | "rag_evals"
  | "architecture"
  | "queues"
  | "users";

interface Props {
  accessToken: string | null;
  cognitoReady: boolean;
  currentUserId?: string;
  apiErrorCount: number;
  initialSection?: AdminSection;
  onSectionChange?: (section: AdminSection) => void;
  onOpenPaper: (paperId: string) => void;
}

const ADMIN_TABS: Array<{ id: AdminSection; label: string; subtitle: string }> = [
  {
    id: "agent_loops",
    label: "Agent Loops",
    subtitle: "Per-agent loop iterations, context size & tool lineage",
  },
  {
    id: "observability",
    label: "Observability",
    subtitle: "Traces, CloudWatch logs, decisions & crawls",
  },
  {
    id: "rag_evals",
    label: "RAG Evals",
    subtitle: "Hybrid search, reranker & index audit",
  },
  {
    id: "architecture",
    label: "Architecture",
    subtitle: "Interactive AWS & OpenSearch system flow",
  },
  {
    id: "queues",
    label: "Message Queues",
    subtitle: "SQS, DLQ, SNS/EventBridge & event schemas",
  },
  {
    id: "users",
    label: "Users & Access",
    subtitle: "Promote users to admins & audit access",
  },
];

export function AdminPanel({
  accessToken,
  cognitoReady,
  currentUserId,
  apiErrorCount,
  initialSection = "agent_loops",
  onSectionChange,
  onOpenPaper,
}: Props) {
  const [section, setSection] = useState<AdminSection>(initialSection);

  useEffect(() => {
    setSection(initialSection);
  }, [initialSection]);

  const handleSelect = (next: AdminSection) => {
    setSection(next);
    onSectionChange?.(next);
  };

  return (
    <div className="admin-shell">
      <div className="admin-subnav" role="tablist" aria-label="Admin Console sections">
        <div className="admin-subnav-brand">
          <span className="admin-shield-dot" aria-hidden="true" />
          <strong>Admin Console</strong>
        </div>
        <div className="admin-subnav-tabs">
          {ADMIN_TABS.map((tab) => {
            const active = section === tab.id;
            return (
              <button
                key={tab.id}
                id={`admin-tab-${tab.id}`}
                type="button"
                role="tab"
                aria-selected={active}
                className={active ? "admin-subnav-btn active" : "admin-subnav-btn"}
                onClick={() => handleSelect(tab.id)}
                title={tab.subtitle}
              >
                <span>{tab.label}</span>
                {tab.id === "observability" && apiErrorCount > 0 && (
                  <span className="err-badge">{apiErrorCount}</span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      <div className="admin-body">
        {section === "agent_loops" && <AgentLoopVisualizer accessToken={accessToken} />}
        {section === "observability" && (
          <ObservabilityDashboard accessToken={accessToken} cognitoReady={cognitoReady} />
        )}
        {section === "rag_evals" && (
          <RagEvalsPage
            accessToken={accessToken}
            cognitoReady={cognitoReady}
            onOpenPaper={onOpenPaper}
          />
        )}
        {section === "architecture" && <ArchitecturePage />}
        {section === "queues" && <MessageQueuesPage accessToken={accessToken} />}
        {section === "users" && (
          <AdminUsersPanel accessToken={accessToken} currentUserId={currentUserId} />
        )}
      </div>
    </div>
  );
}

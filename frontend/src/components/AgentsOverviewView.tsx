import { useMemo, useState } from "react";
import {
  AgentDefinitionSpec,
  AgentRole,
  AgentSkillSpec,
  AgentToolCategory,
  AgentsOverviewResponse,
  ExecutionTraceRecord,
} from "../lib/api";

interface Props {
  overview: AgentsOverviewResponse | null;
  loading: boolean;
  error: string | null;
  traces: ExecutionTraceRecord[];
  traceCountByAgent: Record<string, { total: number; issues: number }>;
  search: string;
  roleFilter: "all" | AgentRole;
  onSelectTracesForAgent: (agentId: string) => void;
  onRefresh: () => void;
}

const ROLE_LABELS: Record<AgentRole, string> = {
  orchestrator: "Orchestrator",
  specialist: "Specialist",
  pipeline: "Pipeline",
  control_plane: "Control Plane",
};

const ROLE_PILL_CLASS: Record<AgentRole, string> = {
  orchestrator: "skill-activated",
  specialist: "tool",
  pipeline: "middleware",
  control_plane: "decision",
};

const CATEGORY_LABELS: Record<AgentToolCategory, string> = {
  library: "Library & Q&A",
  ingestion: "Ingestion",
  subagent: "Subagent",
  vended: "Strands Vended",
  mcp: "External MCP",
  control_plane: "Decision API",
  pipeline: "Pipeline",
};

const CATEGORY_PILL_CLASS: Record<AgentToolCategory, string> = {
  library: "tool",
  ingestion: "middleware",
  subagent: "skill-activated",
  vended: "skill",
  mcp: "thinking",
  control_plane: "decision",
  pipeline: "middleware",
};

function formatLimitKey(key: string): string {
  return key
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

export function AgentsOverviewView({
  overview,
  loading,
  error,
  traceCountByAgent,
  search,
  roleFilter,
  onSelectTracesForAgent,
  onRefresh,
}: Props) {
  const [viewMode, setViewMode] = useState<"agents" | "skills">("agents");
  const [selectedAgentId, setSelectedAgentId] = useState<string | null>(null);
  const [toolCategoryFilter, setToolCategoryFilter] = useState<"all" | AgentToolCategory>("all");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const agents = overview?.agents ?? [];
  const skills = overview?.skills ?? [];

  const skillsByName = useMemo(() => {
    const map = new Map<string, AgentSkillSpec>();
    for (const s of skills) {
      map.set(s.name, s);
    }
    return map;
  }, [skills]);

  const filteredAgents = useMemo(() => {
    const q = search.trim().toLowerCase();
    return agents.filter((agent) => {
      if (roleFilter !== "all" && agent.role !== roleFilter) return false;
      if (!q) return true;
      const toolsText = agent.tools.map((t) => `${t.name} ${t.description} ${t.category}`).join(" ");
      const skillsText = agent.skill_names
        .map((n) => {
          const sk = skillsByName.get(n);
          return sk ? `${sk.name} ${sk.description}` : n;
        })
        .join(" ");
      const hay =
        `${agent.agent_id} ${agent.display_name} ${agent.role} ${agent.summary} ${agent.model_id} ${agent.provider} ${agent.actions.join(" ")} ${agent.system_prompt} ${toolsText} ${skillsText}`.toLowerCase();
      return hay.includes(q);
    });
  }, [agents, roleFilter, search, skillsByName]);

  const filteredSkills = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return skills;
    return skills.filter((sk) => {
      const hay =
        `${sk.name} ${sk.description} ${sk.instructions} ${sk.allowed_tools.join(" ")} ${sk.attached_agents.join(" ")} ${sk.source}`.toLowerCase();
      return hay.includes(q);
    });
  }, [skills, search]);

  const selectedAgent: AgentDefinitionSpec | null = useMemo(
    () =>
      filteredAgents.find((a) => a.agent_id === selectedAgentId) ??
      filteredAgents[0] ??
      null,
    [filteredAgents, selectedAgentId]
  );

  const selectedAgentTools = selectedAgent?.tools ?? [];
  const selectedAgentCategories = useMemo(() => {
    const counts = new Map<AgentToolCategory, number>();
    for (const tool of selectedAgentTools) {
      counts.set(tool.category, (counts.get(tool.category) ?? 0) + 1);
    }
    return Array.from(counts.entries());
  }, [selectedAgentTools]);

  const visibleTools = useMemo(() => {
    const nonMcp = selectedAgentTools.filter((t) => t.category !== "mcp");
    const mcp = selectedAgentTools.filter((t) => t.category === "mcp");
    if (toolCategoryFilter === "all") {
      return { primary: nonMcp, mcp };
    }
    if (toolCategoryFilter === "mcp") {
      return { primary: [], mcp };
    }
    return {
      primary: selectedAgentTools.filter((t) => t.category === toolCategoryFilter),
      mcp: [],
    };
  }, [selectedAgentTools, toolCategoryFilter]);

  const selectedAgentSkills = useMemo(() => {
    if (!selectedAgent) return [];
    return selectedAgent.skill_names
      .map((name) => skillsByName.get(name))
      .filter((sk): sk is AgentSkillSpec => Boolean(sk));
  }, [selectedAgent, skillsByName]);

  async function handleCopy(key: string, text: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => {
        setCopiedKey((curr) => (curr === key ? null : curr));
      }, 1800);
    } catch {
      // Clipboard may be unavailable in non-HTTPS contexts
    }
  }

  function jumpToAgent(agentId: string) {
    setViewMode("agents");
    setSelectedAgentId(agentId);
    setToolCategoryFilter("all");
  }

  if (loading && !overview) {
    return (
      <div className="agents-empty-panel">
        <p className="muted">Loading registered agents, tools, prompts, and skills…</p>
      </div>
    );
  }

  if (error && !overview) {
    return (
      <div className="agents-empty-panel">
        <div className="banner-error">{error}</div>
        <button type="button" className="btn secondary" onClick={onRefresh}>
          Retry loading agents
        </button>
      </div>
    );
  }

  const totalEnabledAgents = agents.filter((a) => a.enabled).length;
  const totalUniqueTools = new Set(agents.flatMap((a) => a.tools.map((t) => t.name))).size;

  return (
    <div className="agents-overview-root">
      <div className="agents-overview-bar">
        <div className="seg-group" role="tablist" aria-label="Agent catalog view">
          <button
            type="button"
            className={viewMode === "agents" ? "seg-btn active" : "seg-btn"}
            onClick={() => setViewMode("agents")}
          >
            Agents Roster ({filteredAgents.length})
          </button>
          <button
            type="button"
            className={viewMode === "skills" ? "seg-btn active" : "seg-btn"}
            onClick={() => setViewMode("skills")}
          >
            Skills Library ({filteredSkills.length})
          </button>
        </div>

        <div className="agents-overview-summary-pills">
          <span className="layer-pill skill-activated">
            {totalEnabledAgents}/{agents.length} enabled
          </span>
          <span className="layer-pill tool">{totalUniqueTools} unique tools</span>
          <span className="layer-pill skill">{skills.length} bundled/loaded skills</span>
        </div>
      </div>

      {viewMode === "agents" ? (
        <div className="obs-split agents-split">
          <div className="trace-list agent-roster-list">
            {filteredAgents.length === 0 ? (
              <p className="muted">No agents match your current filter or search.</p>
            ) : (
              filteredAgents.map((agent) => {
                const stats = traceCountByAgent[agent.agent_id] ?? { total: 0, issues: 0 };
                const enabledToolsCount = agent.tools.filter((t) => t.enabled).length;
                const isSelected = selectedAgent?.agent_id === agent.agent_id;
                return (
                  <button
                    key={agent.agent_id}
                    type="button"
                    className={isSelected ? "trace-row agent-roster-row active" : "trace-row agent-roster-row"}
                    onClick={() => {
                      setSelectedAgentId(agent.agent_id);
                      setToolCategoryFilter("all");
                    }}
                  >
                    <div className="trace-row-top">
                      <span className={`layer-pill ${ROLE_PILL_CLASS[agent.role]}`}>
                        {ROLE_LABELS[agent.role]}
                      </span>
                      <span className={`status-pill ${agent.enabled ? "ok" : "rejected"}`}>
                        {agent.enabled ? "enabled" : "disabled"}
                      </span>
                      <span className="muted-sm">{stats.total} traces</span>
                    </div>
                    <div className="agent-roster-name">{agent.display_name}</div>
                    <code className="agent-roster-id">{agent.agent_id}</code>
                    <div className="agent-roster-summary">{agent.summary}</div>
                    <div className="trace-row-meta">
                      <span className="agent-roster-model" title={agent.model_id}>
                        {agent.model_id || "—"}
                      </span>
                      <span>
                        {enabledToolsCount} tools
                        {agent.skill_names.length > 0 ? ` · ${agent.skill_names.length} skills` : ""}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>

          <div className="trace-detail agent-inspector-detail">
            {!selectedAgent ? (
              <p className="muted">Select an agent on the left to inspect its tools, prompt, and skills.</p>
            ) : (
              <>
                <div className="trace-detail-head">
                  <div>
                    <div className="agent-detail-title-row">
                      <h3>{selectedAgent.display_name}</h3>
                      <code className="action-tag">{selectedAgent.agent_id}</code>
                      <span className={`layer-pill ${ROLE_PILL_CLASS[selectedAgent.role]}`}>
                        {ROLE_LABELS[selectedAgent.role]}
                      </span>
                      <span className={`status-pill ${selectedAgent.enabled ? "ok" : "rejected"}`}>
                        {selectedAgent.enabled ? "enabled" : "disabled"}
                      </span>
                    </div>
                    <p className="agent-detail-summary">{selectedAgent.summary}</p>
                  </div>
                  <button
                    type="button"
                    className="btn secondary btn-sm"
                    onClick={() => onSelectTracesForAgent(selectedAgent.agent_id)}
                  >
                    View traces ({traceCountByAgent[selectedAgent.agent_id]?.total ?? 0}) →
                  </button>
                </div>

                {/* Model, Invocation & Runtime Configuration Grid */}
                <div className="agent-meta-grid">
                  <div className="agent-meta-card">
                    <span className="agent-meta-label">Model &amp; Provider</span>
                    <div className="agent-meta-val">
                      <code>{selectedAgent.model_id || "—"}</code>
                      {selectedAgent.provider && (
                        <span className="layer-pill">{selectedAgent.provider}</span>
                      )}
                    </div>
                    {selectedAgent.fallback_model_id && (
                      <div className="muted-sm">
                        Fallback: <code>{selectedAgent.fallback_model_id}</code>
                      </div>
                    )}
                    {selectedAgent.secondary_model_id && (
                      <div className="muted-sm">
                        Paired model: <code>{selectedAgent.secondary_model_id}</code>
                      </div>
                    )}
                  </div>

                  <div className="agent-meta-card">
                    <span className="agent-meta-label">Actions &amp; Entrypoints</span>
                    <div className="agent-pill-wrap">
                      {selectedAgent.actions.map((act) => (
                        <span key={act} className="action-tag agent-chip">
                          {act}
                        </span>
                      ))}
                    </div>
                    {selectedAgent.invoked_by.length > 0 && (
                      <div className="muted-sm">
                        Invoked by: {selectedAgent.invoked_by.join(" · ")}
                      </div>
                    )}
                  </div>

                  <div className="agent-meta-card">
                    <span className="agent-meta-label">Plugins &amp; Memory</span>
                    <div className="agent-pill-wrap">
                      {selectedAgent.plugins.length > 0 ? (
                        selectedAgent.plugins.map((pl) => (
                          <span key={pl} className="layer-pill middleware">
                            {pl}
                          </span>
                        ))
                      ) : (
                        <span className="muted-sm">None</span>
                      )}
                    </div>
                  </div>

                  <div className="agent-meta-card">
                    <span className="agent-meta-label">Runtime Limits</span>
                    <dl className="agent-limits-dl">
                      {Object.entries(selectedAgent.limits).map(([k, v]) => (
                        <div key={k} className="agent-limit-row">
                          <dt>{formatLimitKey(k)}</dt>
                          <dd>{String(v)}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                </div>

                {/* Tools Section */}
                <details className="detail-section trace-inspector-panel" open>
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Tools &amp; Capabilities ({selectedAgent.tools.filter((t) => t.enabled).length} active
                      {selectedAgent.tools.some((t) => !t.enabled)
                        ? ` / ${selectedAgent.tools.length} total`
                        : ""}
                      )
                    </span>
                    <span className="trace-panel-meta">
                      {selectedAgentCategories.map(([cat, count]) => (
                        <span key={cat} className={`layer-pill ${CATEGORY_PILL_CLASS[cat]}`}>
                          {CATEGORY_LABELS[cat]}: {count}
                        </span>
                      ))}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedAgentCategories.length > 1 && (
                      <div className="agent-filter-chips">
                        <button
                          type="button"
                          className={toolCategoryFilter === "all" ? "chip-btn active" : "chip-btn"}
                          onClick={() => setToolCategoryFilter("all")}
                        >
                          All ({selectedAgentTools.length})
                        </button>
                        {selectedAgentCategories.map(([cat, count]) => (
                          <button
                            key={cat}
                            type="button"
                            className={toolCategoryFilter === cat ? "chip-btn active" : "chip-btn"}
                            onClick={() => setToolCategoryFilter(cat)}
                          >
                            {CATEGORY_LABELS[cat]} ({count})
                          </button>
                        ))}
                      </div>
                    )}

                    {visibleTools.primary.length > 0 && (
                      <div className="agent-tools-grid">
                        {visibleTools.primary.map((tool) => (
                          <div
                            key={tool.name}
                            className={`agent-tool-card ${tool.enabled ? "" : "is-disabled"}`}
                          >
                            <div className="agent-tool-head">
                              <code className="trace-skill-name">{tool.name}</code>
                              <span className={`layer-pill ${CATEGORY_PILL_CLASS[tool.category]}`}>
                                {CATEGORY_LABELS[tool.category]}
                              </span>
                              {!tool.enabled && (
                                <span className="status-pill rejected">disabled</span>
                              )}
                            </div>
                            <p className="agent-tool-desc">{tool.description}</p>
                            {!tool.enabled && tool.disabled_reason && (
                              <div className="muted-sm">Reason: {tool.disabled_reason}</div>
                            )}
                            {tool.delegates_to_agent && (
                              <button
                                type="button"
                                className="link-inline-btn agent-delegate-btn"
                                onClick={() => jumpToAgent(tool.delegates_to_agent!)}
                              >
                                Delegates to {tool.delegates_to_agent} →
                              </button>
                            )}
                          </div>
                        ))}
                      </div>
                    )}

                    {visibleTools.mcp.length > 0 && (
                      <details
                        className="agent-mcp-group"
                        open={toolCategoryFilter === "mcp"}
                      >
                        <summary>
                          External Academic Search MCP Tools ({visibleTools.mcp.length} from{" "}
                          <code>openags/paper-search-mcp</code>)
                          {visibleTools.mcp.every((t) => !t.enabled) && " · disabled"}
                        </summary>
                        <div className="agent-mcp-pills">
                          {visibleTools.mcp.map((tool) => (
                            <span
                              key={tool.name}
                              className={`topic-tag ${tool.enabled ? "" : "is-muted"}`}
                              title={tool.description}
                            >
                              {tool.name}
                            </span>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                </details>

                {/* System Prompt Section */}
                <details className="detail-section trace-inspector-panel" open>
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">System Prompt</span>
                    <span className="trace-panel-meta">
                      <span className="layer-pill">
                        {selectedAgent.system_prompt.length.toLocaleString()} chars
                      </span>
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    <div className="trace-panel-actions">
                      <span className="muted-sm">
                        Live base prompt loaded from backend source code
                      </span>
                      <button
                        type="button"
                        className="text-toggle-btn"
                        onClick={() =>
                          void handleCopy(
                            `prompt:${selectedAgent.agent_id}`,
                            selectedAgent.system_prompt
                          )
                        }
                      >
                        {copiedKey === `prompt:${selectedAgent.agent_id}`
                          ? "Copied!"
                          : "Copy prompt"}
                      </button>
                    </div>
                    <pre className="code-block trace-system-prompt agent-prompt-block">
                      {selectedAgent.system_prompt || "(no prompt configured)"}
                    </pre>
                    {selectedAgent.dynamic_prompt_notes.length > 0 && (
                      <div className="agent-dynamic-notes">
                        <strong>Dynamic Runtime Prompt Additions:</strong>
                        <ul>
                          {selectedAgent.dynamic_prompt_notes.map((note, idx) => (
                            <li key={idx}>{note}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </details>

                {/* Skills Section */}
                <details
                  className="detail-section trace-inspector-panel"
                  open={selectedAgentSkills.length > 0}
                >
                  <summary className="trace-panel-summary">
                    <span className="trace-panel-title">
                      Skills ({selectedAgentSkills.length})
                    </span>
                    <span className="trace-panel-meta">
                      {selectedAgentSkills.length > 0 ? (
                        <span className="layer-pill skill">
                          {selectedAgentSkills.length} loaded
                        </span>
                      ) : (
                        <span className="muted-sm">prompt-driven</span>
                      )}
                    </span>
                  </summary>
                  <div className="trace-panel-body">
                    {selectedAgent.skill_notes && (
                      <p className="muted-sm" style={{ margin: 0 }}>
                        {selectedAgent.skill_notes}
                      </p>
                    )}
                    {selectedAgentSkills.length > 0 && (
                      <div className="trace-skills-grid">
                        {selectedAgentSkills.map((skill) => (
                          <div key={skill.name} className="trace-skill-card">
                            <div className="trace-skill-head">
                              <code className="trace-skill-name">{skill.name}</code>
                              <span className="layer-pill skill">SKILL.md</span>
                              {skill.source && (
                                <span className="muted-sm trace-skill-source">{skill.source}</span>
                              )}
                            </div>
                            {skill.description && (
                              <p className="trace-skill-desc">{skill.description}</p>
                            )}
                            {skill.allowed_tools.length > 0 && (
                              <div className="trace-skill-tools">
                                <span className="muted-sm">Allowed tools:</span>
                                {skill.allowed_tools.map((toolName) => (
                                  <span key={toolName} className="topic-tag">
                                    {toolName}
                                  </span>
                                ))}
                              </div>
                            )}
                            {skill.instructions && (
                              <details className="trace-skill-instructions">
                                <summary>
                                  View full skill instructions (
                                  {skill.instructions.length.toLocaleString()} chars)
                                </summary>
                                <div className="trace-panel-actions" style={{ marginTop: "0.4rem" }}>
                                  <span className="muted-sm">SKILL.md body</span>
                                  <button
                                    type="button"
                                    className="text-toggle-btn"
                                    onClick={() =>
                                      void handleCopy(`skill:${skill.name}`, skill.instructions)
                                    }
                                  >
                                    {copiedKey === `skill:${skill.name}` ? "Copied!" : "Copy skill"}
                                  </button>
                                </div>
                                <pre className="code-block">{skill.instructions}</pre>
                              </details>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </details>
              </>
            )}
          </div>
        </div>
      ) : (
        <div className="skills-library-grid">
          {filteredSkills.length === 0 ? (
            <p className="muted">No loaded skills match your search.</p>
          ) : (
            filteredSkills.map((skill) => (
              <div key={skill.name} className="trace-skill-card skill-library-card">
                <div className="trace-skill-head">
                  <code className="trace-skill-name">{skill.name}</code>
                  <span className="layer-pill skill">AgentSkill</span>
                  {skill.attached_agents.map((aid) => (
                    <button
                      key={aid}
                      type="button"
                      className="link-inline-btn skill-agent-link"
                      onClick={() => jumpToAgent(aid)}
                    >
                      Used by {aid} →
                    </button>
                  ))}
                  {skill.source && (
                    <span className="muted-sm trace-skill-source">{skill.source}</span>
                  )}
                </div>
                {skill.description && <p className="trace-skill-desc">{skill.description}</p>}
                {skill.allowed_tools.length > 0 && (
                  <div className="trace-skill-tools">
                    <span className="muted-sm">Allowed tools:</span>
                    {skill.allowed_tools.map((toolName) => (
                      <span key={toolName} className="topic-tag">
                        {toolName}
                      </span>
                    ))}
                  </div>
                )}
                {skill.instructions && (
                  <details className="trace-skill-instructions">
                    <summary>
                      View full SKILL.md instructions ({skill.instructions.length.toLocaleString()}{" "}
                      chars)
                    </summary>
                    <div className="trace-panel-actions" style={{ marginTop: "0.4rem" }}>
                      <span className="muted-sm">SKILL.md body</span>
                      <button
                        type="button"
                        className="text-toggle-btn"
                        onClick={() =>
                          void handleCopy(`lib-skill:${skill.name}`, skill.instructions)
                        }
                      >
                        {copiedKey === `lib-skill:${skill.name}` ? "Copied!" : "Copy skill"}
                      </button>
                    </div>
                    <pre className="code-block">{skill.instructions}</pre>
                  </details>
                )}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}

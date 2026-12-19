import { useState } from "react";
import {
  ContextBudgetSnapshot,
  GoalCompletionSummary,
  ModelTodoItem,
} from "../lib/api";

export interface CtxArchiveRecord {
  key: string;
  summary: string;
  value: unknown;
  updatedAtMs?: number;
  compactionIndex?: number;
}

export interface ConversationContextSummary {
  messageCount: number;
  roles: Record<string, number>;
  manager?: string;
  hasSummary: boolean;
}

export interface ParsedModelContextAndGoals {
  budget: ContextBudgetSnapshot | null;
  todos: ModelTodoItem[];
  ctxArchive: CtxArchiveRecord[];
  conversation: ConversationContextSummary | null;
  goalCompletion: GoalCompletionSummary | null;
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return val !== null && typeof val === "object" && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function parseBudget(raw: unknown): ContextBudgetSnapshot | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const used = Number(obj.tokens_used);
  const limit = Number(obj.context_window_limit);
  if (!Number.isFinite(used) || !Number.isFinite(limit) || limit <= 0) return null;
  const pct = Number.isFinite(Number(obj.utilization_pct))
    ? Number(obj.utilization_pct)
    : Math.round((used / limit) * 1000) / 10;
  const remaining = Number.isFinite(Number(obj.remaining_tokens))
    ? Number(obj.remaining_tokens)
    : Math.max(0, limit - used);
  return {
    tokens_used: used,
    context_window_limit: limit,
    utilization_pct: pct,
    remaining_tokens: remaining,
    turn: Number.isFinite(Number(obj.turn)) ? Number(obj.turn) : 0,
    max_turns: Number.isFinite(Number(obj.max_turns)) ? Number(obj.max_turns) : 0,
    deep_mode: Boolean(obj.deep_mode),
    advisory_threshold_pct: Number.isFinite(Number(obj.advisory_threshold_pct))
      ? Number(obj.advisory_threshold_pct)
      : 70,
    auto_compaction_threshold_pct: Number.isFinite(Number(obj.auto_compaction_threshold_pct))
      ? Number(obj.auto_compaction_threshold_pct)
      : 85,
    message_count: Number.isFinite(Number(obj.message_count))
      ? Number(obj.message_count)
      : undefined,
    ctx_archive_index: asRecord(obj.ctx_archive_index) as Record<string, string> | undefined,
  };
}

function parseTodos(raw: unknown): ModelTodoItem[] {
  if (!Array.isArray(raw)) return [];
  const items: ModelTodoItem[] = [];
  for (const entry of raw) {
    const obj = asRecord(entry);
    if (!obj) continue;
    const content = String(obj.content ?? obj.activeForm ?? "").trim();
    if (!content) continue;
    items.push({
      content,
      activeForm: typeof obj.activeForm === "string" ? obj.activeForm.trim() : undefined,
      status: String(obj.status ?? "pending").trim().toLowerCase(),
    });
  }
  return items;
}

function parseCtxArchive(raw: unknown): CtxArchiveRecord[] {
  const obj = asRecord(raw);
  if (!obj) return [];
  const entries: CtxArchiveRecord[] = [];
  for (const [key, entry] of Object.entries(obj)) {
    const rec = asRecord(entry);
    if (rec && "value" in rec) {
      entries.push({
        key,
        summary:
          typeof rec.summary === "string" && rec.summary.trim()
            ? rec.summary.trim()
            : typeof rec.value === "string"
              ? rec.value.slice(0, 140)
              : JSON.stringify(rec.value).slice(0, 140),
        value: rec.value,
        updatedAtMs: Number.isFinite(Number(rec.updated_at_ms))
          ? Number(rec.updated_at_ms)
          : undefined,
        compactionIndex: Number.isFinite(Number(rec.compaction_index))
          ? Number(rec.compaction_index)
          : undefined,
      });
    } else {
      entries.push({
        key,
        summary:
          typeof entry === "string" ? entry.slice(0, 140) : JSON.stringify(entry).slice(0, 140),
        value: entry,
      });
    }
  }
  // Surface user-authored archived findings before internal workspace pointers
  entries.sort((a, b) => {
    const aInternal = a.key.startsWith("_") ? 1 : 0;
    const bInternal = b.key.startsWith("_") ? 1 : 0;
    if (aInternal !== bInternal) return aInternal - bInternal;
    return (b.updatedAtMs ?? 0) - (a.updatedAtMs ?? 0);
  });
  return entries;
}

function parseConversation(raw: unknown): ConversationContextSummary | null {
  const obj = asRecord(raw);
  if (!obj) return null;
  const messageCount = Number(obj.message_count);
  if (!Number.isFinite(messageCount)) return null;
  const rawRoles = asRecord(obj.roles) ?? {};
  const roles: Record<string, number> = {};
  for (const [k, v] of Object.entries(rawRoles)) {
    const n = Number(v);
    if (Number.isFinite(n)) roles[k] = n;
  }
  return {
    messageCount,
    roles,
    manager: typeof obj.manager === "string" ? obj.manager : undefined,
    hasSummary: Boolean(obj.has_summary),
  };
}

export function extractModelContextAndGoals(
  sessionState: Record<string, unknown>,
  liveContextBudget: ContextBudgetSnapshot | null,
  goalCompletion: GoalCompletionSummary | null
): ParsedModelContextAndGoals {
  const agentState = asRecord(sessionState.agent_state);
  const stateBudget = parseBudget(agentState?.context_budget);
  const budget = liveContextBudget ?? stateBudget;
  const todos = parseTodos(agentState?.todos);
  const ctxArchive = parseCtxArchive(agentState?.ctx_archive);
  const conversation = parseConversation(sessionState.conversation);
  return {
    budget,
    todos,
    ctxArchive,
    conversation,
    goalCompletion,
  };
}

export function formatCompactTokens(tokens: number): string {
  if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(2)}M`;
  if (tokens >= 10_000) return `${(tokens / 1_000).toFixed(1)}k`;
  if (tokens >= 1_000) return `${(tokens / 1_000).toFixed(1)}k`;
  return String(Math.round(tokens));
}

function contextTone(
  pct: number,
  advisoryPct: number,
  autoPct: number
): "normal" | "advisory" | "critical" {
  if (pct >= autoPct) return "critical";
  if (pct >= advisoryPct) return "advisory";
  return "normal";
}

function GoalStatusIcon({ status }: { status: string }) {
  if (status === "completed") {
    return (
      <span className="goal-dot completed" aria-label="Completed">
        <svg viewBox="0 0 12 12" width="9" height="9" fill="none">
          <path
            d="M2.5 6.3L4.9 8.7L9.5 3.5"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </span>
    );
  }
  if (status === "in_progress") {
    return <span className="goal-dot in-progress" aria-label="In progress" />;
  }
  return <span className="goal-dot pending" aria-label="Pending" />;
}

interface ModelContextGoalsStripProps {
  data: ParsedModelContextAndGoals;
  streaming: boolean;
  onInspectDetails: () => void;
}

export function ModelContextGoalsStrip({
  data,
  streaming,
  onInspectDetails,
}: ModelContextGoalsStripProps) {
  const [goalsExpanded, setGoalsExpanded] = useState(true);
  const { budget, todos, ctxArchive, conversation, goalCompletion } = data;

  const hasBudget = budget !== null;
  const hasGoals = todos.length > 0 || goalCompletion !== null;
  if (!hasBudget && !hasGoals && ctxArchive.length === 0) {
    return null;
  }

  const completedGoals = todos.filter((t) => t.status === "completed").length;
  const openGoals = todos.length - completedGoals;
  const advisoryPct = budget?.advisory_threshold_pct ?? 70;
  const autoPct = budget?.auto_compaction_threshold_pct ?? 85;
  const pct = budget ? Math.min(100, Math.max(0, budget.utilization_pct)) : 0;
  const tone = budget ? contextTone(budget.utilization_pct, advisoryPct, autoPct) : "normal";

  const userArchiveCount = ctxArchive.filter((c) => !c.key.startsWith("_")).length;

  return (
    <section className="model-hud" aria-label="Model context and current goals">
      {hasBudget && budget && (
        <button
          id="btn-context-hud"
          type="button"
          className={`context-hud-row tone-${tone}`}
          onClick={onInspectDetails}
          title="Open Context & Goals inspector"
        >
          <div className="context-hud-meta">
            <span className="context-hud-label">Context</span>
            <span className="context-hud-numbers">
              {formatCompactTokens(budget.tokens_used)} /{" "}
              {formatCompactTokens(budget.context_window_limit)}{" "}
              <span className="context-hud-pct">({budget.utilization_pct.toFixed(1)}%)</span>
            </span>
          </div>

          <div className="context-bar-track" aria-hidden="true">
            <div
              className={`context-bar-fill tone-${tone}`}
              style={{ width: `${Math.max(pct, pct > 0 ? 1.5 : 0)}%` }}
            />
            <span
              className="context-bar-tick advisory"
              style={{ left: `${advisoryPct}%` }}
              title={`Compaction advised at ${advisoryPct}%`}
            />
            <span
              className="context-bar-tick auto"
              style={{ left: `${autoPct}%` }}
              title={`Auto-compaction safety net at ${autoPct}%`}
            />
          </div>

          <div className="context-hud-pills">
            {budget.turn > 0 && budget.max_turns > 0 && (
              <span className="hud-pill">
                Turn {budget.turn}/{budget.max_turns}
              </span>
            )}
            {userArchiveCount > 0 && (
              <span className="hud-pill accent">
                {userArchiveCount} ctx archived
              </span>
            )}
            {conversation?.hasSummary && (
              <span className="hud-pill accent">Compacted</span>
            )}
            {tone !== "normal" && (
              <span className={`hud-pill ${tone}`}>
                {tone === "critical" ? "Auto-compact zone" : "Compact soon"}
              </span>
            )}
          </div>
        </button>
      )}

      {hasGoals && (
        <div className="goals-hud-card">
          <button
            id="btn-goals-hud-toggle"
            type="button"
            className="goals-hud-head"
            onClick={() => setGoalsExpanded((v) => !v)}
            aria-expanded={goalsExpanded}
          >
            <div className="goals-hud-title-row">
              <span className="context-hud-label">Model Goals</span>
              {todos.length > 0 && (
                <span className="goals-hud-count">
                  {completedGoals}/{todos.length} completed
                </span>
              )}
              {streaming && openGoals > 0 && <span className="live-tag">Active</span>}
              {goalCompletion && (
                <span
                  className={
                    goalCompletion.final_accomplished
                      ? "hud-pill verified"
                      : "hud-pill advisory"
                  }
                >
                  {goalCompletion.final_accomplished
                    ? `Verified (${goalCompletion.attempts} ${
                        goalCompletion.attempts === 1 ? "pass" : "passes"
                      })`
                    : `${goalCompletion.resumes_triggered} resume${
                        goalCompletion.resumes_triggered === 1 ? "" : "s"
                      }`}
                </span>
              )}
            </div>
            <span className="goals-hud-caret">{goalsExpanded ? "Hide" : "Show"}</span>
          </button>

          {goalsExpanded && (
            <div className="goals-hud-body">
              {todos.length > 0 ? (
                <ul className="goals-list" aria-label="Current model goal tasks">
                  {todos.map((item, idx) => (
                    <li key={`${item.content}-${idx}`} className={`goals-item ${item.status}`}>
                      <GoalStatusIcon status={item.status} />
                      <span className="goals-item-text">
                        {item.status === "in_progress" && item.activeForm
                          ? item.activeForm
                          : item.content}
                      </span>
                      <span className={`goals-status-tag ${item.status}`}>
                        {item.status === "in_progress"
                          ? "in progress"
                          : item.status === "completed"
                            ? "done"
                            : "open"}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                goalCompletion && (
                  <p className="muted-sm goals-summary-note">
                    {goalCompletion.checks[goalCompletion.checks.length - 1]?.reason ||
                      "Decision Model verified goal completion."}
                  </p>
                )
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

interface ModelContextGoalsPanelProps {
  data: ParsedModelContextAndGoals;
  notebooks: Record<string, string>;
  onCopy: (key: string, text: string) => void;
  copiedKey: string | null;
}

export function ModelContextGoalsPanel({
  data,
  notebooks,
  onCopy,
  copiedKey,
}: ModelContextGoalsPanelProps) {
  const { budget, todos, ctxArchive, conversation, goalCompletion } = data;
  const completedGoals = todos.filter((t) => t.status === "completed").length;
  const goalPct = todos.length > 0 ? Math.round((completedGoals / todos.length) * 100) : 0;

  const advisoryPct = budget?.advisory_threshold_pct ?? 70;
  const autoPct = budget?.auto_compaction_threshold_pct ?? 85;
  const ctxPct = budget ? Math.min(100, Math.max(0, budget.utilization_pct)) : 0;
  const tone = budget ? contextTone(budget.utilization_pct, advisoryPct, autoPct) : "normal";

  const latestCheck =
    goalCompletion && goalCompletion.checks.length > 0
      ? goalCompletion.checks[goalCompletion.checks.length - 1]
      : null;

  const hasAny =
    budget !== null ||
    todos.length > 0 ||
    ctxArchive.length > 0 ||
    conversation !== null ||
    goalCompletion !== null;

  if (!hasAny) {
    return (
      <div className="sidewindow-empty">
        <strong>Model Context &amp; Goals</strong>
        <p className="muted-sm">
          Send a message to inspect live context window token usage, active model goal tasks
          (<code>todo_write</code>), Decision Model verification checks, and outsourced{" "}
          <code>ctx_archive</code> state.
        </p>
      </div>
    );
  }

  return (
    <div className="sidewindow-stack">
      {/* 1. Model Context Window Card */}
      <div className="sidewindow-card">
        <div className="sidewindow-card-head">
          <span className="layer-pill middleware">Model Context Window</span>
          {budget?.deep_mode && <span className="hud-pill accent">Deep Mode</span>}
        </div>

        {budget ? (
          <div className="ctx-panel-body">
            <div className="ctx-panel-hero">
              <div>
                <div className="ctx-panel-big">
                  {budget.tokens_used.toLocaleString()}
                  <span className="ctx-panel-denom">
                    {" "}
                    / {budget.context_window_limit.toLocaleString()} tokens
                  </span>
                </div>
                <div className="muted-sm">
                  {budget.remaining_tokens.toLocaleString()} tokens remaining
                </div>
              </div>
              <span className={`ctx-panel-pct tone-${tone}`}>
                {budget.utilization_pct.toFixed(1)}%
              </span>
            </div>

            <div className="context-bar-track large" aria-hidden="true">
              <div
                className={`context-bar-fill tone-${tone}`}
                style={{ width: `${Math.max(ctxPct, ctxPct > 0 ? 1.5 : 0)}%` }}
              />
              <span className="context-bar-tick advisory" style={{ left: `${advisoryPct}%` }} />
              <span className="context-bar-tick auto" style={{ left: `${autoPct}%` }} />
            </div>

            <div className="ctx-threshold-legend">
              <span>0%</span>
              <span>Compact advised ({advisoryPct}%)</span>
              <span>Safety net ({autoPct}%)</span>
            </div>

            <dl className="sidewindow-kv ctx-panel-grid">
              <div>
                <dt>Turn Budget</dt>
                <dd>
                  {budget.turn} / {budget.max_turns || "—"}
                </dd>
              </div>
              <div>
                <dt>Messages</dt>
                <dd>
                  {conversation
                    ? `${conversation.messageCount} (${Object.entries(conversation.roles)
                        .map(([r, c]) => `${r}:${c}`)
                        .join(", ")})`
                    : budget.message_count ?? "—"}
                </dd>
              </div>
              {conversation?.manager && (
                <div>
                  <dt>Compaction</dt>
                  <dd>
                    {conversation.manager}
                    {conversation.hasSummary ? " · Summarized" : ""}
                  </dd>
                </div>
              )}
              <div>
                <dt>Notebooks</dt>
                <dd>{Object.keys(notebooks).length}</dd>
              </div>
            </dl>
          </div>
        ) : (
          <p className="muted-sm">Context window telemetry will appear on the next model turn.</p>
        )}
      </div>

      {/* 2. Current Model Goals Card */}
      <div className="sidewindow-card">
        <div className="sidewindow-card-head">
          <span className="layer-pill">Current Model Goals</span>
          {todos.length > 0 && (
            <span className="muted-sm">
              {completedGoals}/{todos.length} ({goalPct}%)
            </span>
          )}
        </div>

        {todos.length > 0 ? (
          <div className="ctx-panel-body">
            <div className="context-bar-track" aria-hidden="true">
              <div className="context-bar-fill tone-normal" style={{ width: `${goalPct}%` }} />
            </div>
            <ul className="goals-list panel-list">
              {todos.map((item, idx) => (
                <li key={`${item.content}-${idx}`} className={`goals-item ${item.status}`}>
                  <GoalStatusIcon status={item.status} />
                  <span className="goals-item-text">
                    {item.status === "in_progress" && item.activeForm
                      ? item.activeForm
                      : item.content}
                  </span>
                  <span className={`goals-status-tag ${item.status}`}>
                    {item.status === "in_progress"
                      ? "in progress"
                      : item.status === "completed"
                        ? "done"
                        : "open"}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        ) : (
          <p className="muted-sm">
            No multi-step goal checklist recorded for this turn. Enable Deep Mode or ask a
            multi-step question to track goals live via <code>todo_write</code>.
          </p>
        )}

        {goalCompletion && latestCheck && (
          <div className="goal-verdict-box">
            <div className="goal-verdict-head">
              <span className="goal-verdict-title">Decision Model Goal Check</span>
              <span
                className={
                  goalCompletion.final_accomplished ? "hud-pill verified" : "hud-pill advisory"
                }
              >
                {goalCompletion.final_accomplished ? "Accomplished" : "Open Tasks"}
              </span>
            </div>
            <p className="goal-verdict-reason">{latestCheck.reason}</p>
            <div className="goal-verdict-meta">
              <span>Confidence: {Math.round(latestCheck.accomplished_prob * 100)}%</span>
              <span>Attempts: {goalCompletion.attempts}</span>
              <span>Resumes: {goalCompletion.resumes_triggered}</span>
              <span>{goalCompletion.total_latency_ms}ms</span>
            </div>
            {latestCheck.open_tasks.length > 0 && (
              <ul className="goal-open-list">
                {latestCheck.open_tasks.map((task, idx) => (
                  <li key={`${task}-${idx}`}>{task}</li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>

      {/* 3. Outsourced Context Archive (ctx_archive) Card */}
      <div className="sidewindow-card">
        <div className="sidewindow-card-head">
          <span className="layer-pill tool">Outsourced Context ({ctxArchive.length})</span>
          <span className="muted-sm">
            <code>ctx_archive</code>
          </span>
        </div>

        {ctxArchive.length === 0 ? (
          <p className="muted-sm">
            Nothing archived yet. When the model calls <code>compact_context</code>, offloaded
            findings and workspace pointers appear here.
          </p>
        ) : (
          <div className="ctx-archive-list">
            {ctxArchive.map((entry) => {
              const serialized =
                typeof entry.value === "string"
                  ? entry.value
                  : JSON.stringify(entry.value, null, 2);
              return (
                <details key={entry.key} className="ctx-archive-item">
                  <summary className="ctx-archive-summary">
                    <div className="ctx-archive-summary-top">
                      <code className="trace-skill-name">{entry.key}</code>
                      {entry.compactionIndex !== undefined && (
                        <span className="topic-tag">cp #{entry.compactionIndex}</span>
                      )}
                    </div>
                    <span className="ctx-archive-preview">{entry.summary}</span>
                  </summary>
                  <div className="ctx-archive-detail">
                    <div className="ctx-archive-detail-actions">
                      <button
                        type="button"
                        className="text-toggle-btn"
                        onClick={() => onCopy(`ctx:${entry.key}`, serialized)}
                      >
                        {copiedKey === `ctx:${entry.key}` ? "Copied!" : "Copy"}
                      </button>
                    </div>
                    <pre className="code-block sidewindow-code">{serialized}</pre>
                  </div>
                </details>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

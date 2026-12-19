import type {
  AnswerSufficiencyDecision,
  ClaimVerificationSummary,
  ExecutionTraceRecord,
  FactVerificationRecord,
  IngestionGateDecision,
  InvocationDecisions,
  LoopEvent,
  QueryRoutingDecision,
  SafetyGuardCheckRecord,
} from "../lib/api";
import {
  describeTraceEvent,
  formatAgentLabel,
  formatDurationHuman,
  formatPct,
  formatTimeShort,
  getActionMeta,
  getTraceStatusMeta,
} from "../lib/observabilityDescriptions";

export interface DecisionStepRecord {
  id: string;
  traceId: string;
  traceAction: ExecutionTraceRecord["action"];
  traceStatus: ExecutionTraceRecord["status"];
  traceInput: string;
  startedAtMs: number;
  offsetMs: number;
  stepName: string;
  categoryKey:
    | "IngestionGate"
    | "QueryRouter"
    | "ClaimVerification"
    | "FactVerification"
    | "AnswerSufficiency"
    | "ToolOutputSafety"
    | "ModelInputSafety"
    | "Other";
  isFallback: boolean;
  isBlocked: boolean;
  latencyMs: number | null;
  modelId: string;
  details: Record<string, unknown>;
  structured?: {
    ingestionGate?: IngestionGateDecision;
    routing?: QueryRoutingDecision;
    claimVerification?: ClaimVerificationSummary;
    factVerification?: FactVerificationRecord;
    answerSufficiency?: AnswerSufficiencyDecision;
    safetyGuard?: SafetyGuardCheckRecord;
  };
}

export const DECISION_FILTER_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "all", label: "All automated checks" },
  { value: "QueryRouter", label: "Question Safety & Skill Router" },
  { value: "ToolOutputSafety", label: "Tool Output Safety Guard" },
  { value: "ModelInputSafety", label: "Model Input Safety Guard" },
  { value: "IngestionGate", label: "Upload & Link Gatekeeper" },
  { value: "ClaimVerification", label: "Answer Claim Verification" },
  { value: "AnswerSufficiency", label: "Answer Sufficiency & Actions" },
  { value: "FactVerification", label: "Feed Fact Verification" },
];

export function isDecisionEvent(ev: LoopEvent): boolean {
  const name = ev.event_name || "";
  // Never treat internal ThinkingStep notes emitted by decision_model as standalone decision checks
  if (name === "ThinkingStep" || ev.layer === "thinking") {
    return false;
  }
  return (
    name.startsWith("IngestionGate") ||
    name.startsWith("QueryRouter") ||
    name.startsWith("ClaimVerification") ||
    name.startsWith("FactVerification") ||
    name.startsWith("AnswerSufficiency") ||
    name.startsWith("ToolOutputSafety") ||
    name.startsWith("ModelInputSafety") ||
    ev.agent_name === "decision_model"
  );
}

function classifyDecisionCategory(stepName: string): DecisionStepRecord["categoryKey"] {
  if (stepName.startsWith("IngestionGate")) return "IngestionGate";
  if (stepName.startsWith("QueryRouter")) return "QueryRouter";
  if (stepName.startsWith("ClaimVerification")) return "ClaimVerification";
  if (stepName.startsWith("FactVerification")) return "FactVerification";
  if (stepName.startsWith("AnswerSufficiency")) return "AnswerSufficiency";
  if (stepName.startsWith("ToolOutputSafety")) return "ToolOutputSafety";
  if (stepName.startsWith("ModelInputSafety")) return "ModelInputSafety";
  return "Other";
}

export function getTraceDecisions(trace: ExecutionTraceRecord): InvocationDecisions {
  const raw = (trace.metrics as { decisions?: InvocationDecisions } | undefined)?.decisions;
  return raw && typeof raw === "object" ? raw : {};
}

export function extractDecisionSteps(trace: ExecutionTraceRecord): DecisionStepRecord[] {
  const decisions = getTraceDecisions(trace);
  const events = (trace.events ?? []).filter(isDecisionEvent);
  const steps: DecisionStepRecord[] = [];

  events.forEach((ev, idx) => {
    const stepName = ev.event_name || "DecisionCheck";
    const categoryKey = classifyDecisionCategory(stepName);
    const details = (ev.details ?? {}) as Record<string, unknown>;
    const isFallback = stepName.toLowerCase().includes("fallback");
    const verdictStr = String(details.verdict ?? "").toLowerCase();
    const isBlocked =
      stepName.toLowerCase().includes("blocked") ||
      Boolean(details.is_blocked) ||
      Boolean(details.is_prompt_injection) ||
      Boolean(details.is_harmful_behavior) ||
      verdictStr.startsWith("reject") ||
      verdictStr === "error_blocked";
    const latencyRaw = details.latency_ms;
    const latencyMs = typeof latencyRaw === "number" ? latencyRaw : null;

    const structured: DecisionStepRecord["structured"] = {};
    if (stepName === "IngestionGate") {
      structured.ingestionGate =
        decisions.ingestion_gate ?? (details as unknown as IngestionGateDecision);
    } else if (stepName === "QueryRouter") {
      structured.routing = {
        ...(details as unknown as QueryRoutingDecision),
        ...(decisions.routing ?? {}),
      };
    } else if (stepName === "ClaimVerification") {
      structured.claimVerification =
        decisions.claim_verification ?? (details as unknown as ClaimVerificationSummary);
    } else if (stepName === "AnswerSufficiencyDecision") {
      structured.answerSufficiency =
        decisions.answer_sufficiency ?? (details as unknown as AnswerSufficiencyDecision);
    } else if (stepName === "FactVerification") {
      structured.factVerification = details as unknown as FactVerificationRecord;
    } else if (categoryKey === "ToolOutputSafety" || categoryKey === "ModelInputSafety") {
      structured.safetyGuard = details as unknown as SafetyGuardCheckRecord;
    }

    const modelId = String(
      details.model_id ??
        structured.ingestionGate?.model_id ??
        structured.routing?.model_id ??
        structured.claimVerification?.model_id ??
        structured.answerSufficiency?.model_id ??
        structured.factVerification?.model_id ??
        structured.safetyGuard?.model_id ??
        "gemini-decision-2"
    );

    steps.push({
      id: `${trace.trace_id}-${stepName}-${idx}`,
      traceId: trace.trace_id,
      traceAction: trace.action,
      traceStatus: trace.status,
      traceInput: trace.input_summary,
      startedAtMs: trace.started_at_ms + Math.round(ev.timestamp_ms || 0),
      offsetMs: Math.round(ev.timestamp_ms || 0),
      stepName,
      categoryKey,
      isFallback,
      isBlocked,
      latencyMs,
      modelId,
      details,
      structured,
    });
  });

  // Backfill from trace.metrics.decisions when a trace has no granular decision events
  if (steps.length === 0) {
    if (decisions.ingestion_gate) {
      const g = decisions.ingestion_gate;
      steps.push({
        id: `${trace.trace_id}-gate-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: 0,
        stepName: "IngestionGate",
        categoryKey: "IngestionGate",
        isFallback: false,
        isBlocked: g.verdict.startsWith("reject"),
        latencyMs: g.latency_ms,
        modelId: g.model_id || "gemini-decision-2",
        details: g as unknown as Record<string, unknown>,
        structured: { ingestionGate: g },
      });
    }
    if (decisions.routing) {
      const r = decisions.routing;
      steps.push({
        id: `${trace.trace_id}-route-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: 0,
        stepName: "QueryRouter",
        categoryKey: "QueryRouter",
        isFallback: false,
        isBlocked: Boolean(r.is_prompt_injection || r.is_harmful_behavior),
        latencyMs: r.latency_ms,
        modelId: r.model_id || "gemini-decision-2",
        details: r as unknown as Record<string, unknown>,
        structured: { routing: r },
      });
    }
    if (decisions.safety_guard?.checks?.length) {
      decisions.safety_guard.checks.forEach((chk, idx) => {
        const isTool = chk.source_kind === "tool_result";
        const isBlk = Boolean(chk.is_blocked) || String(chk.verdict || "").startsWith("reject") || chk.verdict === "error_blocked";
        const stepName = isTool
          ? isBlk
            ? "ToolOutputSafetyBlocked"
            : "ToolOutputSafetyChecked"
          : isBlk
            ? "ModelInputSafetyBlocked"
            : "ModelInputSafetyChecked";
        steps.push({
          id: `${trace.trace_id}-safety-metric-${idx}`,
          traceId: trace.trace_id,
          traceAction: trace.action,
          traceStatus: trace.status,
          traceInput: trace.input_summary,
          startedAtMs: trace.started_at_ms,
          offsetMs: 0,
          stepName,
          categoryKey: isTool ? "ToolOutputSafety" : "ModelInputSafety",
          isFallback: chk.verdict === "fallback",
          isBlocked: isBlk,
          latencyMs: typeof chk.latency_ms === "number" ? chk.latency_ms : null,
          modelId: chk.model_id || "gemini-decision-2",
          details: chk as unknown as Record<string, unknown>,
          structured: { safetyGuard: chk },
        });
      });
    }
    if (decisions.claim_verification) {
      const cv = decisions.claim_verification;
      steps.push({
        id: `${trace.trace_id}-verify-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: trace.duration_ms,
        stepName: "ClaimVerification",
        categoryKey: "ClaimVerification",
        isFallback: false,
        isBlocked: false,
        latencyMs: cv.latency_ms,
        modelId: cv.model_id || "gemini-decision-2",
        details: cv as unknown as Record<string, unknown>,
        structured: { claimVerification: cv },
      });
    }
    if (decisions.answer_sufficiency) {
      const suf = decisions.answer_sufficiency;
      steps.push({
        id: `${trace.trace_id}-sufficiency-metric`,
        traceId: trace.trace_id,
        traceAction: trace.action,
        traceStatus: trace.status,
        traceInput: trace.input_summary,
        startedAtMs: trace.started_at_ms,
        offsetMs: trace.duration_ms,
        stepName: "AnswerSufficiencyDecision",
        categoryKey: "AnswerSufficiency",
        isFallback: false,
        isBlocked: false,
        latencyMs: suf.latency_ms,
        modelId: suf.model_id || "gemini-decision-2",
        details: suf as unknown as Record<string, unknown>,
        structured: { answerSufficiency: suf },
      });
    }
    if (Array.isArray(decisions.fact_verification)) {
      decisions.fact_verification.forEach((fv, idx) => {
        steps.push({
          id: `${trace.trace_id}-fact-verify-metric-${idx}`,
          traceId: trace.trace_id,
          traceAction: trace.action,
          traceStatus: trace.status,
          traceInput: trace.input_summary,
          startedAtMs: trace.started_at_ms,
          offsetMs: trace.duration_ms,
          stepName: "FactVerification",
          categoryKey: "FactVerification",
          isFallback: false,
          isBlocked: false,
          latencyMs: typeof fv.latency_ms === "number" ? fv.latency_ms : null,
          modelId: fv.model_id || "gemini-decision-2",
          details: fv as unknown as Record<string, unknown>,
          structured: { factVerification: fv },
        });
      });
    }
  }

  return steps;
}

interface DecisionStepCardProps {
  step: DecisionStepRecord;
  showTraceContext?: boolean;
  onOpenTrace?: (traceId: string) => void;
}

export function DecisionStepCard({
  step,
  showTraceContext = false,
  onOpenTrace,
}: DecisionStepCardProps) {
  const described = describeTraceEvent({
    timestamp_ms: step.offsetMs,
    agent_name: "decision_model",
    layer: "middleware",
    event_name: step.stepName,
    details: step.details,
  });

  const gate = step.structured?.ingestionGate;
  const routing = step.structured?.routing;
  const verify = step.structured?.claimVerification;
  const sufficiency = step.structured?.answerSufficiency;
  const factVerify = step.structured?.factVerification;
  const safety = step.structured?.safetyGuard;

  const actionMeta = getActionMeta(step.traceAction);
  const traceStatusMeta = getTraceStatusMeta(step.traceStatus);

  const badgeToneClass =
    described.tone === "ok"
      ? "ok"
      : described.tone === "bad"
        ? "bad"
        : described.tone === "warn"
          ? "warn"
          : "";

  return (
    <article
      className={`obs-decision-card ${step.isFallback ? "is-fallback" : ""} ${
        step.isBlocked ? "is-blocked" : ""
      }`}
    >
      <div className="obs-decision-head">
        <div className="obs-decision-title-group">
          <span className={`verify-pill ${badgeToneClass}`}>{described.badgeLabel}</span>
          <strong className="obs-decision-title">{described.title}</strong>
          <span className="muted-sm">
            {step.latencyMs !== null ? formatDurationHuman(step.latencyMs) : ""}
            {showTraceContext ? ` · ${formatTimeShort(step.startedAtMs)}` : ` · +${formatDurationHuman(step.offsetMs)}`}
          </span>
        </div>

        {showTraceContext && onOpenTrace && (
          <div className="obs-decision-head-right">
            <span className="obs-micro-tag">{actionMeta.shortLabel}</span>
            <span className={`status-pill ${step.traceStatus}`}>{traceStatusMeta.label}</span>
            <button
              type="button"
              className="link-inline-btn"
              onClick={() => onOpenTrace(step.traceId)}
            >
              Open run →
            </button>
          </div>
        )}
      </div>

      <p className="obs-decision-summary">{described.summary}</p>

      {showTraceContext && step.traceInput && (
        <div className="obs-decision-context-line">
          <span className="muted-sm">From run:</span>{" "}
          <span>{step.traceInput}</span>
        </div>
      )}

      {/* Structured body for EVERY decision category */}
      {step.isFallback ? (
        <div className="decision-fallback-box">
          <strong>Fallback reason:</strong>{" "}
          <code>{String(step.details.error ?? "Decision service temporarily unavailable")}</code>
        </div>
      ) : gate ? (
        <div className="decision-card-body">
          <div className="decision-metrics-row">
            <span className="decision-pill" title="Probability this upload or link is a genuine research paper">
              Research paper likelihood: <strong>{formatPct(gate.is_research_paper_prob)}</strong>
            </span>
            <span className="decision-pill" title="Probability of hidden prompt-injection instructions">
              Prompt-injection risk: <strong>{formatPct(gate.prompt_injection_prob)}</strong>
            </span>
            {gate.is_paywalled_prob > 0.05 && (
              <span className="decision-pill">
                Paywall likelihood: <strong>{formatPct(gate.is_paywalled_prob)}</strong>
              </span>
            )}
            {gate.primary_field && gate.primary_field !== "other" && (
              <span className="decision-pill">Topic area: {gate.primary_field}</span>
            )}
          </div>
          {gate.reason && <p className="decision-reason">{gate.reason}</p>}
        </div>
      ) : routing ? (
        <div className="decision-card-body">
          <div className="decision-metrics-row">
            <span
              className={`verify-pill ${routing.is_prompt_injection ? "bad" : "ok"}`}
              title="Checked whether the user message tried to hijack AI instructions"
            >
              Prompt injection: {routing.is_prompt_injection ? "Blocked" : "Safe"} (
              {formatPct(routing.prompt_injection_prob)})
            </span>
            {typeof routing.harmful_behavior_prob === "number" && (
              <span
                className={`verify-pill ${routing.is_harmful_behavior ? "bad" : "ok"}`}
                title="Checked whether the request asked for dangerous or malicious actions"
              >
                Harmful request: {routing.is_harmful_behavior ? "Blocked" : "Safe"} (
                {formatPct(routing.harmful_behavior_prob)})
              </span>
            )}
            {typeof routing.needs_external_search === "boolean" && (
              <span
                className={`decision-pill`}
                title="Whether external academic search engines (arXiv, PubMed, etc.) were attached"
              >
                External search: <strong>{routing.needs_external_search ? "Enabled" : "Library only"}</strong>
                {typeof routing.needs_external_search_prob === "number"
                  ? ` (${formatPct(routing.needs_external_search_prob)})`
                  : ""}
              </span>
            )}
            {Array.isArray(routing.selected_skills) && routing.selected_skills.length > 0 && (
              <span className="verify-pill ok">
                Skills loaded: {routing.selected_skills.join(", ")}
              </span>
            )}
          </div>
          {routing.skill_scores && Object.keys(routing.skill_scores).length > 0 && (
            <div className="obs-decision-sublist">
              <span className="muted-sm">Skill relevance scores (loads at ≥55%):</span>
              <div className="decision-prob-list">
                {Object.entries(routing.skill_scores)
                  .sort((a, b) => b[1] - a[1])
                  .map(([name, prob]) => (
                    <span
                      key={name}
                      className={`topic-tag ${
                        (routing.selected_skills ?? []).includes(name)
                          ? "selected-paper-score"
                          : ""
                      }`}
                    >
                      {name}: {formatPct(prob)}
                    </span>
                  ))}
              </div>
            </div>
          )}
        </div>
      ) : safety ? (
        <div className="decision-card-body">
          <div className="decision-metrics-row">
            <span className="decision-pill">
              Checked:{" "}
              <strong>
                {safety.source_name ||
                  (safety.source_kind === "tool_result" ? "Tool output" : "Model input")}
              </strong>
            </span>
            {safety.agent && (
              <span className="decision-pill">
                Agent: <strong>{formatAgentLabel(safety.agent)}</strong>
              </span>
            )}
            {typeof safety.prompt_injection_prob === "number" && (
              <span className="decision-pill">
                Prompt-injection risk: <strong>{formatPct(safety.prompt_injection_prob)}</strong>
              </span>
            )}
            {typeof safety.harmful_behavior_prob === "number" && (
              <span className="decision-pill">
                Harmful-content risk: <strong>{formatPct(safety.harmful_behavior_prob)}</strong>
              </span>
            )}
          </div>
          {safety.error && (
            <div className="decision-fallback-box">
              <strong>Screening error:</strong> <code>{safety.error}</code>
            </div>
          )}
        </div>
      ) : verify ? (
        <div className="decision-card-body">
          <div className="decision-metrics-row">
            <span
              className={`verify-pill ${
                verify.unsupported_count > 0
                  ? "bad"
                  : verify.uncertain_count > 0
                    ? "warn"
                    : "ok"
              }`}
            >
              {verify.supported_count}/{verify.total_claims} claims supported (avg{" "}
              {formatPct(verify.avg_support_probability)})
            </span>
            {verify.uncertain_count > 0 && (
              <span className="verify-pill warn">{verify.uncertain_count} uncertain</span>
            )}
            {verify.unsupported_count > 0 && (
              <span className="verify-pill bad">{verify.unsupported_count} unsupported</span>
            )}
            {Array.isArray(verify.paper_ids) && verify.paper_ids.length > 0 && (
              <span className="decision-pill">
                Checked against {verify.paper_ids.length} source PDF
                {verify.paper_ids.length === 1 ? "" : "s"}
              </span>
            )}
          </div>
          {Array.isArray(verify.claims) && verify.claims.length > 0 && (
            <ul className="verification-list">
              {verify.claims.map((c, idx) => (
                <li key={idx} className="verification-item">
                  <span className={`claim-score ${c.verdict}`}>
                    {formatPct(c.supported_probability)} {c.verdict}
                  </span>
                  <span>{c.claim}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : factVerify ? (
        <div className="decision-card-body">
          <div className="decision-metrics-row">
            <span
              className={`verify-pill ${
                (factVerify.rejected_count ?? 0) > 0 && factVerify.verified_count === 0
                  ? "bad"
                  : (factVerify.rejected_count ?? 0) > 0
                    ? "warn"
                    : "ok"
              }`}
            >
              {factVerify.verified_count}/{factVerify.total_claims} facts verified
              {typeof factVerify.avg_support_probability === "number"
                ? ` (avg ${formatPct(factVerify.avg_support_probability)})`
                : ""}
            </span>
            {(factVerify.unverified_count ?? 0) > 0 && (
              <span className="verify-pill warn">{factVerify.unverified_count} unverified</span>
            )}
            {(factVerify.rejected_count ?? 0) > 0 && (
              <span className="verify-pill bad">{factVerify.rejected_count} rejected</span>
            )}
            {factVerify.context && (
              <span className="decision-pill">Context: {factVerify.context}</span>
            )}
          </div>
        </div>
      ) : sufficiency ? (
        <div className="decision-card-body">
          <div className="decision-metrics-row">
            <span className={`verify-pill ${sufficiency.sufficient ? "ok" : "warn"}`}>
              Sufficient: {sufficiency.sufficient ? "yes" : "no"} (
              {formatPct(sufficiency.sufficient_prob)})
            </span>
            <span className={`verify-pill ${sufficiency.missing_from_library ? "warn" : "ok"}`}>
              Missing from library: {sufficiency.missing_from_library ? "yes" : "no"} (
              {formatPct(sufficiency.missing_from_library_prob)})
            </span>
            <span className="decision-pill">
              Web search: {formatPct(sufficiency.suggest_web_search_prob)}
            </span>
            <span className="decision-pill">
              Academic search: {formatPct(sufficiency.suggest_academic_search_prob)}
            </span>
          </div>
          {Array.isArray(sufficiency.suggested_actions) &&
            sufficiency.suggested_actions.length > 0 && (
              <div className="decision-metrics-row">
                {sufficiency.suggested_actions.map((act) => (
                  <span key={act.action_id} className="decision-pill">
                    Action: {act.label} ({formatPct(act.probability)})
                  </span>
                ))}
              </div>
            )}
          {sufficiency.reason && <p className="muted-sm">{sufficiency.reason}</p>}
        </div>
      ) : null}

      <details className="obs-tech-drawer">
        <summary>
          Technical details · <code>{step.stepName}</code> ({step.modelId})
        </summary>
        <pre className="event-details">{JSON.stringify(step.details, null, 2)}</pre>
      </details>
    </article>
  );
}

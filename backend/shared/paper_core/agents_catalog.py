"""Shared schemas and helpers for the Agents, Tools, Prompts, and Skills catalog."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field

AGENT_NAME_ALIASES: dict[str, str] = {
    "reference_crawler": "reference_crawler_agent",
    "download_agent": "paper_download_agent",
    "image_agent": "image_generation_agent",
}

ACTION_DEFAULT_AGENT: dict[str, str] = {
    "ask": "paper_agent",
    "ingest_upload": "paper_agent",
    "ingest_link": "paper_agent",
    "backfill_facts": "fact_extractor",
    "cross_paper_synthesis": "fact_synthesizer",
    "challenge_facts": "fact_challenger",
    "crawl_references": "reference_crawler_agent",
    "generate_image": "image_generation_agent",
}


def canonicalize_agent_name(name: str | None) -> str:
    """Normalize legacy or shorthand agent identifiers to their canonical roster ID."""
    cleaned = (name or "").strip()
    if not cleaned:
        return ""
    return AGENT_NAME_ALIASES.get(cleaned, cleaned)


def extract_agents_from_trace_fields(
    *,
    action: str,
    primary_agent: str = "",
    agents: list[str] | None = None,
    events: list[dict[str, Any]] | None = None,
    thinking_steps: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """Infer ``(primary_agent, participating_agents)`` from trace fields (backward-compatible)."""
    seen: list[str] = []

    def _add(raw: str | None) -> None:
        canon = canonicalize_agent_name(raw)
        if canon and canon not in seen:
            seen.append(canon)

    _add(primary_agent)
    for name in agents or []:
        _add(name)
    for ev in events or []:
        if isinstance(ev, dict):
            _add(str(ev.get("agent_name") or ""))
    for step in thinking_steps or []:
        if isinstance(step, dict):
            _add(str(step.get("agent_name") or ""))

    metrics_dict = metrics if isinstance(metrics, dict) else {}
    if not seen:
        if action == "ingest_link" and metrics_dict.get("download_agent_model"):
            _add("paper_download_agent")
        else:
            _add(ACTION_DEFAULT_AGENT.get(action, "paper_agent"))

    resolved_primary = canonicalize_agent_name(primary_agent)
    if not resolved_primary:
        if action == "crawl_references" and "reference_crawler_agent" in seen:
            resolved_primary = "reference_crawler_agent"
        elif action == "generate_image" and "image_generation_agent" in seen:
            resolved_primary = "image_generation_agent"
        elif action == "backfill_facts" and "fact_extractor" in seen:
            resolved_primary = "fact_extractor"
        elif action == "cross_paper_synthesis" and "fact_synthesizer" in seen:
            resolved_primary = "fact_synthesizer"
        elif action == "challenge_facts" and "fact_challenger" in seen:
            resolved_primary = "fact_challenger"
        elif action == "ingest_link" and "paper_download_agent" in seen and "paper_agent" not in seen:
            resolved_primary = "paper_download_agent"
        else:
            non_decision = [a for a in seen if a != "decision_model"]
            resolved_primary = non_decision[0] if non_decision else (seen[0] if seen else "")

    if resolved_primary and resolved_primary not in seen:
        seen.insert(0, resolved_primary)

    return resolved_primary, seen


class AgentToolSpec(BaseModel):
    """Describes a tool or capability attached to an agent."""

    name: str
    description: str = ""
    category: Literal[
        "library",
        "ingestion",
        "subagent",
        "vended",
        "mcp",
        "control_plane",
        "pipeline",
    ] = "library"
    enabled: bool = True
    disabled_reason: str = ""
    delegates_to_agent: str | None = None
    source: str = ""


class AgentSkillSpec(BaseModel):
    """Describes a loaded Strands AgentSkill (SKILL.md or inline skill)."""

    name: str
    description: str = ""
    instructions: str = ""
    allowed_tools: list[str] = Field(default_factory=list)
    source: str = ""
    attached_agents: list[str] = Field(default_factory=list)


class AgentDefinitionSpec(BaseModel):
    """Complete live specification of one registered agent in the system."""

    agent_id: str
    display_name: str
    role: Literal["orchestrator", "specialist", "pipeline", "control_plane"]
    summary: str
    enabled: bool = True
    model_id: str = ""
    provider: str = ""
    fallback_model_id: str = ""
    secondary_model_id: str = ""
    actions: list[str] = Field(default_factory=list)
    invoked_by: list[str] = Field(default_factory=list)
    system_prompt: str = ""
    dynamic_prompt_notes: list[str] = Field(default_factory=list)
    tools: list[AgentToolSpec] = Field(default_factory=list)
    skill_names: list[str] = Field(default_factory=list)
    skill_notes: str = ""
    plugins: list[str] = Field(default_factory=list)
    limits: dict[str, Any] = Field(default_factory=dict)


class AgentsOverviewResponse(BaseModel):
    """Top-level live catalog of all agents, their tools, prompts, and skills."""

    generated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    agents: list[AgentDefinitionSpec] = Field(default_factory=list)
    skills: list[AgentSkillSpec] = Field(default_factory=list)

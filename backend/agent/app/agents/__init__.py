"""Single unified Paper Agent (VLM) for ingestion, link discovery, and Q&A."""

from app.agents.orchestrator import AgentSystemFactory, InvocationOutput

__all__ = [
    "AgentSystemFactory",
    "InvocationOutput",
]

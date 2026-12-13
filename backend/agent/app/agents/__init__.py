"""Single unified Paper Agent (VLM) plus dedicated Download and Image Generation specialists."""

from app.agents.image_agent import (
    build_generate_image_tool,
    build_image_generation_agent,
    run_image_generation_agent,
)
from app.agents.orchestrator import AgentSystemFactory, InvocationOutput

__all__ = [
    "AgentSystemFactory",
    "InvocationOutput",
    "build_generate_image_tool",
    "build_image_generation_agent",
    "run_image_generation_agent",
]

"""Amazon Bedrock model factory for Strands orchestrator and specialist agents."""

from __future__ import annotations

from typing import Literal

from strands.models import BedrockModel, Model

from app.config import Settings


class ModelProviderFactory:
    """Builds stateless Strands BedrockModel instances per agent role."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def build(self, role: Literal["orchestrator", "specialist"] = "orchestrator") -> Model:
        model_id = (
            self.settings.bedrock_model_id
            if role == "orchestrator"
            else self.settings.subagent_model_id
        )
        temperature = 0.2 if role == "orchestrator" else 0.1
        return BedrockModel(
            model_id=model_id,
            region_name=self.settings.aws_region,
            temperature=temperature,
        )

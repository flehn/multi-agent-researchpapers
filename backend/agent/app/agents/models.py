"""Model factory supporting Google Gemini 4 Neon (GeminiModel) and Amazon Bedrock (BedrockModel)."""

from __future__ import annotations

from typing import Any, Literal

from paper_core.secrets import PLACEHOLDER_KEY, resolve_api_key
from strands.models import BedrockModel, Model

from app.config import Settings


class ModelProviderFactory:
    """Builds stateless Strands Model instances (Gemini 4 Neon, Bedrock, or OpenRouter OpenAIModel)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cached_gemini_key: str | None = None
        self._cached_openrouter_key: str | None = None

    def _resolve_gemini_api_key(self) -> str:
        if self._cached_gemini_key:
            return self._cached_gemini_key

        resolved, found_keys = resolve_api_key(
            direct_value=self.settings.gemini_api_key,
            env_vars=("GEMINI_API_KEY",),
            secret_arn=self.settings.gemini_api_key_secret_arn,
            json_keys=("gemini_api_key", "api_key", "google_api_key", "key"),
            aws_region=self.settings.aws_region,
        )
        if resolved:
            self._cached_gemini_key = resolved
            return resolved

        secret_id = self.settings.gemini_api_key_secret_arn.strip()
        if secret_id:
            raise RuntimeError(
                f"AWS Secrets Manager secret '{secret_id}' was read successfully "
                f"(JSON keys: {found_keys}), but no non-empty API key value was found. "
                "Open Secrets Manager -> Retrieve secret value -> Edit and save your Gemini API key."
            )

        raise RuntimeError(
            "GEMINI_API_KEY is not configured yet for Gemini 4 Neon. "
            "Set GEMINI_API_KEY or configure AWS Secrets Manager secret 'prod_gemini_api_key_research_papers'."
        )

    def resolve_gemini_api_key(self) -> str:
        """Public accessor for the cached Gemini API key (shared by GeminiModel and Decisions API)."""
        return self._resolve_gemini_api_key()

    def _resolve_openrouter_api_key(self) -> str | None:
        if self._cached_openrouter_key:
            return self._cached_openrouter_key

        resolved, _found_keys = resolve_api_key(
            direct_value=self.settings.openrouter_api_key or self.settings.nemotron_api_key,
            env_vars=("OPENROUTER_API_KEY", "NEMOTRON_API_KEY"),
            secret_arn=self.settings.nemotron_api_key_secret_arn,
            json_keys=("openrouter_api_key", "nemotron_api_key", "api_key", "key"),
            aws_region=self.settings.aws_region,
        )
        if resolved:
            self._cached_openrouter_key = resolved
            return resolved
        return None

    def resolve_openrouter_api_key(self) -> str | None:
        """Public accessor for the cached OpenRouter API key (shared by download_agent, embedder, reranker)."""
        return self._resolve_openrouter_api_key()

    def build(
        self,
        role: Literal["orchestrator", "download_agent"] = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        model_id_override: str | None = None,
    ) -> Model:
        temperature = 0.1 if role == "download_agent" else 0.2

        if role == "download_agent" and self.settings.download_agent_provider == "openrouter":
            openrouter_key = self._resolve_openrouter_api_key()
            if openrouter_key:
                from strands.models.openai import OpenAIModel

                primary_id = (model_id_override or self.settings.download_agent_model_id).strip()
                fallback_id = self.settings.download_agent_fallback_model_id.strip()
                params: dict[str, Any] = {"temperature": temperature}
                if (
                    not model_id_override
                    and fallback_id
                    and fallback_id != primary_id
                ):
                    params["extra_body"] = {
                        "models": [primary_id, fallback_id],
                        "route": "fallback",
                    }
                return OpenAIModel(
                    client_args={
                        "api_key": openrouter_key,
                        "base_url": self.settings.download_agent_base_url,
                        "default_headers": {
                            "HTTP-Referer": "https://github.com/flehn/multi-agent-researchpapers",
                            "X-Title": "Paper Research Agent",
                        },
                    },
                    model_id=primary_id,
                    params=params,
                )

        if self.settings.model_provider == "gemini":
            from google import genai
            from strands.models.gemini import GeminiModel

            api_key = self._resolve_gemini_api_key()
            params = {"temperature": temperature}
            thinking_level = (
                (thinking_level_override or self.settings.gemini_thinking_level).strip().lower()
            )
            if thinking_level in {"low", "medium", "high", "xhigh"}:
                params["thinking_config"] = {
                    "thinking_level": thinking_level,
                    "include_thoughts": True,
                }

            use_search = (
                self.settings.enable_web_search
                if enable_web_search is None
                else enable_web_search
            )
            kwargs: dict[str, Any] = {
                "client_args": {"api_key": api_key},
                "model_id": model_id_override or self.settings.gemini_model_id,
                "params": params,
            }
            if use_search:
                # Native Strands GeminiModel server-side Google Search (auto-enables
                # tool_config.include_server_side_tool_invocations alongside custom tools).
                kwargs["gemini_tools"] = [
                    genai.types.Tool(google_search=genai.types.GoogleSearch())
                ]
            return GeminiModel(**kwargs)

        return BedrockModel(
            model_id=model_id_override or self.settings.bedrock_model_id,
            region_name=self.settings.aws_region,
            temperature=temperature,
        )


__all__ = ["PLACEHOLDER_KEY", "ModelProviderFactory"]

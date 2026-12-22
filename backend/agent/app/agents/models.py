"""Model factory for OpenRouter (Muse Ember 1.1, Nemotron 3.5 Super VL), Gemini, and Bedrock."""

from __future__ import annotations

from typing import Any, Literal

from paper_core.models import (
    ModelProviderName,
    canonicalize_model_id,
    get_model_context_window_limit,
    infer_provider_for_model_id,
)
from paper_core.secrets import PLACEHOLDER_KEY, resolve_api_key
from strands.models import BedrockModel, Model

from app.config import Settings


class ModelProviderFactory:
    """Builds stateless Strands Model instances (OpenRouter OpenAIModel, GeminiModel, or BedrockModel)."""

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
        """Public accessor for the cached OpenRouter API key (shared by OpenRouter models and embedder)."""
        return self._resolve_openrouter_api_key()

    def resolve_effective_model(
        self,
        *,
        role: Literal["orchestrator", "download_agent", "reference_crawler"] = "orchestrator",
        model_id_override: str | None = None,
    ) -> tuple[ModelProviderName, str]:
        """Resolve (provider, model_id) for the given role and optional per-request override."""
        if role == "download_agent":
            if self.settings.download_agent_provider == "openrouter":
                target = canonicalize_model_id(
                    model_id_override or self.settings.download_agent_model_id
                )
                return infer_provider_for_model_id(target, default_provider="openrouter"), target
            return self.settings.resolve_model(model_id_override)
        if role == "reference_crawler":
            if self.settings.reference_crawler_provider == "openrouter":
                target = canonicalize_model_id(
                    model_id_override or self.settings.reference_crawler_model_id
                )
                return infer_provider_for_model_id(target, default_provider="openrouter"), target
            return self.settings.resolve_model(model_id_override)
        return self.settings.resolve_model(model_id_override)

    def supports_inline_pdf_blocks(self, model_id_override: str | None = None) -> bool:
        """Return True when the active model natively supports binary PDF/image tool blocks."""
        provider, _ = self.resolve_effective_model(
            role="orchestrator",
            model_id_override=model_id_override,
        )
        return provider != "openrouter"

    def resolve_context_window_limit(self, model_id: str | None = None) -> int:
        """Return the active model's native context window limit unless explicitly overridden in Settings."""
        if "model_context_window_limit" in self.settings.model_fields_set:
            return int(self.settings.model_context_window_limit)
        return get_model_context_window_limit(
            model_id,
            fallback=int(self.settings.model_context_window_limit),
        )

    def _resolve_context_window_limit(self, model_id: str | None = None) -> int:
        """Return explicit context window limit so Strands proactive compression does not warn or fall back."""
        return self.resolve_context_window_limit(model_id)

    def _build_openrouter_model(
        self,
        *,
        model_id: str,
        temperature: float,
        fallback_model_id: str = "",
        base_url: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Model:
        from strands.models.openai import OpenAIModel

        openrouter_key = self._resolve_openrouter_api_key()
        if not openrouter_key:
            raise RuntimeError(
                f"OPENROUTER_API_KEY is not configured for OpenRouter model '{model_id}'. "
                "Set OPENROUTER_API_KEY or configure AWS Secrets Manager secret "
                "'prod_openrouter_api_key_research_papers'."
            )
        params: dict[str, Any] = {"temperature": temperature}
        if max_output_tokens is not None:
            params["max_tokens"] = max_output_tokens
        if fallback_model_id and fallback_model_id != model_id:
            params["extra_body"] = {
                "models": [model_id, fallback_model_id],
                "route": "fallback",
            }
        return OpenAIModel(
            client_args={
                "api_key": openrouter_key,
                "base_url": base_url or self.settings.openrouter_base_url,
                "default_headers": {
                    "HTTP-Referer": "https://github.com/flehn/multi-agent-researchpapers",
                    "X-Title": "Main Agent",
                },
            },
            model_id=model_id,
            context_window_limit=self._resolve_context_window_limit(model_id),
            params=params,
        )

    def build(
        self,
        role: Literal[
            "orchestrator",
            "download_agent",
            "reference_crawler",
            "image_agent",
        ] = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        model_id_override: str | None = None,
    ) -> Model:
        if role in {"download_agent", "reference_crawler"}:
            temperature = 0.1
        elif role == "image_agent":
            temperature = 0.4
            if model_id_override is None and self.settings.image_agent_model_id.strip():
                model_id_override = self.settings.image_agent_model_id.strip()
        else:
            temperature = 0.2

        is_openrouter_specialist = (
            (role == "download_agent" and self.settings.download_agent_provider == "openrouter")
            or (
                role == "reference_crawler"
                and self.settings.reference_crawler_provider == "openrouter"
            )
        )
        if is_openrouter_specialist:
            openrouter_key = self._resolve_openrouter_api_key()
            if openrouter_key:
                if role == "reference_crawler":
                    default_primary = self.settings.reference_crawler_model_id
                    default_fallback = self.settings.reference_crawler_fallback_model_id.strip()
                    base_url = self.settings.reference_crawler_base_url
                else:
                    default_primary = self.settings.download_agent_model_id
                    default_fallback = self.settings.download_agent_fallback_model_id.strip()
                    base_url = self.settings.download_agent_base_url

                primary_id = (model_id_override or default_primary).strip()
                fallback_id = "" if model_id_override else default_fallback
                return self._build_openrouter_model(
                    model_id=primary_id,
                    temperature=temperature,
                    fallback_model_id=fallback_id,
                    base_url=base_url,
                    max_output_tokens=(
                        self.settings.download_agent_max_output_tokens
                        if role == "download_agent"
                        else None
                    ),
                )

        effective_provider, effective_model_id = self.resolve_effective_model(
            role=role,
            model_id_override=model_id_override,
        )

        if effective_provider == "openrouter":
            return self._build_openrouter_model(
                model_id=effective_model_id,
                temperature=temperature,
            )

        if effective_provider == "gemini":
            from google import genai
            from strands.models.gemini import GeminiModel

            api_key = self._resolve_gemini_api_key()
            params: dict[str, Any] = {"temperature": temperature}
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
                "model_id": effective_model_id,
                "context_window_limit": self._resolve_context_window_limit(effective_model_id),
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
            model_id=effective_model_id,
            region_name=self.settings.aws_region,
            temperature=temperature,
            context_window_limit=self._resolve_context_window_limit(effective_model_id),
        )


__all__ = ["PLACEHOLDER_KEY", "ModelProviderFactory"]

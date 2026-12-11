"""Model factory supporting Google Gemini 4 Neon (GeminiModel) and Amazon Bedrock (BedrockModel)."""

from __future__ import annotations

import json
import os
from typing import Any, Literal

import boto3
from strands.models import BedrockModel, Model

from app.config import Settings

PLACEHOLDER_KEY = "PLACEHOLDER_SET_IN_SECRETS_MANAGER"


class ModelProviderFactory:
    """Builds stateless Strands Model instances (Gemini 4 Neon or Bedrock)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cached_gemini_key: str | None = None

    def _resolve_gemini_api_key(self) -> str:
        if self._cached_gemini_key:
            return self._cached_gemini_key

        env_key = (self.settings.gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if env_key and env_key != PLACEHOLDER_KEY:
            self._cached_gemini_key = env_key
            return env_key

        secret_id = self.settings.gemini_api_key_secret_arn.strip()
        if secret_id:
            sm = boto3.client("secretsmanager", region_name=self.settings.aws_region)
            resp = sm.get_secret_value(SecretId=secret_id)
            raw_secret = (resp.get("SecretString") or "").strip()
            found_keys: list[str] = []
            if raw_secret.startswith("{"):
                parsed = json.loads(raw_secret)
                if isinstance(parsed, dict):
                    found_keys = [str(k) for k in parsed]
                    normalized = {
                        str(k).strip().lower(): str(v).strip()
                        for k, v in parsed.items()
                        if v is not None and str(v).strip()
                    }
                    candidate = (
                        normalized.get("gemini_api_key")
                        or normalized.get("api_key")
                        or normalized.get("google_api_key")
                        or normalized.get("key")
                    )
                    if not candidate and len(normalized) == 1:
                        candidate = next(iter(normalized.values()))
                    raw_secret = (candidate or "").strip()
            if raw_secret and raw_secret != PLACEHOLDER_KEY:
                self._cached_gemini_key = raw_secret
                return raw_secret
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

    def build(
        self,
        role: Literal["orchestrator", "specialist"] = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
    ) -> Model:
        temperature = 0.2 if role == "orchestrator" else 0.1

        if self.settings.model_provider == "gemini":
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
                "model_id": self.settings.gemini_model_id,
                "params": params,
            }
            if use_search:
                # Native Strands GeminiModel server-side Google Search (auto-enables
                # tool_config.include_server_side_tool_invocations alongside custom tools).
                kwargs["gemini_tools"] = [
                    genai.types.Tool(google_search=genai.types.GoogleSearch())
                ]
            return GeminiModel(**kwargs)

        model_id = (
            self.settings.bedrock_model_id
            if role == "orchestrator"
            else self.settings.subagent_model_id
        )
        return BedrockModel(
            model_id=model_id,
            region_name=self.settings.aws_region,
            temperature=temperature,
        )

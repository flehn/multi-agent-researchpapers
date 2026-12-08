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

        secret_arn = self.settings.gemini_api_key_secret_arn.strip()
        if secret_arn:
            sm = boto3.client("secretsmanager", region_name=self.settings.aws_region)
            resp = sm.get_secret_value(SecretId=secret_arn)
            raw_secret = (resp.get("SecretString") or "").strip()
            if raw_secret.startswith("{"):
                parsed = json.loads(raw_secret)
                raw_secret = str(
                    parsed.get("api_key") or parsed.get("GEMINI_API_KEY") or ""
                ).strip()
            if raw_secret and raw_secret != PLACEHOLDER_KEY:
                self._cached_gemini_key = raw_secret
                return raw_secret

        raise RuntimeError(
            "GEMINI_API_KEY is not configured yet for Gemini 4 Neon. "
            "Set GEMINI_API_KEY in GitHub Environment Secrets (prod) and re-run deploy, "
            "or update the AWS Secrets Manager secret 'paper-qa-prod/gemini-api-key'."
        )

    def build(self, role: Literal["orchestrator", "specialist"] = "orchestrator") -> Model:
        temperature = 0.2 if role == "orchestrator" else 0.1

        if self.settings.model_provider == "gemini":
            from strands.models.gemini import GeminiModel

            api_key = self._resolve_gemini_api_key()
            params: dict[str, Any] = {"temperature": temperature}
            thinking_level = self.settings.gemini_thinking_level.strip().lower()
            if thinking_level in {"low", "medium", "high", "xhigh"}:
                params["thinking_config"] = {"thinking_level": thinking_level}
            return GeminiModel(
                client_args={"api_key": api_key},
                model_id=self.settings.gemini_model_id,
                params=params,
            )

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

"""Shared secret-resolution helper for AWS Secrets Manager and environment variables."""

from __future__ import annotations

import json
import os
from typing import Any

import boto3

PLACEHOLDER_KEY = "PLACEHOLDER_SET_IN_SECRETS_MANAGER"


def resolve_api_key(
    *,
    direct_value: str = "",
    env_vars: tuple[str, ...] = (),
    secret_arn: str = "",
    json_keys: tuple[str, ...] = ("api_key", "key"),
    aws_region: str = "us-east-1",
    secrets_client: Any | None = None,
) -> tuple[str, list[str]]:
    """Resolve an API key from direct config, env vars, or AWS Secrets Manager.

    Returns ``(resolved_key, found_json_keys)``. Never logs or prints secret values.
    """
    candidates = [direct_value.strip(), *(os.getenv(name, "").strip() for name in env_vars)]
    for candidate in candidates:
        if candidate and candidate != PLACEHOLDER_KEY:
            return candidate, []

    cleaned_arn = secret_arn.strip()
    if not cleaned_arn:
        return "", []

    sm = secrets_client or boto3.client("secretsmanager", region_name=aws_region)
    resp = sm.get_secret_value(SecretId=cleaned_arn)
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
            selected: str | None = None
            for key_name in json_keys:
                val = normalized.get(key_name.lower())
                if val:
                    selected = val
                    break
            if not selected and len(normalized) == 1:
                selected = next(iter(normalized.values()))
            raw_secret = (selected or "").strip()

    if raw_secret and raw_secret != PLACEHOLDER_KEY:
        return raw_secret, found_keys
    return "", found_keys

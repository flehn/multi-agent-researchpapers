"""Tests for the scheduled Qdrant Cloud Free Tier keep-alive Lambda."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

WORKER_DIR = str(Path(__file__).resolve().parents[1] / "worker")
if WORKER_DIR not in sys.path:
    sys.path.insert(0, WORKER_DIR)

import qdrant_keepalive  # noqa: E402


class _FakeSecrets:
    def __init__(self, secret_string: str) -> None:
        self.secret_string = secret_string
        self.calls: list[str] = []

    def get_secret_value(self, SecretId: str) -> dict[str, str]:  # noqa: N803
        self.calls.append(SecretId)
        return {"SecretString": self.secret_string}


class _FakeResponse:
    status = 200

    def __init__(self, payload: dict[str, Any]) -> None:
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def test_qdrant_keepalive_resolves_secret_and_pings_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.setenv("SEARCH_ENGINE_URL", "https://example.cloud.qdrant.io/")
    monkeypatch.setenv("SEARCH_ENGINE_COLLECTION", "paper_chunks")
    monkeypatch.setenv("SEARCH_ENGINE_API_KEY_SECRET_ARN", "prod_qdrant_api_key_research_papers")
    monkeypatch.setattr(qdrant_keepalive, "_CACHED_API_KEY", None)

    seen_requests: list[tuple[str, dict[str, str], bytes]] = []

    def _fake_urlopen(req: Any, timeout: int = 10) -> _FakeResponse:
        assert timeout == 10
        seen_requests.append((req.full_url, dict(req.header_items()), req.data))
        return _FakeResponse({"result": {"count": 44434}, "status": "ok"})

    secrets = _FakeSecrets("test-secret-key")
    result = qdrant_keepalive.handler(
        {"source": "aws.events"},
        None,
        secrets_client=secrets,
        urlopen=_fake_urlopen,
    )

    assert secrets.calls == ["prod_qdrant_api_key_research_papers"]
    assert result == {
        "ok": True,
        "status": 200,
        "collection": "paper_chunks",
        "points_count": 44434,
    }
    assert len(seen_requests) == 1
    url, headers, body = seen_requests[0]
    assert url == "https://example.cloud.qdrant.io/collections/paper_chunks/points/count"
    lowered = {k.lower(): v for k, v in headers.items()}
    assert lowered["api-key"] == "test-secret-key"
    assert json.loads(body.decode("utf-8")) == {"exact": False}

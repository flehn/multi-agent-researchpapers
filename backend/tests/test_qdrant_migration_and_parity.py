"""Tests for QdrantHybridSearchEngine parity and Secrets Manager auth."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from paper_core.search_engine import (
    QdrantHybridSearchEngine,
    build_search_engine,
)


class _FakeSecretsClient:
    def __init__(self, secret_string: str) -> None:
        self.secret_string = secret_string
        self.calls: list[str] = []

    def get_secret_value(self, SecretId: str) -> dict[str, str]:  # noqa: N803
        self.calls.append(SecretId)
        return {"SecretString": self.secret_string}


@pytest.mark.asyncio
async def test_qdrant_secrets_manager_auth_and_parity_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    monkeypatch.delenv("SEARCH_ENGINE_API_KEY", raising=False)
    seen_headers: list[dict[str, str]] = []
    created_schema: dict[str, Any] = {}
    upserted_points: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        path = request.url.path
        if request.method == "GET" and path == "/collections/paper_chunks":
            if not created_schema:
                return httpx.Response(404, json={"status": {"error": "Not found"}})
            return httpx.Response(
                200,
                json={
                    "result": {
                        "status": "green",
                        "points_count": len(upserted_points),
                        "indexed_vectors_count": len(upserted_points),
                        "segments_count": 1,
                    }
                },
            )
        if request.method == "PUT" and path == "/collections/paper_chunks":
            created_schema.update(json.loads(request.content))
            return httpx.Response(200, json={"result": True})
        if request.method == "PUT" and path == "/collections/paper_chunks/index":
            return httpx.Response(200, json={"result": True})
        if request.method == "PUT" and path == "/collections/paper_chunks/points":
            body = json.loads(request.content)
            upserted_points.extend(body.get("points") or [])
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "POST" and path == "/collections/paper_chunks/points/count":
            return httpx.Response(200, json={"result": {"count": len(upserted_points)}})
        if request.method == "POST" and path == "/collections/paper_chunks/facet":
            return httpx.Response(
                200,
                json={"result": {"hits": [{"value": "p1", "count": 2}, {"value": "p2", "count": 1}]}},
            )
        if request.method == "POST" and path == "/collections/paper_chunks/points/scroll":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "id": "u1",
                                "payload": {
                                    "_key": "memory/papers/k1",
                                    "paper_id": "p1",
                                    "content": "CRISPR off-target accuracy results.",
                                    "chunk_type": "page",
                                },
                            }
                        ]
                    }
                },
            )
        if request.method == "POST" and path == "/collections/paper_chunks/points/query":
            body = json.loads(request.content)
            score = 0.91 if body.get("using") == "dense" else 4.2
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "id": "u1",
                                "score": score,
                                "payload": {
                                    "_key": "memory/papers/k1",
                                    "paper_id": "p1",
                                    "content": "CRISPR off-target accuracy results.",
                                    "chunk_type": "page",
                                },
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    secrets = _FakeSecretsClient("qdrant-secret-token")
    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    engine = QdrantHybridSearchEngine(
        url="https://example.cloud.qdrant.io",
        collection_name="paper_chunks",
        dimensions=4,
        api_key_secret_arn="prod_qdrant_api_key_research_papers",
        aws_region="eu-north-1",
        http_client=client,
        secrets_client=secrets,
    )

    await engine.ensure_collection()
    assert secrets.calls == ["prod_qdrant_api_key_research_papers"]
    assert all(h.get("api-key") == "qdrant-secret-token" for h in seen_headers)
    assert created_schema["on_disk_payload"] is True
    assert created_schema["vectors"]["dense"]["on_disk"] is True
    assert created_schema["quantization_config"]["scalar"]["type"] == "int8"

    vec_hits, _ = await engine.search_vector(query_vector=[0.5, 0.5, 0.5, 0.5], top_k=5)
    assert len(vec_hits) == 1
    assert vec_hits[0].retrieval_sources == ["vector"]

    bm25_hits, _ = await engine.search_bm25(query="CRISPR off-target", top_k=5)
    assert len(bm25_hits) == 1
    assert bm25_hits[0].retrieval_sources == ["bm25"]

    counts = await engine.paper_chunk_counts()
    assert counts == {"p1": 2, "p2": 1}

    rows, total = await engine.list_chunks(paper_id="p1", limit=10)
    assert len(rows) == 1
    assert rows[0]["paper_id"] == "p1"
    assert total == 0

    stats = await engine.index_stats()
    assert stats["backend"] == "qdrant"
    assert stats["index_exists"] is True
    assert stats["quantization"] == "int8"

    analysis = await engine.analyze_query("CRISPR-Cas9 off-target")
    assert analysis["backend"] == "qdrant"
    assert "crispr-cas9" in analysis["unique_tokens"]
    assert analysis["sparse_bucket_count"] >= 2

    built = build_search_engine(
        backend="qdrant",
        url="https://example.cloud.qdrant.io",
        dimensions=2048,
        api_key_secret_arn="prod_qdrant_api_key_research_papers",
        aws_region="eu-north-1",
    )
    assert isinstance(built, QdrantHybridSearchEngine)
    assert built._api_key_secret_arn == "prod_qdrant_api_key_research_papers"
    await client.aclose()

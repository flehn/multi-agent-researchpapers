"""Tests for QdrantHybridSearchEngine parity, Secrets Manager auth, and OpenSearch->Qdrant migration."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from paper_core.admins import AdminService, LocalAdminStore
from paper_core.auth import AuthenticatedUser
from paper_core.batch_jobs import LocalBatchJobStore
from paper_core.migrate_search import migrate_opensearch_to_qdrant
from paper_core.search_engine import (
    OpenSearchHybridSearchEngine,
    QdrantHybridSearchEngine,
    build_search_engine,
)
from paper_core.traces import LocalTraceStore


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


@pytest.mark.asyncio
async def test_migrate_opensearch_to_qdrant_streams_and_dedups_ddb_fallback() -> None:
    scroll_pages = [
        {
            "_scroll_id": "scroll-1",
            "hits": {
                "hits": [
                    {
                        "_id": "memory/papers/os1",
                        "_source": {
                            "_key": "memory/papers/os1",
                            "paper_id": "p-new",
                            "content": "Post-Dec-15 paper chunk only in OpenSearch.",
                            "vector": [0.5, 0.5, 0.5, 0.5],
                            "chunk_type": "page",
                        },
                    },
                    {
                        "_id": "memory/papers/shared1",
                        "_source": {
                            "_key": "memory/papers/shared1",
                            "paper_id": "p-old",
                            "content": "Chunk present in both OpenSearch and DynamoDB.",
                            "vector": [0.5, 0.5, 0.5, 0.5],
                            "chunk_type": "page",
                        },
                    },
                ]
            },
        },
        {"_scroll_id": "scroll-1", "hits": {"hits": []}},
    ]
    scroll_idx = {"i": 0}
    deleted_scrolls: list[str] = []

    def _os_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/paper_chunks/_count":
            return httpx.Response(200, json={"count": 2})
        if request.method == "POST" and request.url.path == "/paper_chunks/_search":
            page = scroll_pages[scroll_idx["i"]]
            scroll_idx["i"] += 1
            return httpx.Response(200, json=page)
        if request.method == "POST" and request.url.path == "/_search/scroll":
            page = scroll_pages[scroll_idx["i"]]
            scroll_idx["i"] += 1
            return httpx.Response(200, json=page)
        if request.method == "DELETE" and request.url.path == "/_search/scroll":
            deleted_scrolls.append(request.content.decode("utf-8"))
            return httpx.Response(200, json={"succeeded": True})
        return httpx.Response(404)

    upserted: dict[str, dict[str, Any]] = {}
    collection_created = {"ok": False}

    def _qdrant_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/collections/paper_chunks":
            return httpx.Response(200 if collection_created["ok"] else 404, json={"result": {}})
        if request.method == "PUT" and path == "/collections/paper_chunks":
            collection_created["ok"] = True
            return httpx.Response(200, json={"result": True})
        if request.method == "PUT" and path == "/collections/paper_chunks/index":
            return httpx.Response(200, json={"result": True})
        if request.method == "PUT" and path == "/collections/paper_chunks/points":
            body = json.loads(request.content)
            for pt in body.get("points") or []:
                upserted[pt["id"]] = pt
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "POST" and path == "/collections/paper_chunks/points/count":
            return httpx.Response(200, json={"result": {"count": len(upserted)}})
        if request.method == "POST" and path == "/collections/paper_chunks/facet":
            by_pid: dict[str, int] = {}
            for pt in upserted.values():
                pid = str(pt["payload"]["paper_id"])
                by_pid[pid] = by_pid.get(pid, 0) + 1
            return httpx.Response(
                200,
                json={"result": {"hits": [{"value": k, "count": v} for k, v in by_pid.items()]}},
            )
        return httpx.Response(404)

    class _FakeDdbClient:
        def query(self, **_kwargs: Any) -> dict[str, Any]:
            return {
                "Items": [
                    {
                        "sk": {"S": "memory/papers/shared1"},
                        "data": {"B": b"Chunk present in both OpenSearch and DynamoDB."},
                        "vector": {"L": [{"N": "0.5"}, {"N": "0.5"}, {"N": "0.5"}, {"N": "0.5"}]},
                        "meta": {"M": {"paper_id": {"S": "p-old"}}},
                    },
                    {
                        "sk": {"S": "memory/papers/ddb_only"},
                        "data": {"B": b"Older chunk only in DynamoDB."},
                        "vector": {"L": [{"N": "0.5"}, {"N": "0.5"}, {"N": "0.5"}, {"N": "0.5"}]},
                        "meta": {"M": {"paper_id": {"S": "p-legacy"}}},
                    },
                ]
            }

    os_client = httpx.AsyncClient(transport=httpx.MockTransport(_os_handler))
    q_client = httpx.AsyncClient(transport=httpx.MockTransport(_qdrant_handler))
    source_os = OpenSearchHybridSearchEngine(
        url="https://opensearch.internal",
        index_name="paper_chunks",
        dimensions=4,
        use_sigv4=False,
        http_client=os_client,
    )
    target_q = QdrantHybridSearchEngine(
        url="https://example.cloud.qdrant.io",
        collection_name="paper_chunks",
        dimensions=4,
        api_key="test-key",
        http_client=q_client,
    )

    stats = await migrate_opensearch_to_qdrant(
        target_qdrant=target_q,
        source_opensearch=source_os,
        dynamodb_table_name="paper-qa-test",
        batch_size=16,
        include_dynamodb_fallback=True,
        ddb_client=_FakeDdbClient(),
    )

    assert stats.source_opensearch_count == 2
    assert stats.migrated_from_opensearch == 2
    assert stats.migrated_from_dynamodb == 1
    assert stats.dynamodb_skipped_existing == 1
    assert stats.errors == 0
    assert stats.final_qdrant_count == 3
    assert stats.final_paper_count == 3
    assert len(deleted_scrolls) == 1
    await os_client.aclose()
    await q_client.aclose()


def test_qdrant_migration_routes_fail_closed_for_non_admins(tmp_path: Any) -> None:
    import sys
    from pathlib import Path

    bff_dir = str(Path(__file__).resolve().parents[1] / "bff" / "app")
    if bff_dir not in sys.path:
        sys.path.insert(0, bff_dir)
    from admin_routes import register_admin_routes

    app = FastAPI()
    admin_svc = AdminService(
        store=LocalAdminStore(tmp_path / "admins.json"),
        enforce_auth=True,
        bootstrap_admin_emails={"admin@example.com"},
    )

    def _auth(authorization: str | None, _origin: str | None) -> AuthenticatedUser:
        token = (authorization or "").replace("Bearer ", "").strip()
        if token == "admin-token":
            return AuthenticatedUser(user_id="u-admin", email="admin@example.com")
        return AuthenticatedUser(user_id="u-regular", email="user@example.com")

    def _require_admin(authorization: str | None, origin: str | None) -> AuthenticatedUser:
        from fastapi import HTTPException

        user = _auth(authorization, origin)
        if not admin_svc.is_admin(user):
            raise HTTPException(status_code=404, detail="Not Found")
        return user

    register_admin_routes(
        app,
        authenticate=_auth,
        require_admin=_require_admin,
        admin_service=admin_svc,
        traces=LocalTraceStore(tmp_path / "traces"),
        batch_jobs=LocalBatchJobStore(tmp_path / "jobs"),
        sqs_client=None,
        environment="test",
        aws_region="eu-north-1",
        ingestion_queue_url="",
        ingestion_dlq_url="",
        max_concurrency=4,
    )

    client = TestClient(app)
    non_admin_get = client.get(
        "/api/admin/search/migrate-qdrant", headers={"Authorization": "Bearer user-token"}
    )
    assert non_admin_get.status_code == 404

    non_admin_post = client.post(
        "/api/admin/search/migrate-qdrant",
        headers={"Authorization": "Bearer user-token"},
        json={"target_url": "https://example.cloud.qdrant.io", "dry_run": True},
    )
    assert non_admin_post.status_code == 404

    admin_get = client.get(
        "/api/admin/search/migrate-qdrant", headers={"Authorization": "Bearer admin-token"}
    )
    assert admin_get.status_code == 200
    assert admin_get.json()["status"] == "idle"

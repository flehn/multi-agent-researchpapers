"""Tests for per-IP unauthenticated rate limiting in paper_core and Edge BFF."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jwt
from conftest import load_bff_create_app
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from paper_core.auth import CognitoJwtVerifier
from paper_core.chats import LocalChatStore
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.feed import LocalFactStore, LocalInterestStore
from paper_core.rate_limit import SlidingWindowRateLimiter, extract_client_ip, has_bearer_auth
from paper_core.traces import LocalTraceStore

create_bff_app = load_bff_create_app()


def _make_rsa_verifier_and_token() -> tuple[CognitoJwtVerifier, str]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    pool_id = "eu-north-1_RateLimitTest"
    client_id = "test-client-id"
    region = "eu-north-1"

    class _FakeJwkClient:
        def get_signing_key_from_jwt(self, _token: str) -> Any:
            return SimpleNamespace(key=public_key)

    verifier = CognitoJwtVerifier(
        region=region,
        user_pool_id=pool_id,
        client_id=client_id,
        enforce_auth=True,
        jwk_client=_FakeJwkClient(),
    )
    now = int(time.time())
    token = jwt.encode(
        {
            "sub": "signed-in-user-1",
            "email": "user@example.com",
            "token_use": "access",
            "client_id": client_id,
            "iss": f"https://cognito-idp.{region}.amazonaws.com/{pool_id}",
            "iat": now,
            "exp": now + 3600,
        },
        private_key,
        algorithm="RS256",
    )
    return verifier, token


def _make_bff_client(
    tmp_path: Path,
    *,
    unauth_limit: int = 5,
    trusted_proxy_hops: int = 2,
    verifier: CognitoJwtVerifier | None = None,
) -> TestClient:
    app = create_bff_app(
        aws_region="eu-north-1",
        agent_runtime_arn="arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/test",
        require_auth=True,
        jwt_verifier=verifier,
        agentcore_client=SimpleNamespace(invoke_agent_runtime=lambda **_kw: {"response": "{}"}),
        paper_store=create_local_dynamodb_paper_store(tmp_path / "papers"),
        trace_store=LocalTraceStore(tmp_path / "traces"),
        chat_store=LocalChatStore(tmp_path / "chats"),
        fact_store=LocalFactStore(tmp_path / "facts"),
        interest_store=LocalInterestStore(tmp_path / "interests"),
        bootstrap_admin_user_ids={"signed-in-user-1"},
        unauth_rate_limit_per_min=unauth_limit,
        trusted_proxy_hops=trusted_proxy_hops,
    )
    return TestClient(app)


def test_has_bearer_auth_and_extract_client_ip() -> None:
    assert has_bearer_auth("Bearer abc.def.ghi") is True
    assert has_bearer_auth("bearer token") is True
    assert has_bearer_auth("Bearer   ") is False
    assert has_bearer_auth("Basic dXNlcjpwYXNz") is False
    assert has_bearer_auth(None) is False

    def _req(xff: str | None, host: str = "10.0.0.1") -> Any:
        headers = {"x-forwarded-for": xff} if xff is not None else {}
        return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host))

    # CloudFront + ALB (2 trusted proxy hops): ignores spoofed leftmost IPs.
    assert (
        extract_client_ip(_req("1.1.1.1, 2.2.2.2, 203.0.113.5, 130.176.1.2"), trusted_proxy_hops=2)
        == "203.0.113.5"
    )
    assert extract_client_ip(_req("203.0.113.5, 130.176.1.2"), trusted_proxy_hops=2) == "203.0.113.5"
    # Direct ALB (1 trusted proxy hop).
    assert extract_client_ip(_req("1.1.1.1, 203.0.113.5"), trusted_proxy_hops=1) == "203.0.113.5"
    # Direct local dev (0 trusted proxy hops): ignores XFF completely.
    assert extract_client_ip(_req("203.0.113.5"), trusted_proxy_hops=0) == "10.0.0.1"


def test_sliding_window_expiry_and_bounded_memory() -> None:
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        limit=2,
        window_seconds=60.0,
        max_keys=3,
        clock=lambda: now[0],
    )

    assert limiter.check_and_record("ip-a") == (True, 0)
    assert limiter.check_and_record("ip-a") == (True, 0)
    allowed, retry_after = limiter.check_and_record("ip-a")
    assert allowed is False
    assert retry_after == 60

    # After the 60s window elapses, requests are allowed again.
    now[0] += 60.1
    assert limiter.check_and_record("ip-a") == (True, 0)

    # Filling beyond max_keys stays bounded.
    for idx in range(10):
        assert limiter.check_and_record(f"ip-{idx}") == (True, 0)
    assert len(limiter._buckets) <= 3


def test_bff_unauthenticated_rate_limit_blocks_over_cap_but_allows_signed_in_users(
    tmp_path: Path,
) -> None:
    verifier, valid_token = _make_rsa_verifier_and_token()
    client = _make_bff_client(tmp_path, unauth_limit=4, trusted_proxy_hops=2, verifier=verifier)

    # First 4 unauthenticated requests to public /api/feed succeed.
    for _ in range(4):
        resp = client.get("/api/feed", headers={"X-Forwarded-For": "198.51.100.10, 130.176.0.1"})
        assert resp.status_code == 200

    # 5th unauthenticated request from the same IP is blocked with HTTP 429 + Retry-After.
    blocked = client.get("/api/feed", headers={"X-Forwarded-For": "198.51.100.10, 130.176.0.1"})
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Spoofing a different leftmost X-Forwarded-For IP still hits the same real client IP bucket!
    spoofed = client.get(
        "/api/feed",
        headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.10, 130.176.0.2"},
    )
    assert spoofed.status_code == 429

    # A different unauthenticated IP has its own independent quota.
    other_ip = client.get("/api/feed", headers={"X-Forwarded-For": "198.51.100.99, 130.176.0.1"})
    assert other_ip.status_code == 200

    # A valid signed-in user on the SAME IP (e.g. corporate NAT) is NOT blocked by the 100/min cap.
    for _ in range(8):
        authed = client.get(
            "/api/feed",
            headers={
                "Authorization": f"Bearer {valid_token}",
                "X-Forwarded-For": "198.51.100.10, 130.176.0.1",
            },
        )
        assert authed.status_code == 200

    # Health check /ping is always exempt.
    for _ in range(6):
        assert client.get("/ping", headers={"X-Forwarded-For": "198.51.100.10, 130.176.0.1"}).status_code == 200

    # /api/config surfaces the configured rate limits for Observability.
    cfg_resp = client.get(
        "/api/config",
        headers={
            "Authorization": f"Bearer {valid_token}",
            "X-Forwarded-For": "198.51.100.10, 130.176.0.1",
        },
    )
    assert cfg_resp.status_code == 200
    auth_edge = cfg_resp.json()["auth_and_edge"]
    assert auth_edge["unauthenticated_rate_limit_per_min"] == 4
    assert auth_edge["authenticated_rate_limit_default"] == 2000


def test_bff_spoofed_bearer_token_401s_are_rate_limited_as_unauthenticated(
    tmp_path: Path,
) -> None:
    verifier, valid_token = _make_rsa_verifier_and_token()
    client = _make_bff_client(tmp_path, unauth_limit=3, trusted_proxy_hops=2, verifier=verifier)

    # First 3 requests with a forged Bearer token fail with 401 and consume the unauth bucket.
    for _ in range(3):
        resp = client.get(
            "/api/feed",
            headers={
                "Authorization": "Bearer forged.invalid.jwt",
                "X-Forwarded-For": "203.0.113.77, 130.176.0.1",
            },
        )
        assert resp.status_code == 401

    # 4th spoofed Bearer attempt is blocked with HTTP 429 (cannot bypass 100/min with fake token).
    blocked = client.get(
        "/api/feed",
        headers={
            "Authorization": "Bearer forged.invalid.jwt",
            "X-Forwarded-For": "203.0.113.77, 130.176.0.1",
        },
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1

    # Valid signed-in user on the same IP still succeeds.
    authed = client.get(
        "/api/feed",
        headers={
            "Authorization": f"Bearer {valid_token}",
            "X-Forwarded-For": "203.0.113.77, 130.176.0.1",
        },
    )
    assert authed.status_code == 200

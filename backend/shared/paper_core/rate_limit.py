"""Per-IP sliding-window rate limiter for unauthenticated Edge BFF requests.

Complements AWS WAFv2 edge rate limiting (100 req/min for non-signed-in callers,
2000 default for signed-in callers) by enforcing:
  1. Immediate per-IP capping without WAF's ~10-30s evaluation lag.
  2. Cryptographically accurate distinction: requests with spoofed/invalid Bearer
     tokens (HTTP 401) are still counted against the unauthenticated 100/min limit,
     while valid signed-in users are never impacted even behind shared NAT.
  3. Right-to-left X-Forwarded-For extraction so spoofed leftmost IPs cannot bypass
     per-IP tracking behind CloudFront + ALB.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


def has_bearer_auth(authorization: str | None) -> bool:
    """Return True when the Authorization header carries a non-empty Bearer token."""
    if not authorization:
        return False
    parts = authorization.strip().split(None, 1)
    return len(parts) == 2 and parts[0].lower() == "bearer" and bool(parts[1].strip())


def extract_client_ip(request: Request, trusted_proxy_hops: int = 0) -> str:
    """Extract the real client IP, ignoring spoofed leftmost X-Forwarded-For values.

    Behind CloudFront + ALB (trusted_proxy_hops=2), X-Forwarded-For has the form:
    ``<optional spoofed...>, <real_viewer_ip>, <cloudfront_edge_ip>``.
    Selecting ``parts[max(0, len(parts) - trusted_proxy_hops)]`` yields ``<real_viewer_ip>``.
    """
    if trusted_proxy_hops > 0:
        xff = request.headers.get("x-forwarded-for", "")
        parts = [part.strip() for part in xff.split(",") if part.strip()]
        if parts:
            idx = max(0, len(parts) - trusted_proxy_hops)
            return parts[idx]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """Bounded-memory, thread-safe per-key sliding-window rate limiter."""

    def __init__(
        self,
        *,
        limit: int = 100,
        window_seconds: float = 60.0,
        max_keys: int = 10_000,  # Cap in-memory tracked IPs to prevent memory growth under DDoS.
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = int(limit)
        self.window_seconds = max(1.0, float(window_seconds))
        self.max_keys = max(1, int(max_keys))
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._last_warn_at: dict[str, float] = {}

    def check_and_record(self, key: str) -> tuple[bool, int]:
        """Record a hit for ``key`` if under limit; return ``(allowed, retry_after_seconds)``."""
        if self.limit <= 0:
            return True, 0

        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if len(bucket) >= self.limit:
                    retry_after = max(1, math.ceil(self.window_seconds - (now - bucket[0])))
                    self._buckets.move_to_end(key)
                    return False, retry_after
            else:
                self._evict_if_full(cutoff)
                bucket = deque()
                self._buckets[key] = bucket

            bucket.append(now)
            self._buckets.move_to_end(key)
            return True, 0

    def should_log_block(self, key: str) -> bool:
        """Throttle block warning logs to at most once per window per IP to control log volume."""
        now = self._clock()
        with self._lock:
            prev = self._last_warn_at.get(key)
            if prev is not None and (now - prev) < self.window_seconds:
                return False
            if len(self._last_warn_at) >= self.max_keys:
                self._last_warn_at.clear()
            self._last_warn_at[key] = now
            return True

    def _evict_if_full(self, cutoff: float) -> None:
        if len(self._buckets) < self.max_keys:
            return
        # First drop expired entries from the oldest end; if still full, evict LRU entry.
        while len(self._buckets) >= self.max_keys:
            oldest_key, oldest_bucket = next(iter(self._buckets.items()))
            while oldest_bucket and oldest_bucket[0] <= cutoff:
                oldest_bucket.popleft()
            self._buckets.pop(oldest_key, None)
            self._last_warn_at.pop(oldest_key, None)


def install_unauthenticated_rate_limit_middleware(
    app: FastAPI,
    *,
    limit_per_min: int,
    trusted_proxy_hops: int = 0,
    window_seconds: float = 60.0,
    clock: Callable[[], float] = time.monotonic,
) -> SlidingWindowRateLimiter | None:
    """Attach HTTP middleware capping unauthenticated (and invalid-token 401) traffic per IP."""
    if limit_per_min <= 0:
        return None

    limiter = SlidingWindowRateLimiter(
        limit=limit_per_min,
        window_seconds=window_seconds,
        clock=clock,
    )

    def _too_many_requests_response(client_ip: str, path: str, retry_after: int) -> JSONResponse:
        if limiter.should_log_block(client_ip):
            logger.warning(
                "unauth_rate_limit_exceeded client_ip=%s path=%s limit=%d window_s=%.0f",
                client_ip,
                path,
                limit_per_min,
                window_seconds,
            )
        return JSONResponse(
            status_code=429,
            content={
                "detail": (
                    f"Rate limit exceeded ({limit_per_min} requests per minute for "
                    "unauthenticated users). Sign in for higher limits."
                )
            },
            headers={"Retry-After": str(retry_after)},
        )

    @app.middleware("http")
    async def _unauthenticated_rate_limit_middleware(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if path == "/ping" or request.method == "OPTIONS":
            return await call_next(request)

        client_ip = extract_client_ip(request, trusted_proxy_hops=trusted_proxy_hops)
        if not has_bearer_auth(request.headers.get("authorization")):
            allowed, retry_after = limiter.check_and_record(client_ip)
            if not allowed:
                return _too_many_requests_response(client_ip, path, retry_after)
            return await call_next(request)

        response = await call_next(request)
        if response.status_code == 401:
            # Spoofed/invalid/expired Bearer tokens still count toward the unauthenticated cap,
            # while valid signed-in users sharing an IP (e.g. NAT) are never affected.
            allowed, retry_after = limiter.check_and_record(client_ip)
            if not allowed:
                return _too_many_requests_response(client_ip, path, retry_after)
        return response

    return limiter


__all__ = [
    "SlidingWindowRateLimiter",
    "extract_client_ip",
    "has_bearer_auth",
    "install_unauthenticated_rate_limit_middleware",
]

"""Report in-flight work to AgentCore so busy sessions aren't terminated as idle.

AgentCore ends a session after ``idleRuntimeSessionTimeout`` unless ``/ping`` returns
``HealthyBusy``, even while an ``/invocations`` request is still running.
"""

from __future__ import annotations

import time
from typing import Literal

from starlette.types import ASGIApp, Receive, Scope, Send

PingStatus = Literal["Healthy", "HealthyBusy"]


class BusyTracker:
    """Count in-flight requests and remember when the ping status last changed."""

    def __init__(self) -> None:
        self._in_flight = 0
        self._changed_at = int(time.time())

    @property
    def status(self) -> PingStatus:
        return "HealthyBusy" if self._in_flight else "Healthy"

    @property
    def changed_at(self) -> int:
        """Unix time of the last status change (not of the last ping)."""
        return self._changed_at

    def begin(self) -> None:
        self._in_flight += 1
        if self._in_flight == 1:
            self._changed_at = int(time.time())

    def end(self) -> None:
        self._in_flight -= 1
        if self._in_flight == 0:
            self._changed_at = int(time.time())


class BusyTrackingMiddleware:
    """Mark the runtime busy until each response, including an SSE stream, has finished.

    Plain ASGI rather than ``BaseHTTPMiddleware`` so streamed bodies aren't buffered or wrapped.
    """

    def __init__(self, app: ASGIApp, tracker: BusyTracker) -> None:
        self.app = app
        self.tracker = tracker

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/ping":
            await self.app(scope, receive, send)
            return
        self.tracker.begin()
        try:
            await self.app(scope, receive, send)
        finally:
            self.tracker.end()

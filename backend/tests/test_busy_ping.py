"""/ping must report HealthyBusy during in-flight work or AgentCore kills the session as idle."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from app.config import Settings
from app.main import create_app
from paper_core.dynamodb_store import create_local_dynamodb_paper_store


class _BlockingSystem:
    """Agent system whose work blocks until the test releases it."""

    def __init__(self, *, fail: bool = False) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.fail = fail
        self.image_store = None

    async def _work(self) -> None:
        self.started.set()
        await self.release.wait()
        if self.fail:
            raise RuntimeError("boom")

    async def invoke(self, *_args: Any, **_kwargs: Any) -> Any:
        await self._work()
        return SimpleNamespace(
            answer="done", session_id="s", model_id="m", structured_answer=None, visuals=[],
            sources=[], loop_trace=[], metrics={}, decisions=[], notebooks={}, session_state={},
            stash=[], ingested_papers=[],
        )

    async def invoke_stream(self, *_args: Any, **_kwargs: Any) -> Any:
        yield {"type": "status"}
        await self._work()
        yield {"type": "done"}


async def _ping_during(tmp_path: Path, path: str, *, fail: bool = False) -> tuple[list[dict[str, Any]], Any]:
    cfg = Settings(data_dir=str(tmp_path))
    system = _BlockingSystem(fail=fail)
    app = create_app(
        settings=cfg,
        paper_store=create_local_dynamodb_paper_store(data_dir=str(tmp_path)),
        agent_system=system,  # type: ignore[arg-type]
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        pings = [(await client.get("/ping")).json()]
        request = asyncio.create_task(client.post(path, json={"prompt": "hi"}))
        await asyncio.wait_for(system.started.wait(), timeout=10)
        pings.append((await client.get("/ping")).json())
        system.release.set()
        response = await asyncio.wait_for(request, timeout=10)
        pings.append((await client.get("/ping")).json())
    return pings, response


async def test_ping_is_busy_while_invocation_runs(tmp_path: Path) -> None:
    pings, _ = await _ping_during(tmp_path, "/invocations")
    assert [p["status"] for p in pings] == ["Healthy", "HealthyBusy", "Healthy"]


async def test_ping_is_busy_until_stream_finishes(tmp_path: Path) -> None:
    pings, response = await _ping_during(tmp_path, "/invocations/stream")
    assert response.status_code == 200
    assert [p["status"] for p in pings] == ["Healthy", "HealthyBusy", "Healthy"]


async def test_ping_recovers_after_failed_invocation(tmp_path: Path) -> None:
    pings, response = await _ping_during(tmp_path, "/invocations", fail=True)
    assert response.json()["error"]
    assert [p["status"] for p in pings] == ["Healthy", "HealthyBusy", "Healthy"]


def test_status_timestamp_only_moves_on_status_change(monkeypatch: Any) -> None:
    from app import busy_tracker

    now = [100.0]
    monkeypatch.setattr(busy_tracker.time, "time", lambda: now[0])
    tracker = busy_tracker.BusyTracker()
    now[0] = 110.0
    assert (tracker.status, tracker.changed_at) == ("Healthy", 100)
    tracker.begin()
    now[0] = 120.0
    tracker.begin()
    tracker.end()
    assert (tracker.status, tracker.changed_at) == ("HealthyBusy", 110)
    tracker.end()
    assert (tracker.status, tracker.changed_at) == ("Healthy", 120)

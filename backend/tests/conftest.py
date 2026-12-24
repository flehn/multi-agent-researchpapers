"""Shared pytest fixtures, hermetic env isolation, and reusable test helpers."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import re
import sys
import threading
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import pymupdf
import pytest
from app.agents.models import ModelProviderFactory
from app.config import Settings
from pydantic import BaseModel
from strands.models.model import Model
from strands.types.content import Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec

T = TypeVar("T", bound=BaseModel)
StepResponder = Callable[[Messages, list[ToolSpec], str], dict[str, Any]]

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

TINY_PNG_BYTES: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)

_CACHED_BFF_CREATE_APP: Any | None = None
_CACHED_WORKER_MODULE: Any | None = None


@pytest.fixture(autouse=True)
def _isolate_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests hermetic: never leak live API keys or spawn MCP subprocesses by default."""
    for var in (
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "NEMOTRON_API_KEY",
        "ELSEVIER_API_KEY",
        "ELSEVIER_INSTTOKEN",
        "ELSEVIER_API_KEY_SECRET_ARN",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ENABLE_PAPER_SEARCH_MCP", "false")
    from paper_core.elsevier import reset_elsevier_state

    reset_elsevier_state()


def load_bff_create_app() -> Any:
    """Load and cache ``backend/bff/app/main.py::create_app`` without re-executing per test file."""
    global _CACHED_BFF_CREATE_APP
    if _CACHED_BFF_CREATE_APP is None:
        bff_path = Path(__file__).resolve().parents[1] / "bff" / "app" / "main.py"
        spec = importlib.util.spec_from_file_location("bff_main_shared", bff_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["bff_main_shared"] = mod
        spec.loader.exec_module(mod)
        _CACHED_BFF_CREATE_APP = mod.create_app
    return _CACHED_BFF_CREATE_APP


def load_worker_module() -> Any:
    """Load and cache ``backend/worker/ingestion_worker.py``."""
    global _CACHED_WORKER_MODULE
    if _CACHED_WORKER_MODULE is None:
        worker_path = Path(__file__).resolve().parents[1] / "worker" / "ingestion_worker.py"
        spec = importlib.util.spec_from_file_location("ingestion_worker_shared", worker_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["ingestion_worker_shared"] = mod
        spec.loader.exec_module(mod)
        _CACHED_WORKER_MODULE = mod
    return _CACHED_WORKER_MODULE


def build_minimal_pdf(text: str) -> bytes:
    """Construct a valid single-page PDF containing the given ASCII text (or blank if empty)."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1") if text else b""
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def build_multipage_pdf(title: str, num_pages: int = 3) -> bytes:
    """Construct a multi-page PDF via PyMuPDF."""
    doc = pymupdf.open()
    for idx in range(num_pages):
        page = doc.new_page()
        page.insert_text(
            (72, 72),
            f"{title}\nPage {idx + 1} of {num_pages}\nAbstract and experimental results on page {idx + 1}.",
        )
    data = doc.tobytes()
    doc.close()
    return data


def parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    """Parse SSE ``data:`` JSON payloads from a streamed HTTP response body."""
    events: list[dict[str, Any]] = []
    for frame in raw_text.replace("\r\n", "\n").split("\n\n"):
        data_lines = [
            line[5:].lstrip() for line in frame.splitlines() if line.startswith("data:")
        ]
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events


def extract_paper_id_from_search_result(raw_text: str) -> str:
    """Extract the first paper_id from a ``search_papers`` toolResult payload."""
    try:
        parsed = json.loads(raw_text)
    except Exception:
        parsed = ast.literal_eval(raw_text)
    if isinstance(parsed, dict) and parsed.get("papers"):
        return str(parsed["papers"][0]["paper_id"])
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        meta = parsed[0].get("metadata") or {}
        if meta.get("paper_id"):
            return str(meta["paper_id"])
    match = re.search(r"Paper ID:\s*([A-Za-z0-9_-]+)", raw_text)
    assert match is not None, f"Could not extract paper_id from search_papers result: {raw_text}"
    return match.group(1)


class SequenceStubModel(Model):
    """Minimal Strands Model test double emitting real Strands StreamEvents."""

    def __init__(
        self,
        *,
        steps: Sequence[dict[str, Any]] | None = None,
        responder: StepResponder | None = None,
    ) -> None:
        self._steps = list(steps or [])
        self._responder = responder
        self._cursor = 0
        self._lock = threading.Lock()
        self._config: dict[str, Any] = {
            "model_id": "test-model",
            "context_window_limit": 128_000,
        }

    def get_config(self) -> dict[str, Any]:
        return dict(self._config)

    def update_config(self, **model_config: Any) -> None:
        self._config.update(model_config)

    async def structured_output(
        self,
        output_model: type[T],
        prompt: Messages,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        chunks: list[str] = []
        async for ev in self.stream(prompt, system_prompt=system_prompt):
            if "contentBlockDelta" in ev:
                delta = ev["contentBlockDelta"].get("delta", {})
                if "text" in delta:
                    chunks.append(delta["text"])
        yield {"output": output_model.model_validate_json("".join(chunks))}

    async def stream(
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        invocation_state: dict[str, Any] | None = None,
        model_state: dict[str, Any] | None = None,
        dynamic_trailing_blocks: int = 0,
        cancel_signal: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        if cancel_signal is not None and cancel_signal.is_set():
            return

        specs = tool_specs or []
        if self._responder is not None:
            step = self._responder(messages, specs, system_prompt or "")
        else:
            with self._lock:
                if self._cursor < len(self._steps):
                    step = self._steps[self._cursor]
                    self._cursor += 1
                else:
                    step = {"text": "done"}

        yield {"messageStart": {"role": "assistant"}}
        thinking = step.get("thinking")
        if isinstance(thinking, str) and thinking:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"reasoningContent": {"text": thinking}}}}
            yield {"contentBlockStop": {}}
        if "tool_calls" in step:
            for call in step["tool_calls"]:
                tu_id = f"tu_{uuid.uuid4().hex[:8]}"
                yield {
                    "contentBlockStart": {
                        "start": {"toolUse": {"name": call["name"], "toolUseId": tu_id}}
                    }
                }
                yield {
                    "contentBlockDelta": {
                        "delta": {"toolUse": {"input": json.dumps(call.get("input", {}))}}
                    }
                }
                yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            text = str(step.get("text", ""))
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

        yield {
            "metadata": {
                "usage": {"inputTokens": 25, "outputTokens": 15, "totalTokens": 40},
                "metrics": {"latencyMs": 1},
            }
        }


class StubModelFactory(ModelProviderFactory):
    """Test factory returning fresh SequenceStubModel instances per agent role."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        orchestrator_responder: StepResponder | None = None,
        specialist_responder: StepResponder | None = None,
    ) -> None:
        super().__init__(settings or Settings())
        self._orchestrator_responder = orchestrator_responder
        self._specialist_responder = specialist_responder
        self.requested_thinking_levels: list[str | None] = []
        self.requested_web_search_flags: list[bool | None] = []

    def build(
        self,
        role: Literal[
            "orchestrator", "specialist", "download_agent", "reference_crawler", "image_agent"
        ] = "orchestrator",
        *,
        thinking_level_override: str | None = None,
        enable_web_search: bool | None = None,
        model_id_override: str | None = None,
    ) -> Model:
        del model_id_override
        self.requested_thinking_levels.append(thinking_level_override)
        self.requested_web_search_flags.append(enable_web_search)
        responder = (
            self._orchestrator_responder
            if role == "orchestrator" or self._specialist_responder is None
            else self._specialist_responder
        )
        return SequenceStubModel(responder=responder)


def latest_turn_prompt_and_results(messages: Messages) -> tuple[str, dict[str, list[str]]]:
    """Extract the latest user prompt and tool results from Strands messages."""
    start = 0
    for idx, msg in enumerate(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", [])
        if any("text" in b for b in content) and not any("toolResult" in b for b in content):
            start = idx

    turn = messages[start:]
    prompt = ""
    if turn:
        prompt = "\n".join(b["text"] for b in turn[0].get("content", []) if "text" in b)

    id_to_name: dict[str, str] = {}
    results: dict[str, list[str]] = {}
    for msg in turn:
        for block in msg.get("content", []):
            if "toolUse" in block:
                tu = block["toolUse"]
                id_to_name[tu.get("toolUseId", "")] = tu.get("name", "")
            elif "toolResult" in block:
                tr = block["toolResult"]
                name = id_to_name.get(tr.get("toolUseId", ""), "unknown")
                texts = [
                    item["text"]
                    for item in tr.get("content", [])
                    if isinstance(item, dict) and "text" in item
                ]
                results.setdefault(name, []).append("\n".join(texts))
    return prompt, results

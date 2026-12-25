"""Start ``paper_search_mcp`` and list its tools before the server itself has loaded.

A new AgentCore session needs up to 14 s to read the server's files from disk. The image build
saves the server's answers to ``initialize`` and ``tools/list`` (``--save-answers``). This script
sends them right away and loads the server at the same time, so the model can start while the
server loads. Only a search has to wait for it. Without the saved file, the server answers itself.

The server imports ``pypdf`` at startup, which adds ~21 MB of files (``cryptography``, ``PIL``)
that only its ``read_*`` tools use. Reading them from a cold container image is slow, and those
tools aren't on our allowlist, so the real ``pypdf`` is loaded only on first use.

Run as a script (``python -P paper_search_server.py``) in its own process; it must not import
``app`` code, because the child gets a minimal environment.
"""

from __future__ import annotations

import importlib
import json
import os
import resource
import sys
import threading
import time
from types import ModuleType
from typing import Any

# Keep these imports small: every file read here delays the first answer.

SAVED_ANSWERS = os.path.splitext(os.path.abspath(__file__))[0] + ".json"


def process_age_ms() -> int:
    """Time since the agent started this process, including Python's own start (Linux only)."""
    with open("/proc/self/stat") as stat:
        started = int(stat.read().rpartition(")")[2].split()[19]) / os.sysconf("SC_CLK_TCK")
    return round((time.clock_gettime(time.CLOCK_BOOTTIME) - started) * 1000)


def defer_pypdf() -> None:
    """Replace ``pypdf`` with a stand-in that loads the real package on first use."""
    stand_in = ModuleType("pypdf")

    def load_real() -> ModuleType:
        if sys.modules.get("pypdf") is stand_in:
            del sys.modules["pypdf"]
        return importlib.import_module("pypdf")

    def pdf_reader(*args: Any, **kwargs: Any) -> Any:
        return load_real().PdfReader(*args, **kwargs)

    def load_attribute(name: str) -> Any:
        # The import system probes names like __path__, which must not trigger the real import.
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(load_real(), name)

    stand_in.PdfReader = pdf_reader  # type: ignore[attr-defined]
    # Any other name (none today) loads the real package right away instead of failing.
    stand_in.__getattr__ = load_attribute  # type: ignore[method-assign]
    sys.modules["pypdf"] = stand_in


def log(line: str) -> None:
    """Log to stderr, because stdout carries the MCP protocol."""
    print(line, file=sys.stderr, flush=True)


class ClientOutput:
    """The client's side of stdout. Drops the server's answers to requests we already answered."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answered: set[Any] = set()

    def answer(self, request_id: Any, result: Any) -> None:
        self._answered.add(request_id)
        self._send(json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}) + "\n")

    def write(self, line: str) -> None:
        if self._answered:
            message = json.loads(line)
            if "method" not in message and message.get("id") in self._answered:
                self._answered.discard(message["id"])
                return
        self._send(line)

    def flush(self) -> None:
        """Nothing to do: every line is flushed when it is sent."""

    def _send(self, line: str) -> None:
        with self._lock:
            sys.stdout.buffer.write(line.encode())
            sys.stdout.buffer.flush()


def relay_requests(
    saved: dict[str, Any], server_input: Any, output: ClientOutput, load_server: threading.Event
) -> None:
    """Answer what we can from ``saved`` and pass every message on to the server."""
    script_ms = process_age_ms()
    for line in sys.stdin.buffer:
        try:
            message = json.loads(line)
        except ValueError:
            message = None
        if isinstance(message, dict) and "id" in message:
            method = message.get("method")
            version = (message.get("params") or {}).get("protocolVersion")
            # For another protocol version the server has to negotiate itself.
            known = method == "tools/list" or (
                method == "initialize" and version == saved.get(method, {}).get("protocolVersion")
            )
            if known and method in saved:
                output.answer(message["id"], saved[method])
            if method != "initialize" or not known:
                # Loading can block this thread (native libraries are loaded
                # with the interpreter locked), so it starts only once the tools are listed.
                if not load_server.is_set():
                    log(f"paper_search_tools_listed age_ms={process_age_ms()} script_ms={script_ms}")
                load_server.set()
        server_input.write(line)
        server_input.flush()
    # The agent has closed the connection, so a server that is still loading isn't needed.
    os._exit(0)


def load_saved_answers() -> dict[str, Any]:
    try:
        with open(SAVED_ANSWERS, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return {}


def save_answers() -> None:
    """Ask the real server for its answers and save them (runs during the image build)."""
    import subprocess

    from mcp.types import LATEST_PROTOCOL_VERSION

    if os.path.exists(SAVED_ANSWERS):
        os.remove(SAVED_ANSWERS)
    client = {"name": "image-build", "version": "1"}
    params = {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": client}
    answers: dict[str, Any] = {}
    with subprocess.Popen(
        [sys.executable, "-P", __file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as server:
        assert server.stdin and server.stdout

        def send(message: dict[str, Any]) -> None:
            server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            server.stdin.flush()

        send({"id": 1, "method": "initialize", "params": params})
        answers["initialize"] = json.loads(server.stdout.readline())["result"]
        send({"method": "notifications/initialized"})
        send({"id": 2, "method": "tools/list"})
        answers["tools/list"] = json.loads(server.stdout.readline())["result"]
    if not answers["tools/list"]["tools"]:
        raise RuntimeError("paper_search_mcp lists no tools")
    with open(SAVED_ANSWERS, "w", encoding="utf-8") as file:
        json.dump(answers, file)


def main() -> None:
    read_end, write_end = os.pipe()
    output = ClientOutput()
    saved = load_saved_answers()
    load_server = threading.Event()
    if not saved:
        load_server.set()
    threading.Thread(
        target=relay_requests,
        args=(saved, os.fdopen(write_end, "wb"), output, load_server),
        daemon=True,
    ).start()
    load_server.wait()

    started_at = time.perf_counter()
    defer_pypdf()
    import anyio
    from mcp.server.stdio import stdio_server
    from paper_search_mcp.server import mcp

    import_ms = round((time.perf_counter() - started_at) * 1000)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Little CPU time but a long import means the host was waiting for image files.
    log(
        f"paper_search_server_ready import_ms={import_ms} "
        f"cpu_ms={round(time.process_time() * 1000)} "
        f"read_mb={usage.ru_inblock * 512 / 1e6:.1f} major_faults={usage.ru_majflt}"
    )

    async def serve() -> None:
        requests: Any = anyio.wrap_file(os.fdopen(read_end, encoding="utf-8"))
        answers: Any = anyio.wrap_file(output)  # type: ignore[type-var]
        server = mcp._mcp_server  # FastMCP.run() offers no way to pass our own streams.
        async with stdio_server(requests, answers) as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    anyio.run(serve)


if __name__ == "__main__":
    if "--save-answers" in sys.argv:
        save_answers()
    else:
        main()

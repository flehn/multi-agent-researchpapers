"""Start ``paper_search_mcp`` without loading its PDF stack.

The server imports ``pypdf`` at startup, which adds ~21 MB of files (``cryptography``, ``PIL``)
that only its ``read_*`` tools use. Reading them from a cold container image is slow, and those
tools aren't on our allowlist, so the real ``pypdf`` is loaded only on first use.

Run as a script (``python -P paper_search_server.py``) in its own process; it must not import
``app`` code, because the child gets a minimal environment.
"""

from __future__ import annotations

import importlib
import resource
import sys
import time
from types import ModuleType
from typing import Any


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


def main() -> None:
    started_at = time.perf_counter()
    defer_pypdf()
    from paper_search_mcp.server import main as serve

    # stdout carries the MCP protocol, so log to stderr.
    import_ms = round((time.perf_counter() - started_at) * 1000)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Little CPU time but a long import means the host was waiting for image files.
    print(
        f"paper_search_server_ready import_ms={import_ms} "
        f"cpu_ms={round(time.process_time() * 1000)} "
        f"read_mb={usage.ru_inblock * 512 / 1e6:.1f} major_faults={usage.ru_majflt}",
        file=sys.stderr,
        flush=True,
    )
    serve()


if __name__ == "__main__":
    main()

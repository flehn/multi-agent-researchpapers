"""Observable, guarded Strands agent loop components."""

from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
    get_or_create_working_memory,
    read_working_memory,
    write_working_memory,
)

__all__ = [
    "WORKING_MEMORY_STATE_KEY",
    "AgentLoopTracerPlugin",
    "SharedWorkingMemory",
    "ToolQuotaHook",
    "TraceEntry",
    "get_or_create_working_memory",
    "read_working_memory",
    "register_loop_middlewares",
    "write_working_memory",
]

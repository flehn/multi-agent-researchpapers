"""Observable, guarded Strands agent loop components."""

from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.python_repl_guard import PythonReplGuardHook, check_python_repl_code
from app.loop.safety_guard import (
    ModelInputSafetyGuardHook,
    build_safety_guard_summary,
    record_pre_screened_inputs,
)
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    TraceEntry,
    get_or_create_working_memory,
)

__all__ = [
    "WORKING_MEMORY_STATE_KEY",
    "AgentLoopTracerPlugin",
    "ModelInputSafetyGuardHook",
    "PythonReplGuardHook",
    "SharedWorkingMemory",
    "ToolQuotaHook",
    "TraceEntry",
    "build_safety_guard_summary",
    "check_python_repl_code",
    "get_or_create_working_memory",
    "record_pre_screened_inputs",
    "register_loop_middlewares",
]

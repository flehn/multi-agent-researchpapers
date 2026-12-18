"""Deterministic pre-execution guardrail for ``python_repl`` inside the isolated sandbox.

Blocks IPython/shell escapes, OS/process spawning, sandbox filesystem & environment
reconnaissance, and oversized file/image/memory allocations (> configurable byte cap,
default 50 MB) before any code is sent to Bedrock AgentCore Code Interpreter.
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

from strands.hooks import BeforeToolCallEvent, HookProvider, HookRegistry

from app.loop.working_memory import get_or_create_working_memory

logger = logging.getLogger(__name__)

DEFAULT_MAX_SANDBOX_OUTPUT_BYTES = 50 * 1024 * 1024  # 50 MiB

# Line-level IPython shell escape and cell/line magic patterns.
_IPYTHON_SHELL_RE = re.compile(
    r"^\s*(?:!(?!=)|%%\s*(?:bash|sh|script|system|cmd|ruby|perl)\b|"
    r"%\s*(?:system|sx|sc|bash|sh|ls|ll|cat|env|pwd|cd)\b)",
    re.IGNORECASE,
)
_IPYTHON_ASSIGN_BANG_RE = re.compile(r"=\s*!(?!=)")
_IPYTHON_API_RE = re.compile(
    r"\bget_ipython\s*\(\s*\)\s*\.\s*(?:system|getoutput|run_line_magic|run_cell_magic)\b"
)
_RAW_SHELL_DISKFILL_RE = re.compile(
    r"\b(?:dd\s+if=|fallocate\b|truncate\s+-s\b)",
    re.IGNORECASE,
)

_BLOCKED_MODULES = frozenset({"subprocess", "pty", "commands", "posix", "nt"})
_BLOCKED_OS_ATTRS = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "forkpty",
        "kill",
        "killpg",
        "truncate",
        "ftruncate",
        "environ",
        "environb",
        "getenv",
        "getenvb",
        "putenv",
        "chroot",
        "setuid",
        "setgid",
    }
)
_SENSITIVE_PATH_PREFIXES = (
    "/opt/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/root/",
    "/dev/",
    "/var/run",
    "/usr/bin",
    "/usr/sbin",
    "/sbin/",
)
_SENSITIVE_EXACT_PATHS = frozenset({"/opt", "/etc", "/proc", "/sys", "/root", "/dev"})
_SENSITIVE_MARKERS = (
    "genesis1p-tools",
    "169.254.169.254",
    ".aws/credentials",
    ".aws/config",
    "aws_secret_access_key",
    "aws_session_token",
    "openrouter_api_key",
    "gemini_api_key",
)

_PIL_MODE_BYTES: dict[str, int] = {
    "1": 1,
    "L": 1,
    "P": 1,
    "LA": 2,
    "RGB": 3,
    "YCbCr": 3,
    "LAB": 3,
    "HSV": 3,
    "RGBA": 4,
    "RGBX": 4,
    "CMYK": 4,
    "I": 4,
    "F": 4,
}
_NUMPY_DTYPE_BYTES: dict[str, int] = {
    "bool": 1,
    "bool_": 1,
    "int8": 1,
    "uint8": 1,
    "byte": 1,
    "ubyte": 1,
    "int16": 2,
    "uint16": 2,
    "float16": 2,
    "int32": 4,
    "uint32": 4,
    "float32": 4,
    "int64": 8,
    "uint64": 8,
    "float64": 8,
    "float": 8,
    "int": 8,
    "complex64": 8,
    "complex128": 16,
}


def _eval_const_int(node: ast.AST, *, depth: int = 0) -> int | None:
    """Safely evaluate bounded constant integer expressions (e.g. ``7 * 1024**3``)."""
    if depth > 8:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_const_int(node.operand, depth=depth + 1)
        if val is None:
            return None
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        left = _eval_const_int(node.left, depth=depth + 1)
        right = _eval_const_int(node.right, depth=depth + 1)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        if isinstance(node.op, ast.Pow):
            if 0 <= right <= 40 and abs(left) <= 10**6:
                return int(left**right)
            return None
        if isinstance(node.op, ast.LShift):
            if 0 <= right <= 40:
                return left << right
            return None
    return None


def _eval_const_shape(node: ast.AST) -> list[int] | None:
    single = _eval_const_int(node)
    if single is not None:
        return [single]
    if isinstance(node, (ast.Tuple, ast.List)):
        dims: list[int] = []
        for elt in node.elts:
            val = _eval_const_int(elt)
            if val is None or val < 0:
                return None
            dims.append(val)
        return dims
    return None


def _check_sensitive_string(value: str) -> str | None:
    stripped = value.strip()
    lowered = stripped.lower()
    for marker in _SENSITIVE_MARKERS:
        if marker in lowered:
            return f"Probing restricted path or secret marker ('{marker}') is not allowed."
    if lowered in _SENSITIVE_EXACT_PATHS:
        return f"Inspecting restricted system directory ('{stripped}') is not allowed."
    for prefix in _SENSITIVE_PATH_PREFIXES:
        if lowered.startswith(prefix) or f" {prefix}" in lowered or f'"{prefix}' in lowered or f"'{prefix}" in lowered:
            return f"Inspecting restricted system path ('{prefix}') is not allowed."
    return None


def _extract_dtype_bytes(call: ast.Call) -> int:
    for kw in call.keywords:
        if kw.arg == "dtype":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return _NUMPY_DTYPE_BYTES.get(kw.value.value.strip().lower(), 8)
            if isinstance(kw.value, ast.Attribute):
                return _NUMPY_DTYPE_BYTES.get(kw.value.attr.lower(), 8)
            if isinstance(kw.value, ast.Name):
                return _NUMPY_DTYPE_BYTES.get(kw.value.id.lower(), 8)
    return 8


def check_python_repl_code(
    code: str,
    *,
    max_output_bytes: int = DEFAULT_MAX_SANDBOX_OUTPUT_BYTES,
) -> str | None:
    """Return a refusal reason if ``code`` violates sandbox guardrails, else ``None``."""
    raw = code or ""
    if not raw.strip():
        return None

    limit_mb = max(1, round(max_output_bytes / (1024 * 1024)))

    # 1. Line-level IPython shell escape & magic checks (runs even when code is not valid Python).
    for line in raw.splitlines():
        if _IPYTHON_SHELL_RE.match(line):
            return "Shell escapes (`!`, `%%bash`, `%system`, `%ls`, etc.) are disabled in python_repl."
        if _IPYTHON_ASSIGN_BANG_RE.search(line):
            return "IPython shell-capture syntax (`= !cmd`) is disabled in python_repl."

    if _IPYTHON_API_RE.search(raw):
        return "Calling get_ipython() shell/magic APIs is disabled in python_repl."
    if _RAW_SHELL_DISKFILL_RE.search(raw):
        return "Disk-fill utilities (`dd`, `fallocate`, `truncate -s`) are disabled in python_repl."

    # 2. Parse Python AST for reliable inspection of imports, calls, paths, and allocations.
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        # Non-Python syntax (e.g. partial shell command) still checked for sensitive markers/paths.
        return _check_sensitive_string(raw)

    os_aliases: set[str] = {"os"}
    np_aliases: set[str] = {"np", "numpy"}
    image_aliases: set[str] = {"Image"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _BLOCKED_MODULES:
                    return f"Importing '{alias.name}' is disabled in python_repl."
                if root == "os":
                    os_aliases.add(alias.asname or "os")
                if root == "numpy":
                    np_aliases.add(alias.asname or "numpy")

        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".", 1)[0]
            if module in _BLOCKED_MODULES:
                return f"Importing from '{node.module}' is disabled in python_repl."
            if module == "os":
                for alias in node.names:
                    if alias.name == "*" or alias.name in _BLOCKED_OS_ATTRS:
                        return f"Importing 'os.{alias.name}' is disabled in python_repl."
            if module == "PIL":
                for alias in node.names:
                    if alias.name == "Image":
                        image_aliases.add(alias.asname or "Image")

        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            reason = _check_sensitive_string(node.value)
            if reason:
                return reason

        elif isinstance(node, ast.Attribute):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id in os_aliases
                and node.attr in _BLOCKED_OS_ATTRS
            ):
                return f"Accessing 'os.{node.attr}' is disabled in python_repl."

        elif isinstance(node, ast.Call):
            # Dynamic import bypasses: __import__("subprocess") / importlib.import_module("subprocess")
            if isinstance(node.func, ast.Name) and node.func.id in {"__import__", "getattr"}:
                for arg in node.args:
                    if (
                        isinstance(arg, ast.Constant)
                        and isinstance(arg.value, str)
                        and (
                            arg.value.split(".", 1)[0] in _BLOCKED_MODULES
                            or arg.value in _BLOCKED_OS_ATTRS
                        )
                    ):
                        return f"Dynamic access to '{arg.value}' is disabled in python_repl."
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "import_module"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.split(".", 1)[0] in _BLOCKED_MODULES
            ):
                return f"Dynamic import of '{node.args[0].value}' is disabled in python_repl."

            # Sparse-file / large file truncation or seek > max_output_bytes.
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"truncate", "seek"}
                and node.args
            ):
                size_val = _eval_const_int(node.args[0])
                if size_val is not None and size_val > max_output_bytes:
                    return (
                        f"File {node.func.attr} size ({size_val:,} bytes) exceeds the "
                        f"{limit_mb} MB sandbox limit."
                    )

            # PIL Image.new(mode, (width, height)) oversized image guard.
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "new"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in image_aliases
            ):
                mode_node = node.args[0] if len(node.args) >= 1 else None
                size_node = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_node = kw.value
                    elif kw.arg == "size":
                        size_node = kw.value
                dims = _eval_const_shape(size_node) if size_node is not None else None
                if dims and len(dims) == 2:
                    mode_str = (
                        mode_node.value
                        if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str)
                        else "RGBA"
                    )
                    bpp = _PIL_MODE_BYTES.get(mode_str, 4)
                    estimated = dims[0] * dims[1] * bpp
                    if estimated > max_output_bytes:
                        return (
                            f"PIL Image.new({mode_str!r}, {tuple(dims)}) allocates ~{estimated:,} bytes, "
                            f"exceeding the {limit_mb} MB sandbox limit."
                        )

            # bytes(N) / bytearray(N) oversized allocation guard.
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in {"bytes", "bytearray"}
                and node.args
            ):
                size_val = _eval_const_int(node.args[0])
                if size_val is not None and size_val > max_output_bytes:
                    return (
                        f"{node.func.id}({size_val:,}) exceeds the {limit_mb} MB sandbox limit."
                    )

            # NumPy oversized array allocation guard (zeros, ones, empty, full).
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in {"zeros", "ones", "empty", "full"}
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in np_aliases
                and node.args
            ):
                dims = _eval_const_shape(node.args[0])
                if dims:
                    total_elems = 1
                    for d in dims:
                        total_elems *= d
                        if total_elems > max_output_bytes:
                            break
                    est_bytes = total_elems * _extract_dtype_bytes(node)
                    if est_bytes > max_output_bytes:
                        return (
                            f"NumPy {node.func.attr}({tuple(dims)}) allocates ~{est_bytes:,} bytes, "
                            f"exceeding the {limit_mb} MB sandbox limit."
                        )

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            # Guard against b"\x00" * (100 * 1024 * 1024) or "a" * 100_000_000.
            for seq_node, mult_node in ((node.left, node.right), (node.right, node.left)):
                if isinstance(seq_node, ast.Constant) and isinstance(seq_node.value, (bytes, str)):
                    mult = _eval_const_int(mult_node)
                    if mult is not None and len(seq_node.value) * mult > max_output_bytes:
                        return (
                            f"Repeating a literal to {len(seq_node.value) * mult:,} bytes "
                            f"exceeds the {limit_mb} MB sandbox limit."
                        )

    return None


class PythonReplGuardHook(HookProvider):
    """Fail-closed BeforeToolCallEvent hook enforcing ``python_repl`` guardrails."""

    def __init__(
        self,
        *,
        agent_name: str = "paper_agent",
        max_output_bytes: int = DEFAULT_MAX_SANDBOX_OUTPUT_BYTES,
    ) -> None:
        self.agent_name = agent_name
        self.max_output_bytes = max(1024, int(max_output_bytes))

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._enforce_guard)

    def _enforce_guard(self, event: BeforeToolCallEvent) -> None:
        tool_name = str(event.tool_use.get("name") or "")
        if tool_name != "python_repl":
            return

        limit_mb = max(1, round(self.max_output_bytes / (1024 * 1024)))
        try:
            raw_input = event.tool_use.get("input")
            code = str(raw_input.get("code") or "") if isinstance(raw_input, dict) else ""
            reason = check_python_repl_code(code, max_output_bytes=self.max_output_bytes)
        except Exception as exc:
            # Fail closed for sandbox security (AGENTS.md §6).
            reason = f"Guardrail inspection failed ({type(exc).__name__}); blocking execution."

        if reason is None:
            return

        logger.warning(
            "python_repl_guard_blocked agent=%s reason=%s",
            self.agent_name,
            reason,
        )
        inv_state = getattr(event, "invocation_state", None)
        if isinstance(inv_state, dict):
            wm = get_or_create_working_memory(inv_state)
            wm.record_trace(
                self.agent_name,
                "guard",
                "python_repl_blocked",
                tool_name=tool_name,
                tool_use_id=event.tool_use.get("toolUseId"),
                reason=reason,
            )
        event.cancel_tool = (
            f"Blocked by python_repl guardrail: {reason} "
            f"Use python_repl strictly for research calculations, statistics, and plots "
            f"(outputs <= {limit_mb} MB). Do not run shell commands or inspect the OS/sandbox."
        )


__all__ = [
    "DEFAULT_MAX_SANDBOX_OUTPUT_BYTES",
    "PythonReplGuardHook",
    "check_python_repl_code",
]

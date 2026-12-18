"""Tests for Strands notebook persistence, strict sandbox isolation, and AgentCore Code Interpreter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from app.agents.orchestrator import AgentSystemFactory
from app.config import Settings
from app.main import create_app
from app.sandbox import (
    DEFAULT_AGENTCORE_CODE_INTERPRETER_ID,
    AgentCoreCodeInterpreterSandbox,
    create_sandbox,
)
from conftest import StubModelFactory, latest_turn_prompt_and_results
from fastapi.testclient import TestClient
from paper_core.dynamodb_store import create_local_dynamodb_paper_store
from paper_core.traces import LocalTraceStore
from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment


class FakeCodeInterpreterClient:
    """In-memory mock of boto3 ``bedrock-agentcore`` Code Interpreter data-plane client."""

    def __init__(self) -> None:
        self.started_sessions: list[dict[str, Any]] = []
        self.stopped_sessions: list[dict[str, Any]] = []
        self.invocations: list[dict[str, Any]] = []
        self.files: dict[str, bytes] = {}
        self._counter = 0

    def start_code_interpreter_session(self, **kwargs: Any) -> dict[str, Any]:
        self._counter += 1
        sid = f"ci-session-{self._counter}"
        self.started_sessions.append({"sessionId": sid, **kwargs})
        return {"sessionId": sid}

    def stop_code_interpreter_session(self, **kwargs: Any) -> dict[str, Any]:
        self.stopped_sessions.append(dict(kwargs))
        return {"sessionId": kwargs["sessionId"]}

    def invoke_code_interpreter(self, **kwargs: Any) -> dict[str, Any]:
        self.invocations.append(dict(kwargs))
        name = kwargs["name"]
        args = kwargs.get("arguments") or {}

        if name == "executeCode":
            code = str(args.get("code") or "")
            if "FAIL_STREAM" in code:
                return {"stream": [{"validationException": {"message": "bad payload"}}]}
            if "RAISE_ERR" in code:
                return {
                    "stream": [
                        {
                            "result": {
                                "isError": True,
                                "structuredContent": {"stdout": "", "stderr": "ZeroDivisionError\n", "exitCode": 1},
                                "content": [],
                            }
                        }
                    ]
                }
            return {
                "stream": [
                    {
                        "result": {
                            "isError": False,
                            "structuredContent": {
                                "stdout": f"sandbox_result({args.get('language')}): 42\n",
                                "stderr": "",
                                "exitCode": 0,
                            },
                            "content": [],
                        }
                    }
                ]
            }

        if name == "executeCommand":
            return {
                "stream": [
                    {
                        "result": {
                            "isError": False,
                            "structuredContent": {"stdout": f"ran:{args.get('command')}\n", "stderr": "", "exitCode": 0},
                            "content": [],
                        }
                    }
                ]
            }

        if name == "writeFiles":
            for item in args.get("content") or []:
                self.files[item["path"]] = (
                    bytes(item["blob"]) if "blob" in item else str(item.get("text", "")).encode("utf-8")
                )
            return {"stream": [{"result": {"isError": False, "content": []}}]}

        if name == "readFiles":
            path = args["paths"][0]
            if path not in self.files:
                return {"stream": [{"result": {"isError": True, "content": [{"type": "text", "text": f"missing: {path}"}]}}]}
            return {"stream": [{"result": {"isError": False, "content": [{"type": "resource", "resource": {"blob": self.files[path]}}]}}]}

        if name == "listFiles":
            return {
                "stream": [
                    {
                        "result": {
                            "isError": False,
                            "content": [{"type": "text", "name": k, "size": len(v)} for k, v in sorted(self.files.items())],
                        }
                    }
                ]
            }

        if name == "removeFiles":
            for path in args.get("paths") or []:
                self.files.pop(path, None)
            return {"stream": [{"result": {"isError": False, "content": []}}]}

        raise AssertionError(f"Unexpected Code Interpreter operation: {name}")


def test_notebook_persists_and_host_execution_is_strictly_blocked(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_notebook=True,
        enable_python_repl=True,
        sandbox_backend="none",
    )
    assert create_sandbox(cfg) is None
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    # Host environment is always rejected even if injected directly
    host_system = AgentSystemFactory(
        cfg, paper_store=store, sandbox_factory=lambda _sid: NotASandboxLocalEnvironment()
    )
    with pytest.raises(ValueError, match="NotASandboxLocalEnvironment"):
        host_system._resolve_sandbox("sess-bad")

    def responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {spec["name"] for spec in tool_specs}
        assert "notebook" in tool_names
        assert "python_repl" not in tool_names

        if "save plan" in prompt.lower():
            if "notebook" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "notebook",
                            "input": {"mode": "create", "name": "synthesis", "new_str": "# Plan\n- Compare RCTs"},
                        }
                    ]
                }
            return {"text": "Saved synthesis plan."}

        if "notebook" not in results:
            return {"tool_calls": [{"name": "notebook", "input": {"mode": "read", "name": "synthesis"}}]}
        return {"text": f"Notebook: {results['notebook'][-1]}"}

    system = AgentSystemFactory(
        cfg, paper_store=store, trace_store=trace_store, model_factory=StubModelFactory(cfg, orchestrator_responder=responder)
    )
    client = TestClient(create_app(settings=cfg, paper_store=store, trace_store=trace_store, agent_system=system))

    t1 = client.post("/invocations", json={"prompt": "Please save plan", "session_id": "sess-nb-1"})
    assert t1.status_code == 200 and "Saved synthesis plan" in t1.json()["response"]

    t2 = client.post("/invocations", json={"prompt": "Read my synthesis notebook", "session_id": "sess-nb-1"})
    assert t2.status_code == 200 and "Compare RCTs" in t2.json()["response"]


def test_python_repl_runs_in_agentcore_sandbox_with_lazy_start_and_cleanup(tmp_path: Path) -> None:
    fake_ci = FakeCodeInterpreterClient()
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_notebook=True,
        enable_python_repl=True,
        sandbox_backend="agentcore",
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    def responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {spec["name"] for spec in tool_specs}
        assert {"notebook", "python_repl"} <= tool_names
        assert "sandbox_shell" not in tool_names and "sandbox_file_editor" not in tool_names
        if "skip python" in prompt.lower():
            return {"text": "Answered without running Python."}
        if "python_repl" not in results:
            return {"tool_calls": [{"name": "python_repl", "input": {"code": "print(21 * 2)"}}]}
        return {"text": f"Computed: {results['python_repl'][-1]}"}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        sandbox_factory=lambda sid: create_sandbox(cfg, session_id=sid, agentcore_client=fake_ci),
    )
    client = TestClient(create_app(settings=cfg, paper_store=store, trace_store=trace_store, agent_system=system))

    # Turn without Python starts zero Code Interpreter sessions
    assert client.post("/invocations", json={"prompt": "Skip python", "session_id": "sess-lazy"}).status_code == 200
    assert fake_ci.started_sessions == []

    # Turn with Python starts, executes, and tears down cleanly
    res = client.post("/invocations", json={"prompt": "Calculate 21 * 2", "session_id": "sess-ci-1"})
    assert res.status_code == 200 and "sandbox_result(python): 42" in res.json()["response"]
    assert len(fake_ci.started_sessions) == 1 and len(fake_ci.stopped_sessions) == 1
    assert fake_ci.started_sessions[0]["codeInterpreterIdentifier"] == DEFAULT_AGENTCORE_CODE_INTERPRETER_ID

    # SSE stream path also runs python_repl in sandbox and cleans up
    with client.stream("POST", "/invocations/stream", json={"prompt": "Calc again", "session_id": "sess-ci-2"}) as s:
        assert s.status_code == 200
        raw_sse = "".join(s.iter_text())
    assert '"tool_name": "python_repl"' in raw_sse
    assert len(fake_ci.started_sessions) == 2 and len(fake_ci.stopped_sessions) == 2

    traces = client.get("/traces").json()
    before_events = [ev for ev in traces[0]["events"] if ev["event_name"] == "BeforeInvocationEvent"]
    assert before_events and before_events[0]["details"]["sandbox"] == "AgentCoreCodeInterpreterSandbox"


async def test_agentcore_sandbox_operations_and_error_handling() -> None:
    fake_ci = FakeCodeInterpreterClient()
    async with AgentCoreCodeInterpreterSandbox(
        region_name="eu-north-1",
        code_interpreter_id=DEFAULT_AGENTCORE_CODE_INTERPRETER_ID,
        session_name="unit test/session!",
        client=fake_ci,
    ) as sandbox:
        assert sandbox.session_id is None
        exec_res = await sandbox.execute_code("print(42)", "python3")
        assert exec_res.exit_code == 0 and "42" in exec_res.stdout and sandbox.session_id == "ci-session-1"

        err_res = await sandbox.execute_code("RAISE_ERR", "python")
        assert err_res.exit_code == 1 and "ZeroDivisionError" in err_res.stderr

        with pytest.raises(RuntimeError, match="validationException"):
            await sandbox.execute_code("FAIL_STREAM", "python")

        assert "cd /tmp && ls -la" in (await sandbox.execute("ls -la", cwd="/tmp")).stdout

        await sandbox.write_file("notes.txt", b"hello sandbox")
        assert await sandbox.read_file("notes.txt") == b"hello sandbox"
        assert [f.name for f in await sandbox.list_files(".")] == ["notes.txt"]
        await sandbox.remove_file("notes.txt")
        assert await sandbox.list_files(".") == []

    assert len(fake_ci.stopped_sessions) == 1


def test_python_repl_guard_blocks_shell_os_probing_and_over_50mb_allocations() -> None:
    from app.loop.python_repl_guard import (
        DEFAULT_MAX_SANDBOX_OUTPUT_BYTES,
        check_python_repl_code,
    )

    assert DEFAULT_MAX_SANDBOX_OUTPUT_BYTES == 50 * 1024 * 1024
    assert Settings().sandbox_max_output_file_bytes == 50 * 1024 * 1024
    assert Settings().sandbox_max_output_files_per_turn == 4

    blocked_snippets = [
        "!ls genesis1p-tools",
        "!ls /opt/amazon",
        "out = !whoami",
        "%%bash\nls -la /opt/amazon/genesis1p-tools",
        "%env",
        "get_ipython().system('ls')",
        "import subprocess\nsubprocess.run(['ls'])",
        "from os import system\nsystem('ls')",
        "import os\nprint(os.environ)",
        "import os\nprint(os.getenv('AWS_SECRET_ACCESS_KEY'))",
        "__import__('subprocess').check_output(['id'])",
        "import os\ngetattr(os, 'system')('id')",
        "import os\nos.listdir('/opt/amazon')",
        "open('/etc/passwd').read()",
        "open('/proc/self/environ').read()",
        "path = 'genesis1p-tools'",
        "url = 'http://169.254.169.254/latest/meta-data/'",
        "with open('big.bin', 'wb') as f:\n    f.truncate(7 * 1024**3)",
        "with open('big.bin', 'wb') as f:\n    f.seek(60 * 1024 * 1024)",
        "from PIL import Image\nImage.new('RGB', (50000, 50000)).save('big.png')",
        "import numpy as np\narr = np.zeros((10000, 10000), dtype=np.float64)",
        "buf = bytearray(51 * 1024 * 1024)",
        "data = b'0' * (60 * 1024 * 1024)",
        "cmd = 'dd if=/dev/zero of=huge.img bs=1G count=7'",
    ]
    for snippet in blocked_snippets:
        reason = check_python_repl_code(snippet)
        assert reason is not None, f"Expected guardrail to block: {snippet!r}"

    allowed_snippets = [
        "x = 21 * 2\nassert x != 0\nprint(x)",
        "import math, statistics\nprint(statistics.mean([1.2, 2.4, 3.6]))",
        "import os\nprint(os.path.join('charts', 'loss_curve.png'))",
        "import numpy as np\narr = np.zeros((1000, 1000), dtype=np.float64)\nprint(arr.shape)",
        "from PIL import Image\nimg = Image.new('RGB', (2000, 2000), color='white')\nimg.save('plot.png')",
        "buf = bytearray(10 * 1024 * 1024)\nprint(len(buf))",
    ]
    for snippet in allowed_snippets:
        reason = check_python_repl_code(snippet)
        assert reason is None, f"Unexpectedly blocked legitimate research code {snippet!r}: {reason}"


def test_python_repl_guard_hook_cancels_before_starting_sandbox_session(tmp_path: Path) -> None:
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_python_repl=True,
        enable_python_repl_guard=True,
        sandbox_backend="agentcore",
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)
    fake_ci = FakeCodeInterpreterClient()

    def responder(messages: Any, _tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        _prompt, results = latest_turn_prompt_and_results(messages)
        if "python_repl" not in results:
            return {"tool_calls": [{"name": "python_repl", "input": {"code": "!ls genesis1p-tools"}}]}
        return {"text": f"Refused: {results['python_repl'][-1]}"}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        sandbox_factory=lambda sid: create_sandbox(cfg, session_id=sid, agentcore_client=fake_ci),
    )
    overview = system.get_agents_overview()
    paper_agent_spec = next(a for a in overview.agents if a.agent_id == "paper_agent")
    assert "PythonReplGuardHook" in paper_agent_spec.plugins

    client = TestClient(create_app(settings=cfg, paper_store=store, trace_store=trace_store, agent_system=system))
    res = client.post("/invocations", json={"prompt": "can you do !ls genesis1p-tools", "session_id": "sess-guard"})
    assert res.status_code == 200
    assert "Blocked by python_repl guardrail" in res.json()["response"]
    # Guard cancelled the tool before any Code Interpreter session or invocation occurred.
    assert fake_ci.started_sessions == []
    assert fake_ci.invocations == []

    traces = client.get("/traces").json()
    guard_events = [ev for ev in traces[0]["events"] if ev["event_name"] == "python_repl_blocked"]
    assert len(guard_events) == 1


async def test_sandbox_output_file_size_and_count_caps(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from app.loop.working_memory import SharedWorkingMemory
    from strands.sandbox.types import OutputFile

    class _BlobClient(FakeCodeInterpreterClient):
        def invoke_code_interpreter(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs["name"] == "executeCode":
                return {
                    "stream": [
                        {
                            "result": {
                                "isError": False,
                                "structuredContent": {"stdout": "ok\n", "stderr": "", "exitCode": 0},
                                "content": [
                                    {"name": "small1.png", "mimeType": "image/png", "data": b"a" * 512},
                                    {"name": "too_big.png", "mimeType": "image/png", "data": b"b" * 4096},
                                    {"name": "small2.png", "mimeType": "image/png", "data": b"c" * 512},
                                    {"name": "excess3.png", "mimeType": "image/png", "data": b"d" * 512},
                                ],
                            }
                        }
                    ]
                }
            return super().invoke_code_interpreter(**kwargs)

    # 1. AgentCoreCodeInterpreterSandbox filters oversized & excess blobs on ingest.
    async with AgentCoreCodeInterpreterSandbox(
        region_name="eu-north-1",
        max_output_file_bytes=2048,
        max_output_files=2,
        client=_BlobClient(),
    ) as sandbox:
        res = await sandbox.execute_code("print('ok')", "python")
        assert [f.name for f in res.output_files] == ["small1.png", "small2.png"]
        assert [f.name for f in sandbox.collected_output_files] == ["small1.png", "small2.png"]

    # 2. Orchestrator _collect_visuals also enforces the configured caps for any sandbox backend.
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=False,
        sandbox_max_output_file_bytes=2048,
        sandbox_max_output_files_per_turn=2,
    )
    system = AgentSystemFactory(cfg, paper_store=create_local_dynamodb_paper_store(tmp_path))
    wm = SharedWorkingMemory()
    fake_sandbox = SimpleNamespace(
        collected_output_files=[
            OutputFile(name="ok1.png", content=b"x" * 100, mime_type="image/png"),
            OutputFile(name="huge.png", content=b"y" * 4096, mime_type="image/png"),
            OutputFile(name="ok2.png", content=b"z" * 100, mime_type="image/png"),
            OutputFile(name="extra.png", content=b"w" * 100, mime_type="image/png"),
        ]
    )
    visuals = system._collect_answer_visuals(
        wm,
        structured_answer=None,
        active_sandbox=fake_sandbox,
    )
    assert [v.caption for v in visuals] == ["ok1.png", "ok2.png"]
    skipped = [ev for ev in wm.get_trace() if ev.event_name == "sandbox_output_file_skipped"]
    assert {ev.details["name"]: ev.details["reason"] for ev in skipped} == {
        "huge.png": "size_limit_exceeded",
        "extra.png": "max_files_exceeded",
    }


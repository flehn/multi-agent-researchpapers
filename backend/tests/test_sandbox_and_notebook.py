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

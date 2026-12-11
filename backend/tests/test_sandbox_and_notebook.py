"""Tests for Strands notebook tool, strict sandbox isolation, and AgentCore Code Interpreter."""

from __future__ import annotations

import json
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
from strands.sandbox.docker import DockerSandbox
from strands.sandbox.not_a_sandbox_local_environment import NotASandboxLocalEnvironment
from strands.sandbox.ssh import SshSandbox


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
                                "structuredContent": {
                                    "stdout": "",
                                    "stderr": "ZeroDivisionError: division by zero\n",
                                    "exitCode": 1,
                                },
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
                            "structuredContent": {
                                "stdout": f"ran:{args.get('command')}\n",
                                "stderr": "",
                                "exitCode": 0,
                            },
                            "content": [],
                        }
                    }
                ]
            }

        if name == "writeFiles":
            for item in args.get("content") or []:
                path = item["path"]
                if "blob" in item:
                    self.files[path] = bytes(item["blob"])
                else:
                    self.files[path] = str(item.get("text", "")).encode("utf-8")
            return {"stream": [{"result": {"isError": False, "content": []}}]}

        if name == "readFiles":
            path = args["paths"][0]
            if path not in self.files:
                return {
                    "stream": [
                        {
                            "result": {
                                "isError": True,
                                "content": [{"type": "text", "text": f"missing: {path}"}],
                            }
                        }
                    ]
                }
            return {
                "stream": [
                    {
                        "result": {
                            "isError": False,
                            "content": [{"type": "resource", "resource": {"blob": self.files[path]}}],
                        }
                    }
                ]
            }

        if name == "listFiles":
            return {
                "stream": [
                    {
                        "result": {
                            "isError": False,
                            "content": [
                                {"type": "text", "name": k, "size": len(v)}
                                for k, v in sorted(self.files.items())
                            ],
                        }
                    }
                ]
            }

        if name == "removeFiles":
            for path in args.get("paths") or []:
                self.files.pop(path, None)
            return {"stream": [{"result": {"isError": False, "content": []}}]}

        raise AssertionError(f"Unexpected Code Interpreter operation: {name}")


def test_notebook_persists_across_turns_and_python_repl_disabled_without_sandbox(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        data_dir=str(tmp_path),
        enable_decision_model=False,
        enable_notebook=True,
        enable_python_repl=True,
        sandbox_backend="none",
    )
    store = create_local_dynamodb_paper_store(tmp_path)
    trace_store = LocalTraceStore(tmp_path)

    def responder(messages: Any, tool_specs: list[Any], _sys: str) -> dict[str, Any]:
        prompt, results = latest_turn_prompt_and_results(messages)
        tool_names = {spec["name"] for spec in tool_specs}
        assert "notebook" in tool_names
        # Safety invariant: python_repl MUST NOT be exposed without an isolated sandbox
        assert "python_repl" not in tool_names

        if "save plan" in prompt.lower():
            if "notebook" not in results:
                return {
                    "tool_calls": [
                        {
                            "name": "notebook",
                            "input": {
                                "mode": "create",
                                "name": "synthesis",
                                "new_str": "# Plan\n- Compare RCT effect sizes",
                            },
                        }
                    ]
                }
            return {"text": "Saved synthesis plan in notebook."}

        if "notebook" not in results:
            return {
                "tool_calls": [
                    {"name": "notebook", "input": {"mode": "read", "name": "synthesis"}}
                ]
            }
        return {"text": f"Notebook contents: {results['notebook'][-1]}"}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
    )
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=trace_store,
        agent_system=system,
    )
    client = TestClient(app)

    t1 = client.post(
        "/invocations",
        json={"prompt": "Please save plan to notebook", "session_id": "sess-nb-1"},
    )
    assert t1.status_code == 200
    assert "Saved synthesis plan" in t1.json()["response"]

    # Turn 2 in the SAME session restores notebook state automatically
    t2 = client.post(
        "/invocations",
        json={"prompt": "Read my synthesis notebook", "session_id": "sess-nb-1"},
    )
    assert t2.status_code == 200
    assert "Compare RCT effect sizes" in t2.json()["response"]


def test_python_repl_runs_in_agentcore_sandbox_with_lazy_start_and_cleanup(
    tmp_path: Path,
) -> None:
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
        assert "notebook" in tool_names
        assert "python_repl" in tool_names
        # Ensure no unrequested shell/file_editor tools leaked onto the agent
        assert "sandbox_shell" not in tool_names
        assert "sandbox_file_editor" not in tool_names

        if "skip python" in prompt.lower():
            return {"text": "Answered without running Python."}

        if "python_repl" not in results:
            return {
                "tool_calls": [
                    {
                        "name": "python_repl",
                        "input": {"code": "print(21 * 2)"},
                    }
                ]
            }
        return {"text": f"Computed in sandbox: {results['python_repl'][-1]}"}

    system = AgentSystemFactory(
        cfg,
        paper_store=store,
        trace_store=trace_store,
        model_factory=StubModelFactory(cfg, orchestrator_responder=responder),
        sandbox_factory=lambda sid: create_sandbox(
            cfg, session_id=sid, agentcore_client=fake_ci
        ),
    )
    app = create_app(
        settings=cfg,
        paper_store=store,
        trace_store=trace_store,
        agent_system=system,
    )
    client = TestClient(app)

    # 1. Turn that doesn't call python_repl starts ZERO Code Interpreter sessions (lazy)
    no_code = client.post(
        "/invocations",
        json={"prompt": "Please skip python for this one", "session_id": "sess-ci-lazy"},
    )
    assert no_code.status_code == 200
    assert fake_ci.started_sessions == []
    assert fake_ci.stopped_sessions == []

    # 2. Turn that calls python_repl executes inside AgentCore Code Interpreter & tears down cleanly
    res = client.post(
        "/invocations",
        json={"prompt": "Calculate 21 * 2", "session_id": "sess-ci-run-1"},
    )
    assert res.status_code == 200
    assert "sandbox_result(python): 42" in res.json()["response"]
    assert len(fake_ci.started_sessions) == 1
    assert fake_ci.started_sessions[0]["codeInterpreterIdentifier"] == DEFAULT_AGENTCORE_CODE_INTERPRETER_ID
    assert len(fake_ci.invocations) == 1
    assert fake_ci.invocations[0]["name"] == "executeCode"
    assert fake_ci.invocations[0]["arguments"] == {"code": "print(21 * 2)", "language": "python"}
    assert len(fake_ci.stopped_sessions) == 1
    assert fake_ci.stopped_sessions[0]["sessionId"] == fake_ci.started_sessions[0]["sessionId"]

    # 3. SSE streaming path also runs python_repl in sandbox and stops session cleanly
    with client.stream(
        "POST",
        "/invocations/stream",
        json={"prompt": "Calculate 21 * 2 again", "session_id": "sess-ci-run-2"},
    ) as stream_res:
        assert stream_res.status_code == 200
        raw_sse = "".join(stream_res.iter_text())
    assert '"tool_name": "python_repl"' in raw_sse
    assert "Running Python in isolated sandbox" in raw_sse
    assert len(fake_ci.started_sessions) == 2
    assert len(fake_ci.stopped_sessions) == 2

    # 4. Trace records active sandbox class in BeforeInvocationEvent
    traces = client.get("/traces").json()
    before_events = [
        ev for ev in traces[0]["events"] if ev["event_name"] == "BeforeInvocationEvent"
    ]
    assert before_events and before_events[0]["details"]["sandbox"] == "AgentCoreCodeInterpreterSandbox"


async def test_agentcore_sandbox_operations_and_error_handling() -> None:
    fake_ci = FakeCodeInterpreterClient()
    async with AgentCoreCodeInterpreterSandbox(
        region_name="us-east-1",
        code_interpreter_id=DEFAULT_AGENTCORE_CODE_INTERPRETER_ID,
        session_name="unit test/session!",
        client=fake_ci,
    ) as sandbox:
        assert sandbox.session_id is None  # lazy start

        exec_res = await sandbox.execute_code("print(42)", "python3")
        assert exec_res.exit_code == 0
        assert "42" in exec_res.stdout
        assert sandbox.session_id == "ci-session-1"

        err_res = await sandbox.execute_code("RAISE_ERR", "python")
        assert err_res.exit_code == 1
        assert "ZeroDivisionError" in err_res.stderr

        with pytest.raises(RuntimeError, match="validationException"):
            await sandbox.execute_code("FAIL_STREAM", "python")

        cmd_res = await sandbox.execute("ls -la", cwd="/tmp")
        assert cmd_res.exit_code == 0
        assert "cd /tmp && ls -la" in cmd_res.stdout

        await sandbox.write_file("notes.txt", b"hello sandbox")
        assert await sandbox.read_file("notes.txt") == b"hello sandbox"
        listed = await sandbox.list_files(".")
        assert [f.name for f in listed] == ["notes.txt"]
        await sandbox.remove_file("notes.txt")
        assert await sandbox.list_files(".") == []

    assert len(fake_ci.stopped_sessions) == 1


def test_sandbox_factory_backends_and_host_rejection(tmp_path: Path) -> None:
    assert create_sandbox(Settings(sandbox_backend="none")) is None

    with pytest.raises(ValueError, match="SANDBOX_DOCKER_CONTAINER"):
        create_sandbox(Settings(sandbox_backend="docker"))
    docker_sb = create_sandbox(
        Settings(sandbox_backend="docker", sandbox_docker_container="paper-sandbox-1")
    )
    assert isinstance(docker_sb, DockerSandbox)
    assert docker_sb.get_tools() == []

    with pytest.raises(ValueError, match="SANDBOX_SSH_HOST"):
        create_sandbox(Settings(sandbox_backend="ssh"))
    ssh_sb = create_sandbox(Settings(sandbox_backend="ssh", sandbox_ssh_host="sandbox.internal"))
    assert isinstance(ssh_sb, SshSandbox)
    assert ssh_sb.get_tools() == []

    # AgentSystemFactory refuses NotASandboxLocalEnvironment even if injected via custom factory
    cfg = Settings(data_dir=str(tmp_path), enable_decision_model=False)
    system = AgentSystemFactory(
        cfg,
        paper_store=create_local_dynamodb_paper_store(tmp_path),
        sandbox_factory=lambda _sid: NotASandboxLocalEnvironment(),
    )
    with pytest.raises(ValueError, match="NotASandboxLocalEnvironment"):
        system._resolve_sandbox("sess-bad")

    # /config exposes notebook, python_repl, and sandbox_backend
    pub = Settings(sandbox_backend="agentcore").public_config()["model_and_agent"]
    assert "notebook" in json.dumps(pub["notebook"])
    assert "agentcore" in str(pub["python_repl"])
    assert pub["sandbox_backend"] == "agentcore"

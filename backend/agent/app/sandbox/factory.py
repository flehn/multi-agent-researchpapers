"""Pluggable Strands Sandbox factory supporting AgentCore Code Interpreter, Docker, and SSH."""

from __future__ import annotations

from typing import Any

from strands.sandbox.base import Sandbox
from strands.sandbox.docker import DockerSandbox
from strands.sandbox.ssh import SshSandbox
from strands.types.tools import AgentTool

from app.config import Settings
from app.sandbox.agentcore import AgentCoreCodeInterpreterSandbox


class _ScopedDockerSandbox(DockerSandbox):
    """DockerSandbox that does not auto-register extra shell/file tools."""

    def get_tools(self) -> list[AgentTool]:
        return []


class _ScopedSshSandbox(SshSandbox):
    """SshSandbox that does not auto-register extra shell/file tools."""

    def get_tools(self) -> list[AgentTool]:
        return []


def create_sandbox(
    settings: Settings,
    *,
    session_id: str = "",
    agentcore_client: Any | None = None,
) -> Sandbox | None:
    """Create the configured isolated Strands Sandbox backend, or None if disabled."""
    backend = settings.sandbox_backend
    if backend == "none":
        return None

    if backend == "agentcore":
        session_name = f"paper-qa-{session_id[:24]}" if session_id else "paper-qa-sandbox"
        return AgentCoreCodeInterpreterSandbox(
            region_name=settings.aws_region,
            code_interpreter_id=settings.sandbox_agentcore_code_interpreter_id,
            session_name=session_name,
            session_timeout_seconds=settings.sandbox_agentcore_session_timeout_seconds,
            max_output_file_bytes=settings.sandbox_max_output_file_bytes,
            max_output_files=settings.sandbox_max_output_files_per_turn,
            client=agentcore_client,
        )

    if backend == "docker":
        container = (settings.sandbox_docker_container or "").strip()
        if not container:
            raise ValueError(
                "SANDBOX_DOCKER_CONTAINER must be set when SANDBOX_BACKEND='docker'."
            )
        return _ScopedDockerSandbox(
            container=container,
            working_dir=settings.sandbox_docker_working_dir,
            user=settings.sandbox_docker_user,
        )

    if backend == "ssh":
        host = (settings.sandbox_ssh_host or "").strip()
        if not host:
            raise ValueError("SANDBOX_SSH_HOST must be set when SANDBOX_BACKEND='ssh'.")
        return _ScopedSshSandbox(
            host=host,
            working_dir=settings.sandbox_ssh_working_dir,
            identity_file=settings.sandbox_ssh_identity_file,
            port=settings.sandbox_ssh_port,
        )

    raise ValueError(f"Unsupported sandbox backend: {backend}")


async def close_sandbox(sandbox: Sandbox | None) -> None:
    """Gracefully tear down any sandbox backend exposing an async ``aclose()`` hook."""
    if sandbox is None:
        return
    aclose = getattr(sandbox, "aclose", None)
    if callable(aclose):
        await aclose()

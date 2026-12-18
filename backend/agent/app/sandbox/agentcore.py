"""Amazon Bedrock AgentCore Code Interpreter implementation of Strands Sandbox."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import threading
from collections.abc import AsyncGenerator
from typing import Any

import boto3
from strands.sandbox.base import Sandbox
from strands.sandbox.errors import (
    SandboxAbortError,
    SandboxPathNotFoundError,
    SandboxTimeoutError,
)
from strands.sandbox.types import ExecutionResult, FileInfo, OutputFile, StreamChunk

logger = logging.getLogger(__name__)

DEFAULT_AGENTCORE_CODE_INTERPRETER_ID = "aws.codeinterpreter.v1"
DEFAULT_MAX_OUTPUT_FILE_BYTES = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_OUTPUT_FILES = 4

_LANGUAGE_ALIASES: dict[str, str] = {
    "python": "python",
    "python3": "python",
    "py": "python",
    "javascript": "javascript",
    "js": "javascript",
    "node": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
}


def _normalize_language(language: str) -> str:
    normalized = _LANGUAGE_ALIASES.get(language.strip().lower())
    if normalized is None:
        raise ValueError(
            f"Unsupported AgentCore Code Interpreter language '{language}'. "
            "Supported: python, javascript, typescript."
        )
    return normalized


def _sanitize_session_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", raw_name).strip("-_")
    if not cleaned:
        cleaned = "paper-qa-sandbox"
    if not cleaned[0].isalnum():
        cleaned = f"s-{cleaned}"
    return cleaned[:64]


class AgentCoreCodeInterpreterSandbox(Sandbox):
    """Strands Sandbox backed by Amazon Bedrock AgentCore Code Interpreter sessions.

    Sessions are started lazily on the first tool invocation (so invocations that do not
    execute code incur zero session latency or cost) and stopped cleanly via ``aclose()``.
    """

    def __init__(
        self,
        *,
        region_name: str = "us-east-1",
        code_interpreter_id: str = DEFAULT_AGENTCORE_CODE_INTERPRETER_ID,
        session_name: str = "paper-qa-sandbox",
        session_timeout_seconds: int = 900,
        max_output_file_bytes: int = DEFAULT_MAX_OUTPUT_FILE_BYTES,
        max_output_files: int = DEFAULT_MAX_OUTPUT_FILES,
        client: Any | None = None,
    ) -> None:
        self.region_name = region_name
        self.code_interpreter_id = code_interpreter_id or DEFAULT_AGENTCORE_CODE_INTERPRETER_ID
        self.session_name = _sanitize_session_name(session_name)
        self.session_timeout_seconds = max(60, min(int(session_timeout_seconds), 28800))
        self.max_output_file_bytes = max(1024, int(max_output_file_bytes))
        self.max_output_files = max(1, int(max_output_files))
        self._client = client
        self._session_id: str | None = None
        self._session_lock = asyncio.Lock()
        self.collected_output_files: list[OutputFile] = []

    @property
    def session_id(self) -> str | None:
        return self._session_id

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = boto3.client("bedrock-agentcore", region_name=self.region_name)
        return self._client

    async def _ensure_session(self) -> str:
        async with self._session_lock:
            if self._session_id:
                return self._session_id
            client = self._get_client()
            resp = await asyncio.to_thread(
                client.start_code_interpreter_session,
                codeInterpreterIdentifier=self.code_interpreter_id,
                name=self.session_name,
                sessionTimeoutSeconds=self.session_timeout_seconds,
            )
            sid = str(resp.get("sessionId") or "").strip()
            if not sid:
                raise RuntimeError("AgentCore start_code_interpreter_session returned no sessionId.")
            self._session_id = sid
            return sid

    async def aclose(self) -> None:
        """Stop the active Code Interpreter session if one was started."""
        async with self._session_lock:
            sid = self._session_id
            self._session_id = None
        if not sid:
            return
        client = self._get_client()
        with contextlib.suppress(Exception):
            await asyncio.to_thread(
                client.stop_code_interpreter_session,
                codeInterpreterIdentifier=self.code_interpreter_id,
                sessionId=sid,
            )

    async def __aenter__(self) -> AgentCoreCodeInterpreterSandbox:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.aclose()

    def _invoke_sync(self, *, session_id: str, name: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        client = self._get_client()
        resp = client.invoke_code_interpreter(
            codeInterpreterIdentifier=self.code_interpreter_id,
            sessionId=session_id,
            name=name,
            arguments=arguments,
        )
        raw_stream = resp.get("stream", [])
        events: list[dict[str, Any]] = []
        for event in raw_stream:
            if isinstance(event, dict):
                events.append(event)
        return events

    async def _invoke(
        self,
        *,
        name: str,
        arguments: dict[str, Any],
        timeout: float | None = None,
        cancel_signal: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        if cancel_signal is not None and cancel_signal.is_set():
            raise SandboxAbortError()
        session_id = await self._ensure_session()
        coro = asyncio.to_thread(
            self._invoke_sync,
            session_id=session_id,
            name=name,
            arguments=arguments,
        )
        try:
            events = await asyncio.wait_for(coro, timeout=timeout) if timeout else await coro
        except TimeoutError as exc:
            raise SandboxTimeoutError(timeout) from exc
        if cancel_signal is not None and cancel_signal.is_set():
            raise SandboxAbortError()
        return events

    @staticmethod
    def _parse_execution_events(
        events: list[dict[str, Any]],
    ) -> tuple[list[StreamChunk], ExecutionResult]:
        chunks: list[StreamChunk] = []
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        output_files: list[OutputFile] = []
        exit_code = 0
        saw_error = False

        for ev in events:
            for err_key in (
                "accessDeniedException",
                "conflictException",
                "internalServerException",
                "resourceNotFoundException",
                "serviceQuotaExceededException",
                "throttlingException",
                "validationException",
            ):
                if err_key in ev:
                    msg = str(ev[err_key].get("message") or ev[err_key])
                    raise RuntimeError(f"AgentCore Code Interpreter {err_key}: {msg}")

            result = ev.get("result")
            if not isinstance(result, dict):
                continue

            if result.get("isError"):
                saw_error = True

            structured = result.get("structuredContent")
            has_structured_text = False
            if isinstance(structured, dict):
                sc_stdout = structured.get("stdout")
                if isinstance(sc_stdout, str) and sc_stdout:
                    has_structured_text = True
                    stdout_parts.append(sc_stdout)
                    chunks.append(StreamChunk(data=sc_stdout, stream_type="stdout"))
                sc_stderr = structured.get("stderr")
                if isinstance(sc_stderr, str) and sc_stderr:
                    has_structured_text = True
                    stderr_parts.append(sc_stderr)
                    chunks.append(StreamChunk(data=sc_stderr, stream_type="stderr"))
                if structured.get("exitCode") is not None:
                    exit_code = int(structured["exitCode"])

            for block in result.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                text = block.get("text")
                if isinstance(text, str) and text and not has_structured_text:
                    if result.get("isError"):
                        stderr_parts.append(text)
                        chunks.append(StreamChunk(data=text, stream_type="stderr"))
                    else:
                        stdout_parts.append(text)
                        chunks.append(StreamChunk(data=text, stream_type="stdout"))
                data_blob = block.get("data")
                if isinstance(data_blob, (bytes, bytearray)) and data_blob:
                    output_files.append(
                        OutputFile(
                            name=str(block.get("name") or "output.bin"),
                            content=bytes(data_blob),
                            mime_type=str(block.get("mimeType") or "application/octet-stream"),
                        )
                    )

        if saw_error and exit_code == 0:
            exit_code = 1

        return chunks, ExecutionResult(
            exit_code=exit_code,
            stdout="".join(stdout_parts),
            stderr="".join(stderr_parts),
            output_files=output_files,
        )

    async def execute_code_streaming(
        self,
        code: str,
        language: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        cancel_signal: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        lang = _normalize_language(language)
        events = await self._invoke(
            name="executeCode",
            arguments={"code": code, "language": lang},
            timeout=timeout,
            cancel_signal=cancel_signal,
        )
        chunks, final_result = self._parse_execution_events(events)
        if final_result.output_files:
            kept_files: list[OutputFile] = []
            for out_file in final_result.output_files:
                if len(self.collected_output_files) >= self.max_output_files:
                    logger.warning(
                        "sandbox_output_file_skipped name=%s reason=max_files_exceeded limit=%d",
                        out_file.name,
                        self.max_output_files,
                    )
                    continue
                if len(out_file.content) > self.max_output_file_bytes:
                    logger.warning(
                        "sandbox_output_file_skipped name=%s size_bytes=%d limit_bytes=%d",
                        out_file.name,
                        len(out_file.content),
                        self.max_output_file_bytes,
                    )
                    continue
                self.collected_output_files.append(out_file)
                kept_files.append(out_file)
            final_result = ExecutionResult(
                exit_code=final_result.exit_code,
                stdout=final_result.stdout,
                stderr=final_result.stderr,
                output_files=kept_files,
            )
        for chunk in chunks:
            yield chunk
        yield final_result

    async def execute_streaming(
        self,
        command: str,
        *,
        timeout: float | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        cancel_signal: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[StreamChunk | ExecutionResult, None]:
        full_command = f"cd {cwd} && {command}" if cwd else command
        events = await self._invoke(
            name="executeCommand",
            arguments={"command": full_command},
            timeout=timeout,
            cancel_signal=cancel_signal,
        )
        chunks, final_result = self._parse_execution_events(events)
        for chunk in chunks:
            yield chunk
        yield final_result

    async def read_file(
        self,
        path: str,
        *,
        cancel_signal: threading.Event | None = None,
    ) -> bytes:
        events = await self._invoke(
            name="readFiles",
            arguments={"paths": [path]},
            cancel_signal=cancel_signal,
        )
        for ev in events:
            result = ev.get("result")
            if not isinstance(result, dict):
                continue
            if result.get("isError"):
                raise SandboxPathNotFoundError(path)
            for block in result.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                res_obj = block.get("resource")
                if isinstance(res_obj, dict):
                    if isinstance(res_obj.get("blob"), (bytes, bytearray)):
                        return bytes(res_obj["blob"])
                    if isinstance(res_obj.get("text"), str):
                        return res_obj["text"].encode("utf-8")
                if isinstance(block.get("data"), (bytes, bytearray)):
                    return bytes(block["data"])
                if isinstance(block.get("text"), str):
                    return block["text"].encode("utf-8")
        raise SandboxPathNotFoundError(path)

    async def write_file(
        self,
        path: str,
        content: bytes,
        *,
        cancel_signal: threading.Event | None = None,
    ) -> None:
        item: dict[str, Any] = {"path": path}
        try:
            item["text"] = content.decode("utf-8")
        except UnicodeDecodeError:
            item["blob"] = content
        events = await self._invoke(
            name="writeFiles",
            arguments={"content": [item]},
            cancel_signal=cancel_signal,
        )
        for ev in events:
            result = ev.get("result")
            if isinstance(result, dict) and result.get("isError"):
                err_texts = [
                    str(b.get("text"))
                    for b in result.get("content", []) or []
                    if isinstance(b, dict) and b.get("text")
                ]
                raise RuntimeError("; ".join(err_texts) or f"Failed to write file '{path}'.")

    async def remove_file(
        self,
        path: str,
        *,
        cancel_signal: threading.Event | None = None,
    ) -> None:
        events = await self._invoke(
            name="removeFiles",
            arguments={"paths": [path]},
            cancel_signal=cancel_signal,
        )
        for ev in events:
            result = ev.get("result")
            if isinstance(result, dict) and result.get("isError"):
                err_texts = [
                    str(b.get("text"))
                    for b in result.get("content", []) or []
                    if isinstance(b, dict) and b.get("text")
                ]
                raise RuntimeError("; ".join(err_texts) or f"Failed to remove file '{path}'.")

    async def list_files(
        self,
        path: str = ".",
        *,
        cancel_signal: threading.Event | None = None,
    ) -> list[FileInfo]:
        events = await self._invoke(
            name="listFiles",
            arguments={"path": path or "."},
            cancel_signal=cancel_signal,
        )
        entries: list[FileInfo] = []
        for ev in events:
            result = ev.get("result")
            if not isinstance(result, dict):
                continue
            for block in result.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                name = str(block.get("name") or block.get("text") or "").strip()
                if not name:
                    continue
                size_raw = block.get("size")
                is_dir = block.get("mimeType") == "inode/directory" if block.get("mimeType") else None
                entries.append(
                    FileInfo(
                        name=name,
                        is_dir=is_dir,
                        size=int(size_raw) if isinstance(size_raw, int) else None,
                    )
                )
        return entries

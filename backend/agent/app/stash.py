"""Strands Stash session workspace lifecycle & downloaded paper offloading.

On single-tenant Amazon Bedrock AgentCore Runtime sessions (or local dev with the
``stash`` CLI installed), this module prepares an isolated per-session Stash mount
via ``stash create`` / ``stash status`` and constructs ``StrandsStash`` as the
agent's ``memory_manager``. Downloaded papers are written under
``<mount_point>/local/papers/<paper_key>/`` (``paper.pdf``, ``full_text.md``,
``metadata.json``) so full documents stay outside the model's context window and
can be inspected on demand with Strands' ``read`` tool.

When ``enable_stash`` is False or the ``stash`` CLI/daemon is unavailable (e.g.,
unit tests or minimal environments), ``prepare_stash_workspace`` gracefully falls
back to a per-session local directory under ``stash_storage_prefix`` so paper
offloading and ``read`` continue to work with zero disruption.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paper_core.models import PaperDocument

from app.config import Settings

logger = logging.getLogger("app.stash")

_STASH_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_RUNTIME_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{32,99}$")


def sanitize_stash_session_id(session_id: str) -> str:
    """Normalize a session ID into a valid Stash session identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", (session_id or "").strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"s-{cleaned}" if cleaned else "s-default"
    return cleaned[:100]


def _status_field(output: str, name: str) -> str | None:
    for line in output.splitlines():
        key, sep, value = line.strip().partition(":")
        if sep and key == name:
            return value.strip()
    return None


def _run_stash_cli(deadline: float, *arguments: str) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Stash preparation timed out")
    try:
        completed = subprocess.run(
            ["stash", *arguments],
            check=False,
            capture_output=True,
            text=True,
            timeout=remaining,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Stash CLI command timed out") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"stash {' '.join(arguments[:2])}: {detail}")
    return completed.stdout


def _render_local_stash_config(mount_point: Path) -> str:
    return f"version = 1\nmount_point = {json.dumps(str(mount_point))}\n"


@dataclass
class StashWorkspace:
    """Active per-session workspace for offloaded papers (backed by Strands Stash or local dir)."""

    session_id: str
    mount_name: str
    mount_point: Path
    config_path: Path | None = None
    memory_manager: Any | None = None
    is_stash_managed: bool = False

    @property
    def papers_dir(self) -> Path:
        path = self.mount_point / "local" / "papers"
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def flush_and_cleanup(self, agent: Any | None = None) -> None:
        """Flush pending Stash turns and close the agent/MCP client safely."""
        if self.memory_manager is not None and hasattr(self.memory_manager, "flush"):
            try:
                await self.memory_manager.flush()
            except Exception as exc:
                logger.warning("stash_flush_failed session_id=%s err=%s", self.session_id, exc)
        if agent is not None and hasattr(agent, "cleanup"):
            try:
                await asyncio.to_thread(agent.cleanup)
            except Exception as exc:
                logger.warning("agent_cleanup_failed session_id=%s err=%s", self.session_id, exc)


def prepare_stash_workspace(
    settings: Settings,
    *,
    session_id: str,
) -> StashWorkspace:
    """Prepare a per-session Strands Stash mount, falling back to a local directory if unavailable."""
    safe_sid = sanitize_stash_session_id(session_id)
    mount_name = sanitize_stash_session_id(settings.stash_mount_name or "papers")[:40]
    prefix = Path(settings.stash_storage_prefix or "/tmp/paper-stash")
    fallback_mount = prefix / "sessions" / safe_sid / "mounts" / mount_name
    fallback_mount.mkdir(parents=True, exist_ok=True)

    if not settings.enable_stash:
        return StashWorkspace(
            session_id=safe_sid,
            mount_name=mount_name,
            mount_point=fallback_mount,
            is_stash_managed=False,
        )

    stash_bin = shutil.which("stash")
    if not stash_bin:
        logger.info("stash_cli_not_found fallback_mount=%s", fallback_mount)
        return StashWorkspace(
            session_id=safe_sid,
            mount_name=mount_name,
            mount_point=fallback_mount,
            is_stash_managed=False,
        )

    try:
        from stash_strands import StrandsStash
    except Exception as exc:
        logger.warning("stash_strands_import_failed err=%s fallback_mount=%s", exc, fallback_mount)
        return StashWorkspace(
            session_id=safe_sid,
            mount_name=mount_name,
            mount_point=fallback_mount,
            is_stash_managed=False,
        )

    deadline = time.monotonic() + float(settings.stash_prepare_timeout_seconds)
    config_dir = prefix / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"stash-{safe_sid}.toml"
    config_path.write_text(_render_local_stash_config(fallback_mount), encoding="utf-8")
    with contextlib.suppress(OSError):
        config_path.chmod(0o600)

    try:
        create_args = ["create", mount_name, "--config", str(config_path)]
        if _RUNTIME_SESSION_RE.fullmatch(safe_sid):
            create_args.extend(["--session-id", safe_sid])
        try:
            _run_stash_cli(deadline, *create_args)
        except RuntimeError as create_err:
            # Mount may already exist in a warm session container; inspect its status below.
            logger.debug("stash_create_notice mount=%s err=%s", mount_name, create_err)

        resolved_mount: Path | None = None
        while time.monotonic() < deadline:
            status_out = _run_stash_cli(deadline, "status", mount_name)
            state = _status_field(status_out, "state")
            if state == "ready":
                resolved = _status_field(status_out, "mount_point")
                resolved_mount = Path(resolved) if resolved else fallback_mount
                break
            if state == "failed":
                raise RuntimeError(f"Stash mount failed: {status_out.strip()}")
            time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))

        if resolved_mount is None:
            raise TimeoutError(f"Stash mount '{mount_name}' did not become ready in time")

        resolved_mount.mkdir(parents=True, exist_ok=True)
        config_path.write_text(_render_local_stash_config(resolved_mount), encoding="utf-8")
        with contextlib.suppress(OSError):
            config_path.chmod(0o600)

        memory_manager = StrandsStash(
            config_path=config_path,
            session_id=safe_sid,
            mount_name=mount_name,
            command=stash_bin,
        )
        logger.info(
            "stash_workspace_ready session_id=%s mount=%s path=%s",
            safe_sid,
            mount_name,
            resolved_mount,
        )
        return StashWorkspace(
            session_id=safe_sid,
            mount_name=mount_name,
            mount_point=resolved_mount,
            config_path=config_path,
            memory_manager=memory_manager,
            is_stash_managed=True,
        )
    except Exception as exc:
        logger.warning(
            "stash_prepare_fallback session_id=%s err=%s fallback_mount=%s",
            safe_sid,
            exc,
            fallback_mount,
        )
        return StashWorkspace(
            session_id=safe_sid,
            mount_name=mount_name,
            mount_point=fallback_mount,
            config_path=config_path,
            memory_manager=None,
            is_stash_managed=False,
        )


def write_paper_to_stash(
    workspace: StashWorkspace,
    *,
    paper_key: str,
    doc: PaperDocument,
    raw_bytes: bytes,
    filename: str,
    resolved_url: str = "",
) -> dict[str, str]:
    """Write a downloaded paper's PDF, full page-indexed Markdown, and metadata into Stash."""
    safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", paper_key).strip("_")[:64] or "paper"
    paper_dir = workspace.papers_dir / safe_key
    paper_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = ""
    if doc.metadata.has_raw_pdf and raw_bytes:
        target_pdf = paper_dir / "paper.pdf"
        target_pdf.write_bytes(raw_bytes)
        pdf_path = str(target_pdf)

    md_lines: list[str] = [
        f"# {doc.metadata.title}",
        "",
        f"- **paper_key**: `{safe_key}`",
        f"- **source_url**: {resolved_url or doc.metadata.source_ref}",
        f"- **filename**: {filename}",
        f"- **content_type**: {doc.metadata.content_type}",
        f"- **page_count**: {doc.metadata.page_count}",
        f"- **bytes**: {len(raw_bytes)}",
        "",
    ]
    if doc.pages:
        for page in doc.pages:
            md_lines.append(f"## Page {page.page_number}")
            md_lines.append("")
            md_lines.append(page.text.strip())
            md_lines.append("")
    elif doc.full_text:
        md_lines.append("## Full Text")
        md_lines.append("")
        md_lines.append(doc.full_text.strip())
        md_lines.append("")

    full_text_path = paper_dir / "full_text.md"
    full_text_path.write_text("\n".join(md_lines), encoding="utf-8")

    metadata_path = paper_dir / "metadata.json"
    metadata_payload = {
        "paper_key": safe_key,
        "paper_id": doc.metadata.paper_id,
        "title": doc.metadata.title,
        "source_url": resolved_url or doc.metadata.source_ref,
        "filename": filename,
        "content_type": doc.metadata.content_type,
        "page_count": doc.metadata.page_count,
        "char_count": doc.metadata.char_count,
        "bytes": len(raw_bytes),
        "has_raw_pdf": doc.metadata.has_raw_pdf,
        "full_text_path": str(full_text_path),
        "pdf_path": pdf_path,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {
        "dir": str(paper_dir),
        "full_text_path": str(full_text_path),
        "metadata_path": str(metadata_path),
        "pdf_path": pdf_path,
    }


def write_references_to_stash(
    workspace: StashWorkspace,
    *,
    paper_id: str,
    title: str,
    references_text: str,
    candidates: list[dict[str, Any]],
) -> dict[str, str]:
    """Offload a paper's raw references section and parsed candidate JSON into Stash."""
    safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", paper_id).strip("_")[:64] or "paper"
    ref_dir = workspace.papers_dir / f"refs_{safe_key}"
    ref_dir.mkdir(parents=True, exist_ok=True)

    refs_md_path = ref_dir / "references.md"
    refs_md = (
        f"# References for: {title}\n\n"
        f"- **paper_id**: `{paper_id}`\n"
        f"- **detected_candidates**: {len(candidates)}\n\n"
        f"## Raw References Section\n\n"
        f"{references_text.strip() or '(No explicit references section text extracted.)'}\n"
    )
    refs_md_path.write_text(refs_md, encoding="utf-8")

    candidates_path = ref_dir / "references_candidates.json"
    candidates_path.write_text(json.dumps(candidates, indent=2), encoding="utf-8")

    return {
        "dir": str(ref_dir),
        "references_md_path": str(refs_md_path),
        "candidates_json_path": str(candidates_path),
    }

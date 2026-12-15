"""Ephemeral local staging workspace for downloaded papers and reference lists.

Downloaded PDFs, page-indexed Markdown (`full_text.md`), and bibliography files
(`references.md`, `references_candidates.json`) are staged in an isolated
``tempfile.TemporaryDirectory(prefix="paper-stage-")`` outside the model context
window so agents can inspect deeper pages on demand with ``strands.vended_tools.read``.

Calling ``await workspace.flush_and_cleanup(agent)`` reliably deletes the temporary
directory and cleans up the agent, preventing `/tmp` leaks across AgentCore Runtime
microVM invocations.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from paper_core.models import PaperDocument

from app.config import Settings

logger = logging.getLogger("app.stash")


def sanitize_stash_session_id(session_id: str) -> str:
    """Normalize a session ID into a safe filesystem-friendly identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", (session_id or "").strip())
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-_")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"s-{cleaned}" if cleaned else "s-default"
    return cleaned[:100]


@dataclass
class LocalStagingWorkspace:
    """Ephemeral per-request staging directory for offloaded paper files."""

    session_id: str
    mount_name: str
    mount_point: Path
    config_path: Path | None = None
    memory_manager: Any | None = None
    is_stash_managed: bool = False
    _tempdir: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)
    _cleaned_up: bool = field(default=False, repr=False)

    @property
    def papers_dir(self) -> Path:
        path = self.mount_point / "local" / "papers"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def cleanup_tempdir(self) -> None:
        """Synchronously remove the ephemeral temporary staging directory."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if self._tempdir is not None:
            try:
                self._tempdir.cleanup()
                return
            except Exception as exc:
                logger.warning(
                    "staging_tempdir_cleanup_failed session_id=%s path=%s err=%s",
                    self.session_id,
                    self.mount_point,
                    exc,
                )
        if self.mount_point.exists():
            shutil.rmtree(self.mount_point, ignore_errors=True)

    async def flush_and_cleanup(self, agent: Any | None = None) -> None:
        """Close the agent (if provided) and delete the ephemeral staging directory."""
        if agent is not None and hasattr(agent, "cleanup"):
            try:
                await asyncio.to_thread(agent.cleanup)
            except Exception as exc:
                logger.warning("agent_cleanup_failed session_id=%s err=%s", self.session_id, exc)
        await asyncio.to_thread(self.cleanup_tempdir)


# Backwards-compatible alias for callers and tests importing StashWorkspace.
StashWorkspace = LocalStagingWorkspace


def prepare_staging_workspace(
    settings: Settings,
    *,
    session_id: str,
) -> LocalStagingWorkspace:
    """Create an isolated temporary staging directory for offloaded papers/references."""
    safe_sid = sanitize_stash_session_id(session_id)
    mount_name = sanitize_stash_session_id(getattr(settings, "stash_mount_name", "") or "papers")[:40]

    base_dir_str = str(getattr(settings, "stash_storage_prefix", "") or "").strip()
    parent_dir: str | None = None
    if base_dir_str:
        base_path = Path(base_dir_str)
        base_path.mkdir(parents=True, exist_ok=True)
        parent_dir = str(base_path)

    tempdir = tempfile.TemporaryDirectory(prefix="paper-stage-", dir=parent_dir)
    mount_point = Path(tempdir.name)
    (mount_point / "local" / "papers").mkdir(parents=True, exist_ok=True)

    return LocalStagingWorkspace(
        session_id=safe_sid,
        mount_name=mount_name,
        mount_point=mount_point,
        config_path=None,
        memory_manager=None,
        is_stash_managed=False,
        _tempdir=tempdir,
    )


# Backwards-compatible alias.
prepare_stash_workspace = prepare_staging_workspace


def write_paper_to_staging(
    workspace: LocalStagingWorkspace,
    *,
    paper_key: str,
    doc: PaperDocument,
    raw_bytes: bytes,
    filename: str,
    resolved_url: str = "",
) -> dict[str, str]:
    """Write a downloaded paper's PDF, full page-indexed Markdown, and metadata into staging."""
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


write_paper_to_stash = write_paper_to_staging


def write_references_to_staging(
    workspace: LocalStagingWorkspace,
    *,
    paper_id: str,
    title: str,
    references_text: str,
    candidates: list[dict[str, Any]],
) -> dict[str, str]:
    """Stage a paper's raw references section and parsed candidate JSON in the local workspace."""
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


write_references_to_stash = write_references_to_staging

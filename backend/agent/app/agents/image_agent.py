"""Dedicated Image Generation Specialist Agent (VLM critic + OpenRouter FLUX 3 tool).

This specialist agent generates high-quality images using ``black-forest-labs/flux-3-image``
via OpenRouter's Image Generation API (``POST /api/v1/images``), visually inspects each
generated image directly in its multimodal context, evaluates whether it meets the goal,
and iterates by refining the prompt until the output is strong (up to ``max_iterations``).

It focuses on two primary visual archetypes:
1. **Explanatory visuals (``style="explanatory"``)** — conceptual illustrations, diagrams,
   and scientific visual explanations that make complex ideas immediately intuitive.
2. **Knowledge-card backgrounds (``style="knowledge_card"``)** — modern, editorial,
   abstract or atmospheric artwork with intentional negative space and zero text, designed
   to sit cleanly behind a knowledge fact card.

It can be invoked in three ways:
1. **As a subagent tool (`generate_image`) on the main `paper_agent`**.
2. **Directly from any Python service** via ``run_image_generation_agent(...)`` (no
   ``paper_store`` dependency).
3. **Over HTTP / Bedrock AgentCore Runtime** via ``POST /invocations`` with
   ``action="generate_image"``, ``POST /images/generate``, or BFF ``POST /api/images/generate``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from paper_core.image_store import GeneratedImageStore
from paper_core.models import (
    ImageGenerationAttempt,
    ImageGenerationResponse,
    ImageStyle,
    VisualEvidence,
)
from strands import Agent, ToolContext, tool
from strands.types.agent import Limits

from app.agents.context_management import build_current_time_injector
from app.agents.decisions import DecisionService
from app.agents.models import ModelProviderFactory
from app.agents.tool_names import assert_unique_tool_names
from app.config import Settings
from app.loop.hooks import AgentLoopTracerPlugin, ToolQuotaHook
from app.loop.middleware import register_loop_middlewares
from app.loop.safety_guard import ModelInputSafetyGuardHook
from app.loop.working_memory import (
    WORKING_MEMORY_STATE_KEY,
    SharedWorkingMemory,
    get_or_create_working_memory,
)

logger = logging.getLogger("app.image_agent")

IMAGE_GENERATION_AGENT_NAME = "image_generation_agent"
DEFAULT_FLUX_MODEL_ID = "black-forest-labs/flux-3-image"
DEFAULT_OPENROUTER_IMAGES_URL = "https://openrouter.ai/api/v1/images"
# Hard ceiling keeps multi-iteration refinement safely 30s below the 300s BFF/ALB read timeout.
IMAGE_AGENT_MAX_TOTAL_TIMEOUT_SECONDS = 270.0
IMAGE_DEADLINE_RESET_CALLBACK_KEY = "_extend_request_deadline"


class ResettableDeadline:
    """Thread-safe monotonic deadline that resets on each new iteration up to a hard cap."""

    def __init__(
        self,
        *,
        iteration_timeout: float,
        max_total_timeout: float,
        on_reset: Callable[[float], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._iteration_timeout = max(0.05, float(iteration_timeout))
        now = time.monotonic()
        self._hard_deadline = now + max(self._iteration_timeout, float(max_total_timeout))
        self._deadline = min(now + self._iteration_timeout, self._hard_deadline)
        self._reset_count = 0
        self._on_reset = on_reset

    @property
    def iteration_timeout(self) -> float:
        return self._iteration_timeout

    @property
    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self._deadline - time.monotonic())

    @property
    def reset_count(self) -> int:
        with self._lock:
            return self._reset_count

    def reset(self, reason: str = "") -> float:
        """Restart the per-iteration timeout from scratch, clamped by the hard cap."""
        now = time.monotonic()
        with self._lock:
            self._deadline = min(now + self._iteration_timeout, self._hard_deadline)
            self._reset_count += 1
            new_remaining = max(0.0, self._deadline - now)
        if self._on_reset is not None:
            with contextlib.suppress(Exception):
                self._on_reset(new_remaining)
        logger.info(
            "image_agent_timeout_reset reason=%s reset_count=%d remaining_s=%.1f",
            reason or "iteration",
            self._reset_count,
            new_remaining,
        )
        return new_remaining

    def extend_to_at_least(
        self,
        additional_seconds: float,
        *,
        margin_seconds: float = 0.0,
    ) -> float:
        """Monotonically push the deadline forward so active subagents are not cut off early."""
        now = time.monotonic()
        target = min(
            now + max(0.0, float(additional_seconds)) + max(0.0, float(margin_seconds)),
            self._hard_deadline,
        )
        with self._lock:
            if target > self._deadline:
                self._deadline = target
                self._reset_count += 1
            return max(0.0, self._deadline - now)


async def run_with_resettable_deadline(
    coro: Awaitable[Any],
    watchdog: ResettableDeadline,
    *,
    cancel_signal: threading.Event | None = None,
) -> Any:
    """Await ``coro`` until completion or until ``watchdog`` expires without being reset."""
    task = asyncio.create_task(coro)
    try:
        while not task.done():
            remaining = watchdog.remaining
            if remaining <= 0.0:
                if cancel_signal is not None:
                    cancel_signal.set()
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                raise TimeoutError(
                    f"Timed out after {watchdog.iteration_timeout:.1f}s "
                    f"(resets={watchdog.reset_count})"
                )
            done, _ = await asyncio.wait({task}, timeout=remaining)
            if done:
                break
        return task.result()
    except BaseException:
        if not task.done():
            if cancel_signal is not None:
                cancel_signal.set()
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        raise

SUPPORTED_RESOLUTIONS = frozenset({"512", "768", "1K", "1.5K", "2K", "2.5K", "3.5K", "4K"})
SUPPORTED_ASPECT_RATIOS = frozenset(
    {
        "auto",
        "1:1",
        "16:9",
        "9:16",
        "4:3",
        "3:4",
        "3:2",
        "2:3",
        "4:5",
        "5:4",
        "21:9",
        "9:21",
        "2:1",
        "1:2",
    }
)
SUPPORTED_OUTPUT_FORMATS = frozenset({"png", "jpeg", "webp"})

IMAGE_GENERATION_SYSTEM_PROMPT = (
    "You are the Image Generation Specialist Agent — an art director and visual critic.\n"
    "Your job is to produce a single high-craft image using `generate_flux_image` "
    "(backed by `black-forest-labs/flux-3-image` on OpenRouter), **visually inspect** every "
    "generated image you receive, decide whether it truly meets the brief, and iterate by "
    "refining your prompt when needed before committing the best result with `select_final_image`.\n\n"
    "Two core visual modes:\n"
    "1. **Explanatory visual (`style='explanatory'`)**:\n"
    "   - Goal: Explain a concept, mechanism, system, or scientific finding at a glance.\n"
    "   - Design rules: Clear visual hierarchy, accurate spatial/causal relationships, clean "
    "editorial illustration or schematic aesthetic, generous whitespace, high legibility.\n"
    "   - Text hygiene: Prefer visual storytelling over text. If short labels are helpful, keep "
    "them to 1-3 words max and explicitly spell out every exact word in quotes. Reject any "
    "attempt with garbled, misspelled, or overlapping text.\n"
    "2. **Knowledge-card background (`style='knowledge_card'`)**:\n"
    "   - Goal: Modern abstract art, sculptural forms, or atmospheric editorial imagery that "
    "works as a refined background card behind a knowledge fact.\n"
    "   - Design rules: Cohesive modern color palette, tactile depth/lighting, intentional "
    "negative space or calm low-contrast region so overlaid card typography remains effortless "
    "to read, gallery-grade minimalism.\n"
    "   - Text hygiene: **Strictly NO text, letters, numbers, watermarks, logos, or borders.**\n"
    "3. **Auto (`style='auto'`)**:\n"
    "   - Choose `explanatory` when the request asks to explain, illustrate, diagram, or clarify "
    "a concept/process; choose `knowledge_card` when the request asks for abstract art, mood, "
    "or a background card for a knowledge fact.\n\n"
    "Iterative workflow:\n"
    "1. Write a vivid, concrete FLUX 3 prompt specifying subject, composition, camera/perspective, "
    "lighting, palette, material/medium, and what to keep clean or omit. Call `generate_flux_image`.\n"
    "2. Inspect the returned image carefully:\n"
    "   - Does it faithfully match the brief and mood?\n"
    "   - Check composition, clarity, lighting, artifacts, garbled text (or stray text in "
    "`knowledge_card` mode), and readability.\n"
    "3. Decide honestly (score 1-5):\n"
    "   - If score >= 4 and there are no distracting defects, call `select_final_image` with that "
    "`image_id`, your `quality_score`, a concise `critique`, and a user-facing `caption`.\n"
    "   - Otherwise, if attempts remain, diagnose the exact flaws and call `generate_flux_image` "
    "again with an improved, adjusted prompt (optionally passing `reference_image_id` when you "
    "want a targeted edit of an almost-great image rather than a fresh composition).\n"
    "4. If you reach the attempt limit, compare all attempts and call `select_final_image` on the "
    "strongest `image_id` overall.\n"
    "5. Keep your final reply concise: summarize the chosen image, why it works, and how many "
    "iterations were used."
)


def _normalize_aspect_ratio(value: str | None, default: str = "16:9") -> str:
    cleaned = (value or "").strip()
    if cleaned in SUPPORTED_ASPECT_RATIOS:
        return cleaned
    return default if default in SUPPORTED_ASPECT_RATIOS else "16:9"


def _normalize_resolution(value: str | None, default: str = "1K") -> str:
    cleaned = (value or "").strip().upper()
    if cleaned in SUPPORTED_RESOLUTIONS:
        return cleaned
    return default.upper() if default.upper() in SUPPORTED_RESOLUTIONS else "1K"


def _normalize_output_format(value: str | None, default: str = "png") -> str:
    cleaned = (value or "").strip().lower()
    if cleaned == "jpg":
        cleaned = "jpeg"
    if cleaned in SUPPORTED_OUTPUT_FORMATS:
        return cleaned
    return default if default in SUPPORTED_OUTPUT_FORMATS else "png"


def _detect_mime_type(raw_bytes: bytes, declared_mime: str | None = None, fmt_hint: str = "png") -> str:
    if declared_mime:
        lower = declared_mime.strip().lower().split(";")[0]
        if lower in {"image/png", "image/jpeg", "image/webp"}:
            return lower
        if lower == "image/jpg":
            return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if fmt_hint == "jpeg":
        return "image/jpeg"
    if fmt_hint == "webp":
        return "image/webp"
    return "image/png"


def _mime_to_strands_format(mime_type: str) -> str:
    lower = mime_type.lower()
    if "jpeg" in lower or "jpg" in lower:
        return "jpeg"
    if "webp" in lower:
        return "webp"
    return "png"


async def call_openrouter_flux_image(
    *,
    prompt: str,
    api_key: str,
    model_id: str = DEFAULT_FLUX_MODEL_ID,
    endpoint_url: str = DEFAULT_OPENROUTER_IMAGES_URL,
    aspect_ratio: str = "16:9",
    resolution: str = "1K",
    output_format: str = "png",
    reference_images: list[tuple[str, bytes]] | None = None,
    http_client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 90.0,
) -> tuple[bytes, str, float | None]:
    """Call OpenRouter's unified Image Generation API (``POST /api/v1/images``) for FLUX 3.

    Returns ``(image_bytes, mime_type, cost_usd)``.
    """
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise ValueError("Image generation prompt cannot be empty.")
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured. Set OPENROUTER_API_KEY (or configure the "
            "OpenRouter AWS Secrets Manager secret) to generate images with black-forest-labs/flux-3-image."
        )

    norm_ratio = _normalize_aspect_ratio(aspect_ratio)
    norm_res = _normalize_resolution(resolution)
    norm_fmt = _normalize_output_format(output_format)

    resolved_model = model_id.strip() or DEFAULT_FLUX_MODEL_ID
    payload: dict[str, Any] = {
        "model": resolved_model,
        "prompt": cleaned_prompt,
        "resolution": norm_res,
        "aspect_ratio": norm_ratio,
        "response_format": "b64_json",
    }
    # OpenRouter's black-forest-labs/flux-3-image rejects output_format with HTTP 400
    # ("Black Forest Labs FLUX 3 Image does not support: output_format.") and returns PNG by default.
    if output_format and "flux-3" not in resolved_model.lower():
        payload["output_format"] = norm_fmt
    if reference_images:
        refs: list[dict[str, Any]] = []
        for ref_mime, ref_bytes in reference_images[:4]:
            if not ref_bytes:
                continue
            ref_b64 = base64.b64encode(ref_bytes).decode("ascii")
            refs.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{ref_mime};base64,{ref_b64}"},
                }
            )
        if refs:
            payload["input_references"] = refs

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/flehn/multi-agent-researchpapers",
        "X-Title": "Main Agent - Image Specialist",
    }

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_seconds)
    try:
        resp = await client.post(endpoint_url, headers=headers, json=payload)
        if not (200 <= resp.status_code < 300):
            detail = ""
            try:
                body = resp.json()
                err = body.get("error") if isinstance(body, dict) else None
                msg = err.get("message") if isinstance(err, dict) else None
                if isinstance(msg, str) and msg.strip():
                    detail = f": {msg.strip()}"
            except Exception:
                text = (resp.text or "").strip()
                if text:
                    detail = f": {text[:300]}"
            raise RuntimeError(
                f"OpenRouter image generation failed (HTTP {resp.status_code}){detail}"
            )

        body = resp.json()
        data_items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data_items, list) or not data_items:
            raise RuntimeError("OpenRouter image generation returned no image data.")

        first = data_items[0] if isinstance(data_items[0], dict) else {}
        raw_bytes: bytes = b""
        declared_mime = str(first.get("media_type") or "").strip() or None

        b64_val = first.get("b64_json")
        if isinstance(b64_val, str) and b64_val.strip():
            # Strip optional data URL prefix if a provider includes one.
            cleaned_b64 = b64_val.strip()
            if cleaned_b64.startswith("data:") and "," in cleaned_b64:
                header_part, cleaned_b64 = cleaned_b64.split(",", 1)
                if not declared_mime and ":" in header_part and ";" in header_part:
                    declared_mime = header_part.split(":", 1)[1].split(";", 1)[0]
            raw_bytes = base64.b64decode(cleaned_b64)
        elif isinstance(first.get("url"), str) and first["url"].strip():
            img_resp = await client.get(first["url"].strip())
            img_resp.raise_for_status()
            raw_bytes = img_resp.content
            if not declared_mime:
                declared_mime = img_resp.headers.get("content-type")

        if not raw_bytes:
            raise RuntimeError("OpenRouter image generation returned empty image bytes.")

        mime_type = _detect_mime_type(raw_bytes, declared_mime, norm_fmt)
        usage = body.get("usage") if isinstance(body, dict) else None
        cost_usd: float | None = None
        if isinstance(usage, dict) and isinstance(usage.get("cost"), (int, float)):
            cost_usd = float(usage["cost"])

        return raw_bytes, mime_type, cost_usd
    finally:
        if owns_client:
            await client.aclose()


def build_image_generation_tools(
    *,
    settings: Settings,
    api_key: str,
    default_aspect_ratio: str,
    default_resolution: str,
    default_output_format: str,
    max_iterations: int,
    http_client: httpx.AsyncClient | None = None,
    on_iteration_progress: Callable[[str], Any] | None = None,
) -> list[Any]:
    """Build the FLUX 3 generation and final selection tools for ``image_generation_agent``."""

    @tool(context=True)
    async def generate_flux_image(
        tool_context: ToolContext,
        prompt: str,
        aspect_ratio: str = "",
        resolution: str = "",
        output_format: str = "",
        reference_image_id: str = "",
    ) -> dict[str, Any]:
        """Generate an image via OpenRouter `black-forest-labs/flux-3-image` and return it for visual inspection.

        Args:
            prompt: Detailed FLUX 3 image prompt describing subject, composition, lighting,
                color palette, style, and constraints.
            aspect_ratio: Optional ratio such as '16:9', '4:3', '1:1', '3:2', '3:4', '9:16'.
            resolution: Optional tier such as '768', '1K', '2K', '4K'.
            output_format: Optional format ('png', 'jpeg', or 'webp').
            reference_image_id: Optional `image_id` from an earlier attempt in this run to pass
                as an image-to-image reference for targeted refinement.
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        attempts: list[dict[str, Any]] = list(wm.get("generated_image_attempts") or [])
        failed_attempts = int(wm.get("generated_image_failed_attempts") or 0)
        total_calls = len(attempts) + failed_attempts
        if total_calls >= max_iterations:
            err_detail = (
                f"Iteration limit reached ({max_iterations}/{max_iterations}). "
                + (
                    "Review your existing attempts and call `select_final_image` "
                    "with the best `image_id`."
                    if attempts
                    else "Image generation repeatedly failed; stop retrying and report the error concisely."
                )
            )
            return {
                "status": "error",
                "content": [
                    {
                        "text": json.dumps(
                            {
                                "error": err_detail,
                                "available_image_ids": [a["image_id"] for a in attempts],
                            }
                        )
                    }
                ],
            }

        # When the critique agent rejects a prior attempt and starts a new iteration,
        # restart the per-iteration timeout budget from scratch.
        if total_calls >= 1 and on_iteration_progress is not None:
            on_iteration_progress(f"critique_iteration_{total_calls + 1}")

        eff_ratio = _normalize_aspect_ratio(aspect_ratio or default_aspect_ratio)
        eff_res = _normalize_resolution(resolution or default_resolution)
        eff_fmt = _normalize_output_format(output_format or default_output_format)

        raw_store: dict[str, tuple[str, bytes]] = dict(wm.get("_generated_image_bytes") or {})
        ref_list: list[tuple[str, bytes]] | None = None
        cleaned_ref = (reference_image_id or "").strip()
        if cleaned_ref and cleaned_ref in raw_store:
            ref_list = [raw_store[cleaned_ref]]

        try:
            img_bytes, mime_type, cost_usd = await call_openrouter_flux_image(
                prompt=prompt,
                api_key=api_key,
                model_id=settings.image_agent_flux_model_id,
                endpoint_url=settings.image_agent_openrouter_url,
                aspect_ratio=eff_ratio,
                resolution=eff_res,
                output_format=eff_fmt,
                reference_images=ref_list,
                http_client=http_client,
                timeout_seconds=min(settings.image_agent_timeout_seconds, 120.0),
            )
        except Exception as exc:
            failed_attempts += 1
            wm.put(
                "generated_image_failed_attempts",
                failed_attempts,
                author=IMAGE_GENERATION_AGENT_NAME,
            )
            remaining = max(0, max_iterations - (len(attempts) + failed_attempts))
            logger.warning(
                "generate_flux_image_failed attempt=%d model=%s remaining=%d err=%s",
                len(attempts) + failed_attempts,
                settings.image_agent_flux_model_id,
                remaining,
                exc,
            )
            wm.record_trace(
                IMAGE_GENERATION_AGENT_NAME,
                "tool",
                "generate_flux_image_error",
                attempt=len(attempts) + failed_attempts,
                error=str(exc),
            )
            return {
                "status": "error",
                "content": [
                    {
                        "text": json.dumps(
                            {
                                "error": f"FLUX image generation failed: {exc}",
                                "attempt": len(attempts) + failed_attempts,
                                "remaining_attempts": remaining,
                                **(
                                    {
                                        "instruction": (
                                            "No attempts remain. Stop calling generate_flux_image "
                                            "and report the failure concisely."
                                        )
                                    }
                                    if remaining == 0
                                    else {}
                                ),
                            }
                        )
                    }
                ],
            }

        attempt_num = len(attempts) + 1
        image_id = f"img-{attempt_num}-{uuid.uuid4().hex[:6]}"
        raw_store[image_id] = (mime_type, img_bytes)
        wm.put("_generated_image_bytes", raw_store, author=IMAGE_GENERATION_AGENT_NAME)

        attempt_record = ImageGenerationAttempt(
            image_id=image_id,
            attempt=attempt_num,
            prompt=prompt.strip(),
            aspect_ratio=eff_ratio,
            resolution=eff_res,
            mime_type=mime_type,
            bytes_size=len(img_bytes),
            cost_usd=cost_usd,
            reference_image_id=cleaned_ref if ref_list else None,
        ).model_dump()
        attempts.append(attempt_record)
        wm.put("generated_image_attempts", attempts, author=IMAGE_GENERATION_AGENT_NAME)
        wm.record_trace(
            IMAGE_GENERATION_AGENT_NAME,
            "tool",
            "generate_flux_image",
            image_id=image_id,
            attempt=attempt_num,
            model=settings.image_agent_flux_model_id,
            aspect_ratio=eff_ratio,
            resolution=eff_res,
            bytes=len(img_bytes),
            cost_usd=cost_usd,
        )
        # Give the VLM critic a fresh window to inspect the newly rendered image
        # before deciding whether to approve or start another refinement pass.
        if on_iteration_progress is not None:
            on_iteration_progress(f"critique_review_{attempt_num}")

        img_fmt = _mime_to_strands_format(mime_type)
        return {
            "status": "success",
            "content": [
                {
                    "text": json.dumps(
                        {
                            "image_id": image_id,
                            "attempt": attempt_num,
                            "max_attempts": max_iterations,
                            "remaining_attempts": max(0, max_iterations - attempt_num),
                            "model": settings.image_agent_flux_model_id,
                            "aspect_ratio": eff_ratio,
                            "resolution": eff_res,
                            "mime_type": mime_type,
                            "bytes": len(img_bytes),
                            "cost_usd": cost_usd,
                            "prompt_used": prompt.strip(),
                            "instruction": (
                                "Visually inspect the attached image carefully. If it meets all "
                                "quality criteria (score >= 4/5), call `select_final_image`. "
                                "Otherwise, diagnose what needs fixing and iterate with an "
                                "improved prompt."
                            ),
                        }
                    )
                },
                {
                    "image": {
                        "format": img_fmt,
                        "source": {"bytes": img_bytes},
                    }
                },
            ],
        }

    @tool(context=True)
    def select_final_image(
        tool_context: ToolContext,
        image_id: str,
        quality_score: int,
        critique: str,
        caption: str = "",
        style_used: str = "",
    ) -> str:
        """Commit the best generated image after visual inspection.

        Args:
            image_id: The `image_id` returned by `generate_flux_image` to select as final.
            quality_score: Visual quality rating from 1 (poor) to 5 (excellent).
            critique: Short explanation of why this image works (and what earlier iterations fixed).
            caption: Concise user-facing caption or alt-text for the image.
            style_used: Resolved style ('explanatory' or 'knowledge_card').
        """
        wm = get_or_create_working_memory(tool_context.invocation_state)
        raw_store: dict[str, tuple[str, bytes]] = dict(wm.get("_generated_image_bytes") or {})
        cleaned_id = (image_id or "").strip()
        if cleaned_id not in raw_store:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Unknown image_id '{cleaned_id}'.",
                    "available_image_ids": list(raw_store.keys()),
                }
            )

        clamped_score = max(1, min(5, int(quality_score)))
        resolved_style = style_used.strip().lower()
        if resolved_style not in {"explanatory", "knowledge_card"}:
            resolved_style = ""

        selection = {
            "image_id": cleaned_id,
            "quality_score": clamped_score,
            "critique": (critique or "").strip(),
            "caption": (caption or "").strip(),
            "style_used": resolved_style,
        }
        wm.put("selected_generated_image", selection, author=IMAGE_GENERATION_AGENT_NAME)
        wm.record_trace(
            IMAGE_GENERATION_AGENT_NAME,
            "tool",
            "select_final_image",
            image_id=cleaned_id,
            quality_score=clamped_score,
            style_used=resolved_style or "auto",
        )
        return json.dumps({"status": "selected", **selection})

    return [generate_flux_image, select_final_image]


def build_image_prompt(
    *,
    prompt: str,
    style: ImageStyle = "auto",
    aspect_ratio: str = "16:9",
    resolution: str = "1K",
    output_format: str = "webp",
    context: str = "",
    max_iterations: int = 3,
) -> str:
    """Format a clear, structured creative brief for ``image_generation_agent``."""
    lines = [
        f"Create a high-quality image for the following request:\n{prompt.strip()}",
        f"- Requested style mode: {style}",
        f"- Target aspect ratio: {aspect_ratio}",
        f"- Target resolution: {resolution}",
        f"- Output format: {output_format}",
        f"- Maximum generation attempts: {max_iterations}",
    ]
    if context.strip():
        lines.append(f"- Additional domain/card context: {context.strip()}")
    lines.append(
        "\nGenerate the first attempt via `generate_flux_image`, visually inspect it, "
        "iterate if needed by adjusting the prompt, and finish by calling `select_final_image`."
    )
    return "\n".join(lines)


def build_image_generation_agent(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    working_memory: SharedWorkingMemory,
    api_key: str,
    default_aspect_ratio: str,
    default_resolution: str,
    default_output_format: str,
    max_iterations: int,
    http_client: httpx.AsyncClient | None = None,
    model_id_override: str | None = None,
    decision_service: DecisionService | None = None,
    on_iteration_progress: Callable[[str], Any] | None = None,
) -> tuple[Agent, str]:
    """Build an isolated multimodal ``image_generation_agent`` backed by a VLM + FLUX 3 tool."""
    tools = build_image_generation_tools(
        settings=settings,
        api_key=api_key,
        default_aspect_ratio=default_aspect_ratio,
        default_resolution=default_resolution,
        default_output_format=default_output_format,
        max_iterations=max_iterations,
        http_client=http_client,
        on_iteration_progress=on_iteration_progress,
    )
    assert_unique_tool_names(tools)

    build_kwargs: dict[str, Any] = {
        "role": "image_agent",
        "enable_web_search": False,
    }
    if model_id_override is not None:
        build_kwargs["model_id_override"] = model_id_override
    model = model_factory.build(**build_kwargs)
    critic_model_used = (
        model_id_override
        or settings.image_agent_model_id.strip()
        or settings.active_model_id
    )

    working_memory.set_system_prompt(IMAGE_GENERATION_SYSTEM_PROMPT)
    hooks: list[Any] = [
        ToolQuotaHook(
            agent_name=IMAGE_GENERATION_AGENT_NAME,
            max_tool_calls=max(settings.image_agent_max_tool_calls, max_iterations * 2 + 2),
        )
    ]
    safety_guard: ModelInputSafetyGuardHook | None = None
    if decision_service is not None:
        safety_guard = ModelInputSafetyGuardHook(
            agent_name=IMAGE_GENERATION_AGENT_NAME,
            decision_service=decision_service,
            settings=settings,
            default_working_memory=working_memory,
        )
        hooks.append(safety_guard)
    agent = Agent(
        name=IMAGE_GENERATION_AGENT_NAME,
        model=model,
        system_prompt=IMAGE_GENERATION_SYSTEM_PROMPT,
        tools=tools,
        plugins=[
            AgentLoopTracerPlugin(
                agent_name=IMAGE_GENERATION_AGENT_NAME,
                default_working_memory=working_memory,
            ),
            build_current_time_injector(),
        ],
        hooks=hooks,
        callback_handler=None,
    )
    register_loop_middlewares(
        agent,
        agent_name=IMAGE_GENERATION_AGENT_NAME,
        working_memory=working_memory,
        safety_guard=safety_guard,
    )
    return agent, critic_model_used


async def run_image_generation_agent(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    prompt: str,
    style: ImageStyle = "auto",
    aspect_ratio: str = "",
    resolution: str = "",
    output_format: str = "",
    context: str = "",
    max_iterations: int | None = None,
    include_b64: bool = False,
    user_id: str = "anonymous",
    http_client: httpx.AsyncClient | None = None,
    image_store: GeneratedImageStore | None = None,
    parent_wm: SharedWorkingMemory | None = None,
    openrouter_api_key: str | None = None,
    decision_service: DecisionService | None = None,
    on_timeout_reset: Callable[[float], None] | None = None,
) -> ImageGenerationResponse:
    """Run ``image_generation_agent`` standalone or as a subagent.

    Only the winning final image is persisted to ``image_store`` (S3 in AWS mode or
    ``<data_dir>/generated_images`` locally). Discarded drafts stay in memory during the
    critique loop. When ``image_store`` is provided, base64 bytes are omitted from the
    JSON payload unless ``include_b64=True``.

    Each new critique iteration restarts ``settings.image_agent_timeout_seconds`` from
    scratch (bounded by ``IMAGE_AGENT_MAX_TOTAL_TIMEOUT_SECONDS``). If a later iteration
    still times out after at least one image was generated, the best completed image is
    persisted and returned instead of discarding completed work.
    """
    eff_ratio = _normalize_aspect_ratio(aspect_ratio or settings.image_agent_default_aspect_ratio)
    eff_res = _normalize_resolution(resolution or settings.image_agent_default_resolution)
    eff_fmt = _normalize_output_format(
        output_format or settings.image_agent_default_output_format,
        default="webp",
    )
    eff_max_iter = max(
        1,
        min(6, int(max_iterations if max_iterations is not None else settings.image_agent_max_iterations)),
    )
    flux_model = settings.image_agent_flux_model_id

    api_key = (openrouter_api_key or "").strip() or (model_factory.resolve_openrouter_api_key() or "")
    if not api_key:
        err = (
            "OPENROUTER_API_KEY is not configured. Configure OPENROUTER_API_KEY to use "
            f"{flux_model} via the Image Generation Specialist Agent."
        )
        return ImageGenerationResponse(
            status="failed",
            style=style,
            aspect_ratio=eff_ratio,
            resolution=eff_res,
            flux_model=flux_model,
            critic_model=settings.image_agent_model_id.strip() or settings.active_model_id,
            message=err,
            error=err,
        )

    local_wm = SharedWorkingMemory()
    task_prompt = build_image_prompt(
        prompt=prompt,
        style=style,
        aspect_ratio=eff_ratio,
        resolution=eff_res,
        output_format=eff_fmt,
        context=context,
        max_iterations=eff_max_iter,
    )
    limits: Limits = {
        "turns": max(settings.image_agent_max_turns, eff_max_iter * 2 + 2),
        "total_tokens": settings.image_agent_max_total_tokens,
    }

    per_iteration_timeout = float(settings.image_agent_timeout_seconds)
    max_total_timeout = min(
        per_iteration_timeout * eff_max_iter,
        max(per_iteration_timeout, IMAGE_AGENT_MAX_TOTAL_TIMEOUT_SECONDS),
    )
    watchdog = ResettableDeadline(
        iteration_timeout=per_iteration_timeout,
        max_total_timeout=max_total_timeout,
        on_reset=on_timeout_reset,
    )
    cancel_signal = threading.Event()

    agent: Agent | None = None
    critic_model_used = settings.image_agent_model_id.strip() or settings.active_model_id
    final_text = ""
    try:
        agent, critic_model_used = build_image_generation_agent(
            settings=settings,
            model_factory=model_factory,
            working_memory=local_wm,
            api_key=api_key,
            default_aspect_ratio=eff_ratio,
            default_resolution=eff_res,
            default_output_format=eff_fmt,
            max_iterations=eff_max_iter,
            http_client=http_client,
            decision_service=decision_service,
            on_iteration_progress=watchdog.reset,
        )
        result = await run_with_resettable_deadline(
            agent.invoke_async(
                task_prompt,
                invocation_state={
                    WORKING_MEMORY_STATE_KEY: local_wm,
                    "user_id": user_id,
                    "style": style,
                },
                cancel_signal=cancel_signal,
                limits=limits,
            ),
            watchdog,
            cancel_signal=cancel_signal,
        )
        final_text = str(result).strip()
    except Exception as exc:
        existing_attempts = list(local_wm.get("generated_image_attempts") or [])
        existing_store: dict[str, tuple[str, bytes]] = dict(
            local_wm.get("_generated_image_bytes") or {}
        )
        has_completed_image = any(
            isinstance(item, dict) and str(item.get("image_id") or "") in existing_store
            for item in existing_attempts
        )
        if isinstance(exc, TimeoutError) and has_completed_image:
            final_text = (
                f"Timed out after {per_iteration_timeout:.0f}s during refinement; "
                f"returned best completed image from iteration {len(existing_attempts)}."
            )
            logger.warning(
                "image_agent_timeout_fallback attempts=%d resets=%d err=%s",
                len(existing_attempts),
                watchdog.reset_count,
                exc,
            )
            local_wm.record_trace(
                IMAGE_GENERATION_AGENT_NAME,
                "subagent",
                "generate_image_timeout_fallback",
                attempts=len(existing_attempts),
                resets=watchdog.reset_count,
                timeout_seconds=per_iteration_timeout,
            )
        else:
            err_msg = (
                f"Image generation agent timed out after {per_iteration_timeout:.0f}s."
                if isinstance(exc, TimeoutError)
                else f"Image generation agent failed ({type(exc).__name__}): {exc}"
            )
            logger.warning(
                "image_agent_failed type=%s resets=%d err=%s",
                type(exc).__name__,
                watchdog.reset_count,
                exc,
            )
            if parent_wm is not None:
                parent_wm.merge_child_trace(local_wm)
                parent_wm.record_trace(
                    IMAGE_GENERATION_AGENT_NAME,
                    "subagent",
                    "generate_image_error",
                    prompt=prompt[:140],
                    style=style,
                    error=err_msg,
                )
            return ImageGenerationResponse(
                status="failed",
                style=style,
                aspect_ratio=eff_ratio,
                resolution=eff_res,
                flux_model=flux_model,
                critic_model=critic_model_used,
                message=err_msg,
                error=err_msg,
            )
    finally:
        if agent is not None and hasattr(agent, "cleanup"):
            with contextlib.suppress(Exception):
                await asyncio.to_thread(agent.cleanup)

    raw_attempts = list(local_wm.get("generated_image_attempts") or [])
    history = [ImageGenerationAttempt.model_validate(item) for item in raw_attempts]
    raw_store: dict[str, tuple[str, bytes]] = dict(local_wm.get("_generated_image_bytes") or {})
    selection: dict[str, Any] | None = local_wm.get("selected_generated_image")

    total_cost = round(sum(float(a.cost_usd or 0.0) for a in history), 6)

    chosen_attempt: ImageGenerationAttempt | None = None
    if isinstance(selection, dict) and selection.get("image_id"):
        sel_id = str(selection["image_id"])
        chosen_attempt = next((a for a in history if a.image_id == sel_id), None)
    if chosen_attempt is None and history:
        chosen_attempt = history[-1]

    if chosen_attempt is None or chosen_attempt.image_id not in raw_store:
        err_msg = final_text or "Image generation agent completed without producing an image."
        if parent_wm is not None:
            parent_wm.merge_child_trace(local_wm)
            parent_wm.record_trace(
                IMAGE_GENERATION_AGENT_NAME,
                "subagent",
                "generate_image_failed",
                prompt=prompt[:140],
                style=style,
                attempts=len(history),
                error=err_msg,
            )
        return ImageGenerationResponse(
            status="failed",
            style=style,
            aspect_ratio=eff_ratio,
            resolution=eff_res,
            attempts=len(history),
            flux_model=flux_model,
            critic_model=critic_model_used,
            total_cost_usd=total_cost,
            history=history,
            message=err_msg,
            error=err_msg,
        )

    mime_type, img_bytes = raw_store[chosen_attempt.image_id]

    resolved_style: ImageStyle = style
    if isinstance(selection, dict) and selection.get("style_used") in {
        "explanatory",
        "knowledge_card",
    }:
        resolved_style = selection["style_used"]

    caption = (
        str(selection.get("caption") or "").strip()
        if isinstance(selection, dict)
        else ""
    ) or prompt.strip()[:140]
    critique = (
        str(selection.get("critique") or "").strip()
        if isinstance(selection, dict)
        else ""
    ) or final_text[:500]
    quality_score = (
        int(selection["quality_score"])
        if isinstance(selection, dict) and selection.get("quality_score") is not None
        else None
    )

    storage_key = ""
    image_url = ""
    if image_store is not None:
        storage_key, image_url = await image_store.asave(
            chosen_attempt.image_id,
            img_bytes,
            mime_type,
            metadata={
                "style": resolved_style,
                "caption": caption,
                "flux_model": flux_model,
                "aspect_ratio": chosen_attempt.aspect_ratio,
                "resolution": chosen_attempt.resolution,
                "quality_score": quality_score,
            },
        )

    emit_inline = include_b64 or not image_url
    image_b64 = base64.b64encode(img_bytes).decode("ascii") if emit_inline else ""
    image_data_url = f"data:{mime_type};base64,{image_b64}" if emit_inline else ""

    response = ImageGenerationResponse(
        status="generated",
        image_id=chosen_attempt.image_id,
        mime_type=mime_type,
        storage_key=storage_key,
        image_url=image_url,
        image_b64=image_b64,
        image_data_url=image_data_url,
        caption=caption,
        prompt_used=chosen_attempt.prompt,
        style=resolved_style,
        aspect_ratio=chosen_attempt.aspect_ratio,
        resolution=chosen_attempt.resolution,
        attempts=len(history),
        quality_score=quality_score,
        critique=critique,
        message=final_text or f"Generated image ({chosen_attempt.image_id}) in {len(history)} attempt(s).",
        flux_model=flux_model,
        critic_model=critic_model_used,
        total_cost_usd=total_cost,
        history=history,
    )

    if parent_wm is not None:
        parent_wm.merge_child_trace(local_wm)
        parent_wm.record_trace(
            IMAGE_GENERATION_AGENT_NAME,
            "subagent",
            "generate_image",
            image_id=response.image_id,
            storage_key=response.storage_key,
            image_url=response.image_url,
            style=response.style,
            attempts=response.attempts,
            quality_score=response.quality_score,
            flux_model=response.flux_model,
            critic_model=response.critic_model,
            cost_usd=response.total_cost_usd,
        )

    return response


def build_generate_image_tool(
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    image_store: GeneratedImageStore | None = None,
    http_client: httpx.AsyncClient | None = None,
    decision_service: DecisionService | None = None,
) -> Any:
    """Build the ``generate_image`` Agents-as-Tools wrapper around ``image_generation_agent``."""

    @tool(context=True)
    async def generate_image(
        tool_context: ToolContext,
        request: str,
        style: str = "auto",
        aspect_ratio: str = "16:9",
        resolution: str = "1K",
        context: str = "",
        max_iterations: int | None = None,
    ) -> dict[str, Any]:
        """Delegate image creation to the dedicated `image_generation_agent` (FLUX 3 + visual self-critique).

        Use this subagent to create:
        - `style="explanatory"`: clear conceptual illustrations, diagrams, or visual explanations
          of scientific/technical ideas.
        - `style="knowledge_card"`: modern, abstract, or editorial artwork (zero text) designed
          as a background card for a knowledge fact.
        - `style="auto"`: let the image specialist choose the best visual mode for the request.

        The specialist generates with `black-forest-labs/flux-3-image`, visually inspects the
        output, refines the prompt if needed across multiple iterations, persists the winning
        image to object storage, and attaches its URL automatically to the response's visuals.
        """
        parent_wm = get_or_create_working_memory(tool_context.invocation_state)
        user_id = str(tool_context.invocation_state.get("user_id") or "").strip() or "anonymous"
        norm_style: ImageStyle = (
            style.strip().lower()  # type: ignore[assignment]
            if style.strip().lower() in {"auto", "explanatory", "knowledge_card"}
            else "auto"
        )
        raw_extend = tool_context.invocation_state.get(IMAGE_DEADLINE_RESET_CALLBACK_KEY)
        extend_parent: Callable[[float], None] | None = (
            raw_extend if callable(raw_extend) else None
        )
        if extend_parent is not None:
            with contextlib.suppress(Exception):
                extend_parent(float(settings.image_agent_timeout_seconds))

        outcome = await run_image_generation_agent(
            settings=settings,
            model_factory=model_factory,
            prompt=request,
            style=norm_style,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            context=context,
            max_iterations=max_iterations,
            include_b64=False,
            user_id=user_id,
            http_client=http_client,
            image_store=image_store,
            parent_wm=parent_wm,
            decision_service=decision_service,
            on_timeout_reset=extend_parent,
        )

        if outcome.status == "generated" and (outcome.image_url or outcome.image_data_url):
            visuals = list(parent_wm.get("generated_visuals") or [])
            visual_entry = VisualEvidence(
                asset_id=outcome.image_id,
                caption=outcome.caption,
                kind="generated_image",
                mime_type=outcome.mime_type,
                image_url=outcome.image_url,
                image_data_url=outcome.image_data_url if not outcome.image_url else "",
                relevance_note=(
                    f"Generated by image_generation_agent ({outcome.style}, "
                    f"{outcome.attempts} attempt(s), score={outcome.quality_score or 'n/a'}/5)"
                ),
            ).model_dump()
            visuals.append(visual_entry)
            parent_wm.put("generated_visuals", visuals, author=IMAGE_GENERATION_AGENT_NAME)

        # Return compact metadata (never dump megabytes of base64 into the main agent's context).
        # Explicitly return status="error" on failure so paper_agent does not retry blindly in a loop.
        payload = {
            "status": outcome.status if outcome.status == "generated" else "error",
            "image_id": outcome.image_id,
            "storage_key": outcome.storage_key,
            "image_url": outcome.image_url,
            "style": outcome.style,
            "caption": outcome.caption,
            "prompt_used": outcome.prompt_used,
            "aspect_ratio": outcome.aspect_ratio,
            "resolution": outcome.resolution,
            "attempts": outcome.attempts,
            "quality_score": outcome.quality_score,
            "critique": outcome.critique[:500],
            "flux_model": outcome.flux_model,
            "critic_model": outcome.critic_model,
            "total_cost_usd": outcome.total_cost_usd,
            "attached_to_visuals": outcome.status == "generated",
            "error": outcome.error or (None if outcome.status == "generated" else outcome.message),
        }
        if outcome.status != "generated":
            payload["instruction"] = (
                "Image generation failed. Do NOT repeatedly call generate_image with the same request; "
                "proceed to answer the user clearly and mention that visual generation was unavailable."
            )
            return {
                "status": "error",
                "content": [{"text": json.dumps(payload)}],
            }
        return {
            "status": "success",
            "content": [{"text": json.dumps(payload)}],
        }

    return generate_image
